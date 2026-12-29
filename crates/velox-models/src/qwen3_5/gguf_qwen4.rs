//! Imports Qwen4-35B-A3B from a llama.cpp GGUF (`general.architecture = "qwen4exp"`, written by
//! llama.cpp's Qwen4 converter, ggml-org/llama.cpp#33626) as a `.vi` for the Qwen4 path of the
//! Qwen3.5 stack ([`super::weights`]'s `qwen4_load`), with the names and conventions of ninfer's
//! Qwen4 artifact. The tokenizer, chat template and text config come from the Hugging Face
//! checkpoint directory (`--hf-dir`: `config.json`, `tokenizer.json`, `generation_config.json`,
//! `chat_template.jinja`; Qwen/Qwen4-35B-A3B keeps the last three under `tokenizer-compat/`).
//!
//! Quantized matrices keep their GGML blocks byte for byte; only whole rows (or, for the MTP
//! input projection, whole blocks of columns) move. What the import undoes or converts:
//!
//! - Every `1 + w` norm (hyper-connection, PLE, QSA query/key and indexer norms, MTP stem norms)
//!   holds `1 + w` in the GGUF: stored as `w`, as ninfer does. The GDN head norm is a plain gamma.
//! - llama.cpp's shared-input merges are split back: `hc_*_down_inject` into down and inject
//!   (separate objects: the loader folds `1 / streams` into each), `attn_qkv_gate` into q, k, v
//!   and z rows, `ssm_beta_alpha` into the a and b projections.
//! - GDN value heads: value rows, conv channels, a / b rows, `A_log` and `dt_bias` back to grouped
//!   order; z rows and output columns stay tiled (`"velox_gdn_value_heads": "tiled"`).
//! - `ssm_a` (`-exp(A_log)`) back to `A_log`; conv weights `[channels][width]` to `[width][channels]`.
//! - QSA `attn_q` interleaves each head's query and gate rows: split into query rows then gate rows.
//! - `nextn.eh_proj = [fc_embedding | fc_hidden]` along the input: split into the two.
//! - Q5_K matrices (no velox kernels) are decoded to bf16, and so are the Q8_0 hyper-connection
//!   matrices: the fused decode kernels (`hc_lo`, `hc_mix_up`) read bf16 / FP8-row weights only,
//!   and Q8_0 ran each pre-mix as six kernels (a quarter of decode time). Down and up are then
//!   re-encoded as FP8 rows (`hc_fp8`; inject rows stay bf16), and so are the other Q8_0 layer
//!   matrices (`as_fp8`).
//! - The n-gram (PLE) table, BF16 in the GGUF's second file, is encoded as ninfer's
//!   `nf4_g16_e4m3fn` / `row_paged_g16_4k_v1` shards (one divisor per shard, an E4M3 scale per
//!   16 values chosen for the least squared error of the decoded values).
//! - Routed experts `[experts, rows, k]` are one object each, bound per expert
//!   (`moe/experts/{e}/{gate,up,down}`) as GGML records.

use std::path::Path;

use serde_json::{json, Map, Value};
use velox_core::format::{bf16_to_f32, f16_to_f32, f32_to_bf16, nf4_lut, NF4_SCALES};
use velox_core::ggml::GgmlType;
use velox_core::{Error, Result};
use velox_weights::gguf::GgufTensor;
use velox_weights::{Artifact, Container};

use super::config::{LayerKind, TextConfig};
use crate::ggml_extra::{
    q5_k_to_bf16, q8_0_to_bf16, GGUF_BF16, GGUF_F16, GGUF_F32, GGUF_Q5_K, GGUF_Q6_K, GGUF_Q8_0,
    Q5_K_BLOCK,
};

/// Whether GGUF tensor `name` of type `ty` is stored decoded to bf16 (see the module notes).
fn as_bf16(name: &str, ty: u32) -> bool {
    ty == GGUF_Q5_K || as_fp8(name, ty) || (ty == GGUF_Q8_0 && name.contains("hc_"))
}

/// Whether GGUF tensor `name` of type `ty` is re-encoded as FP8 rows (`fp8_e4m3fn_row_bf16`), via
/// bf16: the other Q8_0 layer matrices, the Q6_K GDN output, attention output and query projections (no GGML
/// prefill kernel takes Q6_K: blk.15 / blk.19 attn_output ran the portable f32 GEMM, 8.4 ms (ncu) per
/// 2048-token chunk each on the laptop 5090) and the Q5_K ones (QSA key,
/// value, output and indexer: bf16 they took two bytes a weight in decode, FP8 one). FP8 runs on tensor
/// cores at any batch (Q8_0 prefill GEMMs reached ~6 TFLOPS, Q6_K ~23, FP8 50-120) and reads the
/// same bytes per token in decode as Q8_0 (Q6_K: +22% of a small matrix); the GDN output then
/// takes the fused gated-norm FP8 kernel. Set `VELOX_QWEN4_KEEP_Q8=1` at import to keep the GGML
/// blocks.
fn as_fp8(name: &str, ty: u32) -> bool {
    ((ty == GGUF_Q8_0 && !name.contains("hc_"))
        || (ty == GGUF_Q6_K && (name.contains("ssm_out")
                || name.contains("attn_output")
                || name.contains("attn_q.")))
        || ty == GGUF_Q5_K)
        && name.starts_with("blk.")
        && std::env::var("VELOX_QWEN4_KEEP_Q8").map_or(true, |v| v != "1")
}

/// Whether hyper-connection matrix object `id` (from Q8_0 tensor `name`) is stored as FP8 rows: down
/// and up, not inject. `VELOX_QWEN4_HC_BF16=1` at import keeps them bf16.
fn hc_fp8(name: &str, id: &str, ty: u32) -> bool {
    ty == GGUF_Q8_0
        && name.contains("hc_")
        && !id.ends_with("_inject")
        && !id.ends_with("_inject.weight")
        && std::env::var("VELOX_QWEN4_HC_BF16").map_or(true, |v| v != "1")
}

/// bf16 words of an `[n, k]` matrix as FP8 rows.
fn bf16_to_fp8_rows(words: &[u8], n: usize, k: usize) -> Vec<u8> {
    let x: Vec<f32> = words
        .chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    crate::qwen3_5::hf::encode_fp8_rows(&x, n, k)
}

/// Blocks of a type [`as_bf16`] accepts, decoded to bf16 words.
fn to_bf16(ty: u32, blocks: &[u8]) -> Vec<u8> {
    if ty == GGUF_Q8_0 {
        q8_0_to_bf16(blocks)
    } else if ty == GGUF_Q6_K {
        let mut y = [0f32; 256];
        let mut out = Vec::with_capacity(blocks.len() / 210 * 512);
        for b in blocks.chunks_exact(210) {
            velox_core::ggml::decode_block(GgmlType::Q6K, b, &mut y);
            out.extend(y.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()));
        }
        out
    } else {
        q5_k_to_bf16(blocks)
    }
}
use crate::qwen4_exp::Shards;

fn werr(e: velox_weights::Error) -> Error {
    Error::Config(e.to_string())
}

/// Where an output object's bytes come from.
enum Src {
    /// Bytes of GGUF file `f` from this offset, unchanged.
    Raw { f: usize, at: u64 },
    /// Rows of `row_bytes` of file `f` at `at`: output row `i` is input row `rows[i]`.
    Rows {
        f: usize,
        at: u64,
        row_bytes: u64,
        rows: Vec<u32>,
    },
    /// Bytes computed here.
    Data(Vec<u8>),
    /// Bytes of the `--ple-artifact` pack from this payload offset (an NF4 shard as stored).
    Pack { at: u64 },
    /// PLE shard `shard` encoded as NF4 from `rows` BF16 rows of `row_dim` at `at` of file `f`.
    Ple {
        f: usize,
        at: u64,
        rows: usize,
        row_dim: usize,
        shard: usize,
    },
}

struct Out {
    entry: Map<String, Value>,
    bytes: u64,
    src: Src,
    offset: u64,
}

/// Summary of an import.
pub struct Qwen4ImportReport {
    /// (format, objects, bytes) of every object written.
    pub formats: Vec<(String, usize, u64)>,
    pub payload_bytes: u64,
    pub ple_shards: usize,
}

struct Builder<'a> {
    shards: &'a Shards,
    outs: Vec<Out>,
    bindings: Map<String, Value>,
    uses: Vec<Value>,
}

/// (container format, layout) of a GGUF tensor type as stored ([`as_bf16`] tensors as bf16).
fn format_names(name: &str, ty: u32) -> Result<(String, &'static str)> {
    if as_fp8(name, ty) {
        return Ok(("fp8_e4m3fn_row_bf16".into(), "row_scale_v1"));
    }
    if as_bf16(name, ty) {
        return Ok(("bf16".into(), "contiguous_le_v1"));
    }
    match ty {
        GGUF_F32 => Ok(("fp32".into(), "contiguous_le_v1")),
        GGUF_BF16 => Ok(("bf16".into(), "contiguous_le_v1")),
        id => GgmlType::from_gguf_id(id)
            .map(|g| (g.name().to_string(), "ggml_block_v1"))
            .ok_or_else(|| Error::Unsupported(format!("{name}: ggml type {id} is not supported"))),
    }
}

/// Bytes of a row of `k` values of GGUF type `ty` as the GGUF stores it.
fn src_row_bytes(name: &str, ty: u32, k: u64) -> Result<u64> {
    let bad = |bv: u64| Error::Config(format!("{name}: K = {k} is not a multiple of {bv}"));
    match ty {
        GGUF_F32 => Ok(4 * k),
        GGUF_F16 | GGUF_BF16 => Ok(2 * k),
        GGUF_Q5_K => {
            if !k.is_multiple_of(256) {
                return Err(bad(256));
            }
            Ok(k / 256 * Q5_K_BLOCK as u64)
        }
        id => {
            let g = GgmlType::from_gguf_id(id).ok_or_else(|| {
                Error::Unsupported(format!("{name}: ggml type {id} is not supported"))
            })?;
            if !k.is_multiple_of(g.block_values() as u64) {
                return Err(bad(g.block_values() as u64));
            }
            Ok(g.row_bytes(k as usize) as u64)
        }
    }
}

/// `[rows, k]` of a GGUF tensor (ggml dims innermost first); a 3-D `[k, rows, e]` tensor reads as
/// `[e * rows, k]` (the same bytes).
fn rows_k(t: &GgufTensor) -> Result<(u64, u64)> {
    match t.dims[..] {
        [k] => Ok((1, k)),
        [k, n] => Ok((n, k)),
        [k, n, e] => Ok((n * e, k)),
        _ => Err(Error::Config(format!("{}: dims {:?}", t.name, t.dims))),
    }
}

impl<'a> Builder<'a> {
    fn find(&self, name: &str) -> Result<(usize, &'a GgufTensor)> {
        self.shards
            .files
            .iter()
            .enumerate()
            .find_map(|(i, g)| g.tensor(name).map(|t| (i, t)))
            .ok_or_else(|| Error::Config(format!("GGUF has no tensor {name}")))
    }

    fn has(&self, name: &str) -> bool {
        self.find(name).is_ok()
    }

    fn read(&self, f: usize, at: u64, len: usize) -> Result<Vec<u8>> {
        let mut v = vec![0u8; len];
        self.shards.files[f].read_at(at, &mut v).map_err(werr)?;
        Ok(v)
    }

    fn push(&mut self, id: &str, entry: Map<String, Value>, bytes: u64, src: Src) -> String {
        let mut e = entry;
        e.insert("id".into(), id.into());
        self.outs.push(Out {
            entry: e,
            bytes,
            src,
            offset: 0,
        });
        id.to_string()
    }

    fn tensor_entry(shape: Value, format: &str, layout: &str) -> Map<String, Value> {
        let mut e = Map::new();
        e.insert("kind".into(), "tensor".into());
        e.insert("shape".into(), shape);
        e.insert("format".into(), format.into());
        e.insert("layout".into(), layout.into());
        e
    }

    /// Binds rows `r0 .. r0 + rows` of object `id` (`[n, k]`) as `binding`, with the activation
    /// policy of its format (A8 for GGML blocks, as llama.cpp runs them).
    fn bind(&mut self, binding: &str, id: &str, n: u64, k: u64, r0: u64, rows: u64, format: &str) {
        let b = if r0 == 0 && rows == n {
            json!({ "object": id })
        } else {
            json!({ "parts": [{ "object": id, "range": [r0 * k, (r0 + rows) * k] }] })
        };
        self.bindings.insert(binding.into(), b);
        if format.starts_with("ggml_") || format.starts_with("fp8_") {
            self.uses.push(json!({
                "parameter": binding, "input": "activation", "activation_policy": "AllowA8"
            }));
        }
    }

    /// Rows `rows` of GGUF tensor `name` (all when `None`) as object `id`, bound as `parts`:
    /// (binding, first row, rows) of the new object.
    fn matrix(
        &mut self,
        id: &str,
        name: &str,
        rows: Option<Vec<u32>>,
        parts: &[(&str, u64, u64)],
    ) -> Result<()> {
        let (f, t) = self.find(name)?;
        let (n_src, k) = rows_k(t)?;
        let rb = src_row_bytes(name, t.ggml_type, k)?;
        // Hyper-connection down / up rows as FP8 too (the fused HC kernels' weights); inject rows
        // stay bf16, as those kernels read them.
        let fp8 = as_fp8(name, t.ggml_type) || hc_fp8(name, id, t.ggml_type);
        let (format, layout) = if fp8 {
            ("fp8_e4m3fn_row_bf16".to_string(), "row_scale_v1")
        } else {
            format_names(name, t.ggml_type)?
        };
        if let Some(r) = &rows {
            if let Some(&bad) = r.iter().find(|&&x| u64::from(x) >= n_src) {
                return Err(Error::Config(format!("{name}: row {bad} of {n_src}")));
            }
        }
        let n = rows.as_ref().map_or(n_src, |r| r.len() as u64);
        let (bytes, src) = if as_bf16(name, t.ggml_type) {
            // Decoded to bf16 here (see as_bf16).
            let all = self.read(f, t.offset, (n_src * rb) as usize)?;
            let picked: Vec<u8> = match &rows {
                None => all,
                Some(r) => r
                    .iter()
                    .flat_map(|&x| {
                        let x = u64::from(x);
                        all[(x * rb) as usize..((x + 1) * rb) as usize].iter().copied()
                    })
                    .collect(),
            };
            let mut v = to_bf16(t.ggml_type, &picked);
            if fp8 {
                v = bf16_to_fp8_rows(&v, n as usize, k as usize);
            }
            (v.len() as u64, Src::Data(v))
        } else {
            let src = match rows {
                None => Src::Raw { f, at: t.offset },
                Some(r) => Src::Rows {
                    f,
                    at: t.offset,
                    row_bytes: rb,
                    rows: r,
                },
            };
            (n * rb, src)
        };
        let entry = Self::tensor_entry(json!([n, k]), &format, layout);
        let id = self.push(id, entry, bytes, src);
        for &(binding, r0, len) in parts {
            if r0 + len > n {
                return Err(Error::Config(format!(
                    "{binding}: rows {r0}+{len} past {name} [{n}]"
                )));
            }
            self.bind(binding, &id, n, k, r0, len, &format);
        }
        Ok(())
    }

    /// Columns `c0 .. c0 + cols` of GGUF matrix `name` (whole blocks) as object `id`, bound whole.
    fn matrix_cols(&mut self, id: &str, name: &str, c0: u64, cols: u64, binding: &str) -> Result<()> {
        let (f, t) = self.find(name)?;
        let (n, k) = rows_k(t)?;
        let rb = src_row_bytes(name, t.ggml_type, k)?;
        let mut raw = self.read(f, t.offset, (n * rb) as usize)?;
        let mut ty = t.ggml_type;
        if as_bf16(name, ty) {
            raw = to_bf16(ty, &raw);
            ty = GGUF_BF16;
        }
        let rb = raw.len() as u64 / n;
        let bv = match ty {
            GGUF_F32 | GGUF_F16 | GGUF_BF16 => 1,
            id => GgmlType::from_gguf_id(id).map_or(1, |g| g.block_values() as u64),
        };
        if c0 + cols > k || !c0.is_multiple_of(bv) || !cols.is_multiple_of(bv) {
            return Err(Error::Config(format!(
                "{name}: columns {c0}+{cols} of {k} are not whole blocks of {bv}"
            )));
        }
        let block = rb / (k / bv);
        let (b0, bn) = (c0 / bv * block, cols / bv * block);
        let mut v = Vec::with_capacity((n * bn) as usize);
        for r in 0..n {
            let at = (r * rb + b0) as usize;
            v.extend_from_slice(&raw[at..at + bn as usize]);
        }
        let fp8 = as_fp8(name, t.ggml_type);
        if fp8 {
            v = bf16_to_fp8_rows(&v, n as usize, cols as usize);
        }
        let (format, layout) = if fp8 {
            ("fp8_e4m3fn_row_bf16".to_string(), "row_scale_v1")
        } else {
            format_names(name, ty)?
        };
        let entry = Self::tensor_entry(json!([n, cols]), &format, layout);
        let bytes = v.len() as u64;
        let id = self.push(id, entry, bytes, Src::Data(v));
        self.bind(binding, &id, n, cols, 0, n, &format);
        Ok(())
    }

    /// A small GGUF tensor (F32, F16 or BF16) as f32 values, read flat.
    fn values(&self, name: &str) -> Result<Vec<f32>> {
        let (f, t) = self.find(name)?;
        let n: u64 = t.dims.iter().product();
        let width = match t.ggml_type {
            GGUF_F32 => 4,
            GGUF_F16 | GGUF_BF16 => 2,
            other => {
                return Err(Error::Unsupported(format!(
                    "{name}: small tensor of ggml type {other}"
                )))
            }
        };
        let raw = self.read(f, t.offset, (n * width) as usize)?;
        Ok(match t.ggml_type {
            GGUF_F32 => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            GGUF_F16 => raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            _ => raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
        })
    }

    /// `values` stored as an fp32 tensor of `shape`, bound as `binding`.
    fn vector(&mut self, binding: &str, id: &str, shape: Value, values: &[f32]) {
        let entry = Self::tensor_entry(shape, "fp32", "contiguous_le_v1");
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let len = bytes.len() as u64;
        let id = self.push(id, entry, len, Src::Data(bytes));
        self.bindings.insert(binding.into(), json!({ "object": id }));
    }

    /// A norm the GGUF stores as `1 + w`, bound as `w`.
    fn offset_norm(&mut self, binding: &str, name: &str, len: usize) -> Result<()> {
        let v: Vec<f32> = self.values(name)?.iter().map(|x| x - 1.0).collect();
        expect_len(name, v.len(), len)?;
        self.vector(binding, &format!("gguf/{name}"), json!([len]), &v);
        Ok(())
    }

    /// A `[channels][width]` convolution as `[width][channels]`, channel `o` from source channel
    /// `src(o)`.
    fn conv(
        &mut self,
        binding: &str,
        name: &str,
        channels: usize,
        width: usize,
        src: impl Fn(usize) -> usize,
    ) -> Result<()> {
        let v = self.values(name)?;
        expect_len(name, v.len(), channels * width)?;
        let t: Vec<f32> = (0..width * channels)
            .map(|i| v[src(i % channels) * width + i / channels])
            .collect();
        self.vector(binding, &format!("gguf/{name}"), json!([width, channels]), &t);
        Ok(())
    }

    /// One hyper-connection mixer: `g` is the GGUF prefix (`blk.3.hc_attn`, `output_hc`), `p` the
    /// binding prefix (`.../attention_hc`).
    fn hc(&mut self, c: &TextConfig, g: &str, p: &str, inject: bool) -> Result<()> {
        let q = c.qwen4.as_ref().expect("Qwen4 config");
        let (rank, streams, wide) = (q.hc_rank as u64, q.streams as u64, c.wide());
        let fused = format!("{g}_down_inject.weight");
        if self.has(&fused) {
            let (_, t) = self.find(&fused)?;
            let (n, _) = rows_k(t)?;
            if n != rank + streams {
                return Err(Error::Config(format!(
                    "{fused}: {n} rows, expected rank {rank} + streams {streams}"
                )));
            }
            self.matrix(
                &format!("gguf/{g}_down"),
                &fused,
                Some((0..rank as u32).collect()),
                &[(&format!("{p}/down"), 0, rank)],
            )?;
            if inject {
                self.matrix(
                    &format!("gguf/{g}_inject"),
                    &fused,
                    Some((rank as u32..(rank + streams) as u32).collect()),
                    &[(&format!("{p}/inject"), 0, streams)],
                )?;
            }
        } else {
            let down = format!("{g}_down.weight");
            self.matrix(&format!("gguf/{down}"), &down, None, &[(&format!("{p}/down"), 0, rank)])?;
            if inject {
                let inj = format!("{g}_inject.weight");
                self.matrix(
                    &format!("gguf/{inj}"),
                    &inj,
                    None,
                    &[(&format!("{p}/inject"), 0, streams)],
                )?;
            }
        }
        let up = format!("{g}_up.weight");
        self.matrix(&format!("gguf/{up}"), &up, None, &[(&format!("{p}/up"), 0, wide as u64)])?;
        self.offset_norm(&format!("{p}/norm"), &format!("{g}_norm.weight"), wide)
    }

    /// GDN layer `i` (GGUF block) under binding prefix `p`.
    fn gdn(&mut self, c: &TextConfig, i: usize, p: &dyn Fn(&str) -> String) -> Result<()> {
        let t = |s: &str| format!("blk.{i}.{s}");
        let (kh, per, hd) = (c.gdn_k_heads, c.gdn_v_heads / c.gdn_k_heads, c.gdn_v_dim);
        let grouped = tiled_of_grouped(kh, per);
        let qk = 2 * kh * c.gdn_k_dim;
        let (kd, qk64, v, qkv) = (
            (kh * c.gdn_k_dim) as u64,
            qk as u64,
            c.gdn_v() as u64,
            c.gdn_qkv() as u64,
        );
        // q | k rows unchanged, value rows back to grouped head order.
        let mut perm: Vec<u32> = (0..qk as u32).collect();
        for &h in &grouped {
            perm.extend((0..hd).map(|e| (qk + h * hd + e) as u32));
        }
        let qkv_parts = [
            (p("gdn/query"), 0, kd),
            (p("gdn/key"), kd, kd),
            (p("gdn/value"), qk64, v),
        ];
        if self.has(&t("attn_qkv_gate.weight")) {
            // One object: q | k | v (grouped) | z (tiled), so qkv and qkvz are single views.
            perm.extend((qkv as u32)..(qkv + v) as u32);
            let mut parts: Vec<(&str, u64, u64)> =
                qkv_parts.iter().map(|(b, r, n)| (b.as_str(), *r, *n)).collect();
            let z = p("gdn/z");
            parts.push((&z, qkv, v));
            self.matrix(&format!("gguf/{}", t("attn_qkv_gate")), &t("attn_qkv_gate.weight"), Some(perm), &parts)?;
        } else {
            let parts: Vec<(&str, u64, u64)> =
                qkv_parts.iter().map(|(b, r, n)| (b.as_str(), *r, *n)).collect();
            self.matrix(&format!("gguf/{}", t("attn_qkv")), &t("attn_qkv.weight"), Some(perm), &parts)?;
            self.matrix(&format!("gguf/{}", t("attn_gate")), &t("attn_gate.weight"), None, &[(&p("gdn/z"), 0, v)])?;
        }
        // a then b rows `[2 v_heads, hidden]`, both grouped, as one object.
        let nv = c.gdn_v_heads as u64;
        let heads: Vec<u32> = grouped.iter().map(|&h| h as u32).collect();
        if self.has(&t("ssm_beta_alpha.weight")) {
            // beta rows then alpha rows in the GGUF.
            let mut rows: Vec<u32> = heads.iter().map(|&h| nv as u32 + h).collect();
            rows.extend(heads.iter().copied());
            self.matrix(
                &format!("gguf/{}", t("ssm_ab")),
                &t("ssm_beta_alpha.weight"),
                Some(rows),
                &[(&p("gdn/a_projection"), 0, nv), (&p("gdn/b_projection"), nv, nv)],
            )?;
        } else {
            return Err(Error::Unsupported(format!(
                "layer {i}: separate ssm_alpha / ssm_beta (Flash-Next GGUFs) are not imported"
            )));
        }
        self.matrix(&format!("gguf/{}", t("ssm_out")), &t("ssm_out.weight"), None, &[(&p("gdn/output"), 0, c.hidden as u64)])?;
        let a = self.values(&t("ssm_a"))?;
        let dt = self.values(&t("ssm_dt.bias"))?;
        expect_len(&t("ssm_a"), a.len(), c.gdn_v_heads)?;
        expect_len(&t("ssm_dt.bias"), dt.len(), c.gdn_v_heads)?;
        if let Some(x) = a.iter().find(|x| x.is_nan() || **x >= 0.0) {
            return Err(Error::Config(format!("{}: A = {x} is not negative", t("ssm_a"))));
        }
        let a_log: Vec<f32> = grouped.iter().map(|&h| f64::from(-a[h]).ln() as f32).collect();
        let dt: Vec<f32> = grouped.iter().map(|&h| dt[h]).collect();
        self.vector(&p("gdn/a_log"), &format!("gguf/{}", t("a_log")), json!([c.gdn_v_heads]), &a_log);
        self.vector(&p("gdn/dt_bias"), &format!("gguf/{}", t("dt_bias")), json!([c.gdn_v_heads]), &dt);
        let src_ch = |o: usize| {
            if o < qk {
                o
            } else {
                let (h, e) = ((o - qk) / hd, (o - qk) % hd);
                qk + grouped[h] * hd + e
            }
        };
        self.conv(&p("gdn/convolution"), &t("ssm_conv1d.weight"), c.gdn_qkv(), c.conv_width, src_ch)?;
        let norm = self.values(&t("ssm_norm.weight"))?;
        expect_len(&t("ssm_norm.weight"), norm.len(), hd)?;
        self.vector(&p("gdn/norm"), &format!("gguf/{}", t("ssm_norm")), json!([hd]), &norm);
        Ok(())
    }

    /// QSA attention of GGUF block `i` under binding prefix `p`.
    fn qsa(&mut self, c: &TextConfig, i: usize, p: &dyn Fn(&str) -> String) -> Result<()> {
        let t = |s: &str| format!("blk.{i}.{s}");
        let qc = c.qwen4.as_ref().expect("Qwen4 config").qsa;
        // attn_q rows: head h's query at [2h d, (2h + 1) d), its gate right after.
        let (heads, d) = (c.heads, c.head_dim);
        let mut perm = Vec::with_capacity(2 * heads * d);
        for gate in 0..2 {
            for h in 0..heads {
                perm.extend((0..d).map(|e| ((2 * h + gate) * d + e) as u32));
            }
        }
        let (q, kv) = (c.q_dim() as u64, c.kv_dim() as u64);
        self.matrix(
            &format!("gguf/{}", t("attn_q")),
            &t("attn_q.weight"),
            Some(perm),
            &[(&p("attention/query"), 0, q), (&p("attention/output_gate"), q, q)],
        )?;
        self.matrix(&format!("gguf/{}", t("attn_k")), &t("attn_k.weight"), None, &[(&p("attention/key"), 0, kv)])?;
        self.matrix(&format!("gguf/{}", t("attn_v")), &t("attn_v.weight"), None, &[(&p("attention/value"), 0, kv)])?;
        self.matrix(
            &format!("gguf/{}", t("attn_output")),
            &t("attn_output.weight"),
            None,
            &[(&p("attention/output"), 0, c.hidden as u64)],
        )?;
        self.matrix(
            &format!("gguf/{}", t("indexer.k_proj")),
            &t("indexer.k_proj.weight"),
            None,
            &[(&p("attention/index_key"), 0, qc.dim as u64)],
        )?;
        self.matrix(
            &format!("gguf/{}", t("indexer.q_proj")),
            &t("indexer.q_proj.weight"),
            None,
            &[(&p("attention/index_query"), 0, (qc.heads * qc.dim) as u64)],
        )?;
        self.offset_norm(&p("attention/query_norm"), &t("attn_q_norm.weight"), d)?;
        self.offset_norm(&p("attention/key_norm"), &t("attn_k_norm.weight"), d)?;
        self.offset_norm(&p("attention/index_key_norm"), &t("indexer.k_norm.weight"), qc.dim)?;
        self.offset_norm(&p("attention/index_query_norm"), &t("indexer.q_norm.weight"), qc.dim)
    }

    /// The PLE block of GGUF block `i`.
    fn ple(&mut self, c: &TextConfig, i: usize, p: &dyn Fn(&str) -> String) -> Result<()> {
        let t = |s: &str| format!("blk.{i}.{s}");
        let pc = c.qwen4.as_ref().and_then(|q| q.ple).expect("PLE config");
        let wide = c.wide();
        self.matrix(&format!("gguf/{}", t("ple_key")), &t("ple_key.weight"), None, &[(&p("ple/key"), 0, wide as u64)])?;
        self.matrix(
            &format!("gguf/{}", t("ple_value")),
            &t("ple_value.weight"),
            None,
            &[(&p("ple/value"), 0, c.hidden as u64)],
        )?;
        self.offset_norm(&p("ple/norm_key"), &t("ple_norm_key.weight"), wide)?;
        self.offset_norm(&p("ple/norm_query"), &t("ple_norm_query.weight"), wide)?;
        self.offset_norm(&p("ple/norm_conv"), &t("ple_norm_conv.weight"), wide)?;
        self.conv(&p("ple/convolution"), &t("ple_conv1d.weight"), wide, pc.conv_width, |o| o)
    }

    /// The MoE FFN of GGUF block `i`.
    fn moe(&mut self, c: &TextConfig, i: usize, p: &dyn Fn(&str) -> String) -> Result<()> {
        let t = |s: &str| format!("blk.{i}.{s}");
        let m = *c.moe().ok_or_else(|| Error::Config("Qwen4 without MoE".into()))?;
        let (e, h) = (m.experts as u64, c.hidden as u64);
        // Router rows then the shared expert's score row, one object: bf16 when every value is
        // a bf16 (the checkpoint's own precision; llama.cpp widens routers to f32), half the
        // bytes the decode step reads per layer; fp32 otherwise.
        let router = self.values(&t("ffn_gate_inp.weight"))?;
        let shared = self.values(&t("ffn_gate_inp_shexp.weight"))?;
        expect_len(&t("ffn_gate_inp.weight"), router.len(), (e * h) as usize)?;
        expect_len(&t("ffn_gate_inp_shexp.weight"), shared.len(), h as usize)?;
        let mut rs = router;
        rs.extend(shared);
        let exact = rs.iter().all(|&v| bf16_to_f32(f32_to_bf16(v)).to_bits() == v.to_bits());
        let (format, bytes): (&str, Vec<u8>) = if exact {
            ("bf16", rs.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect())
        } else {
            ("fp32", rs.iter().flat_map(|v| v.to_le_bytes()).collect())
        };
        let entry = Self::tensor_entry(json!([e + 1, h]), format, "contiguous_le_v1");
        let len = bytes.len() as u64;
        let id = self.push(&format!("gguf/{}", t("router")), entry, len, Src::Data(bytes));
        self.bind(&p("moe/router"), &id, e + 1, h, 0, e, format);
        self.bind(&p("moe/shared_score"), &id, e + 1, h, e, 1, format);
        // Routed experts: one object per role, bound per expert.
        for (role, name, rows, k) in [
            ("gate", "ffn_gate_exps", m.intermediate as u64, h),
            ("up", "ffn_up_exps", m.intermediate as u64, h),
            ("down", "ffn_down_exps", h, m.intermediate as u64),
        ] {
            let full = t(&format!("{name}.weight"));
            let (f, tt) = self.find(&full)?;
            if tt.dims[..] != [k, rows, e] {
                return Err(Error::Config(format!(
                    "{full}: dims {:?}, expected [{k}, {rows}, {e}]",
                    tt.dims
                )));
            }
            if tt.ggml_type == GGUF_Q5_K {
                return Err(Error::Unsupported(format!("{full}: Q5_K experts")));
            }
            let rb = src_row_bytes(&full, tt.ggml_type, k)?;
            let (format, layout) = format_names(&full, tt.ggml_type)?;
            let entry = Self::tensor_entry(json!([e * rows, k]), &format, layout);
            let id = self.push(&format!("gguf/{}", t(name)), entry, e * rows * rb, Src::Raw { f, at: tt.offset });
            for x in 0..e {
                let b = p(&format!("moe/experts/{x}/{role}"));
                self.bindings.insert(
                    b,
                    json!({ "parts": [{ "object": id, "range": [x * rows * k, (x + 1) * rows * k] }] }),
                );
            }
        }
        let si = m.shared_intermediate as u64;
        self.matrix(&format!("gguf/{}", t("ffn_gate_shexp")), &t("ffn_gate_shexp.weight"), None, &[(&p("moe/shared/gate"), 0, si)])?;
        self.matrix(&format!("gguf/{}", t("ffn_up_shexp")), &t("ffn_up_shexp.weight"), None, &[(&p("moe/shared/up"), 0, si)])?;
        self.matrix(&format!("gguf/{}", t("ffn_down_shexp")), &t("ffn_down_shexp.weight"), None, &[(&p("moe/shared/down"), 0, h)])
    }

    /// One decoder layer: GGUF block `i` under binding prefix `p`.
    fn layer(&mut self, c: &TextConfig, i: usize, kind: LayerKind, p: &dyn Fn(&str) -> String, ple: bool) -> Result<()> {
        self.hc(c, &format!("blk.{i}.hc_attn"), &p("attention_hc"), true)?;
        self.hc(c, &format!("blk.{i}.hc_ffn"), &p("moe_hc"), true)?;
        match kind {
            LayerKind::Gdn => self.gdn(c, i, p)?,
            LayerKind::FullAttention => self.qsa(c, i, p)?,
        }
        if ple {
            self.ple(c, i, p)?;
        }
        self.moe(c, i, p)
    }
}

fn expect_len(what: &str, got: usize, want: usize) -> Result<()> {
    if got != want {
        return Err(Error::Config(format!("{what}: {got} values, config implies {want}")));
    }
    Ok(())
}

/// Grouped position of each value head: `grouped[g * per + j] = j * k_heads + g` (its tiled index).
fn tiled_of_grouped(k_heads: usize, per: usize) -> Vec<usize> {
    (0..k_heads * per).map(|h| (h % per) * k_heads + h / per).collect()
}

/// The E4M3FN value of scale byte `s < 127`.
fn e4m3(s: usize) -> f64 {
    let e = s >> 3;
    if e != 0 {
        (8 + (s & 7)) as f64 * f64::powi(2.0, e as i32 - 10)
    } else {
        (s & 7) as f64 * f64::powi(2.0, -9)
    }
}

/// Bytes of one NF4 row of `row_dim` values (codes, then one scale byte per 16), rows per 4 KiB
/// page, and the bytes of a shard of `rows` rows (its pages, then its f32 divisor).
fn ple_geometry(rows: usize, row_dim: usize) -> (usize, usize, usize) {
    let row_bytes = row_dim / 2 + row_dim / 16;
    let per_page = 4096 / row_bytes;
    (row_bytes, per_page, rows.div_ceil(per_page) * 4096 + 4)
}

/// Encodes `rows` BF16 rows of `row_dim` (`src`, little-endian words) as one
/// `nf4_g16_e4m3fn` / `row_paged_g16_4k_v1` shard: the shard's divisor puts its largest value at
/// E4M3's largest scale (448); each group of 16 takes the scale byte (the nearest to its absmax,
/// or the next one up) and the codes whose decoded values (the exact LUT the kernels read) have
/// the least squared error.
pub fn encode_ple_shard(src: &[u8], rows: usize, row_dim: usize, threads: usize) -> Result<Vec<u8>> {
    if src.len() != rows * row_dim * 2 || !row_dim.is_multiple_of(16) {
        return Err(Error::Shape(format!("PLE shard: {} bytes for [{rows}, {row_dim}] bf16", src.len())));
    }
    let word = |i: usize| bf16_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]));
    let absmax = (0..rows * row_dim).map(|i| word(i).abs()).fold(0f32, f32::max);
    if !absmax.is_finite() {
        return Err(Error::Shape("PLE shard holds a non-finite value".into()));
    }
    let divisor = if absmax > 0.0 { 448.0 / absmax } else { 1.0 };
    let lut = nf4_lut(divisor)?;
    let scales: Vec<f64> = (0..NF4_SCALES).map(e4m3).collect();
    let (row_bytes, per_page, shard_bytes) = ple_geometry(rows, row_dim);
    let pages = rows.div_ceil(per_page);
    let mut out = vec![0u8; shard_bytes];
    out[pages * 4096..].copy_from_slice(&divisor.to_le_bytes());
    let per_thread = pages.div_ceil(threads.max(1)).max(1);
    let groups = row_dim / 16;
    let encode_page = |page: usize, dst: &mut [u8]| {
        let mut vals = [0f32; 16];
        for slot in 0..per_page {
            let r = page * per_page + slot;
            if r >= rows {
                break;
            }
            let row = &mut dst[slot * row_bytes..(slot + 1) * row_bytes];
            for g in 0..groups {
                for (j, v) in vals.iter_mut().enumerate() {
                    *v = word(r * row_dim + g * 16 + j);
                }
                let m = vals.iter().fold(0f32, |a, v| a.max(v.abs()));
                let target = f64::from(m) * f64::from(divisor);
                let s0 = scales.partition_point(|&s| s < target).min(NF4_SCALES - 1);
                let near = if s0 > 0 && target - scales[s0 - 1] < scales[s0] - target { s0 - 1 } else { s0 };
                let mut best = (f64::INFINITY, 0usize, [0u8; 16]);
                for s in [near, (near + 1).min(NF4_SCALES - 1)] {
                    let l = &lut[s * 16..s * 16 + 16];
                    let mut codes = [0u8; 16];
                    let mut err = 0f64;
                    for (j, &x) in vals.iter().enumerate() {
                        let i = l.partition_point(|&v| v < x).min(15);
                        let c = if i > 0 && (x - l[i - 1]).abs() <= (l[i] - x).abs() { i - 1 } else { i };
                        codes[j] = c as u8;
                        let d = f64::from(x - l[c]);
                        err += d * d;
                    }
                    if err < best.0 {
                        best = (err, s, codes);
                    }
                }
                let (_, s, codes) = best;
                for j in (0..16).step_by(2) {
                    row[g * 8 + j / 2] = codes[j] | (codes[j + 1] << 4);
                }
                row[row_dim / 2 + g] = s as u8;
            }
        }
    };
    std::thread::scope(|scope| {
        for (ti, chunk) in out[..pages * 4096].chunks_mut(per_thread * 4096).enumerate() {
            let encode_page = &encode_page;
            scope.spawn(move || {
                for (pi, dst) in chunk.chunks_mut(4096).enumerate() {
                    encode_page(ti * per_thread + pi, dst);
                }
            });
        }
    });
    Ok(out)
}

/// `{% generation %}` / `{% endgeneration %}` (Hugging Face's assistant-mask markers, which
/// render nothing) removed: velox's template engine does not know them.
fn strip_generation_tags(t: &str) -> String {
    let mut out = String::with_capacity(t.len());
    let mut rest = t;
    while let Some(i) = rest.find("{%") {
        let Some(j) = rest[i..].find("%}") else { break };
        let inner = rest[i + 2..i + j].trim_matches(|ch: char| ch == '-' || ch.is_whitespace());
        out.push_str(&rest[..i]);
        if inner != "generation" && inner != "endgeneration" {
            out.push_str(&rest[i..i + j + 2]);
        }
        rest = &rest[i + j + 2..];
    }
    out.push_str(rest);
    out
}

/// The text config in velox's (ninfer's) terms from the checkpoint's `config.json` and the GGUF.
fn text_config(hf_dir: &Path, g: &velox_weights::gguf::Gguf, table_rows: u64, row_dim: u64) -> Result<Value> {
    let p = hf_dir.join("config.json");
    let raw = std::fs::read(&p).map_err(|e| Error::Config(format!("{}: {e}", p.display())))?;
    let hf: Value = serde_json::from_slice(&raw).map_err(|e| Error::Config(format!("{}: {e}", p.display())))?;
    let mut tc = hf
        .get("text_config")
        .cloned()
        .unwrap_or(hf.clone())
        .as_object()
        .cloned()
        .ok_or_else(|| Error::Config("config.json: no text_config".into()))?;
    let meta_arr = |k: &str| -> Vec<u64> {
        g.metadata
            .get(&format!("qwen4exp.{k}"))
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_u64).collect())
            .unwrap_or_default()
    };
    let ple_layers = meta_arr("ple.layers");
    let parts = tc.get("split_ngram_parts").and_then(Value::as_u64).unwrap_or(0);
    if parts == 0 || !table_rows.is_multiple_of(parts) {
        return Err(Error::Config(format!(
            "PLE table of {table_rows} rows does not split into split_ngram_parts = {parts} shards"
        )));
    }
    let ngram = tc.get("ngram_size").and_then(Value::as_u64).unwrap_or(0);
    tc.insert("architectures".into(), json!(["Qwen4MoeForCausalLM"]));
    // ninfer's conventions: 0-based PLE layer ids, the shard shape, the conv dilation.
    tc.insert("ple_layer_ids".into(), json!(ple_layers));
    tc.insert("ple_shard_shape".into(), json!([table_rows / parts, row_dim]));
    tc.insert("ple_conv_dilation".into(), json!(ngram));
    tc.insert("velox_gdn_value_heads".into(), "tiled".into());
    Ok(Value::Object(tc))
}

/// Checks the GGUF's hyperparameters against the config.
fn check_geometry(g: &velox_weights::gguf::Gguf, c: &TextConfig) -> Result<()> {
    let arch = g.metadata.get("general.architecture").and_then(Value::as_str);
    if arch != Some("qwen4exp") {
        return Err(Error::Unsupported(format!("GGUF architecture {arch:?}, expected \"qwen4exp\"")));
    }
    let q = c.qwen4.as_ref().ok_or_else(|| Error::Config("not a Qwen4 config".into()))?;
    let m = c.moe().ok_or_else(|| Error::Config("Qwen4 without MoE".into()))?;
    let nextn = g.meta_u64("qwen4exp.nextn_predict_layers").unwrap_or(0) as usize;
    let want = [
        ("qwen4exp.block_count", c.layers.len() + nextn),
        ("qwen4exp.embedding_length", c.hidden),
        ("qwen4exp.attention.head_count", c.heads),
        ("qwen4exp.attention.head_count_kv", c.kv_heads),
        ("qwen4exp.attention.key_length", c.head_dim),
        ("qwen4exp.ssm.group_count", c.gdn_k_heads),
        ("qwen4exp.ssm.time_step_rank", c.gdn_v_heads),
        ("qwen4exp.ssm.state_size", c.gdn_k_dim),
        ("qwen4exp.ssm.inner_size", c.gdn_v()),
        ("qwen4exp.ssm.conv_kernel", c.conv_width),
        ("qwen4exp.expert_count", m.experts),
        ("qwen4exp.expert_used_count", m.top_k),
        ("qwen4exp.expert_feed_forward_length", m.intermediate),
        ("qwen4exp.expert_shared_feed_forward_length", m.shared_intermediate),
        ("qwen4exp.hyper_connection.count", q.streams),
        ("qwen4exp.hyper_connection.low_rank", q.hc_rank),
        ("qwen4exp.attention.indexer.head_count", q.qsa.heads),
        ("qwen4exp.attention.indexer.key_length", q.qsa.dim),
        ("qwen4exp.attention.indexer.top_k", q.qsa.budget),
    ];
    for (key, v) in want {
        if g.meta_u64(key) != Some(v as u64) {
            return Err(Error::Config(format!(
                "GGUF {key} = {:?}, the config implies {v}",
                g.metadata.get(key)
            )));
        }
    }
    if let Some(p) = q.ple {
        let eos = g.meta_u64("qwen4exp.ple.eos_token_id");
        if eos != Some(u64::from(p.eos)) || g.meta_u64("qwen4exp.ple.ngram_size") != Some(p.ngram as u64) {
            return Err(Error::Config(format!(
                "GGUF PLE eos {eos:?} / n-gram size differ from the config ({p:?})"
            )));
        }
    }
    Ok(())
}

/// The NF4 shards of a Qwen4 n-gram (PLE) table pack (`velox extract --match
/// 'text/layers/*/ple/table'`): the shards' (payload offset, bytes), rows per shard, row width.
fn ple_pack(pack: &Artifact) -> Result<(Vec<(u64, u64)>, u64, u64)> {
    let bindings = pack.directory["bindings"].as_object().into_iter().flatten();
    let tables: Vec<&Value> = bindings.filter(|(k, _)| k.ends_with("/ple/table")).map(|(_, v)| v).collect();
    let [table] = tables[..] else {
        return Err(Error::Config(format!("--ple-artifact holds {} PLE tables, want 1", tables.len())));
    };
    let mut shards = Vec::new();
    let mut geometry = None;
    for p in table["parts"].as_array().into_iter().flatten() {
        let id = p["object"].as_str().unwrap_or_default();
        let o = pack.object(id).ok_or_else(|| Error::Config(format!("PLE pack: no object {id}")))?;
        let velox_weights::ObjectKind::Tensor { shape, format, layout } = &o.kind else {
            return Err(Error::Config(format!("PLE pack: {id} is not a tensor")));
        };
        if format != "nf4_g16_e4m3fn" || layout != "row_paged_g16_4k_v1" || shape.len() != 2 {
            return Err(Error::Config(format!("PLE pack: {id} is {format} / {layout} {shape:?}")));
        }
        if *geometry.get_or_insert((shape[0], shape[1])) != (shape[0], shape[1]) {
            return Err(Error::Config("PLE pack: shards of different shapes".into()));
        }
        shards.push((o.offset, o.bytes));
    }
    let (rows, row_dim) = geometry.ok_or_else(|| Error::Config("PLE pack: empty table".into()))?;
    Ok((shards, rows, row_dim))
}

/// The GGUF's files when the PLE table comes from a pack: the first, and the siblings present (the
/// table's own file may be absent).
fn shards_without_table(first: &Path) -> Result<Shards> {
    match Shards::open(first) {
        Ok(s) => Ok(s),
        Err(_) => Ok(Shards { files: vec![velox_weights::gguf::Gguf::open(first).map_err(werr)?] }),
    }
}

/// Writes `out` from the GGUF (`gguf`: its first file; the PLE table is its second) and the
/// checkpoint directory `hf_dir`. With `ple`, the PLE table's NF4 shards are copied from that pack
/// (`velox extract`) instead of encoded from the GGUF's BF16 table, whose file may then be absent.
/// `progress` gets a line per written gigabyte.
pub fn import(
    gguf: &Path,
    hf_dir: &Path,
    out: &Path,
    threads: usize,
    ple: Option<&Path>,
    progress: &mut dyn FnMut(&str),
) -> Result<Qwen4ImportReport> {
    let pack = ple.map(Artifact::open).transpose().map_err(werr)?;
    let shards = if pack.is_some() { shards_without_table(gguf)? } else { Shards::open(gguf)? };
    let g = shards.first();
    // The PLE table: the GGUF's BF16 tensor, or the pack's NF4 shards.
    let packed = pack.as_ref().map(ple_pack).transpose()?;
    let (table, row_dim, table_rows) = match &packed {
        Some((s, rows, row_dim)) => (None, *row_dim, rows * s.len() as u64),
        None => {
            let b = Builder { shards: &shards, outs: Vec::new(), bindings: Map::new(), uses: Vec::new() };
            let (f, t) = b.find("per_layer_token_embd.weight")?;
            if t.ggml_type != GGUF_BF16 {
                return Err(Error::Unsupported(format!(
                    "PLE table of ggml type {} (the BF16 table is imported)",
                    t.ggml_type
                )));
            }
            let [row_dim, table_rows] = t.dims[..] else {
                return Err(Error::Config("per_layer_token_embd is not a matrix".into()));
            };
            (Some((f, t.offset)), row_dim, table_rows)
        }
    };
    let cfg_json = text_config(hf_dir, g, table_rows, row_dim)?;
    let c = TextConfig::from_json(&cfg_json)?;
    check_geometry(g, &c)?;
    let q = c.qwen4.ok_or_else(|| Error::Config("not a Qwen4 config".into()))?;
    let pc = q.ple.ok_or_else(|| Error::Config("Qwen4 config without PLE".into()))?;

    let mut b = Builder { shards: &shards, outs: Vec::new(), bindings: Map::new(), uses: Vec::new() };
    let vocab = c.vocab as u64;
    b.matrix("gguf/token_embd.weight", "token_embd.weight", None, &[("text/token_embedding", 0, vocab)])?;
    b.matrix("gguf/output.weight", "output.weight", None, &[("text/output_head", 0, vocab)])?;
    b.hc(&c, "output_hc", "text/final_hc", false)?;
    for (i, kind) in c.layers.clone().into_iter().enumerate() {
        let p = |s: &str| format!("text/layers/{i}/{s}");
        b.layer(&c, i, kind, &p, pc.layer == i)?;
        progress(&format!("layer {}/{}", i + 1, c.layers.len()));
    }
    // The MTP block (`blk.{layers}`): stem, one QSA layer, its final mixer.
    let l = c.layers.len();
    let mtp = b.has(&format!("blk.{l}.nextn.eh_proj.weight"));
    if mtp {
        let t = |s: &str| format!("blk.{l}.{s}");
        let h = c.hidden as u64;
        b.matrix_cols("gguf/mtp/fc_embedding", &t("nextn.eh_proj.weight"), 0, h, "mtp/fc_embedding")?;
        b.matrix_cols("gguf/mtp/fc_hidden", &t("nextn.eh_proj.weight"), h, h, "mtp/fc_hidden")?;
        b.offset_norm("mtp/pre_fc_embedding_norm", &t("nextn.enorm.weight"), c.hidden)?;
        b.offset_norm("mtp/pre_fc_hidden_norm", &t("nextn.hnorm.weight"), c.wide())?;
        b.hc(&c, &t("nextn.hc_head"), "mtp/final_hc", false)?;
        let p = |s: &str| format!("mtp/layers/0/{s}");
        b.layer(&c, l, LayerKind::FullAttention, &p, false)?;
    }
    // The PLE table: NF4 shards, encoded while writing.
    let shard_rows = pc.shard_rows;
    let (_, _, shard_bytes) = ple_geometry(shard_rows, pc.row_dim);
    let mut parts = Vec::with_capacity(pc.shards);
    if let Some((s, rows, _)) = &packed {
        if s.len() != pc.shards || *rows != shard_rows as u64 || s.iter().any(|x| x.1 != shard_bytes as u64) {
            return Err(Error::Config(format!(
                "--ple-artifact: {} shards of {rows} rows, the config wants {} of {shard_rows} ({shard_bytes} bytes)",
                s.len(),
                pc.shards
            )));
        }
    }
    for s in 0..pc.shards {
        let entry = Builder::tensor_entry(
            json!([shard_rows, pc.row_dim]),
            "nf4_g16_e4m3fn",
            "row_paged_g16_4k_v1",
        );
        let src = match (&packed, table) {
            (Some((shards, ..)), _) => Src::Pack { at: shards[s].0 },
            (None, Some((f, at))) => Src::Ple {
                f,
                at: at + (s * shard_rows * pc.row_dim * 2) as u64,
                rows: shard_rows,
                row_dim: pc.row_dim,
                shard: s,
            },
            (None, None) => unreachable!("a PLE table from the GGUF or a pack"),
        };
        let id = b.push(&format!("ple/table/{s:03}"), entry, shard_bytes as u64, src);
        parts.push(json!({ "object": id, "range": [0, shard_rows * pc.row_dim] }));
    }
    b.bindings
        .insert(format!("text/layers/{}/ple/table", pc.layer), json!({ "parts": parts }));
    // Hash controls: 3 multipliers, the heads' vocabulary sizes, then their row offsets (i64).
    let meta_arr = |k: &str| -> Result<Vec<u64>> {
        g.metadata
            .get(&format!("qwen4exp.{k}"))
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_u64).collect())
            .ok_or_else(|| Error::Config(format!("GGUF has no qwen4exp.{k}")))
    };
    let (mult, vocab_sizes, offsets) = (
        meta_arr("ple.layer_multipliers")?,
        meta_arr("ple.head_vocab_sizes")?,
        meta_arr("ple.head_offsets")?,
    );
    let heads = pc.heads();
    if mult.len() != 3 || vocab_sizes.len() != heads || offsets.len() != heads {
        return Err(Error::Config(format!(
            "PLE hash constants: {} multipliers, {} vocabularies, {} offsets for {heads} heads",
            mult.len(),
            vocab_sizes.len(),
            offsets.len()
        )));
    }
    let ctl: Vec<u8> = mult
        .iter()
        .chain(&vocab_sizes)
        .chain(&offsets)
        .flat_map(|w| w.to_le_bytes())
        .collect();

    // Resources (text).
    let mut resources = Map::new();
    let read = |name: &str| -> Result<Vec<u8>> {
        let p = hf_dir.join(name);
        std::fs::read(&p).map_err(|e| Error::Config(format!("{}: {e}", p.display())))
    };
    let template = String::from_utf8(read("chat_template.jinja")?)
        .map_err(|e| Error::Config(format!("chat_template.jinja: {e}")))?;
    let mut res: Vec<(String, Vec<u8>)> = vec![
        ("tokenizer.json".into(), read("tokenizer.json")?),
        ("generation_config.json".into(), read("generation_config.json")?),
        ("chat_template.jinja".into(), strip_generation_tags(&template).into_bytes()),
    ];
    if let Ok(tc) = read("tokenizer_config.json") {
        res.push(("tokenizer_config.json".into(), tc));
    }
    res.push(("ple_hash_controls".into(), ctl));
    for (role, bytes) in res {
        let mut e = Map::new();
        e.insert("kind".into(), "resource".into());
        e.insert("encoding".into(), "raw_bytes_v1".into());
        let len = bytes.len() as u64;
        let id = b.push(&format!("resource/text/{role}"), e, len, Src::Data(bytes));
        resources.insert(role, id.into());
    }

    let Builder { mut outs, bindings, uses, .. } = b;
    // Layout: objects back to back on 256-byte boundaries.
    let mut at = 0u64;
    let mut objects = Vec::with_capacity(outs.len());
    for o in &mut outs {
        o.offset = at;
        let mut e = o.entry.clone();
        e.insert("offset".into(), at.into());
        e.insert("bytes".into(), o.bytes.into());
        objects.push(Value::Object(e));
        at = (at + o.bytes).div_ceil(256) * 256;
    }
    let payload = outs.last().map_or(0, |o| o.offset + o.bytes);

    let mut formats: Vec<(String, usize, u64)> = Vec::new();
    for o in &outs {
        let f = o.entry.get("format").and_then(Value::as_str).unwrap_or("resource").to_string();
        match formats.iter_mut().find(|x| x.0 == f) {
            Some(x) => {
                x.1 += 1;
                x.2 += o.bytes;
            }
            None => formats.push((f, 1, o.bytes)),
        }
    }
    formats.sort_by_key(|x| std::cmp::Reverse(x.2));

    let file_name = |p: &Path| p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
    let name = g
        .metadata
        .get("general.name")
        .and_then(Value::as_str)
        .map_or_else(|| file_name(gguf), str::to_string);
    let mut components = Map::new();
    components.insert("text".into(), json!({ "config": cfg_json, "resources": resources }));
    let mut dir = Map::new();
    dir.insert("components".into(), Value::Object(components));
    dir.insert("objects".into(), Value::Array(objects));
    dir.insert("bindings".into(), Value::Object(bindings));
    dir.insert("uses".into(), Value::Array(uses));
    dir.insert("metadata".into(), json!({ "name": name }));
    dir.insert(
        "provenance".into(),
        json!({
            "converter": "velox import-qwen4-gguf",
            "gguf": {
                "file": file_name(gguf),
                "name": g.metadata.get("general.name"),
                "file_type": g.metadata.get("general.file_type"),
            },
            "hf_dir": file_name(hf_dir),
            "ple_table": if pack.is_some() {
                "nf4_g16_e4m3fn from a --ple-artifact pack"
            } else {
                "nf4_g16_e4m3fn from the GGUF's BF16 table"
            },
            "mtp": mtp,
        }),
    );
    dir.insert("velox".into(), json!({ "format_version": 1, "source_container": "gguf" }));

    // The NF4 shard being written, encoded once.
    let mut ple_cache: Option<(usize, Vec<u8>)> = None;
    let mut next_report = 1u64 << 30;
    let files = &shards.files;
    let mut fill = |at: u64, buf: &mut [u8]| -> velox_weights::Result<()> {
        buf.fill(0);
        let end = at + buf.len() as u64;
        let first = outs.partition_point(|o| o.offset + o.bytes <= at);
        for o in &outs[first..] {
            if o.offset >= end {
                break;
            }
            let (lo, hi) = (at.max(o.offset), end.min(o.offset + o.bytes));
            let dst = &mut buf[(lo - at) as usize..(hi - at) as usize];
            let rel = lo - o.offset;
            match &o.src {
                Src::Raw { f, at: off } => files[*f].read_at(off + rel, dst)?,
                Src::Data(v) => dst.copy_from_slice(&v[rel as usize..rel as usize + dst.len()]),
                Src::Pack { at: off } => {
                    pack.as_ref().expect("a PLE pack").read_range(off + rel, dst)?
                }
                Src::Rows { f, at: base, row_bytes, rows } => {
                    let mut done = 0;
                    while done < dst.len() {
                        let p = rel + done as u64;
                        let (r, col) = (p / row_bytes, p % row_bytes);
                        let n = ((row_bytes - col) as usize).min(dst.len() - done);
                        let src = base + u64::from(rows[r as usize]) * row_bytes + col;
                        files[*f].read_at(src, &mut dst[done..done + n])?;
                        done += n;
                    }
                }
                Src::Ple { f, at: off, rows, row_dim, shard } => {
                    if ple_cache.as_ref().map(|c| c.0) != Some(*shard) {
                        let mut raw = vec![0u8; rows * row_dim * 2];
                        files[*f].read_at(*off, &mut raw)?;
                        let enc = encode_ple_shard(&raw, *rows, *row_dim, threads)
                            .map_err(|e| velox_weights::Error::Format(e.to_string()))?;
                        ple_cache = Some((*shard, enc));
                    }
                    let enc = &ple_cache.as_ref().expect("encoded shard").1;
                    dst.copy_from_slice(&enc[rel as usize..rel as usize + dst.len()]);
                }
            }
        }
        if end >= next_report {
            progress(&format!("{:.1} / {:.1} GB", end as f64 / 1e9, payload as f64 / 1e9));
            next_report += 1 << 30;
        }
        Ok(())
    };
    velox_weights::write_container(
        out,
        dir,
        Container::VeloxV1,
        velox_weights::DEFAULT_PART_LIMIT,
        velox_weights::new_artifact_id(),
        payload,
        &mut fill,
    )
    .map_err(werr)?;
    // The written artifact must pass the reader's structural checks.
    Artifact::open(out).map_err(werr)?;
    Ok(Qwen4ImportReport { formats, payload_bytes: payload, ple_shards: pc.shards })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_tags_are_removed_and_nothing_else() {
        let t = "a{%- generation -%}b{{ x }}{% endgeneration %}c{% if y %}d{% endif %}";
        assert_eq!(strip_generation_tags(t), "ab{{ x }}c{% if y %}d{% endif %}");
    }

    #[test]
    fn nf4_shard_round_trips_within_the_format() {
        // 3 rows of 32 values: a ramp, zeros, and one large value.
        let (rows, dim) = (3usize, 32usize);
        let mut vals = vec![0f32; rows * dim];
        for (i, v) in vals[..dim].iter_mut().enumerate() {
            *v = (i as f32 - 16.0) / 16.0;
        }
        vals[2 * dim + 5] = 3.0;
        let src: Vec<u8> = vals
            .iter()
            .flat_map(|&v| velox_core::format::f32_to_bf16(v).to_le_bytes())
            .collect();
        let enc = encode_ple_shard(&src, rows, dim, 2).unwrap();
        let (row_bytes, _, shard_bytes) = ple_geometry(rows, dim);
        assert_eq!(enc.len(), shard_bytes);
        let divisor = f32::from_le_bytes(enc[4096..4100].try_into().unwrap());
        let lut = nf4_lut(divisor).unwrap();
        let decode = |r: usize, i: usize| {
            let row = &enc[r * row_bytes..(r + 1) * row_bytes];
            let code = (row[i / 2] >> (4 * (i & 1))) & 15;
            let s = row[dim / 2 + i / 16].min(126) as usize;
            lut[s * 16 + code as usize]
        };
        // The largest value decodes exactly (it sets the scale), zeros stay zero.
        assert_eq!(decode(2, 5), 3.0);
        assert_eq!(decode(1, 7), 0.0);
        // The ramp decodes within NF4's resolution (largest code gap 0.30 of the group scale).
        for i in 0..dim {
            assert!((decode(0, i) - vals[i]).abs() < 0.16, "{i}: {} vs {}", decode(0, i), vals[i]);
        }
    }
}
