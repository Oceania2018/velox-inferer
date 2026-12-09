//! Loads Qwen4-Exp weights straight from llama.cpp GGUF shards (docs/qwen4_exp.md#gguf-mapping).
//!
//! Matrices keep their GGML blocks; only whole rows move, to undo llama.cpp's tiled GDN value
//! heads and interleaved query/gate rows exactly as the Qwen3.5 import does. Routed experts become
//! per-expert records `[gate | up | down]` in system RAM the device reads directly; the PLE table
//! stays in the file.

use std::path::{Path, PathBuf};

use velox_core::format::{bf16_to_f32, f16_to_f32, f32_to_bf16};
use velox_core::ggml::GgmlType;
use velox_core::{ActPolicy, Backend, Error, ExpertMatrix, Result, WeightFormat, WeightView};
use velox_weights::gguf::{Gguf, GgufTensor};

use super::config::{LayerKind, Qwen4Config};
use super::ple::PleTable;
use crate::experts::ExpertRecords;

fn werr(e: velox_weights::Error) -> Error {
    Error::Config(e.to_string())
}

/// A stored matrix `[rows, k]` and the activation rounding its use permits.
pub struct Mat<B: Backend> {
    pub buf: B::Buffer,
    pub format: WeightFormat,
    pub rows: usize,
    pub k: usize,
    pub act: ActPolicy,
}

impl<B: Backend> Mat<B> {
    pub fn view(&self) -> WeightView<'_, B::Buffer> {
        WeightView::full(&self.buf, self.format, self.rows, self.k).with_act(self.act)
    }
}

/// A hyper-connection mixer: the per-stream norm, the low-rank gate and (except the head's) the
/// injection logits. `down` and `inject` hold the source weights times `1 / streams`.
pub struct HcWeights<B: Backend> {
    pub norm: B::Buffer,
    pub down: Mat<B>,
    pub up: Mat<B>,
    pub inject: Option<Mat<B>>,
}

pub struct GdnWeights<B: Backend> {
    /// q | k | v rows, value heads grouped.
    pub qkv: Mat<B>,
    /// Tiled value heads.
    pub z: Mat<B>,
    /// a rows then b rows `[2 v_heads, hidden]`, grouped.
    pub ab: Mat<B>,
    /// `[width, channels]`, value channels grouped.
    pub conv: B::Buffer,
    pub a_log: B::Buffer,
    pub dt_bias: B::Buffer,
    pub norm: B::Buffer,
    /// Tiled value-head columns.
    pub out: Mat<B>,
}

pub struct QsaWeights<B: Backend> {
    /// Query rows then gate rows `[2 q_dim, hidden]`.
    pub q: Mat<B>,
    pub k: Mat<B>,
    pub v: Mat<B>,
    pub o: Mat<B>,
    pub q_norm: B::Buffer,
    pub k_norm: B::Buffer,
    pub index_q: Mat<B>,
    pub index_k: Mat<B>,
    pub index_q_norm: B::Buffer,
    pub index_k_norm: B::Buffer,
}

pub enum Mixer<B: Backend> {
    Gdn(GdnWeights<B>),
    Qsa(QsaWeights<B>),
}

pub struct MoeWeights<B: Backend> {
    /// Router rows then the shared expert's gate row `[experts + 1, hidden]`.
    pub router: Mat<B>,
    pub experts: ExpertRecords<B>,
    pub shared_gate: Mat<B>,
    pub shared_up: Mat<B>,
    pub shared_down: Mat<B>,
}

pub struct PleWeights<B: Backend> {
    pub key: Mat<B>,
    pub value: Mat<B>,
    pub norm_key: B::Buffer,
    pub norm_query: B::Buffer,
    pub norm_conv: B::Buffer,
    /// `[width, streams * hidden]`.
    pub conv: B::Buffer,
}

pub struct Layer<B: Backend> {
    pub hc_attn: HcWeights<B>,
    pub mixer: Mixer<B>,
    pub hc_ffn: HcWeights<B>,
    pub moe: MoeWeights<B>,
    pub ple: Option<PleWeights<B>>,
}

pub struct Qwen4Weights<B: Backend> {
    /// In system RAM: one row per token.
    pub embedding: Mat<B>,
    pub output: Mat<B>,
    pub hc_head: HcWeights<B>,
    pub layers: Vec<Layer<B>>,
    pub ple_table: Option<PleTable>,
    /// Bytes on the device, and in system RAM (expert records, the embedding).
    pub device_bytes: usize,
    pub host_bytes: usize,
}

impl<B: Backend> Qwen4Weights<B> {
    /// The largest expert record of any layer: the slot size of a shared pool.
    /// Every layer's routed experts, for [`crate::experts::ExpertCache::update`].
    pub fn expert_records(&self) -> Vec<&ExpertRecords<B>> {
        self.layers.iter().map(|l| &l.moe.experts).collect()
    }

    pub fn max_record_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.moe.experts.record_bytes)
            .max()
            .unwrap_or(16)
    }
}

/// The GGUF shards of one model, tensors looked up across all of them.
pub struct Shards {
    pub files: Vec<Gguf>,
}

impl Shards {
    /// Opens `first` and, for a split GGUF (`split.count`), its siblings named
    /// `...-0000i-of-0000n.gguf` next to it.
    pub fn open(first: &Path) -> Result<Self> {
        let g = Gguf::open(first).map_err(werr)?;
        let count = g.meta_u64("split.count").unwrap_or(1) as usize;
        let mut files = vec![g];
        if count > 1 {
            let name = first
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| Error::Config(format!("{}: bad file name", first.display())))?;
            let tag = format!("-00001-of-{count:05}.gguf");
            let stem = name.strip_suffix(&tag).ok_or_else(|| {
                Error::Config(format!(
                    "{name}: split GGUF of {count} shards should end in {tag}"
                ))
            })?;
            for i in 2..=count {
                let p: PathBuf = first.with_file_name(format!("{stem}-{i:05}-of-{count:05}.gguf"));
                files.push(Gguf::open(&p).map_err(werr)?);
            }
        }
        Ok(Shards { files })
    }

    /// Adds the tensors of another GGUF (a sidecar such as an MTP head).
    pub fn add(&mut self, path: &Path) -> Result<()> {
        self.files.push(Gguf::open(path).map_err(werr)?);
        Ok(())
    }

    pub fn first(&self) -> &Gguf {
        &self.files[0]
    }

    pub fn tensor(&self, name: &str) -> Result<(&Gguf, &GgufTensor)> {
        self.files
            .iter()
            .find_map(|g| g.tensor(name).map(|t| (g, t)))
            .ok_or_else(|| Error::Config(format!("GGUF has no tensor {name}")))
    }
}

/// GGUF type ids handled outside [`GgmlType`].
const GGUF_F32: u32 = 0;
const GGUF_F16: u32 = 1;
const GGUF_Q8_0: u32 = 8;
const GGUF_Q4_K: u32 = 12;
/// Q5_K has no kernels: its matrices are decoded to bf16 at load ([`Raw::decode_q5_k`]).
const GGUF_Q5_K: u32 = 13;
const GGUF_Q6_K: u32 = 14;
const GGUF_BF16: u32 = 30;
const Q5_K_BLOCK: usize = 176;

/// Bytes of one row of `k` values of GGUF type `ty`.
fn row_bytes_of(name: &str, ty: u32, k: usize) -> Result<usize> {
    match ty {
        GGUF_F32 => Ok(4 * k),
        GGUF_F16 | GGUF_BF16 => Ok(2 * k),
        GGUF_Q5_K if k.is_multiple_of(256) => Ok(k / 256 * Q5_K_BLOCK),
        id => {
            let g = GgmlType::from_gguf_id(id).ok_or_else(|| {
                Error::Unsupported(format!("{name}: ggml type {id} is not supported"))
            })?;
            WeightFormat::Ggml(g).check_shape(1, k)?;
            Ok(g.row_bytes(k))
        }
    }
}

/// Values per block of GGUF type `ty` (1 for the plain float types).
fn block_values_of(ty: u32) -> usize {
    match ty {
        GGUF_F32 | GGUF_F16 | GGUF_BF16 => 1,
        GGUF_Q5_K => 256,
        id => GgmlType::from_gguf_id(id).map_or(1, |g| g.block_values()),
    }
}

/// `h * 2^-shift` as f16 bits (round to nearest even) and whether that is exact. Normal results
/// are always exact; only a result in the subnormal range can lose low mantissa bits.
fn f16_scaled_pow2(h: u16, shift: u16) -> (u16, bool) {
    let exp = (h >> 10) & 0x1f;
    if h & 0x7fff == 0 || exp == 0x1f {
        return (h, true);
    }
    if exp > shift {
        return (h - (shift << 10), true);
    }
    // Subnormal result: a multiple of 2^-24. The f32 product is exact.
    let v = f16_to_f32(h).abs() * (-f32::from(shift)).exp2();
    let k = (v * 16_777_216.0).round_ties_even();
    let sign = h & 0x8000;
    (sign | k as u16, k / 16_777_216.0 == v)
}

/// A GGUF tensor's rows as stored: `n` rows of `k` values of type `ty`.
struct Raw {
    name: String,
    ty: u32,
    bytes: Vec<u8>,
    n: usize,
    k: usize,
}

impl Raw {
    fn row_bytes(&self) -> usize {
        self.bytes.len() / self.n.max(1)
    }

    /// Rows `start..start + count`.
    fn rows(&self, start: usize, count: usize) -> Result<Raw> {
        if start + count > self.n {
            return Err(Error::Config(format!(
                "{}: rows {start}+{count} of {}",
                self.name, self.n
            )));
        }
        let rb = self.row_bytes();
        Ok(Raw {
            name: format!("{}[{start}..{}]", self.name, start + count),
            ty: self.ty,
            bytes: self.bytes[start * rb..(start + count) * rb].to_vec(),
            n: count,
            k: self.k,
        })
    }

    /// Columns `start..start + count` of every row (block-aligned: whole blocks move).
    fn cols(&self, start: usize, count: usize) -> Result<Raw> {
        let bv = block_values_of(self.ty);
        if start + count > self.k || !start.is_multiple_of(bv) || !count.is_multiple_of(bv) {
            return Err(Error::Config(format!(
                "{}: columns {start}+{count} of {} are not whole blocks of {bv}",
                self.name, self.k
            )));
        }
        let rb = self.row_bytes();
        let block_bytes = rb / (self.k / bv);
        let (b0, bn) = (start / bv * block_bytes, count / bv * block_bytes);
        let mut bytes = Vec::with_capacity(self.n * bn);
        for r in 0..self.n {
            bytes.extend_from_slice(&self.bytes[r * rb + b0..r * rb + b0 + bn]);
        }
        Ok(Raw {
            name: format!("{}[:, {start}..{}]", self.name, start + count),
            ty: self.ty,
            bytes,
            n: self.n,
            k: count,
        })
    }

    /// Q5_K rows as bf16 (ggml's `dequantize_row_q5_K` in f32, then rounded): velox has no Q5_K
    /// kernels. Other types are returned unchanged.
    fn decode_q5_k(self) -> Raw {
        if self.ty != GGUF_Q5_K {
            return self;
        }
        let scale_min = |j: usize, q: &[u8]| -> (u8, u8) {
            if j < 4 {
                (q[j] & 63, q[j + 4] & 63)
            } else {
                (
                    (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4),
                    (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
                )
            }
        };
        let mut out = Vec::with_capacity(self.n * self.k * 2);
        for blk in self.bytes.chunks_exact(Q5_K_BLOCK) {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let (scales, qh, qs) = (&blk[4..16], &blk[16..48], &blk[48..176]);
            let (mut u1, mut u2) = (1u8, 2u8);
            for (j, ql) in qs.chunks_exact(32).enumerate() {
                let (sc1, m1) = scale_min(2 * j, scales);
                let (sc2, m2) = scale_min(2 * j + 1, scales);
                let (d1, m1) = (d * f32::from(sc1), dmin * f32::from(m1));
                let (d2, m2) = (d * f32::from(sc2), dmin * f32::from(m2));
                for l in 0..32 {
                    let hi = if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
                    let v = d1 * (f32::from(ql[l] & 0xf) + hi) - m1;
                    out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                for l in 0..32 {
                    let hi = if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
                    let v = d2 * (f32::from(ql[l] >> 4) + hi) - m2;
                    out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        Raw {
            ty: GGUF_BF16,
            bytes: out,
            ..self
        }
    }

    /// Every value times `2^-shift`, exactly: bf16 values directly, block types through their
    /// f16 scales (Q8_0's d, Q4_K's d and dmin, Q6_K's d).
    fn scale_pow2(mut self, shift: u16) -> Result<Raw> {
        let err = |what: &str| {
            Error::Unsupported(format!(
                "{}: scaling by 2^-{shift} is not exact ({what})",
                self.name
            ))
        };
        // (block bytes, offsets of the f16 scales in a block)
        let (block, at): (usize, &[usize]) = match self.ty {
            GGUF_BF16 => {
                for c in self.bytes.chunks_exact_mut(2) {
                    let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    c.copy_from_slice(&f32_to_bf16(v * (-f32::from(shift)).exp2()).to_le_bytes());
                }
                return Ok(self);
            }
            GGUF_Q8_0 => (34, &[0]),
            GGUF_Q4_K => (144, &[0, 2]),
            GGUF_Q6_K => (210, &[208]),
            GGUF_Q5_K => return self.decode_q5_k().scale_pow2(shift),
            other => return Err(err(&format!("ggml type {other}"))),
        };
        // Blocks whose scale lands in f16's subnormal range round it; such a block's values are
        // all below ~6e-5 * 127, so the change is a few 1e-8 at most. Reported, not refused.
        let mut rounded = 0usize;
        let mut scaled = self.bytes.clone();
        for blk in scaled.chunks_exact_mut(block) {
            for &o in at {
                let h = u16::from_le_bytes([blk[o], blk[o + 1]]);
                let (s, exact) = f16_scaled_pow2(h, shift);
                rounded += usize::from(!exact);
                blk[o..o + 2].copy_from_slice(&s.to_le_bytes());
            }
        }
        if rounded > 0 {
            eprintln!(
                "{}: 1/{} fold rounded {rounded} of {} block scales (subnormal)",
                self.name,
                1u32 << shift,
                scaled.len() / block * at.len()
            );
        }
        self.bytes = scaled;
        Ok(self)
    }
}

/// Format and bytes per row of `k` values of a GGUF tensor type.
fn format_of(t: &GgufTensor, k: usize) -> Result<(WeightFormat, usize)> {
    match t.ggml_type {
        0 => Ok((WeightFormat::F32, 4 * k)),
        30 => Ok((WeightFormat::Bf16, 2 * k)),
        id => {
            let g = GgmlType::from_gguf_id(id).ok_or_else(|| {
                Error::Unsupported(format!("{}: ggml type {id} is not supported", t.name))
            })?;
            let f = WeightFormat::Ggml(g);
            f.check_shape(1, k)?;
            Ok((f, g.row_bytes(k)))
        }
    }
}

/// Grouped position of each value head: `grouped[g * per + j] = j * k_heads + g` (its tiled index).
fn tiled_of_grouped(k_heads: usize, per: usize) -> Vec<usize> {
    (0..k_heads * per)
        .map(|h| (h % per) * k_heads + h / per)
        .collect()
}

struct Loader<'a, B: Backend> {
    b: &'a B,
    shards: &'a Shards,
    device_bytes: usize,
    host_bytes: usize,
}

impl<B: Backend> Loader<'_, B> {
    fn read(&self, name: &str) -> Result<(&GgufTensor, Vec<u8>, usize, usize)> {
        let (g, t) = self.shards.tensor(name)?;
        let (k, n) = match t.dims[..] {
            [k] => (k as usize, 1),
            [k, n] => (k as usize, n as usize),
            _ => {
                return Err(Error::Config(format!(
                    "{name}: {:?} is not a matrix",
                    t.dims
                )))
            }
        };
        let row = row_bytes_of(name, t.ggml_type, k)?;
        let mut bytes = vec![0u8; n * row];
        g.read_at(t.offset, &mut bytes).map_err(werr)?;
        Ok((t, bytes, n, k))
    }

    fn raw(&self, name: &str) -> Result<Raw> {
        let (t, bytes, n, k) = self.read(name)?;
        Ok(Raw {
            name: name.to_string(),
            ty: t.ggml_type,
            bytes,
            n,
            k,
        })
    }

    fn has(&self, name: &str) -> bool {
        self.shards.tensor(name).is_ok()
    }

    fn upload(&mut self, bytes: &[u8]) -> Result<B::Buffer> {
        self.device_bytes += bytes.len();
        self.b.upload_bytes(bytes)
    }

    /// A GGUF matrix `[n, k]` with rows permuted by `perm` (identity when `None`).
    fn matrix(&mut self, name: &str, perm: Option<&[usize]>) -> Result<Mat<B>> {
        let raw = self.raw(name)?;
        self.mat(raw, perm)
    }

    /// `raw` on the device (Q5_K decoded to bf16), rows permuted by `perm`.
    fn mat(&mut self, raw: Raw, perm: Option<&[usize]>) -> Result<Mat<B>> {
        let Raw {
            name,
            ty,
            bytes,
            n,
            k,
        } = raw.decode_q5_k();
        let format = match ty {
            GGUF_F32 => WeightFormat::F32,
            GGUF_BF16 => WeightFormat::Bf16,
            id => WeightFormat::Ggml(GgmlType::from_gguf_id(id).ok_or_else(|| {
                Error::Unsupported(format!("{name}: ggml type {id} is not supported"))
            })?),
        };
        let row = bytes.len() / n.max(1);
        let bytes = match perm {
            None => bytes,
            Some(p) => {
                if p.len() != n {
                    return Err(Error::Config(format!("{name}: permutation of {}", p.len())));
                }
                p.iter()
                    .flat_map(|&r| bytes[r * row..(r + 1) * row].iter().copied())
                    .collect()
            }
        };
        let act = match format {
            WeightFormat::Ggml(_) => ActPolicy::AllowA8,
            _ => ActPolicy::A16Only,
        };
        Ok(Mat {
            buf: self.upload(&bytes)?,
            format,
            rows: n,
            k,
            act,
        })
    }

    /// A small tensor as f32 values (F32, F16 or BF16), read flat.
    fn values(&self, name: &str) -> Result<Vec<f32>> {
        let (t, bytes, ..) = self.read(name)?;
        Ok(match t.ggml_type {
            0 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            1 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            30 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            other => {
                return Err(Error::Unsupported(format!(
                    "{name}: small tensor of ggml type {other}"
                )))
            }
        })
    }

    fn vector(&mut self, name: &str, len: usize) -> Result<B::Buffer> {
        let v = self.values(name)?;
        expect_len(name, v.len(), len)?;
        self.device_bytes += 4 * len;
        self.b.upload(&v)
    }

    /// `[channels][width]` as `[width][channels]`, channel `o` taken from source channel
    /// `src(o)`.
    fn conv(
        &mut self,
        name: &str,
        channels: usize,
        width: usize,
        src: impl Fn(usize) -> usize,
    ) -> Result<B::Buffer> {
        let v = self.values(name)?;
        expect_len(name, v.len(), channels * width)?;
        let t: Vec<f32> = (0..width * channels)
            .map(|i| v[src(i % channels) * width + i / channels])
            .collect();
        self.device_bytes += 4 * t.len();
        self.b.upload(&t)
    }

    fn hc(&mut self, prefix: &str, c: &Qwen4Config, inject: bool) -> Result<HcWeights<B>> {
        if !c.streams.is_power_of_two() {
            return Err(Error::Unsupported(format!(
                "{} residual streams (the 1/streams fold needs a power of two)",
                c.streams
            )));
        }
        let shift = c.streams.trailing_zeros() as u16;
        let fused = format!("{prefix}_down_inject.weight");
        // Qwen4-35B-A3B GGUFs store down and inject as one `[rank + streams, wide]` matrix
        // (llama.cpp's shared-input merge: down rows, then inject rows).
        let (down, inj) = if self.has(&fused) {
            let both = self.raw(&fused)?;
            if both.n != c.hc_rank + c.streams {
                return Err(Error::Config(format!(
                    "{fused}: {} rows, expected rank {} + streams {}",
                    both.n, c.hc_rank, c.streams
                )));
            }
            let inj = inject
                .then(|| both.rows(c.hc_rank, c.streams))
                .transpose()?;
            (both.rows(0, c.hc_rank)?, inj)
        } else {
            let inj = inject
                .then(|| self.raw(&format!("{prefix}_inject.weight")))
                .transpose()?;
            (self.raw(&format!("{prefix}_down.weight"))?, inj)
        };
        let down = self.mat(down.scale_pow2(shift)?, None)?;
        let inject = match inj {
            Some(r) => Some(self.mat(r.scale_pow2(shift)?, None)?),
            None => None,
        };
        Ok(HcWeights {
            norm: self.vector(&format!("{prefix}_norm.weight"), c.wide())?,
            down,
            up: self.matrix(&format!("{prefix}_up.weight"), None)?,
            inject,
        })
    }

    fn gdn(&mut self, i: usize, c: &Qwen4Config) -> Result<GdnWeights<B>> {
        let t = |s: &str| format!("blk.{i}.{s}");
        let (kh, per, hd) = (c.gdn_k_heads, c.gdn_v_heads / c.gdn_k_heads, c.gdn_v_dim);
        let grouped = tiled_of_grouped(kh, per);
        let qk = c.gdn_qk();
        // q | k rows unchanged, value rows back to grouped head order.
        let mut perm: Vec<usize> = (0..qk).collect();
        for &h in &grouped {
            perm.extend((0..hd).map(|e| qk + h * hd + e));
        }
        // Qwen4-35B-A3B GGUFs merge qkv | gate and beta | alpha by rows (llama.cpp's
        // shared-input merge on linear-attention layers); Flash-Next's store them apart.
        let (qkv_raw, z_raw) = if self.has(&t("attn_qkv_gate.weight")) {
            let both = self.raw(&t("attn_qkv_gate.weight"))?;
            if both.n != c.gdn_qkv() + c.gdn_v() {
                return Err(Error::Config(format!(
                    "layer {i}: attn_qkv_gate has {} rows, expected {}",
                    both.n,
                    c.gdn_qkv() + c.gdn_v()
                )));
            }
            (both.rows(0, c.gdn_qkv())?, both.rows(c.gdn_qkv(), c.gdn_v())?)
        } else {
            (self.raw(&t("attn_qkv.weight"))?, self.raw(&t("attn_gate.weight"))?)
        };
        let qkv = self.mat(qkv_raw, Some(&perm))?;
        let z = self.mat(z_raw, None)?;
        let (alpha, beta) = if self.has(&t("ssm_beta_alpha.weight")) {
            let both = self.raw(&t("ssm_beta_alpha.weight"))?;
            if both.n != 2 * c.gdn_v_heads {
                return Err(Error::Config(format!(
                    "layer {i}: ssm_beta_alpha has {} rows, expected {}",
                    both.n,
                    2 * c.gdn_v_heads
                )));
            }
            (both.rows(c.gdn_v_heads, c.gdn_v_heads)?, both.rows(0, c.gdn_v_heads)?)
        } else {
            (self.raw(&t("ssm_alpha.weight"))?, self.raw(&t("ssm_beta.weight"))?)
        };
        // a and b in one [2 v_heads, hidden] parent, both grouped.
        let ab = {
            let (alpha, beta) = (alpha.decode_q5_k(), beta.decode_q5_k());
            if (alpha.ty, alpha.n, alpha.k) != (beta.ty, beta.n, beta.k)
                || alpha.n != c.gdn_v_heads
            {
                return Err(Error::Config(format!(
                    "layer {i}: ssm_alpha / ssm_beta differ"
                )));
            }
            let row = alpha.row_bytes();
            let mut bytes = Vec::with_capacity(alpha.bytes.len() * 2);
            for src in [&alpha.bytes, &beta.bytes] {
                for &h in &grouped {
                    bytes.extend_from_slice(&src[h * row..(h + 1) * row]);
                }
            }
            let merged = Raw {
                name: t("ssm_ab"),
                ty: alpha.ty,
                bytes,
                n: 2 * alpha.n,
                k: alpha.k,
            };
            let mut m = self.mat(merged, None)?;
            m.act = ActPolicy::A16Only;
            m
        };
        let a = self.values(&t("ssm_a"))?;
        let dt = self.values(&t("ssm_dt.bias"))?;
        expect_len(&t("ssm_a"), a.len(), c.gdn_v_heads)?;
        expect_len(&t("ssm_dt.bias"), dt.len(), c.gdn_v_heads)?;
        if let Some(x) = a.iter().find(|x| x.is_nan() || **x >= 0.0) {
            return Err(Error::Config(format!(
                "{}: A = {x} is not negative",
                t("ssm_a")
            )));
        }
        // ssm_a = -exp(A_log).
        let a_log: Vec<f32> = grouped
            .iter()
            .map(|&h| f64::from(-a[h]).ln() as f32)
            .collect();
        let dt: Vec<f32> = grouped.iter().map(|&h| dt[h]).collect();
        self.device_bytes += 8 * c.gdn_v_heads;
        let src_ch = |o: usize| {
            if o < qk {
                o
            } else {
                let (h, e) = ((o - qk) / hd, (o - qk) % hd);
                qk + grouped[h] * hd + e
            }
        };
        Ok(GdnWeights {
            qkv,
            z,
            ab,
            conv: self.conv(&t("ssm_conv1d.weight"), c.gdn_qkv(), c.conv_width, src_ch)?,
            a_log: self.b.upload(&a_log)?,
            dt_bias: self.b.upload(&dt)?,
            norm: self.vector(&t("ssm_norm.weight"), hd)?,
            out: self.matrix(&t("ssm_out.weight"), None)?,
        })
    }

    fn qsa(&mut self, i: usize, c: &Qwen4Config) -> Result<QsaWeights<B>> {
        let t = |s: &str| format!("blk.{i}.{s}");
        // attn_q rows: head h's query at [2h d, (2h + 1) d), its gate right after.
        let (heads, d) = (c.heads, c.head_dim);
        let mut perm = Vec::with_capacity(2 * heads * d);
        for gate in 0..2 {
            for h in 0..heads {
                perm.extend((0..d).map(|e| (2 * h + gate) * d + e));
            }
        }
        Ok(QsaWeights {
            q: self.matrix(&t("attn_q.weight"), Some(&perm))?,
            k: self.matrix(&t("attn_k.weight"), None)?,
            v: self.matrix(&t("attn_v.weight"), None)?,
            o: self.matrix(&t("attn_output.weight"), None)?,
            q_norm: self.vector(&t("attn_q_norm.weight"), d)?,
            k_norm: self.vector(&t("attn_k_norm.weight"), d)?,
            index_q: self.matrix(&t("indexer.q_proj.weight"), None)?,
            index_k: self.matrix(&t("indexer.k_proj.weight"), None)?,
            index_q_norm: self.vector(&t("indexer.q_norm.weight"), c.qsa_dim)?,
            index_k_norm: self.vector(&t("indexer.k_norm.weight"), c.qsa_dim)?,
        })
    }

    /// A layer's routed experts as `[gate | up | down]` records in system RAM, read straight
    /// from the file into place.
    fn experts(&mut self, i: usize, c: &Qwen4Config) -> Result<ExpertRecords<B>> {
        let (e, w, h) = (c.experts, c.expert_width, c.hidden);
        let part =
            |name: &str, rows: usize, k: usize| -> Result<(&Gguf, u64, WeightFormat, usize)> {
                let (g, t) = self.shards.tensor(&format!("blk.{i}.{name}.weight"))?;
                if t.dims[..] != [k as u64, rows as u64, e as u64] {
                    return Err(Error::Config(format!(
                        "blk.{i}.{name}: dims {:?}, expected [{k}, {rows}, {e}]",
                        t.dims
                    )));
                }
                let (f, row) = format_of(t, k)?;
                Ok((g, t.offset, f, rows * row))
            };
        let gate = part("ffn_gate_exps", w, h)?;
        let up = part("ffn_up_exps", w, h)?;
        let down = part("ffn_down_exps", h, w)?;
        if gate.2 != up.2 {
            return Err(Error::Unsupported(format!(
                "layer {i}: gate and up experts in different formats"
            )));
        }
        let record_bytes = (gate.3 + up.3 + down.3).div_ceil(16) * 16;
        let offsets = [0, gate.3, gate.3 + up.3];
        let fill = |bytes: &mut [u8]| -> Result<()> {
            for x in 0..e {
                let rec = &mut bytes[x * record_bytes..(x + 1) * record_bytes];
                for (p, &off) in [&gate, &up, &down].into_iter().zip(&offsets) {
                    p.0.read_at(p.1 + (x * p.3) as u64, &mut rec[off..off + p.3])
                        .map_err(werr)?;
                }
            }
            Ok(())
        };
        let mut records = self.b.alloc_host(e * record_bytes / 4)?;
        match self.b.host_bytes_mut(&mut records) {
            // Read straight into the pinned records.
            Some(bytes) => fill(bytes)?,
            // A backend without such memory (the CPU oracle): assemble, then store.
            None => {
                let mut v = vec![0u8; e * record_bytes];
                fill(&mut v)?;
                records = self.b.upload_bytes_host(&v)?;
            }
        }
        self.host_bytes += e * record_bytes;
        let m = |format, offset, rows, k| ExpertMatrix {
            format,
            offset,
            rows,
            k,
        };
        Ok(ExpertRecords {
            records,
            record_bytes,
            gate: m(gate.2, 0, w, h),
            up: m(up.2, offsets[1], w, h),
            down: m(down.2, offsets[2], h, w),
            on_device: false,
            act: ActPolicy::AllowA8,
            down_act: ActPolicy::AllowA8,
        })
    }

    fn moe(&mut self, i: usize, c: &Qwen4Config) -> Result<MoeWeights<B>> {
        let t = |s: &str| format!("blk.{i}.{s}");
        // Router rows, then the shared expert's gate as one more row.
        let router = {
            let (tr, mut r, n, k) = self.read(&t("ffn_gate_inp.weight"))?;
            let (ts, s, _, ks) = self.read(&t("ffn_gate_inp_shexp.weight"))?;
            if tr.ggml_type != ts.ggml_type || k != ks || n != c.experts {
                return Err(Error::Config(format!(
                    "layer {i}: router [{n}, {k}] and shared gate [{ks}] differ"
                )));
            }
            let (format, _) = format_of(tr, k)?;
            r.extend_from_slice(&s);
            Mat {
                buf: self.upload(&r)?,
                format,
                rows: n + 1,
                k,
                act: ActPolicy::A16Only,
            }
        };
        Ok(MoeWeights {
            router,
            experts: self.experts(i, c)?,
            shared_gate: self.matrix(&t("ffn_gate_shexp.weight"), None)?,
            shared_up: self.matrix(&t("ffn_up_shexp.weight"), None)?,
            shared_down: self.matrix(&t("ffn_down_shexp.weight"), None)?,
        })
    }

    fn ple(&mut self, i: usize, c: &Qwen4Config) -> Result<PleWeights<B>> {
        let t = |s: &str| format!("blk.{i}.{s}");
        let wide = c.wide();
        let width = c.ple.as_ref().map_or(4, |p| p.conv_width);
        Ok(PleWeights {
            key: self.matrix(&t("ple_key.weight"), None)?,
            value: self.matrix(&t("ple_value.weight"), None)?,
            norm_key: self.vector(&t("ple_norm_key.weight"), wide)?,
            norm_query: self.vector(&t("ple_norm_query.weight"), wide)?,
            norm_conv: self.vector(&t("ple_norm_conv.weight"), wide)?,
            conv: self.conv(&t("ple_conv1d.weight"), wide, width, |o| o)?,
        })
    }
}

fn expect_len(what: &str, got: usize, want: usize) -> Result<()> {
    if got != want {
        return Err(Error::Config(format!(
            "{what}: {got} values, config implies {want}"
        )));
    }
    Ok(())
}

/// The MTP head (`blk.{layers}`, `blk.{layers}.nextn.*`): one QSA layer fed by
/// `fc_e(norm(embed(x))) + fc_h(norm(h_s))` per residual stream, its own head mixer.
pub struct MtpWeights<B: Backend> {
    pub fc_e: Mat<B>,
    pub fc_h: Mat<B>,
    pub enorm: B::Buffer,
    /// Per stream `[streams * hidden]`.
    pub hnorm: B::Buffer,
    pub hc_attn: HcWeights<B>,
    pub attn: QsaWeights<B>,
    pub hc_ffn: HcWeights<B>,
    pub moe: MoeWeights<B>,
    pub hc_head: HcWeights<B>,
}

/// Loads the MTP head from `shards` (the model's, or a sidecar added to them), when present.
pub fn load_mtp<B: Backend>(
    b: &B,
    shards: &Shards,
    c: &Qwen4Config,
) -> Result<Option<MtpWeights<B>>> {
    let i = c.layers.len();
    let t = |s: &str| format!("blk.{i}.{s}");
    let mut l = Loader {
        b,
        shards,
        device_bytes: 0,
        host_bytes: 0,
    };
    // Qwen4-35B-A3B GGUFs store eh_proj = [fc_e | fc_h] along the input (`[2 hidden]` columns).
    let (fc_e, fc_h) = if l.has(&t("nextn.fc_e.weight")) {
        (
            l.matrix(&t("nextn.fc_e.weight"), None)?,
            l.matrix(&t("nextn.fc_h.weight"), None)?,
        )
    } else if l.has(&t("nextn.eh_proj.weight")) {
        let eh = l.raw(&t("nextn.eh_proj.weight"))?.decode_q5_k();
        if eh.k != 2 * c.hidden {
            return Err(Error::Config(format!(
                "nextn.eh_proj: {} inputs, expected 2 x hidden {}",
                eh.k, c.hidden
            )));
        }
        let (e, h) = (eh.cols(0, c.hidden)?, eh.cols(c.hidden, c.hidden)?);
        (l.mat(e, None)?, l.mat(h, None)?)
    } else {
        return Ok(None);
    };
    Ok(Some(MtpWeights {
        fc_e,
        fc_h,
        enorm: l.vector(&t("nextn.enorm.weight"), c.hidden)?,
        hnorm: l.vector(&t("nextn.hnorm.weight"), c.wide())?,
        hc_attn: l.hc(&t("hc_attn"), c, true)?,
        attn: l.qsa(i, c)?,
        hc_ffn: l.hc(&t("hc_ffn"), c, true)?,
        moe: l.moe(i, c)?,
        hc_head: l.hc(&t("nextn.hc_head"), c, false)?,
    }))
}

/// Loads every weight of the model in `shards`; `progress` gets a line per layer.
pub fn load<B: Backend>(
    b: &B,
    shards: &Shards,
    c: &Qwen4Config,
    mut progress: impl FnMut(&str),
) -> Result<Qwen4Weights<B>> {
    let mut l = Loader {
        b,
        shards,
        device_bytes: 0,
        host_bytes: 0,
    };
    // The embedding is read one row per token: system RAM.
    let embedding = {
        let (t, bytes, n, k) = l.read("token_embd.weight")?;
        let (format, _) = format_of(t, k)?;
        l.host_bytes += bytes.len();
        Mat {
            buf: b.upload_bytes_host(&bytes)?,
            format,
            rows: n,
            k,
            act: ActPolicy::A16Only,
        }
    };
    let output = l.matrix("output.weight", None)?;
    let hc_head = l.hc("output_hc", c, false)?;
    let mut layers = Vec::with_capacity(c.layers.len());
    for (i, kind) in c.layers.iter().enumerate() {
        progress(&format!("layer {}/{}", i + 1, c.layers.len()));
        let hc_attn = l.hc(&format!("blk.{i}.hc_attn"), c, true)?;
        let mixer = match kind {
            LayerKind::Gdn => Mixer::Gdn(l.gdn(i, c)?),
            LayerKind::Qsa => Mixer::Qsa(l.qsa(i, c)?),
        };
        let hc_ffn = l.hc(&format!("blk.{i}.hc_ffn"), c, true)?;
        let moe = l.moe(i, c)?;
        let ple = match &c.ple {
            Some(p) if p.layer == i => Some(l.ple(i, c)?),
            _ => None,
        };
        layers.push(Layer {
            hc_attn,
            mixer,
            hc_ffn,
            moe,
            ple,
        });
    }
    let ple_table = match &c.ple {
        Some(p) => Some(PleTable::open(shards, p)?),
        None => None,
    };
    Ok(Qwen4Weights {
        embedding,
        output,
        hc_head,
        layers,
        ple_table,
        device_bytes: l.device_bytes,
        host_bytes: l.host_bytes,
    })
}
