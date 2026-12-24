//! FlexGlue (`cvg/FlexGlue` release weights) as a standalone `.vi` holding only the `flexglue`
//! component (`velox serve --flexglue-artifact`). See [`crate::flexglue`].
//!
//! Reads the release's state dict re-saved as `model.safetensors` (float32, names unchanged):
//! `safetensors.torch.save_file({k: v.contiguous().float() for k, v in torch.load("flexglue.pth").items()}, ...)`.
//! Feature maps are rows of channels in velox, so each convolution becomes a matrix over its
//! window, columns ordered `(ky, kx, channel)`; the self-attention's interleaved q / k / v rows
//! become three blocks. Matrices are BF16 or FP8
//! ([`FlexGlueFp8`]), the rest FP32. The backbone is a DINOv3 one: its
//! weights keep the DINOv3 License.

use std::path::Path;

use serde_json::{json, Map};
use velox_core::format::f32_to_bf16;
use velox_core::{Error, Result};

use super::{encode_fp8_rows, tensor_entry, write_artifact, Builder, ImportReport, Piece, Policy, SafeTensors};
use crate::flexglue::{DEPTHS, DIMS, HEADS, TOKEN};

/// The f32 values and shape of tensor `name`.
fn read(b: &Builder<'_>, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let t = b.get(name)?;
    if t.dtype != "F32" {
        return Err(Error::Unsupported(format!("{name}: dtype {} (re-save the checkpoint as float32)", t.dtype)));
    }
    let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
    let mut raw = vec![0u8; shape.iter().product::<usize>() * 4];
    b.st.read_at(t.file, t.at, &mut raw)?;
    Ok((raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(), shape))
}

/// Which matrices are FP8 (E4M3 rows with a scale each, 8-bit activations); the rest are BF16.
/// The first convolution always is: it reads pixels.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FlexGlueFp8 {
    None,
    /// The matcher layers' only.
    Matcher,
    /// The ConvNeXt backbone's.
    Backbone,
    /// Both.
    Layers,
    /// And the neck's and the head's.
    All,
}

impl FlexGlueFp8 {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "none" => FlexGlueFp8::None,
            "matcher" => FlexGlueFp8::Matcher,
            "backbone" => FlexGlueFp8::Backbone,
            "layers" => FlexGlueFp8::Layers,
            "all" => FlexGlueFp8::All,
            other => return Err(Error::Config(format!("--fp8 must be none, matcher, backbone, layers or all, got '{other}'"))),
        })
    }

    fn covers(self, id: &str) -> bool {
        use FlexGlueFp8::*;
        match id.split('/').next() {
            Some("backbone") => matches!(self, Backbone | Layers | All) && id != "backbone/down0",
            Some("layers") => matches!(self, Matcher | Layers | All),
            _ => self == All,
        }
    }
}

/// A matrix object `[n, k]` bound as `parts`: (binding, first row, rows).
fn put(b: &mut Builder<'_>, fp8: FlexGlueFp8, id: &str, x: &[f32], k: usize, parts: &[(&str, u64, u64)]) {
    let n = (x.len() / k) as u64;
    if fp8.covers(id) {
        let id = b.push(
            format!("hf/{id}"),
            tensor_entry(json!([n, k]), "fp8_e4m3fn_row_bf16", "row_scale_v1"),
            vec![Piece::Data(encode_fp8_rows(x, n as usize, k))],
        );
        for &part in parts {
            b.bind(&id, (n, k as u64), part, &Policy::A8);
        }
        return;
    }
    let id = b.push(
        format!("hf/{id}"),
        tensor_entry(json!([n, k]), "bf16", "contiguous_le_v1"),
        vec![Piece::Data(x.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect())],
    );
    for &part in parts {
        b.bind(&id, (n, k as u64), part, &Policy::A16);
    }
}

/// `[out, in * kernel^2]` weights with columns `(in, ky, kx)`, as `(ky, kx, in)`.
fn window_columns(x: &[f32], out: usize, input: usize, cells: usize) -> Vec<f32> {
    let mut y = vec![0f32; x.len()];
    for o in 0..out {
        let (src, dst) = (&x[o * input * cells..][..input * cells], &mut y[o * input * cells..][..input * cells]);
        for c in 0..input {
            for cell in 0..cells {
                dst[cell * input + c] = src[c * cells + cell];
            }
        }
    }
    y
}

/// Linear or 1x1 convolution `src` as `dst`, with its bias when it has one.
fn linear(b: &mut Builder<'_>, fp8: FlexGlueFp8, src: &str, dst: &str) -> Result<()> {
    let (x, shape) = read(b, &format!("{src}.weight"))?;
    let k = shape[1..].iter().product();
    put(b, fp8, dst, &x, k, &[(dst, 0, shape[0] as u64)]);
    bias(b, src, dst)
}

fn bias(b: &mut Builder<'_>, src: &str, dst: &str) -> Result<()> {
    if b.has(&format!("{src}.bias")) {
        let (x, _) = read(b, &format!("{src}.bias"))?;
        b.vector_f32(&format!("{dst}_bias"), &x);
    }
    Ok(())
}

/// Convolution `src` (`[out, in, k, k]`) as a matrix over its window.
fn conv(b: &mut Builder<'_>, fp8: FlexGlueFp8, src: &str, dst: &str) -> Result<()> {
    let (x, s) = read(b, &format!("{src}.weight"))?;
    let [out, input, kh, kw] = s[..] else {
        return Err(Error::Config(format!("{src}: shape {s:?} is not a convolution")));
    };
    put(b, fp8, dst, &window_columns(&x, out, input, kh * kw), input * kh * kw, &[(dst, 0, out as u64)]);
    bias(b, src, dst)
}

fn norm(b: &mut Builder<'_>, src: &str, dst: &str) -> Result<()> {
    for p in ["weight", "bias"] {
        let (x, _) = read(b, &format!("{src}.{p}"))?;
        b.vector_f32(&format!("{dst}_{p}"), &x);
    }
    Ok(())
}

pub fn import_flexglue(dir: &Path, layers: usize, fp8: FlexGlueFp8, out: &Path, progress: &mut dyn FnMut(&str)) -> Result<ImportReport> {
    let st = SafeTensors::open_dir(dir)?;
    let mut bl = Builder::new(&st);
    let b = &mut bl;

    let bb = "extractor.backbone";
    conv(b, fp8, &format!("{bb}.downsample_layers.0.0"), "backbone/down0")?;
    norm(b, &format!("{bb}.downsample_layers.0.1"), "backbone/down0_norm")?;
    for s in 1..DIMS.len() {
        norm(b, &format!("{bb}.downsample_layers.{s}.0"), &format!("backbone/down{s}_norm"))?;
        conv(b, fp8, &format!("{bb}.downsample_layers.{s}.1"), &format!("backbone/down{s}"))?;
    }
    for (s, (&depth, &dim)) in DEPTHS.iter().zip(&DIMS).enumerate() {
        for i in 0..depth {
            let (src, dst) = (format!("{bb}.stages.{s}.{i}"), format!("backbone/{s}/{i}"));
            // `[dim, 1, 7, 7]` -> `[49, dim]`.
            let (x, _) = read(b, &format!("{src}.dwconv.weight"))?;
            let mut w = vec![0f32; x.len()];
            for (d, row) in x.chunks_exact(49).enumerate() {
                for (cell, &v) in row.iter().enumerate() {
                    w[cell * dim + d] = v;
                }
            }
            b.vector_f32(&format!("{dst}/dwconv"), &w);
            bias(b, &format!("{src}.dwconv"), &format!("{dst}/dwconv"))?;
            norm(b, &format!("{src}.norm"), &format!("{dst}/norm"))?;
            linear(b, fp8, &format!("{src}.pwconv1"), &format!("{dst}/fc1"))?;
            linear(b, fp8, &format!("{src}.pwconv2"), &format!("{dst}/fc2"))?;
            let (g, _) = read(b, &format!("{src}.gamma"))?;
            b.vector_f32(&format!("{dst}/gamma"), &g);
        }
    }
    let h = "extractor.head";
    norm(b, &format!("{h}.stem.0"), "neck/stem_norm1")?;
    conv(b, fp8, &format!("{h}.stem.1"), "neck/stem")?;
    norm(b, &format!("{h}.stem.2"), "neck/stem_norm2")?;
    // Reads the stem's 2x2 blocks (pixel_unshuffle orders channels before the block's cells).
    let (x, s) = read(b, &format!("{h}.fine_proj.weight"))?;
    put(b, fp8, "neck/fine", &window_columns(&x, s[0], s[1] / 4, 4), s[1], &[("neck/fine", 0, s[0] as u64)]);
    bias(b, &format!("{h}.fine_proj"), "neck/fine")?;
    for i in 0..3 {
        norm(b, &format!("{h}.norms.{i}"), &format!("neck/coarse{i}_norm"))?;
        linear(b, fp8, &format!("{h}.projs.{i}"), &format!("neck/coarse{i}"))?;
    }
    norm(b, &format!("{h}.mlp.0"), "neck/mlp_norm")?;
    linear(b, fp8, &format!("{h}.mlp.1"), "neck/fc1")?;
    linear(b, fp8, &format!("{h}.mlp.3"), "neck/fc2")?;
    linear(b, fp8, &format!("{h}.down"), "neck/down")?;
    norm(b, &format!("{h}.out_norm"), "neck/out_norm")?;

    progress("matcher");
    linear(b, fp8, "matcher.input_proj", "input_proj")?;
    let (wr, _) = read(b, "matcher.posenc.Wr.weight")?;
    b.vector_f32("posenc", &wr);
    for i in 0..layers {
        let (s, d) = (format!("matcher.transformers.{i}.self_attn"), format!("layers/{i}/self"));
        // Rows `(head, channel, q | k | v)` -> `(q | k | v, head, channel)`.
        let (x, _) = read(b, &format!("{s}.Wqkv.weight"))?;
        let (bx, _) = read(b, &format!("{s}.Wqkv.bias"))?;
        let mut w = Vec::with_capacity(x.len());
        for (part, name) in ["query", "key", "value"].iter().enumerate() {
            for r in 0..TOKEN {
                w.extend_from_slice(&x[(r * 3 + part) * TOKEN..][..TOKEN]);
            }
            let pb: Vec<f32> = (0..TOKEN).map(|r| bx[r * 3 + part]).collect();
            b.vector_f32(&format!("{d}/{name}_bias"), &pb);
        }
        let t = TOKEN as u64;
        let (q, k, v) = (format!("{d}/query"), format!("{d}/key"), format!("{d}/value"));
        put(b, fp8, &format!("{d}/qkv"), &w, TOKEN, &[(&q, 0, t), (&k, t, t), (&v, 2 * t, t)]);
        norm(b, &format!("{s}.q_norm"), &format!("{d}/query_norm"))?;
        norm(b, &format!("{s}.k_norm"), &format!("{d}/key_norm"))?;
        linear(b, fp8, &format!("{s}.out_proj"), &format!("{d}/output"))?;
        let c = format!("matcher.transformers.{i}.cross_attn");
        let e = format!("layers/{i}/cross");
        linear(b, fp8, &format!("{c}.to_qk"), &format!("{e}/query"))?;
        norm(b, &format!("{c}.qk_norm"), &format!("{e}/query_norm"))?;
        linear(b, fp8, &format!("{c}.to_v"), &format!("{e}/value"))?;
        linear(b, fp8, &format!("{c}.to_out"), &format!("{e}/output"))?;
        for (s, d) in [(&s, &d), (&c, &e)] {
            norm(b, &format!("{s}.message_norm"), &format!("{d}/message_norm"))?;
            linear(b, fp8, &format!("{s}.ffn.0"), &format!("{d}/fc1"))?;
            norm(b, &format!("{s}.ffn.1"), &format!("{d}/ffn_norm"))?;
            linear(b, fp8, &format!("{s}.ffn.3"), &format!("{d}/fc2"))?;
        }
    }
    let s = format!("matcher.heads.{layers}");
    let (t, _) = read(b, &format!("{s}.temperature"))?;
    b.vector_f32("head/temperature", &t);
    linear(b, fp8, &format!("{s}.to_search"), "head/search")?;
    linear(b, fp8, &format!("{s}.matchability"), "head/matchability")?;
    for (src, dst) in [("query_encoder", "query"), ("match_encoder", "match"), ("head", "offset")] {
        linear(b, fp8, &format!("{s}.offset_head.{src}.0"), &format!("head/{dst}_fc1"))?;
        norm(b, &format!("{s}.offset_head.{src}.1"), &format!("head/{dst}_norm"))?;
        linear(b, fp8, &format!("{s}.offset_head.{src}.3"), &format!("head/{dst}_fc2"))?;
    }

    let mut components = Map::new();
    components.insert(
        "flexglue".into(),
        json!({ "config": { "model_type": "flexglue", "layers": layers, "heads": HEADS, "hidden": TOKEN } }),
    );
    let provenance = json!({ "converter": "velox import-flexglue" });
    let w = write_artifact(&st, bl, components, json!({ "name": "flexglue" }), provenance, out, progress)?;
    Ok(ImportReport {
        formats: w.formats,
        objects: w.objects,
        bindings: w.bindings,
        uses: w.uses,
        payload_bytes: w.payload,
        mtp: false,
    })
}
