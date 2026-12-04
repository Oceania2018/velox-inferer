//! FG-CLIP 2 (`qihoo360/fg-clip2-*`, HF `Fgclip2Model`, float32 safetensors) as a standalone `.vi`
//! holding only the `fgclip2` component, served next to the chat model
//! (`velox serve --clip-artifact`) for System One `prefilter`. See [`crate::fgclip2`].
//!
//! Bindings (`{t}` is `vision` or `text`):
//!
//! - encoder layers `{t}/layers/{i}/`: `norm1_*`, `norm2_*`, `attention/{query,key,value}` (one
//!   stacked object, so a backend can run them as one GEMM), `attention/output`, `mlp/fc1`,
//!   `mlp/fc2`, each with a `_bias`. Matrices are FP8 (E4M3, one BF16 multiplier per row,
//!   `AllowA8`) or BF16, per [`ClipQuant`];
//! - vision: `vision/patch_embedding` (BF16) and bias, `vision/position_embedding` `[side^2,
//!   hidden]`, `vision/post_norm_*`, and the pooling head `vision/head/`: `probe`, `query` (FP32,
//!   read on the host: the probe's query is computed once at load), `key | value` (BF16),
//!   `output`, `norm_*`, `fc1`, `fc2` and biases;
//! - text: `text/token_embedding` (BF16, kept in system RAM), `text/position_embedding_{ori,res}`
//!   (the long-text positions), `text/final_norm_*`, `text/longtext_head` and bias;
//! - `logit_scale`, `logit_bias` (FP32 scalars; the score is `cos * exp(scale) + bias`).
//!
//! The tokenizer travels as the component's `tokenizer.json` resource.

use std::path::Path;

use serde_json::{json, Map, Value};
use velox_core::format::{align256, f32_to_bf16};
use velox_core::quant::f32_to_e4m3fn;
use velox_core::{Error, Result};

use super::{read_json, write_artifact, Builder, ImportReport, Piece, Policy, SafeTensors};

/// Which FG-CLIP 2 matrices are FP8.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipQuant {
    /// Everything BF16.
    None,
    /// The vision encoder's layers (what the PyTorch baseline quantizes); text in BF16.
    Vision,
    /// Both encoders' layers.
    All,
}

impl ClipQuant {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "none" => Ok(ClipQuant::None),
            "vision" => Ok(ClipQuant::Vision),
            "all" => Ok(ClipQuant::All),
            other => Err(Error::Config(format!(
                "--fp8 must be none, vision or all, got '{other}'"
            ))),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Enc {
    Fp8,
    Bf16,
    F32,
}

/// The f32 values of tensor `name` (rows `[r0, r0 + rows)` read as a matrix, or all of it).
fn read_f32(b: &Builder<'_>, name: &str, rows: Option<(u64, u64)>) -> Result<(Vec<f32>, u64)> {
    let t = b.get(name)?;
    if t.dtype != "F32" {
        return Err(Error::Unsupported(format!(
            "{name}: dtype {} (FG-CLIP 2 checkpoints are float32)",
            t.dtype
        )));
    }
    let (n, k) = t.matrix();
    let (r0, count) = rows.unwrap_or((0, n));
    if r0 + count > n {
        return Err(Error::Config(format!("{name}: rows {r0}+{count} past {n}")));
    }
    let mut raw = vec![0u8; (count * k * 4) as usize];
    b.st.read_at(t.file, t.at + r0 * k * 4, &mut raw)?;
    let v = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((v, k))
}

/// `x` (`[n, k]`) as `fp8_e4m3fn_row_bf16` / `row_scale_v1`: per row, the BF16 multiplier
/// `amax / 448` and codes `e4m3(x / multiplier)`, so every row uses the full E4M3 range.
pub(super) fn encode_fp8_rows(x: &[f32], n: usize, k: usize) -> Vec<u8> {
    let codes_len = align256(n * k);
    let mut out = vec![0u8; codes_len + 2 * n];
    for r in 0..n {
        let row = &x[r * k..(r + 1) * k];
        let amax = row.iter().fold(0f32, |m, v| m.max(v.abs()));
        let bits = f32_to_bf16(amax / 448.0);
        let scale = f32::from_bits(u32::from(bits) << 16);
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for (c, &v) in row.iter().enumerate() {
            out[r * k + c] = f32_to_e4m3fn(v * inv);
        }
        out[codes_len + 2 * r..codes_len + 2 * r + 2].copy_from_slice(&bits.to_le_bytes());
    }
    out
}

/// Row ranges `(tensor, r0, rows)` of f32 tensors stacked into one matrix object `id`, encoded as
/// `enc` and bound as `parts` (binding, first row, rows).
fn matrix(
    b: &mut Builder<'_>,
    id: &str,
    srcs: &[(&str, u64, u64)],
    parts: &[(&str, u64, u64)],
    enc: Enc,
) -> Result<()> {
    let mut x = Vec::new();
    let mut k0 = None;
    for &(name, r0, rows) in srcs {
        let (v, k) = read_f32(b, name, Some((r0, rows)))?;
        if *k0.get_or_insert(k) != k {
            return Err(Error::Config(format!("{id}: {name} has {k} columns")));
        }
        x.extend(v);
    }
    let k = k0.unwrap_or(0);
    let n = x.len() as u64 / k.max(1);
    let (format, layout, payload, policy) = match enc {
        Enc::Fp8 => (
            "fp8_e4m3fn_row_bf16",
            "row_scale_v1",
            encode_fp8_rows(&x, n as usize, k as usize),
            Policy::A8,
        ),
        Enc::Bf16 => (
            "bf16",
            "contiguous_le_v1",
            x.iter()
                .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
                .collect(),
            Policy::A16,
        ),
        Enc::F32 => (
            "fp32",
            "contiguous_le_v1",
            x.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Policy::A16,
        ),
    };
    let id = b.push(
        format!("hf/{id}"),
        super::tensor_entry(json!([n, k]), format, layout),
        vec![Piece::Data(payload)],
    );
    for &(binding, r0, rows) in parts {
        b.bind(&id, (n, k), (binding, r0, rows), &policy);
    }
    Ok(())
}

/// Elements `[start, start + len)` of an f32 tensor as an f32 vector bound to `binding`.
fn slice(b: &mut Builder<'_>, binding: &str, name: &str, start: usize, len: usize) -> Result<()> {
    let (v, _) = read_f32(b, name, None)?;
    if start + len > v.len() {
        return Err(Error::Config(format!(
            "{name}: {} values, need [{start}, {})",
            v.len(),
            start + len
        )));
    }
    let bytes = v[start..start + len]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let id = b.push(
        format!("hf/{binding}"),
        super::tensor_entry(json!([len]), "fp32", "contiguous_le_v1"),
        vec![Piece::Data(bytes)],
    );
    b.bindings.insert(binding.into(), json!({ "object": id }));
    Ok(())
}

fn int(v: &Value, key: &str) -> Result<u64> {
    v[key]
        .as_u64()
        .ok_or_else(|| Error::Config(format!("fgclip2 config: '{key}' must be an integer")))
}

/// One encoder tower's layers: `src` the HF prefix (`vision_model.encoder.layers`), `dst` the
/// binding prefix (`vision/layers`).
fn encoder(b: &mut Builder<'_>, cfg: &Value, src: &str, dst: &str, fp8: bool) -> Result<()> {
    let (h, inter) = (int(cfg, "hidden_size")?, int(cfg, "intermediate_size")?);
    let enc = if fp8 { Enc::Fp8 } else { Enc::Bf16 };
    for i in 0..int(cfg, "num_hidden_layers")? {
        let s = |n: &str| format!("{src}.{i}.{n}");
        let d = |n: &str| format!("{dst}/{i}/{n}");
        let (q, k, v) = (s("self_attn.q_proj.weight"), s("self_attn.k_proj.weight"), s("self_attn.v_proj.weight"));
        let (bq, bk, bv) = (d("attention/query"), d("attention/key"), d("attention/value"));
        matrix(
            b,
            &format!("{dst}.{i}.qkv"),
            &[(&q, 0, h), (&k, 0, h), (&v, 0, h)],
            &[(&bq, 0, h), (&bk, h, h), (&bv, 2 * h, h)],
            enc,
        )?;
        for (proj, name) in [("q_proj", "query"), ("k_proj", "key"), ("v_proj", "value"), ("out_proj", "output")] {
            b.vector(&d(&format!("attention/{name}_bias")), &s(&format!("self_attn.{proj}.bias")), h as usize)?;
        }
        let out = d("attention/output");
        matrix(b, &format!("{dst}.{i}.out"), &[(&s("self_attn.out_proj.weight"), 0, h)], &[(&out, 0, h)], enc)?;
        let (fc1, fc2) = (d("mlp/fc1"), d("mlp/fc2"));
        matrix(b, &format!("{dst}.{i}.fc1"), &[(&s("mlp.fc1.weight"), 0, inter)], &[(&fc1, 0, inter)], enc)?;
        matrix(b, &format!("{dst}.{i}.fc2"), &[(&s("mlp.fc2.weight"), 0, h)], &[(&fc2, 0, h)], enc)?;
        b.vector(&d("mlp/fc1_bias"), &s("mlp.fc1.bias"), inter as usize)?;
        b.vector(&d("mlp/fc2_bias"), &s("mlp.fc2.bias"), h as usize)?;
        for (n, hf) in [("norm1", "layer_norm1"), ("norm2", "layer_norm2")] {
            b.vector(&d(&format!("{n}_weight")), &s(&format!("{hf}.weight")), h as usize)?;
            b.vector(&d(&format!("{n}_bias")), &s(&format!("{hf}.bias")), h as usize)?;
        }
    }
    Ok(())
}

pub fn import_fgclip2(
    dir: &Path,
    out: &Path,
    quant: ClipQuant,
    progress: &mut dyn FnMut(&str),
) -> Result<ImportReport> {
    let v = read_json(&dir.join("config.json"))?;
    if v["model_type"].as_str() != Some("fgclip2") {
        return Err(Error::Config(format!(
            "{}: model_type is not fgclip2",
            dir.display()
        )));
    }
    let (vc, tc) = (&v["vision_config"], &v["text_config"]);
    let h = int(vc, "hidden_size")?;
    if int(tc, "hidden_size")? != h || int(vc, "num_channels").unwrap_or(3) != 3 {
        return Err(Error::Unsupported(
            "fgclip2: towers of different widths or non-RGB input".into(),
        ));
    }
    let (vinter, patch) = (int(vc, "intermediate_size")?, int(vc, "patch_size")?);
    let positions = int(vc, "num_patches")?;
    let (vocab, long) = (int(tc, "vocab_size")?, int(tc, "longtext_len")?);
    let st = SafeTensors::open_dir(dir)?;
    let mut b = Builder::new(&st);

    // Vision tower.
    let pe = 3 * patch * patch;
    matrix(
        &mut b,
        "vision.patch_embedding",
        &[("vision_model.embeddings.patch_embedding.weight", 0, h)],
        &[("vision/patch_embedding", 0, h)],
        Enc::Bf16,
    )?;
    if b.get("vision_model.embeddings.patch_embedding.weight")?.matrix().1 != pe {
        return Err(Error::Config("fgclip2: patch embedding width".into()));
    }
    b.vector("vision/patch_embedding_bias", "vision_model.embeddings.patch_embedding.bias", h as usize)?;
    matrix(
        &mut b,
        "vision.position_embedding",
        &[("vision_model.embeddings.position_embedding.weight", 0, positions)],
        &[("vision/position_embedding", 0, positions)],
        Enc::F32,
    )?;
    encoder(&mut b, vc, "vision_model.encoder.layers", "vision/layers", quant != ClipQuant::None)?;
    b.vector("vision/post_norm_weight", "vision_model.post_layernorm.weight", h as usize)?;
    b.vector("vision/post_norm_bias", "vision_model.post_layernorm.bias", h as usize)?;
    let hp = |n: &str| format!("vision_model.head.{n}");
    b.vector("vision/head/probe", &hp("probe"), h as usize)?;
    let in_w = hp("attention.in_proj_weight");
    matrix(&mut b, "vision.head.query", &[(&in_w, 0, h)], &[("vision/head/query", 0, h)], Enc::F32)?;
    matrix(
        &mut b,
        "vision.head.kv",
        &[(&in_w, h, 2 * h)],
        &[("vision/head/key", 0, h), ("vision/head/value", h, h)],
        Enc::Bf16,
    )?;
    let in_b = hp("attention.in_proj_bias");
    slice(&mut b, "vision/head/query_bias", &in_b, 0, h as usize)?;
    slice(&mut b, "vision/head/key_bias", &in_b, h as usize, h as usize)?;
    slice(&mut b, "vision/head/value_bias", &in_b, 2 * h as usize, h as usize)?;
    matrix(
        &mut b,
        "vision.head.output",
        &[(&hp("attention.out_proj.weight"), 0, h)],
        &[("vision/head/output", 0, h)],
        Enc::Bf16,
    )?;
    b.vector("vision/head/output_bias", &hp("attention.out_proj.bias"), h as usize)?;
    b.vector("vision/head/norm_weight", &hp("layernorm.weight"), h as usize)?;
    b.vector("vision/head/norm_bias", &hp("layernorm.bias"), h as usize)?;
    matrix(&mut b, "vision.head.fc1", &[(&hp("mlp.fc1.weight"), 0, vinter)], &[("vision/head/fc1", 0, vinter)], Enc::Bf16)?;
    matrix(&mut b, "vision.head.fc2", &[(&hp("mlp.fc2.weight"), 0, h)], &[("vision/head/fc2", 0, h)], Enc::Bf16)?;
    b.vector("vision/head/fc1_bias", &hp("mlp.fc1.bias"), vinter as usize)?;
    b.vector("vision/head/fc2_bias", &hp("mlp.fc2.bias"), h as usize)?;

    // Text tower (long-text path).
    progress("text token embedding");
    matrix(
        &mut b,
        "text.token_embedding",
        &[("text_model.embeddings.token_embedding.weight", 0, vocab)],
        &[("text/token_embedding", 0, vocab)],
        Enc::Bf16,
    )?;
    for which in ["ori", "res"] {
        let name = format!("text_model.embeddings.position_embedding_{which}.weight");
        let binding = format!("text/position_embedding_{which}");
        matrix(&mut b, &format!("text.position_{which}"), &[(&name, 0, long)], &[(&binding, 0, long)], Enc::F32)?;
    }
    encoder(&mut b, tc, "text_model.encoder.layers", "text/layers", quant == ClipQuant::All)?;
    b.vector("text/final_norm_weight", "text_model.final_layer_norm.weight", h as usize)?;
    b.vector("text/final_norm_bias", "text_model.final_layer_norm.bias", h as usize)?;
    matrix(&mut b, "text.longtext_head", &[("longtext_head.weight", 0, h)], &[("text/longtext_head", 0, h)], Enc::Bf16)?;
    b.vector("text/longtext_head_bias", "longtext_head.bias", h as usize)?;
    b.vector("logit_scale", "logit_scale", 1)?;
    b.vector("logit_bias", "logit_bias", 1)?;

    // Tokenizer.
    let tok_path = dir.join("tokenizer.json");
    let tok = std::fs::read(&tok_path)
        .map_err(|e| Error::Config(format!("{}: {e}", tok_path.display())))?;
    let mut e = Map::new();
    e.insert("kind".into(), "resource".into());
    e.insert("encoding".into(), "raw_bytes_v1".into());
    let tok_id = b.push("resource/fgclip2/tokenizer.json".into(), e, vec![Piece::Data(tok)]);

    let name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_string();
    let mut components = Map::new();
    components.insert(
        "fgclip2".into(),
        json!({ "config": v, "resources": { "tokenizer.json": tok_id } }),
    );
    let provenance = json!({
        "converter": "velox import-fgclip2",
        "hf": { "dir": name, "architectures": v.get("architectures") },
        "fp8": format!("{quant:?}").to_lowercase(),
    });
    let w = write_artifact(&st, b, components, json!({ "name": name }), provenance, out, progress)?;
    Ok(ImportReport {
        formats: w.formats,
        objects: w.objects,
        bindings: w.bindings,
        uses: w.uses,
        payload_bytes: w.payload,
        mtp: false,
    })
}
