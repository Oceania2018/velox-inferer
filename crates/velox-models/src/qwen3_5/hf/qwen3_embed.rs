//! Qwen3-Embedding (`Qwen/Qwen3-Embedding-*`, HF `Qwen3ForCausalLM` / `Qwen3Model` weights, BF16
//! safetensors) as a standalone `.vi` holding only the `qwen3_embed` component, served next to
//! the chat model (`velox serve --embed-artifact`) for `/v1/embeddings` and System One rank
//! `prefilter`. See [`crate::qwen3_embed`].
//!
//! Bindings (`embed/layers/{i}/`):
//!
//! - `attn_norm`, `ffn_norm`, `q_norm`, `k_norm` (BF16 vectors);
//! - `attention/{query,key,value}`: one stacked object `[q | k | v]` (one GEMM);
//! - `attention/output`;
//! - `mlp/{gate,up}`: one stacked object `[gate | up]` (one GEMM, then SwiGLU), and `mlp/down`.
//!
//! Matrices are FP8 (E4M3, one BF16 multiplier per row, `AllowA8`) with `--fp8 all` (default), or
//! BF16 as stored with `--fp8 none`. `embed/token_embedding` stays BF16 (the engine keeps it in
//! system RAM and gathers rows); `embed/final_norm` is the final RMSNorm. The tokenizer travels
//! as the component's `tokenizer.json` resource.

use std::path::Path;

use serde_json::{json, Map, Value};
use velox_core::format::{bf16_to_f32, f32_to_bf16};
use velox_core::{Error, Result};

use super::fgclip2::encode_fp8_rows;
use super::{read_json, write_artifact, Builder, ImportReport, Piece, Policy, RowSrc, SafeTensors};

/// The f32 values of rows `[r0, r0 + rows)` of BF16 or F32 tensor `name` (read as a matrix), and
/// its column count.
pub(super) fn read_rows(b: &Builder<'_>, name: &str, r0: u64, rows: u64) -> Result<(Vec<f32>, u64)> {
    let t = b.get(name)?;
    let (n, k) = t.matrix();
    if r0 + rows > n {
        return Err(Error::Config(format!("{name}: rows {r0}+{rows} past {n}")));
    }
    let eb = match t.dtype.as_str() {
        "BF16" => 2,
        "F32" => 4,
        other => return Err(Error::Unsupported(format!("{name}: dtype {other}"))),
    };
    let mut raw = vec![0u8; (rows * k * eb) as usize];
    b.st.read_at(t.file, t.at + r0 * k * eb, &mut raw)?;
    let v = if eb == 2 {
        raw.chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()
    } else {
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    Ok((v, k))
}

/// Whole tensors `srcs` stacked into one matrix object `id` (FP8 rows when `fp8`, else BF16 as
/// stored), bound as consecutive `parts`, one per source.
pub(super) fn stack(b: &mut Builder<'_>, id: &str, srcs: &[String], parts: &[String], fp8: bool) -> Result<()> {
    if !fp8 {
        let spans: Vec<(&str, u64, u64)> = {
            let mut r0 = 0;
            let mut v = Vec::new();
            for (s, p) in srcs.iter().zip(parts) {
                let rows = b.get(s)?.matrix().0;
                v.push((p.as_str(), r0, rows));
                r0 += rows;
            }
            v
        };
        let rs: Vec<RowSrc> = srcs.iter().map(|s| RowSrc::all(s.clone())).collect();
        return b.stacked(id, &rs, &spans);
    }
    let mut x = Vec::new();
    let mut k0 = None;
    let mut spans = Vec::new();
    let mut n = 0u64;
    for (s, p) in srcs.iter().zip(parts) {
        let rows = b.get(s)?.matrix().0;
        let (v, k) = read_rows(b, s, 0, rows)?;
        if *k0.get_or_insert(k) != k {
            return Err(Error::Config(format!("{id}: {s} has {k} columns")));
        }
        x.extend(v);
        spans.push((p.clone(), n, rows));
        n += rows;
    }
    let k = k0.unwrap_or(0);
    let oid = b.push(
        format!("hf/{id}"),
        super::tensor_entry(json!([n, k]), "fp8_e4m3fn_row_bf16", "row_scale_v1"),
        vec![Piece::Data(encode_fp8_rows(&x, n as usize, k as usize))],
    );
    for (p, r0, rows) in spans {
        b.bind(&oid, (n, k), (&p, r0, rows), &Policy::A8);
    }
    Ok(())
}

/// Tensor `name` (a BF16 or F32 matrix) as one FP8-row object, bound as `parts` (binding, first
/// row, rows).
pub(super) fn fp8_matrix(b: &mut Builder<'_>, name: &str, parts: &[(&str, u64, u64)]) -> Result<()> {
    let (n, _) = b.get(name)?.matrix();
    let (x, k) = read_rows(b, name, 0, n)?;
    let oid = b.push(
        format!("hf/{name}"),
        super::tensor_entry(json!([n, k]), "fp8_e4m3fn_row_bf16", "row_scale_v1"),
        vec![Piece::Data(encode_fp8_rows(&x, n as usize, k as usize))],
    );
    for &(p, r0, rows) in parts {
        b.bind(&oid, (n, k), (p, r0, rows), &Policy::A8);
    }
    Ok(())
}

/// A Qwen3 dense decoder (HF tensors `{src}embed_tokens.weight`, `{src}layers.{i}.*`,
/// `{src}norm.weight`; config `v` with the HF field names) as velox's `{dst}/` bindings: the
/// layout [`crate::qwen3_embed::Qwen3Embed::load_from`] reads. `fp8`: the layers' matrices as FP8
/// rows (else BF16 as stored); `fp8_down`: the MLP down projection too (its input, the SwiGLU
/// output, has the largest outliers of the layer and suffers most from FP8 activations).
pub(super) fn decoder(
    b: &mut Builder<'_>,
    src: &str,
    dst: &str,
    v: &Value,
    fp8: bool,
    fp8_down: bool,
    progress: &mut dyn FnMut(&str),
) -> Result<()> {
    let h = int(v, "hidden_size")?;
    let layers = int(v, "num_hidden_layers")?;
    let heads = int(v, "num_attention_heads")?;
    let kv_heads = int(v, "num_key_value_heads")?;
    let head_dim = v["head_dim"].as_u64().unwrap_or(h / heads.max(1));
    let ffn = int(v, "intermediate_size")?;
    let vocab = int(v, "vocab_size")?;
    if v["attention_bias"].as_bool() == Some(true) {
        return Err(Error::Unsupported("qwen3 decoder: attention bias".into()));
    }
    let s = |n: &str| format!("{src}{n}");
    let emb = s("embed_tokens.weight");
    if b.get(&emb)?.matrix() != (vocab, h) {
        return Err(Error::Config(format!("{emb}: shape {:?}", b.get(&emb)?.shape)));
    }
    let table = format!("{dst}/token_embedding");
    // The token embedding as BF16 (converted when the checkpoint is F32).
    if b.get(&emb)?.dtype == "BF16" {
        b.stacked(&format!("{dst}.token_embedding"), &[RowSrc::all(emb.clone())], &[(&table, 0, vocab)])?;
    } else {
        let (x, _) = read_rows(b, &emb, 0, vocab)?;
        let bytes = x.iter().flat_map(|&f| f32_to_bf16(f).to_le_bytes()).collect();
        let id = b.push(
            format!("hf/{dst}.token_embedding"),
            super::tensor_entry(json!([vocab, h]), "bf16", "contiguous_le_v1"),
            vec![Piece::Data(bytes)],
        );
        b.bind(&id, (vocab, h), (&table, 0, vocab), &Policy::A16);
    }
    for i in 0..layers {
        progress(&format!("layer {}/{layers}", i + 1));
        let l = |n: &str| s(&format!("layers.{i}.{n}"));
        let d = |n: &str| format!("{dst}/layers/{i}/{n}");
        stack(
            b,
            &format!("{dst}.{i}.qkv"),
            &[l("self_attn.q_proj.weight"), l("self_attn.k_proj.weight"), l("self_attn.v_proj.weight")],
            &[d("attention/query"), d("attention/key"), d("attention/value")],
            fp8,
        )?;
        stack(b, &format!("{dst}.{i}.o"), &[l("self_attn.o_proj.weight")], &[d("attention/output")], fp8)?;
        stack(
            b,
            &format!("{dst}.{i}.gate_up"),
            &[l("mlp.gate_proj.weight"), l("mlp.up_proj.weight")],
            &[d("mlp/gate"), d("mlp/up")],
            fp8,
        )?;
        stack(b, &format!("{dst}.{i}.down"), &[l("mlp.down_proj.weight")], &[d("mlp/down")], fp8 && fp8_down)?;
        b.vector(&d("attn_norm"), &l("input_layernorm.weight"), h as usize)?;
        b.vector(&d("ffn_norm"), &l("post_attention_layernorm.weight"), h as usize)?;
        b.vector(&d("q_norm"), &l("self_attn.q_norm.weight"), head_dim as usize)?;
        b.vector(&d("k_norm"), &l("self_attn.k_norm.weight"), head_dim as usize)?;
        // Shapes the model relies on (the loader checks rows).
        let (qr, qk) = b.get(&l("self_attn.q_proj.weight"))?.matrix();
        let (kr, _) = b.get(&l("self_attn.k_proj.weight"))?.matrix();
        let (or, ok) = b.get(&l("self_attn.o_proj.weight"))?.matrix();
        let (gr, _) = b.get(&l("mlp.gate_proj.weight"))?.matrix();
        if qr != heads * head_dim || kr != kv_heads * head_dim || qk != h || or != h || ok != heads * head_dim || gr != ffn {
            return Err(Error::Config(format!("layer {i}: projection shapes do not match the config")));
        }
    }
    b.vector(&format!("{dst}/final_norm"), &s("norm.weight"), h as usize)
}

fn int(v: &Value, key: &str) -> Result<u64> {
    v[key]
        .as_u64()
        .ok_or_else(|| Error::Config(format!("qwen3 embedding config: '{key}' must be an integer")))
}

/// Imports a Qwen3-Embedding checkpoint directory (`config.json`, `model.safetensors`,
/// `tokenizer.json`). `fp8`: the layers' matrices as FP8 rows (else BF16). `name`: the artifact's
/// name (default: the directory's), which `serve` reports as the embedding model id.
pub fn import_qwen3_embedding(
    dir: &Path,
    out: &Path,
    fp8: bool,
    name: Option<&str>,
    progress: &mut dyn FnMut(&str),
) -> Result<ImportReport> {
    let v = read_json(&dir.join("config.json"))?;
    if v["model_type"].as_str() != Some("qwen3") {
        return Err(Error::Config(format!(
            "{}: model_type is not qwen3 (a Qwen3-Embedding checkpoint)",
            dir.display()
        )));
    }
    let st = SafeTensors::open_dir(dir)?;
    let mut b = Builder::new(&st);
    // Sentence-transformers exports name the tensors without the `model.` prefix.
    let prefix = if b.has("model.embed_tokens.weight") { "model." } else { "" };
    decoder(&mut b, prefix, "embed", &v, fp8, true, progress)?;

    let tok_path = dir.join("tokenizer.json");
    let tok = std::fs::read(&tok_path).map_err(|e| Error::Config(format!("{}: {e}", tok_path.display())))?;
    let mut e = Map::new();
    e.insert("kind".into(), "resource".into());
    e.insert("encoding".into(), "raw_bytes_v1".into());
    let tok_id = b.push("resource/qwen3_embed/tokenizer.json".into(), e, vec![Piece::Data(tok)]);

    let name = name.map(String::from).unwrap_or_else(|| {
        dir.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string()
    });
    let mut components = Map::new();
    components.insert(
        "qwen3_embed".into(),
        json!({ "config": v, "resources": { "tokenizer.json": tok_id } }),
    );
    let provenance = json!({
        "converter": "velox import-qwen3-embedding",
        "hf": { "dir": name, "architectures": v.get("architectures") },
        "fp8": fp8,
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
