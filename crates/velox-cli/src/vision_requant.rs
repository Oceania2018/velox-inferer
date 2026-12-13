//! `velox vision-requant`: re-encodes a model artifact's vision tower matrices from the BF16
//! weights of a llama.cpp mmproj GGUF (Qwen3-VL merger layout), as `nvfp4` (A16) or `bf16`.
//! The rest of the artifact (the patch embedding, norms, biases, position table, text stack) is
//! copied as stored; the new objects are appended to the payload and the vision bindings point at
//! them. Before encoding, every matrix is checked against the artifact's own (decoded) copy, so a
//! wrong name mapping or row order fails instead of producing a broken tower.
//!
//!   velox vision-requant --artifact <model .vi> --mmproj <mmproj BF16 .gguf>
//!       --format nvfp4|bf16 --output <.vi> [--min-cos 0.98] [--vision-only true]
//!
//! `--vision-only true` writes only the vision component (its bindings and objects), for
//! `velox compose --base <model .vi> --alt <it> --take-components vision --match 'vision/*'
//! --replace 'vision/*'`.
//!
//! NVFP4 needs N % 128 and K % 64: an MLP width that is not a multiple of 128 (Qwen4: 4304) is
//! zero-padded (fc1 rows and bias, fc2 columns) and the component's `intermediate_size` raised to
//! match. GELU(0) = 0, so the padding is exact.

use std::path::Path;
use std::process::ExitCode;

use serde_json::{json, Map, Value};
use velox_core::format::{bf16_to_f32, decode_rows, encode_nvfp4, f16_to_f32, f32_to_bf16, WeightFormat};
use velox_core::{Error, Result};
use velox_weights::gguf::Gguf;
use velox_weights::{align_up, write_container, Artifact, Container, ObjectKind};

use crate::args::Args;
use crate::weights::required;

fn cfg_err(e: impl std::fmt::Display) -> Error {
    Error::Config(e.to_string())
}

/// A GGUF matrix `[n, k]` (ggml dims `[k, n]`) as row-major f32.
fn gguf_matrix(g: &Gguf, name: &str) -> Result<(Vec<f32>, usize, usize)> {
    let t = g
        .tensor(name)
        .ok_or_else(|| Error::Config(format!("mmproj has no tensor {name}")))?;
    if t.dims.len() != 2 {
        return Err(Error::Config(format!("{name}: rank {}", t.dims.len())));
    }
    let (k, n) = (t.dims[0] as usize, t.dims[1] as usize);
    let elem = match t.ggml_type {
        0 => 4,
        1 | 30 => 2,
        other => return Err(Error::Unsupported(format!("{name}: ggml type {other}"))),
    };
    let mut raw = vec![0u8; n * k * elem];
    g.read_at(t.offset, &mut raw).map_err(cfg_err)?;
    let x = match t.ggml_type {
        0 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        1 => raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        _ => raw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
    };
    Ok((x, n, k))
}

/// Rows `[r0, r0 + rows)` of `x` (`[n, k]`), zero-padded to `[pn, pk]`.
fn pad(x: &[f32], k: usize, r0: usize, rows: usize, pn: usize, pk: usize) -> Vec<f32> {
    let mut out = vec![0f32; pn * pk];
    for r in 0..rows {
        out[r * pk..r * pk + k].copy_from_slice(&x[(r0 + r) * k..(r0 + r + 1) * k]);
    }
    out
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb).max(1e-30)
}

/// The artifact's own copy of `binding` decoded to f32 (`[rows, k]`).
fn decode_binding(art: &Artifact, binding: &str) -> Result<Vec<f32>> {
    let b = &art.directory["bindings"][binding];
    let (id, range) = match (b.get("object"), b.get("parts")) {
        (Some(o), _) => (o.as_str(), None),
        (None, Some(p)) if p.as_array().is_some_and(|p| p.len() == 1) => {
            let p = &p[0];
            let r = p["range"].as_array().map(|r| (r[0].as_u64(), r[1].as_u64()));
            (p["object"].as_str(), r)
        }
        _ => (None, None),
    };
    let id = id.ok_or_else(|| Error::Config(format!("binding {binding}: unsupported shape {b}")))?;
    let o = art.object(id).ok_or_else(|| Error::Config(format!("binding {binding}: no object {id}")))?;
    let ObjectKind::Tensor { shape, format, layout } = &o.kind else {
        return Err(Error::Config(format!("{id} is not a tensor")));
    };
    let (n, k) = (shape[0] as usize, shape[1] as usize);
    let fmt = WeightFormat::from_names(format, layout)?;
    let (r0, rows) = match range {
        Some((Some(a), Some(b))) => (a as usize / k, (b - a) as usize / k),
        _ => (0, n),
    };
    let payload = art.read_object(id).map_err(cfg_err)?;
    decode_rows(fmt, &payload, n, k, r0, rows)
}

struct NewObject {
    entry: Map<String, Value>,
    payload: Vec<u8>,
}

fn tensor(id: &str, n: usize, k: usize, format: &str, layout: &str, payload: Vec<u8>) -> NewObject {
    let mut e = Map::new();
    e.insert("id".into(), id.into());
    e.insert("kind".into(), "tensor".into());
    e.insert("shape".into(), json!([n, k]));
    e.insert("format".into(), format.into());
    e.insert("layout".into(), layout.into());
    NewObject { entry: e, payload }
}

fn encode(x: &[f32], n: usize, k: usize, nvfp4: bool) -> (&'static str, &'static str, Vec<u8>) {
    if nvfp4 {
        ("nvfp4", "block_scale_k16_m128x4_v1", encode_nvfp4(x, n, k))
    } else {
        let p = x.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
        ("bf16", "contiguous_le_v1", p)
    }
}

pub fn run(a: &Args) -> Result<ExitCode> {
    let src = required(a, "artifact")?;
    let out = Path::new(required(a, "output")?);
    let nvfp4 = match required(a, "format")? {
        "nvfp4" => true,
        "bf16" => false,
        f => return Err(Error::Config(format!("--format {f}: nvfp4 or bf16"))),
    };
    let min_cos: f64 = a.parse("min-cos", 0.98)?;
    let art = Artifact::open(src).map_err(cfg_err)?;
    let g = Gguf::open(required(a, "mmproj")?).map_err(cfg_err)?;
    let mut dir = art.directory.clone();
    let vcfg = &art.components()["vision"]["config"];
    let num = |k: &str| vcfg[k].as_u64().map(|v| v as usize).ok_or_else(|| Error::Config(format!("vision config {k}")));
    let (depth, h, inter) = (num("depth")?, num("hidden_size")?, num("intermediate_size")?);
    let inter_p = if nvfp4 { inter.div_ceil(128) * 128 } else { inter };
    let tag = if nvfp4 { "nvfp4" } else { "bf16" };

    let mut objs: Vec<NewObject> = Vec::new();
    let mut binds: Vec<(String, Value)> = Vec::new();
    let mut worst = (1.0f64, String::new());
    // (gguf tensor, [(binding, row0, rows)], padded rows, padded k)
    let mut jobs: Vec<(String, Vec<(String, usize, usize)>, usize, usize)> = Vec::new();
    for l in 0..depth {
        let p = |s: &str| format!("vision/layers/{l}/{s}");
        jobs.push((
            format!("v.blk.{l}.attn_qkv.weight"),
            vec![(p("attention/query"), 0, h), (p("attention/key"), h, h), (p("attention/value"), 2 * h, h)],
            3 * h,
            h,
        ));
        jobs.push((format!("v.blk.{l}.attn_out.weight"), vec![(p("attention/output"), 0, h)], h, h));
        jobs.push((format!("v.blk.{l}.ffn_up.weight"), vec![(p("mlp/fc1"), 0, inter)], inter_p, h));
        jobs.push((format!("v.blk.{l}.ffn_down.weight"), vec![(p("mlp/fc2"), 0, h)], h, inter_p));
    }
    let merged = 4 * h;
    jobs.push(("mm.0.weight".into(), vec![("vision/merger/fc1".into(), 0, merged)], merged, merged));
    let out_h = art.components()["vision"]["config"]["out_hidden_size"].as_u64().unwrap_or(0) as usize;
    jobs.push(("mm.2.weight".into(), vec![("vision/merger/fc2".into(), 0, out_h)], out_h, merged));

    for (i, (name, parts, pn, pk)) in jobs.iter().enumerate() {
        let (x, n, k) = gguf_matrix(&g, name)?;
        let total: usize = parts.iter().map(|p| p.2).sum();
        if total != n {
            return Err(Error::Config(format!("{name}: {n} rows, bindings want {total}")));
        }
        for (b, r0, rows) in parts {
            let mine = decode_binding(&art, b)?;
            let c = cos(&mine, &x[r0 * k..(r0 + rows) * k]);
            if c < worst.0 {
                worst = (c, b.clone());
            }
            if c < min_cos {
                return Err(Error::Config(format!("{b} vs {name}: cosine {c:.4} < {min_cos}: mapping is wrong")));
            }
        }
        let padded = pad(&x, k, 0, n, *pn, *pk);
        let (format, layout, payload) = encode(&padded, *pn, *pk, nvfp4);
        let id = format!("vision_{tag}/{i:04}");
        objs.push(tensor(&id, *pn, *pk, format, layout, payload));
        for (b, r0, rows) in parts {
            let v = if parts.len() == 1 {
                json!({ "object": id })
            } else {
                json!({ "parts": [{ "object": id, "range": [r0 * pk, (r0 + rows) * pk] }] })
            };
            binds.push((b.clone(), v));
        }
    }
    println!("{} matrices encoded as {tag}; worst cosine vs the artifact's copy {:.5} ({})", jobs.len(), worst.0, worst.1);

    if inter_p != inter {
        // fc1 biases padded with zeros; the component's MLP width follows.
        for l in 0..depth {
            let b = format!("vision/layers/{l}/mlp/fc1_bias");
            let id = art.directory["bindings"][&b]["object"]
                .as_str()
                .ok_or_else(|| Error::Config(format!("{b}: not a whole object")))?;
            let mut p = art.read_object(id).map_err(cfg_err)?;
            if p.len() != inter * 2 {
                return Err(Error::Config(format!("{b}: {} bytes, want bf16 [{inter}]", p.len())));
            }
            p.resize(inter_p * 2, 0);
            let nid = format!("vision_{tag}/fc1_bias/{l:02}");
            let mut o = tensor(&nid, inter_p, 1, "bf16", "contiguous_le_v1", p);
            o.entry.insert("shape".into(), json!([inter_p]));
            objs.push(o);
            binds.push((b, json!({ "object": nid })));
        }
        dir["components"]["vision"]["config"]["intermediate_size"] = inter_p.into();
        println!("MLP width {inter} -> {inter_p} (zero-padded)");
    }

    // Append the new objects after the source payload.
    let base = art.payload_bytes();
    let mut cursor = base;
    let mut tail: Vec<u8> = Vec::new();
    let list = dir["objects"].as_array_mut().ok_or_else(|| Error::Config("objects".into()))?;
    for o in objs {
        let at = align_up(cursor, 256);
        tail.resize((at - base) as usize, 0);
        let mut e = o.entry;
        e.insert("offset".into(), at.into());
        e.insert("bytes".into(), (o.payload.len() as u64).into());
        list.push(Value::Object(e));
        cursor = at + o.payload.len() as u64;
        tail.extend_from_slice(&o.payload);
    }
    let bindings = dir["bindings"].as_object_mut().ok_or_else(|| Error::Config("bindings".into()))?;
    for (b, v) in binds {
        bindings.insert(b, v);
    }
    let mut v = Map::new();
    v.insert("format_version".into(), 1.into());
    v.insert("source_container".into(), art.container.to_string().into());
    v.insert("source_artifact_id".into(), velox_weights::hex(&art.artifact_id).into());
    v.insert("vision_requant".into(), tag.into());
    dir.insert("velox".into(), Value::Object(v));
    println!("payload {:.2} GB + {:.3} GB new", base as f64 / 1e9, tail.len() as f64 / 1e9);
    // The source payload followed by the new objects, as one logical payload.
    let read_src = |at: u64, buf: &mut [u8]| -> velox_weights::Result<()> {
        let mut done = 0usize;
        if at < base {
            let n = ((base - at) as usize).min(buf.len());
            art.read_range(at, &mut buf[..n])?;
            done = n;
        }
        if done < buf.len() {
            let from = (at + done as u64 - base) as usize;
            let n = buf.len() - done;
            buf[done..].copy_from_slice(&tail[from..from + n]);
        }
        Ok(())
    };
    let part_limit = a.parse("part-limit", velox_weights::DEFAULT_PART_LIMIT)?;
    if a.get("vision-only") == Some("true") {
        // The vision component alone (`compose --take-components vision` takes it into a model).
        let keep = |b: &str| b.starts_with("vision/");
        let (dir, segments, payload) = velox_weights::subset(&dir, &keep, &["vision"]).map_err(cfg_err)?;
        println!("vision only: {} objects, {:.3} GB", segments.len(), payload as f64 / 1e9);
        write_container(
            out,
            dir,
            Container::VeloxV1,
            part_limit,
            velox_weights::new_artifact_id(),
            payload,
            &mut |at, buf| velox_weights::copy_segments(&segments, &mut |s, b| read_src(s, b), at, buf),
        )
        .map_err(cfg_err)?;
    } else {
        write_container(
            out,
            dir,
            Container::VeloxV1,
            part_limit,
            velox_weights::new_artifact_id(),
            cursor,
            &mut |at, buf| read_src(at, buf),
        )
        .map_err(cfg_err)?;
    }
    println!("wrote {}", out.display());
    Ok(ExitCode::SUCCESS)
}

