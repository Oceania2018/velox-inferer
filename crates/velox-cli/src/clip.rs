//! `velox clip-check`: FG-CLIP 2 on the selected backend against a PyTorch reference (token ids,
//! text and image embeddings), and a timing of the vision tower.
//!
//! The reference directory holds `ref.json` and the images it names, as written by
//! `make_ref.py` (transformers, float32): `texts: [{text, ids, feat}]`,
//! `images: [{file, max_num_patches, spatial: [gh, gw], feat}]`.

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use serde_json::Value;
use velox_core::{Backend, Error, Result};
use velox_frontend::clip::ClipTokenizer;
use velox_frontend::image::decode_bytes;
use velox_models::fgclip2::{preprocess, ClipPatches, FgClip2};
use velox_weights::Artifact;

use crate::args::Args;
use crate::weights::required;
use crate::select::Selected;

pub fn run(a: &Args) -> Result<ExitCode> {
    match crate::select::backend(a)? {
        Selected::Cpu(b) => check(&b, a),
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) if a.get("profile-ops").is_some() => {
            let p = crate::profile::Profiled::new(b);
            let r = check(&p, a);
            eprintln!("{}", p.report());
            r
        }
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => check(&b, a),
    }
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb)
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_f64)
        .map(|x| x as f32)
        .collect()
}

fn check<B: Backend>(b: &B, a: &Args) -> Result<ExitCode> {
    let art = Artifact::open(Path::new(required(a, "artifact")?)).map_err(|e| Error::Config(e.to_string()))?;
    let t0 = Instant::now();
    let model = FgClip2::load(b, &art)?;
    let tok = ClipTokenizer::from_artifact(&art)?;
    model.reserve(b, &[])?;
    b.synchronize()?;
    println!(
        "loaded in {:.1}s: {:.1} MB of weights on the device",
        t0.elapsed().as_secs_f64(),
        model.bytes as f64 / 1e6
    );
    let mut ok = true;
    let min_cos: f64 = a.get("min-cos").and_then(|v| v.parse().ok()).unwrap_or(0.995);
    if let Some(dir) = a.get("ref") {
        let dir = Path::new(dir);
        let raw = std::fs::read(dir.join("ref.json")).map_err(|e| Error::Config(e.to_string()))?;
        let r: Value = serde_json::from_slice(&raw).map_err(|e| Error::Config(e.to_string()))?;
        let mut text_feats = Vec::new();
        for t in r["texts"].as_array().into_iter().flatten() {
            let text = t["text"].as_str().unwrap_or_default();
            let want: Vec<u32> = t["ids"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_u64)
                .map(|x| x as u32)
                .collect();
            let (ids, used, _) = tok.encode(text, model.cfg.text_len)?;
            let feat = model.encode_text(b, &ids)?;
            let c = cos(&feat, &floats(&t["feat"]));
            let same = ids == want;
            ok &= same && c >= min_cos;
            println!("text  ids {} ({used} used)  cos {c:.5}  {text:?}", if same { "match" } else { "DIFFER" });
            if !same {
                println!("      want {:?}\n      got  {:?}", &want[..want.len().min(24)], &ids[..ids.len().min(24)]);
            }
            text_feats.push(feat);
        }
        for im in r["images"].as_array().into_iter().flatten() {
            let file = im["file"].as_str().unwrap_or_default();
            let bytes = std::fs::read(dir.join(file)).map_err(|e| Error::Config(e.to_string()))?;
            let (rgb, w, h) = decode_bytes(&bytes)?;
            let mnp = im["max_num_patches"].as_u64().unwrap_or(256) as usize;
            let p = preprocess(&rgb, w, h, model.cfg.patch, mnp)?;
            let want_grid = (
                im["spatial"][0].as_u64().unwrap_or(0) as usize,
                im["spatial"][1].as_u64().unwrap_or(0) as usize,
            );
            let feat = model.encode_images(b, &[&p])?.remove(0);
            let c = cos(&feat, &floats(&im["feat"]));
            let grid_ok = (p.gh, p.gw) == want_grid;
            ok &= grid_ok && c >= min_cos;
            println!(
                "image {file} {w}x{h} max {mnp}: grid {}x{} {}  cos {c:.5}",
                p.gh,
                p.gw,
                if grid_ok { "match" } else { "DIFFER" }
            );
        }
        if let Some(t) = text_feats.first() {
            let p = model.logit(t, t);
            println!("logit scale {:.4} bias {:.4} (self logit {p:.3})", model.logit_scale, model.logit_bias);
        }
    }
    // Timing: `--bench N` images of `--bench-side` pixels (one grid), after a warm-up.
    if let Some(n) = a.get("bench").and_then(|v| v.parse::<usize>().ok()) {
        let side: usize = a.get("bench-side").and_then(|v| v.parse().ok()).unwrap_or(256);
        let max_patches = (side / model.cfg.patch).pow(2);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let images: Vec<ClipPatches> = (0..n)
            .map(|_| {
                let rgb: Vec<u8> = (0..side * side * 3)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        (seed >> 24) as u8
                    })
                    .collect();
                preprocess(&rgb, side, side, model.cfg.patch, max_patches)
            })
            .collect::<Result<_>>()?;
        let refs: Vec<&ClipPatches> = images.iter().collect();
        model.encode_images(b, &refs)?;
        let reps: usize = a.get("reps").and_then(|v| v.parse().ok()).unwrap_or(5);
        let mut times = Vec::new();
        for _ in 0..reps {
            let t = Instant::now();
            model.encode_images(b, &refs)?;
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        let ids = tok.encode("a photo of a cat on a keyboard", model.cfg.text_len)?.0;
        model.encode_text(b, &ids)?;
        let t = Instant::now();
        model.encode_text(b, &ids)?;
        let text_ms = t.elapsed().as_secs_f64() * 1e3;
        println!(
            "bench: {n} images {side}x{side}: min {:.1} ms, median {:.1} ms ({reps} runs); text {text_ms:.1} ms",
            times[0],
            times[times.len() / 2]
        );
    }
    println!("{}", if ok { "clip-check ok" } else { "clip-check FAILED" });
    Ok(if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}
