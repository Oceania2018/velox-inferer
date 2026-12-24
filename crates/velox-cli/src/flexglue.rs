//! `velox flexglue-check`: FlexGlue on the selected backend against PyTorch tensors, and a timing.
//!
//! The reference directory holds one image pair as `{a,b}.rgb` (RGB8), `meta.json`
//! (`{"a": [width, height, ..], "b": [..]}`) and little-endian f32 dumps: `input_a.f32` (the model
//! input), `feat_{a,b}.f32` (features) and `grid{0,1}.f32` (matches and confidences).

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use velox_core::{Backend, Error, Result};
use velox_models::flexglue::{preprocess, FlexGlue};
use velox_weights::Artifact;

use crate::args::Args;
use crate::select::Selected;
use crate::weights::required;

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

fn read(p: &Path) -> Result<Vec<u8>> {
    std::fs::read(p).map_err(|e| Error::Config(format!("{}: {e}", p.display())))
}

/// Prints how far `got` is from the dump `name`: relative RMS error and largest difference.
fn compare(dir: &Path, name: &str, got: &[f32]) -> Result<f64> {
    let raw = read(&dir.join(format!("{name}.f32")))?;
    let want: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if want.len() != got.len() {
        return Err(Error::Shape(format!("{name}: {} values, reference has {}", got.len(), want.len())));
    }
    let (mut err, mut norm, mut top) = (0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(&want) {
        let d = f64::from(g - w);
        err += d * d;
        norm += f64::from(w).powi(2);
        top = top.max(d.abs());
    }
    let rel = (err / norm.max(1e-30)).sqrt();
    println!("{name:<8} relative error {rel:.2e}, largest difference {top:.2e}");
    Ok(rel)
}

fn check<B: Backend>(b: &B, a: &Args) -> Result<ExitCode> {
    let art = Artifact::open(Path::new(required(a, "artifact")?)).map_err(|e| Error::Config(e.to_string()))?;
    let model = FlexGlue::load(b, &art)?;
    println!("{:.1} MB of weights on the device", model.bytes as f64 / 1e6);
    let dir = Path::new(required(a, "ref")?);
    let meta: serde_json::Value =
        serde_json::from_slice(&read(&dir.join("meta.json"))?).map_err(|e| Error::Config(e.to_string()))?;
    let mut inputs = Vec::new();
    let mut sizes = Vec::new();
    for s in ["a", "b"] {
        let n = |i: usize| meta[s][i].as_u64().unwrap_or(0) as usize;
        let t = Instant::now();
        inputs.push(preprocess(&read(&dir.join(format!("{s}.rgb")))?, n(0), n(1))?);
        println!("preprocess {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        sizes.push((n(0), n(1)));
    }
    let mut ok = compare(dir, "input_a", &inputs[0])? < 1e-3;
    let fa = model.describe(b, &inputs[0])?;
    let fb = model.describe(b, &inputs[1])?;
    ok &= compare(dir, "feat_a", &fa)? < 0.05;
    ok &= compare(dir, "feat_b", &fb)? < 0.05;
    let grids = model.match_pair(b, [&fa, &fb])?;
    for i in 0..2 {
        let raw = read(&dir.join(format!("grid{i}.f32")))?;
        let want: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // Cells the reference is sure of: how far the match moved, in model-input pixels.
        let mut px: Vec<f32> = Vec::new();
        let mut conf = 0f32;
        for (g, w) in grids.0[i].chunks_exact(3).zip(want.chunks_exact(3)) {
            conf = conf.max((g[2] - w[2]).abs());
            if w[2] > 0.1 {
                px.push((g[0] - w[0]).hypot(g[1] - w[1]) * 256.0);
            }
        }
        px.sort_by(f32::total_cmp);
        let at = |q: f64| px.get(((px.len().max(1) - 1) as f64 * q) as usize).copied().unwrap_or(0.0);
        println!(
            "grid{i}    {} confident cells: moved p50 {:.3} px, p95 {:.3}, p99 {:.3}; confidence off by at most {conf:.3}",
            px.len(), at(0.5), at(0.95), at(0.99)
        );
        ok &= at(0.95) < 1.0;
    }
    // Medians: the card may be shared with a server.
    let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
        let mut ms = Vec::new();
        for _ in 0..60 {
            let t = Instant::now();
            f()?;
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(f64::total_cmp);
        Ok(ms[ms.len() / 2])
    };
    let d = time(&mut || model.describe(b, &inputs[0]).map(drop))?;
    let mut n = 0;
    let m = time(&mut || {
        n = model.matches(b, [&fa, &fb], [sizes[0], sizes[1]], 1500)?.len();
        Ok(())
    })?;
    println!("per image {d:.2} ms, per pair {m:.2} ms ({n} matches)");
    println!("{}", if ok { "OK" } else { "FAILED" });
    Ok(if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}
