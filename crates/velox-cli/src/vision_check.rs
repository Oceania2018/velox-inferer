//! `velox vision-check`: the Qwen3.5 vision tower per op on its stored weights against the fused
//! FP8 stack (`VELOX_VISION_FP8=1`) on the same images: cosine of every merged token's embedding,
//! and the time of each.
//!
//!   velox vision-check --artifact <model .vi> --images <dir of .jpg/.png> [--count 16]
//!       [--min-pixels 65536] [--max-pixels 65536] [--reps 3] [--gap-ms 0] [--order fused-first]

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use velox_core::{Backend, Error, Result};
use velox_frontend::image::decode_bytes;
use velox_frontend::image::{preprocess, ImagePatches};
use velox_models::qwen3_5::Qwen35Vision;
use velox_weights::Artifact;

use crate::args::Args;
use crate::select::Selected;
use crate::weights::required;

pub fn run(a: &Args) -> Result<ExitCode> {
    match crate::select::backend(a)? {
        Selected::Cpu(b) => check(&b, a),
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => check(&b, a),
    }
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb).max(1e-30)
}

/// Every image of the batch at once (one grid), the embeddings downloaded; and the median time
/// of `reps` more encodes, each after `gap_ms` of idle (a GPU left idle drops its clocks).
fn encode<B: Backend>(
    b: &B,
    v: &Qwen35Vision<B>,
    imgs: &[ImagePatches],
    reps: usize,
    gap_ms: u64,
) -> Result<(Vec<f32>, f64)> {
    let (gh, gw) = (imgs[0].grid_h, imgs[0].grid_w);
    let patches: Vec<f32> = imgs.iter().flat_map(|i| i.data.iter().copied()).collect();
    let out = v.encode_many(b, &patches, gh, gw, imgs.len())?;
    let rows = imgs.len() * gh * gw / 4 * v.cfg.out_hidden;
    let mut host = vec![0f32; rows];
    b.download(&out, &mut host)?;
    let mut times = Vec::new();
    for _ in 0..reps {
        b.synchronize()?;
        if gap_ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(gap_ms));
        }
        let t = Instant::now();
        let o = v.encode_many(b, &patches, gh, gw, imgs.len())?;
        b.synchronize()?;
        times.push(t.elapsed().as_secs_f64() * 1e3);
        drop(o);
    }
    times.sort_by(f64::total_cmp);
    Ok((host, times.get(times.len() / 2).copied().unwrap_or(0.0)))
}

fn check<B: Backend>(b: &B, a: &Args) -> Result<ExitCode> {
    let art = Artifact::open(Path::new(required(a, "artifact")?)).map_err(|e| Error::Config(e.to_string()))?;
    let text_hidden = art.components()["text"]["config"]["hidden_size"]
        .as_u64()
        .ok_or_else(|| Error::Config("artifact text config has no hidden_size".into()))? as usize;
    let count: usize = a.parse("count", 16)?;
    let reps: usize = a.parse("reps", 3)?;
    let gap_ms: u64 = a.parse("gap-ms", 0)?;
    let min_px: u64 = a.parse("min-pixels", 65536)?;
    let max_px: u64 = a.parse("max-pixels", 65536)?;
    let dir = Path::new(required(a, "images")?);
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| Error::Config(format!("{}: {e}", dir.display())))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "jpg" || x == "png"))
        .collect();
    files.sort();
    let mut imgs = Vec::new();
    for f in files {
        let bytes = std::fs::read(&f).map_err(|e| Error::Config(format!("{}: {e}", f.display())))?;
        let (rgb, w, h) = decode_bytes(&bytes).map_err(|e| Error::Config(e.to_string()))?;
        let p = preprocess(&rgb, w, h, min_px, max_px).map_err(|e| Error::Config(e.to_string()))?;
        // One grid per batch: the first image's.
        if imgs.first().is_none_or(|f: &ImagePatches| (f.grid_h, f.grid_w) == (p.grid_h, p.grid_w)) {
            imgs.push(p);
        }
        if imgs.len() == count {
            break;
        }
    }
    if imgs.is_empty() {
        return Err(Error::Config("no images".into()));
    }
    let (gh, gw) = (imgs[0].grid_h, imgs[0].grid_w);
    println!("{} images, grid {gh}x{gw} ({} merged tokens each)", imgs.len(), gh * gw / 4);

    // --order fused-first: the FP8 tower is loaded and timed first (the second one loaded in a
    // process can time differently: a check that the comparison is not an artifact of order).
    // --against <artifact>: its tower (per op, as stored) instead of the fused FP8 one.
    let other = match a.get("against") {
        Some(p) => Some(Artifact::open(Path::new(p)).map_err(|e| Error::Config(e.to_string()))?),
        None => None,
    };
    let run = |fp8: bool| -> Result<(Vec<f32>, f64, usize)> {
        if let Some(o) = other.as_ref().filter(|_| fp8) {
            std::env::remove_var("VELOX_VISION_FP8");
            let v = Qwen35Vision::load(b, o, text_hidden)?;
            let (out, t) = encode(b, &v, &imgs, reps, gap_ms)?;
            return Ok((out, t, v.cfg.out_hidden));
        }
        if fp8 {
            std::env::set_var("VELOX_VISION_FP8", "1");
        } else {
            std::env::remove_var("VELOX_VISION_FP8");
        }
        let v = Qwen35Vision::load(b, &art, text_hidden)?;
        let (out, t) = encode(b, &v, &imgs, reps, gap_ms)?;
        Ok((out, t, v.cfg.out_hidden))
    };
    let ((want, t_base, _), (got, t_fused, w)) = if a.get("order") == Some("fused-first") {
        let f = run(true)?;
        (run(false)?, f)
    } else {
        let base = run(false)?;
        (base, run(true)?)
    };

    let tokens = gh * gw / 4;
    let mut per_image = Vec::new();
    let mut worst_token = 1.0f64;
    for i in 0..imgs.len() {
        let mut sum = 0.0;
        for t in 0..tokens {
            let r = (i * tokens + t) * w;
            let c = cos(&want[r..r + w], &got[r..r + w]);
            worst_token = worst_token.min(c);
            sum += c;
        }
        per_image.push(sum / tokens as f64);
    }
    let mean = per_image.iter().sum::<f64>() / per_image.len() as f64;
    let min = per_image.iter().copied().fold(1.0, f64::min);
    let label = if other.is_some() { "--against" } else { "fused FP8" };
    println!("token cosine, {label} vs per-op: mean {mean:.5}, worst image {min:.5}, worst token {worst_token:.5}");
    println!(
        "encode {} images: per-op {t_base:.1} ms ({:.2} ms/image), {label} {t_fused:.1} ms ({:.2} ms/image), {:.2}x",
        imgs.len(),
        t_base / imgs.len() as f64,
        t_fused / imgs.len() as f64,
        t_base / t_fused.max(1e-9)
    );
    Ok(ExitCode::SUCCESS)
}
