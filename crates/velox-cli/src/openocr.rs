//! `velox openocr-check --model <rec_ctc dir> --golden <dir>`: the OpenOCR v2 recognizer on the
//! selected backend against PyTorch outputs, column by column, with timing and device memory.
//!
//! The golden directory holds `batches.json` (`[{image, n, h, w, texts}]`) and per batch `i`:
//! `i.pixels` (f32 NHWC model input), `i.ids` (u32) and `i.probs` (f32) per column.

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use velox_core::{Backend, Error, Result};
use velox_models::openocr::det::OpenOcrDet;
use velox_models::openocr::image::Rgb;
use velox_models::openocr::pipeline::OpenOcr;
use velox_models::openocr::rec_ctc::OpenOcrRecCtc;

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

fn words(p: &Path) -> Result<Vec<[u8; 4]>> {
    Ok(read(p)?
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect())
}

fn check<B: Backend>(b: &B, a: &Args) -> Result<ExitCode> {
    let model = OpenOcrRecCtc::load(b, Path::new(required(a, "model")?))?;
    let dir = Path::new(required(a, "golden")?);
    let batches: serde_json::Value = serde_json::from_slice(&read(&dir.join("batches.json"))?)
        .map_err(|e| Error::Config(e.to_string()))?;
    let limit: usize = a.parse("limit", usize::MAX)?;
    let batch: usize = a.parse("batch", 8)?;

    let (mut columns, mut same_ids, mut crops, mut same_text) = (0usize, 0usize, 0usize, 0usize);
    let mut top_prob_diff = 0f32;
    let mut times = Vec::new();
    let mut texts: Vec<serde_json::Value> = Vec::new();
    // Consecutive golden batches of one image and shape run together, up to `batch` crops: the
    // shapes are equal, so no padding changes.
    let entries: Vec<&serde_json::Value> = batches
        .as_array()
        .into_iter()
        .flatten()
        .take(limit)
        .collect();
    let dim = |m: &serde_json::Value, key: &str| m[key].as_u64().unwrap_or(0) as usize;
    let key = |m: &serde_json::Value| (m["image"].clone(), dim(m, "h"), dim(m, "w"));
    let mut i = 0;
    while i < entries.len() {
        let meta = entries[i];
        let (h, w) = (dim(meta, "h"), dim(meta, "w"));
        let (mut n, mut pixels, mut ids, mut probs, mut want) =
            (0, Vec::new(), Vec::new(), Vec::new(), Vec::new());
        while i < entries.len()
            && key(entries[i]) == key(meta)
            && (n == 0 || n + dim(entries[i], "n") <= batch)
        {
            n += dim(entries[i], "n");
            pixels.extend(
                words(&dir.join(format!("{i}.pixels")))?
                    .into_iter()
                    .map(f32::from_le_bytes),
            );
            ids.extend(
                words(&dir.join(format!("{i}.ids")))?
                    .into_iter()
                    .map(u32::from_le_bytes),
            );
            probs.extend(
                words(&dir.join(format!("{i}.probs")))?
                    .into_iter()
                    .map(f32::from_le_bytes),
            );
            want.extend(
                entries[i]["texts"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .cloned(),
            );
            i += 1;
        }

        let start = Instant::now();
        let out = model.forward(b, &pixels, n, h, w)?;
        b.synchronize()?;
        times.push((
            meta["image"].as_str().unwrap_or("").to_string(),
            start.elapsed().as_secs_f64() * 1e3,
        ));

        for (row, steps) in out.iter().enumerate() {
            let at = row * steps.len();
            for (t, step) in steps.iter().enumerate() {
                columns += 1;
                same_ids += usize::from(ids.get(at + t) == Some(&step.id));
                top_prob_diff = top_prob_diff
                    .max((step.prob - probs.get(at + t).copied().unwrap_or(0.0)).abs());
            }
            let (text, _) = model.decode(steps);
            crops += 1;
            same_text += usize::from(want[row].as_str() == Some(text.as_str()));
            texts.push(serde_json::json!({ "image": meta["image"], "text": text }));
        }
    }
    let total: f64 = times.iter().map(|t| t.1).sum();
    let images = times
        .iter()
        .map(|t| &t.0)
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    println!("columns  {same_ids}/{columns} with the reference's class, largest probability difference {top_prob_diff:.2e}");
    println!("crops    {same_text}/{crops} with the reference's text");
    println!(
        "time     {total:.0} ms over {} batches, {:.0} ms per image",
        times.len(),
        total / images.max(1) as f64
    );
    if let Some(m) = b.mem_info() {
        println!("memory   {m:?}");
    }
    if let Some((live, peak, _)) = b.device_allocs() {
        println!("buffers  live {} MiB, peak {} MiB", live >> 20, peak >> 20);
    }
    if let Some(out) = a.get("out") {
        std::fs::write(out, serde_json::Value::Array(texts).to_string())
            .map_err(|e| Error::Config(format!("{out}: {e}")))?;
    }
    Ok(if same_text * 100 >= crops * 99 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

/// `velox openocr-det-check --model <det dir> --golden <dir>`: the detector's head maps against
/// PyTorch on the golden directory's full dumps (`i.input`, `i.dense`, `i.sparse`, `i.coeff`).
pub fn run_det(a: &Args) -> Result<ExitCode> {
    match crate::select::backend(a)? {
        Selected::Cpu(b) => check_det(&b, a),
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) if a.get("profile-ops").is_some() => {
            let p = crate::profile::Profiled::new(b);
            let r = check_det(&p, a);
            eprintln!("{}", p.report());
            r
        }
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => check_det(&b, a),
    }
}

fn floats(p: &Path) -> Result<Vec<f32>> {
    Ok(words(p)?.into_iter().map(f32::from_le_bytes).collect())
}

fn check_det<B: Backend>(b: &B, a: &Args) -> Result<ExitCode> {
    let model = OpenOcrDet::load(b, Path::new(required(a, "model")?))?;
    let dir = Path::new(required(a, "golden")?);
    let mut ok = true;
    for i in 0..a.parse("images", 2usize)? {
        let input = floats(&dir.join(format!("{i}.input")))?;
        let side = ((input.len() / 3) as f64).sqrt() as usize;
        model.forward(b, &input, side, side)?; // warm-up
        let start = Instant::now();
        let out = model.forward(b, &input, side, side)?;
        println!("image {i}: {:.0} ms", start.elapsed().as_secs_f64() * 1e3);
        if a.get("trace").is_some() {
            model.forward_traced(b, &input, side, side, &mut |name, (buf, len)| {
                let mut got = vec![0f32; len];
                b.synchronize()?;
                b.download(buf, &mut got)?;
                if let Some(out) = a.get("dump") {
                    let raw: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
                    std::fs::write(format!("{out}/{i}.{name}"), raw)
                        .map_err(|e| Error::Config(format!("{out}: {e}")))?;
                }
                let want = floats(&dir.join(format!("{i}.{name}")))?;
                let err: f64 = got
                    .iter()
                    .zip(&want)
                    .map(|(&g, &w)| f64::from(g - w).powi(2))
                    .sum();
                let norm: f64 = want.iter().map(|&w| f64::from(w).powi(2)).sum();
                println!(
                    "  {name:<7} {} / {} values, relative error {:.2e}",
                    got.len(),
                    want.len(),
                    (err / norm).sqrt()
                );
                Ok(())
            })?;
        }
        for (name, got) in [
            ("dense", &out.dense),
            ("sparse", &out.sparse),
            ("coeff", &out.coefficients),
        ] {
            let want = floats(&dir.join(format!("{i}.{name}")))?;
            if want.len() != got.len() {
                return Err(Error::Shape(format!(
                    "{name}: {} values, reference has {}",
                    got.len(),
                    want.len()
                )));
            }
            let (mut err, mut norm, mut top) = (0f64, 0f64, 0f32);
            for (&g, &w) in got.iter().zip(&want) {
                err += f64::from(g - w).powi(2);
                norm += f64::from(w).powi(2);
                top = top.max((g - w).abs());
            }
            let relative = (err / norm.max(1e-30)).sqrt();
            println!("  {name:<7} relative error {relative:.2e}, largest difference {top:.2e}");
            ok &= relative < 1e-2;
        }
    }
    if let Some(m) = b.mem_info() {
        println!("memory   {m:?}");
    }
    Ok(if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

/// `velox openocr-run --model <dir with det and rec_ctc> --pages <dir> [--out <file>]`: the whole
/// pipeline over `pages.json` (`[{image, width, height}]`) and each page's `<image>.rgb`.
pub fn run_pages(a: &Args) -> Result<ExitCode> {
    match crate::select::backend(a)? {
        Selected::Cpu(b) => pages(&b, a),
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) if a.get("profile-ops").is_some() => {
            let p = crate::profile::Profiled::new(b);
            let r = pages(&p, a);
            eprintln!("{}", p.report());
            r
        }
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => pages(&b, a),
    }
}

fn pages<B: Backend>(b: &B, a: &Args) -> Result<ExitCode> {
    let model = OpenOcr::load(b, Path::new(required(a, "model")?))?;
    let dir = Path::new(required(a, "pages")?);
    let list: serde_json::Value = serde_json::from_slice(&read(&dir.join("pages.json"))?)
        .map_err(|e| Error::Config(e.to_string()))?;
    let images: Vec<(String, Rgb)> = list
        .as_array()
        .into_iter()
        .flatten()
        .take(a.parse("limit", usize::MAX)?)
        .map(|p| {
            let name = p["image"].as_str().unwrap_or("").to_string();
            let dim = |key: &str| p[key].as_u64().unwrap_or(0) as usize;
            let data = read(&dir.join(format!("{name}.rgb")))?;
            Ok((
                name,
                Rgb {
                    width: dim("width"),
                    height: dim("height"),
                    data,
                },
            ))
        })
        .collect::<Result<_>>()?;
    let turn = a.get("turn").is_some();
    for (_, image) in &images {
        model.read(b, image, turn)?; // warm-up
    }
    let mut times = Vec::new();
    let mut results = serde_json::Map::new();
    let mut boxes = 0;
    for (name, image) in &images {
        let start = Instant::now();
        let lines = model.read(b, image, turn)?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        times.push(ms);
        boxes += lines.len();
        let text: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
        results.insert(name.clone(), serde_json::json!({ "ms": ms, "text": text }));
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{} pages, {boxes} regions; ms median {:.0}, mean {:.0}, max {:.0}",
        images.len(),
        times.get(times.len() / 2).copied().unwrap_or(0.0),
        times.iter().sum::<f64>() / times.len().max(1) as f64,
        times.last().copied().unwrap_or(0.0)
    );
    if let Some(m) = b.mem_info() {
        println!("memory   {m:?}");
    }
    if let Some((live, peak, _)) = b.device_allocs() {
        println!("buffers  live {} MiB, peak {} MiB", live >> 20, peak >> 20);
    }
    if let Some(out) = a.get("out") {
        let report = serde_json::json!({ "stats": { "engine": "velox" }, "images": results });
        std::fs::write(out, report.to_string())
            .map_err(|e| Error::Config(format!("{out}: {e}")))?;
    }
    Ok(ExitCode::SUCCESS)
}
