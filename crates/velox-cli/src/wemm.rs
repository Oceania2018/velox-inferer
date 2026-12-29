//! `velox wemm-check`: WeMM-Embedding on the selected backend against the checkpoint's own code.
//!
//! `--ref <ref.json>` as `scripts/wemm_reference.py` writes it: `{texts, images, audio}`, each
//! entry with `instruction`, `text`, `ids`, `feat` (the unit embedding); image and audio entries
//! also `file` (relative to the reference file; an audio entry may name an `image` too) and image
//! entries `positions`. Each entry is encoded on its own, then all texts in one
//! packed pass (which must agree with the single runs).
//!
//! `--bench true`: timings of 256 images at 64, 144 and 256 tokens, one short query and 450 short
//! documents, 1 and 8 recordings of 30 s, and the device memory held (synthetic inputs; `--ref` is then optional).

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use serde_json::Value;
use velox_core::{Backend, Error, Result};
use velox_frontend::image::{decode_bytes, preprocess, ImagePatches};
use velox_frontend::wemm::{Media, WemmTokenizer};
use velox_models::qwen3_asr::mel::MelFrontend;
use velox_models::wemm_audio;
use velox_models::qwen3_5::PatchSource;
use velox_models::wemm::{layout, Wemm, WemmImage, WemmInput};
use velox_weights::Artifact;

use crate::args::Args;
use crate::select::Selected;
use crate::weights::required;

/// Device memory in use (GB), when the backend reports it.
fn used<B: Backend>(b: &B) -> f64 {
    b.mem_info().map_or(f64::NAN, |(free, total)| (total - free) as f64 / 1e9)
}

/// Minimum and median milliseconds of `reps` runs after one warm-up.
fn time(reps: usize, mut f: impl FnMut() -> Result<()>) -> Result<(f64, f64)> {
    f()?;
    let mut ts = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        f()?;
        ts.push(t.elapsed().as_secs_f64() * 1e3);
    }
    ts.sort_by(f64::total_cmp);
    Ok((ts[0], ts[ts.len() / 2]))
}

/// A deterministic noisy RGB square of `side` pixels.
fn noise(side: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..side * side * 3)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

/// `mark` is called after each workload with its name (the op profiler prints and resets there).
fn bench<B: Backend>(b: &B, model: &mut Wemm<B>, tok: &WemmTokenizer, mark: &mut dyn FnMut(&str)) -> Result<()> {
    mark("load");
    let instruction = "Retrieve passages relevant to the query.";
    let query = tok.encode(instruction, "why does the pump seal leak after maintenance", &[])?;
    let (min, med) = time(20, || model.encode(b, &[WemmInput { ids: &query, images: &[], audio: &[] }], &[]).map(drop))?;
    println!("bench: 1 query ({} tokens): min {min:.1} ms, median {med:.1} ms", query.len());
    mark("1 query, 21 calls");

    let words = ["pump", "seal", "valve", "leak", "replaced", "motor", "sensor", "panel", "restart", "error"];
    let docs = (0..450)
        .map(|i| {
            let n = 8 + (i * 7) % 33;
            let text: Vec<&str> = (0..n).map(|j| words[(i * 3 + j * j) % words.len()]).collect();
            tok.encode("", &text.join(" "), &[])
        })
        .collect::<Result<Vec<_>>>()?;
    let inputs: Vec<WemmInput<'_>> = docs.iter().map(|ids| WemmInput { ids, images: &[], audio: &[] }).collect();
    let tokens: usize = docs.iter().map(Vec::len).sum();
    let (min, med) = time(3, || model.encode(b, &inputs, &[]).map(drop))?;
    println!(
        "bench: 450 docs ({tokens} tokens): min {min:.0} ms, median {med:.0} ms ({:.0} tokens/s); {:.2} GB in use",
        tokens as f64 / med * 1e3,
        used(b)
    );
    mark("450 docs, 4 calls");

    for side in [256usize, 384, 512] {
        let t = Instant::now();
        let images = (0..256)
            .map(|i| preprocess(&noise(side, i), side, side, model.wemm.min_pixels, model.wemm.max_pixels))
            .collect::<Result<Vec<_>>>()?;
        let pre_ms = t.elapsed().as_secs_f64() * 1e3;
        let per = images[0].merged_tokens();
        let ids = tok.encode("", "", &[Media::Image(per)])?;
        let seen: Vec<[WemmImage<'_>; 1]> = images
            .iter()
            .map(|i| [WemmImage { pixels: PatchSource::Patches(&i.data), grid_h: i.grid_h, grid_w: i.grid_w }])
            .collect();
        let inputs: Vec<WemmInput<'_>> =
            seen.iter().map(|i| WemmInput { ids: &ids, images: i, audio: &[] }).collect();
        let (min, med) = time(3, || model.encode(b, &inputs, &[]).map(drop))?;
        mark(&format!("256 images of {per} tokens, whole model, 4 calls"));
        // The vision tower alone, in the batches the encoder makes.
        let (gh, gw) = (images[0].grid_h, images[0].grid_w);
        let batches: Vec<Vec<f32>> = images
            .chunks((4096 / (gh * gw)).max(1))
            .map(|c| c.iter().flat_map(|i| i.data.iter().copied()).collect())
            .collect();
        let count = |p: &Vec<f32>| p.len() / images[0].data.len();
        let (v_min, v_med) = time(3, || {
            for p in &batches {
                model.vision.encode_in(b, p, gh, gw, count(p), &[])?;
            }
            b.synchronize()
        })?;
        println!("bench: vision tower alone, 256 images of {per} tokens: min {v_min:.0} ms, median {v_med:.0} ms");
        mark(&format!("256 images of {per} tokens, vision tower only, 4 calls"));
        let (one_min, one_med) = time(10, || model.encode(b, &inputs[..1], &[]).map(drop))?;
        println!(
            "bench: 256 images of {per} tokens ({side}x{side}): min {min:.0} ms, median {med:.0} ms ({:.0} images/s, preprocessing {pre_ms:.0} ms on one thread); 1 image: min {one_min:.1}, median {one_med:.1} ms; {:.2} GB in use",
            256.0 / med * 1e3,
            used(b)
        );
        mark(&format!("1 image of {per} tokens, 11 calls"));
    }

    if model.audio.is_some() {
        model.unpark(b, true)?;
        let samples: Vec<f32> = (0..wemm_audio::CHUNK_SAMPLES).map(|i| 0.3 * (i as f32 * 0.17).sin()).collect();
        let front = MelFrontend::with_bands(wemm_audio::MELS);
        let t = Instant::now();
        let mel = wemm_audio::log_mel(&front, &samples);
        let mel_ms = t.elapsed().as_secs_f64() * 1e3;
        let ids = tok.encode("", "", &[Media::Audio { tokens: wemm_audio::CHUNK_TOKENS, seconds: 30.0 }])?;
        let clip = [mel.as_slice()];
        let inputs: Vec<WemmInput<'_>> = (0..8).map(|_| WemmInput { ids: &ids, images: &[], audio: &clip }).collect();
        let (one_min, one_med) = time(10, || model.encode(b, &inputs[..1], &[]).map(drop))?;
        let (min, med) = time(3, || model.encode(b, &inputs, &[]).map(drop))?;
        println!(
            "bench: 30 s of audio: min {one_min:.1}, median {one_med:.1} ms (log-mel {mel_ms:.0} ms on the host); 8 recordings: min {min:.0}, median {med:.0} ms; {:.2} GB in use",
            used(b)
        );
        mark("audio: 11 x 1 clip and 4 x 8 clips of 30 s");
    }

    let t = Instant::now();
    let freed = model.park(b, true)?;
    b.synchronize()?;
    println!("bench: park {:.2} GB in {:.0} ms; {:.2} GB in use", freed as f64 / 1e9, t.elapsed().as_secs_f64() * 1e3, used(b));
    for _ in 0..2 {
        let t = Instant::now();
        let back = model.unpark(b, true)?;
        println!("bench: unpark {:.2} GB in {:.0} ms; {:.2} GB in use", back as f64 / 1e9, t.elapsed().as_secs_f64() * 1e3, used(b));
        let t = Instant::now();
        model.park(b, true)?;
        println!("bench: park again in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    Ok(())
}

pub fn run(a: &Args) -> Result<ExitCode> {
    match crate::select::backend(a)? {
        Selected::Cpu(b) => check(&b, a),
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) if a.get("profile-ops") == Some("true") => {
            profile(&crate::profile::Profiled::new(b), a)
        }
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => check(&b, a),
    }
}

/// `--audio-vram true`: what the server does with the audio tower, with device memory at each
/// step: text and image requests leave it in system RAM, the first audio request brings it over,
/// and the idle park sends it back.
fn audio_vram<B: Backend>(b: &B, model: &mut Wemm<B>, tok: &WemmTokenizer) -> Result<()> {
    if model.audio.is_none() {
        return Err(Error::Unsupported("audio-vram: the artifact has no audio tower".into()));
    }
    let report = |model: &Wemm<B>, step: &str| -> Result<()> {
        b.synchronize()?;
        println!("audio-vram: {step}: {:.3} GB in use, audio tower {}", used(b), if model.is_audio_parked() {
            "in system RAM"
        } else {
            "on the device"
        });
        Ok(())
    };
    report(model, "after load")?;
    let image = preprocess(&noise(512, 1), 512, 512, model.wemm.min_pixels, model.wemm.max_pixels)?;
    let text = tok.encode("", "why does the pump seal leak", &[])?;
    let ids = tok.encode("", "", &[Media::Image(image.merged_tokens())])?;
    let seen = [WemmImage { pixels: PatchSource::Patches(&image.data), grid_h: image.grid_h, grid_w: image.grid_w }];
    model.unpark(b, false)?;
    let inputs = [WemmInput { ids: &text, images: &[], audio: &[] }, WemmInput { ids: &ids, images: &seen, audio: &[] }];
    model.encode(b, &inputs, &[])?;
    report(model, "after a text and an image request")?;

    let samples: Vec<f32> = (0..wemm_audio::CHUNK_SAMPLES).map(|i| 0.3 * (i as f32 * 0.17).sin()).collect();
    let mel = wemm_audio::log_mel(&MelFrontend::with_bands(wemm_audio::MELS), &samples);
    let ids = tok.encode("", "", &[Media::Audio { tokens: wemm_audio::CHUNK_TOKENS, seconds: 30.0 }])?;
    let clip = [mel.as_slice()];
    let input = [WemmInput { ids: &ids, images: &[], audio: &clip }];
    for request in ["first", "second"] {
        let t = Instant::now();
        let back = model.unpark(b, true)?;
        let unpark_ms = t.elapsed().as_secs_f64() * 1e3;
        report(model, &format!("{request} audio request, {:.1} MB of weights brought over in {unpark_ms:.0} ms", back as f64 / 1e6))?;
        let t = Instant::now();
        model.encode(b, &input, &[])?;
        report(model, &format!("{request} audio request encoded in {:.0} ms", t.elapsed().as_secs_f64() * 1e3))?;
        let freed = model.park_audio(b)?;
        report(model, &format!("audio parked again, {:.1} MB freed", freed as f64 / 1e6))?;
    }
    Ok(())
}

/// The bench with every op synchronized and timed, one breakdown per workload.
#[cfg(feature = "cuda")]
fn profile<B: Backend>(p: &crate::profile::Profiled<B>, a: &Args) -> Result<ExitCode> {
    let art = Artifact::open(Path::new(required(a, "artifact")?)).map_err(|e| Error::Config(e.to_string()))?;
    let mut model = Wemm::load(p, &art, true)?;
    let tok = WemmTokenizer::from_artifact(&art)?;
    model.reserve(p, &[])?;
    bench(p, &mut model, &tok, &mut |name| {
        println!("== {name}: {}", p.report());
        p.reset();
    })?;
    Ok(ExitCode::SUCCESS)
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    d / (na * nb)
}

fn numbers(v: &Value) -> impl Iterator<Item = f64> + '_ {
    v.as_array().into_iter().flatten().filter_map(Value::as_f64)
}

fn check<B: Backend>(b: &B, a: &Args) -> Result<ExitCode> {
    let art = Artifact::open(Path::new(required(a, "artifact")?)).map_err(|e| Error::Config(e.to_string()))?;
    let before = used(b);
    let t0 = Instant::now();
    let mut model = Wemm::load(b, &art, true)?;
    let tok = WemmTokenizer::from_artifact(&art)?;
    b.synchronize()?;
    let loaded = used(b);
    model.reserve(b, &[])?;
    b.synchronize()?;
    println!(
        "loaded in {:.1}s: {:.1} MB of weights on the device, {:.1} MB in system RAM; {} rows per pass",
        t0.elapsed().as_secs_f64(),
        model.bytes as f64 / 1e6,
        model.host_bytes as f64 / 1e6,
        model.max_tokens()
    );
    println!(
        "device memory in use: {before:.2} GB before loading, {loaded:.2} GB with the weights, {:.2} GB with the workspace",
        used(b)
    );
    if a.get("audio-vram") == Some("true") {
        audio_vram(b, &mut model, &tok)?;
        return Ok(ExitCode::SUCCESS);
    }
    if a.get("bench") == Some("true") {
        bench(b, &mut model, &tok, &mut |_| {})?;
        if a.get("ref").is_none() {
            return Ok(ExitCode::SUCCESS);
        }
        model.unpark(b, false)?;
    }
    let path = Path::new(required(a, "ref")?);
    let raw = std::fs::read(path).map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
    let r: Value = serde_json::from_slice(&raw).map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
    let dir = path.parent().unwrap_or(Path::new("."));
    let min_cos: f64 = a.parse("min-cos", 0.999)?;
    let only = a.get("only");
    let mut ok = true;
    let front = MelFrontend::with_bands(wemm_audio::MELS);
    for kind in ["texts", "images", "audio"] {
        if only.is_some_and(|o| !kind.starts_with(o)) {
            continue;
        }
        // Audio comes to the device only here, as in the server.
        model.unpark(b, kind == "audio")?;
        let entries: Vec<&Value> = r[kind].as_array().into_iter().flatten().collect();
        let (mut worst, mut ids_ok, mut singles) = (1.0f64, 0usize, Vec::new());
        for e in &entries {
            let instruction = e["instruction"].as_str().unwrap_or_default();
            let text = e["text"].as_str().unwrap_or_default();
            // An audio entry's file is its recording; it may name an image beside it.
            let picture = if kind == "audio" { &e["image"] } else { &e["file"] };
            let image: Option<ImagePatches> = match picture.as_str() {
                None => None,
                Some(f) => {
                    let p = dir.join(f);
                    let bytes = std::fs::read(&p).map_err(|e| Error::Config(format!("{}: {e}", p.display())))?;
                    let (rgb, w, h) = decode_bytes(&bytes)?;
                    Some(preprocess(&rgb, w, h, model.wemm.min_pixels, model.wemm.max_pixels)?)
                }
            };
            let mut media: Vec<Media> = image.iter().map(|i| Media::Image(i.merged_tokens())).collect();
            let mel: Vec<f32> = match e["file"].as_str().filter(|_| kind == "audio") {
                None => Vec::new(),
                Some(f) => {
                    let p = dir.join(f);
                    let bytes = std::fs::read(&p).map_err(|e| Error::Config(format!("{}: {e}", p.display())))?;
                    let samples = velox_frontend::audio::load(&bytes, 360)?;
                    media.push(Media::Audio {
                        tokens: wemm_audio::chunks(samples.len()) * wemm_audio::CHUNK_TOKENS,
                        seconds: samples.len() as f64 / wemm_audio::SAMPLE_RATE as f64,
                    });
                    wemm_audio::log_mel(&front, &samples)
                }
            };
            let ids = tok.encode(instruction, text, &media)?;
            let audio: Vec<&[f32]> = (!mel.is_empty()).then_some(mel.as_slice()).into_iter().collect();
            let want: Vec<u32> = numbers(&e["ids"]).map(|x| x as u32).collect();
            let same = ids == want;
            ids_ok += usize::from(same);
            let images: Vec<WemmImage<'_>> = image
                .iter()
                .map(|i| WemmImage { pixels: PatchSource::Patches(&i.data), grid_h: i.grid_h, grid_w: i.grid_w })
                .collect();
            let mut positions_ok = true;
            if same && !e["positions"].is_null() {
                let (got, _) = layout(&ids, &images, model.wemm.image_token)?;
                positions_ok = (0..3).all(|axis| {
                    numbers(&e["positions"][axis]).map(|x| x as u32).eq(got.iter().map(|p| p[axis]))
                });
            }
            let t = Instant::now();
            // A reference of different ids cannot be run against its own images.
            let feat = model.encode(b, &[WemmInput { ids: &ids, images: &images, audio: &audio }], &[])?.remove(0);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let want_feat: Vec<f32> = numbers(&e["feat"]).map(|x| x as f32).collect();
            let c = cos(&feat, &want_feat);
            worst = worst.min(c);
            ok &= same && positions_ok && c >= min_cos;
            let shown: String = e["file"].as_str().unwrap_or(text).chars().take(40).collect();
            println!(
                "ids {}{} ({:>4} tokens)  cos {c:.6}  {ms:>8.0} ms  {shown:?}",
                if same { "match " } else { "DIFFER" },
                if positions_ok { "" } else { " positions DIFFER" },
                ids.len()
            );
            drop(audio);
            singles.push((ids, image, mel, feat));
        }
        println!(
            "{kind}: {ids_ok}/{} token ids identical, worst cos {worst:.6} (min {min_cos})",
            entries.len()
        );
        if singles.len() > 1 {
            let images: Vec<Vec<WemmImage<'_>>> = singles
                .iter()
                .map(|(_, image, _, _)| {
                    image
                        .iter()
                        .map(|i| WemmImage { pixels: PatchSource::Patches(&i.data), grid_h: i.grid_h, grid_w: i.grid_w })
                        .collect()
                })
                .collect();
            let audio: Vec<Vec<&[f32]>> = singles
                .iter()
                .map(|(_, _, mel, _)| (!mel.is_empty()).then_some(mel.as_slice()).into_iter().collect())
                .collect();
            let inputs: Vec<WemmInput<'_>> = singles
                .iter()
                .zip(&images)
                .zip(&audio)
                .map(|(((ids, ..), images), audio)| WemmInput { ids, images, audio })
                .collect();
            let packed = model.encode(b, &inputs, &[])?;
            let agree = packed.iter().zip(&singles).map(|(p, s)| cos(p, &s.3)).fold(1.0, f64::min);
            println!("{kind}: packed into one call, worst cos to the single runs {agree:.6}");
            ok &= agree >= 0.9999;
        }
    }
    println!("{}", if ok { "wemm-check ok" } else { "wemm-check FAILED" });
    Ok(if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}
