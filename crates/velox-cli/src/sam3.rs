//! SAM 3.1's point path: `velox import-sam3` (native checkpoint -> .vi), `velox sam3-check`
//! (each stage against a PyTorch reference, and timing) and `velox serve-sam3` (the aimed
//! object's outline over HTTP, the API depth-measure-service had: `GET /health`,
//! `POST /segment_measure {image, point: [x, y] 0-1}`).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::ExitCode;
use std::sync::mpsc::{self, Sender};
use std::time::Instant;

use serde_json::{json, Value};
use velox_core::{Backend, Error, Result};
use velox_models::sam3::{Dump, Sam3};
use velox_weights::Artifact;

use crate::args::Args;
use crate::select::Selected;
use crate::weights::required;

pub fn import(a: &Args) -> Result<ExitCode> {
    let ckpt = Path::new(required(a, "checkpoint")?);
    let output = Path::new(required(a, "output")?);
    let quant = velox_models::qwen3_5::hf::Sam3Quant::parse(a.get("quant").unwrap_or("nvfp4"))?;
    let t0 = Instant::now();
    let r = velox_models::qwen3_5::hf::import_sam3(
        ckpt,
        output,
        quant,
        a.get("keep-bf16").unwrap_or(""),
        &mut |line| eprintln!("[import] {line}"),
    )?;
    for (format, objects, bytes) in &r.formats {
        println!(
            "  {format:<22} {objects:>6} objects {:>7.3} GB",
            *bytes as f64 / 1e9
        );
    }
    println!(
        "wrote {} ({:.3} GB; {} objects, {} bindings) in {:.1}s",
        output.display(),
        r.payload_bytes as f64 / 1e9,
        r.objects,
        r.bindings,
        t0.elapsed().as_secs_f64()
    );
    Ok(ExitCode::SUCCESS)
}

pub fn check(a: &Args) -> Result<ExitCode> {
    match crate::select::backend(a)? {
        Selected::Cpu(b) => check_on(&b, a),
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) if a.get("profile-ops").is_some() => {
            let p = crate::profile::Profiled::new(b);
            let r = check_on(&p, a);
            eprintln!("{}", p.report());
            r
        }
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => check_on(&b, a),
    }
}

fn read_f32(p: &Path) -> Result<Vec<f32>> {
    let raw = std::fs::read(p).map_err(|e| Error::Config(format!("{}: {e}", p.display())))?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// (cosine, max |a - b|, max |b|).
fn compare(a: &[f32], b: &[f32]) -> (f64, f32, f32) {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let md = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    let mb = b.iter().map(|x| x.abs()).fold(0f32, f32::max);
    (dot / (na * nb).max(1e-30), md, mb)
}

/// Measurement hook: VELOX_SAM3_PAUSE=<secs> pauses at a named stage so an
/// outside sampler can read device memory there.
pub(crate) fn pause(stage: &str) {
    if let Some(s) = std::env::var("VELOX_SAM3_PAUSE").ok().and_then(|v| v.parse::<u64>().ok()) {
        eprintln!("PAUSE {stage}");
        std::thread::sleep(std::time::Duration::from_secs(s));
    }
}

fn load<B: Backend>(b: &B, a: &Args) -> Result<Sam3<B>> {
    pause("backend");
    let path = crate::fetch::sam3_artifact(required(a, "artifact")?)?;
    let art = Artifact::open(&path)
        .map_err(|e| Error::Config(e.to_string()))?;
    let t0 = Instant::now();
    let m = Sam3::load(b, &art)?;
    b.synchronize()?;
    eprintln!(
        "sam3 loaded in {:.1}s: {:.1} MB on the device",
        t0.elapsed().as_secs_f64(),
        m.bytes as f64 / 1e6
    );
    Ok(m)
}

fn check_on<B: Backend>(b: &B, a: &Args) -> Result<ExitCode> {
    let mut m = load(b, a)?;
    let dir = Path::new(required(a, "ref")?);
    let pixels = read_f32(&dir.join("pixels_chw.f32"))?;
    let summary: Value = serde_json::from_slice(
        &std::fs::read(dir.join("summary.json")).map_err(|e| Error::Config(e.to_string()))?,
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    let s = m.cfg.image as f32;
    let (px, py) = (
        summary["point"][0].as_f64().unwrap_or(0.5) as f32 * s + 0.5,
        summary["point"][1].as_f64().unwrap_or(0.5) as f32 * s + 0.5,
    );
    let mut dump: Dump = Vec::new();
    let out = m.run(b, &pixels, px, py, Some(&mut dump))?;
    dump.push(("masks".into(), out.masks.concat()));
    dump.push(("iou".into(), out.iou.to_vec()));
    dump.push(("obj".into(), vec![out.object_score]));
    let mut ok = true;
    let min_cos: f64 = a.parse("min-cos", 0.99)?;
    for (name, got) in &dump {
        let p = dir.join(format!("{name}.f32"));
        if !p.exists() {
            continue;
        }
        let want = read_f32(&p)?;
        if want.len() != got.len() {
            println!(
                "{name:<12} length {} vs reference {}",
                got.len(),
                want.len()
            );
            ok = false;
            continue;
        }
        let (c, md, mb) = compare(got, &want);
        let flag = if c < min_cos { "  <-- low" } else { "" };
        ok &= c >= min_cos;
        println!("{name:<12} cos {c:.6}  max|diff| {md:.4} (max|ref| {mb:.3}){flag}");
    }
    let want_iou = read_f32(&dir.join("iou.f32")).unwrap_or_default();
    println!(
        "iou {:?} (ref {:?}), object score {:.3}",
        out.iou, want_iou, out.object_score
    );
    let ref_masks = read_f32(&dir.join("masks.f32")).unwrap_or_default();
    if ref_masks.len() == 4 * out.side * out.side {
        for (i, got) in out.masks.iter().enumerate() {
            let w = &ref_masks[i * out.side * out.side..][..out.side * out.side];
            let agree = got
                .iter()
                .zip(w)
                .filter(|(x, y)| (**x > 0.0) == (**y > 0.0))
                .count() as f64
                / got.len() as f64;
            let area = got.iter().filter(|x| **x > 0.0).count() as f64 / got.len() as f64;
            println!(
                "mask {i}: area {area:.4}, agrees with the reference on {:.3}% of pixels",
                agree * 100.0
            );
        }
    }
    let runs: usize = a.parse("runs", 5)?;
    let mut times = Vec::new();
    for _ in 0..runs {
        let t = Instant::now();
        let o = m.run(b, &pixels, px, py, None)?;
        times.push((t.elapsed().as_secs_f64() * 1e3, o.ms));
    }
    for (t, ms) in &times {
        println!(
            "run {t:.1} ms (vit {:.1}, neck {:.1}, decoder {:.1})",
            ms[0], ms[1], ms[2]
        );
    }
    // Unloaded when idle: the weights in system RAM, then back, must not change a bit.
    let bits = |o: &velox_models::sam3::Sam3Masks| -> Vec<u32> {
        o.masks.concat().iter().chain(&o.iou).map(|v| v.to_bits()).collect()
    };
    let mut report = |name: &str, o: &velox_models::sam3::Sam3Masks| {
        let same = bits(o) == bits(&out);
        ok &= same;
        println!("{name}: {}", if same { "same bits" } else { "DIFFERENT" });
    };
    let freed = m.park(b)?;
    let t = Instant::now();
    let parked = m.run(b, &pixels, px, py, None)?;
    let parked_ms = t.elapsed().as_secs_f64() * 1e3;
    report("from system RAM", &parked);
    let t = Instant::now();
    m.unpark(b)?;
    let back_ms = t.elapsed().as_secs_f64() * 1e3;
    report("brought back", &m.run(b, &pixels, px, py, None)?);
    // Several times over: each return puts the matrices at other addresses, some of them where
    // another matrix was before.
    for i in 2..=4 {
        m.park(b)?;
        m.unpark(b)?;
        report(&format!("brought back, time {i}"), &m.run(b, &pixels, px, py, None)?);
    }
    println!(
        "parked {:.1} MB; a run from system RAM {parked_ms:.1} ms, bringing them back {back_ms:.1} ms",
        freed as f64 / 1e6
    );
    Ok(if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

// --- serving ----------------------------------------------------------------------------------

struct Job {
    rgb: Vec<u8>,
    w: usize,
    h: usize,
    point: (f32, f32),
    reply: Sender<std::result::Result<Value, String>>,
}

pub fn serve(a: &Args) -> Result<ExitCode> {
    match crate::select::backend(a)? {
        Selected::Cpu(b) => serve_on(&b, a),
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => serve_on(&b, a),
    }
}

fn serve_on<B: Backend>(b: &B, a: &Args) -> Result<ExitCode> {
    let m = load(b, a)?;
    pause("weights");
    let host = a.get("host").unwrap_or("0.0.0.0").to_string();
    let port: u16 = a.parse("port", 8021)?;
    // Warm-up: kernels load and the workspace is allocated before the first request.
    let side = m.cfg.image;
    let t = Instant::now();
    m.run(
        b,
        &vec![0f32; 3 * side * side],
        side as f32 / 2.0,
        side as f32 / 2.0,
        None,
    )?;
    eprintln!("warm-up {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    pause("warm");
    let listener = TcpListener::bind((host.as_str(), port))
        .map_err(|e| Error::Config(format!("bind {host}:{port}: {e}")))?;
    eprintln!("serve-sam3 listening on {host}:{port}");
    let (tx, rx) = mpsc::channel::<Job>();
    let info = json!({
        "ok": true, "model": null, "sam3": "sam3.1 (velox)", "sam3_point": true, "sam3_point_error": null,
        "weights_mb": (m.bytes as f64 / 1e6).round(), "engine": "velox",
    });
    std::thread::spawn(move || {
        for conn in listener.incoming().flatten() {
            let (tx, info) = (tx.clone(), info.clone());
            std::thread::spawn(move || {
                if let Err(e) = handle(conn, &tx, &info) {
                    eprintln!("request: {e}");
                }
            });
        }
    });
    // The device is used from this thread only.
    for job in rx {
        let r = segment(b, &m, &job).map_err(|e| e.to_string());
        let _ = job.reply.send(r);
    }
    Ok(ExitCode::SUCCESS)
}

fn segment<B: Backend>(b: &B, m: &Sam3<B>, job: &Job) -> Result<Value> {
    m.segment_point(b, &job.rgb, job.w, job.h, job.point)
}

fn respond(s: &mut TcpStream, status: &str, body: &Value) -> std::io::Result<()> {
    let text = body.to_string();
    write!(
        s,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
        text.len()
    )
}

fn handle(mut conn: TcpStream, tx: &Sender<Job>, info: &Value) -> std::io::Result<()> {
    let mut reader = BufReader::new(conn.try_clone()?);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let (method, path) = (
        parts.next().unwrap_or(""),
        parts.next().unwrap_or("").to_string(),
    );
    let mut len = 0usize;
    loop {
        let mut hl = String::new();
        if reader.read_line(&mut hl)? == 0 || hl == "\r\n" || hl == "\n" {
            break;
        }
        if let Some((k, v)) = hl.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    if len > 64 << 20 {
        return respond(
            &mut conn,
            "413 Payload Too Large",
            &json!({"detail": "body too large"}),
        );
    }
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body)?;
    match (method, path.as_str()) {
        ("GET", "/health") => respond(&mut conn, "200 OK", info),
        ("POST", "/segment_measure") | ("POST", "/segment") => {
            let req: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    return respond(
                        &mut conn,
                        "400 Bad Request",
                        &json!({"detail": e.to_string()}),
                    )
                }
            };
            let image = req["image"].as_str().unwrap_or("");
            let point = (
                req["point"][0].as_f64().unwrap_or(0.5) as f32,
                req["point"][1].as_f64().unwrap_or(0.5) as f32,
            );
            if req["measure"].as_bool() == Some(true) {
                return respond(
                    &mut conn,
                    "422 Unprocessable Entity",
                    &json!({"detail": "no depth model: send measure: false"}),
                );
            }
            let (rgb, w, h) = match velox_frontend::image::decode_data_url(image) {
                Ok(x) => x,
                Err(e) => {
                    return respond(
                        &mut conn,
                        "400 Bad Request",
                        &json!({"detail": e.to_string()}),
                    )
                }
            };
            let (reply, rx) = mpsc::channel();
            if tx
                .send(Job {
                    rgb,
                    w,
                    h,
                    point,
                    reply,
                })
                .is_err()
            {
                return respond(
                    &mut conn,
                    "503 Service Unavailable",
                    &json!({"detail": "engine stopped"}),
                );
            }
            match rx.recv() {
                Ok(Ok(v)) => respond(&mut conn, "200 OK", &v),
                Ok(Err(e)) => respond(
                    &mut conn,
                    "500 Internal Server Error",
                    &json!({"detail": e}),
                ),
                Err(_) => respond(
                    &mut conn,
                    "503 Service Unavailable",
                    &json!({"detail": "engine stopped"}),
                ),
            }
        }
        _ => respond(&mut conn, "404 Not Found", &json!({"detail": "not found"})),
    }
}
