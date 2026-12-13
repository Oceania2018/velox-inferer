//! `velox tts --model-dir <Qwen3-TTS-12Hz-*-CustomVoice> --text <text> --out <wav>`: synthesizes
//! speech with Qwen3-TTS on the selected backend and writes a 16-bit mono WAV. `--codes <u32
//! file>` vocodes given `[frames, 16]` codes instead (codec check); `--dump <dir>` writes the
//! prompt rows, first logits, codes and waveform as little-endian f32 / u32 for comparison with
//! the reference (docs/qwen3_tts.md).

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use velox_core::{Backend, Error, KvFormat, Result};
use velox_frontend::PlainTokenizer;
use velox_models::qwen3_tts::{
    CodecWorkspace, GenTrace, Precision, Qwen3Tts, Sampling, TtsState, Voice, STREAM_CONTEXT,
};

use crate::args::Args;
use crate::select::Selected;

pub fn run(a: &Args) -> Result<ExitCode> {
    match crate::select::backend(a)? {
        Selected::Cpu(b) => tts(&b, a),
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => tts(&b, a),
    }
}

fn io(p: &Path, e: std::io::Error) -> Error {
    Error::Config(format!("{}: {e}", p.display()))
}

fn write_f32(p: &Path, v: &[f32]) -> Result<()> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(p, bytes).map_err(|e| io(p, e))
}

fn write_u32(p: &Path, v: &[u32]) -> Result<()> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(p, bytes).map_err(|e| io(p, e))
}

fn write_wav(p: &Path, samples: &[f32], rate: u32) -> Result<()> {
    std::fs::write(p, wav_bytes(samples, rate)).map_err(|e| io(p, e))
}

/// A 16-bit PCM mono WAV file.
pub fn wav_bytes(samples: &[f32], rate: u32) -> Vec<u8> {
    let data = (samples.len() * 2) as u32;
    let mut w = Vec::with_capacity(44 + data as usize);
    w.extend(b"RIFF");
    w.extend((36 + data).to_le_bytes());
    w.extend(b"WAVEfmt ");
    w.extend(16u32.to_le_bytes());
    w.extend(1u16.to_le_bytes());
    w.extend(1u16.to_le_bytes());
    w.extend(rate.to_le_bytes());
    w.extend((rate * 2).to_le_bytes());
    w.extend(2u16.to_le_bytes());
    w.extend(16u16.to_le_bytes());
    w.extend(b"data");
    w.extend(data.to_le_bytes());
    for &s in samples {
        w.extend(((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    w
}

fn tts<B: Backend>(b: &B, a: &Args) -> Result<ExitCode> {
    let dir = PathBuf::from(
        a.get("model-dir")
            .ok_or_else(|| Error::Config("--model-dir is required".into()))?,
    );
    let out = PathBuf::from(a.get("out").unwrap_or("tts.wav"));
    let p = Precision::parse(a.get("precision").unwrap_or("q8"))?;
    let dump = a.get("dump").map(PathBuf::from);
    if let Some(d) = &dump {
        std::fs::create_dir_all(d).map_err(|e| io(d, e))?;
    }
    println!("backend {}", b.describe());
    let t0 = Instant::now();
    let mut m = Qwen3Tts::load(b, &dir, p)?;
    m.kv = KvFormat::parse(a.get("kv-format").unwrap_or("nvfp4"))?;
    b.synchronize()?;
    println!(
        "loaded in {:.1?}: lm {:.0} MB ({:?}), codec {:.0} MB ({:?}), KV {}, text embedding {:.0} MB on the host",
        t0.elapsed(),
        m.lm_bytes as f64 / 1e6,
        p.lm,
        m.codec_bytes as f64 / 1e6,
        p.codec,
        m.kv,
        (m.cfg.text_vocab * m.cfg.text_hidden * 2) as f64 / 1e6,
    );
    let rate = m.cfg.codec.sample_rate;

    if let Some(codes) = a.get("codes") {
        let cp = Path::new(codes);
        let raw = std::fs::read(cp).map_err(|e| io(cp, e))?;
        let codes: Vec<u32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let mut ws = CodecWorkspace::default();
        let t = Instant::now();
        let wav = m.codec().decode(b, &mut ws, &codes)?;
        let el = t.elapsed();
        let secs = wav.len() as f64 / f64::from(rate);
        println!(
            "vocoded {} frames -> {secs:.2} s in {:.1} ms ({:.0}x realtime)",
            codes.len() / m.cfg.groups,
            el.as_secs_f64() * 1e3,
            secs / el.as_secs_f64()
        );
        write_wav(&out, &wav, rate)?;
        if let Some(d) = &dump {
            write_f32(&d.join("wav.f32"), &wav)?;
        }
        println!("wrote {}", out.display());
        return Ok(ExitCode::SUCCESS);
    }

    let tok_path = a
        .get("tokenizer")
        .map_or_else(|| dir.join("tokenizer.json"), PathBuf::from);
    let tok = PlainTokenizer::from_file(&tok_path)?;
    let text = a
        .get("text")
        .ok_or_else(|| Error::Config("--text is required".into()))?;
    let ids = tok.encode(text)?;
    let voice = Voice {
        speaker: a.get("speaker").unwrap_or("vivian").into(),
        language: a.get("language").unwrap_or("auto").into(),
    };
    let greedy = a.get("greedy").is_some_and(|v| v != "0" && v != "false");
    let sp = Sampling {
        greedy,
        sub_greedy: greedy,
        seed: a.parse("seed", 1)?,
        max_frames: a.parse("max-frames", 0)?,
        temperature: a.parse("temperature", 0.9)?,
        sub_temperature: a.parse("temperature", 0.9)?,
        repetition_penalty: a.parse("repetition-penalty", 1.05)?,
        streaming: a.get("streaming").is_some_and(|v| v != "0" && v != "false"),
        stream_context: a.parse("stream-context", STREAM_CONTEXT)?,
        ..Sampling::default()
    };
    let repeat: usize = a.parse("repeat", 1)?;
    let stream = a.get("stream").is_some_and(|v| v != "0" && v != "false");
    let mut st = TtsState::default();
    for run in 0..repeat {
        let mut tr = GenTrace::default();
        let t = Instant::now();
        let mut first: Option<std::time::Duration> = None;
        let mut chunks = 0;
        let mut on_audio = |_: &[f32]| {
            first.get_or_insert_with(|| t.elapsed());
            chunks += 1;
            true
        };
        let s = m.synthesize(
            b,
            &mut st,
            &ids,
            &voice,
            &sp,
            dump.is_some().then_some(&mut tr),
            stream.then_some(&mut on_audio as &mut dyn FnMut(&[f32]) -> bool),
        )?;
        let secs = s.wav.len() as f64 / f64::from(s.sample_rate);
        let total = s.prefill + s.generate + s.vocode;
        if let Some(f) = first {
            // How far the chunked (streamed) audio is from one decode of all the codes.
            let whole = m
                .codec()
                .decode(b, &mut CodecWorkspace::default(), &s.codes)?;
            let diff = whole
                .iter()
                .zip(&s.wav)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            let (sig, err) = whole
                .iter()
                .zip(&s.wav)
                .fold((0f64, 0f64), |(sg, er), (x, y)| {
                    (sg + f64::from(*x).powi(2), er + f64::from(x - y).powi(2))
                });
            let snr = 10.0 * (sig / err.max(1e-30)).log10();
            println!(
                "run {run}: stream {chunks} chunks (context {}), first audio after {:.1} ms; streamed vs whole decode: SNR {snr:.1} dB, max diff {diff:.2e} ({} vs {} samples)",
                sp.stream_context,
                f.as_secs_f64() * 1e3,
                s.wav.len(),
                whole.len()
            );
        }
        println!(
            "run {run}: {} text tokens -> {} frames, {secs:.2} s audio | prefill {:.1} ms | generate {:.1} ms ({:.1} ms/frame) | vocode {:.1} ms | total {:.1} ms = {:.1}x realtime",
            ids.len(),
            s.frames,
            s.prefill.as_secs_f64() * 1e3,
            s.generate.as_secs_f64() * 1e3,
            s.generate.as_secs_f64() * 1e3 / s.frames.max(1) as f64,
            s.vocode.as_secs_f64() * 1e3,
            total.as_secs_f64() * 1e3,
            secs / total.as_secs_f64(),
        );
        if run + 1 == repeat {
            write_wav(&out, &s.wav, s.sample_rate)?;
            println!("wrote {}", out.display());
            if let Some(d) = &dump {
                write_u32(&d.join("text_ids.u32"), &ids)?;
                write_f32(&d.join("prefill_embeds.f32"), &tr.prefill_embeds)?;
                write_f32(&d.join("talker_logits.f32"), &tr.talker_logits.concat())?;
                write_f32(&d.join("predictor_logits.f32"), &tr.predictor_logits.concat())?;
                write_u32(&d.join("codes.u32"), &s.codes)?;
                write_f32(&d.join("wav.f32"), &s.wav)?;
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}
