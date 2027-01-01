//! `serve --tts-model-dir <Qwen3-TTS-12Hz-*-CustomVoice>`: Qwen3-TTS beside the chat model in the
//! same process (one CUDA context), answering OpenAI `POST /v1/audio/speech` as a
//! [`velox_serve::SideService`]. One engine thread owns the model and synthesizes requests one at
//! a time; the text embedding table stays in host memory (docs/qwen3_tts.md).

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::Value;
use velox_core::{Backend, Error, KvFormat, Result};
use velox_frontend::PlainTokenizer;
use velox_models::qwen3_tts::{Precision, Qwen3Tts, Sampling, TtsState, Voice};
use velox_serve::{residency, ApiError, ByteStream};

use crate::args::Args;
use crate::select::Selected;

const MODEL_NAME: &str = "qwen3-tts-0.6b";
/// Longest accepted input, in characters (the talker stops at 2,048 frames, about 160 s).
const MAX_INPUT_CHARS: usize = 2000;

pub(crate) struct TtsOpts {
    dir: PathBuf,
    tok_path: PathBuf,
    precision: Precision,
    kv: KvFormat,
    model_id: String,
}

impl TtsOpts {
    /// `--tts-model-dir` (absent, empty or "none": no TTS), `--tts-tokenizer` (default
    /// `<dir>/tokenizer.json`), `--tts-precision nvfp4|bf16|exact`, `--tts-kv-format`,
    /// `--tts-model-id`.
    pub(crate) fn from_args(a: &Args) -> Result<Option<Self>> {
        let Some(dir) = a.get("tts-model-dir").filter(|p| !p.is_empty() && *p != "none") else {
            return Ok(None);
        };
        let dir = PathBuf::from(dir);
        let precision = Precision::parse(a.get("tts-precision").unwrap_or("q8"))?;
        Ok(Some(TtsOpts {
            tok_path: a
                .get("tts-tokenizer")
                .map_or_else(|| dir.join("tokenizer.json"), PathBuf::from),
            dir,
            precision,
            kv: KvFormat::parse(a.get("tts-kv-format").unwrap_or("nvfp4"))?,
            model_id: a.get("tts-model-id").unwrap_or(MODEL_NAME).to_string(),
        }))
    }
}

/// How a streamed response encodes its chunks.
#[derive(Clone, Copy, PartialEq)]
enum StreamFormat {
    /// Raw audio: a WAV header (sizes unknown) then 16-bit PCM, or PCM alone.
    Audio { wav: bool },
    /// OpenAI SSE: `speech.audio.delta` events with base64 16-bit PCM, then `speech.audio.done`.
    Sse,
}

struct Job {
    ids: Vec<u32>,
    voice: Voice,
    sampling: Sampling,
    reply: Sender<std::result::Result<Vec<f32>, String>>,
    /// Streamed: encoded chunks go here as they are vocoded (the reply then carries no audio).
    stream: Option<(Sender<Vec<u8>>, StreamFormat)>,
}

pub(crate) struct TtsService {
    tx: Mutex<Sender<Job>>,
    tok: PlainTokenizer,
    speakers: Vec<String>,
    languages: Vec<String>,
    sample_rate: u32,
    model_id: String,
    engine: std::thread::JoinHandle<()>,
}

struct Ready {
    speakers: Vec<String>,
    languages: Vec<String>,
    sample_rate: u32,
}

impl TtsService {
    /// Loads the model on a new engine thread and returns once it has synthesized a warm-up line.
    pub(crate) fn start(sel: Selected, o: TtsOpts) -> Result<Self> {
        let tok = PlainTokenizer::from_file(&o.tok_path)?;
        let warm = tok.encode("你好。")?;
        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<Ready>>();
        let (dir, precision, kv) = (o.dir, o.precision, o.kv);
        let id = o.model_id.clone();
        let engine = std::thread::Builder::new()
            .name("tts-engine".into())
            .spawn(move || {
                let r = match sel {
                    Selected::Cpu(b) => engine(&b, &id, &dir, precision, kv, &warm, rx, &ready_tx),
                    #[cfg(feature = "cuda")]
                    Selected::Cuda(b) => engine(&b, &id, &dir, precision, kv, &warm, rx, &ready_tx),
                };
                if let Err(e) = r {
                    eprintln!("tts engine stopped: {e}");
                    let _ = ready_tx.send(Err(e));
                }
            })
            .map_err(|e| Error::Backend(format!("tts engine thread: {e}")))?;
        let ready = ready_rx
            .recv()
            .map_err(|_| Error::Backend("tts engine exited during load".into()))??;
        Ok(TtsService {
            tx: Mutex::new(tx),
            tok,
            speakers: ready.speakers,
            languages: ready.languages,
            sample_rate: ready.sample_rate,
            model_id: o.model_id,
            engine,
        })
    }

    /// The validated job of a request (without its reply channels) and its response_format.
    fn parse(
        &self,
        req: &Value,
    ) -> std::result::Result<(Vec<u32>, Voice, Sampling, String), ApiError> {
        if self.engine.is_finished() {
            return Err(ApiError::internal("the speech synthesis engine stopped"));
        }
        let input = req["input"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| ApiError::invalid("'input' must be a non-empty string"))?;
        if input.chars().count() > MAX_INPUT_CHARS {
            return Err(ApiError::invalid(format!(
                "'input' is longer than {MAX_INPUT_CHARS} characters"
            )));
        }
        let speaker = req["voice"].as_str().unwrap_or("vivian").to_lowercase();
        if !self.speakers.contains(&speaker) {
            return Err(ApiError::invalid(format!(
                "unknown voice '{speaker}' (one of: {})",
                self.speakers.join(", ")
            )));
        }
        let language = req["language"].as_str().unwrap_or("auto").to_lowercase();
        if language != "auto" && !self.languages.contains(&language) {
            return Err(ApiError::invalid(format!(
                "unknown language '{language}' (auto or one of: {})",
                self.languages.join(", ")
            )));
        }
        let format = req["response_format"].as_str().unwrap_or("wav");
        if format != "wav" && format != "pcm" {
            return Err(ApiError::invalid("'response_format' must be wav or pcm"));
        }
        let ids = self
            .tok
            .encode(input)
            .map_err(|e| ApiError::internal(e.to_string()))?;
        let seed = req["seed"].as_u64().unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(1, |d| d.as_nanos() as u64)
        });
        let mut sampling = Sampling {
            seed,
            ..Sampling::default()
        };
        if let Some(t) = req["temperature"].as_f64() {
            sampling.temperature = t as f32;
            sampling.sub_temperature = t as f32;
            sampling.greedy = t <= 0.0;
            sampling.sub_greedy = t <= 0.0;
        }
        Ok((
            ids,
            Voice { speaker, language },
            sampling,
            format.to_string(),
        ))
    }

    fn submit(&self, job: Job) -> std::result::Result<(), ApiError> {
        self.tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .send(job)
            .map_err(|_| ApiError::internal("the speech synthesis engine stopped"))
    }

    fn synthesize(&self, req: &Value) -> std::result::Result<(Vec<u8>, &'static str), ApiError> {
        let (ids, voice, sampling, format) = self.parse(req)?;
        let (reply, rx) = mpsc::channel();
        self.submit(Job {
            ids,
            voice,
            sampling,
            reply,
            stream: None,
        })?;
        let wav = rx
            .recv()
            .map_err(|_| ApiError::internal("the speech synthesis engine stopped"))?
            .map_err(ApiError::internal)?;
        Ok(if format == "pcm" {
            (pcm16(&wav), "audio/pcm")
        } else {
            (crate::tts::wav_bytes(&wav, self.sample_rate), "audio/wav")
        })
    }

    /// A streamed request: the engine sends encoded chunks as it vocodes them.
    fn stream(&self, req: &Value) -> std::result::Result<ByteStream, ApiError> {
        let (ids, voice, sampling, format) = self.parse(req)?;
        let (fmt, content_type) = if req["stream_format"].as_str() == Some("sse") {
            (StreamFormat::Sse, "text/event-stream")
        } else if format == "pcm" {
            (StreamFormat::Audio { wav: false }, "audio/pcm")
        } else {
            (StreamFormat::Audio { wav: true }, "audio/wav")
        };
        let (chunk_tx, chunks) = mpsc::channel();
        let (reply, _done) = mpsc::channel();
        self.submit(Job {
            ids,
            voice,
            sampling,
            reply,
            stream: Some((chunk_tx, fmt)),
        })?;
        Ok(ByteStream {
            content_type,
            chunks,
        })
    }
}

/// A WAV header for a stream of unknown length (sizes at their maximum, as players expect).
fn wav_stream_header(rate: u32) -> Vec<u8> {
    let mut h = crate::tts::wav_bytes(&[], rate);
    h[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    h[40..44].copy_from_slice(&(u32::MAX - 36).to_le_bytes());
    h
}

fn sse_event(v: &Value) -> Vec<u8> {
    format!("data: {v}\n\n").into_bytes()
}

fn pcm16(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|&s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn engine<B: Backend>(
    b: &B,
    model_id: &str,
    dir: &std::path::Path,
    precision: Precision,
    kv: KvFormat,
    warm: &[u32],
    rx: Receiver<Job>,
    ready: &Sender<Result<Ready>>,
) -> Result<()> {
    let (t, change) = (Instant::now(), residency::load(b.device_in_use()));
    let mut m = Qwen3Tts::load(b, dir, precision)?;
    m.kv = kv;
    let mut st = TtsState::default();
    let mut speakers: Vec<String> = m.cfg.speakers.keys().cloned().collect();
    speakers.sort();
    let mut languages: Vec<String> = m.cfg.languages.keys().cloned().collect();
    languages.sort();
    let warm_voice = Voice {
        speaker: speakers.first().cloned().unwrap_or_default(),
        language: "auto".into(),
    };
    let s = m.synthesize(
        b,
        &mut st,
        warm,
        &warm_voice,
        &Sampling {
            greedy: true,
            sub_greedy: true,
            max_frames: 16,
            ..Sampling::default()
        },
        None,
        None,
    )?;
    eprintln!(
        "tts: {} weights {:.0} MB + codec {:.0} MB ({:?} / {:?}, KV {kv}), loaded and warmed in {:.1}s ({} warm-up frames)",
        dir.display(),
        m.lm_bytes as f64 / 1e6,
        m.codec_bytes as f64 / 1e6,
        precision.lm,
        precision.codec,
        t.elapsed().as_secs_f64(),
        s.frames
    );
    residency::loaded(model_id, "text_to_speech", m.lm_bytes + m.codec_bytes, 0, change, b.device_in_use());
    let _ = ready.send(Ok(Ready {
        speakers,
        languages,
        sample_rate: m.cfg.codec.sample_rate,
    }));
    for job in rx {
        let _running = residency::running(model_id);
        let t = Instant::now();
        let rate = m.cfg.codec.sample_rate;
        let mut first: Option<f64> = None;
        let r = match &job.stream {
            None => m.synthesize(b, &mut st, &job.ids, &job.voice, &job.sampling, None, None),
            Some((tx, fmt)) => {
                let fmt = *fmt;
                if let StreamFormat::Audio { wav: true } = fmt {
                    let _ = tx.send(wav_stream_header(rate));
                }
                let mut on_audio = |chunk: &[f32]| {
                    first.get_or_insert_with(|| t.elapsed().as_secs_f64() * 1e3);
                    let pcm = pcm16(chunk);
                    let bytes = match fmt {
                        StreamFormat::Audio { .. } => pcm,
                        StreamFormat::Sse => sse_event(&serde_json::json!({
                            "type": "speech.audio.delta",
                            "audio": crate::replay::base64(&pcm),
                        })),
                    };
                    // A send fails once the client is gone: stop generating.
                    tx.send(bytes).is_ok()
                };
                let r = m.synthesize(
                    b,
                    &mut st,
                    &job.ids,
                    &job.voice,
                    &job.sampling,
                    None,
                    Some(&mut on_audio),
                );
                if fmt == StreamFormat::Sse {
                    let done = match &r {
                        Ok(_) => serde_json::json!({"type": "speech.audio.done"}),
                        Err(e) => {
                            serde_json::json!({"type": "error", "error": {"message": e.to_string()}})
                        }
                    };
                    let _ = tx.send(sse_event(&done));
                }
                r
            }
        };
        match r {
            Ok(s) => {
                let secs = s.wav.len() as f64 / f64::from(s.sample_rate);
                eprintln!(
                    "tts: {} tokens -> {} frames {secs:.2} s audio in {:.0} ms{} (prefill {:.0}, generate {:.0}, vocode {:.0})",
                    job.ids.len(),
                    s.frames,
                    t.elapsed().as_secs_f64() * 1e3,
                    first.map_or_else(String::new, |f| format!(", first audio {f:.0} ms")),
                    s.prefill.as_secs_f64() * 1e3,
                    s.generate.as_secs_f64() * 1e3,
                    s.vocode.as_secs_f64() * 1e3,
                );
                let _ = job.reply.send(Ok(s.wav));
            }
            Err(e) => {
                let msg = e.to_string();
                let _ = job.reply.send(Err(msg.clone()));
                // A device error leaves the context unusable: stop, so /health reports it.
                if matches!(e, Error::Backend(_)) {
                    return Err(e);
                }
            }
        }
    }
    Ok(())
}

impl velox_serve::SideService for TtsService {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn chat(&self, _request: &Value) -> std::result::Result<Value, ApiError> {
        Err(ApiError::invalid(format!(
            "{} is a speech synthesis model: use POST /v1/audio/speech",
            self.model_id
        )))
    }

    fn speech(&self, request: &Value) -> Option<std::result::Result<(Vec<u8>, &'static str), ApiError>> {
        Some(self.synthesize(request))
    }

    fn speech_stream(&self, request: &Value) -> Option<std::result::Result<ByteStream, ApiError>> {
        if self.engine.is_finished() {
            return Some(Err(ApiError::internal(
                "the speech synthesis engine stopped",
            )));
        }
        Some(self.stream(request))
    }

    fn lost(&self) -> Option<String> {
        self.engine
            .is_finished()
            .then(|| "the speech synthesis engine stopped".to_string())
    }
}
