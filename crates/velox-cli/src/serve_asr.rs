//! `velox serve-asr`: Qwen3-ASR behind llama-server's `/v1/chat/completions` (what the qwen3-asr
//! sidecar sends: a WAV in an `input_audio` part, an optional system context and an optional
//! assistant prefix `language X<asr_text>`). The response content is the prefix plus the
//! transcription, as llama-server returns it.
//!
//! Request threads parse JSON, decode the WAV and compute the log-mel on the host; one engine
//! thread owns the device: it encodes and prefills new requests between steps and advances every
//! active request with one batched decode step (docs/qwen3_asr.md).

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use velox_core::{Backend, Error, Result};
use velox_frontend::PlainTokenizer;
use velox_serve::residency;
use velox_models::qwen3_asr::mel::{MelFrontend, SAMPLE_RATE};
use velox_models::qwen3_asr::{
    biased_argmax, is_stop, BatchWorkspace, KvPool, PoolSeq, Qwen3Asr, AUDIO_PAD, IM_END,
    MAX_BATCH, PREFILL_ROWS, VERIFY_ROWS,
};

use crate::args::Args;
use crate::select::Selected;

const MODEL_NAME: &str = "qwen3-asr-1.7b";
const MAX_BODY: usize = 64 << 20;

/// A transcription request, ready for the device.
struct Job {
    prompt: Vec<u32>,
    mel: Vec<f32>,
    frames: usize,
    max_new: usize,
    /// Scheduling class from the request's `priority` (0 = most urgent, the default). The qwen3-asr
    /// sidecar sends 0 for a realtime final, 1 for batch files and 2 for partials (provisional text
    /// the next partial or the final replaces). See `admissible`.
    priority: u8,
    /// Tokens the request expects to produce, from its `draft` field (the sidecar sends a final the
    /// last partial of the same speech): verified in the decode steps, never trusted (see
    /// `Qwen3Asr::step_batch_draft`), so they change how fast the output comes, not what it is.
    draft: Vec<u32>,
    /// From the request's `languages` (when it sends no assistant prefix): the token of each
    /// allowed language name. The prompt then ends in `language`, and the first output token is
    /// the allowed name the model scores highest instead of the greedy pick over every language.
    languages: Vec<u32>,
    /// From the request's `logit_bias` (see [`parse_logit_bias`]): (token, bias) pairs added to
    /// this request's logits before every greedy pick, its first token included. A biased request
    /// runs without its draft and reads a logits row back per step (`Qwen3Asr::step_batch_biased`).
    bias: Vec<(u32, f32)>,
    received: Instant,
    reply: Sender<std::result::Result<Done, String>>,
}

struct Done {
    ids: Vec<u32>,
    prompt_tokens: usize,
    truncated: bool,
    /// From the request reaching the engine queue to its last token.
    queued: std::time::Duration,
}

/// What runs Qwen3-ASR: its files and the engine's limits. `serve-asr` takes them as `--gguf`,
/// `--mmproj`, ...; `serve` as `--asr-gguf`, `--asr-mmproj`, ... (see [`AsrService`]).
pub(crate) struct AsrOpts {
    text: PathBuf,
    mmproj: PathBuf,
    tok_path: PathBuf,
    max_batch: usize,
    default_max_new: usize,
    kv_rows: usize,
    kv_format: velox_core::KvFormat,
    model_id: String,
}

impl AsrOpts {
    /// The options under `prefix` (`""` or `"asr-"`); None when `--{prefix}gguf` is absent,
    /// empty or "none".
    pub(crate) fn from_args(a: &Args, prefix: &str) -> Result<Option<Self>> {
        let key = |k: &str| format!("{prefix}{k}");
        let Some(text) = a.get(&key("gguf")).filter(|p| !p.is_empty() && *p != "none") else {
            return Ok(None);
        };
        let need = |k: &str| {
            a.get(&key(k)).map(PathBuf::from).ok_or_else(|| {
                Error::Config(format!("--{} is required with --{}", key(k), key("gguf")))
            })
        };
        Ok(Some(AsrOpts {
            text: PathBuf::from(text),
            mmproj: need("mmproj")?,
            tok_path: need("tokenizer")?,
            max_batch: a.parse(&key("max-batch"), MAX_BATCH)?,
            default_max_new: a.parse(&key("max-tokens"), 512)?,
            // KV bytes per row are layers * 2 * kv_heads * KvFormat::row_bytes(head_dim): for
            // 1.7B, fp8 (K Hadamard-rotated, E4M3 with one scale per row) 63 KB, f32 224 KB. fp8
            // keeps accuracy (LibriSpeech test-clean WER 1.91% vs 1.89% f32) and its attention is
            // faster; nvfp4 does not (7.3%, see docs/qwen3_asr.md).
            kv_rows: a.parse(&key("kv-rows"), 8192)?,
            kv_format: velox_core::KvFormat::parse(a.get(&key("kv-format")).unwrap_or("fp8"))?,
            model_id: a.get(&key("model-id")).unwrap_or(MODEL_NAME).to_string(),
        }))
    }
}

/// Qwen3-ASR on its own engine thread, which binds the device and owns the model, its KV pool and
/// workspaces; requests reach it through a channel. `serve-asr` puts it behind its own HTTP
/// server; `serve --asr-gguf` beside the chat model in the same process (one CUDA context, no
/// second set of workspaces), as a [`velox_serve::SideService`].
pub(crate) struct AsrService {
    tx: Mutex<Sender<Job>>,
    tok: Arc<PlainTokenizer>,
    mel: Arc<MelFrontend>,
    default_max_new: usize,
    model_id: String,
    engine: std::thread::JoinHandle<()>,
}

impl AsrService {
    /// Loads the model on a new engine thread and returns once it is warmed up.
    pub(crate) fn start(sel: Selected, o: AsrOpts) -> Result<Self> {
        let tok = Arc::new(PlainTokenizer::from_file(&o.tok_path)?);
        let warm_prompt = tok.encode(
            "<|im_start|>system
<|im_end|>
<|im_start|>user
<|audio_start|><|audio_pad|><|audio_end|><|im_end|>
<|im_start|>assistant
language English<asr_text>",
        )?;
        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<()>>();
        let (text, mmproj, max_batch, kv_rows, kv_format) =
            (o.text, o.mmproj, o.max_batch, o.kv_rows, o.kv_format);
        let id = o.model_id.clone();
        let engine = std::thread::Builder::new()
            .name("asr-engine".into())
            .spawn(move || {
                let r = match sel {
                    Selected::Cpu(b) => engine(
                        &b, &id, &text, &mmproj, rx, max_batch, kv_rows, kv_format, warm_prompt,
                        &ready_tx,
                    ),
                    #[cfg(feature = "cuda")]
                    Selected::Cuda(b) => engine(
                        &b, &id, &text, &mmproj, rx, max_batch, kv_rows, kv_format, warm_prompt,
                        &ready_tx,
                    ),
                };
                if let Err(e) = r {
                    eprintln!("asr engine stopped: {e}");
                    let _ = ready_tx.send(Err(e));
                }
            })
            .map_err(|e| Error::Backend(format!("asr engine thread: {e}")))?;
        ready_rx
            .recv()
            .map_err(|_| Error::Backend("asr engine exited during load".into()))??;
        Ok(AsrService {
            tx: Mutex::new(tx),
            tok,
            mel: Arc::new(MelFrontend::new()),
            default_max_new: o.default_max_new,
            model_id: o.model_id,
            engine,
        })
    }

    /// Whether the engine thread has ended (a device error): nothing more can be served.
    fn stopped(&self) -> bool {
        self.engine.is_finished()
    }

    /// One chat completion request (see [`chat`]).
    fn complete(&self, req: &Value) -> std::result::Result<Value, (u16, String)> {
        let tx = self.tx.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let _running = residency::running(&self.model_id);
        chat(req, &tx, &self.tok, &self.mel, self.default_max_new, &self.model_id)
    }
}

impl velox_serve::SideService for AsrService {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn lost(&self) -> Option<String> {
        self.stopped().then(|| "the speech recognition engine stopped".to_string())
    }

    fn chat(&self, request: &Value) -> std::result::Result<Value, velox_serve::ApiError> {
        if self.stopped() {
            return Err(velox_serve::ApiError::internal("the speech recognition engine stopped"));
        }
        self.complete(request).map_err(|(code, msg)| match code {
            400 => velox_serve::ApiError::invalid(msg),
            _ => velox_serve::ApiError::internal(msg),
        })
    }
}

pub fn run(a: &Args) -> Result<ExitCode> {
    let host = a.get("host").unwrap_or("0.0.0.0").to_string();
    let port: u16 = a.parse("port", 8080)?;
    let o = AsrOpts::from_args(a, "")?
        .ok_or_else(|| Error::Config("--gguf is required".into()))?;
    let max_batch = o.max_batch;
    let svc = Arc::new(AsrService::start(crate::select::backend(a)?, o)?);
    let listener = TcpListener::bind((host.as_str(), port))
        .map_err(|e| Error::Config(format!("bind {host}:{port}: {e}")))?;
    eprintln!(
        "serve-asr listening on {host}:{port} (max batch {max_batch}) | {}",
        velox_serve::build_info::describe()
    );
    for stream in listener.incoming() {
        if svc.stopped() {
            break;
        }
        let Ok(stream) = stream else { continue };
        let svc = svc.clone();
        std::thread::spawn(move || {
            let _ = connection(stream, &svc);
        });
    }
    Ok(ExitCode::FAILURE)
}

/// KV rows reserved for a request's output: ASR output is bounded by the audio (about 3 tokens
/// per second of speech; twice that plus a margin), capped by the request's max_tokens.
fn output_reserve(frames: usize, max_new: usize) -> usize {
    let seconds = frames.div_ceil(100);
    (seconds * 6 + 32).min(max_new)
}

struct Active {
    seq: PoolSeq,
    job: Job,
    ids: Vec<u32>,
    last: u32,
    /// Output tokens this sequence may still produce in its KV range.
    room: usize,
    /// Where the job's draft continues after `ids` (`None` while the output has left it), and
    /// where to search for it again (see `anchor`).
    draft_at: Option<usize>,
    draft_from: usize,
}

impl Active {
    /// Re-aligns the draft with the output after new ids.
    fn follow_draft(&mut self) {
        if self.job.draft.is_empty() {
            return;
        }
        self.draft_at = anchor(&self.job.draft, &self.ids, self.draft_from);
        if let Some(at) = self.draft_at {
            self.draft_from = at;
        }
    }

    /// Records one produced id; true when the sequence is done (`truncated` set when cut short).
    fn push(&mut self, id: u32, truncated: &mut bool) -> bool {
        if is_stop(id) {
            return true;
        }
        self.ids.push(id);
        self.last = id;
        self.room -= 1;
        *truncated = self.ids.len() >= self.job.max_new || self.room == 0;
        *truncated
    }
}

/// Draft tokens fed per sequence per step at most.
const DRAFT_MAX: usize = 24;

/// Draft tokens each active sequence feeds this step: the rows a step has beyond one per
/// sequence go to the most urgent sequences first (a final before the partials decoding next to
/// it), each within its draft, its KV range and its token limit.
fn draft_lens(active: &[Active]) -> Vec<usize> {
    let mut lens = vec![0; active.len()];
    let mut budget = VERIFY_ROWS.saturating_sub(active.len());
    let mut order: Vec<usize> = (0..active.len()).collect();
    order.sort_by_key(|&i| active[i].job.priority);
    for i in order {
        let a = &active[i];
        let Some(at) = a.draft_at else { continue };
        let k = DRAFT_MAX
            .min(budget)
            .min(a.job.draft.len() - at)
            .min(a.seq.capacity() - a.seq.pos - 1)
            .min(a.job.max_new.saturating_sub(a.ids.len() + 1));
        lens[i] = k;
        budget -= k;
    }
    lens
}

/// Where `draft` continues after the output `ids`: just past the first place, at or after
/// `from` (less a little slack, as the output may repeat a word the draft already passed), where
/// it holds the output's last 3 tokens, else its last 2, else its last one. A transcription of
/// the same speech mostly agrees with the output, with words changed here and there; after each
/// change this finds where they agree again.
fn anchor(draft: &[u32], ids: &[u32], from: usize) -> Option<usize> {
    for n in (1..=ids.len().min(3)).rev() {
        let tail = &ids[ids.len() - n..];
        let start = from.saturating_sub(n + 2);
        if let Some(j) = draft.get(start..)?.windows(n).position(|w| w == tail) {
            return Some(start + j + n);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
/// Parks the ASR weights (see `Qwen3Asr::park`) and drops the graphs that read them.
/// How long a request waits for the parked weights' device memory ([`velox_core::parked`]).
const ROOM_WAIT: Duration = Duration::from_millis(500);

fn park<B: Backend>(b: &B, m: &mut Qwen3Asr<B>, id: &str, why: &str) {
    let change = residency::change();
    match m.park(b).and_then(|n| b.forget_graphs().map(|_| n)) {
        Ok(n) => {
            eprintln!("[side] asr to system RAM {why} ({:.2} GB of device memory free)", n as f64 / 1e9);
            residency::unloaded(id, n, change);
        }
        Err(e) => eprintln!("[side] asr park failed: {e}"),
    }
}

fn engine<B: Backend>(
    b: &B,
    model_id: &str,
    text: &std::path::Path,
    mmproj: &std::path::Path,
    rx: Receiver<Job>,
    max_batch: usize,
    kv_rows: usize,
    kv_format: velox_core::KvFormat,
    warm_prompt: Vec<u32>,
    ready: &Sender<Result<()>>,
) -> Result<()> {
    b.bind_thread()?;
    let (t0, change) = (Instant::now(), residency::load(b.device_in_use()));
    let mut m = Qwen3Asr::load(b, text, mmproj)?;
    // VELOX_SIDE_PARK_IDLE_S: resident from the start, so the chat model sizes its memory beside
    // them; idle that long, the weights go to system RAM until the next request.
    let park_idle = velox_engine::side_park_idle();
    let mut last_use = Instant::now();
    let mut bw = BatchWorkspace::new(b, &m)?;
    let mut pool = KvPool::new(b, &m.cfg, kv_rows, kv_format)?;
    eprintln!(
        "loaded {:.2} GB in {:.1?} on {}; KV pool {kv_rows} rows {kv_format} ({:.0} MB)",
        m.bytes as f64 / 1e9,
        t0.elapsed(),
        b.describe(),
        pool.bytes(&m.cfg) as f64 / 1e6
    );
    residency::loaded(model_id, "speech_to_text", m.bytes, 0, change, b.device_in_use());
    {
        let t = Instant::now();
        let mut ws = m.decoder_workspace()?;
        m.warm_steps(b, &mut pool, &mut ws, &mut bw)?;
        eprintln!("decode steps recorded in {:.1?}", t.elapsed());
    }
    let mut waiting: VecDeque<Job> = VecDeque::new();
    let mut active: Vec<Active> = Vec::new();
    let mut steps = 0u64;
    // Warm-up before serving: kernels load lazily, which cost the first requests ~25%. Synthetic
    // 10 s clips with staggered limits end one by one, so admission and decoding run as they will
    // on requests, at every batch size from WARM down to 1.
    let warm_n = max_batch.min(16);
    let (warm_tx, warm_rx) = mpsc::channel();
    {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let pcm: Vec<i16> = (0..10 * SAMPLE_RATE)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 40) as i32 % 2000) as i16
            })
            .collect();
        let frames = MelFrontend::frames(pcm.len());
        let mel = m.mel().compute(&pcm);
        for i in 0..warm_n {
            waiting.push_back(Job {
                prompt: warm_prompt.clone(),
                mel: mel.clone(),
                frames,
                max_new: i + 2,
                priority: 0,
                draft: Vec::new(),
                languages: Vec::new(),
                bias: Vec::new(),
                received: Instant::now(),
                reply: warm_tx.clone(),
            });
        }
    }
    drop(warm_tx);
    let (mut warm_left, t_warm) = (warm_n, Instant::now());
    let mut serving = false;
    // `VELOX_ASR_PHASES`: wall time spent admitting (encode + prefill) vs decoding, by decode batch
    // size, printed whenever the engine goes idle. Both phases end in a host readback, so the split
    // is exact with graphs on.
    let phases = std::env::var_os("VELOX_ASR_PHASES").is_some();
    let mut ph = Phases::default();
    loop {
        // Take what arrived: block while idle.
        if active.is_empty() && waiting.is_empty() {
            if phases && serving {
                ph.report();
            }
            let got = match park_idle.filter(|_| serving && !m.is_parked()) {
                Some(idle) => {
                    let left = (last_use + idle).saturating_duration_since(Instant::now());
                    match rx.recv_timeout(left) {
                        Ok(j) => Some(j),
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            park(b, &mut m, model_id, &format!("unused for {} s", idle.as_secs()));
                            continue;
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => None,
                    }
                }
                None => rx.recv().ok(),
            };
            match got {
                Some(j) => waiting.push_back(j),
                None => return Ok(()),
            }
        }
        loop {
            match rx.try_recv() {
                Ok(j) => waiting.push_back(j),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) if active.is_empty() && waiting.is_empty() => {
                    return Ok(())
                }
                Err(TryRecvError::Disconnected) => break,
            }
        }
        if !waiting.is_empty() || !active.is_empty() {
            last_use = Instant::now();
            if m.is_parked() && serving {
                let (t, change) = (Instant::now(), residency::change());
                // The chat model may be using the room; it gives it back between two steps. When
                // it cannot, this batch reads the weights from system RAM.
                let claim = velox_core::parked::claim(m.parked_bytes(b));
                let back = match claim.wait(ROOM_WAIT) {
                    true => m.unpark(b),
                    false => Err(Error::Backend("no device memory free yet".into())),
                };
                match back.and_then(|n| b.forget_graphs().map(|_| n)) {
                    Ok(n) => {
                        eprintln!(
                            "[side] asr back in device memory ({:.2} GB) in {:.1} ms",
                            n as f64 / 1e9,
                            t.elapsed().as_secs_f64() * 1e3
                        );
                        residency::reloaded(model_id, n, change);
                    }
                    // Still runs, reading its weights from system RAM.
                    Err(e) => eprintln!("[side] asr stays in system RAM: {e}"),
                }
            }
        }
        // Admit by priority, then arrival, while the batch and the pool have room: one encoder pass
        // and one prefill pass for a group (prompts within PREFILL_ROWS, every clip at least a
        // second long, one priority); a prompt longer than that, or a shorter clip, goes alone on
        // the chunked path.
        waiting.make_contiguous().sort_by_key(|j| j.priority);
        let urgent = active.iter().map(|a| a.job.priority).min();
        let mut group: Vec<(PoolSeq, Job)> = Vec::new();
        let mut rows = 0;
        while active.len() + group.len() < max_batch && group.len() < ADMIT_MAX {
            let Some(job) = waiting.front() else { break };
            if !admissible(job.priority, urgent, group.first().map(|g| g.1.priority)) {
                break;
            }
            let prompt_rows = job.prompt.len() - 1 + m.cfg.enc.tokens(job.frames);
            let need = prompt_rows + output_reserve(job.frames, job.max_new) + 2;
            if need > pool.rows() {
                let job = waiting.pop_front().expect("front");
                let _ = job.reply.send(Err(format!(
                    "request needs {need} KV rows, the pool has {}",
                    pool.rows()
                )));
                continue;
            }
            let alone = prompt_rows > PREFILL_ROWS || job.frames < m.cfg.enc.chunk_frames;
            if !group.is_empty() && (alone || rows + prompt_rows > PREFILL_ROWS) {
                break;
            }
            let Some(seq) = pool.alloc(need) else { break };
            let job = waiting.pop_front().expect("front");
            rows += prompt_rows;
            group.push((seq, job));
            if alone {
                break;
            }
        }
        if !group.is_empty() {
            let replies: Vec<_> = group.iter().map(|g| g.1.reply.clone()).collect();
            let (t, n, rows0) = (Instant::now(), group.len(), rows);
            let mut enc_s = 0.0;
            let admitted = admit_group(
                b,
                &m,
                &mut pool,
                &mut bw,
                group,
                phases.then_some(&mut enc_s),
            );
            if serving {
                ph.admit(t.elapsed().as_secs_f64(), n, rows0);
                ph.enc_s += enc_s;
            }
            match admitted {
                Ok(done) => active.extend(done),
                Err(e) => {
                    eprintln!("request failed: {e}");
                    for r in replies {
                        let _ = r.send(Err(e.to_string()));
                    }
                }
            }
        }
        if active.is_empty() {
            while warm_rx.try_recv().is_ok() {
                warm_left -= 1;
            }
            if !serving && warm_left == 0 && waiting.is_empty() {
                serving = true;
                eprintln!("warmed up in {:.1?}", t_warm.elapsed());
                last_use = Instant::now();
                let _ = ready.send(Ok(()));
            }
            continue;
        }
        let ids: Vec<u32> = active.iter().map(|a| a.last).collect();
        let lens = draft_lens(&active);
        let drafted: usize = lens.iter().sum();
        let t_step = Instant::now();
        let next = {
            let mut ws = m.decoder_workspace()?;
            // Copied out (VERIFY_ROWS tokens at most) so the sequences can be borrowed mutably.
            let drafts: Vec<Vec<u32>> = active
                .iter()
                .zip(&lens)
                .map(|(a, &k)| match a.draft_at {
                    Some(at) => a.job.draft[at..at + k].to_vec(),
                    None => Vec::new(),
                })
                .collect();
            let drafts: Vec<&[u32]> = drafts.iter().map(Vec::as_slice).collect();
            // Copied out for the same reason; empty for nearly every request.
            let biases: Vec<Vec<(u32, f32)>> = active.iter().map(|a| a.job.bias.clone()).collect();
            let biases: Vec<&[(u32, f32)]> = biases.iter().map(Vec::as_slice).collect();
            let mut seqs: Vec<&mut PoolSeq> = active.iter_mut().map(|a| &mut a.seq).collect();
            m.step_batch_biased(
                b, &mut pool, &mut seqs, &ids, &drafts, &biases, &mut ws, &mut bw,
            )?
        };
        if serving {
            let accepted: usize = next.iter().map(|v| v.len() - 1).sum();
            ph.step(
                t_step.elapsed().as_secs_f64(),
                active.len(),
                drafted,
                accepted,
            );
        }
        steps += 1;
        let mut i = 0;
        let mut next = next.into_iter();
        while i < active.len() {
            let produced = next.next().unwrap_or_else(|| vec![IM_END]);
            let a = &mut active[i];
            let mut truncated = false;
            if produced.into_iter().any(|id| a.push(id, &mut truncated)) {
                let a = active.remove(i);
                finish(&mut pool, a, truncated);
                continue;
            }
            a.follow_draft();
            i += 1;
        }
        while warm_rx.try_recv().is_ok() {
            warm_left -= 1;
        }
        if !serving && warm_left == 0 {
            serving = true;
            eprintln!("warmed up in {:.1?}", t_warm.elapsed());
            last_use = Instant::now();
            let _ = ready.send(Ok(()));
        }
        if steps % 5000 == 0 {
            eprintln!(
                "{steps} decode steps, {} active, {} waiting, {} KV rows free",
                active.len(),
                waiting.len(),
                pool.free_rows()
            );
        }
    }
}

#[derive(Default)]
struct Phases {
    admit_s: f64,
    /// Of `admit_s`, the encoder (synchronized).
    enc_s: f64,
    admits: usize,
    admitted: usize,
    admit_rows: usize,
    /// Decode time and steps by rows fed (sequences plus draft tokens).
    steps: std::collections::BTreeMap<usize, (f64, usize)>,
    /// Draft tokens fed and accepted.
    drafted: usize,
    accepted: usize,
}

impl Phases {
    fn admit(&mut self, s: f64, n: usize, rows: usize) {
        self.admit_s += s;
        self.admits += 1;
        self.admitted += n;
        self.admit_rows += rows;
    }
    fn step(&mut self, s: f64, batch: usize, drafted: usize, accepted: usize) {
        self.drafted += drafted;
        self.accepted += accepted;
        let e = self.steps.entry(batch + drafted).or_default();
        e.0 += s;
        e.1 += 1;
    }
    fn report(&mut self) {
        let dec: f64 = self.steps.values().map(|v| v.0).sum();
        let n: usize = self.steps.values().map(|v| v.1).sum();
        if self.admits == 0 && n == 0 {
            return;
        }
        eprintln!(
            "[phases] admit {:.3}s enc {:.3}s ({} groups, {} requests, {} rows, {:.1} us/row)  decode {:.3}s ({n} steps; {} draft tokens fed, {} accepted)",
            self.admit_s,
            self.enc_s,
            self.admits,
            self.admitted,
            self.admit_rows,
            1e6 * self.admit_s / self.admit_rows.max(1) as f64,
            dec
            , self.drafted,
            self.accepted
        );
        let line: Vec<String> = self
            .steps
            .iter()
            .map(|(b, (s, n))| format!("{b}:{n}x{:.2}ms", 1e3 * s / *n as f64))
            .collect();
        eprintln!("[phases] decode by rows {}", line.join(" "));
        *self = Phases::default();
    }
}

/// Requests admitted per round at most.
const ADMIT_MAX: usize = 8;

/// Whether a waiting request of `priority` may be admitted now. Not while a more urgent request
/// is decoding: admission (encode + prefill) runs between decode steps, so admitting partials
/// stretched every step of a final that was decoding (10 realtime streams on an RTX 5060 Ti:
/// final p99 3-7 s, most of it partial admissions, against 1.8 s for one-at-a-time llama.cpp).
/// A final decodes in ~0.2 s, so the partials wait about that long. A group holds one priority,
/// so a final does not pay for encoding partials alongside it.
fn admissible(priority: u8, decoding: Option<u8>, group: Option<u8>) -> bool {
    decoding.is_none_or(|d| priority <= d) && group.is_none_or(|g| priority == g)
}

/// Encodes and prefills a group of requests (one pass each when several; the chunked path for a
/// single one) and returns those still decoding. On error every sequence goes back to the pool.
fn admit_group<B: Backend>(
    b: &B,
    m: &Qwen3Asr<B>,
    pool: &mut KvPool<B>,
    bw: &mut BatchWorkspace<B>,
    mut group: Vec<(PoolSeq, Job)>,
    enc_s: Option<&mut f64>,
) -> Result<Vec<Active>> {
    let t_enc = Instant::now();
    let r = (|| -> Result<Vec<u32>> {
        let clips: Vec<(&[f32], usize)> =
            group.iter().map(|g| (&g.1.mel[..], g.1.frames)).collect();
        let (audio, counts) = m.encode_many(b, &clips)?;
        if let Some(e) = enc_s {
            b.synchronize()?;
            *e = t_enc.elapsed().as_secs_f64();
        }
        for (g, &n) in group.iter_mut().zip(&counts) {
            g.1.prompt = expand(&g.1.prompt, n);
            g.1.mel = Vec::new();
        }
        let mut ws = m.decoder_workspace()?;
        let mut pooled = false;
        let firsts = (|| {
            if let [(seq, job)] = &mut group[..] {
                if job.prompt.len() > PREFILL_ROWS {
                    pooled = true;
                    return Ok(vec![m.start_pooled(
                        b,
                        pool,
                        seq,
                        &mut ws,
                        bw,
                        &job.prompt,
                        &audio,
                    )?]);
                }
            }
            let mut at = 0;
            let mut reqs: Vec<(&mut PoolSeq, &[u32], usize)> = Vec::with_capacity(group.len());
            for ((seq, job), &n) in group.iter_mut().zip(&counts) {
                reqs.push((seq, &job.prompt[..], at));
                at += n;
            }
            m.prefill_many(b, pool, &mut reqs, &audio, &mut ws, bw)
        })();
        // Both prefills end in a host readback of the first ids, so nothing reads the embeddings
        // any more (and the next encode is queued after them on the same stream anyway).
        m.recycle_audio(audio);
        let mut firsts = firsts?;
        // A language allowlist: the first token is the language name, chosen among the allowed
        // ones. A logit bias applies to the first token too. The prompt's KV does not depend on
        // the choice; the next step embeds the chosen id.
        for (i, (_, job)) in group.iter().enumerate() {
            if job.languages.is_empty() && job.bias.is_empty() {
                continue;
            }
            let mut logits = m.prefill_logits(b, &ws, bw, pooled, i)?;
            firsts[i] = biased_argmax(&mut logits, &job.bias);
            if !job.languages.is_empty() {
                firsts[i] = best_of(&logits, &job.languages);
            }
        }
        Ok(firsts)
    })();
    let firsts = match r {
        Ok(f) => f,
        Err(e) => {
            for (seq, _) in group {
                pool.release(seq);
            }
            return Err(e);
        }
    };
    let mut out = Vec::new();
    for ((seq, job), first) in group.into_iter().zip(firsts) {
        let room = seq.capacity() - seq.pos - 1;
        let mut a = Active {
            seq,
            job,
            ids: Vec::new(),
            last: first,
            room,
            draft_at: None,
            draft_from: 0,
        };
        if is_stop(first) {
            finish(pool, a, false);
            continue;
        }
        a.ids.push(first);
        if a.ids.len() >= a.job.max_new || a.room == 0 {
            finish(pool, a, true);
            continue;
        }
        a.follow_draft();
        out.push(a);
    }
    Ok(out)
}

/// The candidate with the highest logit (the first on ties; a NaN logit never wins unless all are).
fn best_of(logits: &[f32], candidates: &[u32]) -> u32 {
    let score = |id: u32| logits.get(id as usize).copied().filter(|v| !v.is_nan());
    candidates
        .iter()
        .copied()
        .fold(None, |best: Option<(u32, f32)>, id| match (best, score(id)) {
            (Some((_, s)), Some(v)) if v > s => Some((id, v)),
            (None, Some(v)) => Some((id, v)),
            (b, _) => b,
        })
        .map_or(candidates[0], |(id, _)| id)
}

/// Entries a request's `logit_bias` may hold.
const LOGIT_BIAS_MAX: usize = 64;

/// A request's `logit_bias`: an object from token to bias, as OpenAI's (`{"12345": 4}`), whose keys
/// may also be text that is one token (`{" dash": 4}`, leading space included). Absent or null is
/// none. Each bias is clamped to [-100, 100]; a key that is neither an id nor one token is refused,
/// so a misspelled word fails loudly instead of biasing nothing.
fn parse_logit_bias(
    value: &Value,
    encode: impl Fn(&str) -> std::result::Result<Vec<u32>, String>,
) -> std::result::Result<Vec<(u32, f32)>, String> {
    let map = match value {
        Value::Null => return Ok(Vec::new()),
        Value::Object(map) => map,
        _ => return Err("logit_bias must be an object from token to bias".into()),
    };
    if map.len() > LOGIT_BIAS_MAX {
        return Err(format!("logit_bias holds at most {LOGIT_BIAS_MAX} entries"));
    }
    let mut out = Vec::with_capacity(map.len());
    for (key, v) in map {
        let add = v
            .as_f64()
            .filter(|a| a.is_finite())
            .ok_or_else(|| format!("logit_bias[{key:?}] must be a number"))?;
        let id = if !key.is_empty() && key.bytes().all(|c| c.is_ascii_digit()) {
            key.parse::<u32>()
                .map_err(|_| format!("logit_bias key {key:?} is not a token id"))?
        } else {
            match encode(key)?[..] {
                [id] => id,
                _ => return Err(format!("logit_bias key {key:?} is not one token")),
            }
        };
        out.push((id, add.clamp(-100.0, 100.0) as f32));
    }
    Ok(out)
}

fn finish<B: Backend>(pool: &mut KvPool<B>, a: Active, truncated: bool) {
    let done = Done {
        prompt_tokens: a.job.prompt.len(),
        ids: a.ids,
        truncated,
        queued: a.job.received.elapsed(),
    };
    let _ = a.job.reply.send(Ok(done));
    pool.release(a.seq);
}

/// The prompt with its single `<|audio_pad|>` expanded to `n` (the processor's
/// replace_multimodal_special_tokens).
fn expand(prompt: &[u32], n: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(prompt.len() + n);
    for &id in prompt {
        if id == AUDIO_PAD {
            out.extend(std::iter::repeat_n(AUDIO_PAD, n));
        } else {
            out.push(id);
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// HTTP

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
    keep_alive: bool,
}

fn read_request(r: &mut BufReader<TcpStream>) -> std::io::Result<Option<Request>> {
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts
        .next()
        .unwrap_or("")
        .split('?')
        .next()
        .unwrap_or("")
        .to_string();
    let version = parts.next().unwrap_or("HTTP/1.1").to_string();
    let (mut length, mut keep_alive) = (0usize, version != "HTTP/1.0");
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 {
            return Ok(None);
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            match k.trim().to_ascii_lowercase().as_str() {
                "content-length" => length = v.trim().parse().unwrap_or(0),
                "connection" => keep_alive = !v.trim().eq_ignore_ascii_case("close"),
                _ => {}
            }
        }
    }
    if length > MAX_BODY {
        return Err(std::io::Error::other("body too large"));
    }
    let mut body = vec![0u8; length];
    r.read_exact(&mut body)?;
    Ok(Some(Request {
        method,
        path,
        body,
        keep_alive,
    }))
}

fn respond(s: &mut TcpStream, code: u16, body: &Value, keep_alive: bool) -> std::io::Result<()> {
    let text = body.to_string();
    let reason = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Internal Server Error",
    };
    write!(
        s,
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: {}\r\n\r\n{text}",
        text.len(),
        if keep_alive { "keep-alive" } else { "close" }
    )?;
    s.flush()
}

fn connection(stream: TcpStream, svc: &AsrService) -> std::io::Result<()> {
    let _ = stream.set_nodelay(true);
    let mut out = stream.try_clone()?;
    let mut r = BufReader::new(stream);
    while let Some(req) = read_request(&mut r)? {
        let (code, body) = match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") => (200, json!({"status": "ok"})),
            ("GET", "/version") => (200, velox_serve::build_info::json()),
            ("GET", "/v1/models") => (
                200,
                json!({"object": "list", "data": [{"id": svc.model_id, "object": "model"}]}),
            ),
            ("POST", "/v1/chat/completions") => {
                let parsed = serde_json::from_slice::<Value>(&req.body)
                    .map_err(|e| (400u16, format!("invalid JSON: {e}")));
                match parsed.and_then(|v| svc.complete(&v)) {
                    Ok(v) => (200, v),
                    Err((code, msg)) => (code, json!({"error": {"message": msg, "code": code}})),
                }
            }
            _ => (404, json!({"error": {"message": "not found", "code": 404}})),
        };
        respond(&mut out, code, &body, req.keep_alive)?;
        if !req.keep_alive {
            break;
        }
    }
    Ok(())
}

fn text_of(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect(),
        _ => String::new(),
    }
}

fn chat(
    req: &Value,
    tx: &Sender<Job>,
    tok: &PlainTokenizer,
    mel: &MelFrontend,
    default_max_new: usize,
    model_id: &str,
) -> std::result::Result<Value, (u16, String)> {
    let bad = |m: String| (400u16, m);
    let messages = req["messages"]
        .as_array()
        .ok_or_else(|| bad("messages must be an array".into()))?;
    let (mut system, mut prefix, mut wav) = (String::new(), String::new(), None);
    for (i, msg) in messages.iter().enumerate() {
        match msg["role"].as_str().unwrap_or("") {
            "system" => system.push_str(&text_of(&msg["content"])),
            "user" => {
                for part in msg["content"].as_array().into_iter().flatten() {
                    if let Some(d) = part["input_audio"]["data"].as_str() {
                        wav = Some(d.to_string());
                    }
                }
            }
            "assistant" if i + 1 == messages.len() => prefix = text_of(&msg["content"]),
            _ => {}
        }
    }
    let wav = wav.ok_or_else(|| bad("no input_audio part".into()))?;
    let bytes = base64_decode(&wav).ok_or_else(|| bad("input_audio data is not base64".into()))?;
    let pcm = wav_to_pcm16k(&bytes).map_err(bad)?;
    let frames = MelFrontend::frames(pcm.len());
    if frames == 0 {
        return Err(bad("audio shorter than 10 ms".into()));
    }
    // A language allowlist (`"languages": ["Chinese", "English", "Spanish"]`, the names the model
    // writes after `language `) applies when the language is not forced by a prefix: the prompt
    // gets `language` and the engine picks the first token among the names. Each name must be one
    // token (with its leading space), as every language Qwen3-ASR names is.
    let mut languages = Vec::new();
    if prefix.is_empty() {
        for name in req["languages"].as_array().into_iter().flatten() {
            let name = name
                .as_str()
                .map(str::trim)
                .filter(|n| !n.is_empty())
                .ok_or_else(|| bad("languages must be an array of language names".into()))?;
            match tok.encode(&format!(" {name}")).map_err(|e| bad(e.to_string()))?[..] {
                [id] => languages.push(id),
                _ => return Err(bad(format!("language {name:?} is not one token"))),
            }
        }
        if !languages.is_empty() {
            prefix = "language".to_string();
        }
    }
    let features = mel.compute(&pcm);
    // The checkpoint's processor template: the system turn is always there, empty included.
    // (llama-server renders the GGUF's template, which drops it when no system message is sent;
    // on 52 call segments that alone moved 24% of words away from the reference.)
    let rendered = format!(
        "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n{prefix}"
    );
    let prompt = tok.encode(&rendered).map_err(|e| bad(e.to_string()))?;
    let max_new = req["max_tokens"]
        .as_u64()
        .or_else(|| req["max_completion_tokens"].as_u64())
        .map_or(default_max_new, |v| v as usize)
        .clamp(1, 4096);
    let priority = req["priority"]
        .as_u64()
        .map_or(0, |p| p.min(u8::MAX as u64) as u8);
    let bias = parse_logit_bias(&req["logit_bias"], |s| {
        tok.encode(s).map_err(|e| e.to_string())
    })
    .map_err(bad)?;
    // The text expected after the prompt (after the assistant prefix, when one is sent). A biased
    // request ignores it: verifying draft rows would read a logits row back for each of them.
    let draft = match req["draft"].as_str() {
        Some(d) if !d.is_empty() && bias.is_empty() => {
            tok.encode(d).map_err(|e| bad(e.to_string()))?
        }
        _ => Vec::new(),
    };
    let (reply, wait) = mpsc::channel();
    tx.send(Job {
        prompt,
        mel: features,
        frames,
        max_new,
        priority,
        draft,
        languages,
        bias,
        received: Instant::now(),
        reply,
    })
    .map_err(|_| (500, "engine stopped".to_string()))?;
    let done = wait
        .recv()
        .map_err(|_| (500, "engine dropped the request".to_string()))?
        .map_err(|e| (500, e))?;
    let text = tok.decode(&done.ids).map_err(|e| (500, e.to_string()))?;
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    Ok(json!({
        "id": format!("chatcmpl-velox-asr-{created}"),
        "object": "chat.completion",
        "created": created,
        "model": model_id,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": format!("{prefix}{text}")},
            "finish_reason": if done.truncated { "length" } else { "stop" },
        }],
        "timings": {"engine_ms": done.queued.as_secs_f64() * 1e3},
        "usage": {
            "prompt_tokens": done.prompt_tokens,
            "completion_tokens": done.ids.len(),
            "total_tokens": done.prompt_tokens + done.ids.len(),
        },
    }))
}

fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        } as u32)
    };
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0);
    for &c in s.as_bytes() {
        if c == b'=' {
            break;
        }
        if c.is_ascii_whitespace() {
            continue;
        }
        acc = (acc << 6) | val(c)?;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

/// 16 kHz mono int16 from a PCM WAV (16-bit, any rate / channel count: mixed down and linearly
/// resampled like the sidecar's clients already do).
fn wav_to_pcm16k(b: &[u8]) -> std::result::Result<Vec<i16>, String> {
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("input_audio is not a RIFF/WAVE file".into());
    }
    let (mut at, mut fmt, mut data) = (12, None, None);
    while at + 8 <= b.len() {
        let id = &b[at..at + 4];
        let len = u32::from_le_bytes([b[at + 4], b[at + 5], b[at + 6], b[at + 7]]) as usize;
        let body = &b[at + 8..(at + 8 + len).min(b.len())];
        match id {
            b"fmt " if body.len() >= 16 => fmt = Some(body),
            b"data" => data = Some(body),
            _ => {}
        }
        at += 8 + len + (len & 1);
    }
    let fmt = fmt.ok_or("WAV has no fmt chunk")?;
    let data = data.ok_or("WAV has no data chunk")?;
    let tag = u16::from_le_bytes([fmt[0], fmt[1]]);
    let ch = u16::from_le_bytes([fmt[2], fmt[3]]) as usize;
    let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]) as usize;
    let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
    if !(tag == 1 || tag == 0xfffe) || bits != 16 || ch == 0 || rate == 0 {
        return Err(format!(
            "unsupported WAV: format {tag}, {bits}-bit, {ch} ch, {rate} Hz"
        ));
    }
    let frames = data.len() / (2 * ch);
    let mono: Vec<f32> = (0..frames)
        .map(|i| {
            (0..ch)
                .map(|c| {
                    f32::from(i16::from_le_bytes([
                        data[2 * (i * ch + c)],
                        data[2 * (i * ch + c) + 1],
                    ]))
                })
                .sum::<f32>()
                / ch as f32
        })
        .collect();
    if rate == SAMPLE_RATE {
        return Ok(mono.iter().map(|&v| v.round() as i16).collect());
    }
    let out_len = frames * SAMPLE_RATE / rate;
    Ok((0..out_len)
        .map(|i| {
            let t = i as f64 * rate as f64 / SAMPLE_RATE as f64;
            let (j, f) = (t as usize, (t - t.floor()) as f32);
            let a = mono[j.min(frames - 1)];
            let b2 = mono[(j + 1).min(frames - 1)];
            (a + (b2 - a) * f).round().clamp(-32768.0, 32767.0) as i16
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_by_priority() {
        // Idle engine, empty group: anything goes.
        assert!(admissible(2, None, None));
        // A final decoding holds back partials and batch, not other finals.
        assert!(admissible(0, Some(0), None));
        assert!(!admissible(2, Some(0), None));
        assert!(!admissible(1, Some(0), None));
        // Partials decoding never hold back a final.
        assert!(admissible(0, Some(2), None));
        // One priority per group.
        assert!(admissible(0, None, Some(0)));
        assert!(!admissible(2, None, Some(0)));
    }

    #[test]
    fn language_allowlist_picks_the_best_allowed() {
        let logits = [0.0, 5.0, 1.0, 3.0, f32::NAN];
        // The overall best (1) is not allowed: the best allowed wins.
        assert_eq!(best_of(&logits, &[2, 3]), 3);
        assert_eq!(best_of(&logits, &[3, 1]), 1);
        // Ties keep the first; NaN or out-of-vocabulary never wins over a real score.
        assert_eq!(best_of(&[1.0, 1.0], &[1, 0]), 1);
        assert_eq!(best_of(&logits, &[4, 9, 2]), 2);
        assert_eq!(best_of(&logits, &[4]), 4);
    }

    #[test]
    fn logit_bias_by_id_or_single_token_text() {
        // A fake tokenizer: " dash" is one token, " hyphen" two.
        let encode = |s: &str| -> std::result::Result<Vec<u32>, String> {
            Ok(match s {
                " dash" => vec![7],
                " hyphen" => vec![8, 9],
                _ => vec![1, 2, 3],
            })
        };
        assert_eq!(parse_logit_bias(&Value::Null, encode).unwrap(), vec![]);
        let mut got = parse_logit_bias(&json!({"42": 4, " dash": 2.5, "5": 1e9}), encode).unwrap();
        got.sort_by_key(|e| e.0);
        assert_eq!(got, vec![(5, 100.0), (7, 2.5), (42, 4.0)]);
        assert!(parse_logit_bias(&json!({" hyphen": 4}), encode).is_err());
        assert!(parse_logit_bias(&json!({"42": "4"}), encode).is_err());
        assert!(parse_logit_bias(&json!([42]), encode).is_err());
        let many: serde_json::Map<String, Value> =
            (0..=LOGIT_BIAS_MAX).map(|i| (i.to_string(), json!(1))).collect();
        assert!(parse_logit_bias(&Value::Object(many), encode).is_err());
    }

    #[test]
    fn base64_round_trip() {
        assert_eq!(base64_decode("aGVsbG8gd29ybGQ=").unwrap(), b"hello world");
        assert_eq!(base64_decode("AAEC/w==").unwrap(), vec![0, 1, 2, 255]);
    }

    #[test]
    fn draft_anchors_after_the_output() {
        let draft = [1, 2, 3, 4, 5, 6, 7];
        // In step: continues after the last token.
        assert_eq!(anchor(&draft, &[1], 0), Some(1));
        assert_eq!(anchor(&draft, &[1, 2, 3], 2), Some(3));
        // A changed word: lost until the output meets the draft again.
        assert_eq!(anchor(&draft, &[1, 2, 9], 2), None);
        assert_eq!(anchor(&draft, &[1, 2, 9, 5], 2), Some(5));
        // An inserted word, then back in step.
        assert_eq!(anchor(&draft, &[1, 2, 9, 3, 4], 2), Some(4));
        // The longest matching tail wins over an earlier single-token match.
        assert_eq!(anchor(&[5, 1, 5, 6], &[4, 5, 6], 0), Some(4));
        // Never before `from` (less slack for the tail).
        assert_eq!(anchor(&[1, 9, 9, 9, 9, 9, 9, 1, 2], &[1], 8), Some(8));
        assert_eq!(anchor(&draft, &[1], 7), None);
    }

    #[test]
    fn audio_pad_expands_in_place() {
        assert_eq!(
            expand(&[1, AUDIO_PAD, 2], 3),
            vec![1, AUDIO_PAD, AUDIO_PAD, AUDIO_PAD, 2]
        );
    }
}
