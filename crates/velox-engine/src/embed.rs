//! WeMM-Embedding behind `/v1/embeddings`: [`Multimodal`] prepares requests and runs them, on the
//! chat engine's worker ([`crate::QwenEngine`]) or, without a chat model, on [`EmbedEngine`]'s.

use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::Value;
use velox_core::{Backend, Error as CoreError};
use velox_frontend::image::{
    decode_bytes, image_dimensions, preprocess, smart_resize, ImagePatches, MERGE, PATCH, TEMPORAL,
};
use velox_frontend::wemm::{Media, WemmTokenizer};
use velox_models::qwen3_5::PatchSource;
use velox_models::qwen3_asr::mel::MelFrontend;
use velox_models::resize::resizable_on_device;
use velox_models::wemm::{Wemm, WemmImage, WemmInput};
use velox_models::wemm_audio;
use velox_serve::{
    ApiError, ChatEngine, Delta, EmbedOutcome, MultimodalInfo, MultimodalInput, Outcome, MIN_IMAGE_TOKENS,
};

use velox_serve::residency;

use crate::{back, core, moving, side_park_idle};

/// The multimodal embedding model behind `/v1/embeddings`: WeMM-Embedding, its tokenizer and name.
/// Next to a chat model it runs on the engine worker between forward calls, its activations over
/// the chat model's workspace memory; on its own, behind [`EmbedEngine`].
pub struct Multimodal<B: Backend> {
    /// Behind a lock so the worker can park it ([`Wemm::park`]) when idle.
    model: Mutex<Wemm<B>>,
    tokenizer: WemmTokenizer,
    id: String,
    /// The server's cap on an image's tokens.
    max_image_tokens: usize,
    /// Read by the HTTP threads without waiting for a running encode.
    max_tokens: usize,
    min_pixels: u64,
    image_token: u32,
    audio_token: u32,
    /// The log-mel frontend, when the model has an audio tower.
    mel: Option<MelFrontend>,
    last_use: Mutex<Instant>,
    /// When a request last carried audio: the audio tower parks on its own clock.
    audio_last_use: Mutex<Instant>,
}

impl<B: Backend> Multimodal<B> {
    pub fn new(model: Wemm<B>, tokenizer: WemmTokenizer, id: String, max_image_tokens: usize) -> Result<Self, CoreError> {
        let max_tokens = model.max_tokens();
        // An image and its template must fit one pass.
        let most = max_tokens.saturating_sub(TEMPLATE_RESERVE);
        if !(MIN_IMAGE_TOKENS..=most).contains(&max_image_tokens) {
            return Err(CoreError::Unsupported(format!(
                "wemm: max image tokens must be in [{MIN_IMAGE_TOKENS}, {most}] ({max_tokens} rows per pass)"
            )));
        }
        let (min_pixels, image_token) = (model.wemm.min_pixels, model.wemm.image_token);
        let audio_token = model.wemm.audio_token;
        let mel = model.audio.is_some().then(|| MelFrontend::with_bands(wemm_audio::MELS));
        Ok(Self {
            model: Mutex::new(model),
            tokenizer,
            id,
            max_image_tokens,
            max_tokens,
            min_pixels,
            image_token,
            audio_token,
            mel,
            last_use: Mutex::new(Instant::now()),
            audio_last_use: Mutex::new(Instant::now()),
        })
    }

    pub(crate) fn info(&self) -> MultimodalInfo<'_> {
        MultimodalInfo { id: &self.id, max_image_tokens: self.max_image_tokens }
    }

    /// Device memory `c` will bring back ([`Self::run`]).
    pub(crate) fn parked_bytes(&self, c: &WemmCall) -> u64 {
        self.model.lock().expect("wemm lock").parked_bytes(c.has_audio())
    }

    /// Embeds a [`WemmCall`]'s inputs and answers it. `shared`: another model's workspace chunks
    /// the activations map over (empty: they get their own memory).
    /// `room`: its device memory is free for it to come back into, if it is parked.
    pub(crate) fn run(&self, b: &B, c: WemmCall, shared: &[B::Chunk], room: bool) {
        let _running = residency::running(&self.id);
        let mut m = self.model.lock().expect("wemm lock");
        let audio = c.has_audio();
        if room && (m.is_parked() || (audio && m.is_audio_parked())) {
            back(&self.id, moving(), m.unpark(b, audio));
        }
        *self.last_use.lock().expect("wemm lock") = Instant::now();
        if audio {
            *self.audio_last_use.lock().expect("wemm lock") = Instant::now();
        }
        let images: Vec<Vec<WemmImage<'_>>> = c
            .items
            .iter()
            .map(|x| {
                x.image
                    .iter()
                    .map(WemmPixels::image)
                    .collect()
            })
            .collect();
        let audio: Vec<Vec<&[f32]>> = c
            .items
            .iter()
            .map(|x| (!x.mel.is_empty()).then_some(x.mel.as_slice()).into_iter().collect())
            .collect();
        let inputs: Vec<WemmInput<'_>> = c
            .items
            .iter()
            .zip(&images)
            .zip(&audio)
            .map(|((x, images), audio)| WemmInput { ids: &x.ids, images, audio })
            .collect();
        let r = m.reserve(b, shared).and_then(|()| m.encode(b, &inputs, shared));
        let _ = c.reply.send(r);
    }

    /// Parks what has not been used for `idle`; when the rest would be next, if anything is
    /// resident. `drop_workspace`: the activations' own memory goes too.
    pub(crate) fn park_idle(&self, b: &B, idle: Duration, drop_workspace: bool) -> Option<Instant> {
        let mut next: Option<Instant> = None;
        let due = *self.last_use.lock().expect("wemm lock") + idle;
        let mut m = self.model.lock().expect("wemm lock");
        if !m.is_parked() && Instant::now() >= due {
            let change = residency::change();
            match m.park(b, drop_workspace) {
                Ok(n) => {
                    eprintln!(
                        "[side] {} unused for {} s: to system RAM ({:.2} GB of device memory free)",
                        self.id,
                        idle.as_secs(),
                        n as f64 / 1e9
                    );
                    residency::unloaded(&self.id, n, change);
                }
                Err(err) => eprintln!("[side] {}: park failed: {err}", self.id),
            }
        } else {
            if !m.is_parked() {
                next = Some(next.map_or(due, |n: Instant| n.min(due)));
            }
            // The audio tower goes back sooner when only text and images keep arriving.
            let audio_due = *self.audio_last_use.lock().expect("wemm lock") + idle;
            if m.audio.is_none() || m.is_audio_parked() {
            } else if Instant::now() >= audio_due {
                match m.park_audio(b) {
                    Ok(n) => eprintln!(
                        "[side] {}: no audio for {} s: audio tower to system RAM ({:.2} GB of device memory free)",
                        self.id,
                        idle.as_secs(),
                        n as f64 / 1e9
                    ),
                    Err(err) => eprintln!("[side] {}: audio park failed: {err}", self.id),
                }
            } else {
                next = Some(next.map_or(audio_due, |n: Instant| n.min(audio_due)));
            }
        }
        next
    }

    /// Runs the largest passes, so requests allocate nothing later.
    pub(crate) fn warm_up(&self, b: &B, shared: &[B::Chunk]) -> Result<(), CoreError> {
        let mut m = self.model.lock().expect("wemm lock");
        // Audio too, once: the pass below sizes its activations.
        let audio = m.audio.is_some();
        m.unpark(b, audio)?;
        let t = Instant::now();
        m.reserve(b, shared)?;
        // The largest passes, so requests allocate nothing: a full one of text, and the
        // largest image batch (the tower takes 4096 patches, 1024 tokens, per call).
        let rows = m.max_tokens();
        let one = self.tokenizer.encode("", "warm-up", &[])?;
        let mut long = vec![one[0]; rows - 1];
        long.push(m.wemm.embedding_token);
        m.encode(b, &[WemmInput { ids: &long, images: &[], audio: &[] }], shared)?;
        let side = self.max_image_tokens.max(1024).isqrt() * 2;
        let patches = vec![0.0f32; side * side * 3 * TEMPORAL * PATCH * PATCH];
        let ids = self.tokenizer.encode("", "", &[Media::Image(side * side / 4)])?;
        if ids.len() <= rows {
            let image = [WemmImage { pixels: PatchSource::Patches(&patches), grid_h: side, grid_w: side }];
            m.encode(b, &[WemmInput { ids: &ids, images: &image, audio: &[] }], shared)?;
        }
        if m.audio.is_some() {
            // Two chunks: a full pass of the audio tower.
            let mel = vec![0.0f32; 2 * wemm_audio::CHUNK_VALUES];
            let media = Media::Audio { tokens: 2 * wemm_audio::CHUNK_TOKENS, seconds: 60.0 };
            let ids = self.tokenizer.encode("", "", &[media])?;
            m.encode(b, &[WemmInput { ids: &ids, images: &[], audio: &[&mel] }], shared)?;
        }
        eprintln!(
            "warm-up: {} ({:.0} MB of weights, {rows} rows per pass) in {:.1} ms",
            self.id,
            m.bytes as f64 / 1e6,
            t.elapsed().as_secs_f64() * 1e3
        );
        // With idle parking every weight starts resident ([`side_park_idle`]); without it the
        // rarely used audio tower waits in system RAM instead of staying for good.
        if side_park_idle().is_none() {
            m.park_audio(b)?;
        }
        Ok(())
    }

    /// Unit embeddings of `inputs` in order (see [`ChatEngine::embed_multimodal`]). `submit` hands
    /// a call to the thread that owns the device, which answers it with [`Self::run`].
    pub(crate) fn embed(
        &self,
        inputs: &[MultimodalInput<'_>],
        instruction: &str,
        max_image_tokens: usize,
        truncate: bool,
        submit: &dyn Fn(WemmCall) -> Result<(), ApiError>,
    ) -> Result<EmbedOutcome, ApiError> {
        let max_image_tokens = max_image_tokens.min(self.max_image_tokens);
        let (mut tokenize_ms, mut model_ms) = (0.0, 0.0);
        let mut embeddings = Vec::with_capacity(inputs.len());
        let mut tokens = Vec::with_capacity(inputs.len());
        let mut truncated = Vec::with_capacity(inputs.len());
        let mut call: Vec<WemmItem> = Vec::new();
        let mut queued = 0usize;
        let mut queued_bytes = 0usize;
        // Decoding and resizing take longer than the GPU on one thread: a group of inputs is
        // preprocessed on several, so a request holds few images' patches at once.
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
        // 32 x 32 pixels per token.
        let max_pixels = max_image_tokens as u64 * 1024;
        let min_pixels = self.min_pixels.min(max_pixels);
        let on_device = wemm_device_resize();
        let see = |i: usize, bytes: &[u8]| -> Result<WemmPixels, ApiError> {
            let bad = |e: CoreError| ApiError::invalid(format!("input[{i}]: {e}"));
            let (width, height) = image_dimensions(bytes).map_err(bad)?;
            if u64::from(width) * u64::from(height) > MAX_UPLOAD_PIXELS {
                return Err(ApiError::invalid(format!(
                    "input[{i}]: {width}x{height} is over {MAX_UPLOAD_PIXELS} pixels"
                )));
            }
            let (rgb, width, height) = decode_bytes(bytes).map_err(bad)?;
            let (rh, rw) = smart_resize(height, width, min_pixels, max_pixels).map_err(bad)?;
            if on_device && rgb.len() <= WEMM_DEVICE_IMAGE_BYTES && resizable_on_device(width, height, rw) {
                let (grid_h, grid_w) = (rh / PATCH, rw / PATCH);
                return Ok(WemmPixels::Rgb { data: rgb, width, height, grid_h, grid_w });
            }
            preprocess(&rgb, width, height, min_pixels, max_pixels).map(WemmPixels::Patches).map_err(bad)
        };
        let mut ready: std::collections::VecDeque<Result<WemmPixels, ApiError>> = Default::default();
        // A call runs on the engine worker while the next inputs are preprocessed here; at most
        // WEMM_CALLS_AHEAD wait for it, and their vectors are taken in the order sent.
        let mut pending = std::collections::VecDeque::new();
        let mut take = |pending: &mut std::collections::VecDeque<mpsc::Receiver<velox_core::Result<Vec<Vec<f32>>>>>,
                        keep: usize,
                        embeddings: &mut Vec<Vec<f32>>|
         -> Result<(), ApiError> {
            let t = Instant::now();
            while pending.len() > keep {
                let rx = pending.pop_front().expect("longer than keep");
                embeddings.extend(
                    rx.recv()
                        .map_err(|_| core(CoreError::Backend("engine worker stopped".into())))?
                        .map_err(core)?,
                );
            }
            model_ms += t.elapsed().as_secs_f64() * 1e3;
            Ok(())
        };
        let send = |call: &mut Vec<WemmItem>, pending: &mut std::collections::VecDeque<_>| -> Result<(), ApiError> {
            if call.is_empty() {
                return Ok(());
            }
            let (tx, rx) = mpsc::channel();
            submit(WemmCall { items: std::mem::take(call), reply: tx })?;
            pending.push_back(rx);
            Ok(())
        };
        for (i, input) in inputs.iter().enumerate() {
            let t = Instant::now();
            if i % WEMM_PREPROCESS_GROUP == 0 {
                let images: Vec<(usize, &[u8])> = inputs[i..inputs.len().min(i + WEMM_PREPROCESS_GROUP)]
                    .iter()
                    .enumerate()
                    .filter_map(|(k, input)| match input {
                        MultimodalInput::Image(bytes) => Some((i + k, &bytes[..])),
                        _ => None,
                    })
                    .collect();
                let per = images.len().div_ceil(threads).max(1);
                let see = &see;
                std::thread::scope(|sc| {
                    let runs: Vec<_> = images
                        .chunks(per)
                        .map(|c| sc.spawn(move || c.iter().map(|&(i, b)| see(i, b)).collect::<Vec<_>>()))
                        .collect();
                    for r in runs {
                        ready.extend(r.join().unwrap_or_else(|_| vec![Err(ApiError::internal("image decoding panicked"))]));
                    }
                });
            }
            let bad = |e: CoreError| ApiError::invalid(format!("input[{i}]: {e}"));
            let mut mel = Vec::new();
            let (mut ids, image) = match input {
                MultimodalInput::Text(text) => (self.tokenizer.encode(instruction, text, &[]).map_err(core)?, None),
                MultimodalInput::Audio(bytes) => {
                    let front = self.mel.as_ref().ok_or_else(|| {
                        ApiError::invalid(format!("input[{i}]: the embedding model takes no audio"))
                    })?;
                    let samples = velox_frontend::audio::load(bytes, MAX_AUDIO_SECONDS).map_err(bad)?;
                    mel = wemm_audio::log_mel(front, &samples);
                    let media = Media::Audio {
                        tokens: wemm_audio::chunks(samples.len()) * wemm_audio::CHUNK_TOKENS,
                        seconds: samples.len() as f64 / wemm_audio::SAMPLE_RATE as f64,
                    };
                    (self.tokenizer.encode(instruction, "", &[media]).map_err(core)?, None)
                }
                MultimodalInput::Image(_) => {
                    let patches = ready.pop_front().ok_or_else(|| ApiError::internal("an image was not preprocessed"))??;
                    let media = [Media::Image(patches.merged_tokens())];
                    let ids = self.tokenizer.encode(instruction, "", &media).map_err(core)?;
                    (ids, Some(patches))
                }
            };
            // Text that spells a media marker would claim a medium that is not there.
            let heard = mel.len() / wemm_audio::CHUNK_VALUES * wemm_audio::CHUNK_TOKENS;
            if ids.iter().filter(|&&id| id == self.audio_token).count() != heard {
                return Err(ApiError::invalid(format!("input[{i}]: a text holds a reserved audio marker")));
            }
            let marks = ids.iter().filter(|&&id| id == self.image_token).count();
            if marks != image.as_ref().map_or(0, |p| p.merged_tokens()) {
                return Err(ApiError::invalid(format!("input[{i}]: a text holds a reserved image marker")));
            }
            let cut = ids.len() > self.max_tokens;
            if cut {
                let media = image.is_some() || !mel.is_empty();
                if !truncate || media {
                    return Err(ApiError::invalid(format!(
                        "input[{i}] is longer than {} tokens{}",
                        self.max_tokens,
                        if media { "" } else { " (pass \"truncate\": true to cut it)" }
                    )));
                }
                // The template's end (`<|im_end|><embedding>`) stays.
                ids.drain(self.max_tokens - 2..ids.len() - 2);
            }
            tokenize_ms += t.elapsed().as_secs_f64() * 1e3;
            let raw = image.as_ref().map_or(0, WemmPixels::raw_bytes);
            if queued + ids.len() > WEMM_CALL_TOKENS || queued_bytes + raw > WEMM_CALL_IMAGE_BYTES {
                send(&mut call, &mut pending)?;
                take(&mut pending, WEMM_CALLS_AHEAD, &mut embeddings)?;
                (queued, queued_bytes) = (0, 0);
            }
            queued += ids.len();
            queued_bytes += raw;
            tokens.push(ids.len());
            truncated.push(cut);
            call.push(WemmItem { ids, image, mel });
        }
        send(&mut call, &mut pending)?;
        take(&mut pending, 0, &mut embeddings)?;
        Ok(EmbedOutcome { embeddings, tokens, truncated, tokenize_ms, model_ms })
    }
}

/// Rows left beside an image for its template and the instruction.
const TEMPLATE_RESERVE: usize = 64;
/// Pixels an uploaded image may have (checked from its header, before decoding).
const MAX_UPLOAD_PIXELS: u64 = 50_000_000;
/// Tokens the HTTP side hands the worker per [`WemmCall`] at most (two passes): chat requests
/// keep running between calls.
const WEMM_CALL_TOKENS: usize = 8192;
/// Inputs whose images are decoded and resized together, on several threads.
const WEMM_PREPROCESS_GROUP: usize = 64;
/// Calls of one request sent to the engine worker and not yet answered.
const WEMM_CALLS_AHEAD: usize = 1;
/// Seconds an uploaded recording may last (the checkpoint's limit).
const MAX_AUDIO_SECONDS: usize = 360;

/// Decoded bytes an image may have to be resized on the device (the group being decoded and the
/// call being filled hold them); larger ones are preprocessed here.
const WEMM_DEVICE_IMAGE_BYTES: usize = 16 << 20;
/// Decoded bytes a call to the worker holds at most.
const WEMM_CALL_IMAGE_BYTES: usize = 512 << 20;

/// An image on its way to the embedding model.
enum WemmPixels {
    Patches(ImagePatches),
    /// Decoded RGB8, to be resized to the grid on the device.
    Rgb { data: Vec<u8>, width: usize, height: usize, grid_h: usize, grid_w: usize },
}

impl WemmPixels {
    fn image(&self) -> WemmImage<'_> {
        match self {
            WemmPixels::Patches(p) => {
                WemmImage { pixels: PatchSource::Patches(&p.data), grid_h: p.grid_h, grid_w: p.grid_w }
            }
            &WemmPixels::Rgb { ref data, width, height, grid_h, grid_w } => {
                WemmImage { pixels: PatchSource::Rgb { data, width, height }, grid_h, grid_w }
            }
        }
    }

    fn merged_tokens(&self) -> usize {
        match self {
            WemmPixels::Patches(p) => p.merged_tokens(),
            WemmPixels::Rgb { grid_h, grid_w, .. } => grid_h * grid_w / (MERGE * MERGE),
        }
    }

    fn raw_bytes(&self) -> usize {
        match self {
            WemmPixels::Patches(_) => 0,
            WemmPixels::Rgb { data, .. } => data.len(),
        }
    }
}

/// `VELOX_WEMM_GPU_RESIZE=0` keeps the embedding model's image preprocessing on the host.
fn wemm_device_resize() -> bool {
    !std::env::var("VELOX_WEMM_GPU_RESIZE").is_ok_and(|v| v == "0")
}

/// One input for the worker: its token ids, image and recording's log-mel (empty without one).
struct WemmItem {
    ids: Vec<u32>,
    image: Option<WemmPixels>,
    mel: Vec<f32>,
}

pub(crate) struct WemmCall {
    items: Vec<WemmItem>,
    reply: mpsc::Sender<Result<Vec<Vec<f32>>, CoreError>>,
}

impl WemmCall {
    fn has_audio(&self) -> bool {
        self.items.iter().any(|x| !x.mel.is_empty())
    }
}

/// WeMM-Embedding on its own (`velox serve-wemm`): `/v1/embeddings` without a chat model. One
/// worker thread owns the device; requests reach it through a channel.
pub struct EmbedEngine<B: Backend> {
    wemm: Arc<Multimodal<B>>,
    calls: Mutex<mpsc::Sender<WemmCall>>,
    worker: JoinHandle<()>,
}

impl<B> EmbedEngine<B>
where
    B: Backend + Send + Sync + 'static,
    B::Buffer: Send + Sync,
    B::Chunk: Send + Sync,
{
    /// Warms the model up on its worker thread and returns once it can serve.
    pub fn new(b: B, wemm: Multimodal<B>) -> Result<Self, CoreError> {
        let wemm = Arc::new(wemm);
        let (tx, rx) = mpsc::channel::<WemmCall>();
        let (ready_tx, ready_rx) = mpsc::channel();
        let model = wemm.clone();
        let worker = std::thread::Builder::new()
            .name("wemm-engine".into())
            .spawn(move || {
                let ready = b.bind_thread().and_then(|()| model.warm_up(&b, &[]));
                let ok = ready.is_ok();
                let _ = ready_tx.send(ready);
                if ok {
                    serve_calls(&b, &model, &rx);
                }
            })
            .map_err(|e| CoreError::Backend(format!("wemm engine thread: {e}")))?;
        ready_rx
            .recv()
            .map_err(|_| CoreError::Backend("the embedding engine stopped during load".into()))??;
        Ok(Self { wemm, calls: Mutex::new(tx), worker })
    }
}

/// Answers calls until every sender is gone, parking the model when it has been idle.
fn serve_calls<B: Backend>(b: &B, model: &Multimodal<B>, rx: &mpsc::Receiver<WemmCall>) {
    loop {
        let next = side_park_idle().and_then(|idle| model.park_idle(b, idle, true));
        let call = match next {
            Some(at) => match rx.recv_timeout(at.saturating_duration_since(Instant::now())) {
                Ok(c) => c,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            },
            None => match rx.recv() {
                Ok(c) => c,
                Err(_) => return,
            },
        };
        model.run(b, call, &[], true);
    }
}

impl<B> ChatEngine for EmbedEngine<B>
where
    B: Backend + Send + Sync,
    B::Buffer: Send + Sync,
    B::Chunk: Send + Sync,
{
    fn architecture(&self) -> &str {
        "WeMMEmbedding"
    }

    fn generate(&self, _request: &Value, _emit: &mut dyn FnMut(Delta), _cancelled: &dyn Fn() -> bool) -> Result<Outcome, ApiError> {
        Err(ApiError::not_implemented("this server only embeds (POST /v1/embeddings)"))
    }

    fn lost(&self) -> Option<String> {
        self.worker.is_finished().then(|| "the embedding engine stopped".to_string())
    }

    fn multimodal(&self) -> Option<MultimodalInfo<'_>> {
        Some(self.wemm.info())
    }

    fn embed_multimodal(
        &self,
        inputs: &[MultimodalInput<'_>],
        instruction: &str,
        max_image_tokens: usize,
        truncate: bool,
    ) -> Result<EmbedOutcome, ApiError> {
        let calls = self.calls.lock().unwrap_or_else(|e| e.into_inner()).clone();
        self.wemm.embed(inputs, instruction, max_image_tokens, truncate, &|call| {
            calls.send(call).map_err(|_| ApiError::internal("the embedding engine stopped"))
        })
    }
}
