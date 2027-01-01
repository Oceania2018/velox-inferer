//! OpenAI-compatible HTTP API.
//!
//! Endpoints: `GET /health`, `GET /version` (the commit this binary was built from and its
//! latest changes, see [`build_info`]), `GET /changes` (CHANGES.md), `GET /v1/models`, `GET /metrics` (Prometheus text, including the
//! `velox_max_concurrency` gauge llm-inference-daemon probes), `POST /v1/chat/completions`
//! (JSON or SSE stream), `POST /v1/systemone` (ninfer's System One decisions, see
//! [`systemone`]) when the engine scores, and `POST /v1/embeddings` (OpenAI's) when it has a text
//! embedding model. Responses carry llama.cpp-style `timings` like
//! ninfer's, so the replay gate and the daemon read both engines the same way.
//!
//! The API layer is engine-agnostic: it validates and frames requests and hands them to a
//! [`ChatEngine`]. Model execution lives behind that trait.

pub mod build_info;
pub mod judge;
pub mod pipeline;
pub mod residency;
pub mod systemone;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

/// An OpenAI-style error: HTTP status, `type` and `code`.
#[derive(Clone, Debug, PartialEq)]
pub struct ApiError {
    pub status: u16,
    pub kind: &'static str,
    pub code: &'static str,
    pub message: String,
}

impl ApiError {
    pub fn invalid(message: impl Into<String>) -> Self {
        ApiError {
            status: 400,
            kind: "invalid_request_error",
            code: "invalid_request",
            message: message.into(),
        }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        ApiError {
            status: 500,
            kind: "server_error",
            code: "internal_error",
            message: message.into(),
        }
    }

    pub fn not_implemented(message: impl Into<String>) -> Self {
        ApiError {
            status: 501,
            kind: "server_error",
            code: "not_implemented",
            message: message.into(),
        }
    }

    /// The caller went away before the answer was complete ([`ChatEngine::generate`]'s
    /// `cancelled`). Nobody is left to read it; 499 is nginx's status for this.
    pub fn cancelled() -> Self {
        Self {
            status: 499,
            kind: "invalid_request_error",
            code: "client_closed_request",
            message: "the client disconnected".into(),
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.code == "client_closed_request"
    }

    fn body(&self) -> Value {
        json!({"error": {"message": self.message, "type": self.kind, "code": self.code, "param": Value::Null}})
    }
}

/// A response body produced over time (see [`SideService::speech_stream`]).
pub struct ByteStream {
    pub content_type: &'static str,
    pub chunks: std::sync::mpsc::Receiver<Vec<u8>>,
}

/// A model this process serves next to the chat engine, on the same device and CUDA context
/// (e.g. `serve --asr-gguf`: speech recognition beside the 27B, instead of a second process with
/// its own context, workspaces and allocator slack). A `POST /v1/chat/completions` whose `model`
/// is [`SideService::model_id`] goes to it, outside the chat lanes: it has its own scheduler.
pub trait SideService: Send + Sync {
    fn model_id(&self) -> &str;
    /// Answers one chat completion request (non-streaming) addressed to this model.
    fn chat(&self, request: &Value) -> Result<Value, ApiError>;
    /// Answers one `POST /ocr/recognize/json` (the OCR service's JSON API): the HTTP status and
    /// body. `None` when this model does not read text.
    fn ocr(&self, _request: &[u8]) -> Option<(u16, Value)> {
        None
    }

    /// Answers the OCR service's `multipart/form-data` uploads: `POST /ocr/recognize/upload`
    /// (`single`, one `file`) and `POST /ocr/recognize` (any number of `images`).
    fn ocr_form(&self, _content_type: &str, _body: &[u8], _single: bool) -> Option<(u16, Value)> {
        None
    }
    /// Answers one OpenAI `POST /v1/audio/speech` request: the audio bytes and their content
    /// type. `None` when this model does not synthesize speech.
    fn speech(&self, _request: &Value) -> Option<Result<(Vec<u8>, &'static str), ApiError>> {
        None
    }
    /// [`SideService::speech`] streamed: the response's content type and its body in chunks as
    /// they are produced (the channel closes at the end). Dropping the receiver (the client went
    /// away) must stop the work. `None` when this model does not stream speech.
    fn speech_stream(&self, _request: &Value) -> Option<Result<ByteStream, ApiError>> {
        None
    }
    /// Why it can no longer serve, if it can't (as [`ChatEngine::lost`]: `GET /health` answers
    /// 503 and the process exits after the current response, for the restart policy).
    fn lost(&self) -> Option<String> {
        None
    }
}

/// Incremental output of a generation.
#[derive(Clone, Debug, PartialEq)]
pub enum Delta {
    Content(String),
    /// The answer's reasoning (its think block, without the tags): OpenAI-compatible
    /// `reasoning_content`, sent before the content it led to.
    Reasoning(String),
    /// One complete OpenAI `tool_calls[]` entry (`{"index","id","type","function":{...}}`).
    ToolCall(Value),
}

/// Final accounting for a generation.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub finish_reason: String,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    /// Engine-side wait from hand-off until the request's prefill began.
    pub queue_ms: f64,
    /// Server-side prefill time of the uncached prompt tokens.
    pub prompt_ms: f64,
    /// Server-side time from the first to the last generated token.
    pub predicted_ms: f64,
    /// When the first token was sampled. Engines that emit their output only once it is complete
    /// must set it; without it the first emitted delta stands in.
    pub first_token: Option<Instant>,
    /// The lane the request ran on as its token's reserved slot (`slot_token`), if it did.
    pub slot: Option<usize>,
}

/// A granted (or renewed) slot reservation (`POST /v1/slots/reserve`).
#[derive(Clone, Debug, PartialEq)]
pub struct SlotGrant {
    pub token: String,
    pub lane: usize,
    /// Unix milliseconds.
    pub expires_at_ms: u64,
    /// How long the hold outlives the token's last use (see [`SLOT_IDLE_S`]).
    pub idle_timeout_s: f64,
    /// The token already held the lane: its expiry was moved, nothing was waited for.
    pub renewed: bool,
    pub waited_ms: u64,
}

/// One held lane (`GET /v1/slots`).
#[derive(Clone, Debug, PartialEq)]
pub struct SlotHold {
    pub token: String,
    pub lane: usize,
    pub expires_at_ms: u64,
    /// A request runs on the lane (an outsider's still finishing, or the holder's own).
    pub busy: bool,
}

/// The engine's reservations (`GET /v1/slots`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlotStatus {
    pub lanes: usize,
    pub max_holds: usize,
    pub holds: Vec<SlotHold>,
}

/// Why a reservation was not granted.
#[derive(Clone, Debug, PartialEq)]
pub enum SlotError {
    /// Every reservable lane is held by other tokens (409 `no_slot`).
    NoSlot(String),
    /// The chosen lane's in-flight work did not finish within `wait_timeout_s` (504).
    WaitTimeout(String),
    /// The hold was released while the call waited for it (409 `released`).
    Released,
    /// The engine has no reserved slots (501 `slots_unsupported`).
    Unsupported,
    /// The engine could not answer (503).
    Failed(String),
}

/// Load figures `GET /metrics` reports as `velox_slot_holds`, `velox_queue_depth` and
/// `velox_lanes_busy`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EngineLoad {
    pub slot_holds: u64,
    /// Requests handed to the engine and not yet admitted to a lane.
    pub queue_depth: u64,
    pub lanes_busy: u64,
}

/// Result of a scoring request ([`ChatEngine::score`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ScoreOutcome {
    /// Log-probability of each candidate, in request order; with branches, branch-major
    /// (`[branch][candidate]`).
    pub logprobs: Vec<f32>,
    pub prompt_tokens: u64,
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: u64,
    /// Engine-side wait from hand-off until the request's prefill began.
    pub queue_ms: f64,
    /// Decoder layers the answer was read after (System One early exit); 0: not reported.
    pub layers: usize,
}

/// One scoring prompt of [`ChatEngine::score`]: a chat request whose prompt ends inside its final
/// assistant message (`request.messages`, rendered as a continuation; nothing is generated), the
/// `candidates` texts (one token each) whose log-probabilities are read after it, and optional
/// `branches` (a few tokens each), each appended to the prompt on its own with the candidates
/// scored after every branch.
#[derive(Clone, Copy, Debug)]
pub struct ScoreQuery<'a> {
    pub request: &'a Value,
    pub candidates: &'a [String],
    pub branches: &'a [String],
    /// The request's `slot_token` (see [`ChatEngine::slot_reserve`]).
    pub slot_token: Option<&'a str>,
    /// System One `layers` (the same for every query of a request); `None`: the engine's default.
    pub layers: Option<usize>,
    /// Binary images the request's `velox-bytes:` URLs refer to (see
    /// [`systemone::attachment_ref`]); the same for every query of a request.
    pub attachments: &'a [&'a [u8]],
}

/// How often a running generation asks whether its client is still there.
pub const CANCEL_POLL: Duration = Duration::from_millis(250);

pub trait ChatEngine: Send + Sync {
    /// The architecture of the loaded model, e.g. "Qwen3_5ForCausalLM".
    fn architecture(&self) -> &str;
    /// Runs one chat request (already validated to have `messages`), emitting deltas as they
    /// are produced. An engine that generates for long calls `cancelled` every
    /// [`CANCEL_POLL`] or so; once it says true it stops, frees the lane and returns
    /// [`ApiError::cancelled`].
    fn generate(
        &self,
        request: &Value,
        emit: &mut dyn FnMut(Delta),
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Outcome, ApiError>;
    /// Housekeeping after a response has been delivered, while no request may be waiting (e.g.
    /// preparing memory the next one would otherwise allocate). Returns promptly once one is.
    fn idle(&self) {}
    /// Why the engine can no longer serve (e.g. its device context failed), if it can't. Then
    /// `GET /health` answers 503 and the process exits after the current response, so the
    /// container's restart policy brings up a working one.
    fn lost(&self) -> Option<String> {
        None
    }
    /// Engine gauges appended to `GET /metrics` as Prometheus text: device memory and the
    /// context cache tiers. Nothing by default.
    fn gauges(&self, _out: &mut String) {}
    /// Whether [`Self::score`] is implemented. Without it `POST /v1/systemone` answers 404,
    /// which llm-inference-daemon's probe reads as "unsupported".
    fn scores(&self) -> bool {
        false
    }
    /// Scores each query (see [`ScoreQuery`]), in order; the first error fails the call. The
    /// queries of one System One request share the start of their prompts (system, state,
    /// images), which an engine can feed once.
    fn score(&self, _queries: &[ScoreQuery<'_>]) -> Result<Vec<ScoreOutcome>, ApiError> {
        Err(ApiError::not_implemented("this engine does not score"))
    }
    /// Reserves a lane for `token` until it is idle for `duration` (or renews the token's hold),
    /// waiting at most `wait` for the lane's in-flight work. Requests carrying the token
    /// (`slot_token`) then run on that lane ahead of every queue until the hold lapses or is
    /// released.
    fn slot_reserve(
        &self,
        _token: &str,
        _duration: Duration,
        _wait: Duration,
    ) -> Result<SlotGrant, SlotError> {
        Err(SlotError::Unsupported)
    }
    /// Releases `token`'s hold: false when it holds nothing (unknown or expired).
    fn slot_release(&self, _token: &str) -> Result<bool, SlotError> {
        Err(SlotError::Unsupported)
    }
    /// The current holds, when the engine has reserved slots.
    fn slot_status(&self) -> Option<SlotStatus> {
        None
    }
    /// Whether `token` holds a lane now: its requests skip the server's lane semaphore.
    fn slot_active(&self, _token: &str) -> bool {
        false
    }
    /// Queue and lane figures for `GET /metrics`, when the engine tracks them.
    fn load(&self) -> Option<EngineLoad> {
        None
    }
    /// Device memory in use and in all, as last measured, for `GET /v1/models/status`.
    fn device_memory(&self) -> Option<(u64, u64)> {
        None
    }
    /// How long a side model stays in device memory unused, when it is moved out at all.
    fn side_idle(&self) -> Option<Duration> {
        None
    }
    /// Whether [`Self::relevance_coarse`] is implemented (an image-text model is loaded). Without
    /// it System One `prefilter` is unavailable (every image is judged).
    fn relevance(&self) -> bool {
        false
    }
    /// Whether the coarse stage is the multimodal embedding model (no image-text model loaded):
    /// its `logits` are then cosines, on another scale than FG-CLIP's, so no FG-CLIP threshold
    /// or calibration applies to them.
    fn coarse_is_multimodal(&self) -> bool {
        false
    }
    /// System One `prefilter`'s coarse stage: decodes `images` (JPEG / PNG), each resized to
    /// at most `max_patches` 16x16 patches, encodes them once, and returns one relevance logit
    /// per image for each of `queries` (an image-text model's `cos * scale + bias`; its sigmoid
    /// is the probability).
    fn relevance_coarse(
        &self,
        _queries: &[&str],
        _images: &[&[u8]],
        _max_patches: usize,
    ) -> Result<CoarseOutcome, ApiError> {
        Err(ApiError::not_implemented("this engine has no image-text model"))
    }
    /// The name of the text embedding model, when one is loaded ([`Self::embed`]). Without it
    /// `POST /v1/embeddings` answers 404 and System One rank `prefilter` is unavailable.
    fn embedder(&self) -> Option<&str> {
        None
    }
    /// The multimodal embedding model (WeMM) `/v1/embeddings` serves, when one is loaded.
    fn multimodal(&self) -> Option<MultimodalInfo<'_>> {
        None
    }
    /// Unit embeddings of `inputs`, in order, under `instruction` (empty: none). Images are
    /// resized to at most `max_image_tokens`. A text over the model's length is cut when
    /// `truncate`, else the call fails.
    fn embed_multimodal(
        &self,
        _inputs: &[MultimodalInput<'_>],
        _instruction: &str,
        _max_image_tokens: usize,
        _truncate: bool,
    ) -> Result<EmbedOutcome, ApiError> {
        Err(ApiError::not_implemented("no multimodal embedding model loaded"))
    }
    /// The name of the image matching model, when one is loaded ([`Self::match_images`]).
    fn matcher(&self) -> Option<&str> {
        None
    }
    /// Points that show the same spot in both images of each pair (indexes into `images`, encoded
    /// files), at most `max_points` per pair.
    fn match_images(&self, _images: &[&[u8]], _pairs: &[(usize, usize)], _max_points: usize) -> Result<MatchOutcome, ApiError> {
        Err(ApiError::not_implemented("no image matching model loaded"))
    }
    /// Tokens one input may have at most (0 without an embedding model).
    fn embed_max_tokens(&self) -> usize {
        0
    }
    /// Unit embeddings of `inputs`, in order, each ending with the model's end token. An input
    /// over `max_tokens` tokens (end token included) is cut to it when `truncate`, else the call
    /// is a 400 before anything runs.
    fn embed(
        &self,
        _inputs: &[EmbedInput<'_>],
        _max_tokens: usize,
        _truncate: bool,
    ) -> Result<EmbedOutcome, ApiError> {
        Err(ApiError::not_implemented("this engine has no text embedding model"))
    }
    /// The name of the reranker, when one is loaded ([`Self::rerank`]). With it System One judges
    /// rank and each_image noul questions with the reranker (unless a question asks for the chat
    /// model).
    fn reranker(&self) -> Option<&str> {
        None
    }
    /// Scores every document of each group against the group's instruction and query (a
    /// cross-encoder's probability that the document meets them), in order.
    fn rerank(&self, _groups: &[RerankGroup<'_>]) -> Result<RerankOutcome, ApiError> {
        Err(ApiError::not_implemented("this engine has no reranker"))
    }
    /// The name of the text-only reranker, when one is loaded ([`Self::text_rerank`]): System
    /// One's text route for rank questions (see [`pipeline`]).
    fn text_reranker(&self) -> Option<&str> {
        None
    }
    /// [`Self::rerank`] on the text-only reranker (text documents only).
    fn text_rerank(&self, _groups: &[RerankGroup<'_>]) -> Result<RerankOutcome, ApiError> {
        Err(ApiError::not_implemented("this engine has no text reranker"))
    }
    /// The name of the point segmentation model, when one is loaded ([`Self::segment_point`]).
    fn segmenter(&self) -> Option<&str> {
        None
    }
    /// The outline of the object at `point` (fractions of the image) in `image` (a data URL),
    /// as depth-measure-service's `/segment_measure` answers it.
    fn segment_point(&self, _image: &str, _point: (f32, f32)) -> Result<Value, ApiError> {
        Err(ApiError::not_implemented("this engine has no segmentation model"))
    }
}

/// One query of [`ChatEngine::rerank`] and its documents.
#[derive(Clone, Debug)]
pub struct RerankGroup<'a> {
    pub instruction: &'a str,
    pub query: &'a str,
    pub docs: Vec<RerankInput<'a>>,
}

/// A document of [`RerankGroup`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RerankInput<'a> {
    Text(&'a str),
    /// Encoded image bytes (JPEG / PNG).
    Image(&'a [u8]),
}

/// [`ChatEngine::rerank`]'s answer.
#[derive(Clone, Debug, Default)]
pub struct RerankOutcome {
    /// Per group, one score in [0, 1] per document.
    pub scores: Vec<Vec<f32>>,
    /// Prompt tokens of every pair.
    pub tokens: u64,
    /// Tokenizing and preprocessing the images, and the model's time (queue included).
    pub prepare_ms: f64,
    pub model_ms: f64,
}

/// One input of [`ChatEngine::embed`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MultimodalInput<'a> {
    Text(&'a str),
    /// An encoded image (JPEG / PNG).
    Image(&'a [u8]),
    /// A WAV file.
    Audio(&'a [u8]),
}

/// [`ChatEngine::match_images`]'s answer.
#[derive(Clone, Debug, Default)]
pub struct MatchOutcome {
    /// Width and height of each image.
    pub sizes: Vec<(usize, usize)>,
    /// Per pair, matches `[x0, y0, x1, y1]` in pixels of its first and second image.
    pub points: Vec<Vec<[f32; 4]>>,
    pub decode_ms: f64,
    /// The model's time, queue included.
    pub model_ms: f64,
}

#[derive(Clone, Copy)]
pub struct MultimodalInfo<'a> {
    pub id: &'a str,
    /// The server's cap on `max_image_tokens` (a request without one gets
    /// [`DEFAULT_IMAGE_TOKENS`]).
    pub max_image_tokens: usize,
}

/// Smallest `max_image_tokens` a request may ask for (the model's smallest image).
pub const MIN_IMAGE_TOKENS: usize = 64;
/// Length of a `/v1/embeddings` vector of the multimodal model when the request has no `dimensions`.
const DEFAULT_EMBED_DIMS: usize = 768;
/// Image tokens of an `/v1/embeddings` request without `max_image_tokens`.
pub const DEFAULT_IMAGE_TOKENS: usize = 64;

pub enum EmbedInput<'a> {
    Text(&'a str),
    /// Token ids (OpenAI's token-array input), without the end token.
    Tokens(&'a [u32]),
}

/// [`ChatEngine::embed`]'s answer.
#[derive(Clone, Debug, Default)]
pub struct EmbedOutcome {
    /// Unit vectors, one per input.
    pub embeddings: Vec<Vec<f32>>,
    /// Per input: tokens embedded (end token included), and whether it was cut.
    pub tokens: Vec<usize>,
    pub truncated: Vec<bool>,
    pub tokenize_ms: f64,
    /// The model's time, queue included.
    pub model_ms: f64,
}

/// Inputs of one `/v1/embeddings` request, at most (OpenAI's limit).
pub const MAX_EMBED_INPUTS: usize = 2048;

/// [`ChatEngine::relevance_coarse`]'s answer.
#[derive(Clone, Debug, Default)]
pub struct CoarseOutcome {
    /// Per query, one per image, in order.
    pub logits: Vec<Vec<f32>>,
    /// Per query: its tokens (with the end token), and whether it was cut to the model's length.
    pub query_tokens: Vec<usize>,
    pub query_truncated: Vec<bool>,
    /// Decoding and preprocessing the images, and the model's device time (queue included).
    pub decode_ms: f64,
    pub model_ms: f64,
}

/// Text stage 0 in flight (see `Server::start_text_stage0`): per question its cache key, the
/// classes already known and the workers still classifying.
struct TextStage0 {
    t0: Instant,
    asks: Vec<(String, String)>,
    found: std::collections::HashMap<String, (pipeline::Class, &'static str)>,
    pending: std::collections::HashMap<String, std::sync::mpsc::Receiver<pipeline::Class>>,
}

impl TextStage0 {
    /// Per question: its class and the answer's `stage0` (`class`, `source`: model | cache |
    /// timeout, `ms`: from the request's start until stage 0 was known, `wait_ms`: how long the
    /// request waited for it after the reranker). Waits for the workers at
    /// most until [`pipeline::understand_timeout`] after the start; past it a question counts as
    /// `reason` (the late result still fills the cache).
    fn resolve(mut self) -> std::collections::HashMap<String, (pipeline::Class, Value)> {
        let deadline = self.t0 + pipeline::understand_timeout();
        let waiting = Instant::now();
        for (key, rx) in std::mem::take(&mut self.pending) {
            let got = match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                Ok(c) => (c, "model"),
                Err(_) => {
                    eprintln!("[systemone] text stage 0 timed out; grading with the chat model");
                    (pipeline::Class::Reason, "timeout")
                }
            };
            self.found.insert(key, got);
        }
        let ms = (self.t0.elapsed().as_secs_f64() * 1e4).round() / 10.0;
        let wait_ms = (waiting.elapsed().as_secs_f64() * 1e4).round() / 10.0;
        self.asks
            .into_iter()
            .map(|(name, key)| {
                let (class, source) = self.found[&key].clone();
                let info = json!({"class": class.name(), "source": source, "ms": ms, "wait_ms": wait_ms});
                (name, (class, info))
            })
            .collect()
    }
}

/// The request-level prefilter over text score questions (see `Server::score_prefilter`).
struct ScorePrefilterRun {
    /// `None`: no text reranker nor embedding model on this server, every question judged.
    coarse: Option<ScoreCoarse>,
}

struct ScoreCoarse {
    /// (question, score, rank), best first: the text reranker's P(yes), or the cosine with the
    /// query.
    ranked: Vec<(String, f32, usize)>,
    judged: usize,
    /// What the response's `prefilter` says about the model that ranked.
    info: Value,
}

/// A prefiltered rank question's coarse stage (see `Server::rank_prefilter`).
struct RankPrefilterRun {
    /// `None`: no embedding model on this server, every candidate graded.
    coarse: Option<RankCoarse>,
}

struct RankCoarse {
    /// The question as asked (all candidates): legend, threshold, and its source.
    question: systemone::Question,
    /// Cosine of every candidate (source order), and the indexes by descending cosine.
    cosines: Vec<f32>,
    order: Vec<usize>,
    judged: usize,
    query_tokens: usize,
    query_truncated: bool,
}

/// A prefiltered question's coarse stage (see `ChatServer::prefilter`).
struct PrefilterRun {
    kind: systemone::Kind,
    /// `None`: no image-text model on this server, every image judged.
    ranked: Option<Ranked>,
    /// The sampled cutoff still to decide (see [`systemone::Probe`]), and once decided, the
    /// answer's `prefilter.probe`.
    probe: Option<ProbeRun>,
    probe_info: Option<Value>,
}

/// A sampled cutoff between the coarse ranking and the reranker: the images by coarse rank and
/// the segment length.
#[derive(Clone)]
struct ProbeRun {
    order: Vec<usize>,
    seg_len: usize,
    probe: systemone::Probe,
}

struct Ranked {
    /// Per image: sigmoid of the coarse logit, and rank (0 = best).
    score: Vec<f32>,
    /// The raw coarse logits (the FG-CLIP route's calibration reads them).
    logits: Vec<f32>,
    rank: Vec<usize>,
    judged: usize,
    query_tokens: usize,
    query_truncated: bool,
    /// The patch budget the images were read at.
    patches: usize,
}

/// Engine for a model whose execution path velox does not implement yet. Loading, health,
/// routing and metrics work; chat requests answer 501 with the reason.
pub struct UnimplementedEngine {
    pub architecture: String,
}

impl ChatEngine for UnimplementedEngine {
    fn architecture(&self) -> &str {
        &self.architecture
    }

    fn generate(
        &self,
        _: &Value,
        _: &mut dyn FnMut(Delta),
        _: &dyn Fn() -> bool,
    ) -> Result<Outcome, ApiError> {
        Err(ApiError::not_implemented(format!(
            "velox-inferer has no execution path for {} yet (docs/architecture.md, next steps)",
            self.architecture
        )))
    }
}

/// Exit status when [`ChatEngine::lost`] ends the process (EX_SOFTWARE).
const DEVICE_LOST_EXIT: i32 = 70;

pub struct Config {
    pub model_id: String,
    pub max_concurrency: u32,
    /// Extra `velox_info` labels, e.g. variant and profile.
    pub info: Vec<(String, String)>,
}

/// Counting semaphore bounding concurrent generations to the engine's lanes. Requests on a
/// reserved slot (a valid `slot_token`) do not take a permit: outsiders queued here must not
/// delay them, and the engine admits them to their held lane ahead of its own queue.
struct Lanes {
    free: Mutex<u32>,
    cv: Condvar,
    /// Requests waiting here for a permit (part of `velox_queue_depth`).
    waiting: AtomicU64,
}

impl Lanes {
    fn acquire(&self) -> LaneGuard<'_> {
        let mut free = self.free.lock().unwrap();
        if *free == 0 {
            self.waiting.fetch_add(1, Ordering::Relaxed);
            while *free == 0 {
                free = self.cv.wait(free).unwrap();
            }
            self.waiting.fetch_sub(1, Ordering::Relaxed);
        }
        *free -= 1;
        LaneGuard(self)
    }
}

/// A hold has no fixed length: it lasts while its token is in use and lapses this long after
/// the last use (a reserve call with the token, or a request of the token running on the lane).
/// A client that goes away without releasing frees the lane after this idle time.
pub const SLOT_IDLE_S: f64 = 60.0;
/// Default and longest wait for the chosen lane's in-flight work.
pub const SLOT_DEFAULT_WAIT_S: f64 = 30.0;
pub const SLOT_MAX_WAIT_S: f64 = 120.0;

/// A slot token: 1-128 characters of `[A-Za-z0-9_.:-]`.
fn valid_slot_token(t: &str) -> bool {
    (1..=128).contains(&t.len())
        && t.bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b':' | b'-'))
}

/// A fresh slot token for a reserve call without one. Unguessable enough for a token that only
/// grants scheduling priority on one node (std's randomly keyed SipHash over time and a counter);
/// the hub passes its own reservation ids.
fn new_slot_token() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let half = |salt: u64| {
        let mut h = RandomState::new().build_hasher();
        h.write_u128(nanos);
        h.write_u64(n);
        h.write_u64(salt);
        h.finish()
    };
    format!("slot_{:016x}{:016x}", half(1), half(2))
}

/// The JSON error of a slot endpoint: `{"error": {"code", "message"}}`.
fn slot_error(code: &str, message: impl Into<String>) -> Value {
    json!({"error": {"code": code, "message": message.into()}})
}

/// Histogram bucket bounds (seconds), ninfer's, so one query reads both engines.
const BUCKETS: [f64; 20] = [
    0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0,
    160.0, 320.0, 640.0, 1280.0,
];

#[derive(Default)]
struct Histogram {
    /// Per-bucket counts (inclusive upper bounds), the last for `+Inf`.
    bins: [u64; BUCKETS.len() + 1],
    sum: f64,
}

impl Histogram {
    fn observe(&mut self, seconds: f64) {
        if !seconds.is_finite() || seconds < 0.0 {
            return;
        }
        self.bins[BUCKETS.partition_point(|&b| b < seconds)] += 1;
        self.sum += seconds;
    }

    fn render(&self, out: &mut String, name: &str, help: &str) {
        use std::fmt::Write as _;
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} histogram");
        let mut count = 0;
        for (i, n) in self.bins.iter().enumerate() {
            count += n;
            let le = BUCKETS.get(i).map_or("+Inf".to_string(), f64::to_string);
            let _ = writeln!(out, "{name}_bucket{{le=\"{le}\"}} {count}");
        }
        let _ = writeln!(out, "{name}_sum {}\n{name}_count {count}", self.sum);
    }
}

/// Latency of settled generations (completed, or abandoned by the client); engine failures are
/// counted in `velox_request_errors_total` only.
#[derive(Default)]
struct Latency {
    ttft: Histogram,
    queue: Histogram,
    duration: Histogram,
}

struct LaneGuard<'a>(&'a Lanes);

impl Drop for LaneGuard<'_> {
    fn drop(&mut self) {
        *self.0.free.lock().unwrap() += 1;
        self.0.cv.notify_one();
    }
}

pub struct Server {
    cfg: Config,
    /// Shared with stage 0's workers (see `Server::understand`).
    engine: Arc<dyn ChatEngine>,
    /// Stage 0 results by description text, across requests.
    stage0: Arc<Mutex<pipeline::Stage0Cache>>,
    lanes: Lanes,
    requests: AtomicU64,
    errors: AtomicU64,
    /// Chat requests whose client left before the answer was complete.
    cancelled: AtomicU64,
    prompt_tokens: AtomicU64,
    cached_tokens: AtomicU64,
    latency: Mutex<Latency>,
    started: u64,
    /// Models served beside the engine (see [`SideService`]).
    side: Vec<Arc<dyn SideService>>,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

struct Request {
    method: String,
    path: String,
    /// The `Content-Type` header ("" when absent).
    content_type: String,
    body: Vec<u8>,
}

const MAX_BODY: usize = 256 << 20;
/// Items, images, encoded bytes per image and instruction bytes of one multimodal
/// `/v1/embeddings` request.
const MAX_MM_ITEMS: usize = 256;
const MAX_MM_IMAGES: usize = 64;
const MAX_MM_IMAGE_BYTES: usize = 20 << 20;
/// Recordings one request may hold, and the bytes of each.
const MAX_MM_CLIPS: usize = 16;
const MAX_MM_AUDIO_BYTES: usize = 24 << 20;
const MAX_MM_INSTRUCTION: usize = 4000;
/// Images and pairs of one `/v1/image-match` request, and points per pair (its default too).
const MAX_MATCH_IMAGES: usize = 64;
const MAX_MATCH_PAIRS: usize = 256;
const MAX_MATCH_POINTS: usize = 1500;

fn read_request(r: &mut BufReader<TcpStream>) -> std::io::Result<Option<Request>> {
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let (method, target) = (
        parts.next().unwrap_or("").to_string(),
        parts.next().unwrap_or("").to_string(),
    );
    let path = target.split('?').next().unwrap_or("").to_string();
    let (mut length, mut chunked) = (0usize, false);
    let mut content_type = String::new();
    loop {
        let mut h = String::new();
        r.read_line(&mut h)?;
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            match k.trim().to_ascii_lowercase().as_str() {
                "content-length" => length = v.trim().parse().unwrap_or(0),
                "transfer-encoding" => chunked = v.to_ascii_lowercase().contains("chunked"),
                "content-type" => content_type = v.trim().to_string(),
                _ => {}
            }
        }
    }
    let mut body = Vec::new();
    if chunked {
        loop {
            let mut size = String::new();
            r.read_line(&mut size)?;
            let n = usize::from_str_radix(size.trim().split(';').next().unwrap_or("0"), 16)
                .unwrap_or(0);
            if n == 0 || body.len() + n > MAX_BODY {
                break;
            }
            let start = body.len();
            body.resize(start + n + 2, 0);
            r.read_exact(&mut body[start..])?;
            body.truncate(start + n);
        }
    } else if length > 0 {
        if length > MAX_BODY {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "request body too large",
            ));
        }
        body.resize(length, 0);
        r.read_exact(&mut body)?;
    }
    Ok(Some(Request {
        method,
        path,
        content_type,
        body,
    }))
}

fn respond(w: &mut TcpStream, status: u16, content_type: &str, body: &[u8]) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        422 => "Unprocessable Entity",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Error",
    };
    write!(w, "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len())?;
    w.write_all(body)?;
    w.flush()
}

/// Writes a [`ByteStream`] as a chunked 200 response, flushing each chunk; stops (dropping the
/// receiver, which stops the producer) when the client goes away.
fn stream_body(w: &mut TcpStream, st: ByteStream) -> std::io::Result<()> {
    write!(
        w,
        "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
        st.content_type
    )?;
    w.flush()?;
    for chunk in st.chunks.iter() {
        if chunk.is_empty() {
            continue;
        }
        write!(w, "{:x}\r\n", chunk.len())?;
        w.write_all(&chunk)?;
        w.write_all(b"\r\n")?;
        w.flush()?;
    }
    w.write_all(b"0\r\n\r\n")?;
    w.flush()
}

/// Whether the client closed its connection, without waiting (beyond the shortest read timeout).
/// The request has been read, so anything else the client sends is dropped. A client that only
/// closes its sending side counts as gone too, as in most HTTP servers. One that vanishes without
/// closing (power loss) is not noticed. Changes the socket's read timeout.
fn client_gone(s: &TcpStream) -> bool {
    use std::io::ErrorKind::{Interrupted, TimedOut, WouldBlock};
    // Not `set_nonblocking`: that would apply to the clone the response is written to as well.
    if s.set_read_timeout(Some(Duration::from_millis(1))).is_err() {
        return false;
    }
    let mut s = s;
    let mut rest = [0u8; 1024];
    // Bounded, so a client that keeps sending cannot hold the thread here.
    for _ in 0..16 {
        match s.read(&mut rest) {
            Ok(0) => return true,
            Ok(_) => {}
            Err(e) => return !matches!(e.kind(), WouldBlock | TimedOut | Interrupted),
        }
    }
    false
}

fn respond_json(w: &mut TcpStream, status: u16, v: &Value) -> std::io::Result<()> {
    respond(w, status, "application/json", v.to_string().as_bytes())
}

/// Writes one HTTP/1.1 chunk holding an SSE `data:` event.
fn sse(w: &mut TcpStream, v: &Value) -> std::io::Result<()> {
    let payload = format!("data: {v}\n\n");
    write!(w, "{:x}\r\n{payload}\r\n", payload.len())?;
    w.flush()
}

impl Server {
    pub fn new(cfg: Config, engine: Box<dyn ChatEngine>) -> Arc<Self> {
        Self::with_side(cfg, engine, Vec::new())
    }

    /// [`Server::new`] with models served beside the engine (see [`SideService`]).
    pub fn with_side(
        cfg: Config,
        engine: Box<dyn ChatEngine>,
        side: Vec<Arc<dyn SideService>>,
    ) -> Arc<Self> {
        let lanes = Lanes {
            free: Mutex::new(cfg.max_concurrency.max(1)),
            cv: Condvar::new(),
            waiting: AtomicU64::new(0),
        };
        Arc::new(Server {
            cfg,
            engine: Arc::from(engine),
            stage0: Arc::new(Mutex::new(pipeline::Stage0Cache::new(1024))),
            lanes,
            requests: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            cancelled: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            cached_tokens: AtomicU64::new(0),
            latency: Mutex::default(),
            started: unix_now(),
            side,
        })
    }

    /// Serves until the process exits; one thread per connection.
    pub fn serve(self: &Arc<Self>, listener: TcpListener) -> std::io::Result<()> {
        for stream in listener.incoming() {
            let stream = stream?;
            let server = Arc::clone(self);
            std::thread::spawn(move || {
                let _ = server.handle(stream);
            });
        }
        Ok(())
    }

    fn handle(&self, stream: TcpStream) -> std::io::Result<()> {
        stream.set_read_timeout(Some(Duration::from_secs(300)))?;
        let mut w = stream.try_clone()?;
        let mut r = BufReader::new(stream);
        let Some(req) = read_request(&mut r)? else {
            return Ok(());
        };
        let r = self.route(&mut w, &req);
        if let Some(reason) = self.lost() {
            // The response (a 500 for this request) is out; nothing more can be served, so let
            // the restart policy start a fresh process instead of failing every request.
            let _ = w.flush();
            eprintln!("[fatal] exiting so the container restarts: {reason}");
            // Unit tests serve in-process; exiting would end the test binary.
            if !cfg!(test) {
                std::process::exit(DEVICE_LOST_EXIT);
            }
        }
        r
    }

    /// Why the process can no longer serve: the engine's reason, else a side model's.
    fn lost(&self) -> Option<String> {
        self.engine
            .lost()
            .or_else(|| self.side.iter().find_map(|s| s.lost().map(|r| format!("{}: {r}", s.model_id()))))
    }

    /// The side model a chat request names, with the parsed request. Only bodies that contain a
    /// side model's id are parsed here: chat requests (images included) are not parsed twice.
    fn side_request(&self, body: &[u8]) -> Option<(&Arc<dyn SideService>, Value)> {
        let named = |id: &str| {
            let quoted = format!("\"{id}\"");
            body.windows(quoted.len()).any(|w| w == quoted.as_bytes())
        };
        let side = self.side.iter().find(|s| named(s.model_id()))?;
        let request: Value = serde_json::from_slice(body).ok()?;
        (request["model"].as_str() == Some(side.model_id())).then_some((side, request))
    }

    /// `POST /v1/audio/speech`: the side model the request's `model` names, else the first that
    /// synthesizes speech.
    fn speech(&self, w: &mut TcpStream, body: &[u8]) -> std::io::Result<()> {
        let request: Value = match serde_json::from_slice(body) {
            Ok(v) => v,
            Err(e) => return respond_json(w, 400, &ApiError::invalid(format!("invalid JSON: {e}")).body()),
        };
        let named = request["model"].as_str();
        let mut order: Vec<&Arc<dyn SideService>> =
            self.side.iter().filter(|s| Some(s.model_id()) == named).collect();
        order.extend(self.side.iter().filter(|s| Some(s.model_id()) != named));
        // OpenAI: `stream_format` "audio" (raw audio as it is produced) or "sse"
        // (speech.audio.delta events); `stream: true` is accepted for "audio".
        let streamed = request["stream"].as_bool() == Some(true)
            || matches!(request["stream_format"].as_str(), Some("audio" | "sse"));
        if streamed {
            for s in &order {
                if let Some(r) = s.speech_stream(&request) {
                    return match r {
                        Ok(st) => stream_body(w, st),
                        Err(e) => respond_json(w, e.status, &e.body()),
                    };
                }
            }
        }
        for s in order {
            if let Some(r) = s.speech(&request) {
                return match r {
                    Ok((audio, content_type)) => respond(w, 200, content_type, &audio),
                    Err(e) => respond_json(w, e.status, &e.body()),
                };
            }
        }
        respond_json(
            w,
            404,
            &json!({"error": {"message": "no speech synthesis model is served here", "type": "invalid_request_error", "code": "model_not_found"}}),
        )
    }

    fn route(&self, w: &mut TcpStream, req: &Request) -> std::io::Result<()> {
        if req.method == "POST" && req.path == "/v1/chat/completions" {
            if let Some((side, request)) = self.side_request(&req.body) {
                return match side.chat(&request) {
                    Ok(v) => respond_json(w, 200, &v),
                    Err(e) => respond_json(w, e.status, &e.body()),
                };
            }
        }
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") => match self.lost() {
                // `sam3_point`: depth-measure-service's flag, read by its clients.
                None if self.engine.segmenter().is_some() => {
                    respond_json(w, 200, &json!({"status": "ok", "ok": true, "sam3_point": true}))
                }
                None => respond_json(w, 200, &json!({"status": "ok"})),
                Some(reason) => {
                    respond_json(w, 503, &json!({"status": "device_lost", "reason": reason}))
                }
            },
            ("GET", "/version") => respond_json(w, 200, &build_info::json()),
            ("GET", "/changes") => respond(
                w,
                200,
                "text/markdown; charset=utf-8",
                build_info::CHANGES.as_bytes(),
            ),
            ("GET", "/v1/models") => {
                let mut data = vec![json!({"id": self.cfg.model_id, "object": "model", "created": self.started, "owned_by": "velox-inferer"})];
                if let Some(m) = self.engine.multimodal().filter(|m| m.id != self.cfg.model_id) {
                    data.push(json!({"id": m.id, "object": "model", "created": self.started, "owned_by": "velox-inferer"}));
                }
                if let Some(id) = self.engine.embedder() {
                    data.push(json!({"id": id, "object": "model", "created": self.started, "owned_by": "velox-inferer"}));
                }
                for s in &self.side {
                    data.push(json!({"id": s.model_id(), "object": "model", "created": self.started, "owned_by": "velox-inferer"}));
                }
                respond_json(w, 200, &json!({"object": "list", "data": data}))
            }
            ("GET", "/v1/models/status") => respond_json(w, 200, &self.models_status()),
            ("GET", "/metrics") => respond(
                w,
                200,
                "text/plain; version=0.0.4",
                self.metrics().as_bytes(),
            ),
            ("POST", "/v1/chat/completions") => {
                let r = self.chat(w, &req.body);
                // The response is complete: let the client go before the engine's idle work.
                let _ = w.flush();
                let _ = w.shutdown(std::net::Shutdown::Write);
                self.engine.idle();
                r
            }
            ("POST", "/v1/embeddings") if self.embeds() => self.embeddings(w, &req.body),
            ("POST", "/segment_measure") if self.engine.segmenter().is_some() => {
                self.segment(w, &req.body)
            }
            ("POST", "/v1/image-match") if self.engine.matcher().is_some() => {
                let t = Instant::now();
                self.requests.fetch_add(1, Ordering::Relaxed);
                match self.image_match(&req.body) {
                    Ok(v) => respond_json(w, 200, &v),
                    Err(e) => {
                        self.count_error(&e, t);
                        respond_json(w, e.status, &e.body())
                    }
                }
            }
            ("POST", "/v1/systemone") if self.engine.scores() => {
                let r = self.systemone(w, &req.content_type, &req.body);
                let _ = w.flush();
                let _ = w.shutdown(std::net::Shutdown::Write);
                self.engine.idle();
                r
            }
            ("POST", "/v1/audio/speech") => self.speech(w, &req.body),
            ("POST", "/ocr/recognize/json") => match self.side.iter().find_map(|s| s.ocr(&req.body)) {
                Some((status, body)) => respond_json(w, status, &body),
                None => respond_json(w, 404, &json!({"detail": "no OCR model is served here"})),
            },
            ("POST", path @ ("/ocr/recognize" | "/ocr/recognize/upload")) => {
                let single = path.ends_with("/upload");
                match self.side.iter().find_map(|s| s.ocr_form(&req.content_type, &req.body, single)) {
                    Some((status, body)) => respond_json(w, status, &body),
                    None => respond_json(w, 404, &json!({"detail": "no OCR model is served here"})),
                }
            }
            ("POST", "/v1/slots/reserve") => self.slot_reserve(w, &req.body),
            ("POST", "/v1/slots/release") => self.slot_release(w, &req.body),
            ("GET", "/v1/slots") => match self.engine.slot_status() {
                Some(st) => respond_json(
                    w,
                    200,
                    &json!({
                        "lanes": st.lanes,
                        "max_holds": st.max_holds,
                        "holds": st.holds.iter().map(|h| json!({
                            "token": h.token,
                            "lane": h.lane,
                            "expires_at_ms": h.expires_at_ms,
                            "busy": h.busy,
                        })).collect::<Vec<_>>(),
                    }),
                ),
                None => respond_json(
                    w,
                    501,
                    &slot_error("slots_unsupported", "this engine has no reserved slots"),
                ),
            },
            (_, "/v1/slots" | "/v1/slots/reserve" | "/v1/slots/release") => respond_json(
                w,
                405,
                &slot_error("method_not_allowed", "method not allowed"),
            ),
            (_, "/health" | "/version" | "/changes" | "/v1/models" | "/v1/models/status" | "/metrics" | "/v1/chat/completions") => {
                respond_json(w, 405, &ApiError::invalid("method not allowed").body())
            }
            (_, "/v1/systemone") if self.engine.scores() => {
                respond_json(w, 405, &json!({"error": "method not allowed"}))
            }
            (_, "/v1/image-match") if self.engine.matcher().is_some() => {
                respond_json(w, 405, &ApiError::invalid("method not allowed").body())
            }
            (_, "/v1/embeddings") if self.embeds() => {
                respond_json(w, 405, &ApiError::invalid("method not allowed").body())
            }
            _ => respond_json(
                w,
                404,
                &json!({"error": {"message": format!("no route {}", req.path), "type": "invalid_request_error", "code": "not_found"}}),
            ),
        }
    }

    fn can_embed_text(&self) -> bool {
        self.engine.embedder().is_some() || self.engine.multimodal().is_some()
    }

    /// Unit embeddings of `texts` (each with the retrieval task, for queries) for System One's
    /// text prefilters, with each text's token count and whether it was cut: the text embedding
    /// model when loaded, else the multimodal one.
    #[allow(clippy::type_complexity)]
    fn embed_retrieval(&self, texts: &[(Option<String>, String)]) -> Result<EmbedOutcome, ApiError> {
        if self.engine.embedder().is_some() {
            let full: Vec<String> = texts
                .iter()
                .map(|(task, t)| match task {
                    Some(task) => format!("Instruct: {task}\nQuery:{t}"),
                    None => t.clone(),
                })
                .collect();
            let inputs: Vec<EmbedInput<'_>> = full.iter().map(|t| EmbedInput::Text(t)).collect();
            return self.engine.embed(&inputs, systemone::RANK_PREFILTER_TOKENS, true);
        }
        let cap = self.engine.multimodal().map_or(MIN_IMAGE_TOKENS, |m| m.max_image_tokens);
        let mut groups: std::collections::BTreeMap<&str, Vec<usize>> = Default::default();
        for (i, (task, _)) in texts.iter().enumerate() {
            groups.entry(task.as_deref().unwrap_or("")).or_default().push(i);
        }
        let mut out = EmbedOutcome {
            embeddings: vec![Vec::new(); texts.len()],
            tokens: vec![0; texts.len()],
            truncated: vec![false; texts.len()],
            tokenize_ms: 0.0,
            model_ms: 0.0,
        };
        for (task, at) in groups {
            let inputs: Vec<MultimodalInput<'_>> = at.iter().map(|&i| MultimodalInput::Text(&texts[i].1)).collect();
            let e = self.engine.embed_multimodal(&inputs, task, cap, true)?;
            if e.embeddings.len() != at.len() || e.tokens.len() != at.len() || e.truncated.len() != at.len() {
                return Err(ApiError::internal("prefilter: embeddings do not match the request"));
            }
            for (k, v) in e.embeddings.into_iter().enumerate() {
                out.embeddings[at[k]] = v;
                out.tokens[at[k]] = e.tokens[k];
                out.truncated[at[k]] = e.truncated[k];
            }
            out.tokenize_ms += e.tokenize_ms;
            out.model_ms += e.model_ms;
        }
        Ok(out)
    }

    /// A question asking for `"judge": "rerank"` that no loaded reranker (nor the image route)
    /// serves goes to the chat model, and its answer says `"judge": "chat"`; with
    /// `VELOX_RERANK_FALLBACK=error` it is a 400 instead. Returns the questions rerouted.
    fn reroute_judges(&self, req: &mut systemone::Request) -> Result<std::collections::BTreeSet<String>, ApiError> {
        let mut rerouted = std::collections::BTreeSet::new();
        for i in 0..req.questions.len() {
            let q = &req.questions[i];
            let served = q.judge != Some(systemone::Judge::Reranker)
                || self.wemm_judges(q)
                || self.reranks(q)
                || self.clip_routes(q)
                || (self.engine.text_reranker().is_some() && (self.text_routes(q) || q.text_scorable()));
            if served {
                continue;
            }
            if std::env::var("VELOX_RERANK_FALLBACK").is_ok_and(|v| v == "error") {
                return Err(ApiError::invalid(format!(
                    "questions.{}: judge \"rerank\" needs a reranker that this server has not loaded",
                    q.name
                )));
            }
            rerouted.insert(q.name.clone());
            req.questions[i].judge = Some(systemone::Judge::Chat);
        }
        Ok(rerouted)
    }

    /// Whether `/v1/embeddings` is served: for text, images, or both.
    fn embeds(&self) -> bool {
        self.engine.embedder().is_some() || self.engine.multimodal().is_some()
    }

    /// `GET /v1/models/status`: every loaded model, where its weights are and when they moved.
    fn models_status(&self) -> Value {
        let load = self.engine.load().unwrap_or_default();
        let mut v = residency::json();
        v["chat_model"] = json!(self.cfg.model_id);
        v["lanes"] = json!({
            "total": self.cfg.max_concurrency.max(1),
            "busy": load.lanes_busy,
            "queued": load.queue_depth + self.lanes.waiting.load(Ordering::Relaxed),
        });
        v["device_memory"] = self
            .engine
            .device_memory()
            .map_or(Value::Null, |(used, total)| json!({"used_bytes": used, "total_bytes": total}));
        v["unload_after_s"] = json!(self.engine.side_idle().map(|d| d.as_secs()));
        v
    }

    fn metrics(&self) -> String {
        let labels: Vec<String> = std::iter::once(("model".to_string(), self.cfg.model_id.clone()))
            .chain(std::iter::once((
                "architecture".to_string(),
                self.engine.architecture().to_string(),
            )))
            .chain(self.cfg.info.iter().cloned())
            .map(|(k, v)| format!("{k}=\"{}\"", v.replace('\\', "\\\\").replace('"', "\\\"")))
            .collect();
        let mut out = format!(
            "# HELP velox_max_concurrency Concurrent generation lanes fixed at startup\n\
             # TYPE velox_max_concurrency gauge\n\
             velox_max_concurrency {}\n\
             # TYPE velox_requests_total counter\n\
             velox_requests_total {}\n\
             # TYPE velox_request_errors_total counter\n\
             velox_request_errors_total {}\n\
             # HELP velox_requests_cancelled_total Chat requests stopped because the client disconnected\n\
             # TYPE velox_requests_cancelled_total counter\n\
             velox_requests_cancelled_total {}\n\
             # HELP velox_prompt_tokens_total Prompt tokens of completed generations\n\
             # TYPE velox_prompt_tokens_total counter\n\
             velox_prompt_tokens_total {}\n\
             # HELP velox_prompt_tokens_cached_total Prompt tokens served from the prefix cache\n\
             # TYPE velox_prompt_tokens_cached_total counter\n\
             velox_prompt_tokens_cached_total {}\n\
             # TYPE velox_info gauge\n\
             velox_info{{{}}} 1\n",
            self.cfg.max_concurrency.max(1),
            self.requests.load(Ordering::Relaxed),
            self.errors.load(Ordering::Relaxed),
            self.cancelled.load(Ordering::Relaxed),
            self.prompt_tokens.load(Ordering::Relaxed),
            self.cached_tokens.load(Ordering::Relaxed),
            labels.join(",")
        );
        out.push_str(&build_info::metric());
        let l = self.latency.lock().unwrap();
        l.ttft.render(
            &mut out,
            "velox_time_to_first_token_seconds",
            "Request receipt through the first sampled token, including preparation and queueing",
        );
        l.queue.render(
            &mut out,
            "velox_request_queue_seconds",
            "Wait for a lane and for the engine to admit the request",
        );
        l.duration.render(
            &mut out,
            "velox_request_duration_seconds",
            "Request receipt through generation settlement, including client cancellation",
        );
        drop(l);
        {
            use std::fmt::Write as _;
            let load = self.engine.load().unwrap_or_default();
            let mut gauge = |name: &str, help: &str, v: u64| {
                let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} gauge\n{name} {v}");
            };
            gauge(
                "velox_slot_holds",
                "Lanes held by slot reservations",
                load.slot_holds,
            );
            gauge(
                "velox_queue_depth",
                "Requests waiting for a lane (for a server permit or engine admission)",
                load.queue_depth + self.lanes.waiting.load(Ordering::Relaxed),
            );
            gauge(
                "velox_lanes_busy",
                "Lanes running a request",
                load.lanes_busy,
            );
        }
        self.engine.gauges(&mut out);
        out
    }

    /// `POST /v1/slots/reserve`. Blocks this connection's thread until the hold is granted, times
    /// out (504) or is refused (409). A client that disconnects meanwhile is not noticed: the hold
    /// is still taken and lapses at its expiry, or on release.
    fn slot_reserve(&self, w: &mut TcpStream, body: &[u8]) -> std::io::Result<()> {
        let bad =
            |w: &mut TcpStream, m: &str| respond_json(w, 400, &slot_error("invalid_request", m));
        let req: Value = match serde_json::from_slice(body) {
            Ok(v @ Value::Object(_)) => v,
            _ => return bad(w, "body must be a JSON object"),
        };
        let token = match req.get("token") {
            None | Some(Value::Null) => new_slot_token(),
            Some(Value::String(t)) if valid_slot_token(t) => t.clone(),
            Some(_) => return bad(w, "token must be 1-128 characters of [A-Za-z0-9_.:-]"),
        };
        // No duration: the hold lasts while the token is used (see SLOT_IDLE_S). A
        // `duration_s` from older clients is ignored.
        let wait = match req.get("wait_timeout_s") {
            None | Some(Value::Null) => SLOT_DEFAULT_WAIT_S,
            Some(v) => match v.as_f64() {
                Some(t) if (0.0..=SLOT_MAX_WAIT_S).contains(&t) => t,
                _ => return bad(w, "wait_timeout_s must be a number from 0 to 120"),
            },
        };
        let r = self.engine.slot_reserve(
            &token,
            Duration::from_secs_f64(SLOT_IDLE_S),
            Duration::from_secs_f64(wait),
        );
        match r {
            Ok(g) => respond_json(
                w,
                200,
                &json!({
                    "token": g.token,
                    "lane": g.lane,
                    "expires_at_ms": g.expires_at_ms,
                    "idle_timeout_s": g.idle_timeout_s,
                    "renewed": g.renewed,
                    "waited_ms": g.waited_ms,
                }),
            ),
            Err(e) => slot_failure(w, e),
        }
    }

    /// `POST /v1/slots/release`.
    fn slot_release(&self, w: &mut TcpStream, body: &[u8]) -> std::io::Result<()> {
        let token = serde_json::from_slice::<Value>(body)
            .ok()
            .and_then(|v| v.get("token").and_then(Value::as_str).map(str::to_owned));
        let Some(token) = token.filter(|t| valid_slot_token(t)) else {
            return respond_json(
                w,
                400,
                &slot_error(
                    "invalid_request",
                    "token must be 1-128 characters of [A-Za-z0-9_.:-]",
                ),
            );
        };
        match self.engine.slot_release(&token) {
            Ok(true) => respond_json(w, 200, &json!({"released": true})),
            Ok(false) => respond_json(
                w,
                404,
                &slot_error(
                    "unknown_token",
                    "the token holds no slot (unknown or expired)",
                ),
            ),
            Err(e) => slot_failure(w, e),
        }
    }

    /// A permit of the lane semaphore, unless the request carries a token holding a slot: then
    /// none (the engine admits it to its held lane ahead of everyone). A token whose hold lapsed
    /// while idle reserves again here, without waiting: granted at once (a free lane), the
    /// request runs on it; otherwise (every reservable lane held, or the lane still busy) it
    /// runs as a normal request and the next one tries again. A hold that lapses in between
    /// leaves the request to the engine's queue without a permit, which is harmless (the engine
    /// queues what its lanes cannot take).
    fn lane_permit(&self, slot_token: Option<&str>) -> Option<LaneGuard<'_>> {
        match slot_token {
            Some(t) if self.engine.slot_active(t) => None,
            Some(t) if valid_slot_token(t) && self.reacquire(t) => None,
            _ => Some(self.lanes.acquire()),
        }
    }

    /// Reserves `token` again after its hold lapsed (see [`Self::lane_permit`]).
    fn reacquire(&self, token: &str) -> bool {
        match self.engine.slot_reserve(
            token,
            Duration::from_secs_f64(SLOT_IDLE_S),
            Duration::ZERO,
        ) {
            Ok(g) => {
                eprintln!("[slots] {token} reserved again on its request (lane {})", g.lane);
                true
            }
            Err(SlotError::Unsupported) => false,
            Err(e) => {
                eprintln!("[slots] {token} could not be reserved again: {e:?}; runs as a normal request");
                false
            }
        }
    }

    fn validate(&self, body: &[u8]) -> Result<Value, ApiError> {
        let req: Value = serde_json::from_slice(body)
            .map_err(|e| ApiError::invalid(format!("body is not JSON: {e}")))?;
        if !req
            .get("messages")
            .is_some_and(|m| m.as_array().is_some_and(|a| !a.is_empty()))
        {
            return Err(ApiError::invalid("messages must be a non-empty array"));
        }
        if let Some(model) = req.get("model").and_then(Value::as_str) {
            if model != self.cfg.model_id {
                return Err(ApiError {
                    status: 404,
                    kind: "invalid_request_error",
                    code: "model_not_found",
                    message: format!("model '{model}' is not served here"),
                });
            }
        }
        Ok(req)
    }

    /// Counts a rejected or failed generation and logs it: the reply goes only to the client.
    /// Messages carry counts and limits, never prompt text.
    fn count_error(&self, e: &ApiError, t_req: Instant) {
        self.errors.fetch_add(1, Ordering::Relaxed);
        eprintln!(
            "[error] {} {} after {:.1} ms: {}",
            e.status,
            e.code,
            t_req.elapsed().as_secs_f64() * 1e3,
            e.message
        );
    }

    /// `POST /v1/systemone`: the questions are scored one after another on one lane, as
    /// independent engine requests (a shared state and system prompt hit the prefix cache after
    /// the first). Any failure fails the request; errors are `{"error": "<message>"}` as the spec
    /// has them.
    fn systemone(&self, w: &mut TcpStream, content_type: &str, body: &[u8]) -> std::io::Result<()> {
        let t_req = Instant::now();
        self.requests.fetch_add(1, Ordering::Relaxed);
        let fail = |w: &mut TcpStream, e: ApiError| {
            self.count_error(&e, t_req);
            respond_json(w, e.status, &json!({"error": e.message}))
        };
        // multipart/form-data: the JSON body as the `request` part and the images as binary
        // `image` parts (in order), so they travel without base64's third more bytes.
        let (raw, attachments) = match systemone::multipart_boundary(content_type) {
            Some(boundary) => match systemone::from_multipart(body, &boundary) {
                Ok(v) => v,
                Err(e) => return fail(w, e),
            },
            None => match serde_json::from_slice::<Value>(body) {
                Ok(v) => (v, Vec::new()),
                Err(e) => return fail(w, ApiError::invalid(format!("body is not JSON: {e}"))),
            },
        };
        match self.systemone_value(&raw, t_req, &attachments) {
            Ok(body) => respond_json(w, 200, &body),
            Err(e) => fail(w, e),
        }
    }

    /// A System One request (`raw`, as `/v1/systemone` takes it, images as base64) answered: the
    /// response body. Counts the request's tokens and latency (not the request itself or its
    /// errors; the caller does).
    fn systemone_value(
        &self,
        raw: &Value,
        t_req: Instant,
        attachments: &[&[u8]],
    ) -> Result<Value, ApiError> {
        let mut req = systemone::parse(raw)?;
        let slot_token = raw.get("slot_token").and_then(Value::as_str);
        let model = req.model.clone().unwrap_or_else(|| self.cfg.model_id.clone());
        if model != self.cfg.model_id {
            return Err(ApiError {
                status: 404,
                kind: "invalid_request_error",
                code: "model_not_found",
                message: format!("model '{model}' not found"),
            });
        }
        // Prefilter before taking a lane: it runs on the image-text model, not on a lane.
        let n_images = req.images.len();
        // Stage 0: what each description of a reranker-judged (or FG-CLIP routed) each_image
        // question asks for; then the prompt limit, which depends on it.
        let rerouted = self.reroute_judges(&mut req)?;
        let text_stage0 = self.start_text_stage0(&req);
        let understood = self.understand(&mut req, slot_token)?;
        self.check_each_image(&req, &understood)?;
        let inverted: std::collections::HashSet<String> = understood
            .iter()
            .filter(|(_, (_, inverted, _))| *inverted)
            .map(|(n, _)| n.clone())
            .collect();
        let prefilter_ignored = self.auto_prefilter(&mut req, &understood);
        self.check_rank_sizes(&req)?;
        let mut pre = self.prefilter(&mut req, attachments, &inverted)?;
        let rank_pre = self.rank_prefilter(&mut req)?;
        let prefilter_ms = t_req.elapsed().as_secs_f64() * 1e3;
        let mut answers = Map::new();
        // each_image answers by image index: a prefilter leaves gaps (filled in below).
        for (name, p) in &pre {
            answers.insert(name.clone(), json!({"type": p.kind.name(), "each_image": true, "images": vec![Value::Null; n_images]}));
        }
        // Text score questions: the request-level prefilter's cut, then the text reranker's.
        let score_pre = self.score_prefilter(&mut req, &mut answers)?;
        // Questions WeMM judges, answered without a lane.
        let wemm_tokens = self.wemm_judge(&mut req, attachments, &mut answers, &pre, n_images)?;
        let (ts_tokens, ts_positions) = self.text_score(&mut req, &mut answers)?;
        let mut layers = 0usize;
        let (mut input, mut cached, mut output, mut queue_ms) = (0u64, 0u64, 0u64, 0.0);
        input += ts_tokens + wemm_tokens.0;
        output += ts_positions + wemm_tokens.1;
        // Text-route rank questions: the text reranker over the candidates they kept; those the
        // chat model grades come back restricted to its candidates.
        let (tr_tokens, tr_positions, text_plans) = self.text_route(&mut req, &mut answers, text_stage0, &prefilter_ignored)?;
        input += tr_tokens;
        output += tr_positions;
        // FG-CLIP routed questions (no reranker): retrieve answers from FG-CLIP's order, the
        // others keep their top prompts for the chat model.
        let clip_plans = self.clip_route(&mut req, &understood, &pre, n_images);
        // The reranker's questions, scored before (and without) a lane; those it hands on to
        // verification come back into `req` restricted to the items the chat model checks.
        let (rr_tokens, rr_positions, plans) =
            self.rerank_questions(&mut req, attachments, &mut answers, n_images, &understood, &mut pre)?;
        input += rr_tokens;
        output += rr_positions;
        let t_lane = Instant::now();
        let _lane = (!req.questions.is_empty()).then(|| self.lane_permit(slot_token));
        let t0 = Instant::now();
        let queries: Vec<ScoreQuery<'_>> = req
            .questions
            .iter()
            .map(|q| ScoreQuery {
                request: &q.request,
                candidates: &q.candidates,
                branches: &q.branches,
                slot_token,
                layers: req.layers,
                attachments,
            })
            .collect();
        let outcomes = if queries.is_empty() { Vec::new() } else { self.engine.score(&queries)? };
        for (q, o) in req.questions.iter().zip(&outcomes) {
            match systemone::answer(q, &o.logprobs) {
                // `each_image`: one answer per image, at the image's index.
                Ok(a) if q.image.is_some() => {
                    let entry = answers.entry(q.name.clone()).or_insert_with(|| {
                        json!({"type": q.kind.name(), "each_image": true, "images": vec![Value::Null; n_images]})
                    });
                    if let Some(slot) = entry["images"].get_mut(q.image.unwrap_or(0)) {
                        *slot = a;
                    }
                }
                Ok(a) => {
                    answers.insert(q.name.clone(), a);
                }
                Err(e) => return Err(e),
            };
            input += o.prompt_tokens;
            cached += o.cached_tokens.min(o.prompt_tokens);
            output += systemone::output_tokens(q);
            queue_ms += o.queue_ms;
            layers = layers.max(o.layers);
        }
        // Verified questions: the top K from the chat model's verdicts (before the prefilter's
        // skipped items are added below).
        for (name, plan) in &plans {
            if plan.kind == systemone::Kind::Rank {
                if let Some(a) = answers.get_mut(name) {
                    *a = pipeline::finish_rank(plan, a);
                }
            } else if let Some(entry) = answers.get_mut(name) {
                pipeline::finish_images(plan, entry);
            }
        }
        for (name, plan) in &clip_plans {
            let entry = answers.entry(name.clone()).or_insert_with(|| {
                json!({"type": "noul", "each_image": true, "images": vec![Value::Null; n_images]})
            });
            pipeline::finish_clip(plan, entry);
        }
        for (name, plan) in &text_plans {
            // The each form: the judged candidates' P(true) become the similarities.
            if plan.each {
                let mut sims = Map::new();
                for (k, &j) in plan.judged.iter().enumerate() {
                    if let Some(a) = answers.remove(&pipeline::each_name(name, k)) {
                        sims.insert(plan.keys[j].clone(), a["noul"].clone());
                    }
                }
                if let Some(a) = answers.get_mut(name) {
                    a["similarities"] = sims.into();
                }
            }
            if let Some(a) = answers.get_mut(name) {
                *a = pipeline::finish_text(plan, a);
            }
        }
        // Prefiltered rank questions: skipped candidates and every candidate's coarse score.
        for (name, p) in &rank_pre {
            match &p.coarse {
                None => {
                    if let Some(a) = answers.get_mut(name) {
                        a["prefilter"] = "unavailable".into();
                    }
                }
                Some(c) => {
                    let src = &c.question.rank.as_ref().expect("a rank question").candidates;
                    let info = json!({"judged": c.judged, "candidates": src.len(),
                                      "query_tokens": c.query_tokens, "query_truncated": c.query_truncated});
                    match answers.get_mut(name) {
                        Some(a) => {
                            let graded = a.take();
                            *a = systemone::rank_with_skipped(Some(graded), &c.question, src, &c.cosines, &c.order, info);
                        }
                        // It kept no candidate, so it was not scored.
                        None => {
                            let a = systemone::rank_with_skipped(None, &c.question, src, &c.cosines, &c.order, info);
                            answers.insert(name.clone(), a);
                        }
                    }
                }
            }
        }
        // The request-level prefilter: every ranked score question's coarse score and rank.
        let mut request_prefilter = Value::Null;
        if let Some(sp) = &score_pre {
            match &sp.coarse {
                None => request_prefilter = "unavailable".into(),
                Some(c) => {
                    for (name, cosine, rank) in &c.ranked {
                        if let Some(a) = answers.get_mut(name) {
                            a["coarse"] = json!({"score": (f64::from(*cosine) * 1e4).round() / 1e4, "rank": rank});
                        }
                    }
                    request_prefilter = c.info.clone();
                    request_prefilter["judged"] = c.judged.into();
                    request_prefilter["candidates"] = c.ranked.len().into();
                }
            }
        }
        // Prefiltered questions: the skipped images, and every image's coarse score and rank.
        for (name, p) in &pre {
            let entry = &mut answers[name];
            match &p.ranked {
                None => entry["prefilter"] = "unavailable".into(),
                Some(r) => {
                    entry["prefilter"] = json!({"judged": r.judged, "query_tokens": r.query_tokens,
                                                "query_truncated": r.query_truncated});
                    if self.engine.coarse_is_multimodal() {
                        // `coarse.score` is this model's cosine, not FG-CLIP's probability.
                        entry["prefilter"]["model"] = self.engine.multimodal().map_or("", |m| m.id).into();
                        entry["prefilter"]["score"] = "cosine".into();
                    }
                    if let Some(info) = &p.probe_info {
                        entry["prefilter"]["probe"] = info.clone();
                    }
                    if let Some(list) = entry["images"].as_array_mut() {
                        for (i, a) in list.iter_mut().enumerate() {
                            if a.is_null() {
                                *a = json!({"skipped": "prefilter"});
                            }
                            let round4 = |x: f32| (f64::from(x) * 1e4).round() / 1e4;
                            a["coarse"] = json!({"score": round4(r.score[i]), "rank": r.rank[i]});
                        }
                    }
                }
            }
        }
        for name in &rerouted {
            if let Some(a) = answers.get_mut(name) {
                a["judge"] = "chat".into();
            }
        }
        self.prompt_tokens.fetch_add(input, Ordering::Relaxed);
        self.cached_tokens.fetch_add(cached, Ordering::Relaxed);
        {
            let mut l = self.latency.lock().unwrap();
            l.queue
                .observe((t0 - t_lane).as_secs_f64() + queue_ms / 1e3);
            l.duration.observe(t_req.elapsed().as_secs_f64());
        }
        let mut body = json!({
            "model": model,
            "answers": answers,
            // cached_input_tokens is the part of input_tokens served from the prefix cache.
            "usage": {
                "input_tokens": input,
                "cached_input_tokens": cached,
                "output_tokens": output,
            },
        });
        // Decoder layers the answers were read after, when the engine reports them (early exit).
        if layers > 0 {
            body["usage"]["layers"] = layers.into();
        }
        if !request_prefilter.is_null() {
            body["prefilter"] = request_prefilter;
        }
        if !pre.is_empty() || !rank_pre.is_empty() || !text_plans.is_empty() || score_pre.is_some() {
            let r1 = |x: f64| (x * 10.0).round() / 10.0;
            body["timings_ms"] = json!({"prefilter": r1(prefilter_ms), "total": r1(t_req.elapsed().as_secs_f64() * 1e3)});
            if let Some((_, p)) = text_plans.first() {
                body["timings_ms"]["text_rerank"] = r1(p.rerank_ms).into();
            }
        }
        Ok(body)
    }

    /// Runs the request's `prefilter`s (see [`systemone::Prefilter`]): one coarse ranking of the
    /// images for every prefiltered question (encoded once), then drops the prompts of the images
    /// each question does not keep. Without an image-text model every image stays (answers say
    /// so), as long as that fits the each_image limit.
    /// `inverted`: questions stage 0 turned into their positive form (an exclusion); they keep
    /// the images least like it (rank 0 = the least like it).
    fn prefilter(
        &self,
        req: &mut systemone::Request,
        attachments: &[&[u8]],
        inverted: &std::collections::HashSet<String>,
    ) -> Result<std::collections::BTreeMap<String, PrefilterRun>, ApiError> {
        let mut asks: Vec<(String, systemone::Kind, systemone::Prefilter)> = Vec::new();
        // each_image questions (one per image); rank prefilters are `rank_prefilter`'s.
        for q in req.questions.iter().filter(|q| q.image.is_some()) {
            if let Some(p) = &q.prefilter {
                if !asks.iter().any(|(n, ..)| n == &q.name) {
                    asks.push((q.name.clone(), q.kind, p.clone()));
                }
            }
        }
        let mut out = std::collections::BTreeMap::new();
        if asks.is_empty() {
            return Ok(out);
        }
        if !self.engine.relevance() {
            // The chat model's prompts; the reranker scores its questions' images in passes.
            let prompts = req.questions.iter().filter(|q| q.image.is_some() && !self.reranks(q)).count();
            if prompts > systemone::MAX_EACH_IMAGE_PROMPTS {
                return Err(ApiError::invalid(format!(
                    "prefilter is unavailable on this server (no image-text model), and judging every image takes {prompts} \
                     each_image prompts (at most {})",
                    systemone::MAX_EACH_IMAGE_PROMPTS
                )));
            }
            for (name, kind, _) in asks {
                out.insert(name, PrefilterRun { kind, ranked: None, probe: None, probe_info: None });
            }
            return Ok(out);
        }
        let refs: Vec<String> = attachments.iter().map(|a| systemone::attachment_ref(a)).collect();
        let bytes = req
            .images
            .iter()
            .enumerate()
            .map(|(i, p)| {
                systemone::image_bytes(p, attachments, &refs)
                    .ok_or_else(|| ApiError::invalid(format!("images[{i}]: not readable as image data")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let refs: Vec<&[u8]> = bytes.iter().map(|b| b.as_ref()).collect();
        let queries: Vec<&str> = asks.iter().map(|(_, _, p)| p.query.as_str()).collect();
        let max_patches = asks.iter().map(|(_, _, p)| p.max_patches).max().unwrap_or(256);
        let coarse = self.engine.relevance_coarse(&queries, &refs, max_patches)?;
        if coarse.logits.len() != asks.len() || coarse.logits.iter().any(|l| l.len() != refs.len()) {
            return Err(ApiError::internal("prefilter: coarse scores do not match the request"));
        }
        let mut keep = std::collections::HashMap::new();
        for (k, (name, kind, p)) in asks.into_iter().enumerate() {
            let logits = &coarse.logits[k];
            let negated: Vec<f32>;
            let by = if inverted.contains(&name) {
                negated = logits.iter().map(|x| -x).collect();
                &negated
            } else {
                logits
            };
            // An inverted question's floor would read the wrong way round: none; nor does it
            // probe (the reranker's heads would score what it excludes): it keeps the
            // automatic number.
            let inv = inverted.contains(&name);
            let floor = if inv { None } else { p.min_score };
            let top_k = if inv && p.probe.is_some() { auto_images_keep().min(p.top_k) } else { p.top_k };
            let multimodal = self.engine.coarse_is_multimodal();
            // FG-CLIP's floor is on the sigmoid of its logit; the multimodal model's on the cosine.
            let (order, mut picked) = if multimodal {
                systemone::top_k_above(by, top_k, |x| floor.is_none_or(|m| x >= m))
            } else {
                systemone::candidates(by, top_k, floor)
            };
            // The sampled cutoff: the first `max_keep` images and every segment's head go on;
            // the reranker decides the cut (`rerank_questions`).
            let probe = p.probe.filter(|_| !inv).map(|pr| {
                let n = order.len();
                let seg_len = n.div_ceil(pr.segments).max(1);
                picked = order.iter().copied().take(pr.max_keep).collect();
                for s in 0..pr.segments {
                    if let Some(&h) = order.get(s * seg_len) {
                        if !picked.contains(&h) {
                            picked.push(h);
                        }
                    }
                }
                ProbeRun { order: order.clone(), seg_len, probe: pr }
            });
            let mut rank = vec![0usize; logits.len()];
            for (r, &i) in order.iter().enumerate() {
                rank[i] = r;
            }
            let mut kept = vec![false; logits.len()];
            for &i in &picked {
                kept[i] = true;
            }
            out.insert(name.clone(), PrefilterRun {
                kind,
                ranked: Some(Ranked {
                    score: logits.iter().map(|&l| if multimodal { l } else { systemone::sigmoid(l) }).collect(),
                    logits: logits.clone(),
                    rank,
                    judged: picked.len(),
                    query_tokens: coarse.query_tokens[k],
                    query_truncated: coarse.query_truncated[k],
                    patches: max_patches,
                }),
                probe,
                probe_info: None,
            });
            keep.insert(name, kept);
        }
        req.questions.retain(|q| match (q.image, keep.get(&q.name)) {
            (Some(i), Some(kept)) => kept[i],
            _ => true,
        });
        Ok(out)
    }

    /// Classifies `key` (an image description, or a [`pipeline::text_cache_key`]) on a worker
    /// thread that fills the stage 0 cache; the receiver gets the class.
    fn stage0_worker(&self, key: String) -> std::sync::mpsc::Receiver<pipeline::Class> {
        let (tx, rx) = std::sync::mpsc::channel();
        let (engine, cache) = (self.engine.clone(), self.stage0.clone());
        std::thread::spawn(move || {
            let class = match key.strip_prefix(pipeline::TEXT_KEY) {
                Some(t) => pipeline::classify_text(engine.as_ref(), t),
                None => pipeline::classify(engine.as_ref(), &key),
            };
            if let Ok(mut m) = cache.lock() {
                m.insert(key, class.clone());
            }
            let _ = tx.send(class);
        });
        rx
    }

    /// Text stage 0 for the text-route questions that understand, started before anything else
    /// and read after the text reranker ([`TextStage0::resolve`]): it runs beside the reranker
    /// and the other stages instead of before them.
    fn start_text_stage0(&self, req: &systemone::Request) -> TextStage0 {
        let mut s = TextStage0 { t0: Instant::now(), asks: Vec::new(), found: Default::default(), pending: Default::default() };
        for q in req.questions.iter().filter(|q| self.text_routes(q) && pipeline::text_understands(q)) {
            if s.asks.iter().any(|(n, _)| *n == q.name) {
                continue;
            }
            let key = pipeline::text_cache_key(&pipeline::text_description(q));
            if !s.found.contains_key(&key) && !s.pending.contains_key(&key) {
                match self.stage0.lock().ok().and_then(|mut m| m.get(&key)) {
                    Some(c) => {
                        s.found.insert(key.clone(), (c, "cache"));
                    }
                    None => {
                        s.pending.insert(key.clone(), self.stage0_worker(key.clone()));
                    }
                }
            }
            s.asks.push((q.name.clone(), key));
        }
        s
    }

    /// Stage 0 (see [`pipeline`]) for the reranker-judged each_image questions that understand:
    /// each distinct description (the explicit `prefilter.query`, else the instructions) is
    /// classified once, from the cache when it holds it, else on a worker thread the request waits
    /// for at most [`pipeline::understand_timeout`] (a late result still fills the cache; the
    /// question then counts as `reason`). An exclusion is retrieved by its base, or without one by
    /// what it excludes, read inverted: the description is replaced in the question's retrieval
    /// fields (instructions that were the description itself become "Does the image show
    /// {text}?"); the chat model's prompt keeps the original. Returns per question name: the
    /// class, whether retrieval is inverted, and the answer's `stage0`.
    fn understand(
        &self,
        req: &mut systemone::Request,
        _slot_token: Option<&str>,
    ) -> Result<std::collections::HashMap<String, (pipeline::Class, bool, Value)>, ApiError> {
        let mut out = std::collections::HashMap::new();
        // (question, description, text route): a text question's description is its cache key
        // ([`pipeline::text_cache_key`]).
        let mut asks: Vec<(String, String, bool)> = Vec::new();
        for q in &req.questions {
            if asks.iter().any(|(n, ..)| *n == q.name) {
                continue;
            }
            if q.image.is_some() && pipeline::Settings::of(q).understand && (self.reranks(q) || self.clip_routes(q)) {
                asks.push((q.name.clone(), q.description.clone().unwrap_or_else(|| q.instructions.clone()), false));
            }
        }
        if asks.is_empty() {
            return Ok(out);
        }
        let t0 = Instant::now();
        // Each distinct description: from the cache, or a worker classifying it.
        let mut pending: std::collections::HashMap<String, std::sync::mpsc::Receiver<pipeline::Class>> =
            std::collections::HashMap::new();
        let mut found: std::collections::HashMap<String, (pipeline::Class, &'static str)> =
            std::collections::HashMap::new();
        for (_, desc, _) in &asks {
            if found.contains_key(desc) || pending.contains_key(desc) {
                continue;
            }
            if let Some(c) = self.stage0.lock().ok().and_then(|mut m| m.get(desc)) {
                found.insert(desc.clone(), (c, "cache"));
                continue;
            }
            pending.insert(desc.clone(), self.stage0_worker(desc.clone()));
        }
        let deadline = t0 + pipeline::understand_timeout();
        for (desc, rx) in pending {
            let wait = deadline.saturating_duration_since(Instant::now());
            let got = match rx.recv_timeout(wait) {
                Ok(c) => (c, "model"),
                Err(_) => {
                    eprintln!("[systemone] stage 0 timed out for a description; verifying with the chat model");
                    (pipeline::Class::Reason, "timeout")
                }
            };
            found.insert(desc, got);
        }
        let ms = (t0.elapsed().as_secs_f64() * 1e4).round() / 10.0;
        for (name, desc, text) in asks {
            let (class, source) = found[&desc].clone();
            let mut inverted = false;
            let mut info = json!({"class": class.name(), "source": source, "ms": ms});
            if text {
                // The text route retrieves by the original question whatever the class.
                out.insert(name, (class, false, info));
                continue;
            }
            if let pipeline::Class::Exclude { base, excluded } = &class {
                info["base"] = base.clone().into();
                info["excluded"] = excluded.clone().into();
                let (text, by_excluded) = if base.is_empty() { (excluded, true) } else { (base, false) };
                let mut applied = false;
                for q in req.questions.iter_mut().filter(|q| q.name == name) {
                    let to = if q.description.is_some() { text.clone() } else { pipeline::retrieval_question(text) };
                    applied |= systemone::replace_description(q, &desc, &to);
                }
                inverted = applied && by_excluded;
                info["retrieval"] = if !applied {
                    "description".into()
                } else if by_excluded {
                    "least like excluded".into()
                } else {
                    "base".into()
                };
            }
            out.insert(name, (class, inverted, info));
        }
        Ok(out)
    }

    /// The each_image prompts the chat model can be asked, at most
    /// [`systemone::MAX_EACH_IMAGE_PROMPTS`]: a question the chat model judges, one per image its
    /// prefilter keeps (every image without one); a reranker-judged question at most its
    /// `reasoning_top_k` (its verification pass). The reranker's own pass needs no cap: it runs in
    /// passes of `VELOX_RERANK_ROWS` rows.
    fn check_each_image(
        &self,
        req: &systemone::Request,
        understood: &std::collections::HashMap<String, (pipeline::Class, bool, Value)>,
    ) -> Result<(), ApiError> {
        let n = req.images.len();
        let mut seen = std::collections::HashSet::new();
        let mut prompts = 0usize;
        for q in req.questions.iter().filter(|q| q.image.is_some()) {
            if !seen.insert(q.name.as_str()) {
                continue;
            }
            prompts += if self.wemm_judges(q) {
                0
            } else if self.clip_routes(q) {
                // The chat model judges reason_top images unless stage 0 says retrieve.
                if pipeline::Settings::of(q).k == 0 {
                    0
                } else {
                    let retrieve = understood.get(&q.name).is_some_and(|(c, _, _)| *c == pipeline::Class::Retrieve);
                    clip_top(q, retrieve).min(n)
                }
            } else if self.reranks(q) {
                pipeline::Settings::of(q).k.min(n)
            } else {
                q.prefilter.as_ref().map_or(n, |p| p.top_k.min(n))
            };
        }
        if prompts > systemone::MAX_EACH_IMAGE_PROMPTS {
            return Err(ApiError::invalid(format!(
                "each_image questions times images must be at most {} ({prompts}: the chat model's prompts, \
                 reranker-judged questions counted by their reasoning_top_k)",
                systemone::MAX_EACH_IMAGE_PROMPTS
            )));
        }
        Ok(())
    }

    /// Whether the reranker judges `q`: one is loaded, the reranker can judge it
    /// ([`systemone::Question::rerankable`]), and the question asks for it, or leaves the judge to
    /// the server's default ([`default_judge`]) and that is the reranker.
    fn reranks(&self, q: &systemone::Question) -> bool {
        self.engine.reranker().is_some()
            && q.rerankable()
            && wants_rerank(q)
            && !(q.image.is_some() && pipeline::force_clip27())
            && !self.anchored(q)
    }

    /// Whether `q` asks for the coarse model + chat model route itself (`"pipeline": {"anchor":
    /// true}` on an each_image noul question) and the server has a model to order the images.
    fn anchored(&self, q: &systemone::Question) -> bool {
        q.pipeline.anchor == Some(true) && q.kind == systemone::Kind::Noul && q.image.is_some() && self.engine.relevance()
    }

    /// Whether `q` takes the FG-CLIP + chat model route (see [`pipeline::ClipPlan`]): an
    /// each_image noul question that asks for the reranker (or leaves it to a `rerank` default)
    /// on a server without one (or with `VELOX_PIPELINE_IMAGES=clip27`), with the image-text
    /// model loaded to order the images.
    fn clip_routes(&self, q: &systemone::Question) -> bool {
        self.anchored(q) || q.kind == systemone::Kind::Noul
            && q.image.is_some()
            && wants_rerank(q)
            && !self.wemm_judges(q)
            && self.engine.relevance()
            && (self.engine.reranker().is_none() || pipeline::force_clip27())
    }

    /// Whether `q` takes the text route (see [`pipeline::TextPlan`]): a rank question without
    /// images that asks for the reranker (or, with `VELOX_TEXT_JUDGE=rerank`, leaves the judge
    /// unsaid) on a server with the text reranker and without the VL reranker. Without `"judge"`
    /// and without the opt-in it stays on the chat model, whatever `VELOX_SYSTEMONE_JUDGE` says.
    fn text_routes(&self, q: &systemone::Question) -> bool {
        q.kind == systemone::Kind::Rank
            && q.rerankable()
            && self.engine.text_reranker().is_some()
            && self.engine.reranker().is_none()
            && match q.judge {
                Some(j) => j == systemone::Judge::Reranker,
                None => pipeline::text_judge_default(),
            }
    }

    /// A rank question over more than [`systemone::MAX_RANK_CANDIDATES`] candidates needs a
    /// prefilter unless the text reranker scores them all (a question asking for the reranker may
    /// list up to [`systemone::MAX_PREFILTER_CANDIDATES`]).
    fn check_rank_sizes(&self, req: &systemone::Request) -> Result<(), ApiError> {
        for q in req.questions.iter().filter(|q| q.kind == systemone::Kind::Rank) {
            let n = q.rank.as_ref().map_or(0, |r| r.candidates.len());
            if self.text_routes(q) && n > pipeline::text_max_candidates() {
                return Err(ApiError {
                    code: "too_many_candidates",
                    ..ApiError::invalid(format!(
                        "questions.{}: {n} candidates; the text reranker judges at most {} per question",
                        q.name,
                        pipeline::text_max_candidates()
                    ))
                });
            }
            if n > systemone::MAX_RANK_CANDIDATES && q.prefilter.is_none() && !self.text_routes(q) {
                return Err(ApiError {
                    code: "too_many_candidates",
                    ..ApiError::invalid(format!(
                        "questions.{}: {n} candidates need a prefilter on this server (the chat model grades at most {})",
                        q.name,
                        systemone::MAX_RANK_CANDIDATES
                    ))
                });
            }
        }
        Ok(())
    }

    /// The text route's reranker pass (see [`pipeline::TextPlan`]): every text-route question's
    /// candidates (those it kept) scored by the text reranker in one call, with the original
    /// question (instructions and state). A question the chat model grades is restricted to the
    /// candidates it judges; the others leave `req` with their empty answer in `answers`. Returns
    /// the reranker's prompt tokens, its scored positions and the plans.
    #[allow(clippy::type_complexity)]
    fn text_route(
        &self,
        req: &mut systemone::Request,
        answers: &mut Map<String, Value>,
        stage0: TextStage0,
        prefilter_ignored: &std::collections::HashSet<String>,
    ) -> Result<(u64, u64, Vec<(String, pipeline::TextPlan)>), ApiError> {
        let idx: Vec<usize> = (0..req.questions.len()).filter(|&i| self.text_routes(&req.questions[i])).collect();
        if idx.is_empty() {
            return Ok((0, 0, Vec::new()));
        }
        let t = Instant::now();
        let instruction = pipeline::text_rerank_instruction();
        let groups: Vec<RerankGroup<'_>> = idx
            .iter()
            .map(|&i| {
                let q = &req.questions[i];
                // Every candidate of the question's source (its prompt lists at most 512).
                let src = &q.rank.as_ref().expect("a rank question").candidates;
                RerankGroup {
                    instruction: instruction.unwrap_or(q.instructions.as_str()),
                    query: q.state.as_str(),
                    docs: src.iter().map(|(_, t)| RerankInput::Text(t.as_str())).collect(),
                }
            })
            .collect();
        let o = self.engine.text_rerank(&groups)?;
        if o.scores.len() != groups.len() || o.scores.iter().zip(&groups).any(|(s, g)| s.len() != g.docs.len()) {
            return Err(ApiError::internal("text reranker: scores do not match the request"));
        }
        let positions: u64 = groups.iter().map(|g| g.docs.len() as u64).sum();
        drop(groups);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        // Stage 0 ran beside the reranker: whatever is left of its timeout.
        let understood = stage0.resolve();
        let mut plans = Vec::with_capacity(idx.len());
        let mut done = Vec::new();
        let mut extra = Vec::new();
        for (scores, &i) in o.scores.into_iter().zip(&idx) {
            let q = &req.questions[i];
            // Without stage 0 (or past its timeout) the chat model grades the reranker's top.
            let (class, info) = understood.get(&q.name).cloned().unwrap_or((pipeline::Class::Reason, Value::Null));
            let src = &q.rank.as_ref().expect("a rank question").candidates;
            let keys: Vec<String> = src.iter().map(|(k, _)| k.clone()).collect();
            let retrieve_top = q.pipeline.retrieve_top.unwrap_or_else(pipeline::text_retrieve_top);
            let mut plan = pipeline::TextPlan::new(keys, scores, &class, pipeline::text_verifies(q), retrieve_top);
            plan.threshold = if q.threshold_given { q.threshold } else { pipeline::text_threshold() };
            plan.limit = q.limit;
            plan.candidates = src.len();
            plan.stage0 = (!info.is_null()).then_some(info);
            plan.rerank_ms = ms;
            plan.prefilter_ignored = prefilter_ignored.contains(&q.name);
            if plan.verifying && pipeline::text_judge_each() {
                // One yes / no question per judged candidate; the rank question leaves `req`
                // and its empty answer collects their P(true) (see `systemone_value`).
                let texts: Vec<&str> = plan.judged.iter().map(|&j| src[j].1.as_str()).collect();
                let src_q = q.rank.as_ref().expect("a rank question");
                extra.extend(pipeline::each_questions(&q.name, src_q, &texts, &class)?);
                plan.reason_wording = pipeline::text_reason_wording() && matches!(class, pipeline::Class::Reason);
                answers.insert(q.name.clone(), systemone::rank_answer(q, &vec![0.0; q.keys.len()]));
                plan.each = true;
                done.push(i);
            } else if plan.verifying {
                // The plan's keys are the source's, in its order.
                let keep = plan.judged.clone();
                systemone::restrict_rank(&mut req.questions[i], &keep);
            } else {
                answers.insert(q.name.clone(), systemone::rank_answer(q, &vec![0.0; q.keys.len()]));
                done.push(i);
            }
            plans.push((req.questions[i].name.clone(), plan));
        }
        for i in done.into_iter().rev() {
            req.questions.remove(i);
        }
        req.questions.extend(extra);
        if std::env::var_os("VELOX_DEBUG_PREFIX").is_some() {
            eprintln!("[systemone] text reranker: {} questions, {positions} pairs, {} tokens in {ms:.1} ms", plans.len(), o.tokens);
        }
        Ok((o.tokens, positions, plans))
    }

    /// The automatic prefilter of reranker-judged questions without one of their own: a rank
    /// question with more than [`auto_text`] candidates keeps the [`auto_text`] best by the
    /// embedding model, an each_image question over more than [`auto_images`] images the
    /// [`auto_images`] best by the image-text model (against the question's instructions and the
    /// state). The coarse
    /// stages then run as for an explicit `prefilter` (and say `"unavailable"` without their
    /// model).
    fn auto_prefilter(
        &self,
        req: &mut systemone::Request,
        understood: &std::collections::HashMap<String, (pipeline::Class, bool, Value)>,
    ) -> std::collections::HashSet<String> {
        let mut ignored = std::collections::HashSet::new();
        let n_images = req.images.len();
        for i in 0..req.questions.len() {
            let q = &req.questions[i];
            if self.clip_routes(q) {
                // FG-CLIP orders every image; the chat model may judge exactly reason_top of
                // them, whatever the request's own top_k, floor or probe say (its query and
                // patch budget stay).
                let mut p = q.prefilter.clone().unwrap_or_else(|| systemone::Prefilter {
                    query: format!("{}\n{}", q.instructions, q.state).chars().take(2000).collect(),
                    top_k: 0,
                    min_score: None,
                    max_patches: 256,
                    instruction: systemone::DEFAULT_RANK_INSTRUCTION.to_string(),
                    probe: None,
                });
                // retrieve: FG-CLIP's top anchor_top() for the chat model to anchor on.
                let retrieve = understood.get(&q.name).is_some_and(|(c, _, _)| *c == pipeline::Class::Retrieve);
                // 0 (FG-CLIP alone): its top K still answer, unverified.
                p.top_k = match clip_top(q, retrieve) {
                    0 => pipeline::default_k(),
                    n => n,
                };
                p.min_score = None;
                p.probe = None;
                req.questions[i].prefilter = Some(p);
                continue;
            }
            if self.text_routes(q) {
                // The text route never uses the embedding model: the text reranker scores every
                // candidate, and a request's own prefilter is dropped (the answer says so).
                if q.prefilter.is_some() {
                    ignored.insert(q.name.clone());
                    req.questions[i].prefilter = None;
                }
                continue;
            }
            if q.prefilter.is_some() || !self.reranks(q) {
                continue;
            }
            let p = match q.kind {
                systemone::Kind::Rank => {
                    let n = q.rank.as_ref().map_or(0, |r| r.candidates.len());
                    (n > auto_text()).then(|| systemone::Prefilter {
                        query: q.state.clone(),
                        top_k: auto_text(),
                        min_score: None,
                        max_patches: 256,
                        instruction: systemone::DEFAULT_RANK_INSTRUCTION.to_string(),
                        probe: None,
                    })
                }
                _ => (n_images > auto_images()).then(|| systemone::Prefilter {
                    // The description may be in either (the image-text model cuts it to its
                    // text length): the question first, then the state.
                    query: format!("{}\n{}", q.instructions, q.state).chars().take(2000).collect(),
                    top_k: systemone::default_probe().max_keep,
                    min_score: None,
                    max_patches: 256,
                    instruction: systemone::DEFAULT_RANK_INSTRUCTION.to_string(),
                    probe: Some(systemone::default_probe()),
                }),
            };
            req.questions[i].prefilter = p;
        }
        ignored
    }

    /// The FG-CLIP + chat model route (see [`pipeline::ClipPlan`]): per FG-CLIP routed question,
    /// its plan; a `retrieve` question's prompts leave `req` (no chat model), the others keep the
    /// prefilter's top prompts for it.
    fn clip_route(
        &self,
        req: &mut systemone::Request,
        understood: &std::collections::HashMap<String, (pipeline::Class, bool, Value)>,
        pre: &std::collections::BTreeMap<String, PrefilterRun>,
        n_images: usize,
    ) -> Vec<(String, pipeline::ClipPlan)> {
        let mut plans: Vec<(String, pipeline::ClipPlan)> = Vec::new();
        for q in req.questions.iter().filter(|q| self.clip_routes(q)) {
            if plans.iter().any(|(n, _)| *n == q.name) {
                continue;
            }
            let Some(ranked) = pre.get(&q.name).and_then(|p| p.ranked.as_ref()) else { continue };
            let s = pipeline::Settings::of(q);
            let (class, _, info) = understood.get(&q.name).cloned().unwrap_or((
                if s.k == 0 { pipeline::Class::Retrieve } else { pipeline::Class::Reason },
                false,
                Value::Null,
            ));
            let mut order: Vec<usize> = (0..ranked.rank.len()).collect();
            order.sort_by_key(|&i| ranked.rank[i]);
            // retrieve: the chat model judges FG-CLIP's top anchor_top() and the rest is calibrated
            // from the anchor; exclude / reason: it judges the top reason_top().
            let retrieve = class == pipeline::Class::Retrieve;
            // A question's retrieve_top / reason_top of 0: FG-CLIP alone (no chat model).
            let verifying = s.k > 0 && clip_top(q, retrieve) > 0;
            let anchor_slope = if self.engine.coarse_is_multimodal() {
                pipeline::multimodal_anchor_slope()
            } else {
                pipeline::anchor_slope()
            };
            plans.push((q.name.clone(), pipeline::ClipPlan {
                list: if s.k > 0 { s.k } else { pipeline::default_k() },
                verifying,
                kept: Vec::new(),
                order,
                candidates: n_images,
                stage0: (!info.is_null()).then_some(info),
                anchor_slope: (verifying && retrieve).then_some(anchor_slope),
                z: ranked.logits.clone(),
                retrieve_top: clip_top(q, true),
                reason_top: clip_top(q, false),
            }));
        }
        for (name, plan) in plans.iter_mut() {
            plan.kept = req.questions.iter().filter(|q| q.name == *name).filter_map(|q| q.image).collect();
            if !plan.verifying {
                req.questions.retain(|q| q.name != *name);
            }
        }
        plans
    }

    /// Judges the request's questions the reranker takes (see [`systemone::Judge`]): each
    /// `rank` question's candidates against its instructions and state, each `each_image` `noul`
    /// question's images (those its prefilter kept) against [`image_query`]. Their answers go to
    /// `answers` in the chat model's format and the questions leave `req`. Returns the prompt
    /// tokens and the scored positions (candidates, images) for `usage`.
    fn rerank_questions(
        &self,
        req: &mut systemone::Request,
        attachments: &[&[u8]],
        answers: &mut Map<String, Value>,
        n_images: usize,
        understood: &std::collections::HashMap<String, (pipeline::Class, bool, Value)>,
        pre: &mut std::collections::BTreeMap<String, PrefilterRun>,
    ) -> Result<(u64, u64, Vec<(String, pipeline::Plan)>), ApiError> {
        // Without a reranker, "rerank" questions take the FG-CLIP route (each_image) or the chat
        // model (rank); see `clip_routes`.
        let take = |q: &systemone::Question| self.reranks(q);
        if !req.questions.iter().any(take) {
            return Ok((0, 0, Vec::new()));
        }
        let (mine, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut req.questions).into_iter().partition(take);
        req.questions = rest;
        let refs: Vec<String> = attachments.iter().map(|a| systemone::attachment_ref(a)).collect();
        let bytes = req
            .images
            .iter()
            .enumerate()
            .map(|(i, p)| {
                systemone::image_bytes(p, attachments, &refs)
                    .ok_or_else(|| ApiError::invalid(format!("images[{i}]: not readable as image data")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        // One group per rank question; one per each_image question (its kept images).
        let mut groups: Vec<RerankGroup<'_>> = Vec::new();
        let mut owners: Vec<Vec<usize>> = Vec::new();
        let mut names: Vec<String> = Vec::new();
        let mut by_name: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        for (qi, q) in mine.iter().enumerate() {
            if q.kind == systemone::Kind::Rank {
                let docs = systemone::rank_texts(q).into_iter().map(RerankInput::Text).collect();
                groups.push(RerankGroup { instruction: &q.instructions, query: &q.state, docs });
                owners.push(vec![qi]);
                names.push(q.name.clone());
                continue;
            }
            let g = *by_name.entry(q.name.as_str()).or_insert_with(|| {
                let (instruction, query) = image_query(q);
                groups.push(RerankGroup { instruction, query, docs: Vec::new() });
                owners.push(Vec::new());
                names.push(q.name.clone());
                groups.len() - 1
            });
            let i = q.image.unwrap_or(0);
            groups[g].docs.push(RerankInput::Image(bytes[i].as_ref()));
            owners[g].push(qi);
        }
        let t = Instant::now();
        // The reranker over a selection of each group's documents (indexes into its `docs`).
        let run = |sel: &[Vec<usize>]| -> Result<RerankOutcome, ApiError> {
            let sub: Vec<RerankGroup<'_>> = groups
                .iter()
                .zip(sel)
                .map(|(g, idx)| RerankGroup {
                    instruction: g.instruction,
                    query: g.query,
                    docs: idx.iter().map(|&i| g.docs[i]).collect(),
                })
                .collect();
            let o = self.engine.rerank(&sub)?;
            if o.scores.len() != sub.len() || o.scores.iter().zip(&sub).any(|(s, g)| s.len() != g.docs.len()) {
                return Err(ApiError::internal("reranker: scores do not match the request"));
            }
            Ok(o)
        };
        let image_of = |g: usize, i: usize| mine[owners[g][i]].image.unwrap_or(0);
        let probes: Vec<Option<ProbeRun>> = names
            .iter()
            .zip(&groups)
            .map(|(n, g)| {
                let image = !g.docs.is_empty() && matches!(g.docs[0], RerankInput::Image(_));
                pre.get(n).and_then(|p| p.probe.clone()).filter(|_| image)
            })
            .collect();
        // Phase 1: everything, except that a probed question sends its first segment and every
        // segment's head (the probes cost no pass of their own).
        let mut sel: Vec<Vec<usize>> = Vec::with_capacity(groups.len());
        for (g, grp) in groups.iter().enumerate() {
            let all: Vec<usize> = (0..grp.docs.len()).collect();
            sel.push(match &probes[g] {
                None => all,
                Some(pr) => {
                    let first: std::collections::HashSet<usize> = pr.order.iter().copied().take(pr.seg_len).collect();
                    let heads: std::collections::HashSet<usize> =
                        (0..pr.probe.segments).filter_map(|s| pr.order.get(s * pr.seg_len).copied()).collect();
                    all.into_iter().filter(|&i| first.contains(&image_of(g, i)) || heads.contains(&image_of(g, i))).collect()
                }
            });
        }
        let first_out = run(&sel)?;
        let mut got: Vec<Vec<Option<f32>>> = groups.iter().map(|g| vec![None; g.docs.len()]).collect();
        for (g, (idx, sc)) in sel.iter().zip(&first_out.scores).enumerate() {
            for (&i, &x) in idx.iter().zip(sc) {
                got[g][i] = Some(x);
            }
        }
        let (mut tokens, mut prepare_ms, mut model_ms) = (first_out.tokens, first_out.prepare_ms, first_out.model_ms);
        // The cut, then phase 2: the kept images not scored yet.
        let mut keep: Vec<Vec<usize>> = groups.iter().map(|g| (0..g.docs.len()).collect()).collect();
        let mut second: Vec<Vec<usize>> = vec![Vec::new(); groups.len()];
        for g in 0..groups.len() {
            let Some(pr) = &probes[g] else { continue };
            let at: std::collections::HashMap<usize, usize> = (0..groups[g].docs.len()).map(|i| (image_of(g, i), i)).collect();
            let heads: Vec<f32> = (0..pr.probe.segments)
                .filter_map(|s| pr.order.get(s * pr.seg_len))
                .map(|img| at.get(img).and_then(|&i| got[g][i]).unwrap_or(0.0))
                .collect();
            let segs = pipeline::probe_cut(&heads, pr.probe.min);
            let n = (segs * pr.seg_len).min(pr.order.len()).min(pr.probe.max_keep);
            let kept: std::collections::HashSet<usize> = pr.order.iter().copied().take(n).collect();
            keep[g] = (0..groups[g].docs.len()).filter(|&i| kept.contains(&image_of(g, i))).collect();
            second[g] = keep[g].iter().copied().filter(|&i| got[g][i].is_none()).collect();
            if let Some(run) = pre.get_mut(&names[g]) {
                if let Some(r) = run.ranked.as_mut() {
                    r.judged = keep[g].len();
                }
                let round4 = |x: f32| (f64::from(x) * 1e4).round() / 1e4;
                run.probe_info = Some(json!({"segments": heads.len(), "segment_len": pr.seg_len,
                    "heads": heads.iter().map(|&h| round4(h)).collect::<Vec<_>>(),
                    "kept_segments": segs, "min": pr.probe.min, "max_keep": pr.probe.max_keep}));
            }
        }
        if second.iter().any(|v| !v.is_empty()) {
            let o = run(&second)?;
            for (g, (idx, sc)) in second.iter().zip(&o.scores).enumerate() {
                for (&i, &x) in idx.iter().zip(sc) {
                    got[g][i] = Some(x);
                }
            }
            tokens += o.tokens;
            prepare_ms += o.prepare_ms;
            model_ms += o.model_ms;
        }
        let out = RerankOutcome { scores: Vec::new(), tokens, prepare_ms, model_ms };
        let finals: Vec<(Vec<f32>, Vec<usize>)> = (0..groups.len())
            .map(|g| {
                let scores = keep[g].iter().map(|&i| got[g][i].unwrap_or(0.0)).collect();
                let owned = if probes[g].is_some() { keep[g].iter().map(|&i| owners[g][i]).collect() } else { owners[g].clone() };
                (scores, owned)
            })
            .collect();
        let mut positions = 0u64;
        let mut plans = Vec::new();
        for (gi, name) in names.iter().enumerate() {
            let (g, owned) = (&finals[gi].0, &finals[gi].1);
            if owned.is_empty() {
                continue;
            }
            let first = &mine[owned[0]];
            positions += g.len() as u64;
            let settings = pipeline::Settings::of(first);
            // The route (see `pipeline`): rank verifies when it asks (K > 0); each_image by its
            // stage 0 class (without stage 0, K > 0 verifies).
            let (class, inverted, info) = understood.get(name).cloned().unwrap_or((
                pipeline::Class::Reason,
                false,
                Value::Null,
            ));
            let verifying = settings.k > 0 && (first.kind == systemone::Kind::Rank || class.verifies());
            let scores: Vec<f32> = g.iter().map(|&x| if inverted { 1.0 - x } else { x }).collect();
            let mut plan = pipeline::Plan::new(first.kind, &settings, verifying, scores);
            plan.stage0 = (!info.is_null()).then_some(info);
            if first.kind == systemone::Kind::Rank {
                let src = &first.rank.as_ref().expect("a rank question").candidates;
                plan.keys = first.keys.clone();
                plan.threshold = first.threshold;
                plan.candidates = src.len();
                if plan.verifying {
                    // Stage 3: the chat model over the reranker's top only.
                    let keep: Vec<usize> = plan
                        .verified
                        .iter()
                        .filter_map(|&i| src.binary_search_by(|(k, _)| k.as_str().cmp(plan.keys[i].as_str())).ok())
                        .collect();
                    let mut q = first.clone();
                    systemone::restrict_rank(&mut q, &keep);
                    req.questions.push(q);
                } else {
                    // The answer's legend and threshold, without similarities.
                    answers.insert(name.clone(), systemone::rank_answer(first, &vec![0.0; first.keys.len()]));
                }
            } else {
                plan.images = owned.iter().map(|&qi| mine[qi].image.unwrap_or(0)).collect();
                plan.candidates = n_images;
                answers.entry(name.clone()).or_insert_with(|| {
                    json!({"type": first.kind.name(), "each_image": true, "images": vec![Value::Null; n_images]})
                });
                for &j in &plan.verified {
                    req.questions.push(mine[owned[j]].clone());
                }
            }
            plans.push((name.clone(), plan));
        }
        if std::env::var_os("VELOX_DEBUG_PREFIX").is_some() {
            eprintln!(
                "[systemone] reranker: {} questions, {positions} pairs, {} tokens: prepare {:.1} ms, model {:.1} ms, total {:.1} ms",
                groups.len(),
                out.tokens,
                out.prepare_ms,
                out.model_ms,
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok((out.tokens, positions, plans))
    }

    /// Runs the request's rank `prefilter`s (see [`systemone::Prefilter`]): every query and
    /// candidate text embedded in one call (each distinct text once), the candidates ranked by
    /// cosine, and each question's prompt rebuilt over the ones it keeps. A question that keeps
    /// none is not scored (its answer lists every candidate as skipped). Without an embedding
    /// model every candidate stays (answers say so).
    fn rank_prefilter(
        &self,
        req: &mut systemone::Request,
    ) -> Result<std::collections::BTreeMap<String, RankPrefilterRun>, ApiError> {
        let mut out = std::collections::BTreeMap::new();
        let asks: Vec<usize> = (0..req.questions.len())
            .filter(|&i| {
                let q = &req.questions[i];
                q.kind == systemone::Kind::Rank && q.prefilter.is_some() && q.rank.is_some()
            })
            .collect();
        if asks.is_empty() {
            return Ok(out);
        }
        if !self.can_embed_text() {
            for &i in &asks {
                let q = &req.questions[i];
                let n = q.rank.as_ref().map_or(0, |r| r.candidates.len());
                if n > systemone::MAX_RANK_CANDIDATES {
                    return Err(ApiError::invalid(format!(
                        "questions.{}: prefilter is unavailable on this server (no text embedding model), \
                         and grading every candidate allows at most {} ({n} given)",
                        q.name,
                        systemone::MAX_RANK_CANDIDATES
                    )));
                }
            }
            for &i in &asks {
                out.insert(req.questions[i].name.clone(), RankPrefilterRun { coarse: None });
            }
            return Ok(out);
        }
        // Distinct texts: each question's query, then its candidates.
        let mut texts: Vec<(Option<String>, String)> = Vec::new();
        let mut index: std::collections::HashMap<(Option<String>, String), usize> = std::collections::HashMap::new();
        let mut slot = |t: (Option<String>, String), texts: &mut Vec<(Option<String>, String)>| -> usize {
            *index.entry(t.clone()).or_insert_with(|| {
                texts.push(t);
                texts.len() - 1
            })
        };
        let mut plan: Vec<(usize, usize, Vec<usize>)> = Vec::new();
        for &i in &asks {
            let q = &req.questions[i];
            let p = q.prefilter.as_ref().expect("filtered above");
            let query = slot((Some(p.instruction.clone()), p.query.clone()), &mut texts);
            let cands = q.rank.as_ref().expect("filtered above").candidates.iter();
            let cands = cands.map(|(_, t)| slot((None, t.clone()), &mut texts)).collect();
            plan.push((i, query, cands));
        }
        let e = self.embed_retrieval(&texts)?;
        if e.embeddings.len() != texts.len() {
            return Err(ApiError::internal("prefilter: embeddings do not match the request"));
        }
        let mut drop = Vec::new();
        for (i, query, cands) in plan {
            let q = &mut req.questions[i];
            let p = q.prefilter.clone().expect("filtered above");
            let qv = &e.embeddings[query];
            let cosines: Vec<f32> = cands
                .iter()
                .map(|&c| e.embeddings[c].iter().zip(qv).map(|(a, b)| a * b).sum())
                .collect();
            let (order, picked) = systemone::top_k_above(&cosines, p.top_k, |x| p.min_score.is_none_or(|m| x >= m));
            let question = q.clone();
            if picked.is_empty() {
                drop.push(i);
            } else if picked.len() < cosines.len() {
                systemone::restrict_rank(q, &picked);
            }
            out.insert(q.name.clone(), RankPrefilterRun {
                coarse: Some(RankCoarse {
                    question,
                    cosines,
                    order,
                    judged: picked.len(),
                    query_tokens: e.tokens[query],
                    query_truncated: e.truncated[query],
                }),
            });
        }
        for i in drop.into_iter().rev() {
            req.questions.remove(i);
        }
        Ok(out)
    }

    /// The request-level `prefilter` (see [`systemone::Request::prefilter`]): the text reranker,
    /// else the embedding model, ranks the request's text score questions (their instructions)
    /// against the query, in one call; the `top_k` best (P(yes), or cosine, at least `min_score`)
    /// stay, the others answer `{"type": "score", "skipped": "prefilter"}` and leave `req`. Without
    /// either model every question stays (the response says so).
    fn score_prefilter(
        &self,
        req: &mut systemone::Request,
        answers: &mut Map<String, Value>,
    ) -> Result<Option<ScorePrefilterRun>, ApiError> {
        let Some(p) = req.prefilter.clone() else { return Ok(None) };
        let asks: Vec<usize> = (0..req.questions.len()).filter(|&i| req.questions[i].text_scorable()).collect();
        if asks.is_empty() {
            return Err(ApiError::invalid("prefilter: the request has no score questions to rank"));
        }
        let (scores, info): (Vec<f32>, Value) = if let Some(model) = self.engine.text_reranker() {
            let group = RerankGroup {
                instruction: &p.instruction,
                query: &p.query,
                docs: asks.iter().map(|&i| RerankInput::Text(req.questions[i].instructions.as_str())).collect(),
            };
            let mut o = self.engine.text_rerank(std::slice::from_ref(&group))?;
            if o.scores.len() != 1 || o.scores[0].len() != asks.len() {
                return Err(ApiError::internal("prefilter: reranker scores do not match the request"));
            }
            (o.scores.remove(0), json!({"model": model, "score": "probability", "tokens": o.tokens}))
        } else if self.can_embed_text() {
            let mut texts = vec![(Some(p.instruction.clone()), p.query.clone())];
            texts.extend(asks.iter().map(|&i| (None, req.questions[i].instructions.clone())));
            let e = self.embed_retrieval(&texts)?;
            if e.embeddings.len() != texts.len() {
                return Err(ApiError::internal("prefilter: embeddings do not match the request"));
            }
            let qv = &e.embeddings[0];
            let cosines = (1..texts.len())
                .map(|k| e.embeddings[k].iter().zip(qv).map(|(a, b)| a * b).sum())
                .collect();
            let info = json!({"score": "cosine", "query_tokens": e.tokens[0], "query_truncated": e.truncated[0]});
            (cosines, info)
        } else {
            return Ok(Some(ScorePrefilterRun { coarse: None }));
        };
        let (order, picked) = systemone::top_k_above(&scores, p.top_k, |x| p.min_score.is_none_or(|m| x >= m));
        let ranked: Vec<(String, f32, usize)> =
            order.iter().enumerate().map(|(r, &k)| (req.questions[asks[k]].name.clone(), scores[k], r)).collect();
        let mut drop = Vec::new();
        for (k, &i) in asks.iter().enumerate() {
            if !picked.contains(&k) {
                answers.insert(req.questions[i].name.clone(), json!({"type": "score", "skipped": "prefilter"}));
                drop.push(i);
            }
        }
        for i in drop.into_iter().rev() {
            req.questions.remove(i);
        }
        Ok(Some(ScorePrefilterRun {
            coarse: Some(ScoreCoarse {
                ranked,
                judged: picked.len(),
                info,
            }),
        }))
    }

    /// Whether the text reranker judges `q`: a text score question ([`systemone::Question::
    /// text_scorable`]) that asks for `"judge": "rerank"`, or leaves the judge unsaid with
    /// `VELOX_TEXT_JUDGE=rerank`.
    fn text_scores(&self, q: &systemone::Question) -> bool {
        q.text_scorable()
            && match q.judge {
                Some(j) => j == systemone::Judge::Reranker,
                None => pipeline::text_judge_default() && self.engine.text_reranker().is_some(),
            }
    }

    /// Whether the multimodal embedding model judges `q`: it asks for the reranker (itself or
    /// by the server's default), no reranker is loaded, and it is a text `score` question or an
    /// `each_image` `noul` one. Such a question never goes to the chat model.
    fn wemm_judges(&self, q: &systemone::Question) -> bool {
        if self.engine.multimodal().is_none() || self.engine.reranker().is_some() || !wants_rerank(q) || self.anchored(q) {
            return false;
        }
        if q.text_scorable() {
            return self.engine.text_reranker().is_none();
        }
        q.kind == systemone::Kind::Noul && q.image.is_some() && self.engine.coarse_is_multimodal() && !pipeline::force_clip27()
    }

    /// Answers the questions the embedding model judges (see [`Self::wemm_judges`]) with its
    /// calibrated cosine (see [`judge`]) and removes them from `req`. Returns the tokens embedded
    /// and the pairs judged.
    fn wemm_judge(
        &self,
        req: &mut systemone::Request,
        attachments: &[&[u8]],
        answers: &mut Map<String, Value>,
        pre: &std::collections::BTreeMap<String, PrefilterRun>,
        n_images: usize,
    ) -> Result<(u64, u64), ApiError> {
        let (mine, rest): (Vec<_>, Vec<_>) =
            std::mem::take(&mut req.questions).into_iter().partition(|q| self.wemm_judges(q));
        req.questions = rest;
        if mine.is_empty() {
            return Ok((0, 0));
        }
        let cosine = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| f64::from(x * y)).sum::<f64>();
        let mut tokens = 0u64;
        let pairs = mine.len() as u64;
        let (images, texts): (Vec<_>, Vec<_>) = mine.into_iter().partition(|q| q.image.is_some());
        if !texts.is_empty() {
            // Query the state, document each question's instructions.
            let mut states: Vec<&str> = texts.iter().map(|q| q.state.as_str()).collect();
            states.sort_unstable();
            states.dedup();
            let queries: Vec<MultimodalInput<'_>> = states.iter().map(|s| MultimodalInput::Text(s)).collect();
            let docs: Vec<MultimodalInput<'_>> =
                texts.iter().map(|q| MultimodalInput::Text(q.instructions.as_str())).collect();
            // Texts only: the image budget does not apply.
            let asked = self.engine.embed_multimodal(&queries, judge::text_instruction(), DEFAULT_IMAGE_TOKENS, true)?;
            let seen = self.engine.embed_multimodal(&docs, "", DEFAULT_IMAGE_TOKENS, true)?;
            if asked.embeddings.len() != states.len() || seen.embeddings.len() != texts.len() {
                return Err(ApiError::internal("embedding judge: embeddings do not match the request"));
            }
            tokens += asked.tokens.iter().chain(&seen.tokens).map(|&n| n as u64).sum::<u64>();
            let calibration = judge::text_calibration();
            for (q, doc) in texts.iter().zip(&seen.embeddings) {
                let at = states.binary_search(&q.state.as_str()).unwrap_or(0);
                let p = calibration.probability(cosine(doc, &asked.embeddings[at]));
                answers.insert(q.name.clone(), systemone::score_from_p(q, p));
            }
        }
        if !images.is_empty() {
            let refs: Vec<String> = attachments.iter().map(|a| systemone::attachment_ref(a)).collect();
            let describe = |q: &systemone::Question| q.description.clone().unwrap_or_else(|| q.instructions.clone());
            let budget = |q: &systemone::Question| q.prefilter.as_ref().map_or(judge::IMAGE_PATCHES, |p| p.max_patches);
            // The request's prefilter already compared the images with this description at this
            // budget: those cosines answer the question.
            let ranked = |q: &systemone::Question| {
                let same = q.prefilter.as_ref().is_some_and(|p| p.query == describe(q));
                let ranked = pre.get(&q.name).and_then(|r| r.ranked.as_ref());
                ranked.filter(|r| same && r.patches == budget(q))
            };
            // Per patch budget, the descriptions and images still to compare (a prefilter drops
            // images), each embedded once.
            type Wanted = (std::collections::BTreeSet<String>, std::collections::BTreeSet<usize>);
            let mut todo: std::collections::BTreeMap<usize, Wanted> = Default::default();
            for q in images.iter().filter(|q| ranked(q).is_none()) {
                let (descriptions, wanted) = todo.entry(budget(q)).or_default();
                descriptions.insert(describe(q));
                wanted.extend(q.image);
            }
            let mut cosines: std::collections::HashMap<(usize, &str, usize), f32> = Default::default();
            for (&patches, (descriptions, wanted)) in &todo {
                let bytes = wanted
                    .iter()
                    .map(|&i| {
                        req.images
                            .get(i)
                            .and_then(|p| systemone::image_bytes(p, attachments, &refs))
                            .ok_or_else(|| ApiError::invalid(format!("images[{i}]: not readable as image data")))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let bytes: Vec<&[u8]> = bytes.iter().map(|b| b.as_ref()).collect();
                let queries: Vec<&str> = descriptions.iter().map(String::as_str).collect();
                let coarse = self.engine.relevance_coarse(&queries, &bytes, patches)?;
                if coarse.logits.len() != queries.len() || coarse.logits.iter().any(|l| l.len() != bytes.len()) {
                    return Err(ApiError::internal("embedding judge: scores do not match the request"));
                }
                tokens += coarse.query_tokens.iter().map(|&n| n as u64).sum::<u64>();
                for (description, row) in descriptions.iter().zip(&coarse.logits) {
                    cosines.extend(wanted.iter().zip(row).map(|(&i, &c)| ((patches, description.as_str(), i), c)));
                }
            }
            let calibration = judge::image_calibration();
            for q in &images {
                let image = q.image.unwrap_or(0);
                let cosine = match ranked(q) {
                    Some(r) => r.logits.get(image).copied(),
                    None => cosines.get(&(budget(q), describe(q).as_str(), image)).copied(),
                };
                let cosine = cosine.ok_or_else(|| ApiError::internal("embedding judge: an image has no score"))?;
                let p = calibration.probability(f64::from(cosine));
                let mut answer = systemone::noul_answer(p);
                answer["judge"] = "rerank".into();
                let entry = answers.entry(q.name.clone()).or_insert_with(|| {
                    json!({"type": "noul", "each_image": true, "images": vec![Value::Null; n_images]})
                });
                entry["judge"] = "rerank".into();
                if let Some(slot) = entry["images"].get_mut(image) {
                    *slot = answer;
                }
            }
        }
        Ok((tokens, pairs))
    }

    /// The text reranker over the text score questions it judges (see [`Self::text_scores`]),
    /// in one call: Instruct the server's text instruction, Query the state, Document each
    /// question's instructions; each P(yes) becomes its answer ([`systemone::score_from_p`]) and
    /// the question leaves `req`. Returns the reranker's prompt tokens and pairs.
    fn text_score(&self, req: &mut systemone::Request, answers: &mut Map<String, Value>) -> Result<(u64, u64), ApiError> {
        let idx: Vec<usize> = (0..req.questions.len()).filter(|&i| self.text_scores(&req.questions[i])).collect();
        if idx.is_empty() {
            return Ok((0, 0));
        }
        if self.engine.text_reranker().is_none() {
            return Err(ApiError::invalid(format!(
                "questions.{}: judge \"rerank\" needs the text reranker, which this server has not loaded",
                req.questions[idx[0]].name
            )));
        }
        let instruction = pipeline::text_rerank_instruction().unwrap_or(systemone::DEFAULT_RANK_INSTRUCTION);
        let group = RerankGroup {
            instruction,
            query: req.questions[idx[0]].state.as_str(),
            docs: idx.iter().map(|&i| RerankInput::Text(req.questions[i].instructions.as_str())).collect(),
        };
        let o = self.engine.text_rerank(std::slice::from_ref(&group))?;
        if o.scores.len() != 1 || o.scores[0].len() != idx.len() {
            return Err(ApiError::internal("text reranker: scores do not match the request"));
        }
        let pairs = idx.len() as u64;
        drop(group);
        for (&i, &p) in idx.iter().zip(&o.scores[0]) {
            let q = &req.questions[i];
            answers.insert(q.name.clone(), systemone::score_from_p(q, f64::from(p)));
        }
        for &i in idx.iter().rev() {
            req.questions.remove(i);
        }
        Ok((o.tokens, pairs))
    }

    /// `POST /v1/image-match`: `images` (base64 or data URLs), `pairs` of indexes into them and
    /// `max_points` per pair (default and cap [`MAX_MATCH_POINTS`]). Answers each pair's matching
    /// points as `[x0, y0, x1, y1]` in pixels. They are candidates: a geometric check (how many
    /// agree on one fundamental matrix) tells whether two photos show the same place.
    fn image_match(&self, body: &[u8]) -> Result<Value, ApiError> {
        let req: Value =
            serde_json::from_slice(body).map_err(|e| ApiError::invalid(format!("body is not JSON: {e}")))?;
        let n = req["images"].as_array().map_or(0, Vec::len);
        if n == 0 || n > MAX_MATCH_IMAGES {
            return Err(ApiError::invalid(format!("images must hold 1 to {MAX_MATCH_IMAGES} base64 images")));
        }
        let pairs: Vec<(usize, usize)> = req["pairs"]
            .as_array()
            .filter(|p| (1..=MAX_MATCH_PAIRS).contains(&p.len()))
            .and_then(|p| {
                p.iter()
                    .map(|x| {
                        let at = |k: usize| x[k].as_u64().map(|v| v as usize).filter(|&v| v < n);
                        (x.as_array()?.len() == 2).then_some((at(0)?, at(1)?))
                    })
                    .collect()
            })
            .ok_or_else(|| ApiError::invalid(format!("pairs must hold 1 to {MAX_MATCH_PAIRS} [i, j] indexes into images")))?;
        let max_points = match req.get("max_points").filter(|v| !v.is_null()) {
            None => MAX_MATCH_POINTS,
            Some(v) => v
                .as_u64()
                .map(|v| v as usize)
                .filter(|v| (1..=MAX_MATCH_POINTS).contains(v))
                .ok_or_else(|| ApiError::invalid(format!("max_points must be an integer in [1, {MAX_MATCH_POINTS}]")))?,
        };
        let parts = systemone::parse_images(&req)?;
        let images = parts
            .iter()
            .enumerate()
            .map(|(i, p)| {
                systemone::image_bytes(p, &[], &[])
                    .ok_or_else(|| ApiError::invalid(format!("images[{i}]: not readable as image data")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let bytes: Vec<&[u8]> = images.iter().map(|b| &b[..]).collect();
        let out = self.engine.match_images(&bytes, &pairs, max_points)?;
        let cents = |v: f32| (f64::from(v) * 100.0).round() / 100.0;
        Ok(json!({
            "object": "list",
            "model": self.engine.matcher(),
            "images": out.sizes.iter().map(|(w, h)| json!({"width": w, "height": h})).collect::<Vec<_>>(),
            "data": pairs.iter().zip(&out.points).map(|(&(i, j), points)| json!({
                "pair": [i, j],
                "points": points.iter().map(|p| p.map(cents)).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
            "timing": {"decode_ms": cents(out.decode_ms as f32), "model_ms": cents(out.model_ms as f32)},
        }))
    }

    /// `/v1/embeddings` with the multimodal model: each item of `input` (a string, or
    /// `{"type": "image_url", "image_url": {"url": <base64 data URL>}}`; one or an array) gets a
    /// unit embedding in one shared space. Extensions: `instruction` (the task, put before every
    /// item), `max_image_tokens` ([`MIN_IMAGE_TOKENS`] to the server's cap, default [`DEFAULT_IMAGE_TOKENS`]),
    /// `truncate`, `dimensions` (default [`DEFAULT_EMBED_DIMS`]). Remote image URLs are not fetched.
    fn multimodal_embeddings(&self, req: &Value, info: MultimodalInfo<'_>) -> Result<Value, ApiError> {
        let items: &[Value] = match req.get("input") {
            Some(Value::Array(a)) => a,
            Some(v @ (Value::String(_) | Value::Object(_))) => std::slice::from_ref(v),
            _ => return Err(ApiError::invalid("input must be a string, an image_url object, or an array of them")),
        };
        if items.is_empty() || items.len() > MAX_MM_ITEMS {
            return Err(ApiError::invalid(format!("input must hold 1 to {MAX_MM_ITEMS} items")));
        }
        let instruction = match req.get("instruction") {
            None | Some(Value::Null) => "",
            Some(Value::String(s)) if s.len() <= MAX_MM_INSTRUCTION => s,
            Some(_) => {
                return Err(ApiError::invalid(format!("instruction must be a string of at most {MAX_MM_INSTRUCTION} bytes")))
            }
        };
        let cap = info.max_image_tokens;
        let max_image_tokens = match req.get("max_image_tokens") {
            None | Some(Value::Null) => DEFAULT_IMAGE_TOKENS.min(cap),
            Some(v) => v
                .as_u64()
                .map(|n| n as usize)
                .filter(|n| (MIN_IMAGE_TOKENS..=cap).contains(n))
                .ok_or_else(|| {
                    ApiError::invalid(format!("max_image_tokens must be an integer in [{MIN_IMAGE_TOKENS}, {cap}]"))
                })?,
        };
        let truncate = match req.get("truncate") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err(ApiError::invalid("truncate must be a boolean")),
        };
        let base64 = match req.get("encoding_format").and_then(Value::as_str) {
            None | Some("float") => false,
            Some("base64") => true,
            Some(other) => return Err(ApiError::invalid(format!("encoding_format must be float or base64, got '{other}'"))),
        };
        let mut texts = Vec::new();
        let mut urls = Vec::new();
        let mut clips = Vec::new();
        // Which list each item went to.
        let mut kinds = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            let audio = item.pointer("/input_audio/data").and_then(Value::as_str);
            match (item.as_str(), item.pointer("/image_url/url").and_then(Value::as_str), audio) {
                (Some(t), _, _) if !t.is_empty() => {
                    texts.push(t);
                    kinds.push(0);
                }
                (None, Some(u), None) => {
                    urls.push(u);
                    kinds.push(1);
                }
                (None, None, Some(data)) => {
                    // Base64 is 4 characters per 3 bytes: refused before decoding.
                    if data.len() / 4 * 3 > MAX_MM_AUDIO_BYTES {
                        return Err(ApiError::invalid(format!(
                            "input[{i}]: audio is over {} MiB",
                            MAX_MM_AUDIO_BYTES >> 20
                        )));
                    }
                    let bytes = systemone::base64_decode(data)
                        .ok_or_else(|| ApiError::invalid(format!("input[{i}]: audio is not base64")))?;
                    clips.push(bytes);
                    kinds.push(2);
                }
                _ => {
                    return Err(ApiError::invalid(format!(
                        "input[{i}]: every item must be a non-empty string, an image_url object or an input_audio object"
                    )))
                }
            }
        }
        if clips.len() > MAX_MM_CLIPS {
            return Err(ApiError::invalid(format!("input holds more than {MAX_MM_CLIPS} recordings")));
        }
        if urls.len() > MAX_MM_IMAGES {
            return Err(ApiError::invalid(format!("input holds more than {MAX_MM_IMAGES} images")));
        }
        // Base64 is 4 characters per 3 bytes: refused before decoding.
        if urls.iter().any(|u| u.len() / 4 * 3 > MAX_MM_IMAGE_BYTES) {
            return Err(ApiError::invalid(format!("an image is over {} MiB", MAX_MM_IMAGE_BYTES >> 20)));
        }
        let parts = systemone::parse_images(&json!({ "images": urls }))?;
        let images = parts
            .iter()
            .enumerate()
            .map(|(i, p)| {
                systemone::image_bytes(p, &[], &[])
                    .ok_or_else(|| ApiError::invalid(format!("image {i} of input: not readable as image data")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (mut texts, mut images, mut clips) = (texts.into_iter(), images.iter(), clips.iter());
        let inputs: Vec<MultimodalInput<'_>> = kinds
            .iter()
            .filter_map(|&kind| match kind {
                1 => images.next().map(|b| MultimodalInput::Image(b.as_ref())),
                2 => clips.next().map(|b| MultimodalInput::Audio(b)),
                _ => texts.next().map(MultimodalInput::Text),
            })
            .collect();
        let out = self.engine.embed_multimodal(&inputs, instruction, max_image_tokens, truncate)?;
        if out.embeddings.len() != inputs.len() {
            return Err(ApiError::internal("embeddings do not match the request"));
        }
        let full = out.embeddings.first().map_or(0, Vec::len);
        let default = json!(DEFAULT_EMBED_DIMS.min(full));
        let dims = req.get("dimensions").filter(|d| !d.is_null()).unwrap_or(&default);
        self.embedding_response(info.id, out, Some(dims), base64)
    }

    /// The OpenAI response of `out`, each vector cut to `dims` values and renormalized.
    fn embedding_response(&self, model: &str, out: EmbedOutcome, dims: Option<&Value>, base64: bool) -> Result<Value, ApiError> {
        let dims = match dims {
            None | Some(Value::Null) => None,
            Some(v) => {
                let full = out.embeddings.first().map_or(0, Vec::len);
                Some(
                    v.as_u64()
                        .filter(|&d| d >= 1 && d as usize <= full)
                        .ok_or_else(|| ApiError::invalid(format!("dimensions must be an integer in [1, {full}]")))?
                        as usize,
                )
            }
        };
        let data: Vec<Value> = out
            .embeddings
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let v = match dims {
                    Some(d) if d < v.len() => {
                        let n = v[..d].iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt() as f32;
                        v[..d].iter().map(|x| if n > 0.0 { x / n } else { 0.0 }).collect()
                    }
                    _ => v.clone(),
                };
                let embedding = if base64 {
                    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                    Value::String(systemone::base64_encode(&bytes))
                } else {
                    json!(v)
                };
                json!({"object": "embedding", "index": i, "embedding": embedding})
            })
            .collect();
        let tokens: usize = out.tokens.iter().sum();
        self.prompt_tokens.fetch_add(tokens as u64, Ordering::Relaxed);
        Ok(json!({
            "object": "list",
            "data": data,
            "model": model,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }))
    }

    /// `POST /segment_measure` (depth-measure-service's API, outline only): `{image: data URL,
    /// point: [x, y] in 0..1}` -> `{contour, iou, ious, area, partial, method, ms}`. A request
    /// asking for `measure: true` is a 422: there is no depth model.
    /// Kept out of the request and latency metrics, which describe the chat model.
    fn segment(&self, w: &mut TcpStream, body: &[u8]) -> std::io::Result<()> {
        let r = (|| {
            let req: Value = serde_json::from_slice(body)
                .map_err(|e| ApiError::invalid(format!("body is not JSON: {e}")))?;
            if req["measure"].as_bool() == Some(true) {
                return Err(ApiError {
                    status: 422,
                    kind: "invalid_request_error",
                    code: "no_depth_model",
                    message: "no depth model: send measure: false".into(),
                });
            }
            let image = req["image"]
                .as_str()
                .ok_or_else(|| ApiError::invalid("'image' (a data URL) is required"))?;
            let coord = |i: usize| req["point"][i].as_f64().unwrap_or(0.5) as f32;
            self.engine.segment_point(image, (coord(0), coord(1)))
        })();
        match r {
            Ok(v) => respond_json(w, 200, &v),
            Err(e) => respond_json(w, e.status, &e.body()),
        }
    }

    /// `POST /v1/embeddings` (OpenAI): `input` a string, an array of strings, an array of token
    /// ids or an array of those; `encoding_format` `float` (default) or `base64` (little-endian
    /// f32); `dimensions` keeps the first N values, renormalized (Qwen3-Embedding is trained for
    /// that). Extension: `truncate: true` cuts inputs over the model's length instead of a 400.
    /// With the multimodal model, `input` may hold images and audio too, see
    /// [`Self::multimodal_embeddings`].
    /// Runs on the engine worker between chat steps; takes no lane.
    fn embeddings(&self, w: &mut TcpStream, body: &[u8]) -> std::io::Result<()> {
        let t_req = Instant::now();
        self.requests.fetch_add(1, Ordering::Relaxed);
        match self.embeddings_value(body) {
            Ok(v) => {
                let mut l = self.latency.lock().unwrap();
                l.duration.observe(t_req.elapsed().as_secs_f64());
                drop(l);
                respond_json(w, 200, &v)
            }
            Err(e) => {
                self.count_error(&e, t_req);
                respond_json(w, e.status, &e.body())
            }
        }
    }

    fn embeddings_value(&self, body: &[u8]) -> Result<Value, ApiError> {
        let t0 = Instant::now();
        let req: Value =
            serde_json::from_slice(body).map_err(|e| ApiError::invalid(format!("body is not JSON: {e}")))?;
        let is_image = |v: &Value| v.get("type").and_then(Value::as_str) == Some("image_url");
        // The multimodal model answers requests naming it and unnamed ones (texts go to the text
        // embedding model when that is loaded), so unnamed texts and images share one space
        // whatever else is loaded. FG-CLIP 2 only orders System One's images.
        if let Some(info) = self.engine.multimodal() {
            let has_image = match req.get("input") {
                Some(Value::Array(a)) => a.iter().any(is_image),
                Some(v) => is_image(v),
                None => false,
            };
            let wanted = match req.get("model").filter(|m| !m.is_null()) {
                // Case-insensitive: a node that still advertises a mixed-case id answers the lowercase one.
                Some(m) => m.as_str().is_some_and(|m| m.eq_ignore_ascii_case(info.id)),
                None => has_image || self.engine.embedder().is_none(),
            };
            if wanted {
                return self.multimodal_embeddings(&req, info);
            }
        }
        if self.engine.embedder().is_none() {
            if let (Some(mm), Some(m)) = (self.engine.multimodal(), req.get("model").filter(|m| !m.is_null())) {
                return Err(ApiError {
                    status: 404,
                    kind: "invalid_request_error",
                    code: "model_not_found",
                    message: format!("model {m} not found (embeddings: '{}')", mm.id),
                });
            }
        }
        let id = self
            .engine
            .embedder()
            .ok_or_else(|| ApiError::invalid("no embedding model is loaded"))?
            .to_string();
        if let Some(m) = req.get("model").filter(|m| !m.is_null()) {
            if !m.as_str().is_some_and(|m| m.eq_ignore_ascii_case(&id)) {
                return Err(ApiError {
                    status: 404,
                    kind: "invalid_request_error",
                    code: "model_not_found",
                    message: format!("model {m} not found (embeddings: '{id}')"),
                });
            }
        }
        let parsed = parse_embed_input(req.get("input"))?;
        let inputs: Vec<EmbedInput<'_>> = parsed
            .iter()
            .map(|x| match x {
                Ok(t) => EmbedInput::Text(t),
                Err(ids) => EmbedInput::Tokens(ids),
            })
            .collect();
        let base64 = match req.get("encoding_format").and_then(Value::as_str) {
            None | Some("float") => false,
            Some("base64") => true,
            Some(other) => return Err(ApiError::invalid(format!("encoding_format must be float or base64, got '{other}'"))),
        };
        let truncate = match req.get("truncate") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err(ApiError::invalid("truncate must be a boolean")),
        };
        let max = self.engine.embed_max_tokens();
        let out = self.engine.embed(&inputs, max, truncate)?;
        if std::env::var_os("VELOX_DEBUG_PREFIX").is_some() {
            eprintln!(
                "[embeddings] {} inputs, {} tokens: tokenize {:.1} ms, model {:.1} ms, total {:.1} ms",
                out.embeddings.len(),
                out.tokens.iter().sum::<usize>(),
                out.tokenize_ms,
                out.model_ms,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        self.embedding_response(&id, out, req.get("dimensions"), base64)
    }

    fn chat(&self, w: &mut TcpStream, body: &[u8]) -> std::io::Result<()> {
        let t_req = Instant::now();
        self.requests.fetch_add(1, Ordering::Relaxed);
        let req = match self.validate(body) {
            Ok(r) => r,
            Err(e) => {
                self.count_error(&e, t_req);
                return respond_json(w, e.status, &e.body());
            }
        };
        let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let include_usage = req
            .pointer("/stream_options/include_usage")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let id = format!("chatcmpl-velox-{}", self.requests.load(Ordering::Relaxed));
        let created = unix_now();
        let model = self.cfg.model_id.clone();
        let chunk = |delta: Value, finish: Value| json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});

        let t_lane = Instant::now();
        let _lane = self.lane_permit(req.get("slot_token").and_then(Value::as_str));
        let t0 = Instant::now();
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls = Vec::new();
        let mut headers_sent = false;
        let mut io_err = None;
        let mut first_delta = None;
        let conn = w.try_clone()?;
        let cancelled = || client_gone(&conn);
        let mut emit = |d| {
            first_delta.get_or_insert_with(Instant::now);
            if !stream {
                match d {
                    Delta::Content(t) => content.push_str(&t),
                    Delta::Reasoning(t) => reasoning.push_str(&t),
                    Delta::ToolCall(c) => tool_calls.push(c),
                }
                return;
            }
            if io_err.is_some() {
                return;
            }
            let res = (|| {
                if !headers_sent {
                    w.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")?;
                    sse(w, &chunk(json!({"role": "assistant", "content": ""}), Value::Null))?;
                    headers_sent = true;
                }
                match d {
                    Delta::Content(t) => sse(w, &chunk(json!({"content": t}), Value::Null)),
                    Delta::Reasoning(t) => {
                        sse(w, &chunk(json!({"reasoning_content": t}), Value::Null))
                    }
                    Delta::ToolCall(c) => sse(w, &chunk(json!({"tool_calls": [c]}), Value::Null)),
                }
            })();
            if let Err(e) = res {
                io_err = Some(e);
            }
        };
        // The client may have left while the request waited for its lane.
        let result = if cancelled() {
            Err(ApiError::cancelled())
        } else {
            self.engine.generate(&req, &mut emit, &cancelled)
        };
        if result.as_ref().is_err_and(ApiError::is_cancelled) {
            self.cancelled.fetch_add(1, Ordering::Relaxed);
            let elapsed = t_req.elapsed();
            self.latency.lock().unwrap().duration.observe(elapsed.as_secs_f64());
            eprintln!("[cancelled] the client disconnected after {:.1} ms", elapsed.as_secs_f64() * 1e3);
            return Ok(());
        }
        // Counted before the stream-error check: a client that hung up still cost the prefill.
        if let Ok(o) = &result {
            self.prompt_tokens
                .fetch_add(o.prompt_tokens, Ordering::Relaxed);
            self.cached_tokens
                .fetch_add(o.cached_tokens, Ordering::Relaxed);
            let mut l = self.latency.lock().unwrap();
            if let Some(t) = o.first_token.or(first_delta) {
                l.ttft.observe(t.duration_since(t_req).as_secs_f64());
            }
            l.queue
                .observe((t0 - t_lane).as_secs_f64() + o.queue_ms / 1e3);
            l.duration.observe(t_req.elapsed().as_secs_f64());
        }
        if let Some(e) = io_err {
            return Err(e);
        }
        let outcome = match result {
            Ok(o) => o,
            Err(e) => {
                self.count_error(&e, t_req);
                if headers_sent {
                    sse(w, &e.body())?;
                    return w.write_all(b"0\r\n\r\n");
                }
                return respond_json(w, e.status, &e.body());
            }
        };
        let usage = json!({
            "prompt_tokens": outcome.prompt_tokens,
            "completion_tokens": outcome.completion_tokens,
            "total_tokens": outcome.prompt_tokens + outcome.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": outcome.cached_tokens},
        });
        let prompt_n = outcome.prompt_tokens.saturating_sub(outcome.cached_tokens);
        let per_s = |n: u64, ms: f64| if ms > 0.0 { n as f64 * 1e3 / ms } else { 0.0 };
        let timings = json!({
            "cache_n": outcome.cached_tokens,
            "prompt_n": prompt_n,
            "prompt_ms": outcome.prompt_ms,
            "prompt_per_second": per_s(prompt_n, outcome.prompt_ms),
            "predicted_n": outcome.completion_tokens,
            "predicted_ms": outcome.predicted_ms,
            "predicted_per_second": per_s(outcome.completion_tokens.saturating_sub(1), outcome.predicted_ms),
            "total_ms": t0.elapsed().as_secs_f64() * 1e3,
            "slot": {"held": outcome.slot.is_some(), "lane": outcome.slot},
        });
        if stream {
            if !headers_sent {
                w.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")?;
            }
            let mut last = chunk(json!({}), outcome.finish_reason.clone().into());
            last["timings"] = timings;
            sse(w, &last)?;
            if include_usage {
                let mut u = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": []});
                u["usage"] = usage;
                sse(w, &u)?;
            }
            let done = "data: [DONE]\n\n";
            write!(w, "{:x}\r\n{done}\r\n0\r\n\r\n", done.len())?;
            return w.flush();
        }
        let mut message = json!({"role": "assistant", "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { content.into() }});
        if !reasoning.is_empty() {
            message["reasoning_content"] = reasoning.into();
        }
        if !tool_calls.is_empty() {
            message["tool_calls"] = Value::Array(tool_calls);
        }
        respond_json(
            w,
            200,
            &json!({
                "id": id, "object": "chat.completion", "created": created, "model": model,
                "choices": [{"index": 0, "message": message, "finish_reason": outcome.finish_reason}],
                "usage": usage, "timings": timings,
            }),
        )
    }
}

/// The response of a slot call that was not granted.
/// The reranker's instruction and query for an each_image question (`VELOX_RERANK_IMAGE_QUERY`):
/// `state` (default): the question's instructions as the instruction and the state as the
/// query; `instructions`: a generic instruction ([`IMAGE_INSTRUCTION`]) and the question's
/// instructions as the query; `prefilter`: the generic instruction and the prefilter's query
/// (the instructions without one). On the 150-query Flickr set (docs/systemone.md) `state` and
/// `instructions` were within noise of each other (top-1 0.900 / 0.893, gold P >= 0.5 0.867 /
/// 0.873, negatives per query 0.39 / 0.43).
pub fn image_query(q: &systemone::Question) -> (&str, &str) {
    static MODE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let mode = MODE.get_or_init(|| std::env::var("VELOX_RERANK_IMAGE_QUERY").unwrap_or_default());
    match mode.as_str() {
        "instructions" => (IMAGE_INSTRUCTION, q.instructions.as_str()),
        "prefilter" => (IMAGE_INSTRUCTION, q.prefilter.as_ref().map_or(q.instructions.as_str(), |p| p.query.as_str())),
        _ => (q.instructions.as_str(), q.state.as_str()),
    }
}

/// Images of FG-CLIP's order the chat model judges for an each_image question on the FG-CLIP route:
/// a `retrieve` description's anchors (the question's `pipeline.retrieve_top`, else
/// [`pipeline::anchor_top`]) or an `exclude` / `reason` one's (`pipeline.reason_top`, else
/// [`pipeline::reason_top`]).
fn clip_top(q: &systemone::Question, retrieve: bool) -> usize {
    if retrieve {
        q.pipeline.retrieve_top.unwrap_or_else(pipeline::anchor_top)
    } else {
        q.pipeline.reason_top.unwrap_or_else(pipeline::reason_top)
    }
}

/// Whether `q` asks for the reranker, itself or by leaving the judge to a `rerank` default.
fn wants_rerank(q: &systemone::Question) -> bool {
    match q.judge {
        Some(j) => j == systemone::Judge::Reranker,
        None => default_judge() == systemone::Judge::Reranker,
    }
}

/// The judge of a question without `"judge"` (`VELOX_SYSTEMONE_JUDGE=chat|rerank`; unset: the
/// reranker, when the server has one). `chat` keeps every such question on the chat model, so only
/// questions asking for `"rerank"` reach the reranker.
pub fn default_judge() -> systemone::Judge {
    static J: std::sync::OnceLock<systemone::Judge> = std::sync::OnceLock::new();
    *J.get_or_init(|| match std::env::var("VELOX_SYSTEMONE_JUDGE").as_deref() {
        Ok("chat") => systemone::Judge::Chat,
        Ok("" | "rerank" | "reranker") | Err(_) => systemone::Judge::Reranker,
        Ok(other) => {
            eprintln!("VELOX_SYSTEMONE_JUDGE={other}: expected chat or rerank; using rerank");
            systemone::Judge::Reranker
        }
    })
}

/// Candidates a reranker-judged rank question without a `prefilter` is scored on whole
/// (`VELOX_RERANK_AUTO_TEXT`); above it the embedding model keeps this many (see
/// `Server::auto_prefilter`).
pub fn auto_text() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_count("VELOX_RERANK_AUTO_TEXT", DEFAULT_AUTO_TEXT).min(systemone::MAX_RANK_CANDIDATES))
}

/// Images a reranker-judged each_image question without a `prefilter` is scored on whole
/// (`VELOX_RERANK_AUTO_IMAGES`); above it the image-text model keeps this many.
pub fn auto_images() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_count("VELOX_RERANK_AUTO_IMAGES", DEFAULT_AUTO_IMAGES).min(systemone::MAX_EACH_IMAGE_PROMPTS))
}

/// Images the automatic prefilter keeps above [`auto_images`] (`VELOX_RERANK_AUTO_IMAGES_KEEP`,
/// default 16: FG-CLIP's top 16 held the gold image for 99.3% of the Flickr queries).
pub fn auto_images_keep() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_count("VELOX_RERANK_AUTO_IMAGES_KEEP", 16).min(systemone::MAX_EACH_IMAGE_PROMPTS))
}

/// The automatic prefilter's defaults (see docs/systemone.md for the measurements).
pub const DEFAULT_AUTO_TEXT: usize = 64;
pub const DEFAULT_AUTO_IMAGES: usize = 32;

fn env_count(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| n >= 1).unwrap_or(default)
}

/// The reranker's instruction for each_image questions (see [`image_query`]).
pub const IMAGE_INSTRUCTION: &str = "Given a question about an image, judge whether the image satisfies it.";

/// `/v1/embeddings` `input`: each item a text (`Ok`) or token ids (`Err`).
#[allow(clippy::type_complexity)]
fn parse_embed_input(v: Option<&Value>) -> Result<Vec<Result<String, Vec<u32>>>, ApiError> {
    let bad = |m: &str| ApiError::invalid(format!("input {m}"));
    let ids = |a: &[Value]| -> Result<Vec<u32>, ApiError> {
        a.iter()
            .map(|x| x.as_u64().filter(|&t| t <= u64::from(u32::MAX)).map(|t| t as u32))
            .collect::<Option<Vec<u32>>>()
            .filter(|v| !v.is_empty())
            .ok_or_else(|| bad("token arrays must be nonempty arrays of token ids"))
    };
    let items = match v {
        Some(Value::String(t)) => vec![Ok(t.clone())],
        Some(Value::Array(a)) if a.is_empty() => return Err(bad("must not be empty")),
        Some(Value::Array(a)) if a.iter().all(Value::is_number) => vec![Err(ids(a)?)],
        Some(Value::Array(a)) => a
            .iter()
            .map(|x| match x {
                Value::String(t) => Ok(Ok(t.clone())),
                Value::Array(t) => Ok(Err(ids(t)?)),
                _ => Err(bad("items must be strings or arrays of token ids")),
            })
            .collect::<Result<_, _>>()?,
        _ => return Err(bad("is required: a string, an array of strings or token ids")),
    };
    if items.len() > MAX_EMBED_INPUTS {
        return Err(bad(&format!("has {} items; at most {MAX_EMBED_INPUTS}", items.len())));
    }
    if items.iter().any(|x| matches!(x, Ok(t) if t.is_empty())) {
        return Err(bad("strings must not be empty"));
    }
    Ok(items)
}

fn slot_failure(w: &mut TcpStream, e: SlotError) -> std::io::Result<()> {
    let (status, body) = match e {
        SlotError::NoSlot(m) => (409, slot_error("no_slot", m)),
        SlotError::WaitTimeout(m) => (504, slot_error("wait_timeout", m)),
        SlotError::Released => (
            409,
            slot_error("released", "the hold was released while waiting for it"),
        ),
        SlotError::Unsupported => (
            501,
            slot_error("slots_unsupported", "this engine has no reserved slots"),
        ),
        SlotError::Failed(m) => (503, slot_error("unavailable", m)),
    };
    respond_json(w, status, &body)
}

#[cfg(test)]
mod tests;
