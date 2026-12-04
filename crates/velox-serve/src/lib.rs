//! OpenAI-compatible HTTP API.
//!
//! Endpoints: `GET /health`, `GET /version` (the commit this binary was built from and its
//! latest changes, see [`build_info`]), `GET /changes` (CHANGES.md), `GET /v1/models`, `GET /metrics` (Prometheus text, including the
//! `velox_max_concurrency` gauge llm-inference-daemon probes), `POST /v1/chat/completions`
//! (JSON or SSE stream), and `POST /v1/systemone` (ninfer's System One decisions, see
//! [`systemone`]) when the engine scores. Responses carry llama.cpp-style `timings` like
//! ninfer's, so the replay gate and the daemon read both engines the same way.
//!
//! The API layer is engine-agnostic: it validates and frames requests and hands them to a
//! [`ChatEngine`]. Model execution lives behind that trait.

pub mod build_info;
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

    fn body(&self) -> Value {
        json!({"error": {"message": self.message, "type": self.kind, "code": self.code, "param": Value::Null}})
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

pub trait ChatEngine: Send + Sync {
    /// The architecture of the loaded model, e.g. "Qwen3_5ForCausalLM".
    fn architecture(&self) -> &str;
    /// Runs one chat request (already validated to have `messages`), emitting deltas as they
    /// are produced.
    fn generate(&self, request: &Value, emit: &mut dyn FnMut(Delta)) -> Result<Outcome, ApiError>;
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
    /// Whether [`Self::relevance_coarse`] is implemented (an image-text model is loaded). Without
    /// it System One `prefilter` is unavailable (every image is judged).
    fn relevance(&self) -> bool {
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
}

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

/// The engine's scoring request for one System One question.
fn score_query<'a>(
    q: &'a systemone::Question,
    slot_token: Option<&'a str>,
    layers: Option<usize>,
    attachments: &'a [&'a [u8]],
) -> ScoreQuery<'a> {
    ScoreQuery {
        request: &q.request,
        candidates: &q.candidates,
        branches: &q.branches,
        slot_token,
        layers,
        attachments,
    }
}

/// A prefiltered question's coarse stage (see `ChatServer::prefilter`).
struct PrefilterRun {
    kind: systemone::Kind,
    /// `None`: no image-text model on this server, every image judged.
    ranked: Option<Ranked>,
}

struct Ranked {
    /// Per image: sigmoid of the coarse logit, and rank (0 = best).
    score: Vec<f32>,
    rank: Vec<usize>,
    judged: usize,
    query_tokens: usize,
    query_truncated: bool,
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

    fn generate(&self, _: &Value, _: &mut dyn FnMut(Delta)) -> Result<Outcome, ApiError> {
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
    engine: Box<dyn ChatEngine>,
    lanes: Lanes,
    requests: AtomicU64,
    errors: AtomicU64,
    prompt_tokens: AtomicU64,
    cached_tokens: AtomicU64,
    latency: Mutex<Latency>,
    started: u64,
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
        501 => "Not Implemented",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Error",
    };
    write!(w, "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len())?;
    w.write_all(body)?;
    w.flush()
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
        let lanes = Lanes {
            free: Mutex::new(cfg.max_concurrency.max(1)),
            cv: Condvar::new(),
            waiting: AtomicU64::new(0),
        };
        Arc::new(Server {
            cfg,
            engine,
            lanes,
            requests: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            cached_tokens: AtomicU64::new(0),
            latency: Mutex::default(),
            started: unix_now(),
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
        if let Some(reason) = self.engine.lost() {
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

    fn route(&self, w: &mut TcpStream, req: &Request) -> std::io::Result<()> {
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") => match self.engine.lost() {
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
            ("GET", "/v1/models") => respond_json(
                w,
                200,
                &json!({"object": "list", "data": [{"id": self.cfg.model_id, "object": "model", "created": self.started, "owned_by": "velox-inferer"}]}),
            ),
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
            ("POST", "/v1/systemone") if self.engine.scores() => {
                let r = self.systemone(w, &req.content_type, &req.body);
                let _ = w.flush();
                let _ = w.shutdown(std::net::Shutdown::Write);
                self.engine.idle();
                r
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
            (_, "/health" | "/version" | "/changes" | "/v1/models" | "/metrics" | "/v1/chat/completions") => {
                respond_json(w, 405, &ApiError::invalid("method not allowed").body())
            }
            (_, "/v1/systemone") if self.engine.scores() => {
                respond_json(w, 405, &json!({"error": "method not allowed"}))
            }
            _ => respond_json(
                w,
                404,
                &json!({"error": {"message": format!("no route {}", req.path), "type": "invalid_request_error", "code": "not_found"}}),
            ),
        }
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
    /// out (504) or is refused (409). A client that disconnects meanwhile is not noticed (as with
    /// generation, which a disconnect does not cancel either): the hold is still taken and lapses
    /// at its expiry, or on release.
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
        let pre = self.prefilter(&mut req, attachments)?;
        let prefilter_ms = t_req.elapsed().as_secs_f64() * 1e3;
        // Per-image questions of different names (e.g. several descriptions over the same images)
        // are independent: each group runs on its own lane, side by side. Every other question
        // stays in one group, sharing one prefill. A reserved lane (slot_token) keeps the whole
        // request on that lane.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut shared = Vec::new();
        for (i, q) in req.questions.iter().enumerate() {
            if q.image.is_none() {
                shared.push(i);
                continue;
            }
            match groups.iter_mut().find(|g| req.questions[g[0]].name == q.name) {
                Some(g) => g.push(i),
                None => groups.push(vec![i]),
            }
        }
        if !shared.is_empty() {
            groups.push(shared);
        }
        let t_lane = Instant::now();
        let (outcomes, t0) = if groups.len() > 1 && slot_token.is_none() {
            let req = &req;
            let per: Vec<Result<Vec<ScoreOutcome>, ApiError>> = std::thread::scope(|sc| {
                let handles: Vec<_> = groups
                    .iter()
                    .map(|g| {
                        sc.spawn(move || {
                            let _lane = self.lane_permit(None);
                            let qs: Vec<ScoreQuery<'_>> = g
                                .iter()
                                .map(|&i| score_query(&req.questions[i], None, req.layers, attachments))
                                .collect();
                            self.engine.score(&qs)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|_| Err(ApiError::internal("scoring panicked"))))
                    .collect()
            });
            let mut out: Vec<Option<ScoreOutcome>> = vec![None; req.questions.len()];
            for (g, r) in groups.iter().zip(per) {
                for (&i, o) in g.iter().zip(r?) {
                    out[i] = Some(o);
                }
            }
            let out = out
                .into_iter()
                .map(|o| o.ok_or_else(|| ApiError::internal("a question was not scored")))
                .collect::<Result<Vec<_>, _>>()?;
            (out, t_lane)
        } else {
            let _lane = self.lane_permit(slot_token);
            let t0 = Instant::now();
            let qs: Vec<ScoreQuery<'_>> = req
                .questions
                .iter()
                .map(|q| score_query(q, slot_token, req.layers, attachments))
                .collect();
            (if qs.is_empty() { Vec::new() } else { self.engine.score(&qs)? }, t0)
        };
        let mut answers = Map::new();
        // each_image answers by image index: a prefilter leaves gaps (filled in below).
        for (name, p) in &pre {
            answers.insert(name.clone(), json!({"type": p.kind.name(), "each_image": true, "images": vec![Value::Null; n_images]}));
        }
        let mut layers = 0usize;
        let (mut input, mut cached, mut output, mut queue_ms) = (0u64, 0u64, 0u64, 0.0);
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
        // Prefiltered questions: the skipped images, and every image's coarse score and rank.
        for (name, p) in &pre {
            let entry = &mut answers[name];
            match &p.ranked {
                None => entry["prefilter"] = "unavailable".into(),
                Some(r) => {
                    entry["prefilter"] = json!({"judged": r.judged, "query_tokens": r.query_tokens,
                                                "query_truncated": r.query_truncated});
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
        if !pre.is_empty() {
            let r1 = |x: f64| (x * 10.0).round() / 10.0;
            body["timings_ms"] = json!({"prefilter": r1(prefilter_ms), "total": r1(t_req.elapsed().as_secs_f64() * 1e3)});
        }
        Ok(body)
    }

    /// Runs the request's `prefilter`s (see [`systemone::Prefilter`]): one coarse ranking of the
    /// images for every prefiltered question (encoded once), then drops the prompts of the images
    /// each question does not keep. Without an image-text model every image stays (answers say
    /// so), as long as that fits the each_image limit.
    fn prefilter(
        &self,
        req: &mut systemone::Request,
        attachments: &[&[u8]],
    ) -> Result<std::collections::BTreeMap<String, PrefilterRun>, ApiError> {
        let mut asks: Vec<(String, systemone::Kind, systemone::Prefilter)> = Vec::new();
        for q in &req.questions {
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
            let prompts = req.questions.iter().filter(|q| q.image.is_some()).count();
            if prompts > systemone::MAX_EACH_IMAGE_PROMPTS {
                return Err(ApiError::invalid(format!(
                    "prefilter is unavailable on this server (no image-text model), and judging every image takes {prompts} \
                     each_image prompts (at most {})",
                    systemone::MAX_EACH_IMAGE_PROMPTS
                )));
            }
            for (name, kind, _) in asks {
                out.insert(name, PrefilterRun { kind, ranked: None });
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
            let (order, picked) = systemone::candidates(logits, p.top_k, p.min_score);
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
                    score: logits.iter().map(|&l| systemone::sigmoid(l)).collect(),
                    rank,
                    judged: picked.len(),
                    query_tokens: coarse.query_tokens[k],
                    query_truncated: coarse.query_truncated[k],
                }),
            });
            keep.insert(name, kept);
        }
        req.questions.retain(|q| match (q.image, keep.get(&q.name)) {
            (Some(i), Some(kept)) => kept[i],
            _ => true,
        });
        Ok(out)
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
        let result = self.engine.generate(&req, &mut |d| {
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
        });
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
