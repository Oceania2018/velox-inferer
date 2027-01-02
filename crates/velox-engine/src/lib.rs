//! Chat engine for Qwen3.5 text + vision models behind the OpenAI-compatible server.
//!
//! Several lanes (`--max-concurrency`), each a sequence slot with its own KV cache and recurrent
//! state, served by one worker thread: queued requests are admitted to free lanes and prefilled,
//! and every decoding request advances by one speculative round per step, all DFlash windows
//! verified in one batched forward pass (weights are read once for every sequence).
//!
//! Agent loops resend almost the same prompt every step, so a lane keeps the keys of the tokens
//! its state holds plus a checkpoint where the next request is likely to diverge (the last history
//! turn before the screenshot). A new request restores the latest checkpoint inside the common
//! prefix, or a context-store entry (system RAM, see `store`) when that covers more, and
//! prefills only the rest; the vision tower runs only for images in that remainder.

mod disk;
mod embed;
mod matching;
mod picture;
mod prompt;
mod sampling;
mod slots;
pub mod spec;
mod store;

use disk::DiskTier;
use slots::Reservations;
use store::{ContextStore, Heat, Pinner, Src};

use spec::{DFlashDrafter, DSpine2Drafter, Drafter, MtpDrafter};

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use velox_core::backend::SHARED_KERNEL_ROWS;
use velox_core::{Backend, Error as CoreError, KvFormat, StateFormat};
use velox_frontend::image::{
    decode_bytes, decode_data_url, preprocess, smart_resize, ImagePatches, MERGE, PATCH, TEMPORAL,
};
use velox_frontend::rerank::{RerankDoc, RerankTokenizer};
use velox_frontend::clip::ClipTokenizer;
use velox_frontend::{parse_output, Frontend};
use velox_models::fgclip2::{preprocess as clip_preprocess, ClipPatches, FgClip2};
use velox_models::qwen3_vl_rerank::{Qwen3VlRerank, RerankImage, RerankPair};
use velox_models::sam3::Sam3;
use velox_models::qwen3_5::{
    prefill_chunk_len, shift_inserts, BatchWorkspace, Checkpoint, DFlashModel, DFlashState,
    DFlashWorkspace, DraftKind, EmbedInsert, KvPool, KvShare, PatchSource, PrefillChunk, Qwen35Text, Qwen35Vision, Session,
    WindowMedia, Workspace, DRAFT_PAGE_ROWS, DSPINE2_DRAFTS, KV_PAGE_ROWS, RESIZE_PATCHES,
};
use velox_serve::residency::{self, Change};
use velox_serve::{
    MatchOutcome, MultimodalInfo, MultimodalInput, MIN_IMAGE_TOKENS,
    systemone, ApiError, ChatEngine, CoarseOutcome, Delta, EmbedOutcome, EngineLoad, Outcome, RerankGroup, CANCEL_POLL,
    RerankInput, RerankOutcome, ScoreOutcome, ScoreQuery, SlotError, SlotGrant, SlotHold, SlotStatus,
};

use embed::WemmCall;
use matching::MatchCall;
pub use matching::Matcher;

pub use embed::{EmbedEngine, Multimodal};
pub use picture::Picture;
pub use prompt::{build as build_prompt, ImageRun, Prompt};
pub use sampling::{Sampler, CANDIDATES};

#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// Maximum tokens (prompt + completion) per request.
    pub capacity: usize,
    /// Prefill chunk size.
    pub chunk: usize,
    pub default_max_tokens: usize,
    /// Default for `chat_template_kwargs.enable_thinking` (ninfer `--no-thinking` = false).
    pub enable_thinking: bool,
    /// A request that offers tools answers with a tool call only: the prompt ends in the opening
    /// `<tool_call>` tag, so the model skips the sentence it would otherwise write first (ninfer's
    /// tool-call grammar constraint has the same effect; the agent reads the call's own `why`).
    /// A request with `tool_preamble` writes its sentence anyway and is steered into the call
    /// (see `Preamble`).
    pub force_tool_call: bool,
    /// Streaming requests receive their text as it is generated (ninfer does the same), up to the
    /// first `<tool_call>`; off: the whole answer at the end. Tool calls and reasoning always
    /// arrive whole.
    pub stream_content: bool,
    /// Recurrent-state checkpoints kept per lane for prefix reuse (device checkpoints).
    pub max_checkpoints: usize,
    /// Superseded history points the context store keeps per request chain for retries and
    /// rewinds (ninfer `--ctx-checkpoints`; `usize::MAX`: unbounded).
    pub chain_superseded: usize,
    /// Keep checkpoints in system RAM (pinned, device-mapped) rather than device memory.
    pub host_checkpoints: bool,
    /// Take no checkpoints at or after the prompt's last image, the prompt's end included: agent
    /// screenshots are replaced in the next request's history, so state past them is never shared
    /// (ninfer's media-tail skip).
    pub skip_media_tail: bool,
    /// System RAM for the context store (prefixes any lane can resume after other conversations
    /// overwrote it; see `store`). 0 disables it.
    pub host_context_bytes: usize,
    /// LRFU decay per request of the context store (0: least recently used).
    pub lrfu_lambda: f64,
    /// Common roots the context store evicts only after everything else (see
    /// `ContextStore::pinned`); 0: plain LRFU.
    pub ctx_pin_roots: usize,
    /// Storage format of the recurrent states the context store keeps (ninfer
    /// `--host-state-dtype`): bf16 holds twice as many prefixes as f32 in the same RAM, nvfp4
    /// about 5.5 times; lanes always run on f32 state.
    pub host_state_format: StateFormat,
    /// Storage format of the device checkpoints (lane heads and spares, see [`DEVICE_HEADS`]):
    /// bf16 halves their device memory (157 -> 81 MB each for Qwen3.8-27B) at the rounding the
    /// context store's bf16 entries already apply on restore.
    pub device_state_format: StateFormat,
    /// NVMe tier below the context store for a cold start (see `disk`): its most common roots;
    /// 0 disables it.
    pub disk_context_bytes: u64,
    /// Common roots kept on the NVMe tier at most (see `ContextStore::persist`).
    pub disk_context_roots: usize,
    /// Directory of the NVMe tier's files.
    pub disk_context_dir: std::path::PathBuf,
    /// Identity of the loaded model (weights and kernels): records are kept across restarts in a
    /// subdirectory named after it, the build (a hash of the executable) and the storage layout;
    /// a new build deletes the other builds' subdirectories. `None`: a private subdirectory
    /// removed on shutdown.
    pub disk_context_tag: Option<String>,
    /// Lanes: requests decoding at once (ninfer `--max-concurrency`), each with `capacity`
    /// tokens of KV cache.
    pub lanes: usize,
    /// MTP drafts per speculative round on the main lane (0: plain decoding).
    pub mtp_drafts: usize,
    /// DFlash2 drafts per block on the main lane when the engine has a DFlash2 model (0: use MTP
    /// instead).
    pub dflash_drafts: usize,
    /// A DSpine2 drafter artifact (`--draft-artifact` holding a `dspine2` component, Qwen4
    /// targets): every lane drafts with it in place of DFlash2 and MTP.
    pub dspine2: Option<String>,
    /// Drafts of the short block every request starts with ([`spec::ADAPT_LOW`] by default); at
    /// least `dflash_drafts` turns adaptation off (every round drafts `dflash_drafts`).
    pub dflash_short: usize,
    /// A lane verifies only the leading drafts whose pick probabilities multiply to at least this
    /// (DFlash: `DFlashDrafter::confident`, lanes verifying alone; DSpine2: the confidences
    /// `Dsp2Model::read` returns, alone or together); 0 verifies every draft. DFlash on
    /// Qwen4-35B-A3B CUA replay (2.4 tokens a round): 0.3 cut a round 8.4 -> 7.9 ms for
    /// 2.40 -> 2.32 tokens, decode 36.8 -> 35.6 s; 0.6 cut too many (2.19 tokens, 37.1 s).
    /// DSpine2 alone on an RTX 5090 32 GB with every expert on the device, general prompts:
    /// 11.3 -> 9.3 ms a round for 2.93 -> 2.78 tokens at 0.3. Two DSpine2 lanes on an RTX 5090
    /// Laptop, general prompts: 153.9 -> 172.6 tok/s at 0.3, CUA replay 86.2 -> 84.4 tok/s.
    pub draft_tau: f32,
    /// Storage format of the target model's attention KV caches.
    pub kv_format: KvFormat,
    /// Page the lanes' attention caches in virtual memory when the backend can: backed as each
    /// sequence grows instead of at full capacity, with identical prefix chunks (system prompt,
    /// task) mapped once for every lane that holds them.
    pub kv_paging: bool,
    /// Paged caches: tokens of attention cache in the startup pool every lane draws from (`None`:
    /// what device memory allows after everything else, minus `vram_headroom`).
    pub kv_capacity: Option<usize>,
    /// Paged Qwen4 caches: attention K/V rows this far behind the sequence move to pinned host
    /// memory (decode gathers the selected ones, prefill uploads them a layer at a time), so the
    /// pool holds the window's K/V and every row's QSA index (`None`: all on the device).
    pub kv_resident: Option<usize>,
    /// Device memory left unallocated at startup (paged caches; WDDM spills to system memory
    /// when the card fills, slowing every step several times).
    pub vram_headroom: usize,
    /// Device memory services beside the chat model (OCR) take while they answer a request,
    /// outside the engine's own buffers: the attention pool and the expert slots leave it
    /// unallocated, under a headroom or a budget.
    pub side_request_bytes: usize,
    /// Device memory recorded graphs may hold; past it the least recently run are released.
    pub graph_budget: usize,
    /// Experts in system RAM with automatically sized device slots: the attention pool must hold
    /// this many full-length contexts, and the expert slots give back device memory after
    /// warm-up until it does (0: slots stay as allocated).
    pub expert_kv_contexts: usize,
    /// Device memory in use once started (every process, graph budget included): the attention
    /// pool gets what is left. Takes precedence over `vram_headroom`.
    pub vram_budget: Option<usize>,
    /// System One rank branches scored per forward pass (ninfer `--score-branch-rows`; 0
    /// rejects branch scoring). Each takes about 0.5 MB of scoring buffers on Qwen3.8-27B.
    pub score_rows: usize,
    /// Rows (tokens) of one System One scoring pass, at most the prefill chunk; 0 means
    /// `score_rows` rank branches' worth. Multi-question requests feed every question's rest as
    /// a window, so more rows mean fewer passes (each re-reads the weights and decodes the
    /// prompt's cache). About 80 KB of scoring buffers per row on Qwen3.8-27B.
    pub score_pass_rows: usize,
}

/// Patches the vision tower encodes in one call for scoring windows, at most (16 images of
/// 256x256, 4 of 512x512); also within what its buffers already hold (`Qwen35Vision::capacity`).
/// `VELOX_WINDOW_VISION_PATCHES` overrides it (1: every image on its own, as before batching).
fn window_vision_patches() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VELOX_WINDOW_VISION_PATCHES")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| n > 0)
            .unwrap_or(4096)
    })
}

/// Whether a scoring prompt's last chunk carries its windows in the same forward pass
/// (`Qwen35Text::advance_score`); `VELOX_SCORE_RIDE=0` scores them in a pass of their own, as
/// before (for comparing the two).
fn score_ride() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VELOX_SCORE_RIDE").map_or(true, |v| v != "0"))
}

/// Whether a scoring prompt may resume from state another request left (`VELOX_SCORE_REUSE=1`).
/// Off by default: a token's state depends on the width of the pass that computed it (other kernels,
/// other rounding), and an answer read off one distribution turns on that. Resuming 33 shared tokens
/// from a 62-token prompt instead of a 208-token one took an option from 0.99 to 0.04 (Qwen4-35B-A3B).
fn score_reuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VELOX_SCORE_REUSE").is_ok_and(|v| v == "1"))
}

/// Whether a job's prompt starts from nothing whatever its lane or the store holds: a scoring
/// prompt, but for one that follows another of its own request and resumes where they part.
fn starts_fresh(score: Option<&Scoring>, reuse: bool) -> bool {
    score.is_some_and(|s| !s.follows) && !reuse
}

/// Whether scoring requests run on the kernels every build shares ([`Backend::on_shared_kernels`]),
/// so that every card gives the same answers. `VELOX_SCORE_KERNELS=tuned` runs them on the card's own,
/// as before: faster, but an answer near a threshold may differ between card models.
fn score_shared() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VELOX_SCORE_KERNELS").map_or(true, |v| v != "tuned"))
}

/// Tokens of the widest prompt chunk with a workspace of `max` rows. On the shared kernels it does not
/// depend on the card, whose workspace may hold 4096 or 8192: another split is another computation.
fn widest_chunk(max: usize, shared: bool) -> usize {
    if shared {
        max.min(SHARED_KERNEL_ROWS)
    } else {
        max
    }
}

/// Runs a step of a request: a scoring one on the shared kernels ([`score_shared`]).
fn on_kernels_for<B: Backend, T>(b: &B, scoring: bool, run: impl FnOnce() -> T) -> T {
    if scoring && score_shared() {
        b.on_shared_kernels(run)
    } else {
        run()
    }
}

/// Decoder layers System One scoring runs (`VELOX_SYSTEMONE_LAYERS`, early exit): the answer is read
/// off the residual stream after that many layers. Unset, 0 or the model's depth: every layer. Chat
/// requests always run every layer.
/// Fewest decoder layers a System One request may ask for (`layers`): on Qwen3.8-27B 48 layers
/// already turns answers around (2026-11-30 sweep), 52 stays close to all 64.
const MIN_SYSTEMONE_LAYERS: usize = 52;

/// Fewest decoder layers System One may score after on a model of `full` layers. Qwen4's forward
/// has no early exit (and `VELOX_SYSTEMONE_LAYERS`' prod value is Qwen3.8-27B's), so every layer.
fn min_systemone_layers(full: usize, qwen4: bool) -> usize {
    if qwen4 {
        full
    } else {
        MIN_SYSTEMONE_LAYERS
    }
}

fn systemone_layers() -> Option<usize> {
    std::env::var("VELOX_SYSTEMONE_LAYERS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .filter(|&n: &usize| n > 0)
}

/// Tokens of one scoring window, at most: the prompt's last token, then a rank branch
/// (`"<id>] "`, at most five tokens).
const SCORE_WINDOW: usize = 1 + velox_serve::systemone::MAX_BRANCH_TOKENS;

/// A sequence slot: its own KV cache and recurrent state, the keys of the tokens it holds, and
/// checkpoints of its recurrent state.
struct Lane<B: Backend> {
    session: Session<B>,
    /// Keys of the tokens the session state has consumed, in order (see `Prompt::keys`).
    keys: Vec<u32>,
    /// Device checkpoints of the lane's own state (valid while its KV holds `keys`).
    checkpoints: Vec<Checkpoint<B>>,
    /// Storage of dropped checkpoints, reused for new ones (allocating and freeing them would
    /// synchronize the device).
    spare: Vec<Checkpoint<B>>,
    zero: Checkpoint<B>,
    /// The deepest context-store entry on the prefix the current request resumed from.
    chain: Option<u64>,
    /// Draft model for speculative decoding (main lane only).
    drafter: Option<Drafter<B>>,
    /// Speculative rounds of the current request: (rounds, drafted, accepted).
    spec_stats: (usize, usize, usize),
    /// The subset of `spec_stats` whose window was a prompt-lookup draft (see `lookup_draft`).
    lookup_stats: (usize, usize, usize),
    /// Admission clock value of the lane's latest request (least recently used lanes go first).
    last_used: u64,
    /// The lane's latest request was a scoring request: its state is not worth keeping for
    /// later (see `pick_lane`, `evict_heads`).
    scored: bool,
    /// Roots the latest scoring request offered that the store takes, and their heat there.
    offered: Vec<(usize, Heat)>,
    /// The lane's state ran every layer for its first `full_upto` keys; past them it ran only the
    /// System One layers (`usize::MAX`: everything is full depth). A chat prompt resumes at most here.
    full_upto: usize,
    /// Decoder layers the state past `full_upto` ran (when there is any).
    part_depth: usize,
}

/// What the worker owns: the lanes and the activation workspaces they share.
struct Lanes<B: Backend> {
    ws: Workspace<B>,
    lanes: Vec<Lane<B>>,
    store: ContextStore<B>,
    /// DFlash drafting activations (shared by every lane's drafter).
    dw: Option<DFlashWorkspace<B>>,
    /// Batched-verify buffers, with more than one lane.
    bw: Option<BatchWorkspace<B>>,
    /// Scoring buffers (System One): `score_rows` windows per pass, at least one.
    sw: BatchWorkspace<B>,
    clock: u64,
    /// Checkpoint storage not in use, shared by the lanes (lent to the lane being admitted):
    /// prefills snapshot into it instead of allocating, which would synchronize the device. Holds
    /// the device checkpoints (see [`DEVICE_SPARE`]) not in a lane, and host ones up to its trim.
    spare: Vec<Checkpoint<B>>,
    /// Published prefix chunks of the lanes' paged attention caches.
    share: KvShare<B>,
    /// The chunk sets those caches draw from, created at startup (paged caches only).
    pool: Option<Arc<KvPool<B>>>,
    /// Bytes the expert slots hold of parked side models' memory (see [`Core::settle_room`]).
    lent_experts: usize,
    /// The spare bytes [`Core::settle_room`] last fitted the loans to.
    settled_for: usize,
    /// The next round's drafts, queued behind the last one (see [`QueuedDrafts`]).
    ahead: Option<QueuedDrafts>,
    chat_turn: ChatTurn,
}

/// Time scoring passes took while a chat request was waiting or decoding, which chat gets back before
/// the next scoring pass. Scoring prompts go first, so without it a steady stream of them kept a chat
/// prompt waiting until it stopped (3.6 s for 34 tokens), and a decoding chat got one round per pass.
/// Each side now gets at least half of the time while both have work, and a lone question still runs
/// at once.
#[derive(Default)]
struct ChatTurn {
    owed: Duration,
}

impl ChatTurn {
    /// Whether scoring prompts wait in the coming round. `chat`: a chat request has work to do.
    fn holds_scoring(&mut self, chat: bool) -> bool {
        if !chat {
            self.owed = Duration::ZERO;
        }
        !self.owed.is_zero()
    }

    /// Books a round of `took`, `scoring` of it in scoring passes, with chat work at hand.
    fn book(&mut self, took: Duration, scoring: Duration) {
        self.owed = (self.owed + scoring).saturating_sub(took.saturating_sub(scoring));
    }
}

/// Drafts a round queued for the round after it, before its own commits: the GPU then works
/// on the commits while the host picks from the drafts, instead of waiting for it. They stand if
/// that round drafts for the same lanes, positions and pending tokens.
#[derive(PartialEq)]
struct QueuedDrafts {
    /// Per window: lane, position, pending token.
    seqs: Vec<(usize, usize, u32)>,
    drafts: usize,
}

/// Device checkpoint storage kept for reuse across lanes.
const DEVICE_SPARE: usize = 2;

/// Device checkpoints (one recurrent state each, 157 MB for Qwen3.8-27B), created at startup
/// inside the memory budget and never more: the lanes' kept heads ([`DEVICE_HEADS`]) plus
/// [`DEVICE_SPARE`], each at most one per lane (`budget_memory`). A prefill snapshot finding none
/// free takes pinned host storage instead; allocating them per prefill took ~1.4 GB for seconds
/// when six fresh prompts started together.

/// Opening tag of a Qwen tool call, as the chat template writes it (see
/// `EngineConfig::force_tool_call`).
const TOOL_CALL_OPEN: &str = "<tool_call>\n";

/// The part of a partial answer that is content whatever follows: what `parse_output` returns
/// as content for every continuation. Held back: text from the first `<tool_call>` on, a trailing
/// piece of a tag, surrounding whitespace (the parser trims it) and an incomplete UTF-8
/// character. `None` once the answer has reasoning tags (reasoning is not content).
fn streamable_content(text: &str) -> Option<&str> {
    const TAGS: [&str; 3] = ["<tool_call>", "<think>", "</think>"];
    if text.contains("<think>") || text.contains("</think>") {
        return None;
    }
    let mut end = text.find(TAGS[0]).unwrap_or(text.len());
    let head = &text[..end];
    for tag in TAGS {
        // Tags are ASCII, so `end` stays on a character boundary.
        if let Some(k) = (1..tag.len()).rev().find(|&k| head.ends_with(&tag[..k])) {
            end = end.min(head.len() - k);
        }
    }
    Some(text[..end].trim_end_matches('\u{FFFD}').trim())
}

/// The answer as `parse_output` should read it. A thinking answer opens inside its think block
/// (the generation prompt ends with `<think>`), so one cut off before `</think>` (max_tokens)
/// is all reasoning; read as is, that reasoning would come back as the content.
fn closed_reasoning(text: &str, thinking: bool) -> std::borrow::Cow<'_, str> {
    if thinking && !text.contains("</think>") {
        format!("{text}</think>").into()
    } else {
        text.into()
    }
}

/// Lanes whose chain head stays in device memory (the most recently admitted); other heads move
/// to the context store, from where their next request restores them (~5 ms over PCIe).
const DEVICE_HEADS: usize = 2;

/// Checkpoint storage kept for reuse per lane beyond the live checkpoints.
const MAX_SPARE: usize = 4;

/// Prompt tokens per mixed step (see `batch_round`): `VELOX_MIXED_CHUNK`, default a whole
/// workspace chunk (mixed steps run eagerly: short ones pay launch overhead, measured worse at
/// 256 and 512).
fn mixed_chunk() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VELOX_MIXED_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| n > 0)
            .unwrap_or(usize::MAX)
    })
}

/// What rows add to a batched verify round (see [`spec::batch_drafts`]). RTX 5090,
/// Qwen4-35B-A3B. `VELOX_BATCH_COST=row,live,keep` overrides it.
fn batch_cost() -> spec::RowCost {
    static V: std::sync::OnceLock<spec::RowCost> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let set: Vec<f32> = std::env::var("VELOX_BATCH_COST")
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_default();
        match set[..] {
            [row, live, keep] => spec::RowCost { row, live, keep },
            _ => spec::RowCost { row: 1.0 / 64.0, live: 1.0 / 64.0, keep: 0.1 },
        }
    })
}

/// Whether a request decoding alone queues its next drafts ahead (see `dflash_round`);
/// `VELOX_SINGLE_AHEAD=0`: every step waits for the one before (A/B).
fn single_ahead() -> bool {
    static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("VELOX_SINGLE_AHEAD").map_or(true, |v| v != "0"))
}

/// `VELOX_SOLO_DRAFT=1`: batch rounds draft lane by lane (A/B against batched proposals).
fn solo_draft() -> bool {
    static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("VELOX_SOLO_DRAFT").is_ok_and(|v| v == "1"))
}

/// Shortest suffix match (in tokens, the pending one included) for which a DFlash request's round
/// verifies a continuation copied from its own context instead of DFlash drafts
/// (`VELOX_LOOKUP_MIN`; 0 turns lookup drafting off). Agent loops re-emit tool-call JSON, URLs and
/// element names that are already in the prompt; on recorded CUA sessions a match of 12+ tokens
/// accepted ~7.7 tokens per round, where DFlash averaged ~2.
fn lookup_min() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VELOX_LOOKUP_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(12)
    })
}

/// Longest suffix match `lookup_draft` measures (a full match ends the scan).
const LOOKUP_MAX_MATCH: usize = 16;

/// Prompt-lookup draft: the continuation, after the most recent earlier occurrence, of the longest
/// suffix of `keys ++ [pending]` (at most `LOOKUP_MAX_MATCH` tokens) that also occurs earlier, if
/// that suffix has at least `min_match` tokens. Up to `max` tokens, stopping at the first that is
/// no text token (image keys carry bit 31; ids past `vocab`). The continuation may run into the
/// suffix itself (repeating text).
fn lookup_draft(
    keys: &[u32],
    pending: u32,
    min_match: usize,
    max: usize,
    vocab: usize,
) -> Option<Vec<u32>> {
    let len = keys.len() + 1;
    let at = |i: usize| if i == keys.len() { pending } else { keys[i] };
    let (mut best, mut from) = (0usize, 0usize);
    for j in (0..keys.len()).rev() {
        if keys[j] != pending {
            continue;
        }
        let mut n = 1;
        while n < LOOKUP_MAX_MATCH && n <= j && keys[j - n] == at(len - 1 - n) {
            n += 1;
        }
        if n > best {
            (best, from) = (n, j + 1);
            if n == LOOKUP_MAX_MATCH {
                break;
            }
        }
    }
    if min_match == 0 || best < min_match {
        return None;
    }
    let out: Vec<u32> = (from..len)
        .map(at)
        .take_while(|&t| (t as usize) < vocab)
        .take(max)
        .collect();
    (!out.is_empty()).then_some(out)
}

/// Where a prompt is cut, in order, and whether the state there is saved. `positions` are its
/// checkpoint positions: the deepest is always saved (the lane's head), `anchors` (what other
/// conversations share) and `tail` (the prompt's end) unless the store has them (`held`), the rest
/// only with `every`. A cut changes the rounding of the rows after it, so the cuts must not depend
/// on `held`: a chat asked again would otherwise get another answer than the first time.
fn prompt_cuts(
    positions: &[usize],
    anchors: &[usize],
    tail: Option<usize>,
    every: bool,
    held: impl Fn(usize) -> bool,
) -> Vec<(usize, bool)> {
    let deepest = positions.last();
    positions
        .iter()
        .filter(|&pos| every || Some(pos) == deepest || anchors.contains(pos))
        .map(|pos| (*pos, every || Some(pos) == deepest || !held(*pos)))
        .chain(tail.map(|pos| (pos, !held(pos))))
        .collect()
}

/// Below this much shared prefix a request counts as unrelated to a lane.
const MIN_REUSE: usize = 64;

/// A lane's chain head shorter than this is not worth storing when another request takes the
/// lane (prefilling it again costs about as much as the copies).
const MIN_CAPTURE: usize = 1024;

/// A chat resumes from saved state only where that covers at least this many tokens. Resuming feeds fewer
/// rows at once, which rounds differently, so a short chat asked again would get another answer. Costs such
/// a chat 10 to 25 ms to its first token on an RTX 5090.
const MIN_RESUME: usize = 512;

/// Tokens a context-store entry must cover beyond the lane's own best restore point to be used
/// instead (its state and KV come over PCIe).
const STORE_GAIN: usize = 128;

/// Tokens a disk record must cover beyond every resident source to be read back.
const DISK_GAIN: usize = 1024;

/// Paged caches: rows past a new prompt a lane keeps backed (room for its output) before the rest
/// is returned. Without the trim every lane keeps its longest prompt ever backed, and on a 32 GB
/// card six lanes near capacity push VRAM into WDDM's system-memory spill (decode 3x slower).
const KV_TRIM_SLACK: usize = 4096;

/// Device memory a budget keeps back for kernel scratch that grows after warm-up (grow-only
/// buffers sized by the largest call so far; a 6-way stress run went ~0.2 GB past warm-up).
const SCRATCH_RESERVE: usize = 256 << 20;

/// Of [`SCRATCH_RESERVE`], allocated before serving: under WSL a 40 MiB growth on a request took
/// 8 s once the device was nearly full.
const SCRATCH_AHEAD: usize = 128 << 20;

/// Also of [`SCRATCH_RESERVE`]: kept free for buffers that live for part of a request (the vision
/// tower of one image, a scoring pass).
const BUFFERS_AHEAD: usize = 64 << 20;

/// Rows of the prefill workspace's wide buffers kept mapped for decode and short prompts
/// (`VELOX_ELASTIC_HEAD_ROWS`, default 512); rows past them borrow the expert slots' tail for
/// wide steps. `VELOX_ELASTIC_WS=0`: whole buffers, as before.
pub fn elastic_head_rows() -> usize {
    if std::env::var("VELOX_ELASTIC_WS").is_ok_and(|v| v == "0") {
        return 0;
    }
    std::env::var("VELOX_ELASTIC_HEAD_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512)
}

/// Prompt length of [`Core::warm_long`]'s short pass: short enough that a model with sparse
/// attention (Qwen4's QSA) still attends densely.
const WARM_SHORT: usize = 64;

/// Drafts a DSpine2 lane verifying with others keeps when its confidence cut leaves this many or
/// fewer (else all `DSPINE2_DRAFTS`).
const DSPINE2_BATCH_SHORT: usize = 3;

/// Prefill snapshots by storage: a device checkpoint, a pinned state the store had ready, or
/// one pinned on the request path (logged with device memory).
static SNAPS_DEVICE: AtomicUsize = AtomicUsize::new(0);
static SNAPS_HOST: AtomicUsize = AtomicUsize::new(0);
static SNAPS_PINNED: AtomicUsize = AtomicUsize::new(0);

/// How often the engine logs device memory (free, attention pool, graphs).
const MEM_LOG_EVERY: std::time::Duration = std::time::Duration::from_secs(300);

pub struct QwenEngine<B: Backend> {
    core: Arc<Core<B>>,
    queue: Arc<JobQueue>,
    worker: Option<JoinHandle<()>>,
    /// Device-memory gauges, measured off the worker (see `Core::sample_memory`).
    sampler: Option<JoinHandle<()>>,
    /// Recent scoring answers (see `ScoreCache`).
    results: ScoreCache,
}

/// An image-text model served next to the chat model (System One `prefilter`'s coarse
/// stage): FG-CLIP 2 and its tokenizer. It runs on the engine worker between forward calls, in
/// the chat model's workspace memory.
pub struct Clip<B: Backend> {
    /// Written only to park it, by the worker.
    model: RwLock<FgClip2<B>>,
    tokenizer: ClipTokenizer,
    last_use: Mutex<Instant>,
}

impl<B: Backend> Clip<B> {
    pub fn new(model: FgClip2<B>, tokenizer: ClipTokenizer) -> Self {
        Self { model: RwLock::new(model), tokenizer, last_use: Mutex::new(Instant::now()) }
    }
}

/// A reranker served next to the chat model (System One rank and each_image noul judging):
/// Qwen3-VL-Reranker, its tokenizer and its name. Like [`Multimodal`], it runs on the engine worker
/// between forward calls, in the chat model's workspace memory.
pub struct Reranker<B: Backend> {
    /// Behind a lock so the worker can park it ([`Qwen3VlRerank::park`]) when idle.
    pub model: Mutex<Qwen3VlRerank<B>>,
    pub tokenizer: RerankTokenizer,
    pub id: String,
    /// When it last scored (see [`side_park_idle`]).
    last_use: Mutex<Instant>,
}

impl<B: Backend> Reranker<B> {
    pub fn new(model: Qwen3VlRerank<B>, tokenizer: RerankTokenizer, id: String) -> Self {
        Self { model: Mutex::new(model), tokenizer, id, last_use: Mutex::new(Instant::now()) }
    }
}

/// `VELOX_SIDE_PARK_IDLE_S` (default 900, 15 minutes; 0: never): how long a side model (every
/// model but the chat model and its drafter) stays in device memory unused. All of them start
/// there, so the chat model's memory is sized with every one resident; then an unused one moves
/// to system RAM, the chat model borrows its room ([`Core::settle_room`]), and its next request
/// brings it back.
pub fn side_park_idle() -> Option<Duration> {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let s = *N.get_or_init(|| env_count_or("VELOX_SIDE_PARK_IDLE_S", 900) as u64);
    (s > 0).then(|| Duration::from_secs(s))
}

/// Logs and reports a side model's return to device memory; whether it came. One that did not still runs,
/// reading its weights from system RAM.
pub(crate) fn back(id: &str, (since, change): (Instant, Change), r: Result<u64, CoreError>) -> bool {
    match &r {
        Ok(n) => {
            eprintln!(
                "[side] {id} back in device memory ({:.2} GB) in {:.1} ms",
                *n as f64 / 1e9,
                since.elapsed().as_secs_f64() * 1e3
            );
            residency::reloaded(id, *n, change);
        }
        Err(e) => eprintln!("[side] {id} stays in system RAM: {e}"),
    }
    r.is_ok()
}

/// When a side model's move begins (see [`back`]).
pub(crate) fn moving() -> (Instant, Change) {
    (Instant::now(), residency::change())
}

/// Models served next to the chat model ([`QwenEngine::with_side_models`]).
pub struct SideModels<B: Backend> {
    /// Orders images for System One and embeds them for `/v1/embeddings` (before `wemm` does).
    pub clip: Option<Clip<B>>,
    pub rerank: Option<Reranker<B>>,
    /// The text-only reranker (Qwen3-Reranker, `--text-rerank-artifact`): judges System One's
    /// text score questions that ask for `"judge": "rerank"`.
    pub text_rerank: Option<Reranker<B>>,
    pub wemm: Option<Multimodal<B>>,
    /// Matches before / after photos (`/v1/image-match`).
    pub matcher: Option<Matcher<B>>,
    /// SAM 3.1's point path (`--sam3-artifact`): the aimed object's outline on
    /// `POST /segment_measure`. Its weights stay on the device (~0.3 GB); a run's ~0.43 GB of
    /// activations come from the memory pool and go back to it.
    pub sam3: Option<Sam3<B>>,
}

/// SAM 3.1 and when it last ran (see [`side_park_idle`]).
struct Segmenter<B: Backend> {
    model: Mutex<Sam3<B>>,
    last_use: Mutex<Instant>,
}

/// An image and a point for the worker to outline with [`Sam3`].
struct Sam3Call {
    rgb: Vec<u8>,
    w: usize,
    h: usize,
    point: (f32, f32),
    reply: mpsc::Sender<Result<Value, CoreError>>,
}

/// Pairs for the worker to score with [`Reranker`]: token ids and each pair's images (indexes
/// into `images`, each distinct image once, so the model encodes it once).
struct RerankCall {
    /// The text reranker's pairs (else the VL reranker's).
    text: bool,
    pairs: Vec<(Vec<u32>, Vec<usize>)>,
    images: Arc<Vec<ImagePatches>>,
    reply: mpsc::Sender<Result<Vec<f32>, CoreError>>,
}

/// Tokens the HTTP side hands the worker per [`RerankCall`] at most (whole groups; a group
/// larger than this goes alone): chat requests keep running between calls.
const RERANK_CALL_TOKENS: usize = 32768;

/// Text and images for the worker to embed with [`Clip`]; the answer is the text embedding and
/// the image embeddings in order.
struct ClipCall {
    /// Token ids per query.
    ids: Vec<Vec<u32>>,
    images: Vec<ClipPatches>,
    /// Text embeddings per query, image embeddings.
    reply: mpsc::Sender<Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), CoreError>>,
}

/// The model and request handling shared by the HTTP threads and the worker.
struct Core<B: Backend> {
    b: B,
    model: Qwen35Text<B>,
    vision: Option<Qwen35Vision<B>>,
    /// Chat images are resized on the device (see [`resizes_on_device`]).
    device_resize: bool,
    /// Vision embeddings of recent scoring-window images (see [`WindowImageCache`]).
    window_images: Mutex<WindowImageCache<B::Buffer>>,
    /// DFlash2 block drafter weights, when loaded.
    dflash: Option<DFlashModel<B>>,
    /// Every lane drafts with DSpine2 (`EngineConfig::dspine2`).
    dspine2: bool,
    clip: Option<Clip<B>>,
    wemm: Option<Multimodal<B>>,
    matcher: Option<Matcher<B>>,
    rerank: Option<Reranker<B>>,
    text_rerank: Option<Reranker<B>>,
    sam3: Option<Segmenter<B>>,
    fe: Frontend,
    cfg: EngineConfig,
    special: SpecialTokens,
    /// Rows of one scoring pass: the longest window `score_plan` hands `score_windows`.
    score_cap: usize,
    /// Rows of one Qwen4 scoring pass: it runs in the prefill workspace, not `score_cap`'s.
    score_pass_max: usize,
    /// Decoder layers of a System One scoring pass (see [`systemone_layers`]); `None`: all.
    score_layers: Option<usize>,
    /// What `GET /metrics` reports of memory and the cache tiers, published by the worker.
    gauges: Gauges,
    /// The worker's reservations and load as the HTTP threads read them.
    slots: SlotBoard,
}

/// What the worker publishes of its slot reservations (it owns the table, see `slots`) and of
/// its load, for the HTTP threads.
#[derive(Default)]
struct SlotBoard {
    status: Mutex<SlotStatus>,
    holds: AtomicU64,
    queue: AtomicU64,
    busy: AtomicU64,
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Device memory and context-cache figures the worker publishes (it owns the store) for the
/// HTTP threads to render. Each is a plain snapshot; the counters only grow.
#[derive(Default)]
struct Gauges {
    device_used: AtomicU64,
    device_total: AtomicU64,
    host_used: AtomicU64,
    host_budget: AtomicU64,
    host_entries: AtomicU64,
    host_pool: AtomicU64,
    host_pinned_outside: AtomicU64,
    /// Driver allocations for kernel scratch on the engine's thread ([`Backend::scratch_growth`]).
    scratch_allocations: AtomicU64,
    /// Whether there is a disk tier (the disk figures stay unrendered without one).
    disk: AtomicBool,
    disk_used: AtomicU64,
    disk_budget: AtomicU64,
    disk_records: AtomicU64,
    disk_reads: AtomicU64,
    disk_read_bytes: AtomicU64,
    disk_read_tokens: AtomicU64,
    disk_writes: AtomicU64,
    disk_written_bytes: AtomicU64,
    disk_pages: AtomicU64,
    disk_root_writes: AtomicU64,
    disk_shared_bytes: AtomicU64,
}

/// How often a busy worker refreshes [`Gauges`]; an idle one does before it waits.
const GAUGES_EVERY: std::time::Duration = std::time::Duration::from_secs(1);

struct SpecialTokens {
    im_start: Option<u32>,
    vision_start: Option<u32>,
    image_pad: Option<u32>,
    /// `<tool_call>`: what a [`Preamble`] request commits in place of a stop or an overlong
    /// sentence.
    tool_call: Option<u32>,
    /// `</think>`: what a thinking [`Preamble`] request commits in place of a stop or the token
    /// past its reasoning budget.
    think_close: Option<u32>,
}

fn core(e: CoreError) -> ApiError {
    ApiError {
        status: 500,
        kind: "server_error",
        code: "engine_error",
        message: e.to_string(),
    }
}

/// Keeps at most `max` host checkpoints in `spare` and every device one: device checkpoints
/// are a fixed set (see [`DEVICE_SPARE`]), so dropping one would only shrink it.
fn trim_spare<B: Backend>(spare: &mut Vec<Checkpoint<B>>, max: usize) {
    let mut host = 0;
    spare.retain(|c| {
        if !c.on_host() {
            return true;
        }
        host += 1;
        host <= max
    });
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn is_image_part(p: &Value) -> bool {
    p.get("image_url").is_some() || p.get("type").and_then(Value::as_str) == Some("image_url")
}

/// A request turned into chat-template input exactly as ninfer builds it, so both engines render
/// identical prompts for the same request:
/// - messages become `{role, content}`: text-only content is one string (parts joined without a
///   separator); content with images stays a list of `{type: text, text}` / `{type: image}` in
///   order; non-empty `reasoning_content`, `tool_calls` (`{id, type, function: {name, arguments}}`
///   with arguments parsed, `{}` when empty) and `tool_call_id` are kept; `name` is dropped;
/// - each tool is rebuilt as `{type: function, function: {name, parameters, strict,
///   description}}` with `parameters` defaulting to an empty object schema and `strict` to false.
pub struct Normalized {
    pub messages: Value,
    pub tools: Option<Value>,
    /// Image URLs in prompt order.
    pub images: Vec<String>,
}

pub fn normalize_request(req: &Value) -> Result<Normalized, ApiError> {
    let src = req
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| ApiError::invalid("messages must be an array"))?;
    let mut messages = Vec::with_capacity(src.len());
    let mut images = Vec::new();
    for m in src {
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::invalid("message without a role"))?;
        let mut out = serde_json::Map::new();
        out.insert("role".into(), role.into());
        let content = match m.get("content") {
            None | Some(Value::Null) => Value::String(String::new()),
            Some(Value::String(s)) => Value::String(s.clone()),
            Some(Value::Array(parts)) if parts.iter().any(is_image_part) => {
                let mut items = Vec::new();
                for p in parts {
                    if is_image_part(p) {
                        let url = p
                            .pointer("/image_url/url")
                            .or_else(|| p.get("image_url"))
                            .and_then(Value::as_str);
                        images.push(
                            url.ok_or_else(|| ApiError::invalid("image_url part without a url"))?
                                .to_string(),
                        );
                        items.push(json!({"type": "image"}));
                    } else if let Some(t) = p.get("text").and_then(Value::as_str) {
                        items.push(json!({"type": "text", "text": t}));
                    }
                }
                Value::Array(items)
            }
            Some(Value::Array(parts)) => Value::String(
                parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .collect(),
            ),
            // Named by type only: the server logs error messages, and the value is request data.
            Some(other) => {
                let kind = match other {
                    Value::Bool(_) => "a boolean",
                    Value::Number(_) => "a number",
                    _ => "an object",
                };
                return Err(ApiError::invalid(format!(
                    "message content must be a string or an array of parts, not {kind}"
                )));
            }
        };
        out.insert("content".into(), content);
        let reasoning = m
            .get("reasoning_content")
            .or_else(|| m.get("reasoning"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if !reasoning.is_empty() {
            out.insert("reasoning_content".into(), reasoning.into());
        }
        if let Some(calls) = m
            .get("tool_calls")
            .and_then(Value::as_array)
            .filter(|c| !c.is_empty())
        {
            let calls: Vec<Value> = calls
                .iter()
                .map(|c| {
                    let f = c.get("function").unwrap_or(c);
                    let args = match f.get("arguments") {
                        Some(Value::String(s)) if s.trim().is_empty() => json!({}),
                        Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone())),
                        Some(Value::Null) | None => json!({}),
                        Some(v) => v.clone(),
                    };
                    json!({"id": c.get("id").cloned().unwrap_or_else(|| "".into()), "type": "function",
                           "function": {"name": f.get("name").cloned().unwrap_or_else(|| "".into()), "arguments": args}})
                })
                .collect();
            out.insert("tool_calls".into(), Value::Array(calls));
        }
        if let Some(id) = m
            .get("tool_call_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            out.insert("tool_call_id".into(), id.into());
        }
        messages.push(Value::Object(out));
    }
    let tools = match req.get("tools").and_then(Value::as_array) {
        Some(list) if !list.is_empty() => Some(Value::Array(
            list.iter()
                .map(|t| {
                    let f = t.get("function").unwrap_or(t);
                    let mut function = serde_json::Map::new();
                    function.insert(
                        "name".into(),
                        f.get("name").cloned().unwrap_or_else(|| "".into()),
                    );
                    let params = f
                        .get("parameters")
                        .filter(|p| !p.is_null())
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                    function.insert("parameters".into(), params);
                    function.insert(
                        "strict".into(),
                        f.get("strict")
                            .and_then(Value::as_bool)
                            .unwrap_or(false)
                            .into(),
                    );
                    if let Some(d) = f
                        .get("description")
                        .and_then(Value::as_str)
                        .filter(|d| !d.is_empty())
                    {
                        function.insert("description".into(), d.into());
                    }
                    json!({"type": "function", "function": function})
                })
                .collect(),
        )),
        _ => None,
    };
    Ok(Normalized {
        messages: Value::Array(messages),
        tools,
        images,
    })
}

fn single_token(fe: &Frontend, text: &str) -> Option<u32> {
    fe.encode(text).ok().filter(|v| v.len() == 1).map(|v| v[0])
}

/// A prepared request waiting for (or holding) a lane.
struct Job {
    p: Prompt,
    images: Vec<Picture>,
    sampler: Sampler,
    max_tokens: usize,
    /// Send the output tokens as each round commits them (`Reply::Tokens`), not only at the end.
    stream: bool,
    reply: mpsc::Sender<Reply>,
    /// Alive while the calling thread waits for the answer; `None`: always run to the end.
    caller: Option<std::sync::Weak<()>>,
    queued: Instant,
    /// A scoring request: nothing is generated (see [`Scoring`]).
    score: Option<Scoring>,
    /// A tool request that may write a sentence before its call (see [`Preamble`]).
    preamble: Option<Preamble>,
    /// XML tool calls: each function's required parameters in schema order (see [`ParamOrder`]).
    param_order: Option<std::sync::Arc<ParamOrder>>,
    /// The request's `slot_token`: while it holds a lane, the request runs there first.
    slot: Option<String>,
}

impl Job {
    /// The caller stopped waiting (its client disconnected): nobody reads the answer.
    fn abandoned(&self) -> bool {
        self.caller.as_ref().is_some_and(|c| c.strong_count() == 0)
    }
}

/// The answer channel of a reserve call.
type SlotReply = mpsc::Sender<Result<SlotGrant, SlotError>>;

/// A reserved-slot call for the worker, which owns the reservation table.
enum SlotCall {
    Reserve {
        token: String,
        duration: Duration,
        wait: Duration,
        reply: SlotReply,
    },
    Release {
        token: String,
        reply: mpsc::Sender<bool>,
    },
}

/// What the HTTP threads hand the worker (a job is moved once per request; not worth a box).
#[allow(clippy::large_enum_variant)]
enum Msg {
    Job(Job),
    Slot(SlotCall),
    Clip(ClipCall),
    Wemm(WemmCall),
    Match(MatchCall),
    Rerank(RerankCall),
    Sam3(Sam3Call),
}

/// Request field `tool_preamble`: a request offering tools may write a short text before its
/// call (the agent shows it while the call is still being written), and still always calls.
/// Until the call opens, a stop or the token past `max` is replaced by `open`; decoding goes on
/// inside the call from there. `tool_preamble: 0` amounts to the forced call, `true` to
/// [`DEFAULT_PREAMBLE_TOKENS`].
///
/// A THINKING request offering tools is steered the same way, after its reasoning: the prompt
/// ends in `<think>`, so a prompt ending in `<tool_call>` (the plain forced call) would put the
/// call inside the think block and the model would never reason — every tool request with
/// `reasoning_effort: low` came back as a bare call. With `think` set, the reasoning runs first
/// (a stop or the token past its budget becomes `</think>`), and `max` then counts from there.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Preamble {
    /// The `<tool_call>` token.
    open: u32,
    /// Preamble tokens allowed before the call is forced (after the reasoning, when thinking).
    max: usize,
    /// A thinking request's reasoning phase, which comes before the preamble.
    think: Option<Think>,
}

/// The reasoning phase of a thinking [`Preamble`] request.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Think {
    /// The `</think>` token.
    close: u32,
    /// Reasoning tokens allowed before `</think>` is forced (`thinking_budget_tokens`).
    max: usize,
}

/// `tool_preamble: true`: room for the one-sentence account an agent asks for (~25 words).
const DEFAULT_PREAMBLE_TOKENS: usize = 64;

/// Reserved-slot priority for outsiders with large images. Encoding such an image (and its
/// prefill) runs on the worker as one block that cannot be interrupted: 1-5 s for a ~4900-patch
/// screenshot, during which a holder's request that arrives can only wait (measured: a 30-token
/// holder answer taking 5 s). So while holds are live and a holder request was seen within
/// [`HOLDER_RECENT`], an outsider whose images exceed [`LARGE_IMAGE_PATCHES`] waits for a quiet
/// window — but never longer than [`OUTSIDER_MAX_DEFER`] past its arrival, so outsiders are
/// delayed, not starved. Text-only and small-image outsiders are admitted as before.
const LARGE_IMAGE_PATCHES: usize = 2048;
const HOLDER_RECENT: std::time::Duration = std::time::Duration::from_secs(4);
const OUTSIDER_MAX_DEFER: std::time::Duration = std::time::Duration::from_secs(10);

/// Patches of all images in a job (the vision encoder's work).
fn image_patches(job: &Job) -> usize {
    job.images.iter().map(|i| i.grid_h * i.grid_w).sum()
}

impl Preamble {
    /// The token a request commits in place of `t`, with `out` committed so far, the call
    /// `opened` or not, and `thought`: how many of `out` the reasoning took up to and including
    /// its `</think>`, once it has closed.
    fn steer(&self, t: u32, eos: bool, out: usize, opened: bool, thought: Option<usize>) -> u32 {
        if opened {
            return t;
        }
        if let (Some(think), None) = (self.think, thought) {
            // Still reasoning: only its own close or the call itself pass unchanged.
            return if t != think.close && t != self.open && (eos || out >= think.max) {
                think.close
            } else {
                t
            };
        }
        let since = out - thought.unwrap_or(0);
        if t != self.open && (eos || since >= self.max) {
            self.open
        } else {
            t
        }
    }
}

/// Parameter order inside Qwen XML tool calls (`<function=F>` `<parameter=P>` ...): once the model
/// opens a parameter, its name is the first of F's required parameters (schema order) not yet
/// written. Qwen4 otherwise picks its own order (`at` before `visible` / `type` in a click), so
/// a schema that asks for a judgement before the coordinates got the coordinates first. Only
/// Qwen4 requests are steered: Qwen3.8 writes the same XML, but a forced name there carried the
/// value the model had planned for another parameter (see the `param_order` field's setup).
#[derive(Debug, Default)]
struct ParamOrder {
    /// (function name, [(parameter, its token ids after `<parameter=`, closing `>` included)]).
    fns: Vec<(String, Vec<(String, Vec<u32>)>)>,
}

impl ParamOrder {
    /// From the request's tools: each function's required parameters in the order `properties`
    /// declares them (every property when `required` is absent). Functions with one parameter
    /// have no order to keep and are left out.
    fn from_tools(fe: &Frontend, tools: Option<&Value>) -> Option<Self> {
        let open = fe.encode(PARAM_OPEN).ok()?;
        let mut fns = Vec::new();
        for t in tools?.as_array()? {
            let f = t.get("function").unwrap_or(t);
            let Some(name) = f.get("name").and_then(Value::as_str) else {
                continue;
            };
            let params = f.get("parameters");
            let props: Vec<&str> = params
                .and_then(|p| p.get("properties"))
                .and_then(Value::as_object)
                .map(|m| m.keys().map(String::as_str).collect())
                .unwrap_or_default();
            let required: Vec<&str> = match params
                .and_then(|p| p.get("required"))
                .and_then(Value::as_array)
            {
                // In declaration order: `required` may list them in any order.
                Some(r) => props
                    .iter()
                    .copied()
                    .filter(|p| r.iter().any(|x| x.as_str() == Some(p)))
                    .collect(),
                None => props.clone(),
            };
            let mut names = Vec::new();
            for p in required {
                // The name's ids as the tokenizer splits it after the tag, AND the `>` that closes
                // it. Forcing the name alone left the model free to keep writing it: on
                // qwen3.8-27b a zoom_in(target, at) call that meant `at` came back as
                // `target_rect` or `target name="at"`, so `at` never appeared (autoplay runs
                // mxnffrq5-4llwfs, mxnf35xj-sq43gp: "zoom_in() named no target").
                let full = fe.encode(&format!("{PARAM_OPEN}{p}>")).ok()?;
                let ids = match full.strip_prefix(open.as_slice()) {
                    Some(rest) if !rest.is_empty() => rest.to_vec(),
                    _ => {
                        let mut ids = fe.encode(p).ok()?;
                        ids.extend(fe.encode(">").ok()?);
                        ids
                    }
                };
                names.push((p.to_string(), ids));
            }
            if names.len() > 1 {
                fns.push((name.to_string(), names));
            }
        }
        (!fns.is_empty()).then_some(ParamOrder { fns })
    }
}

const PARAM_OPEN: &str = "<parameter=";

/// A request's progress through its XML tool calls (see [`ParamOrder`]).
#[derive(Debug, Default)]
struct ParamState {
    /// Decoded output since the last tag that mattered (bounded).
    tail: String,
    /// The open call's function (index into `ParamOrder::fns`).
    func: Option<usize>,
    /// Parameters the open call has written.
    written: Vec<String>,
    /// Inside `<parameter=`...`>`: the name so far.
    naming: Option<String>,
    /// Name tokens still to commit.
    queue: std::collections::VecDeque<u32>,
}

impl ParamState {
    /// The token to commit in place of `t`.
    fn steer(&self, t: u32) -> u32 {
        self.queue.front().copied().unwrap_or(t)
    }

    /// Follows committed token `t` (decoded as `text`).
    fn observe(&mut self, order: &ParamOrder, t: u32, text: &str) {
        if self.queue.front() == Some(&t) {
            self.queue.pop_front();
        }
        if let Some(n) = self.naming.as_mut() {
            match text.find('>') {
                Some(i) => {
                    n.push_str(&text[..i]);
                    let name = n.trim().to_string();
                    self.written.push(name);
                    self.naming = None;
                    self.tail.clear();
                    self.tail.push_str(&text[i + 1..]);
                }
                None => n.push_str(text),
            }
            return;
        }
        self.tail.push_str(text);
        if let Some(i) = self.tail.rfind("<function=") {
            if let Some(j) = self.tail[i..].find('>') {
                let name = self.tail[i + "<function=".len()..i + j].trim().to_string();
                self.func = order.fns.iter().position(|(f, _)| *f == name);
                self.written.clear();
                self.tail = self.tail[i + j + 1..].to_string();
            }
        }
        if self.tail.contains("</function>") || self.tail.contains("</tool_call>") {
            self.func = None;
            self.written.clear();
            self.tail.clear();
            return;
        }
        if self.tail.ends_with(PARAM_OPEN) {
            self.tail.clear();
            self.naming = Some(String::new());
            if let Some(f) = self.func {
                let next = order.fns[f]
                    .1
                    .iter()
                    .find(|(p, _)| !self.written.iter().any(|w| w == p));
                if let Some((_, ids)) = next {
                    self.queue = ids.iter().copied().collect();
                }
            }
        } else if self.tail.len() > 256 {
            let cut = self.tail.len() - 64;
            let cut = (cut..self.tail.len())
                .find(|&c| self.tail.is_char_boundary(c))
                .unwrap_or(self.tail.len());
            self.tail.drain(..cut);
        }
    }
}

/// What decides how a request offering tools reaches its call (see [`tool_steering`]).
#[derive(Clone, Copy, Debug)]
struct ToolRequest {
    offers_tools: bool,
    /// The answer opens with reasoning (`chat_template_kwargs.enable_thinking`).
    thinking: bool,
    /// `--force-tool-call on`.
    force: bool,
    /// The request's `tool_preamble` (see [`preamble_tokens`]).
    preamble: Option<usize>,
    /// The request's `thinking_budget_tokens` (see [`thinking_budget`]).
    budget: Option<usize>,
}

/// How a request offering tools is held to its call: the [`Preamble`] steering it, and whether
/// the prompt ends in `<tool_call>` instead (the plain forced call).
///
/// - A `tool_preamble` request writes its text first and is steered into the call; it overrides
///   the server's forced call.
/// - A thinking request that would be held to a call (forced, or a preamble) reasons first and is
///   steered after it — never forced at the prompt's end, which is inside the think block. Should
///   the tokenizer lack `</think>` or `<tool_call>` as single tokens, it is left unsteered: a
///   call it may skip beats reasoning it cannot do.
/// - Otherwise the server's `--force-tool-call` ends the prompt in the tag.
fn tool_steering(special: &SpecialTokens, r: ToolRequest) -> (Option<Preamble>, bool) {
    if !r.offers_tools {
        return (None, false);
    }
    if r.thinking {
        if !(r.force || r.preamble.is_some()) {
            return (None, false);
        }
        let steer = match (special.tool_call, special.think_close) {
            (Some(open), Some(close)) => Some(Preamble {
                open,
                max: r.preamble.unwrap_or(0),
                think: Some(Think {
                    close,
                    max: r.budget.unwrap_or(usize::MAX),
                }),
            }),
            _ => None,
        };
        return (steer, false);
    }
    let steer = match (special.tool_call, r.preamble) {
        (Some(open), Some(max)) => Some(Preamble {
            open,
            max,
            think: None,
        }),
        _ => None,
    };
    let forced = r.force && steer.is_none();
    (steer, forced)
}

/// The request's `thinking_budget_tokens` (set by llm-inference-daemon from `reasoning_effort`):
/// the reasoning tokens a thinking tool request may spend before `</think>` is forced.
fn thinking_budget(req: &Value) -> Option<usize> {
    req.get("thinking_budget_tokens")?
        .as_u64()
        .map(|n| n as usize)
}

/// The request's `tool_preamble` (see [`Preamble`]): `Some(max)` for a number or `true`.
/// Whether the request's OpenAI `tool_choice` demands a call: `"required"`, or an object naming a
/// function. Either forces the opening tag like `--force-tool-call` (a thinking request still
/// thinks first, and `tool_preamble` still overrides it).
fn tool_choice_forces(req: &Value) -> bool {
    match req.get("tool_choice") {
        Some(Value::String(s)) => s == "required",
        Some(Value::Object(o)) => o.get("type").and_then(Value::as_str) == Some("function"),
        _ => false,
    }
}

fn preamble_tokens(req: &Value) -> Option<usize> {
    match req.get("tool_preamble")? {
        Value::Bool(true) => Some(DEFAULT_PREAMBLE_TOKENS),
        v => v.as_u64().map(|n| n as usize),
    }
}

/// Where the prompts of image questions `g` part, at the latest where one of their images starts
/// (`prompts`: each one's keys and its image's start).
fn image_fork(prompts: &[(&[u32], usize)], g: &[usize]) -> usize {
    g.iter()
        .map(|&i| common_prefix(prompts[g[0]].0, prompts[i].0).min(prompts[i].1))
        .min()
        .unwrap_or(0)
}

/// What a Qwen4 pass costs besides its rows, in rows: its launches (RTX 5090: about 22 ms, and
/// 34 us a row).
const PASS_ROWS: usize = 650;

/// Splits windows of `lens` rows (longest first) into passes of at most `cap` rows, each window
/// padded to its pass's longest: how many windows each pass takes, and what they cost in rows.
fn window_passes(cap: usize, lens: &[usize]) -> (Vec<usize>, usize) {
    let (mut passes, mut cost, mut rest) = (Vec::new(), 0, lens);
    while let Some(&longest) = rest.first() {
        // Two more rows a window: its n-gram context in the PLE lookup.
        let k = (cap / (longest + 2)).clamp(1, rest.len());
        passes.push(k);
        cost += PASS_ROWS + k * longest;
        rest = &rest[k..];
    }
    (passes, cost)
}

/// The jobs for a request's image questions on Qwen4 (`gs`: the prompts of each question), each
/// with where its windows part from its prompt. A question on its own takes a pass for its prompt
/// and more for its windows, though a small pass costs nearly what a full one does; together the
/// questions share passes, but every window repeats what follows the prefix all of them share.
/// A question whose image comes first (choice) shares almost none, so the questions with the
/// shortest prefixes may stay on their own: the cheapest split is taken. A job per pass, so other
/// requests' steps still run between them.
fn image_jobs(
    cap: usize,
    prompts: &[(&[u32], usize)],
    gs: &[Vec<usize>],
    im_start: Option<u32>,
) -> Vec<(Vec<usize>, usize)> {
    let from = |all: &[usize], fork: usize, prompt: usize| -> (Vec<(Vec<usize>, usize)>, usize) {
        let rows = |i: usize| prompts[i].0.len() - fork;
        let mut all = all.to_vec();
        all.sort_by_key(|&i| std::cmp::Reverse(rows(i)));
        let lens: Vec<usize> = all.iter().map(|&i| rows(i)).collect();
        let (passes, cost) = window_passes(cap, &lens);
        let mut rest = &all[..];
        let mut split = Vec::with_capacity(passes.len());
        for k in passes {
            let (pass, tail) = rest.split_at(k);
            split.push((pass.to_vec(), fork));
            rest = tail;
        }
        (split, prompt + cost)
    };
    let jobs = |members: &[&Vec<usize>]| -> (Vec<(Vec<usize>, usize)>, usize) {
        let all: Vec<usize> = members.iter().flat_map(|g| g.iter().copied()).collect();
        let fork = image_fork(prompts, &all);
        let shared = from(&all, fork, PASS_ROWS + fork);
        // The turn before it is usually a checkpoint already (every request's system prompt):
        // windows from there need no prompt pass, for a few more rows each.
        let turn = im_start.and_then(|t| prompts[all[0]].0[..fork].iter().rposition(|&k| k == t));
        match turn.filter(|&t| t > 0).map(|t| from(&all, t, 0)) {
            Some(turn) if turn.1 < shared.1 => turn,
            _ => shared,
        }
    };
    let mut order: Vec<&Vec<usize>> = gs.iter().collect();
    order.sort_by_key(|g| prompts[g[0]].1);
    (0..order.len())
        .map(|alone| {
            let (mut plan, mut cost) = jobs(&order[alone..]);
            for &g in &order[..alone] {
                let (more, c) = jobs(&[g]);
                plan.extend(more);
                cost += c;
            }
            (plan, cost)
        })
        .min_by_key(|(_, cost)| *cost)
        .map(|(plan, _)| plan)
        .unwrap_or_default()
}

/// What a scoring request scores once its prompt is in the lane (see `Core::finish_prefill`).
struct Scoring {
    /// Ids whose log-probabilities are read after the prompt's last token, or after each window.
    candidates: Vec<u32>,
    /// Token windows scored from the prompt's state, each as if it alone followed the prompt
    /// (none: the candidates are read off the prompt's own last row).
    windows: Vec<Vec<u32>>,
    /// Where the prompts of the request's later questions part from this one: the lane keeps a
    /// checkpoint there, so they resume after the shared state and images.
    fork: Option<usize>,
    /// A later job of its request: the prefix it shares with the first is not one that came back.
    follows: bool,
    /// System One early exit: decoder layers the prompt and windows run (`None`: all).
    layers: Option<usize>,
    /// Per window (empty: none has one), the image it carries: a question asked once per image
    /// (System One `each_image`) shares everything before the image as the prompt, and each
    /// window is that image and the question's tail.
    media: Vec<Option<WindowImage>>,
}

/// The [`WindowMedia`] of a scoring job's windows from `encode_window_images`' buffers.
fn window_media<'a, Buf>(
    s: &'a Scoring,
    bufs: &'a [Arc<Buf>],
    at: &[Option<(usize, usize)>],
) -> Vec<Option<WindowMedia<'a, Buf>>> {
    s.media
        .iter()
        .zip(at)
        .map(|(m, at)| match (m, at) {
            (Some(m), Some((bi, off))) => Some(WindowMedia {
                embeds: &*bufs[*bi],
                row_offset: *off,
                start: m.start,
                rows: m.len,
                positions: &m.positions,
            }),
            _ => None,
        })
        .collect()
}

/// Vision embeddings of recent scoring-window images (System One `each_image`), by content hash
/// and patch grid: each question of a request judges FG-CLIP's top images of the same set, so
/// most images come back within a request, and a client asking about the same images again
/// encodes none. Each entry is its own device buffer (the image's rows copied out of its
/// `encode_many` call), so the bytes counted are the bytes held. Least recently used out first
/// past `VELOX_WINDOW_IMAGE_CACHE_MB` (default 128; 0 turns the cache off); entries unused for
/// `VELOX_WINDOW_IMAGE_CACHE_TTL_S` (default 600) are dropped, by the idle worker too, so an
/// idle server gives the memory back.
struct WindowImageCache<Buf> {
    /// (buffer, bytes, last use) by (hash, grid_h, grid_w).
    entries: HashMap<(u64, usize, usize), (Arc<Buf>, usize, Instant)>,
    bytes: usize,
}

impl<Buf> Default for WindowImageCache<Buf> {
    fn default() -> Self {
        Self { entries: HashMap::new(), bytes: 0 }
    }
}

impl<Buf> WindowImageCache<Buf> {
    fn budget() -> usize {
        static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *N.get_or_init(|| env_count_or("VELOX_WINDOW_IMAGE_CACHE_MB", 128) << 20)
    }

    fn ttl() -> Duration {
        static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        Duration::from_secs(*N.get_or_init(|| env_count_or("VELOX_WINDOW_IMAGE_CACHE_TTL_S", 600) as u64))
    }

    fn get(&mut self, key: (u64, usize, usize)) -> Option<Arc<Buf>> {
        self.entries.get_mut(&key).map(|e| {
            e.2 = Instant::now();
            e.0.clone()
        })
    }

    fn put(&mut self, key: (u64, usize, usize), buf: Arc<Buf>, bytes: usize) {
        let budget = Self::budget();
        if bytes > budget {
            return;
        }
        if let Some(old) = self.entries.insert(key, (buf, bytes, Instant::now())) {
            self.bytes -= old.1;
        }
        self.bytes += bytes;
        while self.bytes > budget {
            let Some((&k, _)) = self.entries.iter().min_by_key(|(_, e)| e.2) else { break };
            let e = self.entries.remove(&k).expect("found above");
            self.bytes -= e.1;
        }
    }

    /// Drops the entries unused for the TTL; the next time one lapses, if any is left.
    fn sweep(&mut self) -> Option<Instant> {
        let ttl = Self::ttl();
        let now = Instant::now();
        let before = self.entries.len();
        let mut freed = 0;
        self.entries.retain(|_, e| {
            let keep = now.duration_since(e.2) < ttl;
            if !keep {
                freed += e.1;
            }
            keep
        });
        self.bytes -= freed;
        if self.entries.len() < before && std::env::var_os("VELOX_DEBUG_PREFIX").is_some() {
            eprintln!(
                "[score] window image cache: {} idle image(s) dropped ({:.1} MB), {} left",
                before - self.entries.len(),
                freed as f64 / 1048576.0,
                self.entries.len()
            );
        }
        self.entries.values().map(|e| e.2 + ttl).min()
    }
}

/// `name` as a count, else `default`.
fn env_count_or(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// The image of a scoring window: `images[image]` of the job, its placeholders at window tokens
/// `start .. start + len`, and the MRoPE positions of every window token (absolute).
struct WindowImage {
    image: usize,
    start: usize,
    len: usize,
    positions: Vec<[u32; 3]>,
}

/// What the worker sends a request's HTTP thread: committed tokens while it runs (streaming
/// jobs), then the result.
enum Reply {
    Tokens(Vec<u32>),
    Done(Result<Done, ApiError>),
}

/// What the worker hands back for a finished request.
struct Done {
    out: Vec<u32>,
    /// A scoring request's candidate log-probabilities, window-major.
    scores: Vec<f32>,
    finish: &'static str,
    start: usize,
    queue_ms: f64,
    prompt_ms: f64,
    predicted_ms: f64,
    first_token: Instant,
    /// The lane, when the request ran on its token's held lane.
    slot: Option<usize>,
}

/// A request's prompt still being fed to its lane.
struct Prefill<B: Backend> {
    /// The first prompt token past the restored state.
    start: usize,
    /// Prompt tokens fed since `start`.
    done: usize,
    chunks: usize,
    /// Vision embeddings of the images past `start`, by image run.
    embeds: Vec<(usize, B::Buffer)>,
    /// Checkpoint storage the forward passes fill at their positions.
    snaps: Vec<Checkpoint<B>>,
    anchors: Vec<usize>,
    t0: Instant,
}

/// The image rows of `embeds` (vision outputs by image run) to insert into `p` from `start` on,
/// relative to `start`.
fn prefill_inserts<'a, Buf>(
    embeds: &'a [(usize, Buf)],
    start: usize,
    p: &Prompt,
) -> Vec<EmbedInsert<'a, Buf>> {
    embeds
        .iter()
        .filter_map(|(r, buf)| {
            let run = &p.runs[*r];
            let lo = run.start.max(start);
            (lo < run.start + run.len).then(|| EmbedInsert {
                token: lo - start,
                rows: run.start + run.len - lo,
                buf,
                row_offset: lo - run.start,
            })
        })
        .collect()
}

/// A request on a lane: prefilling (`pre`) or decoding.
struct Active<B: Backend> {
    job: Job,
    lane: usize,
    out: Vec<u32>,
    /// Output tokens already sent to a streaming job.
    sent: usize,
    /// The sampled token to feed next.
    c: u32,
    finish: Option<&'static str>,
    start: usize,
    /// From hand-off to admission onto the lane.
    queue_ms: f64,
    prompt_ms: f64,
    /// When the first token was sampled.
    t1: Instant,
    /// MTP: cache row of the previous verify and its kept drafts (see `MtpDrafter::draft`).
    mtp_row0: usize,
    mtp_kept: Vec<u32>,
    /// Plain decoding: the candidates after the last fed token.
    cands: Vec<(u32, f32)>,
    /// While the prompt is still being fed.
    pre: Option<Prefill<B>>,
    /// A scoring request's result (see `Done::scores`).
    scores: Vec<f32>,
    /// Windows of a scoring job that rode the prompt's last chunk when not all of them fit
    /// (`scores` holds theirs, in this order); the others are scored after the prompt.
    rode: Option<Vec<usize>>,
    /// A [`Preamble`] request has committed its `<tool_call>`.
    opened: bool,
    /// XML tool-call parameter order (see [`ParamOrder`]).
    params: ParamState,
    /// A thinking [`Preamble`] request has committed its `</think>`: the output tokens up to
    /// and including it.
    thought: Option<usize>,
    /// Admitted to the lane its `slot` token holds (compute priority, see `Core::round`).
    held: bool,
}

/// Whether a request other than `token`'s own (admitted on its hold) runs on lane `l`.
fn outsider_on<B: Backend>(active: &[Active<B>], l: usize, token: &str) -> bool {
    active
        .iter()
        .any(|a| a.lane == l && !(a.held && a.job.slot.as_deref() == Some(token)))
}

fn slot_grant(g: slots::Grant) -> SlotGrant {
    SlotGrant {
        token: g.token,
        lane: g.lane,
        expires_at_ms: g.expires_ms,
        idle_timeout_s: g.duration.as_secs_f64(),
        renewed: g.renewed,
        waited_ms: g.waited.as_millis() as u64,
    }
}

/// Reserve-call answers, sent once the [`SlotBoard`] shows the holds they grant (a holder's
/// first request must find its token active there).
type SlotOutbox = Vec<(SlotReply, Result<SlotGrant, SlotError>)>;

/// Grants reservations whose lane has freed up, times out late reserve calls and drops expired
/// holds.
fn settle_slots<B: Backend>(
    slots: &mut Reservations<SlotReply>,
    active: &[Active<B>],
    outbox: &mut SlotOutbox,
) {
    for (reply, r) in slots.tick(Instant::now(), |l, t| outsider_on(active, l, t)) {
        outbox.push((reply, r.map(slot_grant)));
    }
}

fn send_slot_answers(outbox: &mut SlotOutbox) {
    for (reply, r) in outbox.drain(..) {
        let _ = reply.send(r);
    }
}

impl<B: Backend> Active<B> {
    /// Rough work left, in decode-token equivalents, to reserve the lane that frees soonest:
    /// prompt tokens still to feed count 1/16 (prefill feeds whole chunks per pass), output
    /// tokens up to `max_tokens` count 1.
    fn remaining(&self) -> u64 {
        let fed = self
            .pre
            .as_ref()
            .map_or(0, |p| self.job.p.ids.len().saturating_sub(p.start + p.done));
        (fed / 16 + self.job.max_tokens.saturating_sub(self.out.len())) as u64
    }

    /// `t`, or what a [`Preamble`] request commits in its place.
    fn steer(&self, t: u32, eos: bool) -> u32 {
        let t = self.job.preamble.map_or(t, |p| {
            p.steer(t, eos, self.out.len(), self.opened, self.thought)
        });
        if self.job.param_order.is_some() {
            self.params.steer(t)
        } else {
            t
        }
    }

    /// Appends a committed output token.
    fn push(&mut self, t: u32, fe: &Frontend) {
        self.out.push(t);
        self.job.sampler.observe(t);
        if let Some(order) = self.job.param_order.clone() {
            let text = fe.decode(&[t]).unwrap_or_default();
            self.params.observe(&order, t, &text);
        }
        if let Some(p) = self.job.preamble {
            if p.open == t {
                self.opened = true;
            } else if self.thought.is_none() && p.think.is_some_and(|k| k.close == t) {
                self.thought = Some(self.out.len());
            }
        }
    }

    /// Sends a streaming job the output it has not seen yet (`complete` sends the rest).
    fn send_new(&mut self) {
        if self.job.stream && self.out.len() > self.sent {
            let _ = self
                .job
                .reply
                .send(Reply::Tokens(self.out[self.sent..].to_vec()));
            self.sent = self.out.len();
        }
    }
}

/// Requests (and slot calls) handed from the HTTP threads to the worker.
struct JobQueue {
    jobs: Mutex<VecDeque<Msg>>,
    cv: Condvar,
    stop: AtomicBool,
}

impl<B> QwenEngine<B>
where
    B: Backend + Send + Sync + 'static,
    B::Buffer: Send + Sync + 'static,
    B::Chunk: Send + Sync + 'static,
{
    pub fn new(
        b: B,
        model: Qwen35Text<B>,
        vision: Option<Qwen35Vision<B>>,
        dflash: Option<DFlashModel<B>>,
        fe: Frontend,
        cfg: EngineConfig,
    ) -> Result<Self, CoreError> {
        let side = SideModels { clip: None, wemm: None, rerank: None, text_rerank: None, matcher: None, sam3: None };
        Self::with_side_models(b, model, vision, dflash, side, fe, cfg)
    }

    /// [`Self::new`] with the models served next to the chat model: the multimodal embedding
    /// model (`/v1/embeddings`, System One prefilters) and the reranker.
    pub fn with_side_models(
        b: B,
        model: Qwen35Text<B>,
        vision: Option<Qwen35Vision<B>>,
        dflash: Option<DFlashModel<B>>,
        side: SideModels<B>,
        fe: Frontend,
        cfg: EngineConfig,
    ) -> Result<Self, CoreError> {
        let SideModels { clip, wemm, rerank, text_rerank, matcher, sam3 } = side;
        let dflash = dflash.filter(|_| cfg.dflash_drafts > 0);
        // Chunks keep their rows only for MTP drafting (DSpine2 captures its own taps).
        let mtp_rows = dflash.is_none() && cfg.dspine2.is_none();
        let mut ws = model.workspace_elastic(&b, cfg.chunk, mtp_rows, elastic_head_rows())?;
        if let Some(dm) = &dflash {
            model.enable_capture(&b, &mut ws, &dm.cfg.target_layers)?;
        }
        // DSpine2's weights, shared by every lane.
        let dsp2 = match cfg.dspine2.as_deref() {
            Some(p) => {
                let t = Instant::now();
                let m = velox_models::qwen3_5::Dsp2Model::open(&b, p, &model)?;
                eprintln!(
                    "dspine2 drafter loaded ({:.2} GB) in {:.1}s",
                    m.bytes as f64 / 1e9,
                    t.elapsed().as_secs_f64()
                );
                Some(std::sync::Arc::new(m))
            }
            None => None,
        };
        let n_lanes = cfg.lanes.max(1);
        let mut lanes = Vec::with_capacity(n_lanes);
        for i in 0..n_lanes {
            let mut session = if cfg.kv_paging {
                model.session_paged(&b, cfg.capacity, cfg.kv_format)?
            } else {
                model.session_with(&b, cfg.capacity, cfg.kv_format)?
            };
            if let Some(window) = cfg.kv_resident.filter(|_| cfg.kv_paging) {
                let on = model.stream_kv(&b, &mut session, window, cfg.chunk)?;
                if i == 0 && on {
                    eprintln!(
                        "attention caches: K/V rows more than {window} behind move to host memory \
                         ({:.2} GiB pinned per lane)",
                        session.kv_far_bytes(&b) as f64 / (1u64 << 30) as f64
                    );
                } else if i == 0 {
                    eprintln!(
                        "attention caches: a {window}-token resident window saves nothing at \
                         {} tokens; K/V stays on the device",
                        cfg.capacity
                    );
                }
            }
            if dflash.is_some() || cfg.mtp_drafts > 0 {
                model.reserve_verify(&b, &mut session, &mut ws)?;
            }
            let zero = session.checkpoint_in(&b, cfg.host_checkpoints)?;
            let drafter = match &dflash {
                Some(dm) => Some(Drafter::DFlash(DFlashDrafter::with_short(
                    &b,
                    dm,
                    cfg.dflash_drafts,
                    cfg.dflash_short,
                )?)),
                // DSpine2 (`EngineConfig::dspine2`) requests take turns; MTP and plain decoding run
                // one request at a time (see `Core::batchable`).
                None if dsp2.is_some() => Some(Drafter::DSpine2(Box::new(DSpine2Drafter::new(
                    &b,
                    &model,
                    &mut session,
                    dsp2.clone().expect("checked"),
                )?))),
                None if i == 0 && cfg.mtp_drafts > 0 && model.has_mtp() => Some(Drafter::Mtp(
                    MtpDrafter::new(&b, &model, cfg.capacity, cfg.chunk, cfg.mtp_drafts)?,
                )),
                _ => None,
            };
            lanes.push(Lane {
                session,
                keys: Vec::new(),
                checkpoints: Vec::new(),
                spare: Vec::new(),
                chain: None,
                spec_stats: (0, 0, 0),
                lookup_stats: (0, 0, 0),
                zero,
                drafter,
                last_used: 0,
                scored: false,
                offered: Vec::new(),
                full_upto: usize::MAX,
                part_depth: 0,
            });
        }
        let dw = match &dflash {
            Some(dm) => Some(DFlashDrafter::workspace_short(
                &b,
                dm,
                &model,
                cfg.chunk,
                cfg.dflash_drafts,
                cfg.dflash_short,
                n_lanes,
            )?),
            None => None,
        };
        let bw = match &dflash {
            // Windows are the pending token plus the drafts (see `DFlashDrafter::workspace`).
            Some(_) if n_lanes > 1 => Some(model.batch_workspace(
                &b,
                n_lanes,
                DFlashDrafter::<B>::max_drafts(cfg.dflash_drafts) + 1,
            )?),
            _ => None,
        };
        // Before warm-up and the memory budget, so the attention pool is sized without them.
        let pass_rows = match cfg.score_pass_rows {
            0 => cfg.score_rows.max(1) * SCORE_WINDOW,
            n => n.max(SCORE_WINDOW),
        }
        .min(ws.max_tokens().max(SCORE_WINDOW));
        let sw = model.score_workspace(&b, pass_rows / SCORE_WINDOW, SCORE_WINDOW)?;
        // What `Qwen35Text::score_windows` takes per pass, so per window.
        let score_cap = (sw.max_seqs() * SCORE_WINDOW).min(ws.max_tokens());
        let score_pass_max = ws.max_tokens();
        let model_layers = model.cfg.layers.len();
        // Qwen4 has no early exit (the prod default is Qwen3.8-27B's): every layer.
        let score_layers = systemone_layers().filter(|&n| n < model_layers && model.cfg.qwen4.is_none());
        if let Some(n) = score_layers {
            eprintln!("System One scores after {n} of {model_layers} decoder layers (VELOX_SYSTEMONE_LAYERS)");
        }
        let special = SpecialTokens {
            im_start: single_token(&fe, "<|im_start|>"),
            vision_start: single_token(&fe, "<|vision_start|>"),
            image_pad: single_token(&fe, "<|image_pad|>"),
            tool_call: single_token(&fe, TOOL_CALL_OPEN.trim_end()),
            think_close: single_token(&fe, "</think>"),
        };
        let disk = if cfg.disk_context_bytes > 0
            && cfg.disk_context_roots > 0
            && cfg.host_context_bytes > 0
        {
            // Records hold raw storage: they only fit sessions of the same shapes and formats.
            let session = &lanes[0].session;
            let layout = format!(
                "{:?} {} {} {} {} {:?}",
                session.state_lens(&b, cfg.host_state_format),
                session.kv_page_len(),
                KV_PAGE_ROWS,
                cfg.kv_format,
                cfg.host_state_format,
                dflash.as_ref().map(|dm| dm.context_page_len()),
            );
            Some(
                DiskTier::new(
                    cfg.disk_context_dir.clone(),
                    cfg.disk_context_bytes,
                    cfg.disk_context_roots,
                    cfg.disk_context_tag.as_deref(),
                    disk::executable_id(),
                    disk::fnv64(disk::FNV_OFFSET, layout.as_bytes()),
                )
                .map_err(|e| CoreError::Config(format!("disk context tier: {e}")))?,
            )
        } else {
            None
        };
        let mut store = ContextStore::new(
            cfg.host_context_bytes,
            cfg.lrfu_lambda,
            cfg.ctx_pin_roots,
            disk,
            DISK_GAIN,
            cfg.disk_context_roots,
            cfg.host_state_format,
        );
        // Pin the store's memory before serving: until the store fills, every capture would
        // otherwise pin fresh memory on the request path (+90 ms on a 3K-token incremental
        // prefill, +140-600 ms on a 20K one, RTX 5090 under WSL). A sixteenth more covers the
        // free storage the store keeps beside its entries.
        if store.enabled() {
            let t = Instant::now();
            let want = cfg.host_context_bytes + cfg.host_context_bytes / 16;
            let got = b.reserve_host(want);
            if got > 0 {
                eprintln!(
                    "context store: pinned {} MiB in {:.1} s",
                    got >> 20,
                    t.elapsed().as_secs_f64()
                );
            }
        }
        // Opt-in (VELOX_PINNER=1): under WSL/WDDM, pinning on another thread stalled the device
        // (6-agent replays 74-79 s against 37-44 s) more than pinning on the engine thread costs.
        if store.enabled() && std::env::var("VELOX_PINNER").is_ok_and(|v| v == "1") {
            if let Some(alloc) = b.host_alloc() {
                store.set_pinner(
                    Pinner::spawn(alloc)
                        .map_err(|e| CoreError::Backend(format!("pinning thread: {e}")))?,
                );
            }
        }
        let state = Lanes {
            ws,
            lanes,
            store,
            dw,
            bw,
            sw,
            clock: 0,
            spare: Vec::new(),
            share: KvShare::default(),
            pool: None,
            lent_experts: 0,
            settled_for: 0,
            ahead: None,
            chat_turn: ChatTurn::default(),
        };
        let slots = SlotBoard {
            status: Mutex::new(SlotStatus {
                lanes: state.lanes.len(),
                max_holds: Reservations::<()>::new(state.lanes.len()).max_holds(),
                holds: Vec::new(),
            }),
            ..SlotBoard::default()
        };
        let core = Arc::new(Core {
            b,
            model,
            device_resize: resizes_on_device(fe.vision_pixels),
            vision,
            window_images: Mutex::new(WindowImageCache::default()),
            dflash,
            dspine2: dsp2.is_some(),
            clip,
            wemm,
            matcher,
            rerank,
            text_rerank,
            sam3: sam3.map(|m| Segmenter { model: Mutex::new(m), last_use: Mutex::new(Instant::now()) }),
            fe,
            cfg,
            special,
            score_cap,
            score_pass_max,
            score_layers,
            gauges: Gauges::default(),
            slots,
        });
        let mut state = state;
        if let Some(used) = core.b.device_in_use() {
            eprintln!(
                "memory: {:.2} GiB in use with {} lanes' states and the workspaces",
                used as f64 / (1u64 << 30) as f64,
                state.lanes.len()
            );
        }
        core.warm_up(&mut state)?;
        // Warm-up wrote near the end of the caches; paged lanes start empty.
        for lane in &mut state.lanes {
            lane.session.trim_kv(&core.b, 0)?;
        }
        core.budget_memory(&mut state)?;
        if std::env::var("VELOX_WARM_LONG").map_or(true, |v| !v.is_empty() && v != "0") {
            core.b.reserve_scratch(SCRATCH_AHEAD);
            core.warm_long(&mut state)?;
            core.b.reserve_buffers(BUFFERS_AHEAD);
        }
        // Warm-up's prefill chunks borrowed the workspace's wide rows: the slots get them back
        // until the first prompt.
        core.model.release_workspace_rows(&core.b, &mut state.ws)?;
        let queue = Arc::new(JobQueue {
            jobs: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            stop: AtomicBool::new(false),
        });
        {
            let queue = Arc::downgrade(&queue);
            velox_core::parked::set_waker(Some(Arc::new(move || {
                if let Some(q) = queue.upgrade() {
                    // Through the lock, so the worker is either before its check or asleep.
                    drop(q.jobs.lock());
                    q.cv.notify_all();
                }
            })));
        }
        let worker = {
            let (core, queue) = (Arc::clone(&core), Arc::clone(&queue));
            // What warm-up grew on this thread serves the worker's requests.
            let scratch = core.b.hand_over_scratch()?;
            std::thread::Builder::new()
                .name("velox-engine".into())
                .spawn(move || core.run(state, &queue, scratch))
                .map_err(|e| CoreError::Backend(format!("engine worker: {e}")))?
        };
        let sampler = {
            let (core, queue) = (Arc::clone(&core), Arc::clone(&queue));
            std::thread::Builder::new()
                .name("velox-mem".into())
                .spawn(move || core.sample_memory(&queue))
                .map_err(|e| CoreError::Backend(format!("memory sampler: {e}")))?
        };
        Ok(QwenEngine {
            core,
            queue,
            worker: Some(worker),
            sampler: Some(sampler),
            results: ScoreCache::default(),
        })
    }
}

impl<B: Backend> QwenEngine<B> {
    /// Hands a slot call to the worker.
    fn slot_send(&self, call: SlotCall) -> Result<(), SlotError> {
        self.queue
            .jobs
            .lock()
            .map_err(|_| SlotError::Failed("engine queue poisoned".into()))?
            .push_back(Msg::Slot(call));
        self.queue.cv.notify_one();
        Ok(())
    }
}

impl<B: Backend> Drop for QwenEngine<B> {
    fn drop(&mut self) {
        self.queue.stop.store(true, Ordering::SeqCst);
        self.queue.cv.notify_all();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
        if let Some(s) = self.sampler.take() {
            let _ = s.join();
        }
    }
}

/// The patch grid, `(rows, columns)`, of the most patches an image of at most `max_px` pixels can
/// have: all the merged tokens the budget allows, as near to square as their number divides. The
/// largest square falls short (70 x 70 of 5120 patches), and the first wider image then replaced
/// every buffer of the tower on a request.
fn largest_grid(max_px: u64) -> (usize, usize) {
    let side = PATCH * MERGE;
    let tokens = (max_px as usize / (side * side)).max(1);
    let rows = (1..=tokens.isqrt()).rev().find(|r| tokens.is_multiple_of(*r)).unwrap_or(1);
    (rows * MERGE, tokens / rows * MERGE)
}

/// Whether chat images are resized on the device: unless turned off, and only where the largest
/// image already gives the vision tower's buffers the size resizing needs, so it takes no device
/// memory of its own.
fn resizes_on_device(limits: Option<(u64, u64)>) -> bool {
    picture::device_resize()
        && limits.is_some_and(|(_, max_px)| {
            let (gh, gw) = largest_grid(max_px.min(1 << 26));
            gh * gw >= RESIZE_PATCHES
        })
}

/// The depths [`Core::warm_long`] runs every decode step at: (at the end of the capacity, with K/V
/// rows in host memory, prompt chunks). A session with rows there records graphs of its own, so
/// the short depths come without them, as every request starts, and once with them.
fn warm_depths(chunk: usize) -> [(bool, bool, [usize; 2]); 4] {
    [
        (true, false, [chunk, chunk]),
        (false, true, [chunk, chunk]),
        (false, false, [chunk, chunk]),
        (false, false, [WARM_SHORT.min(chunk), 0]),
    ]
}

/// Starts every lane over as a request does (see [`Session::stream_resume`]): rows an earlier
/// warm-up step moved to host memory otherwise leave the lane on the streamed path, whose graphs
/// no short request runs. With `streamed`, puts the first ones back there; false when a lane
/// never streams.
fn warm_place<B: Backend>(
    b: &B,
    lanes: &mut [Lane<B>],
    streamed: bool,
) -> Result<bool, CoreError> {
    for lane in lanes.iter_mut() {
        lane.session.stream_resume(b, 0, (0, 0))?;
        if streamed && !lane.session.stream_first(b)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// (window length, kept rows) pairs [`Core::warm_long`] verifies and commits: at long context
/// every kept length of a full window, at short context every window length (the drafter adapts
/// its block), all kept. Kept rows are never 0 on a request (the sampled token stays).
fn warm_windows(long: bool, max: usize) -> Vec<(usize, usize)> {
    if long {
        (1..=max).map(|keep| (max, keep)).collect()
    } else {
        (1..=max).map(|m| (m, m)).collect()
    }
}

impl<B: Backend> Core<B> {
    /// Runs the largest shapes once (a prefill chunk at the end of the window, the longest verify
    /// window and draft block, a verify batch over every lane, the largest image) so the kernels'
    /// grow-only device workspaces reach their final size before serving. Memory then stays flat
    /// under load: growing scratch keeps every smaller buffer (recorded graphs may hold them), and
    /// past the card's memory WDDM spills to system RAM and everything crawls. The lanes are reset
    /// afterwards.
    /// Fixes device memory at startup, as ninfer does: recorded graphs get `graph_budget`, and the
    /// paged caches' chunks are created now, as many as `kv_capacity` asks or the device has
    /// left after everything else and `vram_headroom`. Requests then allocate no device memory
    /// for caches, so VRAM stays flat instead of creeping into WDDM's system-memory spill.
    fn budget_memory(&self, st: &mut Lanes<B>) -> Result<(), CoreError> {
        let cfg = &self.cfg;
        // Lent workspace rows back first: the slots are measured and trimmed whole.
        self.model.release_workspace_rows(&self.b, &mut st.ws)?;
        // The device checkpoints there will ever be, before the measurement below counts them.
        // One lane needs its head and one more for the next prefill's deepest snapshot.
        let lanes = st.lanes.len();
        let states = DEVICE_HEADS.min(lanes) + DEVICE_SPARE.min(lanes);
        let device = st.spare.iter().filter(|c| !c.on_host()).count();
        for _ in device..states {
            st.spare.push(st.lanes[0].session.blank_checkpoint_as(
                &self.b,
                0,
                false,
                cfg.device_state_format,
            )?);
        }
        self.b.set_graph_budget(cfg.graph_budget);
        let Some((per_set, rows_per_set)) = st.lanes[0].session.kv_set_shape() else {
            eprintln!("attention caches: {} lanes, whole", st.lanes.len());
            return Ok(());
        };
        let set_bytes = per_set * self.b.vm_chunk_len() * 4;
        let full = st.lanes.len() * st.lanes[0].session.kv_set_equiv(cfg.capacity);
        // Side models parked in system RAM (ASR, rerankers) take this back on their next use: it
        // stays free, like the headroom, so an unpark does not fill the card.
        let parked = velox_core::parked::bytes() as usize;
        let headroom = cfg.vram_headroom + parked + cfg.side_request_bytes;
        // Auto-sized expert slots: measured now, after warm-up, the pool's shortfall comes out of
        // the coldest slots (the slots' addresses stay, so recorded graphs stay valid).
        if cfg.expert_kv_contexts > 0 && cfg.kv_capacity.is_none() && cfg.vram_budget.is_none() {
            if let Some((free, _)) = self.b.mem_info() {
                let target =
                    (cfg.expert_kv_contexts * st.lanes[0].session.kv_set_equiv(cfg.capacity)).min(full);
                let to_come = cfg.graph_budget.saturating_sub(self.b.graph_stats().1);
                let room = |free: usize| free.saturating_sub(headroom + to_come) / set_bytes.max(1);
                // Measure again after each release: under WDDM a card filled past its size
                // during warm-up spills to system memory, and the first measure undercounts
                // what must go.
                let mut free = free;
                let mut freed = 0;
                let (mut slots, mut slot_bytes, mut experts) = (0, 0, 0);
                for _ in 0..16 {
                    let need = target.saturating_sub(room(free)) * set_bytes;
                    let (f, s, sb, e) = self.model.trim_expert_slots(&self.b, need)?;
                    (slots, slot_bytes, experts) = (s, sb, e);
                    freed += f;
                    if need == 0 || f == 0 {
                        break;
                    }
                    free = self.b.mem_info().map_or(0, |(free, _)| free);
                }
                let gib = |x: usize| x as f64 / (1u64 << 30) as f64;
                eprintln!(
                    "expert slots (auto): {slots} of {experts} experts on the device ({:.1}%, \
                     {:.2} GiB); {:.2} GiB given back so the attention pool holds {} full \
                     contexts ({target} sets)",
                    100.0 * slots as f64 / experts.max(1) as f64,
                    gib(slot_bytes),
                    gib(freed),
                    cfg.expert_kv_contexts
                );
            }
        }
        let (graphs, graph_bytes, _) = self.b.graph_stats();
        let gib = |x: usize| x as f64 / (1u64 << 30) as f64;
        let used = self.b.device_in_use();
        if let Some(used) = used {
            eprintln!(
                "memory: {:.2} GiB in use after warm-up, before the attention pool",
                gib(used)
            );
        }
        let graphs_to_come = cfg.graph_budget.saturating_sub(graph_bytes);
        // The budget is in nvidia-smi's terms (device_in_use); the headroom is kept from what
        // CUDA says it can still allocate (mem_info), the stricter figure under WDDM.
        let sets = match (cfg.kv_capacity, cfg.vram_budget, used, self.b.mem_info()) {
            (Some(tokens), ..) => tokens.div_ceil(rows_per_set.max(1)),
            (None, Some(budget), Some(used), _) => {
                let kept = used + graphs_to_come + SCRATCH_RESERVE + parked + cfg.side_request_bytes;
                let room = budget.saturating_sub(kept) / set_bytes.max(1);
                // One full-length request must always fit.
                let floor = st.lanes[0].session.kv_set_equiv(cfg.capacity);
                if room < floor {
                    eprintln!(
                        "memory budget: {:.2} GiB in use and {:.2} GiB of graph budget leave \
                         {room} attention sets under --vram-budget-mib; taking {floor} (one full \
                         context) over it",
                        gib(used),
                        gib(graphs_to_come)
                    );
                }
                room.max(floor)
            }
            (None, _, _, Some((free, _))) => {
                free.saturating_sub(headroom + graphs_to_come) / set_bytes.max(1)
            }
            // No way to measure: every lane's full capacity.
            _ => full,
        }
        .min(full);
        let pool = KvPool::new(&self.b, sets, per_set)?;
        for lane in &mut st.lanes {
            lane.session.set_kv_pool(Arc::clone(&pool));
        }
        st.pool = Some(pool);
        eprintln!(
            "memory budget: attention pool {sets} sets of {rows_per_set} rows ({} tokens, {:.2} GiB; \
             all lanes full: {full}), graphs up to {:.2} GiB ({graphs} recorded, {:.2} GiB); \
             parked side models kept room for {:.2} GiB, side requests for {:.2} GiB; in use now {}",
            sets * rows_per_set,
            gib(sets * set_bytes),
            gib(cfg.graph_budget),
            gib(graph_bytes),
            gib(velox_core::parked::bytes() as usize),
            gib(cfg.side_request_bytes),
            self.b
                .device_in_use()
                .map_or("unknown".into(), |u| format!("{:.2} GiB", gib(u)))
        );
        Ok(())
    }

    /// Room in the attention pool for a prompt of `len` tokens on lane `li` (with output room):
    /// idle lanes, least recently used first, give their chunks back (their conversations resume
    /// from the context store). False when that is not enough while other requests run: the
    /// request waits for them. Alone, it runs anyway (the pool lends past its size).
    /// `reserved`: sets the running requests will still take (a prompt still prefilling backs its
    /// chunks as it goes), so a request admitted beside one does not push the pool past its size
    /// later (2 x 128K on a 24 GB card: lent sets overcommit the device, WDDM pages to system RAM
    /// and both lanes decode ~50x slower).
    /// Lanes in `held` (reserved slots) keep theirs: the holder's prefix stays warm.
    fn kv_room(
        &self,
        st: &mut Lanes<B>,
        li: usize,
        len: usize,
        busy: &[usize],
        reserved: usize,
        held: &[usize],
    ) -> bool {
        let Some(pool) = st.pool.clone() else {
            return true;
        };
        let need = st.lanes[li].session.kv_need(len + KV_TRIM_SLACK) + reserved;
        while pool.free_sets() < need {
            let Some(j) = (0..st.lanes.len())
                .filter(|&j| j != li && !busy.contains(&j) && !held.contains(&j))
                .filter(|&j| st.lanes[j].session.kv_private_sets() > 1)
                .min_by_key(|&j| st.lanes[j].last_used)
            else {
                return busy.is_empty();
            };
            if let Err(e) = self.release_lane(st, j) {
                eprintln!("attention pool: releasing lane {j} failed: {e}");
                return busy.is_empty();
            }
        }
        true
    }

    fn log_memory(&self, st: &Lanes<B>) {
        let gb = |x: usize| x as f64 / 1e9;
        let (graphs, graph_bytes, released) = self.b.graph_stats();
        let pool = st.pool.as_ref().map_or(String::new(), |p| {
            format!(
                ", attention pool {}/{} sets free ({} lent past it)",
                p.free_sets(),
                p.sets(),
                p.overflow()
            )
        });
        let snaps = format!(
            ", snapshots {} device / {} host ({} pinned on demand)",
            SNAPS_DEVICE.load(Ordering::Relaxed),
            SNAPS_HOST.load(Ordering::Relaxed),
            SNAPS_PINNED.load(Ordering::Relaxed)
        );
        let allocs = self
            .b
            .device_allocs()
            .map_or(String::new(), |(live, peak, chunks)| {
                format!(
                    ", buffers {:.2} GiB (peak {:.2}), chunks {:.2} GiB",
                    live as f64 / (1u64 << 30) as f64,
                    peak as f64 / (1u64 << 30) as f64,
                    chunks as f64 / (1u64 << 30) as f64
                )
            });
        let gib = |x: usize| x as f64 / (1u64 << 30) as f64;
        // Pinned system RAM: the context store against its budget, then the backend's view (what
        // the reservation has free, and what was pinned outside it, which nothing bounds).
        let store = if st.store.enabled() {
            format!(
                ", store {:.2} + pools {:.2} of {:.2} GiB",
                gib(st.store.bytes(&self.b)),
                gib(st.store.pool_bytes(&self.b)),
                gib(st.store.budget())
            )
        } else {
            String::new()
        };
        let pinned = self.b.host_pinned().map_or(String::new(), |h| {
            format!(
                ", pinned {:.2} GiB reserved ({:.2} free) + {:.2} GiB outside ({} buffers)",
                gib(h.reserved),
                gib(h.reserved_free),
                gib(h.outside),
                h.outside_buffers
            )
        });
        eprintln!(
            "[mem] device in use {}{pool}{allocs}{snaps}{store}{pinned}, graphs {graphs} ({:.2} \
             GB, {released} released)",
            // The sampler's last figure: measuring here would block the worker (sample_memory).
            match self.gauges.device_used.load(Ordering::Relaxed) {
                0 => "unknown".into(),
                u => format!("{:.2} GiB", u as f64 / (1u64 << 30) as f64),
            },
            gb(graph_bytes)
        );
    }

    /// Keeps the device-memory gauges current from their own thread, so the worker never calls
    /// NVML or cudaMemGetInfo while serving. Under WSL both go through the dxg driver, which
    /// stalls now and then for seconds (RTX 5090, 2026-11-25: NVML calls of 5-6 s); measured in
    /// `publish`, which the worker runs every second and whenever it goes idle, such a stall held
    /// the next request in the queue for 1-5 s (`[admit] … queued 5219.6 ms`, ~6% of back-to-back
    /// System One rank requests) with the GPU idle.
    fn sample_memory(&self, queue: &JobQueue) {
        // NVML finds the device through the CUDA runtime's current device.
        if let Err(e) = self.b.bind_thread() {
            eprintln!("memory sampler: {e}; device memory gauges stay unset");
            return;
        }
        let g = &self.gauges;
        let stopped = || queue.stop.load(Ordering::SeqCst);
        while !stopped() {
            let began = Instant::now();
            let used = self.b.device_in_use();
            residency::sampled(began, residency::Memory::now(used));
            if let Some(used) = used {
                g.device_used.store(used as u64, Ordering::Relaxed);
            }
            // Fixed for the device: measured until it is known.
            if g.device_total.load(Ordering::Relaxed) == 0 {
                if let Some((_, total)) = self.b.mem_info() {
                    g.device_total.store(total as u64, Ordering::Relaxed);
                }
            }
            // Short naps, so a dropped engine joins this thread promptly and a model's move is
            // followed by a sample soon.
            let next = Instant::now() + GAUGES_EVERY;
            while !stopped() && Instant::now() < next && !residency::awaits_sample() {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }

    /// Refreshes [`Gauges`] from the store (the device figures come from `sample_memory`).
    fn publish(&self, st: &Lanes<B>) {
        let g = &self.gauges;
        let set = |a: &AtomicU64, v: u64| a.store(v, Ordering::Relaxed);
        set(&g.host_used, st.store.bytes(&self.b) as u64);
        set(&g.host_budget, st.store.budget() as u64);
        set(&g.host_entries, st.store.len() as u64);
        set(&g.host_pool, st.store.pool_bytes(&self.b) as u64);
        if let Some(h) = self.b.host_pinned() {
            set(&g.host_pinned_outside, h.outside as u64);
        }
        if let Some(d) = st.store.disk_stats() {
            set(&g.disk_used, d.used);
            set(&g.disk_budget, d.budget);
            set(&g.disk_records, d.records);
            set(&g.disk_reads, d.reads);
            set(&g.disk_read_bytes, d.read_bytes);
            set(&g.disk_read_tokens, d.read_tokens);
            set(&g.disk_writes, d.writes);
            set(&g.disk_written_bytes, d.written_bytes);
            set(&g.disk_pages, d.pages);
            set(&g.disk_root_writes, d.root_writes);
            set(&g.disk_shared_bytes, d.shared_bytes);
            g.disk.store(true, Ordering::Relaxed);
        }
    }

    /// Returns idle lane `j`'s attention chunks to the pool; its chain head goes to the context
    /// store first, so its conversation resumes from there.
    fn release_lane(&self, st: &mut Lanes<B>, j: usize) -> Result<(), CoreError> {
        let Lanes {
            lanes,
            store,
            spare,
            ..
        } = st;
        let lane = &mut lanes[j];
        if store.enabled() {
            self.capture_head(lane, store, 0)?;
        }
        let n = lane.session.trim_kv(&self.b, 0)?;
        lane.keys.clear();
        lane.chain = None;
        spare.append(&mut lane.checkpoints);
        trim_spare(spare, DEVICE_SPARE);
        if std::env::var_os("VELOX_DEBUG_PREFIX").is_some() {
            eprintln!("[kv] lane {j} released {n} chunks to the pool");
        }
        Ok(())
    }

    /// Outlines a [`Sam3Call`]'s aimed object and answers it.
    fn run_sam3(&self, c: Sam3Call) {
        let r = match &self.sam3 {
            None => Err(CoreError::Unsupported("no segmentation model loaded".into())),
            Some(s) => {
                let _running = residency::running("sam3.1");
                let mut m = s.model.lock().expect("sam3 lock");
                // Also when running requests left no room for it: 0.27 GB is little, and a run
                // from system RAM takes seconds on this thread.
                if m.is_parked() {
                    back("sam3.1", moving(), m.unpark(&self.b));
                }
                *s.last_use.lock().expect("sam3 lock") = Instant::now();
                m.segment_point(&self.b, &c.rgb, c.w, c.h, c.point)
            }
        };
        let _ = c.reply.send(r);
    }

    /// Embeds a [`ClipCall`]'s text and images and answers it.
    fn run_clip(&self, c: ClipCall, room: bool) {
        let r = match &self.clip {
            None => Err(CoreError::Unsupported("no image-text model loaded".into())),
            Some(clip) => {
                let _running = residency::running("fgclip2");
                *clip.last_use.lock().expect("clip lock") = Instant::now();
                let mut model = clip.model.write().expect("clip lock");
                if model.is_parked() && room {
                    back("fgclip2", moving(), model.unpark(&self.b));
                }
                c.ids
                    .iter()
                    .map(|ids| model.encode_text(&self.b, ids))
                    .collect::<Result<Vec<_>, _>>()
                    .and_then(|t| {
                        let refs: Vec<&ClipPatches> = c.images.iter().collect();
                        Ok((t, model.encode_images(&self.b, &refs)?))
                    })
            }
        };
        let _ = c.reply.send(r);
    }

    /// Parks the side models of this thread unused for [`side_park_idle`]; the next time a
    /// resident one would be, if any.
    fn park_idle_side(&self) -> Option<Instant> {
        let idle = side_park_idle()?;
        let now = Instant::now();
        let mut next: Option<Instant> = None;
        let mut at = |due: Instant| next = Some(next.map_or(due, |n| n.min(due)));
        let parked = |id: &str, change: Change, r: Result<u64, CoreError>| match r {
            Ok(n) => {
                eprintln!(
                    "[side] {id} unused for {} s: to system RAM ({:.2} GB of device memory free)",
                    idle.as_secs(),
                    n as f64 / 1e9
                );
                residency::unloaded(id, n, change);
            }
            Err(e) => eprintln!("[side] {id}: park failed: {e}"),
        };
        for r in [&self.rerank, &self.text_rerank].into_iter().flatten() {
            let due = *r.last_use.lock().expect("reranker lock") + idle;
            let mut m = r.model.lock().expect("reranker lock");
            match (m.is_parked(), now >= due) {
                (true, _) => {}
                (false, true) => parked(&r.id, residency::change(), m.park(&self.b)),
                (false, false) => at(due),
            }
        }
        if let Some(c) = &self.clip {
            let due = *c.last_use.lock().expect("clip lock") + idle;
            let mut m = c.model.write().expect("clip lock");
            match (m.is_parked(), now >= due) {
                (true, _) => {}
                (false, true) => parked("fgclip2", residency::change(), m.park(&self.b)),
                (false, false) => at(due),
            }
        }
        if let Some(c) = &self.matcher {
            let due = *c.last_use.lock().expect("matcher lock") + idle;
            let mut m = c.model.lock().expect("matcher lock");
            match (m.is_parked(), now >= due) {
                (true, _) => {}
                (false, true) => parked(&c.id, residency::change(), m.park(&self.b)),
                (false, false) => at(due),
            }
        }
        if let Some(s) = &self.sam3 {
            let due = *s.last_use.lock().expect("sam3 lock") + idle;
            let mut m = s.model.lock().expect("sam3 lock");
            match (m.is_parked(), now >= due) {
                (true, _) => {}
                (false, true) => parked("sam3.1", residency::change(), m.park(&self.b)),
                (false, false) => at(due),
            }
        }
        if let Some(due) = self.wemm.as_ref().and_then(|w| w.park_idle(&self.b, idle, false)) {
            at(due);
        }
        next
    }

    /// Fits what the chat model borrows of parked side models' device memory to what is spare
    /// now ([`velox_core::parked`]): expert slots (a MoE model) first, attention pool sets with
    /// the rest. What a returning model needs comes out of free sets (idle lanes give theirs
    /// back, their conversations resume from the context store), then the coldest experts; sets
    /// of running requests stay.
    fn settle_room(&self, st: &mut Lanes<B>, active: &[Active<B>]) {
        let set = st.pool.as_ref().map_or(0, |p| p.per_set() * self.b.vm_chunk_len() * 4);
        let sets_held = |st: &Lanes<B>| st.pool.as_ref().map_or(0, |p| p.extra());
        let spare = velox_core::parked::spare() as usize;
        // Nothing parked or claimed since the last look, unless a loan is still to be collected.
        if spare == st.settled_for && !velox_core::parked::overdrawn() {
            return;
        }
        st.settled_for = spare;
        let before = (st.lent_experts, sets_held(st));
        let report = |e: CoreError| eprintln!("[side] borrowed memory: {e}");
        if before.0 + before.1 * set > spare {
            let keep = spare.saturating_sub(st.lent_experts) / set.max(1);
            if let Some(pool) = st.pool.clone() {
                loop {
                    let held = pool.resize_extra(&self.b, keep).unwrap_or_else(|e| {
                        report(e);
                        pool.extra()
                    });
                    if held <= keep {
                        break;
                    }
                    let Some(j) = (0..st.lanes.len())
                        .filter(|&j| active.iter().all(|a| a.lane != j) && st.lanes[j].session.kv_private_sets() > 1)
                        .min_by_key(|&j| st.lanes[j].last_used)
                    else {
                        break;
                    };
                    if let Err(e) = self.release_lane(st, j) {
                        report(e);
                        break;
                    }
                }
            }
            let left = spare.saturating_sub(sets_held(st) * set);
            if st.lent_experts > left {
                match self.model.set_extra_expert_bytes(&self.b, &mut st.ws, left) {
                    Ok(n) => st.lent_experts = n,
                    Err(e) => report(e),
                }
            }
        } else {
            match self.model.set_extra_expert_bytes(&self.b, &mut st.ws, spare - before.1 * set) {
                Ok(n) => st.lent_experts = n,
                Err(e) => report(e),
            }
            if let Some(pool) = &st.pool {
                let full = st.lanes.len() * st.lanes[0].session.kv_set_equiv(self.cfg.capacity);
                let room = (spare.saturating_sub(st.lent_experts) / set.max(1)).min(full.saturating_sub(pool.sets() - pool.extra()));
                if room > pool.extra() {
                    if let Err(e) = pool.resize_extra(&self.b, room) {
                        report(e);
                    }
                }
            }
        }
        let now = (st.lent_experts, sets_held(st));
        velox_core::parked::set_borrowed((now.0 + now.1 * set) as u64);
        if now != before {
            let gb = |x: usize| x as f64 / 1e9;
            eprintln!(
                "[side] the chat model borrows {:.2} GB (expert slots {:.2}, {} attention sets {:.2}) of {:.2} spare",
                gb(now.0 + now.1 * set),
                gb(now.0),
                now.1,
                gb(now.1 * set),
                gb(spare)
            );
        }
    }

    /// Room for a parked side model of this thread to come back into (`need` bytes; 0: it is
    /// resident), held until dropped. `None` when running requests keep too much of it: the model
    /// then reads its weights from system RAM this time.
    fn room_for(&self, st: &mut Lanes<B>, active: &[Active<B>], need: u64) -> Option<velox_core::parked::Claim> {
        let claim = velox_core::parked::claim(need);
        if velox_core::parked::overdrawn() {
            self.settle_room(st, active);
        }
        claim.wait(Duration::ZERO).then_some(claim)
    }

    /// Scores a [`RerankCall`]'s pairs and answers it. `shared`: the chat workspace's chunks the
    /// reranker's vision activations map over.
    fn run_rerank(&self, c: RerankCall, shared: &[B::Chunk], room: bool) {
        let model = if c.text { &self.text_rerank } else { &self.rerank };
        let r = match model {
            None => Err(CoreError::Unsupported("no reranker loaded".into())),
            Some(rr) => {
                let _running = residency::running(&rr.id);
                let mut m = rr.model.lock().expect("reranker lock");
                if m.is_parked() && room {
                    back(&rr.id, moving(), m.unpark(&self.b));
                }
                *rr.last_use.lock().expect("reranker lock") = Instant::now();
                let pairs: Vec<RerankPair<'_>> = c
                    .pairs
                    .iter()
                    .map(|(ids, images)| RerankPair {
                        ids: ids.clone(),
                        images: images
                            .iter()
                            .map(|&i| {
                                let p = &c.images[i];
                                RerankImage { data: &p.data, gh: p.grid_h, gw: p.grid_w }
                            })
                            .collect(),
                    })
                    .collect();
                m.score(&self.b, &pairs, shared)
            }
        };
        let _ = c.reply.send(r);
    }

    fn warm_up(&self, st: &mut Lanes<B>) -> Result<(), CoreError> {
        use velox_models::qwen3_5::VERIFY_MAX;
        let (b, model) = (&self.b, &self.model);
        let limit = self.fe.public_vocab;
        let chunk = self.cfg.chunk;
        let Lanes {
            ws,
            lanes,
            dw,
            bw,
            sw,
            ..
        } = st;
        // Every lane warms at the end of its capacity, where attention reads all rows below:
        // alias one set behind them all instead of backing the full length per lane (see
        // `Session::alias_kv`); the caller trims it all afterwards.
        for lane in lanes.iter_mut() {
            let cap = lane.session.capacity;
            lane.session.alias_kv(b, cap)?;
        }
        {
            let lane = &mut lanes[0];
            let pos = lane.session.capacity.saturating_sub(chunk + VERIFY_MAX + 1);
            lane.session.pos = pos;
            let ids = vec![0u32; chunk.min(lane.session.capacity - pos)];
            match (lane.drafter.as_mut(), self.dflash.as_ref(), dw.as_mut()) {
                (Some(Drafter::DFlash(d)), Some(dm), Some(dw)) => {
                    model.advance_rows(
                        b,
                        &mut lane.session,
                        ws,
                        &ids,
                        None,
                        &[],
                        &mut [],
                        &mut |ws, base, t| d.prefill_chunk(b, dm, dw, ws, pos + base, t),
                    )?;
                }
                _ => model.advance(b, &mut lane.session, ws, &ids, None, &[])?,
            }
            // The read-ahead buffer at its largest: grown by a request, its allocation waits for the
            // Windows driver under WSL (up to 33 s).
            model.embed_hint(b, &vec![0u32; ws.max_tokens()])?;
            model.candidates(b, ws, CANDIDATES, limit)?;
            // The widest scoring pass (System One rank questions).
            let window = [0u32; SCORE_WINDOW];
            let n = sw.max_seqs().min(ws.max_tokens() / SCORE_WINDOW).max(1);
            model.score_windows(
                b,
                &mut lane.session,
                ws,
                sw,
                &vec![&window[..]; n],
                &[],
                &[0],
                limit,
            )?;
            // System One's own kernels have scratch of their own: a widest pass where attention holds the most, one
            // from the start, and a narrow one, whose products are shared out further.
            if score_shared() {
                if ws.max_tokens() < SHARED_KERNEL_ROWS {
                    eprintln!(
                        "warning: --prefill-chunk {} is below {SHARED_KERNEL_ROWS}: System One answers to longer prompts \
                         may differ from other servers'",
                        ws.max_tokens()
                    );
                }
                let (at, wide) = (lane.session.pos, widest_chunk(ws.max_tokens(), true));
                b.on_shared_kernels(|| -> Result<(), CoreError> {
                    for (pos, rows) in [(2 * wide, wide), (0, wide), (0, wide / 4)] {
                        lane.session.pos = pos.min(lane.session.capacity.saturating_sub(wide + SCORE_WINDOW));
                        let ids = vec![0u32; rows.min(lane.session.capacity - lane.session.pos)];
                        model.advance(b, &mut lane.session, ws, &ids, None, &[])?;
                    }
                    model.score_windows(b, &mut lane.session, ws, sw, &vec![&window[..]; n], &[], &[0], limit)?;
                    Ok(())
                })?;
                lane.session.pos = at;
            }
            if lane.drafter.is_some() {
                let window = vec![0u32; VERIFY_MAX.min(lane.session.capacity - lane.session.pos)];
                model.verify(b, &mut lane.session, ws, &window, CANDIDATES, limit)?;
                model.commit(b, &mut lane.session, ws, 1)?;
            }
            if let (Some(Drafter::DFlash(d)), Some(dm), Some(dw)) =
                (lane.drafter.as_mut(), self.dflash.as_ref(), dw.as_mut())
            {
                d.drafts = d.long_block();
                d.draft(
                    b,
                    dm,
                    dw,
                    model,
                    ws,
                    0,
                    0,
                    lane.session.pos,
                    0,
                    limit,
                    &Sampler::greedy(),
                )?;
            }
        }
        if let Some(bw) = bw.as_mut() {
            let m = bw.window();
            let mut sessions: Vec<&mut Session<B>> =
                lanes.iter_mut().map(|l| &mut l.session).collect();
            for s in sessions.iter_mut() {
                s.pos = s.capacity.saturating_sub(m + 1);
            }
            let window = vec![0u32; m];
            let windows: Vec<&[u32]> = vec![&window[..]; sessions.len().min(bw.max_seqs())];
            sessions.truncate(windows.len());
            model.verify_batch(b, &mut sessions, ws, bw, &windows, CANDIDATES, limit)?;
            for s in sessions {
                model.commit_batched(b, s, bw, 1)?;
            }
        }
        // Lanes drafting together propose in one batched block forward (`batch_round`), recorded
        // once per batch size: warm every size here, so its recording, workspace growth and
        // first-use kernel loading do not land on a request (the first 2-lane round on the RTX
        // 5090 Laptop took 16.6 s in the draft). Best effort: a failure only costs that first
        // round later, so it is logged, not fatal.
        if let (Some(dm), Some(dw)) = (self.dflash.as_ref(), dw.as_mut()) {
            if lanes.len() > 1 && !solo_draft() {
                let drafts = lanes
                    .iter()
                    .filter_map(|l| match &l.drafter {
                        Some(Drafter::DFlash(d)) => Some(d.short_block()),
                        _ => None,
                    })
                    .min()
                    .unwrap_or(1)
                    .min(
                        model
                            .batch_window_max(b, self.cfg.kv_format)
                            .saturating_sub(1)
                            .max(1),
                    );
                for n in 2..=lanes.len() {
                    for l in lanes.iter_mut().take(n) {
                        if let Some(Drafter::DFlash(d)) = l.drafter.as_mut() {
                            d.drafts = drafts;
                            d.align(dm, l.session.pos);
                        }
                    }
                    let states: Vec<&DFlashState<B>> = lanes
                        .iter()
                        .take(n)
                        .filter_map(|l| match &l.drafter {
                            Some(Drafter::DFlash(d)) => Some(d.context()),
                            _ => None,
                        })
                        .collect();
                    if states.len() < n {
                        break;
                    }
                    let t = Instant::now();
                    match dm.propose_batch(b, model, &states, dw, &vec![0u32; n], drafts, limit) {
                        Ok(_) => eprintln!(
                            "warm-up: batched draft of {n} lanes in {:.1} ms",
                            t.elapsed().as_secs_f64() * 1e3
                        ),
                        Err(e) => eprintln!("warm-up: batched draft of {n} lanes failed: {e}"),
                    }
                }
            }
        }
        if let (Some(v), Some((_, max_px))) = (&self.vision, self.fe.vision_pixels) {
            let (gh, gw) = largest_grid(max_px.min(1 << 26));
            let patches = vec![0.0f32; gh * gw * 3 * TEMPORAL * PATCH * PATCH];
            // The largest image: its buffers are the ones every later image reuses.
            v.encode_in(b, &patches, gh, gw, 1, ws.scratch_chunks())?;
            if self.device_resize {
                // Allocates the pinned memory decoded images are copied through.
                let rgb = PatchSource::Rgb { data: &[0; 3 * 64 * 64], width: 64, height: 64 };
                v.encode_parts(b, &[rgb], 2 * MERGE, 2 * MERGE, 1, &[])?;
            }
        }
        if let Some(c) = &self.clip {
            let t = Instant::now();
            let model = c.model.read().expect("clip lock");
            model.reserve(b, ws.scratch_chunks())?;
            let side = model.cfg.pos_side;
            let p = ClipPatches {
                data: vec![0u8; side * side * model.cfg.patch_features()],
                gh: side,
                gw: side,
            };
            model.encode_images(b, &[&p, &p])?;
            let (ids, _, _) = c.tokenizer.encode("warm-up", model.cfg.text_len)?;
            model.encode_text(b, &ids)?;
            eprintln!(
                "warm-up: fgclip2 ({:.0} MB of weights) in {:.1} ms",
                model.bytes as f64 / 1e6,
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        if let Some(w) = &self.wemm {
            w.warm_up(b, ws.scratch_chunks())?;
        }
        if let Some(m) = &self.matcher {
            m.warm_up(b, ws.scratch_chunks())?;
        }
        for r in [&self.rerank, &self.text_rerank].into_iter().flatten() {
            let mut m = r.model.lock().expect("reranker lock");
            if m.is_parked() {
                m.unpark(b)?;
            }
            let t = Instant::now();
            b.synchronize()?;
            let before = b.device_in_use();
            m.reserve(b, ws.scratch_chunks())?;
            // A full pass of text, and the largest image the pixel budget allows (the vision
            // buffers every later batch reuses, mapped over the workspace).
            let rows = m.max_tokens();
            let (one, _) = r
                .tokenizer
                .encode(&[("warm-up", "warm-up", RerankDoc::Text("warm-up"))], rows)?
                .remove(0);
            let long: Vec<u32> = std::iter::repeat_n(one[0], rows - one.len()).chain(one.iter().copied()).collect();
            m.score(b, &[RerankPair { ids: long, images: Vec::new() }], ws.scratch_chunks())?;
            if m.vision.is_some() {
                let side = (m.cfg.max_pixels as f64).sqrt() as usize;
                let (rh, rw) = smart_resize(side, side, m.cfg.min_pixels, m.cfg.max_pixels)
                    .map_err(|e| CoreError::Config(e.to_string()))?;
                let (gh, gw) = (rh / PATCH, rw / PATCH);
                let data = vec![0.0f32; gh * gw * 3 * TEMPORAL * PATCH * PATCH];
                let (mut ids, _) = r
                    .tokenizer
                    .encode(&[("warm-up", "warm-up", RerankDoc::Image(gh * gw / 4))], rows)?
                    .remove(0);
                ids.truncate(rows);
                let pair = RerankPair { ids, images: vec![RerankImage { data: &data, gh, gw }] };
                m.score(b, &[pair], ws.scratch_chunks())?;
            }
            b.synchronize()?;
            // Device memory its activations took beyond the chat workspace they map over.
            let grew = match (before, b.device_in_use()) {
                (Some(x), Some(y)) => format!(", {:.0} MB more in use after it", (y as f64 - x as f64) / 1e6),
                _ => String::new(),
            };
            eprintln!(
                "warm-up: {} ({:.0} MB of weights on the device, {:.0} MB in system RAM, {rows} rows per pass{grew}) in {:.1} ms",
                r.id,
                m.bytes as f64 / 1e6,
                m.host_bytes as f64 / 1e6,
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        b.synchronize()?;
        for lane in lanes.iter_mut() {
            lane.session.restore(b, &lane.zero)?;
            lane.keys.clear();
            lane.checkpoints.clear();
            if let (Some(Drafter::DFlash(d)), Some(dm)) =
                (lane.drafter.as_mut(), self.dflash.as_ref())
            {
                d.forget(dm, 0);
                d.reset();
            }
        }
        b.synchronize()
    }

    /// Unless `VELOX_WARM_LONG` is "0" or empty, after the attention pool exists: every lane
    /// backs its whole capacity from the pool, prefills two chunks at its end (filling the
    /// drafter's window) and runs every decode step a request runs there: verify and commit (with
    /// the drafter's context rows) for each kept length, both draft blocks, then the same batched
    /// across lanes; then again two chunks from position 0 and after a short prompt, verifying
    /// every window length — each step twice (the eager first run, then the recording). On the RTX 5090 Laptop under WSL a
    /// graph a request recorded for the first time spent 0.1–83 s in cudaGraphInstantiate (a WDDM
    /// allocation call) and once never returned; with every step recorded here (and
    /// `VELOX_GRAPH_REUSE` for other KV buckets), requests only update existing graphs.
    /// `warm_up` cannot do this: it aliases one set behind every lane, and the drafter's window
    /// stays short. A depth the pool cannot back for every lane is skipped; best effort
    /// otherwise (a failure is logged; lanes are reset either way).
    fn warm_long(&self, st: &mut Lanes<B>) -> Result<(), CoreError> {
        if self.dspine2 {
            return self.warm_dspine2(st);
        }
        use velox_models::qwen3_5::VERIFY_MAX;
        let (b, model) = (&self.b, &self.model);
        let limit = self.fe.public_vocab;
        let t0 = Instant::now();
        let r = (|| -> Result<(), CoreError> {
            let Lanes {
                ws,
                lanes,
                bw,
                dw,
                pool,
                ..
            } = st;
            if lanes.iter().any(|l| l.drafter.is_none()) {
                return Ok(());
            }
            let (Some(dm), Some(dw)) = (self.dflash.as_ref(), dw.as_mut()) else {
                return Ok(());
            };
            let chunk = self.cfg.chunk;
            // At the end of every lane's capacity (the long buckets), then after two chunks from
            // its start, then after a short prompt, where Qwen4 attends densely: those are
            // graphs of their own, and most requests start in them. There, every step a request
            // runs, each twice (the eager first run, then the recording), so none records for
            // the first time on a request.
            for (long, streamed, fill) in warm_depths(chunk) {
                if !warm_place(b, lanes, streamed)? {
                    continue;
                }
                let rows = |cap: usize| {
                    if long {
                        cap
                    } else {
                        (fill[0] + fill[1] + 2 * VERIFY_MAX).min(cap)
                    }
                };
                // Only within the pool: lending past it would take device memory the budget left.
                // Each depth on its own: a pool too small for every lane at full length (another
                // program held 0.5 GiB of the card at startup) still warms what requests start in,
                // and longer buckets then reuse those graphs.
                let need: usize = lanes
                    .iter()
                    .map(|l| l.session.kv_need(rows(l.session.capacity)))
                    .sum();
                let free = pool.as_ref().map_or(0, |p| p.free_sets());
                if free < need {
                    eprintln!(
                        "warm-up: decode steps at {} context skipped ({free} pool sets free, every lane there needs {need})",
                        if long { "full" } else { "short" }
                    );
                    continue;
                }
                for (j, lane) in lanes.iter_mut().enumerate() {
                    let t = Instant::now();
                    let cap = lane.session.capacity;
                    // Streamed: the indices the window leaves behind there get their index
                    // caches only (as kv_need counted), before the rest is backed.
                    lane.session.stream_to(b, rows(cap))?;
                    lane.session.prepare_kv(b, 0, rows(cap))?;
                    let Some(Drafter::DFlash(d)) = lane.drafter.as_mut() else {
                        continue;
                    };
                    d.forget(dm, 0);
                    d.reset();
                    // Two whole chunks fill the drafter's window, as after a real prefill.
                    let start = if long {
                        cap.saturating_sub(2 * chunk + VERIFY_MAX + 1)
                    } else {
                        0
                    };
                    lane.session.pos = start;
                    for n in fill.into_iter().filter(|&n| n > 0) {
                        let ids = vec![0u32; n];
                        let base0 = lane.session.pos;
                        model.advance_rows(
                            b,
                            &mut lane.session,
                            ws,
                            &ids,
                            None,
                            &[],
                            &mut [],
                            &mut |ws, base, t| d.prefill_chunk(b, dm, dw, ws, base0 + base, t),
                        )?;
                    }
                    let pos = lane.session.pos;
                    let window = [0u32; VERIFY_MAX];
                    // Each commit also materializes the kept rows in the drafter's context, as
                    // `after_commit` does (a recorded step per row count).
                    for (m, keep) in warm_windows(long, VERIFY_MAX) {
                        for _ in 0..2 {
                            lane.session.pos = pos;
                            model.verify(
                                b,
                                &mut lane.session,
                                ws,
                                &window[..m],
                                CANDIDATES,
                                limit,
                            )?;
                            model.commit(b, &mut lane.session, ws, keep)?;
                            d.commit_rows(b, dm, dw, ws, 0, pos, keep)?;
                        }
                    }
                    lane.session.pos = pos;
                    for drafts in [d.long_block(), d.short_block()] {
                        for _ in 0..2 {
                            d.drafts = drafts;
                            d.draft(
                                b,
                                dm,
                                dw,
                                model,
                                ws,
                                0,
                                0,
                                pos,
                                0,
                                limit,
                                &Sampler::greedy(),
                            )?;
                        }
                    }
                    b.synchronize()?;
                    eprintln!(
                        "warm-up: lane {j} decode steps at {pos} over the pool in {:.1} s",
                        t.elapsed().as_secs_f64()
                    );
                }
                let Some(bw) = bw.as_mut() else {
                    continue;
                };
                let t = Instant::now();
                let m_max = bw.window();
                let most = lanes.len().min(bw.max_seqs());
                let pos: Vec<usize> = lanes.iter().take(most).map(|l| l.session.pos).collect();
                // Every number of requests that decode together: each is recorded apart.
                for n in 2..=most {
                    for (m, keep) in warm_windows(long, m_max) {
                        let window = vec![0u32; m];
                        let windows: Vec<&[u32]> = vec![&window[..]; n];
                        for _ in 0..2 {
                            let mut sessions: Vec<&mut Session<B>> =
                                lanes.iter_mut().take(n).map(|l| &mut l.session).collect();
                            for (s, &p) in sessions.iter_mut().zip(&pos) {
                                s.pos = p;
                            }
                            model.verify_batch(
                                b,
                                &mut sessions,
                                ws,
                                bw,
                                &windows,
                                CANDIDATES,
                                limit,
                            )?;
                            for s in sessions.iter_mut() {
                                model.commit_batched(b, s, bw, keep)?;
                            }
                            // Window features follow each other: sequence i's start at row i * m.
                            for (i, l) in lanes.iter_mut().take(n).enumerate() {
                                if let Some(Drafter::DFlash(d)) = l.drafter.as_mut() {
                                    // Any lane may come first or later in a batch, and rows past the
                                    // first are a recorded step of their own.
                                    for at in [i, (i + 1) % n] {
                                        d.commit_rows(b, dm, dw, ws, at * m, pos[i], keep)?;
                                    }
                                }
                            }
                            // The projection of all windows at once, which a round makes instead: from
                            // the first features, and behind a prompt's rows.
                            for feat0 in [0, 1] {
                                let mut seqs = Vec::with_capacity(n);
                                for (i, l) in lanes.iter_mut().take(n).enumerate() {
                                    if let Some(Drafter::DFlash(d)) = l.drafter.as_mut() {
                                        seqs.push((d.context_mut(), i * m, pos[i], keep));
                                    }
                                }
                                dm.materialize_batch(b, dw, ws, feat0, n * m, &mut seqs)?;
                            }
                        }
                    }
                    if !solo_draft() {
                        let drafts = lanes
                            .iter()
                            .filter_map(|l| match &l.drafter {
                                Some(Drafter::DFlash(d)) => Some(d.short_block()),
                                _ => None,
                            })
                            .min()
                            .unwrap_or(1)
                            .min(m_max.saturating_sub(1).max(1));
                        // Every width up to the short block: the block shrinks near the end of an
                        // answer, and each width is a recorded step of its own.
                        for drafts in (1..=drafts).flat_map(|d| [d, d]) {
                            for (l, &p) in lanes.iter_mut().take(n).zip(&pos) {
                                l.session.pos = p;
                                if let Some(Drafter::DFlash(d)) = l.drafter.as_mut() {
                                    d.drafts = drafts;
                                    d.align(dm, p);
                                }
                            }
                            let states: Vec<&DFlashState<B>> = lanes
                                .iter()
                                .take(n)
                                .filter_map(|l| match &l.drafter {
                                    Some(Drafter::DFlash(d)) => Some(d.context()),
                                    _ => None,
                                })
                                .collect();
                            dm.propose_batch(b, model, &states, dw, &vec![0u32; n], drafts, limit)?;
                        }
                    }
                }
                b.synchronize()?;
                eprintln!(
                    "warm-up: batched decode steps of 2 to {most} lanes over the pool in {:.1} s",
                    t.elapsed().as_secs_f64()
                );
            }
            Ok(())
        })();
        if let Err(e) = &r {
            eprintln!("warm-up: long verify failed: {e}");
        }
        for lane in st.lanes.iter_mut() {
            lane.session.restore(b, &lane.zero)?;
            lane.session.trim_kv(b, 0)?;
            lane.keys.clear();
            lane.checkpoints.clear();
            if let (Some(Drafter::DFlash(d)), Some(dm)) =
                (lane.drafter.as_mut(), self.dflash.as_ref())
            {
                d.forget(dm, 0);
                d.reset();
            }
        }
        b.synchronize()?;
        eprintln!(
            "warm-up: long-context steps in {:.1} s",
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// [`Self::warm_long`] for DSpine2 lanes. A lone lane's verify windows are 1 to
    /// `DSPINE2_DRAFTS + 1` rows (drafts, copies of at most as many, and shorter ones near a
    /// request's end or after a confidence cut), each a recorded step per length, dense or sparse
    /// attention and session, as is the drafter's step per session. At the depths `warm_long`
    /// uses, every lane runs each of them twice (the eager first run, then the recording), so no
    /// request records one; other KV buckets then adopt these graphs (`VELOX_GRAPH_REUSE`).
    /// Without it, each new shape instantiated a graph mid-request: 0.5–5 s each under WSL on
    /// the RTX 5090, about 40% of a JSONL run's decode time.
    fn warm_dspine2(&self, st: &mut Lanes<B>) -> Result<(), CoreError> {
        use velox_models::qwen3_5::VERIFY_MAX;
        let (b, model) = (&self.b, &self.model);
        let limit = self.fe.public_vocab;
        let t0 = Instant::now();
        let r = (|| -> Result<(), CoreError> {
            let Lanes {
                ws, lanes, pool, ..
            } = st;
            if lanes.iter().any(|l| !matches!(l.drafter, Some(Drafter::DSpine2(_)))) {
                return Ok(());
            }
            let chunk = self.cfg.chunk;
            let longest = DSPINE2_DRAFTS + 1;
            for (long, streamed, fill) in warm_depths(chunk) {
                if !warm_place(b, lanes, streamed)? {
                    continue;
                }
                let rows = |cap: usize| {
                    if long {
                        cap
                    } else {
                        (fill[0] + fill[1] + 2 * VERIFY_MAX).min(cap)
                    }
                };
                let need: usize = lanes
                    .iter()
                    .map(|l| l.session.kv_need(rows(l.session.capacity)))
                    .sum();
                let free = pool.as_ref().map_or(0, |p| p.free_sets());
                if free < need {
                    eprintln!(
                        "warm-up: DSpine2 steps at {} context skipped ({free} pool sets free, every lane there needs {need})",
                        if long { "full" } else { "short" }
                    );
                    continue;
                }
                for (j, lane) in lanes.iter_mut().enumerate() {
                    let t = Instant::now();
                    let cap = lane.session.capacity;
                    lane.session.stream_to(b, rows(cap))?;
                    lane.session.prepare_kv(b, 0, rows(cap))?;
                    let Some(Drafter::DSpine2(d)) = lane.drafter.as_mut() else {
                        continue;
                    };
                    model.dspine2_reset(&mut lane.session);
                    lane.session.pos = if long {
                        cap.saturating_sub(2 * chunk + VERIFY_MAX + 1)
                    } else {
                        0
                    };
                    for n in fill.into_iter().filter(|&n| n > 0) {
                        model.advance_rows(
                            b,
                            &mut lane.session,
                            ws,
                            &vec![0u32; n],
                            None,
                            &[],
                            &mut [],
                            &mut |_, _, _| Ok(()),
                        )?;
                    }
                    let pos = lane.session.pos;
                    let window = [0u32; VERIFY_MAX];
                    for m in 1..=longest {
                        for _ in 0..2 {
                            lane.session.pos = pos;
                            model.verify(b, &mut lane.session, ws, &window[..m], CANDIDATES, limit)?;
                            model.commit(b, &mut lane.session, ws, m)?;
                        }
                    }
                    // The last commit left the taps of its last row: the drafter can step.
                    for _ in 0..2 {
                        if d.model.launch(b, model, &lane.session, &mut d.ws, 0, 0.0)? {
                            d.model.read(b, &d.ws)?;
                        }
                    }
                    b.synchronize()?;
                    eprintln!(
                        "warm-up: lane {j} DSpine2 steps at {pos} over the pool in {:.1} s",
                        t.elapsed().as_secs_f64()
                    );
                }
                // Two lanes verifying together: one pass per pair of window lengths (a lane's
                // first round has no drafts; the cut leaves 3 or 7). Other pairs of lanes take
                // these graphs over when they first verify together (`VELOX_GRAPH_REUSE`).
                if lanes.len() < 2 {
                    continue;
                }
                let t = Instant::now();
                let (full, short) = (longest, DSPINE2_BATCH_SHORT + 1);
                // Both orders: a pair verifies in the order of its sessions' ids, which may be
                // either lane's window first.
                let mut pairs = vec![(full, full), (1, full), (full, 1), (1, 1)];
                if self.cfg.draft_tau > 0.0 {
                    pairs.extend([
                        (short, full),
                        (full, short),
                        (short, short),
                        (short, 1),
                        (1, short),
                    ]);
                }
                let pos = [lanes[0].session.pos, lanes[1].session.pos];
                let window = [0u32; VERIFY_MAX];
                for (m0, m1) in pairs {
                    for _ in 0..2 {
                        let (first, rest) = lanes.split_at_mut(1);
                        let (s0, s1) = (&mut first[0].session, &mut rest[0].session);
                        s0.pos = pos[0];
                        s1.pos = pos[1];
                        let mut sessions = [s0, s1];
                        model.verify_sessions(
                            b,
                            &mut sessions,
                            ws,
                            &[&window[..m0], &window[..m1]],
                            CANDIDATES,
                            limit,
                        )?;
                        let [s0, s1] = sessions;
                        model.commit(b, s0, ws, m0)?;
                        model.commit(b, s1, ws, m1)?;
                    }
                }
                b.synchronize()?;
                eprintln!(
                    "warm-up: DSpine2 lanes 0 and 1 together at {} over the pool in {:.1} s",
                    pos[0],
                    t.elapsed().as_secs_f64()
                );
            }
            Ok(())
        })();
        if let Err(e) = &r {
            eprintln!("warm-up: DSpine2 steps failed: {e}");
        }
        for lane in st.lanes.iter_mut() {
            lane.session.restore(b, &lane.zero)?;
            lane.session.trim_kv(b, 0)?;
            lane.keys.clear();
            lane.checkpoints.clear();
            model.dspine2_reset(&mut lane.session);
        }
        b.synchronize()?;
        eprintln!(
            "warm-up: DSpine2 long-context steps in {:.1} s",
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// MTP and plain decoding keep per-step rows in the shared workspace between rounds, so only
    /// DFlash and DSpine2 requests decode side by side. DSpine2 keeps its taps in each session and
    /// its verify commits from the session's own record: its requests draft one by one and verify
    /// together (`dspine2_batch_round`), with the prompts' chunks between rounds.
    fn batchable(&self) -> bool {
        self.dflash.is_some() || self.dspine2
    }

    /// The worker: admits queued requests to free lanes (prefilling them) and runs speculative
    /// rounds over every decoding request, batched into one verify pass. It also owns the
    /// reserved-slot table: holds are settled (granted, timed out, expired) every iteration, and
    /// an idle worker wakes for the next expiry.
    fn run(&self, mut st: Lanes<B>, queue: &JobQueue, scratch: Option<i32>) {
        if let Err(e) = self.b.bind_thread() {
            eprintln!("engine worker: {e}");
            return;
        }
        if let Some(token) = scratch {
            self.b.take_over_scratch(token);
        }
        let mut waiting: VecDeque<Job> = VecDeque::new();
        let mut active: Vec<Active<B>> = Vec::new();
        let mut clip_calls: Vec<ClipCall> = Vec::new();
        let mut wemm_calls: Vec<WemmCall> = Vec::new();
        let mut match_calls: Vec<MatchCall> = Vec::new();
        let mut rerank_calls: Vec<RerankCall> = Vec::new();
        let mut sam3_calls: Vec<Sam3Call> = Vec::new();
        // When a request of a token holding a lane was last waiting or running (see
        // LARGE_IMAGE_PATCHES): large-image outsiders keep out of the holder's way meanwhile.
        let mut holder_seen: Option<Instant> = None;
        // Outsider deferrals already reported (by arrival time), so each is logged once.
        let mut deferred_logged: Option<Instant> = None;
        let mut slots: Reservations<SlotReply> = Reservations::new(st.lanes.len());
        let mut calls: Vec<SlotCall> = Vec::new();
        let mut outbox = SlotOutbox::new();
        let mut board: Option<Vec<SlotHold>> = None;
        // Woken too when a side model on another thread (ASR) wants its memory back.
        let idle = |q: &mut VecDeque<Msg>| {
            q.is_empty() && !queue.stop.load(Ordering::SeqCst) && !velox_core::parked::overdrawn()
        };
        let mut mem_logged = Instant::now();
        let mut published: Option<Instant> = None;
        // Drafter context pages kept ready: a new conversation's captures save two windows, so
        // a burst of them (see the store's RESERVE_STATES) needs several.
        const DRAFT_RESERVE_WINDOWS: usize = 6;
        let draft = self.dflash.as_ref().map(|dm| {
            (
                DRAFT_RESERVE_WINDOWS * dm.context_window().div_ceil(DRAFT_PAGE_ROWS),
                dm.context_page_len(),
            )
        });
        loop {
            if mem_logged.elapsed() >= MEM_LOG_EVERY {
                mem_logged = Instant::now();
                self.log_memory(&st);
            }
            if published.is_none_or(|t| t.elapsed() >= GAUGES_EVERY) {
                published = Some(Instant::now());
                self.publish(&st);
            }
            st.store.feed(&self.b, &st.lanes[0].session, draft);
            if velox_core::parked::overdrawn() {
                self.settle_room(&mut st, &active);
            }
            settle_slots(&mut slots, &active, &mut outbox);
            // New requests; while idle, pin context-store storage between them.
            loop {
                let mut q = queue.jobs.lock().expect("queue lock");
                let stop = queue.stop.load(Ordering::SeqCst);
                if !q.is_empty() || !active.is_empty() || !waiting.is_empty() || stop {
                    for m in q.drain(..) {
                        match m {
                            Msg::Job(j) => waiting.push_back(j),
                            Msg::Slot(c) => calls.push(c),
                            Msg::Clip(c) => clip_calls.push(c),
                            Msg::Wemm(c) => wemm_calls.push(c),
                            Msg::Match(c) => match_calls.push(c),
                            Msg::Rerank(c) => rerank_calls.push(c),
                            Msg::Sam3(c) => sam3_calls.push(c),
                        }
                    }
                    drop(q);
                    // Between forward calls, with the queue released: a coarse stage is a few
                    // tens of milliseconds and its caller is waiting on it.
                    for c in clip_calls.drain(..) {
                        let need = self.clip.as_ref().map_or(0, |m| m.model.read().expect("clip lock").parked_bytes());
                        let room = self.room_for(&mut st, &active, need);
                        self.run_clip(c, room.is_some());
                    }
                    for c in wemm_calls.drain(..) {
                        if let Some(w) = &self.wemm {
                            let room = self.room_for(&mut st, &active, w.parked_bytes(&c));
                            w.run(&self.b, c, st.ws.scratch_chunks(), room.is_some());
                        }
                    }
                    for c in rerank_calls.drain(..) {
                        let model = if c.text { &self.text_rerank } else { &self.rerank };
                        let need = model
                            .as_ref()
                            .map_or(0, |r| r.model.lock().expect("reranker lock").parked_bytes(&self.b));
                        let room = self.room_for(&mut st, &active, need);
                        self.run_rerank(c, st.ws.scratch_chunks(), room.is_some());
                    }
                    for c in match_calls.drain(..) {
                        if let Some(m) = &self.matcher {
                            let need = m.model.lock().expect("matcher lock").parked_bytes();
                            let room = self.room_for(&mut st, &active, need);
                            m.run(&self.b, c, st.ws.scratch_chunks(), room.is_some());
                        }
                    }
                    for c in sam3_calls.drain(..) {
                        let need = self.sam3.as_ref().map_or(0, |s| s.model.lock().expect("sam3 lock").parked_bytes());
                        let _room = self.room_for(&mut st, &active, need);
                        self.run_sam3(c);
                    }
                    break;
                }
                drop(q);
                if let Err(e) = st.store.persist(&self.b) {
                    eprintln!("disk context: {e}");
                }
                // One drafter window of context pages: a capture that saves the drafter context
                // does not allocate pinned memory on the request path.
                let more = match st.store.top_up(&self.b, &st.lanes[0].session, draft) {
                    Ok(m) => m,
                    Err(e) => {
                        eprintln!("context store: reserve allocation failed: {e}");
                        false
                    }
                };
                if !more {
                    // The state the last request left, which holds until the next one.
                    self.publish(&st);
                    self.publish_slots(&slots, &active, waiting.len(), &mut board);
                    send_slot_answers(&mut outbox);
                    // Woken for the next hold expiry too, so a lapsed hold is released (and
                    // reported) on time while no request comes, and for the window image cache's
                    // next lapse, so an idle server frees it.
                    let lapse = self.window_images.lock().expect("window image cache lock").sweep();
                    let parks = self.park_idle_side();
                    self.settle_room(&mut st, &active);
                    let next = [slots.next_deadline(), lapse, parks]
                        .into_iter()
                        .flatten()
                        .min();
                    let q = queue.jobs.lock().expect("queue lock");
                    match next {
                        Some(at) => {
                            let left = at.saturating_duration_since(Instant::now());
                            let _q = queue
                                .cv
                                .wait_timeout_while(q, left, idle)
                                .expect("queue lock");
                        }
                        None => {
                            let _q = queue.cv.wait_while(q, idle).expect("queue lock");
                        }
                    }
                    settle_slots(&mut slots, &active, &mut outbox);
                }
            }
            if queue.stop.load(Ordering::SeqCst) {
                let gone = || ApiError {
                    status: 503,
                    kind: "server_error",
                    code: "shutting_down",
                    message: "engine stopped".into(),
                };
                for j in waiting.drain(..).chain(active.drain(..).map(|a| a.job)) {
                    let _ = j.reply.send(Reply::Done(Err(gone())));
                }
                // Pending reserve calls are answered by their dropped channels.
                return;
            }
            for c in calls.drain(..) {
                self.slot_call(&mut slots, &st, &active, c, &mut outbox);
            }
            if let Err(e) = self.drop_abandoned(&mut st, &mut waiting, &mut active) {
                // The device is failing; the next round reports it to the requests still here.
                eprintln!("[cancelled] waiting for the device failed: {e}");
            }
            // Admission. Requests carrying a token that holds a lane go first, each straight to
            // its lane once that is free. The others take free lanes no token holds, in arrival
            // order: an outsider that cannot be admitted (attention memory) stops the outsiders
            // only, so a large prompt is not overtaken forever, and it never blocks a holder.
            loop {
                if waiting.is_empty() || (!self.batchable() && !active.is_empty()) {
                    break;
                }
                let now = Instant::now();
                let busy: Vec<usize> = active.iter().map(|a| a.lane).collect();
                // What the running requests still back up to their prompt (and output room).
                let reserved: usize = active
                    .iter()
                    .map(|a| {
                        st.lanes[a.lane]
                            .session
                            .kv_need(a.job.p.keys.len() + KV_TRIM_SLACK)
                    })
                    .sum();
                let held = slots.held_lanes(now);
                let lane_of = |j: &Job| j.slot.as_deref().and_then(|t| slots.lane_of(t, now));
                let mut pick = None;
                for (i, job) in waiting.iter().enumerate() {
                    let Some(li) = lane_of(job) else { continue };
                    if !busy.contains(&li)
                        && self.kv_room(&mut st, li, job.p.keys.len(), &busy, reserved, &held)
                    {
                        pick = Some((i, li, true));
                        break;
                    }
                }
                // Compute priority (see `round`): while a holder's request runs (prompt or
                // decode), outsiders wait here; their admission (state restore, vision encode)
                // and prefill would ride in the holder's forward passes and delay it.
                let holder_active = active.iter().any(|a| a.held);
                if holder_active || waiting.iter().any(|j| lane_of(j).is_some()) {
                    holder_seen = Some(now);
                }
                if pick.is_none() && !holder_active {
                    if let Some(i) = waiting.iter().position(|j| lane_of(j).is_none()) {
                        // A large-image outsider while a holder is in use: wait for a quiet
                        // window (bounded), keeping arrival order among outsiders.
                        let job = &waiting[i];
                        let patches = image_patches(job);
                        let defer = patches > LARGE_IMAGE_PATCHES
                            && !held.is_empty()
                            && holder_seen.is_some_and(|t| now.duration_since(t) < HOLDER_RECENT)
                            && now.duration_since(job.queued) < OUTSIDER_MAX_DEFER;
                        if defer {
                            if deferred_logged != Some(job.queued) {
                                deferred_logged = Some(job.queued);
                                eprintln!(
                                    "[slots] outsider with {patches} image patches waits for the holder (at most {} s)",
                                    OUTSIDER_MAX_DEFER.as_secs()
                                );
                            }
                            break;
                        }
                        let mut closed = busy.clone();
                        closed.extend_from_slice(&held);
                        let keys = &waiting[i].p.keys;
                        if let Some(li) = Self::pick_lane(&st.lanes, &closed, keys) {
                            if self.kv_room(&mut st, li, keys.len(), &busy, reserved, &held) {
                                pick = Some((i, li, false));
                            }
                        }
                    }
                }
                let Some((i, li, on_hold)) = pick else {
                    break;
                };
                let job = waiting.remove(i).expect("picked");
                match self.begin(&mut st, li, job) {
                    Ok(mut a) => {
                        a.held = on_hold;
                        active.push(a);
                        if let Err(e) = self.evict_heads(&mut st, li) {
                            eprintln!("context store: moving a chain head failed: {e}");
                        }
                    }
                    Err((job, e)) => {
                        let _ = job.reply.send(Reply::Done(Err(e)));
                    }
                }
            }
            // A holder's running request is use of its hold: it lapses only once idle.
            let (now, now_ms) = (Instant::now(), unix_ms());
            for a in active.iter().filter(|a| a.held) {
                slots.touch(a.lane, now, now_ms);
            }
            self.publish_slots(&slots, &active, waiting.len(), &mut board);
            send_slot_answers(&mut outbox);
            if active.is_empty() {
                if !waiting.is_empty() {
                    // Nothing admissible with every lane free cannot happen (a lane is never
                    // held for everyone, and kv_room lends to a lone request); should it, wait
                    // for news or a hold to lapse instead of spinning.
                    let q = queue.jobs.lock().expect("queue lock");
                    let _q = queue
                        .cv
                        .wait_timeout_while(q, Duration::from_millis(20), idle)
                        .expect("queue lock");
                }
                continue;
            }
            if let Err(e) = self.round(&mut st, &mut active) {
                // A device error leaves every decoding lane in an unknown state.
                for a in active.drain(..) {
                    let lane = &mut st.lanes[a.lane];
                    lane.keys.clear();
                    lane.checkpoints.clear();
                    let _ = a.job.reply.send(Reply::Done(Err(e.clone())));
                }
                continue;
            }
            // Streaming jobs get the tokens this round committed.
            for a in active.iter_mut() {
                a.send_new();
            }
            let (done, rest): (Vec<Active<B>>, Vec<Active<B>>) =
                active.drain(..).partition(|a| a.finish.is_some());
            active = rest;
            for a in done {
                self.complete(&st, a);
            }
        }
    }

    /// Drops the requests whose caller is gone, between two rounds: waiting ones are never
    /// admitted, running ones free their lane for the next request.
    fn drop_abandoned(
        &self,
        st: &mut Lanes<B>,
        waiting: &mut VecDeque<Job>,
        active: &mut Vec<Active<B>>,
    ) -> Result<(), CoreError> {
        waiting.retain(|j| !j.abandoned());
        if !active.iter().any(|a| a.job.abandoned()) {
            return Ok(());
        }
        // Its queued drafts belong to lanes that may no longer decode.
        st.ahead = None;
        // A prompt chunk may still be running: its image rows are freed and its checkpoints
        // reused below.
        let synced = self.b.synchronize();
        let (gone, rest): (Vec<Active<B>>, Vec<Active<B>>) =
            active.drain(..).partition(|a| a.job.abandoned());
        *active = rest;
        for a in gone {
            // Decoding: the lane's keys are exactly what its state holds, as after a request that
            // ended by itself. Mid-prompt: they still end where the prompt resumed, behind the
            // state, so the next request restores a checkpoint (see `reuse`).
            eprintln!(
                "[cancelled] lane {} freed after {} output tokens{}",
                a.lane,
                a.out.len(),
                if a.pre.is_some() { ", mid-prompt" } else { "" }
            );
            if let Some(pre) = a.pre {
                st.spare.extend(pre.snaps);
            }
        }
        trim_spare(&mut st.spare, DEVICE_SPARE);
        synced
    }

    /// Handles a reserved-slot call (see `slots`).
    fn slot_call(
        &self,
        slots: &mut Reservations<SlotReply>,
        st: &Lanes<B>,
        active: &[Active<B>],
        call: SlotCall,
        outbox: &mut SlotOutbox,
    ) {
        let now = Instant::now();
        match call {
            SlotCall::Reserve {
                token,
                duration,
                wait,
                reply,
            } => {
                // Idle lanes first (least recently used: the conversation least likely to
                // return), then the busy lane that frees soonest.
                let rank = |l: usize| match active
                    .iter()
                    .filter(|a| a.lane == l)
                    .map(Active::remaining)
                    .max()
                {
                    None => (0, st.lanes[l].last_used),
                    Some(left) => (1, left),
                };
                let answer = slots.reserve(
                    &token,
                    duration,
                    wait,
                    now,
                    unix_ms(),
                    reply,
                    rank,
                    |l, t| outsider_on(active, l, t),
                );
                if let Some((reply, r)) = answer {
                    outbox.push((reply, r.map(slot_grant)));
                }
            }
            SlotCall::Release { token, reply } => {
                let found = match slots.release(&token, now) {
                    Some(waiters) => {
                        for w in waiters {
                            outbox.push((w, Err(SlotError::Released)));
                        }
                        true
                    }
                    None => false,
                };
                let _ = reply.send(found);
            }
        }
    }

    /// Refreshes the [`SlotBoard`]: load gauges every time, the hold list when it changed.
    fn publish_slots(
        &self,
        slots: &Reservations<SlotReply>,
        active: &[Active<B>],
        waiting: usize,
        last: &mut Option<Vec<SlotHold>>,
    ) {
        self.gauges.scratch_allocations.store(self.b.scratch_growth().1, Ordering::Relaxed);
        let g = &self.slots;
        let holds: Vec<SlotHold> = slots
            .view(Instant::now())
            .into_iter()
            .map(|h| SlotHold {
                busy: active.iter().any(|a| a.lane == h.lane),
                token: h.token,
                lane: h.lane,
                expires_at_ms: h.expires_ms,
            })
            .collect();
        g.holds.store(holds.len() as u64, Ordering::Relaxed);
        g.queue.store(waiting as u64, Ordering::Relaxed);
        g.busy.store(active.len() as u64, Ordering::Relaxed);
        if last.as_ref() != Some(&holds) {
            if let Ok(mut s) = g.status.lock() {
                s.holds = holds.clone();
            }
            *last = Some(holds);
        }
    }

    /// Keeps device checkpoints on the [`DEVICE_HEADS`] most recently admitted lanes: older lanes'
    /// chain heads go to the context store (their KV rows are still in the lane) and their storage
    /// to the shared spares.
    fn evict_heads(&self, st: &mut Lanes<B>, current: usize) -> Result<(), CoreError> {
        let Lanes {
            lanes,
            store,
            spare,
            ..
        } = st;
        loop {
            let holders: Vec<usize> = (0..lanes.len())
                .filter(|&i| !lanes[i].checkpoints.is_empty())
                .collect();
            if holders.len() <= DEVICE_HEADS {
                break;
            }
            let Some(j) = holders
                .into_iter()
                .filter(|&i| i != current)
                .min_by_key(|&i| lanes[i].last_used)
            else {
                break;
            };
            let lane = &mut lanes[j];
            for cp in std::mem::take(&mut lane.checkpoints) {
                if store.enabled()
                    && !lane.scored
                    && cp.pos >= MIN_CAPTURE
                    && cp.pos <= lane.keys.len()
                    && !store.holds(&lane.keys[..cp.pos])
                {
                    let drafter = self.drafter_context(lane);
                    store.insert(
                        &self.b,
                        &lane.session,
                        &lane.keys,
                        &cp,
                        false,
                        lane.chain,
                        drafter,
                    )?;
                }
                spare.push(cp);
            }
        }
        trim_spare(spare, DEVICE_SPARE);
        Ok(())
    }

    /// A free lane for a prompt of `keys`: the one that can reuse the most, else one whose latest
    /// request was a scoring one (nothing there is kept for later), else the least recently used
    /// (its conversation is the least likely to come back soon; its chain head goes to the
    /// context store when the new request takes it).
    fn pick_lane(lanes: &[Lane<B>], busy: &[usize], keys: &[u32]) -> Option<usize> {
        let free: Vec<usize> = (0..lanes.len()).filter(|i| !busy.contains(i)).collect();
        let (best, shared) = free
            .iter()
            .map(|&i| (i, common_prefix(&lanes[i].keys, keys)))
            .max_by_key(|&(i, s)| (s, std::cmp::Reverse(i)))?;
        if shared >= MIN_REUSE {
            return Some(best);
        }
        free.into_iter()
            .min_by_key(|&i| (!lanes[i].scored, lanes[i].last_used))
    }

    /// Takes `job` onto lane `li`: restores the best reusable state and prepares the prefill of the
    /// rest (vision embeddings, checkpoint storage). The prompt is then fed by [`Self::prefill_rest`]
    /// or chunk by chunk alongside other requests' decoding (see `batch_round`).
    fn begin(&self, st: &mut Lanes<B>, li: usize, job: Job) -> Result<Active<B>, (Job, ApiError)> {
        let debug = std::env::var_os("VELOX_DEBUG_PREFIX").is_some();
        // Queued for the lanes' last requests.
        st.ahead = None;
        let Lanes {
            lanes,
            store,
            clock,
            spare: pool,
            share,
            ..
        } = st;
        *clock += 1;
        let lane = &mut lanes[li];
        lane.last_used = *clock;
        // The lane works with the shared spare storage while it is set up.
        lane.spare.append(pool);
        let p = &job.p;
        let t0 = Instant::now();
        if debug {
            let shared = common_prefix(&lane.keys, &p.keys);
            let cps: Vec<usize> = lane.checkpoints.iter().map(|c| c.pos).collect();
            eprintln!(
                "[prefix] lane {li} prompt {} held {} pos {} shared {} checkpoints {:?} next {:?} store [{}]",
                p.keys.len(),
                lane.keys.len(),
                lane.session.pos,
                shared,
                cps,
                self.checkpoint_positions(&p.ids, 0),
                store.describe()
            );
        }
        match lane.drafter.as_mut() {
            Some(Drafter::Mtp(m)) => m.reset(),
            Some(Drafter::DFlash(d)) => d.reset(),
            Some(Drafter::DSpine2(_)) => self.model.dspine2_reset(&mut lane.session),
            None => {}
        }
        // Admission phase timings for the debug log.
        let ph: std::cell::RefCell<Vec<(&'static str, f64)>> = std::cell::RefCell::new(Vec::new());
        let tp = std::cell::Cell::new(Instant::now());
        let mark = |name: &'static str| {
            ph.borrow_mut().push((name, tp.get().elapsed().as_secs_f64() * 1e3));
            tp.set(Instant::now());
        };
        store.tick();
        // Hot entries the previous requests stored go to disk in the background.
        if let Err(e) = store.persist(&self.b) {
            eprintln!("disk context: {e}");
        }
        mark("persist");
        // System One scoring may stop early (any prefix serves it, full depth or not); a chat prompt
        // only resumes from state that ran every layer.
        let depth = job.score.as_ref().and_then(|s| s.layers);
        // State past `full_upto` ran `part_depth` layers: it serves a prompt that runs no more.
        if lane.full_upto < lane.keys.len() && depth.map_or(true, |d| d > lane.part_depth) {
            let upto = lane.full_upto;
            lane.keys.truncate(upto);
            let (keep, stale): (Vec<_>, Vec<_>) =
                lane.checkpoints.drain(..).partition(|c| c.pos <= upto);
            lane.checkpoints = keep;
            lane.spare.extend(stale);
        }
        lane.session.layers = depth;
        let shared = common_prefix(&lane.keys, &p.keys);
        let r = (|| -> Result<Prefill<B>, CoreError> {
            if store.enabled() {
                self.capture_head(lane, store, shared.min(p.keys.len() - 1))?;
            }
            mark("capture");
            let scoring = job.score.is_some();
            lane.scored = scoring;
            // Windows follow a prompt that is complete as a state: it may come whole from one.
            let whole = job.score.as_ref().is_some_and(|s| !s.windows.is_empty());
            let fresh = starts_fresh(job.score.as_ref(), score_reuse());
            let (start, adopted) = if fresh {
                lane.session.stream_resume(&self.b, shared, (0, p.keys.len()))?;
                lane.session.restore(&self.b, &lane.zero)?;
                (0, None)
            } else {
                let least = if scoring { 0 } else { MIN_RESUME };
                self.reuse(lane, store, share, &p.keys, whole, least)?
            };
            lane.full_upto = match depth {
                Some(_) => lane.full_upto.min(start),
                None => usize::MAX,
            };
            if let Some(d) = depth {
                // Past `full_upto` the state ran at least `d` layers before and exactly `d` from here.
                lane.part_depth = d;
            }
            mark("reuse");
            lane.chain = store.resumed(&p.keys, start, adopted, scoring);
            if scoring {
                // A scoring prompt is fed without the drafter (nothing is drafted after it), so
                // the drafter's context ends where the prompt resumes.
                if let (Some(Drafter::DFlash(d)), Some(dm)) =
                    (lane.drafter.as_mut(), self.dflash.as_ref())
                {
                    d.forget(dm, start);
                }
            }
            if adopted.is_some() && debug {
                eprintln!(
                    "[store] lane {li} resumed at {start} ({} entries, {:.2} GB; {} on disk)",
                    store.len(),
                    store.bytes(&self.b) as f64 / 1e9,
                    store.disk_len()
                );
            }
            // Checkpoints still valid for this prompt are the lane's own inside the shared prefix.
            let (keep, stale): (Vec<_>, Vec<_>) = lane
                .checkpoints
                .drain(..)
                .partition(|c| c.pos <= start && c.pos <= shared);
            lane.checkpoints = keep;
            lane.spare.extend(stale);
            lane.keys = p.keys[..start].to_vec();
            // No checkpoint left reaches past `start`, so rows past this prompt hold nothing.
            let trimmed = lane
                .session
                .trim_kv(&self.b, p.keys.len() + KV_TRIM_SLACK)?;
            // The prompt's rows are backed now rather than as its chunks run, so the next
            // admission's room check (`kv_room`) sees this request's share of the pool taken.
            lane.session.reserve_kv(&self.b, p.keys.len())?;
            mark("kv");
            if trimmed > 0 && debug {
                eprintln!(
                    "[kv] lane {li} returned {trimmed} chunks, {:.2} GB backed",
                    lane.session.kv_bytes(&self.b) as f64 / 1e9
                );
            }
            let mut anchors = self.checkpoint_positions(&p.ids, 0);
            anchors.truncate(2);
            lane.offered.clear();
            if let Some(s) = &job.score {
                // Each scoring prompt differs in the text it judges, so it stores only roots
                // earlier requests had too, and only over colder entries (`ContextStore::offer`).
                // Never states that skipped layers: chat could not resume from them.
                if store.enabled()
                    && self.cfg.host_checkpoints
                    && depth.is_none()
                    && !s.follows
                    && !fresh
                {
                    for &pos in anchors.iter().filter(|&&pos| pos >= STORE_GAIN) {
                        if let Some(heat) = store.offer(&self.b, &lane.session, &p.keys[..pos]) {
                            lane.offered.push((pos, heat));
                        }
                    }
                }
                anchors = lane.offered.iter().map(|&(pos, _)| pos).collect();
            }
            let fork = job.score.as_ref().and_then(|s| s.fork);
            self.begin_prefill(
                lane,
                store,
                p,
                &job.images,
                start,
                anchors,
                fork,
                scoring,
                t0,
            )
        })();
        mark("prefill_setup");
        trim_spare(&mut lane.spare, DEVICE_SPARE);
        pool.append(&mut lane.spare);
        if debug {
            // Admission runs on the engine thread between rounds; with VELOX_DEBUG_BATCH its GPU
            // work (state restore, vision encode) is waited for so the time is the whole cost.
            if std::env::var_os("VELOX_DEBUG_BATCH").is_some() {
                let _ = self.b.synchronize();
            }
            eprintln!(
                "[admit] lane {li} from {} in {:.1} ms, queued {:.1} ms, phases {}",
                r.as_ref().map_or(0, |pre| pre.start),
                t0.elapsed().as_secs_f64() * 1e3,
                t0.duration_since(job.queued).as_secs_f64() * 1e3,
                ph.borrow().iter().map(|(n, ms)| format!("{n}={ms:.0}")).collect::<Vec<_>>().join(" ")
            );
        }
        let queue_ms = t0.duration_since(job.queued).as_secs_f64() * 1e3;
        match r {
            Ok(pre) => Ok(Active {
                job,
                lane: li,
                out: Vec::new(),
                sent: 0,
                c: 0,
                finish: None,
                start: pre.start,
                queue_ms,
                prompt_ms: 0.0,
                t1: Instant::now(),
                mtp_row0: 0,
                mtp_kept: Vec::new(),
                cands: Vec::new(),
                pre: Some(pre),
                scores: Vec::new(),
                rode: None,
                opened: false,
                params: ParamState::default(),
                thought: None,
                held: false,
            }),
            Err(e) => {
                lane.keys.clear();
                lane.checkpoints.clear();
                Err((job, core(e)))
            }
        }
    }

    /// The prompt is in the lane's state: checkpoints placed, the first token sampled from
    /// `cands`; the request decodes from the next round on. A scoring request is scored here
    /// instead and finishes.
    fn finish_prefill(
        &self,
        st: &mut Lanes<B>,
        a: &mut Active<B>,
        cands: Vec<(u32, f32)>,
    ) -> Result<(), CoreError> {
        let debug = std::env::var_os("VELOX_DEBUG_PREFIX").is_some();
        let pre = a.pre.take().expect("a prefilling request");
        let Lanes {
            ws,
            lanes,
            store,
            spare: pool,
            share,
            sw,
            ..
        } = st;
        let lane = &mut lanes[a.lane];
        let p = &a.job.p;
        lane.spare.append(pool);
        lane.keys.extend_from_slice(&p.keys[pre.start..]);
        // The prompt's full chunks become mappable by other lanes on the same prefix.
        lane.session
            .publish_kv(share, &p.keys[..p.keys.len().min(lane.full_upto)]);
        lane.checkpoints.extend(pre.snaps);
        let placed = if self.cfg.host_checkpoints {
            self.place_checkpoints(lane, store, &pre.anchors, p.keys.len() - 1, pre.start)
        } else {
            Self::prune_checkpoints(
                &mut lane.checkpoints,
                &mut lane.spare,
                self.cfg.max_checkpoints,
                pre.start + 1,
            );
            Ok(())
        };
        trim_spare(&mut lane.spare, DEVICE_SPARE);
        pool.append(&mut lane.spare);
        placed?;
        a.prompt_ms = pre.t0.elapsed().as_secs_f64() * 1e3;
        if debug {
            eprintln!(
                "[prompt] lane {} {} tokens from {} in {:.1} ms ({} chunks), top {:?}",
                a.lane,
                p.ids.len() - pre.start,
                pre.start,
                a.prompt_ms,
                pre.chunks,
                &cands[..cands.len().min(3)]
            );
        }
        if let Some(s) = &a.job.score {
            // Nothing is sampled. Without windows the scores were read off the prompt's last row
            // (`prefill_rest`, `batch_round`); otherwise every window is scored from the prompt's
            // state, which the lane keeps for the next request. Windows that rode the prompt's
            // last chunk (`prefill_rest`) are scored already.
            if let Some(rode) = a.rode.take() {
                // Some windows rode the prompt's last chunk: the others now, then every window's
                // scores in window order.
                let t0 = Instant::now();
                let c = s.candidates.len();
                let rest: Vec<usize> = (0..s.windows.len()).filter(|i| !rode.contains(i)).collect();
                let refs: Vec<&[u32]> = rest.iter().map(|&i| &s.windows[i][..]).collect();
                let more = self.model.score_windows(
                    &self.b,
                    &mut lane.session,
                    ws,
                    sw,
                    &refs,
                    &[],
                    &s.candidates,
                    self.fe.public_vocab,
                )?;
                let mut all = vec![0f32; s.windows.len() * c];
                for (j, &i) in rode.iter().enumerate() {
                    all[i * c..(i + 1) * c].copy_from_slice(&a.scores[j * c..(j + 1) * c]);
                }
                for (j, &i) in rest.iter().enumerate() {
                    all[i * c..(i + 1) * c].copy_from_slice(&more[j * c..(j + 1) * c]);
                }
                a.scores = all;
                if debug {
                    eprintln!(
                        "[score] lane {} {} windows rode the prompt, {} more (up to {} tokens) in {:.1} ms",
                        a.lane,
                        rode.len(),
                        refs.len(),
                        refs.iter().map(|w| w.len()).max().unwrap_or(0),
                        t0.elapsed().as_secs_f64() * 1e3
                    );
                }
            } else if !s.windows.is_empty() && a.scores.is_empty() {
                let t0 = Instant::now();
                let refs: Vec<&[u32]> = s.windows.iter().map(|w| &w[..]).collect();
                // Windows that carry an image (System One `each_image`): their vision embeddings,
                // encoded now, go in at the window's placeholders.
                let (bufs, at) = self.encode_window_images(s, &a.job.images, a.lane, t0)?;
                let media = window_media(s, &bufs, &at);
                a.scores = self.model.score_windows(
                    &self.b,
                    &mut lane.session,
                    ws,
                    sw,
                    &refs,
                    &media,
                    &s.candidates,
                    self.fe.public_vocab,
                )?;
                if debug {
                    eprintln!(
                        "[score] lane {} {} windows (up to {} tokens) x {} candidates in {:.1} ms",
                        a.lane,
                        refs.len(),
                        refs.iter().map(|w| w.len()).max().unwrap_or(0),
                        s.candidates.len(),
                        t0.elapsed().as_secs_f64() * 1e3
                    );
                }
            }
            a.finish = Some("score");
            a.t1 = Instant::now();
            return Ok(());
        }
        lane.spec_stats = (0, 0, 0);
        lane.lookup_stats = (0, 0, 0);
        a.c = a.job.sampler.sample(&cands);
        a.cands = cands;
        a.t1 = Instant::now();
        Ok(())
    }

    /// Feeds the next workspace chunk of a prefilling request's prompt (no other request decodes).
    /// One chunk per round: a scoring request that arrives meanwhile is admitted and fed before
    /// the rest of a long prompt (see `round`).
    fn prefill_rest(&self, st: &mut Lanes<B>, a: &mut Active<B>) -> Result<(), CoreError> {
        let cands = {
            let Lanes {
                ws, lanes, dw, sw, ..
            } = &mut *st;
            let lane = &mut lanes[a.lane];
            let pre = a.pre.as_mut().expect("a prefilling request");
            let p = &a.job.p;
            let from = pre.start + pre.done;
            // The same chunks on every card, whatever its workspace holds.
            let widest = widest_chunk(ws.max_tokens(), a.job.score.is_some() && score_shared());
            let n = prefill_chunk_len(p.ids.len() - from, widest, self.model.balanced_chunks());
            let inserts = shift_inserts(&prefill_inserts(&pre.embeds, pre.start, p), pre.done);
            let ids = &p.ids[from..from + n];
            let positions = p.positions.as_ref().map(|v| &v[from..from + n]);
            // The next round's chunk: its n-gram pages are read while this one runs.
            let next = from + n;
            if next < p.ids.len() && next >= 2 {
                let n2 = prefill_chunk_len(p.ids.len() - next, widest, self.model.balanced_chunks());
                self.model.ple_hint(&p.ids[next - 2..next + n2]);
            }
            let Lane {
                session, drafter, ..
            } = &mut *lane;
            session.set_ple_context(&p.ids[..from]);
            // Nothing is drafted after a scoring prompt (see `begin`).
            match drafter.as_mut().filter(|_| a.job.score.is_none()) {
                Some(dr) => {
                    let (row0, delta) = (session.pos, session.rope_delta);
                    let model = &self.model;
                    let dflash = self.dflash.as_ref();
                    let b = &self.b;
                    let mut dw = dw.as_mut();
                    model.advance_rows(
                        b,
                        session,
                        ws,
                        ids,
                        positions,
                        &inserts,
                        &mut pre.snaps,
                        &mut |ws, base, t| {
                            let rows = positions.map(|v| &v[base..base + t]);
                            match &mut *dr {
                                Drafter::Mtp(m) => {
                                    m.prefill_chunk(b, model, ws, row0 + base, t, delta, rows)
                                }
                                Drafter::DFlash(d) => d.prefill_chunk(
                                    b,
                                    dflash.expect("a DFlash drafter has its model"),
                                    dw.as_deref_mut().expect("DFlash lanes have a workspace"),
                                    ws,
                                    row0 + base,
                                    t,
                                ),
                                Drafter::DSpine2(_) => Ok(()),
                            }
                        },
                    )?;
                }
                None => {
                    // A scoring prompt's last chunk takes its windows along when they fit the
                    // pass (`Qwen35Text::advance_score`): no pass of their own afterwards.
                    let mut windows: Vec<&[u32]> = a
                        .job
                        .score
                        .as_ref()
                        .filter(|_| from + n == p.ids.len() && score_ride())
                        .map(|s| s.windows.iter().map(|w| &w[..]).collect())
                        .unwrap_or_default();
                    // Text windows that do not all fit: the longest that do ride along, the rest
                    // get one pass after the prompt (a pass fewer than the prompt's chunk alone,
                    // then every window; the scores are the same).
                    let text_windows = a.job.score.as_ref().is_some_and(|s| s.media.iter().all(Option::is_none));
                    if text_windows
                        && windows.len() > 1
                        && !self.model.rides_score(&self.b, session, ws, sw, n, &windows)
                    {
                        let mut order: Vec<usize> = (0..windows.len()).collect();
                        order.sort_by_key(|&i| std::cmp::Reverse(windows[i].len()));
                        let fits = |k: usize| {
                            let sub: Vec<&[u32]> = order[..k].iter().map(|&i| windows[i]).collect();
                            self.model.rides_score(&self.b, session, ws, sw, n, &sub)
                        };
                        let mut k = 0;
                        while k < order.len() - 1 && fits(k + 1) {
                            k += 1;
                        }
                        if k > 0 {
                            order.truncate(k);
                            windows = order.iter().map(|&i| windows[i]).collect();
                            a.rode = Some(order);
                        } else {
                            windows.clear();
                        }
                    }
                    match a.job.score.as_ref().filter(|_| {
                        self.model
                            .rides_score(&self.b, session, ws, sw, n, &windows)
                    }) {
                        Some(s) => {
                            let t0 = Instant::now();
                            // Window images (each_image) are encoded now and ride along.
                            let (bufs, at) =
                                self.encode_window_images(s, &a.job.images, a.lane, t0)?;
                            let media = window_media(s, &bufs, &at);
                            a.scores = self.model.advance_score(
                                &self.b,
                                session,
                                ws,
                                sw,
                                ids,
                                positions,
                                &inserts,
                                &mut pre.snaps,
                                &windows,
                                &media,
                                &s.candidates,
                                self.fe.public_vocab,
                            )?;
                            if std::env::var_os("VELOX_DEBUG_PREFIX").is_some() {
                                eprintln!(
                                    "[score] lane {} {} windows (up to {} tokens) x {} candidates \
                                     rode the prompt's last chunk ({n} tokens) in {:.1} ms",
                                    a.lane,
                                    windows.len(),
                                    windows.iter().map(|w| w.len()).max().unwrap_or(0),
                                    s.candidates.len(),
                                    t0.elapsed().as_secs_f64() * 1e3
                                );
                            }
                        }
                        None => self.model.advance_snap(
                            &self.b,
                            session,
                            ws,
                            ids,
                            positions,
                            &inserts,
                            &mut pre.snaps,
                        )?,
                    }
                }
            }
            pre.done += n;
            pre.chunks += 1;
            if next < p.ids.len() {
                let n2 = prefill_chunk_len(p.ids.len() - next, widest, self.model.balanced_chunks());
                self.model.embed_hint(&self.b, &p.ids[next..next + n2])?;
            }
            if from + n < p.ids.len() {
                return Ok(());
            }
            match a.job.score.as_ref().filter(|s| s.windows.is_empty()) {
                Some(s) => {
                    a.scores = self.model.last_logprobs(
                        &self.b,
                        ws,
                        &s.candidates,
                        self.fe.public_vocab,
                    )?;
                    Vec::new()
                }
                None => self
                    .model
                    .candidates(&self.b, ws, CANDIDATES, self.fe.public_vocab)?,
            }
        };
        self.finish_prefill(st, a, cands)
    }

    /// Hands a finished request back to its HTTP thread.
    fn complete(&self, st: &Lanes<B>, a: Active<B>) {
        let predicted_ms = a.t1.elapsed().as_secs_f64() * 1e3;
        let lane = &st.lanes[a.lane];
        if std::env::var_os("VELOX_DEBUG_PREFIX").is_some() && lane.drafter.is_some() {
            let (rounds, drafted, accepted) = lane.spec_stats;
            let (lr, ld, la) = lane.lookup_stats;
            eprintln!(
                "[decode] lane {} {} tokens in {predicted_ms:.0} ms, {rounds} rounds, accepted {accepted}/{drafted} drafts, {:.2} tokens/round; lookup {lr} rounds, accepted {la}/{ld}",
                a.lane,
                a.out.len(),
                a.out.len() as f64 / rounds.max(1) as f64
            );
            // Cumulative since load: diff consecutive lines for a request's own hit rate.
            if let Some(r) = self.model.expert_report() {
                // Hot set: the share of experts that serves 50 / 80 / 90 / 95 / 99% of the
                // selections counted so far (decode only under --cache-decode-only).
                let cov = self
                    .model
                    .expert_coverage(&[0.5, 0.8, 0.9, 0.95, 0.99])
                    .unwrap_or_default()
                    .iter()
                    .map(|f| format!("{:.1}%", 100.0 * f))
                    .collect::<Vec<_>>()
                    .join(" / ");
                eprintln!(
                    "[experts] hits {} misses {} moves {} resident {} update {:.0} ms; experts for 50/80/90/95/99% of selections: {cov}",
                    r.hits, r.misses, r.moves, r.resident, r.update_ms
                );
            }
        }
        let _ = a.job.reply.send(Reply::Done(Ok(Done {
            out: a.out,
            scores: a.scores,
            finish: a.finish.unwrap_or("length"),
            start: a.start,
            queue_ms: a.queue_ms,
            prompt_ms: a.prompt_ms,
            predicted_ms,
            first_token: a.t1,
            slot: a.held.then_some(a.lane),
        })));
    }

    /// One step for every active request: decoding requests take their pending token, then draft,
    /// verify (batched when several DFlash requests decode) and commit; a prefilling request feeds
    /// its next prompt chunk in the same forward pass, or its whole prompt when nothing decodes.
    /// Scoring and chat requests take turns (see [`ChatTurn`]).
    fn round(&self, st: &mut Lanes<B>, active: &mut [Active<B>]) -> Result<(), ApiError> {
        let holder_on = active.iter().any(|a| a.held && a.finish.is_none());
        let chat = active
            .iter()
            .any(|a| a.job.score.is_none() && a.finish.is_none() && (a.held || !holder_on));
        let hold_scoring = st.chat_turn.holds_scoring(chat);
        let t = Instant::now();
        let mut scoring = Duration::ZERO;
        self.passes(st, active, hold_scoring, &mut scoring)?;
        if chat {
            st.chat_turn.book(t.elapsed(), scoring);
        }
        Ok(())
    }

    /// The passes of one [`Self::round`]. `hold_scoring`: scoring prompts wait. Adds the time of
    /// scoring passes to `scoring`.
    fn passes(
        &self,
        st: &mut Lanes<B>,
        active: &mut [Active<B>],
        hold_scoring: bool,
        scoring: &mut Duration,
    ) -> Result<(), ApiError> {
        // Compute priority for reserved slots: while a holder's request is unfinished, it runs
        // ALONE — every other lane is frozen for these rounds (no prompt chunk, no decode step;
        // its state simply waits) and resumes once the holder is done. Batched with others a
        // decode round costs ~300+ ms instead of ~25 ms, and a prompt chunk riding along costs a
        // whole prefill pass, so letting outsiders share the passes made a holder's 30-token
        // answer take seconds. A holder turn is short, so the outsiders' pause is too.
        let holder_on = active.iter().any(|a| a.held && a.finish.is_none());
        let frozen = |a: &Active<B>| holder_on && !a.held;
        // (A frozen lane must not re-push the token it sampled before the freeze.)
        for a in active.iter_mut().filter(|a| a.pre.is_none() && !frozen(a)) {
            // Steered before this round's forward pass feeds it.
            let c = a.steer(a.c, self.fe.is_eos(a.c));
            a.c = c;
            if self.fe.is_eos(c) {
                a.finish = Some("stop");
                continue;
            }
            a.push(c, &self.fe);
            if a.out.len() >= a.job.max_tokens {
                a.finish = Some("length");
            }
            // The token sampled last round (the first one: at the end of the prefill) goes out
            // now, not after this round's forward pass.
            a.send_new();
        }
        // A scoring prompt already in the lane's state (an exact repeat) is scored right away.
        for a in active.iter_mut() {
            if a.job.score.is_some()
                && a.pre
                    .as_ref()
                    .is_some_and(|p| p.start + p.done == a.job.p.ids.len())
            {
                let t = Instant::now();
                on_kernels_for(&self.b, true, || self.finish_prefill(st, a, Vec::new())).map_err(core)?;
                *scoring += t.elapsed();
            }
        }
        let live: Vec<usize> = (0..active.len())
            .filter(|&i| active[i].pre.is_none() && active[i].finish.is_none() && !frozen(&active[i]))
            .collect();
        let mut dflash: Vec<usize> = live
            .iter()
            .copied()
            .filter(|&i| matches!(st.lanes[active[i].lane].drafter, Some(Drafter::DFlash(_))))
            .collect();
        // Always the same order, so the lanes that decode together replay one recorded pass.
        dflash.sort_unstable_by_key(|&i| active[i].lane);
        // One prompt chunk per round. A reserved slot's prompt goes first (compute priority):
        // while it is fed, every other prompt waits (no outsider is admitted meanwhile either,
        // see `run`), and the other lanes' decode steps keep riding in the same passes. While a
        // holder is unfinished (prompt or decode), outsiders' prompt chunks wait: see `holder_on`
        // above. Otherwise scoring prompts go first, unless chat is owed time (`hold_scoring`): their
        // answer follows right after them, while a chat prompt is followed by its whole decode. Then the prompt with the fewest tokens
        // left: taking the oldest made a short prompt admitted beside a 125K one wait for all of
        // its ~60 chunks (52 s on the RTX 5090 Laptop); finished, the short request decodes and
        // the long prompt's chunks ride with its windows (`batch_round`).
        let prefilling = |i: &usize| active[*i].pre.is_some() && !(hold_scoring && active[*i].job.score.is_some());
        let left = |i: usize| {
            active[i].pre.as_ref().map_or(usize::MAX, |p| {
                active[i].job.p.ids.len().saturating_sub(p.start + p.done)
            })
        };
        let next = (0..active.len())
            .filter(prefilling)
            .find(|&i| active[i].held)
            .or_else(|| {
                if holder_on {
                    return None;
                }
                (0..active.len())
                    .filter(prefilling)
                    .find(|&i| active[i].job.score.is_some())
                    .or_else(|| {
                        (0..active.len())
                            .filter(prefilling)
                            .min_by_key(|&i| left(i))
                    })
            });
        if let Some(pi) = next {
            // An early-exit scoring prompt runs fewer layers than the decode windows, so it is fed alone.
            // One on the shared kernels cannot share a pass with windows on the card's own.
            let early = active[pi]
                .job
                .score
                .as_ref()
                .is_some_and(|s| s.layers.is_some() || score_shared());
            if !dflash.is_empty() && st.bw.is_some() && !early {
                // The next prompt chunk rides with every decoding request's window.
                return self.batch_round(st, active, &dflash, Some(pi));
            }
            st.ahead = None;
            let a = &mut active[pi];
            let t = Instant::now();
            on_kernels_for(&self.b, a.job.score.is_some(), || self.prefill_rest(st, a)).map_err(core)?;
            if a.job.score.is_some() {
                *scoring += t.elapsed();
            }
        }
        if dflash.len() > 1 {
            self.batch_round(st, active, &dflash, None)?;
        } else if let Some(&i) = dflash.first() {
            self.dflash_round(st, &mut active[i])?;
        }
        // DSpine2 requests verify together: one forward pass for the windows that fit it.
        let dspine2: Vec<usize> = live
            .iter()
            .copied()
            .filter(|&i| matches!(st.lanes[active[i].lane].drafter, Some(Drafter::DSpine2(_))))
            .collect();
        if dspine2.len() > 1 {
            self.dspine2_batch_round(st, active, &dspine2)?;
        }
        for &i in live
            .iter()
            .filter(|i| !dflash.contains(i) && !(dspine2.len() > 1 && dspine2.contains(i)))
        {
            match st.lanes[active[i].lane].drafter {
                Some(Drafter::Mtp(_)) => self.mtp_round(st, &mut active[i])?,
                Some(Drafter::DSpine2(_)) => self.dspine2_round(st, &mut active[i])?,
                _ => self.plain_step(st, &mut active[i])?,
            }
        }
        Ok(())
    }

    /// Accepts the drafts of a verified `window` against the target's candidate `rows` (exact
    /// match when greedy, speculative sampling against the proposal `qs` otherwise), appending
    /// them to the output. Returns the kept prefix length and the next token.
    fn accept(
        &self,
        a: &mut Active<B>,
        window: &[u32],
        rows: &[Vec<(u32, f32)>],
        qs: Option<&Vec<Vec<(u32, f32)>>>,
    ) -> (usize, Option<u32>) {
        let mut keep = 1;
        let mut next = None;
        for j in 0..window.len() {
            if j + 1 == window.len() {
                next = Some(a.job.sampler.sample(&rows[j]));
                break;
            }
            let verdict = match qs {
                Some(q) => a.job.sampler.verify_draft_q(&rows[j], window[j + 1], &q[j]),
                None => a.job.sampler.verify_draft(&rows[j], window[j + 1]),
            };
            match verdict {
                Ok(()) => {
                    let d = window[j + 1];
                    let eos = self.fe.is_eos(d);
                    let s = a.steer(d, eos);
                    if s != d {
                        // As if the target had rejected the draft and sampled `s`.
                        next = Some(s);
                        break;
                    }
                    keep += 1;
                    if eos {
                        a.finish = Some("stop");
                        break;
                    }
                    a.push(d, &self.fe);
                    if a.out.len() >= a.job.max_tokens {
                        a.finish = Some("length");
                        break;
                    }
                }
                Err(t) => {
                    next = Some(t);
                    break;
                }
            }
        }
        (keep, next)
    }

    /// The draft window of a DFlash request: the pending token and up to the remaining budget of
    /// drafts, with the proposal distribution of each draft. `queued`: the drafter's step for this
    /// window was queued by the round before.
    #[allow(clippy::type_complexity)]
    fn dflash_window(
        &self,
        lane: &mut Lane<B>,
        dw: &mut DFlashWorkspace<B>,
        ws: &Workspace<B>,
        a: &Active<B>,
        whole: bool,
        queued: bool,
    ) -> Result<(Vec<u32>, Vec<Vec<(u32, f32)>>), ApiError> {
        let dm = self
            .dflash
            .as_ref()
            .expect("a DFlash drafter has its model");
        let Some(Drafter::DFlash(d)) = lane.drafter.as_mut() else {
            unreachable!("caller checked");
        };
        let limit = self.fe.public_vocab;
        let (drafts, qs) = if queued {
            let bc = dm.propose_wait(&self.b, &self.model, dw, 1, d.drafts, limit).map_err(core)?;
            d.pick(dm, &bc[0], a.c, &a.job.sampler)
        } else {
            let pos = lane.session.pos;
            d.draft(&self.b, dm, dw, &self.model, ws, 0, 0, pos, a.c, limit, &a.job.sampler)
                .map_err(core)?
        };
        // `whole`: keep drafts past the request's budget (acceptance stops at the budget anyway),
        // so every window of a batch has the same length.
        let budget = if whole {
            drafts.len()
        } else {
            let tau = self.cfg.draft_tau;
            (a.job.max_tokens - a.out.len()).min(if tau > 0.0 {
                d.confident(tau)
            } else {
                drafts.len()
            })
        };
        let mut window = vec![a.c];
        window.extend(drafts.into_iter().take(budget));
        Ok((window, qs))
    }

    /// Bookkeeping after a request's window was verified and `keep` tokens committed: drafter
    /// context for the kept rows (features at `feat_row` of the verify), its adaptation, the
    /// lane's keys and the next pending token.
    #[allow(clippy::too_many_arguments)]
    fn after_commit(
        &self,
        lane: &mut Lane<B>,
        dw: &mut DFlashWorkspace<B>,
        ws: &Workspace<B>,
        a: &mut Active<B>,
        window: &[u32],
        p: usize,
        keep: usize,
        feat_row: usize,
        next: Option<u32>,
        lookup: bool,
        stored: bool,
    ) -> Result<(), ApiError> {
        let dm = self
            .dflash
            .as_ref()
            .expect("a DFlash drafter has its model");
        let Some(Drafter::DFlash(d)) = lane.drafter.as_mut() else {
            unreachable!("caller checked");
        };
        lane.spec_stats.0 += 1;
        lane.spec_stats.1 += window.len() - 1;
        lane.spec_stats.2 += keep - 1;
        if !stored {
            d.commit_rows(&self.b, dm, dw, ws, feat_row, p, keep)
                .map_err(core)?;
        }
        if lookup {
            // A copied window says nothing about how well DFlash predicts: no adaptation.
            lane.lookup_stats.0 += 1;
            lane.lookup_stats.1 += window.len() - 1;
            lane.lookup_stats.2 += keep - 1;
        } else {
            d.observe(keep - 1);
        }
        lane.keys.extend_from_slice(&window[..keep]);
        if a.finish.is_none() {
            a.c = next.expect("a window ends with a sampled token");
        }
        Ok(())
    }

    /// A single DFlash request's round: the recorded-graph verify path. The GPU never waits for the
    /// host where it can avoid it: the window's context rows are queued behind the verify, before
    /// the verdict, and the next round's drafts right after the verdict, before the commit.
    fn dflash_round(&self, st: &mut Lanes<B>, a: &mut Active<B>) -> Result<(), ApiError> {
        let Lanes { ws, lanes, dw, ahead, .. } = st;
        let dw = dw.as_mut().expect("DFlash lanes have a workspace");
        let lane = &mut lanes[a.lane];
        let limit = self.fe.public_vocab;
        let p = lane.session.pos;
        let drafts = |lane: &Lane<B>| match &lane.drafter {
            Some(Drafter::DFlash(d)) => d.drafts,
            _ => unreachable!("caller checked"),
        };
        let wanted = QueuedDrafts { seqs: vec![(a.lane, p, a.c)], drafts: drafts(lane) };
        // Drafts are queued only when there is nothing to copy.
        let queued = ahead.take().is_some_and(|q| q == wanted);
        let copied = if queued { None } else { self.copied_drafts(lane, a) };
        let lookup = copied.is_some();
        let (window, qs) = match copied {
            Some(drafts) => {
                let qs = drafts.iter().map(|&t| vec![(t, 1.0)]).collect();
                let mut window = vec![a.c];
                window.extend(drafts);
                (window, qs)
            }
            None => self.dflash_window(lane, dw, ws, a, false, queued)?,
        };
        let dm = self.dflash.as_ref().expect("a DFlash drafter has its model");
        let early = single_ahead()
            && dm.cfg.kind == DraftKind::DFlash2
            && self
                .model
                .verify_queue(&self.b, &mut lane.session, ws, &window, CANDIDATES, limit)
                .map_err(core)?;
        let rows = if early {
            if let Some(Drafter::DFlash(d)) = lane.drafter.as_mut() {
                // Every row, before its verdict; the rejected ones are taken back below.
                d.commit_rows(&self.b, dm, dw, ws, 0, p, window.len()).map_err(core)?;
            }
            self.model.verify_wait(&self.b, ws, window.len(), CANDIDATES, limit)
        } else {
            self.model.verify(&self.b, &mut lane.session, ws, &window, CANDIDATES, limit)
        }
        .map_err(core)?;
        let (keep, next) = self.accept(a, &window, &rows, Some(&qs));
        if early {
            if let Some(Drafter::DFlash(d)) = lane.drafter.as_mut() {
                dm.rewind(d.context_mut(), p + keep);
            }
        }
        self.after_commit(lane, dw, ws, a, &window, p, keep, 0, next, lookup, early)?;
        let goes_on = a.finish.is_none() && a.out.len() + 1 < a.job.max_tokens && !self.fe.is_eos(a.c);
        if early && goes_on && self.copied_drafts(lane, a).is_none() {
            let (pos, drafts) = (p + keep, drafts(lane));
            if let Some(Drafter::DFlash(d)) = lane.drafter.as_ref() {
                if pos + drafts < lane.session.capacity {
                    dm.propose_start(&self.b, &self.model, d.context(), dw, a.c, drafts, limit)
                        .map_err(core)?;
                    *ahead = Some(QueuedDrafts { seqs: vec![(a.lane, pos, a.c)], drafts });
                }
            }
        }
        self.model.commit(&self.b, &mut lane.session, ws, keep).map_err(core)
    }

    /// The context's own continuation after the pending token, when a long enough suffix matches:
    /// verified instead of drafts (one-hot proposals: exact speculative sampling). `lane.keys` ends
    /// before the pending token.
    fn copied_drafts(&self, lane: &Lane<B>, a: &Active<B>) -> Option<Vec<u32>> {
        let room = (velox_models::qwen3_5::VERIFY_MAX - 1)
            .min(a.job.max_tokens.saturating_sub(a.out.len()))
            .min(lane.session.capacity.saturating_sub(lane.keys.len() + 1));
        (room > 0)
            .then(|| lookup_draft(&lane.keys, a.c, lookup_min(), room, self.fe.public_vocab))
            .flatten()
    }

    /// Several DFlash requests' round: every window verified in one forward pass, with the next
    /// chunk of the prefilling request `pre` (if any) in the same pass.
    fn batch_round(
        &self,
        st: &mut Lanes<B>,
        active: &mut [Active<B>],
        idx: &[usize],
        pre: Option<usize>,
    ) -> Result<(), ApiError> {
        let timing = std::env::var_os("VELOX_DEBUG_BATCH").is_some();
        let t0 = Instant::now();
        let mut done_prefill = None;
        let (n_rows, tp) = {
            let Lanes {
                ws,
                lanes,
                dw,
                bw,
                ahead: queued_drafts,
                ..
            } = &mut *st;
            let ahead = queued_drafts.take();
            let dw = dw.as_mut().expect("DFlash lanes have a workspace");
            let bw = bw.as_mut().expect("several lanes have a batch workspace");
            // Every sequence drafts the short block (ninfer's fixed 7 drafts): one shape, so one
            // recorded step, and two sequences fit the 16-row tiles a single long window would
            // fill. Long blocks pay off only for a request decoding alone. Windows stay as wide as
            // the backend can replay their attention (`Qwen35Text::batch_window_max`).
            let drafts = idx
                .iter()
                .filter_map(|&i| match &lanes[active[i].lane].drafter {
                    Some(Drafter::DFlash(d)) => Some(d.short_block()),
                    _ => None,
                })
                .min()
                .unwrap_or(1)
                .min(
                    self.model
                        .batch_window_max(&self.b, self.cfg.kv_format)
                        .saturating_sub(1)
                        .max(1),
                );
            let room = idx.iter().all(|&i| {
                lanes[active[i].lane].session.pos + drafts < lanes[active[i].lane].session.capacity
            });
            let mut windows = Vec::with_capacity(idx.len());
            // Rows of each window that are verified (all, or those worth it).
            let mut live: Vec<usize> = Vec::new();
            if idx.len() == 1 || solo_draft() {
                // One drafter at a time: the recorded proposal step.
                for &i in idx {
                    let a = &active[i];
                    let lane = &mut lanes[a.lane];
                    if let Some(Drafter::DFlash(d)) = lane.drafter.as_mut() {
                        d.drafts = drafts;
                    }
                    windows.push(self.dflash_window(lane, dw, ws, a, room, false)?);
                }
            } else {
                // Every drafter in one block forward (one host sync), then each picks its drafts.
                let dm = self
                    .dflash
                    .as_ref()
                    .expect("a DFlash drafter has its model");
                for &i in idx {
                    let lane = &mut lanes[active[i].lane];
                    if let Some(Drafter::DFlash(d)) = lane.drafter.as_mut() {
                        d.drafts = drafts;
                        d.align(dm, lane.session.pos);
                    }
                }
                let wanted = QueuedDrafts {
                    seqs: idx
                        .iter()
                        .map(|&i| (active[i].lane, lanes[active[i].lane].session.pos, active[i].c))
                        .collect(),
                    drafts,
                };
                let proposals = if ahead.as_ref() == Some(&wanted) {
                    dm.propose_wait(&self.b, &self.model, dw, idx.len(), drafts, self.fe.public_vocab)
                        .map_err(core)?
                } else {
                    let states: Vec<&DFlashState<B>> = idx
                        .iter()
                        .map(|&i| match &lanes[active[i].lane].drafter {
                            Some(Drafter::DFlash(d)) => d.context(),
                            _ => unreachable!("caller checked"),
                        })
                        .collect();
                    let anchors: Vec<u32> = idx.iter().map(|&i| active[i].c).collect();
                    dm.propose_batch(
                        &self.b,
                        &self.model,
                        &states,
                        dw,
                        &anchors,
                        drafts,
                        self.fe.public_vocab,
                    )
                    .map_err(core)?
                };
                for (j, &i) in idx.iter().enumerate() {
                    let a = &active[i];
                    let Some(Drafter::DFlash(d)) = lanes[a.lane].drafter.as_mut() else {
                        unreachable!("caller checked");
                    };
                    let (picked, qs) = d.pick(dm, &proposals[j], a.c, &a.job.sampler);
                    let budget = if room {
                        picked.len()
                    } else {
                        a.job.max_tokens - a.out.len()
                    };
                    let mut window = vec![a.c];
                    window.extend(picked.into_iter().take(budget));
                    windows.push((window, qs));
                }
                if room && self.cfg.draft_tau > 0.0 {
                    let conf: Vec<&[f32]> = idx
                        .iter()
                        .map(|&i| match &lanes[active[i].lane].drafter {
                            Some(Drafter::DFlash(d)) => d.confidences(),
                            _ => unreachable!("caller checked"),
                        })
                        .collect();
                    let (n, worth) = spec::batch_drafts(&conf, drafts, batch_cost());
                    for ((window, _), worth) in windows.iter_mut().zip(worth) {
                        window.truncate(n + 1);
                        live.push(window.len().min(worth + 1));
                    }
                }
            }
            if live.is_empty() || pre.is_some() {
                live = windows.iter().map(|(w, _)| w.len()).collect();
            }
            let v: usize = windows.iter().map(|(w, _)| w.len()).sum();
            // Disjoint lanes of this batch, in `idx` order, and the prefilling lane.
            let mut slots: Vec<Option<&mut Lane<B>>> = lanes.iter_mut().map(Some).collect();
            let mut batch: Vec<&mut Lane<B>> = idx
                .iter()
                .map(|&i| slots[active[i].lane].take().expect("one request per lane"))
                .collect();
            let mut plane =
                pre.map(|pi| slots[active[pi].lane].take().expect("one request per lane"));
            let starts: Vec<usize> = batch.iter().map(|l| l.session.pos).collect();
            let t_draft = t0.elapsed();
            let ids: Vec<&[u32]> = windows.iter().map(|(w, _)| &w[..]).collect();
            let mut tp = 0;
            // The drafters' contexts hold every row of the windows already.
            let mut projected = false;
            let rows = match (pre, plane.as_deref_mut()) {
                (Some(pi), Some(pl)) => {
                    let mut pstate = active[pi].pre.take().expect("a prefilling request");
                    let r = (|| -> Result<_, CoreError> {
                        let p = &active[pi].job.p;
                        let from = pstate.start + pstate.done;
                        // Chunks short enough that the decoding requests advance several rounds
                        // during one prompt, long enough to stay compute-bound.
                        tp = (p.ids.len() - from)
                            .min(ws.max_tokens() - v)
                            .min(mixed_chunk());
                        let last = from + tp == p.ids.len();
                        let all = prefill_inserts(&pstate.embeds, pstate.start, p);
                        let inserts = shift_inserts(&all, pstate.done);
                        let row0 = pl.session.pos;
                        let mut sessions: Vec<&mut Session<B>> =
                            batch.iter_mut().map(|l| &mut l.session).collect();
                        ws.set_live(live.clone());
                        let (cands, rows) = self.model.mixed_step(
                            &self.b,
                            PrefillChunk {
                                session: &mut pl.session,
                                ids: &p.ids[from..from + tp],
                                positions: p.positions.as_ref().map(|q| &q[from..from + tp]),
                                inserts: &inserts,
                                snaps: &mut pstate.snaps,
                                candidates: last,
                            },
                            &mut sessions,
                            ws,
                            bw,
                            &ids,
                            CANDIDATES,
                            self.fe.public_vocab,
                        )?;
                        // The prefilling drafter's context for the chunk (features rows 0 .. tp);
                        // nothing is drafted after a scoring prompt.
                        if let (Some(Drafter::DFlash(d)), Some(dm), None) = (
                            pl.drafter.as_mut(),
                            self.dflash.as_ref(),
                            &active[pi].job.score,
                        ) {
                            d.prefill_chunk(&self.b, dm, dw, ws, row0, tp)?;
                        }
                        // A scoring prompt without windows is answered off its last row.
                        let scores = match (&cands, &active[pi].job.score) {
                            (Some(_), Some(s)) if s.windows.is_empty() => {
                                Some(self.model.last_logprobs(
                                    &self.b,
                                    ws,
                                    &s.candidates,
                                    self.fe.public_vocab,
                                )?)
                            }
                            _ => None,
                        };
                        Ok((cands, rows, scores))
                    })();
                    pstate.done += tp;
                    pstate.chunks += 1;
                    active[pi].pre = Some(pstate);
                    let (cands, rows, scores) = r.map_err(core)?;
                    if let Some(scores) = scores {
                        active[pi].scores = scores;
                    }
                    done_prefill = cands.map(|c| (pi, c));
                    rows
                }
                _ => {
                    let mut sessions: Vec<&mut Session<B>> =
                        batch.iter_mut().map(|l| &mut l.session).collect();
                    ws.set_live(live.clone());
                    let limit = self.fe.public_vocab;
                    let queued = self
                        .model
                        .verify_batch_queue(&self.b, &mut sessions, ws, &ids, CANDIDATES, limit)
                        .map_err(core)?;
                    if queued {
                        let dm = self
                            .dflash
                            .as_ref()
                            .expect("a DFlash drafter has its model");
                        // Every row goes into the drafters' contexts before its verdict, while
                        // the GPU would otherwise wait for the host; the rejected ones are taken
                        // back below.
                        let mut seqs = Vec::with_capacity(idx.len());
                        let mut r0 = 0;
                        for (j, lane) in batch.iter_mut().enumerate() {
                            let Some(Drafter::DFlash(d)) = lane.drafter.as_mut() else {
                                unreachable!("caller checked");
                            };
                            let n = windows[j].0.len();
                            seqs.push((d.context_mut(), r0, starts[j], n));
                            r0 += n;
                        }
                        projected = dm.materialize_batch(&self.b, dw, ws, 0, v, &mut seqs).map_err(core)?;
                        self.model.verify_batch_wait(&self.b, ws, &ids, CANDIDATES, limit)
                    } else {
                        self.model
                            .verify_batch(&self.b, &mut sessions, ws, bw, &ids, CANDIDATES, limit)
                    }
                    .map_err(core)?
                }
            };
            let t_verify = t0.elapsed();
            // Window features follow the prefill rows.
            let mut feat_row = tp;
            let mut accepted = Vec::with_capacity(idx.len());
            for (j, &i) in idx.iter().enumerate() {
                let (window, qs) = &windows[j];
                let n = live[j];
                accepted.push(self.accept(&mut active[i], &window[..n], &rows[j][..n], Some(qs)));
            }
            // The drafters' contexts take their kept rows from one projection of every window.
            let stored = idx.len() > 1 && {
                let dm = self
                    .dflash
                    .as_ref()
                    .expect("a DFlash drafter has its model");
                if projected {
                    for (j, lane) in batch.iter_mut().enumerate() {
                        if let Some(Drafter::DFlash(d)) = lane.drafter.as_mut() {
                            dm.rewind(d.context_mut(), starts[j] + accepted[j].0);
                        }
                    }
                }
                let mut seqs = Vec::with_capacity(idx.len());
                let mut r0 = 0;
                for (j, lane) in batch.iter_mut().enumerate() {
                    let Some(Drafter::DFlash(d)) = lane.drafter.as_mut() else {
                        unreachable!("caller checked");
                    };
                    seqs.push((d.context_mut(), r0, starts[j], accepted[j].0));
                    r0 += windows[j].0.len();
                }
                projected || dm.materialize_batch(&self.b, dw, ws, tp, v, &mut seqs).map_err(core)?
            };
            // The next round's drafts go before the commits, which they do not depend on.
            if stored && pre.is_none() && !solo_draft() {
                let seqs: Option<Vec<_>> = idx
                    .iter()
                    .enumerate()
                    .map(|(j, &i)| {
                        let a = &active[i];
                        let (keep, next) = accepted[j];
                        let ends = a.finish.is_some() || a.out.len() + 1 >= a.job.max_tokens;
                        next.filter(|&c| !ends && !self.fe.is_eos(c))
                            .map(|c| (a.lane, starts[j] + keep, c))
                    })
                    .collect();
                if let Some(seqs) = seqs {
                    let dm = self
                        .dflash
                        .as_ref()
                        .expect("a DFlash drafter has its model");
                    let states: Vec<&DFlashState<B>> = batch
                        .iter()
                        .map(|l| match &l.drafter {
                            Some(Drafter::DFlash(d)) => d.context(),
                            _ => unreachable!("caller checked"),
                        })
                        .collect();
                    let anchors: Vec<u32> = seqs.iter().map(|s| s.2).collect();
                    dm.propose_queue(&self.b, &self.model, &states, dw, &anchors, drafts, self.fe.public_vocab)
                        .map_err(core)?;
                    *queued_drafts = Some(QueuedDrafts { seqs, drafts });
                }
            }
            for (j, &i) in idx.iter().enumerate() {
                let a = &mut active[i];
                let (window, _) = &windows[j];
                let (keep, next) = accepted[j];
                let lane = &mut *batch[j];
                self.model
                    .commit_batched(&self.b, &mut lane.session, bw, keep)
                    .map_err(core)?;
                self.after_commit(
                    lane, dw, ws, a, window, starts[j], keep, feat_row, next, false, stored,
                )?;
                feat_row += window.len();
            }
            if timing {
                self.b.synchronize().map_err(core)?;
                let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
                eprintln!(
                    "[batch] {} seqs, {} rows + {tp} prefill: draft {:.1} ms, verify {:.1} ms, commit {:.1} ms",
                    idx.len(),
                    feat_row - tp,
                    ms(t_draft),
                    ms(t_verify - t_draft),
                    ms(t0.elapsed() - t_verify)
                );
            }
            (feat_row - tp, tp)
        };
        let _ = (n_rows, tp);
        if let Some((pi, cands)) = done_prefill {
            self.finish_prefill(st, &mut active[pi], cands)
                .map_err(core)?;
        }
        Ok(())
    }

    /// `VELOX_DSPINE2_TIMING`: DSpine2 rounds log their draft and verify times (synchronizes).
    fn dspine2_timing() -> bool {
        static TIMING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *TIMING.get_or_init(|| std::env::var_os("VELOX_DSPINE2_TIMING").is_some())
    }

    /// The window a DSpine2 request verifies next: the pending token, then (as DFlash's round)
    /// the context's own continuation when a long enough suffix matches (one-hot proposals: exact
    /// speculative sampling), else 7 DSpine2 drafts. Returns it with the proposals (lookups only)
    /// and whether it was a lookup.
    #[allow(clippy::type_complexity)]
    fn dspine2_window(
        &self,
        lane: &mut Lane<B>,
        a: &Active<B>,
    ) -> Result<(Vec<u32>, Option<Vec<Vec<(u32, f32)>>>, bool), ApiError> {
        let start = self.dspine2_start(lane, a, self.cfg.draft_tau)
            .map_err(core)?;
        self.dspine2_finish(lane, a, start, false)
    }

    /// A window's first half: a lookup copy (`Some`), or else the drafter's step queued (`None`;
    /// it may have had nothing to draft).
    fn dspine2_start(
        &self,
        lane: &mut Lane<B>,
        a: &Active<B>,
        stop: f32,
    ) -> velox_core::Result<Option<Vec<u32>>> {
        let limit = self.fe.public_vocab;
        let Lane {
            session,
            keys,
            drafter,
            ..
        } = lane;
        let Some(Drafter::DSpine2(d)) = drafter.as_mut() else {
            unreachable!("caller checked");
        };
        // A copy is at most as long as a draft: its window is then one of the draft windows'
        // shapes (`warm_dspine2` records those), and a 16-row window cost more than it kept
        // (RTX 5090 32 GB, JSONL: 11.6 ms for 6.4 tokens, against 8.8 ms for 7.0 drafted).
        let room = DSPINE2_DRAFTS
            .min(a.job.max_tokens.saturating_sub(a.out.len()))
            .min(session.capacity.saturating_sub(session.pos + 1));
        let copied = (room > 0)
            .then(|| lookup_draft(keys, a.c, lookup_min(), room, limit))
            .flatten();
        if copied.is_none() {
            d.launched = d
                .model
                .launch(&self.b, &self.model, session, &mut d.ws, a.c, stop)?;
        }
        Ok(copied)
    }

    /// A window's second half: the drafts `dspine2_start` copied or queued.
    fn dspine2_finish(
        &self,
        lane: &mut Lane<B>,
        a: &Active<B>,
        copied: Option<Vec<u32>>,
        batched: bool,
    ) -> Result<(Vec<u32>, Option<Vec<Vec<(u32, f32)>>>, bool), ApiError> {
        let Some(Drafter::DSpine2(d)) = lane.drafter.as_mut() else {
            unreachable!("caller checked");
        };
        let lookup = copied.is_some();
        let (drafts, qs) = match copied {
            Some(drafts) => {
                let qs = drafts.iter().map(|&t| vec![(t, 1.0)]).collect();
                (drafts, Some(qs))
            }
            None if std::mem::take(&mut d.launched) => {
                let (mut drafts, conf) = d.model.read(&self.b, &d.ws).map_err(core)?;
                // Only the drafts the lane is sure of go.
                let tau = self.cfg.draft_tau;
                if tau > 0.0 {
                    let mut n = spec::confident_len(&conf, tau);
                    if batched {
                        // Two widths only: a pair of lanes then verifies in one of 4 recorded
                        // shapes (`warm_dspine2`), where any cut length made up to 64.
                        n = if n <= DSPINE2_BATCH_SHORT {
                            DSPINE2_BATCH_SHORT
                        } else {
                            DSPINE2_DRAFTS
                        };
                    }
                    drafts.truncate(n);
                }
                (drafts, None)
            }
            None => (Vec::new(), None),
        };
        let mut window = vec![a.c];
        window.extend(drafts.into_iter().take(a.job.max_tokens - a.out.len()));
        Ok((window, qs, lookup))
    }

    /// Accepts a verified DSpine2 window, counts it and commits the kept prefix (which moves the
    /// session's taps to its last row). Returns the kept length.
    #[allow(clippy::too_many_arguments)]
    fn dspine2_commit(
        &self,
        lane: &mut Lane<B>,
        ws: &mut Workspace<B>,
        a: &mut Active<B>,
        window: &[u32],
        rows: &[Vec<(u32, f32)>],
        qs: Option<&Vec<Vec<(u32, f32)>>>,
        lookup: bool,
    ) -> Result<usize, ApiError> {
        let (keep, next) = self.accept(a, window, rows, qs);
        if window.len() > 1 {
            lane.spec_stats.0 += 1;
            lane.spec_stats.1 += window.len() - 1;
            lane.spec_stats.2 += keep - 1;
            if lookup {
                lane.lookup_stats.0 += 1;
                lane.lookup_stats.1 += window.len() - 1;
                lane.lookup_stats.2 += keep - 1;
            }
        }
        self.model
            .commit(&self.b, &mut lane.session, ws, keep)
            .map_err(core)?;
        lane.keys.extend_from_slice(&window[..keep]);
        if a.finish.is_none() {
            a.c = next.expect("a window ends with a sampled token");
        }
        Ok(keep)
    }

    /// A DSpine2 request's round on its own: drafts 7 tokens after the pending one when the
    /// session holds the taps of its last row (else verifies it alone, which captures them),
    /// verifies, commits.
    fn dspine2_round(&self, st: &mut Lanes<B>, a: &mut Active<B>) -> Result<(), ApiError> {
        let Lanes { ws, lanes, .. } = st;
        let lane = &mut lanes[a.lane];
        let t0 = std::time::Instant::now();
        let (window, qs, lookup) = self.dspine2_window(lane, a)?;
        let t1 = t0.elapsed().as_secs_f64() * 1e3;
        let rows = self
            .model
            .verify(
                &self.b,
                &mut lane.session,
                ws,
                &window,
                CANDIDATES,
                self.fe.public_vocab,
            )
            .map_err(core)?;
        let keep = self.dspine2_commit(lane, ws, a, &window, &rows, qs.as_ref(), lookup)?;
        if Self::dspine2_timing() {
            self.b.synchronize().map_err(core)?;
            let t2 = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[dspine2] draft {t1:.2} ms, verify+commit {:.2} ms, window {}, keep {keep}, lookup {lookup}",
                t2 - t1,
                window.len()
            );
        }
        Ok(())
    }

    /// The round of several DSpine2 requests (`idx`): each drafts, then their windows verify
    /// together (`verify_sessions`: the windows that fit one forward pass share it, so the
    /// weights are read once for all of them), then each commits.
    fn dspine2_batch_round(
        &self,
        st: &mut Lanes<B>,
        active: &mut [Active<B>],
        idx: &[usize],
    ) -> Result<(), ApiError> {
        let Lanes { ws, lanes, .. } = st;
        let t0 = std::time::Instant::now();
        // Several lanes' windows are cut to two widths (`dspine2_finish`), which may keep drafts
        // past the threshold: the walk has to make them all.
        let stop = if idx.len() > 1 { 0.0 } else { self.cfg.draft_tau };
        // The lanes' draft steps are independent: queued as one group, they run at once.
        let mut starts = Vec::with_capacity(idx.len());
        self.b
            .graph_group(&mut || {
                starts.clear();
                for &i in idx {
                    let a = &active[i];
                    starts.push(self.dspine2_start(&mut lanes[a.lane], a, stop)?);
                }
                Ok(())
            })
            .map_err(core)?;
        let mut windows = Vec::with_capacity(idx.len());
        for (&i, copied) in idx.iter().zip(starts) {
            let a = &active[i];
            windows.push(self.dspine2_finish(&mut lanes[a.lane], a, copied, idx.len() > 1)?);
        }
        let t1 = t0.elapsed().as_secs_f64() * 1e3;
        let rows = {
            let mut slots: Vec<Option<&mut Lane<B>>> = lanes.iter_mut().map(Some).collect();
            let mut sessions: Vec<&mut Session<B>> = idx
                .iter()
                .map(|&i| {
                    &mut slots[active[i].lane]
                        .take()
                        .expect("one request per lane")
                        .session
                })
                .collect();
            let ids: Vec<&[u32]> = windows.iter().map(|(w, _, _)| &w[..]).collect();
            self.model
                .verify_sessions(
                    &self.b,
                    &mut sessions,
                    ws,
                    &ids,
                    CANDIDATES,
                    self.fe.public_vocab,
                )
                .map_err(core)?
        };
        let t2 = t0.elapsed().as_secs_f64() * 1e3;
        let mut kept = Vec::with_capacity(idx.len());
        for (j, &i) in idx.iter().enumerate() {
            let a = &mut active[i];
            let (window, qs, lookup) = &windows[j];
            let lane = &mut lanes[a.lane];
            kept.push(self.dspine2_commit(lane, ws, a, window, &rows[j], qs.as_ref(), *lookup)?);
        }
        if Self::dspine2_timing() {
            self.b.synchronize().map_err(core)?;
            let t3 = t0.elapsed().as_secs_f64() * 1e3;
            let lens: Vec<usize> = windows.iter().map(|(w, _, _)| w.len()).collect();
            eprintln!(
                "[dspine2] {} seqs: draft {t1:.2} ms, verify {:.2} ms, commit {:.2} ms, windows {lens:?}, keep {kept:?}",
                idx.len(),
                t2 - t1,
                t3 - t2
            );
        }
        Ok(())
    }

    /// An MTP request's round (one request at a time; see `batchable`).
    fn mtp_round(&self, st: &mut Lanes<B>, a: &mut Active<B>) -> Result<(), ApiError> {
        let Lanes { ws, lanes, .. } = st;
        let lane = &mut lanes[a.lane];
        let limit = self.fe.public_vocab;
        let (b, model) = (&self.b, &self.model);
        let Lane {
            session,
            keys,
            drafter,
            spec_stats,
            ..
        } = lane;
        let Some(Drafter::Mtp(m)) = drafter.as_mut() else {
            unreachable!("caller checked");
        };
        let drafts = m
            .draft(b, model, session, ws, a.mtp_row0, &a.mtp_kept, a.c, limit)
            .map_err(core)?;
        let mut window = vec![a.c];
        window.extend(drafts.into_iter().take(a.job.max_tokens - a.out.len()));
        let p = session.pos;
        let rows = model
            .verify(b, session, ws, &window, CANDIDATES, limit)
            .map_err(core)?;
        let (keep, next) = self.accept(a, &window, &rows, None);
        spec_stats.0 += 1;
        spec_stats.1 += window.len() - 1;
        spec_stats.2 += keep - 1;
        model.commit(b, session, ws, keep).map_err(core)?;
        m.record(keep - 1, window.len() - 1);
        keys.extend_from_slice(&window[..keep]);
        if a.finish.is_none() {
            a.c = next.expect("a window ends with a sampled token");
            a.mtp_row0 = p;
            a.mtp_kept = window[1..keep].to_vec();
        }
        Ok(())
    }

    /// Plain decoding: feed the pending token, sample the next.
    fn plain_step(&self, st: &mut Lanes<B>, a: &mut Active<B>) -> Result<(), ApiError> {
        let Lanes { ws, lanes, .. } = st;
        let lane = &mut lanes[a.lane];
        self.model
            .advance(&self.b, &mut lane.session, ws, &[a.c], None, &[])
            .map_err(core)?;
        lane.keys.push(a.c);
        a.cands = self
            .model
            .candidates(&self.b, ws, CANDIDATES, self.fe.public_vocab)
            .map_err(core)?;
        a.c = a.job.sampler.sample(&a.cands);
        Ok(())
    }

    /// Positions worth checkpointing in `ids` after `after`: every turn boundary (`<|im_start|>`,
    /// where agent loops rewrite history) and the last image.
    fn checkpoint_positions(&self, ids: &[u32], after: usize) -> Vec<usize> {
        let image = self.last_image(ids);
        let turns = ids
            .iter()
            .enumerate()
            .filter(|&(_, &t)| Some(t) == self.special.im_start)
            .map(|(i, _)| i);
        let tail = self.media_tail(ids).unwrap_or(usize::MAX);
        let mut v: Vec<usize> = turns
            .chain(image)
            .filter(|&p| p > after && p < ids.len() && p < tail)
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Position of the last `<|vision_start|>` in `ids`.
    fn last_image(&self, ids: &[u32]) -> Option<usize> {
        self.special
            .vision_start
            .and_then(|t| ids.iter().rposition(|&x| x == t))
    }

    /// With `skip_media_tail`, the position from which no state goes to the context store (the
    /// last image).
    fn media_tail(&self, ids: &[u32]) -> Option<usize> {
        self.last_image(ids).filter(|_| self.cfg.skip_media_tail)
    }

    /// Keeps at most `max` checkpoints, dropping the one closest to its predecessor so the rest
    /// stay spread over the prefix (the oldest and newest are always kept). Checkpoints at or
    /// after `fresh` (taken by the latest prefill, the likeliest to be reused next) go last.
    /// Dropped storage goes to `spare`.
    fn prune_checkpoints(
        checkpoints: &mut Vec<Checkpoint<B>>,
        spare: &mut Vec<Checkpoint<B>>,
        max: usize,
        fresh: usize,
    ) {
        checkpoints.sort_by_key(|c| c.pos);
        while checkpoints.len() > max.max(1) {
            let gap = |i: &usize| checkpoints[*i].pos - checkpoints[i - 1].pos;
            let inner = 1..checkpoints.len() - 1;
            let drop = inner
                .clone()
                .filter(|&i| checkpoints[i].pos < fresh)
                .min_by_key(gap)
                .or_else(|| inner.min_by_key(gap))
                .unwrap_or(0);
            spare.push(checkpoints.remove(drop));
        }
        trim_spare(spare, MAX_SPARE);
    }

    /// Host checkpoint mode, after a prefill: checkpoints at `anchors` (system prompt and task:
    /// what other conversations share) go to the context store as roots, the one at `tail` (the
    /// prompt's end, for exact retries) goes there as an ordinary entry, and the lane keeps only
    /// its deepest other checkpoint (its chain head, the next request's likeliest restore point;
    /// with several lanes, device memory holds about one checkpoint per lane).
    fn place_checkpoints(
        &self,
        lane: &mut Lane<B>,
        store: &mut ContextStore<B>,
        anchors: &[usize],
        tail: usize,
        resumed: usize,
    ) -> Result<(), CoreError> {
        lane.checkpoints.sort_by_key(|c| c.pos);
        let head = lane
            .checkpoints
            .iter()
            .map(|c| c.pos)
            .filter(|&p| p != tail)
            .max();
        let mut behind = None;
        for cp in std::mem::take(&mut lane.checkpoints) {
            if cp.pos == tail && store.enabled() {
                // The prompt's end goes straight to system RAM: only an exact retry resumes there.
                let drafter = self.drafter_context(lane);
                let (id, back) = store.insert_owned(
                    &self.b,
                    &lane.session,
                    &lane.keys,
                    cp,
                    false,
                    None,
                    drafter,
                )?;
                store.mark_tail(id, head.unwrap_or(0));
                lane.spare.extend(back);
                continue;
            }
            if lane.scored {
                // Storage is ready for it, or it waits for a later request: nothing is pinned for
                // a scoring prompt on the request path.
                let offer = lane.offered.iter().find(|&&(pos, _)| pos == cp.pos).copied();
                if let Some((_, heat)) = offer.filter(|_| cp.on_host() || store.has_spare_state()) {
                    let (session, keys) = (&lane.session, &lane.keys);
                    if Some(cp.pos) == head {
                        store.insert_seen(&self.b, session, keys, Src::Copy(&cp), heat)?;
                    } else {
                        let back = store.insert_seen(&self.b, session, keys, Src::Own(cp), heat)?;
                        lane.spare.extend(back);
                        continue;
                    }
                }
            } else if store.enabled()
                && cp.pos >= MIN_REUSE
                && anchors.contains(&cp.pos)
                && !store.holds(&lane.keys[..cp.pos])
            {
                let drafter = self.drafter_context(lane);
                if Some(cp.pos) == head {
                    store.insert(&self.b, &lane.session, &lane.keys, &cp, true, None, drafter)?;
                } else {
                    // Not the head and an anchor (never kept behind): the store owns it now.
                    let (_, back) = store.insert_owned(
                        &self.b,
                        &lane.session,
                        &lane.keys,
                        cp,
                        true,
                        None,
                        drafter,
                    )?;
                    lane.spare.extend(back);
                    continue;
                }
            }
            if Some(cp.pos) == head {
                lane.checkpoints.push(cp);
                continue;
            }
            // The point this request resumed from (the previous step's history point) is behind
            // the new head now: the store keeps it superseded, for a retry or rewind of this step.
            if self.cfg.chain_superseded > 0
                && cp.pos == resumed
                && head.is_some_and(|h| h > cp.pos)
                && cp.pos >= MIN_CAPTURE
                && !anchors.contains(&cp.pos)
            {
                behind = Some(cp);
                continue;
            }
            lane.spare.push(cp);
        }
        if let Some(cp) = behind {
            // Last, and only when a state is ready for it: a fallback is not worth pinning memory
            // mid-request, nor taking the state another capture of this request needs.
            if store.has_spare_state() && !store.holds(&lane.keys[..cp.pos]) {
                let drafter = self.drafter_context(lane);
                let id = store.insert(
                    &self.b,
                    &lane.session,
                    &lane.keys,
                    &cp,
                    false,
                    None,
                    drafter,
                )?;
                store.supersede(id, self.cfg.chain_superseded);
            }
            lane.spare.push(cp);
        }
        // Device memory: one checkpoint per lane plus the shared spares (see `DEVICE_SPARE`).
        Ok(())
    }

    /// The lane's DFlash drafter context, to be saved with a context-store entry.
    #[allow(clippy::type_complexity)]
    fn drafter_context<'a>(
        &'a self,
        lane: &'a Lane<B>,
    ) -> Option<(&'a DFlashModel<B>, &'a DFlashState<B>)> {
        match (lane.drafter.as_ref(), self.dflash.as_ref()) {
            (Some(Drafter::DFlash(d)), Some(dm)) => Some((dm, d.context())),
            _ => None,
        }
    }

    /// Before a request overwrites a lane that holds another conversation, stores the lane's
    /// deepest checkpoint beyond the `shared` prefix (that conversation's chain head) so it can
    /// resume there later instead of prefilling its history again.
    fn capture_head(
        &self,
        lane: &Lane<B>,
        store: &mut ContextStore<B>,
        shared: usize,
    ) -> Result<(), CoreError> {
        // A scoring prompt's state is not kept for later (an exact repeat is answered from the
        // engine's results).
        if lane.scored {
            return Ok(());
        }
        let head = lane
            .checkpoints
            .iter()
            .filter(|c| c.pos > shared && c.pos <= lane.keys.len() && c.pos >= MIN_CAPTURE)
            .max_by_key(|c| c.pos);
        if let Some(cp) = head {
            let drafter = self.drafter_context(lane);
            store.insert(
                &self.b,
                &lane.session,
                &lane.keys,
                cp,
                false,
                lane.chain,
                drafter,
            )?;
        }
        Ok(())
    }

    /// Restores the best reusable state for `keys`: the lane's own state or checkpoints, or a
    /// context-store entry when that covers more; nothing that covers fewer than `least` tokens.
    /// Returns how many tokens are already in the state and the store entry restored, if any.
    fn reuse(
        &self,
        lane: &mut Lane<B>,
        store: &mut ContextStore<B>,
        share: &KvShare<B>,
        keys: &[u32],
        whole: bool,
        least: usize,
    ) -> Result<(usize, Option<u64>), CoreError> {
        // At least the last prompt token must be fed to produce logits, unless `whole`: scoring
        // windows follow the prompt (the first starts with its held-back last token), so all of
        // it can come from a state.
        let limit = keys.len() - usize::from(!whole);
        let shared = common_prefix(&lane.keys, keys);
        let target = shared.min(limit);
        let live = lane.session.pos == lane.keys.len() && (least..=target).contains(&lane.keys.len());
        let best = lane
            .checkpoints
            .iter()
            .filter(|c| (least..=target).contains(&c.pos))
            .max_by_key(|c| c.pos);
        let own = if live {
            lane.keys.len()
        } else {
            best.map_or(0, |c| c.pos)
        };
        let reach = limit.min(lane.session.capacity);
        let stored = Some(store.best_pos(keys, reach)).filter(|&pos| pos >= least).unwrap_or(0);
        let resident = own.max(stored);
        // Streamed caches: K/V rows past the shared prefix come back from host memory, and the
        // rest goes back to the pool, before anything resumes or restores there. A prompt that
        // takes no stored state keeps the chunks it is about to fill.
        let refill = if stored >= own + STORE_GAIN { (0, 0) } else { (own, keys.len()) };
        lane.session.stream_resume(&self.b, shared, refill)?;
        if store.promote(
            &self.b,
            &lane.session,
            keys,
            reach,
            resident,
            DISK_GAIN,
            self.dflash.as_ref(),
        )? {
            // Its rows come from the entry read back, not from the prompt.
            lane.session.stream_resume(&self.b, shared, (0, 0))?;
            if std::env::var_os("VELOX_DEBUG_PREFIX").is_some() {
                eprintln!("[disk] read back a prefix beyond {resident}");
            }
        }
        if let Some(e) = store.best(keys, reach) {
            if e.pos() >= least.max(own + STORE_GAIN) {
                lane.session.restore(&self.b, &e.state)?;
                // Paged caches: chunks of this prefix other lanes hold are mapped instead of
                // copied (load_kv skips them).
                lane.session.retarget_kv(&self.b, keys, e.pos())?;
                let adopted = lane.session.adopt_kv(&self.b, share, keys, e.pos())?;
                if adopted > 0 && std::env::var_os("VELOX_DEBUG_PREFIX").is_some() {
                    eprintln!("[kv] mapped {adopted} shared prefix chunks");
                }
                // KV rows below the shared prefix are already the same.
                for seg in &e.kv {
                    lane.session.load_kv(&self.b, seg, shared)?;
                }
                // The drafter continues from the context saved with the entry; without one, its
                // context past the shared prefix belongs to the other conversation and is dropped
                // (MTP KV rows there only cost acceptance until overwritten).
                if let (Some(Drafter::DFlash(d)), Some(dm)) =
                    (lane.drafter.as_mut(), self.dflash.as_ref())
                {
                    match &e.draft {
                        Some(ctx) => d.restore_context(&self.b, dm, ctx)?,
                        None => d.forget(dm, shared),
                    }
                }
                let (pos, id) = (e.pos(), e.id);
                // The copies just queued read the entry: evicting it waits for them.
                store.restored_from(&self.b, id)?;
                return Ok((pos, Some(id)));
            }
        }
        if live {
            return Ok((own, None));
        }
        match best {
            Some(cp) => lane.session.restore(&self.b, cp)?,
            None => lane.session.restore(&self.b, &lane.zero)?,
        }
        Ok((lane.session.pos, None))
    }

    /// Decodes `urls` for the vision tower (see [`Picture`]): base64 data URLs, or `velox-bytes:` references to
    /// `attachments` (binary images sent next to the request).
    fn load_images(&self, urls: &[String], attachments: &[&[u8]]) -> Result<Vec<Picture>, ApiError> {
        if urls.is_empty() {
            return Ok(Vec::new());
        }
        let (Some(_), Some(limits)) = (&self.vision, self.fe.vision_pixels) else {
            return Err(ApiError::invalid(
                "this model was loaded without vision; images are not accepted",
            ));
        };
        let refs: Vec<String> = if urls.iter().any(|u| u.starts_with(systemone::ATTACHMENT_SCHEME)) {
            attachments.iter().map(|b| systemone::attachment_ref(b)).collect()
        } else {
            Vec::new()
        };
        let refs = &refs;
        let on_device = self.device_resize;
        let one = |u: &String| -> Result<Picture, ApiError> {
            let (rgb, w, h) = if u.starts_with(systemone::ATTACHMENT_SCHEME) {
                let i = refs
                    .iter()
                    .position(|r| r == u)
                    .ok_or_else(|| ApiError::invalid(format!("no attached image for {u}")))?;
                decode_bytes(attachments[i])
            } else {
                decode_data_url(u)
            }
            .map_err(|e| ApiError::invalid(e.to_string()))?;
            Picture::new(rgb, w, h, limits, on_device).map_err(|e| ApiError::invalid(e.to_string()))
        };
        if urls.len() < 2 {
            return urls.iter().map(one).collect();
        }
        // Decoding and resizing are CPU-bound and independent (System One each_image sends one
        // per window): several threads, each a run of the images, results in request order.
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .clamp(1, 8)
            .min(urls.len());
        let per = urls.len().div_ceil(threads);
        let one = &one;
        std::thread::scope(|sc| {
            let runs: Vec<_> = urls
                .chunks(per)
                .map(|c| sc.spawn(move || c.iter().map(one).collect::<Result<Vec<_>, _>>()))
                .collect();
            let mut out = Vec::with_capacity(urls.len());
            for r in runs {
                out.extend(
                    r.join()
                        .map_err(|_| ApiError::invalid("decoding an image failed"))??,
                );
            }
            Ok(out)
        })
    }

    /// The vision embeddings of a scoring job's window images (System One `each_image`), and per
    /// window the buffer and row its image starts at. Images of one grid are encoded together
    /// (`encode_many`), within the patches the tower's buffers already hold, so a batch takes
    /// about one image's launches and no new memory.
    #[allow(clippy::type_complexity)]
    fn encode_window_images(
        &self,
        s: &Scoring,
        images: &[Picture],
        lane: usize,
        t0: Instant,
    ) -> Result<(Vec<Arc<B::Buffer>>, Vec<Option<(usize, usize)>>), CoreError> {
        let mut bufs: Vec<Arc<B::Buffer>> = Vec::new();
        let mut at: Vec<Option<(usize, usize)>> = vec![None; s.media.len()];
        if !s.media.iter().any(Option::is_some) {
            return Ok((bufs, at));
        }
        let vision = self
            .vision
            .as_ref()
            .ok_or_else(|| CoreError::Unsupported("no vision tower".into()))?;
        let limit = vision.capacity().min(window_vision_patches());
        let mut cache = self.window_images.lock().expect("window image cache lock");
        cache.sweep();
        let caching = WindowImageCache::<B::Buffer>::budget() > 0;
        // Cached images first; the others once each (windows sharing an image share its rows),
        // grouped by grid.
        let mut groups: std::collections::BTreeMap<(usize, usize), Vec<(u64, usize, usize)>> =
            std::collections::BTreeMap::new();
        let mut waiting: HashMap<(u64, usize, usize), Vec<usize>> = HashMap::new();
        let mut hits = 0usize;
        for (wi, m) in s.media.iter().enumerate() {
            let Some(m) = m else { continue };
            let img = &images[m.image];
            let key = (img.hash, img.grid_h, img.grid_w);
            if let Some(buf) = cache.get(key) {
                at[wi] = Some((bufs.len(), 0));
                bufs.push(buf);
                hits += 1;
                continue;
            }
            let ws = waiting.entry(key).or_default();
            if ws.is_empty() {
                groups.entry((img.grid_h, img.grid_w)).or_default().push(key);
            }
            ws.push(wi);
        }
        let mut calls = 0usize;
        let mut encoded = 0usize;
        for ((gh, gw), keys) in groups {
            let per = (limit / (gh * gw)).max(1);
            for chunk in keys.chunks(per) {
                let sources: Vec<_> = chunk
                    .iter()
                    .map(|key| {
                        let m = s.media[waiting[key][0]].as_ref().expect("grouped above");
                        images[m.image].source()
                    })
                    .collect();
                let rows_each = gh * gw / 4;
                let buf = Arc::new(vision.encode_parts(&self.b, &sources, gh, gw, chunk.len(), &[])?.0);
                let each = self.b.len(&buf) / chunk.len();
                for (k, key) in chunk.iter().enumerate() {
                    for &wi in &waiting[key] {
                        at[wi] = Some((bufs.len(), k * rows_each));
                    }
                    if caching {
                        // Its own buffer: the cache holds exactly what it counts.
                        let mut own = self.b.alloc(each)?;
                        self.b.copy(&buf, k * each, &mut own, 0, each)?;
                        cache.put(*key, Arc::new(own), each * 4);
                    }
                }
                bufs.push(buf);
                calls += 1;
                encoded += chunk.len();
            }
        }
        drop(cache);
        if std::env::var_os("VELOX_DEBUG_PREFIX").is_some() {
            let _ = self.b.synchronize();
            eprintln!(
                "[score] lane {lane} {} window image(s): {hits} cached, {encoded} encoded in {calls} call(s), {:.1} ms",
                at.iter().filter(|e| e.is_some()).count(),
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok((bufs, at))
    }

    /// Prepares feeding `p.ids[start..]` to the lane: vision embeddings of the images past
    /// `start`, and storage for the snapshots to take on the way (the deepest checkpoint position,
    /// `anchors` the context store does not hold yet, and the prompt's end).
    #[allow(clippy::too_many_arguments)]
    fn begin_prefill(
        &self,
        lane: &mut Lane<B>,
        store: &mut ContextStore<B>,
        p: &Prompt,
        images: &[Picture],
        start: usize,
        anchors: Vec<usize>,
        fork: Option<usize>,
        scoring: bool,
        t0: Instant,
    ) -> Result<Prefill<B>, CoreError> {
        let dbg_ph = std::env::var_os("VELOX_DEBUG_PREFIX").is_some();
        // A paged n-gram table reads the prompt's pages while the vision tower runs.
        if start >= 2 && start < p.ids.len() {
            self.model.ple_prefetch(&p.ids[start - 2..]);
        }
        let tv = Instant::now();
        let mut embeds: Vec<(usize, B::Buffer)> = Vec::new();
        for (r, run) in p.runs.iter().enumerate() {
            if run.start + run.len > start {
                let vision = self
                    .vision
                    .as_ref()
                    .ok_or_else(|| CoreError::Unsupported("no vision tower".into()))?;
                let img = &images[run.image];
                let (rows, _) = on_kernels_for(&self.b, scoring, || {
                    vision.encode_parts(&self.b, &[img.source()], img.grid_h, img.grid_w, 1, &[])
                })?;
                embeds.push((r, rows));
            }
        }
        if dbg_ph && !embeds.is_empty() {
            let launch = tv.elapsed().as_secs_f64() * 1e3;
            let _ = self.b.synchronize();
            eprintln!(
                "[vision] {} image(s): launch {launch:.1} ms, done {:.1} ms",
                embeds.len(),
                tv.elapsed().as_secs_f64() * 1e3
            );
        }
        let ts = Instant::now();
        lane.session.rope_delta = p.rope_delta;
        // Checkpoints are filled inside the forward pass, so the prompt is not cut into short
        // segments there (each segment would stream every weight once more).
        let mut positions = self.checkpoint_positions(&p.ids, start);
        // The point the request's later questions resume from is the lane's head (kept on the
        // device), even past the media tail.
        if let Some(f) = fork.filter(|&f| f > start && f < p.ids.len()) {
            // The fork must be the deepest point: only the deepest snapshot stays on the lane
            // (the others go to the context store, if anywhere), and a checkpoint
            // past the fork is of no use to the later questions, which part from this one there.
            positions.retain(|&pos| pos < f);
            positions.push(f);
            positions.sort_unstable();
            positions.dedup();
        }
        // Where the prompt is cut depends on the prompt alone: what the store holds already only
        // decides which cuts are also saved (see `prompt_cuts`).
        // The end of the prompt (less the token fed for logits): an exact retry or replay of this
        // request resumes there (see `place_checkpoints`). Not for scoring: exact repeats are
        // answered from the engine's results, and a prompt end per question would crowd chat
        // out of the context store. Not past the media tail either: the next agent step replaces
        // that screenshot, so only a retry would resume there (ninfer skips its end-of-input too).
        let deepest = positions.last().copied();
        let tail = Some(p.ids.len() - 1).filter(|&tail| {
            self.cfg.host_checkpoints
                && !scoring
                && store.enabled()
                && tail > start
                && Some(tail) > deepest
                && self.media_tail(&p.ids).is_none()
        });
        let shared: &[usize] = if store.enabled() { &anchors } else { &[] };
        let cuts = prompt_cuts(&positions, shared, tail, !self.cfg.host_checkpoints, |pos| {
            store.holds(&p.keys[..pos])
        });
        // A scoring prompt starts from an empty state and saves the same points every time: its
        // answers keep the bits of `scripts/systemone_reference.json`.
        lane.session.cuts.clear();
        if !scoring {
            lane.session.cuts.extend(cuts.iter().map(|&(pos, _)| pos));
        }
        let mut snaps = Vec::new();
        for pos in cuts.into_iter().filter(|&(_, save)| save).map(|(pos, _)| pos) {
            // Storage. Only the deepest snapshot can become the lane's head (kept on the device);
            // the others go to the context store, so they are written straight to pinned storage
            // the store takes over (one copy over PCIe instead of a device copy then a download).
            // Then: spare, else the lane's oldest checkpoint (its restore, if any, is queued before
            // the snapshot), else pinned storage the store has ready or new.
            let to_store = Some(pos) != deepest && store.enabled() && self.cfg.host_checkpoints;
            let ready = if to_store {
                store.take_spare_state()
            } else {
                None
            };
            let device = lane.spare.iter().position(|c| !c.on_host());
            let mut cp = match (ready, device) {
                (Some(cp), _) => cp,
                (None, Some(i)) => lane.spare.swap_remove(i),
                (None, None) => match lane.spare.pop() {
                    Some(cp) => cp,
                    None if !lane.checkpoints.is_empty() && self.cfg.host_checkpoints => {
                        lane.checkpoints.sort_by_key(|c| c.pos);
                        lane.checkpoints.remove(0)
                    }
                    None => match store.take_spare_state() {
                        Some(cp) => cp,
                        None => {
                            SNAPS_PINNED.fetch_add(1, Ordering::Relaxed);
                            lane.session.blank_checkpoint_in(&self.b, pos, true)?
                        }
                    },
                },
            };
            if cp.on_host() {
                SNAPS_HOST.fetch_add(1, Ordering::Relaxed);
            } else {
                SNAPS_DEVICE.fetch_add(1, Ordering::Relaxed);
            }
            cp.pos = pos;
            cp.rope_delta = p.rope_delta;
            snaps.push(cp);
        }
        if dbg_ph {
            eprintln!(
                "[snaps] {} snapshot(s) set up in {:.1} ms (host {})",
                snaps.len(),
                ts.elapsed().as_secs_f64() * 1e3,
                snaps.iter().filter(|c| c.on_host()).count()
            );
        }
        Ok(Prefill {
            start,
            done: 0,
            chunks: 0,
            embeds,
            snaps,
            anchors,
            t0,
        })
    }

    /// Request-side preparation: the rendered, tokenized prompt with its images, the sampler and
    /// the completion budget.
    /// Whether the request's answer opens with reasoning (`chat_template_kwargs.enable_thinking`).
    fn thinking(&self, req: &Value) -> bool {
        req.pointer("/chat_template_kwargs/enable_thinking")
            .and_then(Value::as_bool)
            .unwrap_or(self.cfg.enable_thinking)
    }

    fn prepare(
        &self,
        req: &Value,
    ) -> Result<
        (
            Prompt,
            Vec<Picture>,
            Sampler,
            usize,
            Option<Value>,
            bool,
            Option<Preamble>,
        ),
        ApiError,
    > {
        let t_req = Instant::now();
        let Normalized {
            messages,
            tools,
            images: urls,
        } = normalize_request(req)?;
        let thinking = self.thinking(req);
        let effort = req
            .pointer("/chat_template_kwargs/reasoning_effort")
            .and_then(Value::as_str);
        let mut text = self
            .fe
            .template
            .render_effort(&messages, tools.as_ref(), thinking, true, effort)
            .map_err(|e| ApiError::invalid(e.to_string()))?;
        let offers_tools = tools
            .as_ref()
            .and_then(Value::as_array)
            .is_some_and(|t| !t.is_empty());
        let (preamble, forced) = tool_steering(
            &self.special,
            ToolRequest {
                offers_tools,
                thinking,
                force: self.cfg.force_tool_call || tool_choice_forces(req),
                preamble: preamble_tokens(req),
                budget: thinking_budget(req),
            },
        );
        // Forced tool call: the prompt ends in the opening tag, so the model continues inside
        // the call (`generate` puts the tag back before parsing the output).
        if forced {
            text.push_str(TOOL_CALL_OPEN);
        }
        let t_tpl = t_req.elapsed();
        let ids = self.fe.encode(&text).map_err(core)?;
        let t_tok = t_req.elapsed();
        let images = self.load_images(&urls, &[])?;
        if std::env::var_os("VELOX_DEBUG_PREFIX").is_some() {
            eprintln!(
                "[request] template {:.1} ms, tokenize {:.1} ms ({} ids), images {:.1} ms ({})",
                t_tpl.as_secs_f64() * 1e3,
                (t_tok - t_tpl).as_secs_f64() * 1e3,
                ids.len(),
                (t_req.elapsed() - t_tok).as_secs_f64() * 1e3,
                images.len()
            );
        }
        let p = self.expand(&ids, &images)?;
        let max_tokens = req
            .get("max_completion_tokens")
            .or_else(|| req.get("max_tokens"))
            .and_then(Value::as_u64)
            .map_or(self.cfg.default_max_tokens, |n| n as usize)
            .max(1);
        if p.ids.len() + max_tokens > self.cfg.capacity {
            return Err(ApiError {
                status: 400,
                kind: "invalid_request_error",
                code: "context_length_exceeded",
                message: format!(
                    "{} prompt + {} completion tokens exceed the context of {}",
                    p.ids.len(),
                    max_tokens,
                    self.cfg.capacity
                ),
            });
        }
        let sampler = Sampler::from_request(req, thinking);
        Ok((p, images, sampler, max_tokens, tools, forced, preamble))
    }

    /// Rendered ids plus images as model input (image placeholders expanded, MRoPE positions).
    fn expand(&self, ids: &[u32], images: &[Picture]) -> Result<Prompt, ApiError> {
        match self.special.image_pad {
            Some(pad) => build_prompt(ids, pad, images).map_err(ApiError::invalid),
            None if images.is_empty() => {
                build_prompt(ids, u32::MAX, &[]).map_err(ApiError::invalid)
            }
            None => Err(ApiError::invalid("tokenizer has no <|image_pad|> token")),
        }
    }

    /// A scoring query (see `ChatEngine::score`), rendered: the prompt renders as a continuation
    /// of its final assistant message with thinking off, as ninfer's System One requests do.
    /// Candidates must be one token each and branches 1 to 5 (ninfer's limits and error codes).
    /// Returns the draft without its prompt ids and the prompt text: a request's questions are
    /// tokenized together (`Frontend::encode_shared`). Images are decoded later, by
    /// [`Self::expand_score`].
    fn prepare_score(
        &self,
        req: &Value,
        candidates: &[String],
        branches: &[String],
    ) -> Result<(Draft, String), ApiError> {
        use velox_serve::systemone::{MAX_BRANCH_TOKENS, MAX_RANK_CANDIDATES};
        let invalid = |code: &'static str, message: String| ApiError {
            code,
            ..ApiError::invalid(message)
        };
        if candidates.is_empty() || candidates.len() > velox_core::check::GATHER_MAX {
            return Err(invalid(
                "invalid_request",
                format!("1 to {} score candidates", velox_core::check::GATHER_MAX),
            ));
        }
        if branches.len() > MAX_RANK_CANDIDATES {
            return Err(invalid(
                "too_many_candidates",
                format!("at most {MAX_RANK_CANDIDATES} score branches"),
            ));
        }
        if !branches.is_empty() && self.cfg.score_rows == 0 {
            return Err(invalid(
                "branch_scoring_disabled",
                "branch scoring is disabled on this server (--score-branch-rows 0)".into(),
            ));
        }
        let Normalized {
            messages,
            images: urls,
            ..
        } = normalize_request(req)?;
        let text = self
            .fe
            .template
            .render_continuation(&messages, false)
            .map_err(|e| ApiError::invalid(e.to_string()))?;
        let candidates = candidates
            .iter()
            .map(|c| {
                let ids = self.fe.encode(c).map_err(core)?;
                match ids[..] {
                    [id] => Ok(id),
                    _ => Err(invalid(
                        "candidate_not_single_token",
                        format!(
                            "score candidate {c:?} encodes to {} tokens; exactly one is required",
                            ids.len()
                        ),
                    )),
                }
            })
            .collect::<Result<Vec<u32>, ApiError>>()?;
        let branches = branches
            .iter()
            .map(|br| {
                let ids = self.fe.encode(br).map_err(core)?;
                if ids.is_empty() || ids.len() > MAX_BRANCH_TOKENS {
                    return Err(invalid(
                        "branch_too_long",
                        format!(
                            "score branch {br:?} encodes to {} tokens; 1 to {MAX_BRANCH_TOKENS} are \
                             allowed",
                            ids.len()
                        ),
                    ));
                }
                Ok(ids)
            })
            .collect::<Result<Vec<Vec<u32>>, ApiError>>()?;
        let draft = Draft {
            ids: Vec::new(),
            urls,
            candidates,
            branches,
        };
        Ok((draft, text))
    }

    /// A drafted scoring query with its images decoded (`decoded` holds those of the request's
    /// other questions, by URL) and expanded into the prompt.
    fn expand_score(
        &self,
        d: Draft,
        decoded: &mut Vec<(String, Picture)>,
        attachments: &[&[u8]],
    ) -> Result<Question, ApiError> {
        let mut images = Vec::with_capacity(d.urls.len());
        for u in d.urls {
            match decoded.iter().find(|(x, _)| *x == u) {
                Some((_, img)) => images.push(img.clone()),
                None => {
                    let img = self
                        .load_images(std::slice::from_ref(&u), attachments)?
                        .pop()
                        .expect("one image per URL");
                    images.push(img.clone());
                    decoded.push((u, img));
                }
            }
        }
        let p = self.expand(&d.ids, &images)?;
        let (candidates, branches) = (d.candidates, d.branches);
        let window = 1 + branches.iter().map(Vec::len).max().unwrap_or(0);
        if p.ids.len() < 2 || p.ids.len() - 1 + window > self.cfg.capacity {
            return Err(ApiError {
                status: 400,
                kind: "invalid_request_error",
                code: "context_length_exceeded",
                message: format!(
                    "{} prompt + {} scored tokens exceed the context of {}",
                    p.ids.len(),
                    window - 1,
                    self.cfg.capacity
                ),
            });
        }
        Ok(Question {
            p,
            images,
            candidates,
            branches,
        })
    }

    /// The jobs that answer `qs` (one request's questions), in the order they run, each with the
    /// question it answers per window (or the one question it answers off its prompt) and the
    /// columns of that question's candidates in the job's. Questions without branches that share
    /// the start of their prompts are one job: the shared prefix, then each question's rest as a
    /// window (when the rests are text and fit a scoring pass). Branch questions run after them:
    /// the prompt but its last token, which starts every branch window. When several jobs follow
    /// one another, the first keeps a checkpoint where their prompts part.
    fn score_plan(&self, qs: &[Question]) -> Vec<(Job, Vec<Answer>)> {
        let mut plan = Vec::new();
        let plain: Vec<usize> = (0..qs.len())
            .filter(|&i| qs[i].branches.is_empty())
            .collect();
        let mut batched = false;
        if plain.len() > 1 {
            let first = &qs[plain[0]].p;
            let fork = plain
                .iter()
                .map(|&i| common_prefix(&first.keys, &qs[i].p.keys).min(qs[i].p.ids.len() - 1))
                .min()
                .unwrap_or(0);
            let longest = plain
                .iter()
                .map(|&i| qs[i].p.ids.len() - fork)
                .max()
                .unwrap_or(0);
            // The rests are text (no image after the fork), so the windows take the rotary
            // positions after the prefix.
            let text = plain
                .iter()
                .all(|&i| qs[i].p.runs.iter().all(|r| r.start + r.len <= fork));
            // Or the question is asked once per image (System One `each_image`): every prompt is
            // the shared text, then its own image, then the same tail, so each rest holds exactly
            // one image and the prefix none. The windows then carry their image (embeddings and
            // MRoPE positions, see `score_windows`).
            let one_image = |i: usize| match &qs[i].p.runs[..] {
                [r] if r.start >= fork => Some(r),
                _ => None,
            };
            let imaged = !text
                && self.vision.is_some()
                && plain.iter().all(|&i| one_image(i).is_some());
            // `score_windows` splits the windows into passes of its rows, so only each window has
            // to fit in one pass: however many there are, they take far fewer weight reads than
            // prefilling every question whole.
            if fork > 0 && (text || imaged) && longest <= self.score_cap {
                // each_image over several questions: one job per question (the prompts that share
                // everything before their image), so a job's prefix holds its question and scale
                // and its windows only the image and the answer format, instead of every window
                // repeating its question after the request's shared state. The jobs run one after
                // another from the state's checkpoint (`fork` below).
                // The questions of each job, and where its windows part from its prompt.
                let prompts: Vec<(&[u32], usize)> = qs
                    .iter()
                    .map(|q| (&q.p.keys[..], q.p.runs.first().map_or(q.p.keys.len(), |r| r.start)))
                    .collect();
                let groups: Vec<(Vec<usize>, usize)> = if imaged {
                    let mut gs: Vec<Vec<usize>> = Vec::new();
                    for &i in &plain {
                        let (keys, head) = prompts[i];
                        let same = |g: &Vec<usize>| {
                            let (k, h) = prompts[g[0]];
                            h == head && k[..h] == keys[..head]
                        };
                        match gs.iter_mut().find(|g| same(g)) {
                            Some(g) => g.push(i),
                            None => gs.push(vec![i]),
                        }
                    }
                    if gs.len() > 1 && self.model.cfg.qwen4.is_some() {
                        image_jobs(self.score_pass_max, &prompts, &gs, self.special.im_start)
                    } else if gs.len() > 1 && gs.iter().all(|g| g.len() > 1) {
                        gs.into_iter()
                            .map(|g| {
                                let at = image_fork(&prompts, &g);
                                (g, at)
                            })
                            .collect()
                    } else {
                        vec![(plain.clone(), fork)]
                    }
                } else {
                    vec![(plain.clone(), fork)]
                };
                for (group, gfork) in &groups {
                    let (group, gfork) = (&group[..], *gfork);
                    let mut candidates: Vec<u32> = Vec::new();
                    let mut answers = Vec::new();
                    for &i in group {
                        let cols = qs[i]
                            .candidates
                            .iter()
                            .map(|c| match candidates.iter().position(|x| x == c) {
                                Some(j) => j,
                                None => {
                                    candidates.push(*c);
                                    candidates.len() - 1
                                }
                            })
                            .collect();
                        answers.push((i, cols));
                    }
                    let windows = group
                        .iter()
                        .map(|&i| qs[i].p.ids[gfork..].to_vec())
                        .collect();
                    let q = &qs[group[0]];
                    if imaged {
                        // The prefix is text (positions equal indices); the job's images are the
                        // windows', one each, in window order.
                        let p = Prompt {
                            ids: q.p.ids[..gfork].to_vec(),
                            keys: q.p.keys[..gfork].to_vec(),
                            positions: None,
                            rope_delta: 0,
                            runs: Vec::new(),
                        };
                        let mut images = Vec::with_capacity(group.len());
                        let mut media = Vec::with_capacity(group.len());
                        for &i in group {
                            let run = one_image(i).expect("checked above");
                            let all = qs[i]
                                .p
                                .positions
                                .as_ref()
                                .expect("a prompt with an image has MRoPE positions");
                            media.push(Some(WindowImage {
                                image: images.len(),
                                start: run.start - gfork,
                                len: run.len,
                                positions: all[gfork..].to_vec(),
                            }));
                            images.push(qs[i].images[run.image].clone());
                        }
                        let mut job = score_job(p, images, candidates, windows);
                        if let Some(s) = job.score.as_mut() {
                            s.media = media;
                        }
                        plan.push((job, answers));
                    } else {
                        let p = Prompt {
                            ids: q.p.ids[..gfork].to_vec(),
                            keys: q.p.keys[..gfork].to_vec(),
                            positions: q.p.positions.as_ref().map(|v| v[..gfork].to_vec()),
                            rope_delta: q.p.rope_delta,
                            runs: q.p.runs.clone(),
                        };
                        plan.push((score_job(p, q.images.clone(), candidates, windows), answers));
                    }
                }
                batched = true;
            }
        }
        for (i, q) in qs.iter().enumerate() {
            let all = (0..q.candidates.len()).collect::<Vec<_>>();
            if q.branches.is_empty() {
                if !batched {
                    // The candidates are read off the prompt's last row.
                    let job =
                        score_job(q.p.clone(), q.images.clone(), q.candidates.clone(), vec![]);
                    plan.push((job, vec![(i, all)]));
                }
                continue;
            }
            // The last token is text (the assistant prefill): fed at cache row n - 1 it takes
            // rotary position n - 1 + rope_delta, as any token after the prompt does, so the
            // windows are positioned exactly as the full prompt would have them.
            let mut p = q.p.clone();
            let tail = p.ids.pop().expect("checked in prepare_score");
            p.keys.pop();
            if let Some(positions) = p.positions.as_mut() {
                positions.pop();
            }
            let windows = q
                .branches
                .iter()
                .map(|br| std::iter::once(tail).chain(br.iter().copied()).collect())
                .collect();
            let job = score_job(p, q.images.clone(), q.candidates.clone(), windows);
            plan.push((job, vec![(i, all)]));
        }
        if let [(first, _), rest @ ..] = &plan[..] {
            let fork = rest
                .iter()
                .map(|(j, _)| common_prefix(&first.p.keys, &j.p.keys))
                .min()
                .filter(|&f| f >= MIN_REUSE);
            if let Some(s) = plan[0].0.score.as_mut() {
                s.fork = fork;
            }
        }
        for (job, _) in plan.iter_mut().skip(1) {
            if let Some(s) = job.score.as_mut() {
                s.follows = true;
            }
        }
        plan
    }
}

/// The answers of recent scoring queries, so an exact repeat of a request (the same questions in the
/// same order: prompts, images, candidates and branches) is answered without the GPU or decoding its
/// images: the scores are deterministic, and ninfer answers repeats from the prompt ends it keeps.
/// Least recently used out first.
#[derive(Default)]
struct ScoreCache {
    entries: Mutex<VecDeque<Cached>>,
}

/// A cached answer: its key (see [`ScoreCache::key`]), the scores and the prompt's length.
struct Cached {
    hash: u64,
    key: Vec<u32>,
    scores: Vec<f32>,
    prompt_tokens: u64,
}

impl ScoreCache {
    const CAPACITY: usize = 256;

    /// Everything a query's scores depend on, as one key (with its hash, compared first): its
    /// rendered prompt, a 64-bit hash and the length of each image URL (the encoded bytes), its
    /// candidates and branches.
    fn key(d: &Draft) -> (u64, Vec<u32>) {
        use std::hash::{Hash, Hasher};
        let mut k = Vec::with_capacity(d.ids.len() + d.candidates.len() + 8);
        k.push(d.ids.len() as u32);
        k.extend_from_slice(&d.ids);
        for u in &d.urls {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            u.hash(&mut h);
            let h = h.finish();
            k.extend([h as u32, (h >> 32) as u32, u.len() as u32]);
        }
        k.push(d.candidates.len() as u32);
        k.extend_from_slice(&d.candidates);
        for br in &d.branches {
            k.push(br.len() as u32);
            k.extend_from_slice(br);
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        k.hash(&mut h);
        (h.finish(), k)
    }

    /// The scores and prompt length of a cached answer.
    fn get(&self, key: &(u64, Vec<u32>)) -> Option<(Vec<f32>, u64)> {
        let mut e = self.entries.lock().ok()?;
        let i = e.iter().position(|c| c.hash == key.0 && c.key == key.1)?;
        let hit = e.remove(i)?;
        let out = (hit.scores.clone(), hit.prompt_tokens);
        e.push_back(hit);
        Some(out)
    }

    /// [`Self::key`] for scores read after `layers` decoder layers (they differ per depth).
    fn key_at(d: &Draft, layers: usize) -> (u64, Vec<u32>) {
        use std::hash::{Hash, Hasher};
        let (_, mut k) = Self::key(d);
        k.push(layers as u32);
        let mut h = std::collections::hash_map::DefaultHasher::new();
        k.hash(&mut h);
        (h.finish(), k)
    }

    /// The key of each question of one request: its own ([`Self::key_at`]), its position and, with
    /// companions, a hash of them all. They run as windows over what their prompts share, so the same
    /// question beside others, or alone, is another computation with other scores.
    fn request_keys(drafts: &[Draft], layers: usize) -> Vec<(u64, Vec<u32>)> {
        use std::hash::{Hash, Hasher};
        let mut keys: Vec<_> = drafts.iter().map(|d| Self::key_at(d, layers)).collect();
        if keys.len() > 1 {
            let mut all = std::collections::hash_map::DefaultHasher::new();
            keys.hash(&mut all);
            let all = all.finish();
            for (i, (hash, key)) in keys.iter_mut().enumerate() {
                key.extend([i as u32, all as u32, (all >> 32) as u32]);
                let mut h = std::collections::hash_map::DefaultHasher::new();
                key.hash(&mut h);
                *hash = h.finish();
            }
        }
        keys
    }

    fn put(&self, key: (u64, Vec<u32>), scores: Vec<f32>, prompt_tokens: u64) {
        let Ok(mut e) = self.entries.lock() else {
            return;
        };
        e.retain(|c| !(c.hash == key.0 && c.key == key.1));
        if e.len() >= Self::CAPACITY {
            e.pop_front();
        }
        e.push_back(Cached {
            hash: key.0,
            key: key.1,
            scores,
            prompt_tokens,
        });
    }
}

/// A question a scoring job answers, and the columns of its candidates among the job's.
type Answer = (usize, Vec<usize>);

/// A scoring query, rendered and tokenized but its images not decoded yet.
struct Draft {
    ids: Vec<u32>,
    urls: Vec<String>,
    candidates: Vec<u32>,
    branches: Vec<Vec<u32>>,
}

/// A prepared scoring query: its whole prompt (the candidates are read after its last token, or
/// after each branch appended to it).
struct Question {
    p: Prompt,
    images: Vec<Picture>,
    candidates: Vec<u32>,
    branches: Vec<Vec<u32>>,
}

/// A scoring job for the queue (its reply channel is set when it is sent).
fn score_job(
    p: Prompt,
    images: Vec<Picture>,
    candidates: Vec<u32>,
    windows: Vec<Vec<u32>>,
) -> Job {
    Job {
        p,
        images,
        sampler: Sampler::greedy(),
        max_tokens: 1,
        stream: false,
        reply: mpsc::channel().0,
        caller: None,
        queued: Instant::now(),
        score: Some(Scoring {
            candidates,
            windows,
            fork: None,
            follows: false,
            layers: None,
            media: Vec::new(),
        }),
        preamble: None,
        param_order: None,
        slot: None,
    }
}

impl<B> QwenEngine<B>
where
    B: Backend + Send + Sync,
    B::Buffer: Send + Sync,
    B::Chunk: Send + Sync,
{
    /// [`ChatEngine::rerank`] on the VL reranker, or (`text`) on the text reranker.
    fn rerank_on(&self, text: bool, groups: &[RerankGroup<'_>]) -> Result<RerankOutcome, ApiError> {
        let r = if text { self.core.text_rerank.as_ref() } else { self.core.rerank.as_ref() }
            .ok_or_else(|| ApiError::not_implemented("no reranker loaded"))?;

        let t0 = Instant::now();
        let cfg = r.model.lock().expect("reranker lock").cfg.clone();
        let cfg = &cfg;
        // Each distinct image (several questions may score the same one) decoded and
        // preprocessed once, on several threads (a 256x256 JPEG is ~1 ms).
        let mut images: Vec<&[u8]> = Vec::new();
        let mut index: std::collections::HashMap<(usize, usize), usize> = std::collections::HashMap::new();
        let doc_image: Vec<Option<usize>> = groups
            .iter()
            .flat_map(|g| g.docs.iter())
            .map(|d| match d {
                RerankInput::Image(b) => Some(*index.entry((b.as_ptr() as usize, b.len())).or_insert_with(|| {
                    images.push(b);
                    images.len() - 1
                })),
                RerankInput::Text(_) => None,
            })
            .collect();
        let threads = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .clamp(1, 16)
            .min(images.len().max(1));
        let per = images.len().div_ceil(threads).max(1);
        let patches: Vec<ImagePatches> = std::thread::scope(|sc| {
            let handles: Vec<_> = images
                .chunks(per)
                .enumerate()
                .map(|(c, chunk)| {
                    sc.spawn(move || {
                        chunk
                            .iter()
                            .enumerate()
                            .map(|(j, bytes)| {
                                let i = c * per + j;
                                let (rgb, w, h) =
                                    decode_bytes(bytes).map_err(|e| ApiError::invalid(format!("image[{i}]: {e}")))?;
                                preprocess(&rgb, w, h, cfg.min_pixels, cfg.max_pixels)
                                    .map_err(|e| ApiError::invalid(format!("image[{i}]: {e}")))
                            })
                            .collect::<Result<Vec<_>, ApiError>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Err(ApiError::internal("image decoding panicked"))))
                .collect::<Result<Vec<Vec<_>>, _>>()
                .map(|v| v.into_iter().flatten().collect())
        })?;
        // Prompts, tokenized together.
        let pairs: Vec<(&str, &str, RerankDoc<'_>)> = groups
            .iter()
            .flat_map(|g| g.docs.iter().map(move |d| (g.instruction, g.query, d)))
            .zip(&doc_image)
            .map(|((i, q, d), img)| {
                let doc = match (d, img) {
                    (RerankInput::Image(_), Some(k)) => RerankDoc::Image(patches[*k].merged_tokens()),
                    (RerankInput::Text(t), _) => RerankDoc::Text(t),
                    (RerankInput::Image(_), None) => unreachable!("every image document has an image"),
                };
                (i, q, doc)
            })
            .collect();
        let patches = Arc::new(patches);
        let max = r.model.lock().expect("reranker lock").max_tokens();
        let encoded = r.tokenizer.encode(&pairs, max).map_err(core)?;
        let tokens: u64 = encoded.iter().map(|(ids, _)| ids.len() as u64).sum();
        let prepare_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        // Calls of whole groups up to RERANK_CALL_TOKENS tokens; the worker runs chat steps
        // between them.
        let mut scores: Vec<f32> = Vec::with_capacity(encoded.len());
        let mut encoded = encoded.into_iter();
        let mut call: Vec<(Vec<u32>, Vec<usize>)> = Vec::new();
        let mut call_tokens = 0usize;
        let send = |call: Vec<(Vec<u32>, Vec<usize>)>, scores: &mut Vec<f32>| -> Result<(), ApiError> {
            if call.is_empty() {
                return Ok(());
            }
            let (tx, rx) = mpsc::channel();
            self.queue
                .jobs
                .lock()
                .map_err(|_| core(CoreError::Backend("engine queue poisoned".into())))?
                .push_back(Msg::Rerank(RerankCall { text, pairs: call, images: patches.clone(), reply: tx }));
            self.queue.cv.notify_one();
            scores.extend(
                rx.recv()
                    .map_err(|_| core(CoreError::Backend("engine worker stopped".into())))?
                    .map_err(core)?,
            );
            Ok(())
        };
        let mut doc_image = doc_image.into_iter();
        for g in groups {
            let mut group = Vec::with_capacity(g.docs.len());
            let mut n = 0;
            for _ in &g.docs {
                let (ids, _) = encoded.next().expect("one encoding per document");
                n += ids.len();
                group.push((ids, doc_image.next().flatten().into_iter().collect()));
            }
            if !call.is_empty() && call_tokens + n > RERANK_CALL_TOKENS {
                send(std::mem::take(&mut call), &mut scores)?;
                call_tokens = 0;
            }
            call.extend(group);
            call_tokens += n;
        }
        send(call, &mut scores)?;
        let mut out = Vec::with_capacity(groups.len());
        let mut it = scores.into_iter();
        for g in groups {
            out.push(it.by_ref().take(g.docs.len()).collect());
        }
        Ok(RerankOutcome {
            scores: out,
            tokens,
            prepare_ms,
            model_ms: t1.elapsed().as_secs_f64() * 1e3,
        })
    }
}

impl<B> QwenEngine<B>
where
    B: Backend + Send + Sync,
    B::Buffer: Send + Sync,
    B::Chunk: Send + Sync,
{
    /// The coarse stage on the multimodal model: each query's cosine with each image. Images
    /// are resized to at most `max_patches` 16x16 patches (4 per token, at least
    /// [`MIN_IMAGE_TOKENS`] tokens). `VELOX_WEMM_IMAGE_INSTRUCTION` is the queries' task
    /// (default none).
    fn multimodal_coarse(&self, queries: &[&str], images: &[&[u8]], max_patches: usize) -> Result<CoarseOutcome, ApiError> {
        let instruction = std::env::var("VELOX_WEMM_IMAGE_INSTRUCTION").unwrap_or_default();
        let tokens = (max_patches / 4).max(MIN_IMAGE_TOKENS);
        let inputs: Vec<MultimodalInput<'_>> = images.iter().map(|i| MultimodalInput::Image(i)).collect();
        let seen = self.embed_multimodal(&inputs, "", tokens, false)?;
        let inputs: Vec<MultimodalInput<'_>> = queries.iter().map(|q| MultimodalInput::Text(q)).collect();
        let asked = self.embed_multimodal(&inputs, &instruction, tokens, true)?;
        let logits = asked
            .embeddings
            .iter()
            .map(|q| seen.embeddings.iter().map(|v| v.iter().zip(q).map(|(a, b)| a * b).sum()).collect())
            .collect();
        Ok(CoarseOutcome {
            logits,
            query_tokens: asked.tokens,
            query_truncated: asked.truncated,
            decode_ms: seen.tokenize_ms,
            model_ms: seen.model_ms + asked.model_ms,
        })
    }
}

impl<B> ChatEngine for QwenEngine<B>
where
    B: Backend + Send + Sync,
    B::Buffer: Send + Sync,
    B::Chunk: Send + Sync,
{
    fn architecture(&self) -> &str {
        "Qwen3_5ForCausalLM"
    }

    fn lost(&self) -> Option<String> {
        velox_core::device_lost().map(str::to_owned)
    }

    fn gauges(&self, out: &mut String) {
        use std::fmt::Write as _;
        let g = &self.core.gauges;
        let mut put = |name: &str, kind: &str, help: &str, v: &AtomicU64| {
            let _ = writeln!(
                out,
                "# HELP {name} {help}
# TYPE {name} {kind}
{name} {}",
                v.load(Ordering::Relaxed)
            );
        };
        put(
            "velox_device_memory_used_bytes",
            "gauge",
            "Device memory in use by every process (nvidia-smi's figure where NVML is available)",
            &g.device_used,
        );
        put(
            "velox_device_memory_total_bytes",
            "gauge",
            "Device memory",
            &g.device_total,
        );
        put(
            "velox_host_context_used_bytes",
            "gauge",
            "Context store (pinned system RAM) bytes held",
            &g.host_used,
        );
        put(
            "velox_host_context_budget_bytes",
            "gauge",
            "Context store budget",
            &g.host_budget,
        );
        put(
            "velox_host_context_entries",
            "gauge",
            "Context store entries",
            &g.host_entries,
        );
        put(
            "velox_host_context_pool_bytes",
            "gauge",
            "Context store reusable storage held beside its entries (within the budget)",
            &g.host_pool,
        );
        put(
            "velox_host_pinned_outside_bytes",
            "gauge",
            "Pinned system RAM outside the startup reservation (unbounded; includes weights kept \
             in RAM)",
            &g.host_pinned_outside,
        );
        put(
            "velox_kernel_scratch_allocations_total",
            "counter",
            "Times a request waited for the driver to allocate kernel scratch (start-up allocates it \
             all: 0 is expected)",
            &g.scratch_allocations,
        );
        if !g.disk.load(Ordering::Relaxed) {
            return;
        }
        put(
            "velox_disk_context_used_bytes",
            "gauge",
            "NVMe context tier bytes of complete records and their KV pages",
            &g.disk_used,
        );
        put(
            "velox_disk_context_budget_bytes",
            "gauge",
            "NVMe context tier budget (--disk-context-mib)",
            &g.disk_budget,
        );
        put(
            "velox_disk_context_records",
            "gauge",
            "NVMe context tier complete records",
            &g.disk_records,
        );
        put(
            "velox_disk_context_reads_total",
            "counter",
            "Records read back from the NVMe tier",
            &g.disk_reads,
        );
        put(
            "velox_disk_context_read_bytes_total",
            "counter",
            "Bytes read back from the NVMe tier",
            &g.disk_read_bytes,
        );
        put(
            "velox_disk_context_read_tokens_total",
            "counter",
            "Prompt tokens covered by records read back from the NVMe tier",
            &g.disk_read_tokens,
        );
        put(
            "velox_disk_context_writes_total",
            "counter",
            "Records written to the NVMe tier",
            &g.disk_writes,
        );
        put(
            "velox_disk_context_written_bytes_total",
            "counter",
            "Bytes written to the NVMe tier",
            &g.disk_written_bytes,
        );
        put(
            "velox_disk_context_root_writes_total",
            "counter",
            "Records written to the NVMe tier that are roots (system prompt, task)",
            &g.disk_root_writes,
        );
        put(
            "velox_disk_context_shared_bytes_total",
            "counter",
            "KV bytes records written to the NVMe tier shared with pages already on it (not written)",
            &g.disk_shared_bytes,
        );
        put(
            "velox_disk_context_pages",
            "gauge",
            "NVMe context tier KV page files of complete records",
            &g.disk_pages,
        );
    }

    fn slot_reserve(
        &self,
        token: &str,
        duration: Duration,
        wait: Duration,
    ) -> Result<SlotGrant, SlotError> {
        if self.core.slots.status.lock().map_or(0, |s| s.max_holds) == 0 {
            return Err(SlotError::NoSlot(
                "reserved slots are off (a single lane: --max-concurrency 1)".into(),
            ));
        }
        let (tx, rx) = mpsc::channel();
        self.slot_send(SlotCall::Reserve {
            token: token.to_string(),
            duration,
            wait,
            reply: tx,
        })?;
        // The worker answers by `wait` itself (it settles holds every round and wakes for
        // deadlines when idle); the margin covers one long round. The caller's thread just
        // blocks here: a client that hangs up meanwhile is not noticed (nor is it during
        // generation), and its hold lapses at expiry.
        match rx.recv_timeout(wait + Duration::from_secs(10)) {
            Ok(r) => r,
            Err(mpsc::RecvTimeoutError::Timeout) => Err(SlotError::WaitTimeout(
                "the engine did not answer in time".into(),
            )),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                Err(SlotError::Failed("engine worker stopped".into()))
            }
        }
    }

    fn slot_release(&self, token: &str) -> Result<bool, SlotError> {
        let (tx, rx) = mpsc::channel();
        self.slot_send(SlotCall::Release {
            token: token.to_string(),
            reply: tx,
        })?;
        rx.recv_timeout(Duration::from_secs(30))
            .map_err(|_| SlotError::Failed("the engine did not answer".into()))
    }

    fn slot_status(&self) -> Option<SlotStatus> {
        self.core.slots.status.lock().ok().map(|s| s.clone())
    }

    fn slot_active(&self, token: &str) -> bool {
        let now = unix_ms();
        self.core.slots.status.lock().is_ok_and(|s| {
            s.holds
                .iter()
                .any(|h| h.token == token && h.expires_at_ms > now)
        })
    }

    fn relevance(&self) -> bool {
        self.core.clip.is_some() || self.core.wemm.is_some()
    }

    fn coarse_is_multimodal(&self) -> bool {
        self.core.clip.is_none() && self.core.wemm.is_some()
    }

    fn relevance_coarse(
        &self,
        queries: &[&str],
        images: &[&[u8]],
        max_patches: usize,
    ) -> Result<CoarseOutcome, ApiError> {
        let Some(clip) = self.core.clip.as_ref() else {
            return self.multimodal_coarse(queries, images, max_patches);
        };
        let (text_len, patch) = {
            let m = clip.model.read().expect("clip lock");
            (m.cfg.text_len, m.cfg.patch)
        };
        let t0 = Instant::now();
        let mut ids = Vec::with_capacity(queries.len());
        let (mut used, mut truncated) = (Vec::new(), Vec::new());
        for q in queries {
            let (i, u, t) = clip.tokenizer.encode(q, text_len).map_err(core)?;
            ids.push(i);
            used.push(u);
            truncated.push(t);
        }
        // Decode and preprocess on several threads (a 256x256 JPEG is ~1 ms).
        let threads = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .clamp(1, 16)
            .min(images.len().max(1));
        let per = images.len().div_ceil(threads).max(1);
        let patches: Vec<ClipPatches> = std::thread::scope(|sc| {
            let handles: Vec<_> = images
                .chunks(per)
                .enumerate()
                .map(|(c, chunk)| {
                    sc.spawn(move || {
                        chunk
                            .iter()
                            .enumerate()
                            .map(|(j, bytes)| {
                                let i = c * per + j;
                                let (rgb, w, h) = decode_bytes(bytes)
                                    .map_err(|e| ApiError::invalid(format!("image[{i}]: {e}")))?;
                                clip_preprocess(&rgb, w, h, patch, max_patches)
                                    .map_err(|e| ApiError::invalid(format!("image[{i}]: {e}")))
                            })
                            .collect::<Result<Vec<_>, ApiError>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Err(ApiError::internal("image decoding panicked"))))
                .collect::<Result<Vec<Vec<_>>, _>>()
                .map(|v| v.into_iter().flatten().collect())
        })?;
        let decode_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let (tx, rx) = mpsc::channel();
        self.queue
            .jobs
            .lock()
            .map_err(|_| core(CoreError::Backend("engine queue poisoned".into())))?
            .push_back(Msg::Clip(ClipCall {
                ids,
                images: patches,
                reply: tx,
            }));
        self.queue.cv.notify_one();
        let (texts, feats) = rx
            .recv()
            .map_err(|_| core(CoreError::Backend("engine worker stopped".into())))?
            .map_err(core)?;
        let model = clip.model.read().expect("clip lock");
        let logits = texts
            .iter()
            .map(|text| feats.iter().map(|f| model.logit(f, text)).collect())
            .collect();
        Ok(CoarseOutcome {
            logits,
            query_tokens: used,
            query_truncated: truncated,
            decode_ms,
            model_ms: t1.elapsed().as_secs_f64() * 1e3,
        })
    }

    fn multimodal(&self) -> Option<MultimodalInfo<'_>> {
        self.core.wemm.as_ref().map(Multimodal::info)
    }

    fn embed_multimodal(
        &self,
        inputs: &[MultimodalInput<'_>],
        instruction: &str,
        max_image_tokens: usize,
        truncate: bool,
    ) -> Result<EmbedOutcome, ApiError> {
        let w = self
            .core
            .wemm
            .as_ref()
            .ok_or_else(|| ApiError::not_implemented("no multimodal embedding model loaded"))?;
        w.embed(inputs, instruction, max_image_tokens, truncate, &|call| {
            self.queue
                .jobs
                .lock()
                .map_err(|_| core(CoreError::Backend("engine queue poisoned".into())))?
                .push_back(Msg::Wemm(call));
            self.queue.cv.notify_one();
            Ok(())
        })
    }

    fn segmenter(&self) -> Option<&str> {
        self.core.sam3.as_ref().map(|_| "sam3.1")
    }

    fn segment_point(&self, image: &str, point: (f32, f32)) -> Result<Value, ApiError> {
        if self.core.sam3.is_none() {
            return Err(ApiError::not_implemented("this engine has no segmentation model"));
        }
        // Decoded here, on the HTTP thread: the worker only runs the model.
        let (rgb, w, h) =
            decode_data_url(image).map_err(|e| ApiError::invalid(format!("image: {e}")))?;
        let point = (point.0.clamp(0.0, 1.0), point.1.clamp(0.0, 1.0));
        let (tx, rx) = mpsc::channel();
        self.queue
            .jobs
            .lock()
            .map_err(|_| core(CoreError::Backend("engine queue poisoned".into())))?
            .push_back(Msg::Sam3(Sam3Call { rgb, w, h, point, reply: tx }));
        self.queue.cv.notify_one();
        rx.recv()
            .map_err(|_| core(CoreError::Backend("engine worker stopped".into())))?
            .map_err(core)
    }

    fn matcher(&self) -> Option<&str> {
        self.core.matcher.as_ref().map(|m| m.id.as_str())
    }

    fn match_images(&self, images: &[&[u8]], pairs: &[(usize, usize)], max_points: usize) -> Result<MatchOutcome, ApiError> {
        let m = self
            .core
            .matcher
            .as_ref()
            .ok_or_else(|| ApiError::not_implemented("no image matching model loaded"))?;
        m.match_images(images, pairs, max_points, &|call| {
            self.queue
                .jobs
                .lock()
                .map_err(|_| core(CoreError::Backend("engine queue poisoned".into())))?
                .push_back(Msg::Match(call));
            self.queue.cv.notify_one();
            Ok(())
        })
    }

    fn reranker(&self) -> Option<&str> {
        self.core.rerank.as_ref().map(|r| r.id.as_str())
    }

    fn rerank(&self, groups: &[RerankGroup<'_>]) -> Result<RerankOutcome, ApiError> {
        self.rerank_on(false, groups)
    }

    fn text_reranker(&self) -> Option<&str> {
        self.core.text_rerank.as_ref().map(|r| r.id.as_str())
    }

    fn text_rerank(&self, groups: &[RerankGroup<'_>]) -> Result<RerankOutcome, ApiError> {
        self.rerank_on(true, groups)
    }

    fn device_memory(&self) -> Option<(u64, u64)> {
        let g = &self.core.gauges;
        let (used, total) = (g.device_used.load(Ordering::Relaxed), g.device_total.load(Ordering::Relaxed));
        (total > 0).then_some((used, total))
    }

    fn side_idle(&self) -> Option<Duration> {
        side_park_idle()
    }

    fn load(&self) -> Option<EngineLoad> {
        let g = &self.core.slots;
        Some(EngineLoad {
            slot_holds: g.holds.load(Ordering::Relaxed),
            queue_depth: g.queue.load(Ordering::Relaxed),
            lanes_busy: g.busy.load(Ordering::Relaxed),
        })
    }

    fn generate(
        &self,
        req: &Value,
        emit: &mut dyn FnMut(Delta),
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Outcome, ApiError> {
        let core_ = &self.core;
        let (p, images, sampler, max_tokens, tools, forced, preamble) = core_.prepare(req)?;
        let prompt_tokens = p.ids.len() as u64;
        // A forced call has no text before it, reasoning arrives whole, and non-streaming answers
        // are assembled whole anyway.
        let stream = core_.cfg.stream_content
            && !forced
            && !core_.thinking(req)
            && req.get("stream").and_then(Value::as_bool) == Some(true);
        let (tx, rx) = mpsc::channel();
        // Dropped on every return below: the worker then drops the request too.
        let caller = Arc::new(());
        {
            let mut q = self
                .queue
                .jobs
                .lock()
                .map_err(|_| core(CoreError::Backend("engine queue poisoned".into())))?;
            q.push_back(Msg::Job(Job {
                p,
                images,
                sampler,
                max_tokens,
                stream,
                reply: tx,
                caller: Some(Arc::downgrade(&caller)),
                queued: Instant::now(),
                score: None,
                preamble,
                // Qwen4 only. Forcing the order changes what the model writes, not just where:
                // qwen3.8-27b plans `at` first in zoom_in(target, at), and with the name forced to
                // `target` it writes the coordinates there and closes the call without `at`
                // (4 of 12 replays on :8010 after #211; autoplay "zoom_in() named no target").
                param_order: core_
                    .model
                    .cfg
                    .qwen4
                    .is_some()
                    .then(|| ParamOrder::from_tools(&core_.fe, tools.as_ref()))
                    .flatten()
                    .map(std::sync::Arc::new),
                // An unknown or lapsed token is not an error: the request then runs normally.
                slot: req
                    .get("slot_token")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            }));
        }
        self.queue.cv.notify_one();
        let stopped = || core(CoreError::Backend("engine worker stopped".into()));
        let mut tokens = Vec::new();
        // Content already emitted: always a prefix of what `parse_output` returns at the end.
        let mut streamed = String::new();
        let mut polled = Instant::now();
        let done = loop {
            // By the clock, not only when no reply comes: a streamed answer's keep coming.
            if polled.elapsed() >= CANCEL_POLL {
                if cancelled() {
                    return Err(ApiError::cancelled());
                }
                polled = Instant::now();
            }
            let reply = match rx.recv_timeout(CANCEL_POLL) {
                Ok(r) => r,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(stopped()),
            };
            match reply {
                Reply::Tokens(t) => {
                    tokens.extend(t);
                    let text = core_.fe.decode(&tokens).map_err(core)?;
                    if let Some(s) = streamable_content(&text) {
                        if s.len() > streamed.len() && s.starts_with(streamed.as_str()) {
                            emit(Delta::Content(s[streamed.len()..].to_string()));
                            streamed = s.to_string();
                        }
                    }
                }
                Reply::Done(r) => break r?,
            }
        };
        let mut text = core_.fe.decode(&done.out).map_err(core)?;
        if forced {
            text.insert_str(0, TOOL_CALL_OPEN);
        }
        let parsed = parse_output(
            &closed_reasoning(&text, core_.thinking(req)),
            tools.as_ref(),
        );
        // Whole, before the content: a thinking answer is never streamed (see `stream` above),
        // so nothing of it has been emitted yet.
        if let Some(r) = parsed.reasoning.filter(|r| !r.is_empty()) {
            emit(Delta::Reasoning(r));
        }
        match parsed.content.strip_prefix(streamed.as_str()) {
            Some(rest) if !rest.is_empty() => emit(Delta::Content(rest.to_string())),
            Some(_) => {}
            // Cannot happen while `streamable_content` follows `parse_output`; the client then
            // already holds a prefix of the answer, and repeating it would be worse.
            None => eprintln!("stream: emitted content is not a prefix of the parsed answer"),
        }
        let has_calls = !parsed.tool_calls.is_empty();
        for call in parsed.tool_calls {
            emit(Delta::ToolCall(call));
        }
        Ok(Outcome {
            finish_reason: if has_calls {
                "tool_calls".into()
            } else {
                done.finish.into()
            },
            prompt_tokens,
            cached_tokens: done.start as u64,
            completion_tokens: done.out.len() as u64,
            queue_ms: done.queue_ms,
            prompt_ms: done.prompt_ms,
            predicted_ms: done.predicted_ms,
            first_token: Some(done.first_token),
            slot: done.slot,
        })
    }

    fn scores(&self) -> bool {
        true
    }

    fn score(&self, queries: &[ScoreQuery<'_>]) -> Result<Vec<ScoreOutcome>, ApiError> {
        let t0 = Instant::now();
        // Early exit: the request's `layers`, else the server default, else every layer.
        let full = self.core.model.cfg.layers.len();
        let min = min_systemone_layers(full, self.core.model.cfg.qwen4.is_some());
        let layers = match queries.first().and_then(|q| q.layers) {
            Some(n) if !(min..=full).contains(&n) => {
                return Err(ApiError::invalid(format!(
                    "layers must be between {min} and {full}"
                )))
            }
            Some(n) => n,
            None => self.core.score_layers.unwrap_or(full),
        };
        let depth = (layers < full).then_some(layers);
        let (mut drafts, texts): (Vec<Draft>, Vec<String>) = queries
            .iter()
            .map(|q| self.core.prepare_score(q.request, q.candidates, q.branches))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .unzip();
        // Questions over one state share most of their text: tokenized once, not per question.
        for (d, ids) in drafts
            .iter_mut()
            .zip(self.core.fe.encode_shared(&texts).map_err(core)?)
        {
            d.ids = ids;
        }
        let keys = ScoreCache::request_keys(&drafts, layers);
        let mut out: Vec<Option<ScoreOutcome>> = keys
            .iter()
            .map(|k| {
                self.results
                    .get(k)
                    .map(|(logprobs, prompt_tokens)| ScoreOutcome {
                        logprobs,
                        prompt_tokens,
                        cached_tokens: prompt_tokens,
                        queue_ms: 0.0,
                        layers,
                    })
            })
            .collect();
        if out.iter().any(Option::is_none) {
            // The questions of one request share their prefill, so all of them run again.
            // Every distinct image of the request at once (in parallel), so questions that each
            // carry their own (each_image) do not decode one after another.
            let mut seen = std::collections::HashSet::new();
            let urls: Vec<String> = drafts
                .iter()
                .flat_map(|d| d.urls.iter())
                .filter(|u| seen.insert(u.as_str()))
                .cloned()
                .collect();
            let attachments = queries.first().map_or(&[][..], |q| q.attachments);
            let mut decoded: Vec<(String, Picture)> = {
                let imgs = self.core.load_images(&urls, attachments)?;
                urls.into_iter().zip(imgs).collect()
            };
            let qs = drafts
                .into_iter()
                .map(|d| self.core.expand_score(d, &mut decoded, attachments))
                .collect::<Result<Vec<_>, _>>()?;
            if std::env::var_os("VELOX_DEBUG_PREFIX").is_some() {
                eprintln!(
                    "[systemone] {} questions prepared in {:.1} ms ({} images)",
                    qs.len(),
                    t0.elapsed().as_secs_f64() * 1e3,
                    decoded.len()
                );
            }
            let slot = queries.iter().find_map(|q| q.slot_token).map(str::to_owned);
            for (mut job, answers) in self.core.score_plan(&qs) {
                if let Some(s) = job.score.as_mut() {
                    s.layers = depth;
                }
                let width = job.score.as_ref().map_or(0, |s| s.candidates.len());
                // Several questions in one job share its prompt, prefilled once.
                let shared = job.p.ids.len() as u64;
                let (tx, rx) = mpsc::channel();
                job.reply = tx;
                job.queued = Instant::now();
                job.slot = slot.clone();
                self.queue
                    .jobs
                    .lock()
                    .map_err(|_| core(CoreError::Backend("engine queue poisoned".into())))?
                    .push_back(Msg::Job(job));
                self.queue.cv.notify_one();
                let done = loop {
                    match rx
                        .recv()
                        .map_err(|_| core(CoreError::Backend("engine worker stopped".into())))?
                    {
                        Reply::Tokens(_) => {}
                        Reply::Done(r) => break r?,
                    }
                };
                let single = answers.len() == 1;
                for (k, (qi, cols)) in answers.into_iter().enumerate() {
                    // One question: all of the job's scores (per branch, if any); several: window
                    // k's row, in the question's candidate order.
                    let logprobs = if single {
                        done.scores.clone()
                    } else {
                        let row = &done.scores[k * width..(k + 1) * width];
                        cols.iter().map(|&c| row[c]).collect()
                    };
                    // Usage counts what the job processed: its shared prompt once (with the
                    // first question), then each question's own window. Counting every
                    // question's whole prompt reported the shared images once per question.
                    let whole = qs[qi].p.ids.len() as u64;
                    let (prompt_tokens, cached_tokens) = if single || k == 0 {
                        (whole, (done.start as u64).min(whole))
                    } else {
                        (whole.saturating_sub(shared), 0)
                    };
                    self.results
                        .put(keys[qi].clone(), logprobs.clone(), prompt_tokens);
                    out[qi] = Some(ScoreOutcome {
                        logprobs,
                        prompt_tokens,
                        cached_tokens,
                        queue_ms: done.queue_ms,
                        layers,
                    });
                }
            }
        }
        if std::env::var_os("VELOX_DEBUG_PREFIX").is_some() {
            eprintln!(
                "[systemone] answered in {:.1} ms ({layers}/{full} layers)",
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        out.into_iter()
            .map(|o| o.ok_or_else(|| core(CoreError::Backend("question left unanswered".into()))))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_prompt_is_cut_alike_whatever_the_store_holds() {
        let (positions, anchors, tail) = ([13, 60, 80, 120], [13, 60], Some(139));
        let cuts = |held: &[usize], every| -> (Vec<usize>, Vec<usize>) {
            let all = prompt_cuts(&positions, &anchors, tail, every, |p| held.contains(&p));
            let saved = all.iter().filter(|c| c.1).map(|c| c.0).collect();
            (all.iter().map(|c| c.0).collect(), saved)
        };
        let want = vec![13, 60, 120, 139];
        // The first time everything is saved, the second time only the lane's head.
        assert_eq!(cuts(&[], false), (want.clone(), want.clone()));
        assert_eq!(cuts(&[13, 60, 139], false), (want.clone(), vec![120]));
        assert_eq!(cuts(&[13, 120], false), (want, vec![60, 120, 139]));
        // Without host checkpoints every position is saved on the device.
        let every = vec![13, 60, 80, 120, 139];
        assert_eq!(cuts(&[], true), (every.clone(), every));
    }

    /// The closing `>` of a forced parameter name, in [`param_walk`]'s orders.
    const CLOSE: u32 = 99;

    /// Feeds `pieces` to a [`ParamState`] as one token each (id = index + 1000). A steered token
    /// is committed instead, and observed as the engine decodes it: its parameter name, or `>`.
    fn param_walk(order: &ParamOrder, pieces: &[&str]) -> Vec<u32> {
        let mut st = ParamState::default();
        let mut out = Vec::new();
        for (i, p) in pieces.iter().enumerate() {
            let t = st.steer(1000 + i as u32);
            let name = order
                .fns
                .iter()
                .flat_map(|(_, ps)| ps)
                .find(|(_, ids)| ids[0] == t);
            let text = if t == CLOSE { ">" } else { name.map_or(*p, |(n, _)| n.as_str()) };
            st.observe(order, t, text);
            out.push(t);
        }
        out
    }

    /// A steady stream of 90 ms scoring passes beside a chat request with 10 ms rounds.
    #[test]
    fn chat_gets_half_of_the_time_beside_scoring() {
        let ms = Duration::from_millis;
        let mut turn = ChatTurn::default();
        let (mut chat, mut scoring) = (0, 0);
        for _ in 0..1000 {
            // One round: a scoring pass unless it waits, then a decode round.
            let pass = if turn.holds_scoring(true) { 0 } else { 90 };
            turn.book(ms(pass + 10), ms(pass));
            scoring += pass;
            chat += 10;
        }
        assert!((0.45..=0.55).contains(&(chat as f64 / (chat + scoring) as f64)), "{chat} of {}", chat + scoring);
        // A chat round longer than the debt leaves no credit, and none is owed without chat work.
        turn.book(ms(500), ms(0));
        assert!(!turn.holds_scoring(true));
        turn.book(ms(90), ms(90));
        assert!(turn.holds_scoring(true));
        assert!(!turn.holds_scoring(false) && !turn.holds_scoring(true));
    }

    #[test]
    fn param_order_steers_next_required_name() {
        let order = ParamOrder {
            fns: vec![(
                "click".into(),
                vec![
                    ("visible".into(), vec![7, CLOSE]),
                    ("type".into(), vec![8, CLOSE]),
                    ("at".into(), vec![9, CLOSE]),
                ],
            )],
        };
        // The model opens `at` first, then `type`, then `visible`: names are replaced in schema order.
        let pieces = [
            "<tool_call>",
            "\n<function=click>",
            "\n",
            "<parameter=",
            "at",
            ">",
            "[1,2]",
            "</parameter>",
            "\n",
            "<parameter=",
            "type",
            ">",
            "icon",
            "</parameter>",
            "\n",
            "<parameter=",
            "visible",
            ">",
            "yes",
            "</parameter>",
            "\n</function>",
        ];
        let out = param_walk(&order, &pieces);
        assert_eq!((out[4], out[10], out[16]), (7, 8, 9));
        // The `>` after each forced name is forced too; everything else is the model's own token.
        assert_eq!((out[5], out[11], out[17]), (CLOSE, CLOSE, CLOSE));
        assert_eq!(out[6], 1006);
        // A function outside the order is left alone.
        let other = ["<function=type_text>", "<parameter=", "text", ">"];
        assert_eq!(param_walk(&order, &other)[2], 1002);
    }

    #[test]
    fn a_forced_name_cannot_be_written_on() {
        // zoom_in(target, at) on qwen3.8-27b: the model meant `at`, the name was forced to
        // `target`, and the model kept writing it — `target_rect`, `target name="at"` — so `at`
        // never appeared. The `>` is forced right after the name, and the next name is `at`.
        let order = ParamOrder {
            fns: vec![(
                "zoom_in".into(),
                vec![("target".into(), vec![7, CLOSE]), ("at".into(), vec![9, CLOSE])],
            )],
        };
        let pieces = [
            "<function=zoom_in>",
            "\n",
            "<parameter=",
            "at",
            "_rect",
            "text",
            "</parameter>",
            "\n",
            "<parameter=",
            "target",
            ">",
            "[870, 60]",
            "</parameter>",
        ];
        let out = param_walk(&order, &pieces);
        assert_eq!((out[3], out[4]), (7, CLOSE));
        assert_eq!((out[9], out[10]), (9, CLOSE));
    }

    #[test]
    fn image_questions_share_passes_unless_their_prefix_is_short() {
        // Prompts of (tokens before the image, rows after it), eight images each.
        let build = |questions: &[(Vec<u32>, usize)]| {
            let (mut keys, mut gs) = (Vec::new(), Vec::new());
            for (head, tail) in questions {
                gs.push((keys.len()..keys.len() + 8).collect::<Vec<usize>>());
                for i in 0..8 {
                    let mut k = head.clone();
                    k.extend(vec![1000 + i; 64]);
                    k.extend(vec![7; *tail]);
                    keys.push((k, head.len()));
                }
            }
            (keys, gs)
        };
        let plan = |questions: &[(Vec<u32>, usize)]| {
            let (keys, gs) = build(questions);
            let prompts: Vec<(&[u32], usize)> = keys.iter().map(|(k, at)| (&k[..], *at)).collect();
            let jobs = image_jobs(2048, &prompts, &gs, Some(9));
            let mut seen: Vec<usize> = jobs.iter().flat_map(|j| j.0.clone()).collect();
            seen.sort_unstable();
            assert_eq!(seen, (0..keys.len()).collect::<Vec<_>>());
            jobs.iter().map(|(g, fork)| (g.len(), *fork)).collect::<Vec<_>>()
        };
        // Yes/no questions: a state of 60 tokens, 10 of their own, 16 rows of answer format.
        let yes_no = |q: u32| {
            let mut head = vec![1; 60];
            head.extend(vec![100 + q; 10]);
            (head, 16)
        };
        let mut qs: Vec<_> = (0..5).map(yes_no).collect();
        assert_eq!(plan(&qs), vec![(22, 60), (18, 60)]);
        // A choice, its image after the 20 system tokens, does not lengthen the others' windows.
        qs.push((vec![1; 20], 90));
        assert_eq!(plan(&qs), vec![(22, 60), (18, 60), (8, 20)]);
        // A turn starting (token 9) just before a short prefix ends: its windows start there.
        let mut turn = vec![1; 20];
        turn[17] = 9;
        *qs.last_mut().expect("six questions") = (turn, 90);
        assert_eq!(plan(&qs).last(), Some(&(8, 17)));
        // Questions that repeat far more than a pass costs stay on their own.
        let long = |q: u32| (vec![q; 900], 16);
        assert_eq!(plan(&[long(3), long(4)]), vec![(8, 900), (8, 900)]);
    }

    #[test]
    fn lookup_draft_copies_the_continuation_of_the_longest_recent_match() {
        // "1 2 3 4 [5 6 7]" earlier; suffix "... 2 3 4" + pending.
        let keys = [9, 1, 2, 3, 4, 5, 6, 7, 8, 2, 3];
        assert_eq!(lookup_draft(&keys, 4, 3, 8, 100), Some(vec![5, 6, 7, 8, 2, 3, 4]));
        // Below the minimum match, or turned off.
        assert_eq!(lookup_draft(&keys, 4, 4, 8, 100), None);
        assert_eq!(lookup_draft(&keys, 4, 0, 8, 100), None);
        // `max` and the vocabulary (image keys) bound the draft.
        assert_eq!(lookup_draft(&keys, 4, 3, 2, 100), Some(vec![5, 6]));
        let img = [1, 2, 3, 0x8000_0001, 7, 1, 2];
        assert_eq!(lookup_draft(&img, 3, 3, 8, 100), None);
        // The most recent of equally long matches wins.
        let keys = [1, 2, 7, 1, 2, 8, 1];
        assert_eq!(lookup_draft(&keys, 2, 2, 1, 100), Some(vec![8]));
        // No earlier occurrence of the pending token.
        assert_eq!(lookup_draft(&[1, 2, 3], 4, 1, 8, 100), None);
    }

    #[test]
    fn messages_follow_ninfer_shape() {
        let r = json!({"messages": [
            {"role": "system", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], "name": "x"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": "{\"x\": 1}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {"role": "user", "content": [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "data:a"}}]}
        ]});
        let n = normalize_request(&r).unwrap();
        assert_eq!(n.messages[0], json!({"role": "system", "content": "ab"}));
        assert_eq!(
            n.messages[1]["tool_calls"][0],
            json!({"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"x": 1}}})
        );
        assert_eq!(
            n.messages[2],
            json!({"role": "tool", "content": "ok", "tool_call_id": "c1"})
        );
        assert_eq!(
            n.messages[3]["content"],
            json!([{"type": "text", "text": "see"}, {"type": "image"}])
        );
        assert_eq!(n.images, vec!["data:a"]);
        assert!(n.tools.is_none());
    }

    #[test]
    fn tools_are_rebuilt_with_strict() {
        let r = json!({"messages": [], "tools": [
            {"type": "function", "function": {"name": "click", "description": "Click it.", "parameters": {"type": "object"}, "extra": 1}},
            {"type": "function", "function": {"name": "noop", "description": ""}}
        ]});
        let tools = normalize_request(&r).unwrap().tools.unwrap();
        assert_eq!(
            velox_frontend::template::py_json(&tools[0]),
            r#"{"type": "function", "function": {"name": "click", "parameters": {"type": "object"}, "strict": false, "description": "Click it."}}"#
        );
        assert_eq!(
            tools[1]["function"],
            json!({"name": "noop", "parameters": {"type": "object", "properties": {}}, "strict": false})
        );
    }

    #[test]
    fn prefix_length() {
        assert_eq!(common_prefix(&[1, 2, 3], &[1, 2, 4, 5]), 2);
        assert_eq!(common_prefix(&[], &[1]), 0);
    }

    /// A scoring answer must not depend on which prompt its lane held before.
    #[test]
    fn scoring_prompts_start_from_nothing() {
        let p = Prompt { ids: vec![1, 2], keys: vec![1, 2], positions: None, rope_delta: 0, runs: vec![] };
        let mut score = score_job(p, vec![], vec![7], vec![]).score.expect("a scoring job");
        assert!(starts_fresh(Some(&score), false));
        assert!(!starts_fresh(Some(&score), true));
        // A later job of the same request resumes after what they share; chat reuses as ever.
        score.follows = true;
        assert!(!starts_fresh(Some(&score), false));
        assert!(!starts_fresh(None, false));
    }

    /// Cards differ in how many rows their workspace holds; a scoring prompt is split alike on all.
    #[test]
    fn scoring_chunks_are_the_same_on_every_card() {
        let split = |max: usize, shared: bool| {
            let (mut left, mut out) = (3 * SHARED_KERNEL_ROWS - 1000, Vec::new());
            while left > 0 {
                let n = prefill_chunk_len(left, widest_chunk(max, shared), true);
                out.push(n);
                left -= n;
            }
            out
        };
        for max in [SHARED_KERNEL_ROWS, 8192, 8448] {
            assert_eq!(split(max, true), split(SHARED_KERNEL_ROWS, true), "{max} rows");
        }
        assert_ne!(split(2048, false), split(4096, false));
    }

    #[test]
    fn systemone_early_exit_bounds_per_model() {
        // Qwen3.8-27B (64 layers, Qwen3.5 stack): 52..=64, as before.
        assert_eq!(min_systemone_layers(64, false), MIN_SYSTEMONE_LAYERS);
        // Qwen4-35B-A3B (40 layers): no early exit, only its full depth.
        assert_eq!(min_systemone_layers(40, true), 40);
    }

    #[test]
    fn window_image_cache_keeps_its_budget_and_returns_hits() {
        let mut c: WindowImageCache<u8> = WindowImageCache::default();
        let mb = 1 << 20;
        let budget = WindowImageCache::<u8>::budget();
        for i in 0..(budget / mb + 4) as u64 {
            c.put((i, 16, 16), Arc::new(0), mb);
        }
        assert!(c.bytes <= budget);
        assert_eq!(c.bytes, c.entries.len() * mb);
        // The oldest went first; the newest is a hit.
        assert!(c.get((0, 16, 16)).is_none());
        let last = (budget / mb + 3) as u64;
        assert!(c.get((last, 16, 16)).is_some());
        // Same hash, other grid: another entry.
        assert!(c.get((last, 32, 32)).is_none());
        // Nothing lapses within the TTL.
        assert!(c.sweep().is_some());
        assert_eq!(c.bytes, c.entries.len() * mb);
    }

    #[test]
    fn score_cache_answers_exact_repeats_only() {
        let draft = |ids: Vec<u32>, url: &str, branches: Vec<Vec<u32>>| Draft {
            ids,
            urls: vec![url.to_string()],
            candidates: vec![7, 8],
            branches,
        };
        let c = ScoreCache::default();
        let a = draft(vec![1, 2, 3], "data:a", vec![]);
        c.put(ScoreCache::key(&a), vec![-0.5, -1.0], 40);
        assert_eq!(c.get(&ScoreCache::key(&a)), Some((vec![-0.5, -1.0], 40)));
        // Another image, prompt or branch set is another query.
        for other in [
            draft(vec![1, 2, 3], "data:b", vec![]),
            draft(vec![1, 2, 4], "data:a", vec![]),
            draft(vec![1, 2, 3], "data:a", vec![vec![5]]),
        ] {
            assert_eq!(c.get(&ScoreCache::key(&other)), None);
        }
        // Least recently used out first: `a`, just read, outlives the next oldest.
        for i in 0..ScoreCache::CAPACITY as u32 - 1 {
            c.put(
                ScoreCache::key(&draft(vec![i + 100], "", vec![])),
                vec![0.0],
                1,
            );
        }
        c.get(&ScoreCache::key(&a));
        c.put(
            ScoreCache::key(&draft(vec![9999], "", vec![])),
            vec![0.0],
            1,
        );
        assert!(c.get(&ScoreCache::key(&a)).is_some());
        assert_eq!(c.get(&ScoreCache::key(&draft(vec![100], "", vec![]))), None);
    }

    /// Beside other questions a question is another computation: only the whole request repeats.
    #[test]
    fn score_cache_tells_companions_apart() {
        let keys = |ids: &[u32]| {
            let drafts: Vec<Draft> = ids
                .iter()
                .map(|&i| Draft {
                    ids: vec![1, 2, i],
                    urls: vec![],
                    candidates: vec![7, 8],
                    branches: vec![],
                })
                .collect();
            ScoreCache::request_keys(&drafts, 48)
        };
        let c = ScoreCache::default();
        for (i, k) in keys(&[3, 4]).into_iter().enumerate() {
            c.put(k, vec![-(i as f32)], 3);
        }
        let hits = |ids: &[u32]| keys(ids).iter().filter_map(|k| c.get(k)).count();
        assert_eq!(hits(&[3, 4]), 2);
        for other in [&[3][..], &[4], &[4, 3], &[3, 5], &[3, 4, 5]] {
            assert_eq!(hits(other), 0, "{other:?}");
        }
    }

    #[test]
    fn streamed_content_is_a_prefix_of_the_parsed_answer() {
        let answer = "\n I'll open the menü < settings.\n\n<tool_call>\n<function=click>\n\
                      <parameter=x>\n4\n</parameter>\n</function>\n</tool_call>";
        let content = parse_output(answer, None).content;
        let mut last = "";
        for end in (0..=answer.len()).filter(|&i| answer.is_char_boundary(i)) {
            let s = streamable_content(&answer[..end]).unwrap();
            assert!(content.starts_with(s), "{s:?} at {end}");
            assert!(s.starts_with(last), "streamed text shrank at {end}");
            last = s;
        }
        assert_eq!(last, content);
        // An incomplete character and a partial tag are held back.
        assert_eq!(streamable_content("ok \u{FFFD}"), Some("ok"));
        assert_eq!(streamable_content("ok <tool_"), Some("ok"));
        assert_eq!(streamable_content("<think>\nplan"), None);
    }

    #[test]
    fn preamble_steers_a_stop_or_an_overlong_sentence_into_the_call() {
        let p = Preamble {
            open: 7,
            max: 3,
            think: None,
        };
        // Text before the cap passes; a stop before the call becomes the call.
        assert_eq!(p.steer(1, false, 0, false, None), 1);
        assert_eq!(p.steer(2, true, 1, false, None), 7);
        // The token past the cap becomes the call; the call itself passes.
        assert_eq!(p.steer(1, false, 3, false, None), 7);
        assert_eq!(p.steer(7, false, 0, false, None), 7);
        // Inside the call nothing is steered: it ends with its own stop, at any length.
        assert_eq!(p.steer(2, true, 40, true, None), 2);
        assert_eq!(p.steer(1, false, 40, true, None), 1);
        // 0 = the call comes first, as when forced.
        let forced = Preamble {
            open: 7,
            max: 0,
            think: None,
        };
        assert_eq!(forced.steer(1, false, 0, false, None), 7);
    }

    #[test]
    fn a_thinking_request_reasons_first_then_is_steered_into_the_call() {
        // open = 7 (`<tool_call>`), close = 9 (`</think>`), 5 reasoning tokens, no preamble.
        let p = Preamble {
            open: 7,
            max: 0,
            think: Some(Think { close: 9, max: 5 }),
        };
        // While reasoning, text passes — the forced call does NOT start inside the think block.
        assert_eq!(p.steer(1, false, 0, false, None), 1);
        assert_eq!(p.steer(1, false, 4, false, None), 1);
        // A stop, or the token past the budget, closes the reasoning instead.
        assert_eq!(p.steer(2, true, 2, false, None), 9);
        assert_eq!(p.steer(1, false, 5, false, None), 9);
        // The model's own close passes.
        assert_eq!(p.steer(9, false, 3, false, None), 9);
        // After `</think>` (4 tokens of output incl. it) the call is forced at once…
        assert_eq!(p.steer(1, false, 4, false, Some(4)), 7);
        assert_eq!(p.steer(2, true, 4, false, Some(4)), 7);
        // …and inside the call nothing is steered.
        assert_eq!(p.steer(2, true, 30, true, Some(4)), 2);
        // With a preamble, its allowance counts from the close, not from the first token.
        let with_preamble = Preamble { max: 3, ..p };
        assert_eq!(with_preamble.steer(1, false, 6, false, Some(4)), 1);
        assert_eq!(with_preamble.steer(1, false, 7, false, Some(4)), 7);
    }

    #[test]
    fn a_thinking_answer_cut_off_inside_its_think_block_is_all_reasoning() {
        let cut = parse_output(&closed_reasoning("Let me look at the screen", true), None);
        assert_eq!(cut.reasoning.as_deref(), Some("Let me look at the screen"));
        assert_eq!(cut.content, "");
        // A closed block, or a request that is not thinking, reads as before.
        let closed = parse_output(
            &closed_reasoning(
                "why</think>

Click it.",
                true,
            ),
            None,
        );
        assert_eq!(
            (closed.reasoning.as_deref(), closed.content.as_str()),
            (Some("why"), "Click it.")
        );
        let plain = parse_output(&closed_reasoning("Click it.", false), None);
        assert_eq!(
            (plain.reasoning, plain.content.as_str()),
            (None, "Click it.")
        );
    }

    fn special(tool_call: Option<u32>, think_close: Option<u32>) -> SpecialTokens {
        SpecialTokens {
            im_start: None,
            vision_start: None,
            image_pad: None,
            tool_call,
            think_close,
        }
    }

    fn tool_request(thinking: bool, force: bool, preamble: Option<usize>) -> ToolRequest {
        ToolRequest {
            offers_tools: true,
            thinking,
            force,
            preamble,
            budget: Some(4096),
        }
    }

    #[test]
    fn a_thinking_tool_request_is_never_forced_inside_its_think_block() {
        let s = special(Some(7), Some(9));
        // The bug: forced + thinking used to end the prompt in `<tool_call>` after `<think>`.
        let (steer, forced) = tool_steering(&s, tool_request(true, true, None));
        assert!(!forced);
        assert_eq!(
            steer,
            Some(Preamble {
                open: 7,
                max: 0,
                think: Some(Think {
                    close: 9,
                    max: 4096
                })
            })
        );
        // A thinking preamble request keeps its allowance, after the reasoning.
        let (steer, forced) = tool_steering(&s, tool_request(true, true, Some(64)));
        assert!(!forced);
        assert_eq!(steer.map(|p| p.max), Some(64));
        // Thinking, not held to a call: left alone.
        assert_eq!(
            tool_steering(&s, tool_request(true, false, None)),
            (None, false)
        );
        // No `</think>` token: unsteered rather than forced into the think block.
        assert_eq!(
            tool_steering(&special(Some(7), None), tool_request(true, true, None)),
            (None, false)
        );
    }

    #[test]
    fn a_non_thinking_tool_request_steers_as_before() {
        let s = special(Some(7), Some(9));
        // --force-tool-call: the prompt ends in the tag.
        assert_eq!(
            tool_steering(&s, tool_request(false, true, None)),
            (None, true)
        );
        // tool_preamble overrides it.
        let (steer, forced) = tool_steering(&s, tool_request(false, true, Some(64)));
        assert!(!forced);
        assert_eq!(
            steer,
            Some(Preamble {
                open: 7,
                max: 64,
                think: None
            })
        );
        // Neither: free.
        assert_eq!(
            tool_steering(&s, tool_request(false, false, None)),
            (None, false)
        );
        // No tools: nothing to steer into.
        let no_tools = ToolRequest {
            offers_tools: false,
            ..tool_request(true, true, Some(64))
        };
        assert_eq!(tool_steering(&s, no_tools), (None, false));
    }

    #[test]
    fn tool_choice_required_or_named_forces_a_call() {
        assert!(!tool_choice_forces(&json!({})));
        assert!(!tool_choice_forces(&json!({"tool_choice": "auto"})));
        assert!(!tool_choice_forces(&json!({"tool_choice": "none"})));
        assert!(tool_choice_forces(&json!({"tool_choice": "required"})));
        assert!(tool_choice_forces(&json!({
            "tool_choice": {"type": "function", "function": {"name": "click"}}
        })));
    }

    #[test]
    fn the_largest_grid_holds_every_image() {
        let max_px = 1280 * 1024;
        let (gh, gw) = largest_grid(max_px);
        assert_eq!(gh * gw, 5120);
        for (h, w) in [(1000, 1000), (960, 1312), (1024, 1280), (1080, 1920), (3000, 1000), (40, 4000)] {
            let (rh, rw) = smart_resize(h, w, 65_536, max_px).unwrap();
            assert!(rh / PATCH * (rw / PATCH) <= gh * gw, "{h}x{w}");
        }
        assert_eq!(largest_grid(1), (MERGE, MERGE));
    }

    #[test]
    fn preamble_tokens_from_the_request() {
        assert_eq!(preamble_tokens(&json!({})), None);
        assert_eq!(preamble_tokens(&json!({"tool_preamble": false})), None);
        assert_eq!(
            preamble_tokens(&json!({"tool_preamble": true})),
            Some(DEFAULT_PREAMBLE_TOKENS)
        );
        assert_eq!(preamble_tokens(&json!({"tool_preamble": 48})), Some(48));
    }

    #[test]
    fn a_call_steered_in_mid_sentence_still_parses() {
        // The cap cut the sentence: the tag follows the text with no newline.
        let answer = "The Save button is enabled, so I<tool_call>\n<function=click>\n\
                      <parameter=x>\n4\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_output(answer, None);
        assert_eq!(parsed.content, "The Save button is enabled, so I");
        assert_eq!(parsed.tool_calls.len(), 1);
    }
}
