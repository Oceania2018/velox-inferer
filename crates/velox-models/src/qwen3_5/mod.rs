//! Qwen3.5 / Qwen3.6 / Qwen3.8 text model (`Qwen3_5ForCausalLM` Dense, `Qwen3_5MoeForCausalLM` sparse
//! MoE): Gated DeltaNet + gated attention hybrid.
//! The mathematics is specified in docs/qwen3_5-text.md.

mod config;
mod dflash;
pub mod gguf;
pub mod gguf_qwen4;
pub mod hf;
mod mtp;
mod paging;
mod dspine2;
pub use dspine2::{Dsp2Model, Dsp2Ws, DRAFTS as DSPINE2_DRAFTS};
mod ple_tier;
mod qwen4;
mod vision;
mod weights;

use std::sync::Mutex;

use velox_core::backend::{
    AttnShape, Backend, ConvShape, Copy2dShape, GdnReplayLayer, GdnShape, LinearDst, LinearPart,
    MoeSharedDown, NormKind, RopeLayout, RopePosShape, RopeShape, WeightView,
};
use velox_core::{
    CopySpec, Error, KvFormat, KvStoreShape, MoeRouteShape, Result, RowGateShape, StateFormat,
    GRAPH_STATIC,
};

use crate::elastic::Elastic;
use crate::experts::ExpertCache;

pub use crate::experts::CacheReport;
pub use config::{
    FfnConfig, LayerKind, MoeConfig, TextConfig, DENSE_ARCHITECTURE, MOE_ARCHITECTURE,
    QWEN4_MOE_ARCHITECTURE,
};
pub use dflash::{
    BlockCandidates, DFlashConfig, DFlashModel, DFlashState, DFlashWorkspace, DraftContext,
    DraftKind, DRAFT_PAGE_ROWS,
};
pub use mtp::{MtpNext, MtpRope, MtpSession, MtpWorkspace};
pub use paging::{KvChunkSet, KvPool, KvShare};
pub use ple_tier::{set_ple_tier_options, PleTier, PleTierOptions, DEFAULT_CACHE_MIB, MIN_CACHE_MIB};
pub use vision::{PatchSource, Qwen35Vision, VisionConfig, RESIZE_PATCHES};
pub(crate) use weights::load_layer;
pub use weights::{DenseFfn, Ffn, Layer, Mixer, MoeFfn, Runs, TextWeights, WDesc};
pub(crate) use vision::alloc_over as vision_alloc_over;
pub(crate) use weights::Loader;

/// Per-sequence state: attention KV caches, GDN convolution and recurrent states, position.
pub struct Session<B: Backend> {
    pub pos: usize,
    pub capacity: usize,
    /// Rotary position minus cache position for tokens after the prompt. MRoPE compresses each
    /// image run, so this is negative once a prompt contains an image.
    pub rope_delta: i64,
    /// Cache positions where a prompt's recurrent segments end even when no checkpoint is taken
    /// there. A segment boundary changes the rounding of the rows after it, so a prompt must be cut
    /// at the same places whether or not its checkpoints are already stored.
    pub cuts: Vec<usize>,
    /// Storage format of the attention KV caches.
    pub kv_format: KvFormat,
    kv: Vec<(B::Buffer, B::Buffer)>,
    /// f32 slots of one cache position (all KV heads) in each attention layer's K or V cache.
    kv_row: usize,
    conv: Vec<B::Buffer>,
    ssm: Vec<B::Buffer>,
    /// Speculative-verify state, allocated on first `verify`.
    spec: Option<Spec>,
    /// Distinguishes this session's graph recordings from other sessions' (they bind its buffers).
    id: u64,
    /// Virtual-memory backing of the caches (see `paging`); `None`: allocated whole.
    paging: Option<paging::KvPaging<B>>,
    /// Decoder layers a forward pass of this session runs; `None`: all. System One scoring stops early
    /// (`VELOX_SYSTEMONE_LAYERS`): the final norm and the head read the residual stream after layer
    /// `n - 1`, and the caches of layers `n..` are left as they were.
    pub layers: Option<usize>,
    /// Qwen4's host-side state (see `qwen4`).
    q4: qwen4::Q4Session,
    /// Qwen4's speculative-verify record (allocated with the first verify).
    q4_spec: Option<Box<qwen4::Q4Spec<B>>>,
    /// DSpine2 conditioning (taps of the last committed row), when a DSpine2 drafter serves it.
    dsp2: Option<Box<dspine2::Cond<B>>>,
}

/// Up to this many tokens (decode, verify) adjacent projections run as one fused linear; larger
/// chunks keep them separate, where per-matrix GEMM tiles are faster than the split copy saves.
const FUSE_MAX_TOKENS: usize = 16;

/// The most rows a backend's [`Backend::fused_verify_rows`] can raise [`Qwen35Text::fuse_rows`] to.
const FUSE_ROWS_MOST: usize = 32;

/// The encoding of a dense FFN that serves `t` tokens: its `@prefill` alternate above `narrow`
/// ([`Qwen35Text::fuse_rows`]) when the artifact has one, else the FFN itself.
fn ffn_at(d: &DenseFfn, t: usize, narrow: usize) -> &DenseFfn {
    match &d.prefill {
        Some(p) if t > narrow => p,
        _ => d,
    }
}

/// The views of a projection's runs, at their columns of the concatenated output.
fn run_parts<'w, Buf>(
    view: &impl Fn(&WDesc) -> WeightView<'w, Buf>,
    runs: &Runs,
) -> Vec<LinearPart<'w, Buf>> {
    let mut col = 0;
    runs.0
        .iter()
        .map(|d| {
            let part = LinearPart { w: view(d), col };
            col += d.rows;
            part
        })
        .collect()
}

/// `y = h . W^T` for a projection stored as runs: each run lands in its columns of `y`
/// ([`Backend::linears`]; `scratch` holds `[t, rows]` of a run when the backend copies).
fn linear_runs<'w, B: Backend>(
    b: &B,
    view: impl Fn(&WDesc) -> WeightView<'w, B::Buffer>,
    h: &B::Buffer,
    runs: &Runs,
    y: &mut B::Buffer,
    scratch: &mut B::Buffer,
    t: usize,
) -> Result<()>
where
    B::Buffer: 'w,
{
    let parts = run_parts(&view, runs);
    let ld = runs.rows();
    b.linears(
        h,
        None,
        None,
        &mut [LinearDst {
            y,
            ld,
            parts: &parts,
        }],
        scratch,
        t,
    )
}

/// The GDN input projections of `h` as one [`Backend::linears`] call (backends quantize `h`
/// once; `hb`: its bf16 twin when there is one): q | k | v into `qkv_y`, z into `z_y` and a | b
/// into `ab_y`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gdn_projections<'w, B: Backend>(
    b: &B,
    view: impl Fn(&WDesc) -> WeightView<'w, B::Buffer>,
    h: &B::Buffer,
    hb: Option<&B::Buffer>,
    hq: Option<(&B::Buffer, u32)>,
    (qkv, qkv_y): (&Runs, &mut B::Buffer),
    (z, z_y): (&WDesc, &mut B::Buffer),
    (ab, ab_y): (&Runs, &mut B::Buffer),
    scratch: &mut B::Buffer,
    t: usize,
    bf16: bool,
) -> Result<bool>
where
    B::Buffer: 'w,
{
    let (qkv_parts, ab_parts) = (run_parts(&view, qkv), run_parts(&view, ab));
    let z_parts = [LinearPart { w: view(z), col: 0 }];
    let (qkv_ld, ab_ld) = (qkv.rows(), ab.rows());
    let mut dsts = [
        LinearDst {
            y: qkv_y,
            ld: qkv_ld,
            parts: &qkv_parts,
        },
        LinearDst {
            y: z_y,
            ld: z.rows,
            parts: &z_parts,
        },
        LinearDst {
            y: ab_y,
            ld: ab_ld,
            parts: &ab_parts,
        },
    ];
    if bf16 {
        // qkv (bit 0) and z (bit 1) as bf16 for the bf16 GDN prefill path; ab stays f32. Widths
        // whose projections are not FP8-row GEMMs are refused before any launch: f32 below.
        let (bf, rest) = dsts.split_at_mut(2);
        match b.linears_bf16(h, bf, 0b011, t) {
            Ok(()) => {
                b.linears(h, hb, hq, rest, scratch, t)?;
                return Ok(true);
            }
            Err(Error::Unsupported(_)) => {}
            Err(e) => return Err(e),
        }
    }
    b.linears(h, hb, hq, &mut dsts, scratch, t)?;
    Ok(false)
}

/// `x += y; h = norm(x)` (the residual add fused with the next norm), also into `h`'s int8 twin
/// in `q8`'s layout when the workspace has one (its consumer reads int8 at `t`), else into its
/// bf16 twin when `twin` and the workspace has twins. Returns which twins now mirror `h`.
#[allow(clippy::too_many_arguments)]
fn add_norm_h<B: Backend>(
    b: &B,
    ws: &mut Workspace<B>,
    weight: &B::Buffer,
    t: usize,
    hd: usize,
    eps: f32,
    twin: bool,
    q8: Option<u32>,
) -> Result<HTwin> {
    let Workspace { x, y, h, twins, .. } = ws;
    if let (Some(layout), Some(hq)) = (q8, twins.as_mut().and_then(|tw| tw.hq.as_mut())) {
        b.add_rms_norm_q8(x, y, weight, h, hq, layout, t, hd, eps, NormKind::Offset)?;
        return Ok(HTwin {
            bf16: false,
            q8: Some(layout),
        });
    }
    match twins.as_mut().filter(|_| twin) {
        Some(tw) => {
            b.add_rms_norm_twin(x, y, weight, h, &mut tw.h, t, hd, eps, NormKind::Offset)?;
            Ok(HTwin {
                bf16: true,
                q8: None,
            })
        }
        None => {
            b.add_rms_norm(x, y, weight, h, t, hd, eps, NormKind::Offset)?;
            Ok(HTwin::NONE)
        }
    }
}

/// `y = x . W^T` from `x`'s bf16 twin when the caller has it and the backend takes it.
fn linear_from<B: Backend>(
    b: &B,
    x: &B::Buffer,
    xb: Option<&B::Buffer>,
    w: &WeightView<'_, B::Buffer>,
    y: &mut B::Buffer,
    t: usize,
) -> Result<()> {
    match xb.filter(|_| b.takes_bf16(w, t)) {
        Some(xb) => b.linear_bf16(xb, w, y, t),
        None => b.linear(x, w, y, t),
    }
}

/// Most tokens one `verify` call may feed (the anchor plus drafts).
pub const VERIFY_MAX: usize = 16;

impl<B: Backend> Qwen35Text<B> {
    /// The widest window (anchor plus drafts, at most [`VERIFY_MAX`]) a recorded batched verify
    /// can replay over a `kv` cache: its per-sequence attention must read staged positions.
    pub fn batch_window_max(&self, b: &B, kv: KvFormat) -> usize {
        let c = &self.cfg;
        (1..=VERIFY_MAX)
            .rev()
            .find(|&tokens| {
                b.attention_replays(AttnShape {
                    tokens,
                    heads: c.heads,
                    kv_heads: c.kv_heads,
                    head_dim: c.head_dim,
                    pos0: 0,
                    kv,
                })
            })
            .unwrap_or(1)
    }
}

/// Graph keys (`Backend::graph`) of the model's repeated steps: bits 0..16 carry the shape, 16..24
/// the kind, 24..40 the KV bucket (static steps attend over a bucket-sized grid) and 40..56 the
/// session.
const GRAPH_ADVANCE: u64 = 1 << 16;
const GRAPH_VERIFY: u64 = 2 << 16;
const GRAPH_COMMIT: u64 = 3 << 16;
const GRAPH_VERIFY_BATCH: u64 = 4 << 16;

/// Static steps (see [`GRAPH_STATIC`]) stay under this many tokens, where attention takes the
/// path that stages its position.
const STATIC_MAX_TOKENS: usize = 15;

/// Layers where a recorded step starts a new graph segment (see [`Backend::graph_break`]).
/// Submission time grows with a segment's size and the GPU waits for the first one, so it holds
/// one layer; each later segment is submitted while the GPU runs the ones before it. Every
/// boundary also idles the GPU between segments (~30 us under WSL2), so after the first few
/// layers the rest is one segment: 12 layers of GPU time cover its submission.
const GRAPH_SEGMENT_STARTS: [usize; 3] = [1, 4, 16];

/// Tokens between expert cache updates while every expert is in a slot.
const COMPLETE_UPDATE_TOKENS: usize = 1 << 17;

/// Kind bit of a step whose session has K/V rows in host memory: its QSA layers gather them, so
/// it records apart from the steps before (one path per recording).
const GRAPH_STREAMED: u64 = 1 << 23;

/// `VELOX_MOE_BESIDE=0`: the shared expert's product before the routed experts instead of beside
/// them (A/B).
fn moe_beside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VELOX_MOE_BESIDE").is_ok_and(|v| v == "0"))
}

fn graph_key(kind: u64, shape: u64, s: &Session<impl Backend>, kv_len: Option<usize>) -> u64 {
    let mut key = kind | shape | (s.id & 0xffff) << 40;
    if s.kv_streamed() {
        key |= GRAPH_STREAMED;
    }
    if let Some(kv) = kv_len {
        key |= GRAPH_STATIC | velox_core::graph_kv_index(kv) << 24;
    }
    key
}

static NEXT_SESSION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What `commit` needs to keep only a prefix of a verified window: the recurrent state before
/// the window, and per GDN layer the raw projections each token fed to the convolution and the
/// recurrence. Replaying a prefix runs the same kernels on the same inputs, so the committed
/// state is bit-identical to the verify trajectory at that point.
struct Spec {
    pos0: usize,
    tokens: usize,
    recording: bool,
    /// Set by [`Qwen35Text::verify_batch`]: the window's replay inputs are rows `row0 ..` of the
    /// batch workspace rather than the workspace's [`SpecRows`].
    batch_row0: Option<usize>,
}

/// Per GDN layer: `[VERIFY_MAX, gdn_qkv]` raw qkv and conv outputs and `[VERIFY_MAX, 2 * v_heads]`
/// a/b rows of the latest verify window (what commit replays a partially accepted window from).
/// One set in the workspace serves every session: a commit follows its verify.
struct SpecRows<B: Backend> {
    qkv: Vec<B::Buffer>,
    conv_out: Vec<B::Buffer>,
    ab: Vec<B::Buffer>,
}

/// Buffers for [`Qwen35Text::verify_batch`]: several sequences' windows (at most `window`
/// rows each) share one forward pass, so every weight is read once per round.
pub struct BatchWorkspace<B: Backend> {
    max_seqs: usize,
    /// Rows of one sequence's window, at most (the drafter's drafts plus the pending token).
    window: usize,
    /// Branch-scoring buffers ([`Qwen35Text::score_workspace`]): every window continues one
    /// session and nothing is replayed, so a single set of GDN rows serves every layer.
    scoring: bool,
    /// Per GDN layer, `[max_seqs * window, *]` rows: what each sequence's commit replays.
    qkv: Vec<B::Buffer>,
    conv_out: Vec<B::Buffer>,
    ab: Vec<B::Buffer>,
    /// One sequence's attention rows (queries, keys, values, output), staged for the per-sequence
    /// cache.
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    attn: B::Buffer,
    /// Final-normed rows and their logits.
    hidden: B::Buffer,
    logits: B::Buffer,
    /// GDN outputs of the verify rows when a prefill chunk occupies the workspace's first rows.
    o: B::Buffer,
    /// Scoring buffers: window rows that can follow a prefill chunk in its forward pass
    /// ([`Qwen35Text::advance_score`]); `q`, `k`, `v`, `attn` and `o` hold this many rows.
    ride_rows: usize,
    /// Rotary positions of the scoring pass in flight, axis-major `[3, rows]`, when one of its
    /// windows carries an image ([`Qwen35Text::score_windows`] with [`WindowMedia`]); `None`:
    /// every window is text at the positions after the prompt.
    win_positions: Option<Vec<u32>>,
    /// Qwen4 scoring: the session's state before a window that runs as a prompt chunk (see
    /// `score_windows_qwen4`), allocated with the first one.
    q4_checkpoint: Option<Checkpoint<B>>,
}

/// An image inside a scoring window ([`Qwen35Text::score_windows`]): its vision embeddings
/// (`embeds` rows `row_offset .. row_offset + rows`, `[*, hidden]`; several images encoded in
/// one call share a buffer) replace the window's tokens `start .. start + rows` (the image
/// placeholders), and every token of the window takes its rotary position from `positions`
/// (MRoPE `[t, h, w]`, absolute, one triple per window token), as the whole prompt would.
pub struct WindowMedia<'a, Buf> {
    pub embeds: &'a Buf,
    pub row_offset: usize,
    pub start: usize,
    pub rows: usize,
    pub positions: &'a [[u32; 3]],
}

/// Window rows a scoring pass can carry after a prompt chunk ([`Qwen35Text::advance_score`]): a
/// rank request of 100 candidates is 400. The staging buffers cost about 80 KB a row.
/// `VELOX_SCORE_RIDE_ROWS` overrides it: System One each_image takes ~82 rows per image window
/// (16 windows of 256x256 images: 1312).
fn score_ride_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VELOX_SCORE_RIDE_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| n > 0)
            .unwrap_or(512)
    })
}

/// The prefill part of a [`Qwen35Text::mixed_step`]: one chunk of a prompt, fed to `session`
/// from its current position.
pub struct PrefillChunk<'a, 'b, B: Backend> {
    pub session: &'a mut Session<B>,
    pub ids: &'a [u32],
    /// Explicit per-token MRoPE positions of the chunk, else cache position + rope_delta.
    pub positions: Option<&'a [[u32; 3]]>,
    /// Embedding rows replacing tokens of the chunk (relative to its first token).
    pub inserts: &'a [EmbedInsert<'b, B::Buffer>],
    /// Each is filled with the recurrent state at its `pos` when that lies inside the chunk.
    pub snaps: &'a mut [Checkpoint<B>],
    /// Whether the candidates after the chunk's last token are wanted (the prompt's last chunk).
    pub candidates: bool,
}

/// The prefill rows of a mixed step inside the forward pass.
struct PrefillRows<'a, B: Backend> {
    s: &'a mut Session<B>,
    t: usize,
    axis_positions: Option<Vec<u32>>,
    rope_pos0: usize,
    snaps: &'a mut [Checkpoint<B>],
}

impl<B: Backend> Workspace<B> {
    /// For the next [`Qwen35Text::verify_batch`]: how many leading rows of each window the caller
    /// reads. The rows after them keep the pass's shape (one recording per shape) but may skip
    /// work: a fused Qwen4 pass sends them through no routed expert. Their candidates are then
    /// meaningless, and no more than the read rows may be committed.
    pub fn set_live(&mut self, live: Vec<usize>) {
        self.live = live;
    }

    /// The elastic buffers (in declaration order, see [`Qwen35Text::workspace_in`]) and their
    /// mapping state; `None` for whole buffers.
    fn elastic_parts(&mut self) -> Option<(&mut Elastic<B>, Vec<&mut B::Buffer>)> {
        let Workspace {
            qkv,
            conv_out,
            z,
            ab,
            o,
            q,
            g,
            k,
            v,
            qn,
            kn,
            attn,
            mg,
            mu,
            x,
            h,
            y,
            twins,
            moe,
            q4,
            elastic,
            ..
        } = self;
        let el = elastic.as_mut()?;
        let mut bufs: Vec<&mut B::Buffer> =
            vec![qkv, conv_out, z, ab, o, q, g, k, v, qn, kn, attn, mg, mu, x, h, y];
        if let Some(t) = twins {
            bufs.push(&mut t.z);
            bufs.push(&mut t.attn);
        }
        if let Some(m) = moe {
            bufs.push(&mut m.logits);
            bufs.push(&mut m.routed);
        }
        if let Some(q) = q4 {
            q.elastic_bufs(&mut bufs);
        }
        Some((el, bufs))
    }

    /// Most rows (tokens) one forward pass takes.
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Physical memory of the per-phase scratch (empty without virtual memory). Nothing in it
    /// outlives a forward call, so work between calls may map it too (see
    /// [`Qwen35Vision::encode_in`]).
    pub fn scratch_chunks(&self) -> &[B::Chunk] {
        &self.backing
    }
}

impl<B: Backend> BatchWorkspace<B> {
    /// Most sequences one batch takes.
    pub fn max_seqs(&self) -> usize {
        self.max_seqs
    }

    /// Rows of one sequence's window, at most.
    pub fn window(&self) -> usize {
        self.window
    }
}

/// The recurrent (GDN) state of a session after `pos` tokens. Attention KV needs no copy: rows
/// below `pos` are never rewritten, so restoring a checkpoint only rewinds the position and the
/// recurrent state. The `S` matrices are stored in [`Self::format`] (packed for context-store
/// entries, see [`StateFormat`]); the convolution rows are always f32.
pub struct Checkpoint<B: Backend> {
    pub pos: usize,
    pub rope_delta: i64,
    conv: Vec<B::Buffer>,
    ssm: Vec<B::Buffer>,
    host: bool,
    format: StateFormat,
    /// Values of one layer's `S` (what its packed buffer represents).
    ssm_len: usize,
}

impl<B: Backend> Checkpoint<B> {
    /// Whether the storage is in system RAM ([`Backend::alloc_host`]).
    pub fn on_host(&self) -> bool {
        self.host
    }

    pub fn format(&self) -> StateFormat {
        self.format
    }

    /// Copies this checkpoint into `dst` (storage of the same session shape, in any format; a
    /// packed `dst` is encoded, an f32 one decoded).
    pub fn copy_into(&self, b: &B, dst: &mut Checkpoint<B>) -> Result<()> {
        if self.format == dst.format {
            copy_all(
                b,
                self.conv.iter().chain(&self.ssm),
                dst.conv.iter_mut().chain(dst.ssm.iter_mut()),
            )?;
        } else {
            copy_all(b, self.conv.iter(), dst.conv.iter_mut())?;
            for (s, d) in self.ssm.iter().zip(dst.ssm.iter_mut()) {
                convert_state(b, s, self.format, d, dst.format, self.ssm_len)?;
            }
        }
        dst.pos = self.pos;
        dst.rope_delta = self.rope_delta;
        Ok(())
    }

    /// Writes GDN layer `gi`'s live state (f32 `conv` and `ssm`) into this checkpoint.
    fn put_layer(&mut self, b: &B, gi: usize, conv: &B::Buffer, ssm: &B::Buffer) -> Result<()> {
        b.copy(conv, 0, &mut self.conv[gi], 0, b.len(conv))?;
        convert_state(
            b,
            ssm,
            StateFormat::F32,
            &mut self.ssm[gi],
            self.format,
            self.ssm_len,
        )
    }
}

/// Copies one layer's `S` from `src` (in `from`) to `dst` (in `to`), encoding or decoding.
fn convert_state<B: Backend>(
    b: &B,
    src: &B::Buffer,
    from: StateFormat,
    dst: &mut B::Buffer,
    to: StateFormat,
    n: usize,
) -> Result<()> {
    match (from, to) {
        _ if from == to => b.copy(src, 0, dst, 0, b.len(src)),
        (StateFormat::F32, _) => b.state_pack(src, dst, n, to),
        (_, StateFormat::F32) => b.state_unpack(src, dst, n, from),
        _ => Err(Error::Unsupported(format!(
            "recurrent state conversion {from} -> {to}"
        ))),
    }
}

/// Cache positions per [`KvSegment`] page.
pub const KV_PAGE_ROWS: usize = 256;

/// Attention KV cache rows `lo..hi` of every attention layer, kept outside a session so the
/// prefix they belong to can be put back into a session whose cache now holds other tokens.
/// Stored in pages of [`KV_PAGE_ROWS`] positions, each one buffer of
/// [`Session::kv_page_len`] slots holding every layer's K then V rows, so the storage of any
/// segment can be recycled through a pool of equal pages.
pub struct KvSegment<B: Backend> {
    pub lo: usize,
    pub hi: usize,
    pages: Vec<B::Buffer>,
}

impl<B: Backend> KvSegment<B> {
    /// Storage size in bytes.
    pub fn bytes(&self, b: &B) -> usize {
        self.pages.iter().map(|x| b.len(x) * 4).sum()
    }

    /// Storage buffers in a fixed order (for serialization).
    pub fn buffers(&self) -> impl Iterator<Item = &B::Buffer> {
        self.pages.iter()
    }

    /// Mutable [`Self::buffers`], same order.
    pub fn buffers_mut(&mut self) -> impl Iterator<Item = &mut B::Buffer> {
        self.pages.iter_mut()
    }

    /// The pages, for reuse.
    pub fn into_pages(self) -> Vec<B::Buffer> {
        self.pages
    }
}

impl<B: Backend> Checkpoint<B> {
    /// Storage size in bytes.
    pub fn bytes(&self, b: &B) -> usize {
        self.conv
            .iter()
            .chain(&self.ssm)
            .map(|x| b.len(x) * 4)
            .sum()
    }

    /// Storage buffers in a fixed order (for serialization).
    pub fn buffers(&self) -> impl Iterator<Item = &B::Buffer> {
        self.conv.iter().chain(&self.ssm)
    }

    /// Mutable [`Self::buffers`], same order.
    pub fn buffers_mut(&mut self) -> impl Iterator<Item = &mut B::Buffer> {
        self.conv.iter_mut().chain(self.ssm.iter_mut())
    }
}

impl<B: Backend> Session<B> {
    /// f32 slots of one [`KvSegment`] page of this session's shape.
    pub fn kv_page_len(&self) -> usize {
        2 * self.kv.len() * KV_PAGE_ROWS * self.kv_row
    }

    /// Storage for attention KV rows `lo..hi`, with pages of [`Self::kv_page_len`] slots from
    /// `page` (a pool, or [`Backend::alloc_host`]); filled by [`Self::save_kv`] or through
    /// [`KvSegment::buffers_mut`].
    pub fn blank_kv(
        &self,
        b: &B,
        lo: usize,
        hi: usize,
        page: &mut dyn FnMut() -> Result<B::Buffer>,
    ) -> Result<KvSegment<B>> {
        if lo > hi || hi > self.capacity {
            return Err(Error::Config(format!(
                "KV rows {lo}..{hi} outside session capacity {}",
                self.capacity
            )));
        }
        let mut pages = Vec::with_capacity((hi - lo).div_ceil(KV_PAGE_ROWS));
        for _ in 0..(hi - lo).div_ceil(KV_PAGE_ROWS) {
            let p = page()?;
            if b.len(&p) < self.kv_page_len() {
                return Err(Error::Config("KV page smaller than kv_page_len".into()));
            }
            pages.push(p);
        }
        Ok(KvSegment { lo, hi, pages })
    }

    /// Copies attention KV rows `lo..hi` out of the session into pages from `page`.
    pub fn save_kv(
        &self,
        b: &B,
        lo: usize,
        hi: usize,
        page: &mut dyn FnMut() -> Result<B::Buffer>,
    ) -> Result<KvSegment<B>> {
        let mut seg = self.blank_kv(b, lo, hi, page)?;
        let row = self.kv_row;
        // Streamed: K/V rows below the split come from the host copy.
        let far = self.stream().filter(|st| st.split > 0);
        // One submission: every layer's K and V rows of every page.
        let mut ops = Vec::with_capacity(seg.pages.len() * 2 * self.kv.len());
        for p in 0..seg.pages.len() {
            let r0 = lo + p * KV_PAGE_ROWS;
            let r1 = (hi - r0).min(KV_PAGE_ROWS) + r0;
            for (l, (kc, vc)) in self.kv.iter().enumerate() {
                let host = far.and_then(|st| st.far.get(l).map(|f| (f, st.split)));
                for (side, src) in [kc, vc].into_iter().enumerate() {
                    let dst_offset = (2 * l + side) * KV_PAGE_ROWS * row;
                    let (mid, src_far) = match host {
                        Some(((fk, fv), split)) => (split.clamp(r0, r1), if side == 0 { fk } else { fv }),
                        None => (r0, src),
                    };
                    for (a, z, from) in [(r0, mid, src_far), (mid, r1, src)] {
                        if a < z {
                            ops.push(CopySpec {
                                src: from,
                                src_offset: a * row,
                                dst: p,
                                dst_offset: dst_offset + (a - r0) * row,
                                len: (z - a) * row,
                            });
                        }
                    }
                }
            }
        }
        let mut dsts: Vec<&mut B::Buffer> = seg.pages.iter_mut().collect();
        b.copy_batch(&mut dsts, &ops)?;
        Ok(seg)
    }

    /// Device copy of the recurrent state at the current position.
    pub fn checkpoint(&self, b: &B) -> Result<Checkpoint<B>> {
        self.checkpoint_in(b, false)
    }

    /// Copy of the recurrent state at the current position, in system RAM when `host`.
    pub fn checkpoint_in(&self, b: &B, host: bool) -> Result<Checkpoint<B>> {
        let mut cp = self.blank_checkpoint_in(b, self.pos, host)?;
        self.snapshot_into(b, &mut cp)?;
        Ok(cp)
    }

    /// Checkpoint storage for this session's state, to be filled at `pos` by an advance (see
    /// [`Qwen35Text::advance_rows`]) or by [`Self::snapshot_into`].
    pub fn blank_checkpoint(&self, b: &B, pos: usize) -> Result<Checkpoint<B>> {
        self.blank_checkpoint_in(b, pos, false)
    }

    /// Values of one GDN layer's `S`.
    fn ssm_len(&self, b: &B) -> usize {
        self.ssm.first().map_or(0, |s| b.len(s))
    }

    /// Lengths of the buffers of a checkpoint in `fmt` (see [`Self::host_checkpoint_from`]).
    pub fn state_lens(&self, b: &B, fmt: StateFormat) -> Vec<usize> {
        self.conv
            .iter()
            .map(|s| b.len(s))
            .chain(self.ssm.iter().map(|s| fmt.slots(b.len(s))))
            .collect()
    }

    /// A system-RAM checkpoint in `fmt` over `bufs` (from [`Backend::alloc_host`], one per
    /// [`Self::state_lens`] entry).
    pub fn host_checkpoint_from(
        &self,
        b: &B,
        bufs: Vec<B::Buffer>,
        fmt: StateFormat,
    ) -> Result<Checkpoint<B>> {
        let lens = self.state_lens(b, fmt);
        if bufs.len() != lens.len() || bufs.iter().zip(&lens).any(|(x, &n)| b.len(x) < n) {
            return Err(Error::Shape(format!(
                "checkpoint of {} buffers does not fit a {fmt} state of {} buffers",
                bufs.len(),
                lens.len()
            )));
        }
        let mut conv = bufs;
        let ssm = conv.split_off(self.conv.len());
        Ok(Checkpoint {
            pos: 0,
            rope_delta: self.rope_delta,
            conv,
            ssm,
            host: true,
            format: fmt,
            ssm_len: self.ssm_len(b),
        })
    }

    /// [`Self::blank_checkpoint`] in system RAM ([`Backend::alloc_host`]) when `host`: no device
    /// memory per checkpoint, at the cost of PCIe copies when one is taken or restored.
    pub fn blank_checkpoint_in(&self, b: &B, pos: usize, host: bool) -> Result<Checkpoint<B>> {
        self.blank_checkpoint_as(b, pos, host, StateFormat::F32)
    }

    /// [`Self::blank_checkpoint_in`] with the `S` matrices stored in `fmt`.
    pub fn blank_checkpoint_as(
        &self,
        b: &B,
        pos: usize,
        host: bool,
        fmt: StateFormat,
    ) -> Result<Checkpoint<B>> {
        let alloc = |n: usize| {
            if host {
                b.alloc_host(n)
            } else {
                b.alloc(n)
            }
        };
        let mut bufs = Vec::with_capacity(self.conv.len() + self.ssm.len());
        for n in self.state_lens(b, fmt) {
            bufs.push(alloc(n)?);
        }
        let mut conv = bufs;
        let ssm = conv.split_off(self.conv.len());
        Ok(Checkpoint {
            pos,
            rope_delta: self.rope_delta,
            conv,
            ssm,
            host,
            format: fmt,
            ssm_len: self.ssm_len(b),
        })
    }

    /// Copies the current recurrent state into `cp` (reused storage, encoded when packed) and
    /// stamps its position.
    pub fn snapshot_into(&self, b: &B, cp: &mut Checkpoint<B>) -> Result<()> {
        if cp.format == StateFormat::F32 {
            copy_all(
                b,
                self.conv.iter().chain(&self.ssm),
                cp.conv.iter_mut().chain(cp.ssm.iter_mut()),
            )?;
        } else {
            for gi in 0..self.ssm.len() {
                cp.put_layer(b, gi, &self.conv[gi], &self.ssm[gi])?;
            }
            // Qwen4's PLE entries follow the GDN layers' convolution rows.
            for i in self.ssm.len()..self.conv.len() {
                b.copy(&self.conv[i], 0, &mut cp.conv[i], 0, b.len(&self.conv[i]))?;
            }
        }
        cp.pos = self.pos;
        cp.rope_delta = self.rope_delta;
        Ok(())
    }

    /// Rewinds to `cp`, which must have been taken from this session (or a session with the
    /// same token prefix up to `cp.pos`). A packed checkpoint is decoded.
    pub fn restore(&mut self, b: &B, cp: &Checkpoint<B>) -> Result<()> {
        if cp.pos > self.capacity {
            return Err(Error::Config("checkpoint beyond session capacity".into()));
        }
        if cp.format == StateFormat::F32 {
            copy_all(
                b,
                cp.conv.iter().chain(&cp.ssm),
                self.conv.iter_mut().chain(self.ssm.iter_mut()),
            )?;
        } else {
            copy_all(b, cp.conv.iter(), self.conv.iter_mut())?;
            for (s, d) in cp.ssm.iter().zip(self.ssm.iter_mut()) {
                convert_state(b, s, cp.format, d, StateFormat::F32, cp.ssm_len)?;
            }
        }
        self.pos = cp.pos;
        self.rope_delta = cp.rope_delta;
        self.q4.ple_context = None;
        Ok(())
    }
}

/// Copies each of `srcs` whole into the matching buffer of `dsts`, in one submission.
fn copy_all<'a, B: Backend + 'a>(
    b: &B,
    srcs: impl Iterator<Item = &'a B::Buffer>,
    dsts: impl Iterator<Item = &'a mut B::Buffer>,
) -> Result<()> {
    let ops: Vec<CopySpec<'_, B::Buffer>> = srcs
        .enumerate()
        .map(|(i, src)| CopySpec {
            src,
            src_offset: 0,
            dst: i,
            dst_offset: 0,
            len: b.len(src),
        })
        .collect();
    let mut dsts: Vec<&mut B::Buffer> = dsts.collect();
    if dsts.len() != ops.len() {
        return Err(Error::Shape("copy_all: buffer counts differ".into()));
    }
    b.copy_batch(&mut dsts, &ops)
}

/// Embedding rows `buf[row_offset .. row_offset + rows]` (`[*, hidden]`) that replace the token
/// embeddings at tokens `token .. token + rows` of a `forward_with` call (image placeholders).
pub struct EmbedInsert<'a, Buf> {
    pub token: usize,
    pub rows: usize,
    pub buf: &'a Buf,
    pub row_offset: usize,
}

/// bf16 twins (Backend::bf16_twins) of `h`, `z`, `attn` and `mg`.
struct Twins<B: Backend> {
    h: B::Buffer,
    z: B::Buffer,
    attn: B::Buffer,
    mg: B::Buffer,
    /// `h`'s int8 twin ([`Backend::int8_twin_layout`]), when the backend's int8 linears take one.
    hq: Option<B::Buffer>,
}

/// Which twins of `ws.h` are current: its bf16 twin, and its int8 twin's layout.
#[derive(Clone, Copy)]
struct HTwin {
    bf16: bool,
    q8: Option<u32>,
}

impl HTwin {
    const NONE: Self = Self {
        bf16: false,
        q8: None,
    };
}

/// Activations for chunks of up to `max_tokens` tokens.
/// Where a chunk's token ids come from: the host, or `count` ids in the workspace's device slot
/// (`next_id`, written by `argmax_into`).
#[derive(Clone, Copy)]
enum Ids<'a> {
    Host(&'a [u32]),
    Slot(usize),
}

impl Ids<'_> {
    fn len(&self) -> usize {
        match self {
            Ids::Host(ids) => ids.len(),
            Ids::Slot(n) => *n,
        }
    }
}

/// Puts the GDN outputs of `t` tokens (`ws.o`, value heads grouped by key head) into the tiled
/// order of the gate rows and output-projection columns, when the artifact stores those tiled
/// ([`TextConfig::gdn_v_tiled`]): into `ws.conv_out`, which is free once the recurrence has run,
/// and which the gated norm then reads instead of `ws.o` (no copy back). Returns whether it did.
fn tile_v_heads<B: Backend>(
    b: &B,
    c: &TextConfig,
    ws: &mut Workspace<B>,
    t: usize,
) -> Result<bool> {
    if !c.gdn_v_tiled {
        return Ok(false);
    }
    let per = c.gdn_v_heads / c.gdn_k_heads;
    b.transpose_heads(&ws.o, &mut ws.conv_out, t, c.gdn_k_heads, per, c.gdn_v_dim)?;
    Ok(true)
}

/// A MoE FFN's buffers: router logits (`[t, experts + 1]` with the shared gate fused), the
/// shared gate alone otherwise, routes, `moe_experts` scratch and the routed experts' sum.
struct MoeBufs<B: Backend> {
    logits: B::Buffer,
    score: B::Buffer,
    ids: B::Buffer,
    wts: B::Buffer,
    scratch: B::Buffer,
    routed: B::Buffer,
    /// Per row, 0 for one that routes to no expert; read by a batched verify (`masked`).
    live: B::Buffer,
    masked: bool,
}

pub struct Workspace<B: Backend> {
    max_tokens: usize,
    /// See [`Workspace::set_live`].
    live: Vec<usize>,
    /// The last [`Qwen35Text::verify_batch_queue`]'s candidates are being selected by a queued
    /// `Backend::top_k_queue`.
    queued: bool,
    x: B::Buffer,
    h: B::Buffer,
    y: B::Buffer,
    qkv: B::Buffer,
    conv_out: B::Buffer,
    z: B::Buffer,
    ab: B::Buffer,
    o: B::Buffer,
    q: B::Buffer,
    g: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    qn: B::Buffer,
    kn: B::Buffer,
    attn: B::Buffer,
    mg: B::Buffer,
    mu: B::Buffer,
    /// Fused projection outputs before the split (GDN qkv|z, attention q|k|gate|v) and the fused
    /// MLP gate|up output.
    fused: B::Buffer,
    gu: B::Buffer,
    /// bf16 twins of the GEMM inputs for up to fuse_rows rows, when the backend writes them
    /// (Backend::bf16_twins).
    twins: Option<Twins<B>>,
    last: B::Buffer,
    last_n: B::Buffer,
    /// One slot: the id `argmax_into` selects, which `advance_from` embeds on the device.
    next_id: B::Buffer,
    /// Final-normed hidden rows of the latest `verify` (`[VERIFY_MAX, hidden]`), which condition
    /// draft models.
    pub hidden: B::Buffer,
    logits_rows: B::Buffer,
    logits: B::Buffer,
    /// When set, each chunk leaves its composed input embeddings in `emb` and its final-normed
    /// hidden rows in `rows_hidden` (draft-model prefill reads them through `advance_rows`).
    pub keep_rows: bool,
    pub emb: B::Buffer,
    pub rows_hidden: B::Buffer,
    /// Qwen4: the residual streams (`[rows, wide]`) after the last layer of the latest verify
    /// window, or of a chunk while `keep_rows` (and `rows`): what Qwen4's MTP stem reads in place
    /// of `hidden` / `rows_hidden` (see [`Qwen35Text::mtp_source`]). A placeholder otherwise.
    resid: B::Buffer,
    /// Row of the last token of the latest `advance`, inside the final chunk.
    last_row: usize,
    /// Target layers whose residual outputs (after the FFN) each chunk copies into `features`
    /// (`[max_tokens, capture.len() * hidden]`, layer-major columns): DFlash conditioning.
    capture: Vec<usize>,
    features: Option<B::Buffer>,
    /// f32 copies of a quantized cache's visible rows for long chunks (grown on demand), so they
    /// attend with the f32 prefill kernels instead of decoding packed rows per query.
    kv_f32: Option<(B::Buffer, B::Buffer)>,
    /// Routing and routed-expert scratch of MoE models.
    moe: Option<MoeBufs<B>>,
    /// Verify replay rows (allocated with the first verify).
    spec_rows: Option<SpecRows<B>>,
    /// Where verify's recurrences write their final state: one GDN layer's conv and SSM state,
    /// shared by every layer and session and never read (commit replays the kept rows from the
    /// recorded inputs instead, as ninfer's ReplaySSM). Saves a full state copy per lane. The SSM
    /// part is only `gated_delta_net_out`'s working state (backends may skip writing it).
    spec_state: Option<(B::Buffer, B::Buffer)>,
    /// `emb` / `rows_hidden` hold `max_tokens` rows (MTP drafting reads them); without, they are
    /// placeholders and `keep_rows` does not fill them.
    rows: bool,
    /// Qwen4's residual streams, PLE and QSA buffers.
    q4: Option<qwen4::Q4Bufs<B>>,
    /// The wide buffers' rows past a short head, mapped only for wide steps (see
    /// [`crate::elastic`]); `None`: whole buffers.
    elastic: Option<Elastic<B>>,
    /// Physical memory the per-phase buffers share (see [`overlay`]); empty without virtual
    /// memory. Declared last, so the buffers mapping it drop first.
    backing: Vec<B::Chunk>,
}

/// Allocates `groups` of buffers (f32 lengths) whose groups share physical memory: each group's
/// buffers are disjoint, and every group starts at the same physical chunk. For buffers of
/// phases that are never live together (a layer's GDN mixer, attention mixer and MLP scratch),
/// this takes the largest group instead of the sum. `None` without virtual memory (or with
/// `VELOX_NO_OVERLAY`): the caller allocates them separately. Contents start zeroed.
fn overlay<B: Backend>(
    b: &B,
    groups: &[&[usize]],
) -> Result<Option<(Vec<Vec<B::Buffer>>, Vec<B::Chunk>)>> {
    let chunk = b.vm_chunk_len();
    if chunk == 0 || std::env::var_os("VELOX_NO_OVERLAY").is_some() {
        return Ok(None);
    }
    let span = |len: usize| len.max(1).div_ceil(chunk);
    let need = groups
        .iter()
        .map(|g| g.iter().map(|&l| span(l)).sum::<usize>())
        .max()
        .unwrap_or(0);
    let chunks = (0..need)
        .map(|_| b.alloc_chunk())
        .collect::<Result<Vec<_>>>()?;
    let zero = b.alloc(chunk)?;
    let mut out = Vec::with_capacity(groups.len());
    for g in groups {
        let mut at = 0;
        let mut bufs = Vec::with_capacity(g.len());
        for &len in g.iter() {
            let mut buf = b.alloc_virtual(len)?;
            for j in 0..span(len) {
                b.map_chunk(&mut buf, j, &chunks[at + j])?;
            }
            at += span(len);
            bufs.push(buf);
        }
        out.push(bufs);
    }
    // Chunk contents are undefined; the first group's buffers cover every chunk (it is not
    // necessarily the largest, so zero through each group).
    for bufs in &mut out {
        for buf in bufs.iter_mut() {
            let len = b.len(buf);
            let mut off = 0;
            while off < len {
                let n = chunk.min(len - off);
                b.copy(&zero, 0, buf, off, n)?;
                off += n;
            }
        }
    }
    Ok(Some((out, chunks)))
}

pub struct Qwen35Text<B: Backend> {
    pub cfg: TextConfig,
    pub w: TextWeights<B>,
    /// Routed experts' device cache and its update policy (MoE models, after
    /// [`Self::enable_experts`]).
    experts: Option<Mutex<Experts<B>>>,
    /// The widest step run as decode or verify (fused projections, narrow kernels, counted by the
    /// expert cache); wider ones run as prefill. [`FUSE_MAX_TOKENS`], or for Qwen4 what the
    /// backend's kernels take ([`Backend::fused_verify_rows`]).
    fuse_rows: usize,
}

/// When the expert cache moves experts: every `interval` tokens at most `moves` of them, and
/// without a limit after a prompt (`prompt` tokens or more since the last update). `reads`
/// scores weight reads (an expert once per forward step) instead of selections (once per row).
#[derive(Clone, Copy, Debug)]
pub struct ExpertPolicy {
    pub interval: usize,
    /// Evictions per update (filling a free slot is not counted).
    pub moves: usize,
    /// After this many pending tokens (a prompt), one update may move any number of experts;
    /// 0 turns that off.
    pub prompt: usize,
    pub reads: bool,
    /// Score kept per update (an expert's score is its decayed selection count).
    pub decay: f32,
    /// [`ExpertCache::gain`]: how much a candidate must beat the resident it evicts.
    pub gain: f32,
    /// Only decode / verify steps (at most [`Qwen35Text::fuse_rows`] rows) count selections and advance the
    /// update clock once every slot is filled. Prefill reads experts without a slot through the
    /// backend's own staging, and a chunk selects nearly every expert, which says nothing about
    /// which ones decode keeps reading: counting it churns the slots.
    pub decode_only: bool,
    /// Updates without waiting for the device ([`ExpertCache::update_async`]): decisions lag one
    /// interval, the device never drains for an update.
    pub asynchronous: bool,
    /// Updates before a decode step only reserve slots, which the step's own expert copies fill
    /// ([`ExpertCache::update_lazy`]), where the backend does that. Wider steps still move
    /// experts at once. Pays off when few experts have slots: with most of them on the device
    /// there is little to copy either way.
    pub lazy: bool,
}

/// Decode-width steps in a row before the slots lent to prefill staging take experts again: a
/// very short reply, or decode interleaved with another lane's prompt, does not refill them.
pub const LEND_DECODE_RUN: usize = 3;

/// Decode-width steps in a row before the elastic workspace gives its borrowed rows back to the
/// expert slots (`VELOX_ELASTIC_RELEASE_STEPS` overrides). Mapping chunks in or out costs about
/// 40–55 ms on WSL, so rows that went back after every short reply cost each request about 95 ms
/// (RTX 5090 Laptop: 32-token replies 62 -> 120 ms). Kept, the next prompt reuses them; a long
/// reply still returns them to the slots.
pub const ELASTIC_RELEASE_STEPS: usize = 256;

fn elastic_release_steps() -> usize {
    static STEPS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *STEPS.get_or_init(|| {
        std::env::var("VELOX_ELASTIC_RELEASE_STEPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(ELASTIC_RELEASE_STEPS)
    })
}

/// Longest wait between expert cache updates, in multiples of [`ExpertPolicy::interval`].
const MAX_WAIT: usize = 32;

/// Tokens until the next expert cache update after one that counted `hits` and `misses`: the
/// wait doubles while decode finds its experts on the device (an update then has nothing to move
/// but still costs every verify window host time), and is `interval` again once more than 1 read
/// in 500 misses. So a card that holds every expert hardly updates, and one that shares its memory
/// with side models follows the traffic.
fn next_wait(wait: usize, interval: usize, hits: u64, misses: u64) -> usize {
    if misses * 500 > hits + misses {
        interval
    } else {
        (wait * 2).clamp(interval, interval.saturating_mul(MAX_WAIT))
    }
}

/// Seconds between writes of the routing profile ([`Qwen35Text::expert_profile`]).
pub const PROFILE_SAVE_SECS: u64 = 300;

/// Writes the cache's routing profile to its path through a temporary file, so a crash mid-write
/// never leaves a truncated profile behind.
fn save_profile<B: Backend>(e: &mut Experts<B>) -> Result<()> {
    let Some((path, at)) = &mut e.profile else {
        return Ok(());
    };
    *at = std::time::Instant::now();
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, e.cache.profile_bytes())
        .and_then(|()| std::fs::rename(&tmp, &*path))
        .map_err(|err| Error::Config(format!("expert profile {}: {err}", path.display())))
}

impl Default for ExpertPolicy {
    fn default() -> Self {
        // As tuned on Flash-Next (docs/qwen4_exp.md#expert-offload): fast decay, large budget.
        ExpertPolicy {
            interval: 8,
            moves: 512,
            prompt: 64,
            reads: true,
            decay: 0.7,
            gain: 1.25,
            decode_only: false,
            asynchronous: true,
            lazy: false,
        }
    }
}

/// `VELOX_CHECK_EXPERT_SLOTS=<n>`: every n-th update compares every slot with system RAM (slow).
fn check_slots_every() -> Option<u64> {
    static EVERY: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let n = std::env::var("VELOX_CHECK_EXPERT_SLOTS").ok()?.parse().ok()?;
        (n > 0).then_some(n)
    })
}

struct Experts<B: Backend> {
    /// The stack's MoE layers (record sets `0..main`, the MTP layer's too when its records fit
    /// the slots), with device slots.
    cache: ExpertCache<B>,
    main: usize,
    /// Sets past the stack's (the MTP layer's, often stored wider): read from system RAM, so
    /// they do not size the stack's slots.
    rest: ExpertCache<B>,
    policy: ExpertPolicy,
    /// Tokens and forward steps run since the last update.
    pending: usize,
    steps: u64,
    /// Of `pending`, the tokens of steps wider than decode (prompt chunks).
    wide: usize,
    /// Tokens until the next update while only decode runs ([`next_wait`]).
    wait: usize,
    /// Decode-width steps since the last wider one.
    decode_run: usize,
    /// Updates so far.
    updates: u64,
    /// Totals over every update.
    report: CacheReport,
    /// Where [`Qwen35Text::expert_profile`] keeps the routing profile, and when it last wrote it.
    profile: Option<(std::path::PathBuf, std::time::Instant)>,
}

impl<B: Backend> Qwen35Text<B> {
    pub fn new(b: &B, cfg: TextConfig, w: TextWeights<B>) -> Self {
        let fuse_rows = match cfg.qwen4 {
            Some(_) => b.fused_verify_rows().clamp(FUSE_MAX_TOKENS, FUSE_ROWS_MOST),
            None => FUSE_MAX_TOKENS,
        };
        Qwen35Text {
            cfg,
            w,
            experts: None,
            fuse_rows,
        }
    }

    /// Routed experts per MoE layer (0 for a dense model).
    pub fn cfg_experts(&self) -> usize {
        match self.cfg.ffn {
            FfnConfig::Moe(m) => m.experts,
            FfnConfig::Dense { .. } => 0,
        }
    }

    /// Record sets of the stack's MoE layers (the first ones; the MTP layer's come after).
    fn main_expert_sets(&self) -> usize {
        self.w
            .layers
            .iter()
            .filter(|l| matches!(l.ffn, Ffn::Moe(_)))
            .count()
    }

    /// Bytes of one expert slot: the largest record of the stack's MoE layers (0 for a dense
    /// model).
    pub fn expert_slot_bytes(&self) -> usize {
        self.w.experts[..self.main_expert_sets()]
            .iter()
            .map(|r| r.record_bytes)
            .max()
            .unwrap_or(0)
    }

    /// The largest record of any set (the MTP layer's included).
    fn max_record_bytes(&self) -> usize {
        self.w
            .experts
            .iter()
            .map(|r| r.record_bytes)
            .max()
            .unwrap_or(0)
    }

    /// Readies the routed experts of a MoE model (required before running one): `slots` device
    /// slots hold copies of the most selected experts (0: every expert is read from system RAM).
    pub fn enable_experts(&mut self, b: &B, slots: usize, policy: ExpertPolicy) -> Result<()> {
        let FfnConfig::Moe(m) = self.cfg.ffn else {
            return Ok(());
        };
        // The MTP layer's sets share the stack's slots when their records fit them.
        let slot = self.expert_slot_bytes();
        let main = if self.w.experts.iter().all(|r| r.record_bytes <= slot) {
            self.w.experts.len()
        } else {
            self.main_expert_sets()
        };
        let mut cache = ExpertCache::new(b, main, m.experts, self.expert_slot_bytes().max(16), slots)?;
        cache.decay = policy.decay;
        cache.gain = policy.gain;
        if policy.lazy && cache.set_lazy(b, &self.w.experts[0]) {
            eprintln!("expert cache: decode moves wait for the expert's next miss");
        }
        let lendable = cache.offer_slots(b, &self.w.experts[0])?;
        if lendable > 0 {
            eprintln!("expert cache: prefill staging shares the first {lendable} slots");
        }
        let rest = ExpertCache::new(
            b,
            self.w.experts.len() - main,
            m.experts,
            self.max_record_bytes().max(16),
            0,
        )?;
        self.experts = Some(Mutex::new(Experts {
            cache,
            main,
            rest,
            policy,
            pending: 0,
            steps: 0,
            wide: 0,
            wait: policy.interval,
            decode_run: 0,
            updates: 0,
            report: CacheReport::default(),
            profile: None,
        }));
        Ok(())
    }

    /// Keeps the second half of every layer's experts on the device for good, without their copies
    /// in system RAM ([`ExpertCache::fix_upper`]). Right after [`Self::enable_experts`], before
    /// [`Self::expert_profile`]. Returns the bytes of system RAM freed.
    pub fn fix_half_the_experts(&mut self, b: &B) -> Result<usize> {
        let Some(e) = &self.experts else {
            return Ok(0);
        };
        let mut e = e.lock().expect("expert cache lock");
        let main = e.main;
        let held = e.cache.totals().first().map_or(0, Vec::len).div_ceil(2);
        e.cache.fix_upper(b, &mut self.w.experts[..main], held)
    }

    /// Expert weight reads served from device slots and from system RAM so far (an expert once
    /// per forward step that selects it), and experts moved.
    pub fn expert_report(&self) -> Option<CacheReport> {
        self.experts
            .as_ref()
            .map(|e| e.lock().expect("expert cache lock").report)
    }

    /// [`ExpertCache::coverage`] of the slotted sets: the fraction of experts that covers each
    /// share of the selections counted so far.
    pub fn expert_coverage(&self, shares: &[f64]) -> Option<Vec<f64>> {
        self.experts
            .as_ref()
            .map(|e| e.lock().expect("expert cache lock").cache.coverage(shares))
    }

    /// Keeps a routing profile at `path` (Strata's profile.bin): when the file exists its
    /// selection totals seed the slots now (see [`ExpertCache::load_profile`]), and the cache
    /// writes its totals back there every [`PROFILE_SAVE_SECS`] while it updates, so a restart
    /// starts with the hot experts on the device. Returns the experts the profile placed.
    pub fn expert_profile(&self, b: &B, path: std::path::PathBuf) -> Result<usize> {
        let Some(e) = &self.experts else {
            return Ok(0);
        };
        let mut e = e.lock().expect("expert cache lock");
        let e = &mut *e;
        let placed = match std::fs::read(&path) {
            Ok(bytes) if e.cache.capacity > 0 => {
                let recs: Vec<_> = self.w.experts[..e.main].iter().collect();
                e.cache.load_profile(b, &recs, &bytes)?
            }
            Ok(_) => 0,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => 0,
            Err(err) => {
                return Err(Error::Config(format!(
                    "expert profile {}: {err}",
                    path.display()
                )))
            }
        };
        e.profile = Some((path, std::time::Instant::now()));
        Ok(placed)
    }

    /// Unmaps the workspace's borrowed rows and gives their chunks back to the expert slots (before
    /// the memory budget, and when a server goes idle). Nothing when none are borrowed.
    pub fn release_workspace_rows(&self, b: &B, ws: &mut Workspace<B>) -> Result<()> {
        let (Some(e), Some((el, mut bufs))) = (&self.experts, ws.elastic_parts()) else {
            return Ok(());
        };
        if el.rows() <= el.head_rows() {
            return Ok(());
        }
        let mut e = e.lock().expect("expert cache lock");
        b.synchronize()?;
        let cache = &mut e.cache;
        el.release(b, &mut bufs, |c| cache.return_tail_chunks(b, c))
    }

    /// Gives at least `bytes` of the expert slots' device memory back ([`ExpertCache::shrink`]),
    /// the coldest slots first (`bytes` 0: nothing). Returns the bytes released, the slots left,
    /// their bytes, and the experts the slots cache.
    pub fn trim_expert_slots(&self, b: &B, bytes: usize) -> Result<(usize, usize, usize, usize)> {
        let Some(e) = &self.experts else {
            return Ok((0, 0, 0, 0));
        };
        let mut e = e.lock().expect("expert cache lock");
        let c = &mut e.cache;
        let freed = if bytes > 0 {
            // Whole chunks go: one more chunk's worth of slots covers the rounding.
            let drop = (bytes + b.vm_chunk_len() * 4).div_ceil(c.slot_bytes.max(1));
            c.shrink(b, c.capacity.saturating_sub(drop))?
        } else {
            0
        };
        let experts = c.totals().iter().map(Vec::len).sum();
        Ok((freed, c.capacity, c.capacity * c.slot_bytes, experts))
    }

    /// Lets the expert slots hold `extra` more bytes of device memory than their own
    /// ([`ExpertCache::set_extra`]); returns how many they hold. 0 without expert slots.
    pub fn set_extra_expert_bytes(&self, b: &B, ws: &mut Workspace<B>, extra: usize) -> Result<usize> {
        let Some(e) = &self.experts else {
            return Ok(0);
        };
        // The workspace's borrowed tail chunks first: the pool is resized whole.
        self.release_workspace_rows(b, ws)?;
        e.lock().expect("expert cache lock").cache.set_extra(b, extra)
    }

    /// Writes the routing profile now (see [`Self::expert_profile`]).
    pub fn save_expert_profile(&self) -> Result<()> {
        let Some(e) = &self.experts else {
            return Ok(());
        };
        let mut e = e.lock().expect("expert cache lock");
        save_profile(&mut e)
    }

    /// Before a step of `tokens`: updates the expert cache when the policy says so. Runs outside
    /// any graph recording (it waits for the device).
    fn expert_tick(&self, b: &B, ws: &mut Workspace<B>, tokens: usize) -> Result<()> {
        let Some(e) = &self.experts else {
            return Ok(());
        };
        let mut e = e.lock().expect("expert cache lock");
        let e = &mut *e;
        if e.cache.capacity == 0 {
            // Every expert is read in place (device-resident records): nothing to move.
            return Ok(());
        }
        // Slots shared with the backend's prefill staging: a wide step needs them back, and a run
        // of decode steps fills them with experts at once (interval 0 below).
        let mut reclaimed = false;
        if tokens > self.fuse_rows {
            e.decode_run = 0;
            // Not when the step is about to borrow the pool's tail, nor with sets outside the pool.
            let borrows = ws.elastic_parts().is_some_and(|(el, _)| el.rows() < tokens);
            let recs: Vec<_> = self.w.experts[..e.main].iter().collect();
            let whole = !borrows
                && e.main == self.w.experts.len()
                && e.cache.hold_all(b, &recs)?;
            if !whole && b.moe_uses_lent_slots() {
                e.cache.lend(b, true)?;
            }
        } else {
            e.decode_run += 1;
            if e.decode_run >= LEND_DECODE_RUN && e.cache.lent() == Some(true) {
                e.cache.lend(b, false)?;
                reclaimed = true;
            }
        }
        // The workspace's rows past its head: borrowed from the tail for a wide step, given back
        // after a long run of decode (see ELASTIC_RELEASE_STEPS).
        if let Some((el, mut bufs)) = ws.elastic_parts() {
            let cache = &mut e.cache;
            if tokens > el.head_rows() {
                el.back_rows(b, &mut bufs, tokens, |n| cache.lend_tail_chunks(b, n))?;
            } else if e.decode_run >= elastic_release_steps() && el.rows() > el.head_rows() {
                // Nothing queued may still read the rows.
                b.synchronize()?;
                el.release(b, &mut bufs, |c| cache.return_tail_chunks(b, c))?;
                reclaimed = true;
            }
        }
        // decode_only: prefill steps neither count selections (see moe_ffn) nor advance the
        // clock. Every expert starts in system RAM; the ones decode keeps reading move into
        // the slots, the hottest first.
        if e.policy.decode_only && tokens > self.fuse_rows {
            return Ok(());
        }
        if e.wide > 0 {
            // A prompt changes which experts are hot: update at the shortest interval again.
            e.wait = e.policy.interval;
        }
        // With every expert in a slot nothing can move, and an update makes the device wait for the
        // host (~5 ms under WSL2, between a prompt's chunks): only as often as statistics need.
        let wait = match e.cache.complete() {
            true => e.wait.max(COMPLETE_UPDATE_TOKENS),
            false => e.wait,
        };
        if e.pending >= wait || reclaimed {
            let moves = if e.policy.prompt > 0 && e.wide >= e.policy.prompt {
                usize::MAX
            } else {
                e.policy.moves
            };
            let recs: Vec<_> = self.w.experts[..e.main].iter().collect();
            let t0 = std::time::Instant::now();
            let r = if e.cache.lazy_at(b, recs[0], tokens) {
                e.cache.update_lazy(b, moves, e.steps, e.policy.reads)?
            } else if e.policy.asynchronous {
                e.cache
                    .update_async(b, &recs, moves, e.steps, e.policy.reads)?
            } else {
                e.cache
                    .update_steps(b, &recs, moves, e.steps, e.policy.reads)?
            };
            e.report.update_ms += t0.elapsed().as_secs_f64() * 1e3;
            e.report.hits += r.hits;
            e.report.misses += r.misses;
            e.report.moves += r.moves;
            e.report.resident = r.resident;
            e.updates += 1;
            e.wait = next_wait(e.wait, e.policy.interval, r.hits, r.misses);
            if check_slots_every().is_some_and(|n| e.updates.is_multiple_of(n)) {
                let (all, wrong) = e.cache.check_slots(b, &recs)?;
                eprintln!("[experts] slot check: {all} experts compared with system RAM, {wrong} wrong");
            }
            e.pending = 0;
            e.steps = 0;
            e.wide = 0;
            if e
                .profile
                .as_ref()
                .is_some_and(|(_, at)| at.elapsed().as_secs() >= PROFILE_SAVE_SECS)
            {
                // A profile that cannot be written costs the next start its warm slots, not
                // this request: report and carry on.
                if let Err(err) = save_profile(e) {
                    eprintln!("expert profile: {err}");
                }
            }
        }
        e.pending += tokens;
        if tokens > self.fuse_rows {
            e.wide += tokens;
        }
        e.steps += 1;
        Ok(())
    }

    pub fn session(&self, b: &B, capacity: usize) -> Result<Session<B>> {
        self.session_with(b, capacity, KvFormat::F32)
    }

    /// A session whose attention KV caches store rows in `kv_format`.
    pub fn session_with(&self, b: &B, capacity: usize, kv_format: KvFormat) -> Result<Session<B>> {
        self.session_in(b, capacity, kv_format, false)
    }

    /// Streams the attention K/V of a paged session past `window` resident rows (see
    /// `paging::KvStream`): rows further behind move to pinned host memory. Before the session
    /// writes any row. False when it does not apply (not paged, or the window covers the
    /// capacity): nothing changes. Qwen4 gathers the rows its sparse attention selects on decode
    /// steps; full attention (Qwen3.5) reads every row, so each of its steps uploads each layer's
    /// host rows first and runs unrecorded.
    /// `chunk`: the most rows one step writes (the prefill chunk).
    pub fn stream_kv(&self, b: &B, s: &mut Session<B>, window: usize, chunk: usize) -> Result<bool> {
        s.stream_enable(b, window, chunk, self.cfg.attention_layers())
    }

    /// [`Self::session_with`] whose attention caches are paged when the backend has virtual
    /// memory: backed as the sequence grows, prefix chunks shareable between sessions (see
    /// [`KvShare`]).
    pub fn session_paged(&self, b: &B, capacity: usize, kv_format: KvFormat) -> Result<Session<B>> {
        self.session_in(b, capacity, kv_format, b.vm_chunk_len() > 0)
    }

    fn session_in(
        &self,
        b: &B,
        capacity: usize,
        kv_format: KvFormat,
        paged: bool,
    ) -> Result<Session<B>> {
        let c = &self.cfg;
        kv_format.check_head_dim(c.head_dim)?;
        let kv_len = kv_format
            .cache_slots(capacity, c.kv_heads, c.head_dim)
            .ok_or_else(|| Error::Config("KV cache size overflows".into()))?;
        if capacity == 0 || capacity > c.max_positions {
            return Err(Error::Config(format!(
                "session capacity {capacity} outside 1..={}",
                c.max_positions
            )));
        }
        let mut kv = Vec::new();
        let mut conv = Vec::new();
        let mut ssm = Vec::new();
        for kind in &c.layers {
            match kind {
                LayerKind::FullAttention if paged => {
                    kv.push((b.alloc_virtual(kv_len)?, b.alloc_virtual(kv_len)?))
                }
                LayerKind::FullAttention => kv.push((b.alloc(kv_len)?, b.alloc(kv_len)?)),
                LayerKind::Gdn => {
                    conv.push(b.alloc((c.conv_width - 1) * c.gdn_qkv())?);
                    ssm.push(b.alloc(c.gdn_v_heads * c.gdn_v_dim * c.gdn_k_dim)?);
                }
            }
        }
        let kv_row = c.kv_heads * kv_format.row_slots(c.head_dim);
        self.q4_check_kv_row(kv_row)?;
        self.q4_session_state(b, kv_len, paged, &mut kv, &mut conv)?;
        Ok(Session {
            pos: 0,
            capacity,
            rope_delta: 0,
            cuts: Vec::new(),
            kv_format,
            kv,
            kv_row,
            conv,
            ssm,
            spec: None,
            id: NEXT_SESSION.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            layers: None,
            q4: qwen4::Q4Session::default(),
            q4_spec: None,
            dsp2: None,
            paging: paged.then(|| {
                let chunk = b.vm_chunk_len();
                paging::KvPaging::new(chunk, kv_len.div_ceil(chunk))
            }),
        })
    }

    pub fn workspace(&self, b: &B, max_tokens: usize) -> Result<Workspace<B>> {
        self.workspace_with(b, max_tokens, true)
    }

    /// f32 slots of an int8 twin of `h` at `t` rows: the most any layout the backend's int8
    /// linears over `h` (a mixer's first projection, the dense MLP's gate) read takes; 0 when none.
    fn int8_twin_slots(&self, b: &B, t: usize) -> usize {
        let w = &self.w;
        let mut slots = 0;
        for l in &w.layers {
            let first = match &l.mixer {
                Mixer::Gdn { qkv, .. } => qkv.0.first(),
                Mixer::Attention { query, .. } => Some(query),
            };
            let gate = match &l.ffn {
                Ffn::Dense(d) => Some(&ffn_at(d, t, self.fuse_rows).gate),
                Ffn::Moe(_) => None,
            };
            for d in first.into_iter().chain(gate) {
                if let Some(layout) = b.int8_twin_layout(&w.view(d), t) {
                    slots = slots.max(b.int8_twin_slots(t, d.k, layout));
                }
            }
        }
        slots
    }

    /// [`Self::workspace`]; `rows`: whether chunks can keep their embeddings and final hidden rows
    /// (`Workspace::keep_rows`, which MTP drafting needs and DFlash does not).
    pub fn workspace_with(&self, b: &B, max_tokens: usize, rows: bool) -> Result<Workspace<B>> {
        self.workspace_in(b, max_tokens, rows, 0)
    }

    /// [`Self::workspace_with`] whose wide buffers keep only `head_rows` rows of their own: wide
    /// steps map the rest to chunks the expert cache's tail lends ([`Self::expert_tick`]), and
    /// a long decode run gives them back. Whole buffers when the model has no expert slots in
    /// virtual memory.
    pub fn workspace_elastic(
        &self,
        b: &B,
        max_tokens: usize,
        rows: bool,
        head_rows: usize,
    ) -> Result<Workspace<B>> {
        let ws = self.workspace_in(b, max_tokens, rows, head_rows)?;
        if let (Some(el), Some(e)) = (&ws.elastic, &self.experts) {
            let mut e = e.lock().expect("expert cache lock");
            let c = &mut e.cache;
            // Slots the shrink at the memory budget keeps, so the tail can still be lent.
            c.reserve = (el.max_lent() * b.vm_chunk_len() * 4).div_ceil(c.slot_bytes.max(1)) + 1;
            eprintln!(
                "workspace: rows past {} of {} borrow up to {} MiB from the expert slots",
                el.head_rows(),
                max_tokens,
                el.max_lent() * b.vm_chunk_len() * 4 >> 20
            );
        }
        Ok(ws)
    }

    /// Whether the expert cache can lend chunks of its tail.
    fn can_lend_tail(&self) -> bool {
        self.experts
            .as_ref()
            .is_some_and(|e| e.lock().expect("expert cache lock").cache.can_lend_tail())
    }

    fn workspace_in(
        &self,
        b: &B,
        max_tokens: usize,
        rows: bool,
        head_rows: usize,
    ) -> Result<Workspace<B>> {
        let c = &self.cfg;
        let t = max_tokens;
        let mut el = match head_rows > 0 && self.can_lend_tail() {
            true => Elastic::new(b, t, head_rows)?,
            false => None,
        };
        // Fused projections and the fused MLP gate|up only run up to fuse_rows rows.
        let tf = t.min(self.fuse_rows);
        let q8_slots = self.int8_twin_slots(b, t);
        let tr = if rows { t } else { 1 };
        // Scratch of a layer's three phases: the GDN mixer, the attention mixer and the MLP (the
        // dense SwiGLU, a MoE block's shared expert; routed experts will need their own scratch
        // once the MoE ops land). Each phase finishes into `y` before the next starts, so with
        // virtual memory the phases overlay one another.
        let gdn = [
            t * c.gdn_qkv(),
            t * c.gdn_qkv(),
            t * c.gdn_v(),
            t * 2 * c.gdn_v_heads,
            t * c.gdn_v(),
        ];
        let attn = [
            t * c.q_dim(),
            t * c.q_dim(),
            t * c.kv_dim(),
            t * c.kv_dim(),
            t * c.q_dim(),
            t * c.kv_dim(),
            t * c.q_dim(),
        ];
        let mlp = [t * c.mlp_width(), t * c.mlp_width()];
        let elastic_groups = match el.as_mut() {
            // The phases overlay as with `overlay`, rows past the head borrowed.
            Some(e) => {
                let mut out = Vec::with_capacity(3);
                for (i, g) in [&gdn[..], &attn[..], &mlp[..]].into_iter().enumerate() {
                    if i > 0 {
                        e.group();
                    }
                    out.push(g.iter().map(|&l| e.buf(b, l / t)).collect::<Result<Vec<_>>>()?);
                }
                e.region();
                Some((out, Vec::new()))
            }
            None => overlay(b, &[&gdn, &attn, &mlp])?,
        };
        let (bufs, backing) = match elastic_groups {
            Some(o) => o,
            None => (
                [&gdn[..], &attn[..], &mlp[..]]
                    .iter()
                    .map(|g| g.iter().map(|&l| b.alloc(l)).collect::<Result<Vec<_>>>())
                    .collect::<Result<Vec<_>>>()?,
                Vec::new(),
            ),
        };
        let mut bufs = bufs.into_iter();
        let mut next = || bufs.next().expect("three groups").into_iter();
        let (mut g_gdn, mut g_attn, mut g_mlp) = (next(), next(), next());
        let take = |g: &mut std::vec::IntoIter<B::Buffer>| g.next().expect("group sized above");
        // The other wide buffers, in [`Workspace::elastic_parts`] order.
        let mut wide = |b: &B, row_slots: usize| match el.as_mut() {
            Some(e) => e.buf(b, row_slots),
            None => b.alloc(t * row_slots),
        };
        let (x, h, y) = (wide(b, c.hidden)?, wide(b, c.hidden)?, wide(b, c.hidden)?);
        let twins = match b.bf16_twins() {
            true => Some(Twins {
                z: wide(b, c.gdn_v())?,
                attn: wide(b, c.q_dim())?,
                h: b.alloc(tf * c.hidden)?,
                mg: b.alloc(tf * c.mlp_width())?,
                hq: match q8_slots {
                    0 => None,
                    n => Some(b.alloc(n)?),
                },
            }),
            false => None,
        };
        let moe = self.moe_bufs(b, t, &mut wide)?;
        let q4 = self.q4_bufs(b, t, &mut wide)?;
        if let Some(e) = el.as_mut() {
            e.finish();
        }
        Ok(Workspace {
            max_tokens,
            live: Vec::new(),
            queued: false,
            x,
            h,
            y,
            qkv: take(&mut g_gdn),
            conv_out: take(&mut g_gdn),
            z: take(&mut g_gdn),
            ab: take(&mut g_gdn),
            o: take(&mut g_gdn),
            q: take(&mut g_attn),
            g: take(&mut g_attn),
            k: take(&mut g_attn),
            v: take(&mut g_attn),
            qn: take(&mut g_attn),
            kn: take(&mut g_attn),
            attn: take(&mut g_attn),
            mg: take(&mut g_mlp),
            mu: take(&mut g_mlp),
            fused: b.alloc(tf * (c.gdn_qkv() + c.gdn_v()).max(2 * c.q_dim() + 2 * c.kv_dim()))?,
            gu: b.alloc(tf * 2 * c.mlp_width())?,
            // z and attn at every width (their output projections take bf16 at prefill widths
            // too); h and mg only at the fused widths that consume them.
            twins,
            last: b.alloc(c.hidden)?,
            last_n: b.alloc(c.hidden)?,
            next_id: b.alloc(1)?,
            logits: b.alloc(c.vocab)?,
            hidden: b.alloc(self.fuse_rows.max(VERIFY_MAX) * c.hidden)?,
            logits_rows: b.alloc(self.fuse_rows.max(VERIFY_MAX) * c.vocab)?,
            last_row: 0,
            keep_rows: false,
            emb: b.alloc(tr * c.hidden)?,
            rows_hidden: b.alloc(tr * c.hidden)?,
            resid: match &c.qwen4 {
                Some(_) => b.alloc(tr.max(VERIFY_MAX) * c.wide())?,
                None => b.alloc(1)?,
            },
            capture: Vec::new(),
            kv_f32: None,
            features: None,
            moe,
            spec_rows: None,
            spec_state: None,
            rows,
            q4,
            elastic: el,
            backing,
        })
    }

    /// MoE buffers for `t` rows (None for a dense model).
    /// `wide` allocates a buffer of `t` rows of the given f32 slots (see [`Self::workspace_in`]).
    fn moe_bufs(
        &self,
        b: &B,
        t: usize,
        wide: &mut impl FnMut(&B, usize) -> Result<B::Buffer>,
    ) -> Result<Option<MoeBufs<B>>> {
        let FfnConfig::Moe(mc) = self.cfg.ffn else {
            return Ok(None);
        };
        let (e, k, sets) = (mc.experts, mc.top_k, self.w.experts.len());
        // Scratch for the largest any layer's experts need (a probe cache without slots).
        let probe = ExpertCache::new(b, sets, e, self.max_record_bytes().max(16), 0)?;
        let scratch = (0..sets)
            .map(|i| b.moe_scratch_len(&probe.bank(i, &self.w.experts[i]), t, k))
            .max()
            .unwrap_or(1);
        let logits = wide(b, e + 1)?;
        let routed = wide(b, self.cfg.hidden)?;
        Ok(Some(MoeBufs {
            logits,
            score: b.alloc(t)?,
            ids: b.alloc(t * k)?,
            wts: b.alloc(t * k)?,
            scratch: b.alloc(scratch.max(1))?,
            routed,
            live: b.alloc(t)?,
            masked: false,
        }))
    }

    /// Makes every chunk of `ws` keep the residual outputs of target `layers` (block indices) in
    /// its feature buffer, for a draft model conditioned on them.
    pub fn enable_capture(&self, b: &B, ws: &mut Workspace<B>, layers: &[usize]) -> Result<()> {
        if let Some(&bad) = layers.iter().find(|&&l| l >= self.cfg.layers.len()) {
            return Err(Error::Config(format!("capture layer {bad} out of range")));
        }
        ws.features = Some(b.alloc(ws.max_tokens * layers.len() * self.cfg.hidden)?);
        ws.capture = layers.to_vec();
        Ok(())
    }

    /// Feeds `ids` (any length, processed in workspace-sized chunks) and returns the logits after
    /// the last one. Rotary positions are `cache position + session.rope_delta`.
    pub fn forward(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        ids: &[u32],
    ) -> Result<Vec<f32>> {
        self.forward_with(b, s, ws, ids, None, &[])
    }

    /// `forward` with explicit MRoPE positions (one (t, h, w) triple per id) and embedding rows
    /// that replace image placeholder embeddings.
    pub fn forward_with(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        ids: &[u32],
        positions: Option<&[[u32; 3]]>,
        inserts: &[EmbedInsert<'_, B::Buffer>],
    ) -> Result<Vec<f32>> {
        self.advance(b, s, ws, ids, positions, inserts)?;
        self.logits(b, ws)
    }

    /// Feeds `ids` like [`Self::forward_with`] without producing logits; follow with
    /// [`Self::logits`] or [`Self::candidates`] when the next token is needed.
    pub fn advance(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        ids: &[u32],
        positions: Option<&[[u32; 3]]>,
        inserts: &[EmbedInsert<'_, B::Buffer>],
    ) -> Result<()> {
        self.advance_snap(b, s, ws, ids, positions, inserts, &mut [])
    }

    /// [`Self::advance`] by the one token whose id is in the workspace's device slot (the one
    /// [`Self::argmax_into`] last selected), so the step queues behind the previous one without
    /// a host round trip. Its graph recording (one per session, like a decode step's) embeds
    /// from that slot every run.
    pub fn advance_from(&self, b: &B, s: &mut Session<B>, ws: &mut Workspace<B>) -> Result<()> {
        self.expert_tick(b, ws, 1)?;
        if s.pos >= s.capacity {
            return Err(Error::Config(format!(
                "{} + 1 tokens exceed session capacity {}",
                s.pos, s.capacity
            )));
        }
        s.prepare_kv(b, s.pos, s.pos + 1)?;
        let recording = s.spec.as_ref().is_some_and(|sp| sp.recording);
        let shape = 1
            | u64::from(recording) << 8
            | u64::from(!ws.capture.is_empty()) << 9
            | u64::from(ws.keep_rows) << 10
            | 1 << 11;
        let key = graph_key(GRAPH_ADVANCE, shape, s, Some(s.pos + 1));
        if self.cfg.qwen4.is_some() || s.kv_streamed() {
            self.chunk(b, s, ws, Ids::Slot(1), 0, None, &[], &mut [])?;
        } else {
            b.graph(key, &mut || {
                self.chunk(b, s, ws, Ids::Slot(1), 0, None, &[], &mut [])
            })?;
        }
        ws.last_row = 0;
        Ok(())
    }

    /// Greedy selection on the device: the best next id among the first `limit` goes to the
    /// workspace's slot (for [`Self::advance_from`]) and a copy of it is queued to host fetch
    /// slot `slot` (0..8), which [`Self::next_id`] returns. Queue the next step before fetching
    /// and the device never waits for the host.
    pub fn argmax_into(
        &self,
        b: &B,
        ws: &mut Workspace<B>,
        limit: usize,
        slot: usize,
    ) -> Result<()> {
        self.head(b, ws)?;
        let v = self.cfg.vocab;
        b.argmax_to(&ws.logits, limit.min(v), &mut ws.next_id, 0)?;
        b.fetch_u32_begin(&ws.next_id, 0, slot)
    }

    /// The id an [`Self::argmax_into`] with fetch slot `slot` selected (waits for that step).
    pub fn next_id(&self, b: &B, ws: &Workspace<B>, slot: usize) -> Result<u32> {
        b.fetch_u32(&ws.next_id, 0, slot)
    }

    /// [`Self::advance`] that also fills each of `snaps` with the recurrent state at its `pos`
    /// (inside `s.pos ..= s.pos + ids.len()`), without splitting the chunk's projections there.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_snap(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        ids: &[u32],
        positions: Option<&[[u32; 3]]>,
        inserts: &[EmbedInsert<'_, B::Buffer>],
        snaps: &mut [Checkpoint<B>],
    ) -> Result<()> {
        self.expert_tick(b, ws, ids.len())?;
        if positions.is_some_and(|p| p.len() != ids.len()) {
            return Err(Error::Shape(
                "one position triple per token is required".into(),
            ));
        }
        if ids.is_empty() {
            return Err(Error::Config("forward needs at least one token".into()));
        }
        if s.pos + ids.len() > s.capacity {
            return Err(Error::Config(format!(
                "{} + {} tokens exceed session capacity {}",
                s.pos,
                ids.len(),
                s.capacity
            )));
        }
        let t = ids.len();
        s.prepare_kv(b, s.pos, s.pos + t)?;
        if t <= self.fuse_rows
            && t <= ws.max_tokens
            && positions.is_none()
            && inserts.is_empty()
            && snaps.is_empty()
            // Recorded steps run every layer; an early-exit session runs eagerly.
            && s.layers.is_none()
            && self.cfg.qwen4.is_none()
            // A recording would fix the size of the host rows it uploads.
            && !s.kv_streamed()
        {
            // Decode and verify steps repeat with the same structure: one recorded graph per shape.
            let recording = s.spec.as_ref().is_some_and(|sp| sp.recording);
            let shape = t as u64
                | u64::from(recording) << 8
                | u64::from(!ws.capture.is_empty()) << 9
                | u64::from(ws.keep_rows) << 10;
            let kv = (t <= STATIC_MAX_TOKENS).then_some(s.pos + t);
            let key = graph_key(GRAPH_ADVANCE, shape, s, kv);
            b.graph(key, &mut || {
                self.chunk(b, s, ws, Ids::Host(ids), 0, None, &[], &mut [])
            })?;
            ws.last_row = t - 1;
            return Ok(());
        }
        for cp in snaps.iter_mut().filter(|cp| cp.pos == s.pos) {
            s.snapshot_into(b, cp)?;
        }
        let chunks = prefill_chunks(ids.len(), ws.max_tokens, self.balanced_chunks());
        for (i, &(base, len)) in chunks.iter().enumerate() {
            let chunk = &ids[base..base + len];
            let pos = positions.map(|p| &p[base..base + chunk.len()]);
            if let Some(&(next, n)) = chunks.get(i + 1).filter(|c| c.0 >= 2) {
                self.ple_hint(&ids[next - 2..next + n]);
            }
            if base > 0 {
                s.set_ple_context(&ids[..base]);
            }
            let r = self.chunk(b, s, ws, Ids::Host(chunk), base, pos, inserts, snaps);
            s.q4.ple_context = None;
            r?;
            ws.last_row = chunk.len() - 1;
        }
        Ok(())
    }

    /// One chunk of `ids`, which start at offset `base` of the `forward_with` call.
    #[allow(clippy::too_many_arguments)]
    fn chunk(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        ids: Ids<'_>,
        base: usize,
        positions: Option<&[[u32; 3]]>,
        inserts: &[EmbedInsert<'_, B::Buffer>],
        snaps: &mut [Checkpoint<B>],
    ) -> Result<()> {
        if self.cfg.qwen4.is_some() {
            return self.chunk_qwen4(b, s, ws, ids, base, positions, inserts, snaps);
        }
        let c = &self.cfg;
        let w = &self.w;
        let t = ids.len();
        let pos0 = s.pos;
        // GDN segments end at each snapshot inside this chunk, then at its end.
        let mut cuts: Vec<usize> = snaps
            .iter()
            .map(|cp| cp.pos)
            .chain(s.cuts.iter().copied())
            .filter(|&p| p > pos0 && p <= pos0 + t)
            .map(|p| p - pos0)
            .chain(std::iter::once(t))
            .collect();
        cuts.sort_unstable();
        cuts.dedup();
        let hd = c.hidden;
        match ids {
            Ids::Host(ids) => b.embed(ids, &w.view(&w.embed), &mut ws.x)?,
            Ids::Slot(n) => b.embed_from(&ws.next_id, 0, n, &w.view(&w.embed), &mut ws.x)?,
        }
        for ins in inserts {
            let (lo, hi) = (ins.token.max(base), (ins.token + ins.rows).min(base + t));
            if lo < hi {
                let src = (ins.row_offset + lo - ins.token) * hd;
                b.copy(ins.buf, src, &mut ws.x, (lo - base) * hd, (hi - lo) * hd)?;
            }
        }
        if ws.keep_rows && ws.rows {
            b.copy(&ws.x, 0, &mut ws.emb, 0, t * hd)?;
        }
        // Axis-major [3, t] positions for explicit MRoPE, else cache position + rope_delta.
        let axis_positions: Option<Vec<u32>> = positions.map(|p| {
            (0..3)
                .flat_map(|a| p.iter().map(move |tri| tri[a]))
                .collect()
        });
        let rope_pos0 = match axis_positions {
            Some(_) => 0, // unused: explicit positions
            None => usize::try_from(pos0 as i64 + s.rope_delta)
                .map_err(|_| Error::Shape("negative rotary position".into()))?,
        };
        let depth = s.layers.unwrap_or(usize::MAX);
        let (mut ai, mut gi) = (0, 0);
        for (li, l) in w.layers.iter().enumerate() {
            if li >= depth {
                break;
            }
            if GRAPH_SEGMENT_STARTS.contains(&li) {
                // Recorded steps launch in segments, so the GPU starts while the rest is submitted.
                b.graph_break()?;
            }
            // Decode and verify widths write bf16 twins of the GEMM inputs (Backend::bf16_twins);
            // the mixers' output projections read a twin at any width the backend takes it.
            let twin = t <= self.fuse_rows;
            let h_twin = if li == 0 {
                b.rms_norm(
                    &ws.x,
                    w.param(l.input_norm),
                    &mut ws.h,
                    t,
                    hd,
                    c.eps,
                    NormKind::Offset,
                )?;
                HTwin::NONE
            } else {
                // The previous layer's MLP residual, fused with this layer's input norm, into the
                // twins the mixer's projections read.
                let mixer_q8 = match &l.mixer {
                    Mixer::Gdn { qkv, .. } => qkv
                        .0
                        .first()
                        .and_then(|d| b.int8_twin_layout(&w.view(d), t)),
                    Mixer::Attention { query, .. } => b.int8_twin_layout(&w.view(query), t),
                };
                let h_twin =
                    add_norm_h(b, ws, w.param(l.input_norm), t, hd, c.eps, twin, mixer_q8)?;
                self.capture_features(b, ws, li - 1, t)?;
                h_twin
            };
            match &l.mixer {
                Mixer::Gdn {
                    qkv,
                    z,
                    qkvz,
                    ab,
                    out,
                    conv,
                    a_log,
                    dt_bias,
                    norm,
                } => {
                    // While a verify window is recorded, its qkv and a/b rows land directly in the
                    // spec buffers commit replays from, and the recurrent state advances into the
                    // shared scratch state, so the session keeps the state to roll back to.
                    let Session {
                        spec,
                        conv: s_conv,
                        ssm: s_ssm,
                        ..
                    } = &mut *s;
                    let (qkv_buf, ab_buf, mut state_out) = match (
                        spec.as_ref().filter(|sp| sp.recording),
                        ws.spec_rows.as_mut(),
                        ws.spec_state.as_mut(),
                    ) {
                        (
                            Some(_),
                            Some(SpecRows {
                                qkv: sq,
                                conv_out: so,
                                ab: sa,
                            }),
                            Some((sc, ss)),
                        ) => (&mut sq[gi], &mut sa[gi], Some((sc, ss, &mut so[gi]))),
                        _ => (&mut ws.qkv, &mut ws.ab, None),
                    };
                    match qkvz.as_ref().filter(|_| t <= self.fuse_rows) {
                        Some(f) => {
                            b.linear(&ws.h, &w.view(f), &mut ws.fused, t)?;
                            b.split_cols(
                                &ws.fused,
                                t,
                                f.rows,
                                &mut [
                                    (&mut *qkv_buf, qkv.0[0].row_begin - f.row_begin, qkv.rows()),
                                    (&mut ws.z, z.row_begin - f.row_begin, z.rows),
                                ],
                            )?;
                            linear_runs(b, |d| w.view(d), &ws.h, ab, ab_buf, &mut ws.conv_out, t)?;
                        }
                        None => {
                            // conv_out ([t, gdn_qkv]) is only written after the projections.
                            gdn_projections(
                                b,
                                |d| w.view(d),
                                &ws.h,
                                ws.twins.as_ref().filter(|_| h_twin.bf16).map(|tw| &tw.h),
                                ws.twins
                                    .as_ref()
                                    .and_then(|tw| tw.hq.as_ref())
                                    .zip(h_twin.q8),
                                (qkv, &mut *qkv_buf),
                                (z, &mut ws.z),
                                (ab, &mut *ab_buf),
                                &mut ws.conv_out,
                                t,
                                false,
                            )?;
                        }
                    }
                    let mut row0 = 0;
                    for &end in &cuts {
                        let cs = ConvShape {
                            tokens: end - row0,
                            channels: c.gdn_qkv(),
                            width: c.conv_width,
                            row0,
                        };
                        let gs = GdnShape {
                            tokens: end - row0,
                            k_heads: c.gdn_k_heads,
                            v_heads: c.gdn_v_heads,
                            k_dim: c.gdn_k_dim,
                            v_dim: c.gdn_v_dim,
                            row0,
                        };
                        let (cw, al, dt) = (w.param(*conv), w.param(*a_log), w.param(*dt_bias));
                        match &mut state_out {
                            Some((sc, ss, so)) => {
                                b.conv1d_silu_from(qkv_buf, cw, &s_conv[gi], sc, so, cs)?;
                                b.gated_delta_net_out(
                                    so, ab_buf, al, dt, &s_ssm[gi], ss, &mut ws.o, gs,
                                )?;
                            }
                            None => {
                                // One op: backends fuse the q / k convolution into the
                                // recurrence's prepare pass (bit-identical to the two ops;
                                // conv_out is left as scratch: nothing reads it after).
                                b.conv1d_silu_gated_delta_net(
                                    qkv_buf,
                                    cw,
                                    &mut s_conv[gi],
                                    &mut ws.conv_out,
                                    ab_buf,
                                    al,
                                    dt,
                                    &mut s_ssm[gi],
                                    &mut ws.o,
                                    cs,
                                    gs,
                                )?;
                            }
                        }
                        for cp in snaps.iter_mut().filter(|cp| cp.pos == pos0 + end) {
                            cp.put_layer(b, gi, &s_conv[gi], &s_ssm[gi])?;
                        }
                        row0 = end;
                    }
                    let tiled = tile_v_heads(b, c, ws, t)?;
                    let o = if tiled { &ws.conv_out } else { &ws.o };
                    // z = silu(z) * plain_rmsnorm(o)
                    let rows = t * c.gdn_v_heads;
                    match ws.twins.as_mut().filter(|_| b.takes_bf16(&w.view(out), t)) {
                        Some(tw) => {
                            b.rms_norm_gated_twin(
                                o,
                                w.param(*norm),
                                &mut ws.z,
                                &mut tw.z,
                                rows,
                                c.gdn_v_dim,
                                c.eps,
                                NormKind::Plain,
                            )?;
                            linear_from(b, &ws.z, Some(&tw.z), &w.view(out), &mut ws.y, t)?;
                        }
                        None => {
                            b.rms_norm_gated(
                                o,
                                w.param(*norm),
                                &mut ws.z,
                                rows,
                                c.gdn_v_dim,
                                c.eps,
                                NormKind::Plain,
                            )?;
                            b.linear(&ws.z, &w.view(out), &mut ws.y, t)?;
                        }
                    }
                    gi += 1;
                }
                Mixer::Attention { .. } => {
                    let rope = match &axis_positions {
                        Some(p) => Rope::Axes(p),
                        None => Rope::At(rope_pos0),
                    };
                    let kv_format = s.kv_format;
                    s.stream_upload(b, ai)?;
                    self.attention_mixer(
                        b,
                        ws,
                        &l.mixer,
                        &mut s.kv[ai],
                        kv_format,
                        (t, pos0),
                        rope,
                        (h_twin, true),
                    )?;
                    ai += 1;
                }
            }
            let mlp_q8 = match &l.ffn {
                Ffn::Dense(d) => b.int8_twin_layout(&w.view(&ffn_at(d, t, self.fuse_rows).gate), t),
                Ffn::Moe(_) => None,
            };
            let h_twin = add_norm_h(b, ws, w.param(l.post_norm), t, hd, c.eps, twin, mlp_q8)?;
            self.mlp(b, ws, l, t, h_twin)?;
            // The MLP residual is added by the next layer's fused input norm.
        }
        b.add(&mut ws.x, &ws.y, t * hd)?;
        self.capture_features(b, ws, w.layers.len() - 1, t)?;
        if ws.keep_rows && ws.rows {
            b.rms_norm(
                &ws.x,
                w.param(w.final_norm),
                &mut ws.rows_hidden,
                t,
                hd,
                c.eps,
                NormKind::Offset,
            )?;
        }
        s.pos += t;
        Ok(())
    }

    /// Next-token logits after the last `advance`d token (downloaded: the whole vocabulary).
    pub fn logits(&self, b: &B, ws: &mut Workspace<B>) -> Result<Vec<f32>> {
        self.head(b, ws)?;
        let mut out = vec![0.0; self.cfg.vocab];
        b.synchronize()?;
        b.download(&ws.logits, &mut out)?;
        Ok(out)
    }

    /// The `k` best next-token candidates among the first `limit` ids, selected on the device:
    /// only `k` (id, logit) pairs cross to the host.
    pub fn candidates(
        &self,
        b: &B,
        ws: &mut Workspace<B>,
        k: usize,
        limit: usize,
    ) -> Result<Vec<(u32, f32)>> {
        self.head(b, ws)?;
        let v = self.cfg.vocab;
        Ok(b.top_k(&ws.logits, 1, v, limit.min(v), k)?
            .pop()
            .unwrap_or_default())
    }

    /// Log-probabilities (over the first `limit` ids) of `targets` after the last advanced row.
    pub fn last_logprobs(
        &self,
        b: &B,
        ws: &mut Workspace<B>,
        targets: &[u32],
        limit: usize,
    ) -> Result<Vec<f32>> {
        self.head(b, ws)?;
        let v = self.cfg.vocab;
        b.log_softmax_gather(&ws.logits, 1, v, limit.min(v), targets)
    }

    /// Gated attention mixer of one layer: `ws.h` (normed input, `t` rows) to `ws.y`, appending
    /// K/V at cache rows `pos0..` of `kv`.
    #[allow(clippy::too_many_arguments)]
    /// `(h_twin, twin)`: whether `ws.h`'s bf16 twin is current, and whether the gated output's
    /// twin may be written for the output projection (it is, when the backend takes it at `t`).
    #[allow(clippy::too_many_arguments)]
    fn attention_mixer(
        &self,
        b: &B,
        ws: &mut Workspace<B>,
        mixer: &Mixer,
        kv: &mut (B::Buffer, B::Buffer),
        kv_format: KvFormat,
        (t, pos0): (usize, usize),
        rope: Rope<'_>,
        (h_twin, twin): (HTwin, bool),
    ) -> Result<()> {
        let (c, w) = (&self.cfg, &self.w);
        let Mixer::Attention {
            query,
            gate,
            key,
            value,
            fused,
            output,
            q_norm,
            k_norm,
            qsa: _,
        } = mixer
        else {
            return Err(Error::Config("attention_mixer on a GDN layer".into()));
        };
        match fused.as_ref().filter(|_| t <= self.fuse_rows) {
            Some(f) => {
                b.linear(&ws.h, &w.view(f), &mut ws.fused, t)?;
                let col = |d: &WDesc| d.row_begin - f.row_begin;
                b.split_cols(
                    &ws.fused,
                    t,
                    f.rows,
                    &mut [
                        (&mut ws.q, col(query), query.rows),
                        (&mut ws.g, col(gate), gate.rows),
                        (&mut ws.k, col(key), key.rows),
                        (&mut ws.v, col(value), value.rows),
                    ],
                )?;
            }
            None => {
                // One linears call: backends quantize ws.h once for the four projections.
                let part = |d: &WDesc| {
                    [LinearPart {
                        w: w.view(d),
                        col: 0,
                    }]
                };
                let (pq, pg, pk, pv) = (part(query), part(gate), part(key), part(value));
                b.linears(
                    &ws.h,
                    ws.twins.as_ref().filter(|_| h_twin.bf16).map(|tw| &tw.h),
                    ws.twins
                        .as_ref()
                        .and_then(|tw| tw.hq.as_ref())
                        .zip(h_twin.q8),
                    &mut [
                        LinearDst {
                            y: &mut ws.q,
                            ld: query.rows,
                            parts: &pq,
                        },
                        LinearDst {
                            y: &mut ws.g,
                            ld: gate.rows,
                            parts: &pg,
                        },
                        LinearDst {
                            y: &mut ws.k,
                            ld: key.rows,
                            parts: &pk,
                        },
                        LinearDst {
                            y: &mut ws.v,
                            ld: value.rows,
                            parts: &pv,
                        },
                    ],
                    &mut ws.fused,
                    t,
                )?;
            }
        }
        b.rms_norm(
            &ws.q,
            w.param(*q_norm),
            &mut ws.qn,
            t * c.heads,
            c.head_dim,
            c.eps,
            NormKind::Offset,
        )?;
        b.rms_norm(
            &ws.k,
            w.param(*k_norm),
            &mut ws.kn,
            t * c.kv_heads,
            c.head_dim,
            c.eps,
            NormKind::Offset,
        )?;
        self.attend_rows(b, ws, kv, kv_format, t, pos0, rope)?;
        match ws
            .twins
            .as_mut()
            .filter(|_| twin && b.takes_bf16(&w.view(output), t))
        {
            Some(tw) => {
                b.sigmoid_mul_twin(&mut ws.attn, &ws.g, &mut tw.attn, t * c.q_dim())?;
                linear_from(b, &ws.attn, Some(&tw.attn), &w.view(output), &mut ws.y, t)?;
            }
            None => {
                b.sigmoid_mul(&mut ws.attn, &ws.g, t * c.q_dim())?;
                b.linear(&ws.attn, &w.view(output), &mut ws.y, t)?;
            }
        }
        Ok(())
    }

    /// Rotates rows `0 .. t` of `ws.qn` / `ws.kn`, appends them with `ws.v` to `kv` at cache rows
    /// `pos0 ..` and attends, into rows `0 .. t` of `ws.attn`.
    #[allow(clippy::too_many_arguments)]
    fn attend_rows(
        &self,
        b: &B,
        ws: &mut Workspace<B>,
        kv: &mut (B::Buffer, B::Buffer),
        kv_format: KvFormat,
        t: usize,
        pos0: usize,
        rope: Rope<'_>,
    ) -> Result<()> {
        let c = &self.cfg;
        match rope {
            Rope::Axes(p) => {
                let rope = |heads| RopePosShape {
                    tokens: t,
                    heads,
                    head_dim: c.head_dim,
                    rotary_dim: c.rotary_dim,
                    theta: c.rope_theta,
                    axes: 3,
                    layout: RopeLayout::Interleaved,
                };
                b.rope_positions(&mut ws.qn, p, rope(c.heads))?;
                b.rope_positions(&mut ws.kn, p, rope(c.kv_heads))?;
            }
            Rope::At(rope_pos0) => {
                let rope = |heads| RopeShape {
                    tokens: t,
                    heads,
                    head_dim: c.head_dim,
                    rotary_dim: c.rotary_dim,
                    pos0: rope_pos0,
                    theta: c.rope_theta,
                };
                b.rope(&mut ws.qn, rope(c.heads))?;
                b.rope(&mut ws.kn, rope(c.kv_heads))?;
            }
        }
        let (kc, vc) = kv;
        let store = KvStoreShape {
            tokens: t,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            pos0,
            format: kv_format,
        };
        b.kv_store(&ws.kn, &ws.v, kc, vc, store)?;
        let shape = AttnShape {
            tokens: t,
            heads: c.heads,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            pos0,
            kv: kv_format,
        };
        if kv_format != KvFormat::F32 && t > self.fuse_rows && b.attention_cached_direct(shape) {
            // The backend reads the cache straight into its attention operands: no f32 rows
            // (2 x 4 bytes per cached value: 512 MB at 64K positions x 4 kv heads x 256).
            let (mut kf, mut vf) = (b.alloc(0)?, b.alloc(0)?);
            b.attention_cached(&ws.qn, kc, vc, &mut kf, &mut vf, &mut ws.attn, shape)?;
        } else if kv_format != KvFormat::F32 && t > self.fuse_rows {
            // Long chunk over a quantized cache: decode the visible rows once per layer (a few
            // ms at 16k positions) and run the f32 prefill kernels on them.
            let rows = (pos0 + t) * c.kv_dim();
            if ws.kv_f32.as_ref().is_none_or(|(k, _)| b.len(k) < rows) {
                let cap = rows.next_power_of_two();
                ws.kv_f32 = Some((b.alloc(cap)?, b.alloc(cap)?));
            }
            let (kf, vf) = ws.kv_f32.as_mut().expect("allocated above");
            // kv_load + attention over the f32 rows, or the backend's direct path (bit-equal).
            b.attention_cached(&ws.qn, kc, vc, kf, vf, &mut ws.attn, shape)?;
        } else {
            b.attention(&ws.qn, kc, vc, &mut ws.attn, shape)?;
        }
        Ok(())
    }

    /// Copies the residual stream after layer `li` into the DFlash features when it is captured.
    fn capture_features(&self, b: &B, ws: &mut Workspace<B>, li: usize, t: usize) -> Result<()> {
        let hd = self.cfg.hidden;
        if let Some(j) = ws.capture.iter().position(|&x| x == li) {
            let cols = ws.capture.len() * hd;
            let f = ws.features.as_mut().expect("allocated with capture");
            b.copy2d(
                &ws.x,
                f,
                Copy2dShape {
                    rows: t,
                    cols: hd,
                    src_offset: 0,
                    src_stride: hd,
                    dst_offset: j * hd,
                    dst_stride: cols,
                },
            )?;
        }
        Ok(())
    }

    /// FFN of one layer: `ws.h` to `ws.y`. Every forward path (chunks, verify, batched verify, MTP)
    /// goes through here, so a new FFN kind only needs an arm in this match.
    /// `h_twin`: which twins of `ws.h` are current.
    fn mlp(&self, b: &B, ws: &mut Workspace<B>, l: &Layer, t: usize, h_twin: HTwin) -> Result<()> {
        match &l.ffn {
            Ffn::Dense(d) => self.swiglu_ffn(b, ws, d, t, h_twin),
            Ffn::Moe(m) => self.moe_ffn(b, ws, m, t, h_twin),
        }
    }

    /// `ws.y = sum_j w_j expert_j(ws.h) + sigmoid(shared_score . ws.h) shared(ws.h)`.
    fn moe_ffn(
        &self,
        b: &B,
        ws: &mut Workspace<B>,
        m: &MoeFfn,
        t: usize,
        h_twin: HTwin,
    ) -> Result<()> {
        let FfnConfig::Moe(mc) = self.cfg.ffn else {
            return Err(Error::Config("MoE layer in a dense config".into()));
        };
        let (e, k, hidden) = (mc.experts, mc.top_k, self.cfg.hidden);
        let experts = self.experts.as_ref().ok_or_else(|| {
            Error::Config("MoE model: call Qwen35Text::enable_experts before running it".into())
        })?;
        let fused = m.router_score.is_some();
        let row_len = if fused { e + 1 } else { e };
        let (gate_offset, gate_stride) = if fused { (e, e + 1) } else { (0, 1) };
        let gate_shape = RowGateShape {
            rows: t,
            dim: hidden,
            gate_offset,
            gate_stride,
        };
        let mut ex = experts.lock().expect("expert cache lock");
        let ex = &mut *ex;
        // Sets in the slotted cache count selections for it; the rest are not counted.
        let (cache, l, counts) = if m.experts < ex.main {
            // decode_only: prefill never counts; slots fill only with experts decode reads.
            let slotted = ex.cache.capacity > 0 && (!ex.policy.decode_only || t <= self.fuse_rows);
            (&mut ex.cache, m.experts, slotted)
        } else {
            (&mut ex.rest, m.experts - ex.main, false)
        };
        // A backend that fuses the shared expert's down projection into the routed experts' op
        // (moe_experts_shared) takes it over from the plain SwiGLU path: the shared product stays
        // in ws.mg and one op forms ws.y = routed + gate * down(product).
        let shared_ffn = ffn_at(&m.shared, t, self.fuse_rows);
        let shared_down = self.w.view(&shared_ffn.down);
        let fuse_shared = self.swiglu_plain(b, ws, &m.shared, t, h_twin) && {
            let mb = ws
                .moe
                .as_ref()
                .ok_or_else(|| Error::Config("workspace has no MoE buffers".into()))?;
            let sd = MoeSharedDown {
                mid: &ws.mg,
                down: shared_down,
                gate: if fused { &mb.logits } else { &mb.score },
                shape: gate_shape,
            };
            b.serves_moe_experts_shared(&cache.bank(l, &self.w.experts[m.experts]), &sd, t, k)
        };
        if !fuse_shared
            && self.moe_add_path(
                b,
                ws,
                m,
                t,
                k,
                h_twin,
                cache.bank(l, &self.w.experts[m.experts]),
            )
        {
            // Prefill on a backend that serves it: the gate logits first, the shared expert's down
            // projection written already gated into ws.y, then the routed sum added onto it: no
            // routed buffer pass (the same roundings as the path below, in another order).
            let mb = ws
                .moe
                .as_mut()
                .ok_or_else(|| Error::Config("workspace has no MoE buffers".into()))?;
            match &m.router_score {
                Some(d) => b.linear(&ws.h, &self.w.view(d), &mut mb.logits, t)?,
                None => {
                    b.linear(&ws.h, &self.w.view(&m.router), &mut mb.logits, t)?;
                    b.linear(&ws.h, &self.w.view(&m.shared_score), &mut mb.score, t)?;
                }
            }
            let (gate, up) = (self.w.view(&shared_ffn.gate), self.w.view(&shared_ffn.up));
            // As swiglu_down composes it when its kernels do not fuse the pair.
            b.linear_swiglu(&ws.h, &gate, &up, &mut ws.mg, t, &mut ws.mu)?;
            let g = if fused { &mb.logits } else { &mb.score };
            b.linear_row_gate(&ws.mg, &shared_down, &mut ws.y, t, g, gate_shape)?;
            let route = MoeRouteShape {
                rows: t,
                row_len,
                experts: e,
                k,
            };
            b.moe_route(
                &mb.logits,
                &mut mb.ids,
                &mut mb.wts,
                if counts {
                    Some(cache.counts_mut(l))
                } else {
                    None
                },
                route,
            )?;
            let bank = cache.bank(l, &self.w.experts[m.experts]);
            return b.moe_experts_add(
                &ws.h,
                &mb.ids,
                &mb.wts,
                &bank,
                &mut ws.y,
                &mut mb.routed,
                &mut mb.scratch,
                t,
                k,
            );
        }
        // Verify widths: the shared expert's product beside the routing and the routed experts'
        // gate and up, which do not read it; the down projections after both.
        if fuse_shared && t <= self.fuse_rows && moe_beside() {
            let (gate, up) = (self.w.view(&shared_ffn.gate), self.w.view(&shared_ffn.up));
            let one = shared_ffn.gate_up.is_some() || b.fuses_swiglu(&gate, &up, t);
            // SAFETY: dropped before the workspace; only the shared branch touches ws.mg's rows
            // until both are done, through this view.
            let mid = one.then(|| unsafe { b.alias(&ws.mg, 0, t * shared_ffn.gate.rows) }).flatten();
            if let Some(mut mid) = mid {
                let (bank, cnt) = cache.bank_counting(l, &self.w.experts[m.experts]);
                let mut cnt = counts.then_some(cnt);
                let mb = ws
                    .moe
                    .as_mut()
                    .ok_or_else(|| Error::Config("workspace has no MoE buffers".into()))?;
                let route = MoeRouteShape { rows: t, row_len, experts: e, k };
                let mut begun = false;
                let r = b.graph_branches(2, &mut |i| {
                    b.scratch_lane(i);
                    if i == 0 {
                        return b.linear_swiglu(&ws.h, &gate, &up, &mut mid, t, &mut ws.gu);
                    }
                    match &m.router_score {
                        Some(d) => b.linear(&ws.h, &self.w.view(d), &mut mb.logits, t)?,
                        None => {
                            b.linear(&ws.h, &self.w.view(&m.router), &mut mb.logits, t)?;
                            b.linear(&ws.h, &self.w.view(&m.shared_score), &mut mb.score, t)?;
                        }
                    }
                    let sd = MoeSharedDown {
                        mid: &ws.mg,
                        down: shared_down,
                        gate: if fused { &mb.logits } else { &mb.score },
                        shape: gate_shape,
                    };
                    begun = b.moe_route_experts_shared_begin(
                        &ws.h,
                        &mb.logits,
                        &mut mb.ids,
                        &mut mb.wts,
                        &bank,
                        &sd,
                        &mut ws.y,
                        &mut mb.scratch,
                        route,
                        cnt.as_deref_mut(),
                        mb.masked.then_some(&mb.live),
                    )?;
                    Ok(())
                });
                b.scratch_lane(0);
                r?;
                let sd = MoeSharedDown {
                    mid: &ws.mg,
                    down: shared_down,
                    gate: if fused { &mb.logits } else { &mb.score },
                    shape: gate_shape,
                };
                let (ids, wts, scratch) = (&mut mb.ids, &mut mb.wts, &mut mb.scratch);
                return if begun {
                    b.moe_route_experts_shared_finish(
                        &ws.h, &mb.logits, ids, wts, &bank, &sd, &mut ws.y, scratch, route,
                    )
                } else {
                    b.moe_route_experts_shared(
                        &ws.h, &mb.logits, ids, wts, &bank, &sd, &mut ws.y, scratch, route, cnt,
                    )
                };
            }
        }
        // The shared expert first (it uses the dense FFN's scratch and writes ws.y, or only its
        // product ws.mg when fused); the routed experts' sum goes to mb.routed, and one pass forms
        // ws.y = routed + gate * shared.
        if fuse_shared {
            self.swiglu_mid(b, ws, shared_ffn, t, shared_ffn.gate.rows)?;
        } else {
            self.swiglu_ffn(b, ws, &m.shared, t, h_twin)?;
        }
        let mb = ws
            .moe
            .as_mut()
            .ok_or_else(|| Error::Config("workspace has no MoE buffers".into()))?;
        // Router logits, with the shared expert's gate logit as one more column when fused.
        match &m.router_score {
            Some(d) => b.linear(&ws.h, &self.w.view(d), &mut mb.logits, t)?,
            None => {
                b.linear(&ws.h, &self.w.view(&m.router), &mut mb.logits, t)?;
                b.linear(&ws.h, &self.w.view(&m.shared_score), &mut mb.score, t)?;
            }
        }
        let route = MoeRouteShape {
            rows: t,
            row_len,
            experts: e,
            k,
        };
        // Without selection counts the fused op may route as well (moe_route_experts_shared).
        // The fused op routes (and counts selections for the cache) inside the experts' op.
        if fuse_shared {
            let (bank, cnt) = cache.bank_counting(l, &self.w.experts[m.experts]);
            let sd = MoeSharedDown {
                mid: &ws.mg,
                down: shared_down,
                gate: if fused { &mb.logits } else { &mb.score },
                shape: gate_shape,
            };
            return b.moe_route_experts_shared(
                &ws.h,
                &mb.logits,
                &mut mb.ids,
                &mut mb.wts,
                &bank,
                &sd,
                &mut ws.y,
                &mut mb.scratch,
                route,
                if counts { Some(cnt) } else { None },
            );
        }
        b.moe_route(
            &mb.logits,
            &mut mb.ids,
            &mut mb.wts,
            if counts {
                Some(cache.counts_mut(l))
            } else {
                None
            },
            route,
        )?;
        let bank = cache.bank(l, &self.w.experts[m.experts]);
        if fuse_shared {
            let sd = MoeSharedDown {
                mid: &ws.mg,
                down: shared_down,
                gate: if fused { &mb.logits } else { &mb.score },
                shape: gate_shape,
            };
            return b.moe_experts_shared(
                &ws.h,
                &mb.ids,
                &mb.wts,
                &bank,
                &sd,
                &mut ws.y,
                &mut mb.scratch,
                t,
                k,
            );
        }
        b.moe_experts(
            &ws.h,
            &mb.ids,
            &mb.wts,
            &bank,
            &mut mb.routed,
            &mut mb.scratch,
            t,
            k,
        )?;
        let gate = if fused { &mb.logits } else { &mb.score };
        b.sigmoid_scale_rows_add(&mut ws.y, gate, &mb.routed, gate_shape)
    }

    /// `ws.y = down(silu(gate(ws.h)) * up(ws.h))`.
    fn swiglu_ffn(
        &self,
        b: &B,
        ws: &mut Workspace<B>,
        d: &DenseFfn,
        t: usize,
        h_twin: HTwin,
    ) -> Result<()> {
        let w = &self.w;
        let d = ffn_at(d, t, self.fuse_rows);
        let width = d.gate.rows;
        let (gate, up) = (w.view(&d.gate), w.view(&d.up));
        let down = w.view(&d.down);
        if let Some(tw) = ws
            .twins
            .as_mut()
            .filter(|_| h_twin.bf16 && b.swiglu_twin(&gate, &up, t))
        {
            // bf16 twins in and out: no activation conversions for gate|up or down.
            let Twins { h, mg, .. } = tw;
            b.linear_swiglu_twin(h, &gate, &up, &mut ws.mg, mg, t)?;
            return linear_from(b, &ws.mg, Some(mg), &down, &mut ws.y, t);
        }
        if let (Some(layout), Some(hq)) =
            (h_twin.q8, ws.twins.as_ref().and_then(|tw| tw.hq.as_ref()))
        {
            if b.int8_twin_layout(&gate, t) == Some(layout) && b.fuses_swiglu(&gate, &up, t) {
                // The int8 twin feeds the fused gate|up directly: no quantization pass.
                b.linear_swiglu_q8(hq, layout, &gate, &up, &mut ws.mg, t)?;
                return b.linear(&ws.mg, &down, &mut ws.y, t);
            }
        }
        if t > self.fuse_rows && b.fuses_swiglu(&gate, &up, t) {
            // Prefill on a backend that fuses this width: no scratch is touched, and the down
            // projection may run fused with it (its input never written as f32).
            return b.swiglu_down(&ws.h, &gate, &up, &down, &mut ws.mg, &mut ws.y, t, &mut ws.mu);
        }
        self.swiglu_mid(b, ws, d, t, width)?;
        b.linear(&ws.mg, &down, &mut ws.y, t)
    }

    /// Whether [`Self::swiglu_ffn`] takes its plain path for `d` at `t` tokens: the SwiGLU product
    /// into `ws.mg` ([`Self::swiglu_mid`]), then the down projection (which an op such as
    /// `moe_experts_shared` may take over).
    fn swiglu_plain(&self, b: &B, ws: &Workspace<B>, d: &DenseFfn, t: usize, h_twin: HTwin) -> bool {
        let w = &self.w;
        let d = ffn_at(d, t, self.fuse_rows);
        let (gate, up) = (w.view(&d.gate), w.view(&d.up));
        let twin = ws.twins.is_some() && h_twin.bf16 && b.swiglu_twin(&gate, &up, t);
        let q8 = match (h_twin.q8, ws.twins.as_ref().and_then(|tw| tw.hq.as_ref())) {
            (Some(layout), Some(_)) => {
                b.int8_twin_layout(&gate, t) == Some(layout) && b.fuses_swiglu(&gate, &up, t)
            }
            _ => false,
        };
        !twin && !q8 && !(t > self.fuse_rows && b.fuses_swiglu(&gate, &up, t))
    }

    /// Whether [`Self::moe_ffn`] forms its output with `linear_row_gate` and `moe_experts_add`
    /// ([`Backend::serves_moe_add`]): at prefill widths where [`Self::swiglu_ffn`] would take
    /// `swiglu_down` (no twins), so the shared expert computes as it does there.
    #[allow(clippy::too_many_arguments)]
    fn moe_add_path(
        &self,
        b: &B,
        ws: &Workspace<B>,
        m: &MoeFfn,
        t: usize,
        k: usize,
        h_twin: HTwin,
        bank: velox_core::ExpertBank<'_, B::Buffer>,
    ) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("VELOX_MOE_ADD").map_or(true, |v| v != "0")) {
            return false;
        }
        let w = &self.w;
        let d = ffn_at(&m.shared, t, self.fuse_rows);
        let (gate, up) = (w.view(&d.gate), w.view(&d.up));
        let twin = ws.twins.is_some() && h_twin.bf16 && b.swiglu_twin(&gate, &up, t);
        let q8 = h_twin.q8.is_some() && ws.twins.as_ref().is_some_and(|tw| tw.hq.is_some());
        !twin
            && !q8
            && t > self.fuse_rows
            && b.fuses_swiglu(&gate, &up, t)
            && b.serves_moe_add(&bank, &gate, &up, &w.view(&d.down), t, k)
    }

    /// `ws.mg = silu(gate(ws.h)) * up(ws.h)`: [`Self::swiglu_ffn`]'s plain path before its down
    /// projection (`d` already resolved for `t` tokens by `ffn_at`).
    fn swiglu_mid(&self, b: &B, ws: &mut Workspace<B>, d: &DenseFfn, t: usize, width: usize) -> Result<()> {
        let w = &self.w;
        let (gate, up) = (w.view(&d.gate), w.view(&d.up));
        if t <= self.fuse_rows && (d.gate_up.is_some() || b.fuses_swiglu(&gate, &up, t)) {
            // Decode and verify: the fused projection (ws.gu is the composed op's scratch), from
            // the concatenated gate_up weight or from separate parents the backend fuses (GGUF).
            b.linear_swiglu(&ws.h, &gate, &up, &mut ws.mg, t, &mut ws.gu)
        } else {
            b.linear(&ws.h, &gate, &mut ws.mg, t)?;
            b.linear(&ws.h, &up, &mut ws.mu, t)?;
            b.silu_mul(&mut ws.mg, &ws.mu, t * width)
        }
    }

    /// [`Self::advance`] that also hands every chunk's rows to `on_chunk` (with `ws.keep_rows`
    /// set): composed embeddings in `ws.emb`, final-normed hidden rows in `ws.rows_hidden`, and
    /// the chunk's offset into `ids` and its token count. Each of `snaps` is filled with the recurrent state at its
    /// `pos` (within `s.pos ..= s.pos + ids.len()`; positions outside are left untouched).
    #[allow(clippy::too_many_arguments)]
    pub fn advance_rows(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        ids: &[u32],
        positions: Option<&[[u32; 3]]>,
        inserts: &[EmbedInsert<'_, B::Buffer>],
        snaps: &mut [Checkpoint<B>],
        on_chunk: &mut dyn FnMut(&Workspace<B>, usize, usize) -> Result<()>,
    ) -> Result<()> {
        self.expert_tick(b, ws, ids.len())?;
        ws.keep_rows = true;
        let mut r = Ok(());
        let chunks = prefill_chunks(ids.len(), ws.max_tokens, self.balanced_chunks());
        for (i, &(base, len)) in chunks.iter().enumerate() {
            let chunk = &ids[base..base + len];
            let pos = positions.map(|p| &p[base..base + chunk.len()]);
            if let Some(&(next, n)) = chunks.get(i + 1).filter(|c| c.0 >= 2) {
                self.ple_hint(&ids[next - 2..next + n]);
            }
            if base > 0 {
                s.set_ple_context(&ids[..base]);
            }
            r = self
                .advance_snap(b, s, ws, chunk, pos, &shift_inserts(inserts, base), snaps)
                .and_then(|()| on_chunk(ws, base, chunk.len()));
            if r.is_err() {
                break;
            }
        }
        ws.keep_rows = false;
        r
    }

    /// Speculative verify: feeds `ids` (the pending token, then drafts; at most [`VERIFY_MAX`] and
    /// one workspace chunk) at rotary positions `cache position + rope_delta`, recording what
    /// [`Self::commit`] needs, and returns the `k` best candidates (ids below `limit`) after each
    /// of them. The final-normed hidden rows stay in `ws.hidden` for draft models.
    #[allow(clippy::too_many_arguments)]
    pub fn verify(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        ids: &[u32],
        k: usize,
        limit: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        self.expert_tick(b, ws, ids.len())?;
        if self.cfg.qwen4.is_some() {
            return self.verify_qwen4(b, s, ws, ids, k, limit);
        }
        let t = ids.len();
        if t == 0 || t > VERIFY_MAX || t > ws.max_tokens {
            return Err(Error::Shape(format!(
                "verify takes 1..={} tokens, got {t}",
                VERIFY_MAX.min(ws.max_tokens)
            )));
        }
        self.ensure_spec(s)?;
        self.ensure_spec_rows(b, ws)?;
        if s.pos + t > s.capacity {
            return Err(Error::Config(format!(
                "{} + {t} tokens exceed session capacity {}",
                s.pos, s.capacity
            )));
        }
        s.prepare_kv(b, s.pos, s.pos + t)?;
        let (c, w) = (&self.cfg, &self.w);
        // Snapshot, forward and output head are one recorded step per window length.
        let shape = t as u64 | u64::from(!ws.capture.is_empty()) << 9;
        let kv = (t <= STATIC_MAX_TOKENS).then_some(s.pos + t);
        let key = graph_key(GRAPH_VERIFY, shape, s, kv);
        let streamed = s.kv_streamed();
        let mut step = || {
            {
                // The window's GDN layers advance from the session's state into the spec buffers
                // (see `chunk`), so the state to roll back to stays in place.
                let Session { spec, pos, .. } = &mut *s;
                let sp = spec.as_mut().expect("allocated above");
                sp.pos0 = *pos;
                sp.tokens = t;
                sp.recording = true;
            }
            let r = self.chunk(b, s, ws, Ids::Host(ids), 0, None, &[], &mut []);
            if let Some(sp) = s.spec.as_mut() {
                sp.recording = false;
            }
            r?;
            ws.last_row = t - 1;
            b.rms_norm(
                &ws.x,
                w.param(w.final_norm),
                &mut ws.hidden,
                t,
                c.hidden,
                c.eps,
                NormKind::Offset,
            )?;
            b.linear(&ws.hidden, &w.view(&w.head), &mut ws.logits_rows, t)
        };
        if streamed {
            step()?;
        } else {
            b.graph(key, &mut step)?;
        }
        b.top_k(&ws.logits_rows, t, c.vocab, limit.min(c.vocab), k)
    }

    /// Keeps the first `keep` tokens of the last `verify` window and discards the rest: the
    /// session ends at `window start + keep`. Attention rows past that are simply overwritten
    /// later; the recurrent state is restored and the kept prefix replayed from the recorded
    /// projections.
    pub fn commit(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        keep: usize,
    ) -> Result<()> {
        if self.cfg.qwen4.is_some() {
            let _ = ws;
            return self.commit_qwen4(b, s, keep);
        }
        let c = &self.cfg;
        // Static, and no attention (bucket 0).
        let key = graph_key(GRAPH_COMMIT, keep as u64, s, Some(0));
        let Session {
            spec,
            conv,
            ssm,
            pos,
            ..
        } = &mut *s;
        let sp = spec
            .as_mut()
            .ok_or_else(|| Error::Config("commit without verify".into()))?;
        if sp.batch_row0.is_some() {
            return Err(Error::Config(
                "commit after verify_batch (use commit_batched)".into(),
            ));
        }
        if keep > sp.tokens {
            return Err(Error::Shape(format!(
                "commit {keep} of a {}-token window",
                sp.tokens
            )));
        }
        {
            // The session still holds the state before the window (verify wrote its own to
            // scratch): advance it over the kept prefix from the recorded inputs, every GDN layer
            // in one step per kept length.
            let rows = ws
                .spec_rows
                .as_ref()
                .ok_or_else(|| Error::Config("commit without verify rows".into()))?;
            b.graph(key, &mut || {
                if keep == 0 {
                    return Ok(());
                }
                let gdn_params = self.w.layers.iter().filter_map(|l| match &l.mixer {
                    Mixer::Gdn { a_log, dt_bias, .. } => Some((*a_log, *dt_bias)),
                    _ => None,
                });
                let mut layers: Vec<GdnReplayLayer<'_, B::Buffer>> = conv
                    .iter_mut()
                    .zip(ssm.iter_mut())
                    .zip(gdn_params)
                    .enumerate()
                    .map(|(gi, ((cs, ss), (a_log, dt_bias)))| GdnReplayLayer {
                        qkv: &rows.qkv[gi],
                        conv_out: &rows.conv_out[gi],
                        ab: &rows.ab[gi],
                        a_log: self.w.param(a_log),
                        dt_bias: self.w.param(dt_bias),
                        conv_state: cs,
                        ssm: ss,
                    })
                    .collect();
                b.gdn_replay(
                    &mut layers,
                    ConvShape {
                        tokens: keep,
                        channels: c.gdn_qkv(),
                        width: c.conv_width,
                        row0: 0,
                    },
                    GdnShape {
                        tokens: keep,
                        k_heads: c.gdn_k_heads,
                        v_heads: c.gdn_v_heads,
                        k_dim: c.gdn_k_dim,
                        v_dim: c.gdn_v_dim,
                        row0: 0,
                    },
                )
            })?;
        }
        *pos = sp.pos0 + keep;
        Ok(())
    }

    fn ensure_spec(&self, s: &mut Session<B>) -> Result<()> {
        if s.spec.is_some() {
            return Ok(());
        }
        s.spec = Some(Spec {
            pos0: 0,
            tokens: 0,
            recording: false,
            batch_row0: None,
        });
        Ok(())
    }

    fn ensure_spec_state(&self, b: &B, ws: &mut Workspace<B>) -> Result<()> {
        if ws.spec_state.is_none() {
            let c = &self.cfg;
            ws.spec_state = Some((
                b.alloc((c.conv_width - 1) * c.gdn_qkv())?,
                b.alloc(c.gdn_v_heads * c.gdn_v_dim * c.gdn_k_dim)?,
            ));
        }
        Ok(())
    }

    fn ensure_spec_rows(&self, b: &B, ws: &mut Workspace<B>) -> Result<()> {
        self.ensure_spec_state(b, ws)?;
        if ws.spec_rows.is_some() {
            return Ok(());
        }
        let c = &self.cfg;
        let gdn = c.layers.iter().filter(|l| **l == LayerKind::Gdn).count();
        let per_layer = |w: usize| -> Result<Vec<B::Buffer>> {
            (0..gdn).map(|_| b.alloc(VERIFY_MAX * w)).collect()
        };
        ws.spec_rows = Some(SpecRows {
            qkv: per_layer(c.gdn_qkv())?,
            conv_out: per_layer(c.gdn_qkv())?,
            ab: per_layer(2 * c.gdn_v_heads)?,
        });
        Ok(())
    }

    /// Allocates what speculative verify needs for `s` and `ws` now rather than at the first
    /// verify, so a server's memory is committed at startup.
    pub fn reserve_verify(&self, b: &B, s: &mut Session<B>, ws: &mut Workspace<B>) -> Result<()> {
        self.ensure_spec(s)?;
        self.ensure_spec_rows(b, ws)
    }

    /// Buffers for batches of up to `max_seqs` sequences of up to `window` tokens each (at most
    /// [`VERIFY_MAX`]; see [`Self::verify_batch`]). Every buffer scales with `max_seqs * window`, so
    /// the window should be what the drafter proposes (drafts + 1), not the limit.
    pub fn batch_workspace(
        &self,
        b: &B,
        max_seqs: usize,
        window: usize,
    ) -> Result<BatchWorkspace<B>> {
        let c = &self.cfg;
        let window = window.clamp(1, VERIFY_MAX);
        let rows = max_seqs * window;
        let gdn = c.layers.iter().filter(|l| **l == LayerKind::Gdn).count();
        let per_layer =
            |w: usize| -> Result<Vec<B::Buffer>> { (0..gdn).map(|_| b.alloc(rows * w)).collect() };
        Ok(BatchWorkspace {
            max_seqs,
            window,
            scoring: false,
            qkv: per_layer(c.gdn_qkv())?,
            conv_out: per_layer(c.gdn_qkv())?,
            ab: per_layer(2 * c.gdn_v_heads)?,
            q: b.alloc(VERIFY_MAX * c.q_dim())?,
            k: b.alloc(VERIFY_MAX * c.kv_dim())?,
            v: b.alloc(VERIFY_MAX * c.kv_dim())?,
            attn: b.alloc(VERIFY_MAX * c.q_dim())?,
            hidden: b.alloc(rows * c.hidden)?,
            logits: b.alloc(rows * c.vocab)?,
            o: b.alloc(rows * c.gdn_v())?,
            ride_rows: 0,
            win_positions: None,
            q4_checkpoint: None,
        })
    }

    /// [`Self::verify`] for several sequences at once: `windows[i]` (at most [`VERIFY_MAX`]
    /// tokens) is fed to `sessions[i]`. Every projection runs once over all rows; attention and
    /// the recurrences run per sequence on its own cache and state. Returns, per sequence, the `k`
    /// best candidates after each of its tokens. Each session must then be committed with
    /// [`Self::commit_batched`] before `bw` or `ws` is used again. DFlash features of sequence
    /// `i` are left in `ws` at rows starting at the sum of the earlier windows' lengths.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_batch(
        &self,
        b: &B,
        sessions: &mut [&mut Session<B>],
        ws: &mut Workspace<B>,
        bw: &mut BatchWorkspace<B>,
        windows: &[&[u32]],
        k: usize,
        limit: usize,
    ) -> Result<Vec<Vec<Vec<(u32, f32)>>>> {
        self.expert_tick(b, ws, windows.iter().map(|w| w.len()).sum())?;
        if self.cfg.qwen4.is_some() {
            return self.verify_batch_qwen4(b, sessions, ws, windows, k, limit, 0);
        }
        ws.live.clear();
        let n = windows.len();
        if bw.scoring {
            return Err(Error::Config(
                "verify_batch on branch-scoring buffers".into(),
            ));
        }
        if n != sessions.len() || n == 0 || n > bw.max_seqs {
            return Err(Error::Shape(format!(
                "verify_batch: {n} windows for {} sessions (at most {})",
                sessions.len(),
                bw.max_seqs
            )));
        }
        let mut rows = Vec::with_capacity(n);
        let mut ids = Vec::new();
        for (s, w) in sessions.iter_mut().zip(windows) {
            if w.is_empty() || w.len() > bw.window {
                return Err(Error::Shape(format!(
                    "batched verify takes 1..={} tokens per sequence",
                    bw.window
                )));
            }
            if s.pos + w.len() > s.capacity {
                return Err(Error::Config(
                    "verify window exceeds session capacity".into(),
                ));
            }
            self.ensure_spec(s)?;
            self.ensure_spec_state(b, ws)?;
            s.prepare_kv(b, s.pos, s.pos + w.len())?;
            rows.push((ids.len(), w.len()));
            ids.extend_from_slice(w);
        }
        let t = ids.len();
        if t > ws.max_tokens {
            return Err(Error::Shape("verify batch exceeds the workspace".into()));
        }
        let (c, w) = (&self.cfg, &self.w);
        let run = |sessions: &mut [&mut Session<B>],
                   ws: &mut Workspace<B>,
                   bw: &mut BatchWorkspace<B>|
         -> Result<()> {
            self.chunk_batch(b, None, &[], &[], sessions, ws, bw, &ids, &rows)?;
            b.rms_norm(
                &ws.x,
                w.param(w.final_norm),
                &mut bw.hidden,
                t,
                c.hidden,
                c.eps,
                NormKind::Offset,
            )?;
            b.linear(&bw.hidden, &w.view(&w.head), &mut bw.logits, t)
        };
        // Equal windows: one recorded step per (sequences, window, largest KV bucket). Caches,
        // states and positions are per-call values (see `Backend::graph`), so the recording
        // serves whichever sequences the batch holds.
        let m = windows[0].len();
        if windows.iter().all(|w| w.len() == m) && !sessions.iter().any(|s| s.kv_streamed()) {
            let kv = sessions.iter().map(|s| s.pos + m).max().unwrap_or(0);
            let key = GRAPH_VERIFY_BATCH
                | GRAPH_STATIC
                | n as u64
                | (m as u64) << 4
                | u64::from(!ws.capture.is_empty()) << 9
                | velox_core::graph_kv_index(kv) << 24;
            b.graph(key, &mut || run(sessions, ws, bw))?;
        } else {
            run(sessions, ws, bw)?;
        }
        let mut all = b.top_k(&bw.logits, t, c.vocab, limit.min(c.vocab), k)?;
        let mut out = Vec::with_capacity(n);
        for &(_, m) in rows.iter().rev() {
            out.push(all.split_off(all.len() - m));
        }
        out.reverse();
        for (s, &(r0, m)) in sessions.iter_mut().zip(&rows) {
            let pos = s.pos;
            let sp = s.spec.as_mut().expect("allocated above");
            sp.pos0 = pos;
            sp.tokens = m;
            sp.batch_row0 = Some(r0);
            s.pos += m;
        }
        Ok(out)
    }

    /// [`Self::verify_batch`] of a Qwen4 model, which needs no batch workspace (every session
    /// keeps its own verify record): windows that fit one pass together share it. Each session is
    /// then committed with [`Self::commit`].
    pub fn verify_sessions(
        &self,
        b: &B,
        sessions: &mut [&mut Session<B>],
        ws: &mut Workspace<B>,
        windows: &[&[u32]],
        k: usize,
        limit: usize,
    ) -> Result<Vec<Vec<Vec<(u32, f32)>>>> {
        if self.cfg.qwen4.is_none() || sessions.len() != windows.len() {
            return Err(Error::Unsupported(
                "verify_sessions: Qwen4 models, one window per session".into(),
            ));
        }
        self.expert_tick(b, ws, windows.iter().map(|w| w.len()).sum())?;
        self.verify_batch_qwen4(b, sessions, ws, windows, k, limit, 0)
    }

    /// [`Self::commit`] for a session verified in a batch (replaying from `bw`).
    pub fn commit_batched(
        &self,
        b: &B,
        s: &mut Session<B>,
        bw: &BatchWorkspace<B>,
        keep: usize,
    ) -> Result<()> {
        if self.cfg.qwen4.is_some() {
            return self.commit_qwen4(b, s, keep);
        }
        let c = &self.cfg;
        let Session {
            spec,
            conv,
            ssm,
            pos,
            ..
        } = &mut *s;
        let sp = spec
            .as_mut()
            .ok_or_else(|| Error::Config("commit without verify".into()))?;
        let row0 = sp
            .batch_row0
            .take()
            .ok_or_else(|| Error::Config("commit_batched after a single verify".into()))?;
        if keep > sp.tokens {
            return Err(Error::Shape(format!(
                "commit {keep} of a {}-token window",
                sp.tokens
            )));
        }
        if keep > 0 {
            let gdn_params = self.w.layers.iter().filter_map(|l| match &l.mixer {
                Mixer::Gdn { a_log, dt_bias, .. } => Some((*a_log, *dt_bias)),
                _ => None,
            });
            let mut layers: Vec<GdnReplayLayer<'_, B::Buffer>> = conv
                .iter_mut()
                .zip(ssm.iter_mut())
                .zip(gdn_params)
                .enumerate()
                .map(|(gi, ((cs, ss), (a_log, dt_bias)))| GdnReplayLayer {
                    qkv: &bw.qkv[gi],
                    conv_out: &bw.conv_out[gi],
                    ab: &bw.ab[gi],
                    a_log: self.w.param(a_log),
                    dt_bias: self.w.param(dt_bias),
                    conv_state: cs,
                    ssm: ss,
                })
                .collect();
            b.gdn_replay(
                &mut layers,
                ConvShape {
                    tokens: keep,
                    channels: c.gdn_qkv(),
                    width: c.conv_width,
                    row0,
                },
                GdnShape {
                    tokens: keep,
                    k_heads: c.gdn_k_heads,
                    v_heads: c.gdn_v_heads,
                    k_dim: c.gdn_k_dim,
                    v_dim: c.gdn_v_dim,
                    row0,
                },
            )?;
        }
        *pos = sp.pos0 + keep;
        Ok(())
    }

    /// Buffers for [`Self::score_windows`]: `max_seqs * window` rows per forward pass (`window` at
    /// most [`VERIFY_MAX`]), in windows of any length up to that. Scoring never commits, so one
    /// set of GDN rows serves every layer (ninfer's throwaway ReplaySSM records) and no per-row
    /// logits are kept: about `max_seqs * window * 2 * gdn_qkv` floats.
    pub fn score_workspace(
        &self,
        b: &B,
        max_seqs: usize,
        window: usize,
    ) -> Result<BatchWorkspace<B>> {
        let c = &self.cfg;
        let window = window.clamp(1, VERIFY_MAX);
        let rows = max_seqs.max(1) * window;
        // Windows riding a prompt chunk sit after its rows, so they are staged at row 0 of
        // these for the window kernels (a pass of windows alone attends from the workspace's
        // rows; see `attend_windows`).
        let ride = rows.min(score_ride_rows());
        Ok(BatchWorkspace {
            max_seqs: max_seqs.max(1),
            window,
            scoring: true,
            qkv: vec![b.alloc(rows * c.gdn_qkv())?],
            conv_out: vec![b.alloc(rows * c.gdn_qkv())?],
            ab: vec![b.alloc(rows * 2 * c.gdn_v_heads)?],
            q: b.alloc(ride * c.q_dim())?,
            k: b.alloc(ride * c.kv_dim())?,
            v: b.alloc(ride * c.kv_dim())?,
            attn: b.alloc(ride * c.q_dim())?,
            // Only verify_batch and mixed_step use these.
            hidden: b.alloc(1)?,
            logits: b.alloc(1)?,
            o: b.alloc(ride * c.gdn_v())?,
            ride_rows: ride,
            win_positions: None,
            q4_checkpoint: None,
        })
    }

    /// Scores continuations of `s`'s prompt without changing the session: each of `windows` (at
    /// most `sw`'s rows) is fed from `s.pos` as if it were the only one, and the log-probabilities
    /// (over the first `limit` ids) of `targets` after its last token are returned, window-major.
    /// As many windows as `sw`'s rows hold share a forward pass (longest first, each padded to the
    /// longest of its pass), so every weight is read once per pass rather than once per window,
    /// and each op takes every window of the pass in one call. The GDN layers read the session's
    /// state and write scratch; the `i`th window of a pass `len` wide writes its keys and values
    /// to the cache rows from `s.pos + i * len` (rows past the prompt hold nothing afterwards, as
    /// after a rejected verify). `ws`'s rows are overwritten.
    ///
    /// `media[i]` (empty: none) puts an image into window `i`: its vision embeddings replace the
    /// window's placeholder tokens and the window takes its MRoPE positions, so a question asked
    /// once per image shares everything before the image as the prompt and pays only for the
    /// image and the question's tail per window.
    #[allow(clippy::too_many_arguments)]
    pub fn score_windows(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        sw: &mut BatchWorkspace<B>,
        windows: &[&[u32]],
        media: &[Option<WindowMedia<'_, B::Buffer>>],
        targets: &[u32],
        limit: usize,
    ) -> Result<Vec<f32>> {
        if !media.is_empty() && media.len() != windows.len() {
            return Err(Error::Shape(
                "score_windows takes no media or one entry per window".into(),
            ));
        }
        for (m, win) in media.iter().zip(windows) {
            if let Some(m) = m {
                if m.positions.len() != win.len() || m.start + m.rows > win.len() || m.rows == 0 {
                    return Err(Error::Shape(
                        "a window's image must lie inside it, with one position per token".into(),
                    ));
                }
            }
        }
        if !sw.scoring {
            return Err(Error::Config(
                "score_windows needs score_workspace buffers".into(),
            ));
        }
        // The buffers hold `max_seqs * window` rows, in windows of any length.
        let cap = (sw.max_seqs * sw.window).min(ws.max_tokens);
        let longest = windows.iter().map(|w| w.len()).max().unwrap_or(0);
        if windows.iter().any(|w| w.is_empty()) || longest == 0 || longest > cap {
            return Err(Error::Shape(format!(
                "score_windows takes 1..={cap} tokens per window"
            )));
        }
        if s.pos == 0 {
            return Err(Error::Config("score_windows needs a prompt".into()));
        }
        if s.pos + longest > s.capacity {
            return Err(Error::Config(format!(
                "{} + {longest} tokens exceed session capacity {}",
                s.pos, s.capacity
            )));
        }
        // The batched window pass below is the Qwen3.5 forward (input norms, plain attention,
        // one residual stream); Qwen4 needs its own.
        if self.cfg.qwen4.is_some() {
            return self.score_windows_qwen4(b, s, ws, sw, windows, media, targets, limit);
        }
        // Passes: the windows longest first, each pass padded to its own first (longest) window,
        // so windows of very different lengths (System One questions) do not all pay for the
        // longest one. Window i of a pass of width `len` takes cache rows s.pos + i * len.
        let room = s.capacity - s.pos;
        let mut order: Vec<usize> = (0..windows.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(windows[i].len()));
        let mut passes: Vec<(usize, &[usize])> = Vec::new();
        let mut rest = &order[..];
        while let Some(&head) = rest.first() {
            let len = windows[head].len();
            let n = (cap / len).min(room / len).max(1).min(rest.len());
            passes.push((len, &rest[..n]));
            rest = &rest[n..];
        }
        let rows_max = passes
            .iter()
            .map(|&(len, g)| len * g.len())
            .max()
            .unwrap_or(0);
        s.prepare_kv(b, s.pos, s.pos + rows_max)?;
        let mut out = vec![0f32; windows.len() * targets.len()];
        for (longest, group) in passes {
            // Every window is padded to the pass's longest (repeating its last token), so the
            // windows of a pass are one shape for the batched kernels: tokens after a window's
            // last one do not change that row (attention and the recurrences are causal).
            let n = group.len();
            let mut ids = Vec::with_capacity(n * longest);
            let mut last = Vec::with_capacity(n);
            for &wi in group {
                let win = windows[wi];
                last.push(ids.len() + win.len() - 1);
                ids.extend_from_slice(win);
                ids.resize(ids.len() + longest - win.len(), win[win.len() - 1]);
            }
            let rows: Vec<(usize, usize)> = (0..n).map(|i| (i * longest, longest)).collect();
            // Images: their embeddings go in at their window's rows, and the pass takes explicit
            // positions (a text window of the same pass at the positions after the prompt).
            let base = s.pos as i64 + s.rope_delta;
            let (inserts, positions) = window_layout(windows, media, group, longest, 0, base)?;
            sw.win_positions = positions;
            self.expert_tick(b, ws, ids.len())?;
            // Eager: a pass is a few launches per layer (the windows batched in each op).
            let ran = self.chunk_batch(b, None, &[], &inserts, &mut [&mut *s], ws, sw, &ids, &rows);
            sw.win_positions = None;
            ran?;
            self.window_scores(b, ws, &last, group, targets, limit, &mut out)?;
        }
        Ok(out)
    }

    /// The log-probabilities of `targets` (over the first `limit` ids) after the workspace rows
    /// `last` (each a window's last row of the pass just run), into `out` window-major: row
    /// `last[i]` belongs to window `group[i]`. Each row is final-normed and goes through the
    /// output head, whose rows hold [`VERIFY_MAX`] at a time.
    #[allow(clippy::too_many_arguments)]
    fn window_scores(
        &self,
        b: &B,
        ws: &mut Workspace<B>,
        last: &[usize],
        group: &[usize],
        targets: &[u32],
        limit: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let (c, w) = (&self.cfg, &self.w);
        let head_rows = VERIFY_MAX.min(ws.max_tokens);
        for (k, part) in last.chunks(head_rows).enumerate() {
            for (j, &row) in part.iter().enumerate() {
                b.copy(&ws.x, row * c.hidden, &mut ws.h, j * c.hidden, c.hidden)?;
            }
            let g = part.len();
            b.rms_norm(
                &ws.h,
                w.param(w.final_norm),
                &mut ws.hidden,
                g,
                c.hidden,
                c.eps,
                NormKind::Offset,
            )?;
            b.linear(&ws.hidden, &w.view(&w.head), &mut ws.logits_rows, g)?;
            let scores =
                b.log_softmax_gather(&ws.logits_rows, g, c.vocab, limit.min(c.vocab), targets)?;
            // Back to request order: row j of this part is window group[k * head_rows + j].
            let t = targets.len();
            for (j, row) in scores.chunks(t).enumerate() {
                let wi = group[k * head_rows + j];
                out[wi * t..(wi + 1) * t].copy_from_slice(row);
            }
        }
        Ok(())
    }

    /// Whether [`Self::advance_score`] can carry `windows` behind a prompt chunk of `t` tokens
    /// fed to `s`: every window (padded to the longest) fits one pass with the chunk, in the
    /// workspace's rows, the scoring buffers and the session's cache. When it cannot, the chunk
    /// goes through [`Self::advance_snap`] and the windows through [`Self::score_windows`].
    pub fn rides_score(
        &self,
        b: &B,
        s: &Session<B>,
        ws: &Workspace<B>,
        sw: &BatchWorkspace<B>,
        t: usize,
        windows: &[&[u32]],
    ) -> bool {
        let longest = windows.iter().map(|w| w.len()).max().unwrap_or(0);
        let v = windows.len() * longest;
        // The mixed pass is the Qwen3.5 forward: a Qwen4 chunk would advance the session through
        // the wrong architecture, so Qwen4 scores its windows after the chunk (`score_windows`).
        if self.cfg.qwen4.is_some()
            || !sw.scoring
            || t == 0
            || v == 0
            || windows.iter().any(|w| w.is_empty())
        {
            return false;
        }
        // Backends that feed int8 twins of the normed rows at this width do so only on the
        // plain prefill path (`chunk`); a mixed pass would quantize again in every projection.
        let w = &self.w;
        let twins = w.layers.iter().take(4).any(|l| {
            let mixer = match &l.mixer {
                Mixer::Gdn { qkv, .. } => qkv.0.first(),
                Mixer::Attention { query, .. } => Some(query),
            };
            let ffn = match &l.ffn {
                Ffn::Dense(d) => Some(&ffn_at(d, t + v, self.fuse_rows).gate),
                Ffn::Moe(_) => None,
            };
            mixer
                .into_iter()
                .chain(ffn)
                .any(|d| b.int8_twin_layout(&w.view(d), t + v).is_some())
        });
        !twins
            && v <= sw.ride_rows
            && v <= sw.max_seqs * sw.window
            && t + v <= ws.max_tokens
            && s.pos + t + v <= s.capacity
    }

    /// The last chunk of a scoring prompt and its windows in one forward pass: `ids` (with
    /// `positions`, `inserts` and `snaps` as [`Self::advance_snap`] takes them) advance `s`, and
    /// every window is scored from the state after them, as [`Self::score_windows`] would right
    /// after. Returns what that returns. The windows' rows follow the chunk's through every
    /// projection and MLP, so the weights are read once for both and the windows' rows run at
    /// the prompt's width (a pass of their own re-reads every weight for a few hundred rows:
    /// 41 ms for 50 rank branches after a 1.5K-token prompt on an RTX 5090, against 73 us a
    /// row inside the prompt's pass). Requires [`Self::rides_score`].
    #[allow(clippy::too_many_arguments)]
    pub fn advance_score(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        sw: &mut BatchWorkspace<B>,
        ids: &[u32],
        positions: Option<&[[u32; 3]]>,
        inserts: &[EmbedInsert<'_, B::Buffer>],
        snaps: &mut [Checkpoint<B>],
        windows: &[&[u32]],
        media: &[Option<WindowMedia<'_, B::Buffer>>],
        targets: &[u32],
        limit: usize,
    ) -> Result<Vec<f32>> {
        let tp = ids.len();
        if !media.is_empty() && media.len() != windows.len() {
            return Err(Error::Shape(
                "advance_score takes no media or one entry per window".into(),
            ));
        }
        if positions.is_some_and(|p| p.len() != tp) {
            return Err(Error::Shape(
                "one position triple per token is required".into(),
            ));
        }
        if !self.rides_score(b, s, ws, sw, tp, windows) {
            return Err(Error::Shape(format!(
                "advance_score: {} windows do not fit a pass with {tp} prompt tokens",
                windows.len()
            )));
        }
        let longest = windows.iter().map(|w| w.len()).max().unwrap_or(0);
        let n = windows.len();
        self.expert_tick(b, ws, tp + n * longest)?;
        for cp in snaps.iter_mut().filter(|cp| cp.pos == s.pos) {
            s.snapshot_into(b, cp)?;
        }
        // Window i takes the cache rows from s.pos + tp + i * longest (they hold nothing
        // afterwards, as after `score_windows`).
        s.prepare_kv(b, s.pos, s.pos + tp + n * longest)?;
        // Every window padded to the longest (repeating its last token: later rows do not
        // change a row), back to back after the chunk.
        let mut all = ids.to_vec();
        let mut last = Vec::with_capacity(n);
        for win in windows {
            last.push(all.len() + win.len() - 1);
            all.extend_from_slice(win);
            all.resize(all.len() + longest - win.len(), win[win.len() - 1]);
        }
        let rows: Vec<(usize, usize)> = (0..n).map(|i| (i * longest, longest)).collect();
        // Window images (each_image): inserts at their rows after the chunk's, explicit positions
        // (text windows at the positions after the chunk).
        let group: Vec<usize> = (0..n).collect();
        let base = (s.pos + tp) as i64 + s.rope_delta;
        let (window_inserts, win_positions) = window_layout(windows, media, &group, longest, tp, base)?;
        sw.win_positions = win_positions;
        let axis_positions: Option<Vec<u32>> = positions.map(|p| {
            (0..3)
                .flat_map(|a| p.iter().map(move |tri| tri[a]))
                .collect()
        });
        let rope_pos0 = match axis_positions {
            Some(_) => 0,
            None => usize::try_from(s.pos as i64 + s.rope_delta)
                .map_err(|_| Error::Shape("negative rotary position".into()))?,
        };
        let mut pre = PrefillRows {
            s,
            t: tp,
            axis_positions,
            rope_pos0,
            snaps,
        };
        let ran = self.chunk_batch(b, Some(&mut pre), inserts, &window_inserts, &mut [], ws, sw, &all, &rows);
        sw.win_positions = None;
        ran?;
        pre.s.pos += tp;
        ws.last_row = tp - 1;
        let mut out = vec![0f32; n * targets.len()];
        self.window_scores(b, ws, &last, &group, targets, limit, &mut out)?;
        Ok(out)
    }

    /// One forward pass carrying a prefill chunk of one sequence and speculative verify windows of
    /// others (see [`Self::verify_batch`]): the chunk takes rows `0 .. T` of the workspace and
    /// window `i` the rows after it (plus the earlier windows' lengths). Projections and MLPs run
    /// once over every row, so the windows ride along a compute-bound prefill almost for free.
    /// Returns the candidates after the chunk's last token (when asked) and, per window, after
    /// each of its tokens. The verified sessions are committed with [`Self::commit_batched`];
    /// their DFlash features sit at rows `T + ...` of `ws`, the chunk's at rows `0 .. T`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn mixed_step(
        &self,
        b: &B,
        prefill: PrefillChunk<'_, '_, B>,
        sessions: &mut [&mut Session<B>],
        ws: &mut Workspace<B>,
        bw: &mut BatchWorkspace<B>,
        windows: &[&[u32]],
        k: usize,
        limit: usize,
    ) -> Result<(Option<Vec<(u32, f32)>>, Vec<Vec<Vec<(u32, f32)>>>)> {
        self.expert_tick(
            b,
            ws,
            prefill.ids.len() + windows.iter().map(|w| w.len()).sum::<usize>(),
        )?;
        if self.cfg.qwen4.is_some() {
            return self.mixed_step_qwen4(b, prefill, sessions, ws, windows, k, limit);
        }
        let (c, w) = (&self.cfg, &self.w);
        let n = windows.len();
        let tp = prefill.ids.len();
        if bw.scoring {
            return Err(Error::Config("mixed_step on branch-scoring buffers".into()));
        }
        if n != sessions.len() || n > bw.max_seqs || tp == 0 {
            return Err(Error::Shape(format!(
                "mixed_step: {tp} prefill tokens, {n} windows for {} sessions (at most {})",
                sessions.len(),
                bw.max_seqs
            )));
        }
        let ps = prefill.session;
        if ps.pos + tp > ps.capacity {
            return Err(Error::Config(format!(
                "{} + {tp} tokens exceed session capacity {}",
                ps.pos, ps.capacity
            )));
        }
        ps.prepare_kv(b, ps.pos, ps.pos + tp)?;
        let mut ids = prefill.ids.to_vec();
        let mut rows = Vec::with_capacity(n);
        for (s, win) in sessions.iter_mut().zip(windows) {
            if win.is_empty() || win.len() > bw.window {
                return Err(Error::Shape(format!(
                    "batched verify takes 1..={} tokens per sequence",
                    bw.window
                )));
            }
            if s.pos + win.len() > s.capacity {
                return Err(Error::Config(
                    "verify window exceeds session capacity".into(),
                ));
            }
            self.ensure_spec(s)?;
            self.ensure_spec_state(b, ws)?;
            s.prepare_kv(b, s.pos, s.pos + win.len())?;
            rows.push((ids.len() - tp, win.len()));
            ids.extend_from_slice(win);
        }
        let t = ids.len();
        if t > ws.max_tokens {
            return Err(Error::Shape("mixed step exceeds the workspace".into()));
        }
        let axis_positions: Option<Vec<u32>> = prefill.positions.map(|p| {
            (0..3)
                .flat_map(|a| p.iter().map(move |tri| tri[a]))
                .collect()
        });
        let rope_pos0 = match axis_positions {
            Some(_) => 0,
            None => usize::try_from(ps.pos as i64 + ps.rope_delta)
                .map_err(|_| Error::Shape("negative rotary position".into()))?,
        };
        let mut pre = PrefillRows {
            s: ps,
            t: tp,
            axis_positions,
            rope_pos0,
            snaps: prefill.snaps,
        };
        self.chunk_batch(
            b,
            Some(&mut pre),
            prefill.inserts,
            &[],
            sessions,
            ws,
            bw,
            &ids,
            &rows,
        )?;
        pre.s.pos += tp;
        let cands = if prefill.candidates {
            ws.last_row = tp - 1;
            Some(self.candidates(b, ws, k, limit)?)
        } else {
            None
        };
        let mut out = Vec::with_capacity(n);
        let v = t - tp;
        if v > 0 {
            // The windows' rows, final-normed from row 0 of a scratch copy.
            b.copy(&ws.x, tp * c.hidden, &mut ws.h, 0, v * c.hidden)?;
            b.rms_norm(
                &ws.h,
                w.param(w.final_norm),
                &mut bw.hidden,
                v,
                c.hidden,
                c.eps,
                NormKind::Offset,
            )?;
            b.linear(&bw.hidden, &w.view(&w.head), &mut bw.logits, v)?;
            let mut all = b.top_k(&bw.logits, v, c.vocab, limit.min(c.vocab), k)?;
            for &(_, m) in rows.iter().rev() {
                out.push(all.split_off(all.len() - m));
            }
            out.reverse();
        }
        for (s, &(r0, m)) in sessions.iter_mut().zip(&rows) {
            let pos = s.pos;
            let sp = s.spec.as_mut().expect("allocated above");
            sp.pos0 = pos;
            sp.tokens = m;
            sp.batch_row0 = Some(r0);
            s.pos += m;
        }
        Ok((cands, out))
    }

    /// The forward pass of [`Self::verify_batch`] and [`Self::mixed_step`]: `ids` holds an
    /// optional prefill chunk (rows `0 .. T`, `inserts` relative to it) then every window, window
    /// `i` at verify rows `rows[i]` (start, length) after `T`. A prefill advances its session's
    /// state in place (snapshotting on the way); windows advance into each session's spec buffers
    /// (the state to roll back to stays in place) and keep their replay inputs in `bw` at their
    /// verify rows; attention appends to each session's cache. With scoring buffers
    /// ([`BatchWorkspace::scoring`]) every window continues `sessions[0]`.
    #[allow(clippy::too_many_arguments)]
    fn chunk_batch(
        &self,
        b: &B,
        mut pre: Option<&mut PrefillRows<'_, B>>,
        inserts: &[EmbedInsert<'_, B::Buffer>],
        window_inserts: &[EmbedInsert<'_, B::Buffer>],
        sessions: &mut [&mut Session<B>],
        ws: &mut Workspace<B>,
        bw: &mut BatchWorkspace<B>,
        ids: &[u32],
        rows: &[(usize, usize)],
    ) -> Result<()> {
        let (c, w) = (&self.cfg, &self.w);
        let t = ids.len();
        let tp = pre.as_ref().map_or(0, |p| p.t);
        let v = t - tp;
        // Every session of one pass runs the same layers (System One early exit is scheduled alone).
        let mut depths = pre
            .as_ref()
            .map(|p| p.s.layers)
            .into_iter()
            .chain(sessions.iter().map(|s| s.layers));
        let first = depths.next().flatten();
        if depths.any(|d| d != first) {
            return Err(Error::Shape(
                "sessions of one forward pass run different layer counts".into(),
            ));
        }
        let depth = first.unwrap_or(usize::MAX);
        let hd = c.hidden;
        b.embed(ids, &w.view(&w.embed), &mut ws.x)?;
        // Window inserts (images in scoring windows, see `window_layout`) address rows of the
        // whole pass, after the chunk's.
        for ins in window_inserts {
            let (lo, hi) = (ins.token, (ins.token + ins.rows).min(t));
            if lo < hi {
                b.copy(ins.buf, ins.row_offset * hd, &mut ws.x, lo * hd, (hi - lo) * hd)?;
            }
        }
        for ins in inserts {
            let (lo, hi) = (ins.token, (ins.token + ins.rows).min(tp));
            if lo < hi {
                b.copy(
                    ins.buf,
                    ins.row_offset * hd,
                    &mut ws.x,
                    lo * hd,
                    (hi - lo) * hd,
                )?;
            }
        }
        // GDN segments of the prefill end at each snapshot inside the chunk, then at its end.
        let cuts: Vec<usize> = match pre.as_ref() {
            Some(p) => {
                let pos0 = p.s.pos;
                let mut v: Vec<usize> = p
                    .snaps
                    .iter()
                    .map(|cp| cp.pos)
                    .chain(p.s.cuts.iter().copied())
                    .filter(|&c| c > pos0 && c <= pos0 + p.t)
                    .map(|c| c - pos0)
                    .chain(std::iter::once(p.t))
                    .collect();
                v.sort_unstable();
                v.dedup();
                v
            }
            None => Vec::new(),
        };
        let (mut ai, mut gi) = (0, 0);
        for (li, l) in w.layers.iter().enumerate() {
            if li >= depth {
                break;
            }
            if GRAPH_SEGMENT_STARTS.contains(&li) {
                b.graph_break()?;
            }
            if li == 0 {
                b.rms_norm(
                    &ws.x,
                    w.param(l.input_norm),
                    &mut ws.h,
                    t,
                    hd,
                    c.eps,
                    NormKind::Offset,
                )?;
            } else {
                b.add_rms_norm(
                    &mut ws.x,
                    &ws.y,
                    w.param(l.input_norm),
                    &mut ws.h,
                    t,
                    hd,
                    c.eps,
                    NormKind::Offset,
                )?;
                self.capture_features(b, ws, li - 1, t)?;
            }
            match &l.mixer {
                Mixer::Gdn {
                    qkv,
                    z,
                    qkvz,
                    ab,
                    out,
                    conv,
                    a_log,
                    dt_bias,
                    norm,
                } => {
                    let (cw, al, dt) = (w.param(*conv), w.param(*a_log), w.param(*dt_bias));
                    // The window rows' set in `bw` (scoring buffers hold one for every layer).
                    let rg = if bw.scoring { 0 } else { gi };
                    {
                        // Without a prefill the projections land in the replay buffers directly.
                        let (qkv_buf, ab_buf) = if tp > 0 {
                            (&mut ws.qkv, &mut ws.ab)
                        } else {
                            (&mut bw.qkv[rg], &mut bw.ab[rg])
                        };
                        match qkvz.as_ref().filter(|_| t <= self.fuse_rows) {
                            Some(f) => {
                                b.linear(&ws.h, &w.view(f), &mut ws.fused, t)?;
                                b.split_cols(
                                    &ws.fused,
                                    t,
                                    f.rows,
                                    &mut [
                                        (
                                            &mut *qkv_buf,
                                            qkv.0[0].row_begin - f.row_begin,
                                            qkv.rows(),
                                        ),
                                        (&mut ws.z, z.row_begin - f.row_begin, z.rows),
                                    ],
                                )?;
                                linear_runs(
                                    b,
                                    |d| w.view(d),
                                    &ws.h,
                                    ab,
                                    ab_buf,
                                    &mut ws.conv_out,
                                    t,
                                )?;
                            }
                            None => {
                                // conv_out ([t, gdn_qkv]) is only written after the projections.
                                gdn_projections(
                                    b,
                                    |d| w.view(d),
                                    &ws.h,
                                    None,
                                    None,
                                    (qkv, &mut *qkv_buf),
                                    (z, &mut ws.z),
                                    (ab, &mut *ab_buf),
                                    &mut ws.conv_out,
                                    t,
                                    false,
                                )?;
                            }
                        }
                    }
                    if let Some(p) = pre.as_deref_mut() {
                        if v > 0 {
                            let (qw, abw) = (c.gdn_qkv(), 2 * c.gdn_v_heads);
                            b.copy(&ws.qkv, tp * qw, &mut bw.qkv[rg], 0, v * qw)?;
                            b.copy(&ws.ab, tp * abw, &mut bw.ab[rg], 0, v * abw)?;
                        }
                        let pos0 = p.s.pos;
                        let Session {
                            conv: s_conv,
                            ssm: s_ssm,
                            ..
                        } = &mut *p.s;
                        let mut row0 = 0;
                        for &end in &cuts {
                            let cs = ConvShape {
                                tokens: end - row0,
                                channels: c.gdn_qkv(),
                                width: c.conv_width,
                                row0,
                            };
                            let gs = GdnShape {
                                tokens: end - row0,
                                k_heads: c.gdn_k_heads,
                                v_heads: c.gdn_v_heads,
                                k_dim: c.gdn_k_dim,
                                v_dim: c.gdn_v_dim,
                                row0,
                            };
                            b.conv1d_silu(&ws.qkv, cw, &mut s_conv[gi], &mut ws.conv_out, cs)?;
                            b.gated_delta_net(
                                &ws.conv_out,
                                &ws.ab,
                                al,
                                dt,
                                &mut s_ssm[gi],
                                &mut ws.o,
                                gs,
                            )?;
                            for cp in p.snaps.iter_mut().filter(|cp| cp.pos == pos0 + end) {
                                cp.put_layer(b, gi, &s_conv[gi], &s_ssm[gi])?;
                            }
                            row0 = end;
                        }
                    }
                    if bw.scoring {
                        // Scoring windows (equal lengths, back to back from row 0; see
                        // `score_windows`) all start from the session's state, which they only
                        // read: one call each for every window. Riding a prefill chunk
                        // (`advance_score`) they continue its session, whose state the segments
                        // above just advanced to the chunk's end.
                        let Session {
                            conv: s_conv,
                            ssm: s_ssm,
                            ..
                        } = match pre.as_deref() {
                            Some(p) => &*p.s,
                            None => &*sessions[0],
                        };
                        let (r0, m) = rows[0];
                        let cs = ConvShape {
                            tokens: m,
                            channels: c.gdn_qkv(),
                            width: c.conv_width,
                            row0: r0,
                        };
                        let gs = GdnShape {
                            tokens: m,
                            k_heads: c.gdn_k_heads,
                            v_heads: c.gdn_v_heads,
                            k_dim: c.gdn_k_dim,
                            v_dim: c.gdn_v_dim,
                            row0: r0,
                        };
                        b.conv1d_silu_windows(
                            &bw.qkv[0],
                            cw,
                            &s_conv[gi],
                            &mut bw.conv_out[0],
                            cs,
                            rows.len(),
                        )?;
                        // After a prefill chunk the outputs are staged (copied behind its rows
                        // below), as the verify windows' are.
                        let BatchWorkspace {
                            conv_out: w_conv,
                            ab: w_ab,
                            o: w_o,
                            ..
                        } = &mut *bw;
                        let o = if tp > 0 { w_o } else { &mut ws.o };
                        b.gated_delta_net_windows(
                            &w_conv[0],
                            &w_ab[0],
                            al,
                            dt,
                            &s_ssm[gi],
                            o,
                            gs,
                            rows.len(),
                        )?;
                    }
                    for (i, &(r0, m)) in rows.iter().enumerate().filter(|_| !bw.scoring) {
                        // Windows read the session's state and write scratch.
                        let Session {
                            conv: s_conv,
                            ssm: s_ssm,
                            ..
                        } = &*sessions[i];
                        let (sc, ss) = ws.spec_state.as_mut().expect("ensure_spec_state ran");
                        let cs = ConvShape {
                            tokens: m,
                            channels: c.gdn_qkv(),
                            width: c.conv_width,
                            row0: r0,
                        };
                        let gs = GdnShape {
                            tokens: m,
                            k_heads: c.gdn_k_heads,
                            v_heads: c.gdn_v_heads,
                            k_dim: c.gdn_k_dim,
                            v_dim: c.gdn_v_dim,
                            row0: r0,
                        };
                        b.conv1d_silu_from(
                            &bw.qkv[rg],
                            cw,
                            &s_conv[gi],
                            sc,
                            &mut bw.conv_out[rg],
                            cs,
                        )?;
                        // Window outputs go to the workspace's rows after the prefill.
                        let o = if tp > 0 { &mut bw.o } else { &mut ws.o };
                        b.gated_delta_net_out(
                            &bw.conv_out[rg],
                            &bw.ab[rg],
                            al,
                            dt,
                            &s_ssm[gi],
                            ss,
                            o,
                            gs,
                        )?;
                    }
                    if tp > 0 && v > 0 {
                        let ow = c.gdn_v();
                        b.copy(&bw.o, 0, &mut ws.o, tp * ow, v * ow)?;
                    }
                    let tiled = tile_v_heads(b, c, ws, t)?;
                    let o = if tiled { &ws.conv_out } else { &ws.o };
                    b.rms_norm_gated(
                        o,
                        w.param(*norm),
                        &mut ws.z,
                        t * c.gdn_v_heads,
                        c.gdn_v_dim,
                        c.eps,
                        NormKind::Plain,
                    )?;
                    b.linear(&ws.z, &w.view(out), &mut ws.y, t)?;
                    gi += 1;
                }
                Mixer::Attention { .. } => {
                    self.attention_batch(
                        b,
                        pre.as_deref_mut(),
                        sessions,
                        ws,
                        bw,
                        &l.mixer,
                        ai,
                        rows,
                    )?;
                    ai += 1;
                }
            }
            b.add_rms_norm(
                &mut ws.x,
                &ws.y,
                w.param(l.post_norm),
                &mut ws.h,
                t,
                hd,
                c.eps,
                NormKind::Offset,
            )?;
            self.mlp(b, ws, l, t, HTwin::NONE)?;
        }
        b.add(&mut ws.x, &ws.y, t * hd)?;
        self.capture_features(b, ws, w.layers.len() - 1, t)?;
        Ok(())
    }

    /// The attention mixer of layer `ai` (attention-layer index) for a batch: projections and
    /// norms over all rows; the prefill rows (first) rotate, append and attend in place; then per
    /// window its rows are staged, rotated at its positions, appended to its cache and attended,
    /// and the outputs gathered back.
    #[allow(clippy::too_many_arguments)]
    fn attention_batch(
        &self,
        b: &B,
        pre: Option<&mut PrefillRows<'_, B>>,
        sessions: &mut [&mut Session<B>],
        ws: &mut Workspace<B>,
        bw: &mut BatchWorkspace<B>,
        mixer: &Mixer,
        ai: usize,
        rows: &[(usize, usize)],
    ) -> Result<()> {
        let (c, w) = (&self.cfg, &self.w);
        let tp = pre.as_ref().map_or(0, |p| p.t);
        let t: usize = tp + rows.iter().map(|r| r.1).sum::<usize>();
        let Mixer::Attention {
            query,
            gate,
            key,
            value,
            fused,
            output,
            q_norm,
            k_norm,
            qsa: _,
        } = mixer
        else {
            return Err(Error::Config("attention_batch on a GDN layer".into()));
        };
        match fused.as_ref().filter(|_| t <= self.fuse_rows) {
            Some(f) => {
                b.linear(&ws.h, &w.view(f), &mut ws.fused, t)?;
                let col = |d: &WDesc| d.row_begin - f.row_begin;
                b.split_cols(
                    &ws.fused,
                    t,
                    f.rows,
                    &mut [
                        (&mut ws.q, col(query), query.rows),
                        (&mut ws.g, col(gate), gate.rows),
                        (&mut ws.k, col(key), key.rows),
                        (&mut ws.v, col(value), value.rows),
                    ],
                )?;
            }
            None => {
                // One linears call: backends quantize ws.h once for the four projections.
                let part = |d: &WDesc| {
                    [LinearPart {
                        w: w.view(d),
                        col: 0,
                    }]
                };
                let (pq, pg, pk, pv) = (part(query), part(gate), part(key), part(value));
                b.linears(
                    &ws.h,
                    None,
                    None,
                    &mut [
                        LinearDst {
                            y: &mut ws.q,
                            ld: query.rows,
                            parts: &pq,
                        },
                        LinearDst {
                            y: &mut ws.g,
                            ld: gate.rows,
                            parts: &pg,
                        },
                        LinearDst {
                            y: &mut ws.k,
                            ld: key.rows,
                            parts: &pk,
                        },
                        LinearDst {
                            y: &mut ws.v,
                            ld: value.rows,
                            parts: &pv,
                        },
                    ],
                    &mut ws.fused,
                    t,
                )?;
            }
        }
        b.rms_norm(
            &ws.q,
            w.param(*q_norm),
            &mut ws.qn,
            t * c.heads,
            c.head_dim,
            c.eps,
            NormKind::Offset,
        )?;
        b.rms_norm(
            &ws.k,
            w.param(*k_norm),
            &mut ws.kn,
            t * c.kv_heads,
            c.head_dim,
            c.eps,
            NormKind::Offset,
        )?;
        let (qd, kd) = (c.q_dim(), c.kv_dim());
        let mut pre = pre;
        if let Some(p) = pre.as_deref_mut() {
            // The prefill rows rotate and attend in place; attend_rows touches only rows 0 .. tp,
            // so the windows' rows after them stay as they are.
            let rope = match &p.axis_positions {
                Some(a) => Rope::Axes(a),
                None => Rope::At(p.rope_pos0),
            };
            let kv_format = p.s.kv_format;
            let pos0 = p.s.pos;
            p.s.stream_upload(b, ai)?;
            self.attend_rows(b, ws, &mut p.s.kv[ai], kv_format, tp, pos0, rope)?;
        }
        if bw.scoring {
            // Riding a prefill chunk, the windows continue its session after the chunk's rows
            // (appended to the cache just above).
            match pre {
                Some(p) => self.attend_windows(b, ws, bw, &mut *p.s, ai, rows, tp)?,
                None => {
                    sessions[0].stream_upload(b, ai)?;
                    self.attend_windows(b, ws, bw, &mut *sessions[0], ai, rows, 0)?
                }
            }
        }
        for (i, &(r0, m)) in rows.iter().enumerate().filter(|_| !bw.scoring) {
            let s = &mut *sessions[i];
            s.stream_upload(b, ai)?;
            let r = tp + r0;
            b.copy(&ws.qn, r * qd, &mut bw.q, 0, m * qd)?;
            b.copy(&ws.kn, r * kd, &mut bw.k, 0, m * kd)?;
            b.copy(&ws.v, r * kd, &mut bw.v, 0, m * kd)?;
            let pos0 = s.pos;
            let rope_pos0 = usize::try_from(pos0 as i64 + s.rope_delta)
                .map_err(|_| Error::Shape("negative rotary position".into()))?;
            let rope = |heads| RopeShape {
                tokens: m,
                heads,
                head_dim: c.head_dim,
                rotary_dim: c.rotary_dim,
                pos0: rope_pos0,
                theta: c.rope_theta,
            };
            b.rope(&mut bw.q, rope(c.heads))?;
            b.rope(&mut bw.k, rope(c.kv_heads))?;
            let kv_format = s.kv_format;
            let (kc, vc) = &mut s.kv[ai];
            let store = KvStoreShape {
                tokens: m,
                kv_heads: c.kv_heads,
                head_dim: c.head_dim,
                pos0,
                format: kv_format,
            };
            b.kv_store(&bw.k, &bw.v, kc, vc, store)?;
            let shape = AttnShape {
                tokens: m,
                heads: c.heads,
                kv_heads: c.kv_heads,
                head_dim: c.head_dim,
                pos0,
                kv: kv_format,
            };
            b.attention(&bw.q, kc, vc, &mut bw.attn, shape)?;
            b.copy(&bw.attn, 0, &mut ws.attn, r * qd, m * qd)?;
        }
        b.sigmoid_mul(&mut ws.attn, &ws.g, t * qd)?;
        b.linear(&ws.attn, &w.view(output), &mut ws.y, t)?;
        Ok(())
    }

    /// Attention of layer `ai` for scoring windows (equal lengths, back to back from row 0 of
    /// `ws`; see `score_windows`) over the session's prompt: every window is rotated at the
    /// positions after the prompt and stored at its own cache rows after it (window `i` from
    /// `s.pos + i * len`), then all attend in one call, each to the prompt and its own rows.
    ///
    /// `tp > 0`: the windows ride a prefill chunk of `tp` tokens that this layer just appended at
    /// `s.pos` ([`Self::advance_score`]), so the prompt ends at `s.pos + tp` and the windows'
    /// rows sit after the chunk's in `ws`: they are staged at row 0 of `bw` for the window
    /// kernels and the outputs copied back behind the chunk's.
    #[allow(clippy::too_many_arguments)]
    fn attend_windows(
        &self,
        b: &B,
        ws: &mut Workspace<B>,
        bw: &mut BatchWorkspace<B>,
        s: &mut Session<B>,
        ai: usize,
        rows: &[(usize, usize)],
        tp: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        let (len, t) = (rows[0].1, rows.len() * rows[0].1);
        let (qd, kd) = (c.q_dim(), c.kv_dim());
        if tp > 0 {
            b.copy(&ws.qn, tp * qd, &mut bw.q, 0, t * qd)?;
            b.copy(&ws.kn, tp * kd, &mut bw.k, 0, t * kd)?;
            b.copy(&ws.v, tp * kd, &mut bw.v, 0, t * kd)?;
        }
        let pos0 = s.pos + tp;
        let positions = match bw.win_positions.as_ref() {
            // Windows with images: the positions `score_windows` worked out for this pass.
            Some(p) if p.len() == 3 * t => p.clone(),
            Some(_) => {
                return Err(Error::Shape(
                    "window positions do not cover the pass's rows".into(),
                ))
            }
            None => {
                let rope_pos0 = u32::try_from(pos0 as i64 + s.rope_delta)
                    .map_err(|_| Error::Shape("rotary position out of range".into()))?;
                // Row j of every window sits at position pos0 + j: the same on every axis (text).
                let row_pos: Vec<u32> = (0..t).map(|r| rope_pos0 + (r % len) as u32).collect();
                row_pos.repeat(3)
            }
        };
        let rope = |heads| RopePosShape {
            tokens: t,
            heads,
            head_dim: c.head_dim,
            rotary_dim: c.rotary_dim,
            theta: c.rope_theta,
            axes: 3,
            layout: RopeLayout::Interleaved,
        };
        let riding = tp > 0;
        let Workspace {
            qn,
            kn,
            v,
            attn,
            kv_f32,
            ..
        } = ws;
        let BatchWorkspace {
            q: sq,
            k: sk,
            v: sv,
            attn: sattn,
            ..
        } = bw;
        let (q, k, v): (&mut B::Buffer, &mut B::Buffer, &B::Buffer) = if riding {
            (sq, sk, &*sv)
        } else {
            (qn, kn, &*v)
        };
        b.rope_positions(q, &positions, rope(c.heads))?;
        b.rope_positions(k, &positions, rope(c.kv_heads))?;
        let kv_format = s.kv_format;
        let (kc, vc) = &mut s.kv[ai];
        let store = KvStoreShape {
            tokens: t,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            pos0,
            format: kv_format,
        };
        b.kv_store(k, v, kc, vc, store)?;
        let shape = AttnShape {
            tokens: t,
            heads: c.heads,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            pos0,
            kv: KvFormat::F32,
        };
        let out: &mut B::Buffer = if riding { &mut *sattn } else { &mut *attn };
        if kv_format == KvFormat::F32 {
            b.attention_windows(q, kc, vc, out, shape, len)?;
        } else {
            // The rows the cache represents (the windows' too, as they were stored), in f32.
            let need = (pos0 + t) * kd;
            if kv_f32.as_ref().is_none_or(|(k, _)| b.len(k) < need) {
                let cap = need.next_power_of_two();
                *kv_f32 = Some((b.alloc(cap)?, b.alloc(cap)?));
            }
            let (kf, vf) = kv_f32.as_mut().expect("allocated above");
            let all = KvStoreShape {
                tokens: pos0 + t,
                pos0: 0,
                ..store
            };
            b.kv_load(kc, vc, kf, vf, all)?;
            b.attention_windows(q, kf, vf, out, shape, len)?;
        }
        if riding {
            b.copy(sattn, 0, attn, tp * qd, t * qd)?;
        }
        Ok(())
    }

    /// Final norm and output head for the last advanced row, into `ws.logits`.
    fn head(&self, b: &B, ws: &mut Workspace<B>) -> Result<()> {
        let (c, w) = (&self.cfg, &self.w);
        let row = ws.last_row;
        if c.qwen4.is_some() {
            // The final hyper-connection mixer is the final norm.
            self.q4_final_row(b, ws, row)?;
            return b.linear(&ws.last_n, &w.view(&w.head), &mut ws.logits, 1);
        }
        b.copy(&ws.x, row * c.hidden, &mut ws.last, 0, c.hidden)?;
        b.rms_norm(
            &ws.last,
            w.param(w.final_norm),
            &mut ws.last_n,
            1,
            c.hidden,
            c.eps,
            NormKind::Offset,
        )?;
        b.linear(&ws.last_n, &w.view(&w.head), &mut ws.logits, 1)
    }

    /// Whether prompts split into equal prefill chunks ([`prefill_chunk_len`]): Qwen4 only. The 27B
    /// measured slower with them (+4.6% at 4K, +2.7% at 16K) and its outputs moved; Qwen4 gains ~10 ms
    /// at 4K.
    pub fn balanced_chunks(&self) -> bool {
        self.cfg.qwen4.is_some()
    }

    /// The next prompt chunk (`seq`: its two tokens of n-gram context, then its ids): with a
    /// paged n-gram table its pages are read in the background once the current chunk's are
    /// resident. Nothing otherwise.
    pub fn ple_hint(&self, seq: &[u32]) {
        if let Some(tier) = self.w.ple_table.as_ref().and_then(|tb| tb.tier.as_ref()) {
            tier.hint(seq);
        }
    }

    /// The next prompt chunk's ids, once the current chunk is queued: their embedding rows are read
    /// from host memory while it runs (see [`Backend::embed_ahead`]).
    pub fn embed_hint(&self, b: &B, ids: &[u32]) -> Result<()> {
        b.embed_ahead(ids, &self.w.view(&self.w.embed))
    }

    /// A prompt about to be fed (`seq`: its two tokens of n-gram context, then the ids past the
    /// restored state): with a paged n-gram table its pages start loading in the background now.
    /// Nothing otherwise.
    pub fn ple_prefetch(&self, seq: &[u32]) {
        if let Some(tier) = self.w.ple_table.as_ref().and_then(|tb| tb.tier.as_ref()) {
            tier.prefetch(seq);
        }
    }
}

/// Tokens of the next prefill chunk when `remaining` are left and a chunk holds at most `max`. With
/// `balanced` the rest is split into equal chunks (rounded up to 512 rows: few distinct chunk
/// shapes), so a prompt just over a multiple of `max` does not end on a tiny chunk (which takes the
/// small-batch kernels and still reads every expert's weights); otherwise whole chunks are filled.
/// `VELOX_BALANCED_CHUNKS=0` turns balancing off.
pub fn prefill_chunk_len(remaining: usize, max: usize, balanced: bool) -> usize {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = balanced
        && *ON.get_or_init(|| std::env::var("VELOX_BALANCED_CHUNKS").map_or(true, |v| v != "0"));
    if !on || remaining <= max || max == 0 {
        return remaining.min(max);
    }
    let chunks = remaining.div_ceil(max);
    remaining.div_ceil(chunks).next_multiple_of(512).min(max)
}

/// `(offset, len)` of each prefill chunk of `n` tokens ([`prefill_chunk_len`]).
fn prefill_chunks(n: usize, max: usize, balanced: bool) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < n {
        let len = prefill_chunk_len(n - at, max, balanced);
        out.push((at, len));
        at += len;
    }
    out
}

/// Index of the largest logit among the first `limit` (the tokenizer's id range).
pub fn argmax(logits: &[f32], limit: usize) -> u32 {
    let mut best = 0;
    for (i, &v) in logits[..limit.min(logits.len())].iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// Inserts and rotary positions of a scoring pass whose windows (`group`, each padded to
/// `longest`, back to back from row `row0` of the pass) may carry images: each image's embeddings
/// go in at its window's placeholder rows, and the pass takes explicit axis-major `[3, rows]`
/// positions, a text window's at the positions after the prompt (from `base`). `(no inserts,
/// None)` when no window of the group carries one: the attention then takes the usual positions.
#[allow(clippy::type_complexity)]
fn window_layout<'a, Buf>(
    windows: &[&[u32]],
    media: &[Option<WindowMedia<'a, Buf>>],
    group: &[usize],
    longest: usize,
    row0: usize,
    base: i64,
) -> Result<(Vec<EmbedInsert<'a, Buf>>, Option<Vec<u32>>)> {
    if !group.iter().any(|&wi| media.get(wi).is_some_and(Option::is_some)) {
        return Ok((Vec::new(), None));
    }
    let base = u32::try_from(base).map_err(|_| Error::Shape("rotary position out of range".into()))?;
    let mut inserts = Vec::new();
    let mut tri: Vec<[u32; 3]> = Vec::with_capacity(group.len() * longest);
    for (i, &wi) in group.iter().enumerate() {
        let win = windows[wi];
        match media.get(wi).and_then(Option::as_ref) {
            Some(m) => {
                inserts.push(EmbedInsert {
                    token: row0 + i * longest + m.start,
                    rows: m.rows,
                    buf: m.embeds,
                    row_offset: m.row_offset,
                });
                tri.extend_from_slice(m.positions);
            }
            None => tri.extend((0..win.len() as u32).map(|j| [base + j; 3])),
        }
        // Padding rows only follow the window (they change none of its rows).
        let end = *tri.last().expect("windows are not empty");
        tri.extend((1..=(longest - win.len()) as u32).map(|k| end.map(|p| p + k)));
    }
    Ok((inserts, Some((0..3).flat_map(|a| tri.iter().map(move |p| p[a])).collect())))
}

/// Rotary positions of an attention call: consecutive from a start, or explicit per-axis
/// (`[3, t]`, MRoPE) positions.
#[derive(Clone, Copy)]
enum Rope<'a> {
    At(usize),
    Axes(&'a [u32]),
}

/// `inserts` relative to a sub-call starting at token `base` of the original call (rows before
/// `base` are dropped; the chunk loop clips the rest).
pub fn shift_inserts<'a, Buf>(
    inserts: &[EmbedInsert<'a, Buf>],
    base: usize,
) -> Vec<EmbedInsert<'a, Buf>> {
    inserts
        .iter()
        .filter(|ins| ins.token + ins.rows > base)
        .map(|ins| {
            let skip = base.saturating_sub(ins.token);
            EmbedInsert {
                token: ins.token + skip - base,
                rows: ins.rows - skip,
                buf: ins.buf,
                row_offset: ins.row_offset + skip,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use velox_core::backend::ActPolicy;
    use velox_core::format::WeightFormat;
    use velox_cpu::CpuBackend;

    #[test]
    fn expert_updates_back_off_while_decode_hits_and_return_on_misses() {
        // Everything on the device: 8, 16, ... up to 32 intervals.
        let mut w = 8;
        for _ in 0..10 {
            w = next_wait(w, 8, 1000, 1);
        }
        assert_eq!(w, 8 * MAX_WAIT);
        assert_eq!(next_wait(w, 8, 1000, 3), 8);
        // Nothing counted (a step that selected no expert) backs off too.
        assert_eq!(next_wait(8, 8, 0, 0), 16);
    }

    #[test]
    fn split_projection_matches_its_runs() -> Result<()> {
        // Rows 1..5 of parent 0 ([6, k]) then rows 2..5 of parent 1 ([5, k]), as the IQ3_XXS
        // artifact stores GDN q|k and v in two parents.
        let (b, k, t) = (CpuBackend, 8, 3);
        let p0: Vec<f32> = (0..6 * k).map(|i| (i as f32 * 0.37).sin()).collect();
        let p1: Vec<f32> = (0..5 * k).map(|i| (i as f32 * 0.11).cos()).collect();
        let x: Vec<f32> = (0..t * k).map(|i| i as f32 * 0.05 - 0.4).collect();
        let parents = [b.upload(&p0)?, b.upload(&p1)?];
        let h = b.upload(&x)?;
        let d = |parent: usize, n, row_begin, rows| WDesc {
            parent,
            format: WeightFormat::F32,
            n,
            k,
            row_begin,
            rows,
            act: ActPolicy::A16Only,
        };
        let runs = Runs(vec![d(0, 6, 1, 4), d(1, 5, 2, 3)]);
        let view = |d: &WDesc| WeightView {
            buf: &parents[d.parent],
            format: d.format,
            parent_rows: d.n,
            k: d.k,
            row_begin: d.row_begin,
            rows: d.rows,
            act: d.act,
        };
        let (mut y, mut scratch) = (b.alloc(t * 7)?, b.alloc(t * 4)?);
        linear_runs(&b, view, &h, &runs, &mut y, &mut scratch, t)?;
        let mut got = vec![0.0; t * 7];
        b.download(&y, &mut got)?;
        let rows: Vec<&[f32]> = (1..5)
            .map(|r| &p0[r * k..(r + 1) * k])
            .chain((2..5).map(|r| &p1[r * k..(r + 1) * k]))
            .collect();
        for i in 0..t {
            for (j, w) in rows.iter().enumerate() {
                let want: f32 = (0..k).map(|c| x[i * k + c] * w[c]).sum();
                assert!((got[i * 7 + j] - want).abs() < 1e-5, "[{i},{j}]");
            }
        }
        Ok(())
    }
}
