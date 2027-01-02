//! DFlash2 block drafter (`DFlash2DraftModel`): proposes several tokens with one masked-block
//! forward conditioned on the target's residual features (ninfer `docs/maintainer/dflash.md`).
//!
//! ```text
//! context  c_t = plain_rmsnorm(W_feature concat(r_t^l for l in target_layers), context_norm)
//!          per layer: K_ctx(t) = rope(plain_head_rmsnorm(W_k c_t, key_norm), t), V_ctx(t) = W_v c_t
//! block    ids [anchor, MASK x K] at cache positions F .. F + K, each layer:
//!            n = plain_rmsnorm(x, input_norm); (prep, d) = conv.prepare(n)
//!            q, k, v = W_qkv prep; q, k = rope(plain_head_rmsnorm(.), positions)
//!            a = attention over the context window and the whole block (non-causal)
//!            x += conv.finish(W_o a, d); and the same around the MLP
//! proposal per mask column: unary top-16 of the proposal head, then a left-to-right walk over
//!          E_i[p, c] = u_i[c] + sum_r pred[p_tok, r] g_i[r] succ[c_tok, r], g_i = W_hidden h_i
//! ```
//!
//! Context K/V live in per-layer rings of `window` rows (position `p` at row `p % window`); the
//! drafter's live interval is `[lo, end)`. Rewinding (prefix reuse) only shrinks it. The rings
//! hold rows in a KV cache format ([`DFlashModel::set_context_format`]: f32 as computed, or
//! encoded as `kv_store` encodes them); a quantized ring is decoded (`kv_load`) into one f32 pair
//! the workspace holds, right before block attention reads it.
//!
//! The same model runs DSpine drafters ([`DraftKind::DSpine`], `dspine/`; see [`dspine`]): no
//! convolutions, block-causal attention, a code-bridge write after every layer and an exact
//! last-write transition walk instead of the low-rank selector.

mod dspine;

use serde_json::Value;
use velox_core::backend::KvStoreShape;
use velox_core::backend::{
    Backend, BlockAttnShape, BlockWindow, DynConvShape, NormKind, NormRopePart, NormRopeShape, RopeLayout,
    RopePosShape, RopeShape,
    WeightView,
};
use velox_core::format::WeightFormat;
use velox_core::{CopySpec, Error, KvFormat, Result, GRAPH_STATIC};
use velox_weights::{Artifact, ObjectKind};

use super::weights::{fuse, Loader, WDesc};
use super::{Qwen35Text, Workspace};

/// Graph keys (`Backend::graph`) of drafting steps; low bits carry the shape.
const GRAPH_CONTEXT: u64 = 8 << 16;
const GRAPH_BLOCK: u64 = 9 << 16;
const GRAPH_BLOCK_BATCH: u64 = 10 << 16;

static NEXT_DRAFTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Graph-key id of drafting steps that bind workspace `dw` and rings `st` (several sequences
/// can share one workspace).
fn graph_id<B: Backend>(dw: &DFlashWorkspace<B>, st: &DFlashState<B>) -> u64 {
    dw.id.wrapping_mul(97) ^ st.id.wrapping_mul(0x9e37)
}
/// Context rows up to this many (decode commits) materialize as a recorded step.
const GRAPH_ROWS: usize = 16;

/// Most rows of a batched verify whose features are projected together.
const BATCH_CTX_ROWS: usize = 32;

/// Which block drafter a [`DFlashModel`] runs (its artifact component).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftKind {
    /// `dflash2/`: DFlash2 (bidirectional block, dynamic convolutions, low-rank selector).
    DFlash2,
    /// `dspine/`: DSpine (causal block, code bridge, exact last-write refinement).
    DSpine,
}

impl DraftKind {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "dflash2" => Ok(DraftKind::DFlash2),
            "dspine" => Ok(DraftKind::DSpine),
            other => Err(Error::Config(format!(
                "drafter must be dflash2 or dspine, got '{other}'"
            ))),
        }
    }

    /// The artifact component holding the drafter.
    pub fn component(self) -> &'static str {
        match self {
            DraftKind::DFlash2 => "dflash2",
            DraftKind::DSpine => "dspine",
        }
    }
}

#[derive(Clone, Debug)]
pub struct DFlashConfig {
    pub kind: DraftKind,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub eps: f32,
    pub theta: f32,
    pub window: usize,
    /// Draft rows attend causally within their block (`is_causal`, Qwen4's drafter); otherwise
    /// every row sees the whole block.
    pub causal: bool,
    /// Target blocks whose residual outputs form the conditioning features, in order.
    pub target_layers: Vec<usize>,
    pub mask_token: u32,
    /// DFlash2: channels per convolution group (0 for DSpine).
    pub conv_group: usize,
    /// DFlash2: selector rank. DSpine: the code bridge's message rank.
    pub rank: usize,
    /// Candidates per mask column (DSpine: the refinement width).
    pub top_k: usize,
    /// DSpine: code size of the bridge (0 for DFlash2).
    pub code_size: usize,
    /// Most rows of a draft block the drafter was trained on (anchor included).
    pub max_block: usize,
}

fn field(v: &Value, key: &str) -> Result<usize> {
    v.get(key)
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .ok_or_else(|| Error::Config(format!("dflash2 config: '{key}' must be an integer")))
}

impl DFlashConfig {
    pub fn from_json(v: &Value) -> Result<Self> {
        let arch = v["architectures"][0].as_str().unwrap_or("");
        if arch == "DFlashDraftModel"
            && v["dflash_config"]
                .get("selected_prefix_code_bridge")
                .is_some()
        {
            return dspine::config(v);
        }
        if arch != "DFlash2DraftModel" {
            return Err(Error::Unsupported(format!("draft architecture '{arch}'")));
        }
        let d = &v["dflash_config"];
        let layers = field(v, "num_hidden_layers")?;
        let types = v["layer_types"].as_array().map_or(0, |t| {
            t.iter()
                .filter(|x| x.as_str() == Some("sliding_attention"))
                .count()
        });
        if types != layers || field(d, "conv_kernel_size")? != 2 {
            return Err(Error::Unsupported(
                "dflash2: only sliding-attention layers with two conv taps".into(),
            ));
        }
        let target_layers = d["target_layer_ids"]
            .as_array()
            .ok_or_else(|| Error::Config("dflash2: target_layer_ids missing".into()))?
            .iter()
            .map(|x| x.as_u64().map(|x| x as usize))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::Config("dflash2: bad target_layer_ids".into()))?;
        Ok(DFlashConfig {
            kind: DraftKind::DFlash2,
            layers,
            heads: field(v, "num_attention_heads")?,
            kv_heads: field(v, "num_key_value_heads")?,
            head_dim: field(v, "head_dim")?,
            intermediate: field(v, "intermediate_size")?,
            eps: v["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            theta: v["rope_parameters"]["rope_theta"].as_f64().unwrap_or(1e7) as f32,
            window: field(v, "sliding_window")?,
            causal: v["is_causal"].as_bool().unwrap_or(false),
            target_layers,
            mask_token: field(d, "mask_token_id")? as u32,
            conv_group: field(d, "conv_group_size")?,
            rank: field(d, "selector_rank")?,
            top_k: field(d, "selector_top_k")?,
            code_size: 0,
            max_block: super::VERIFY_MAX,
        })
    }

    fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

struct Conv {
    /// `[2 sides, 2 taps, hidden]`.
    base: usize,
    /// `[4 * hidden / group, hidden]`.
    proj: WDesc,
}

struct DLayer {
    input_norm: usize,
    post_norm: usize,
    qkv: WDesc,
    q_norm: usize,
    k_norm: usize,
    output: WDesc,
    context_key: WDesc,
    context_value: WDesc,
    gate: WDesc,
    up: WDesc,
    gate_up: Option<WDesc>,
    down: WDesc,
    /// DFlash2's dynamic convolutions (none for DSpine).
    attn_conv: Option<Conv>,
    mlp_conv: Option<Conv>,
}

/// DFlash2 weights (`dflash2/`); the token embedding and proposal head are the target's.
pub struct DFlashModel<B: Backend> {
    pub cfg: DFlashConfig,
    hidden: usize,
    parents: Vec<B::Buffer>,
    params: Vec<B::Buffer>,
    feature_projection: WDesc,
    context_norm: usize,
    final_norm: usize,
    layers: Vec<DLayer>,
    /// DFlash2's selector projection (none for DSpine).
    hidden_projection: Option<WDesc>,
    /// Host BF16 codebooks `[vocab, rank]` (DFlash2).
    pred: Vec<u16>,
    succ: Vec<u16>,
    /// DSpine's code bridge.
    bridge: Option<dspine::Bridge<B>>,
    /// DSpine proposes over the target's full output head instead of its draft vocabulary head
    /// (`proposal/`, the one DFlash2 uses), when the target has one.
    full_head: bool,
    /// Storage format of the context rings and of saved context pages.
    ctx_format: KvFormat,
    pub bytes: u64,
}

/// Cache positions per [`DraftContext`] page.
pub const DRAFT_PAGE_ROWS: usize = 256;

/// Drafter context rows `lo..hi` (every layer's K and V) kept outside the rings, so a prefix
/// restored into another sequence drafts with the context the drafter had there. Stored in pages
/// of [`DRAFT_PAGE_ROWS`] positions, each one buffer of [`DFlashModel::context_page_len`] slots
/// laid out `[layer][K | V][row][kv_dim]`, so storage recycles through a pool of equal pages.
pub struct DraftContext<B: Backend> {
    pub lo: usize,
    pub hi: usize,
    pages: Vec<B::Buffer>,
}

impl<B: Backend> DraftContext<B> {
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

/// Context rings of one sequence and their live interval `[lo, end)`.
pub struct DFlashState<B: Backend> {
    /// Distinguishes graph recordings that bind these rings (with a shared workspace).
    id: u64,
    k: Vec<B::Buffer>,
    v: Vec<B::Buffer>,
    pub lo: usize,
    pub end: usize,
}

/// Activations: context materialization of up to `ctx_rows` rows, and blocks of up to `block`.
pub struct DFlashWorkspace<B: Backend> {
    /// Distinguishes this drafter's graph recordings (they bind its buffers and context state).
    id: u64,
    ctx_rows: usize,
    block: usize,
    /// One sequence's context rings decoded to f32 (`[window, kv_dim]` each) for block attention,
    /// when they are stored quantized (otherwise unused, one slot each).
    rk: B::Buffer,
    rv: B::Buffer,
    ctx_raw: B::Buffer,
    /// Feature rows staged from an offset of the target's capture (batched verify).
    feat: B::Buffer,
    /// Keys then values of every layer for a batched verify's rows ([`BATCH_CTX_ROWS`] each);
    /// allocated by the first [`DFlashModel::materialize_batch`].
    batch_ctx: Vec<B::Buffer>,
    /// [`DFlashModel::propose_queue`]'s unary candidates are being selected by a queued
    /// `Backend::top_k_queue`.
    queued: bool,
    ctx: B::Buffer,
    kr: B::Buffer,
    kn: B::Buffer,
    vr: B::Buffer,
    x: B::Buffer,
    n: B::Buffer,
    prep: B::Buffer,
    z: B::Buffer,
    delta: B::Buffer,
    qkv: B::Buffer,
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    qn: B::Buffer,
    bkn: B::Buffer,
    attn: B::Buffer,
    /// One sequence's block rows (queries, keys, values, output) staged for its own context
    /// (batched proposals); `stage_rows` rows each.
    stage_rows: usize,
    sq: B::Buffer,
    sk: B::Buffer,
    sv: B::Buffer,
    sattn: B::Buffer,
    gu: B::Buffer,
    mg: B::Buffer,
    mu: B::Buffer,
    tail: B::Buffer,
    hid: B::Buffer,
    logits: B::Buffer,
    g: B::Buffer,
    /// `g` copied to host-mapped memory ahead of the top-k, whose synchronization covers it.
    g_host: B::Buffer,
    /// DSpine's bridge activations.
    spine: Option<dspine::Scratch<B>>,
}

/// A DFlash2 layer's convolution (DSpine layers have none and never reach DFlash2 code).
fn conv(c: &Option<Conv>) -> &Conv {
    c.as_ref().expect("a DFlash2 layer has its convolutions")
}

/// DFlash2's selector projection.
fn selector(d: &Option<WDesc>) -> &WDesc {
    d.as_ref().expect("a DFlash2 drafter has its selector")
}

/// The first `n` values of `buf` (from [`Backend::alloc_host`]) once the device work writing it
/// has completed: read in place when the host can address it, else downloaded.
fn host_rows<B: Backend>(b: &B, buf: &B::Buffer, n: usize) -> Result<Vec<f32>> {
    match b.host_bytes(buf) {
        Some(bytes) => Ok(bytes[..n * 4]
            .chunks_exact(4)
            .map(|v| f32::from_ne_bytes([v[0], v[1], v[2], v[3]]))
            .collect()),
        None => {
            let mut out = vec![0.0; n];
            b.download(buf, &mut out)?;
            Ok(out)
        }
    }
}

/// `sum(a * b)` with `b` as bf16 bits, in 16 partial sums: one running sum cannot be vectorized,
/// and the GPU waits for the 450 products of this kind a four-lane round takes.
fn dot_bf16(a: &[f32], b: &[u16]) -> f32 {
    let bf = |v: u16| f32::from_bits(u32::from(v) << 16);
    let (ac, bc) = (a.chunks_exact(16), b.chunks_exact(16));
    let rest: f32 = ac.remainder().iter().zip(bc.remainder()).map(|(&x, &y)| x * bf(y)).sum();
    let mut acc = [0f32; 16];
    for (x, y) in ac.zip(bc) {
        for i in 0..16 {
            acc[i] += x[i] * bf(y[i]);
        }
    }
    acc.iter().sum::<f32>() + rest
}

/// The `Backend::top_k_queue` slot of the proposals (a verify's candidates take slot 0).
const PROPOSAL_TOP_K: usize = 1;

/// One block's proposal: per mask column, the unary candidates (global id, score) and the
/// projected selector hidden (`rank` values).
pub struct BlockCandidates {
    pub cands: Vec<Vec<(u32, f32)>>,
    pub g: Vec<f32>,
}

impl<B: Backend> DFlashModel<B> {
    /// Loads `dflash2/` when the artifact has it.
    pub fn load(b: &B, art: &Artifact, hidden: usize) -> Result<Option<Self>> {
        Self::load_kind(b, art, hidden, DraftKind::DFlash2, None)
    }

    /// Loads the `kind` drafter when the artifact has it; `window` (at most the trained one)
    /// shortens the context it attends to, which shrinks every sequence's rings.
    pub fn load_kind(
        b: &B,
        art: &Artifact,
        hidden: usize,
        kind: DraftKind,
        window: Option<usize>,
    ) -> Result<Option<Self>> {
        let Some(comp) = art.components().get(kind.component()) else {
            return Ok(None);
        };
        let mut cfg = DFlashConfig::from_json(&comp["config"])?;
        if cfg.kind != kind {
            return Err(Error::Config(format!(
                "the {} component holds a {:?} drafter",
                kind.component(),
                cfg.kind
            )));
        }
        if let Some(w) = window {
            if w == 0 || w > cfg.window {
                return Err(Error::Config(format!(
                    "draft window {w} must be in 1..={}",
                    cfg.window
                )));
            }
            cfg.window = w;
        }
        if kind == DraftKind::DSpine {
            return dspine::load(b, art, hidden, cfg).map(Some);
        }
        let mut l = Loader::new(b, art);
        let h = hidden;
        let feature_projection = l.matrix("dflash2/feature_projection")?;
        if feature_projection.rows != h || feature_projection.k != cfg.target_layers.len() * h {
            return Err(Error::Config("dflash2/feature_projection shape".into()));
        }
        let context_norm = l.param("dflash2/context_norm", h)?;
        let final_norm = l.param("dflash2/final_norm", h)?;
        let groups = h / cfg.conv_group;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = |s: &str| format!("dflash2/layers/{i}/{s}");
            let mut conv = |name: &str| -> Result<Conv> {
                let proj = l.matrix(&p(&format!("{name}/kernel_projection")))?;
                if proj.rows != 4 * groups || proj.k != h {
                    return Err(Error::Config(format!("{name}: kernel_projection shape")));
                }
                Ok(Conv {
                    base: l.param(&p(&format!("{name}/base_kernel")), 4 * h)?,
                    proj,
                })
            };
            let attn_conv = Some(conv("attention_conv")?);
            let mlp_conv = Some(conv("mlp_conv")?);
            let qkv = l.rows_of(&[
                &p("attention/query"),
                &p("attention/key"),
                &p("attention/value"),
            ])?;
            if qkv.rows != cfg.q_dim() + 2 * cfg.kv_dim() {
                return Err(Error::Config("dflash2 attention shape".into()));
            }
            let gate = l.matrix(&p("mlp/gate"))?;
            let up = l.matrix(&p("mlp/up"))?;
            layers.push(DLayer {
                input_norm: l.param(&p("input_norm"), h)?,
                post_norm: l.param(&p("post_attention_norm"), h)?,
                qkv,
                q_norm: l.param(&p("attention/query_norm"), cfg.head_dim)?,
                k_norm: l.param(&p("attention/key_norm"), cfg.head_dim)?,
                output: l.matrix(&p("attention/output"))?,
                context_key: l.matrix(&p("attention/context_key"))?,
                context_value: l.matrix(&p("attention/context_value"))?,
                gate_up: fuse(&[&gate, &up]),
                gate,
                up,
                down: l.matrix(&p("mlp/down"))?,
                attn_conv,
                mlp_conv,
            });
        }
        let hidden_projection = Some(l.matrix("dflash2/candidate_selector/hidden_projection")?);
        let codebook = |l: &Loader<'_, B>, name: &str| -> Result<Vec<u16>> {
            let (id, range) = l.binding(name)?;
            let obj = art
                .object(&id)
                .ok_or_else(|| Error::Config(format!("missing object {id}")))?;
            // bf16 as stored, or any row format decoded and rounded to bf16 (Qwen4's are q8_g32).
            let fmt = match &obj.kind {
                ObjectKind::Tensor { shape, format, layout }
                    if shape.len() == 2 && shape[1] as usize == cfg.rank && range.is_none() =>
                {
                    WeightFormat::from_names(format, layout).ok().map(|f| (f, shape[0] as usize))
                }
                _ => None,
            };
            let Some((fmt, rows)) = fmt else {
                return Err(Error::Config(format!("{name}: expected [vocab, rank]")));
            };
            let raw = art
                .read_object(&id)
                .map_err(|e| Error::Config(e.to_string()))?;
            if fmt == WeightFormat::Bf16 {
                return Ok(raw
                    .chunks_exact(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect());
            }
            let vals = velox_core::format::decode_rows(fmt, &raw, rows, cfg.rank, 0, rows)?;
            Ok(vals
                .iter()
                .map(|v| {
                    // Round to nearest even.
                    let bits = v.to_bits();
                    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
                })
                .collect())
        };
        let pred = codebook(&l, "dflash2/candidate_selector/predecessor_codebook")?;
        let succ = codebook(&l, "dflash2/candidate_selector/successor_codebook")?;
        let (parents, params, bytes) = l.finish();
        Ok(Some(DFlashModel {
            cfg,
            hidden: h,
            parents,
            params,
            feature_projection,
            context_norm,
            final_norm,
            layers,
            hidden_projection,
            pred,
            succ,
            bridge: None,
            full_head: false,
            ctx_format: KvFormat::F32,
            bytes,
        }))
    }

    fn view(&self, d: &WDesc) -> WeightView<'_, B::Buffer> {
        WeightView {
            buf: &self.parents[d.parent],
            format: d.format,
            parent_rows: d.n,
            k: d.k,
            row_begin: d.row_begin,
            rows: d.rows,
            act: d.act,
        }
    }

    pub fn state(&self, b: &B) -> Result<DFlashState<B>> {
        let n = self.cfg.window * self.ring_row_slots();
        let alloc =
            || -> Result<Vec<B::Buffer>> { (0..self.cfg.layers).map(|_| b.alloc(n)).collect() };
        Ok(DFlashState {
            id: NEXT_DRAFTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            k: alloc()?,
            v: alloc()?,
            lo: 0,
            end: 0,
        })
    }

    /// Activations for context chunks of up to `ctx_rows` rows, blocks of up to `block` rows, and
    /// batched proposals of up to `batch_rows` rows (every sequence's block).
    pub fn workspace(
        &self,
        b: &B,
        target: &Qwen35Text<B>,
        ctx_rows: usize,
        block: usize,
        batch_rows: usize,
    ) -> Result<DFlashWorkspace<B>> {
        let c = &self.cfg;
        let stage = block;
        // A chunk longer than the window materializes only its last `window` rows (the earlier
        // ones would fall out of the ring at once), so no buffer needs more than a window.
        let ctx_rows = ctx_rows.min(c.window);
        let (h, r, w) = (self.hidden, ctx_rows, block.max(batch_rows));
        let dspine = self.bridge.is_some();
        if dspine {
            self.dspine_tables(b, target)?;
        }
        let head_rows = self.proposal_head(target).0.rows;
        Ok(DFlashWorkspace {
            id: NEXT_DRAFTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            ctx_rows,
            block: w,
            rk: b.alloc(self.ring_decode_len())?,
            rv: b.alloc(self.ring_decode_len())?,
            ctx_raw: b.alloc(r * h)?,
            feat: b.alloc(r.max(super::VERIFY_MAX) * self.feature_projection.k)?,
            batch_ctx: Vec::new(),
            queued: false,
            ctx: b.alloc(r * h)?,
            kr: b.alloc(r * c.kv_dim())?,
            kn: b.alloc(r * c.kv_dim())?,
            vr: b.alloc(r * c.kv_dim())?,
            x: b.alloc(w * h)?,
            n: b.alloc(w * h)?,
            prep: b.alloc(if dspine { 1 } else { w * h })?,
            z: b.alloc(w * h)?,
            delta: b.alloc(if dspine {
                1
            } else {
                w * 4 * (h / c.conv_group)
            })?,
            qkv: b.alloc(w * (c.q_dim() + 2 * c.kv_dim()))?,
            q: b.alloc(w * c.q_dim())?,
            k: b.alloc(w * c.kv_dim())?,
            v: b.alloc(w * c.kv_dim())?,
            qn: b.alloc(w * c.q_dim())?,
            bkn: b.alloc(w * c.kv_dim())?,
            attn: b.alloc(w * c.q_dim())?,
            stage_rows: stage,
            sq: b.alloc(stage * c.q_dim())?,
            sk: b.alloc(stage * c.kv_dim())?,
            sv: b.alloc(stage * c.kv_dim())?,
            sattn: b.alloc(stage * c.q_dim())?,
            gu: b.alloc(w * 2 * c.intermediate)?,
            mg: b.alloc(w * c.intermediate)?,
            mu: b.alloc(w * c.intermediate)?,
            tail: b.alloc(w * h)?,
            hid: b.alloc(w * h)?,
            logits: b.alloc(w * head_rows)?,
            g: b.alloc(w * c.rank)?,
            g_host: b.alloc_host(w * c.rank)?,
            spine: if dspine {
                Some(dspine::Scratch::new(b, c, w)?)
            } else {
                None
            },
        })
    }

    /// DSpine: propose over the target's full output head (`true`) or its draft vocabulary head
    /// (`false`, the loaded default; a draft outside it is never proposed, at a fraction of the
    /// head's cost). DFlash2 always uses the draft vocabulary head.
    pub fn set_full_head(&mut self, full: bool) {
        self.full_head = full && self.bridge.is_some();
    }

    /// Stores the context rings (and saved context pages) in `format` (the loaded default: f32).
    /// Quantized rings take a fraction of the memory (NVFP4: 80 of f32's 512 bytes per row at
    /// head_dim 128); each proposal decodes a sequence's ring before attention reads it. Call
    /// before creating states, workspaces or context pages.
    pub fn set_context_format(&mut self, format: KvFormat) -> Result<()> {
        format.check_head_dim(self.cfg.head_dim)?;
        self.ctx_format = format;
        Ok(())
    }

    pub fn context_format(&self) -> KvFormat {
        self.ctx_format
    }

    /// f32 slots of one ring row (every kv head of one position) in the context format.
    fn ring_row_slots(&self) -> usize {
        self.cfg.kv_heads * self.ctx_format.row_slots(self.cfg.head_dim)
    }

    /// f32 slots of the workspace's decoded ring (one slot when rings are f32).
    fn ring_decode_len(&self) -> usize {
        match self.ctx_format {
            KvFormat::F32 => 1,
            _ => self.cfg.window * self.cfg.kv_dim(),
        }
    }

    /// Layer `li`'s context K/V of `st` as f32 rows for block attention: the rings themselves, or
    /// (quantized rings) the whole window decoded into `rk` / `rv`. Rows outside the live interval
    /// decode to whatever they hold; attention never reads them.
    fn ring_f32<'a>(
        &self,
        b: &B,
        st: &'a DFlashState<B>,
        li: usize,
        rk: &'a mut B::Buffer,
        rv: &'a mut B::Buffer,
    ) -> Result<(&'a B::Buffer, &'a B::Buffer)> {
        if self.ctx_format == KvFormat::F32 {
            return Ok((&st.k[li], &st.v[li]));
        }
        let c = &self.cfg;
        b.kv_load(
            &st.k[li],
            &st.v[li],
            rk,
            rv,
            KvStoreShape {
                tokens: c.window,
                kv_heads: c.kv_heads,
                head_dim: c.head_dim,
                pos0: 0,
                format: self.ctx_format,
            },
        )?;
        Ok((rk, rv))
    }

    /// The head proposals score and, for a draft vocabulary head, its rows' token ids.
    pub(super) fn proposal_head<'a>(
        &self,
        target: &'a Qwen35Text<B>,
    ) -> (&'a WDesc, Option<&'a [u32]>) {
        let tw = &target.w;
        match &tw.proposal {
            Some(p) if !self.full_head => (&p.head, Some(&p.token_ids[..])),
            _ => (&tw.head, None),
        }
    }

    /// f32 slots of one [`DraftContext`] page.
    /// Context rows the drafter attends to (its sliding window).
    pub fn context_window(&self) -> usize {
        self.cfg.window
    }

    pub fn context_page_len(&self) -> usize {
        2 * self.cfg.layers * DRAFT_PAGE_ROWS * self.ring_row_slots()
    }

    /// Pages ([`Self::context_page_len`]) that context rows `lo..hi` take.
    pub fn context_pages(&self, lo: usize, hi: usize) -> usize {
        hi.saturating_sub(lo).div_ceil(DRAFT_PAGE_ROWS)
    }

    /// The live context rows of `st` below `hi` as `(lo, hi)`, if any.
    pub fn context_rows(&self, st: &DFlashState<B>, hi: usize) -> Option<(usize, usize)> {
        let lo = st.lo.max(st.end.saturating_sub(self.cfg.window));
        let hi = hi.min(st.end);
        (lo < hi).then_some((lo, hi))
    }

    /// Storage for context rows `lo..hi` with pages of [`Self::context_page_len`] slots from
    /// `page`; filled by [`Self::save_context`] or through [`DraftContext::buffers_mut`].
    pub fn blank_context(
        &self,
        b: &B,
        lo: usize,
        hi: usize,
        page: &mut dyn FnMut() -> Result<B::Buffer>,
    ) -> Result<DraftContext<B>> {
        if lo > hi || hi - lo > self.cfg.window {
            return Err(Error::Shape(format!(
                "dflash2 context rows {lo}..{hi} exceed the window {}",
                self.cfg.window
            )));
        }
        let mut pages = Vec::new();
        for _ in 0..(hi - lo).div_ceil(DRAFT_PAGE_ROWS) {
            let p = page()?;
            if b.len(&p) < self.context_page_len() {
                return Err(Error::Config("draft context page too small".into()));
            }
            pages.push(p);
        }
        Ok(DraftContext { lo, hi, pages })
    }

    /// Ring runs covering rows `lo..hi`: `(row, ring slot, rows)`, each contiguous in the ring.
    fn ring_runs(&self, lo: usize, hi: usize) -> Vec<(usize, usize, usize)> {
        let w = self.cfg.window;
        let mut runs = Vec::new();
        let mut r = lo;
        while r < hi {
            let slot = r % w;
            let n = (hi - r).min(w - slot);
            runs.push((r, slot, n));
            r += n;
        }
        runs
    }

    /// Copies context rows `lo..hi` (live in `st`, see [`Self::context_rows`]) out of the rings.
    pub fn save_context(
        &self,
        b: &B,
        st: &DFlashState<B>,
        lo: usize,
        hi: usize,
        page: &mut dyn FnMut() -> Result<B::Buffer>,
    ) -> Result<DraftContext<B>> {
        if self
            .context_rows(st, hi)
            .is_none_or(|(l, h)| lo < l || hi > h)
        {
            return Err(Error::Shape(format!(
                "dflash2 context rows {lo}..{hi} are not live"
            )));
        }
        let mut ctx = self.blank_context(b, lo, hi, page)?;
        let kvd = self.ring_row_slots();
        let mut ops = Vec::new();
        for p in 0..ctx.pages.len() {
            let r0 = lo + p * DRAFT_PAGE_ROWS;
            let r1 = (r0 + DRAFT_PAGE_ROWS).min(hi);
            for (row, slot, n) in self.ring_runs(r0, r1) {
                for li in 0..self.cfg.layers {
                    for (kind, src) in [&st.k[li], &st.v[li]].into_iter().enumerate() {
                        ops.push(CopySpec {
                            src,
                            src_offset: slot * kvd,
                            dst: p,
                            dst_offset: ((2 * li + kind) * DRAFT_PAGE_ROWS + row - r0) * kvd,
                            len: n * kvd,
                        });
                    }
                }
            }
        }
        let mut dsts: Vec<&mut B::Buffer> = ctx.pages.iter_mut().collect();
        b.copy_batch(&mut dsts, &ops)?;
        Ok(ctx)
    }

    /// Replaces the context of `st` with `ctx`: the live interval becomes `ctx.lo .. ctx.hi`.
    pub fn load_context(
        &self,
        b: &B,
        st: &mut DFlashState<B>,
        ctx: &DraftContext<B>,
    ) -> Result<()> {
        if ctx.hi - ctx.lo > self.cfg.window {
            return Err(Error::Shape("dflash2 context exceeds the window".into()));
        }
        let kvd = self.ring_row_slots();
        // Destinations: K rings in layer order, then V rings.
        let layers = self.cfg.layers;
        let mut ops = Vec::new();
        for (p, buf) in ctx.pages.iter().enumerate() {
            let r0 = ctx.lo + p * DRAFT_PAGE_ROWS;
            let r1 = (r0 + DRAFT_PAGE_ROWS).min(ctx.hi);
            for (row, slot, n) in self.ring_runs(r0, r1) {
                for li in 0..layers {
                    for kind in 0..2 {
                        ops.push(CopySpec {
                            src: buf,
                            src_offset: ((2 * li + kind) * DRAFT_PAGE_ROWS + row - r0) * kvd,
                            dst: kind * layers + li,
                            dst_offset: slot * kvd,
                            len: n * kvd,
                        });
                    }
                }
            }
        }
        let mut dsts: Vec<&mut B::Buffer> = st.k.iter_mut().chain(st.v.iter_mut()).collect();
        b.copy_batch(&mut dsts, &ops)?;
        st.lo = ctx.lo;
        st.end = ctx.hi;
        Ok(())
    }

    /// Forgets context at and after `pos` (the target rewound to `pos`).
    pub fn rewind(&self, st: &mut DFlashState<B>, pos: usize) {
        if pos < st.end {
            st.lo = st.lo.max(st.end.saturating_sub(self.cfg.window)).min(pos);
            st.end = pos;
        }
    }

    /// Materializes context rows for cache positions `pos0 .. pos0 + n` from the features the
    /// target captured in `ws` (rows `feat_row .. feat_row + n` of its latest chunk or verify;
    /// a batched verify leaves each sequence's rows after the earlier sequences').
    #[allow(clippy::too_many_arguments)]
    pub fn materialize(
        &self,
        b: &B,
        st: &mut DFlashState<B>,
        dw: &mut DFlashWorkspace<B>,
        ws: &Workspace<B>,
        feat_row: usize,
        pos0: usize,
        n: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        if n == 0 {
            return Ok(());
        }
        if n > dw.ctx_rows || n > c.window {
            return Err(Error::Shape(format!(
                "dflash2 context: {n} rows (workspace {}, window {})",
                dw.ctx_rows, c.window
            )));
        }
        let features = ws
            .features
            .as_ref()
            .ok_or_else(|| Error::Config("target workspace captures no features".into()))?;
        if pos0 < st.end {
            self.rewind(st, pos0);
        } else if pos0 > st.end {
            st.lo = pos0;
        }
        let (h, kvd) = (self.hidden, c.kv_dim());
        let slot = pos0 % c.window;
        let first = n.min(c.window - slot);
        let id = graph_id(dw, st);
        // Rows past the first stage through `feat` (the projection reads from row 0).
        let cols = self.feature_projection.k;
        if feat_row > 0 {
            if n > dw.ctx_rows.max(super::VERIFY_MAX) {
                return Err(Error::Shape(format!("dflash2 context: {n} offset rows")));
            }
            b.copy(features, feat_row * cols, &mut dw.feat, 0, n * cols)?;
        }
        let src: &B::Buffer = if feat_row > 0 { &dw.feat } else { features };
        let mut run = || -> Result<()> {
            b.linear(
                src,
                &self.view(&self.feature_projection),
                &mut dw.ctx_raw,
                n,
            )?;
            b.rms_norm(
                &dw.ctx_raw,
                &self.params[self.context_norm],
                &mut dw.ctx,
                n,
                h,
                c.eps,
                NormKind::Plain,
            )?;
            for (li, l) in self.layers.iter().enumerate() {
                b.linear(&dw.ctx, &self.view(&l.context_key), &mut dw.kr, n)?;
                b.linear(&dw.ctx, &self.view(&l.context_value), &mut dw.vr, n)?;
                let shape = NormRopeShape {
                    tokens: n,
                    rotary_dim: c.head_dim,
                    pos0,
                    theta: c.theta,
                    eps: c.eps,
                };
                let part = |x, norm, y, y_offset| NormRopePart {
                    x,
                    x_ld: kvd,
                    x_col: 0,
                    norm,
                    y,
                    y_offset,
                    heads: c.kv_heads,
                    head_dim: c.head_dim,
                    rope: norm.is_some(),
                };
                let k_norm = Some((&self.params[l.k_norm], NormKind::Plain));
                if self.ctx_format != KvFormat::F32 {
                    // Rotated keys staged in kn, then K and V encoded into the rings at the slot.
                    b.norm_rope(&mut [part(&dw.kr, k_norm, &mut dw.kn, 0)], shape)?;
                    let store = |tokens, pos0| KvStoreShape {
                        tokens,
                        kv_heads: c.kv_heads,
                        head_dim: c.head_dim,
                        pos0,
                        format: self.ctx_format,
                    };
                    let (k_ring, v_ring) = (&mut st.k[li], &mut st.v[li]);
                    b.kv_store(&dw.kn, &dw.vr, k_ring, v_ring, store(first, slot))?;
                    if first < n {
                        // The rows wrap around the ring: the rest moved to row 0 (kr is free once
                        // kn holds the rotated keys; kn once its first rows are stored).
                        b.copy(&dw.kn, first * kvd, &mut dw.kr, 0, (n - first) * kvd)?;
                        b.copy(&dw.vr, first * kvd, &mut dw.kn, 0, (n - first) * kvd)?;
                        b.kv_store(&dw.kr, &dw.kn, k_ring, v_ring, store(n - first, 0))?;
                    }
                } else if first == n {
                    // k normed and rotated, v as is, straight into the ring at the slot.
                    let (k_ring, v_ring) = (&mut st.k[li], &mut st.v[li]);
                    b.norm_rope(
                        &mut [
                            part(&dw.kr, k_norm, k_ring, slot * kvd),
                            part(&dw.vr, None, v_ring, slot * kvd),
                        ],
                        shape,
                    )?;
                } else {
                    // The rows wrap around the ring: rotated keys staged in kn, then two copies each.
                    b.norm_rope(&mut [part(&dw.kr, k_norm, &mut dw.kn, 0)], shape)?;
                    b.copy(&dw.kn, 0, &mut st.k[li], slot * kvd, first * kvd)?;
                    b.copy(&dw.vr, 0, &mut st.v[li], slot * kvd, first * kvd)?;
                    b.copy(&dw.kn, first * kvd, &mut st.k[li], 0, (n - first) * kvd)?;
                    b.copy(&dw.vr, first * kvd, &mut st.v[li], 0, (n - first) * kvd)?;
                }
            }
            Ok(())
        };
        if n <= GRAPH_ROWS {
            // Static unless the rows wrap around the ring (copy lengths then depend on the position).
            let wrap = first < n;
            let key = GRAPH_CONTEXT
                | n as u64
                | u64::from(wrap) << 8
                | u64::from(feat_row > 0) << 9
                | (id & 0xffff) << 40
                | if wrap { 0 } else { GRAPH_STATIC };
            b.graph(key, &mut run)?;
        } else {
            run()?;
        }
        st.end = pos0 + n;
        st.lo = st.lo.max(st.end.saturating_sub(c.window));
        Ok(())
    }

    /// The projection of [`Self::materialize_batch`]; `false` (nothing done) when this drafter or
    /// backend has no such path.
    fn project_batch(
        &self,
        b: &B,
        dw: &mut DFlashWorkspace<B>,
        ws: &Workspace<B>,
        feat0: usize,
        rows: usize,
    ) -> Result<bool> {
        let c = &self.cfg;
        let kvd = c.kv_dim();
        if self.ctx_format != KvFormat::F32
            || self.cfg.kind != DraftKind::DFlash2
            || rows == 0
            || rows > BATCH_CTX_ROWS
            || rows > dw.ctx_rows
        {
            return Ok(false);
        }
        let features = ws
            .features
            .as_ref()
            .ok_or_else(|| Error::Config("target workspace captures no features".into()))?;
        if dw.batch_ctx.is_empty() {
            for _ in 0..2 * self.layers.len() {
                dw.batch_ctx.push(b.alloc(BATCH_CTX_ROWS * kvd)?);
            }
        }
        // Every window's rows, kept or not: the same work for any acceptance, so one recorded
        // step per width.
        let cols = self.feature_projection.k;
        let staged = feat0 > 0;
        if staged {
            b.copy(features, feat0 * cols, &mut dw.feat, 0, rows * cols)?;
        }
        let key = GRAPH_CONTEXT
            | rows as u64
            | 1 << 10
            | u64::from(staged) << 9
            | (dw.id.wrapping_mul(97) & 0xffff) << 40
            | GRAPH_STATIC;
        b.graph(key, &mut || {
            let src = if staged { &dw.feat } else { features };
            b.linear(src, &self.view(&self.feature_projection), &mut dw.ctx_raw, rows)?;
            let norm = &self.params[self.context_norm];
            b.rms_norm(&dw.ctx_raw, norm, &mut dw.ctx, rows, self.hidden, c.eps, NormKind::Plain)?;
            for (l, kv) in self.layers.iter().zip(dw.batch_ctx.chunks_mut(2)) {
                b.linear(&dw.ctx, &self.view(&l.context_key), &mut kv[0], rows)?;
                b.linear(&dw.ctx, &self.view(&l.context_value), &mut kv[1], rows)?;
            }
            Ok(())
        })?;
        Ok(true)
    }

    /// [`Self::materialize`] for several sequences after a batched verify of `rows` rows (features
    /// at rows `feat0 ..`): the features of all of them are projected once in one recorded
    /// step, then each `(state, first row, pos0, kept)` of `seqs` stores its rows. The caller may
    /// store a whole window before its verdict and [`Self::rewind`] to the kept rows after it.
    /// `false` (nothing done) when this drafter or backend has no such path.
    #[allow(clippy::too_many_arguments)]
    pub fn materialize_batch(
        &self,
        b: &B,
        dw: &mut DFlashWorkspace<B>,
        ws: &Workspace<B>,
        feat0: usize,
        rows: usize,
        seqs: &mut [(&mut DFlashState<B>, usize, usize, usize)],
    ) -> Result<bool> {
        let c = &self.cfg;
        let kvd = c.kv_dim();
        if seqs.iter().any(|&(_, r0, _, n)| r0 + n > rows || n > c.window)
            || !self.project_batch(b, dw, ws, feat0, rows)?
        {
            return Ok(false);
        }
        for (st, r0, pos0, n) in seqs.iter_mut() {
            let (r0, pos0, n) = (*r0, *pos0, *n);
            if n == 0 {
                continue;
            }
            if pos0 < st.end {
                self.rewind(st, pos0);
            } else if pos0 > st.end {
                st.lo = pos0;
            }
            for (row, slot, m) in self.ring_runs(pos0, pos0 + n) {
                let from = r0 + row - pos0;
                // SAFETY: dropped before the workspace; the op below only reads through them.
                let views = dw
                    .batch_ctx
                    .iter()
                    .map(|x| unsafe { b.alias(x, from * kvd, m * kvd) })
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| Error::Config("the backend has no buffer views".into()))?;
                let mut parts = Vec::with_capacity(views.len());
                for (((l, k), v), x) in self.layers.iter().zip(&mut st.k).zip(&mut st.v).zip(views.chunks(2)) {
                    let part = |x, norm, y| NormRopePart {
                        x,
                        x_ld: kvd,
                        x_col: 0,
                        norm,
                        y,
                        y_offset: slot * kvd,
                        heads: c.kv_heads,
                        head_dim: c.head_dim,
                        rope: norm.is_some(),
                    };
                    parts.push(part(&x[0], Some((&self.params[l.k_norm], NormKind::Plain)), k));
                    parts.push(part(&x[1], None, v));
                }
                b.norm_rope(
                    &mut parts,
                    NormRopeShape {
                        tokens: m,
                        rotary_dim: c.head_dim,
                        pos0: row,
                        theta: c.theta,
                        eps: c.eps,
                    },
                )?;
            }
            st.end = pos0 + n;
            st.lo = st.lo.max(st.end.saturating_sub(c.window));
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    /// One masked block at cache positions `st.end ..`: `anchor` then `drafts` masks. Returns the
    /// unary candidates of every mask column and their projected selector hiddens.
    pub fn propose(
        &self,
        b: &B,
        target: &Qwen35Text<B>,
        st: &DFlashState<B>,
        dw: &mut DFlashWorkspace<B>,
        anchor: u32,
        drafts: usize,
        limit: usize,
    ) -> Result<BlockCandidates> {
        let mut out = if self.cfg.kind == DraftKind::DFlash2 {
            self.propose_start(b, target, st, dw, anchor, drafts, limit)?;
            self.propose_wait(b, target, dw, 1, drafts, limit)?
        } else {
            self.dspine_propose(b, target, &[st], dw, &[anchor], drafts, limit)?
        };
        Ok(out.remove(0))
    }

    /// The first half of [`Self::propose`] (DFlash2 only), queued and not waited for:
    /// [`Self::propose_wait`] of one block reads it.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_start(
        &self,
        b: &B,
        target: &Qwen35Text<B>,
        st: &DFlashState<B>,
        dw: &mut DFlashWorkspace<B>,
        anchor: u32,
        drafts: usize,
        limit: usize,
    ) -> Result<()> {
        if self.cfg.kind != DraftKind::DFlash2 {
            return Err(Error::Unsupported("only a DFlash2 proposal is queued".into()));
        }
        let c = &self.cfg;
        let (h, w) = (self.hidden, drafts + 1);
        if drafts == 0 || w > dw.block || w > c.window {
            return Err(Error::Shape(format!("dflash2 block of {w}")));
        }
        let tw = &target.w;
        let mut ids = vec![c.mask_token; w];
        ids[0] = anchor;
        let (head, _) = self.proposal_head(target);
        let head = tw.view(head);
        let k = drafts;
        // The block forward through the selector projection is one recorded step per width.
        // Static: positions are staged and block attention spans a full window of grid.
        let key = GRAPH_BLOCK | w as u64 | (graph_id(dw, st) & 0xffff) << 40 | GRAPH_STATIC;
        b.graph(key, &mut || {
            b.embed(&ids, &tw.view(&tw.embed), &mut dw.x)?;
            for (li, l) in self.layers.iter().enumerate() {
                // Attention branch.
                self.prepare(b, dw, l.input_norm, conv(&l.attn_conv), w, w)?;
                b.linear(&dw.prep, &self.view(&l.qkv), &mut dw.qkv, w)?;
                // q and k normed and rotated, v split off: one op over the qkv rows.
                b.norm_rope(
                    &mut self.qkv_parts(l, &dw.qkv, &mut dw.qn, &mut dw.bkn, &mut dw.v, true),
                    NormRopeShape {
                        tokens: w,
                        rotary_dim: c.head_dim,
                        pos0: st.end,
                        theta: c.theta,
                        eps: c.eps,
                    },
                )?;
                let (k_ctx, v_ctx) = self.ring_f32(b, st, li, &mut dw.rk, &mut dw.rv)?;
                b.attention_block(
                    &dw.qn,
                    k_ctx,
                    v_ctx,
                    &dw.bkn,
                    &dw.v,
                    &mut dw.attn,
                    BlockAttnShape {
                        tokens: w,
                        heads: c.heads,
                        kv_heads: c.kv_heads,
                        head_dim: c.head_dim,
                        pos0: st.end,
                        ctx_lo: st.lo,
                        window: c.window,
                        ring: c.window,
                        causal: c.causal,
                    },
                )?;
                b.linear(&dw.attn, &self.view(&l.output), &mut dw.z, w)?;
                self.finish(b, dw, conv(&l.attn_conv), w, w)?;
                // MLP branch.
                self.prepare(b, dw, l.post_norm, conv(&l.mlp_conv), w, w)?;
                match &l.gate_up {
                    Some(f) => {
                        b.linear(&dw.prep, &self.view(f), &mut dw.gu, w)?;
                        let (g, u) = (l.gate.row_begin - f.row_begin, l.up.row_begin - f.row_begin);
                        b.swiglu(&dw.gu, w, f.rows, g, u, c.intermediate, &mut dw.mg)?;
                    }
                    None => {
                        b.linear(&dw.prep, &self.view(&l.gate), &mut dw.mg, w)?;
                        b.linear(&dw.prep, &self.view(&l.up), &mut dw.mu, w)?;
                        b.silu_mul(&mut dw.mg, &dw.mu, w * c.intermediate)?;
                    }
                }
                b.linear(&dw.mg, &self.view(&l.down), &mut dw.z, w)?;
                self.finish(b, dw, conv(&l.mlp_conv), w, w)?;
            }
            // Mask columns 1 .. w: final norm, proposal head, unary top-k, selector projection.
            b.copy(&dw.x, h, &mut dw.tail, 0, k * h)?;
            b.rms_norm(
                &dw.tail,
                &self.params[self.final_norm],
                &mut dw.hid,
                k,
                h,
                c.eps,
                NormKind::Plain,
            )?;
            b.linear(&dw.hid, &head, &mut dw.logits, k)?;
            b.linear(
                &dw.hid,
                &self.view(selector(&self.hidden_projection)),
                &mut dw.g,
                k,
            )?;
            b.copy(&dw.g, 0, &mut dw.g_host, 0, k * c.rank)
        })?;
        let (rows, len, pick, fetch) = self.proposal_shape(target, k, limit);
        dw.queued = b.top_k_queue(&dw.logits, rows, len, pick, fetch, PROPOSAL_TOP_K)?;
        Ok(())
    }

    /// [`Self::propose`] for several sequences at once: sequence `i` drafts `drafts` tokens after
    /// `anchors[i]` over its context `states[i]`. The block forward runs once over every block
    /// (projections, MLPs and the proposal head read their weights once); block attention runs per
    /// sequence over its own context.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_batch(
        &self,
        b: &B,
        target: &Qwen35Text<B>,
        states: &[&DFlashState<B>],
        dw: &mut DFlashWorkspace<B>,
        anchors: &[u32],
        drafts: usize,
        limit: usize,
    ) -> Result<Vec<BlockCandidates>> {
        if self.cfg.kind == DraftKind::DSpine {
            return self.dspine_propose(b, target, states, dw, anchors, drafts, limit);
        }
        self.propose_queue(b, target, states, dw, anchors, drafts, limit)?;
        self.propose_wait(b, target, dw, states.len(), drafts, limit)
    }

    /// The first half of [`Self::propose_batch`] (DFlash2 only): queues the block forward and the
    /// candidate selection, so the caller can queue more work before [`Self::propose_wait`] reads
    /// the result.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_queue(
        &self,
        b: &B,
        target: &Qwen35Text<B>,
        states: &[&DFlashState<B>],
        dw: &mut DFlashWorkspace<B>,
        anchors: &[u32],
        drafts: usize,
        limit: usize,
    ) -> Result<()> {
        if self.cfg.kind != DraftKind::DFlash2 {
            return Err(Error::Unsupported("only a DFlash2 proposal is queued".into()));
        }
        let c = &self.cfg;
        let n = states.len();
        let (h, w) = (self.hidden, drafts + 1);
        let rows = n * w;
        if n == 0
            || anchors.len() != n
            || drafts == 0
            || w > c.window
            || rows > dw.block
            || w > dw.stage_rows
        {
            return Err(Error::Shape(format!(
                "dflash2 batch of {n} blocks of {w} (workspace {} rows)",
                dw.block
            )));
        }
        let tw = &target.w;
        let mut ids = vec![c.mask_token; rows];
        for (i, &a) in anchors.iter().enumerate() {
            ids[i * w] = a;
        }
        let positions: Vec<u32> = states.iter().flat_map(|st| (st.end..st.end + w).map(|p| p as u32)).collect();
        let (head, _) = self.proposal_head(target);
        let head = tw.view(head);
        let (qd, kvd) = (c.q_dim(), c.kv_dim());
        let k = drafts;
        // The block forward is one recorded step per batch size and width. Static: positions and
        // every sequence's context rings are staged, so the recording serves whatever sequences
        // the batch holds; block attention spans a full window of grid.
        let key = GRAPH_BLOCK_BATCH
            | w as u64
            | (n as u64) << 8
            | (dw.id.wrapping_mul(97) & 0xffff) << 40
            | GRAPH_STATIC;
        b.graph(key, &mut || {
            b.embed(&ids, &tw.view(&tw.embed), &mut dw.x)?;
            for (li, l) in self.layers.iter().enumerate() {
                // Attention branch.
                self.prepare(b, dw, l.input_norm, conv(&l.attn_conv), rows, w)?;
                b.linear(&dw.prep, &self.view(&l.qkv), &mut dw.qkv, rows)?;
                // q and k normed, v split off (each sequence's rotation below).
                b.norm_rope(
                    &mut self.qkv_parts(l, &dw.qkv, &mut dw.qn, &mut dw.bkn, &mut dw.v, false),
                    NormRopeShape {
                        tokens: rows,
                        rotary_dim: c.head_dim,
                        pos0: 0,
                        theta: c.theta,
                        eps: c.eps,
                    },
                )?;
                // Every sequence's rows at once, rotated at its own positions and attended over its
                // own context.
                let shape = BlockAttnShape {
                    tokens: w,
                    heads: c.heads,
                    kv_heads: c.kv_heads,
                    head_dim: c.head_dim,
                    pos0: 0,
                    ctx_lo: 0,
                    window: c.window,
                    ring: c.window,
                    causal: c.causal,
                };
                if self.ctx_format == KvFormat::F32 && b.serves_attention_block_sessions(shape) {
                    b.graph_branches(2, &mut |i| {
                        let (x, heads) = if i == 0 { (&mut dw.qn, c.heads) } else { (&mut dw.bkn, c.kv_heads) };
                        b.rope_positions(
                            x,
                            &positions,
                            RopePosShape {
                                tokens: rows,
                                heads,
                                head_dim: c.head_dim,
                                rotary_dim: c.head_dim,
                                theta: c.theta,
                                axes: 1,
                                layout: RopeLayout::Interleaved,
                            },
                        )
                    })?;
                    let windows: Vec<_> = states
                        .iter()
                        .map(|st| BlockWindow {
                            k_ctx: &st.k[li],
                            v_ctx: &st.v[li],
                            pos0: st.end,
                            ctx_lo: st.lo,
                        })
                        .collect();
                    b.attention_block_sessions(&dw.qn, &windows, &dw.bkn, &dw.v, &mut dw.attn, shape)?;
                    b.linear(&dw.attn, &self.view(&l.output), &mut dw.z, rows)?;
                    self.finish(b, dw, conv(&l.attn_conv), rows, w)?;
                    self.block_mlp(b, dw, l, rows, w)?;
                    continue;
                }
                for (i, st) in states.iter().enumerate() {
                    // Sequence i's block rows, staged for its rotation and context.
                    let r = i * w;
                    b.copy(&dw.qn, r * qd, &mut dw.sq, 0, w * qd)?;
                    b.copy(&dw.bkn, r * kvd, &mut dw.sk, 0, w * kvd)?;
                    b.copy(&dw.v, r * kvd, &mut dw.sv, 0, w * kvd)?;
                    let rope = |heads| RopeShape {
                        tokens: w,
                        heads,
                        head_dim: c.head_dim,
                        rotary_dim: c.head_dim,
                        pos0: st.end,
                        theta: c.theta,
                    };
                    b.rope(&mut dw.sq, rope(c.heads))?;
                    b.rope(&mut dw.sk, rope(c.kv_heads))?;
                    let (k_ctx, v_ctx) = self.ring_f32(b, st, li, &mut dw.rk, &mut dw.rv)?;
                    b.attention_block(
                        &dw.sq,
                        k_ctx,
                        v_ctx,
                        &dw.sk,
                        &dw.sv,
                        &mut dw.sattn,
                        BlockAttnShape {
                            tokens: w,
                            heads: c.heads,
                            kv_heads: c.kv_heads,
                            head_dim: c.head_dim,
                            pos0: st.end,
                            ctx_lo: st.lo,
                            window: c.window,
                            ring: c.window,
                            causal: c.causal,
                        },
                    )?;
                    b.copy(&dw.sattn, 0, &mut dw.attn, r * qd, w * qd)?;
                }
                b.linear(&dw.attn, &self.view(&l.output), &mut dw.z, rows)?;
                self.finish(b, dw, conv(&l.attn_conv), rows, w)?;
                self.block_mlp(b, dw, l, rows, w)?;
            }
            // Mask columns 1 .. w of every block: final norm, proposal head, unary top-k, selector.
            for i in 0..n {
                b.copy(&dw.x, (i * w + 1) * h, &mut dw.tail, i * k * h, k * h)?;
            }
            let m = n * k;
            b.rms_norm(
                &dw.tail,
                &self.params[self.final_norm],
                &mut dw.hid,
                m,
                h,
                c.eps,
                NormKind::Plain,
            )?;
            b.linear(&dw.hid, &head, &mut dw.logits, m)?;
            b.linear(
                &dw.hid,
                &self.view(selector(&self.hidden_projection)),
                &mut dw.g,
                m,
            )?;
            b.copy(&dw.g, 0, &mut dw.g_host, 0, m * c.rank)
        })?;
        let (rows, len, pick, fetch) = self.proposal_shape(target, n * k, limit);
        dw.queued = b.top_k_queue(&dw.logits, rows, len, pick, fetch, PROPOSAL_TOP_K)?;
        Ok(())
    }

    /// `(rows, row length, limit, k)` of the candidate selection over `m` mask columns.
    fn proposal_shape(&self, target: &Qwen35Text<B>, m: usize, limit: usize) -> (usize, usize, usize, usize) {
        let (head, map) = self.proposal_head(target);
        let nh = target.w.view(head).rows;
        match map {
            Some(_) => (m, nh, nh, self.cfg.top_k + 8),
            None => (m, nh, limit.min(nh), self.cfg.top_k),
        }
    }

    /// The proposals of the `n` blocks last queued by [`Self::propose_queue`] with the same
    /// `drafts` and `limit`.
    pub fn propose_wait(
        &self,
        b: &B,
        target: &Qwen35Text<B>,
        dw: &mut DFlashWorkspace<B>,
        n: usize,
        drafts: usize,
        limit: usize,
    ) -> Result<Vec<BlockCandidates>> {
        let c = &self.cfg;
        let k = drafts;
        let m = n * k;
        let (_, map) = self.proposal_head(target);
        let (rows, len, pick, fetch) = self.proposal_shape(target, m, limit);
        let queued = match std::mem::take(&mut dw.queued) {
            true => b.top_k_wait(rows, pick, fetch, PROPOSAL_TOP_K)?,
            false => None,
        };
        let all = match queued {
            Some(all) => all,
            None => b.top_k(&dw.logits, rows, len, pick, fetch)?,
        };
        let g = host_rows(b, &dw.g_host, m * c.rank)?;
        let mut rows_iter = all.into_iter();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let cands = rows_iter
                .by_ref()
                .take(k)
                .map(|row| {
                    row.into_iter()
                        .map(|(t, v)| (map.map_or(t, |mp| mp[t as usize]), v))
                        .filter(|&(id, _)| (id as usize) < limit)
                        .take(c.top_k)
                        .collect()
                })
                .collect();
            out.push(BlockCandidates {
                cands,
                g: g[i * k * c.rank..(i + 1) * k * c.rank].to_vec(),
            });
        }
        Ok(out)
    }

    /// The MLP branch of layer `l` over `rows` rows in blocks of `w`.
    fn block_mlp(&self, b: &B, dw: &mut DFlashWorkspace<B>, l: &DLayer, rows: usize, w: usize) -> Result<()> {
        let c = &self.cfg;
        self.prepare(b, dw, l.post_norm, conv(&l.mlp_conv), rows, w)?;
        match &l.gate_up {
            Some(f) => {
                b.linear(&dw.prep, &self.view(f), &mut dw.gu, rows)?;
                let (g, u) = (l.gate.row_begin - f.row_begin, l.up.row_begin - f.row_begin);
                b.swiglu(&dw.gu, rows, f.rows, g, u, c.intermediate, &mut dw.mg)?;
            }
            None => {
                b.linear(&dw.prep, &self.view(&l.gate), &mut dw.mg, rows)?;
                b.linear(&dw.prep, &self.view(&l.up), &mut dw.mu, rows)?;
                b.silu_mul(&mut dw.mg, &dw.mu, rows * c.intermediate)?;
            }
        }
        b.linear(&dw.mg, &self.view(&l.down), &mut dw.z, rows)?;
        self.finish(b, dw, conv(&l.mlp_conv), rows, w)
    }

    /// The `norm_rope` parts of a block's fused `q | k | v` rows: q and k per-head plain-normed
    /// (rotated with `rope`) into `qn` and `kn`, v copied into `v`.
    fn qkv_parts<'a, 'y>(
        &'a self,
        l: &'a DLayer,
        qkv: &'a B::Buffer,
        qn: &'y mut B::Buffer,
        kn: &'y mut B::Buffer,
        v: &'y mut B::Buffer,
        rope: bool,
    ) -> [NormRopePart<'a, 'y, B::Buffer>; 3] {
        let c = &self.cfg;
        let (qd, kvd) = (c.q_dim(), c.kv_dim());
        let part = |x_col, norm: Option<usize>, y, heads| NormRopePart {
            x: qkv,
            x_ld: qd + 2 * kvd,
            x_col,
            norm: norm.map(|i| (&self.params[i], NormKind::Plain)),
            y,
            y_offset: 0,
            heads,
            head_dim: c.head_dim,
            rope: rope && norm.is_some(),
        };
        [
            part(0, Some(l.q_norm), qn, c.heads),
            part(qd, Some(l.k_norm), kn, c.kv_heads),
            part(qd + kvd, None, v, c.kv_heads),
        ]
    }

    /// `prep = conv side 0 of plain_rmsnorm(x, norm)` over `w` rows in blocks of `block`, keeping
    /// the side-1 delta in `dw.delta`.
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &self,
        b: &B,
        dw: &mut DFlashWorkspace<B>,
        norm: usize,
        conv: &Conv,
        w: usize,
        block: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        let h = self.hidden;
        b.rms_norm(
            &dw.x,
            &self.params[norm],
            &mut dw.n,
            w,
            h,
            c.eps,
            NormKind::Plain,
        )?;
        b.linear(&dw.n, &self.view(&conv.proj), &mut dw.delta, w)?;
        b.dyn_conv(
            &dw.n,
            &self.params[conv.base],
            &dw.delta,
            &mut dw.prep,
            DynConvShape {
                rows: w,
                channels: h,
                group: c.conv_group,
                side: 0,
                accumulate: false,
                block,
            },
        )
    }

    /// `x += conv side 1 of dw.z` with the delta of the matching `prepare`.
    fn finish(
        &self,
        b: &B,
        dw: &mut DFlashWorkspace<B>,
        conv: &Conv,
        w: usize,
        block: usize,
    ) -> Result<()> {
        b.dyn_conv(
            &dw.z,
            &self.params[conv.base],
            &dw.delta,
            &mut dw.x,
            DynConvShape {
                rows: w,
                channels: self.hidden,
                group: self.cfg.conv_group,
                side: 1,
                accumulate: true,
                block,
            },
        )
    }

    /// The conditional candidate walk: per mask column `i`, scores
    /// `E[c] = u[c] + sum_r pred[prev, r] g_i[r] succ[cand_c, r]` with `prev` the anchor, then each
    /// selected draft. `proposal` turns the column's (id, score) pairs (scores on a logit scale,
    /// in candidate order) and the drafts so far into the distribution to draw from, as (id,
    /// probability) summing to 1: the target sampler's own transforms, so that the proposal
    /// overlaps the target as much as it can (greedy: one entry, the argmax). `uniform` draws in
    /// [0, 1). Returns the drafts and, per draft, the distribution it was drawn from (for
    /// verification).
    #[allow(clippy::type_complexity)]
    pub fn select(
        &self,
        bc: &BlockCandidates,
        anchor: u32,
        proposal: &mut dyn FnMut(&[(u32, f32)], &[u32]) -> Vec<(u32, f32)>,
        uniform: &mut dyn FnMut() -> f32,
    ) -> (Vec<u32>, Vec<Vec<(u32, f32)>>) {
        if let Some(br) = &self.bridge {
            return self.dspine_select(br, bc, anchor, proposal, uniform);
        }
        let r = self.cfg.rank;
        let bf = |v: u16| f32::from_bits(u32::from(v) << 16);
        let mut prev = anchor;
        let (mut drafts, mut qs): (Vec<u32>, Vec<Vec<(u32, f32)>>) = (Vec::new(), Vec::new());
        for (i, cands) in bc.cands.iter().enumerate() {
            if cands.is_empty() {
                break;
            }
            let g = &bc.g[i * r..(i + 1) * r];
            let p = &self.pred[prev as usize * r..][..r];
            let pg: Vec<f32> = p.iter().zip(g).map(|(&a, &b)| bf(a) * b).collect();
            let scored: Vec<(u32, f32)> = cands
                .iter()
                .map(|&(id, u)| {
                    let s = &self.succ[id as usize * r..][..r];
                    (
                        id,
                        u + dot_bf16(&pg, s),
                    )
                })
                .collect();
            let q = proposal(&scored, &drafts);
            if q.is_empty() {
                break;
            }
            let mut pick = q.len() - 1;
            if q.len() > 1 {
                let mut u = uniform();
                for (j, &(_, x)) in q.iter().enumerate() {
                    u -= x;
                    if u <= 0.0 {
                        pick = j;
                        break;
                    }
                }
            }
            prev = q[pick].0;
            drafts.push(prev);
            qs.push(q);
        }
        (drafts, qs)
    }
}
