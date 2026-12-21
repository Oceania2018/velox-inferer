//! The DSpine2 block drafter of Qwen4 (`tencent/Qwen4-35B-A3B-DSpine2-b8`, imported by
//! `velox import-dspine2`): one step proposes the 7 tokens after the anchor (the token the target
//! just chose) from the target's own state after its last committed row:
//!
//! - taps of that row: the mixer inputs of layers 20, 24, 28, 32, 36 and the final hidden row;
//! - the last 3 mixer inputs of the GDN layers 34 and 38 (the readers' convolution boundary);
//! - the attention selection of the QSA layers 23, 27, 31, 35, 39 at that row, whose cached K / V
//!   rows (plus the last 512 positions) the drafter's QSA readers attend to;
//! - the recurrent states of layers 34 and 38, read in place;
//! - the target's token embedding and output head.
//!
//! The taps are captured during every verify (all rows of the window, see [`Cond`]) and the
//! committed row's are kept at commit. The step is greedy and runs on the device end to end (one
//! recorded graph per session); the host reads back the 7 ids.
//!
//! Math follows the reference Triton kernels (Tencent/DSpine `sglang_dspine/qwen4`), computed in
//! f32. Velox's own selection stands in for the reference's 2048 sparse + 512 local positions.

use velox_core::backend::Copy2dShape;
use velox_core::dspine2::{Dsp2Op, Ew, Rows, TAIL_WALK_SCRATCH};
use velox_core::{Backend, Error, KvGatherShape, NormKind, Result, WeightView};
use velox_weights::Artifact;

use super::hf::dspine2::{GDN_INBLOCK, H, HOPS, LAYERS};
use super::weights::Loader;
use super::{Mixer, Qwen35Text, Session, WDesc, GRAPH_STREAMED, VERIFY_MAX};

/// Proposals per step (the anchor is row 0 of the 8-token window).
pub const DRAFTS: usize = 7;
const ROWS: usize = DRAFTS;
/// The bridge reads rows 0..6.
const READ_ROWS: usize = 6;
/// Positions before the anchor always attended to.
const LOCAL: usize = 512;
const SPLITS: usize = 16;
const CORE: usize = 8192;
const CLUSTERS: usize = 1024;
const CAP: usize = 256;
const BRIDGE_COLS: usize = CORE + 2 * CAP;
const CAND: usize = 1024;
const META: usize = 24;
/// Slot of the anchor in `meta`; drafts follow it.
const TOKS: usize = 8;
/// Slots of the drafts' confidences in `meta` (each pick's probability over its candidates).
const CONF: usize = 16;
const EPS: f32 = 1e-6;
/// The routed clusters' rows come over PCIe on small cards: tokens below this probability are
/// left out (1e-3 measured no acceptance loss, -0.9 ms a draft on the laptop).
const CLUSTER_MIN_P: f32 = 1e-3;

/// Target layers whose mixer input is a tap (the last is the final hidden row).
pub const AUX_LI: [usize; 5] = [20, 24, 28, 32, 36];
/// Target GDN layers whose mixer inputs form the readers' boundary rows, and whose states they read.
pub const BND_LI: [usize; 2] = [34, 38];
/// Target QSA layers the draft layers read.
pub const QSA_LI: [usize; 5] = [23, 27, 31, 35, 39];
/// Per draft layer: index into [`BND_LI`] of its GDN reader.
const GDN_SRC: [Option<usize>; LAYERS] = [None, None, Some(0), Some(0), Some(1)];

const GRAPH_DSPINE2: u64 = 11 << 16;

struct Gdn {
    inblock: bool,
    q: WDesc,
    zkv: WDesc,
    ab: Option<WDesc>,
    conv_q: usize,
    conv_k: Option<usize>,
    conv_v: Option<usize>,
    dt_bias: Option<usize>,
    a_neg: Option<usize>,
    norm: usize,
    out: WDesc,
    clsm_base: usize,
    clsm_h_down: WDesc,
    clsm_s_down: WDesc,
    clsm_s_bias: usize,
    clsm_up: WDesc,
}

struct DLayer {
    ctx_inject: WDesc,
    input_norm: usize,
    post_norm: usize,
    attn_base: usize,
    mlp_base: usize,
    attn_cp: WDesc,
    mlp_cp: WDesc,
    q: WDesc,
    kv: WDesc,
    o: WDesc,
    q_norm: usize,
    k_norm: usize,
    q_scale: usize,
    sink: usize,
    oad: WDesc,
    oau: WDesc,
    gate_up: WDesc,
    down: WDesc,
    gdn: Option<Gdn>,
}

struct Hop {
    read_norm: usize,
    read_gate_down: WDesc,
    read_up: WDesc,
    router: WDesc,
    emb_norm: usize,
    state_norm: usize,
    hn: WDesc,
    en: WDesc,
    gate_bias: usize,
    rec_gate: usize,
    write: WDesc,
    steer_out: WDesc,
}

struct Tail {
    h_norm: usize,
    embed_norm: usize,
    lm_norm: usize,
    pfx_norm: usize,
    gate_up: WDesc,
    down: WDesc,
    qkv: WDesc,
    o: WDesc,
}

/// DSpine2 weights (`dspine2/`).
pub struct Dsp2Model<B: Backend> {
    parents: Vec<B::Buffer>,
    params: Vec<B::Buffer>,
    aux_norm: usize,
    aux_down: WDesc,
    aux_up: WDesc,
    mtp_enorm: usize,
    mtp_hnorm: usize,
    mtp_eh: WDesc,
    slot_enorm: usize,
    slot_hnorm: usize,
    slot_down: WDesc,
    slot_up: WDesc,
    slot_embed: usize,
    context_proj: WDesc,
    context_norm: usize,
    fusion_probs: usize,
    layers: Vec<DLayer>,
    final_norm: usize,
    /// Per hop the softmax temperature, then per hop the write scale.
    beta: [f32; HOPS],
    write_scale: [f32; HOPS],
    hops: Vec<Hop>,
    clusters: usize,
    /// Core ids as id bits, `READ_ROWS` copies of `[CORE]` then room for the dynamic ids.
    core_ids: Vec<f32>,
    innov_norm: usize,
    spine_norm: usize,
    innov_down: WDesc,
    innov_up: WDesc,
    tail: Tail,
    /// The core tokens' target embeddings as a bf16 matrix `[H, BRIDGE_COLS]` (transposed; zero
    /// past `CORE`): the hop's expected core embedding is one `linear` of its bridge weights.
    core_t: B::Buffer,
    /// The core tokens' output-head rows, `fp8_e4m3fn_row_bf16` `[CORE, H]`: the hop's core logits
    /// are one `linear`.
    head_core: B::Buffer,
    pub bytes: u64,
}

/// The committed row's taps for the next draft, and the verify window's rows they come from.
pub struct Cond<B: Backend> {
    /// `[aux 0..5 | hidden]` of the last committed row.
    taps: B::Buffer,
    /// Per boundary layer `[3, H]`, oldest first; the last `valid` rows are real.
    ring: [B::Buffer; 2],
    valid: usize,
    /// Per QSA layer the selection row of the last committed row (`sel_len` id bits).
    sel: Vec<B::Buffer>,
    sel_len: usize,
    dense: bool,
    /// The session position a draft may run at (the anchor's cache position), when ready.
    ready: Option<usize>,
    cap_aux: Vec<B::Buffer>,
    cap_bnd: Vec<B::Buffer>,
    cap_sel: Vec<B::Buffer>,
    cap_hidden: B::Buffer,
    cap_dense: bool,
    cap_rows: usize,
    tmp: B::Buffer,
}

/// Activations of one draft step.
pub struct Dsp2Ws<B: Backend> {
    meta: B::Buffer,
    e_a: B::Buffer,
    aux_cat: B::Buffer,
    aux_lat: B::Buffer,
    h_fused: B::Buffer,
    cat2: B::Buffer,
    mtp_delta: B::Buffer,
    si_lat: B::Buffer,
    tail_d: B::Buffer,
    ctx_base: B::Buffer,
    raw5: B::Buffer,
    ctx5: B::Buffer,
    row: B::Buffer,
    row2: B::Buffer,
    ctx_delta: B::Buffer,
    h: B::Buffer,
    hn: B::Buffer,
    hc: B::Buffer,
    hq: B::Buffer,
    hkv: B::Buffer,
    ak: B::Buffer,
    mk: B::Buffer,
    qraw: B::Buffer,
    kvraw: B::Buffer,
    qn: B::Buffer,
    kn: B::Buffer,
    sel: B::Buffer,
    sel_len: usize,
    /// Streamed target K/V: the selected rows gathered into a compact pair, the entries' new
    /// indices, and those replicated per row (allocated on the first streamed step).
    gather: Option<[B::Buffer; 4]>,
    o_pre: B::Buffer,
    lse: B::Buffer,
    part: B::Buffer,
    ao: B::Buffer,
    stats: B::Buffer,
    aoo: B::Buffer,
    oad: B::Buffer,
    oau: B::Buffer,
    gq: B::Buffer,
    gqb: B::Buffer,
    zkv: B::Buffer,
    zkvb: B::Buffer,
    ab: B::Buffer,
    qc: B::Buffer,
    kc: B::Buffer,
    vc: B::Buffer,
    go_o: B::Buffer,
    z: B::Buffer,
    go: B::Buffer,
    slat: B::Buffer,
    lat: B::Buffer,
    dynb: B::Buffer,
    fin: B::Buffer,
    gu: B::Buffer,
    act: B::Buffer,
    mo: B::Buffer,
    hqn: B::Buffer,
    rgd: B::Buffer,
    rv: B::Buffer,
    ru: B::Buffer,
    rl: B::Buffer,
    ids: B::Buffer,
    blog: B::Buffer,
    core_logits: B::Buffer,
    e_pred: B::Buffer,
    e_in: B::Buffer,
    e_n: B::Buffer,
    en: B::Buffer,
    hs_n: B::Buffer,
    hnw: B::Buffer,
    u: B::Buffer,
    u_mod: B::Buffer,
    steer_in: B::Buffer,
    wproj: B::Buffer,
    q_steer: B::Buffer,
    logits: B::Buffer,
    tv: B::Buffer,
    ti: B::Buffer,
    cand: B::Buffer,
    innov: B::Buffer,
    idn: B::Buffer,
    idu: B::Buffer,
    thb: B::Buffer,
    tcat: B::Buffer,
    tgu: B::Buffer,
    tact: B::Buffer,
    tdn: B::Buffer,
    tmn: B::Buffer,
    tqkv: B::Buffer,
    kbuf: B::Buffer,
    vbuf: B::Buffer,
    tao: B::Buffer,
    tpfx: B::Buffer,
    scores: B::Buffer,
    /// [`Dsp2Op::TailWalk`]'s scratch (its barrier zeroed).
    tw: B::Buffer,
}

/// `VELOX_DSPINE2_FUSED=0` keeps the tail walk on its per-step ops even where the backend runs
/// it in one launch (for comparisons).
fn tail_fused() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VELOX_DSPINE2_FUSED").map_or(true, |v| v != "0"))
}

fn bits(v: i32) -> f32 {
    f32::from_bits(v as u32)
}

fn rows<B: Backend>(buf: &B::Buffer, ld: usize, off: usize) -> Rows<'_, B::Buffer> {
    Rows { buf, ld, off }
}

impl<B: Backend> Dsp2Model<B> {
    /// Loads the `dspine2` component of the artifact at `path` for `target`.
    pub fn open(b: &B, path: &str, target: &Qwen35Text<B>) -> Result<Self> {
        let art = Artifact::open(path).map_err(|e| Error::Config(format!("{path}: {e}")))?;
        Self::load(b, &art, target)
    }

    pub fn load(b: &B, art: &Artifact, target: &Qwen35Text<B>) -> Result<Self> {
        if !art.components().contains_key("dspine2") {
            return Err(Error::Config(format!(
                "{}: no dspine2 component",
                art.path.display()
            )));
        }
        let mut l = Loader::new(b, art);
        let p = |s: &str| format!("dspine2/{s}");
        let aux_norm = l.param(&p("aux_norm"), 5 * H)?;
        let aux_down = l.matrix(&p("aux_down"))?;
        let aux_up = l.matrix(&p("aux_up"))?;
        let mtp_enorm = l.param(&p("mtp_enorm"), H)?;
        let mtp_hnorm = l.param(&p("mtp_hnorm"), H)?;
        let mtp_eh = l.matrix(&p("mtp_eh"))?;
        let slot_enorm = l.param(&p("slot_enorm"), H)?;
        let slot_hnorm = l.param(&p("slot_hnorm"), H)?;
        let slot_down = l.matrix(&p("slot_down"))?;
        let slot_up = l.matrix(&p("slot_up"))?;
        let slot_embed = l.param(&p("slot_embed"), READ_ROWS * H)?;
        let context_proj = l.matrix(&p("context_proj"))?;
        let context_norm = l.param(&p("context_norm"), H)?;
        let fusion_probs = l.param(&p("fusion_probs"), 30)?;
        let mut layers = Vec::with_capacity(LAYERS);
        for (li, inblock) in GDN_INBLOCK.iter().enumerate() {
            let o = |s: &str| p(&format!("layers/{li}/{s}"));
            let gdn = match inblock {
                None => None,
                Some(ib) => Some(Gdn {
                    inblock: *ib,
                    q: l.matrix(&o("gdn_q"))?,
                    zkv: l.matrix(&o("gdn_zkv"))?,
                    ab: if *ib {
                        Some(l.matrix(&o("gdn_ab"))?)
                    } else {
                        None
                    },
                    conv_q: l.param(&o("gdn_conv_q"), H * 4)?,
                    conv_k: if *ib {
                        Some(l.param(&o("gdn_conv_k"), H * 4)?)
                    } else {
                        None
                    },
                    conv_v: if *ib {
                        Some(l.param(&o("gdn_conv_v"), 2 * H * 4)?)
                    } else {
                        None
                    },
                    dt_bias: if *ib {
                        Some(l.param(&o("gdn_dt_bias"), 32)?)
                    } else {
                        None
                    },
                    a_neg: if *ib {
                        Some(l.param(&o("gdn_a_neg"), 32)?)
                    } else {
                        None
                    },
                    norm: l.param(&o("gdn_norm"), 128)?,
                    out: l.matrix(&o("gdn_out"))?,
                    clsm_base: l.param(&o("clsm_base"), H)?,
                    clsm_h_down: l.matrix(&o("clsm_h_down"))?,
                    clsm_s_down: l.matrix(&o("clsm_s_down"))?,
                    clsm_s_bias: l.param(&o("clsm_s_bias"), 128)?,
                    clsm_up: l.matrix(&o("clsm_up"))?,
                }),
            };
            layers.push(DLayer {
                ctx_inject: l.matrix(&o("ctx_inject"))?,
                input_norm: l.param(&o("input_norm"), H)?,
                post_norm: l.param(&o("post_norm"), H)?,
                attn_base: l.param(&o("attn_base"), 4 * H)?,
                mlp_base: l.param(&o("mlp_base"), 4 * H)?,
                attn_cp: l.matrix(&o("attn_cp"))?,
                mlp_cp: l.matrix(&o("mlp_cp"))?,
                q: l.matrix(&o("q"))?,
                kv: l.matrix(&o("kv"))?,
                o: l.matrix(&o("o"))?,
                q_norm: l.param(&o("q_norm"), 256)?,
                k_norm: l.param(&o("k_norm"), 256)?,
                q_scale: l.param(&o("q_scale"), 16 * 256)?,
                sink: l.param(&o("sink"), 16)?,
                oad: l.matrix(&o("o_adapt_down"))?,
                oau: l.matrix(&o("o_adapt_up"))?,
                gate_up: l.matrix(&o("gate_up"))?,
                down: l.matrix(&o("down"))?,
                gdn,
            });
        }
        let final_norm = l.param(&p("final_norm"), H)?;
        let scalars = l.host_param(&p("bridge/scalars"), 2 * HOPS)?;
        let mut beta = [0f32; HOPS];
        let mut write_scale = [0f32; HOPS];
        beta.copy_from_slice(&scalars[..HOPS]);
        write_scale.copy_from_slice(&scalars[HOPS..]);
        let mut hops = Vec::with_capacity(HOPS);
        for hop in 0..HOPS {
            let o = |s: &str| p(&format!("bridge/{hop}/{s}"));
            hops.push(Hop {
                read_norm: l.param(&o("read_norm"), H)?,
                read_gate_down: l.matrix(&o("read_gate_down"))?,
                read_up: l.matrix(&o("read_up"))?,
                router: l.matrix(&o("router"))?,
                emb_norm: l.param(&o("emb_norm"), H)?,
                state_norm: l.param(&o("state_norm"), H)?,
                hn: l.matrix(&o("hn"))?,
                en: l.matrix(&o("en"))?,
                gate_bias: l.param(&o("gate_bias"), 512)?,
                rec_gate: l.param(&o("rec_gate"), 512)?,
                write: l.matrix(&o("write"))?,
                steer_out: l.matrix(&o("steer_out"))?,
            });
        }
        let core = l.host_param(&p("bridge/core_ids"), CORE)?;
        let mut core_ids = vec![bits(-1); READ_ROWS * BRIDGE_COLS];
        for r in 0..READ_ROWS {
            for (i, &id) in core.iter().enumerate() {
                core_ids[r * BRIDGE_COLS + i] = bits(id as i32);
            }
        }
        let clusters = l.param(&p("bridge/clusters"), CLUSTERS * CAP)?;
        let innov_norm = l.param(&p("bridge/innov_norm"), H)?;
        let spine_norm = l.param(&p("bridge/spine_norm"), 512)?;
        let innov_down = l.matrix(&p("bridge/innov_down"))?;
        let innov_up = l.matrix(&p("bridge/innov_up"))?;
        let tail = Tail {
            h_norm: l.param(&p("tail/h_norm"), H)?,
            embed_norm: l.param(&p("tail/embed_norm"), H)?,
            lm_norm: l.param(&p("tail/lm_norm"), H)?,
            pfx_norm: l.param(&p("tail/pfx_norm"), H)?,
            gate_up: l.matrix(&p("tail/gate_up"))?,
            down: l.matrix(&p("tail/down"))?,
            qkv: l.matrix(&p("tail/qkv"))?,
            o: l.matrix(&p("tail/o"))?,
        };
        let (parents, params, bytes) = l.finish();
        let core: Vec<u32> = core_ids[..CORE].iter().map(|v| v.to_bits()).collect();
        let core_t = core_matrix(b, &core, target)?;
        let head_core = head_rows(b, &core, target)?;
        let bytes = bytes + (H * BRIDGE_COLS * 2 + CORE * H + 2 * CORE) as u64;
        Ok(Dsp2Model {
            parents,
            params,
            aux_norm,
            aux_down,
            aux_up,
            mtp_enorm,
            mtp_hnorm,
            mtp_eh,
            slot_enorm,
            slot_hnorm,
            slot_down,
            slot_up,
            slot_embed,
            context_proj,
            context_norm,
            fusion_probs,
            layers,
            final_norm,
            beta,
            write_scale,
            hops,
            clusters,
            core_ids,
            innov_norm,
            spine_norm,
            innov_down,
            innov_up,
            tail,
            core_t,
            head_core,
            bytes,
        })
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

    fn p(&self, i: usize) -> &B::Buffer {
        &self.params[i]
    }

    fn lin(&self, b: &B, x: &B::Buffer, w: &WDesc, y: &mut B::Buffer, m: usize) -> Result<()> {
        b.linear(x, &self.view(w), y, m)
    }

    pub fn workspace(&self, b: &B, target: &Qwen35Text<B>) -> Result<Dsp2Ws<B>> {
        let q = target.q4();
        let sel_len = q.qsa.budget + q.qsa.ratio - 1 + LOCAL;
        let vocab = target.cfg.vocab;
        let tiles = vocab.div_ceil(1024);
        let a = |n: usize| b.alloc(n);
        let ids = b.upload(&self.core_ids)?;
        Ok(Dsp2Ws {
            meta: a(META)?,
            e_a: a(H)?,
            aux_cat: a(5 * H)?,
            aux_lat: a(512)?,
            h_fused: a(H)?,
            cat2: a(2 * H)?,
            mtp_delta: a(H)?,
            si_lat: a(READ_ROWS * 512)?,
            tail_d: a(READ_ROWS * READ_ROWS * H)?,
            ctx_base: a(H)?,
            raw5: a(5 * H)?,
            ctx5: a(5 * H)?,
            row: a(H)?,
            row2: a(H)?,
            ctx_delta: a(5 * H)?,
            h: a(ROWS * H)?,
            hn: a(ROWS * H)?,
            hc: a(ROWS * H)?,
            hq: a(ROWS * H)?,
            hkv: a(ROWS * H)?,
            ak: a(ROWS * 512)?,
            mk: a(ROWS * 512)?,
            qraw: a(ROWS * 8192)?,
            kvraw: a(ROWS * 1024)?,
            qn: a(ROWS * 16 * 256)?,
            kn: a(ROWS * 2 * 256)?,
            sel: a(ROWS * sel_len)?,
            sel_len,
            gather: None,
            o_pre: a(ROWS * 16 * 256)?,
            lse: a(ROWS * 16)?,
            part: a(ROWS * 16 * SPLITS * 258)?,
            ao: a(ROWS * 4096)?,
            stats: a(ROWS * 32)?,
            aoo: a(ROWS * H)?,
            oad: a(ROWS * 256)?,
            oau: a(ROWS * H)?,
            gq: a(ROWS * H)?,
            gqb: a(3 * H)?,
            zkv: a(ROWS * 10240)?,
            zkvb: a(3 * 10240)?,
            ab: a(ROWS * 64)?,
            qc: a(ROWS * H)?,
            kc: a(ROWS * H)?,
            vc: a(ROWS * 4096)?,
            go_o: a(ROWS * 4096)?,
            z: a(ROWS * 4096)?,
            go: a(ROWS * H)?,
            slat: a(ROWS * 128)?,
            lat: a(ROWS * 128)?,
            dynb: a(ROWS * H)?,
            fin: a(ROWS * H)?,
            gu: a(ROWS * 12288)?,
            act: a(ROWS * 6144)?,
            mo: a(ROWS * H)?,
            hqn: a(READ_ROWS * H)?,
            rgd: a(READ_ROWS * 768)?,
            rv: a(READ_ROWS * 384)?,
            ru: a(READ_ROWS * H)?,
            rl: a(READ_ROWS * CLUSTERS)?,
            ids,
            blog: a(READ_ROWS * BRIDGE_COLS)?,
            core_logits: a(READ_ROWS * CORE)?,
            e_pred: a(READ_ROWS * H)?,
            e_in: a(ROWS * H)?,
            e_n: a(ROWS * H)?,
            en: a(ROWS * 2560)?,
            hs_n: a(ROWS * H)?,
            hnw: a(ROWS * 1536)?,
            u: a(ROWS * 512)?,
            u_mod: a(ROWS * 512)?,
            steer_in: a(ROWS * 1024)?,
            wproj: a(ROWS * H)?,
            q_steer: a(ROWS * H)?,
            logits: a(ROWS * vocab)?,
            tv: a(ROWS * tiles * 8)?,
            ti: a(ROWS * tiles * 8)?,
            cand: a(ROWS * CAND)?,
            innov: a(H + 512)?,
            idn: a(384)?,
            idu: a(H)?,
            thb: a(H)?,
            tcat: a(3 * H)?,
            tgu: a(4096)?,
            tact: a(2048)?,
            tdn: a(H)?,
            tmn: a(H)?,
            tqkv: a(3 * H)?,
            kbuf: a(ROWS * H)?,
            vbuf: a(ROWS * H)?,
            tao: a(H)?,
            tpfx: a(H)?,
            scores: a(CAND)?,
            tw: b.upload(&vec![0f32; TAIL_WALK_SCRATCH])?,
        })
    }

    /// The 7 drafts after `anchor` when the session's taps are those of its last row, else none.
    pub fn draft(
        &self,
        b: &B,
        target: &Qwen35Text<B>,
        s: &Session<B>,
        ws: &mut Dsp2Ws<B>,
        anchor: u32,
    ) -> Result<Vec<u32>> {
        if !self.launch(b, target, s, ws, anchor)? {
            return Ok(Vec::new());
        }
        Ok(self.read(b, ws)?.0)
    }

    /// Queues the drafting of [`Self::draft`] without reading it back ([`Self::read`]); false
    /// when there is nothing to draft. Sessions' drafts touch only their own state and `ws`, and
    /// each records under a scratch lane of its own (by session id), so several may run in one
    /// [`Backend::graph_group`].
    pub fn launch(
        &self,
        b: &B,
        target: &Qwen35Text<B>,
        s: &Session<B>,
        ws: &mut Dsp2Ws<B>,
        anchor: u32,
    ) -> Result<bool> {
        let Some(c) = s.dsp2.as_deref() else {
            return Ok(false);
        };
        if c.ready != Some(s.pos) || s.pos == 0 {
            return Ok(false);
        }
        let mut meta = [0f32; META];
        meta[0] = bits((s.pos as i64 + s.rope_delta) as i32);
        meta[1] = bits(s.pos as i32);
        meta[2] = bits(c.valid as i32);
        meta[3] = bits(i32::from(c.dense));
        meta[TOKS] = f32::from_bits(anchor);
        // Static: every value that changes between steps comes through `meta` (staged by
        // `write_at`); the caches and states bound are the session's own (its id is in the key).
        let mut key = velox_core::GRAPH_STATIC | GRAPH_DSPINE2 | (s.id & 0xffff) << 40;
        if s.kv_streamed() {
            // The prefix read gathers host rows: a path of its own.
            key |= GRAPH_STREAMED;
        }
        // Lanes 1..16 by session id (lane 0 is everything else's): sessions are few and their ids
        // small, so the drafts of one group get distinct lanes.
        b.scratch_lane(1 + (s.id as usize) % 15);
        let r = b.graph(key, &mut || {
            b.write_at(&mut ws.meta, 0, &meta)?;
            self.step(b, target, s, c, ws)
        });
        b.scratch_lane(0);
        r?;
        Ok(true)
    }

    /// The drafts [`Self::launch`] queued, with each one's confidence (its pick's probability
    /// over the step's candidates).
    pub fn read(&self, b: &B, ws: &Dsp2Ws<B>) -> Result<(Vec<u32>, Vec<f32>)> {
        let mut out = vec![0f32; META];
        b.download(&ws.meta, &mut out)?;
        let drafts = out[TOKS + 1..TOKS + 1 + DRAFTS]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        Ok((drafts, out[CONF..CONF + DRAFTS].to_vec()))
    }

    #[allow(clippy::too_many_lines)]
    fn step(
        &self,
        b: &B,
        target: &Qwen35Text<B>,
        s: &Session<B>,
        c: &Cond<B>,
        ws: &mut Dsp2Ws<B>,
    ) -> Result<()> {
        let tw = &target.w;
        let embed = tw.view(&tw.embed);
        let head = tw.view(&tw.head);
        let vocab = target.cfg.vocab;
        let ops = |op: Dsp2Op<'_, B::Buffer>| b.dspine2(op);
        let rms = |x: Rows<'_, B::Buffer>,
                   w: &B::Buffer,
                   out: &mut B::Buffer,
                   out_off: usize,
                   n: usize,
                   dim: usize| {
            b.dspine2(Dsp2Op::RmsRows {
                x,
                w,
                out,
                out_ld: dim,
                out_off,
                rows: n,
                dim,
                eps: EPS,
            })
        };
        let r = ROWS;

        // ---- entry ----
        b.embed_from(&ws.meta, TOKS, 1, &embed, &mut ws.e_a)?;
        b.rms_norm_groups(
            &c.taps,
            self.p(self.aux_norm),
            &mut ws.aux_cat,
            1,
            5,
            H,
            EPS,
        )?;
        self.lin(b, &ws.aux_cat, &self.aux_down, &mut ws.aux_lat, 1)?;
        b.silu(&mut ws.aux_lat, 512)?;
        self.lin(b, &ws.aux_lat, &self.aux_up, &mut ws.row, 1)?;
        b.copy(&c.taps, 5 * H, &mut ws.h_fused, 0, H)?;
        b.add(&mut ws.h_fused, &ws.row, H)?;
        // Single rows written at an offset: `out_ld` is irrelevant for one row.
        let rms1 = |x: &B::Buffer, w: &B::Buffer, out: &mut B::Buffer, off: usize| {
            b.dspine2(Dsp2Op::RmsRows {
                x: Rows {
                    buf: x,
                    ld: H,
                    off: 0,
                },
                w,
                out,
                out_ld: 0,
                out_off: off,
                rows: 1,
                dim: H,
                eps: EPS,
            })
        };
        rms1(&ws.e_a, self.p(self.mtp_enorm), &mut ws.cat2, 0)?;
        rms1(&ws.h_fused, self.p(self.mtp_hnorm), &mut ws.cat2, H)?;
        self.lin(b, &ws.cat2, &self.mtp_eh, &mut ws.mtp_delta, 1)?;
        rms1(&ws.e_a, self.p(self.slot_enorm), &mut ws.cat2, 0)?;
        rms1(&ws.h_fused, self.p(self.slot_hnorm), &mut ws.cat2, H)?;
        self.lin(b, &ws.cat2, &self.slot_down, &mut ws.si_lat, 1)?;
        b.silu(&mut ws.si_lat, READ_ROWS * 512)?;
        self.lin(b, &ws.si_lat, &self.slot_up, &mut ws.tail_d, READ_ROWS)?;
        self.lin(b, &c.taps, &self.context_proj, &mut ws.ctx_base, 1)?;
        ops(Dsp2Op::MixRows {
            taps: &c.taps,
            probs: self.p(self.fusion_probs),
            base: &ws.ctx_base,
            out: &mut ws.raw5,
            out_rows: 5,
            in_rows: 6,
            cols: H,
        })?;
        rms(
            rows::<B>(&ws.raw5, H, 0),
            self.p(self.context_norm),
            &mut ws.ctx5,
            0,
            5,
            H,
        )?;
        for (li, l) in self.layers.iter().enumerate() {
            b.copy(&ws.ctx5, li * H, &mut ws.row, 0, H)?;
            self.lin(b, &ws.row, &l.ctx_inject, &mut ws.row2, 1)?;
            b.copy(&ws.row2, 0, &mut ws.ctx_delta, li * H, H)?;
        }
        b.copy(&ws.e_a, 0, &mut ws.h, 0, H)?;
        b.add(&mut ws.h, &ws.mtp_delta, H)?;
        ops(Dsp2Op::SlotInit {
            e: &ws.e_a,
            embed: self.p(self.slot_embed),
            tail: &ws.tail_d,
            tail_ld: READ_ROWS * H,
            h: &mut ws.h,
            slots: READ_ROWS,
            cols: H,
        })?;
        ops(Dsp2Op::Ew {
            op: Ew::AddRow,
            x: &mut ws.h,
            y: &ws.ctx_delta,
            z: None,
            bias: None,
            alpha: 0.0,
            n: r * H,
            cols: H,
            off: 0,
        })?;
        rms(
            rows::<B>(&ws.h, H, 0),
            self.p(self.layers[0].input_norm),
            &mut ws.hn,
            0,
            r,
            H,
        )?;

        // Target caches and states the readers use.
        let (mut attn, mut gdn) = (Vec::new(), Vec::new());
        let (mut ai, mut gi) = (0, 0);
        for (li, l) in target.w.layers.iter().enumerate() {
            match &l.mixer {
                Mixer::Gdn { .. } => {
                    if BND_LI.contains(&li) {
                        gdn.push(gi);
                    }
                    gi += 1;
                }
                Mixer::Attention { .. } => {
                    if QSA_LI.contains(&li) {
                        attn.push(ai);
                    }
                    ai += 1;
                }
            }
        }

        let mut steer = false;
        for (li, l) in self.layers.iter().enumerate() {
            // ---- attention: conv prep, QSA reader, o_adapt, CLSM GDN reader ----
            self.lin(b, &ws.hn, &l.attn_cp, &mut ws.ak, r)?;
            ops(Dsp2Op::Conv2 {
                x: rows::<B>(&ws.hn, H, 0),
                k: &ws.ak,
                k_ld: 512,
                off0: 0,
                off1: 128,
                base: self.p(l.attn_base),
                b0: 0,
                b1: H,
                out: &mut ws.hc,
                rows: r,
                dim: H,
            })?;
            if steer {
                b.copy(&ws.hc, 0, &mut ws.hq, 0, r * H)?;
                b.add(&mut ws.hq, &ws.q_steer, r * H)?;
                b.copy(&ws.hc, 0, &mut ws.hkv, 0, r * H)?;
                ops(Dsp2Op::Ew {
                    op: Ew::Axpy,
                    x: &mut ws.hkv,
                    y: &ws.q_steer,
                    z: None,
                    bias: None,
                    alpha: 0.5,
                    n: r * H,
                    cols: H,
                    off: 0,
                })?;
                self.lin(b, &ws.hq, &l.q, &mut ws.qraw, r)?;
                self.lin(b, &ws.hkv, &l.kv, &mut ws.kvraw, r)?;
            } else {
                self.lin(b, &ws.hc, &l.q, &mut ws.qraw, r)?;
                self.lin(b, &ws.hc, &l.kv, &mut ws.kvraw, r)?;
            }
            ops(Dsp2Op::HeadPrep {
                x: rows::<B>(&ws.qraw, 8192, 0),
                stride: 512,
                w: self.p(l.q_norm),
                scale: Some(self.p(l.q_scale)),
                out: &mut ws.qn,
                rows: r,
                heads: 16,
                hd: 256,
                rot: 64,
                theta: 1e7,
                eps: EPS,
                meta: &ws.meta,
            })?;
            ops(Dsp2Op::HeadPrep {
                x: rows::<B>(&ws.kvraw, 1024, 0),
                stride: 256,
                w: self.p(l.k_norm),
                scale: None,
                out: &mut ws.kn,
                rows: r,
                heads: 2,
                hd: 256,
                rot: 64,
                theta: 1e7,
                eps: EPS,
                meta: &ws.meta,
            })?;
            ops(Dsp2Op::BuildSel {
                sel: &c.sel[li],
                sel_len: c.sel_len,
                meta: &ws.meta,
                out: &mut ws.sel,
                len: ws.sel_len,
                rows: r,
                local: LOCAL,
            })?;
            let (mut kc, mut vc) = (&s.kv[attn[li]].0, &s.kv[attn[li]].1);
            let mut sel = &ws.sel;
            if let Some(st) = s.stream().filter(|_| s.kv_streamed()) {
                // Rows below the split live in host memory (the device range holds staging): one
                // gather (every row reads the same positions), its indices copied to each row.
                let len = ws.sel_len;
                if ws.gather.is_none() {
                    ws.gather = Some([
                        b.alloc(len * s.kv_row)?,
                        b.alloc(len * s.kv_row)?,
                        b.alloc(len)?,
                        b.alloc(ROWS * len)?,
                    ]);
                }
                let (fk, fv) = &st.far[attn[li]];
                let [kg, vg, sg, sr] = ws.gather.as_mut().expect("allocated above");
                let shape = KvGatherShape {
                    tokens: 1,
                    sel_len: len,
                    row_slots: s.kv_row,
                    rows: s.capacity,
                    split: st.split,
                };
                b.kv_gather(kc, vc, fk, fv, &ws.sel, kg, vg, sg, shape)?;
                for row in 0..r {
                    b.copy(sg, 0, sr, row * len, len)?;
                }
                (kc, vc, sel) = (&*kg, &*vg, &*sr);
            }
            ops(Dsp2Op::Prefix {
                q: &ws.qn,
                k: kc,
                v: vc,
                sel,
                sel_len: ws.sel_len,
                out: &mut ws.o_pre,
                lse: &mut ws.lse,
                part: &mut ws.part,
                splits: SPLITS,
                rows: r,
                heads: 16,
                kv_heads: 2,
                hd: 256,
                kv: s.kv_format,
            })?;
            ops(Dsp2Op::QsaCombine {
                q: &ws.qn,
                kn: &ws.kn,
                v: rows::<B>(&ws.kvraw, 1024, 512),
                gate: rows::<B>(&ws.qraw, 8192, 256),
                gate_stride: 512,
                o_pre: &ws.o_pre,
                lse_pre: &ws.lse,
                sink: self.p(l.sink),
                ao: &mut ws.ao,
                stats: &mut ws.stats,
                rows: r,
                heads: 16,
                kv_heads: 2,
                hd: 256,
                scale: 1.0 / 16.0,
            })?;
            self.lin(b, &ws.ao, &l.o, &mut ws.aoo, r)?;
            self.lin(b, &ws.aoo, &l.oad, &mut ws.oad, r)?;
            b.silu(&mut ws.oad, r * 256)?;
            self.lin(b, &ws.oad, &l.oau, &mut ws.oau, r)?;
            b.add(&mut ws.aoo, &ws.oau, r * H)?;
            if let (Some(g), Some(src)) = (&l.gdn, GDN_SRC[li]) {
                let ring = &c.ring[src];
                let state = &s.ssm[gdn[src]];
                let qin = if steer { &ws.hq } else { &ws.hc };
                self.lin(b, qin, &g.q, &mut ws.gq, r)?;
                self.lin(b, ring, &g.q, &mut ws.gqb, 3)?;
                self.lin(b, &ws.hc, &g.zkv, &mut ws.zkv, r)?;
                let zld = g.zkv.rows;
                ops(Dsp2Op::GdnConv {
                    cur: rows::<B>(&ws.gq, H, 0),
                    bnd: rows::<B>(&ws.gqb, H, 0),
                    w: self.p(g.conv_q),
                    meta: &ws.meta,
                    out: &mut ws.qc,
                    rows: r,
                    channels: H,
                    group: 128,
                    l2: true,
                })?;
                let scale = 1.0 / (128f32).sqrt();
                if g.inblock {
                    self.lin(b, ring, &g.zkv, &mut ws.zkvb, 3)?;
                    ops(Dsp2Op::GdnConv {
                        cur: rows::<B>(&ws.zkv, zld, 4096),
                        bnd: rows::<B>(&ws.zkvb, zld, 4096),
                        w: self.p(g.conv_k.expect("in-block")),
                        meta: &ws.meta,
                        out: &mut ws.kc,
                        rows: r,
                        channels: H,
                        group: 128,
                        l2: true,
                    })?;
                    ops(Dsp2Op::GdnConv {
                        cur: rows::<B>(&ws.zkv, zld, 4096 + H),
                        bnd: rows::<B>(&ws.zkvb, zld, 4096 + H),
                        w: self.p(g.conv_v.expect("in-block")),
                        meta: &ws.meta,
                        out: &mut ws.vc,
                        rows: r,
                        channels: 2 * H,
                        group: 128,
                        l2: false,
                    })?;
                    self.lin(b, &ws.hc, g.ab.as_ref().expect("in-block"), &mut ws.ab, r)?;
                    ops(Dsp2Op::GdnRead {
                        state,
                        q: &ws.qc,
                        k: Some(&ws.kc),
                        v: Some(&ws.vc),
                        ab: Some(&ws.ab),
                        a_neg: g.a_neg.map(|i| self.p(i)),
                        dt_bias: g.dt_bias.map(|i| self.p(i)),
                        out: &mut ws.go_o,
                        rows: r,
                        vheads: 32,
                        kheads: 16,
                        scale,
                    })?;
                } else {
                    ops(Dsp2Op::GdnRead {
                        state,
                        q: &ws.qc,
                        k: None,
                        v: None,
                        ab: None,
                        a_neg: None,
                        dt_bias: None,
                        out: &mut ws.go_o,
                        rows: r,
                        vheads: 32,
                        kheads: 16,
                        scale,
                    })?;
                }
                b.copy2d(
                    &ws.zkv,
                    &mut ws.z,
                    Copy2dShape {
                        rows: r,
                        cols: 4096,
                        src_offset: 0,
                        src_stride: zld,
                        dst_offset: 0,
                        dst_stride: 4096,
                    },
                )?;
                b.rms_norm_sigmoid_gated(
                    &ws.go_o,
                    self.p(g.norm),
                    &mut ws.z,
                    r * 32,
                    128,
                    EPS,
                    NormKind::Plain,
                )?;
                self.lin(b, &ws.z, &g.out, &mut ws.go, r)?;
                self.lin(b, &ws.stats, &g.clsm_s_down, &mut ws.slat, r)?;
                self.lin(b, &ws.hc, &g.clsm_h_down, &mut ws.lat, r)?;
                ops(Dsp2Op::Ew {
                    op: Ew::SiluAdd,
                    x: &mut ws.lat,
                    y: &ws.slat,
                    z: None,
                    bias: Some(self.p(g.clsm_s_bias)),
                    alpha: 0.0,
                    n: r * 128,
                    cols: 128,
                    off: 0,
                })?;
                self.lin(b, &ws.lat, &g.clsm_up, &mut ws.dynb, r)?;
                ops(Dsp2Op::Ew {
                    op: Ew::GateMix,
                    x: &mut ws.aoo,
                    y: &ws.go,
                    z: Some(&ws.dynb),
                    bias: Some(self.p(g.clsm_base)),
                    alpha: 0.0,
                    n: r * H,
                    cols: H,
                    off: 0,
                })?;
            }
            ops(Dsp2Op::Conv2 {
                x: rows::<B>(&ws.aoo, H, 0),
                k: &ws.ak,
                k_ld: 512,
                off0: 256,
                off1: 384,
                base: self.p(l.attn_base),
                b0: 2 * H,
                b1: 3 * H,
                out: &mut ws.fin,
                rows: r,
                dim: H,
            })?;
            b.add(&mut ws.h, &ws.fin, r * H)?;
            rms(
                rows::<B>(&ws.h, H, 0),
                self.p(l.post_norm),
                &mut ws.hn,
                0,
                r,
                H,
            )?;

            // ---- MLP ----
            self.lin(b, &ws.hn, &l.mlp_cp, &mut ws.mk, r)?;
            ops(Dsp2Op::Conv2 {
                x: rows::<B>(&ws.hn, H, 0),
                k: &ws.mk,
                k_ld: 512,
                off0: 0,
                off1: 128,
                base: self.p(l.mlp_base),
                b0: 0,
                b1: H,
                out: &mut ws.hc,
                rows: r,
                dim: H,
            })?;
            self.lin(b, &ws.hc, &l.gate_up, &mut ws.gu, r)?;
            b.swiglu(&ws.gu, r, 12288, 0, 6144, 6144, &mut ws.act)?;
            self.lin(b, &ws.act, &l.down, &mut ws.mo, r)?;
            ops(Dsp2Op::Conv2 {
                x: rows::<B>(&ws.mo, H, 0),
                k: &ws.mk,
                k_ld: 512,
                off0: 256,
                off1: 384,
                base: self.p(l.mlp_base),
                b0: 2 * H,
                b1: 3 * H,
                out: &mut ws.fin,
                rows: r,
                dim: H,
            })?;
            b.add(&mut ws.h, &ws.fin, r * H)?;

            if li + 1 < LAYERS {
                self.hop(b, &embed, &head, li, ws)?;
                steer = true;
            } else {
                rms(
                    rows::<B>(&ws.h, H, 0),
                    self.p(self.final_norm),
                    &mut ws.hn,
                    0,
                    r,
                    H,
                )?;
            }
        }

        // ---- pass 1: candidates per row from the full head ----
        b.linear(&ws.hn, &head, &mut ws.logits, r)?;
        ops(Dsp2Op::CandTopk {
            logits: &ws.logits,
            rows: r,
            vocab,
            tv: &mut ws.tv,
            ti: &mut ws.ti,
            cand: &mut ws.cand,
            k: CAND,
        })?;

        // ---- tail walk ----
        let t = &self.tail;
        if tail_fused() {
            let fused = ops(Dsp2Op::TailWalk {
                embed,
                head,
                meta: &mut ws.meta,
                tok: TOKS,
                conf: CONF,
                e_in: &ws.e_in,
                u: &ws.u,
                hn: &ws.hn,
                cand: &ws.cand,
                n_cand: CAND,
                w_embed: self.p(t.embed_norm),
                w_lm: self.p(t.lm_norm),
                w_innov: self.p(self.innov_norm),
                w_spine: self.p(self.spine_norm),
                w_h: self.p(t.h_norm),
                w_pfx: self.p(t.pfx_norm),
                innov_down: self.view(&self.innov_down),
                innov_up: self.view(&self.innov_up),
                gate_up: self.view(&t.gate_up),
                down: self.view(&t.down),
                qkv: self.view(&t.qkv),
                o: self.view(&t.o),
                kb: &mut ws.kbuf,
                vb: &mut ws.vbuf,
                scratch: &mut ws.tw,
                steps: r,
                dim: H,
                spine: 512,
                heads: 16,
                eps: EPS,
            });
            match fused {
                Err(Error::Unsupported(_)) => {}
                r => return r,
            }
        }
        for st in 0..r {
            ops(Dsp2Op::TailPrep {
                embed,
                head,
                meta: &ws.meta,
                tok: TOKS + st,
                e_in: rows::<B>(&ws.e_in, H, st * H),
                u: rows::<B>(&ws.u, 512, st * 512),
                w_embed: self.p(t.embed_norm),
                w_lm: self.p(t.lm_norm),
                w_innov: self.p(self.innov_norm),
                w_spine: self.p(self.spine_norm),
                tcat: &mut ws.tcat,
                innov: &mut ws.innov,
                dim: H,
                spine: 512,
                eps: EPS,
            })?;
            self.lin(b, &ws.innov, &self.innov_down, &mut ws.idn, 1)?;
            b.silu(&mut ws.idn, 384)?;
            self.lin(b, &ws.idn, &self.innov_up, &mut ws.idu, 1)?;
            ops(Dsp2Op::AddRms {
                acc: &mut ws.thb,
                base: Some(rows::<B>(&ws.hn, H, st * H)),
                x: &ws.idu,
                w: self.p(t.h_norm),
                out: &mut ws.tcat,
                out_ld: 0,
                out_off: 0,
                rows: 1,
                dim: H,
                eps: EPS,
            })?;
            self.lin(b, &ws.tcat, &t.gate_up, &mut ws.tgu, 1)?;
            b.swiglu(&ws.tgu, 1, 4096, 0, 2048, 2048, &mut ws.tact)?;
            self.lin(b, &ws.tact, &t.down, &mut ws.tdn, 1)?;
            ops(Dsp2Op::AddRms {
                acc: &mut ws.thb,
                base: None,
                x: &ws.tdn,
                w: self.p(t.pfx_norm),
                out: &mut ws.tmn,
                out_ld: 0,
                out_off: 0,
                rows: 1,
                dim: H,
                eps: EPS,
            })?;
            self.lin(b, &ws.tmn, &t.qkv, &mut ws.tqkv, 1)?;
            ops(Dsp2Op::TailAttn {
                q: &ws.tqkv,
                kb: &mut ws.kbuf,
                vb: &mut ws.vbuf,
                out: &mut ws.tao,
                step: st,
                heads: 16,
            })?;
            self.lin(b, &ws.tao, &t.o, &mut ws.tpfx, 1)?;
            b.add(&mut ws.thb, &ws.tpfx, H)?;
            ops(Dsp2Op::GatherDot {
                table: head,
                ids: rows::<B>(&ws.cand, CAND, st * CAND),
                x: rows::<B>(&ws.thb, H, 0),
                out: &mut ws.scores,
                out_ld: CAND,
                out_off: 0,
                rows: 1,
                n: CAND,
                masked: f32::NEG_INFINITY,
            })?;
            ops(Dsp2Op::ArgmaxId {
                scores: &ws.scores,
                cand: &ws.cand,
                cand_off: st * CAND,
                n: CAND,
                out: &mut ws.meta,
                out_off: TOKS + 1 + st,
                p_off: Some(CONF + st),
            })?;
        }
        Ok(())
    }

    /// Bridge hop `hop` after draft layer `hop`: rewrites `ws.h`, `ws.hn` (next layer's input
    /// norm), `ws.u`, `ws.e_in` and `ws.q_steer`.
    fn hop(
        &self,
        b: &B,
        embed: &WeightView<'_, B::Buffer>,
        head: &WeightView<'_, B::Buffer>,
        hop: usize,
        ws: &mut Dsp2Ws<B>,
    ) -> Result<()> {
        let hv = &self.hops[hop];
        let (r, rr) = (ROWS, READ_ROWS);
        let rms = |x: &B::Buffer, w: &B::Buffer, out: &mut B::Buffer, n: usize| {
            b.dspine2(Dsp2Op::RmsRows {
                x: Rows {
                    buf: x,
                    ld: H,
                    off: 0,
                },
                w,
                out,
                out_ld: H,
                out_off: 0,
                rows: n,
                dim: H,
                eps: EPS,
            })
        };
        rms(&ws.h, self.p(hv.read_norm), &mut ws.hqn, rr)?;
        self.lin(b, &ws.hqn, &hv.read_gate_down, &mut ws.rgd, rr)?;
        b.swiglu(&ws.rgd, rr, 768, 0, 384, 384, &mut ws.rv)?;
        self.lin(b, &ws.rv, &hv.read_up, &mut ws.ru, rr)?;
        b.add(&mut ws.hqn, &ws.ru, rr * H)?;
        self.lin(b, &ws.hqn, &hv.router, &mut ws.rl, rr)?;
        b.dspine2(Dsp2Op::Top2 {
            logits: &ws.rl,
            rows: rr,
            clusters: CLUSTERS,
            table: self.p(self.clusters),
            cap: CAP,
            out: &mut ws.ids,
            out_ld: BRIDGE_COLS,
            out_off: CORE,
        })?;
        // The core logits: one product with the core tokens' head rows; the routed clusters'
        // ids are per row.
        let head_core = WeightView {
            buf: &self.head_core,
            format: velox_core::WeightFormat::Fp8RowBf16,
            parent_rows: CORE,
            k: H,
            row_begin: 0,
            rows: CORE,
            act: velox_core::backend::ActPolicy::A16Only,
        };
        b.linear(&ws.hqn, &head_core, &mut ws.core_logits, rr)?;
        b.copy2d(
            &ws.core_logits,
            &mut ws.blog,
            Copy2dShape {
                rows: rr,
                cols: CORE,
                src_offset: 0,
                src_stride: CORE,
                dst_offset: 0,
                dst_stride: BRIDGE_COLS,
            },
        )?;
        b.dspine2(Dsp2Op::GatherDot {
            table: *head,
            ids: Rows {
                buf: &ws.ids,
                ld: BRIDGE_COLS,
                off: CORE,
            },
            x: Rows {
                buf: &ws.hqn,
                ld: H,
                off: 0,
            },
            out: &mut ws.blog,
            out_ld: BRIDGE_COLS,
            out_off: CORE,
            rows: rr,
            n: 2 * CAP,
            masked: -1e9,
        })?;
        b.dspine2(Dsp2Op::Softmax {
            x: &mut ws.blog,
            rows: rr,
            cols: BRIDGE_COLS,
            beta: self.beta[hop],
        })?;
        // The core part is a product with the transposed core embeddings (the cluster columns
        // meet zeros); the clusters' rows are then added from the target's table (system RAM on
        // small cards), skipping negligible probabilities.
        let core_t = WeightView {
            buf: &self.core_t,
            format: velox_core::WeightFormat::Bf16,
            parent_rows: H,
            k: BRIDGE_COLS,
            row_begin: 0,
            rows: H,
            act: velox_core::backend::ActPolicy::A16Only,
        };
        b.linear(&ws.blog, &core_t, &mut ws.e_pred, rr)?;
        b.dspine2(Dsp2Op::GatherAxpy {
            table: *embed,
            ids: Rows {
                buf: &ws.ids,
                ld: BRIDGE_COLS,
                off: CORE,
            },
            p: Rows {
                buf: &ws.blog,
                ld: BRIDGE_COLS,
                off: CORE,
            },
            out: &mut ws.e_pred,
            rows: rr,
            n: 2 * CAP,
            min_p: CLUSTER_MIN_P,
        })?;
        b.copy(&ws.e_a, 0, &mut ws.e_in, 0, H)?;
        b.copy(&ws.e_pred, 0, &mut ws.e_in, H, rr * H)?;
        rms(&ws.e_in, self.p(hv.emb_norm), &mut ws.e_n, r)?;
        self.lin(b, &ws.e_n, &hv.en, &mut ws.en, r)?;
        rms(&ws.h, self.p(hv.state_norm), &mut ws.hs_n, r)?;
        self.lin(b, &ws.hs_n, &hv.hn, &mut ws.hnw, r)?;
        b.dspine2(Dsp2Op::Spine {
            hn: &ws.hnw,
            en: &ws.en,
            gate_bias: self.p(hv.gate_bias),
            rec_g: (hop > 0).then(|| self.p(hv.rec_gate)),
            u: &mut ws.u,
            u_mod: &mut ws.u_mod,
            steer_in: &mut ws.steer_in,
            rows: r,
        })?;
        self.lin(b, &ws.u_mod, &hv.write, &mut ws.wproj, r)?;
        b.copy(&ws.ctx_delta, (hop + 1) * H, &mut ws.row, 0, H)?;
        b.dspine2(Dsp2Op::RmsWrite {
            h: &mut ws.h,
            delta: &ws.wproj,
            scale: self.write_scale[hop],
            add: Some(&ws.row),
            rows: r,
            cols: H,
        })?;
        rms(
            &ws.h,
            self.p(self.layers[hop + 1].input_norm),
            &mut ws.hn,
            r,
        )?;
        self.lin(b, &ws.steer_in, &hv.steer_out, &mut ws.q_steer, r)
    }
}

impl<B: Backend> Cond<B> {
    pub fn new(b: &B, target: &Qwen35Text<B>) -> Result<Self> {
        let q = target.q4();
        let sel_len = q.qsa.budget + q.qsa.ratio - 1;
        let a = |n: usize| b.alloc(n);
        Ok(Cond {
            taps: a(6 * H)?,
            ring: [a(3 * H)?, a(3 * H)?],
            valid: 0,
            sel: (0..5).map(|_| a(sel_len)).collect::<Result<_>>()?,
            sel_len,
            dense: true,
            ready: None,
            cap_aux: (0..5).map(|_| a(VERIFY_MAX * H)).collect::<Result<_>>()?,
            cap_bnd: (0..2).map(|_| a(VERIFY_MAX * H)).collect::<Result<_>>()?,
            cap_sel: (0..5)
                .map(|_| a(VERIFY_MAX * sel_len))
                .collect::<Result<_>>()?,
            cap_hidden: a(VERIFY_MAX * H)?,
            cap_dense: true,
            cap_rows: 0,
            tmp: a((3 + VERIFY_MAX) * H)?,
        })
    }

    /// Forgets the taps (the session moved without a verify).
    pub fn invalidate(&mut self) {
        self.ready = None;
        self.valid = 0;
    }

    /// Inside a verify of `t` rows: the mixer input `h` of target layer `li`.
    pub(super) fn capture_input(
        &mut self,
        b: &B,
        h: &B::Buffer,
        r0: usize,
        li: usize,
        t: usize,
    ) -> Result<()> {
        if let Some(j) = AUX_LI.iter().position(|&x| x == li) {
            b.copy(h, r0 * H, &mut self.cap_aux[j], 0, t * H)?;
        }
        if let Some(j) = BND_LI.iter().position(|&x| x == li) {
            b.copy(h, r0 * H, &mut self.cap_bnd[j], 0, t * H)?;
        }
        Ok(())
    }

    /// Inside a verify: QSA layer `li`'s selection rows (`None` when it attended densely).
    pub(super) fn capture_sel(
        &mut self,
        b: &B,
        sel: Option<&B::Buffer>,
        r0: usize,
        li: usize,
        t: usize,
    ) -> Result<()> {
        if let Some(j) = QSA_LI.iter().position(|&x| x == li) {
            match sel {
                Some(s) => {
                    b.copy(s, r0 * self.sel_len, &mut self.cap_sel[j], 0, t * self.sel_len)?;
                    self.cap_dense = false;
                }
                None => self.cap_dense = true,
            }
        }
        Ok(())
    }

    /// Inside a verify: the window's final hidden rows.
    pub(super) fn capture_hidden(&mut self, b: &B, hidden: &B::Buffer, r0: usize, t: usize) -> Result<()> {
        self.cap_rows = t;
        b.copy(hidden, r0 * H, &mut self.cap_hidden, 0, t * H)
    }

    /// After a commit of `keep` rows of the window that ended at position `pos`.
    pub(super) fn commit(&mut self, b: &B, keep: usize, pos: usize) -> Result<()> {
        if keep == 0 || keep > self.cap_rows {
            self.invalidate();
            return Ok(());
        }
        let row = keep - 1;
        for j in 0..5 {
            b.copy(&self.cap_aux[j], row * H, &mut self.taps, j * H, H)?;
        }
        b.copy(&self.cap_hidden, row * H, &mut self.taps, 5 * H, H)?;
        if !self.cap_dense {
            for j in 0..5 {
                b.copy(
                    &self.cap_sel[j],
                    row * self.sel_len,
                    &mut self.sel[j],
                    0,
                    self.sel_len,
                )?;
            }
        }
        self.dense = self.cap_dense;
        for j in 0..2 {
            b.copy(&self.ring[j], 0, &mut self.tmp, 0, 3 * H)?;
            b.copy(&self.cap_bnd[j], 0, &mut self.tmp, 3 * H, keep * H)?;
            b.copy(&self.tmp, keep * H, &mut self.ring[j], 0, 3 * H)?;
        }
        self.valid = (self.valid + keep).min(3);
        self.ready = Some(pos);
        Ok(())
    }
}

impl<B: Backend> Qwen35Text<B> {
    /// Gives `s` the DSpine2 conditioning state: its verifies capture the drafter's taps from now on.
    pub fn dspine2_attach(&self, b: &B, s: &mut Session<B>) -> Result<()> {
        if self.cfg.qwen4.is_none() {
            return Err(Error::Unsupported(
                "DSpine2 drafts for Qwen4 targets only".into(),
            ));
        }
        if s.dsp2.is_none() {
            s.dsp2 = Some(Box::new(Cond::new(b, self)?));
        }
        Ok(())
    }

    /// Forgets `s`'s DSpine2 taps (a new prompt).
    pub fn dspine2_reset(&self, s: &mut Session<B>) {
        if let Some(c) = s.dsp2.as_mut() {
            c.invalidate();
        }
    }
}

/// The core tokens' target embeddings, transposed into a bf16 `[H, BRIDGE_COLS]` matrix (columns
/// past `CORE` zero), packed two values per slot.
fn core_matrix<B: Backend>(b: &B, core: &[u32], target: &Qwen35Text<B>) -> Result<B::Buffer> {
    let mut rows = b.alloc(CORE * H)?;
    b.embed(core, &target.w.view(&target.w.embed), &mut rows)?;
    let mut e = vec![0f32; CORE * H];
    b.download(&rows, &mut e)?;
    drop(rows);
    let bf16 = |x: f32| -> u32 {
        let u = x.to_bits();
        (u + 0x7fff + ((u >> 16) & 1)) >> 16
    };
    let mut t = vec![0f32; H * BRIDGE_COLS / 2];
    for c in 0..H {
        for i in (0..CORE).step_by(2) {
            let lo = bf16(e[i * H + c]);
            let hi = bf16(e[(i + 1) * H + c]);
            t[(c * BRIDGE_COLS + i) / 2] = f32::from_bits(lo | hi << 16);
        }
    }
    b.upload(&t)
}

/// The core tokens' rows of the target's output head, re-encoded `fp8_e4m3fn_row_bf16` (the
/// head's own format: the round trip keeps its values).
fn head_rows<B: Backend>(b: &B, core: &[u32], target: &Qwen35Text<B>) -> Result<B::Buffer> {
    let mut rows = b.alloc(CORE * H)?;
    b.embed(core, &target.w.view(&target.w.head), &mut rows)?;
    let mut x = vec![0f32; CORE * H];
    b.download(&rows, &mut x)?;
    b.upload_bytes(&super::hf::encode_fp8_rows(&x, CORE, H))
}
