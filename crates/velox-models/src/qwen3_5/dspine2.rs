//! The DSpine2 block drafter of Qwen4 (`tencent/Qwen4-35B-A3B-DSpine2-b8`, the revision of
//! 2026-12-25, imported by `velox import-dspine2`): one step proposes the 7 tokens after the anchor (the token the target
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

use velox_core::dspine2::{Dsp2Op, Rows, TAIL_WALK_SCRATCH};
use velox_core::{Backend, CopySpec, Error, KvGatherShape, Result, WeightView};
use velox_weights::Artifact;

use super::hf::dspine2::{check_config, GDN_INBLOCK, H, HOPS, HOP_LAYERS, LAYERS};
use super::weights::Loader;
use super::{Mixer, Qwen35Text, Session, WDesc, GRAPH_STREAMED, VERIFY_MAX};

/// Proposals per step (the anchor is row 0 of the 8-token window).
pub const DRAFTS: usize = 7;
const ROWS: usize = DRAFTS;
/// The bridge reads rows 0..6.
const READ_ROWS: usize = 6;
/// Positions before the anchor always attended to.
const LOCAL: usize = 512;
/// Parts the QSA readers cut the attended positions into: two tiles of 32 keys each.
const SPLITS: usize = 56;
const CORE: usize = 8192;
const CAND: usize = 1024;
const META: usize = 24;
/// Slot of the anchor in `meta`; drafts follow it, and the walk's stop threshold is before it.
const TOKS: usize = 8;
/// Slots of the drafts' confidences in `meta` (each pick's probability over its candidates).
const CONF: usize = 16;
const EPS: f32 = 1e-6;
/// Columns of a draft layer's `qkv` projection: 16 heads of q | gate (256 each), then k and v of
/// 2 heads.
const QKV: usize = 16 * 512 + 2 * 512;
const QKV_K: usize = 16 * 512;
const QKV_V: usize = QKV_K + 512;
/// Columns of the MLP's and the tail's activations.
const INTER: usize = 6144;
const TAIL_INTER: usize = 4096;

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
    /// q | z, or in-block q | k | v | z (2048, 2048, 4096, 4096 rows).
    qkvz: WDesc,
    /// The rows of `qkvz` the boundary rows go through: all but z.
    bnd: WDesc,
    ab: Option<WDesc>,
    conv_q: usize,
    conv_k: Option<usize>,
    conv_v: Option<usize>,
    dt_bias: Option<usize>,
    a_neg: Option<usize>,
    norm: usize,
    out: WDesc,
}

struct DLayer {
    ctx_inject: WDesc,
    input_norm: usize,
    post_norm: usize,
    attn_base: usize,
    mlp_base: usize,
    attn_cp: WDesc,
    mlp_cp: WDesc,
    qkv: WDesc,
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
    emb_norm: usize,
    state_norm: usize,
    write: WDesc,
    /// The softmax temperature's inverse and the write scale.
    beta: f32,
    write_scale: f32,
}

struct Tail {
    h_norm: usize,
    embed_norm: usize,
    gate_up: WDesc,
    down: WDesc,
}

/// DSpine2 weights (`dspine2/`).
pub struct Dsp2Model<B: Backend> {
    /// The target carries a full-vocabulary proposal head (a smaller copy of its output head): the
    /// candidates come from it, and the tail scores them with the exact rows.
    small_head: bool,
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
    hops: Vec<Hop>,
    bridge_q: WDesc,
    bridge_kv: WDesc,
    tail: Tail,
    /// The core tokens' target embeddings, a bf16 matrix `[CORE, H]`.
    core_embed: B::Buffer,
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
    /// Per draft layer its context row, then that row's injection.
    ctx: [B::Buffer; LAYERS],
    row: B::Buffer,
    ctx_delta: [B::Buffer; LAYERS],
    h: B::Buffer,
    hn: B::Buffer,
    hc: B::Buffer,
    ak: B::Buffer,
    mk: B::Buffer,
    qkv: B::Buffer,
    qn: B::Buffer,
    kn: B::Buffer,
    sel: B::Buffer,
    sel_len: usize,
    /// Streamed target K/V: the selected rows gathered into a compact pair, the entries' new
    /// indices (allocated on the first streamed step).
    gather: Option<[B::Buffer; 3]>,
    o_pre: B::Buffer,
    lse: B::Buffer,
    part: B::Buffer,
    ao: B::Buffer,
    aoo: B::Buffer,
    oad: B::Buffer,
    oau: B::Buffer,
    qkvz: B::Buffer,
    qkvzb: B::Buffer,
    ab: B::Buffer,
    qc: B::Buffer,
    kc: B::Buffer,
    vc: B::Buffer,
    go_o: B::Buffer,
    z: B::Buffer,
    go: B::Buffer,
    gu: B::Buffer,
    act: B::Buffer,
    mo: B::Buffer,
    hqn: B::Buffer,
    rgd: B::Buffer,
    rv: B::Buffer,
    ru: B::Buffer,
    core_logits: B::Buffer,
    e_n: B::Buffer,
    bkv: B::Buffer,
    hs_n: B::Buffer,
    bq: B::Buffer,
    u: B::Buffer,
    wproj: B::Buffer,
    logits: B::Buffer,
    tv: B::Buffer,
    ti: B::Buffer,
    cand: B::Buffer,
    thb: B::Buffer,
    tcat: B::Buffer,
    tgu: B::Buffer,
    tact: B::Buffer,
    tdn: B::Buffer,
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
        check_config(&art.components()["dspine2"]["config"])
            .map_err(|e| Error::Config(format!("{}: {e}", art.path.display())))?;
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
                Some(ib) => {
                    let qkvz = l.matrix(&o("gdn_qkvz"))?;
                    let rows = if *ib { 4 * H } else { H };
                    let mut opt = |s: &str, n: usize| -> Result<Option<usize>> {
                        Ok(if *ib { Some(l.param(&o(s), n)?) } else { None })
                    };
                    let (conv_k, conv_v) = (opt("gdn_conv_k", H * 4)?, opt("gdn_conv_v", 2 * H * 4)?);
                    let (dt_bias, a_neg) = (opt("gdn_dt_bias", 32)?, opt("gdn_a_neg", 32)?);
                    Some(Gdn {
                        inblock: *ib,
                        qkvz,
                        bnd: WDesc { rows, ..qkvz },
                        ab: if *ib { Some(l.matrix(&o("gdn_ab"))?) } else { None },
                        conv_q: l.param(&o("gdn_conv_q"), H * 4)?,
                        conv_k,
                        conv_v,
                        dt_bias,
                        a_neg,
                        norm: l.param(&o("gdn_norm"), 128)?,
                        out: l.matrix(&o("gdn_out"))?,
                    })
                }
            };
            layers.push(DLayer {
                ctx_inject: l.matrix(&o("ctx_inject"))?,
                input_norm: l.param(&o("input_norm"), H)?,
                post_norm: l.param(&o("post_norm"), H)?,
                attn_base: l.param(&o("attn_base"), 4 * H)?,
                mlp_base: l.param(&o("mlp_base"), 4 * H)?,
                attn_cp: l.matrix(&o("attn_cp"))?,
                mlp_cp: l.matrix(&o("mlp_cp"))?,
                qkv: l.matrix(&o("qkv"))?,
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
        let mut hops = Vec::with_capacity(HOPS);
        for hop in 0..HOPS {
            let o = |s: &str| p(&format!("bridge/{hop}/{s}"));
            hops.push(Hop {
                read_norm: l.param(&o("read_norm"), H)?,
                read_gate_down: l.matrix(&o("read_gate_down"))?,
                read_up: l.matrix(&o("read_up"))?,
                emb_norm: l.param(&o("emb_norm"), H)?,
                state_norm: l.param(&o("state_norm"), H)?,
                write: l.matrix(&o("write"))?,
                beta: scalars[hop],
                write_scale: scalars[HOPS + hop],
            });
        }
        let bridge_q = l.matrix(&p("bridge/q"))?;
        let bridge_kv = l.matrix(&p("bridge/kv"))?;
        let core: Vec<u32> = l
            .host_param(&p("bridge/core_ids"), CORE)?
            .iter()
            .map(|&id| id as u32)
            .collect();
        let tail = Tail {
            h_norm: l.param(&p("tail/h_norm"), H)?,
            embed_norm: l.param(&p("tail/embed_norm"), H)?,
            gate_up: l.matrix(&p("tail/gate_up"))?,
            down: l.matrix(&p("tail/down"))?,
        };
        let (parents, params, bytes) = l.finish();
        let core_embed = core_embeddings(b, &core, target)?;
        let head_core = head_rows(b, &core, target)?;
        let bytes = bytes + (CORE * H * 3 + 2 * CORE) as u64;
        Ok(Dsp2Model {
            small_head: target.w.proposal.as_ref().is_some_and(|p| {
                p.head.rows == target.cfg.vocab && p.token_ids.iter().enumerate().all(|(i, &t)| i == t as usize)
            }),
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
            hops,
            bridge_q,
            bridge_kv,
            tail,
            core_embed,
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
        let ctx_rows = || -> Result<[B::Buffer; LAYERS]> { Ok([a(H)?, a(H)?, a(H)?, a(H)?, a(H)?]) };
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
            ctx: ctx_rows()?,
            row: a(H)?,
            ctx_delta: ctx_rows()?,
            h: a(ROWS * H)?,
            hn: a(ROWS * H)?,
            hc: a(ROWS * H)?,
            ak: a(ROWS * 512)?,
            mk: a(ROWS * 512)?,
            qkv: a(ROWS * QKV)?,
            qn: a(ROWS * 16 * 256)?,
            kn: a(ROWS * 2 * 256)?,
            sel: a(sel_len)?,
            sel_len,
            gather: None,
            o_pre: a(ROWS * 16 * 256)?,
            lse: a(ROWS * 16)?,
            part: a(ROWS * 16 * SPLITS * 258)?,
            ao: a(ROWS * 4096)?,
            aoo: a(ROWS * H)?,
            oad: a(ROWS * 256)?,
            oau: a(ROWS * H)?,
            qkvz: a(ROWS * 6 * H)?,
            qkvzb: a(3 * 4 * H)?,
            ab: a(ROWS * 64)?,
            qc: a(ROWS * H)?,
            kc: a(ROWS * H)?,
            vc: a(ROWS * 4096)?,
            go_o: a(ROWS * 4096)?,
            z: a(ROWS * 4096)?,
            go: a(ROWS * H)?,
            gu: a(ROWS * 2 * INTER)?,
            act: a(ROWS * INTER)?,
            mo: a(ROWS * H)?,
            hqn: a(ROWS * H)?,
            rgd: a(READ_ROWS * 768)?,
            rv: a(READ_ROWS * 384)?,
            ru: a(READ_ROWS * H)?,
            core_logits: a(READ_ROWS * CORE)?,
            e_n: a(ROWS * H)?,
            bkv: a(ROWS * 1024)?,
            hs_n: a(ROWS * H)?,
            bq: a(ROWS * 512)?,
            u: a(ROWS * 512)?,
            wproj: a(ROWS * H)?,
            logits: a(ROWS * vocab)?,
            tv: a(ROWS * tiles * 8)?,
            ti: a(ROWS * tiles * 8)?,
            cand: a(ROWS * CAND)?,
            thb: a(H)?,
            tcat: a(2 * H)?,
            tgu: a(2 * TAIL_INTER)?,
            tact: a(TAIL_INTER)?,
            tdn: a(H)?,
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
        if !self.launch(b, target, s, ws, anchor, 0.0)? {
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
        stop: f32,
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
        meta[TOKS - 1] = stop;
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
        ops(Dsp2Op::ContextRows {
            taps: &c.taps,
            probs: self.p(self.fusion_probs),
            base: &ws.ctx_base,
            w: self.p(self.context_norm),
            out: &mut ws.ctx,
            in_rows: 6,
            dim: H,
            eps: EPS,
        })?;
        for ((l, x), y) in self.layers.iter().zip(&ws.ctx).zip(&mut ws.ctx_delta) {
            self.lin(b, x, &l.ctx_inject, y, 1)?;
        }
        ops(Dsp2Op::EntryRows {
            e: &ws.e_a,
            delta: &ws.mtp_delta,
            embed: self.p(self.slot_embed),
            tail: &ws.tail_d,
            tail_ld: READ_ROWS * H,
            add: &ws.ctx_delta[0],
            w: self.p(self.layers[0].input_norm),
            h: &mut ws.h,
            out: &mut ws.hn,
            slots: READ_ROWS,
            cols: H,
            eps: EPS,
        })?;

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

        for (li, l) in self.layers.iter().enumerate() {
            // ---- attention: conv prep, QSA reader, o_adapt, GDN reader ----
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
            self.lin(b, &ws.hc, &l.qkv, &mut ws.qkv, r)?;
            ops(Dsp2Op::HeadPrep {
                x: rows::<B>(&ws.qkv, QKV, 0),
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
                x: rows::<B>(&ws.qkv, QKV, QKV_K),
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
                rows: 1,
                local: LOCAL,
            })?;
            let (mut kc, mut vc) = (&s.kv[attn[li]].0, &s.kv[attn[li]].1);
            let mut sel = &ws.sel;
            if let Some(st) = s.stream().filter(|_| s.kv_streamed()) {
                // Rows below the split live in host memory (the device range holds staging): one
                // gather (every row reads the same positions).
                let len = ws.sel_len;
                if ws.gather.is_none() {
                    ws.gather = Some([
                        b.alloc(len * s.kv_row)?,
                        b.alloc(len * s.kv_row)?,
                        b.alloc(len)?,
                    ]);
                }
                let (fk, fv) = &st.far[attn[li]];
                let [kg, vg, sg] = ws.gather.as_mut().expect("allocated above");
                let shape = KvGatherShape {
                    tokens: 1,
                    sel_len: len,
                    row_slots: s.kv_row,
                    rows: s.capacity,
                    split: st.split,
                };
                b.kv_gather(kc, vc, fk, fv, &ws.sel, kg, vg, sg, shape)?;
                (kc, vc, sel) = (&*kg, &*vg, &*sg);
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
                v: rows::<B>(&ws.qkv, QKV, QKV_V),
                gate: rows::<B>(&ws.qkv, QKV, 256),
                gate_stride: 512,
                o_pre: &ws.o_pre,
                lse_pre: &ws.lse,
                sink: self.p(l.sink),
                ao: &mut ws.ao,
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
            let mut go = None;
            if let (Some(g), Some(src)) = (&l.gdn, GDN_SRC[li]) {
                self.lin(b, &ws.hc, &g.qkvz, &mut ws.qkvz, r)?;
                self.lin(b, &c.ring[src], &g.bnd, &mut ws.qkvzb, 3)?;
                let (ld, ldb) = (g.qkvz.rows, g.bnd.rows);
                ops(Dsp2Op::GdnConv {
                    cur: rows::<B>(&ws.qkvz, ld, 0),
                    bnd: rows::<B>(&ws.qkvzb, ldb, 0),
                    w: self.p(g.conv_q),
                    meta: &ws.meta,
                    out: &mut ws.qc,
                    rows: r,
                    channels: H,
                    group: 128,
                    l2: true,
                })?;
                if g.inblock {
                    ops(Dsp2Op::GdnConv {
                        cur: rows::<B>(&ws.qkvz, ld, H),
                        bnd: rows::<B>(&ws.qkvzb, ldb, H),
                        w: self.p(g.conv_k.expect("in-block")),
                        meta: &ws.meta,
                        out: &mut ws.kc,
                        rows: r,
                        channels: H,
                        group: 128,
                        l2: true,
                    })?;
                    ops(Dsp2Op::GdnConv {
                        cur: rows::<B>(&ws.qkvz, ld, 2 * H),
                        bnd: rows::<B>(&ws.qkvzb, ldb, 2 * H),
                        w: self.p(g.conv_v.expect("in-block")),
                        meta: &ws.meta,
                        out: &mut ws.vc,
                        rows: r,
                        channels: 2 * H,
                        group: 128,
                        l2: false,
                    })?;
                    self.lin(b, &ws.hc, g.ab.as_ref().expect("in-block"), &mut ws.ab, r)?;
                }
                ops(Dsp2Op::GdnRead {
                    state: &s.ssm[gdn[src]],
                    q: &ws.qc,
                    k: g.inblock.then_some(&ws.kc),
                    v: g.inblock.then_some(&ws.vc),
                    ab: g.inblock.then_some(&ws.ab),
                    a_neg: g.a_neg.map(|i| self.p(i)),
                    dt_bias: g.dt_bias.map(|i| self.p(i)),
                    out: &mut ws.go_o,
                    rows: r,
                    vheads: 32,
                    kheads: 16,
                    scale: 1.0 / (128f32).sqrt(),
                })?;
                ops(Dsp2Op::HeadGate {
                    x: &ws.go_o,
                    w: self.p(g.norm),
                    gate: rows::<B>(&ws.qkvz, ld, ldb),
                    out: &mut ws.z,
                    rows: r,
                    heads: 32,
                    hd: 128,
                    eps: EPS,
                })?;
                self.lin(b, &ws.z, &g.out, &mut ws.go, r)?;
                go = Some(&ws.go);
            }
            // Before a hop, the rows normed for its attention and for its soft tokens.
            let hop = HOP_LAYERS.iter().position(|&x| x == li).map(|h| &self.hops[h]);
            let (w, out, second) = match hop {
                Some(hv) => (
                    hv.state_norm,
                    &mut ws.hs_n,
                    Some((self.p(hv.read_norm), &mut ws.hqn, READ_ROWS)),
                ),
                None => (l.post_norm, &mut ws.hn, None),
            };
            ops(Dsp2Op::ConvResidual {
                x: &ws.aoo,
                x_add: [Some(&ws.oau), go],
                k: &ws.ak,
                k_ld: 512,
                off0: 256,
                off1: 384,
                base: self.p(l.attn_base),
                b0: 2 * H,
                b1: 3 * H,
                h: &mut ws.h,
                add: None,
                w: self.p(w),
                out,
                second,
                rows: r,
                dim: H,
                eps: EPS,
            })?;
            if let Some(hv) = hop {
                self.hop(b, hv, l.post_norm, ws)?;
            }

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
            b.swiglu(&ws.gu, r, 2 * INTER, 0, INTER, INTER, &mut ws.act)?;
            self.lin(b, &ws.act, &l.down, &mut ws.mo, r)?;
            // The next layer's input (with its context row), or the head's.
            let (add, w) = match self.layers.get(li + 1) {
                Some(next) => (Some(&ws.ctx_delta[li + 1]), next.input_norm),
                None => (None, self.final_norm),
            };
            ops(Dsp2Op::ConvResidual {
                x: &ws.mo,
                x_add: [None, None],
                k: &ws.mk,
                k_ld: 512,
                off0: 256,
                off1: 384,
                base: self.p(l.mlp_base),
                b0: 2 * H,
                b1: 3 * H,
                h: &mut ws.h,
                add,
                w: self.p(w),
                out: &mut ws.hn,
                second: None,
                rows: r,
                dim: H,
                eps: EPS,
            })?;
        }

        // ---- pass 1: candidates per row from the full vocabulary ----
        let scan = match &tw.proposal {
            Some(p) if self.small_head => tw.view(&p.head),
            _ => tw.view(&tw.head),
        };
        b.linear(&ws.hn, &scan, &mut ws.logits, r)?;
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
                hn: &ws.hn,
                cand: &ws.cand,
                n_cand: CAND,
                w_h: self.p(t.h_norm),
                w_embed: self.p(t.embed_norm),
                gate_up: self.view(&t.gate_up),
                down: self.view(&t.down),
                scratch: &mut ws.tw,
                steps: r,
                dim: H,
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
                meta: &ws.meta,
                tok: TOKS + st,
                hn: rows::<B>(&ws.hn, H, st * H),
                w_h: self.p(t.h_norm),
                w_embed: self.p(t.embed_norm),
                out: &mut ws.tcat,
                dim: H,
                eps: EPS,
            })?;
            self.lin(b, &ws.tcat, &t.gate_up, &mut ws.tgu, 1)?;
            b.swiglu(&ws.tgu, 1, 2 * TAIL_INTER, 0, TAIL_INTER, TAIL_INTER, &mut ws.tact)?;
            self.lin(b, &ws.tact, &t.down, &mut ws.tdn, 1)?;
            b.copy(&ws.hn, st * H, &mut ws.thb, 0, H)?;
            b.add(&mut ws.thb, &ws.tdn, H)?;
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

    /// A bridge hop between a draft layer's attention and its MLP, from the rows normed in
    /// `ws.hs_n` and `ws.hqn`: rewrites `ws.h` and leaves its rows normed by `post_norm` in `ws.hn`.
    fn hop(&self, b: &B, hv: &Hop, post_norm: usize, ws: &mut Dsp2Ws<B>) -> Result<()> {
        let (r, rr) = (ROWS, READ_ROWS);
        self.lin(b, &ws.hqn, &hv.read_gate_down, &mut ws.rgd, rr)?;
        b.swiglu(&ws.rgd, rr, 768, 0, 384, 384, &mut ws.rv)?;
        self.lin(b, &ws.rv, &hv.read_up, &mut ws.ru, rr)?;
        b.add(&mut ws.hqn, &ws.ru, rr * H)?;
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
        b.dspine2(Dsp2Op::SoftTokens {
            logits: &ws.core_logits,
            n: CORE,
            beta: hv.beta,
            table: &self.core_embed,
            first: &ws.e_a,
            w: self.p(hv.emb_norm),
            out: &mut ws.e_n,
            rows: r,
            dim: H,
            eps: EPS,
        })?;
        self.lin(b, &ws.e_n, &self.bridge_kv, &mut ws.bkv, r)?;
        self.lin(b, &ws.hs_n, &self.bridge_q, &mut ws.bq, r)?;
        b.dspine2(Dsp2Op::Spine {
            q: &ws.bq,
            kv: &ws.bkv,
            u: &mut ws.u,
            rows: r,
        })?;
        self.lin(b, &ws.u, &hv.write, &mut ws.wproj, r)?;
        b.dspine2(Dsp2Op::WriteNorm {
            h: &mut ws.h,
            delta: &ws.wproj,
            scale: hv.write_scale,
            w: self.p(post_norm),
            out: &mut ws.hn,
            rows: r,
            cols: H,
            eps: EPS,
        })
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
            tmp: a(3 * H)?,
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
        // One submission for the independent copies: the taps, the selections and, when the window
        // kept 3 rows or more, the boundary rings (else they shift, below).
        let spec = |src, src_offset, dst, dst_offset, len| CopySpec {
            src,
            src_offset,
            dst,
            dst_offset,
            len,
        };
        let mut ops: Vec<_> = self
            .cap_aux
            .iter()
            .chain([&self.cap_hidden])
            .enumerate()
            .map(|(j, src)| spec(src, row * H, 0, j * H, H))
            .collect();
        let [ring0, ring1] = &mut self.ring;
        let mut dsts = vec![&mut self.taps, ring0, ring1];
        if keep >= 3 {
            for (j, src) in self.cap_bnd.iter().enumerate() {
                ops.push(spec(src, (keep - 3) * H, 1 + j, 0, 3 * H));
            }
        }
        if !self.cap_dense {
            for (j, (src, dst)) in self.cap_sel.iter().zip(&mut self.sel).enumerate() {
                ops.push(spec(src, row * self.sel_len, 3 + j, 0, self.sel_len));
                dsts.push(dst);
            }
        }
        b.copy_batch(&mut dsts, &ops)?;
        self.dense = self.cap_dense;
        if keep < 3 {
            for j in 0..2 {
                b.copy(&self.ring[j], keep * H, &mut self.tmp, 0, (3 - keep) * H)?;
                b.copy(&self.cap_bnd[j], 0, &mut self.tmp, (3 - keep) * H, keep * H)?;
                b.copy(&self.tmp, 0, &mut self.ring[j], 0, 3 * H)?;
            }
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

/// The core tokens' target embeddings as a bf16 `[CORE, H]` matrix, packed two values per slot.
fn core_embeddings<B: Backend>(b: &B, core: &[u32], target: &Qwen35Text<B>) -> Result<B::Buffer> {
    let mut rows = b.alloc(CORE * H)?;
    b.embed(core, &target.w.view(&target.w.embed), &mut rows)?;
    let mut e = vec![0f32; CORE * H];
    b.download(&rows, &mut e)?;
    let bytes: Vec<u8> = e
        .iter()
        .flat_map(|&x| velox_core::format::f32_to_bf16(x).to_le_bytes())
        .collect();
    b.upload_bytes(&bytes)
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
