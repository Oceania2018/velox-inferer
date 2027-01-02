//! Qwen4 (`Qwen4MoeForCausalLM`, docs/qwen4.md) on the Qwen3.5 stack.
//!
//! The residual is `streams` copies of the hidden state (`[t, streams * hidden]`). Every mixer and
//! FFN reads one hyper-connection mix of it (`hc_pre`, in place of the Qwen3.5 input norms) and
//! writes back through its inject gates (`hc_combine`). The PLE layer adds n-gram embeddings to
//! the residual before its mixer, and the attention layers attend over the QSA selection once the
//! context outgrows the indexer budget. The mixers and FFNs themselves are Qwen3.5's, reading
//! `ws.h` and writing `ws.y`.
//!
//! Session state beyond Qwen3.5's lives where checkpoints, paging and the context store already
//! look: the QSA index caches, one bf16 cache per attention layer, two layers to a KV pair appended
//! to `Session::kv`, and the PLE convolution history and n-gram context, two more entries of
//! `Session::conv`. An index cache row holds the raw index key of its token until the token's
//! block is complete; then the block's pooled key replaces the raw key on its last row (`4b + 3`).
//! Only the open block's raw keys are ever read again, so rows `4b .. 4b + 2` keep theirs and
//! every row still depends on its own and earlier tokens only (paging and prefix sharing).

use velox_core::backend::{
    DilatedConvShape, HcCombineIn, HcCombineShape, HcPreShape, NormRopePart, NormRopeShape,
    KvGatherShape, PleEmbedShape, QsaPoolShape, QsaSelectShape, StoreRowsShape,
    SHARED_KERNEL_ROWS,
};

use super::weights::{HcWeights, PleWeights, QsaWeights};
use super::*;

mod fused;

/// Workspace buffers of the Qwen4 additions (rows up to the workspace's `max_tokens`).
pub(super) struct Q4Bufs<B: Backend> {
    /// The residual streams `[t, wide]`.
    r: B::Buffer,
    /// The residual as bf16 (`[t, wide]`, two per slot) while `rb_mode`: a prefill chunk on a
    /// backend serving [`Backend::hc_premix_bf16r`] keeps it there across the layers, and `r`
    /// holds it (widened) only while `r_live`, for the PLE block and the final mixer.
    rb: B::Buffer,
    rb_mode: bool,
    r_live: bool,
    /// The chunk's PLE lookup was queued ahead ([`Backend::ple_embed_ahead`]): the PLE block
    /// joins it instead of looking up.
    ple_ahead: bool,
    /// Per-stream normalised residual and mixer gates `[t, wide]`.
    xn: B::Buffer,
    gate: B::Buffer,
    /// `[t, rank]`; the inject logits `[t, streams]` of the attention mixer and of the FFN mixer
    /// (each read by the write-back the next mixer's `hc_lo` folds in, so never the one it writes).
    lo: B::Buffer,
    inj: B::Buffer,
    inj_ffn: B::Buffer,
    /// Token ids (u32 bits) of the chunk, the PLE n-gram context after it, and the PLE rows.
    ids: B::Buffer,
    hist: B::Buffer,
    ple_e: B::Buffer,
    ple_val: B::Buffer,
    ple_gv: B::Buffer,
    /// The PLE convolution history before the chunk (for snapshots inside it).
    ple_prev: B::Buffer,
    /// QSA index keys `[t, dim]`, index queries `[t, heads * dim]` (raw and normalised), the
    /// selection `[t, sel_len]`, and `qsa_select`'s scratch (grown on demand).
    ik: B::Buffer,
    iq: B::Buffer,
    iqn: B::Buffer,
    sel: B::Buffer,
    scratch: Option<B::Buffer>,
    /// `qsa_select`'s scratch inside recorded verify steps: sized once for the longest context
    /// (a recording binds its address, so it never moves), and set while such a step runs, when
    /// every QSA call takes the same path whatever the position (see [`Self::verify_qwen4`]).
    vscratch: Option<B::Buffer>,
    graph_step: bool,
    /// Axis-major `[3, blocks]` rotary positions of the blocks a chunk pools.
    block_pos: B::Buffer,
    /// DFlash features of a batch being assembled (`verify_batch`, `mixed_step`).
    feat_tmp: Option<B::Buffer>,
    /// Scratch of the batched scoring pass (`score_pass_qwen4`).
    score: ScoreBufs<B>,
    /// Streamed KV: the compact K/V pair and selection `kv_gather` fills for steps of up to
    /// [`GATHER_TOKENS`] queries (allocated with the first such step, which runs eagerly).
    gather: Option<[B::Buffer; 3]>,
    /// Staging rows of a fused multi-sequence verify (allocated with the first).
    fused: Option<fused::FusedBufs<B>>,
}

/// Streamed KV: steps of up to this many queries (decode, speculative verify; every recorded
/// step) gather their selected rows; wider ones (prefill) upload each layer's host rows.
const GATHER_TOKENS: usize = 16;

impl<B: Backend> Q4Bufs<B> {
    /// The buffers [`Qwen35Text::q4_bufs`] allocates through `wide`, in that order.
    pub(super) fn elastic_bufs<'a>(&'a mut self, out: &mut Vec<&'a mut B::Buffer>) {
        let Q4Bufs {
            r,
            rb,
            xn,
            gate,
            ple_e,
            ple_val,
            ple_gv,
            ik,
            iq,
            iqn,
            sel,
            ..
        } = self;
        out.extend([r, rb, xn, gate, ple_e, ple_val, ple_gv, ik, iq, iqn, sel]);
    }
}

/// Rows of `[history, window]` segments one PLE convolution call of a scoring pass takes.
const SCORE_SEG_ROWS: usize = 1024;

/// Scratch of the batched scoring pass, each grown on first use: the projected attention rows
/// of every window and their outputs, the PLE lookup (with context rows, then without) and
/// its n-gram context out, and the PLE convolution's segments and state.
pub(super) struct ScoreBufs<B: Backend> {
    qn: Option<B::Buffer>,
    kn: Option<B::Buffer>,
    v: Option<B::Buffer>,
    ik: Option<B::Buffer>,
    iqn: Option<B::Buffer>,
    attn: Option<B::Buffer>,
    ple_seg: Option<B::Buffer>,
    ple_rows: Option<B::Buffer>,
    hist: Option<B::Buffer>,
    seg_in: Option<B::Buffer>,
    seg_out: Option<B::Buffer>,
    seg_state: Option<B::Buffer>,
    /// Batched attention: copies of the prompt's open-block index keys, the pooled blocks'
    /// rotary positions and `qsa_select_windows`' scratch; `no_batch` once the backend said no.
    tail_a: Option<B::Buffer>,
    tail_b: Option<B::Buffer>,
    block_pos: Option<B::Buffer>,
    sel_scratch: Option<B::Buffer>,
    no_batch: bool,
}

impl<B: Backend> Default for ScoreBufs<B> {
    fn default() -> Self {
        Self {
            qn: None,
            kn: None,
            v: None,
            ik: None,
            iqn: None,
            attn: None,
            ple_seg: None,
            ple_rows: None,
            hist: None,
            seg_in: None,
            seg_out: None,
            seg_state: None,
            tail_a: None,
            tail_b: None,
            block_pos: None,
            sel_scratch: None,
            no_batch: false,
        }
    }
}

/// The most windows one scoring pass takes (`VELOX_Q4_SCORE_WINDOWS`; default: as many as fit).
fn score_pass_windows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VELOX_Q4_SCORE_WINDOWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(usize::MAX)
    })
}

/// `slot`, (re)allocated to at least `n` slots.
fn sized<'a, B: Backend>(b: &B, slot: &'a mut Option<B::Buffer>, n: usize) -> Result<&'a mut B::Buffer> {
    if slot.as_ref().is_none_or(|x| b.len(x) < n) {
        *slot = Some(b.alloc(n.max(1))?);
    }
    Ok(slot.as_mut().expect("allocated above"))
}

/// Host-side Qwen4 state of a session.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Q4Session {
    /// The open QSA block (the one the next position belongs to) and the rotary position of its
    /// first token, when that token came with explicit (MRoPE) positions.
    pub(super) open_rope: Option<(usize, [u32; 3])>,
    /// `(pos, tokens)` of the chunk whose n-gram pages were made resident ([`Qwen35Text::ple_prepare`]),
    /// for a paged n-gram table; the chunk takes it.
    pub(super) ple_ready: Option<(usize, usize)>,
    /// The two tokens before the next chunk, when the caller knows them
    /// ([`Session::set_ple_context`]); that chunk takes them.
    pub(super) ple_context: Option<[u32; 2]>,
    /// The two tokens before the window of the last verify: with the ids a commit keeps, they give
    /// the next step's `ple_context`.
    pub(super) ple_before: Option<[u32; 2]>,
}

impl<B: Backend> Session<B> {
    /// The tokens fed so far end in `before`: the next chunk of host ids then need not read its
    /// n-gram context back from the device, which waits for every step queued. Fewer than two
    /// tokens: nothing.
    pub fn set_ple_context(&mut self, before: &[u32]) {
        self.q4.ple_context = before.last_chunk::<2>().copied();
    }
}

/// Attention layer `ai`'s QSA index cache among `n_attn` attention layers: layers `2j` and
/// `2j + 1` share KV pair `n_attn + j` of `Session::kv` (first and second cache), which keeps every
/// paged cache the K/V caches' length and row layout.
fn q4_index<T>(kv: &[(T, T)], n_attn: usize, ai: usize) -> &T {
    let (a, z) = &kv[n_attn + ai / 2];
    if ai.is_multiple_of(2) { a } else { z }
}

/// `attention_sparse` of attention layer `ai` over `q4.sel` (`shape.tokens` rows of `sel_len`).
/// With K/V rows in host memory (streamed), a step of up to [`GATHER_TOKENS`] queries gathers its
/// selected rows into `q4.gather` and attends those; a wider one first uploads the layer's host
/// rows into the staging chunks its cache maps there.
#[allow(clippy::too_many_arguments)]
fn q4_attend_selected<B: Backend>(
    b: &B,
    s: &mut Session<B>,
    qn: &B::Buffer,
    out: &mut B::Buffer,
    q4: &mut Q4Bufs<B>,
    ai: usize,
    sel_len: usize,
    shape: AttnShape,
) -> Result<()> {
    let t = shape.tokens;
    if s.kv_streamed() {
        if t <= GATHER_TOKENS {
            if q4.gather.is_none() {
                let n = GATHER_TOKENS * sel_len;
                q4.gather = Some([b.alloc(n * s.kv_row)?, b.alloc(n * s.kv_row)?, b.alloc(n)?]);
            }
            let st = s.stream().expect("streamed");
            let (fk, fv) = &st.far[ai];
            let (kc, vc) = &s.kv[ai];
            let [kg, vg, sg] = q4.gather.as_mut().expect("allocated above");
            let gs = KvGatherShape {
                tokens: t,
                sel_len,
                row_slots: s.kv_row,
                rows: s.capacity,
                split: st.split,
            };
            b.kv_gather(kc, vc, fk, fv, &q4.sel, kg, vg, sg, gs)?;
            // The compact pair's rows are the entries: every query may see all of them.
            let compact = AttnShape {
                pos0: gs.out_rows() - t,
                ..shape
            };
            return b.attention_sparse(qn, kg, vg, sg, sel_len, out, compact);
        }
        s.stream_upload(b, ai)?;
    }
    let (kc, vc) = &s.kv[ai];
    b.attention_sparse(qn, kc, vc, &q4.sel, sel_len, out, shape)
}

/// [`q4_index`], mutable.
fn q4_index_mut<T>(kv: &mut [(T, T)], n_attn: usize, ai: usize) -> &mut T {
    let (a, z) = &mut kv[n_attn + ai / 2];
    if ai.is_multiple_of(2) { a } else { z }
}

impl<B: Backend> Qwen35Text<B> {
    pub(super) fn q4(&self) -> &super::config::Qwen4Ext {
        self.cfg.qwen4.as_ref().expect("Qwen4 model")
    }

    /// The Qwen4 workspace buffers for `t` rows (None for Qwen3.5).
    /// `wide` allocates a buffer of `t` rows of the given f32 slots: the order of its calls is
    /// [`Q4Bufs::elastic_bufs`]'s.
    pub(super) fn q4_bufs(
        &self,
        b: &B,
        t: usize,
        wide: &mut impl FnMut(&B, usize) -> Result<B::Buffer>,
    ) -> Result<Option<Q4Bufs<B>>> {
        let Some(q) = &self.cfg.qwen4 else {
            return Ok(None);
        };
        let c = &self.cfg;
        let a = |n: usize| b.alloc(n.max(1));
        let (embed, hist) = match &q.ple {
            Some(p) => (p.embed_dim(), p.history()),
            None => (1, 1),
        };
        let sel_len = q.qsa.budget + q.qsa.ratio - 1;
        let (r, rb, xn, gate) = (
            wide(b, c.wide())?,
            wide(b, c.wide().div_ceil(2))?,
            wide(b, c.wide())?,
            wide(b, c.wide())?,
        );
        let (ple_e, ple_val, ple_gv) = (wide(b, embed)?, wide(b, c.hidden)?, wide(b, c.wide())?);
        let (ik, iq, iqn, sel) = (
            wide(b, q.qsa.dim)?,
            wide(b, q.qsa.heads * q.qsa.dim)?,
            wide(b, q.qsa.heads * q.qsa.dim)?,
            wide(b, sel_len)?,
        );
        Ok(Some(Q4Bufs {
            r,
            rb,
            rb_mode: false,
            r_live: true,
            ple_ahead: false,
            xn,
            gate,
            lo: a(t * q.hc_rank)?,
            inj: a(t * q.streams)?,
            inj_ffn: a(t * q.streams)?,
            ids: a(t)?,
            hist: a(2)?,
            ple_e,
            ple_val,
            ple_gv,
            ple_prev: a(hist * c.wide())?,
            ik,
            iq,
            iqn,
            sel,
            scratch: None,
            vscratch: None,
            graph_step: false,
            block_pos: a(3 * t.div_ceil(q.qsa.ratio) + 3)?,
            feat_tmp: None,
            score: ScoreBufs::default(),
            gather: None,
            fused: None,
        }))
    }

    /// The Qwen4 session state: the QSA index caches, two attention layers to one more KV pair
    /// (as long as the K/V caches, paged with them; see [`q4_index`]), and two more `conv` entries
    /// (the PLE convolution history, then the n-gram context: two ids, `eos` for none).
    pub(super) fn q4_session_state(
        &self,
        b: &B,
        kv_len: usize,
        paged: bool,
        kv: &mut Vec<(B::Buffer, B::Buffer)>,
        conv: &mut Vec<B::Buffer>,
    ) -> Result<()> {
        let Some(q) = &self.cfg.qwen4 else {
            return Ok(());
        };
        for _ in 0..self.cfg.attention_layers().div_ceil(2) {
            kv.push(if paged {
                (b.alloc_virtual(kv_len)?, b.alloc_virtual(kv_len)?)
            } else {
                (b.alloc(kv_len)?, b.alloc(kv_len)?)
            });
        }
        if let Some(p) = &q.ple {
            conv.push(b.alloc(p.history() * self.cfg.wide())?);
            let mut hist = b.alloc(2)?;
            let eos = f32::from_bits(p.eos);
            b.write_at(&mut hist, 0, &[eos, eos])?;
            conv.push(hist);
        }
        Ok(())
    }

    /// Checks the session's row width holds a bf16 index key (the QSA caches share its rows).
    pub(super) fn q4_check_kv_row(&self, kv_row: usize) -> Result<()> {
        if let Some(q) = &self.cfg.qwen4 {
            if 2 * kv_row < q.qsa.dim {
                return Err(Error::Unsupported(format!(
                    "Qwen4: a KV row of {kv_row} slots cannot hold a {}-dim bf16 index key",
                    q.qsa.dim
                )));
            }
        }
        Ok(())
    }

    /// `ws.h = mix(R)` and the mixer's inject logits for rows `0 .. t` of `r`: the attention
    /// mixer's into `inj`, the FFN mixer's into `inj_ffn`. With `combine`, the previous block's
    /// write-back `R += y · 2 sigmoid(logits)` (the other mixer's logits) runs first, inside
    /// `hc_lo`.
    #[allow(clippy::too_many_arguments)]
    fn hc_pre(
        &self,
        b: &B,
        hc: &HcWeights,
        q4: &mut Q4Bufs<B>,
        h: &mut B::Buffer,
        y: &B::Buffer,
        ffn: bool,
        combine: bool,
        t: usize,
    ) -> Result<()> {
        let Q4Bufs {
            r,
            rb,
            rb_mode,
            r_live,
            xn,
            lo,
            gate,
            inj,
            inj_ffn,
            ..
        } = q4;
        let (out, prev) = if ffn {
            (inj_ffn, &*inj)
        } else {
            (inj, &*inj_ffn)
        };
        let combine = combine.then(|| HcCombineIn {
            y,
            inject: prev,
            inject_ld: self.q4().streams,
            inject_col: 0,
        });
        let inj = hc.inject.as_ref().map(|_| out);
        let bf = rb_mode.then(|| (rb, std::mem::replace(r_live, false)));
        self.hc_premix(b, hc, r, bf, xn, lo, gate, inj, combine, h, t)
    }

    /// The HC pre-mix shape of `t` rows.
    fn hc_shape(&self, t: usize) -> HcPreShape {
        HcPreShape {
            rows: t,
            streams: self.q4().streams,
            dim: self.cfg.hidden,
            eps: self.cfg.eps,
        }
    }

    /// Makes `r` hold the residual (widening `rb` when it is the live copy).
    fn q4_r_live(&self, b: &B, q4: &mut Q4Bufs<B>, t: usize) -> Result<()> {
        if q4.rb_mode && !q4.r_live {
            b.bf16_to_f32(&q4.rb, &mut q4.r, t * self.cfg.wide())?;
            q4.r_live = true;
        }
        Ok(())
    }

    /// One hyper-connection mix of `t` rows of `r` into `out` (`[t, hidden]`): per-stream norm into
    /// `xn`, down + SiLU into `lo`, the inject gates into `inj` (when the mixer has them), up into
    /// `gate` (scratch), mix: `hc_premix` (`hc_lo` + `hc_mix_up`; `xn`, `lo` and `gate` are scratch
    /// after it); backends without the fused ops run the six-op sequence.
    #[allow(clippy::too_many_arguments)]
    fn hc_premix(
        &self,
        b: &B,
        hc: &HcWeights,
        r: &mut B::Buffer,
        bf: Option<(&mut B::Buffer, bool)>,
        xn: &mut B::Buffer,
        lo: &mut B::Buffer,
        gate: &mut B::Buffer,
        inj: Option<&mut B::Buffer>,
        combine: Option<HcCombineIn<'_, B::Buffer>>,
        out: &mut B::Buffer,
        t: usize,
    ) -> Result<()> {
        let w = &self.w;
        let shape = self.hc_shape(t);
        let inject_view = hc.inject.as_ref().map(|d| w.view(d));
        let inject = match (&inject_view, inj) {
            (Some(v), Some(buf)) => Some((v, buf)),
            _ => None,
        };
        if let Some((rb, r_live)) = bf {
            return b.hc_premix_bf16r(
                rb,
                r,
                r_live,
                w.param(hc.norm),
                &w.view(&hc.down),
                &w.view(&hc.up),
                inject,
                combine,
                xn,
                lo,
                gate,
                out,
                shape,
            );
        }
        b.hc_premix(
            r,
            w.param(hc.norm),
            &w.view(&hc.down),
            &w.view(&hc.up),
            inject,
            combine,
            xn,
            lo,
            gate,
            out,
            shape,
        )
    }

    /// The FFN block's write-back `R += y · 2 sigmoid(inj_ffn)` per stream on its own, for a
    /// reader of `R` other than the next layer's `hc_lo` (the PLE layer, the final mixer).
    fn hc_post(&self, b: &B, q4: &mut Q4Bufs<B>, y: &B::Buffer, t: usize) -> Result<()> {
        let q = self.q4();
        self.q4_r_live(b, q4, t)?;
        b.hc_combine(
            &mut q4.r,
            y,
            &q4.inj_ffn,
            HcCombineShape {
                rows: t,
                streams: q.streams,
                dim: self.cfg.hidden,
                inject_ld: q.streams,
                inject_col: 0,
            },
        )
    }

    /// The final mixer of row `row` of the residual into `out` (`[hidden]`): what the head reads.
    pub(super) fn q4_final_row(&self, b: &B, ws: &mut Workspace<B>, row: usize) -> Result<()> {
        let (c, w) = (&self.cfg, &self.w);
        let wide = c.wide();
        let hc = w.final_hc.as_ref().expect("Qwen4 weights have a final mixer");
        let Workspace { q4, last, last_n, .. } = ws;
        let q4 = q4.as_mut().expect("Qwen4 workspace");
        let q = self.q4();
        // The last row goes to row 0 of `ple_gv` (free between chunks), then through the mixer.
        b.copy(&q4.r, row * wide, &mut q4.ple_gv, 0, wide)?;
        let _ = (last, q);
        let Q4Bufs { ple_gv, xn, lo, gate, .. } = q4;
        self.hc_premix(b, hc, ple_gv, None, xn, lo, gate, None, None, last_n, 1)
    }

    /// One chunk of a Qwen4 model; see [`Self::chunk`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn chunk_qwen4(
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
        let (c, w) = (&self.cfg, &self.w);
        let q = *self.q4();
        let t = ids.len();
        let pos0 = s.pos;
        // A chunk that is not a verify moves the session past the DSpine2 taps.
        if !s.spec.as_ref().is_some_and(|sp| sp.recording) {
            if let Some(c) = s.dsp2.as_mut() {
                c.invalidate();
            }
        }
        let (hd, wide) = (c.hidden, c.wide());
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
        // A lookup an earlier chunk queued ahead and never joined (it failed in between) must not
        // overlap this chunk's writes to its buffers.
        b.ple_join()?;
        // A paged n-gram table: the chunk's pages resident before its lookup is queued. Recorded
        // steps prepare before recording (outside it, the context read waits for the device).
        if q.ple.is_some() && self.w.ple_table.as_ref().is_some_and(|tb| tb.tier.is_some()) {
            let prepared = s.q4.ple_ready.take() == Some((pos0, t));
            if !prepared {
                if ws.q4.as_ref().is_some_and(|q4| q4.graph_step) {
                    return Err(Error::Config(
                        "PLE cache: a recorded step's n-gram pages were not prepared".into(),
                    ));
                }
                self.ple_prepare(b, s, ws, ids)?;
                s.q4.ple_ready = None;
            }
        }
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
        let axis_positions: Option<Vec<u32>> = positions.map(|p| {
            (0..3)
                .flat_map(|a| p.iter().map(move |tri| tri[a]))
                .collect()
        });
        let rope_pos0 = match axis_positions {
            Some(_) => 0,
            None => usize::try_from(pos0 as i64 + s.rope_delta)
                .map_err(|_| Error::Shape("negative rotary position".into()))?,
        };
        // The residual starts as `streams` copies of the embedding.
        {
            let q4 = ws.q4.as_mut().expect("Qwen4 workspace");
            for k in 0..q.streams {
                b.copy2d(
                    &ws.x,
                    &mut q4.r,
                    Copy2dShape {
                        rows: t,
                        cols: hd,
                        src_offset: 0,
                        src_stride: hd,
                        dst_offset: k * hd,
                        dst_stride: wide,
                    },
                )?;
            }
            // Prefill chunks keep the residual in bf16 between the layers where served.
            q4.rb_mode = !q4.graph_step && b.serves_hc_bf16r(&self.hc_shape(t));
            q4.r_live = true;
            // Token ids for the PLE hash: the slot already holds them, host ids are staged.
            if q.ple.is_some() {
                if let Ids::Host(ids) = ids {
                    let bits: Vec<f32> = ids.iter().map(|&i| f32::from_bits(i)).collect();
                    b.write_at(&mut q4.ids, 0, &bits)?;
                }
            }
        }
        let n_gdn = s.ssm.len();
        let n_attn = c.attention_layers();
        // Prefill chunks queue the PLE lookup (host table reads over PCIe) ahead, to overlap the
        // layers before the PLE block.
        if let Some(pc) = &q.ple {
            let recording = s.spec.as_ref().is_some_and(|sp| sp.recording);
            let q4 = ws.q4.as_ref().expect("Qwen4 workspace");
            if t > self.fuse_rows && !q4.graph_step && !recording {
                self.ple_lookup(b, s, ws, pc, ids, t, n_gdn, true)?;
                ws.q4.as_mut().expect("Qwen4 workspace").ple_ahead = true;
            }
        }
        let (mut ai, mut gi) = (0, 0);
        for (li, l) in w.layers.iter().enumerate() {
            if GRAPH_SEGMENT_STARTS.contains(&li) {
                b.graph_break()?;
            }
            let hc = l.hc.as_ref().expect("Qwen4 layer has hyper-connections");
            // The previous layer's FFN write-back is folded into this layer's first hc_lo, unless
            // the PLE block reads R before it.
            let mut pending = li > 0;
            if let (Some(pw), Some(pc)) = (&hc.ple, &q.ple) {
                if pending {
                    let Workspace { q4, y, .. } = &mut *ws;
                    self.hc_post(b, q4.as_mut().expect("Qwen4 workspace"), y, t)?;
                    pending = false;
                }
                self.q4_r_live(b, ws.q4.as_mut().expect("Qwen4 workspace"), t)?;
                self.ple_block(b, s, ws, pw, pc, ids, pos0, t, &cuts, snaps, n_gdn)?;
            }
            {
                let Workspace { q4, h, y, .. } = &mut *ws;
                let q4 = q4.as_mut().expect("Qwen4 workspace");
                self.hc_pre(b, &hc.attn, q4, h, y, false, pending, t)?;
            }
            if s.spec.as_ref().is_some_and(|sp| sp.recording) {
                if let Some(c) = s.dsp2.as_mut() {
                    c.capture_input(b, &ws.h, 0, li, t)?;
                }
            }
            if li > 0 {
                self.capture_features_from_h(b, ws, li - 1, t)?;
            }
            match &l.mixer {
                Mixer::Gdn {
                    qkv,
                    z,
                    ab,
                    out,
                    conv,
                    a_log,
                    dt_bias,
                    norm,
                    ..
                } => {
                    // A verify window's qkv and a/b rows go to the session's record, and its
                    // recurrences advance into scratch state (the session keeps the state before
                    // the window; commit replays the kept prefix).
                    let Session { spec, conv: s_conv, ssm: s_ssm, q4_spec, .. } = &mut *s;
                    let recording = spec.as_ref().is_some_and(|sp| sp.recording);
                    let (qkv_buf, ab_buf, mut state_out) =
                        match (recording, q4_spec.as_mut(), ws.spec_state.as_mut()) {
                            (true, Some(rec), Some((sc, ss))) => {
                                let Q4Spec { qkv: rq, conv_out: ro, ab: ra, .. } = &mut **rec;
                                (&mut rq[gi], &mut ra[gi], Some((sc, ss, &mut ro[gi])))
                            }
                            _ => (&mut ws.qkv, &mut ws.ab, None),
                        };
                    // Prefill chunks (not a recorded verify window) on a backend serving it: qkv,
                    // z and the recurrence's output as bf16 (in their f32 buffers, two per slot).
                    let bf = state_out.is_none()
                        && c.gdn_sigmoid_gate
                        && !c.gdn_v_tiled
                        && b.gdn_bf16(t);
                    let bf = gdn_projections(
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
                        bf,
                    )?;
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
                            None if bf => b.conv1d_silu_gated_delta_net_bf16(
                                qkv_buf,
                                cw,
                                &mut s_conv[gi],
                                ab_buf,
                                al,
                                dt,
                                &mut s_ssm[gi],
                                &mut ws.o,
                                cs,
                                gs,
                            )?,
                            Some((sc, ss, so)) => {
                                b.conv1d_silu_from(qkv_buf, cw, &s_conv[gi], sc, so, cs)?;
                                b.gated_delta_net_out(so, ab_buf, al, dt, &s_ssm[gi], ss, &mut ws.o, gs)?;
                            }
                            None => b.conv1d_silu_gated_delta_net(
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
                            )?,
                        }
                        for cp in snaps.iter_mut().filter(|cp| cp.pos == pos0 + end) {
                            cp.put_layer(b, gi, &s_conv[gi], &s_ssm[gi])?;
                        }
                        row0 = end;
                    }
                    let rows = t * c.gdn_v_heads;
                    if bf {
                        b.rms_norm_sigmoid_gated_linear_bf16(
                            &ws.o,
                            w.param(*norm),
                            &ws.z,
                            rows,
                            c.gdn_v_dim,
                            c.eps,
                            NormKind::Plain,
                            &w.view(out),
                            &mut ws.y,
                            t,
                        )?;
                    } else {
                        let tiled = tile_v_heads(b, c, ws, t)?;
                        let o = if tiled { &ws.conv_out } else { &ws.o };
                        if c.gdn_sigmoid_gate {
                            // y = out(plain_rmsnorm(o) * sigmoid(z)); z is scratch after it.
                            b.rms_norm_sigmoid_gated_linear(
                                o,
                                w.param(*norm),
                                &mut ws.z,
                                rows,
                                c.gdn_v_dim,
                                c.eps,
                                NormKind::Plain,
                                &w.view(out),
                                &mut ws.y,
                                t,
                            )?;
                        } else {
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
                    self.qsa_mixer(b, s, ws, &l.mixer, ai, n_attn, (t, pos0), rope, positions, None)?;
                    if s.spec.as_ref().is_some_and(|sp| sp.recording) {
                        if let Some(c) = s.dsp2.as_mut() {
                            let q4 = ws.q4.as_ref().expect("Qwen4 workspace");
                            let dense = (pos0 + t) / q.qsa.ratio <= q.qsa.budget / q.qsa.ratio;
                            c.capture_sel(b, (!dense).then_some(&q4.sel), 0, li, t)?;
                        }
                    }
                    ai += 1;
                }
            }
            {
                let Workspace { q4, h, y, .. } = &mut *ws;
                let q4 = q4.as_mut().expect("Qwen4 workspace");
                self.hc_pre(b, &hc.ffn, q4, h, y, true, true, t)?;
            }
            self.mlp(b, ws, l, t, HTwin::NONE)?;
        }
        if !w.layers.is_empty() {
            // The last FFN write-back: the final mixer reads R.
            let Workspace { q4, y, .. } = &mut *ws;
            self.hc_post(b, q4.as_mut().expect("Qwen4 workspace"), y, t)?;
        }
        // The draft conditioning after the last layer is the final mixer's input mix; DFlash2 on
        // Qwen4 captures layers whose L + 1 exists, so nothing more to capture here.
        if ws.keep_rows && ws.rows {
            // The rows the head reads: the final mixer's output (no norm after it).
            let Workspace { q4, rows_hidden, resid, .. } = &mut *ws;
            let q4 = q4.as_mut().expect("Qwen4 workspace");
            // MTP's stem reads the residual streams themselves.
            if w.mtp.is_some() {
                b.copy(&q4.r, 0, resid, 0, t * wide)?;
            }
            self.q4_final_rows(b, q4, rows_hidden, t)?;
        }
        // The open block's first rotary position, for pooling it once it completes.
        let end = pos0 + t;
        if !end.is_multiple_of(q.qsa.ratio) {
            let blk = end / q.qsa.ratio;
            let first = blk * q.qsa.ratio;
            if first >= pos0 {
                s.q4.open_rope = positions.map(|p| (blk, p[first - pos0]));
            }
        } else {
            s.q4.open_rope = None;
        }
        s.pos += t;
        Ok(())
    }

    /// Copies `ws.h` (the mix layer `li + 1`'s attention reads) into the DFlash features when
    /// layer `li` is captured: Qwen4's DFlash2 conditions on the attention_hc boundary.
    fn capture_features_from_h(&self, b: &B, ws: &mut Workspace<B>, li: usize, t: usize) -> Result<()> {
        let hd = self.cfg.hidden;
        if let Some(j) = ws.capture.iter().position(|&x| x == li) {
            let cols = ws.capture.len() * hd;
            let f = ws.features.as_mut().expect("allocated with capture");
            b.copy2d(
                &ws.h,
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

    /// For a paged n-gram table, makes the pages of the next chunk's lookup resident and marks the
    /// session ready for that chunk (`Q4Session::ple_ready`). Reads the session's n-gram context
    /// (and a device-slot step's ids) back, which waits for the device: no lookup queued earlier
    /// still reads the cache while slots are reused. Without waiting when the caller gave the
    /// context and every page is resident. `VELOX_PLE_CHECK=1` compares a given context with the
    /// device's.
    pub(super) fn ple_prepare(&self, b: &B, s: &mut Session<B>, ws: &Workspace<B>, ids: Ids<'_>) -> Result<()> {
        let Some(tier) = self.w.ple_table.as_ref().and_then(|tb| tb.tier.as_ref()) else {
            return Ok(());
        };
        let n_gdn = s.ssm.len();
        let mut ctx = [0f32; 2];
        if let (Some(before), Ids::Host(ids)) = (s.q4.ple_context.take(), &ids) {
            if std::env::var_os("VELOX_PLE_CHECK").is_some() {
                b.download(&s.conv[n_gdn + 1], &mut ctx)?;
                if ctx.map(f32::to_bits) != before {
                    return Err(Error::Backend(format!(
                        "n-gram context at {}: given {before:?}, device {:?}",
                        s.pos,
                        ctx.map(f32::to_bits)
                    )));
                }
            }
            s.q4.ple_before = Some(before);
            let seq: Vec<u32> = before.iter().chain(ids.iter()).copied().collect();
            if tier.ensure_running(&seq)? {
                s.q4.ple_ready = Some((s.pos, ids.len()));
                return Ok(());
            }
        }
        b.download(&s.conv[n_gdn + 1], &mut ctx)?;
        s.q4.ple_before = Some(ctx.map(f32::to_bits));
        let mut seq: Vec<u32> = ctx.iter().map(|v| v.to_bits()).collect();
        match ids {
            Ids::Host(ids) => seq.extend_from_slice(ids),
            Ids::Slot(n) => {
                let mut v = vec![0f32; n];
                b.download(&ws.next_id, &mut v)?;
                seq.extend(v.iter().map(|x| x.to_bits()));
            }
        }
        // The pages are read while the device runs what comes before the lookup, which waits for
        // them (`ple_lookup`).
        tier.begin(&seq)?;
        s.q4.ple_ready = Some((s.pos, ids.len()));
        Ok(())
    }

    /// The PLE n-gram rows of the chunk's ids into `ple_e` (and the n-gram context after them into
    /// `hist`), in order or queued `ahead` ([`Backend::ple_embed_ahead`]).
    #[allow(clippy::too_many_arguments)]
    fn ple_lookup(
        &self,
        b: &B,
        s: &Session<B>,
        ws: &mut Workspace<B>,
        pc: &super::config::PleConfig,
        ids: Ids<'_>,
        t: usize,
        n_gdn: usize,
        ahead: bool,
    ) -> Result<()> {
        let table = self.w.ple_table.as_ref().expect("Qwen4 PLE table");
        if let Some(tier) = &table.tier {
            tier.finish()?;
        }
        let Workspace { q4, next_id, .. } = &mut *ws;
        let q4 = q4.as_mut().expect("Qwen4 workspace");
        let ids_buf: &B::Buffer = match ids {
            Ids::Host(_) => &q4.ids,
            Ids::Slot(_) => &*next_id,
        };
        let shape = PleEmbedShape {
            tokens: t,
            heads_per_ngram: pc.heads_per_ngram,
            row_dim: pc.row_dim,
            eos: pc.eos,
            shards: pc.shards,
            shard_rows: pc.shard_rows,
            shard_stride: table.shard_stride,
            rows_per_page: table.rows_per_page,
            row_bytes: table.row_bytes,
            page_map_bytes: table.paging().0,
            cache_pages: table.paging().1,
        };
        let hist_in = &s.conv[n_gdn + 1];
        let (tb, lut, ctl) = (&table.table, &table.lut, &table.ctl);
        if ahead {
            b.ple_embed_ahead(
                tb,
                lut,
                ctl,
                ids_buf,
                0,
                hist_in,
                &mut q4.hist,
                &mut q4.ple_e,
                shape,
            )
        } else {
            b.ple_embed(
                tb,
                lut,
                ctl,
                ids_buf,
                0,
                hist_in,
                &mut q4.hist,
                &mut q4.ple_e,
                shape,
            )
        }
    }

    /// The PLE block: `R += gated values + their dilated convolution`, from the n-gram rows of
    /// the chunk's ids. Fills the PLE entries of `snaps` inside the chunk.
    #[allow(clippy::too_many_arguments)]
    fn ple_block(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        pw: &PleWeights,
        pc: &super::config::PleConfig,
        ids: Ids<'_>,
        pos0: usize,
        t: usize,
        cuts: &[usize],
        snaps: &mut [Checkpoint<B>],
        n_gdn: usize,
    ) -> Result<()> {
        let (c, w) = (&self.cfg, &self.w);
        let q = self.q4();
        let (st, hd, wide) = (q.streams, c.hidden, c.wide());
        if std::mem::replace(
            &mut ws.q4.as_mut().expect("Qwen4 workspace").ple_ahead,
            false,
        ) {
            b.ple_join()?;
        } else {
            self.ple_lookup(b, s, ws, pc, ids, t, n_gdn, false)?;
        }
        let (conv_i, hist_i) = (n_gdn, n_gdn + 1);
        let q4 = ws.q4.as_mut().expect("Qwen4 workspace");
        // key -> ple_gv, value -> ple_val.
        b.linear(&q4.ple_e, &w.view(&pw.key), &mut q4.ple_gv, t)?;
        b.linear(&q4.ple_e, &w.view(&pw.value), &mut q4.ple_val, t)?;
        let hist = pc.history();
        let dshape = DilatedConvShape {
            tokens: t,
            channels: wide,
            width: pc.conv_width,
            dilation: pc.dilation,
        };
        let (nk, nq, nc) = (w.param(pw.norm_key), w.param(pw.norm_query), w.param(pw.norm_conv));
        let Q4Bufs { ple_gv, r, ple_val, xn, gate, .. } = &mut *q4;
        let recording = s.spec.as_ref().is_some_and(|sp| sp.recording);
        if recording {
            // A verify window: the convolution runs on a copy of the history and its input rows
            // (gn) go straight to the record for commit; the session keeps the history and
            // context before it.
            let rec = s.q4_spec.as_mut().expect("verify allocates the record");
            b.ple_mix(ple_gv, r, ple_val, nk, nq, nc, &mut rec.ple_gn, gate, t, st, hd, c.eps)?;
            b.copy(&s.conv[conv_i], 0, &mut rec.ple_state, 0, hist * wide)?;
            return b.conv1d_dilated_silu_add(
                &rec.ple_gn,
                w.param(pw.conv),
                &mut rec.ple_state,
                r,
                ple_gv,
                gate,
                dshape,
            );
        }
        // Gated values -> ple_gv, their norm (gn, the convolution input) -> xn.
        b.ple_mix(ple_gv, r, ple_val, nk, nq, nc, xn, gate, t, st, hd, c.eps)?;
        let snapping = cuts.len() > 1 || snaps.iter().any(|cp| cp.pos == pos0 + t);
        if snapping {
            b.copy(&s.conv[conv_i], 0, &mut q4.ple_prev, 0, hist * wide)?;
        }
        // r += gated values + the convolution (the snapshots below read neither).
        b.conv1d_dilated_silu_add(&q4.xn, w.param(pw.conv), &mut s.conv[conv_i], &mut q4.r, &q4.ple_gv, &mut q4.gate, dshape)?;
        if snapping {
            // The history at a cut `k`: the last `hist` rows of [previous history; gn rows].
            for &k in cuts {
                for cp in snaps.iter_mut().filter(|cp| cp.pos == pos0 + k) {
                    let dst = &mut cp.conv[conv_i];
                    for j in 0..hist {
                        let r = k + j;
                        if r < hist {
                            b.copy(&q4.ple_prev, r * wide, dst, j * wide, wide)?;
                        } else {
                            b.copy(&q4.xn, (r - hist) * wide, dst, j * wide, wide)?;
                        }
                    }
                    // The n-gram context at the cut: the two ids before it.
                    match ids {
                        Ids::Host(ids) if k == t => {
                            b.copy(&q4.hist, 0, &mut cp.conv[hist_i], 0, 2)?;
                            let _ = ids;
                        }
                        Ids::Host(ids) if k >= 2 => {
                            let ctx = [f32::from_bits(ids[k - 2]), f32::from_bits(ids[k - 1])];
                            b.write_at(&mut cp.conv[hist_i], 0, &ctx)?;
                        }
                        Ids::Host(ids) => {
                            // k == 1: the old context's newer id, then the chunk's first.
                            b.copy(&s.conv[hist_i], 1, &mut cp.conv[hist_i], 0, 1)?;
                            b.write_at(&mut cp.conv[hist_i], 1, &[f32::from_bits(ids[0])])?;
                        }
                        Ids::Slot(_) => {
                            return Err(Error::Unsupported(
                                "Qwen4: checkpoints inside a device-id step".into(),
                            ))
                        }
                    }
                }
            }
        }
        // The n-gram context moves past the chunk (after the snapshots read the old one).
        b.copy(&q4.hist, 0, &mut s.conv[hist_i], 0, 2)
    }

    /// Gated QSA attention of attention layer `ai` (of `n_attn`): `ws.h` to `ws.y`. Projections,
    /// norms and rotation as Qwen3.5's gated attention; the index key of every row is cached and
    /// each completed block pooled, and once a query's context outgrows the budget it attends only
    /// to its selection.
    #[allow(clippy::too_many_arguments)]
    fn qsa_mixer(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        mixer: &Mixer,
        ai: usize,
        n_attn: usize,
        (t, pos0): (usize, usize),
        rope: Rope<'_>,
        positions: Option<&[[u32; 3]]>,
        windows: Option<(usize, usize, &[[u32; 3]])>,
    ) -> Result<()> {
        let qw = self.qsa_project(b, ws, mixer, t, rope)?;
        match windows {
            None => self.qsa_attend(b, s, ws, qw, ai, n_attn, (t, pos0), positions)?,
            Some((n, len, pos)) => self.qsa_attend_windows(b, s, ws, qw, ai, n_attn, n, len, pos)?,
        }
        self.qsa_out(b, ws, mixer, t)
    }

    /// The output of [`Self::qsa_mixer`] once `ws.attn` holds every row's attention: gated by
    /// `ws.g` and projected into `ws.y`.
    fn qsa_out(&self, b: &B, ws: &mut Workspace<B>, mixer: &Mixer, t: usize) -> Result<()> {
        let Mixer::Attention { output, .. } = mixer else {
            return Err(Error::Config("qsa_out on a GDN layer".into()));
        };
        b.sigmoid_mul_linear(&mut ws.attn, &ws.g, &self.w.view(output), &mut ws.y, t)
    }

    /// The row-wise part of [`Self::qsa_mixer`]: q, gate, k, v and the index key and query of
    /// `ws.h`'s `t` rows, normed and rotated (`ws.qn`, `ws.g`, `ws.kn`, `ws.v`, `q4.ik`, `q4.iqn`).
    fn qsa_project<'m>(
        &self,
        b: &B,
        ws: &mut Workspace<B>,
        mixer: &'m Mixer,
        t: usize,
        rope: Rope<'_>,
    ) -> Result<&'m QsaWeights> {
        let (c, w) = (&self.cfg, &self.w);
        let q = *self.q4();
        let Mixer::Attention {
            query,
            gate,
            key,
            value,
            q_norm,
            k_norm,
            qsa,
            ..
        } = mixer
        else {
            return Err(Error::Config("qsa_mixer on a GDN layer".into()));
        };
        let qw: &QsaWeights = qsa
            .as_ref()
            .ok_or_else(|| Error::Config("Qwen4 attention without an indexer".into()))?;
        let q4 = ws.q4.as_mut().expect("Qwen4 workspace");
        // One linears call: q, gate, k, v and the index key and query.
        let part = |d: &WDesc| [LinearPart { w: w.view(d), col: 0 }];
        let (pq, pg, pk, pv, pik, piq) = (
            part(query),
            part(gate),
            part(key),
            part(value),
            part(&qw.index_key),
            part(&qw.index_query),
        );
        b.linears(
            &ws.h,
            None,
            None,
            &mut [
                LinearDst { y: &mut ws.q, ld: query.rows, parts: &pq },
                LinearDst { y: &mut ws.g, ld: gate.rows, parts: &pg },
                LinearDst { y: &mut ws.k, ld: key.rows, parts: &pk },
                LinearDst { y: &mut ws.v, ld: value.rows, parts: &pv },
                LinearDst { y: &mut q4.ik, ld: qw.index_key.rows, parts: &pik },
                LinearDst { y: &mut q4.iq, ld: qw.index_query.rows, parts: &piq },
            ],
            &mut ws.fused,
            t,
        )?;
        // Per-head norms and rotation of the attention queries/keys and the index queries.
        match rope {
            Rope::Axes(p) => {
                let shape = |heads, head_dim| RopePosShape {
                    tokens: t,
                    heads,
                    head_dim,
                    rotary_dim: c.rotary_dim,
                    theta: c.rope_theta,
                    axes: 3,
                    layout: RopeLayout::Interleaved,
                };
                b.graph_branches(3, &mut |i| {
                    let (x, norm, kind, y, heads, dim) = match i {
                        0 => (&ws.q, *q_norm, NormKind::Offset, &mut ws.qn, c.heads, c.head_dim),
                        1 => (&ws.k, *k_norm, NormKind::Offset, &mut ws.kn, c.kv_heads, c.head_dim),
                        _ => (&q4.iq, qw.index_query_norm, NormKind::Plain, &mut q4.iqn, q.qsa.heads, q.qsa.dim),
                    };
                    b.rms_norm(x, w.param(norm), y, t * heads, dim, c.eps, kind)?;
                    b.rope_positions(y, p, shape(heads, dim))
                })?;
            }
            Rope::At(rope_pos0) => {
                // One op for the three (rms_norm then rope of each, as above with positions).
                let part = |x, norm, kind, y, heads, head_dim| NormRopePart {
                    x,
                    x_ld: heads * head_dim,
                    x_col: 0,
                    norm: Some((norm, kind)),
                    y,
                    y_offset: 0,
                    heads,
                    head_dim,
                    rope: true,
                };
                let (qn, kn) = (w.param(*q_norm), w.param(*k_norm));
                b.norm_rope(
                    &mut [
                        part(&ws.q, qn, NormKind::Offset, &mut ws.qn, c.heads, c.head_dim),
                        part(
                            &ws.k,
                            kn,
                            NormKind::Offset,
                            &mut ws.kn,
                            c.kv_heads,
                            c.head_dim,
                        ),
                        part(
                            &q4.iq,
                            w.param(qw.index_query_norm),
                            NormKind::Plain,
                            &mut q4.iqn,
                            q.qsa.heads,
                            q.qsa.dim,
                        ),
                    ],
                    NormRopeShape {
                        tokens: t,
                        rotary_dim: c.rotary_dim,
                        pos0: rope_pos0,
                        theta: c.rope_theta,
                        eps: c.eps,
                    },
                )?;
            }
        }
        Ok(qw)
    }

    /// The part of [`Self::qsa_mixer`] after the projections: stores rows `0 .. t` of `ws.kn`,
    /// `ws.v` and the index keys at cache rows `pos0 ..`, pools the blocks they complete, and
    /// attends `ws.qn`'s rows (dense, or over the QSA selection of `q4.iqn`'s) into `ws.attn`.
    #[allow(clippy::too_many_arguments)]
    fn qsa_attend(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        qw: &QsaWeights,
        ai: usize,
        n_attn: usize,
        (t, pos0): (usize, usize),
        positions: Option<&[[u32; 3]]>,
    ) -> Result<()> {
        let (c, w) = (&self.cfg, &self.w);
        let q = *self.q4();
        let q4 = ws.q4.as_mut().expect("Qwen4 workspace");
        let kv_format = s.kv_format;
        let kv_row = s.kv_row;
        {
            let (kc, vc) = &mut s.kv[ai];
            b.kv_store(
                &ws.kn,
                &ws.v,
                kc,
                vc,
                KvStoreShape {
                    tokens: t,
                    kv_heads: c.kv_heads,
                    head_dim: c.head_dim,
                    pos0,
                    format: kv_format,
                },
            )?;
        }
        // Index cache: raw keys at every row; a completed block's pooled key replaces its last
        // row's (4b + 3), pooled in place.
        let (raw_stride, ratio) = (2 * kv_row, q.qsa.ratio);
        let (pooled_off, pooled_stride) = ((ratio - 1) * raw_stride, ratio * raw_stride);
        {
            let idx = q4_index_mut(&mut s.kv, n_attn, ai);
            b.store_rows_bf16(
                &q4.ik,
                idx,
                StoreRowsShape {
                    rows: t,
                    dim: q.qsa.dim,
                    row0: pos0,
                    stride: raw_stride,
                    offset: 0,
                },
            )?;
            let (b0, b1) = (pos0 / ratio, (pos0 + t) / ratio);
            if q4.graph_step {
                // One recording serves every position: always pool (0 blocks included), at
                // cache position + rope_delta (verify_qwen4 records only when that is right).
                let shape = QsaPoolShape {
                    block0: b0,
                    blocks: b1 - b0,
                    ratio,
                    dim: q.qsa.dim,
                    rotary_dim: c.rotary_dim,
                    theta: c.rope_theta,
                    eps: c.eps,
                    raw_offset: 0,
                    raw_stride,
                    pooled_offset: pooled_off,
                    pooled_stride,
                    bf16: true,
                    pos_delta: s.rope_delta,
                    axes: 3,
                };
                b.qsa_pool(None, w.param(qw.index_key_norm), None, idx, shape)?;
            } else if b1 > b0 {
                let blocks = b1 - b0;
                // Each block rotates at its first token's position: explicit ones (MRoPE) when the
                // chunk has them, else cache position + rope_delta.
                let explicit = positions.is_some()
                    || s.q4.open_rope.is_some_and(|(blk, _)| blk == b0);
                let mut shape = QsaPoolShape {
                    block0: b0,
                    blocks,
                    ratio,
                    dim: q.qsa.dim,
                    rotary_dim: c.rotary_dim,
                    theta: c.rope_theta,
                    eps: c.eps,
                    raw_offset: 0,
                    raw_stride,
                    pooled_offset: pooled_off,
                    pooled_stride,
                    bf16: true,
                    pos_delta: s.rope_delta,
                    axes: 3,
                };
                if explicit {
                    let mut tri = Vec::with_capacity(3 * blocks);
                    let first = |blk: usize| -> [u32; 3] {
                        let p = blk * ratio;
                        if p >= pos0 {
                            if let Some(pp) = positions {
                                return pp[p - pos0];
                            }
                        } else if let Some((ob, r)) = s.q4.open_rope {
                            if ob == blk {
                                return r;
                            }
                        }
                        let v = (p as i64 + s.rope_delta).max(0) as u32;
                        [v; 3]
                    };
                    let firsts: Vec<[u32; 3]> = (b0..b1).map(first).collect();
                    for a in 0..3 {
                        tri.extend(firsts.iter().map(|f| f32::from_bits(f[a])));
                    }
                    b.write_at(&mut q4.block_pos, 0, &tri)?;
                    shape.pos_delta = 0;
                    b.qsa_pool(None, w.param(qw.index_key_norm), Some(&q4.block_pos), idx, shape)?;
                } else {
                    b.qsa_pool(None, w.param(qw.index_key_norm), None, idx, shape)?;
                }
            }
        }
        let shape = AttnShape {
            tokens: t,
            heads: c.heads,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            pos0,
            kv: kv_format,
        };
        let sel = QsaSelectShape {
            tokens: t,
            heads: q.qsa.heads,
            dim: q.qsa.dim,
            pos0,
            ratio,
            budget: q.qsa.budget,
            pooled_offset: pooled_off,
            pooled_stride,
            bf16: true,
        };
        // Dense attention costs a row what it sees, a selection always the whole budget. On the shared kernels every
        // row goes by its own position, so that an answer does not depend on how wide the prompt's passes were; a
        // tuned pass goes as its last row does.
        let dense = if b.runs_shared_kernels() && !q4.graph_step {
            q.qsa.budget.saturating_sub(pos0).min(t)
        } else if sel.dense() {
            t
        } else {
            0
        };
        if dense > 0 {
            let (kc, vc) = &mut s.kv[ai];
            self.attend_cached(b, ws, kc, vc, kv_format, dense, AttnShape { tokens: dense, ..shape })?;
        }
        if dense < t {
            let q4 = ws.q4.as_mut().expect("Qwen4 workspace");
            let (t, pos0) = (t - dense, pos0 + dense);
            let (shape, sel) = (AttnShape { tokens: t, pos0, ..shape }, QsaSelectShape { tokens: t, pos0, ..sel });
            // The rows past the dense ones, as buffers of their own.
            let (qd, iqd) = (c.heads * c.head_dim, q.qsa.heads * q.qsa.dim);
            // SAFETY: dropped at the end of this call, and the buffers they look into are not used beside them.
            let tail = |buf: &B::Buffer, w: usize| {
                unsafe { b.alias(buf, dense * w, t * w) }
                    .ok_or_else(|| Error::Unsupported("Qwen4: shared kernels without buffer views".into()))
            };
            let mut views = if dense > 0 { Some((tail(&ws.qn, qd)?, tail(&ws.attn, qd)?, tail(&q4.iqn, iqd)?)) } else { None };
            let scratch = if q4.graph_step {
                q4.vscratch.as_mut().expect("verify_qwen4 allocates it")
            } else {
                let blocks = (pos0 + t) / ratio + 1;
                let need = t * blocks;
                if q4.scratch.as_ref().is_none_or(|x| b.len(x) < need) {
                    // Doubling, but never past what this chunk can need at the session's
                    // capacity: at 4096 rows x 72K that is 302 MiB, not the next power of two (512).
                    let most = t * (s.capacity / ratio + 1);
                    q4.scratch = Some(b.alloc(need.next_power_of_two().min(most).max(need))?);
                }
                q4.scratch.as_mut().expect("allocated above")
            };
            let pooled = q4_index(&s.kv, n_attn, ai);
            let (qn, attn, iqn) = match &mut views {
                Some((qn, attn, iqn)) => (&*qn, attn, &*iqn),
                None => (&ws.qn, &mut ws.attn, &q4.iqn),
            };
            b.qsa_select(iqn, pooled, &mut q4.sel, scratch, sel)?;
            if b.runs_shared_kernels() && !q4.graph_step && !s.kv_streamed() {
                let (kc, vc) = &s.kv[ai];
                b.attention_selected(qn, kc, vc, &q4.sel, sel.sel_len(), attn, shape)?;
            } else {
                q4_attend_selected(b, s, qn, attn, q4, ai, sel.sel_len(), shape)?;
            }
        }
        Ok(())
    }

    /// Dense attention of `t` queries in `ws.qn` over cache rows `0 .. pos0 + t` (already
    /// stored), into `ws.attn` (as [`Self::attend_rows`] after its store).
    #[allow(clippy::too_many_arguments)]
    fn attend_cached(
        &self,
        b: &B,
        ws: &mut Workspace<B>,
        kc: &mut B::Buffer,
        vc: &mut B::Buffer,
        kv_format: KvFormat,
        t: usize,
        shape: AttnShape,
    ) -> Result<()> {
        let c = &self.cfg;
        if kv_format != KvFormat::F32 && t > self.fuse_rows && b.attention_cached_direct(shape) {
            let (mut kf, mut vf) = (b.alloc(0)?, b.alloc(0)?);
            b.attention_cached(&ws.qn, kc, vc, &mut kf, &mut vf, &mut ws.attn, shape)
        } else if kv_format != KvFormat::F32 && t > self.fuse_rows {
            let rows = (shape.pos0 + t) * c.kv_dim();
            if ws.kv_f32.as_ref().is_none_or(|(k, _)| b.len(k) < rows) {
                // As long as dense attention ever gets, at once: growing with the prompts put a
                // device allocation on a request, 67 s under WSL with the card nearly full.
                let qsa = self.q4().qsa;
                let cap = rows.max((qsa.budget + qsa.ratio) * c.kv_dim());
                ws.kv_f32 = Some((b.alloc(cap)?, b.alloc(cap)?));
            }
            let (kf, vf) = ws.kv_f32.as_mut().expect("allocated above");
            b.attention_cached(&ws.qn, kc, vc, kf, vf, &mut ws.attn, shape)
        } else {
            b.attention(&ws.qn, kc, vc, &mut ws.attn, shape)
        }
    }
}

/// A Qwen4 session's speculative-verify record (allocated with its first verify): what `commit`
/// replays a kept prefix from. Each session has its own, so several sessions can be verified
/// before any of them is committed (`verify_batch`, `mixed_step`).
pub(super) struct Q4Spec<B: Backend> {
    /// Per GDN layer `[VERIFY_MAX, *]`: the window's raw qkv, conv outputs and a/b rows.
    qkv: Vec<B::Buffer>,
    conv_out: Vec<B::Buffer>,
    ab: Vec<B::Buffer>,
    /// The PLE convolution's normalised input rows of the window `[VERIFY_MAX, wide]`, the
    /// convolution history the window ran on (a copy; the session keeps the one before it) and
    /// two slots of scratch for the n-gram context.
    ple_gn: B::Buffer,
    ple_state: B::Buffer,
    hist_tmp: B::Buffer,
    /// The window's ids (the n-gram context after a kept prefix comes from them).
    ids: Vec<u32>,
}

impl<B: Backend> Qwen35Text<B> {
    fn q4_ensure_spec(&self, b: &B, s: &mut Session<B>) -> Result<()> {
        if s.q4_spec.is_some() {
            return Ok(());
        }
        let c = &self.cfg;
        let gdn = s.ssm.len();
        let rows = |n: usize| -> Result<Vec<B::Buffer>> {
            (0..gdn).map(|_| b.alloc(VERIFY_MAX * n)).collect()
        };
        let hist = self.q4().ple.map_or(1, |p| p.history());
        s.q4_spec = Some(Box::new(Q4Spec {
            qkv: rows(c.gdn_qkv())?,
            conv_out: rows(c.gdn_qkv())?,
            ab: rows(2 * c.gdn_v_heads)?,
            ple_gn: b.alloc(VERIFY_MAX * c.wide())?,
            ple_state: b.alloc(hist * c.wide())?,
            hist_tmp: b.alloc(2)?,
            ids: Vec::new(),
        }));
        Ok(())
    }

    /// The final mixer of rows `0 .. t` of the residual into `out` (`[t, hidden]`).
    fn q4_final_rows(&self, b: &B, q4: &mut Q4Bufs<B>, out: &mut B::Buffer, t: usize) -> Result<()> {
        let (c, w) = (&self.cfg, &self.w);
        let q = self.q4();
        let hc = w.final_hc.as_ref().expect("Qwen4 weights have a final mixer");
        let _ = (c, q);
        let Q4Bufs { r, xn, lo, gate, .. } = q4;
        self.hc_premix(b, hc, r, None, xn, lo, gate, None, None, out, t)
    }

    /// [`Self::verify`] of a Qwen4 model (the window's GDN rows go to the session's own record).
    /// Windows of up to [`STATIC_MAX_TOKENS`] are one recorded step per window length, capture,
    /// dense or sparse attention, KV bucket and session: every per-call value of the step
    /// (positions, ids, caches) is staged, and the QSA ops take one path at every position.
    pub(super) fn verify_qwen4(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        ids: &[u32],
        k: usize,
        limit: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let c = &self.cfg;
        self.verify_logits_qwen4(b, s, ws, ids)?;
        b.top_k(&ws.logits_rows, ids.len(), c.vocab, limit.min(c.vocab), k)
    }

    /// The first half of [`Self::verify`]: the pass and the selection of its candidates are
    /// queued, not waited for, so the caller can queue work on its features before
    /// [`Self::verify_wait`]. `false` (nothing done) for a model without such a path.
    pub fn verify_queue(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        ids: &[u32],
        k: usize,
        limit: usize,
    ) -> Result<bool> {
        if self.cfg.qwen4.is_none() {
            return Ok(false);
        }
        self.expert_tick(b, ws, ids.len())?;
        self.verify_logits_qwen4(b, s, ws, ids)?;
        let vocab = self.cfg.vocab;
        ws.queued = b.top_k_queue(&ws.logits_rows, ids.len(), vocab, limit.min(vocab), k, fused::VERIFY_TOP_K)?;
        Ok(true)
    }

    /// What [`Self::verify`] returns, for the last [`Self::verify_queue`] (of `rows` tokens, same
    /// `k` and `limit`).
    pub fn verify_wait(
        &self,
        b: &B,
        ws: &mut Workspace<B>,
        rows: usize,
        k: usize,
        limit: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let (vocab, limit) = (self.cfg.vocab, limit.min(self.cfg.vocab));
        let queued = match std::mem::take(&mut ws.queued) {
            true => b.top_k_wait(rows, limit, k, fused::VERIFY_TOP_K)?,
            false => None,
        };
        match queued {
            Some(all) => Ok(all),
            None => b.top_k(&ws.logits_rows, rows, vocab, limit, k),
        }
    }

    /// The forward pass of a verify window and the head over its rows, into `ws.logits_rows`
    /// (one recorded step when [`Self::q4_graphable`]).
    fn verify_logits_qwen4(&self, b: &B, s: &mut Session<B>, ws: &mut Workspace<B>, ids: &[u32]) -> Result<()> {
        let t = ids.len();
        if !self.q4_graphable(b, s, ws, t)? {
            self.verify_rows_qwen4(b, s, ws, ids)?;
            return b.linear(&ws.hidden, &self.w.view(&self.w.head), &mut ws.logits_rows, t);
        }
        self.verify_prep_qwen4(b, s, ws, ids)?;
        self.ple_prepare(b, s, ws, Ids::Host(ids))?;
        let qsa = self.q4().qsa;
        let dense = (s.pos + t) / qsa.ratio <= qsa.budget / qsa.ratio;
        let shape = t as u64 | u64::from(!ws.capture.is_empty()) << 9 | u64::from(dense) << 10;
        let key = graph_key(GRAPH_VERIFY, shape, s, Some(s.pos + t));
        ws.q4.as_mut().expect("Qwen4 workspace").graph_step = true;
        let r = b.graph(key, &mut || {
            self.verify_body_qwen4(b, s, ws, ids)?;
            b.linear(&ws.hidden, &self.w.view(&self.w.head), &mut ws.logits_rows, t)
        });
        ws.q4.as_mut().expect("Qwen4 workspace").graph_step = false;
        r
    }

    /// [`Self::score_windows`] of a Qwen4 model. Text windows share forward passes: the windows
    /// of a pass (longest first, each padded to the pass's longest) run from the session's state
    /// in one Qwen4 forward over all their rows, so every weight is read once per pass rather than
    /// once per window. Row-wise work (projections, hyper-connections, MoE, the head) takes all
    /// rows at once; the GDN recurrences run every window from the session's state (the
    /// `*_windows` ops); the PLE lookup and convolution see every window behind the session's
    /// n-gram context and history; the attention layers store and attend one window at a time at
    /// cache rows `s.pos ..`, as the serial path does, so QSA's selection is the same. Windows with
    /// images, or too long for a pass, go one at a time ([`Self::score_windows_qwen4_serial`]),
    /// as does everything under `VELOX_Q4_SERIAL_SCORE`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn score_windows_qwen4(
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
        static SERIAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let longest = windows.iter().map(|w| w.len()).max().unwrap_or(0);
        if *SERIAL.get_or_init(|| std::env::var_os("VELOX_Q4_SERIAL_SCORE").is_some())
            || (!media.is_empty() && media.len() != windows.len())
            || longest + 2 > ws.max_tokens
            || s.pos + longest > s.capacity
        {
            return self.score_windows_qwen4_serial(b, s, ws, sw, windows, media, targets, limit);
        }
        let n = targets.len();
        let mut order: Vec<usize> = (0..windows.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(windows[i].len()));
        let mut out = vec![0f32; windows.len() * n];
        let mut rest = &order[..];
        while let Some(&head) = rest.first() {
            let len = windows[head].len();
            // Each window takes `len` rows, and two more for its n-gram context in the PLE lookup.
            // At most SHARED_KERNEL_ROWS rows a pass: the engine may run it on the shared kernels.
            let rows = ws.max_tokens.min(SHARED_KERNEL_ROWS.max(len + 2));
            let k = (rows / (len + 2)).min(score_pass_windows()).clamp(1, rest.len());
            let (group, tail) = rest.split_at(k);
            self.score_pass_qwen4(b, s, ws, windows, media, group, len, targets, limit, &mut out)?;
            rest = tail;
        }
        Ok(out)
    }

    /// One pass of [`Self::score_windows_qwen4`]: windows `group` padded to `len` tokens, their
    /// scores into `out` (window-major). The session is left as it was (rows past `s.pos` hold
    /// nothing afterwards, as after a rejected verify).
    #[allow(clippy::too_many_arguments)]
    fn score_pass_qwen4(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        windows: &[&[u32]],
        media: &[Option<WindowMedia<'_, B::Buffer>>],
        group: &[usize],
        len: usize,
        targets: &[u32],
        limit: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let (c, w) = (&self.cfg, &self.w);
        let q = *self.q4();
        let (hd, wide) = (c.hidden, c.wide());
        let nwin = group.len();
        let t = nwin * len;
        let pos0 = s.pos;
        // Padding repeats a window's last token: rows after it do not change it (all causal).
        let mut ids = Vec::with_capacity(t);
        let mut last = Vec::with_capacity(nwin);
        for &wi in group {
            let win = windows[wi];
            last.push(ids.len() + win.len() - 1);
            ids.extend_from_slice(win);
            ids.resize(ids.len() + len - win.len(), win[win.len() - 1]);
        }
        s.prepare_kv(b, pos0, pos0 + len)?;
        self.expert_tick(b, ws, t)?;
        b.ple_join()?;
        b.embed(&ids, &w.view(&w.embed), &mut ws.x)?;
        // Every row's rotary position: a window with an image takes its MRoPE positions, a text
        // window the session's next ones; padding continues from the window's last.
        let base = pos0 as i64 + s.rope_delta;
        let mut win_pos: Vec<[u32; 3]> = Vec::with_capacity(t);
        for (k, &wi) in group.iter().enumerate() {
            let n = windows[wi].len();
            match media.get(wi).and_then(Option::as_ref) {
                Some(m) => {
                    // The image's vision embeddings replace its placeholder rows.
                    b.copy(m.embeds, m.row_offset * hd, &mut ws.x, (k * len + m.start) * hd, m.rows * hd)?;
                    win_pos.extend_from_slice(&m.positions[..n]);
                }
                None => win_pos.extend((0..n).map(|j| [(base + j as i64).max(0) as u32; 3])),
            }
            let last = win_pos[win_pos.len() - 1];
            win_pos.extend((1..=len - n).map(|d| last.map(|v| v + d as u32)));
        }
        {
            let q4 = ws.q4.as_mut().expect("Qwen4 workspace");
            for k in 0..q.streams {
                b.copy2d(
                    &ws.x,
                    &mut q4.r,
                    Copy2dShape {
                        rows: t,
                        cols: hd,
                        src_offset: 0,
                        src_stride: hd,
                        dst_offset: k * hd,
                        dst_stride: wide,
                    },
                )?;
            }
            // The residual stays f32 (the bf16 copy is a prefill-chunk path).
            q4.rb_mode = false;
            q4.r_live = true;
        }
        let n_gdn = s.ssm.len();
        let n_attn = c.attention_layers();
        if let Some(pc) = &q.ple {
            self.score_ple_lookup(b, s, ws, pc, &ids, nwin, len, n_gdn)?;
        }
        let axis: Vec<u32> = (0..3).flat_map(|a| win_pos.iter().map(move |p| p[a])).collect();
        let (mut ai, mut gi) = (0, 0);
        for (li, l) in w.layers.iter().enumerate() {
            let hc = l.hc.as_ref().expect("Qwen4 layer has hyper-connections");
            let mut pending = li > 0;
            if let (Some(pw), Some(pc)) = (&hc.ple, &q.ple) {
                if pending {
                    let Workspace { q4, y, .. } = &mut *ws;
                    self.hc_post(b, q4.as_mut().expect("Qwen4 workspace"), y, t)?;
                    pending = false;
                }
                self.score_ple_block(b, s, ws, pw, pc, nwin, len, n_gdn)?;
            }
            {
                let Workspace { q4, h, y, .. } = &mut *ws;
                let q4 = q4.as_mut().expect("Qwen4 workspace");
                self.hc_pre(b, &hc.attn, q4, h, y, false, pending, t)?;
            }
            match &l.mixer {
                Mixer::Gdn {
                    qkv,
                    z,
                    ab,
                    out: o_w,
                    conv,
                    a_log,
                    dt_bias,
                    norm,
                    ..
                } => {
                    let bf = gdn_projections(
                        b,
                        |d| w.view(d),
                        &ws.h,
                        None,
                        None,
                        (qkv, &mut ws.qkv),
                        (z, &mut ws.z),
                        (ab, &mut ws.ab),
                        &mut ws.conv_out,
                        t,
                        false,
                    )?;
                    if bf {
                        return Err(Error::Unsupported("Qwen4 scoring: bf16 GDN projections".into()));
                    }
                    let cs = ConvShape {
                        tokens: len,
                        channels: c.gdn_qkv(),
                        width: c.conv_width,
                        row0: 0,
                    };
                    let gs = GdnShape {
                        tokens: len,
                        k_heads: c.gdn_k_heads,
                        v_heads: c.gdn_v_heads,
                        k_dim: c.gdn_k_dim,
                        v_dim: c.gdn_v_dim,
                        row0: 0,
                    };
                    let (cw, al, dt) = (w.param(*conv), w.param(*a_log), w.param(*dt_bias));
                    b.conv1d_silu_windows(&ws.qkv, cw, &s.conv[gi], &mut ws.conv_out, cs, nwin)?;
                    b.gated_delta_net_windows(&ws.conv_out, &ws.ab, al, dt, &s.ssm[gi], &mut ws.o, gs, nwin)?;
                    let rows = t * c.gdn_v_heads;
                    let tiled = tile_v_heads(b, c, ws, t)?;
                    let o = if tiled { &ws.conv_out } else { &ws.o };
                    if c.gdn_sigmoid_gate {
                        b.rms_norm_sigmoid_gated_linear(
                            o,
                            w.param(*norm),
                            &mut ws.z,
                            rows,
                            c.gdn_v_dim,
                            c.eps,
                            NormKind::Plain,
                            &w.view(o_w),
                            &mut ws.y,
                            t,
                        )?;
                    } else {
                        b.rms_norm_gated(o, w.param(*norm), &mut ws.z, rows, c.gdn_v_dim, c.eps, NormKind::Plain)?;
                        b.linear(&ws.z, &w.view(o_w), &mut ws.y, t)?;
                    }
                    gi += 1;
                }
                Mixer::Attention { .. } => {
                    let rope = Rope::Axes(&axis);
                    let win = Some((nwin, len, &win_pos[..]));
                    self.qsa_mixer(b, s, ws, &l.mixer, ai, n_attn, (t, pos0), rope, None, win)?;
                    ai += 1;
                }
            }
            {
                let Workspace { q4, h, y, .. } = &mut *ws;
                let q4 = q4.as_mut().expect("Qwen4 workspace");
                self.hc_pre(b, &hc.ffn, q4, h, y, true, true, t)?;
            }
            self.mlp(b, ws, l, t, HTwin::NONE)?;
        }
        if !w.layers.is_empty() {
            let Workspace { q4, y, .. } = &mut *ws;
            self.hc_post(b, q4.as_mut().expect("Qwen4 workspace"), y, t)?;
        }
        self.score_head_qwen4(b, ws, &last, group, targets, limit, out)
    }

    /// The PLE n-gram rows of a scoring pass's windows (`ids`, `nwin` windows of `len`) into the
    /// score scratch: every window is looked up behind the session's n-gram context (two ids), as
    /// if it were the only one, in one lookup over `[context, window]` segments.
    #[allow(clippy::too_many_arguments)]
    fn score_ple_lookup(
        &self,
        b: &B,
        s: &Session<B>,
        ws: &mut Workspace<B>,
        pc: &super::config::PleConfig,
        ids: &[u32],
        nwin: usize,
        len: usize,
        n_gdn: usize,
    ) -> Result<()> {
        let table = self.w.ple_table.as_ref().expect("Qwen4 PLE table");
        let seg = len + 2;
        let hist_in = &s.conv[n_gdn + 1];
        let mut ctx = vec![0f32; b.len(hist_in)];
        b.download(hist_in, &mut ctx)?;
        let mut seg_ids = Vec::with_capacity(nwin * seg);
        for win in ids.chunks(len) {
            seg_ids.extend_from_slice(&ctx[..2]);
            seg_ids.extend(win.iter().map(|&i| f32::from_bits(i)));
        }
        if let Some(tier) = &table.tier {
            // The download above waited for the device; the lookup reads the session's context,
            // then every window's segment.
            let seq: Vec<u32> = ctx[..2].iter().chain(&seg_ids).map(|v| v.to_bits()).collect();
            tier.ensure(&seq)?;
        }
        let embed = pc.embed_dim();
        let q4 = ws.q4.as_mut().expect("Qwen4 workspace");
        b.write_at(&mut q4.ids, 0, &seg_ids)?;
        let Q4Bufs { ids: q_ids, score: sb, .. } = q4;
        let shape = PleEmbedShape {
            tokens: nwin * seg,
            heads_per_ngram: pc.heads_per_ngram,
            row_dim: pc.row_dim,
            eos: pc.eos,
            shards: pc.shards,
            shard_rows: pc.shard_rows,
            shard_stride: table.shard_stride,
            rows_per_page: table.rows_per_page,
            row_bytes: table.row_bytes,
            page_map_bytes: table.paging().0,
            cache_pages: table.paging().1,
        };
        let e = sized(b, &mut sb.ple_seg, nwin * seg * embed)?;
        let hist = sized(b, &mut sb.hist, 2)?;
        b.ple_embed(&table.table, &table.lut, &table.ctl, q_ids, 0, hist_in, hist, e, shape)?;
        let rows = sized(b, &mut sb.ple_rows, nwin * len * embed)?;
        b.copy2d(
            sb.ple_seg.as_ref().expect("allocated above"),
            rows,
            Copy2dShape {
                rows: nwin,
                cols: len * embed,
                src_offset: 2 * embed,
                src_stride: seg * embed,
                dst_offset: 0,
                dst_stride: len * embed,
            },
        )
    }

    /// [`Self::ple_block`] of a scoring pass: the rows looked up by [`Self::score_ple_lookup`], and
    /// the dilated convolution of every window behind the session's history (in groups of
    /// `[history, window]` segments), which it leaves as it was.
    #[allow(clippy::too_many_arguments)]
    fn score_ple_block(
        &self,
        b: &B,
        s: &Session<B>,
        ws: &mut Workspace<B>,
        pw: &PleWeights,
        pc: &super::config::PleConfig,
        nwin: usize,
        len: usize,
        n_gdn: usize,
    ) -> Result<()> {
        let (c, w) = (&self.cfg, &self.w);
        let q = self.q4();
        let (st, hd, wide) = (q.streams, c.hidden, c.wide());
        let t = nwin * len;
        let embed = pc.embed_dim();
        let hist = pc.history();
        let q4 = ws.q4.as_mut().expect("Qwen4 workspace");
        let Q4Bufs {
            score: sb,
            ple_e,
            ple_gv,
            ple_val,
            xn,
            r,
            gate,
            ..
        } = q4;
        b.copy(sb.ple_rows.as_ref().expect("score_ple_lookup ran"), 0, ple_e, 0, t * embed)?;
        b.linear(ple_e, &w.view(&pw.key), ple_gv, t)?;
        b.linear(ple_e, &w.view(&pw.value), ple_val, t)?;
        b.rms_norm_groups(ple_gv, w.param(pw.norm_key), xn, t, st, hd, c.eps)?;
        b.rms_norm_groups(r, w.param(pw.norm_query), gate, t, st, hd, c.eps)?;
        b.ple_gate(xn, gate, ple_val, ple_gv, t, st, hd)?;
        b.rms_norm_groups(ple_gv, w.param(pw.norm_conv), xn, t, st, hd, c.eps)?;
        // A segment's first `hist` rows are the session's history, so each window's rows see
        // exactly what they would after the prompt; the history rows' outputs are dropped.
        let seg = hist + len;
        let per = (SCORE_SEG_ROWS / seg).clamp(1, nwin);
        let state = &s.conv[n_gdn];
        let cin = sized(b, &mut sb.seg_in, per * seg * wide)?;
        let cout = sized(b, &mut sb.seg_out, per * seg * wide)?;
        let cst = sized(b, &mut sb.seg_state, hist * wide)?;
        let dshape = |g: usize| DilatedConvShape {
            tokens: g * seg,
            channels: wide,
            width: pc.conv_width,
            dilation: pc.dilation,
        };
        for g0 in (0..nwin).step_by(per) {
            let g = per.min(nwin - g0);
            for i in 0..g {
                b.copy(state, 0, cin, i * seg * wide, hist * wide)?;
            }
            b.copy2d(
                xn,
                cin,
                Copy2dShape {
                    rows: g,
                    cols: len * wide,
                    src_offset: g0 * len * wide,
                    src_stride: len * wide,
                    dst_offset: hist * wide,
                    dst_stride: seg * wide,
                },
            )?;
            b.copy(state, 0, cst, 0, hist * wide)?;
            b.conv1d_dilated_silu(cin, w.param(pw.conv), cst, cout, dshape(g))?;
            b.copy2d(
                cout,
                gate,
                Copy2dShape {
                    rows: g,
                    cols: len * wide,
                    src_offset: hist * wide,
                    src_stride: seg * wide,
                    dst_offset: g0 * len * wide,
                    dst_stride: len * wide,
                },
            )?;
        }
        b.add(r, ple_gv, t * wide)?;
        b.add(r, gate, t * wide)
    }

    /// The attention of a scoring pass after its projections (rows of `nwin` windows of `len` in
    /// `ws`): one window at a time, each stored at cache rows `s.pos ..` and attended there
    /// ([`Self::qsa_attend`]), outputs back in window order in `ws.attn`.
    #[allow(clippy::too_many_arguments)]
    fn qsa_attend_windows(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        qw: &QsaWeights,
        ai: usize,
        n_attn: usize,
        nwin: usize,
        len: usize,
        pos: &[[u32; 3]],
    ) -> Result<()> {
        let mut sb = std::mem::take(&mut ws.q4.as_mut().expect("Qwen4 workspace").score);
        let batched = if sb.no_batch || nwin == 1 {
            Ok(false)
        } else {
            match self.qsa_attend_windows_batched(b, s, ws, &mut sb, qw, ai, n_attn, nwin, len, pos) {
                Err(Error::Unsupported(_)) => {
                    sb.no_batch = true;
                    Ok(false)
                }
                r => r,
            }
        };
        let r = match batched {
            Ok(true) => Ok(()),
            Ok(false) => self.qsa_attend_windows_in(b, s, ws, &mut sb, qw, ai, n_attn, nwin, len, pos),
            Err(e) => Err(e),
        };
        ws.q4.as_mut().expect("Qwen4 workspace").score = sb;
        r
    }

    /// [`Self::qsa_attend_windows`] in one pass: window `w`'s rows go to cache rows
    /// `pos0 + w * seg ..` (`seg` = the prompt's open-block rows plus the window, in whole blocks),
    /// each window's first block starting with copies of the prompt's open-block index keys, so
    /// window `w`'s blocks are the logical ones `w * seg / ratio` blocks on. One store, one pool
    /// (each block rotated at its logical position), one [`Backend::qsa_select_windows`] and one
    /// sparse attention then serve every window. `Ok(false)` when the cache cannot hold the
    /// layout.
    #[allow(clippy::too_many_arguments)]
    fn qsa_attend_windows_batched(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        sb: &mut ScoreBufs<B>,
        qw: &QsaWeights,
        ai: usize,
        n_attn: usize,
        nwin: usize,
        len: usize,
        pos: &[[u32; 3]],
    ) -> Result<bool> {
        let (c, w) = (&self.cfg, &self.w);
        let q = *self.q4();
        let ratio = q.qsa.ratio;
        let pos0 = s.pos;
        let (b0, rt) = (pos0 / ratio, pos0 % ratio);
        let seg = (rt + len).div_ceil(ratio) * ratio;
        let m = seg / ratio;
        let end = b0 * ratio + nwin * seg;
        let t = nwin * len;
        let stored = (nwin - 1) * seg + len;
        if end > s.capacity {
            return Ok(false);
        }
        s.prepare_kv(b, pos0, end)?;
        let (kd, id) = (c.kv_heads * c.head_dim, q.qsa.dim);
        let kv_row = s.kv_row;
        let kv_format = s.kv_format;
        // The windows' rows `seg` apart (the gaps are rows nothing reads).
        let stage = |src: &B::Buffer, dst: &mut Option<B::Buffer>, cols: usize| -> Result<()> {
            let d = sized(b, dst, stored * cols)?;
            b.copy2d(
                src,
                d,
                Copy2dShape {
                    rows: nwin,
                    cols: len * cols,
                    src_offset: 0,
                    src_stride: len * cols,
                    dst_offset: 0,
                    dst_stride: seg * cols,
                },
            )
        };
        stage(&ws.kn, &mut sb.kn, kd)?;
        stage(&ws.v, &mut sb.v, kd)?;
        stage(&ws.q4.as_ref().expect("Qwen4 workspace").ik, &mut sb.ik, id)?;
        fn got<X>(x: &Option<X>) -> &X {
            x.as_ref().expect("allocated above")
        }
        {
            let (kc, vc) = &mut s.kv[ai];
            b.kv_store(
                got(&sb.kn),
                got(&sb.v),
                kc,
                vc,
                KvStoreShape {
                    tokens: stored,
                    kv_heads: c.kv_heads,
                    head_dim: c.head_dim,
                    pos0,
                    format: kv_format,
                },
            )?;
        }
        let raw_stride = 2 * kv_row;
        let (pooled_off, pooled_stride) = ((ratio - 1) * raw_stride, ratio * raw_stride);
        // Each block's rotary position: its logical first token's, a window token's own (MRoPE
        // with an image), else the prompt's (the open block's own when the prompt gave it one).
        let first = |wi: usize, k: usize| -> [u32; 3] {
            let p = (b0 + k) * ratio;
            if p >= pos0 && p - pos0 < len {
                return pos[wi * len + p - pos0];
            }
            match s.q4.open_rope {
                Some((ob, r)) if ob == b0 + k && p < pos0 => r,
                _ => [(p as i64 + s.rope_delta).max(0) as u32; 3],
            }
        };
        let firsts: Vec<[u32; 3]> = (0..nwin).flat_map(|wi| (0..m).map(move |k| (wi, k))).map(|(wi, k)| first(wi, k)).collect();
        let blocks = nwin * m;
        let mut tri = Vec::with_capacity(3 * blocks);
        for a in 0..3 {
            tri.extend(firsts.iter().map(|f| f32::from_bits(f[a])));
        }
        {
            let idx = q4_index_mut(&mut s.kv, n_attn, ai);
            b.store_rows_bf16(
                got(&sb.ik),
                idx,
                StoreRowsShape {
                    rows: stored,
                    dim: id,
                    row0: pos0,
                    stride: raw_stride,
                    offset: 0,
                },
            )?;
            if rt > 0 {
                // Windows 1.. start their first block with the prompt's open-block index keys
                // (window 0 has them in place): copies doubled in scratch, then one strided copy.
                let n = rt * kv_row;
                b.copy(idx, b0 * ratio * kv_row, sized(b, &mut sb.tail_a, (nwin - 1) * n)?, 0, n)?;
                sized(b, &mut sb.tail_b, (nwin - 1) * n)?;
                let mut have = 1;
                while have < nwin - 1 {
                    let k = have.min(nwin - 1 - have);
                    let (a, z) = (got(&sb.tail_a), sb.tail_b.as_mut().expect("allocated above"));
                    b.copy(a, 0, z, 0, have * n)?;
                    b.copy(a, 0, z, have * n, k * n)?;
                    have += k;
                    std::mem::swap(&mut sb.tail_a, &mut sb.tail_b);
                }
                b.copy2d(
                    got(&sb.tail_a),
                    idx,
                    Copy2dShape {
                        rows: nwin - 1,
                        cols: n,
                        src_offset: 0,
                        src_stride: n,
                        dst_offset: (b0 * ratio + seg) * kv_row,
                        dst_stride: seg * kv_row,
                    },
                )?;
            }
            let bp = sized(b, &mut sb.block_pos, tri.len())?;
            b.write_at(bp, 0, &tri)?;
            let shape = QsaPoolShape {
                block0: b0,
                blocks,
                ratio,
                dim: id,
                rotary_dim: c.rotary_dim,
                theta: c.rope_theta,
                eps: c.eps,
                raw_offset: 0,
                raw_stride,
                pooled_offset: pooled_off,
                pooled_stride,
                bf16: true,
                pos_delta: 0,
                axes: 3,
            };
            b.qsa_pool(None, w.param(qw.index_key_norm), Some(got(&sb.block_pos)), idx, shape)?;
        }
        let sel = QsaSelectShape {
            tokens: t,
            heads: q.qsa.heads,
            dim: id,
            pos0,
            ratio,
            budget: q.qsa.budget,
            pooled_offset: pooled_off,
            pooled_stride,
            bf16: true,
        };
        let scratch = sized(b, &mut sb.sel_scratch, t * ((pos0 + len) / ratio).max(1))?;
        let q4 = ws.q4.as_mut().expect("Qwen4 workspace");
        let pooled = q4_index(&s.kv, n_attn, ai);
        b.qsa_select_windows(&q4.iqn, pooled, &mut q4.sel, scratch, sel, len, seg)?;
        // Window w's queries reach row pos0 + w * seg + j; a first position of end - t keeps
        // every one of them inside what its row may see, and the rows read inside the cache.
        let shape = AttnShape {
            tokens: t,
            heads: c.heads,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            pos0: end - t,
            kv: kv_format,
        };
        q4_attend_selected(b, s, &ws.qn, &mut ws.attn, q4, ai, sel.sel_len(), shape)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn qsa_attend_windows_in(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        sb: &mut ScoreBufs<B>,
        qw: &QsaWeights,
        ai: usize,
        n_attn: usize,
        nwin: usize,
        len: usize,
        pos: &[[u32; 3]],
    ) -> Result<()> {
        let (c, q) = (&self.cfg, *self.q4());
        let pos0 = s.pos;
        let t = nwin * len;
        let (qd, kd) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let (id, iqd) = (q.qsa.dim, q.qsa.heads * q.qsa.dim);
        if nwin > 1 {
            let q4 = ws.q4.as_ref().expect("Qwen4 workspace");
            b.copy(&ws.qn, 0, sized(b, &mut sb.qn, t * qd)?, 0, t * qd)?;
            b.copy(&ws.kn, 0, sized(b, &mut sb.kn, t * kd)?, 0, t * kd)?;
            b.copy(&ws.v, 0, sized(b, &mut sb.v, t * kd)?, 0, t * kd)?;
            b.copy(&q4.ik, 0, sized(b, &mut sb.ik, t * id)?, 0, t * id)?;
            b.copy(&q4.iqn, 0, sized(b, &mut sb.iqn, t * iqd)?, 0, t * iqd)?;
            sized(b, &mut sb.attn, t * qd)?;
        }
        fn got<X>(x: &Option<X>) -> &X {
            x.as_ref().expect("allocated above")
        }
        for i in 0..nwin {
            // Window 0's rows are in place; the others come to rows 0 .. len.
            if i > 0 {
                b.copy(got(&sb.qn), i * len * qd, &mut ws.qn, 0, len * qd)?;
                b.copy(got(&sb.kn), i * len * kd, &mut ws.kn, 0, len * kd)?;
                b.copy(got(&sb.v), i * len * kd, &mut ws.v, 0, len * kd)?;
                let q4 = ws.q4.as_mut().expect("Qwen4 workspace");
                b.copy(got(&sb.ik), i * len * id, &mut q4.ik, 0, len * id)?;
                b.copy(got(&sb.iqn), i * len * iqd, &mut q4.iqn, 0, len * iqd)?;
            }
            self.qsa_attend(b, s, ws, qw, ai, n_attn, (len, pos0), Some(&pos[i * len..(i + 1) * len]))?;
            if nwin > 1 {
                b.copy(&ws.attn, 0, sb.attn.as_mut().expect("allocated above"), i * len * qd, len * qd)?;
            }
        }
        if nwin > 1 {
            b.copy(got(&sb.attn), 0, &mut ws.attn, 0, t * qd)?;
        }
        Ok(())
    }

    /// The scores of a scoring pass: the final mixer and head over each window's last row (`last`,
    /// rows of the pass), into `out` at the windows of `group`.
    #[allow(clippy::too_many_arguments)]
    fn score_head_qwen4(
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
        let wide = c.wide();
        let hc = w.final_hc.as_ref().expect("Qwen4 weights have a final mixer");
        let n = targets.len();
        let head_rows = VERIFY_MAX.min(ws.max_tokens);
        for (k, part) in last.chunks(head_rows).enumerate() {
            let g = part.len();
            {
                let Workspace { q4, hidden, .. } = &mut *ws;
                let q4 = q4.as_mut().expect("Qwen4 workspace");
                for (j, &row) in part.iter().enumerate() {
                    b.copy(&q4.r, row * wide, &mut q4.ple_gv, j * wide, wide)?;
                }
                let Q4Bufs { ple_gv, xn, lo, gate, .. } = q4;
                self.hc_premix(b, hc, ple_gv, None, xn, lo, gate, None, None, hidden, g)?;
            }
            b.linear(&ws.hidden, &w.view(&w.head), &mut ws.logits_rows, g)?;
            let scores = b.log_softmax_gather(&ws.logits_rows, g, c.vocab, limit.min(c.vocab), targets)?;
            for (j, row) in scores.chunks(n).enumerate() {
                let wi = group[k * head_rows + j];
                out[wi * n..(wi + 1) * n].copy_from_slice(row);
            }
        }
        Ok(())
    }

    /// [`Self::score_windows_qwen4`] one window at a time: every window runs the Qwen4 forward
    /// (hyper-connections, PLE, QSA) from the session's state, one window at a time, and the
    /// session is left as it was. A text window of up to [`VERIFY_MAX`] tokens is a verify
    /// window (its recurrences advance into scratch, the session keeps its state; a recorded step
    /// when it can be); a longer one or one carrying an image runs as a prompt chunk, the state
    /// put back from a checkpoint taken before it (kept in `sw` for the next request).
    #[allow(clippy::too_many_arguments)]
    fn score_windows_qwen4_serial(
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
        let c = &self.cfg;
        let n = targets.len();
        let (pos0, q4s) = (s.pos, s.q4);
        let mut saved = false;
        let mut out = vec![0f32; windows.len() * n];
        for (wi, win) in windows.iter().enumerate() {
            let t = win.len();
            let m = media.get(wi).and_then(Option::as_ref);
            let scores = if m.is_none() && t <= VERIFY_MAX.min(ws.max_tokens) {
                let r = self.verify_logits_qwen4(b, s, ws, win);
                // Nothing is committed: the window's rows past the prompt hold nothing.
                s.pos = pos0;
                s.q4 = q4s;
                r?;
                let rows = b.log_softmax_gather(&ws.logits_rows, t, c.vocab, limit.min(c.vocab), targets)?;
                rows[(t - 1) * n..].to_vec()
            } else {
                if !saved {
                    match sw.q4_checkpoint.as_mut() {
                        Some(cp) => s.snapshot_into(b, cp)?,
                        None => sw.q4_checkpoint = Some(s.checkpoint(b)?),
                    }
                    saved = true;
                }
                let inserts: Vec<EmbedInsert<'_, B::Buffer>> = m
                    .map(|m| EmbedInsert {
                        token: m.start,
                        rows: m.rows,
                        buf: m.embeds,
                        row_offset: m.row_offset,
                    })
                    .into_iter()
                    .collect();
                let r = s.prepare_kv(b, pos0, pos0 + t).and_then(|_| {
                    self.chunk_qwen4(b, s, ws, Ids::Host(win), 0, m.map(|m| m.positions), &inserts, &mut [])
                });
                let cp = sw.q4_checkpoint.as_ref().expect("taken above");
                s.restore(b, cp)?;
                s.q4 = q4s;
                r?;
                self.q4_final_row(b, ws, t - 1)?;
                b.linear(&ws.last_n, &self.w.view(&self.w.head), &mut ws.logits, 1)?;
                b.log_softmax_gather(&ws.logits, 1, c.vocab, limit.min(c.vocab), targets)?
            };
            out[wi * n..(wi + 1) * n].copy_from_slice(&scores);
        }
        Ok(out)
    }

    /// Whether a `t`-token verify of `s` can be a recorded step (allocating the step's fixed
    /// `qsa_select` scratch on first use). Not when the open QSA block's first token came with
    /// an MRoPE position other than cache position + rope_delta (pooled in the eager path), nor
    /// for windows past the static attention path. `VELOX_Q4_NO_GRAPH` turns it off.
    fn q4_graphable(&self, b: &B, s: &Session<B>, ws: &mut Workspace<B>, t: usize) -> Result<bool> {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| std::env::var_os("VELOX_Q4_NO_GRAPH").is_some()) || t > STATIC_MAX_TOKENS {
            return Ok(false);
        }
        let qsa = self.q4().qsa;
        if let Some((blk, r)) = s.q4.open_rope {
            let p = (blk * qsa.ratio) as i64 + s.rope_delta;
            if p < 0 || r != [p as u32; 3] {
                return Ok(false);
            }
        }
        // The recorded select grid covers the step's KV bucket (velox_cuda::portable::kv_grid).
        // A fused pass scores its windows at once, each in its own rows.
        let rows = VERIFY_MAX.max(self.fuse_rows);
        let need = rows * (velox_core::graph_kv_keys(s.capacity + VERIFY_MAX) / qsa.ratio + 1);
        let q4 = ws.q4.as_mut().expect("Qwen4 workspace");
        match &q4.vscratch {
            Some(x) => Ok(b.len(x) >= need),
            None => {
                q4.vscratch = Some(b.alloc(need)?);
                Ok(true)
            }
        }
    }

    /// The forward pass of a verify window: final-mixed rows in `ws.hidden`.
    fn verify_rows_qwen4(&self, b: &B, s: &mut Session<B>, ws: &mut Workspace<B>, ids: &[u32]) -> Result<()> {
        self.verify_prep_qwen4(b, s, ws, ids)?;
        self.verify_body_qwen4(b, s, ws, ids)
    }

    /// What a verify window needs before its forward pass (checks, the record, KV pages).
    fn verify_prep_qwen4(&self, b: &B, s: &mut Session<B>, ws: &mut Workspace<B>, ids: &[u32]) -> Result<()> {
        let t = ids.len();
        if t == 0 || t > VERIFY_MAX || t > ws.max_tokens {
            return Err(Error::Shape(format!("verify takes 1..={VERIFY_MAX} tokens, got {t}")));
        }
        if s.pos + t > s.capacity {
            return Err(Error::Config(format!(
                "{} + {t} tokens exceed session capacity {}",
                s.pos, s.capacity
            )));
        }
        self.ensure_spec(s)?;
        self.ensure_spec_state(b, ws)?;
        self.q4_ensure_spec(b, s)?;
        s.prepare_kv(b, s.pos, s.pos + t)
    }

    /// The forward pass proper (inside a recorded step when graphed): final-mixed rows in
    /// `ws.hidden`.
    fn verify_body_qwen4(&self, b: &B, s: &mut Session<B>, ws: &mut Workspace<B>, ids: &[u32]) -> Result<()> {
        let t = ids.len();
        {
            let Session { spec, pos, q4_spec, .. } = &mut *s;
            let sp = spec.as_mut().expect("allocated above");
            sp.pos0 = *pos;
            sp.tokens = t;
            sp.recording = true;
            sp.batch_row0 = None;
            q4_spec.as_mut().expect("allocated above").ids = ids.to_vec();
        }
        let r = self.chunk_qwen4(b, s, ws, Ids::Host(ids), 0, None, &[], &mut []);
        if let Some(sp) = s.spec.as_mut() {
            sp.recording = false;
        }
        r?;
        ws.last_row = t - 1;
        let Workspace { q4, hidden, resid, .. } = &mut *ws;
        let q4 = q4.as_mut().expect("Qwen4 workspace");
        // MTP's stem reads the window's residual streams (see Workspace::resid).
        if self.w.mtp.is_some() {
            b.copy(&q4.r, 0, resid, 0, t * self.cfg.wide())?;
        }
        self.q4_final_rows(b, q4, hidden, t)?;
        if let Some(c) = s.dsp2.as_mut() {
            c.capture_hidden(b, hidden, 0, t)?;
        }
        Ok(())
    }

    /// [`Self::commit`] of a Qwen4 model: replays the kept prefix's GDN rows and moves the PLE
    /// history and n-gram context past it.
    pub(super) fn commit_qwen4(&self, b: &B, s: &mut Session<B>, keep: usize) -> Result<()> {
        let c = &self.cfg;
        let n_gdn = s.ssm.len();
        let Session { spec, conv, ssm, pos, q4_spec, q4, .. } = &mut *s;
        let sp = spec
            .as_mut()
            .ok_or_else(|| Error::Config("commit without verify".into()))?;
        let rec = q4_spec
            .as_mut()
            .ok_or_else(|| Error::Config("commit without verify rows".into()))?;
        if keep > sp.tokens {
            return Err(Error::Shape(format!("commit {keep} of a {}-token window", sp.tokens)));
        }
        if keep > 0 {
            let gdn_params = self.w.layers.iter().filter_map(|l| match &l.mixer {
                Mixer::Gdn { a_log, dt_bias, .. } => Some((*a_log, *dt_bias)),
                _ => None,
            });
            let (gdn_conv, ple) = conv.split_at_mut(n_gdn);
            let mut layers: Vec<GdnReplayLayer<'_, B::Buffer>> = gdn_conv
                .iter_mut()
                .zip(ssm.iter_mut())
                .zip(gdn_params)
                .enumerate()
                .map(|(gi, ((cs, ss), (a_log, dt_bias)))| GdnReplayLayer {
                    qkv: &rec.qkv[gi],
                    conv_out: &rec.conv_out[gi],
                    ab: &rec.ab[gi],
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
            )?;
            if let (Some(pc), [state, hist]) = (self.q4().ple, ple) {
                // History: the last `h` rows of [history before the window; kept gn rows].
                let (h, wide) = (pc.history(), c.wide());
                let old = h.saturating_sub(keep);
                if old > 0 {
                    b.copy(state, keep * wide, &mut rec.ple_state, 0, old * wide)?;
                }
                b.copy(&rec.ple_gn, (keep + old - h) * wide, &mut rec.ple_state, old * wide, (h - old) * wide)?;
                b.copy(&rec.ple_state, 0, state, 0, h * wide)?;
                // n-gram context: the last two ids of [context; kept ids].
                let ids = &rec.ids;
                q4.ple_context = match (keep, q4.ple_before.take()) {
                    (1, before) => before.map(|b| [b[1], ids[0]]),
                    _ => Some([ids[keep - 2], ids[keep - 1]]),
                };
                if keep >= 2 {
                    b.write_at(hist, 0, &[f32::from_bits(ids[keep - 2]), f32::from_bits(ids[keep - 1])])?;
                } else {
                    b.copy(hist, 1, &mut rec.hist_tmp, 0, 1)?;
                    b.write_at(&mut rec.hist_tmp, 1, &[f32::from_bits(ids[0])])?;
                    b.copy(&rec.hist_tmp, 0, hist, 0, 2)?;
                }
            }
        }
        *pos = sp.pos0 + keep;
        let end = *pos;
        if let Some(c) = s.dsp2.as_mut() {
            c.commit(b, keep, end)?;
        }
        Ok(())
    }

    /// [`Self::verify_batch`] of a Qwen4 model: consecutive windows that fit
    /// [`Self::fuse_rows`] together share one forward pass ([`Self::verify_fused_qwen4`]), a
    /// window that fits with no other runs alone (each session keeps its own record either way);
    /// the DFlash features of window `i` moved to rows `feat0 + (earlier windows)`.
    pub(super) fn verify_batch_qwen4(
        &self,
        b: &B,
        sessions: &mut [&mut Session<B>],
        ws: &mut Workspace<B>,
        windows: &[&[u32]],
        k: usize,
        limit: usize,
        feat0: usize,
    ) -> Result<Vec<Vec<Vec<(u32, f32)>>>> {
        let c = &self.cfg;
        let cols = ws.capture.len() * c.hidden;
        let total: usize = feat0 + windows.iter().map(|w| w.len()).sum::<usize>();
        if cols > 0 {
            let q4 = ws.q4.as_mut().expect("Qwen4 workspace");
            if q4.feat_tmp.as_ref().is_none_or(|f| b.len(f) < total * cols) {
                q4.feat_tmp = Some(b.alloc(ws.max_tokens * cols)?);
            }
            if feat0 > 0 {
                let (f, tmp) = (ws.features.as_ref().expect("capture"), q4.feat_tmp.as_mut().expect("above"));
                b.copy(f, 0, tmp, 0, feat0 * cols)?;
            }
        }
        let live = std::mem::take(&mut ws.live);
        let mut out = Vec::with_capacity(windows.len());
        let mut row = feat0;
        let mut i = 0;
        while i < windows.len() {
            // The longest run of windows from `i` that fits one fused pass.
            let (mut j, mut n) = (i, 0);
            while fused::fused_on() && j < windows.len() && n + windows[j].len() <= self.fuse_rows {
                n += windows[j].len();
                j += 1;
            }
            if j - i >= 2 {
                ws.live = live.get(i..j).map_or(Vec::new(), <[usize]>::to_vec);
                out.extend(self.verify_fused_qwen4(b, &mut sessions[i..j], ws, &windows[i..j], k, limit)?);
            } else {
                (j, n) = (i + 1, windows[i].len());
                out.push(self.verify_qwen4(b, sessions[i], ws, windows[i], k, limit)?);
            }
            if cols > 0 {
                let Workspace { features, q4, .. } = &mut *ws;
                let tmp = q4.as_mut().expect("Qwen4").feat_tmp.as_mut().expect("above");
                b.copy(features.as_ref().expect("capture"), 0, tmp, row * cols, n * cols)?;
            }
            row += n;
            i = j;
        }
        if cols > 0 {
            let Workspace { features, q4, .. } = &mut *ws;
            let tmp = q4.as_ref().expect("Qwen4").feat_tmp.as_ref().expect("above");
            b.copy(tmp, 0, features.as_mut().expect("capture"), 0, total * cols)?;
        }
        Ok(out)
    }

    /// [`Self::mixed_step`] of a Qwen4 model: each window's verify, then the prefill chunk.
    ///
    /// The prefill runs last so that, as after the fused Qwen3.5 step, the workspace ends holding
    /// the prompt's rows: a System One prompt without windows is answered off its last row after
    /// this returns (`last_logprobs` reruns the head on `ws.last_row`). With the verify last, that
    /// head read the other lane's verify state and the answers were noise. The chunk's DFlash
    /// features go to rows `0..tp`, which `verify_batch_qwen4` leaves for it (`feat0 = tp`).
    #[allow(clippy::type_complexity)]
    pub(super) fn mixed_step_qwen4(
        &self,
        b: &B,
        prefill: PrefillChunk<'_, '_, B>,
        sessions: &mut [&mut Session<B>],
        ws: &mut Workspace<B>,
        windows: &[&[u32]],
        k: usize,
        limit: usize,
    ) -> Result<(Option<Vec<(u32, f32)>>, Vec<Vec<Vec<(u32, f32)>>>)> {
        let tp = prefill.ids.len();
        let ps = prefill.session;
        if ps.pos + tp > ps.capacity || tp == 0 || tp > ws.max_tokens {
            return Err(Error::Config(format!(
                "mixed step: {} + {tp} tokens (capacity {}, workspace {})",
                ps.pos, ps.capacity, ws.max_tokens
            )));
        }
        let rows = if windows.is_empty() {
            Vec::new()
        } else {
            self.verify_batch_qwen4(b, sessions, ws, windows, k, limit, tp)?
        };
        ps.prepare_kv(b, ps.pos, ps.pos + tp)?;
        for cp in prefill.snaps.iter_mut().filter(|cp| cp.pos == ps.pos) {
            ps.snapshot_into(b, cp)?;
        }
        self.chunk_qwen4(
            b,
            ps,
            ws,
            Ids::Host(prefill.ids),
            0,
            prefill.positions,
            prefill.inserts,
            prefill.snaps,
        )?;
        let cands = if prefill.candidates {
            ws.last_row = tp - 1;
            Some(self.candidates(b, ws, k, limit)?)
        } else {
            None
        };
        Ok((cands, rows))
    }
}

/// Qwen4's MTP predictor (`Qwen4MoeMTP`, llama.cpp's qwen4exp `graph_mtp`). MTP row `r` pairs the
/// target's residual streams at cache row `r` with the token at `r + 1`:
///
/// ```text
/// R_s = fc_hidden(norm_s(H_r,s)) + fc_embedding(norm(embed(x_(r+1))))   for each stream s
/// R   = QSA layer with its hyper-connections and MoE (private K/V and index caches)
/// draft logits = head(final_mixer(R))   // R itself feeds the next MTP step
/// ```
impl<B: Backend> Qwen35Text<B> {
    /// The MTP layer's session: one QSA layer's K/V caches (bf16) and its index caches, for
    /// `capacity` rows (rounded up to whole QSA blocks).
    pub(super) fn q4_mtp_session(&self, b: &B, capacity: usize) -> Result<Session<B>> {
        let c = &self.cfg;
        let ratio = self.q4().qsa.ratio;
        let capacity = capacity.max(1).div_ceil(ratio) * ratio;
        let kv_format = KvFormat::Bf16;
        kv_format.check_head_dim(c.head_dim)?;
        let kv_len = kv_format
            .cache_slots(capacity, c.kv_heads, c.head_dim)
            .ok_or_else(|| Error::Config("MTP KV cache size overflows".into()))?;
        let kv_row = c.kv_heads * kv_format.row_slots(c.head_dim);
        self.q4_check_kv_row(kv_row)?;
        Ok(Session {
            pos: 0,
            capacity,
            rope_delta: 0,
            cuts: Vec::new(),
            kv_format,
            // The attention layer's K/V, then its index cache ([`q4_index`], `n_attn` = 1: the
            // pair's second cache would be a second attention layer's and stays unused).
            kv: vec![
                (b.alloc(kv_len)?, b.alloc(kv_len)?),
                (b.alloc(kv_len)?, b.alloc(kv_len)?),
            ],
            kv_row,
            conv: Vec::new(),
            ssm: Vec::new(),
            spec: None,
            id: NEXT_SESSION.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            layers: None,
            q4: Q4Session::default(),
            q4_spec: None,
            dsp2: None,
            paging: None,
        })
    }

    /// `t` MTP rows at cache rows `pos0 ..`: residual rows `hidden[hidden_row0 ..]` (`[t, wide]`)
    /// with the embedded next tokens `e` (`[t, hidden]`), through the MTP layer in `s` / `ws` (the
    /// MTP workspace). The rows' residual streams after the layer land in `out` (`[t, wide]`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn q4_mtp_rows(
        &self,
        b: &B,
        m: &super::weights::MtpWeights,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        hidden: &B::Buffer,
        hidden_row0: usize,
        e: &B::Buffer,
        out: &mut B::Buffer,
        (t, pos0): (usize, usize),
        rope: Rope<'_>,
        positions: Option<&[[u32; 3]]>,
    ) -> Result<()> {
        let (c, w) = (&self.cfg, &self.w);
        let q = *self.q4();
        let (st, hd, wide) = (q.streams, c.hidden, c.wide());
        let mq = m
            .qwen4
            .as_ref()
            .ok_or_else(|| Error::Config("Qwen4 MTP weights without fc_embedding".into()))?;
        let l = &m.layer;
        let hc = l
            .hc
            .as_ref()
            .ok_or_else(|| Error::Config("Qwen4 MTP layer without hyper-connections".into()))?;
        if pos0 + t > s.capacity {
            return Err(Error::Shape(format!(
                "MTP rows {pos0}+{t} past capacity {}",
                s.capacity
            )));
        }
        {
            let Workspace { q4, h, y, .. } = &mut *ws;
            let q4 = q4.as_mut().expect("Qwen4 workspace");
            q4.rb_mode = false;
            q4.r_live = true;
            q4.graph_step = false;
            // Stem: per-stream norm and fc_hidden over the t * streams rows, then fc_embedding of
            // the normed embedding added to every stream.
            b.copy(hidden, hidden_row0 * wide, &mut q4.gate, 0, t * wide)?;
            b.rms_norm_groups(&q4.gate, w.param(m.hidden_norm), &mut q4.xn, t, st, hd, c.eps)?;
            b.linear(&q4.xn, &w.view(&m.input_projection), &mut q4.r, t * st)?;
            b.rms_norm(e, w.param(m.embedding_norm), h, t, hd, c.eps, NormKind::Plain)?;
            b.linear(h, &w.view(&mq.fc_embedding), y, t)?;
            for k in 0..st {
                b.copy2d(
                    y,
                    &mut q4.gate,
                    Copy2dShape {
                        rows: t,
                        cols: hd,
                        src_offset: 0,
                        src_stride: hd,
                        dst_offset: k * hd,
                        dst_stride: wide,
                    },
                )?;
            }
            b.add(&mut q4.r, &q4.gate, t * wide)?;
            self.hc_pre(b, &hc.attn, q4, h, y, false, false, t)?;
        }
        self.qsa_mixer(b, s, ws, &l.mixer, 0, 1, (t, pos0), rope, positions, None)?;
        {
            let Workspace { q4, h, y, .. } = &mut *ws;
            self.hc_pre(b, &hc.ffn, q4.as_mut().expect("Qwen4 workspace"), h, y, true, true, t)?;
        }
        self.mlp(b, ws, l, t, HTwin::NONE)?;
        let Workspace { q4, y, .. } = &mut *ws;
        let q4 = q4.as_mut().expect("Qwen4 workspace");
        self.hc_post(b, q4, y, t)?;
        b.copy(&q4.r, 0, out, 0, t * wide)
    }

    /// The MTP head's final mixer of residual row `row` of `src` (`[.., wide]`) into `out`
    /// (`[hidden]`), what the output head reads; `ws` is the MTP workspace.
    pub(super) fn q4_mtp_head(
        &self,
        b: &B,
        m: &super::weights::MtpWeights,
        ws: &mut Workspace<B>,
        src: &B::Buffer,
        row: usize,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let wide = self.cfg.wide();
        let mq = m
            .qwen4
            .as_ref()
            .ok_or_else(|| Error::Config("Qwen4 MTP weights without a final mixer".into()))?;
        let q4 = ws.q4.as_mut().expect("Qwen4 workspace");
        b.copy(src, row * wide, &mut q4.ple_gv, 0, wide)?;
        let Q4Bufs { ple_gv, xn, lo, gate, .. } = q4;
        self.hc_premix(b, &mq.final_hc, ple_gv, None, xn, lo, gate, None, None, out, 1)
    }
}
