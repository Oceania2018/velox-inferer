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
//! look: the QSA index caches are one more (raw, pooled) KV pair per attention layer, appended to
//! `Session::kv` (bf16 rows, the pooled key of block `b` at row `4b + 3`), and the PLE convolution
//! history and n-gram context are two more entries of `Session::conv`.

use velox_core::backend::{
    DilatedConvShape, HcCombineShape, PleEmbedShape, QsaPoolShape, QsaSelectShape, StoreRowsShape,
};

use super::weights::{HcWeights, PleWeights, QsaWeights};
use super::*;

/// Workspace buffers of the Qwen4 additions (rows up to the workspace's `max_tokens`).
pub(super) struct Q4Bufs<B: Backend> {
    /// The residual streams `[t, wide]`.
    r: B::Buffer,
    /// Per-stream normalised residual and mixer gates `[t, wide]`.
    xn: B::Buffer,
    gate: B::Buffer,
    /// `[t, rank]`, `[t, streams]`.
    lo: B::Buffer,
    inj: B::Buffer,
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
    /// Axis-major `[3, blocks]` rotary positions of the blocks a chunk pools.
    block_pos: B::Buffer,
}

/// Host-side Qwen4 state of a session.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Q4Session {
    /// The open QSA block (the one the next position belongs to) and the rotary position of its
    /// first token, when that token came with explicit (MRoPE) positions.
    pub(super) open_rope: Option<(usize, [u32; 3])>,
}

impl<B: Backend> Qwen35Text<B> {
    fn q4(&self) -> &super::config::Qwen4Ext {
        self.cfg.qwen4.as_ref().expect("Qwen4 model")
    }

    /// The Qwen4 workspace buffers for `t` rows (None for Qwen3.5).
    pub(super) fn q4_bufs(&self, b: &B, t: usize) -> Result<Option<Q4Bufs<B>>> {
        let Some(q) = &self.cfg.qwen4 else {
            return Ok(None);
        };
        let (c, wide) = (&self.cfg, self.cfg.wide());
        let a = |n: usize| b.alloc(n.max(1));
        let (embed, hist) = match &q.ple {
            Some(p) => (p.embed_dim(), p.history()),
            None => (1, 1),
        };
        let sel_len = q.qsa.budget + q.qsa.ratio - 1;
        Ok(Some(Q4Bufs {
            r: a(t * wide)?,
            xn: a(t * wide)?,
            gate: a(t * wide)?,
            lo: a(t * q.hc_rank)?,
            inj: a(t * q.streams)?,
            ids: a(t)?,
            hist: a(2)?,
            ple_e: a(t * embed)?,
            ple_val: a(t * c.hidden)?,
            ple_gv: a(t * wide)?,
            ple_prev: a(hist * wide)?,
            ik: a(t * q.qsa.dim)?,
            iq: a(t * q.qsa.heads * q.qsa.dim)?,
            iqn: a(t * q.qsa.heads * q.qsa.dim)?,
            sel: a(t * sel_len)?,
            scratch: None,
            block_pos: a(3 * t.div_ceil(q.qsa.ratio) + 3)?,
        }))
    }

    /// The Qwen4 session state: one more KV pair per attention layer (the QSA index caches, as
    /// long as the K/V caches, paged with them) and two more `conv` entries (the PLE convolution
    /// history, then the n-gram context: two ids, `eos` for none).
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
        for _ in 0..self.cfg.attention_layers() {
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

    /// `ws.h = mix(R)` and `inj` (when the mixer has inject gates) for rows `0 .. t` of `r`.
    fn hc_pre(&self, b: &B, hc: &HcWeights, q4: &mut Q4Bufs<B>, h: &mut B::Buffer, t: usize) -> Result<()> {
        let (c, w) = (&self.cfg, &self.w);
        let q = self.q4();
        b.rms_norm_groups(&q4.r, w.param(hc.norm), &mut q4.xn, t, q.streams, c.hidden, c.eps)?;
        b.linear(&q4.xn, &w.view(&hc.down), &mut q4.lo, t)?;
        b.silu(&mut q4.lo, t * q.hc_rank)?;
        b.linear(&q4.lo, &w.view(&hc.up), &mut q4.gate, t)?;
        b.hc_mix(&q4.xn, &q4.gate, h, t, q.streams, c.hidden)?;
        if let Some(inj) = &hc.inject {
            b.linear(&q4.xn, &w.view(inj), &mut q4.inj, t)?;
        }
        Ok(())
    }

    /// `R += y · 2 sigmoid(inj)` per stream.
    fn hc_post(&self, b: &B, q4: &mut Q4Bufs<B>, y: &B::Buffer, t: usize) -> Result<()> {
        let q = self.q4();
        b.hc_combine(
            &mut q4.r,
            y,
            &q4.inj,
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
        // The last row goes to row 0 of `gate` (free between chunks), then through the mixer.
        b.copy(&q4.r, row * wide, &mut q4.gate, 0, wide)?;
        b.rms_norm_groups(&q4.gate, w.param(hc.norm), &mut q4.xn, 1, q.streams, c.hidden, c.eps)?;
        b.linear(&q4.xn, &w.view(&hc.down), &mut q4.lo, 1)?;
        b.silu(&mut q4.lo, q.hc_rank)?;
        b.linear(&q4.lo, &w.view(&hc.up), &mut q4.gate, 1)?;
        let _ = last;
        b.hc_mix(&q4.xn, &q4.gate, last_n, 1, q.streams, c.hidden)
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
        let (hd, wide) = (c.hidden, c.wide());
        let mut cuts: Vec<usize> = snaps
            .iter()
            .filter(|cp| cp.pos > pos0 && cp.pos <= pos0 + t)
            .map(|cp| cp.pos - pos0)
            .chain(std::iter::once(t))
            .collect();
        cuts.sort_unstable();
        cuts.dedup();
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
        let (mut ai, mut gi) = (0, 0);
        for (li, l) in w.layers.iter().enumerate() {
            if GRAPH_SEGMENT_STARTS.contains(&li) {
                b.graph_break()?;
            }
            let hc = l.hc.as_ref().expect("Qwen4 layer has hyper-connections");
            if let (Some(pw), Some(pc)) = (&hc.ple, &q.ple) {
                self.ple_block(b, s, ws, pw, pc, ids, pos0, t, &cuts, snaps, n_gdn)?;
            }
            {
                let Workspace { q4, h, .. } = &mut *ws;
                self.hc_pre(b, &hc.attn, q4.as_mut().expect("Qwen4 workspace"), h, t)?;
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
                    gdn_projections(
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
                        b.conv1d_silu(&ws.qkv, cw, &mut s.conv[gi], &mut ws.conv_out, cs)?;
                        b.gated_delta_net(
                            &ws.conv_out,
                            &ws.ab,
                            al,
                            dt,
                            &mut s.ssm[gi],
                            &mut ws.o,
                            gs,
                        )?;
                        for cp in snaps.iter_mut().filter(|cp| cp.pos == pos0 + end) {
                            cp.put_layer(b, gi, &s.conv[gi], &s.ssm[gi])?;
                        }
                        row0 = end;
                    }
                    let tiled = tile_v_heads(b, c, ws, t)?;
                    let rows = t * c.gdn_v_heads;
                    if c.gdn_sigmoid_gate {
                        // y = out(plain_rmsnorm(o) * sigmoid(z)).
                        let (src, dst) = if tiled {
                            (&ws.conv_out, &mut ws.o)
                        } else {
                            (&ws.o, &mut ws.conv_out)
                        };
                        b.rms_norm(src, w.param(*norm), dst, rows, c.gdn_v_dim, c.eps, NormKind::Plain)?;
                        b.sigmoid_mul(dst, &ws.z, t * c.gdn_v())?;
                        let o = if tiled { &ws.o } else { &ws.conv_out };
                        b.linear(o, &w.view(out), &mut ws.y, t)?;
                    } else {
                        let o = if tiled { &ws.conv_out } else { &ws.o };
                        b.rms_norm_gated(o, w.param(*norm), &mut ws.z, rows, c.gdn_v_dim, c.eps, NormKind::Plain)?;
                        b.linear(&ws.z, &w.view(out), &mut ws.y, t)?;
                    }
                    gi += 1;
                }
                Mixer::Attention { .. } => {
                    let rope = match &axis_positions {
                        Some(p) => Rope::Axes(p),
                        None => Rope::At(rope_pos0),
                    };
                    self.qsa_mixer(b, s, ws, &l.mixer, ai, n_attn, (t, pos0), rope, positions)?;
                    ai += 1;
                }
            }
            {
                let Workspace { q4, h, y, .. } = &mut *ws;
                let q4 = q4.as_mut().expect("Qwen4 workspace");
                self.hc_post(b, q4, y, t)?;
                self.hc_pre(b, &hc.ffn, q4, h, t)?;
            }
            self.mlp(b, ws, l, t, HTwin::NONE)?;
            {
                let Workspace { q4, y, .. } = &mut *ws;
                self.hc_post(b, q4.as_mut().expect("Qwen4 workspace"), y, t)?;
            }
        }
        // The draft conditioning after the last layer is the final mixer's input mix; DFlash2 on
        // Qwen4 captures layers whose L + 1 exists, so nothing more to capture here.
        if ws.keep_rows && ws.rows {
            return Err(Error::Unsupported(
                "Qwen4: final hidden rows (MTP drafting) are not wired".into(),
            ));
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
        let table = w.ple_table.as_ref().expect("Qwen4 PLE table");
        let Workspace { q4, next_id, .. } = &mut *ws;
        let q4 = q4.as_mut().expect("Qwen4 workspace");
        let (ids_buf, ids_off): (&B::Buffer, usize) = match ids {
            Ids::Host(_) => (&q4.ids, 0),
            Ids::Slot(_) => (&*next_id, 0),
        };
        let (conv_i, hist_i) = (n_gdn, n_gdn + 1);
        b.ple_embed(
            &table.table,
            &table.lut,
            &table.ctl,
            ids_buf,
            ids_off,
            &s.conv[hist_i],
            &mut q4.hist,
            &mut q4.ple_e,
            PleEmbedShape {
                tokens: t,
                heads_per_ngram: pc.heads_per_ngram,
                row_dim: pc.row_dim,
                eos: pc.eos,
                shards: pc.shards,
                shard_rows: pc.shard_rows,
                shard_stride: table.shard_stride,
                rows_per_page: table.rows_per_page,
                row_bytes: table.row_bytes,
            },
        )?;
        // key -> ple_gv (scratch), value -> ple_val; kn -> xn, qn -> gate.
        b.linear(&q4.ple_e, &w.view(&pw.key), &mut q4.ple_gv, t)?;
        b.linear(&q4.ple_e, &w.view(&pw.value), &mut q4.ple_val, t)?;
        b.rms_norm_groups(&q4.ple_gv, w.param(pw.norm_key), &mut q4.xn, t, st, hd, c.eps)?;
        b.rms_norm_groups(&q4.r, w.param(pw.norm_query), &mut q4.gate, t, st, hd, c.eps)?;
        b.ple_gate(&q4.xn, &q4.gate, &q4.ple_val, &mut q4.ple_gv, t, st, hd)?;
        // gn -> xn, its convolution -> gate.
        b.rms_norm_groups(&q4.ple_gv, w.param(pw.norm_conv), &mut q4.xn, t, st, hd, c.eps)?;
        let hist = pc.history();
        let snapping = cuts.len() > 1 || snaps.iter().any(|cp| cp.pos == pos0 + t);
        if snapping {
            b.copy(&s.conv[conv_i], 0, &mut q4.ple_prev, 0, hist * wide)?;
        }
        b.conv1d_dilated_silu(
            &q4.xn,
            w.param(pw.conv),
            &mut s.conv[conv_i],
            &mut q4.gate,
            DilatedConvShape {
                tokens: t,
                channels: wide,
                width: pc.conv_width,
                dilation: pc.dilation,
            },
        )?;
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
        b.copy(&q4.hist, 0, &mut s.conv[hist_i], 0, 2)?;
        b.add(&mut q4.r, &q4.ple_gv, t * wide)?;
        b.add(&mut q4.r, &q4.gate, t * wide)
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
    ) -> Result<()> {
        let (c, w) = (&self.cfg, &self.w);
        let q = *self.q4();
        let Mixer::Attention {
            query,
            gate,
            key,
            value,
            output,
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
        b.rms_norm(&ws.q, w.param(*q_norm), &mut ws.qn, t * c.heads, c.head_dim, c.eps, NormKind::Offset)?;
        b.rms_norm(&ws.k, w.param(*k_norm), &mut ws.kn, t * c.kv_heads, c.head_dim, c.eps, NormKind::Offset)?;
        // Rotation of the attention queries/keys and the index queries.
        let iq_rows = t * q.qsa.heads;
        b.rms_norm(&q4.iq, w.param(qw.index_query_norm), &mut q4.iqn, iq_rows, q.qsa.dim, c.eps, NormKind::Plain)?;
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
                b.rope_positions(&mut ws.qn, p, shape(c.heads, c.head_dim))?;
                b.rope_positions(&mut ws.kn, p, shape(c.kv_heads, c.head_dim))?;
                b.rope_positions(&mut q4.iqn, p, shape(q.qsa.heads, q.qsa.dim))?;
            }
            Rope::At(rope_pos0) => {
                let shape = |heads, head_dim| RopeShape {
                    tokens: t,
                    heads,
                    head_dim,
                    rotary_dim: c.rotary_dim,
                    pos0: rope_pos0,
                    theta: c.rope_theta,
                };
                b.rope(&mut ws.qn, shape(c.heads, c.head_dim))?;
                b.rope(&mut ws.kn, shape(c.kv_heads, c.head_dim))?;
                b.rope(&mut q4.iqn, shape(q.qsa.heads, q.qsa.dim))?;
            }
        }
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
        // Index caches: raw keys at every row, pooled keys of completed blocks at row 4b + 3.
        let (raw_stride, ratio) = (2 * kv_row, q.qsa.ratio);
        let (pooled_off, pooled_stride) = ((ratio - 1) * raw_stride, ratio * raw_stride);
        {
            let (raw, pooled) = &mut s.kv[n_attn + ai];
            b.store_rows_bf16(
                &q4.ik,
                raw,
                StoreRowsShape {
                    rows: t,
                    dim: q.qsa.dim,
                    row0: pos0,
                    stride: raw_stride,
                    offset: 0,
                },
            )?;
            let (b0, b1) = (pos0 / ratio, (pos0 + t) / ratio);
            if b1 > b0 {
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
                    b.qsa_pool(raw, w.param(qw.index_key_norm), Some(&q4.block_pos), pooled, shape)?;
                } else {
                    b.qsa_pool(raw, w.param(qw.index_key_norm), None, pooled, shape)?;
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
        if sel.dense() {
            let (kc, vc) = &mut s.kv[ai];
            self.attend_cached(b, ws, kc, vc, kv_format, t, shape)?;
        } else {
            let blocks = (pos0 + t) / ratio + 1;
            let need = t * blocks;
            if q4.scratch.as_ref().is_none_or(|x| b.len(x) < need) {
                q4.scratch = Some(b.alloc(need.next_power_of_two())?);
            }
            let scratch = q4.scratch.as_mut().expect("allocated above");
            let (_, pooled) = &s.kv[n_attn + ai];
            b.qsa_select(&q4.iqn, pooled, &mut q4.sel, scratch, sel)?;
            let (kc, vc) = &s.kv[ai];
            b.attention_sparse(&ws.qn, kc, vc, &q4.sel, sel.sel_len(), &mut ws.attn, shape)?;
        }
        b.sigmoid_mul(&mut ws.attn, &ws.g, t * c.q_dim())?;
        b.linear(&ws.attn, &w.view(output), &mut ws.y, t)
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
        if kv_format != KvFormat::F32 && t > FUSE_MAX_TOKENS && b.attention_cached_direct(shape) {
            let (mut kf, mut vf) = (b.alloc(0)?, b.alloc(0)?);
            b.attention_cached(&ws.qn, kc, vc, &mut kf, &mut vf, &mut ws.attn, shape)
        } else if kv_format != KvFormat::F32 && t > FUSE_MAX_TOKENS {
            let rows = (shape.pos0 + t) * c.kv_dim();
            if ws.kv_f32.as_ref().is_none_or(|(k, _)| b.len(k) < rows) {
                let cap = rows.next_power_of_two();
                ws.kv_f32 = Some((b.alloc(cap)?, b.alloc(cap)?));
            }
            let (kf, vf) = ws.kv_f32.as_mut().expect("allocated above");
            b.attention_cached(&ws.qn, kc, vc, kf, vf, &mut ws.attn, shape)
        } else {
            b.attention(&ws.qn, kc, vc, &mut ws.attn, shape)
        }
    }
}
