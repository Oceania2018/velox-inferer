//! Fused multi-sequence verify of a Qwen4 model: the windows of several sessions back to back in
//! one forward pass. Every row-wise op (embedding, hyper-connections, projections, MoE, final
//! mixer, head) runs once over all rows, so each weight (and each routed expert two windows share)
//! is read once per pass instead of once per window. What depends on a session's own state runs
//! per window: the GDN recurrences, the PLE n-gram lookup and convolution, and the QSA attention
//! with its caches. Those ops take their rows from row 0, so a window after the first is staged
//! into [`FusedBufs`] and its outputs copied back. Each session keeps its own verify record, so
//! commits are exactly as after [`Qwen35Text::verify_qwen4`].

use super::*;

/// Most rows one fused pass takes: the widths the decode and verify kernels serve (MoE verify,
/// skinny linears, fused projections). Wider passes would take the prefill kernels.
pub(in crate::qwen3_5) const FUSED_ROWS: usize = FUSE_MAX_TOKENS;

/// Kind bits of a recorded fused pass (see the graph key layout in `mod.rs`).
const GRAPH_VERIFY_FUSED: u64 = 12 << 16;

/// `VELOX_Q4_FUSED_VERIFY=0`: verify each session of a batch on its own (one pass per window).
pub(in crate::qwen3_5) fn fused_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("VELOX_Q4_FUSED_VERIFY").map_or(true, |v| v != "0"))
}

/// `VELOX_Q4_FUSED_CHECK=1` (debugging): after each fused pass, verify every window again on its
/// own and log how the two passes' candidate rows compare. Slow; leaves DFlash features invalid.
fn fused_check() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("VELOX_Q4_FUSED_CHECK").is_some())
}

/// One window's rows staged at row 0 for the per-session ops ([`VERIFY_MAX`] rows each).
pub(in crate::qwen3_5) struct FusedBufs<B: Backend> {
    qn: B::Buffer,
    kn: B::Buffer,
    v: B::Buffer,
    ik: B::Buffer,
    iqn: B::Buffer,
    attn: B::Buffer,
    /// The GDN recurrence's output rows.
    o: B::Buffer,
    /// PLE: the lookup's rows, the residual rows and gated values the convolution adds into, and
    /// its scratch.
    ple_e: B::Buffer,
    r: B::Buffer,
    gv: B::Buffer,
    gate: B::Buffer,
}

impl<B: Backend> Qwen35Text<B> {
    /// [`Self::verify_batch`] of Qwen4 windows in one forward pass (see the module docs):
    /// `windows[i]` is fed to `sessions[i]`, at most [`FUSED_ROWS`] rows in all. Returns per
    /// window the `k` best candidates after each of its tokens. DFlash features of the windows
    /// are left back to back from row 0 of `ws.features`.
    #[allow(clippy::type_complexity)]
    pub(in crate::qwen3_5) fn verify_fused_qwen4(
        &self,
        b: &B,
        sessions: &mut [&mut Session<B>],
        ws: &mut Workspace<B>,
        windows: &[&[u32]],
        k: usize,
        limit: usize,
    ) -> Result<Vec<Vec<Vec<(u32, f32)>>>> {
        // Two sessions go in the order of their ids, so a pair of lanes records one set of steps
        // whichever comes first in a round (each order was a graph of its own: 0.5-16 s to
        // instantiate under WSL). Not when the pass captures DFlash features, whose rows follow
        // the windows' order.
        if sessions.len() == 2 && windows.len() == 2 && ws.capture.is_empty() && sessions[0].id > sessions[1].id {
            sessions.swap(0, 1);
            let swapped = [windows[1], windows[0]];
            let r = self.verify_fused_ordered(b, sessions, ws, &swapped, k, limit);
            sessions.swap(0, 1);
            return r.map(|mut out| {
                out.swap(0, 1);
                out
            });
        }
        self.verify_fused_ordered(b, sessions, ws, windows, k, limit)
    }

    #[allow(clippy::type_complexity)]
    fn verify_fused_ordered(
        &self,
        b: &B,
        sessions: &mut [&mut Session<B>],
        ws: &mut Workspace<B>,
        windows: &[&[u32]],
        k: usize,
        limit: usize,
    ) -> Result<Vec<Vec<Vec<(u32, f32)>>>> {
        let c = &self.cfg;
        if sessions.len() != windows.len() || windows.is_empty() {
            return Err(Error::Shape(format!(
                "fused verify: {} windows for {} sessions",
                windows.len(),
                sessions.len()
            )));
        }
        let mut rows = Vec::with_capacity(windows.len());
        let mut ids = Vec::new();
        for (s, w) in sessions.iter_mut().zip(windows) {
            self.verify_prep_qwen4(b, s, ws, w)?;
            rows.push((ids.len(), w.len()));
            ids.extend_from_slice(w);
        }
        let t = ids.len();
        if t > FUSED_ROWS || t > ws.max_tokens {
            return Err(Error::Shape(format!("fused verify of {t} rows (at most {FUSED_ROWS})")));
        }
        self.ensure_fused_bufs(b, ws)?;
        self.ple_prepare_many(b, sessions, windows)?;
        let key = self.fused_graph_key(b, sessions, ws, &rows)?;
        let head = self.w.view(&self.w.head);
        let pass = |sessions: &mut [&mut Session<B>], ws: &mut Workspace<B>| -> Result<()> {
            self.fused_body(b, sessions, ws, &ids, &rows)?;
            b.linear(&ws.hidden, &head, &mut ws.logits_rows, t)
        };
        match key {
            Some(key) => {
                ws.q4.as_mut().expect("Qwen4 workspace").graph_step = true;
                let r = b.graph(key, &mut || pass(sessions, ws));
                ws.q4.as_mut().expect("Qwen4 workspace").graph_step = false;
                r?;
            }
            None => pass(sessions, ws)?,
        }
        let mut all = b.top_k(&ws.logits_rows, t, c.vocab, limit.min(c.vocab), k)?;
        let mut out = Vec::with_capacity(rows.len());
        for &(_, m) in rows.iter().rev() {
            out.push(all.split_off(all.len() - m));
        }
        out.reverse();
        if fused_check() {
            self.fused_compare(b, sessions, ws, windows, k, limit, &out)?;
        }
        Ok(out)
    }

    /// The recorded step's key, when the pass can replay one: two sessions (their ids are in the
    /// key, as their records are bound into the recording), each window graphable on its own.
    fn fused_graph_key(
        &self,
        b: &B,
        sessions: &[&mut Session<B>],
        ws: &mut Workspace<B>,
        rows: &[(usize, usize)],
    ) -> Result<Option<u64>> {
        if sessions.len() != 2 {
            return Ok(None);
        }
        let qsa = self.q4().qsa;
        let mut shape = u64::from(!ws.capture.is_empty()) << 14;
        let mut kv = 0;
        for (j, (s, &(_, m))) in sessions.iter().zip(rows).enumerate() {
            if !self.q4_graphable(b, s, ws, m)? {
                return Ok(None);
            }
            let dense = (s.pos + m) / qsa.ratio <= qsa.budget / qsa.ratio;
            let bits = m as u64 | u64::from(dense) << 5 | u64::from(s.kv_streamed()) << 6;
            shape |= bits << (7 * j);
            kv = kv.max(s.pos + m);
        }
        let ids = (sessions[0].id & 0xff) << 40 | (sessions[1].id & 0xff) << 48;
        Ok(Some(
            GRAPH_VERIFY_FUSED | GRAPH_STATIC | shape | velox_core::graph_kv_index(kv) << 24 | ids,
        ))
    }

    fn ensure_fused_bufs(&self, b: &B, ws: &mut Workspace<B>) -> Result<()> {
        let c = &self.cfg;
        let q = *self.q4();
        let q4 = ws.q4.as_mut().expect("Qwen4 workspace");
        if q4.fused.is_some() {
            return Ok(());
        }
        let a = |n: usize| b.alloc(VERIFY_MAX * n.max(1));
        let embed = q.ple.map_or(1, |p| p.embed_dim());
        q4.fused = Some(FusedBufs {
            qn: a(c.q_dim())?,
            kn: a(c.kv_dim())?,
            v: a(c.kv_dim())?,
            ik: a(q.qsa.dim)?,
            iqn: a(q.qsa.heads * q.qsa.dim)?,
            attn: a(c.q_dim())?,
            o: a(c.gdn_v_heads * c.gdn_v_dim)?,
            ple_e: a(embed)?,
            r: a(c.wide())?,
            gv: a(c.wide())?,
            gate: a(c.wide())?,
        });
        Ok(())
    }

    /// [`Self::ple_prepare`] for every window of a pass in one call: a paged n-gram table makes
    /// the pages of all of them resident at once (one call per window could evict an earlier
    /// window's pages).
    fn ple_prepare_many(
        &self,
        b: &B,
        sessions: &[&mut Session<B>],
        windows: &[&[u32]],
    ) -> Result<()> {
        let Some(tier) = self.w.ple_table.as_ref().and_then(|tb| tb.tier.as_ref()) else {
            return Ok(());
        };
        let mut seq = Vec::new();
        for (s, w) in sessions.iter().zip(windows) {
            let n_gdn = s.ssm.len();
            let mut ctx = [0f32; 2];
            b.download(&s.conv[n_gdn + 1], &mut ctx)?;
            seq.extend(ctx.iter().map(|v| v.to_bits()));
            seq.extend_from_slice(w);
        }
        tier.ensure(&seq)
    }

    /// The forward pass proper (inside a recorded step when graphed): final-mixed rows in
    /// `ws.hidden`, each session's record and taps filled, each session advanced past its window.
    fn fused_body(
        &self,
        b: &B,
        sessions: &mut [&mut Session<B>],
        ws: &mut Workspace<B>,
        ids: &[u32],
        rows: &[(usize, usize)],
    ) -> Result<()> {
        let t = ids.len();
        for (s, &(r0, m)) in sessions.iter_mut().zip(rows) {
            let Session { spec, pos, q4_spec, .. } = &mut **s;
            let sp = spec.as_mut().expect("verify_prep_qwen4 allocates it");
            sp.pos0 = *pos;
            sp.tokens = m;
            sp.recording = true;
            sp.batch_row0 = None;
            q4_spec.as_mut().expect("verify_prep_qwen4 allocates it").ids = ids[r0..r0 + m].to_vec();
        }
        let r = self.fused_layers(b, sessions, ws, ids, rows);
        for s in sessions.iter_mut() {
            if let Some(sp) = s.spec.as_mut() {
                sp.recording = false;
            }
        }
        r?;
        ws.last_row = t - 1;
        let Workspace { q4, hidden, resid, .. } = &mut *ws;
        let q4 = q4.as_mut().expect("Qwen4 workspace");
        // MTP's stem reads the window's residual streams (as verify_body_qwen4).
        if self.w.mtp.is_some() {
            b.copy(&q4.r, 0, resid, 0, t * self.cfg.wide())?;
        }
        self.q4_final_rows(b, q4, hidden, t)?;
        for (s, &(r0, m)) in sessions.iter_mut().zip(rows) {
            if let Some(c) = s.dsp2.as_mut() {
                c.capture_hidden(b, &ws.hidden, r0, m)?;
            }
        }
        Ok(())
    }

    /// The layers of [`Self::fused_body`]: [`Self::chunk_qwen4`]'s verify path over several
    /// sessions' windows.
    fn fused_layers(
        &self,
        b: &B,
        sessions: &mut [&mut Session<B>],
        ws: &mut Workspace<B>,
        ids: &[u32],
        rows: &[(usize, usize)],
    ) -> Result<()> {
        let (c, w) = (&self.cfg, &self.w);
        let q = *self.q4();
        let t = ids.len();
        let (hd, wide) = (c.hidden, c.wide());
        // A lookup an earlier chunk queued ahead and never joined must not overlap these writes.
        b.ple_join()?;
        b.embed(ids, &w.view(&w.embed), &mut ws.x)?;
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
            q4.rb_mode = false;
            q4.r_live = true;
            if q.ple.is_some() {
                let bits: Vec<f32> = ids.iter().map(|&i| f32::from_bits(i)).collect();
                b.write_at(&mut q4.ids, 0, &bits)?;
            }
        }
        // Every row's rotary position (text: the same on each axis), axis-major.
        let mut tri = Vec::with_capacity(t);
        for (s, &(_, m)) in sessions.iter().zip(rows) {
            let p0 = s.pos as i64 + s.rope_delta;
            for j in 0..m {
                let p = u32::try_from(p0 + j as i64)
                    .map_err(|_| Error::Shape("negative rotary position".into()))?;
                tri.push(p);
            }
        }
        let axes: Vec<u32> = (0..3).flat_map(|_| tri.iter().copied()).collect();
        let n_gdn = sessions[0].ssm.len();
        let n_attn = c.attention_layers();
        let (mut ai, mut gi) = (0, 0);
        for (li, l) in w.layers.iter().enumerate() {
            if GRAPH_SEGMENT_STARTS.contains(&li) {
                b.graph_break()?;
            }
            let hc = l.hc.as_ref().expect("Qwen4 layer has hyper-connections");
            let mut pending = li > 0;
            if let (Some(pw), Some(pc)) = (&hc.ple, &q.ple) {
                if pending {
                    let Workspace { q4, y, .. } = &mut *ws;
                    self.hc_post(b, q4.as_mut().expect("Qwen4 workspace"), y, t)?;
                    pending = false;
                }
                self.q4_r_live(b, ws.q4.as_mut().expect("Qwen4 workspace"), t)?;
                self.fused_ple_block(b, sessions, ws, pw, pc, rows, n_gdn)?;
            }
            {
                let Workspace { q4, h, y, .. } = &mut *ws;
                let q4 = q4.as_mut().expect("Qwen4 workspace");
                self.hc_pre(b, &hc.attn, q4, h, y, false, pending, t)?;
            }
            for (s, &(r0, m)) in sessions.iter_mut().zip(rows) {
                if let Some(cd) = s.dsp2.as_mut() {
                    cd.capture_input(b, &ws.h, r0, li, m)?;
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
                        false,
                    )?;
                    let (cw, al, dt) = (w.param(*conv), w.param(*a_log), w.param(*dt_bias));
                    let (qkv_w, ab_w) = (c.gdn_qkv(), 2 * c.gdn_v_heads);
                    let o_w = c.gdn_v_heads * c.gdn_v_dim;
                    for (s, &(r0, m)) in sessions.iter_mut().zip(rows) {
                        let Session { conv: s_conv, ssm: s_ssm, q4_spec, .. } = &mut **s;
                        let rec = q4_spec.as_mut().expect("verify_prep_qwen4 allocates it");
                        let Q4Spec { qkv: rq, conv_out: ro, ab: ra, .. } = &mut **rec;
                        // The window's raw rows go to its record (commit replays from them).
                        b.copy(&ws.qkv, r0 * qkv_w, &mut rq[gi], 0, m * qkv_w)?;
                        b.copy(&ws.ab, r0 * ab_w, &mut ra[gi], 0, m * ab_w)?;
                        let cs = ConvShape {
                            tokens: m,
                            channels: qkv_w,
                            width: c.conv_width,
                            row0: 0,
                        };
                        let gs = GdnShape {
                            tokens: m,
                            k_heads: c.gdn_k_heads,
                            v_heads: c.gdn_v_heads,
                            k_dim: c.gdn_k_dim,
                            v_dim: c.gdn_v_dim,
                            row0: 0,
                        };
                        let Workspace { spec_state, o, q4, .. } = &mut *ws;
                        let (sc, ss) = spec_state.as_mut().expect("verify_prep_qwen4 allocates it");
                        b.conv1d_silu_from(&rq[gi], cw, &s_conv[gi], sc, &mut ro[gi], cs)?;
                        if r0 == 0 {
                            b.gated_delta_net_out(&ro[gi], &ra[gi], al, dt, &s_ssm[gi], ss, o, gs)?;
                        } else {
                            let fz = q4.as_mut().expect("Qwen4").fused.as_mut().expect("ensured");
                            b.gated_delta_net_out(&ro[gi], &ra[gi], al, dt, &s_ssm[gi], ss, &mut fz.o, gs)?;
                            b.copy(&fz.o, 0, o, r0 * o_w, m * o_w)?;
                        }
                    }
                    let vrows = t * c.gdn_v_heads;
                    let tiled = tile_v_heads(b, c, ws, t)?;
                    let o = if tiled { &ws.conv_out } else { &ws.o };
                    if c.gdn_sigmoid_gate {
                        b.rms_norm_sigmoid_gated_linear(
                            o,
                            w.param(*norm),
                            &mut ws.z,
                            vrows,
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
                            vrows,
                            c.gdn_v_dim,
                            c.eps,
                            NormKind::Plain,
                        )?;
                        b.linear(&ws.z, &w.view(out), &mut ws.y, t)?;
                    }
                    gi += 1;
                }
                Mixer::Attention { .. } => {
                    let qw = self.qsa_project(b, ws, &l.mixer, t, Rope::Axes(&axes))?;
                    for (s, &(r0, m)) in sessions.iter_mut().zip(rows) {
                        let pos0 = s.pos;
                        if r0 == 0 {
                            self.qsa_attend(b, s, ws, qw, ai, n_attn, (m, pos0), None)?;
                        } else {
                            self.fused_attend_staged(b, s, ws, qw, ai, n_attn, r0, m)?;
                        }
                        if let Some(cd) = s.dsp2.as_mut() {
                            let dense = (pos0 + m) / q.qsa.ratio <= q.qsa.budget / q.qsa.ratio;
                            let q4 = ws.q4.as_ref().expect("Qwen4 workspace");
                            cd.capture_sel(b, (!dense).then_some(&q4.sel), 0, li, m)?;
                        }
                    }
                    self.qsa_out(b, ws, &l.mixer, t)?;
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
        for (s, &(_, m)) in sessions.iter_mut().zip(rows) {
            // Text windows: no explicit rotary position for the open block (as chunk_qwen4).
            let (pos0, ratio) = (s.pos, q.qsa.ratio);
            let end = pos0 + m;
            if end.is_multiple_of(ratio) || (end / ratio) * ratio >= pos0 {
                s.q4.open_rope = None;
            }
            s.pos = end;
        }
        Ok(())
    }

    /// [`Self::qsa_attend`] of the window at rows `r0 .. r0 + m` of the projections: staged at
    /// row 0 of [`FusedBufs`] (swapped in for the workspace's buffers), its output copied back.
    #[allow(clippy::too_many_arguments)]
    fn fused_attend_staged(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut Workspace<B>,
        qw: &QsaWeights,
        ai: usize,
        n_attn: usize,
        r0: usize,
        m: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        let q = *self.q4();
        let (qd, kd) = (c.q_dim(), c.kv_dim());
        let (id, iqd) = (q.qsa.dim, q.qsa.heads * q.qsa.dim);
        let mut fz = ws
            .q4
            .as_mut()
            .expect("Qwen4 workspace")
            .fused
            .take()
            .expect("ensure_fused_bufs");
        let staged = (|| -> Result<()> {
            b.copy(&ws.qn, r0 * qd, &mut fz.qn, 0, m * qd)?;
            b.copy(&ws.kn, r0 * kd, &mut fz.kn, 0, m * kd)?;
            b.copy(&ws.v, r0 * kd, &mut fz.v, 0, m * kd)?;
            let q4 = ws.q4.as_ref().expect("Qwen4 workspace");
            b.copy(&q4.ik, r0 * id, &mut fz.ik, 0, m * id)?;
            b.copy(&q4.iqn, r0 * iqd, &mut fz.iqn, 0, m * iqd)
        })();
        let r = staged.and_then(|()| {
            swap_staged(ws, &mut fz);
            let r = self.qsa_attend(b, s, ws, qw, ai, n_attn, (m, s.pos), None);
            swap_staged(ws, &mut fz);
            r
        });
        let r = r.and_then(|()| b.copy(&fz.attn, 0, &mut ws.attn, r0 * qd, m * qd));
        ws.q4.as_mut().expect("Qwen4 workspace").fused = Some(fz);
        r
    }

    /// The PLE block of a fused pass: each window's lookup (on its session's n-gram context),
    /// the projections and the gate over all rows, then each window's convolution on a copy of
    /// its session's history (its input rows into the record, as `ple_block` does for a verify).
    #[allow(clippy::too_many_arguments)]
    fn fused_ple_block(
        &self,
        b: &B,
        sessions: &mut [&mut Session<B>],
        ws: &mut Workspace<B>,
        pw: &PleWeights,
        pc: &super::super::config::PleConfig,
        rows: &[(usize, usize)],
        n_gdn: usize,
    ) -> Result<()> {
        let (c, w) = (&self.cfg, &self.w);
        let q = self.q4();
        let (st, hd, wide) = (q.streams, c.hidden, c.wide());
        let t = rows.last().map_or(0, |&(r0, m)| r0 + m);
        let embed = pc.embed_dim();
        let table = w.ple_table.as_ref().expect("Qwen4 PLE table");
        let shape = |m: usize| PleEmbedShape {
            tokens: m,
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
        let q4 = ws.q4.as_mut().expect("Qwen4 workspace");
        for (s, &(r0, m)) in sessions.iter().zip(rows) {
            let hist_in = &s.conv[n_gdn + 1];
            let (tb, lut, ctl) = (&table.table, &table.lut, &table.ctl);
            let Q4Bufs { ids, hist, ple_e, fused, .. } = &mut *q4;
            if r0 == 0 {
                b.ple_embed(tb, lut, ctl, ids, 0, hist_in, hist, ple_e, shape(m))?;
            } else {
                let fz = fused.as_mut().expect("ensure_fused_bufs");
                b.ple_embed(tb, lut, ctl, ids, r0, hist_in, hist, &mut fz.ple_e, shape(m))?;
                b.copy(&fz.ple_e, 0, ple_e, r0 * embed, m * embed)?;
            }
        }
        b.linear(&q4.ple_e, &w.view(&pw.key), &mut q4.ple_gv, t)?;
        b.linear(&q4.ple_e, &w.view(&pw.value), &mut q4.ple_val, t)?;
        let (nk, nq, nc) = (w.param(pw.norm_key), w.param(pw.norm_query), w.param(pw.norm_conv));
        let Q4Bufs { ple_gv, r, ple_val, xn, gate, fused, .. } = &mut *q4;
        b.ple_mix(ple_gv, r, ple_val, nk, nq, nc, xn, gate, t, st, hd, c.eps)?;
        let hist = pc.history();
        for (s, &(r0, m)) in sessions.iter_mut().zip(rows) {
            let dshape = DilatedConvShape {
                tokens: m,
                channels: wide,
                width: pc.conv_width,
                dilation: pc.dilation,
            };
            let Session { conv, q4_spec, .. } = &mut **s;
            let rec = q4_spec.as_mut().expect("verify_prep_qwen4 allocates it");
            b.copy(xn, r0 * wide, &mut rec.ple_gn, 0, m * wide)?;
            b.copy(&conv[n_gdn], 0, &mut rec.ple_state, 0, hist * wide)?;
            let cw = w.param(pw.conv);
            if r0 == 0 {
                b.conv1d_dilated_silu_add(&rec.ple_gn, cw, &mut rec.ple_state, r, ple_gv, gate, dshape)?;
            } else {
                let fz = fused.as_mut().expect("ensure_fused_bufs");
                b.copy(r, r0 * wide, &mut fz.r, 0, m * wide)?;
                b.copy(ple_gv, r0 * wide, &mut fz.gv, 0, m * wide)?;
                b.conv1d_dilated_silu_add(&rec.ple_gn, cw, &mut rec.ple_state, &mut fz.r, &fz.gv, &mut fz.gate, dshape)?;
                b.copy(&fz.r, 0, r, r0 * wide, m * wide)?;
            }
        }
        Ok(())
    }

    /// `VELOX_Q4_FUSED_CHECK`: verifies each window of the fused pass again on its own (from the
    /// same state: a verify leaves the committed state as it was) and logs how its candidate rows
    /// compare with the fused pass's `fused`.
    #[allow(clippy::too_many_arguments)]
    fn fused_compare(
        &self,
        b: &B,
        sessions: &mut [&mut Session<B>],
        ws: &mut Workspace<B>,
        windows: &[&[u32]],
        k: usize,
        limit: usize,
        fused: &[Vec<Vec<(u32, f32)>>],
    ) -> Result<()> {
        let (mut rows, mut top1, mut worst) = (0usize, 0usize, 0f32);
        for ((s, w), f) in sessions.iter_mut().zip(windows).zip(fused) {
            let pos0 = s.spec.as_ref().expect("verified").pos0;
            s.pos = pos0;
            let solo = self.verify_qwen4(b, s, ws, w, k, limit)?;
            for (a, z) in solo.iter().zip(f) {
                rows += 1;
                if a.first().map(|x| x.0) == z.first().map(|x| x.0) {
                    top1 += 1;
                }
                if let (Some(x), Some(y)) = (a.first(), z.iter().find(|c| Some(c.0) == a.first().map(|x| x.0))) {
                    worst = worst.max((x.1 - y.1).abs());
                }
            }
        }
        eprintln!(
            "[fused-check] {} windows, {rows} rows: top-1 agrees on {top1}, max |d logprob| of the solo top-1 {worst:.4}",
            windows.len()
        );
        Ok(())
    }
}

/// Swaps the staged rows in for (and back out of) the workspace buffers `qsa_attend` reads and
/// writes.
fn swap_staged<B: Backend>(ws: &mut Workspace<B>, fz: &mut FusedBufs<B>) {
    std::mem::swap(&mut ws.qn, &mut fz.qn);
    std::mem::swap(&mut ws.kn, &mut fz.kn);
    std::mem::swap(&mut ws.v, &mut fz.v);
    std::mem::swap(&mut ws.attn, &mut fz.attn);
    let q4 = ws.q4.as_mut().expect("Qwen4 workspace");
    std::mem::swap(&mut q4.ik, &mut fz.ik);
    std::mem::swap(&mut q4.iqn, &mut fz.iqn);
}
