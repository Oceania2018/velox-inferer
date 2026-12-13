//! MTP draft predictor (`Qwen3_5MTP`): one attention block conditioned on the target's
//! final-normed hidden state `h_t` and the embedding of the following token `x_(t+1)`:
//!
//! ```text
//! u = input_projection(concat(norm_e(embed(x_(t+1))), norm_h(h_t)))
//! u = block(u)                      // the target's attention + FFN geometry, private weights/KV
//! draft_hidden = final_norm(u)      // predicts x_(t+2); feeds the next MTP step recursively
//! ```
//!
//! MTP row `r` therefore pairs target row `r` with token `r + 1`, at row `r`'s rotary position,
//! and writes MTP KV row `r`. Draft logits come from the proposal head (a vocabulary subset)
//! when the artifact has one, otherwise from the target's output head.

use velox_core::backend::{Backend, NormKind, WeightView};
use velox_core::{Error, KvFormat, Result};

use super::weights::MtpWeights;
use super::{Qwen35Text, Rope, Workspace};

/// MTP attention cache, one row per target cache row.
pub struct MtpSession<B: Backend> {
    kv: (B::Buffer, B::Buffer),
    /// Qwen4: the MTP layer's own one-layer session (QSA K/V and index caches); `kv` is unused.
    q4: Option<super::Session<B>>,
    pub capacity: usize,
}

/// Activations of MTP calls of up to `rows` rows, plus a block workspace of its own so that the
/// target's workspace (whose last row feeds the next target step) is never touched.
pub struct MtpWorkspace<B: Backend> {
    rows: usize,
    block: Workspace<B>,
    e_in: B::Buffer,
    e: B::Buffer,
    h_in: B::Buffer,
    h: B::Buffer,
    cat: B::Buffer,
    /// Draft hidden rows of the latest `mtp_rows` (`[rows, mtp_dim]`: Qwen4 keeps the residual
    /// streams, which the next MTP step reads, and mixes them for the head in `mtp_draft`).
    pub out: B::Buffer,
    last: B::Buffer,
    logits: B::Buffer,
}

/// The token embeddings an MTP call pairs with its hidden rows.
pub enum MtpNext<'a, Buf> {
    /// Token ids, embedded here (decode: drafts, accepted tokens).
    Ids(&'a [u32]),
    /// Rows of already composed embeddings (prefill: image placeholders carry vision rows).
    Rows { buf: &'a Buf, row0: usize },
}

impl<B: Backend> Qwen35Text<B> {
    pub fn has_mtp(&self) -> bool {
        self.w.mtp.is_some()
    }

    /// Width of the rows MTP conditions on and chains through (`mw.out`): the hidden size, or
    /// Qwen4's residual width (`streams * hidden`).
    pub fn mtp_dim(&self) -> usize {
        match self.cfg.qwen4 {
            Some(_) => self.cfg.wide(),
            None => self.cfg.hidden,
        }
    }

    /// The target rows MTP conditions on (`mtp_dim` wide): the latest verify window's
    /// (`verify`) or the latest kept chunk's. Final-normed hidden rows, or Qwen4's residual.
    pub fn mtp_source<'a>(&self, ws: &'a Workspace<B>, verify: bool) -> &'a B::Buffer {
        match (&self.cfg.qwen4, verify) {
            (Some(_), _) => &ws.resid,
            (None, true) => &ws.hidden,
            (None, false) => &ws.rows_hidden,
        }
    }

    pub fn mtp_session(&self, b: &B, capacity: usize) -> Result<MtpSession<B>> {
        if self.cfg.qwen4.is_some() {
            return Ok(MtpSession {
                kv: (b.alloc(1)?, b.alloc(1)?),
                q4: Some(self.q4_mtp_session(b, capacity)?),
                capacity,
            });
        }
        let kv = self.cfg.kv_dim();
        Ok(MtpSession {
            kv: (b.alloc(capacity * kv)?, b.alloc(capacity * kv)?),
            q4: None,
            capacity,
        })
    }

    pub fn mtp_workspace(&self, b: &B, rows: usize) -> Result<MtpWorkspace<B>> {
        let h = self.cfg.hidden;
        let d = self.mtp_dim();
        let vocab = self
            .w
            .proposal
            .as_ref()
            .map_or(self.cfg.vocab, |p| p.token_ids.len());
        Ok(MtpWorkspace {
            rows,
            block: self.workspace(b, rows)?,
            e_in: b.alloc(rows * h)?,
            e: b.alloc(rows * h)?,
            h_in: b.alloc(rows * h)?,
            h: b.alloc(rows * h)?,
            cat: b.alloc(rows * 2 * h)?,
            out: b.alloc(rows * d)?,
            last: b.alloc(h)?,
            logits: b.alloc(vocab)?,
        })
    }

    /// Runs `t` MTP rows at cache rows `pos0..pos0 + t`: hidden rows `hidden[hidden_row0..]`
    /// paired with `next`. Draft hidden rows land in `mw.out`.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_rows(
        &self,
        b: &B,
        ms: &mut MtpSession<B>,
        mw: &mut MtpWorkspace<B>,
        hidden: &B::Buffer,
        hidden_row0: usize,
        next: MtpNext<'_, B::Buffer>,
        t: usize,
        pos0: usize,
        rope: MtpRope<'_>,
    ) -> Result<()> {
        let m: &MtpWeights = self
            .w
            .mtp
            .as_ref()
            .ok_or_else(|| Error::Config("artifact has no MTP component".into()))?;
        let (c, w) = (&self.cfg, &self.w);
        let hd = c.hidden;
        if t == 0 {
            return Ok(());
        }
        if t > mw.rows || pos0 + t > ms.capacity {
            return Err(Error::Shape(format!(
                "mtp_rows: {t} rows at {pos0} (workspace {}, capacity {})",
                mw.rows, ms.capacity
            )));
        }
        match next {
            MtpNext::Ids(ids) => {
                if ids.len() != t {
                    return Err(Error::Shape("mtp_rows: one next token per row".into()));
                }
                b.embed(ids, &w.view(&w.embed), &mut mw.e_in)?;
            }
            MtpNext::Rows { buf, row0 } => b.copy(buf, row0 * hd, &mut mw.e_in, 0, t * hd)?,
        }
        if let Some(s) = ms.q4.as_mut() {
            // Qwen4: rotary positions as the target's (cache row + rope_delta, or explicit).
            let (rope, positions) = match rope {
                MtpRope::At(p) => {
                    s.rope_delta = p as i64 - pos0 as i64;
                    (Rope::At(p), None)
                }
                MtpRope::Positions(p) => (Rope::At(0), Some(p)),
            };
            let axes: Vec<u32>;
            let rope = match positions {
                Some(p) => {
                    axes = (0..3)
                        .flat_map(|a| p.iter().map(move |tri| tri[a]))
                        .collect();
                    Rope::Axes(&axes)
                }
                None => rope,
            };
            let MtpWorkspace { block, e_in, out, .. } = mw;
            return self.q4_mtp_rows(
                b,
                m,
                s,
                block,
                hidden,
                hidden_row0,
                e_in,
                out,
                (t, pos0),
                rope,
                positions,
            );
        }
        b.copy(hidden, hidden_row0 * hd, &mut mw.h_in, 0, t * hd)?;
        b.rms_norm(
            &mw.e_in,
            w.param(m.embedding_norm),
            &mut mw.e,
            t,
            hd,
            c.eps,
            NormKind::Offset,
        )?;
        b.rms_norm(
            &mw.h_in,
            w.param(m.hidden_norm),
            &mut mw.h,
            t,
            hd,
            c.eps,
            NormKind::Offset,
        )?;
        b.concat_cols(&mw.e, &mw.h, &mut mw.cat, t, hd, hd)?;
        let ws = &mut mw.block;
        b.linear(&mw.cat, &w.view(&m.input_projection), &mut ws.x, t)?;
        let l = &m.layer;
        b.rms_norm(
            &ws.x,
            w.param(l.input_norm),
            &mut ws.h,
            t,
            hd,
            c.eps,
            NormKind::Offset,
        )?;
        let axes: Vec<u32>;
        let rope = match rope {
            MtpRope::At(p) => Rope::At(p),
            MtpRope::Positions(p) => {
                axes = (0..3)
                    .flat_map(|a| p.iter().map(move |tri| tri[a]))
                    .collect();
                Rope::Axes(&axes)
            }
        };
        // The MTP cache stays f32 whatever the target session stores.
        self.attention_mixer(
            b,
            ws,
            &l.mixer,
            &mut ms.kv,
            KvFormat::F32,
            (t, pos0),
            rope,
            (super::HTwin::NONE, false),
        )?;
        b.add(&mut ws.x, &ws.y, t * hd)?;
        b.rms_norm(
            &ws.x,
            w.param(l.post_norm),
            &mut ws.h,
            t,
            hd,
            c.eps,
            NormKind::Offset,
        )?;
        self.mlp(b, ws, l, t, super::HTwin::NONE)?;
        b.add(&mut ws.x, &ws.y, t * hd)?;
        b.rms_norm(
            &ws.x,
            w.param(m.final_norm),
            &mut mw.out,
            t,
            hd,
            c.eps,
            NormKind::Offset,
        )
    }

    /// The `k` best draft candidates (token id, logit) from draft hidden row `row` of `mw.out`,
    /// among vocabulary ids below `limit`.
    pub fn mtp_draft(
        &self,
        b: &B,
        mw: &mut MtpWorkspace<B>,
        row: usize,
        k: usize,
        limit: usize,
    ) -> Result<Vec<(u32, f32)>> {
        let w = &self.w;
        let hd = self.cfg.hidden;
        match (&self.cfg.qwen4, &w.mtp) {
            // Qwen4: the MTP head's final mixer collapses the row's residual streams.
            (Some(_), Some(m)) => {
                let MtpWorkspace { block, out, last, .. } = mw;
                self.q4_mtp_head(b, m, block, out, row, last)?;
            }
            _ => b.copy(&mw.out, row * hd, &mut mw.last, 0, hd)?,
        }
        let (head, map): (WeightView<'_, B::Buffer>, Option<&[u32]>) = match &w.proposal {
            Some(p) => (w.view(&p.head), Some(&p.token_ids)),
            None => (w.view(&w.head), None),
        };
        b.linear(&mw.last, &head, &mut mw.logits, 1)?;
        let n = head.rows;
        // With a proposal map, ids above `limit` are filtered after mapping, so fetch a margin.
        let cands = b.top_k(
            &mw.logits,
            1,
            n,
            if map.is_some() { n } else { limit.min(n) },
            k + 8,
        )?;
        Ok(cands
            .into_iter()
            .next()
            .unwrap_or_default()
            .into_iter()
            .map(|(i, v)| (map.map_or(i, |m| m[i as usize]), v))
            .filter(|&(id, _)| (id as usize) < limit)
            .take(k)
            .collect())
    }
}

/// Rotary positions of MTP rows: consecutive from a start (`cache row + rope_delta`), or one
/// (t, h, w) triple per row (prompts with images).
#[derive(Clone, Copy)]
pub enum MtpRope<'a> {
    At(usize),
    Positions(&'a [[u32; 3]]),
}
