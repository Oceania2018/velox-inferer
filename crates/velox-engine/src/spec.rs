//! Speculative decoding with the MTP draft model.
//!
//! Between rounds (target session at cache position `P`, token `c` sampled but not yet fed):
//! MTP KV holds rows `0..P` computed from the target's own hidden states, except right after a
//! prefill, when row `P - 1` is the *carry*: its pairing token `c` was not known yet. A round
//! verifies `[c, drafts..]` on the target, keeps the matching prefix (`commit`), then re-runs MTP
//! over the kept rows with the target's hidden states (repairing the KV rows that recursive
//! drafting filled with draft states) and drafts the next round from the last of them.

use crate::sampling::Sampler;
use velox_core::backend::Backend;
use velox_core::rng::Rng;
use velox_core::Result;
use velox_models::qwen3_5::{
    DFlashModel, DFlashState, DFlashWorkspace, DraftContext, Dsp2Model, Dsp2Ws, MtpNext, MtpRope, MtpSession,
    MtpWorkspace, Qwen35Text, Session, Workspace,
};

/// The last prompt row, waiting for the first sampled token.
struct Carry {
    row: usize,
    pos: Option<[u32; 3]>,
}

pub struct MtpDrafter<B: Backend> {
    /// Drafts per round right now; adapts to the acceptance rate within `2..=max_drafts`.
    pub draft_len: usize,
    pub max_drafts: usize,
    /// Moving average of the per-draft acceptance rate.
    accept_ema: f64,
    session: MtpSession<B>,
    mw: MtpWorkspace<B>,
    /// Hidden input of the next MTP step: the carry row, or the previous draft hidden row.
    prev: B::Buffer,
    carry: Option<Carry>,
}

impl<B: Backend> MtpDrafter<B> {
    pub fn new(
        b: &B,
        model: &Qwen35Text<B>,
        capacity: usize,
        rows: usize,
        draft_len: usize,
    ) -> Result<Self> {
        Ok(MtpDrafter {
            draft_len: draft_len.min(3).max(1),
            max_drafts: draft_len.max(1),
            accept_ema: 0.6,
            session: model.mtp_session(b, capacity)?,
            mw: model.mtp_workspace(b, rows.max(velox_models::qwen3_5::VERIFY_MAX))?,
            prev: b.alloc(model.mtp_dim())?,
            carry: None,
        })
    }

    /// Records a round's outcome and picks the next draft length: with per-draft acceptance `a`,
    /// the expected accepted run is about `a / (1 - a)`, so drafting one more than that wastes
    /// little when drafts are poor and lets long runs through when they are good (structured
    /// output often accepts > 90%).
    pub fn record(&mut self, accepted: usize, proposed: usize) {
        if proposed == 0 {
            return;
        }
        let rate = accepted as f64 / proposed as f64;
        self.accept_ema = 0.7 * self.accept_ema + 0.3 * rate;
        let a = self.accept_ema.min(0.98);
        let want = (a / (1.0 - a)).ceil() as usize + 1;
        self.draft_len = want.clamp(2.min(self.max_drafts), self.max_drafts);
    }

    /// Forgets the carry (a new prompt is about to be prefilled from `row`; MTP KV rows below it
    /// are still valid when the prefix was reused).
    pub fn reset(&mut self) {
        self.carry = None;
    }

    /// Feeds the MTP rows of one target prefill chunk: `ws.emb` / `ws.rows_hidden` hold `t` rows
    /// starting at cache row `row0`, whose rotary positions are `positions` (one triple per row)
    /// or `row + rope_delta`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_chunk(
        &mut self,
        b: &B,
        model: &Qwen35Text<B>,
        ws: &Workspace<B>,
        row0: usize,
        t: usize,
        rope_delta: i64,
        positions: Option<&[[u32; 3]]>,
    ) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        let hd = model.mtp_dim();
        let at = |row: usize| MtpRope::At((row as i64 + rope_delta).max(0) as usize);
        // The previous chunk's last row pairs with this chunk's first token.
        if let Some(c) = self.carry.take() {
            let pos = [c.pos.unwrap_or_default()];
            let rope = if c.pos.is_some() {
                MtpRope::Positions(&pos)
            } else {
                at(c.row)
            };
            let next = MtpNext::Rows {
                buf: &ws.emb,
                row0: 0,
            };
            model.mtp_rows(
                b,
                &mut self.session,
                &mut self.mw,
                &self.prev,
                0,
                next,
                1,
                c.row,
                rope,
            )?;
        }
        if t > 1 {
            let rope = match positions {
                Some(p) => MtpRope::Positions(&p[..t - 1]),
                None => at(row0),
            };
            let next = MtpNext::Rows {
                buf: &ws.emb,
                row0: 1,
            };
            model.mtp_rows(
                b,
                &mut self.session,
                &mut self.mw,
                model.mtp_source(ws, false),
                0,
                next,
                t - 1,
                row0,
                rope,
            )?;
        }
        b.copy(model.mtp_source(ws, false), (t - 1) * hd, &mut self.prev, 0, hd)?;
        self.carry = Some(Carry {
            row: row0 + t - 1,
            pos: positions.map(|p| p[t - 1]),
        });
        Ok(())
    }

    /// Drafts after `pending`, the token just sampled. First pairs the rows that still lack MTP
    /// state with their next tokens: the prefill carry, or `kept` hidden rows of the last verify
    /// (`ws.hidden`, cache rows from `row0`, followed by `next[..]` then `pending`).
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        b: &B,
        model: &Qwen35Text<B>,
        s: &Session<B>,
        ws: &Workspace<B>,
        row0: usize,
        kept_next: &[u32],
        pending: u32,
        limit: usize,
    ) -> Result<Vec<u32>> {
        let hd = model.mtp_dim();
        let delta = s.rope_delta;
        let at = |row: usize| MtpRope::At((row as i64 + delta).max(0) as usize);
        // Catch-up rows; the last one pairs with `pending` and yields the first draft. `row` is the
        // cache row of the next MTP step, `last` the output row the next draft comes from.
        let (mut row, mut last) = match self.carry.take() {
            Some(c) => {
                let pos = [c.pos.unwrap_or_default()];
                let rope = if c.pos.is_some() {
                    MtpRope::Positions(&pos)
                } else {
                    at(c.row)
                };
                let ids = [pending];
                model.mtp_rows(
                    b,
                    &mut self.session,
                    &mut self.mw,
                    &self.prev,
                    0,
                    MtpNext::Ids(&ids),
                    1,
                    c.row,
                    rope,
                )?;
                (c.row + 1, 0)
            }
            None => {
                let mut ids = kept_next.to_vec();
                ids.push(pending);
                let t = ids.len();
                model.mtp_rows(
                    b,
                    &mut self.session,
                    &mut self.mw,
                    model.mtp_source(ws, true),
                    0,
                    MtpNext::Ids(&ids),
                    t,
                    row0,
                    at(row0),
                )?;
                (row0 + t, t - 1)
            }
        };
        // Recursive drafts: each step pairs the previous draft hidden row with the draft it chose.
        let mut drafts = Vec::with_capacity(self.draft_len);
        while drafts.len() < self.draft_len {
            let Some(&(d, _)) = model.mtp_draft(b, &mut self.mw, last, 1, limit)?.first() else {
                break;
            };
            drafts.push(d);
            if drafts.len() == self.draft_len || row >= self.session.capacity {
                break;
            }
            b.copy(&self.mw.out, last * hd, &mut self.prev, 0, hd)?;
            model.mtp_rows(
                b,
                &mut self.session,
                &mut self.mw,
                &self.prev,
                0,
                MtpNext::Ids(&[d]),
                1,
                row,
                at(row),
            )?;
            last = 0;
            row += 1;
        }
        Ok(drafts)
    }
}

/// Speculative decoding with the DFlash2 block drafter: one masked-block forward proposes
/// `drafts` tokens, each with the proposal distribution it was drawn from, so verification can
/// use min(1, p / q) and the residual max(p - q, 0).
/// The short DFlash block (drafts per round) every request starts with unless configured; see
/// [`DFlashDrafter::observe`].
pub const ADAPT_LOW: usize = 7;

pub struct DFlashDrafter<B: Backend> {
    /// Drafts in the next block (adapted by [`Self::observe`] between `low` and `max`).
    pub drafts: usize,
    max: usize,
    low: usize,
    /// Running mean of accepted drafts per round.
    accepted: f32,
    state: DFlashState<B>,
    rng: Rng,
    /// Per draft of the last block, the drafter's probability of its pick among the column's
    /// candidates (softmax of their scores): what [`Self::confident`] cuts the window by.
    conf: Vec<f32>,
}

impl<B: Backend> DFlashDrafter<B> {
    /// A drafter of up to `drafts` drafts per block. Its activations live in a workspace from
    /// [`Self::workspace`], which drafters of several sequences can share.
    pub fn new(b: &B, dm: &DFlashModel<B>, drafts: usize) -> Result<Self> {
        Self::with_short(b, dm, drafts, ADAPT_LOW)
    }

    /// [`Self::new`] whose short block has `short` drafts (`short >= drafts`: no adaptation, every
    /// round drafts `drafts`).
    pub fn with_short(b: &B, dm: &DFlashModel<B>, drafts: usize, short: usize) -> Result<Self> {
        let max = Self::max_drafts(drafts);
        let low = max.min(short.max(1));
        Ok(DFlashDrafter {
            drafts: low,
            max,
            low,
            accepted: low as f32,
            state: dm.state(b)?,
            rng: Rng::new(0x5eed_df1a),
            conf: Vec::new(),
        })
    }

    pub(crate) fn max_drafts(drafts: usize) -> usize {
        drafts.clamp(1, velox_models::qwen3_5::VERIFY_MAX - 1)
    }

    /// Activations for drafters of up to `drafts` drafts that materialize up to `ctx_rows`
    /// context rows at once (the target's prefill chunk), proposing for up to `seqs` sequences at
    /// once with the short block.
    pub fn workspace(
        b: &B,
        dm: &DFlashModel<B>,
        target: &Qwen35Text<B>,
        ctx_rows: usize,
        drafts: usize,
        seqs: usize,
    ) -> Result<DFlashWorkspace<B>> {
        Self::workspace_short(b, dm, target, ctx_rows, drafts, ADAPT_LOW, seqs)
    }

    /// [`Self::workspace`] for drafters made by [`Self::with_short`] with `short`.
    pub fn workspace_short(
        b: &B,
        dm: &DFlashModel<B>,
        target: &Qwen35Text<B>,
        ctx_rows: usize,
        drafts: usize,
        short: usize,
        seqs: usize,
    ) -> Result<DFlashWorkspace<B>> {
        let max = Self::max_drafts(drafts);
        let short = max.min(short.max(1));
        dm.workspace(b, target, ctx_rows, max + 1, seqs * (short + 1))
    }

    /// Aligns the context with the target `frontier` before a proposal (see [`Self::draft`]).
    pub fn align(&mut self, dm: &DFlashModel<B>, frontier: usize) {
        let st = &mut self.state;
        if st.end > frontier {
            dm.rewind(st, frontier);
        } else if st.end < frontier {
            st.lo = frontier;
            st.end = frontier;
        }
    }

    /// Picks the drafts from a proposal made for this drafter's context (see
    /// [`DFlashModel::propose_batch`]), drawing each from the request `sampler`'s proposal
    /// distribution over the candidates.
    #[allow(clippy::type_complexity)]
    pub fn pick(
        &mut self,
        dm: &DFlashModel<B>,
        bc: &velox_models::qwen3_5::BlockCandidates,
        anchor: u32,
        sampler: &Sampler,
    ) -> (Vec<u32>, Vec<Vec<(u32, f32)>>) {
        let (rng, conf) = (&mut self.rng, &mut self.conf);
        conf.clear();
        dm.select(
            bc,
            anchor,
            &mut |scored, drafts| {
                let q = sampler.proposal(scored, drafts);
                conf.push(pick_probability(scored, &q));
                q
            },
            &mut || rng.uniform() * 0.5 + 0.5,
        )
    }

    /// The context rings (for saving them with a context-store entry).
    pub fn context(&self) -> &DFlashState<B> {
        &self.state
    }

    /// The context, for [`DFlashModel::materialize_batch`].
    pub fn context_mut(&mut self) -> &mut DFlashState<B> {
        &mut self.state
    }

    /// Replaces the context with `ctx` (restored with the target state it belongs to).
    pub fn restore_context(
        &mut self,
        b: &B,
        dm: &DFlashModel<B>,
        ctx: &DraftContext<B>,
    ) -> Result<()> {
        dm.load_context(b, &mut self.state, ctx)
    }

    /// Drops context rows from `pos` on (the target state there was replaced).
    pub fn forget(&mut self, dm: &DFlashModel<B>, pos: usize) {
        dm.rewind(&mut self.state, pos);
    }

    /// Drafts in the long block.
    pub fn long_block(&self) -> usize {
        self.max
    }

    /// Drafts in the short block.
    pub fn short_block(&self) -> usize {
        self.low
    }

    /// Starts a request at the short block.
    pub fn reset(&mut self) {
        self.drafts = self.low;
        self.accepted = self.low as f32;
    }

    /// Adapts the block to how many drafts the last round accepted: the long block while nearly
    /// every draft of the short one would be accepted (predictable text: more tokens per round for
    /// about the same verify cost), else the short one (a longer window then only costs more).
    pub fn observe(&mut self, accepted: usize) {
        self.accepted = 0.5 * self.accepted + 0.5 * accepted as f32;
        self.drafts = if self.accepted >= self.low as f32 - 0.5 {
            self.max
        } else {
            self.low
        };
    }

    /// Context for one target prefill chunk: `t` rows at cache rows `row0 ..` whose features the
    /// target captured in `ws`.
    pub fn prefill_chunk(
        &mut self,
        b: &B,
        dm: &DFlashModel<B>,
        dw: &mut DFlashWorkspace<B>,
        ws: &Workspace<B>,
        row0: usize,
        t: usize,
    ) -> Result<()> {
        // Only the chunk's last `window` rows stay in the drafter's sliding window: earlier ones
        // would be overwritten by them at once, so a longer chunk skips materializing them.
        let w = dm.cfg.window;
        if t > w {
            return dm.materialize(b, &mut self.state, dw, ws, t - w, row0 + t - w, w);
        }
        dm.materialize(b, &mut self.state, dw, ws, 0, row0, t)
    }

    /// Context for the `kept` committed rows of a verify (cache rows from `row0`), whose
    /// features are rows `feat_row ..` of `ws` (a batched verify's offset for this sequence).
    #[allow(clippy::too_many_arguments)]
    pub fn commit_rows(
        &mut self,
        b: &B,
        dm: &DFlashModel<B>,
        dw: &mut DFlashWorkspace<B>,
        ws: &Workspace<B>,
        feat_row: usize,
        row0: usize,
        kept: usize,
    ) -> Result<()> {
        dm.materialize(b, &mut self.state, dw, ws, feat_row, row0, kept)
    }

    /// Materializes the `kept` rows of the last verify (cache rows from `row0`, features in `ws`),
    /// aligns the context with the target `frontier`, and drafts after `anchor`. Returns the drafts
    /// and the proposal distribution of each.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn draft(
        &mut self,
        b: &B,
        dm: &DFlashModel<B>,
        dw: &mut DFlashWorkspace<B>,
        target: &Qwen35Text<B>,
        ws: &Workspace<B>,
        row0: usize,
        kept: usize,
        frontier: usize,
        anchor: u32,
        limit: usize,
        sampler: &Sampler,
    ) -> Result<(Vec<u32>, Vec<Vec<(u32, f32)>>)> {
        if kept > 0 {
            dm.materialize(b, &mut self.state, dw, ws, 0, row0, kept)?;
        }
        let st = &mut self.state;
        if st.end > frontier {
            dm.rewind(st, frontier);
        } else if st.end < frontier {
            // Rows without features (should not happen): continue with an empty context.
            st.lo = frontier;
            st.end = frontier;
        }
        let bc = dm.propose(b, target, st, dw, anchor, self.drafts, limit)?;
        let (rng, conf) = (&mut self.rng, &mut self.conf);
        conf.clear();
        Ok(dm.select(
            &bc,
            anchor,
            &mut |scored, drafts| {
                let q = sampler.proposal(scored, drafts);
                conf.push(pick_probability(scored, &q));
                q
            },
            &mut || rng.uniform() * 0.5 + 0.5,
        ))
    }

    /// How many leading drafts of the last block to verify: while the product of their pick
    /// probabilities stays at least `tau` (at least one). A window cut where the drafter is unsure
    /// verifies fewer rows (fewer distinct experts read) for few lost acceptances.
    pub fn confident(&self, tau: f32) -> usize {
        confident_len(&self.conf, tau)
    }

    /// The pick probabilities of the last block's drafts.
    pub fn confidences(&self) -> &[f32] {
        &self.conf
    }
}

/// Draft counts a batch round cuts its windows to. One length for every window, and few of them:
/// each set of lanes records a pass per length.
const BATCH_DRAFTS: [usize; 3] = [3, 5, 7];

/// What a batch round's rows cost, relative to the round's fixed part.
#[derive(Clone, Copy)]
pub(crate) struct RowCost {
    /// Any row of the windows.
    pub row: f32,
    /// A row that also goes through the routed experts.
    pub live: f32,
    /// A draft goes through them while the chance that it and all before it are kept is at least this.
    pub keep: f32,
}

/// The drafts every window of a batch round carries (at most `most`: one length for all), and how
/// many of them are worth verifying per lane: the length with the most tokens expected per unit
/// of time. `conf` holds each lane's pick probabilities.
pub(crate) fn batch_drafts(conf: &[&[f32]], most: usize, cost: RowCost) -> (usize, Vec<usize>) {
    let live = |c: &[f32], n: usize| confident_len(&c[..n.min(c.len())], cost.keep).min(n);
    let rate = |n: usize| {
        let (mut tokens, mut time) = (0.0, 1.0 + cost.row * (conf.len() * (n + 1)) as f32);
        for c in conf {
            let l = live(c, n);
            let mut p = 1.0f32;
            tokens += 1.0 + c[..l.min(c.len())].iter().map(|&x| { p *= x; p }).sum::<f32>();
            time += cost.live * (l + 1) as f32;
        }
        tokens / time
    };
    let n = BATCH_DRAFTS
        .into_iter()
        .filter(|&n| n < most)
        .fold(most, |best, n| if rate(n) > rate(best) { n } else { best });
    (n, conf.iter().map(|c| live(c, n)).collect())
}

/// Leading entries of `conf` whose product stays at least `tau`; at least one.
pub(crate) fn confident_len(conf: &[f32], tau: f32) -> usize {
    let mut p = 1.0f32;
    let mut n = 0;
    for &c in conf {
        p *= c;
        if n > 0 && p < tau {
            break;
        }
        n += 1;
    }
    n.max(1)
}

/// The drafter's probability of the proposal's most likely pick among `scored` (id, logit-scale
/// score): the softmax over the column's candidates.
fn pick_probability(scored: &[(u32, f32)], q: &[(u32, f32)]) -> f32 {
    let Some(&(pick, _)) = q.iter().max_by(|a, b| a.1.total_cmp(&b.1)) else {
        return 0.0;
    };
    let m = scored.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
    let (mut z, mut p) = (0.0f32, 0.0f32);
    for &(id, x) in scored {
        let e = (x - m).exp();
        z += e;
        if id == pick {
            p = e;
        }
    }
    if z > 0.0 { p / z } else { 0.0 }
}

/// The main lane's draft model.
pub enum Drafter<B: Backend> {
    Mtp(MtpDrafter<B>),
    DFlash(DFlashDrafter<B>),
    DSpine2(Box<DSpine2Drafter<B>>),
}

/// The DSpine2 drafter (`--draft-artifact` with a `dspine2` component, Qwen4 targets): one greedy step proposes 7 tokens
/// from the target's taps of its last committed row (see `velox_models::qwen3_5::Dsp2Model`).
pub struct DSpine2Drafter<B: Backend> {
    pub model: std::sync::Arc<Dsp2Model<B>>,
    pub ws: Dsp2Ws<B>,
    /// A step queued by `Dsp2Model::launch` and not yet read back.
    pub launched: bool,
}

impl<B: Backend> DSpine2Drafter<B> {
    /// A lane's drafter over the shared `model`; gives `s` its conditioning state.
    pub fn new(
        b: &B,
        target: &Qwen35Text<B>,
        s: &mut Session<B>,
        model: std::sync::Arc<Dsp2Model<B>>,
    ) -> Result<Self> {
        let ws = model.workspace(b, target)?;
        target.dspine2_attach(b, s)?;
        Ok(DSpine2Drafter {
            model,
            ws,
            launched: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{batch_drafts, confident_len, pick_probability};

    #[test]
    fn a_batch_verifies_the_drafts_worth_their_rows() {
        let (sure, unsure) = ([0.99f32; 7], [0.4f32; 7]);
        let (sure, unsure): (&[f32], &[f32]) = (&sure, &unsure);
        let cost = |row, live| super::RowCost { row, live, keep: 0.1 };
        assert_eq!(batch_drafts(&[sure; 4], 7, cost(0.015, 0.015)), (7, vec![7; 4]));
        // 0.4 and 0.16 are kept often enough, 0.064 is not.
        assert_eq!(batch_drafts(&[unsure; 4], 7, cost(0.015, 0.015)), (3, vec![2; 4]));
        // One length for all, each lane's own part of it verified.
        assert_eq!(batch_drafts(&[sure, unsure], 7, cost(0.001, 0.001)), (7, vec![7, 2]));
        // A shorter block is never lengthened.
        assert_eq!(batch_drafts(&[sure; 4], 2, cost(1.0, 1.0)).0, 2);
    }

    #[test]
    fn confident_drafts_stop_where_the_product_drops_below_tau() {
        assert_eq!(confident_len(&[0.9, 0.8, 0.3, 0.9], 0.3), 2);
        assert_eq!(confident_len(&[0.9, 0.9, 0.9], 0.3), 3);
        // The first draft always goes.
        assert_eq!(confident_len(&[0.1, 0.9], 0.3), 1);
        assert_eq!(confident_len(&[], 0.3), 1);
        let scored = [(5u32, 2.0f32), (7, 0.0)];
        let p = pick_probability(&scored, &[(5, 1.0)]);
        assert!((p - 1.0 / (1.0 + (-2.0f32).exp())).abs() < 1e-6);
        assert_eq!(pick_probability(&scored, &[]), 0.0);
    }
}
