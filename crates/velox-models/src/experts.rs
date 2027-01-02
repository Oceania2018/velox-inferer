//! Routed experts in system RAM and which of them live on the device
//! (docs/qwen4_exp.md#expert-offload); shared by the MoE models.
//!
//! Every layer's experts stay in system RAM; a pool of device slots shared by all layers holds
//! copies of the most selected ones. `moe_route` counts selections per expert on the device;
//! [`ExpertCache::update`] folds the counts into decayed scores and moves the best non-resident
//! experts into the slots of the worst resident ones. A move is stream-ordered (unmap, copy, map),
//! so queued steps read a consistent placement, and a slot is an exact copy: residency changes
//! speed, never results. [`ExpertCache::fix_upper`] gives some experts a slot for good, and
//! those need no copy in system RAM.

use velox_core::backend::{Fence, QueuePoint};
use velox_core::{ActPolicy, Backend, CopySpec, Error, ExpertBank, ExpertMatrix, Result};

const PROFILE_MAGIC: &[u8; 8] = b"VXEXPRF1";
/// The score [`ExpertCache::load_profile`] gives the most selected expert of a profile (the rest
/// in proportion): an ordering for the first placement, not a weight live counts must outvote.
pub const PROFILE_SEED: f32 = 4.0;

/// One layer's routed experts as `[gate | up | down]` records of `record_bytes` (a multiple of
/// 16) in system RAM the device reads directly.
pub struct ExpertRecords<B: Backend> {
    pub records: B::Buffer,
    /// Experts `records` holds: the first ones. The rest live in slots only
    /// ([`ExpertCache::fix_upper`]).
    pub held: usize,
    pub record_bytes: usize,
    pub gate: ExpertMatrix,
    pub up: ExpertMatrix,
    pub down: ExpertMatrix,
    /// `records` is device memory (every expert resident): no slots are needed.
    pub on_device: bool,
    /// Activation policies of gate/up's input and of down's ([`ExpertBank::act`], `down_act`).
    pub act: ActPolicy,
    pub down_act: ActPolicy,
}

const UNMAPPED: i32 = -1;

/// Pinned staging of [`ExpertCache::update_async`]: the counters' snapshot, two halves of map
/// rows (unmap, map), zeros for the reset, and the fence of the snapshot in flight with the
/// steps it covers.
struct Snapshot<B: Backend> {
    host: B::Buffer,
    maps: B::Buffer,
    zeros: B::Buffer,
    pending: Option<(Fence, u64)>,
}

/// A queue point already reached (a backend without fences synchronized instead).
struct Reached;

impl QueuePoint for Reached {
    fn wait(&self) -> Result<()> {
        Ok(())
    }
}

/// Outcome of one [`ExpertCache::update`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CacheReport {
    /// Selections since the previous update served from device slots, and from system RAM.
    pub hits: u64,
    pub misses: u64,
    /// Experts copied into slots by this update.
    pub moves: usize,
    pub resident: usize,
    /// Host time spent in updates (each waits for the device first), milliseconds.
    pub update_ms: f64,
}

impl CacheReport {
    pub fn hit_rate(&self) -> f64 {
        self.hits as f64 / (self.hits + self.misses).max(1) as f64
    }
}

/// A move that waits for its expert's next miss ([`ExpertCache::update_lazy`]).
struct Reserved {
    slot: usize,
    layer: usize,
    expert: usize,
    /// The resident the slot keeps until then.
    victim: Option<(usize, usize)>,
}

pub struct ExpertCache<B: Backend> {
    slots: B::Buffer,
    pub slot_bytes: usize,
    pub capacity: usize,
    /// Per layer `[experts]`: the slot of each expert (i32 bits), or -1.
    maps: Vec<B::Buffer>,
    /// Per layer `[4 experts]`: selections since the last update (f32), then the reservations'
    /// flags and victims ([`Backend::fills_reserved_slots`]).
    counts: Vec<B::Buffer>,
    /// Updates may reserve slots instead of copying experts ([`Self::set_lazy`]).
    lazy: bool,
    reserved: Vec<Reserved>,
    host_map: Vec<Vec<i32>>,
    /// (layer, expert) in each slot.
    owner: Vec<Option<(usize, usize)>>,
    score: Vec<Vec<f32>>,
    /// Selections of each expert since the cache was made.
    totals: Vec<Vec<u64>>,
    /// Score kept per update: an expert's score is its decayed selection count.
    pub decay: f32,
    /// A candidate replaces a resident only when its score beats `gain` times the resident's, plus 1
    /// (hysteresis against churn; Strata uses 1.5).
    pub gain: f32,
    /// When set, each update appends the selections it folded in as `(layer, expert, count)`
    /// (routing traces for studying cache policies offline).
    pub trace: Option<Vec<Vec<(u16, u16, u32)>>>,
    snap: Option<Snapshot<B>>,
    /// Physical chunks backing `slots` when it is virtual memory (see [`Self::shrink`]); empty
    /// when `slots` is one plain allocation.
    chunks: Vec<B::Chunk>,
    /// The first slots the backend may stage prefill's experts in ([`Backend::moe_lend_slots`]),
    /// and whether it has them now (no expert lives there then).
    lendable: usize,
    lent: bool,
    /// What the backend was last told: every expert has a slot ([`Self::tell_whole`]).
    whole: bool,
    /// Slots after the lendable ones whose experts never leave ([`Self::fix_upper`]).
    fixed: usize,
    /// Chunks of the pool's tail lent out ([`Self::lend_tail_chunks`]): their slots hold no
    /// experts until they come back.
    tail_out: usize,
    /// Bytes of one chunk of `slots` (0 without virtual memory).
    chunk_bytes: usize,
    /// Slots the pool was made with: its address range holds no more.
    made: usize,
    /// Chunks and slots of the pool without [`Self::set_extra`]'s (fixed at its first call).
    own: Option<(usize, usize)>,
    /// Slots [`Self::shrink`] keeps past the lendable ones, so the tail can still be lent.
    pub reserve: usize,
}

impl<B: Backend> ExpertCache<B> {
    /// A pool of `capacity` slots of `slot_bytes` (0 slots: every expert read from system RAM).
    pub fn new(
        b: &B,
        layers: usize,
        experts: usize,
        slot_bytes: usize,
        capacity: usize,
    ) -> Result<Self> {
        let unmapped = vec![f32::from_bits(UNMAPPED as u32); experts];
        // Slots in virtual memory when the backend has it, so `shrink` can give the tail back
        // without moving the slots (graphs recorded over them stay valid).
        let len = (capacity.max(1) * slot_bytes).div_ceil(4);
        let vm = b.vm_chunk_len();
        let (slots, chunks) = if vm > 0 && capacity > 0 {
            let mut slots = b.alloc_virtual(len)?;
            let mut chunks = Vec::with_capacity(len.div_ceil(vm));
            for i in 0..len.div_ceil(vm) {
                let c = b.alloc_chunk()?;
                b.map_chunk(&mut slots, i, &c)?;
                chunks.push(c);
            }
            (slots, chunks)
        } else {
            (b.alloc(len)?, Vec::new())
        };
        Ok(ExpertCache {
            lazy: false,
            reserved: Vec::new(),
            slots,
            slot_bytes,
            capacity,
            maps: (0..layers)
                .map(|_| b.upload(&unmapped))
                .collect::<Result<_>>()?,
            counts: (0..layers)
                .map(|_| b.alloc(4 * experts))
                .collect::<Result<_>>()?,
            host_map: vec![vec![UNMAPPED; experts]; layers],
            owner: vec![None; capacity],
            score: vec![vec![0.0; experts]; layers],
            totals: vec![vec![0; experts]; layers],
            decay: 0.7,
            gain: 1.25,
            trace: None,
            snap: None,
            chunks,
            lendable: 0,
            lent: false,
            whole: false,
            fixed: 0,
            tail_out: 0,
            chunk_bytes: vm * 4,
            made: capacity,
            own: None,
            reserve: 0,
        })
    }

    /// Offers the pool's first slots to the backend as prefill staging memory; they start lent.
    /// Call before any expert is placed.
    pub fn offer_slots(&mut self, b: &B, rec: &ExpertRecords<B>) -> Result<usize> {
        if self.capacity > 0 && !self.host_map.is_empty() {
            self.lendable = b.moe_lendable_slots(&self.bank(0, rec))?;
            self.lent = self.lendable > 0;
        }
        Ok(self.lendable)
    }

    /// Whether the lendable slots are the backend's now; `None` when there are none.
    pub fn lent(&self) -> Option<bool> {
        (self.lendable > 0).then_some(self.lent)
    }

    /// Lends the lendable slots to the backend (their experts go back to system RAM; scores stay,
    /// so the hot ones return first) or takes them back as free slots the next update fills.
    pub fn lend(&mut self, b: &B, lend: bool) -> Result<()> {
        if lend {
            self.tell_whole(b, false)?;
        }
        if self.lendable == 0 || self.lent == lend {
            return Ok(());
        }
        self.settle(b)?;
        if lend {
            let mut dirty = vec![false; self.maps.len()];
            for o in &mut self.owner[..self.lendable] {
                if let Some((l, e)) = o.take() {
                    self.host_map[l][e] = UNMAPPED;
                    dirty[l] = true;
                }
            }
            for (l, d) in dirty.iter().enumerate() {
                if *d {
                    self.write_map(b, l)?;
                }
            }
        }
        b.moe_lend_slots(lend)?;
        self.lent = lend;
        Ok(())
    }

    /// Before a wide step: when the pool has a slot for every expert and the backend can then run
    /// without the lendable ones ([`Backend::moe_bank_whole`]), takes them back, fills the free
    /// slots and returns true: the step reads no system RAM. False: the caller lends them.
    /// `layers`: each cache layer's records.
    pub fn hold_all(&mut self, b: &B, layers: &[&ExpertRecords<B>]) -> Result<bool> {
        let experts: usize = self.host_map.iter().map(Vec::len).sum();
        // Told first: a pool that lost slots since the last wide step must not leave the backend
        // believing it is whole.
        if !self.tell_whole(b, false)? || experts == 0 || self.usable() < experts {
            return Ok(false);
        }
        self.lend(b, false)?;
        if self.host_map.iter().flatten().any(|&s| s < 0) {
            self.settle(b)?;
            let mut free: Vec<usize> = (0..self.usable())
                .rev()
                .filter(|&i| self.owner[i].is_none())
                .collect();
            for (l, rec) in layers.iter().enumerate().take(self.maps.len()) {
                let missing: Vec<usize> = (0..self.host_map[l].len())
                    .filter(|&e| self.host_map[l][e] < 0)
                    .collect();
                for &e in &missing {
                    let slot = free.pop().expect("a slot for every expert");
                    b.copy(
                        &rec.records,
                        e * rec.record_bytes / 4,
                        &mut self.slots,
                        slot * self.slot_bytes / 4,
                        rec.record_bytes / 4,
                    )?;
                    self.host_map[l][e] = slot as i32;
                    self.owner[slot] = Some((l, e));
                }
                if !missing.is_empty() {
                    self.write_map(b, l)?;
                }
            }
        }
        self.tell_whole(b, true)
    }

    /// [`Backend::moe_bank_whole`]. A backend told that the pool is whole reads no record from
    /// system RAM at prefill widths, so whatever takes a slot from an expert says otherwise first:
    /// the step would read another expert's weights.
    fn tell_whole(&mut self, b: &B, whole: bool) -> Result<bool> {
        let used = b.moe_bank_whole(whole)?;
        self.whole = whole && used;
        Ok(used)
    }

    /// Whether every expert is in a slot (then no update can move anything).
    pub fn complete(&self) -> bool {
        self.reserved.is_empty() && self.host_map.iter().flatten().all(|&s| s >= 0)
    }

    /// Slots experts may use now: all but those in lent tail chunks.
    fn usable(&self) -> usize {
        if self.tail_out == 0 {
            return self.capacity;
        }
        (self.chunks.len() * self.chunk_bytes / self.slot_bytes).min(self.capacity)
    }

    /// Lets updates reserve slots ([`Self::update_lazy`]) where `b` fills them for banks like
    /// `rec`'s. Returns whether it ever does.
    pub fn set_lazy(&mut self, b: &B, rec: &ExpertRecords<B>) -> bool {
        self.lazy = self.capacity > 0
            && b.device_address(&self.maps[0]).is_some()
            && (1..=16).any(|rows| b.fills_reserved_slots(&self.bank(0, rec), rows));
        self.lazy
    }

    /// Whether to update with [`Self::update_lazy`] before a step of `rows` rows: only a step that
    /// can fill the reservations, or nothing would ever move.
    pub fn lazy_at(&self, b: &B, rec: &ExpertRecords<B>, rows: usize) -> bool {
        self.lazy && b.fills_reserved_slots(&self.bank(0, rec), rows)
    }

    /// Whether [`Self::lend_tail_chunks`] can lend: the slots live in virtual memory.
    pub fn can_lend_tail(&self) -> bool {
        !self.chunks.is_empty() && self.chunk_bytes > 0
    }

    /// Chunks of the tail lent out now.
    pub fn tail_out(&self) -> usize {
        self.tail_out
    }

    /// Lends `n` more chunks of physical memory from the end of the pool (their experts go back
    /// to system RAM; scores stay, so the hot ones return first). Errors, lending nothing, when
    /// the slots left would not cover the lendable ones.
    pub fn lend_tail_chunks(&mut self, b: &B, n: usize) -> Result<Vec<B::Chunk>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        self.settle(b)?;
        self.tell_whole(b, false)?;
        let left = self.chunks.len().saturating_sub(n);
        let usable = (left * self.chunk_bytes / self.slot_bytes.max(1)).min(self.capacity);
        if self.chunks.is_empty() || n > self.chunks.len() || usable < self.lendable + self.fixed {
            return Err(Error::Shape(format!(
                "expert cache: cannot lend {n} of {} chunks ({usable} slots left, {} lendable or fixed)",
                self.chunks.len(),
                self.lendable + self.fixed
            )));
        }
        // The tail's experts move into free or colder slots before it goes, so the coldest
        // residents leave instead of whichever happened to live at the end: a short decode after
        // a wide prefill keeps its hot experts on the device.
        let moved = self.keep_hot_tail(b, usable)?;
        let mut dirty = vec![false; self.maps.len()];
        for o in &mut self.owner[usable..] {
            if let Some((l, e)) = o.take() {
                self.host_map[l][e] = UNMAPPED;
                dirty[l] = true;
            }
        }
        for (l, d) in dirty.iter().enumerate() {
            if *d || moved[l] {
                self.write_map(b, l)?;
            }
        }
        // Nothing queued may read a chunk once it is gone.
        b.synchronize()?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let i = self.chunks.len() - 1;
            b.unmap_chunk(&mut self.slots, i)?;
            out.push(self.chunks.pop().expect("checked above"));
        }
        self.tail_out += n;
        Ok(out)
    }

    /// Moves the residents of slots `keep..` (hottest first) into free slots below `keep`, or
    /// over residents there that score lower (those go back to system RAM), with device copies.
    /// Evicted experts' maps are written before the copies, so steps already queued never read a
    /// slot being overwritten; the moved experts' maps are the caller's to write, after the copies
    /// (returned: the layers that need it). A backend without `copy_within` moves nothing;
    /// `VELOX_ELASTIC_KEEP_HOT=0` neither (the tail's experts are evicted, as before).
    fn keep_hot_tail(&mut self, b: &B, keep: usize) -> Result<Vec<bool>> {
        let mut moved = vec![false; self.maps.len()];
        let first = self.first_slot();
        if keep <= first || std::env::var("VELOX_ELASTIC_KEEP_HOT").is_ok_and(|v| v == "0") {
            return Ok(moved);
        }
        // A backend without the copy keeps the old behaviour: the tail is evicted.
        if let Err(Error::Unsupported(_)) = b.copy_within(&mut self.slots, 0, 0, 0) {
            return Ok(moved);
        }
        let mut tail: Vec<(f32, usize)> = (keep..self.capacity)
            .filter_map(|i| self.owner[i].map(|(l, e)| (self.score[l][e], i)))
            .collect();
        tail.sort_by(|a, b| b.0.total_cmp(&a.0));
        // Targets: free slots first, then residents coldest first.
        let mut free: Vec<usize> = (first..keep)
            .rev()
            .filter(|&i| self.owner[i].is_none())
            .collect();
        let mut cold: Vec<(f32, usize)> = (first..keep)
            .filter(|&i| !self.is_fixed(i))
            .filter_map(|i| self.owner[i].map(|(l, e)| (self.score[l][e], i)))
            .collect();
        cold.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut plan: Vec<(usize, usize)> = Vec::new();
        let mut evicted = vec![false; self.maps.len()];
        for &(s, from) in &tail {
            let to = match free.pop() {
                Some(i) => i,
                None => match cold.last() {
                    Some(&(c, i)) if s > c => {
                        cold.pop();
                        let (ol, oe) = self.owner[i].take().expect("resident slot");
                        self.host_map[ol][oe] = UNMAPPED;
                        evicted[ol] = true;
                        i
                    }
                    _ => break,
                },
            };
            plan.push((from, to));
        }
        if plan.is_empty() {
            return Ok(moved);
        }
        for (l, d) in evicted.iter().enumerate() {
            if *d {
                self.write_map(b, l)?;
            }
        }
        let words = self.slot_bytes / 4;
        for &(from, to) in &plan {
            b.copy_within(&mut self.slots, from * words, to * words, words)?;
            let (l, e) = self.owner[from].take().expect("tail resident");
            self.owner[to] = Some((l, e));
            self.host_map[l][e] = to as i32;
            moved[l] = true;
        }
        Ok(moved)
    }

    /// Takes back chunks [`Self::lend_tail_chunks`] lent (any of them, in any order): their slots
    /// are free again.
    pub fn return_tail_chunks(&mut self, b: &B, chunks: Vec<B::Chunk>) -> Result<()> {
        if chunks.len() > self.tail_out {
            return Err(Error::Shape(format!(
                "expert cache: {} chunks returned, {} lent",
                chunks.len(),
                self.tail_out
            )));
        }
        for c in chunks {
            let i = self.chunks.len();
            b.map_chunk(&mut self.slots, i, &c)?;
            self.chunks.push(c);
            self.tail_out -= 1;
        }
        Ok(())
    }

    /// Gives experts `held..` of every layer a slot for good and drops their copies in system RAM:
    /// `records` then holds the first `held` only. Their slots are never lent, evicted or given
    /// back. Call before any expert is placed and before a step is recorded (the records move).
    /// Returns the bytes of system RAM freed.
    pub fn fix_upper(&mut self, b: &B, layers: &mut [ExpertRecords<B>], held: usize) -> Result<usize> {
        let ne = self.host_map.first().map_or(0, Vec::len);
        let n = ne.saturating_sub(held) * self.maps.len();
        if n == 0 {
            return Ok(0);
        }
        // The first record stays: the backend tells the memory's kind by the records' address.
        if held == 0
            || layers.len() != self.maps.len()
            || self.lendable + n > self.usable()
            || self.fixed > 0
            || self.owner.iter().any(Option::is_some)
        {
            return Err(Error::Shape(format!(
                "expert cache: cannot fix {n} experts in {} slots ({} lendable)",
                self.usable(),
                self.lendable
            )));
        }
        let mut slot = self.lendable;
        let mut freed = 0;
        for (l, rec) in layers.iter_mut().enumerate() {
            let words = rec.record_bytes / 4;
            for e in held..ne {
                b.copy(&rec.records, e * words, &mut self.slots, slot * self.slot_bytes / 4, words)?;
                self.host_map[l][e] = slot as i32;
                self.owner[slot] = Some((l, e));
                slot += 1;
            }
            self.write_map(b, l)?;
            let mut kept = b.alloc_host(held * words)?;
            b.copy(&rec.records, 0, &mut kept, 0, held * words)?;
            // The old records are freed: nothing queued may still read them.
            b.synchronize()?;
            rec.records = kept;
            rec.held = held;
            freed += (ne - held) * rec.record_bytes;
        }
        self.fixed = n;
        Ok(freed)
    }

    /// Whether slot `i`'s expert never leaves ([`Self::fix_upper`]).
    fn is_fixed(&self, i: usize) -> bool {
        (self.lendable..self.lendable + self.fixed).contains(&i)
    }

    /// The first slot experts may use now.
    fn first_slot(&self) -> usize {
        if self.lent {
            self.lendable
        } else {
            0
        }
    }

    /// Layer `l`'s bank over its records.
    pub fn bank<'a>(&'a self, l: usize, rec: &'a ExpertRecords<B>) -> ExpertBank<'a, B::Buffer> {
        ExpertBank {
            records: &rec.records,
            held: rec.held,
            slots: &self.slots,
            map: &self.maps[l],
            experts: self.host_map[l].len(),
            slot_count: self.capacity,
            slot_bytes: self.slot_bytes,
            record_bytes: rec.record_bytes,
            gate: rec.gate,
            up: rec.up,
            down: rec.down,
            act: rec.act,
            down_act: rec.down_act,
        }
    }

    /// [`Self::bank`] and layer `l`'s selection counters together (for an op that routes and
    /// counts as it runs the experts, `moe_route_experts_shared`).
    pub fn bank_counting<'a>(
        &'a mut self,
        l: usize,
        rec: &'a ExpertRecords<B>,
    ) -> (ExpertBank<'a, B::Buffer>, &'a mut B::Buffer) {
        let bank = ExpertBank {
            records: &rec.records,
            held: rec.held,
            slots: &self.slots,
            map: &self.maps[l],
            experts: self.host_map[l].len(),
            slot_count: self.capacity,
            slot_bytes: self.slot_bytes,
            record_bytes: rec.record_bytes,
            gate: rec.gate,
            up: rec.up,
            down: rec.down,
            act: rec.act,
            down_act: rec.down_act,
        };
        (bank, &mut self.counts[l])
    }

    /// Selections of every expert (`[layer][expert]`) counted by the updates so far.
    pub fn totals(&self) -> &[Vec<u64>] {
        &self.totals
    }

    /// For each share of all selections counted so far, the fraction of experts (every layer's)
    /// that covers it when the most selected are taken first: how many slots a placement by
    /// popularity needs for that hit rate.
    pub fn coverage(&self, shares: &[f64]) -> Vec<f64> {
        let mut all: Vec<u64> = self.totals.iter().flatten().copied().collect();
        let n = all.len().max(1) as f64;
        all.sort_unstable_by(|a, b| b.cmp(a));
        let sum: u64 = all.iter().sum();
        shares
            .iter()
            .map(|&s| {
                let goal = s * sum as f64;
                let mut acc = 0u64;
                let k = all
                    .iter()
                    .position(|&c| {
                        acc += c;
                        acc as f64 >= goal
                    })
                    .map_or(all.len(), |i| i + 1);
                k as f64 / n
            })
            .collect()
    }

    /// [`Self::totals`] as a routing profile (Strata's profile.bin): magic, layers and experts as
    /// u32 LE, then every layer's totals as u64 LE.
    pub fn profile_bytes(&self) -> Vec<u8> {
        let experts = self.host_map.first().map_or(0, Vec::len);
        let mut out = Vec::with_capacity(16 + 8 * self.totals.len() * experts);
        out.extend_from_slice(PROFILE_MAGIC);
        out.extend_from_slice(&(self.totals.len() as u32).to_le_bytes());
        out.extend_from_slice(&(experts as u32).to_le_bytes());
        for t in self.totals.iter().flatten() {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out
    }

    /// Starts from a routing profile ([`Self::profile_bytes`]): its totals carry on in this
    /// cache's, and the free slots fill with the most selected experts of every layer, so the
    /// first requests after a start read hot experts from the device. Seeded scores are at most
    /// [`PROFILE_SEED`] selections, so live traffic overrides the profile within a few updates.
    /// Returns the experts placed.
    pub fn load_profile(
        &mut self,
        b: &B,
        layers: &[&ExpertRecords<B>],
        bytes: &[u8],
    ) -> Result<usize> {
        let experts = self.host_map.first().map_or(0, Vec::len);
        let n = self.totals.len();
        let header = |i: usize| u32::from_le_bytes(bytes[8 + 4 * i..12 + 4 * i].try_into().expect("4 bytes"));
        if bytes.len() < 16
            || &bytes[..8] != PROFILE_MAGIC
            || header(0) as usize != n
            || header(1) as usize != experts
            || bytes.len() != 16 + 8 * n * experts
        {
            return Err(velox_core::Error::Config(format!(
                "expert profile does not match {n} layers of {experts} experts"
            )));
        }
        let mut max = 0u64;
        for (i, c) in bytes[16..].chunks_exact(8).enumerate() {
            let t = u64::from_le_bytes(c.try_into().expect("8 bytes"));
            self.totals[i / experts][i % experts] += t;
            max = max.max(t);
        }
        if max == 0 {
            return Ok(0);
        }
        for (l, scores) in self.score.iter_mut().enumerate() {
            for (e, s) in scores.iter_mut().enumerate() {
                // The update below decays once: undo that so the seeds land at their scale.
                *s += PROFILE_SEED * self.totals[l][e] as f32 / max as f32 / self.decay.max(1e-3);
            }
        }
        // No evictions: only free slots fill.
        Ok(self.update(b, layers, 0)?.moves)
    }

    /// Keeps the first `keep` slots and gives the device memory of the rest back: their experts
    /// go back to system RAM (the hottest fill the lowest slots, so the coldest leave) and the
    /// whole chunks past slot `keep` are unmapped. The slots keep their address. Returns the
    /// bytes released; 0 when the slots are not virtual memory or `keep` keeps them all.
    pub fn shrink(&mut self, b: &B, keep: usize) -> Result<usize> {
        // The lendable slots stay (the backend's staging lives there), and the fixed experts.
        let keep = keep.max(self.lendable + self.fixed + self.reserve);
        if keep >= self.capacity || self.chunks.is_empty() {
            return Ok(0);
        }
        if self.tail_out > 0 {
            return Err(Error::Shape("expert cache: shrink with tail chunks lent".into()));
        }
        self.settle(b)?;
        self.tell_whole(b, false)?;
        let mut dirty = vec![false; self.maps.len()];
        for i in keep..self.capacity {
            if let Some((l, e)) = self.owner[i].take() {
                self.host_map[l][e] = UNMAPPED;
                dirty[l] = true;
            }
        }
        for (l, d) in dirty.iter().enumerate() {
            if *d {
                self.write_map(b, l)?;
            }
        }
        // Nothing queued may read a chunk once it is gone.
        b.synchronize()?;
        let chunk_bytes = b.vm_chunk_len() * 4;
        let first = (keep * self.slot_bytes).div_ceil(chunk_bytes).max(1);
        let mut freed = 0;
        while self.chunks.len() > first {
            b.unmap_chunk(&mut self.slots, self.chunks.len() - 1)?;
            self.chunks.pop();
            freed += chunk_bytes;
        }
        self.owner.truncate(keep);
        self.capacity = keep;
        Ok(freed)
    }

    /// Resizes the pool to its own slots plus those `extra` more bytes hold (0: its own again), up
    /// to the capacity it was made with. Growing maps new chunks past the end, free slots the next
    /// updates fill; it stops early when the device has no more. Shrinking moves the tail's hot
    /// experts into colder slots first. Returns the extra bytes held now. Errors while tail chunks
    /// are lent.
    pub fn set_extra(&mut self, b: &B, extra: usize) -> Result<usize> {
        if self.chunks.is_empty() || self.chunk_bytes == 0 || self.slot_bytes == 0 {
            return Ok(0);
        }
        if self.tail_out > 0 {
            return Err(Error::Shape("expert cache: resize with tail chunks lent".into()));
        }
        self.settle(b)?;
        self.tell_whole(b, false)?;
        let (own, own_slots) = *self.own.get_or_insert((self.chunks.len(), self.capacity));
        let most = (self.made * self.slot_bytes).div_ceil(self.chunk_bytes);
        let want = (own + extra / self.chunk_bytes).min(most).max(own);
        let slots = |chunks: usize| match chunks == own {
            true => own_slots,
            false => (chunks * self.chunk_bytes / self.slot_bytes).clamp(own_slots, self.made),
        };
        if want < self.chunks.len() {
            let keep = slots(want);
            let mut dirty = self.keep_hot_tail(b, keep)?;
            for o in &mut self.owner[keep..] {
                if let Some((l, e)) = o.take() {
                    self.host_map[l][e] = UNMAPPED;
                    dirty[l] = true;
                }
            }
            for (l, d) in dirty.iter().enumerate() {
                if *d {
                    self.write_map(b, l)?;
                }
            }
            // Nothing queued may read a chunk once it is gone.
            b.synchronize()?;
            while self.chunks.len() > want {
                b.unmap_chunk(&mut self.slots, self.chunks.len() - 1)?;
                self.chunks.pop();
            }
            self.owner.truncate(keep);
            self.capacity = keep;
        } else {
            while self.chunks.len() < want {
                let Ok(c) = b.alloc_chunk() else { break };
                b.map_chunk(&mut self.slots, self.chunks.len(), &c)?;
                self.chunks.push(c);
            }
            self.capacity = slots(self.chunks.len());
            self.owner.resize(self.capacity, None);
        }
        Ok((self.chunks.len() - own) * self.chunk_bytes)
    }

    /// Layer `l`'s selection counters, for `moe_route`.
    pub fn counts_mut(&mut self, l: usize) -> &mut B::Buffer {
        &mut self.counts[l]
    }

    /// Folds the selection counts into the scores, then moves up to `max_moves` experts into
    /// slots where they score better than the residents they replace.
    /// `layers`: each cache layer's records (what [`Self::bank`] reads).
    pub fn update(
        &mut self,
        b: &B,
        layers: &[&ExpertRecords<B>],
        max_moves: usize,
    ) -> Result<CacheReport> {
        self.update_steps(b, layers, max_moves, u64::MAX, false)
    }

    /// [`Self::update`] after `steps` forward steps: hits and misses count weight reads (a step
    /// reads a selected expert once for all its rows, so at most `steps` per expert), and with
    /// `score_reads` the scores do too, so a long prefill chunk weighs what it costs to read,
    /// not its token count.
    pub fn update_steps(
        &mut self,
        b: &B,
        layers: &[&ExpertRecords<B>],
        max_moves: usize,
        steps: u64,
        score_reads: bool,
    ) -> Result<CacheReport> {
        self.settle(b)?;
        let experts = self.host_map.first().map_or(0, Vec::len);
        let mut report = CacheReport::default();
        let zeros = vec![0f32; experts];
        let mut host = vec![0f32; experts];
        b.synchronize()?;
        let mut seen = Vec::new();
        for l in 0..self.counts.len() {
            b.download(&self.counts[l], &mut host)?;
            self.fold_layer(l, &host, steps, score_reads, &mut report, &mut seen);
            if host.iter().any(|&c| c != 0.0) {
                b.write_at(&mut self.counts[l], 0, &zeros)?;
            }
        }
        if let Some(t) = &mut self.trace {
            t.push(seen);
        }
        let (moves, dirty) = self.plan(max_moves);
        // Unmap the evicted, copy, then map the promoted: steps already queued keep reading the
        // old placement until the copies land.
        for (l, d) in dirty.iter().enumerate() {
            if *d {
                self.write_map(b, l)?;
            }
        }
        let mut promoted = vec![false; self.maps.len()];
        for &(slot, l, e) in &moves {
            let rec = layers[l];
            b.copy(
                &rec.records,
                e * rec.record_bytes / 4,
                &mut self.slots,
                slot * self.slot_bytes / 4,
                rec.record_bytes / 4,
            )?;
            self.host_map[l][e] = slot as i32;
            promoted[l] = true;
        }
        for (l, p) in promoted.iter().enumerate() {
            if *p {
                self.write_map(b, l)?;
            }
        }
        report.moves = moves.len();
        report.resident = self.owner.iter().filter(|o| o.is_some()).count();
        Ok(report)
    }

    /// [`Self::update_steps`] without waiting for the device: each call queues a snapshot of the
    /// selection counters (one batched copy into pinned system RAM, one batched reset) behind a
    /// fence, and acts on the previous call's snapshot, whose fence has long passed. Decisions
    /// lag one interval; the device never drains for an update. Map rewrites and slot copies go
    /// out as batches too (WSL2: ~6 ms per synchronous update of 40 layers, from 40 downloads, 40
    /// resets and per-layer map writes). Falls back to [`Self::update_steps`] on a backend
    /// without host-addressable memory.
    pub fn update_async(
        &mut self,
        b: &B,
        layers: &[&ExpertRecords<B>],
        max_moves: usize,
        steps: u64,
        score_reads: bool,
    ) -> Result<CacheReport> {
        self.settle(b)?;
        let (nl, ne) = (self.counts.len(), self.host_map.first().map_or(0, Vec::len));
        if self.snap.is_none() {
            let host = b.alloc_host(nl * ne)?;
            let maps = b.alloc_host(2 * nl * ne)?;
            if b.host_bytes(&host).is_none() || b.host_bytes(&maps).is_none() {
                return self.update_steps(b, layers, max_moves, steps, score_reads);
            }
            self.snap = Some(Snapshot {
                host,
                maps,
                zeros: b.alloc(ne.max(1))?,
                pending: None,
            });
        }
        let mut sn = self.snap.take().expect("snapshot state");
        let r = self.update_async_in(b, layers, max_moves, steps, score_reads, &mut sn, nl, ne);
        self.snap = Some(sn);
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn update_async_in(
        &mut self,
        b: &B,
        layers: &[&ExpertRecords<B>],
        max_moves: usize,
        steps: u64,
        score_reads: bool,
        sn: &mut Snapshot<B>,
        nl: usize,
        ne: usize,
    ) -> Result<CacheReport> {
        let mut report = CacheReport::default();
        if let Some((fence, snap_steps)) = sn.pending.take() {
            fence.wait()?;
            let counts: Vec<f32> = b
                .host_bytes(&sn.host)
                .expect("host snapshot")
                .chunks_exact(4)
                .take(nl * ne)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut seen = Vec::new();
            for l in 0..nl {
                let row = &counts[l * ne..(l + 1) * ne];
                self.fold_layer(l, row, snap_steps, score_reads, &mut report, &mut seen);
            }
            if let Some(t) = &mut self.trace {
                t.push(seen);
            }
            let (moves, dirty) = self.plan(max_moves);
            // Unmap the evicted (staging half 0), copy the records, map the promoted (half 1):
            // stream order keeps queued steps on a consistent placement. The fence above also
            // covers the previous update's copies out of both halves.
            self.stage_maps(b, sn, 0, &dirty)?;
            let ops: Vec<CopySpec<'_, B::Buffer>> = moves
                .iter()
                .map(|&(slot, l, e)| {
                    let rec = layers[l];
                    CopySpec {
                        src: &rec.records,
                        src_offset: e * rec.record_bytes / 4,
                        dst: 0,
                        dst_offset: slot * self.slot_bytes / 4,
                        len: rec.record_bytes / 4,
                    }
                })
                .collect();
            if !ops.is_empty() {
                b.copy_batch(&mut [&mut self.slots], &ops)?;
            }
            let mut promoted = vec![false; nl];
            for &(slot, l, e) in &moves {
                self.host_map[l][e] = slot as i32;
                promoted[l] = true;
            }
            self.stage_maps(b, sn, nl * ne, &promoted)?;
            report.moves = moves.len();
        }
        report.resident = self.owner.iter().filter(|o| o.is_some()).count();
        // The next snapshot: every layer's counters into pinned RAM, then reset, behind a fence.
        let ops: Vec<CopySpec<'_, B::Buffer>> = (0..nl)
            .map(|l| CopySpec {
                src: &self.counts[l],
                src_offset: 0,
                dst: 0,
                dst_offset: l * ne,
                len: ne,
            })
            .collect();
        b.copy_batch(&mut [&mut sn.host], &ops)?;
        let zops: Vec<CopySpec<'_, B::Buffer>> = (0..nl)
            .map(|l| CopySpec {
                src: &sn.zeros,
                src_offset: 0,
                dst: l,
                dst_offset: 0,
                len: ne,
            })
            .collect();
        let mut dsts: Vec<&mut B::Buffer> = self.counts.iter_mut().collect();
        b.copy_batch(&mut dsts, &zops)?;
        let fence: Fence = match b.fence()? {
            Some(f) => f,
            None => {
                b.synchronize()?;
                std::sync::Arc::new(Reached)
            }
        };
        sn.pending = Some((fence, steps));
        Ok(report)
    }

    /// [`Self::update_steps`] without copying anything: a chosen move only reserves the slot, and
    /// the backend copies the expert there when a step next misses it, which it would have copied
    /// to its staging buffer anyway ([`Backend::fills_reserved_slots`]). The resident stays usable until then. Reservations
    /// nothing used are dropped and chosen afresh.
    pub fn update_lazy(&mut self, b: &B, max_moves: usize, steps: u64, score_reads: bool) -> Result<CacheReport> {
        let ne = self.host_map.first().map_or(0, Vec::len);
        let mut report = CacheReport::default();
        let mut side = vec![vec![0f32; 2 * ne]; self.counts.len()];
        b.synchronize()?;
        let mut seen = Vec::new();
        let mut dirty = vec![false; self.maps.len()];
        for (l, row) in side.iter_mut().enumerate() {
            b.download(&self.counts[l], row)?;
            self.fold_layer(l, &row[..ne], steps, score_reads, &mut report, &mut seen);
            dirty[l] = row.iter().any(|&c| c != 0.0);
        }
        if let Some(t) = &mut self.trace {
            t.push(seen);
        }
        report.moves = self.land(|l, e| side[l][ne + e] != 0.0, &mut dirty);
        let before = self.owner.clone();
        let (moves, _) = self.plan(max_moves);
        let mut maps: Vec<Option<Vec<f32>>> = vec![None; self.maps.len()];
        let bits = |v: i32| f32::from_bits(v as u32);
        // `plan` applied the evictions: undo them, the residents stay until their slot is filled.
        for &(slot, layer, expert) in &moves {
            let victim = before[slot];
            self.owner[slot] = victim;
            if let Some((l, e)) = victim {
                self.host_map[l][e] = slot as i32;
            }
            dirty[layer] = true;
            self.reserved.push(Reserved { slot, layer, expert, victim });
        }
        for (l, m) in maps.iter_mut().enumerate().filter(|(l, _)| dirty[*l]) {
            *m = Some(self.host_map[l].iter().map(|&s| bits(s)).collect());
        }
        let mut sides: Vec<Vec<f32>> = dirty.iter().map(|&d| vec![0f32; if d { 4 * ne } else { 0 }]).collect();
        for r in &self.reserved {
            maps[r.layer].as_mut().expect("dirty layer")[r.expert] = bits(-2 - r.slot as i32);
            if let Some((l, e)) = r.victim {
                let at = b.device_address(&self.maps[l]).map_or(0, |a| a + 4 * e as u64);
                sides[r.layer][2 * ne + 2 * r.expert] = f32::from_bits(at as u32);
                sides[r.layer][2 * ne + 2 * r.expert + 1] = f32::from_bits((at >> 32) as u32);
            }
        }
        for (l, m) in maps.iter().enumerate() {
            if let Some(m) = m {
                b.write_at(&mut self.maps[l], 0, m)?;
                b.moe_map_written(&self.maps[l], &self.host_map[l]);
                b.write_at(&mut self.counts[l], 0, &sides[l])?;
            }
        }
        report.resident = self.owner.iter().filter(|o| o.is_some()).count();
        Ok(report)
    }

    /// Ends every reservation: those whose slot was `filled` become residents (the kernel already
    /// unmapped the old ones), the rest are dropped. `dirty`: the layers whose device map must be
    /// written again. Returns the slots filled.
    fn land(&mut self, filled: impl Fn(usize, usize) -> bool, dirty: &mut [bool]) -> usize {
        let mut landed = 0;
        for r in std::mem::take(&mut self.reserved) {
            dirty[r.layer] = true;
            if filled(r.layer, r.expert) {
                if let Some((l, e)) = r.victim {
                    self.host_map[l][e] = UNMAPPED;
                }
                self.host_map[r.layer][r.expert] = r.slot as i32;
                self.owner[r.slot] = Some((r.layer, r.expert));
                landed += 1;
            }
        }
        landed
    }

    /// Ends every reservation and makes the device maps plain, before anything else moves experts
    /// or takes slots away.
    fn settle(&mut self, b: &B) -> Result<()> {
        if self.reserved.is_empty() {
            return Ok(());
        }
        let ne = self.host_map.first().map_or(0, Vec::len);
        b.synchronize()?;
        let mut flags = vec![Vec::new(); self.maps.len()];
        for r in &self.reserved {
            if flags[r.layer].is_empty() {
                flags[r.layer] = vec![0f32; 2 * ne];
                b.download(&self.counts[r.layer], &mut flags[r.layer])?;
            }
        }
        let mut dirty = vec![false; self.maps.len()];
        self.land(|l, e| flags[l][ne + e] != 0.0, &mut dirty);
        let zeros = vec![0f32; 3 * ne];
        for l in (0..dirty.len()).filter(|&l| dirty[l]) {
            self.write_map(b, l)?;
            // The counters before them stay for the next update.
            b.write_at(&mut self.counts[l], ne, &zeros)?;
        }
        Ok(())
    }

    /// Compares every expert the device would read from a slot with its record in system RAM, and
    /// that no slot serves two. Returns the slots compared and those that differ.
    pub fn check_slots(&self, b: &B, layers: &[&ExpertRecords<B>]) -> Result<(usize, usize)> {
        let ne = self.host_map.first().map_or(0, Vec::len);
        b.synchronize()?;
        let mut used = vec![false; self.capacity];
        let (mut all, mut wrong) = (0, 0);
        for (l, rec) in layers.iter().enumerate().take(self.maps.len()) {
            let (mut map, mut side) = (vec![0f32; ne], vec![0f32; 2 * ne]);
            b.download(&self.maps[l], &mut map)?;
            b.download(&self.counts[l], &mut side)?;
            let words = rec.record_bytes / 4;
            let mut tmp = b.alloc(words)?;
            let mut have = vec![0f32; words];
            let records = b
                .host_bytes(&rec.records)
                .ok_or_else(|| Error::Config("check_slots: records the host cannot read".into()))?;
            for e in 0..rec.held.min(ne) {
                let slot = match map[e].to_bits() as i32 {
                    v if v <= -2 && side[ne + e] != 0.0 => (-2 - v) as usize,
                    v if v >= 0 => v as usize,
                    _ => continue,
                };
                b.copy(&self.slots, slot * self.slot_bytes / 4, &mut tmp, 0, words)?;
                b.download(&tmp, &mut have)?;
                let want = &records[e * rec.record_bytes..][..rec.record_bytes];
                let same = want.chunks_exact(4).zip(&have).all(|(w, h)| w == h.to_bits().to_le_bytes());
                all += 1;
                wrong += usize::from(!same || std::mem::replace(&mut used[slot], true));
            }
        }
        Ok((all, wrong))
    }

    /// Writes the host maps of the `which` layers into the pinned staging at `base` and copies
    /// them to the device maps in one batch.
    fn stage_maps(&mut self, b: &B, sn: &mut Snapshot<B>, base: usize, which: &[bool]) -> Result<()> {
        if !which.iter().any(|&w| w) {
            return Ok(());
        }
        let ne = self.host_map.first().map_or(0, Vec::len);
        {
            let bytes = b.host_bytes_mut(&mut sn.maps).expect("host map staging");
            for (l, &w) in which.iter().enumerate() {
                if !w {
                    continue;
                }
                for (e, &s) in self.host_map[l].iter().enumerate() {
                    let at = (base + l * ne + e) * 4;
                    bytes[at..at + 4].copy_from_slice(&(s as u32).to_le_bytes());
                }
            }
        }
        let ops: Vec<CopySpec<'_, B::Buffer>> = which
            .iter()
            .enumerate()
            .filter(|(_, &w)| w)
            .map(|(l, _)| CopySpec {
                src: &sn.maps,
                src_offset: base + l * ne,
                dst: l,
                dst_offset: 0,
                len: ne,
            })
            .collect();
        let mut dsts: Vec<&mut B::Buffer> = self.maps.iter_mut().collect();
        b.copy_batch(&mut dsts, &ops)?;
        for (l, _) in which.iter().enumerate().filter(|(_, &w)| w) {
            b.moe_map_written(&self.maps[l], &self.host_map[l]);
        }
        Ok(())
    }

    /// Folds layer `l`'s selection counts into hits / misses, scores and totals.
    fn fold_layer(
        &mut self,
        l: usize,
        host: &[f32],
        steps: u64,
        score_reads: bool,
        report: &mut CacheReport,
        seen: &mut Vec<(u16, u16, u32)>,
    ) {
        for (e, &c) in host.iter().enumerate() {
            let selected = c as u64;
            let c = selected.min(steps);
            if c > 0 && self.trace.is_some() {
                seen.push((l as u16, e as u16, selected as u32));
            }
            if self.host_map[l][e] >= 0 {
                report.hits += c;
            } else {
                report.misses += c;
            }
            let s = if score_reads { c } else { selected };
            self.score[l][e] = self.score[l][e] * self.decay + s as f32;
            self.totals[l][e] += selected;
        }
    }

    /// Chooses the moves (slot, layer, expert) by score and applies the evictions to the host
    /// maps (owners updated; the promoted experts' map entries are the caller's, after their
    /// copies). Returns the moves and the layers whose maps lost an expert.
    fn plan(&mut self, max_moves: usize) -> (Vec<(usize, usize, usize)>, Vec<bool>) {
        // Candidates best first; residents worst first; free slots before any eviction.
        let mut wanted: Vec<(f32, usize, usize)> = Vec::new();
        for (l, scores) in self.score.iter().enumerate() {
            for (e, &s) in scores.iter().enumerate() {
                if s > 0.0 && self.host_map[l][e] < 0 {
                    wanted.push((s, l, e));
                }
            }
        }
        wanted.sort_by(|a, b| b.0.total_cmp(&a.0));
        let first = self.first_slot();
        let usable = self.usable();
        let mut free: Vec<usize> = (first..usable)
            .rev()
            .filter(|&i| self.owner[i].is_none())
            .collect();
        let mut residents: Vec<(f32, usize)> = (first..usable)
            .filter(|&i| !self.is_fixed(i))
            .filter_map(|i| self.owner[i].map(|(l, e)| (self.score[l][e], i)))
            .collect();
        residents.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut moves: Vec<(usize, usize, usize)> = Vec::new();
        let mut dirty = vec![false; self.maps.len()];
        // Free slots fill without limit; max_moves bounds the evictions.
        let mut evictions = 0;
        for (s, l, e) in wanted {
            let slot = match free.pop() {
                Some(i) => i,
                None => match residents.last() {
                    _ if evictions >= max_moves => break,
                    // Hysteresis: an incumbent keeps its slot against near-equal scores.
                    Some(&(worst, i)) if s > worst * self.gain + 1.0 => {
                        evictions += 1;
                        residents.pop();
                        let (ol, oe) = self.owner[i].take().expect("resident slot");
                        self.host_map[ol][oe] = UNMAPPED;
                        dirty[ol] = true;
                        i
                    }
                    _ => break,
                },
            };
            self.owner[slot] = Some((l, e));
            moves.push((slot, l, e));
        }
        (moves, dirty)
    }

    fn write_map(&mut self, b: &B, l: usize) -> Result<()> {
        let v: Vec<f32> = self.host_map[l]
            .iter()
            .map(|&s| f32::from_bits(s as u32))
            .collect();
        b.write_at(&mut self.maps[l], 0, &v)?;
        b.moe_map_written(&self.maps[l], &self.host_map[l]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use velox_core::{ExpertMatrix, WeightFormat};
    use velox_cpu::CpuBackend;

    /// Fixed experts keep their slots through every way slots are taken, are exact copies, and
    /// system RAM holds the first ones only.
    #[test]
    fn fixed_experts_never_leave_their_slots() {
        let b = CpuBackend;
        let (layers, experts, words) = (2usize, 4usize, 4usize);
        let m = ExpertMatrix {
            offset: 0,
            rows: 1,
            k: words,
            format: WeightFormat::F32,
        };
        let data: Vec<Vec<f32>> = (0..layers)
            .map(|l| (0..experts * words).map(|i| (100 * l + i) as f32).collect())
            .collect();
        let mut recs: Vec<_> = data
            .iter()
            .map(|d| ExpertRecords {
                records: b.upload(d).unwrap(),
                held: experts,
                record_bytes: words * 4,
                gate: m,
                up: m,
                down: m,
                on_device: false,
                act: Default::default(),
                down_act: Default::default(),
            })
            .collect();
        let mut c = ExpertCache::new(&b, layers, experts, words * 4, 6).unwrap();
        assert!(c.fix_upper(&b, &mut recs, 0).is_err());
        (c.lendable, c.lent) = (1, true);
        assert_eq!(c.fix_upper(&b, &mut recs, 2).unwrap(), 4 * words * 4);
        assert!(c.fix_upper(&b, &mut recs, 2).is_err());
        let recs: Vec<_> = recs.iter().collect();
        for (r, d) in recs.iter().zip(&data) {
            assert_eq!((r.held, &r.records[..]), (2, &d[..2 * words]));
        }
        let check = |c: &ExpertCache<CpuBackend>| {
            let mut slots = vec![0f32; 6 * words];
            b.download(&c.slots, &mut slots).unwrap();
            for l in 0..layers {
                for e in 2..experts {
                    let s = c.host_map[l][e] as usize;
                    assert_eq!(c.owner[s], Some((l, e)));
                    assert_eq!(slots[s * words..][..words], data[l][e * words..][..words]);
                }
            }
        };
        check(&c);
        // The first experts, however hot, take only the slots left.
        for _ in 0..3 {
            b.write_at(c.counts_mut(0), 0, &[90.0, 80.0, 0.0, 0.0]).unwrap();
            b.write_at(c.counts_mut(1), 0, &[70.0, 60.0, 0.0, 0.0]).unwrap();
            c.update_steps(&b, &recs, usize::MAX, 100, true).unwrap();
            check(&c);
        }
        assert!(c.host_map[0][0] >= 0);
        c.lend(&b, false).unwrap();
        c.update_steps(&b, &recs, usize::MAX, 100, true).unwrap();
        c.lend(&b, true).unwrap();
        check(&c);
        c.shrink(&b, 0).unwrap();
        check(&c);
    }

    /// Slots lent to prefill staging hold no expert and no map names them; taken back, the next
    /// update fills them with the best experts left, as exact copies.
    #[test]
    fn lent_slots_hold_no_experts() {
        let b = CpuBackend;
        let (experts, words) = (8usize, 4usize);
        let data: Vec<f32> = (0..experts * words).map(|i| i as f32).collect();
        let m = ExpertMatrix {
            offset: 0,
            rows: 1,
            k: words,
            format: WeightFormat::F32,
        };
        let rec = ExpertRecords {
            records: b.upload(&data).unwrap(),
            held: experts,
            record_bytes: words * 4,
            gate: m,
            up: m,
            down: m,
            on_device: false,
            act: Default::default(),
            down_act: Default::default(),
        };
        let mut c = ExpertCache::new(&b, 1, experts, words * 4, 4).unwrap();
        (c.lendable, c.lent) = (2, true);
        let select = |c: &mut ExpertCache<CpuBackend>, n: &[f32]| {
            b.write_at(c.counts_mut(0), 0, n).unwrap();
        };
        // Every mapped expert sits in a slot of its own, at or past `first`, with its own bytes.
        let check = |c: &ExpertCache<CpuBackend>, first: i32, want: &[usize]| {
            let (mut map, mut slots) = (vec![0f32; experts], vec![0f32; 4 * words]);
            b.download(&c.maps[0], &mut map).unwrap();
            b.download(&c.slots, &mut slots).unwrap();
            let map: Vec<i32> = map.iter().map(|v| v.to_bits() as i32).collect();
            assert_eq!(map, c.host_map[0]);
            let have: Vec<usize> = (0..experts).filter(|&e| map[e] >= 0).collect();
            assert_eq!(have, want);
            for e in have {
                let s = map[e] as usize;
                assert!(map[e] >= first);
                assert_eq!(slots[s * words..][..words], data[e * words..][..words]);
            }
        };
        select(&mut c, &[8.0, 7.0, 6.0, 5.0, 0.0, 0.0, 0.0, 0.0]);
        c.update_steps(&b, &[&rec], usize::MAX, 8, true).unwrap();
        check(&c, 2, &[0, 1]);
        c.lend(&b, false).unwrap();
        c.update_steps(&b, &[&rec], 0, 8, true).unwrap();
        check(&c, 0, &[0, 1, 2, 3]);
        c.lend(&b, true).unwrap();
        assert_eq!(c.lent(), Some(true));
        check(&c, 2, &[0, 1]);
    }

    /// A pool with a slot for every expert takes back the lent ones and holds them all, as exact
    /// copies; a smaller pool changes nothing.
    #[test]
    fn whole_pool_holds_every_expert() {
        let b = CpuBackend;
        let (layers, experts, words) = (2usize, 4usize, 4usize);
        let m = ExpertMatrix {
            offset: 0,
            rows: 1,
            k: words,
            format: WeightFormat::F32,
        };
        let data: Vec<Vec<f32>> = (0..layers)
            .map(|l| (0..experts * words).map(|i| (100 * l + i) as f32).collect())
            .collect();
        let recs: Vec<_> = data
            .iter()
            .map(|d| ExpertRecords {
                records: b.upload(d).unwrap(),
                held: experts,
                record_bytes: words * 4,
                gate: m,
                up: m,
                down: m,
                on_device: false,
                act: Default::default(),
                down_act: Default::default(),
            })
            .collect();
        let recs: Vec<_> = recs.iter().collect();

        let mut c = ExpertCache::new(&b, layers, experts, words * 4, layers * experts - 1).unwrap();
        assert!(!c.hold_all(&b, &recs).unwrap());
        assert!(!c.complete());
        assert!(c.host_map.iter().flatten().all(|&s| s < 0));

        let mut c = ExpertCache::new(&b, layers, experts, words * 4, layers * experts).unwrap();
        (c.lendable, c.lent) = (2, true);
        b.write_at(c.counts_mut(0), 0, &[0.0, 0.0, 9.0, 8.0]).unwrap();
        c.update_steps(&b, &recs, usize::MAX, 8, true).unwrap();
        assert!(!c.complete());
        assert!(c.hold_all(&b, &recs).unwrap());
        assert!(c.complete() && c.whole);
        assert_eq!(c.lent(), Some(false));
        let mut slots = vec![0f32; layers * experts * words];
        b.download(&c.slots, &mut slots).unwrap();
        let mut used = vec![false; layers * experts];
        for l in 0..layers {
            let mut map = vec![0f32; experts];
            b.download(&c.maps[l], &mut map).unwrap();
            for e in 0..experts {
                let s = map[e].to_bits() as i32;
                assert_eq!(s, c.host_map[l][e]);
                assert!(!std::mem::replace(&mut used[s as usize], true));
                assert_eq!(slots[s as usize * words..][..words], data[l][e * words..][..words]);
            }
        }
        // Lent again, the experts there go; the next wide step brings them back.
        c.lend(&b, true).unwrap();
        assert!(!c.complete() && !c.whole);
        assert!(c.hold_all(&b, &recs).unwrap());
        assert!(c.complete() && c.whole);
        // A pool that lost a slot is no longer whole, and the backend hears of it.
        let gone = c.capacity - 1;
        let (l, e) = c.owner.pop().unwrap().unwrap();
        c.host_map[l][e] = UNMAPPED;
        c.capacity = gone;
        assert!(!c.hold_all(&b, &recs).unwrap());
        assert!(!c.whole);
    }

    /// Before the tail goes, its hot experts take the slots of the coldest residents, as exact
    /// copies, and the maps name their new slots.
    #[test]
    fn tail_keeps_its_hot_experts() {
        let b = CpuBackend;
        let (experts, words, slots) = (8usize, 4usize, 6usize);
        let data: Vec<f32> = (0..experts * words).map(|i| i as f32).collect();
        let m = ExpertMatrix {
            offset: 0,
            rows: 1,
            k: words,
            format: WeightFormat::F32,
        };
        let rec = ExpertRecords {
            records: b.upload(&data).unwrap(),
            held: experts,
            record_bytes: words * 4,
            gate: m,
            up: m,
            down: m,
            on_device: false,
            act: Default::default(),
            down_act: Default::default(),
        };
        let mut c = ExpertCache::new(&b, 1, experts, words * 4, slots).unwrap();
        let select = |c: &mut ExpertCache<CpuBackend>, n: &[f32]| {
            b.write_at(c.counts_mut(0), 0, n).unwrap();
        };
        // Experts 0..6 fill slots 0..6 in score order; then 4 and 5 (slots 4, 5) turn hot.
        select(&mut c, &[6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0, 0.0]);
        c.update_steps(&b, &[&rec], usize::MAX, u64::MAX, false).unwrap();
        assert_eq!(c.host_map[0][..6], [0, 1, 2, 3, 4, 5]);
        select(&mut c, &[0.0, 0.0, 0.0, 0.0, 100.0, 90.0, 0.0, 0.0]);
        c.update_steps(&b, &[&rec], 0, u64::MAX, false).unwrap();
        let moved = c.keep_hot_tail(&b, 4).unwrap();
        for (l, m) in moved.iter().enumerate() {
            if *m {
                c.write_map(&b, l).unwrap();
            }
        }
        // 4 and 5 took the coldest residents' slots (3 and 2); nothing lives in the tail.
        assert_eq!(c.host_map[0], [0, 1, UNMAPPED, UNMAPPED, 3, 2, UNMAPPED, UNMAPPED]);
        assert!(c.owner[4..].iter().all(Option::is_none));
        let (mut map, mut held) = (vec![0f32; experts], vec![0f32; slots * words]);
        b.download(&c.maps[0], &mut map).unwrap();
        b.download(&c.slots, &mut held).unwrap();
        let map: Vec<i32> = map.iter().map(|v| v.to_bits() as i32).collect();
        assert_eq!(map, c.host_map[0]);
        for e in [0usize, 1, 4, 5] {
            let s = map[e] as usize;
            assert_eq!(c.owner[s], Some((0, e)));
            assert_eq!(held[s * words..][..words], data[e * words..][..words]);
        }
    }

    /// A lazy update only reserves slots: residents stay mapped until the kernel fills their slot
    /// (played here), filled ones become residents, the rest are dropped.
    #[test]
    fn lazy_moves_wait_for_a_miss() {
        let b = CpuBackend;
        let (experts, words) = (8usize, 4usize);
        let data: Vec<f32> = (0..experts * words).map(|i| i as f32).collect();
        let m = ExpertMatrix {
            offset: 0,
            rows: 1,
            k: words,
            format: WeightFormat::F32,
        };
        let rec = ExpertRecords {
            records: b.upload(&data).unwrap(),
            held: experts,
            record_bytes: words * 4,
            gate: m,
            up: m,
            down: m,
            on_device: false,
            act: Default::default(),
            down_act: Default::default(),
        };
        let mut c = ExpertCache::new(&b, 1, experts, words * 4, 2).unwrap();
        let map = |c: &ExpertCache<CpuBackend>| -> Vec<i32> {
            let mut v = vec![0f32; experts];
            b.download(&c.maps[0], &mut v).unwrap();
            v.iter().map(|v| v.to_bits() as i32).collect()
        };
        b.write_at(c.counts_mut(0), 0, &[2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        c.update_steps(&b, &[&rec], usize::MAX, u64::MAX, false).unwrap();
        assert_eq!(map(&c)[..4], [0, 1, -1, -1]);
        // 4 and 5 turn hot: both slots are reserved, and 0 and 1 stay.
        b.write_at(c.counts_mut(0), 0, &[0.0, 0.0, 0.0, 0.0, 90.0, 80.0, 0.0, 0.0]).unwrap();
        c.update_lazy(&b, usize::MAX, u64::MAX, false).unwrap();
        assert_eq!(map(&c), [0, 1, -1, -1, -3, -2, -1, -1]);
        assert_eq!(c.owner, [Some((0, 0)), Some((0, 1))]);
        // The kernel stages 4 into slot 1: expert 1 loses it. 5 is not read.
        b.write_at(&mut c.slots, words, &data[4 * words..5 * words]).unwrap();
        b.write_at(&mut c.maps[0], 1, &[f32::from_bits(u32::MAX)]).unwrap();
        b.write_at(&mut c.counts[0], experts + 4, &[1.0]).unwrap();
        // Anything else that moves experts settles first: 4 is a resident, 5's move is dropped.
        c.settle(&b).unwrap();
        assert_eq!(map(&c), [0, -1, -1, -1, 1, -1, -1, -1]);
        assert_eq!(c.host_map[0], map(&c));
        assert_eq!(c.owner, [Some((0, 0)), Some((0, 4))]);
        // The next update reserves the cold slot for 5 again; its counters restart.
        let r = c.update_lazy(&b, usize::MAX, u64::MAX, false).unwrap();
        assert_eq!((r.moves, map(&c)), (0, vec![0, -1, -1, -1, 1, -2, -1, -1]));
        b.write_at(&mut c.counts[0], experts + 5, &[1.0]).unwrap();
        assert_eq!(c.update_lazy(&b, 0, u64::MAX, false).unwrap().moves, 1);
        assert_eq!(map(&c), [-1, -1, -1, -1, 1, 0, -1, -1]);
    }
}
