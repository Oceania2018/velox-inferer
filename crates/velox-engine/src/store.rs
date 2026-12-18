//! Context store: prompt prefixes kept in system RAM so a lane can resume any of them after other
//! conversations have overwritten its state (several agents, task types and side requests sharing
//! one server).
//!
//! An entry is a recurrent-state checkpoint plus the attention KV rows below it, held as pages of
//! [`KV_PAGE_ROWS`] positions. A full page is addressed by the keys of the whole prefix up to its
//! end and shared by every entry on that prefix whatever order they were stored in, so a chain of
//! agent steps costs one state and about one step of KV each.
//!
//! Retention follows ninfer's context cache (docs/maintainer/cua-context-checkpoints.md §4):
//! - LRFU ranking (Lee et al., 2001): `CRF(t) = Σ 2^(-λ (t - t_i))` over an entry's references,
//!   stored as the demand `t_last + log2(CRF(t_last)) / λ` (λ = 0 ranks by recency alone). The
//!   clock advances once per request.
//! - Ancestor references: a request references every entry on its prefix, so a shared system
//!   prompt or task stays hot while each run resumes from its own deeper history.
//! - Roots (system prompt, task) are never superseded.
//! - Head protection: a chain's new head inherits the reference history of the point its request
//!   resumed from, so one-off requests cannot evict it as the coldest entry.
//! - Supersession: that point, if not a root and adopted only once, is evicted before anything
//!   else (its KV stays shared with the new head). It can still be resumed (a retry or rewind of
//!   that step); each chain keeps its newest `superseded` such points (ninfer `--ctx-checkpoints`)
//!   and a second adoption makes one a branch, kept under the general rules.
//!
//! An optional NVMe tier ([`DiskTier`]) serves a cold start: a restarted server reads the
//! common roots (system prompts several conversations used, see [`Entry::common`]) back instead
//! of prefilling them. At most `disk_roots` of them, the most common, are written while resident
//! ([`ContextStore::persist`]); nothing else goes to disk (copies of what system RAM evicted
//! served about 1% of prompt tokens in production and made most of the NVMe writes).

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::mpsc;
use std::sync::{Arc, Weak};
use std::time::Instant;

/// Where [`ContextStore::evict`] spent its time (ms), for the `[evict]` debug line: `sync` is the
/// device synchronize before the first victim, `count` the byte recounts (`recounts` of them),
/// `trim` and `retire` include freeing storage (pinned memory outside the arena is unpinned).
#[derive(Default)]
struct EvictTimes {
    victims: usize,
    recounts: usize,
    trims: usize,
    sync: f64,
    count: f64,
    pool: f64,
    trim: f64,
    select: f64,
    retire: f64,
    retain: f64,
}

/// The state a new entry stores: copied, or owned (taken over when it already lives in system
/// RAM, copied and handed back when it is on the device).
pub(crate) enum Src<'a, B: Backend> {
    Copy(&'a Checkpoint<B>),
    Own(Checkpoint<B>),
}

use velox_core::backend::{Fence, HostAlloc};
use velox_core::{Backend, Error as CoreError, StateFormat};
use velox_models::qwen3_5::{
    Checkpoint, DFlashModel, DFlashState, DraftContext, KvSegment, Session, KV_PAGE_ROWS,
};

use crate::disk::{DiskStats, DiskTier, Payload};

pub(crate) struct Entry<B: Backend> {
    pub id: u64,
    /// Keys of tokens `0..pos`.
    pub keys: Vec<u32>,
    /// Recurrent state at `pos`, in system RAM.
    pub state: Checkpoint<B>,
    /// KV pages covering rows `0..pos` in order (page `i` holds rows `i * KV_PAGE_ROWS ..`).
    pub kv: Vec<Arc<KvSegment<B>>>,
    /// The DFlash drafter's context rows ending at `pos`, when it had them.
    pub draft: Option<DraftContext<B>>,
    /// After the last queued device work that wrote or read `state` / `draft` (the copies that
    /// stored it, the latest restore from it); `None` when no device work touched them.
    fence: Option<Fence>,
    root: bool,
    /// A prompt's end: the history point its request published (see `ContextStore::mark_tail`).
    tail: Option<usize>,
    adopted: u32,
    superseded: bool,
    /// When it was superseded (orders a chain's superseded points).
    superseded_at: u64,
    heat: Heat,
    /// Disk record being written from this entry's memory (which must stay put until then).
    writing: Option<u64>,
    /// [`ContextStore::persist`] tried it (not again if the disk drops it: a tier too small for
    /// every common root would rewrite them all the time).
    written: bool,
    /// Fingerprints of the [`FORK_KEYS`] keys after `pos` of the requests that covered this root
    /// (at most [`MAX_FORKS`]): the conversations it served (the steps of one conversation share
    /// what follows it).
    forks: Vec<u64>,
}

/// Keys after a root that tell one conversation from another (see [`Entry::forks`]).
const FORK_KEYS: usize = 64;
/// Conversations a root must have served to be worth a disk copy (see [`Entry::common`]).
const MIN_FORKS: usize = 3;
/// Conversations counted per root: enough to rank the common ones.
const MAX_FORKS: usize = 64;
/// Requests since its last reference after which a common root is no longer kept resident (see
/// [`ContextStore::evict`]): long enough to span the gaps of an agent type that comes back every
/// 10-20 minutes on a busy server (~60 requests a minute), short enough that a retired system
/// prompt gives its memory back.
const PIN_IDLE: u64 = 4096;

/// Scoring prefixes remembered without being stored (see [`Sightings`]).
const MAX_SIGHTINGS: usize = 256;

/// LRFU standing of a prefix: its last reference and combined recency and frequency then.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Heat {
    last: u64,
    crf: f64,
}

impl Heat {
    fn new(now: u64) -> Self {
        Heat { last: now, crf: 1.0 }
    }

    fn reference(&mut self, lambda: f64, now: u64) {
        let decay = (-(lambda * (now - self.last) as f64)).exp2();
        self.crf = 1.0 + self.crf * decay;
        self.last = now;
    }

    fn demand(&self, lambda: f64) -> f64 {
        if lambda == 0.0 {
            self.last as f64
        } else {
            self.last as f64 + self.crf.log2() / lambda
        }
    }
}

/// The prefixes recent scoring requests offered, by hash: one is worth storing only when it comes
/// back, and nearly all never do (they end in the text being judged).
#[derive(Default)]
struct Sightings(Vec<(u64, Heat)>);

impl Sightings {
    /// Counts a sighting of `keys` and returns its heat before this one; `None` the first time.
    /// Without the request at hand: a prefix used this instant would outrank everything.
    fn see(&mut self, lambda: f64, now: u64, keys: &[u32]) -> Option<Heat> {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        keys.hash(&mut h);
        let h = h.finish();
        if let Some((_, heat)) = self.0.iter_mut().find(|(x, _)| *x == h) {
            let before = *heat;
            heat.reference(lambda, now);
            return Some(before);
        }
        if self.0.len() >= MAX_SIGHTINGS {
            let coldest = (0..self.0.len())
                .min_by(|&a, &b| {
                    let d = |i: usize| self.0[i].1.demand(lambda);
                    d(a).total_cmp(&d(b))
                })
                .expect("not empty");
            self.0.swap_remove(coldest);
        }
        self.0.push((h, Heat::new(now)));
        None
    }
}

/// Eviction order, first to go first: superseded entries, then the rest by demand, then the
/// pinned roots by demand.
fn evict_order(a: (bool, bool, f64), b: (bool, bool, f64)) -> std::cmp::Ordering {
    let key = |(superseded, pinned, _): (bool, bool, f64)| (!superseded, pinned);
    key(a).cmp(&key(b)).then(a.2.total_cmp(&b.2))
}

impl<B: Backend> Entry<B> {
    pub fn pos(&self) -> usize {
        self.keys.len()
    }

    fn prefix_of(&self, keys: &[u32]) -> bool {
        keys.len() >= self.keys.len() && keys[..self.keys.len()] == self.keys[..]
    }

    /// Worth a disk copy: a root (system prompt) at least [`MIN_FORKS`] conversations used. A
    /// task's own root (its steps share what follows it) and history points are not: a restart
    /// loses them with the conversations they belong to.
    fn common(&self) -> bool {
        self.root && self.forks.len() >= MIN_FORKS
    }

    /// Counts a request over `keys` (which this entry is a prefix of) as a conversation it served.
    fn fork(&mut self, keys: &[u32]) {
        if let Some(f) = fork_print(keys, self.pos()) {
            if self.forks.len() < MAX_FORKS && !self.forks.contains(&f) {
                self.forks.push(f);
            }
        }
    }
}

pub(crate) struct ContextStore<B: Backend> {
    /// Background pinning (see [`Self::feed`]); `None`: pinned on demand and in idle time.
    pinner: Option<Pinner<B>>,
    /// Declared before `inflight`: dropping it joins the writer that reads those entries.
    disk: Option<DiskTier>,
    /// Shortest prefix worth a disk copy: a request reads a record back only when it covers this
    /// many tokens more than every resident source.
    disk_min: usize,
    /// Most common roots kept on disk (see [`Self::persist`]).
    disk_roots: usize,
    /// Most common roots evicted only after everything else (see [`Self::evict`]).
    pin_roots: usize,
    /// Entries no longer resident whose disk copy is still being written, by record id (their
    /// memory must stay put).
    inflight: Vec<(u64, Entry<B>)>,
    entries: Vec<Entry<B>>,
    seen: Sightings,
    /// Storage of evicted states and KV pages, reused for new ones: pinning memory costs about
    /// 0.4 ms per MB, ten times the copy. Counted in the budget with the entries (see
    /// [`Self::evict`]); beyond [`MAX_SPARE`] states, [`RESERVE_PAGES`] KV pages and
    /// `draft_reserve` drafter pages they are given back when the store is full.
    spare: Vec<Checkpoint<B>>,
    pages: Vec<B::Buffer>,
    draft_pages: Vec<B::Buffer>,
    /// Drafter pages [`Self::top_up`] and [`Self::feed`] were last asked to keep ready.
    draft_reserve: usize,
    /// Full KV pages by the hash of their whole prefix (see [`page_hashes`]).
    shared: HashMap<u64, Weak<KvSegment<B>>>,
    budget: usize,
    lambda: f64,
    now: u64,
    next_id: u64,
    /// Storage format of entries' recurrent states (ninfer `--host-state-dtype`); spare states are
    /// kept in it too.
    format: StateFormat,
    /// [`Self::bytes`] while `entries` is unchanged (cleared at every change).
    held: Cell<Option<usize>>,
    /// Per KV segment (by address), after the last queued device work that wrote or read it: a
    /// segment outlives the entry that stored it when later entries share it, so its fence is
    /// kept here rather than on an entry. Removed when the segment is released.
    seg_fences: HashMap<usize, Fence>,
    /// The backend gave no fences (see [`velox_core::Backend::fence`]): evictions synchronize the
    /// device before freeing storage instead.
    unfenced: bool,
}

/// Evicted state storage kept for reuse.
const MAX_SPARE: usize = 4;

/// Storage [`ContextStore::top_up`] keeps ready: states for a burst of new conversations (each
/// stores one copied state; until the store fills, nothing is evicted to reuse) and 8K positions
/// of KV pages. Two states left back-to-back fresh 1K prompts pinning 157 MB each on the request
/// path under WSL (+110-270 ms prefill on the RTX 5090 Laptop). Counted in the store's budget.
const RESERVE_STATES: usize = 6;
const RESERVE_PAGES: usize = 32;
/// States a background [`Pinner`] keeps ready: about one request's captures per lane pair.
const PINNED_STATES: usize = 4;

/// What a pinning request is for.
#[derive(Clone, Copy)]
enum Pin {
    State,
    Pages,
    Draft,
}

/// Pins system RAM on a background thread, so captures under load take ready storage instead of
/// pinning on the engine thread (~120 ms per recurrent state).
pub struct Pinner<B: Backend> {
    tx: mpsc::Sender<(Pin, Vec<usize>)>,
    rx: mpsc::Receiver<(Pin, Result<Vec<B::Buffer>, CoreError>)>,
    /// Requests sent and not yet received: states, KV pages, drafter pages.
    pending: [usize; 3],
}

impl<B: Backend> Pinner<B>
where
    B::Buffer: Send + 'static,
{
    pub fn spawn(alloc: HostAlloc<B::Buffer>) -> std::io::Result<Self> {
        let (tx, jobs) = mpsc::channel::<(Pin, Vec<usize>)>();
        let (done, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("velox-pinner".into())
            .spawn(move || {
                for (kind, lens) in jobs {
                    let bufs = lens.iter().map(|&n| alloc(n)).collect();
                    if done.send((kind, bufs)).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Pinner {
            tx,
            rx,
            pending: [0; 3],
        })
    }
}

impl<B: Backend> ContextStore<B> {
    /// A store of at most `budget` bytes ranking entries by LRFU with decay `lambda` per request,
    /// keeping recurrent states in `format`, the `pin_roots` most common roots resident over
    /// everything else, and the `disk_roots` most common roots of at least `disk_min` tokens on
    /// `disk`.
    pub fn new(
        budget: usize,
        lambda: f64,
        pin_roots: usize,
        disk: Option<DiskTier>,
        disk_min: usize,
        disk_roots: usize,
        format: StateFormat,
    ) -> Self {
        ContextStore {
            pinner: None,
            disk,
            disk_min,
            disk_roots,
            pin_roots,
            inflight: Vec::new(),
            entries: Vec::new(),
            seen: Sightings::default(),
            spare: Vec::new(),
            pages: Vec::new(),
            draft_pages: Vec::new(),
            draft_reserve: 0,
            shared: HashMap::new(),
            budget,
            lambda: lambda.max(0.0),
            now: 0,
            next_id: 1,
            format,
            held: Cell::new(None),
            seg_fences: HashMap::new(),
            unfenced: false,
        }
    }

    /// Records a fence after the device work queued so far (see [`Self::seg_fences`]).
    fn stamp(&mut self, b: &B) -> Result<Option<Fence>, CoreError> {
        let f = b.fence()?;
        self.unfenced |= f.is_none();
        Ok(f)
    }

    /// The device work just queued read entry `id` (a lane restored from it): freeing its storage
    /// must wait for that work, and only for that work (see [`Self::evict`]).
    pub fn restored_from(&mut self, b: &B, id: u64) -> Result<(), CoreError> {
        let Some(f) = self.stamp(b)? else {
            return Ok(());
        };
        let Some(e) = self.entries.iter_mut().find(|e| e.id == id) else {
            return Ok(());
        };
        for s in &e.kv {
            self.seg_fences.insert(Arc::as_ptr(s) as usize, f.clone());
        }
        e.fence = Some(f);
        Ok(())
    }

    /// Before an eviction frees storage on a backend without fences: synchronizes the device
    /// once per eviction. With fences, [`Self::release`] waits for the work using what it frees.
    fn settle(&mut self, b: &B, synced: &mut bool) -> Result<(), CoreError> {
        if self.unfenced && !*synced {
            b.synchronize()?;
            *synced = true;
        }
        Ok(())
    }

    pub fn enabled(&self) -> bool {
        self.budget > 0
    }

    /// Advances the LRFU clock (once per request) and releases entries whose disk copy is done.
    pub fn tick(&mut self) {
        self.now += 1;
        self.reap();
    }

    /// Takes finished disk copies: frees the entries that waited only for theirs.
    fn reap(&mut self) {
        let Some(disk) = self.disk.as_mut() else {
            return;
        };
        for id in disk.completed() {
            if let Some(i) = self.inflight.iter().position(|(r, _)| *r == id) {
                let (_, e) = self.inflight.swap_remove(i);
                if let Err(err) = self.release(e) {
                    eprintln!("context store: {err}");
                }
            } else if let Some(e) = self.entries.iter_mut().find(|e| e.writing == Some(id)) {
                e.writing = None;
            }
        }
    }

    /// Cold-start copies on a persistent disk tier: queues a background copy of each of the
    /// `disk_roots` most common resident roots (see [`Entry::common`]; fewer when fewer are) the
    /// disk does not hold yet, so a restarted server finds them. Cheap when there is nothing new
    /// (a scan of the entries); call once per request and when idle.
    pub fn persist(&mut self, b: &B) -> Result<(), CoreError> {
        self.reap();
        let Some(disk) = self.disk.as_ref().filter(|d| d.persistent()) else {
            return Ok(());
        };
        let common = self.most_common(self.disk_roots, |e| e.pos() >= self.disk_min);
        let new: Vec<usize> = common
            .into_iter()
            .filter(|&i| {
                let e = &self.entries[i];
                !e.written && e.writing.is_none() && !disk.holds(&e.keys)
            })
            .collect();
        if new.is_empty() {
            return Ok(());
        }
        // The copies that filled these entries may still be in flight.
        b.synchronize()?;
        let (disk, now) = (self.disk.as_mut().expect("checked above"), self.now);
        for i in new {
            let e = &mut self.entries[i];
            // Once, written or not (no room, device storage): no device sync for it every request.
            e.written = true;
            if let Some(id) = write(b, disk, e, now) {
                e.writing = Some(id);
                if std::env::var_os("VELOX_DEBUG_PREFIX").is_some() {
                    eprintln!(
                        "[disk] writing {}{}",
                        if e.root { "*" } else { "" },
                        e.pos()
                    );
                }
            }
        }
        Ok(())
    }

    /// Frees an entry no longer resident, or parks it until its disk copy is written.
    fn retire(&mut self, e: Entry<B>) -> Result<(), CoreError> {
        match e.writing {
            Some(id) => {
                self.inflight.push((id, e));
                Ok(())
            }
            None => self.release(e),
        }
    }

    /// [`Self::retire`] on a path that cannot return an error (a failed fence wait means the
    /// device already failed; the next device call reports it).
    fn retire_logged(&mut self, e: Entry<B>) {
        if let Err(err) = self.retire(e) {
            eprintln!("context store: {err}");
        }
    }

    /// Reads the deepest disk record on the prefix of `keys` (at most `limit` tokens) into the
    /// store when it covers at least `gain` tokens more than `resident`, the best position
    /// available without it. Returns whether it did.
    pub fn promote(
        &mut self,
        b: &B,
        session: &Session<B>,
        keys: &[u32],
        limit: usize,
        resident: usize,
        gain: usize,
        dm: Option<&DFlashModel<B>>,
    ) -> Result<bool, CoreError> {
        let Some(disk) = self.disk.as_mut() else {
            return Ok(false);
        };
        let Some(r) = disk.best(keys, limit) else {
            return Ok(false);
        };
        if r.keys.len() < resident + gain {
            return Ok(false);
        }
        let (id, rkeys, rope_delta, segs, root, draft_rows) = (
            r.id,
            r.keys.clone(),
            r.rope_delta,
            r.segs.clone(),
            r.root,
            r.draft,
        );
        let pos = rkeys.len();
        // The record is read whole, pages other entries hold included.
        let draft_pages = match (draft_rows, dm) {
            (Some((lo, hi)), Some(dm)) => dm.context_pages(lo, hi),
            _ => 0,
        };
        let draft_len = dm.map_or(0, |dm| dm.context_page_len());
        let pages = segs.len();
        if !self.make_room(b, session, None, None, |_| (pages, true), (draft_pages, draft_len))? {
            return Ok(false);
        }
        let Some(disk) = self.disk.as_mut() else {
            return Ok(false);
        };
        let mut state = match self.spare.pop() {
            Some(s) => s,
            None => session.blank_checkpoint_as(b, pos, true, self.format)?,
        };
        let mut kv = Vec::with_capacity(segs.len());
        let (pool, page_len) = (&mut self.pages, session.kv_page_len());
        let mut page = || pool.pop().map_or_else(|| b.alloc_host(page_len), Ok);
        for &(lo, hi) in &segs {
            kv.push(session.blank_kv(b, lo, hi, &mut page)?);
        }
        // A record written with drafter context is read whole, so it needs a DFlash drafter.
        let mut draft = match (draft_rows, dm) {
            (Some((lo, hi)), Some(dm)) => {
                let (pool, len) = (&mut self.draft_pages, dm.context_page_len());
                let mut page = || pool.pop().map_or_else(|| b.alloc_host(len), Ok);
                Some(dm.blank_context(b, lo, hi, &mut page)?)
            }
            (Some(_), None) => return Ok(false),
            _ => None,
        };
        let read = {
            let mut bufs: Vec<&mut [u8]> = Vec::new();
            for buf in state
                .buffers_mut()
                .chain(kv.iter_mut().flat_map(|s| s.buffers_mut()))
                .chain(draft.iter_mut().flat_map(|d| d.buffers_mut()))
            {
                match b.host_bytes_mut(buf) {
                    Some(x) => bufs.push(x),
                    None => return Ok(false),
                }
            }
            disk.read(id, &mut bufs, self.now)
        };
        if let Err(e) = read {
            eprintln!("disk context: read failed: {e}");
            self.spare.push(state);
            return Ok(false);
        }
        state.pos = pos;
        state.rope_delta = rope_delta;
        // Pages another entry already holds replace the copies just read.
        let hashes = page_hashes(&rkeys);
        let mut pages = Vec::with_capacity(kv.len());
        for seg in kv {
            let i = seg.lo / KV_PAGE_ROWS;
            match hashes.get(i).filter(|_| seg.hi - seg.lo == KV_PAGE_ROWS) {
                Some(&h) => match self.shared.get(&h).and_then(Weak::upgrade) {
                    Some(old) => {
                        self.pages.extend(seg.into_pages());
                        pages.push(old);
                    }
                    None => {
                        let seg = Arc::new(seg);
                        self.shared.insert(h, Arc::downgrade(&seg));
                        pages.push(seg);
                    }
                },
                None => pages.push(Arc::new(seg)),
            }
        }
        let id = self.next_id;
        self.next_id += 1;
        self.held.set(None);
        self.entries.push(Entry {
            id,
            keys: rkeys,
            state,
            kv: pages,
            draft,
            // Read from disk by the CPU: no device work touched it yet.
            fence: None,
            root,
            tail: None,
            adopted: 0,
            superseded: false,
            superseded_at: 0,
            heat: Heat::new(self.now),
            writing: None,
            written: true,
            forks: Vec::new(),
        });
        self.evict(b, Some(id))?;
        Ok(true)
    }

    /// One step of preparing pinned storage while the server is idle: keeps a reserve of
    /// [`RESERVE_STATES`] states, [`RESERVE_PAGES`] KV pages and `draft` drafter context pages
    /// (`(count, page length)`: one drafter window) within the budget, so captures
    /// do not pin memory on the request path. Returns whether there may be more to do.
    pub fn top_up(
        &mut self,
        b: &B,
        session: &Session<B>,
        draft: Option<(usize, usize)>,
    ) -> Result<bool, CoreError> {
        self.draft_reserve = draft.map_or(0, |(n, _)| n);
        // A background pinner keeps the reserve instead.
        if !self.enabled() || self.pinner.is_some() {
            return Ok(false);
        }
        let page_len = session.kv_page_len();
        let pinned = self.bytes(b)
            + self.spare.iter().map(|s| s.bytes(b)).sum::<usize>()
            + self.pages.len() * page_len * 4
            + draft.map_or(0, |(_, len)| self.draft_pages.len() * len * 4);
        if pinned >= self.budget {
            return Ok(false);
        }
        // Only from the reservation: pinning more memory can stall for seconds even when idle, and
        // the next request waits for it.
        let fits = |len: usize, n: usize| b.host_fits(&vec![len; n]);
        if self.spare.len() < RESERVE_STATES {
            if !b.host_fits(&session.state_lens(b, self.format)) {
                return Ok(false);
            }
            self.spare
                .push(session.blank_checkpoint_as(b, 0, true, self.format)?);
            return Ok(true);
        }
        if self.pages.len() < RESERVE_PAGES {
            if !fits(page_len, 4) {
                return Ok(false);
            }
            for _ in 0..4 {
                self.pages.push(b.alloc_host(page_len)?);
            }
            return Ok(true);
        }
        if let Some((_, len)) = draft.filter(|&(n, _)| self.draft_pages.len() < n) {
            if !fits(len, 1) {
                return Ok(false);
            }
            self.draft_pages.push(b.alloc_host(len)?);
            return Ok(true);
        }
        Ok(false)
    }

    pub fn set_pinner(&mut self, p: Pinner<B>) {
        self.pinner = Some(p);
    }

    /// Takes storage the background pinner finished and asks it for more, keeping
    /// [`PINNED_STATES`] states, [`RESERVE_PAGES`] KV pages and `draft` drafter pages
    /// (`(count, page length)`) ready within the budget. Cheap: call once per scheduler step.
    pub fn feed(&mut self, b: &B, session: &Session<B>, draft: Option<(usize, usize)>) {
        self.draft_reserve = draft.map_or(0, |(n, _)| n);
        let Some(p) = self.pinner.as_mut() else {
            return;
        };
        while let Ok((kind, bufs)) = p.rx.try_recv() {
            let k = kind as usize;
            p.pending[k] -= 1;
            let bufs = match bufs {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("context store: background pinning failed: {e}");
                    continue;
                }
            };
            match kind {
                Pin::State => match session.host_checkpoint_from(b, bufs, self.format) {
                    Ok(cp) => self.spare.push(cp),
                    Err(e) => eprintln!("context store: {e}"),
                },
                Pin::Pages => self.pages.extend(bufs),
                Pin::Draft => self.draft_pages.extend(bufs),
            }
        }
        if !self.enabled() {
            return;
        }
        let Some(p) = self.pinner.as_ref() else {
            return;
        };
        let state_lens = session.state_lens(b, self.format);
        let state_bytes: usize = state_lens.iter().sum::<usize>() * 4;
        let page_len = session.kv_page_len();
        const PAGES_PER_PIN: usize = 4;
        let mut pinned = self.bytes(b)
            + self.spare.iter().map(|s| s.bytes(b)).sum::<usize>()
            + self.pages.len() * page_len * 4
            + draft.map_or(0, |(_, len)| self.draft_pages.len() * len * 4)
            + p.pending[0] * state_bytes
            + p.pending[1] * PAGES_PER_PIN * page_len * 4
            + draft.map_or(0, |(_, len)| p.pending[2] * len * 4);
        let mut asks: Vec<(Pin, Vec<usize>, usize)> = Vec::new();
        if self.spare.len() + p.pending[0] < PINNED_STATES {
            asks.push((Pin::State, state_lens, state_bytes));
        }
        if self.pages.len() + p.pending[1] * PAGES_PER_PIN < RESERVE_PAGES {
            asks.push((
                Pin::Pages,
                vec![page_len; PAGES_PER_PIN],
                PAGES_PER_PIN * page_len * 4,
            ));
        }
        if let Some((_, len)) = draft.filter(|&(n, _)| self.draft_pages.len() + p.pending[2] < n) {
            asks.push((Pin::Draft, vec![len], len * 4));
        }
        let p = self.pinner.as_mut().expect("checked above");
        for (kind, lens, bytes) in asks {
            if pinned + bytes > self.budget {
                break;
            }
            if p.tx.send((kind, lens)).is_err() {
                return;
            }
            p.pending[kind as usize] += 1;
            pinned += bytes;
        }
    }

    /// Whether a state is ready for a capture without pinning memory on the request path.
    pub fn has_spare_state(&self) -> bool {
        !self.spare.is_empty()
    }

    /// A pinned state ready for use (a prefill snapshot when every device state is taken).
    pub fn take_spare_state(&mut self) -> Option<Checkpoint<B>> {
        self.spare.pop()
    }

    /// Whether an entry (resident or being copied to disk) holds exactly `keys`.
    pub fn holds(&self, keys: &[u32]) -> bool {
        self.entries
            .iter()
            .chain(self.inflight.iter().map(|(_, e)| e))
            .any(|e| e.keys == keys)
    }

    /// The deepest entry position on the prefix of `keys` at or below `limit` (0 when none).
    pub fn best_pos(&self, keys: &[u32], limit: usize) -> usize {
        self.best(keys, limit).map_or(0, |e| e.pos())
    }

    /// Disk records ready to be read back.
    pub fn disk_len(&self) -> usize {
        self.disk.as_ref().map_or(0, |d| d.len())
    }

    /// The disk tier's occupancy and traffic, when there is one.
    pub fn disk_stats(&self) -> Option<DiskStats> {
        self.disk.as_ref().map(DiskTier::stats)
    }

    pub fn budget(&self) -> usize {
        self.budget
    }

    /// The deepest entry on the prefix of `keys` at or below `limit` tokens.
    /// Entries being copied to disk still qualify: their memory stays intact until the copy
    /// completes, and restoring only reads it.
    pub fn best(&self, keys: &[u32], limit: usize) -> Option<&Entry<B>> {
        self.entries
            .iter()
            .chain(self.inflight.iter().map(|(_, e)| e))
            .filter(|e| e.pos() <= limit && e.prefix_of(keys))
            .max_by_key(|e| e.pos())
    }

    /// Indices of the `n` most common roots (see [`Entry::common`]) passing `keep`: most
    /// conversations served first, then the highest demand.
    fn most_common(&self, n: usize, keep: impl Fn(&Entry<B>) -> bool) -> Vec<usize> {
        let roots = (0..self.entries.len())
            .filter(|&i| self.entries[i].common() && keep(&self.entries[i]))
            .map(|i| {
                (
                    i,
                    self.entries[i].forks.len(),
                    self.demand(&self.entries[i]),
                )
            })
            .collect();
        rank_common(roots, n)
    }

    /// Ids of the roots [`Self::evict`] takes only after everything else: the `pin_roots` most
    /// common ones referenced within the last [`PIN_IDLE`] requests. LRFU alone ranks by recency
    /// (at λ = 0.1 a root used every few requests for an hour leads a one-off entry by at most
    /// ~40 requests), so a system prompt whose agent type comes back every 10-20 minutes was
    /// evicted in between and then read back from disk or prefilled again.
    fn pinned(&self) -> HashSet<u64> {
        if self.pin_roots == 0 {
            return HashSet::new();
        }
        let now = self.now;
        self.most_common(self.pin_roots, |e| now - e.heat.last <= PIN_IDLE)
            .into_iter()
            .map(|i| self.entries[i].id)
            .collect()
    }

    fn demand(&self, e: &Entry<B>) -> f64 {
        e.heat.demand(self.lambda)
    }

    /// Where entry `e` stands in [`evict_order`].
    fn standing(&self, pinned: &HashSet<u64>, e: &Entry<B>) -> (bool, bool, f64) {
        (e.superseded, pinned.contains(&e.id), self.demand(e))
    }

    /// A scoring request offers `keys` as a prefix to keep. Returns the heat to store it with
    /// (see [`Self::insert_seen`]) when an earlier request had it too, the store lacks it, and it
    /// fits without evicting anything hotter.
    pub fn offer(&mut self, b: &B, session: &Session<B>, keys: &[u32]) -> Option<Heat> {
        let heat = self.seen.see(self.lambda, self.now, keys)?;
        // Without a pinned state ready, storing it would pin memory on the request path.
        if self.holds(keys) || !self.has_spare_state() {
            return None;
        }
        let need = keys.len().div_ceil(KV_PAGE_ROWS) * session.kv_page_len() * 4;
        if self.bytes(b) + self.pool_bytes(b) + need <= self.budget {
            return Some(heat);
        }
        let pinned = self.pinned();
        let me = (false, false, heat.demand(self.lambda));
        self.entries
            .iter()
            .any(|e| evict_order(self.standing(&pinned, e), me).is_lt())
            .then_some(heat)
    }

    /// A request over `keys` resumed at `start`: references every live entry on that prefix
    /// (ancestor references), counts an adoption of `adopted` (the entry it was restored from),
    /// and returns the deepest such entry, the parent of what the request captures next. A
    /// `scoring` request is no conversation: each one differs after the root, so counting them
    /// would pin its root over those of chat (see [`Entry::common`]).
    pub fn resumed(
        &mut self,
        keys: &[u32],
        start: usize,
        adopted: Option<u64>,
        scoring: bool,
    ) -> Option<u64> {
        // Resuming from a conversation's own history point (not a shared root) retires the private
        // end of the step that published it, when this request diverges from it after that point
        // (ninfer retires private endpoints beyond the divergence the same way).
        let from_root = self
            .entries
            .iter()
            .any(|e| e.root && e.pos() == start && e.prefix_of(keys));
        if start > 0 && !from_root {
            let dead: Vec<usize> = (0..self.entries.len())
                .filter(|&i| {
                    let e = &self.entries[i];
                    e.tail == Some(start)
                        && !e.prefix_of(keys)
                        && keys.len() >= start
                        && e.keys[..start] == keys[..start]
                })
                .collect();
            for i in dead.into_iter().rev() {
                let e = self.entries.swap_remove(i);
                self.held.set(None);
                self.retire_logged(e);
            }
        }
        let (lambda, now) = (self.lambda, self.now);
        let mut deepest: Option<(usize, u64)> = None;
        for e in &mut self.entries {
            if e.pos() <= start && e.prefix_of(keys) {
                e.heat.reference(lambda, now);
                if e.root && !scoring {
                    e.fork(keys);
                }
                if Some(e.id) == adopted {
                    e.adopted += 1;
                    // A second reader makes a superseded point a branch.
                    if e.adopted > 1 {
                        e.superseded = false;
                    }
                }
                if deepest.is_none_or(|(p, _)| e.pos() > p) {
                    deepest = Some((e.pos(), e.id));
                }
            }
        }
        deepest.map(|(_, id)| id)
    }

    /// Marks entry `id` as a prompt's end whose request published its history point at `head`:
    /// kept for an exact retry until the conversation resumes from that point (see
    /// `Self::resumed`).
    pub fn mark_tail(&mut self, id: u64, head: usize) {
        if let Some(e) = self.entries.iter_mut().find(|e| e.id == id) {
            e.tail = Some(head);
        }
    }

    /// Entry `id` is a chain point its one request resumed from and went past: superseded (a
    /// retry or rewind fallback, evicted first). Of the chain's superseded points (non-root
    /// entries on its prefix), the newest `keep` stay and older ones are retired.
    pub fn supersede(&mut self, id: u64, keep: usize) {
        let at = self.next_id;
        self.next_id += 1;
        let Some(e) = self.entries.iter_mut().find(|e| e.id == id) else {
            return;
        };
        if e.root {
            return;
        }
        e.adopted = e.adopted.max(1);
        e.superseded = true;
        e.superseded_at = at;
        let keys = e.keys.clone();
        let mut chain: Vec<(u64, usize)> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, x)| x.superseded && !x.root && keys.starts_with(&x.keys))
            .map(|(i, x)| (x.superseded_at, i))
            .collect();
        if chain.len() <= keep {
            return;
        }
        chain.sort_unstable_by(|a, b| b.cmp(a));
        let mut old: Vec<usize> = chain[keep..].iter().map(|&(_, i)| i).collect();
        old.sort_unstable();
        for i in old.into_iter().rev() {
            let e = self.entries.swap_remove(i);
            self.held.set(None);
            self.retire_logged(e);
        }
    }

    /// Stores `cp` (state of `session` at `cp.pos`, whose KV rows below it are intact) under
    /// `keys[..cp.pos]`. A `root` is a shared anchor (system prompt, task); otherwise `chain` is
    /// the entry the request that produced `cp` resumed from: the new head inherits its demand
    /// and supersedes it. Returns the entry id.
    pub fn insert(
        &mut self,
        b: &B,
        session: &Session<B>,
        keys: &[u32],
        cp: &Checkpoint<B>,
        root: bool,
        chain: Option<u64>,
        drafter: Option<(&DFlashModel<B>, &DFlashState<B>)>,
    ) -> Result<u64, CoreError> {
        self.insert_from(
            b,
            session,
            keys,
            Src::Copy(cp),
            root,
            chain,
            drafter,
            &mut None,
            None,
        )
    }

    /// [`Self::insert`] that owns `cp`: storage already in system RAM (a prefill snapshot written
    /// straight there) becomes the entry's without a copy or new pinned memory; a device
    /// checkpoint is copied and handed back, as is `cp` when the store already holds its keys.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_owned(
        &mut self,
        b: &B,
        session: &Session<B>,
        keys: &[u32],
        cp: Checkpoint<B>,
        root: bool,
        chain: Option<u64>,
        drafter: Option<(&DFlashModel<B>, &DFlashState<B>)>,
    ) -> Result<(u64, Option<Checkpoint<B>>), CoreError> {
        let mut back = None;
        let id = self.insert_from(
            b,
            session,
            keys,
            Src::Own(cp),
            root,
            chain,
            drafter,
            &mut back,
            None,
        )?;
        Ok((id, back))
    }

    /// Stores a root a scoring request offered, at the `heat` [`Self::offer`] gave: it takes part
    /// in the eviction it causes, so it goes itself before anything hotter. Returns the
    /// checkpoint when its storage was not taken over.
    pub fn insert_seen(
        &mut self,
        b: &B,
        session: &Session<B>,
        keys: &[u32],
        cp: Src<'_, B>,
        heat: Heat,
    ) -> Result<Option<Checkpoint<B>>, CoreError> {
        let mut back = None;
        self.insert_from(b, session, keys, cp, true, None, None, &mut back, Some(heat))?;
        Ok(back)
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_from(
        &mut self,
        b: &B,
        session: &Session<B>,
        keys: &[u32],
        cp: Src<'_, B>,
        root: bool,
        chain: Option<u64>,
        drafter: Option<(&DFlashModel<B>, &DFlashState<B>)>,
        back: &mut Option<Checkpoint<B>>,
        seen: Option<Heat>,
    ) -> Result<u64, CoreError> {
        let pos = match &cp {
            Src::Copy(c) => c.pos,
            Src::Own(c) => c.pos,
        };
        let keys = &keys[..pos];
        let (lambda, now) = (self.lambda, self.now);
        if let Some(e) = self.entries.iter_mut().find(|e| e.keys == keys) {
            e.heat.reference(lambda, now);
            e.root |= root;
            if let Src::Own(c) = cp {
                *back = Some(c);
            }
            return Ok(e.id);
        }
        let debug = std::env::var_os("VELOX_DEBUG_PREFIX").is_some();
        let t0 = std::time::Instant::now();
        let (mut fresh, mut pinned) = (0usize, 0usize);
        let hashes = page_hashes(keys);
        let own = matches!(&cp, Src::Own(c) if c.on_host() && c.format() == self.format);
        let (draft_pages, draft_len) = drafter.map_or((0, 0), |(dm, st)| {
            let pages = match dm.context_rows(st, pos) {
                Some((lo, hi)) if hi == pos => dm.context_pages(lo, hi),
                _ => 0,
            };
            (pages, dm.context_page_len())
        });
        let missing = |s: &Self| {
            let held = |h: &u64| s.shared.get(h).is_some_and(|w| w.strong_count() > 0);
            (
                pos.div_ceil(KV_PAGE_ROWS) - hashes.iter().filter(|h| held(h)).count(),
                !own,
            )
        };
        let room = self.make_room(
            b,
            session,
            chain,
            seen,
            missing,
            (draft_pages, draft_len),
        )?;
        // A scoring prefix goes before anything hotter: without room it is not stored.
        if !room && seen.is_some() {
            if let Src::Own(c) = cp {
                *back = Some(c);
            }
            return Ok(0);
        }
        let t_room = t0.elapsed();
        let mut kv = Vec::with_capacity(pos.div_ceil(KV_PAGE_ROWS));
        // Segments this insert writes (the others are shared, written before).
        let mut written = Vec::new();
        let (pool, page_len) = (&mut self.pages, session.kv_page_len());
        let mut page = || {
            fresh += 1;
            pool.pop().map_or_else(
                || {
                    pinned += 1;
                    b.alloc_host(page_len)
                },
                Ok,
            )
        };
        for i in 0..pos.div_ceil(KV_PAGE_ROWS) {
            let (lo, hi) = (i * KV_PAGE_ROWS, ((i + 1) * KV_PAGE_ROWS).min(pos));
            let full = hashes.get(i);
            if let Some(seg) = full
                .and_then(|h| self.shared.get(h))
                .and_then(Weak::upgrade)
            {
                kv.push(seg);
                continue;
            }
            let seg = Arc::new(session.save_kv(b, lo, hi, &mut page)?);
            if let Some(&h) = full {
                self.shared.insert(h, Arc::downgrade(&seg));
            }
            written.push(Arc::as_ptr(&seg) as usize);
            kv.push(seg);
        }
        let t_kv = t0.elapsed();
        // Drafter context is kept only when it reaches the entry's position: it is a window that
        // ends there, and context ending earlier would leave the restored drafter without one.
        let draft = match drafter {
            Some((dm, st)) => match dm.context_rows(st, pos) {
                Some((lo, hi)) if hi == pos => {
                    let (pool, len) = (&mut self.draft_pages, dm.context_page_len());
                    let mut page = || pool.pop().map_or_else(|| b.alloc_host(len), Ok);
                    Some(dm.save_context(b, st, lo, hi, &mut page)?)
                }
                _ => None,
            },
            None => None,
        };
        let t_draft = t0.elapsed();
        let mut how = "taken";
        let state = match cp {
            Src::Own(c) if c.on_host() && c.format() == self.format => c,
            cp => {
                how = if self.spare.is_empty() {
                    "new"
                } else {
                    "reused"
                };
                let mut state = match self.spare.pop() {
                    Some(s) => s,
                    None => session.blank_checkpoint_as(b, pos, true, self.format)?,
                };
                match cp {
                    Src::Copy(c) => c.copy_into(b, &mut state)?,
                    Src::Own(c) => {
                        c.copy_into(b, &mut state)?;
                        *back = Some(c);
                    }
                }
                state
            }
        };
        let t_state = t0.elapsed();
        // After the copies above (and the prefill that wrote a taken snapshot).
        let fence = self.stamp(b)?;
        if let Some(f) = &fence {
            for p in written {
                self.seg_fences.insert(p, f.clone());
            }
        }
        let id = self.next_id;
        self.next_id += 1;
        let mut e = Entry {
            id,
            keys: keys.to_vec(),
            state,
            kv,
            draft,
            fence,
            root,
            tail: None,
            adopted: 0,
            superseded: false,
            superseded_at: 0,
            heat: seen.unwrap_or(Heat::new(now)),
            writing: None,
            written: false,
            forks: Vec::new(),
        };
        if !root {
            if let Some(p) = chain.and_then(|c| self.entries.iter_mut().find(|e| e.id == c)) {
                // Head protection: continue the resumed point's reference history.
                e.heat = p.heat;
                e.heat.reference(lambda, now);
                if !p.root && p.adopted <= 1 && !p.superseded {
                    p.superseded = true;
                    p.superseded_at = id;
                }
            }
        }
        self.held.set(None);
        self.entries.push(e);
        let ev = self.evict(b, seen.is_none().then_some(id))?;
        if debug {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            eprintln!(
                "[store] insert {pos}: room {:.1} ms{}, kv {:.1} ms ({fresh} pages, {pinned} not pooled), draft {:.1}, state {:.1} ({how}, {}), evict {:.1} ms",
                ms(t_room),
                if room { "" } else { " (none: pins memory)" },
                ms(t_kv - t_room),
                ms(t_draft - t_kv),
                ms(t_state - t_draft),
                self.format,
                ms(t0.elapsed() - t_state)
            );
            eprintln!(
                "[evict] entries {} victims {} recounts {} trims {}: sync {:.2} count {:.2} pool {:.2} trim {:.2} select {:.2} retire {:.2} retain {:.2} ms",
                self.entries.len(),
                ev.victims,
                ev.recounts,
                ev.trims,
                ev.sync,
                ev.count,
                ev.pool,
                ev.trim,
                ev.select,
                ev.retire,
                ev.retain
            );
        }
        Ok(id)
    }

    /// Bytes held: states plus distinct KV segments. Cached until the entries change: the
    /// scheduler asks every step, and a recount walks every page of every entry.
    pub fn bytes(&self, b: &B) -> usize {
        if let Some(n) = self.held.get() {
            return n;
        }
        let n = self.count_bytes(b);
        self.held.set(Some(n));
        n
    }

    fn count_bytes(&self, b: &B) -> usize {
        let mut seen = HashSet::new();
        let mut total = 0;
        for e in &self.entries {
            total += e.state.bytes(b);
            for s in &e.kv {
                if seen.insert(Arc::as_ptr(s)) {
                    total += s.bytes(b);
                }
            }
            total += e.draft.as_ref().map_or(0, |d| d.bytes(b));
        }
        total
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Evicts superseded entries first, then the lowest demand, and the pinned common roots (see
    /// [`Self::pinned`]) only when nothing else is left, until the store fits its budget. `keep`
    /// (the entry just stored, unless a scoring request offered it) is never evicted.
    ///
    /// The budget covers the entries and the pools of reusable storage together: counting the
    /// entries alone let the pools grow without bound when the mix of entries changed (KV pages
    /// of evicted long prompts kept while short prompts' states needed new memory: 9 GiB over a
    /// 24 GiB budget after a day on an RTX 5090). Pool storage beyond its reserve goes first, then
    /// entries, whose storage joins the pools and is trimmed in turn.
    fn evict(&mut self, b: &B, keep: Option<u64>) -> Result<EvictTimes, CoreError> {
        let mut synced = false;
        let mut pinned: Option<HashSet<u64>> = None;
        let mut t = EvictTimes::default();
        let lap = |since: &mut Instant| {
            let now = Instant::now();
            let ms = (now - *since).as_secs_f64() * 1e3;
            *since = now;
            ms
        };
        let mut mark = Instant::now();
        loop {
            if self.held.get().is_none() {
                t.recounts += 1;
            }
            let held = self.bytes(b);
            t.count += lap(&mut mark);
            let held = held + self.pool_bytes(b);
            t.pool += lap(&mut mark);
            if held <= self.budget {
                break;
            }
            let trimmed = self.trim_pools(b, held - self.budget);
            t.trim += lap(&mut mark);
            if trimmed > 0 {
                t.trims += 1;
                continue;
            }
            if pinned.is_none() {
                pinned = Some(self.pinned());
            }
            let pinned = pinned.as_ref().unwrap();
            let victim = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| Some(e.id) != keep)
                .min_by(|(_, x), (_, y)| {
                    evict_order(self.standing(pinned, x), self.standing(pinned, y))
                })
                .map(|(i, _)| i);
            t.select += lap(&mut mark);
            let Some(i) = victim else { break };
            let e = self.entries.swap_remove(i);
            self.held.set(None);
            // Pending copies may still read the storage about to be freed: `release` waits for the
            // ones that use this entry's storage, not for everything queued (a whole-device
            // synchronize waited out other lanes' prefill, up to 140 ms on the request path).
            self.settle(b, &mut synced)?;
            t.sync += lap(&mut mark);
            self.retire(e)?;
            t.retire += lap(&mut mark);
            t.victims += 1;
        }
        self.shared.retain(|_, w| w.strong_count() > 0);
        t.retain += lap(&mut mark);
        Ok(t)
    }

    /// Makes room in the backend's reservation ([`Backend::reserve_host`]) for an entry about to be
    /// stored, so storing it pins no memory: `missing` gives the KV pages it needs beyond shared
    /// ones and whether it needs a state, `draft` its drafter pages `(count, page length)`. Pool
    /// surplus goes first, then entries in eviction order, except `keep`, and only colder than
    /// `heat` when given. Evicting after storing, as [`Self::evict`] does for the budget, let a
    /// long prompt's pages overflow the reservation: pinning then took 5-230 s with a WSL VM
    /// short of memory. False when nothing more may go and it still does not fit.
    fn make_room(
        &mut self,
        b: &B,
        session: &Session<B>,
        keep: Option<u64>,
        heat: Option<Heat>,
        missing: impl Fn(&Self) -> (usize, bool),
        draft: (usize, usize),
    ) -> Result<bool, CoreError> {
        let page_len = session.kv_page_len();
        let me = heat.map(|h| (false, false, h.demand(self.lambda)));
        let (mut synced, mut pinned) = (false, None);
        let mut evicted = false;
        let fits = loop {
            let (pages, state) = missing(self);
            let mut lens = vec![page_len; pages.saturating_sub(self.pages.len())];
            lens.resize(
                lens.len() + draft.0.saturating_sub(self.draft_pages.len()),
                draft.1,
            );
            if state && self.spare.is_empty() {
                lens.extend(session.state_lens(b, self.format));
            }
            if lens.is_empty() || b.host_fits(&lens) {
                break true;
            }
            // Pooled storage of another kind is in the way; what this entry takes stays.
            let spare_pages = self.pages.len().saturating_sub(pages.max(RESERVE_PAGES));
            let spare_draft = self
                .draft_pages
                .len()
                .saturating_sub(draft.0.max(self.draft_reserve));
            if spare_pages + spare_draft > 0 {
                self.pages.truncate(self.pages.len() - spare_pages);
                self.draft_pages
                    .truncate(self.draft_pages.len() - spare_draft);
                continue;
            }
            let pinned = pinned.get_or_insert_with(|| self.pinned());
            let victim = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| Some(e.id) != keep)
                .map(|(i, e)| (i, self.standing(pinned, e)))
                .filter(|(_, s)| me.is_none_or(|me| evict_order(*s, me).is_lt()))
                .min_by(|(_, x), (_, y)| evict_order(*x, *y))
                .map(|(i, _)| i);
            let Some(i) = victim else { break false };
            let e = self.entries.swap_remove(i);
            self.held.set(None);
            evicted = true;
            self.settle(b, &mut synced)?;
            self.retire(e)?;
        };
        if evicted {
            self.shared.retain(|_, w| w.strong_count() > 0);
        }
        Ok(fits)
    }

    /// Bytes of reusable storage in the pools: spare states, KV pages and drafter pages.
    pub fn pool_bytes(&self, b: &B) -> usize {
        let each = |v: &[B::Buffer]| v.first().map_or(0, |x| b.len(x) * 4) * v.len();
        self.spare.iter().map(|s| s.bytes(b)).sum::<usize>()
            + each(&self.pages)
            + each(&self.draft_pages)
    }

    /// Gives back pool storage beyond the pools' reserves until `want` bytes are freed or only
    /// the reserves are left; returns the bytes freed. Dropped storage returns to the backend's
    /// reservation (where any size can reuse it) or, pinned outside it, to the system.
    fn trim_pools(&mut self, b: &B, want: usize) -> usize {
        let each = |v: &[B::Buffer]| v.first().map_or(0, |x| b.len(x) * 4);
        let pools = [
            (
                self.draft_pages.len(),
                each(&self.draft_pages),
                self.draft_reserve,
            ),
            (self.pages.len(), each(&self.pages), RESERVE_PAGES),
            (
                self.spare.len(),
                self.spare.first().map_or(0, |s| s.bytes(b)),
                MAX_SPARE,
            ),
        ];
        let drop = trim_plan(&pools, want);
        self.draft_pages.truncate(self.draft_pages.len() - drop[0]);
        self.pages.truncate(self.pages.len() - drop[1]);
        self.spare.truncate(self.spare.len() - drop[2]);
        pools.iter().zip(&drop).map(|((_, n, _), d)| n * d).sum()
    }

    /// Returns an entry's storage to the pools (KV pages once no other entry shares them), after
    /// the queued device work using it: pooled storage may next be written by the CPU
    /// ([`Self::promote`] reads disk records into it) or freed, and only device reuse is ordered
    /// by the stream. The fences are long reached in the usual case, so the waits cost nothing.
    fn release(&mut self, e: Entry<B>) -> Result<(), CoreError> {
        if let Some(f) = &e.fence {
            f.wait()?;
        }
        for s in &e.kv {
            if Arc::strong_count(s) == 1 {
                if let Some(f) = self.seg_fences.remove(&(Arc::as_ptr(s) as usize)) {
                    f.wait()?;
                }
            }
        }
        if self.spare.len() < MAX_SPARE {
            self.spare.push(e.state);
        }
        for seg in e.kv {
            if let Ok(seg) = Arc::try_unwrap(seg) {
                self.pages.extend(seg.into_pages());
            }
        }
        if let Some(d) = e.draft {
            self.draft_pages.extend(d.into_pages());
        }
        Ok(())
    }

    /// Summary for debug logs: `pos:demand` per entry, `*` for roots, `~` for superseded.
    pub fn describe(&self) -> String {
        let mut v: Vec<&Entry<B>> = self.entries.iter().collect();
        v.sort_by_key(|e| e.pos());
        v.iter()
            .map(|e| {
                format!(
                    "{}{}:{:.0}",
                    if e.root {
                        "*"
                    } else if e.superseded {
                        "~"
                    } else {
                        ""
                    },
                    e.pos(),
                    self.demand(e)
                )
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Queues a disk copy of entry `e` (state, KV pages, drafter context); its storage must be in
/// system RAM and stay unchanged until the copy completes.
fn write<B: Backend>(b: &B, disk: &mut DiskTier, e: &Entry<B>, now: u64) -> Option<u64> {
    let host = |bufs: &mut dyn Iterator<Item = &B::Buffer>| -> Option<Vec<(*const u8, usize)>> {
        bufs.map(|buf| b.host_bytes(buf).map(|x| (x.as_ptr(), x.len())))
            .collect()
    };
    let kv =
        e.kv.iter()
            .map(|s| Some(((s.lo, s.hi), host(&mut s.buffers())?)))
            .collect::<Option<_>>()?;
    let draft = match &e.draft {
        Some(d) => Some(((d.lo, d.hi), host(&mut d.buffers())?)),
        None => None,
    };
    let payload = Payload {
        state: host(&mut e.state.buffers())?,
        kv,
        draft,
    };
    disk.write(&e.keys, e.state.rope_delta, e.root, payload, now)
}

/// Fingerprint of the [`FORK_KEYS`] keys after `pos` (see [`Entry::forks`]); `None` when the
/// request does not reach that far past the root.
fn fork_print(keys: &[u32], pos: usize) -> Option<u64> {
    let after = keys.get(pos..pos + FORK_KEYS)?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    after.hash(&mut h);
    Some(h.finish())
}

/// Hash of the keys of every full KV page's whole prefix: entry `i` covers keys
/// `0 .. (i + 1) * KV_PAGE_ROWS` (chained, so equal hashes mean equal prefixes).
fn page_hashes(keys: &[u32]) -> Vec<u64> {
    let mut h = 0u64;
    keys.chunks_exact(KV_PAGE_ROWS)
        .map(|c| {
            let mut s = std::collections::hash_map::DefaultHasher::new();
            h.hash(&mut s);
            c.hash(&mut s);
            h = s.finish();
            h
        })
        .collect()
}

/// The `n` most common of `roots` (`(index, conversations served, demand)`): most conversations
/// first, then the highest demand.
fn rank_common(mut roots: Vec<(usize, usize, f64)>, n: usize) -> Vec<usize> {
    roots.sort_by(|x, y| {
        (y.1, y.2)
            .partial_cmp(&(x.1, x.2))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    roots.into_iter().take(n).map(|(i, _, _)| i).collect()
}

/// How many items to drop from each pool, given as (items, bytes each, items to keep), to free
/// `want` bytes: from the first pool on, only items beyond what each keeps, no more than needed.
fn trim_plan(pools: &[(usize, usize, usize)], want: usize) -> Vec<usize> {
    let mut freed = 0;
    pools
        .iter()
        .map(|&(len, each, keep)| {
            if freed >= want || each == 0 {
                return 0;
            }
            let n = len.saturating_sub(keep).min((want - freed).div_ceil(each));
            freed += n * each;
            n
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn trim_drops_only_surplus_and_only_what_is_needed() {
        use super::trim_plan;
        // (items, bytes each, keep): drafter pages, KV pages, states.
        let pools = [(20, 10, 16), (40, 4, 32), (6, 80, 4)];
        // Nothing needed, nothing dropped.
        assert_eq!(trim_plan(&pools, 0), vec![0, 0, 0]);
        // 25 bytes: three drafter pages (the first pool) cover it.
        assert_eq!(trim_plan(&pools, 25), vec![3, 0, 0]);
        // 50 bytes: all 4 surplus drafter pages (40), then 3 KV pages (12).
        assert_eq!(trim_plan(&pools, 50), vec![4, 3, 0]);
        // More than every surplus: everything above the reserves, nothing below.
        assert_eq!(trim_plan(&pools, 10_000), vec![4, 8, 2]);
        // Pools at or under their reserve give nothing.
        assert_eq!(trim_plan(&[(16, 10, 16), (0, 4, 32)], 100), vec![0, 0]);
    }

    #[test]
    fn common_roots_rank_by_conversations_then_demand() {
        // Conversations served outrank recency; demand breaks ties; at most n.
        let roots = vec![(0, 3, 900.0), (1, 64, 10.0), (2, 64, 50.0), (3, 5, 1000.0)];
        assert_eq!(super::rank_common(roots.clone(), 3), vec![2, 1, 3]);
        assert_eq!(super::rank_common(roots, 0), Vec::<usize>::new());
    }

    #[test]
    fn page_hashes_chain_the_prefix() {
        let a: Vec<u32> = (0..3 * super::KV_PAGE_ROWS as u32 + 5).collect();
        let mut b = a.clone();
        b[1] = 7;
        let (ha, hb) = (super::page_hashes(&a), super::page_hashes(&b));
        assert_eq!(ha.len(), 3);
        // A change in the first page changes every later page's address.
        assert!(ha.iter().zip(&hb).all(|(x, y)| x != y));
        assert_eq!(ha, super::page_hashes(&a[..3 * super::KV_PAGE_ROWS]));
    }

    #[test]
    fn steps_of_one_conversation_share_a_fork_print() {
        use super::{fork_print, FORK_KEYS};
        let root: Vec<u32> = (0..100).collect();
        let task = |t: u32| -> Vec<u32> { (0..FORK_KEYS as u32).map(|i| t * 1000 + i).collect() };
        let req = |t: u32, history: u32| [root.clone(), task(t), vec![history; 50]].concat();
        // Two steps of one conversation (the history after the task grows), one other task.
        let (a1, a2, b) = (req(1, 7), req(1, 8), req(2, 7));
        assert_eq!(fork_print(&a1, 100), fork_print(&a2, 100));
        assert_ne!(fork_print(&a1, 100), fork_print(&b, 100));
        // A request that stops short of the fingerprint counts nothing.
        assert_eq!(fork_print(&a1[..100 + FORK_KEYS - 1], 100), None);
    }

    #[test]
    fn lrfu_demand_matches_crf_ranking() {
        // Two references 10 events apart at λ = 0.1 rank above one reference at the later time.
        let (lambda, t1, t2) = (0.1f64, 0u64, 10u64);
        let crf = 1.0 + (-(lambda * (t2 - t1) as f64)).exp2();
        let demand = t2 as f64 + crf.log2() / lambda;
        assert!(demand > t2 as f64);
        // ... and below a single reference 10 events later still (bounded bonus).
        assert!(demand < (t2 + 10) as f64);
    }

    #[test]
    fn a_scoring_prefix_is_worth_storing_only_when_it_returns() {
        let mut seen = super::Sightings::default();
        let root = [1, 2, 3];
        assert_eq!(seen.see(0.1, 10, &root), None);
        // The judged text differs every time, so what includes it never returns.
        assert_eq!(seen.see(0.1, 10, &[1, 2, 3, 4]), None);
        assert_eq!(seen.see(0.1, 20, &root), Some(super::Heat::new(10)));
        assert_eq!(seen.see(0.1, 20, &[1, 2, 3, 5]), None);
        assert!(seen.see(0.1, 30, &root).unwrap().demand(0.1) > 20.0);
    }

    #[test]
    fn one_off_scoring_prefixes_do_not_push_out_a_returning_one() {
        let mut seen = super::Sightings::default();
        let n = super::MAX_SIGHTINGS as u32;
        for i in 0..4 * n {
            let back = seen.see(0.1, i as u64, &[7]);
            assert_eq!(back.is_some(), i > 0);
            assert_eq!(seen.see(0.1, i as u64, &[8, i]), None);
        }
        assert_eq!(seen.0.len(), super::MAX_SIGHTINGS);
    }

    #[test]
    fn a_scoring_prefix_goes_before_anything_hotter() {
        use super::{evict_order, Heat};
        // Seen at 50 and again now, at 100: it ranks by the earlier sighting.
        let mut seen = super::Sightings::default();
        seen.see(0.1, 50, &[1]);
        let me = (false, false, seen.see(0.1, 100, &[1]).unwrap().demand(0.1));
        let entry = |last: u64| (false, false, Heat::new(last).demand(0.1));
        assert!(evict_order(me, entry(60)).is_lt());
        assert!(evict_order(entry(40), me).is_lt());
        // Pinned roots outlast it however old; superseded points never do.
        assert!(evict_order(me, (false, true, 1.0)).is_lt());
        assert!(evict_order((true, false, 99.0), me).is_lt());
    }
}
