//! Paged attention caches: a session's K/V caches in virtual memory ([`Backend::alloc_virtual`]),
//! backed chunk by chunk as the sequence grows, with chunks of an identical prefix shared between
//! sessions.
//!
//! Every cache of a session has the same row layout, so chunk index `i` covers the same rows in
//! all of them; one [`KvChunkSet`] backs index `i` of every cache. The rows a chunk covers depend
//! only on the tokens up to its last row, so sessions holding the same prefix can map the same
//! set ([`KvShare`]). Shared sets are read-only: a write below a shared set's end first copies it
//! (copy on write). Addresses never move, so kernels and recorded graphs are unchanged.
//!
//! With a [`KvPool`] the physical chunks are created once, at startup, and sets go back to the
//! pool when their last holder unmaps them: requests allocate no device memory for their caches.
//!
//! Streamed caches ([`KvStream`], Qwen4 at long contexts): once every row of a chunk index lies
//! more than the resident window behind the sequence, its K/V rows move to pinned host memory
//! (the QSA index rows stay) and its K/V chunks go back to the pool. Decode and verify steps
//! gather the selected rows from there (`Backend::kv_gather`); a wider step first uploads one
//! layer's host rows into staging chunks mapped at the moved indices of every layer's caches, so
//! its kernels read the whole cache in place.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use velox_core::{Backend, CopySpec, Error, Result};

use super::{KvSegment, Session, KV_PAGE_ROWS};

/// Rows backed past the last row a step writes: tiled attention kernels may load a whole tile
/// past the valid length (masking it), which must not touch unmapped memory.
const BACK_MARGIN_ROWS: usize = 256;

/// Physical chunks backing one chunk index of every cache of a session (layer-major, K then V).
pub struct KvChunkSet<B: Backend> {
    /// Every cache's chunk, or (`index_only`) only those of the caches after the attention
    /// layers' K/V (Qwen4's index caches), whose K/V rows moved to host memory.
    chunks: Vec<B::Chunk>,
    index_only: bool,
    /// The key it is published under in a [`KvShare`] (0: unpublished). Cleared when its only
    /// holder writes into it.
    key: AtomicU64,
    /// Where its chunks go back when the last holder drops it (every holder unmaps first).
    pool: Option<Arc<KvPool<B>>>,
}

impl<B: Backend> Drop for KvChunkSet<B> {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            pool.give(std::mem::take(&mut self.chunks));
        }
    }
}

/// Chunks for the paged caches of every session, created at startup and sized from the device
/// memory left after weights, workspaces and the graph budget (see the engine), counted in sets
/// of one chunk per cache (2 x attention layers). Sessions take a whole set per chunk index, or
/// the index caches' part of one when the index's K/V rows are streamed.
pub struct KvPool<B: Backend> {
    free: Mutex<Vec<B::Chunk>>,
    per_set: usize,
    /// Sets the pool owns, and how many of them are borrowed ([`Self::resize_extra`]).
    sets: AtomicUsize,
    extra: AtomicUsize,
    /// Sets created outside the pool because it was empty (freed, not pooled, when dropped).
    overflow: AtomicUsize,
}

impl<B: Backend> KvPool<B> {
    /// Creates `sets` sets of `per_set` chunks.
    pub fn new(b: &B, sets: usize, per_set: usize) -> Result<Arc<Self>> {
        let free = (0..sets * per_set)
            .map(|_| b.alloc_chunk())
            .collect::<Result<Vec<_>>>()?;
        Ok(Arc::new(KvPool {
            free: Mutex::new(free),
            per_set,
            sets: AtomicUsize::new(sets),
            extra: AtomicUsize::new(0),
            overflow: AtomicUsize::new(0),
        }))
    }

    /// Sets in the pool.
    pub fn sets(&self) -> usize {
        self.sets.load(Ordering::Relaxed)
    }

    /// Chunks of one set.
    pub fn per_set(&self) -> usize {
        self.per_set
    }

    /// Sets of [`Self::sets`] that are borrowed.
    pub fn extra(&self) -> usize {
        self.extra.load(Ordering::Relaxed)
    }

    /// Grows or shrinks the pool to its own sets plus `extra` borrowed ones. Growing stops early
    /// when the device has no more; shrinking takes only free sets, so sessions keep theirs.
    /// Returns the borrowed sets held now.
    pub fn resize_extra(&self, b: &B, extra: usize) -> Result<usize> {
        while self.extra() < extra {
            let Ok(set) = (0..self.per_set).map(|_| b.alloc_chunk()).collect::<Result<Vec<_>>>() else {
                break;
            };
            self.give(set);
            self.extra.fetch_add(1, Ordering::Relaxed);
            self.sets.fetch_add(1, Ordering::Relaxed);
        }
        while self.extra() > extra {
            let Some(set) = self.take(self.per_set) else { break };
            drop(set);
            self.extra.fetch_sub(1, Ordering::Relaxed);
            self.sets.fetch_sub(1, Ordering::Relaxed);
        }
        Ok(self.extra())
    }

    /// Whole sets' worth of chunks not held by any session.
    pub fn free_sets(&self) -> usize {
        self.free
            .lock()
            .map_or(0, |f| f.len() / self.per_set.max(1))
    }

    /// Sets ever created outside the pool because it was empty.
    pub fn overflow(&self) -> usize {
        self.overflow.load(Ordering::Relaxed)
    }

    fn take(&self, n: usize) -> Option<Vec<B::Chunk>> {
        let mut f = self.free.lock().ok()?;
        let len = f.len();
        (len >= n).then(|| f.split_off(len - n))
    }

    fn give(&self, chunks: Vec<B::Chunk>) {
        if let Ok(mut f) = self.free.lock() {
            f.extend(chunks);
        }
    }
}

/// Paging state of a session whose caches are virtual.
pub(super) struct KvPaging<B: Backend> {
    /// f32 slots per chunk.
    chunk: usize,
    /// Backing of each chunk index.
    sets: Vec<Option<Arc<KvChunkSet<B>>>>,
    /// One chunk per cache of address space, for copy on write (allocated on first use).
    scratch: Option<B::Buffer>,
    /// Where new sets come from (none: created and freed on demand).
    pool: Option<Arc<KvPool<B>>>,
    /// Streamed K/V (see [`KvStream`]); `None`: every row on the device.
    stream: Option<KvStream<B>>,
}

impl<B: Backend> KvPaging<B> {
    pub(super) fn new(chunk: usize, chunks: usize) -> Self {
        KvPaging {
            chunk,
            sets: (0..chunks).map(|_| None).collect(),
            scratch: None,
            pool: None,
            stream: None,
        }
    }
}

/// Streamed K/V of a session's attention layers: chunk indices `0 .. spilled` hold their K/V
/// rows in `far` (pinned host memory, the caches' byte layout), their index-cache rows on the
/// device. An index moves once all its rows (with the one it shares with the next index) lie at
/// least `window` rows behind the next step's first row.
pub(super) struct KvStream<B: Backend> {
    window: usize,
    /// Rows a step may write past its first one (the prefill chunk): an index stays whole on the
    /// device until the step after the one that leaves it behind, so sizing counts these too.
    lag: usize,
    /// Attention layers: the K/V pairs are the session's first `attn` cache pairs.
    attn: usize,
    /// Per attention layer, K and V of rows `0 .. split` (whole rows), at the caches' offsets.
    pub(super) far: Vec<(B::Buffer, B::Buffer)>,
    spilled: usize,
    pub(super) split: usize,
    /// One K and one V chunk per index that may move, mapped at that index of every attention
    /// layer's K (V) cache once it has: a wide step uploads one layer's far rows into them.
    stage: Vec<(B::Chunk, B::Chunk)>,
}

impl<B: Backend> KvPaging<B> {
    /// A private, unpublished set of `n` chunks: from the pool, or created when there is none
    /// (or it is empty, which [`KvPool::overflow`] counts).
    fn new_set(&self, b: &B, n: usize) -> Result<Arc<KvChunkSet<B>>> {
        let (chunks, pool) = take_chunks(&self.pool, b, n)?;
        Ok(Arc::new(KvChunkSet {
            chunks,
            index_only: false,
            key: AtomicU64::new(0),
            pool,
        }))
    }
}

/// `n` chunks from `pool`, or created when there is none (or it has too few, which
/// [`KvPool::overflow`] counts); the pool they go back to.
#[allow(clippy::type_complexity)]
fn take_chunks<B: Backend>(
    pool: &Option<Arc<KvPool<B>>>,
    b: &B,
    n: usize,
) -> Result<(Vec<B::Chunk>, Option<Arc<KvPool<B>>>)> {
    Ok(match pool.as_ref().map(|p| (p.take(n), p)) {
        Some((Some(c), p)) => (c, Some(p.clone())),
        other => {
            if let Some((_, p)) = other {
                p.overflow.fetch_add(1, Ordering::Relaxed);
                let free = p.free.lock().map_or(0, |f| f.len());
                eprintln!("[kv] attention pool short: {n} chunks wanted, {free} free; allocating");
            }
            let c = (0..n)
                .map(|_| b.alloc_chunk())
                .collect::<Result<Vec<_>>>()?;
            (c, None)
        }
    })
}

/// Published prefix chunk sets, by prefix key: sessions on the same prefix map one copy.
pub struct KvShare<B: Backend> {
    sets: HashMap<u64, Weak<KvChunkSet<B>>>,
}

impl<B: Backend> Default for KvShare<B> {
    fn default() -> Self {
        KvShare {
            sets: HashMap::new(),
        }
    }
}

impl<B: Backend> KvShare<B> {
    /// Live published sets.
    pub fn len(&self) -> usize {
        self.sets.values().filter(|w| w.strong_count() > 0).count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn get(&self, key: u64) -> Option<Arc<KvChunkSet<B>>> {
        self.sets
            .get(&key)
            .and_then(Weak::upgrade)
            .filter(|s| s.key.load(Ordering::Relaxed) == key)
    }
}

/// Key of chunk `index` whose rows end at `keys.len()`: the prefix and the index.
fn chunk_key(keys: &[u32], index: usize) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    keys.hash(&mut h);
    index.hash(&mut h);
    h.finish().max(1)
}

impl<B: Backend> Session<B> {
    /// Whether the attention caches are paged (virtual memory).
    pub fn kv_paged(&self) -> bool {
        self.paging.is_some()
    }

    /// Bytes of device memory backing this session's caches (paged), or their full size.
    pub fn kv_bytes(&self, b: &B) -> usize {
        match &self.paging {
            Some(pg) => pg.sets.iter().flatten().map(|s| s.chunks.len()).sum::<usize>() * pg.chunk * 4,
            None => self.kv.iter().map(|(k, v)| (b.len(k) + b.len(v)) * 4).sum(),
        }
    }

    /// Takes new chunk sets from `pool` from now on.
    pub fn set_kv_pool(&mut self, pool: Arc<KvPool<B>>) {
        if let Some(pg) = self.paging.as_mut() {
            pg.pool = Some(pool);
        }
    }

    /// Chunk sets this session alone holds (what trimming it returns to the pool).
    pub fn kv_private_sets(&self) -> usize {
        self.paging.as_ref().map_or(0, |pg| {
            pg.sets
                .iter()
                .flatten()
                .filter(|s| Arc::strong_count(s) == 1)
                .count()
        })
    }

    /// Chunk indices covering rows `0..rows` (with the margin).
    pub fn kv_sets_for(&self, rows: usize) -> usize {
        self.paging.as_ref().map_or(0, |pg| {
            ((rows + BACK_MARGIN_ROWS).min(self.capacity) * self.kv_row)
                .div_ceil(pg.chunk)
                .min(pg.sets.len())
        })
    }

    /// New sets backing rows `0..rows` may take: unbacked indices, plus shared ones a write may
    /// copy (an upper bound). Streamed: an index the window leaves behind at `rows` takes only
    /// its index caches' chunks (counted in whole sets, rounded up).
    pub fn kv_need(&self, rows: usize) -> usize {
        let end = self.kv_sets_for(rows);
        let Some(pg) = self.paging.as_ref() else {
            return 0;
        };
        let moved = self.stream_settled(rows);
        let per_set = 2 * self.kv.len();
        let chunks: usize = pg.sets[..end]
            .iter()
            .enumerate()
            .filter(|(_, s)| s.as_ref().is_none_or(|s| Arc::strong_count(s) > 1))
            .map(|(i, _)| if i < moved { self.index_chunks() } else { per_set })
            .sum();
        chunks.div_ceil(per_set.max(1))
    }

    /// Whole sets' worth of chunks a session needs for rows `0..rows` on its own: as
    /// [`Self::kv_sets_for`] unless streamed, when the indices the window leaves behind hold only
    /// their index caches. What the attention pool is sized in.
    pub fn kv_set_equiv(&self, rows: usize) -> usize {
        let end = self.kv_sets_for(rows);
        let moved = self.stream_settled(rows).min(end);
        let per_set = 2 * self.kv.len();
        let sets = (moved * self.index_chunks() + (end - moved) * per_set).div_ceil(per_set.max(1));
        // A set of slack: the indices held whole shift with the step boundaries, and a chunk
        // past the pool is a driver allocation, which a full card under WDDM stalls for seconds.
        sets + usize::from(moved > 0)
    }

    /// Chunks of an index-only set: the caches after the attention layers' K/V.
    fn index_chunks(&self) -> usize {
        let attn = self
            .paging
            .as_ref()
            .and_then(|pg| pg.stream.as_ref())
            .map_or(self.kv.len(), |st| st.attn);
        2 * (self.kv.len() - attn)
    }

    /// Chunk indices a streamed session surely holds in host memory while it reaches row `rows`
    /// (those behind the window by a step's rows too): what sizing counts as index-only.
    fn stream_settled(&self, rows: usize) -> usize {
        let lag = self.stream().map_or(0, |st| st.lag + BACK_MARGIN_ROWS);
        self.stream_indices(rows.saturating_sub(lag))
    }

    /// Chunk indices a streamed session holds in host memory once its next step starts at row
    /// `pos` (0 when not streamed).
    fn stream_indices(&self, pos: usize) -> usize {
        let Some(pg) = self.paging.as_ref() else {
            return 0;
        };
        let Some(st) = pg.stream.as_ref() else {
            return 0;
        };
        let rows = pos.saturating_sub(st.window);
        (0..st.stage.len())
            .take_while(|&i| self.chunk_rows(pg.chunk, i).1 <= rows)
            .count()
    }

    /// Backs rows `0..rows` (with the margin) now, from the pool when there is one.
    pub fn reserve_kv(&mut self, b: &B, rows: usize) -> Result<()> {
        // Streamed: only what the next steps hold whole; earlier indices back themselves as the
        // prompt reaches them, with the chunks the moved ones return.
        let rows = match self.stream() {
            Some(st) => rows.min(self.pos + st.window + st.lag),
            None => rows,
        };
        let end = self.kv_sets_for(rows);
        self.back_chunks(b, 0, end)
    }

    /// Warm-up only: maps ONE new set at every unbacked chunk index covering rows `0..rows`, so
    /// kernels and recorded graphs see a full-length cache for the memory of a single set. The
    /// aliased set counts as shared, so a write first copies the chunks it touches
    /// ([`Self::prepare_kv`]); every other row reads whatever the one set holds. Contents are
    /// garbage: only for steps whose results are thrown away. [`Self::trim_kv`] drops it all.
    /// Without this, warming a lane at the end of a 128K capacity backs ~37 sets (2.3 GiB) per
    /// lane before the pool exists, which does not fit 2 lanes on a 24 GB card.
    pub fn alias_kv(&mut self, b: &B, rows: usize) -> Result<()> {
        let end = self.kv_sets_for(rows);
        let n = 2 * self.kv.len();
        let Some(pg) = self.paging.as_mut() else {
            return Ok(());
        };
        if pg.sets[..end].iter().all(Option::is_some) {
            return Ok(());
        }
        let set = pg.new_set(b, n)?;
        for i in 0..end {
            if pg.sets[i].is_some() {
                continue;
            }
            for (c, (k, v)) in self.kv.iter_mut().enumerate() {
                b.map_chunk(k, i, &set.chunks[2 * c])?;
                b.map_chunk(v, i, &set.chunks[2 * c + 1])?;
            }
            pg.sets[i] = Some(Arc::clone(&set));
        }
        Ok(())
    }

    /// Paged caches: (chunks in one set, rows one set covers).
    pub fn kv_set_shape(&self) -> Option<(usize, usize)> {
        self.paging
            .as_ref()
            .map(|pg| (2 * self.kv.len(), pg.chunk / self.kv_row))
    }

    /// Chunk indices backed by a set other sessions also map.
    pub fn kv_shared_chunks(&self) -> usize {
        self.paging.as_ref().map_or(0, |pg| {
            pg.sets
                .iter()
                .flatten()
                .filter(|s| Arc::strong_count(s) > 1)
                .count()
        })
    }

    /// Rows `lo..hi` of chunk index `i`: the rows any of its slots belong to.
    fn chunk_rows(&self, chunk: usize, i: usize) -> (usize, usize) {
        let lo = i * chunk / self.kv_row;
        let hi = ((i + 1) * chunk).div_ceil(self.kv_row).min(self.capacity);
        (lo, hi)
    }

    /// Before writing rows `lo..hi`: backs rows up to `hi` (and a margin; attention reads every
    /// row below) and makes every chunk the write touches
    /// private, copying shared ones. Cheap when nothing changes.
    pub fn prepare_kv(&mut self, b: &B, lo: usize, hi: usize) -> Result<()> {
        self.stream_to(b, lo)?;
        let Some(pg) = self.paging.as_ref() else {
            return Ok(());
        };
        let chunk = pg.chunk;
        let first = lo * self.kv_row / chunk;
        let end = ((hi + BACK_MARGIN_ROWS).min(self.capacity) * self.kv_row)
            .div_ceil(chunk)
            .min(pg.sets.len());
        let mut copy = Vec::new();
        for i in first..end {
            match &pg.sets[i] {
                None => {}
                Some(s) if Arc::strong_count(s) > 1 => copy.push(i),
                Some(s) => s.key.store(0, Ordering::Relaxed),
            }
        }
        self.copy_on_write(b, &copy)?;
        self.back_chunks(b, 0, end)
    }

    /// Maps fresh private sets at the unmapped indices in `first..end`.
    fn back_chunks(&mut self, b: &B, first: usize, end: usize) -> Result<()> {
        let n = 2 * self.kv.len();
        let Some(pg) = self.paging.as_mut() else {
            return Ok(());
        };
        for i in first..end {
            if pg.sets[i].is_some() {
                continue;
            }
            let set = pg.new_set(b, n)?;
            for (c, (k, v)) in self.kv.iter_mut().enumerate() {
                b.map_chunk(k, i, &set.chunks[2 * c])?;
                b.map_chunk(v, i, &set.chunks[2 * c + 1])?;
            }
            pg.sets[i] = Some(set);
        }
        Ok(())
    }

    /// Replaces the sets at `indices` with private copies of their contents.
    fn copy_on_write(&mut self, b: &B, indices: &[usize]) -> Result<()> {
        if indices.is_empty() {
            return Ok(());
        }
        let n = 2 * self.kv.len();
        let cache_len = self.kv.first().map_or(0, |(k, _)| b.len(k));
        let pg = self.paging.as_mut().expect("paged");
        let chunk = pg.chunk;
        if pg.scratch.is_none() {
            pg.scratch = Some(b.alloc_virtual(n * chunk)?);
        }
        for &i in indices {
            let set = pg.new_set(b, n)?;
            let scratch = pg.scratch.as_mut().expect("allocated above");
            for (j, ch) in set.chunks.iter().enumerate() {
                b.map_chunk(scratch, j, ch)?;
            }
            let len = chunk.min(cache_len - i * chunk);
            for (c, (k, v)) in self.kv.iter().enumerate() {
                b.copy(k, i * chunk, scratch, 2 * c * chunk, len)?;
                b.copy(v, i * chunk, scratch, (2 * c + 1) * chunk, len)?;
            }
            // The copies and every queued step reading the old mapping must finish first.
            b.synchronize()?;
            for j in 0..n {
                b.unmap_chunk(scratch, j)?;
            }
            for (c, (k, v)) in self.kv.iter_mut().enumerate() {
                b.unmap_chunk(k, i)?;
                b.unmap_chunk(v, i)?;
                b.map_chunk(k, i, &set.chunks[2 * c])?;
                b.map_chunk(v, i, &set.chunks[2 * c + 1])?;
            }
            pg.sets[i] = Some(set);
        }
        Ok(())
    }

    /// Before a request on prefix `keys` restores rows below `start`: shared sets that do not
    /// hold this prefix (another conversation's), or that the request will write into, become
    /// private copies, so [`Self::load_kv`] may skip every shared set that remains.
    pub fn retarget_kv(&mut self, b: &B, keys: &[u32], start: usize) -> Result<()> {
        let Some(pg) = self.paging.as_ref() else {
            return Ok(());
        };
        let chunk = pg.chunk;
        // Moved indices hold this session's own rows below the prefix it keeps
        // ([`Self::stream_keep`] ran first): nothing to copy, and their K/V is not on the device.
        let moved = pg.stream.as_ref().map_or(0, |st| st.spilled);
        let mut copy = Vec::new();
        for (i, s) in pg.sets.iter().enumerate().skip(moved) {
            let Some(s) = s.as_ref().filter(|s| Arc::strong_count(s) > 1) else {
                continue;
            };
            let (_, hi) = self.chunk_rows(chunk, i);
            let held = hi <= start
                && hi <= keys.len()
                && s.key.load(Ordering::Relaxed) == chunk_key(&keys[..hi], i);
            if !held {
                copy.push(i);
            }
        }
        self.copy_on_write(b, &copy)
    }

    /// Maps published sets of prefix `keys` at unmapped chunk indices wholly below `start` (the
    /// rows the request restores), so they need no memory or copy of their own. Returns how
    /// many it mapped.
    pub fn adopt_kv(
        &mut self,
        b: &B,
        share: &KvShare<B>,
        keys: &[u32],
        start: usize,
    ) -> Result<usize> {
        let Some(pg) = self.paging.as_ref() else {
            return Ok(0);
        };
        let chunk = pg.chunk;
        let mut found = Vec::new();
        for i in 0..pg.sets.len() {
            let (_, hi) = self.chunk_rows(chunk, i);
            if hi > start || hi > keys.len() {
                break;
            }
            if pg.sets[i].is_none() {
                if let Some(s) = share.get(chunk_key(&keys[..hi], i)) {
                    found.push((i, s));
                }
            }
        }
        let n = found.len();
        for (i, set) in found {
            for (c, (k, v)) in self.kv.iter_mut().enumerate() {
                b.map_chunk(k, i, &set.chunks[2 * c])?;
                b.map_chunk(v, i, &set.chunks[2 * c + 1])?;
            }
            self.paging.as_mut().expect("paged").sets[i] = Some(set);
        }
        Ok(n)
    }

    /// Publishes the sets wholly inside rows `0..keys.len()` (written for prefix `keys`) so other
    /// sessions on that prefix can map them. A prefix already published keeps its set.
    pub fn publish_kv(&self, share: &mut KvShare<B>, keys: &[u32]) {
        let Some(pg) = self.paging.as_ref() else {
            return;
        };
        let rows = keys.len().min(self.pos);
        share.sets.retain(|_, w| w.strong_count() > 0);
        for (i, s) in pg.sets.iter().enumerate() {
            let (_, hi) = self.chunk_rows(pg.chunk, i);
            if hi > rows {
                break;
            }
            let Some(s) = s.as_ref().filter(|s| !s.index_only) else {
                continue;
            };
            let key = chunk_key(&keys[..hi], i);
            if s.key.load(Ordering::Relaxed) == key || share.get(key).is_some() {
                continue;
            }
            s.key.store(key, Ordering::Relaxed);
            share.sets.insert(key, Arc::downgrade(s));
        }
    }

    /// Unbacks private chunks wholly past row `keep` (with the margin), returning their memory.
    /// Synchronizes first when anything is unmapped.
    pub fn trim_kv(&mut self, b: &B, keep: usize) -> Result<usize> {
        self.drop_sets(b, keep, |_, _| false)
    }

    /// [`Self::trim_kv`], except the chunk indices `hold` names.
    fn drop_sets(
        &mut self,
        b: &B,
        keep: usize,
        hold: impl Fn(usize, &Arc<KvChunkSet<B>>) -> bool,
    ) -> Result<usize> {
        let Some(pg) = self.paging.as_ref() else {
            return Ok(0);
        };
        let from = ((keep + BACK_MARGIN_ROWS).min(self.capacity) * self.kv_row).div_ceil(pg.chunk);
        let drop: Vec<usize> = (from..pg.sets.len())
            .filter(|&i| pg.sets[i].as_ref().is_some_and(|s| !hold(i, s)))
            .collect();
        if drop.is_empty() {
            return Ok(0);
        }
        b.synchronize()?;
        for &i in &drop {
            for (k, v) in self.kv.iter_mut() {
                b.unmap_chunk(k, i)?;
                b.unmap_chunk(v, i)?;
            }
            self.paging.as_mut().expect("paged").sets[i] = None;
        }
        // Moved indices dropped: the host rows past the first one no longer count.
        let pg = self.paging.as_mut().expect("paged");
        let chunk = pg.chunk;
        let moved = pg.stream.as_ref().map_or(0, |st| st.spilled.min(from));
        let split = match moved {
            0 => 0,
            m => self.chunk_rows(chunk, m - 1).1,
        };
        if let Some(st) = self.paging.as_mut().and_then(|pg| pg.stream.as_mut()) {
            st.spilled = moved;
            st.split = split;
        }
        Ok(drop.len())
    }

    /// Streams the K/V rows of the first `attn` cache pairs (the attention layers) once they lie
    /// `window` rows behind (see [`KvStream`]): allocates their host copy (whole caches, pinned)
    /// and the staging chunks. Before any row is written. False (nothing changes) when the caches
    /// are not paged, or streaming would not shrink the pool a full-length context needs.
    pub(super) fn stream_enable(
        &mut self,
        b: &B,
        window: usize,
        lag: usize,
        attn: usize,
    ) -> Result<bool> {
        if self.paging.is_none() || window >= self.capacity || attn == 0 || attn > self.kv.len() {
            return Ok(false);
        }
        let chunk = self.paging.as_ref().expect("paged").chunk;
        let indices = self.paging.as_ref().expect("paged").sets.len();
        let rows = self.capacity - window;
        let movable = (0..indices)
            .take_while(|&i| self.chunk_rows(chunk, i).1 <= rows)
            .count();
        if movable == 0 {
            return Ok(false);
        }
        // Only when it saves pool sets at full capacity (as kv_set_equiv counts them: indices
        // settled behind window and step, plus a set of slack).
        let per_set = 2 * self.kv.len();
        let end = self.kv_sets_for(self.capacity);
        let edge = rows.saturating_sub(lag + BACK_MARGIN_ROWS);
        let settled = (0..movable)
            .take_while(|&i| self.chunk_rows(chunk, i).1 <= edge)
            .count()
            .min(end);
        let streamed = (settled * 2 * (self.kv.len() - attn) + (end - settled) * per_set)
            .div_ceil(per_set)
            + 1;
        if settled == 0 || streamed >= end {
            return Ok(false);
        }
        let mut far = Vec::with_capacity(attn);
        for (k, v) in &self.kv[..attn] {
            far.push((b.alloc_host(b.len(k))?, b.alloc_host(b.len(v))?));
        }
        let stage = (0..movable)
            .map(|_| Ok((b.alloc_chunk()?, b.alloc_chunk()?)))
            .collect::<Result<Vec<_>>>()?;
        self.paging.as_mut().expect("paged").stream = Some(KvStream {
            window,
            lag,
            attn,
            far,
            spilled: 0,
            split: 0,
            stage,
        });
        Ok(true)
    }

    /// Pinned host bytes of the streamed K/V copy (0: not streamed).
    pub fn kv_far_bytes(&self, b: &B) -> usize {
        self.stream()
            .map_or(0, |st| st.far.iter().map(|(k, v)| (b.len(k) + b.len(v)) * 4).sum())
    }

    /// Whether some K/V rows are in host memory now (steps then gather or upload them).
    pub fn kv_streamed(&self) -> bool {
        self.stream().is_some_and(|st| st.spilled > 0)
    }

    pub(super) fn stream(&self) -> Option<&KvStream<B>> {
        self.paging.as_ref().and_then(|pg| pg.stream.as_ref())
    }

    /// Warm-up only: moves the first index to host memory, so steps at any position take the
    /// streamed path. False (nothing changes) for a session that never streams.
    pub fn stream_first(&mut self, b: &B) -> Result<bool> {
        let (Some(st), Some(pg)) = (self.stream(), self.paging.as_ref()) else {
            return Ok(false);
        };
        let pos = st.window + self.chunk_rows(pg.chunk, 0).1;
        self.stream_to(b, pos)?;
        Ok(true)
    }

    /// Before a step whose first row is `pos`: moves the K/V rows of every index the window
    /// leaves behind to host memory, returning its chunks. Unbacked such indices (warm-up, a
    /// restore) get index-cache chunks only. Synchronizes when it copies anything.
    pub fn stream_to(&mut self, b: &B, pos: usize) -> Result<()> {
        let target = self.stream_indices(pos);
        let Some(pg) = self.paging.as_mut() else {
            return Ok(());
        };
        let Some(st) = pg.stream.as_mut() else {
            return Ok(());
        };
        let first = st.spilled;
        if target <= first {
            return Ok(());
        }
        let (chunk, row, attn) = (pg.chunk, self.kv_row, st.attn);
        // Copy out the K/V of backed indices, each with the tail of the row it shares with the
        // next index (rows below the window's edge are final).
        let mut copied = false;
        for i in first..target {
            if pg.sets[i].is_none() {
                continue;
            }
            let start = i * chunk;
            // Without a next index that row was never written, and its tail is not mapped.
            let next = pg.sets.get(i + 1).is_some_and(|x| x.as_ref().is_some_and(|x| !x.index_only));
            let end = if next { ((i + 1) * chunk).div_ceil(row) * row } else { (i + 1) * chunk };
            let end = end.min(b.len(&self.kv[0].0));
            for (l, (k, v)) in self.kv[..attn].iter().enumerate() {
                let (fk, fv) = &mut st.far[l];
                b.copy(k, start, fk, start, end - start)?;
                b.copy(v, start, fv, start, end - start)?;
            }
            copied = true;
        }
        if copied {
            // The copies, and every queued step reading these chunks, finish before they go.
            b.synchronize()?;
        }
        let n_idx = 2 * (self.kv.len() - attn);
        for i in first..target {
            let set = match pg.sets[i].take() {
                Some(set) => {
                    for (k, v) in self.kv[..attn].iter_mut() {
                        b.unmap_chunk(k, i)?;
                        b.unmap_chunk(v, i)?;
                    }
                    if Arc::strong_count(&set) == 1 && !set.index_only {
                        // Private: keep the index caches' chunks, return the K/V ones.
                        match Arc::try_unwrap(set) {
                            Ok(mut whole) => {
                                let mut chunks = std::mem::take(&mut whole.chunks);
                                let index = chunks.split_off(2 * attn);
                                let pool = whole.pool.clone();
                                if let Some(p) = &pool {
                                    p.give(chunks);
                                }
                                Arc::new(KvChunkSet {
                                    chunks: index,
                                    index_only: true,
                                    key: AtomicU64::new(0),
                                    pool,
                                })
                            }
                            Err(set) => set,
                        }
                    } else {
                        // Shared: its holders keep its K/V; this session reads the host copy.
                        set
                    }
                }
                None => {
                    let (chunks, pool) = take_chunks(&pg.pool, b, n_idx)?;
                    let set = Arc::new(KvChunkSet {
                        chunks,
                        index_only: true,
                        key: AtomicU64::new(0),
                        pool,
                    });
                    for (c, (k, v)) in self.kv[attn..].iter_mut().enumerate() {
                        b.map_chunk(k, i, &set.chunks[2 * c])?;
                        b.map_chunk(v, i, &set.chunks[2 * c + 1])?;
                    }
                    set
                }
            };
            for (k, v) in self.kv[..attn].iter_mut() {
                b.map_chunk(k, i, &st.stage[i].0)?;
                b.map_chunk(v, i, &st.stage[i].1)?;
            }
            pg.sets[i] = Some(set);
        }
        st.spilled = target;
        st.split = (target * chunk).div_ceil(row).min(self.capacity);
        Ok(())
    }

    /// Before rows from `keep` on are rewritten (a request resuming at `keep`): the moved index
    /// holding row `keep` and rows below it comes back to the device from the host copy (those
    /// rows are this session's and stay valid); moved indices wholly at or past `keep` are
    /// dropped, their chunks back to the pool (nothing there is kept, and bringing them back
    /// could take more chunks than the pool holds).
    pub fn stream_keep(&mut self, b: &B, keep: usize) -> Result<()> {
        let Some(pg) = self.paging.as_ref() else {
            return Ok(());
        };
        let Some(st) = pg.stream.as_ref() else {
            return Ok(());
        };
        let chunk = pg.chunk;
        let back = (0..st.spilled)
            .find(|&i| self.chunk_rows(chunk, i).1 > keep)
            .unwrap_or(st.spilled);
        let moved = st.spilled;
        if back == moved {
            return Ok(());
        }
        let attn = st.attn;
        let n_kv = 2 * attn;
        // The steps still queued read the staging mappings.
        b.synchronize()?;
        let len = b.len(&self.kv[0].0);
        let pg = self.paging.as_mut().expect("paged");
        let st = pg.stream.as_mut().expect("streamed");
        // Last first: the dropped indices' chunks are back in the pool before the kept one
        // takes its K/V chunks.
        for i in (back..moved).rev() {
            let set = pg.sets[i].take().expect("moved indices are backed");
            if i * chunk / self.kv_row >= keep {
                for (k, v) in self.kv.iter_mut() {
                    b.unmap_chunk(k, i)?;
                    b.unmap_chunk(v, i)?;
                }
                drop(set);
                continue;
            }
            for (k, v) in self.kv[..attn].iter_mut() {
                b.unmap_chunk(k, i)?;
                b.unmap_chunk(v, i)?;
            }
            let set = if set.index_only {
                let (mut chunks, pool) = take_chunks(&pg.pool, b, n_kv)?;
                for (l, (k, v)) in self.kv[..attn].iter_mut().enumerate() {
                    b.map_chunk(k, i, &chunks[2 * l])?;
                    b.map_chunk(v, i, &chunks[2 * l + 1])?;
                    let (fk, fv) = &st.far[l];
                    let n = chunk.min(len - i * chunk);
                    b.copy(fk, i * chunk, k, i * chunk, n)?;
                    b.copy(fv, i * chunk, v, i * chunk, n)?;
                }
                let mut index = match Arc::try_unwrap(set) {
                    Ok(mut only) => std::mem::take(&mut only.chunks),
                    Err(_) => {
                        return Err(Error::Config(
                            "streamed KV: an index-only chunk set is shared".into(),
                        ))
                    }
                };
                chunks.append(&mut index);
                Arc::new(KvChunkSet {
                    chunks,
                    index_only: false,
                    key: AtomicU64::new(0),
                    pool,
                })
            } else {
                for (l, (k, v)) in self.kv[..attn].iter_mut().enumerate() {
                    b.map_chunk(k, i, &set.chunks[2 * l])?;
                    b.map_chunk(v, i, &set.chunks[2 * l + 1])?;
                }
                set
            };
            pg.sets[i] = Some(set);
        }
        st.spilled = back;
        st.split = (back * chunk).div_ceil(self.kv_row).min(self.capacity);
        if back == 0 {
            st.split = 0;
        }
        Ok(())
    }

    /// A request resumes this session at row `keep` (rows from there on are rewritten): for a
    /// streamed session, [`Self::stream_keep`] and every chunk wholly past `keep` back to the
    /// pool, as the pool holds the window's K/V, not the last request's rows as well. Nothing
    /// for other sessions (their rows past the prompt are trimmed later, as before).
    ///
    /// `refill`: the request computes rows `refill.0..refill.1` itself. The private chunks
    /// [`Self::reserve_kv`] would back for them stay mapped: returning and mapping them again
    /// takes about 6 ms per set. (0, 0) when the rows come from a stored state, whose chunks may
    /// be other sessions'.
    pub fn stream_resume(&mut self, b: &B, keep: usize, refill: (usize, usize)) -> Result<()> {
        let Some((window, lag)) = self.stream().map(|st| (st.window, st.lag)) else {
            return Ok(());
        };
        self.stream_keep(b, keep)?;
        let held = self.kv_sets_for(refill.1.min(refill.0 + window + lag));
        self.drop_sets(b, keep, |i, set| {
            i < held && !set.index_only && Arc::strong_count(set) == 1
        })?;
        Ok(())
    }

    /// Before a wide step reads attention layer `l`'s cache in place: its host rows into the
    /// staging chunks mapped at the moved indices (which the previous layer's step has read).
    pub(super) fn stream_upload(&mut self, b: &B, l: usize) -> Result<()> {
        let Some(st) = self.paging.as_ref().and_then(|pg| pg.stream.as_ref()) else {
            return Ok(());
        };
        if st.spilled == 0 {
            return Ok(());
        }
        let chunk = self.paging.as_ref().expect("paged").chunk;
        let n = (st.spilled * chunk).min(b.len(&self.kv[l].0));
        let (fk, fv) = &st.far[l];
        let (k, v) = &mut self.kv[l];
        b.copy(fk, 0, k, 0, n)?;
        b.copy(fv, 0, v, 0, n)
    }

    /// Writes the rows of `seg` at or after `from` back into the caches, skipping slots of shared
    /// sets (which hold this prefix already; see [`Self::retarget_kv`]) and backing the rest.
    pub fn load_kv(&mut self, b: &B, seg: &KvSegment<B>, from: usize) -> Result<()> {
        if seg.hi > self.capacity {
            return Err(Error::Config("KV segment beyond session capacity".into()));
        }
        let row = self.kv_row;
        let lo_row = from.max(seg.lo);
        if lo_row >= seg.hi {
            return Ok(());
        }
        // Streamed: rows the window leaves behind at the segment's end go to host memory.
        self.stream_keep(b, lo_row)?;
        self.stream_to(b, seg.hi)?;
        let (attn, split) = self
            .paging
            .as_ref()
            .and_then(|pg| pg.stream.as_ref())
            .map_or((0, 0), |st| (st.attn, st.split));
        // Back the rows written (shared sets stay as they are).
        if let Some(pg) = self.paging.as_ref() {
            let (first, end) = (lo_row * row / pg.chunk, (seg.hi * row).div_ceil(pg.chunk));
            for i in first..end.min(pg.sets.len()) {
                if let Some(s) = pg.sets[i].as_ref().filter(|s| Arc::strong_count(s) == 1) {
                    s.key.store(0, Ordering::Relaxed);
                }
            }
            self.back_chunks(
                b,
                first,
                end.min(self.paging.as_ref().expect("paged").sets.len()),
            )?;
        }
        // Slot ranges of shared sets, which are skipped.
        let skip: Vec<(usize, usize)> = self.paging.as_ref().map_or(Vec::new(), |pg| {
            pg.sets
                .iter()
                .enumerate()
                .filter(|(_, s)| s.as_ref().is_some_and(|s| Arc::strong_count(s) > 1))
                .map(|(i, _)| (i * pg.chunk, (i + 1) * pg.chunk))
                .collect()
        });
        // One submission; destinations are the caches in layer order, K then V.
        let mut ops = Vec::new();
        for (p, buf) in seg.pages.iter().enumerate() {
            let r0 = seg.lo + p * KV_PAGE_ROWS;
            let r1 = (r0 + KV_PAGE_ROWS).min(seg.hi);
            let a = r0.max(from);
            if a >= r1 {
                continue;
            }
            if b.len(buf) < self.kv_page_len() {
                return Err(Error::Config("KV segment does not fit this session".into()));
            }
            for (s0, s1) in subtract((a * row, r1 * row), &skip) {
                for l in 0..self.kv.len() {
                    for side in 0..2 {
                        let src_offset = (2 * l + side) * KV_PAGE_ROWS * row;
                        // K/V of moved rows: the host copy (destinations after the caches').
                        for (x0, x1, far) in split_at((s0, s1), if l < attn { split * row } else { 0 }) {
                            ops.push(CopySpec {
                                src: buf,
                                src_offset: src_offset + x0 - r0 * row,
                                dst: if far { 2 * self.kv.len() + 2 * l + side } else { 2 * l + side },
                                dst_offset: x0,
                                len: x1 - x0,
                            });
                        }
                    }
                }
            }
        }
        let far = self
            .paging
            .as_mut()
            .and_then(|pg| pg.stream.as_mut())
            .map(|st| &mut st.far);
        let mut dsts: Vec<&mut B::Buffer> = self.kv.iter_mut().flat_map(|(k, v)| [k, v]).collect();
        if let Some(far) = far {
            dsts.extend(far.iter_mut().flat_map(|(k, v)| [k, v]));
        }
        b.copy_batch(&mut dsts, &ops)
    }
}

/// `range` cut at `at`: the part below (`true`: moved rows) and the part at or above.
fn split_at(range: (usize, usize), at: usize) -> Vec<(usize, usize, bool)> {
    let (lo, hi) = range;
    let mut out = Vec::with_capacity(2);
    if lo < at.min(hi) {
        out.push((lo, at.min(hi), true));
    }
    if lo.max(at) < hi {
        out.push((lo.max(at), hi, false));
    }
    out
}

/// `range` minus the sorted, disjoint `holes`.
fn subtract(range: (usize, usize), holes: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut lo = range.0;
    for &(h0, h1) in holes {
        if h1 <= lo || h0 >= range.1 {
            continue;
        }
        if h0 > lo {
            out.push((lo, h0));
        }
        lo = lo.max(h1);
    }
    if lo < range.1 {
        out.push((lo, range.1));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::subtract;

    #[test]
    fn subtract_holes() {
        assert_eq!(subtract((0, 100), &[]), vec![(0, 100)]);
        assert_eq!(
            subtract((0, 100), &[(10, 20), (50, 60)]),
            vec![(0, 10), (20, 50), (60, 100)]
        );
        assert_eq!(subtract((15, 55), &[(10, 20), (50, 60)]), vec![(20, 50)]);
        assert_eq!(subtract((0, 100), &[(0, 200)]), vec![]);
    }
}
