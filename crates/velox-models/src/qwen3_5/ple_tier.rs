//! Qwen4's n-gram (PLE) table in two tiers (docs/qwen4.md#n-gram-table-in-two-tiers): a cache of
//! the table's 4 KiB pages in pinned system RAM, which the device reads through a page map
//! ([`PleEmbedShape::page_map_bytes`]), and the whole table in the artifact's files, read on demand.
//!
//! Every lookup's pages are made resident before it is queued ([`Inner::ensure`]). Its callers
//! have just read the session's n-gram context back from the device, which waits for the work
//! queued before: no earlier lookup still reads the cache, so any slot the current lookup does not
//! need may be reused. A verify window's missing pages are read while the device runs the layer
//! before the PLE block: [`Inner::begin`] starts the reads, [`Inner::finish`] waits for them and
//! maps the pages, just before the lookup is queued.
//!
//! A prompt is known ahead. When a request is admitted its pages are read by a prefetch thread
//! while the vision tower runs ([`Inner::prefetch`]), and a long prompt's next chunk once the
//! current chunk's pages are resident ([`Inner::hint`]). Every `ensure` follows a read-back that
//! waits for the device, so the lookups that may be queued at any moment were all prepared by the
//! latest `ensure` or later: the prefetch evicts no page needed since then.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{fence, AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use velox_core::backend::{ple_head_index, PleEmbedShape};
use velox_core::{Error, Result};
use velox_weights::FileEntry;

/// Page cache size when the server sets none ([`PleTierOptions::cache_mib`]).
pub const DEFAULT_CACHE_MIB: usize = 2048;
/// The smallest cache: one prefill chunk (up to 8448 tokens, 16 pages each) must fit.
pub const MIN_CACHE_MIB: usize = 1024;
const PAGE: usize = PleEmbedShape::PAGE;
/// Seconds between profile writes and between cache statistics lines.
const SAVE_SECS: u64 = 300;
const LOG_SECS: u64 = 60;
/// Reader threads for missing pages and the preload (`VELOX_PLE_READERS` overrides): a step's
/// misses are random 4 KiB reads, and an NVMe drive needs many in flight to be fast.
const READERS: usize = 64;
const PROFILE_MAGIC: &[u8; 8] = b"VXPLEPG1";
/// Pages a prefetch reads per hold of the cache's lock (other lookups wait meanwhile).
const PREFETCH_BATCH: usize = 2048;

/// How the n-gram table is held: set by the server before loading ([`set_ple_tier_options`]).
#[derive(Clone, Debug)]
pub struct PleTierOptions {
    /// Page cache size in MiB; 0, or at least the table: the whole table in system RAM.
    pub cache_mib: usize,
    /// The resident pages, most recently used first: loaded into the cache at start (when the
    /// file exists and matches the table) and rewritten every few minutes.
    pub profile: Option<PathBuf>,
}

impl Default for PleTierOptions {
    fn default() -> Self {
        PleTierOptions {
            cache_mib: DEFAULT_CACHE_MIB,
            profile: None,
        }
    }
}

static OPTIONS: Mutex<Option<PleTierOptions>> = Mutex::new(None);

/// Sets how the next Qwen4 loads hold their n-gram table.
pub fn set_ple_tier_options(o: PleTierOptions) {
    *OPTIONS.lock().unwrap_or_else(|e| e.into_inner()) = Some(o);
}

/// The options set by [`set_ple_tier_options`] (else the defaults); `VELOX_PLE_CACHE_MIB`
/// overrides the size.
pub(crate) fn ple_tier_options() -> PleTierOptions {
    let mut o = OPTIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_default();
    if let Some(v) = std::env::var("VELOX_PLE_CACHE_MIB")
        .ok()
        .and_then(|v| v.trim().parse().ok())
    {
        o.cache_mib = v;
    }
    o
}

/// `ple_embed`'s hash (see [`PleEmbedShape`]) on the host.
#[derive(Clone, Debug)]
pub(crate) struct PleHash {
    pub m: [u64; 3],
    pub vocab: Vec<u64>,
    pub offset: Vec<u64>,
    pub heads_per_ngram: usize,
    pub eos: u32,
    pub rows: u64,
}

impl PleHash {
    /// Table rows of tokens `2..` of `seq` (the n-gram context, then the lookup's ids), in the
    /// order `ple_embed` reads them; rows past the table are left out.
    pub fn rows(&self, seq: &[u32], out: &mut Vec<u64>) {
        let eos = u64::from(self.eos);
        let heads = 2 * self.heads_per_ngram;
        for i in 2..seq.len() {
            let (x, p, o) = (
                u64::from(seq[i]),
                u64::from(seq[i - 1]),
                u64::from(seq[i - 2]),
            );
            let o = if p == eos { eos } else { o };
            let u2 = x.wrapping_mul(self.m[0]) ^ p.wrapping_mul(self.m[1]);
            let u3 = u2 ^ o.wrapping_mul(self.m[2]);
            for h in 0..heads {
                let u = if h < self.heads_per_ngram { u2 } else { u3 };
                let r = self.offset[h].wrapping_add(ple_head_index(u, self.vocab[h]));
                if r < self.rows {
                    out.push(r);
                }
            }
        }
    }
}

/// Where the table's pages are: the artifact's files and each shard's first byte in its logical
/// payload.
pub(crate) struct PleSource {
    pub files: Vec<FileEntry>,
    pub shard_offsets: Vec<u64>,
    pub shard_rows: usize,
    pub rows_per_page: usize,
}

struct SrcFile {
    entry: FileEntry,
    buffered: File,
    /// Opened with O_DIRECT (reads bypass the page cache, so the table never fills system RAM
    /// behind the cache); `None` where the system or the file system refuses it.
    direct: Option<File>,
}

/// O_DIRECT, where it exists.
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
const O_DIRECT: Option<i32> = Some(0o200000);
#[cfg(all(
    target_os = "linux",
    not(any(target_arch = "aarch64", target_arch = "arm"))
))]
const O_DIRECT: Option<i32> = Some(0o40000);
#[cfg(not(target_os = "linux"))]
const O_DIRECT: Option<i32> = None;

fn open_direct(path: &Path) -> Option<File> {
    let flag = O_DIRECT?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(flag)
            .open(path)
            .ok()
    }
    #[cfg(not(unix))]
    {
        let _ = (flag, path);
        None
    }
}

/// Reads into `buf` at `pos`; returns the bytes read (fewer at the end of the file).
fn read_at(f: &File, buf: &mut [u8], pos: u64) -> std::io::Result<usize> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        f.read_at(buf, pos)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        f.seek_read(buf, pos)
    }
}

/// A 4096-aligned scratch buffer for O_DIRECT reads.
struct Bounce {
    raw: Vec<u8>,
}

impl Bounce {
    const BYTES: usize = 3 * PAGE;

    fn new() -> Self {
        Bounce {
            raw: vec![0; Self::BYTES + PAGE],
        }
    }

    fn get(&mut self) -> &mut [u8] {
        let shift = (PAGE - self.raw.as_ptr() as usize % PAGE) % PAGE;
        &mut self.raw[shift..shift + Self::BYTES]
    }
}

struct Files {
    files: Vec<SrcFile>,
    shard_offsets: Vec<u64>,
    pages_per_shard: usize,
    /// Set once a direct read failed: every later read goes through the page cache.
    no_direct: AtomicBool,
    /// Reads go through the system's page cache on purpose (`VELOX_PLE_PAGE_CACHE=1`): the RAM
    /// nothing else uses then holds more of the table, and the system takes it back when needed.
    page_cache: bool,
}

impl Files {
    fn open(src: PleSource) -> Result<Self> {
        let mut files = Vec::with_capacity(src.files.len());
        for entry in src.files {
            let buffered = File::open(&entry.path)
                .map_err(|e| Error::Config(format!("PLE table {}: {e}", entry.path.display())))?;
            let direct = open_direct(&entry.path);
            files.push(SrcFile {
                entry,
                buffered,
                direct,
            });
        }
        Ok(Files {
            files,
            shard_offsets: src.shard_offsets,
            pages_per_shard: src.shard_rows.div_ceil(src.rows_per_page),
            no_direct: AtomicBool::new(false),
            page_cache: false,
        })
    }

    /// Turns to reads through the system's page cache, without its read-ahead (the pages of a
    /// lookup are random).
    #[cfg(target_os = "linux")]
    fn through_page_cache(&mut self) {
        use std::os::fd::AsRawFd;
        self.page_cache = true;
        self.no_direct.store(true, Ordering::Relaxed);
        for f in &self.files {
            // SAFETY: a hint about an open file.
            unsafe { libc::posix_fadvise(f.buffered.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
        }
    }

    /// Table page `page` into `dst` if the system has it in its page cache.
    #[cfg(target_os = "linux")]
    fn read_cached(&self, page: usize, dst: &mut [u8]) -> bool {
        use std::os::fd::AsRawFd;
        let (s, p) = (page / self.pages_per_shard, page % self.pages_per_shard);
        let off = self.shard_offsets[s] + (p * PAGE) as u64;
        let Some(f) = self.files.iter().find(|f| {
            off >= f.entry.logical_start
                && off + PAGE as u64 <= f.entry.logical_start + f.entry.payload_bytes
        }) else {
            return false;
        };
        let pos = f.entry.payload_start + (off - f.entry.logical_start);
        let iov = libc::iovec {
            iov_base: dst.as_mut_ptr().cast(),
            iov_len: PAGE,
        };
        // SAFETY: `iov` covers `dst[..PAGE]`.
        let n = unsafe {
            libc::preadv2(f.buffered.as_raw_fd(), &iov, 1, pos as libc::off_t, libc::RWF_NOWAIT)
        };
        n == PAGE as isize
    }

    /// Reads the table once in order, so that the page cache holds it.
    fn warm(&self) {
        let t0 = Instant::now();
        let mut buf = vec![0u8; 4 << 20];
        let mut total = 0u64;
        for &shard in &self.shard_offsets {
            let end = shard + (self.pages_per_shard * PAGE) as u64;
            for f in &self.files {
                let first = f.entry.logical_start;
                let (mut at, to) = (shard.max(first), end.min(first + f.entry.payload_bytes));
                // A handle of its own: the lookups' one is set to random reads.
                let Ok(file) = File::open(&f.entry.path) else {
                    return;
                };
                while at < to {
                    let n = buf.len().min((to - at) as usize);
                    match read_at(&file, &mut buf[..n], f.entry.payload_start + (at - first)) {
                        Ok(n) if n > 0 => {
                            at += n as u64;
                            total += n as u64;
                        }
                        _ => return,
                    }
                }
            }
        }
        eprintln!(
            "ple cache: {:.1} GB of the table read into the page cache in {:.1} s",
            total as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );
    }

    /// Table page `page` (shard-major) into `dst` (4096 bytes).
    fn read_page(&self, page: usize, dst: &mut [u8], bounce: &mut Bounce) -> Result<()> {
        let (s, p) = (page / self.pages_per_shard, page % self.pages_per_shard);
        let mut off = self.shard_offsets[s] + (p * PAGE) as u64;
        let mut done = 0;
        while done < PAGE {
            let f = self
                .files
                .iter()
                .find(|f| {
                    off >= f.entry.logical_start
                        && off < f.entry.logical_start + f.entry.payload_bytes
                })
                .ok_or_else(|| Error::Config(format!("PLE page {page}: byte {off} in no file")))?;
            let n =
                (PAGE - done).min((f.entry.logical_start + f.entry.payload_bytes - off) as usize);
            let pos = f.entry.payload_start + (off - f.entry.logical_start);
            self.read_file(f, pos, &mut dst[done..done + n], bounce)?;
            done += n;
            off += n as u64;
        }
        Ok(())
    }

    fn read_file(&self, f: &SrcFile, pos: u64, dst: &mut [u8], bounce: &mut Bounce) -> Result<()> {
        let fail =
            |e: std::io::Error| Error::Config(format!("PLE table {}: {e}", f.entry.path.display()));
        if let (Some(direct), false) = (&f.direct, self.no_direct.load(Ordering::Relaxed)) {
            let start = pos & !(PAGE as u64 - 1);
            let len = ((pos + dst.len() as u64).next_multiple_of(PAGE as u64) - start) as usize;
            let buf = &mut bounce.get()[..len];
            let mut got = 0;
            let ok = loop {
                match read_at(direct, &mut buf[got..], start + got as u64) {
                    Ok(0) => break got >= (pos - start) as usize + dst.len(),
                    Ok(n) => {
                        got += n;
                        if got == len {
                            break true;
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(e) => {
                        eprintln!(
                            "ple cache: direct reads failed ({e}); reading through the page cache"
                        );
                        self.no_direct.store(true, Ordering::Relaxed);
                        break false;
                    }
                }
            };
            if ok {
                let a = (pos - start) as usize;
                dst.copy_from_slice(&buf[a..a + dst.len()]);
                return Ok(());
            }
            if !self.no_direct.load(Ordering::Relaxed) {
                return Err(fail(std::io::ErrorKind::UnexpectedEof.into()));
            }
        }
        let mut got = 0;
        while got < dst.len() {
            match read_at(&f.buffered, &mut dst[got..], pos + got as u64) {
                Ok(0) => return Err(fail(std::io::ErrorKind::UnexpectedEof.into())),
                Ok(n) => got += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(fail(e)),
            }
        }
        Ok(())
    }
}

/// Persistent reader threads. A job's pages are claimed from a shared counter, so a step's few
/// misses are all in flight at once and a large batch keeps every thread busy. The caller goes on
/// after [`Readers::start`] and reads what is left in [`Readers::finish`].
struct Readers {
    shared: Arc<Shared>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

struct Shared {
    job: Mutex<JobState>,
    wake: Condvar,
    idle: Condvar,
    next: AtomicUsize,
}

#[derive(Default)]
struct JobState {
    /// Bumped for each job; a reader joins a job once.
    generation: u64,
    task: Option<Task>,
    /// Readers working on `task`.
    active: usize,
    error: Option<Error>,
    quit: bool,
}

/// One job: `len` `(page, slot)` pairs at `assign`, read into `cache`'s slots from `files`.
#[derive(Clone, Copy)]
struct Task {
    assign: *const (usize, usize),
    len: usize,
    cache: SlotPtr,
    files: *const Files,
}
// SAFETY: what the pointers address stays alive until every reader has left the job (see
// `Readers::start`), and each slot is written by the one reader that claimed its pair.
unsafe impl Send for Task {}

impl Task {
    /// Claims and reads pairs until none is left; the first error stops the job.
    fn work(&self, shared: &Shared, bounce: &mut Bounce) {
        loop {
            let i = shared.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.len {
                return;
            }
            // SAFETY: see `Task`; i < len.
            let (page, slot) = unsafe { *self.assign.add(i) };
            let r = unsafe { (*self.files).read_page(page, self.cache.slot(slot), bounce) };
            if let Err(e) = r {
                shared.next.store(self.len, Ordering::Relaxed);
                let mut j = shared.job.lock().unwrap_or_else(|e| e.into_inner());
                j.error.get_or_insert(e);
                return;
            }
        }
    }
}

impl Readers {
    fn new(threads: usize) -> Self {
        let shared = Arc::new(Shared {
            job: Mutex::new(JobState::default()),
            wake: Condvar::new(),
            idle: Condvar::new(),
            next: AtomicUsize::new(0),
        });
        let handles = (0..threads)
            .filter_map(|i| {
                let sh = shared.clone();
                std::thread::Builder::new()
                    .name(format!("ple-read-{i}"))
                    .stack_size(256 << 10)
                    .spawn(move || Self::reader(&sh))
                    .ok()
            })
            .collect();
        Readers { shared, handles }
    }

    fn reader(sh: &Shared) {
        let mut bounce = Bounce::new();
        let mut seen = 0;
        loop {
            let task = {
                let mut j = sh.job.lock().unwrap_or_else(|e| e.into_inner());
                while j.generation == seen && !j.quit {
                    j = sh.wake.wait(j).unwrap_or_else(|e| e.into_inner());
                }
                if j.quit {
                    return;
                }
                seen = j.generation;
                match j.task {
                    Some(t) => {
                        j.active += 1;
                        t
                    }
                    None => continue,
                }
            };
            task.work(sh, &mut bounce);
            let mut j = sh.job.lock().unwrap_or_else(|e| e.into_inner());
            j.active -= 1;
            if j.active == 0 {
                sh.idle.notify_all();
            }
        }
    }

    /// Starts reading each `(page, slot)` of `assign` into `cache`.
    ///
    /// # Safety
    /// Until [`Self::finish`] returns: `assign`'s elements, `files` and the cache stay where they
    /// are, no one else touches the slots, and no other job starts.
    unsafe fn start(&self, files: &Files, cache: SlotPtr, assign: &[(usize, usize)]) {
        let task = Task {
            assign: assign.as_ptr(),
            len: assign.len(),
            cache,
            files,
        };
        let sh = &*self.shared;
        let mut j = sh.job.lock().unwrap_or_else(|e| e.into_inner());
        sh.next.store(0, Ordering::Relaxed);
        j.task = Some(task);
        j.generation += 1;
        drop(j);
        for _ in 0..assign.len().min(self.handles.len()) {
            sh.wake.notify_one();
        }
    }

    /// Reads what no thread has claimed of the job started last, and returns once all its pages
    /// are read (or the first error, once no reader still writes a slot).
    fn finish(&self, bounce: &mut Bounce) -> Result<()> {
        let sh = &*self.shared;
        let Some(task) = sh.job.lock().unwrap_or_else(|e| e.into_inner()).task else {
            return Ok(());
        };
        task.work(sh, bounce);
        let mut j = sh.job.lock().unwrap_or_else(|e| e.into_inner());
        // Every pair is claimed; a reader that joins now finds no task.
        j.task = None;
        while j.active > 0 {
            j = sh.idle.wait(j).unwrap_or_else(|e| e.into_inner());
        }
        match j.error.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

impl Drop for Readers {
    fn drop(&mut self) {
        self.shared
            .job
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .quit = true;
        self.shared.wake.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[derive(Default)]
struct Stats {
    pages: u64,
    misses: u64,
    steps: u64,
    /// From the start of the lookups' reads until their pages were mapped, and the part of it the
    /// caller waited.
    read: Duration,
    waited: Duration,
    /// Pages the readers read (the others were in the system's page cache).
    disk: u64,
    prefetched: u64,
    prefetch_read: Duration,
}

struct Pending {
    /// Every `(page, slot)` to map, and those the readers read.
    assign: Vec<(usize, usize)>,
    reading: Vec<(usize, usize)>,
    began: Instant,
}

struct State {
    /// The table page each slot holds ([`PleEmbedShape::ABSENT`]: free).
    page_of_slot: Vec<u32>,
    /// The `ensure` call that last needed each slot's page, and the CLOCK reference bits.
    last: Vec<u64>,
    referenced: Vec<bool>,
    hand: usize,
    epoch: u64,
    /// The first `ensure` whose lookup the device may still run: its pages and later ones' stay.
    running: u64,
    /// The pages being read and when that began ([`Inner::begin`]): their slots are taken, the map
    /// does not show them yet. Whoever needs the cache next maps them first ([`Inner::settle`]).
    pending: Option<Pending>,
    /// What went wrong when another caller than [`Inner::finish`] settled them.
    failed: Option<Error>,
    stats: Stats,
    logged: Instant,
    saved: Instant,
}

impl State {
    /// A slot to load into: a free one, else the CLOCK victim among slots not needed since the
    /// `ensure` call `protect_from` (the current call, or every lookup a prefetch may overlap).
    fn victim(&mut self, protect_from: u64) -> Option<usize> {
        let n = self.page_of_slot.len();
        for _ in 0..2 * n + 1 {
            let s = self.hand;
            self.hand = (self.hand + 1) % n;
            if self.page_of_slot[s] == PleEmbedShape::ABSENT {
                return Some(s);
            }
            if self.last[s] >= protect_from {
                continue;
            }
            if std::mem::replace(&mut self.referenced[s], false) {
                continue;
            }
            return Some(s);
        }
        None
    }
}

/// The n-gram table's page cache (see the module docs), and its prefetch thread.
pub struct PleTier {
    inner: Arc<Inner>,
    prefetcher: Option<std::thread::JoinHandle<()>>,
}

impl std::ops::Deref for PleTier {
    type Target = Inner;
    fn deref(&self) -> &Inner {
        &self.inner
    }
}

impl Drop for PleTier {
    fn drop(&mut self) {
        self.inner
            .prefetch
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .quit = true;
        self.inner.prefetch_cv.notify_all();
        if let Some(h) = self.prefetcher.take() {
            let _ = h.join();
        }
        // No reader may write the cache once its owner drops it.
        let mut st = self.inner.st.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.inner.settle(&mut st);
    }
}

/// The next chunk's ids for the prefetch thread, and from which `ensure` call it protects pages.
#[derive(Default)]
struct Prefetch {
    job: Option<(Vec<u32>, u64)>,
    quit: bool,
}

/// The cache proper.
pub struct Inner {
    /// The page map and slot 0 of the pinned buffer the device reads (`PleTable::table`).
    map: *mut u32,
    cache: *mut u8,
    pub page_map_bytes: usize,
    pub cache_pages: usize,
    table_pages: usize,
    shard_rows: u64,
    rows_per_page: usize,
    hash: PleHash,
    files: Files,
    profile: Option<PathBuf>,
    /// Identifies the table in the profile (the artifact id).
    id: [u8; 16],
    st: Mutex<State>,
    readers: Readers,
    /// The calling thread's scratch for direct reads (used under `st`'s lock).
    bounce: Mutex<Bounce>,
    /// Reads run beside the device's work ([`Self::begin`]).
    beside: bool,
    /// The next prompt chunk (n-gram context first), handed to the prefetch thread by the next
    /// `ensure`.
    hint: Mutex<Option<Vec<u32>>>,
    prefetch: Mutex<Prefetch>,
    prefetch_cv: Condvar,
    /// [`State::running`] after the latest `ensure`.
    ensured: AtomicU64,
}

// SAFETY: the raw pointers address the pinned buffer the owning `PleTable` keeps alive for the
// tier's lifetime; every write through them happens under `st`'s lock.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

/// A slot's bytes, handed to one reader thread at a time.
#[derive(Clone, Copy)]
struct SlotPtr(*mut u8);
// SAFETY: each reader writes only the distinct slots it was handed.
unsafe impl Send for SlotPtr {}
unsafe impl Sync for SlotPtr {}

impl SlotPtr {
    /// Slot `slot`'s 4096 bytes.
    ///
    /// # Safety
    /// `slot` is below the cache's slot count and no one else touches that slot meanwhile.
    unsafe fn slot<'a>(self, slot: usize) -> &'a mut [u8] {
        std::slice::from_raw_parts_mut(self.0.add(slot * PAGE), PAGE)
    }
}

impl PleTier {
    /// A cache over `bytes` (see [`Inner::new`]) with its prefetch thread.
    ///
    /// # Safety
    /// As [`Inner::new`].
    pub(crate) unsafe fn new(
        bytes: &mut [u8],
        shape: &PleEmbedShape,
        hash: PleHash,
        src: PleSource,
        profile: Option<PathBuf>,
        id: [u8; 16],
    ) -> Result<Self> {
        let inner = Arc::new(Inner::new(bytes, shape, hash, src, profile, id)?);
        if inner.files.page_cache {
            // After the first lookup: loading the rest of the model would push the pages out.
            let warmer = Arc::downgrade(&inner);
            let _ = std::thread::Builder::new().name("ple-warm".into()).spawn(move || loop {
                std::thread::sleep(Duration::from_secs(1));
                let Some(tier) = warmer.upgrade() else {
                    return;
                };
                if tier.ensured.load(Ordering::SeqCst) > 0 {
                    return tier.files.warm();
                }
            });
        }
        let worker = inner.clone();
        let prefetcher = std::thread::Builder::new()
            .name("ple-prefetch".into())
            .spawn(move || worker.prefetcher())
            .map_err(|e| Error::Backend(format!("PLE prefetch thread: {e}")))?;
        Ok(PleTier {
            inner,
            prefetcher: Some(prefetcher),
        })
    }
}

impl Inner {
    /// A cache over `bytes` (the pinned buffer: `page_map_bytes` of map, then `cache_pages`
    /// slots); fills the map with [`PleEmbedShape::ABSENT`] and preloads the profile's pages.
    ///
    /// # Safety
    /// `bytes` must stay valid (and not move) for the tier's lifetime, and only the tier may
    /// write it.
    unsafe fn new(
        bytes: &mut [u8],
        shape: &PleEmbedShape,
        hash: PleHash,
        src: PleSource,
        profile: Option<PathBuf>,
        id: [u8; 16],
    ) -> Result<Self> {
        let (map_bytes, cache_pages) = (shape.page_map_bytes, shape.cache_pages);
        if bytes.len() < map_bytes + cache_pages * PAGE || (bytes.as_ptr() as usize) % 4 != 0 {
            return Err(Error::Shape(
                "PLE cache buffer too small or misaligned".into(),
            ));
        }
        bytes[..map_bytes].fill(0xff);
        let (shard_rows, rows_per_page) = (src.shard_rows as u64, src.rows_per_page);
        #[allow(unused_mut)]
        let mut files = Files::open(src)?;
        #[cfg(target_os = "linux")]
        if std::env::var("VELOX_PLE_PAGE_CACHE").is_ok_and(|v| v.trim() == "1") {
            files.through_page_cache();
        }
        let tier = Inner {
            map: bytes.as_mut_ptr().cast(),
            cache: bytes.as_mut_ptr().add(map_bytes),
            page_map_bytes: map_bytes,
            cache_pages,
            table_pages: shape.table_pages(),
            shard_rows,
            rows_per_page,
            hash,
            files,
            profile,
            id,
            readers: Readers::new(
                std::env::var("VELOX_PLE_READERS")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(READERS),
            ),
            bounce: Mutex::new(Bounce::new()),
            beside: std::env::var("VELOX_PLE_BESIDE").map_or(true, |v| v.trim() != "0"),
            hint: Mutex::new(None),
            prefetch: Mutex::new(Prefetch::default()),
            prefetch_cv: Condvar::new(),
            ensured: AtomicU64::new(0),
            st: Mutex::new(State {
                page_of_slot: vec![PleEmbedShape::ABSENT; cache_pages],
                last: vec![0; cache_pages],
                referenced: vec![false; cache_pages],
                hand: 0,
                epoch: 0,
                running: 0,
                pending: None,
                failed: None,
                stats: Stats::default(),
                logged: Instant::now(),
                saved: Instant::now(),
            }),
        };
        tier.preload()?;
        Ok(tier)
    }

    fn map_get(&self, page: usize) -> u32 {
        // SAFETY: page < table_pages, inside the map; device reads never write it.
        unsafe { self.map.add(page).read_volatile() }
    }

    fn map_set(&self, page: usize, slot: u32) {
        // SAFETY: as above; the caller holds the state lock.
        unsafe { self.map.add(page).write_volatile(slot) }
    }

    /// The table page (shard-major) holding row `r`.
    fn page_of_row(&self, r: u64) -> usize {
        let (s, l) = (
            (r / self.shard_rows) as usize,
            (r % self.shard_rows) as usize,
        );
        s * self.files.pages_per_shard + l / self.rows_per_page
    }

    /// The distinct pages `ple_embed` reads for tokens `2..` of `seq`, ascending.
    fn pages_of(&self, seq: &[u32]) -> Vec<usize> {
        let mut rows =
            Vec::with_capacity(seq.len().saturating_sub(2) * 2 * self.hash.heads_per_ngram);
        self.hash.rows(seq, &mut rows);
        let mut pages: Vec<usize> = rows.iter().map(|&r| self.page_of_row(r)).collect();
        pages.sort_unstable();
        pages.dedup();
        pages
    }

    /// Makes every page `ple_embed` reads for tokens `2..` of `seq` (the n-gram context, then the
    /// lookup's ids) resident. No lookup queued before may still be running on the device. Then
    /// hands a pending [`Self::hint`] to the prefetch thread.
    pub fn ensure(&self, seq: &[u32]) -> Result<()> {
        self.begin(seq)?;
        self.finish()
    }

    /// The first half of [`Self::ensure`]: starts reading the missing pages. The lookup may be
    /// queued once [`Self::finish`] returns; work that reads no table page may run meanwhile.
    pub fn begin(&self, seq: &[u32]) -> Result<()> {
        let pages = self.pages_of(seq);
        if pages.len() > self.cache_pages {
            return Err(Error::Config(format!(
                "PLE cache of {} pages is too small for a lookup of {} pages (raise --ple-cache-mib)",
                self.cache_pages,
                pages.len()
            )));
        }
        let mut st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        // Pages of a lookup that was never queued (its step failed in between).
        self.settle_earlier(&mut st);
        st.failed = None;
        st.running = st.epoch + 1;
        self.ensure_pages(&mut st, &pages)?;
        if !self.beside {
            self.settle_earlier(&mut st);
        }
        Ok(())
    }

    /// Waits for the reads of the latest [`Self::begin`] and maps their pages.
    pub fn finish(&self) -> Result<()> {
        let mut st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        self.settle_earlier(&mut st);
        match st.failed.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// [`Self::settle`], an error kept for [`Self::finish`].
    fn settle_earlier(&self, st: &mut State) {
        let t0 = Instant::now();
        let Some(began) = st.pending.as_ref().map(|p| p.began) else {
            return;
        };
        if let Err(e) = self.settle(st) {
            st.failed.get_or_insert(e);
        }
        st.stats.read += began.elapsed();
        st.stats.waited += t0.elapsed();
    }

    /// [`Self::ensure`] while lookups queued before may still run: true when every page was
    /// resident (nothing is evicted, and those lookups' pages stay protected until an `ensure`).
    /// False: nothing changed; the caller waits for the device, then calls `ensure`.
    pub fn ensure_running(&self, seq: &[u32]) -> Result<bool> {
        let pages = self.pages_of(seq);
        let mut st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        self.settle_earlier(&mut st);
        if pages.iter().any(|&p| self.map_get(p) == PleEmbedShape::ABSENT) {
            return Ok(false);
        }
        self.ensure_pages(&mut st, &pages)?;
        Ok(true)
    }

    fn ensure_pages(&self, st: &mut State, pages: &[usize]) -> Result<()> {
        st.epoch += 1;
        let (epoch, running) = (st.epoch, st.running);
        let n = self.start(st, pages, epoch, running, true)?;
        self.ensured.store(running, Ordering::SeqCst);
        st.stats.pages += pages.len() as u64;
        st.stats.steps += 1;
        if n > 0 {
            st.stats.misses += n as u64;
        }
        if let Some(next) = self.hint.lock().unwrap_or_else(|e| e.into_inner()).take() {
            self.prefetch.lock().unwrap_or_else(|e| e.into_inner()).job = Some((next, running));
            self.prefetch_cv.notify_one();
        }
        self.housekeeping(st);
        Ok(())
    }

    /// The next prompt chunk's ids, after its two tokens of n-gram context: the next `ensure`
    /// (this chunk's) starts reading its pages in the background.
    pub fn hint(&self, seq: &[u32]) {
        if seq.len() > 2 {
            *self.hint.lock().unwrap_or_else(|e| e.into_inner()) = Some(seq.to_vec());
        }
    }

    /// Starts reading the pages of `seq` (a prompt past its restored state: two tokens of n-gram
    /// context, then the ids to feed) in the background, as many as fit in half the cache.
    pub fn prefetch(&self, seq: &[u32]) {
        if seq.len() > 2 {
            let from = self.ensured.load(Ordering::SeqCst);
            self.prefetch.lock().unwrap_or_else(|e| e.into_inner()).job =
                Some((seq.to_vec(), from));
            self.prefetch_cv.notify_one();
        }
    }

    /// The prefetch thread: reads each job's missing pages, a batch per lock, into slots no
    /// lookup since the job's `ensure` needed.
    fn prefetcher(&self) {
        loop {
            let (seq, protect_from) = {
                let mut p = self.prefetch.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if p.quit {
                        return;
                    }
                    if let Some(job) = p.job.take() {
                        break job;
                    }
                    p = self.prefetch_cv.wait(p).unwrap_or_else(|e| e.into_inner());
                }
            };
            // At most half the cache: the rest holds what runs meanwhile.
            let per_token = 2 * self.hash.heads_per_ngram;
            let keep = 2 + self.cache_pages / 2 / per_token;
            let pages = self.pages_of(&seq[..seq.len().min(keep)]);
            for batch in pages.chunks(PREFETCH_BATCH) {
                // A newer job replaces this one.
                if self
                    .prefetch
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .job
                    .is_some()
                {
                    break;
                }
                let mut st = self.st.lock().unwrap_or_else(|e| e.into_inner());
                self.settle_earlier(&mut st);
                st.epoch += 1;
                let epoch = st.epoch;
                let t0 = Instant::now();
                match self.fill(&mut st, batch, epoch, protect_from, false) {
                    Ok(n) => {
                        st.stats.prefetched += n as u64;
                        st.stats.prefetch_read += t0.elapsed();
                    }
                    Err(e) => {
                        eprintln!("ple cache: prefetch: {e}");
                        break;
                    }
                }
            }
        }
    }

    /// Makes `pages` resident, marking them needed by call `epoch`; evicts only pages not needed
    /// since call `protect_from`. When no slot is left: an error if `strict`, else the pages that
    /// fit. Returns the pages read.
    fn fill(
        &self,
        st: &mut State,
        pages: &[usize],
        epoch: u64,
        protect_from: u64,
        strict: bool,
    ) -> Result<usize> {
        let n = self.start(st, pages, epoch, protect_from, strict)?;
        self.settle(st)?;
        Ok(n)
    }

    /// The first half of [`Self::fill`]: gives the missing pages their slots and starts reading
    /// them; [`Self::settle`] maps them. No other pages may be pending.
    fn start(
        &self,
        st: &mut State,
        pages: &[usize],
        epoch: u64,
        protect_from: u64,
        strict: bool,
    ) -> Result<usize> {
        debug_assert!(st.pending.is_none());
        let mut missing = Vec::new();
        for &p in pages {
            let slot = self.map_get(p);
            if slot == PleEmbedShape::ABSENT {
                missing.push(p);
            } else {
                st.last[slot as usize] = epoch;
                st.referenced[slot as usize] = true;
            }
        }
        if missing.is_empty() {
            return Ok(0);
        }
        let mut assign = Vec::with_capacity(missing.len());
        for &p in &missing {
            let Some(slot) = st.victim(protect_from) else {
                if strict {
                    for &(_, slot) in &assign {
                        st.page_of_slot[slot] = PleEmbedShape::ABSENT;
                    }
                    return Err(Error::Config(
                        "PLE cache: no slot outside the current lookup".into(),
                    ));
                }
                break;
            };
            let old = st.page_of_slot[slot];
            if old != PleEmbedShape::ABSENT {
                self.map_set(old as usize, PleEmbedShape::ABSENT);
            }
            st.page_of_slot[slot] = p as u32;
            st.last[slot] = epoch;
            st.referenced[slot] = true;
            assign.push((p, slot));
        }
        let n = assign.len();
        // SAFETY: distinct slots below `cache_pages` that no queued lookup reads (see `ensure`);
        // `st` keeps `assign` until `settle` has waited for the readers, and the tier's drop
        // settles before the cache goes.
        let began = Instant::now();
        let mut reading = assign.clone();
        #[cfg(target_os = "linux")]
        if self.files.page_cache {
            // SAFETY: as below.
            reading.retain(|&(p, slot)| !self.files.read_cached(p, unsafe { SlotPtr(self.cache).slot(slot) }));
        }
        if !reading.is_empty() {
            unsafe { self.readers.start(&self.files, SlotPtr(self.cache), &reading) };
        }
        st.stats.disk += reading.len() as u64;
        st.pending = Some(Pending { assign, reading, began });
        Ok(n)
    }

    /// Waits for the pending pages' reads and maps them; after an error their slots are free.
    fn settle(&self, st: &mut State) -> Result<()> {
        if st.pending.is_none() {
            return Ok(());
        }
        let r = self.readers.finish(&mut self.bounce.lock().unwrap_or_else(|e| e.into_inner()));
        let Pending { assign, reading, .. } = st.pending.take().expect("checked above");
        drop(reading);
        if let Err(e) = r {
            // The slots hold nothing valid: free them.
            for &(_, slot) in &assign {
                st.page_of_slot[slot] = PleEmbedShape::ABSENT;
            }
            return Err(e);
        }
        // The pages' bytes before their map entries, both before the lookup is queued.
        fence(Ordering::SeqCst);
        for &(p, slot) in &assign {
            self.map_set(p, slot as u32);
        }
        fence(Ordering::SeqCst);
        Ok(())
    }

    /// Logs the cache's statistics and writes the profile when they are due.
    fn housekeeping(&self, st: &mut State) {
        if st.logged.elapsed() >= Duration::from_secs(LOG_SECS) && st.stats.steps > 0 {
            let s = std::mem::take(&mut st.stats);
            let resident = st
                .page_of_slot
                .iter()
                .filter(|&&p| p != PleEmbedShape::ABSENT)
                .count();
            eprintln!(
                "[ple-cache] {} lookups, {} pages: {:.2}% resident, {} read from disk in {:.1} ms (waited {:.1} ms, {} by the readers); {} prefetched in {:.1} ms; {resident} of {} slots used",
                s.steps,
                s.pages,
                100.0 * (s.pages - s.misses) as f64 / s.pages.max(1) as f64,
                s.misses,
                s.read.as_secs_f64() * 1e3,
                s.waited.as_secs_f64() * 1e3,
                s.disk,
                s.prefetched,
                s.prefetch_read.as_secs_f64() * 1e3,
                self.cache_pages
            );
            st.logged = Instant::now();
        }
        if self.profile.is_some() && st.saved.elapsed() >= Duration::from_secs(SAVE_SECS) {
            st.saved = Instant::now();
            if let Err(e) = self.save_profile(st) {
                eprintln!("ple cache: {e}");
            }
        }
    }

    /// Writes the resident pages, most recently used first, through a temporary file.
    fn save_profile(&self, st: &State) -> Result<()> {
        let Some(path) = &self.profile else {
            return Ok(());
        };
        let mut used: Vec<(u64, u32)> = st
            .page_of_slot
            .iter()
            .zip(&st.last)
            .filter(|(&p, _)| p != PleEmbedShape::ABSENT)
            .map(|(&p, &e)| (e, p))
            .collect();
        used.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let mut out = Vec::with_capacity(36 + 4 * used.len());
        out.extend_from_slice(PROFILE_MAGIC);
        out.extend_from_slice(&self.id);
        out.extend_from_slice(&(self.table_pages as u64).to_le_bytes());
        out.extend_from_slice(&(used.len() as u32).to_le_bytes());
        for (_, p) in &used {
            out.extend_from_slice(&p.to_le_bytes());
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, &out)
            .and_then(|()| std::fs::rename(&tmp, path))
            .map_err(|e| Error::Config(format!("PLE profile {}: {e}", path.display())))
    }

    /// Fills the cache with the profile's pages (most recently used first), if it has one that
    /// matches this table.
    fn preload(&self) -> Result<()> {
        let Some(path) = &self.profile else {
            return Ok(());
        };
        let raw = match std::fs::read(path) {
            Ok(r) => r,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                eprintln!(
                    "ple cache: no profile at {} yet; the cache fills as requests run",
                    path.display()
                );
                return Ok(());
            }
            Err(e) => {
                return Err(Error::Config(format!(
                    "PLE profile {}: {e}",
                    path.display()
                )))
            }
        };
        let header = 8 + 16 + 8 + 4;
        let ok = raw.len() >= header
            && &raw[..8] == PROFILE_MAGIC
            && raw[8..24] == self.id
            && u64::from_le_bytes(raw[24..32].try_into().expect("8 bytes"))
                == self.table_pages as u64;
        if !ok {
            eprintln!(
                "ple cache: profile {} is for another table; ignored",
                path.display()
            );
            return Ok(());
        }
        let n = u32::from_le_bytes(raw[32..36].try_into().expect("4 bytes")) as usize;
        let mut seen = std::collections::HashSet::new();
        let pages: Vec<usize> = raw[header..]
            .chunks_exact(4)
            .take(n)
            .map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes")) as usize)
            .filter(|&p| p < self.table_pages && seen.insert(p))
            .take(self.cache_pages)
            .collect();
        let t0 = Instant::now();
        let mut st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        let assign: Vec<(usize, usize)> = pages
            .iter()
            .enumerate()
            .map(|(slot, &p)| (p, slot))
            .collect();
        // SAFETY: distinct slots below cache_pages; no lookup runs yet, and `assign` outlives the
        // reads.
        unsafe { self.readers.start(&self.files, SlotPtr(self.cache), &assign) };
        self.readers.finish(&mut self.bounce.lock().unwrap_or_else(|e| e.into_inner()))?;
        fence(Ordering::SeqCst);
        // Most recently used first: the first slots get the CLOCK's next looks last.
        for &(p, slot) in &assign {
            st.page_of_slot[slot] = p as u32;
            self.map_set(p, slot as u32);
        }
        st.hand = assign.len() % self.cache_pages;
        fence(Ordering::SeqCst);
        eprintln!(
            "ple cache: {} pages ({:.2} GiB) preloaded from {} in {:.1} s",
            assign.len(),
            (assign.len() * PAGE) as f64 / (1u64 << 30) as f64,
            path.display(),
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// Writes the profile now (also every few minutes from [`Self::ensure`]).
    pub fn save(&self) -> Result<()> {
        let st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        self.save_profile(&st)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use velox_core::backend::{ple_hash_ctl, Backend};
    use velox_cpu::CpuBackend;

    /// xorshift64*: deterministic test data.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
    }

    /// A random NF4 table in the flat layout, its pages spread over three files behind headers
    /// (shard 1 crosses a file boundary), and the hash controls.
    struct Fixture {
        flat: Vec<u8>,
        shape: PleEmbedShape,
        lut: Vec<f32>,
        ctl: Vec<f32>,
        hash: PleHash,
        files: Vec<FileEntry>,
        spans: Vec<u64>,
        _dir: PathBuf,
    }

    fn fixture(rng: &mut Rng, tag: &str) -> Fixture {
        let (shards, shard_rows, row_dim, hpn) = (3usize, 30_000usize, 128usize, 8usize);
        let (row_bytes, rows_per_page) = PleEmbedShape::nf4_geometry(row_dim);
        let mut shape = PleEmbedShape {
            tokens: 1,
            heads_per_ngram: hpn,
            row_dim,
            eos: 5,
            shards,
            shard_rows,
            shard_stride: 0,
            rows_per_page,
            row_bytes,
            page_map_bytes: 0,
            cache_pages: 0,
        };
        let shard_bytes = shape.shard_page_bytes() + 4;
        shape.shard_stride = shard_bytes.next_multiple_of(PAGE);
        let mut flat: Vec<u8> = (0..shards * shape.shard_stride)
            .map(|_| rng.next() as u8)
            .collect();
        let mut lut = Vec::new();
        for sh in 0..shards {
            let d = 0.5f32 + (rng.next() % 1000) as f32 / 100.0;
            let at = sh * shape.shard_stride + shape.shard_page_bytes();
            flat[at..at + 4].copy_from_slice(&d.to_le_bytes());
            lut.extend(velox_core::format::nf4_lut(d).unwrap());
        }
        let rows = (shards * shard_rows) as u64;
        let heads = 2 * hpn as u64;
        let m = [rng.next() | 1, rng.next() | 1, rng.next() | 1];
        let vocab: Vec<u64> = (0..heads)
            .map(|_| 50 + rng.next() % (rows / heads - 50))
            .collect();
        let offset: Vec<u64> = (0..heads).map(|h| h * (rows / heads)).collect();
        let ctl = ple_hash_ctl(m, &vocab, &offset);
        // The logical payload: 512 bytes of other objects, then the shards at 256-aligned (not
        // 4096-aligned) offsets, cut into three files with headers of odd sizes.
        let base = 512u64;
        let spans: Vec<u64> = (0..shards as u64)
            .map(|i| base + i * (shard_bytes as u64).next_multiple_of(256))
            .collect();
        let end = spans[shards - 1] + shard_bytes as u64;
        let mut payload = vec![0u8; end as usize];
        for (sh, &off) in spans.iter().enumerate() {
            let src = &flat[sh * shape.shard_stride..sh * shape.shard_stride + shard_bytes];
            payload[off as usize..off as usize + shard_bytes].copy_from_slice(src);
        }
        let dir = std::env::temp_dir().join(format!("velox-ple-tier-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cuts = [0u64, spans[1] + 5000, spans[2] + 77, end];
        let mut files = Vec::new();
        for (i, w) in cuts.windows(2).enumerate() {
            let header = 100 + 4096 * i as u64;
            let path = dir.join(format!("part{i}"));
            let mut bytes = vec![0xabu8; header as usize];
            bytes.extend_from_slice(&payload[w[0] as usize..w[1] as usize]);
            std::fs::write(&path, bytes).unwrap();
            files.push(FileEntry {
                path,
                payload_start: header,
                payload_bytes: w[1] - w[0],
                logical_start: w[0],
            });
        }
        let hash = PleHash {
            m,
            vocab,
            offset,
            heads_per_ngram: hpn,
            eos: 5,
            rows,
        };
        Fixture {
            flat,
            shape,
            lut,
            ctl,
            hash,
            files,
            spans,
            _dir: dir,
        }
    }

    fn tier(
        f: &Fixture,
        buf: &mut [f32],
        cache_pages: usize,
        profile: Option<PathBuf>,
    ) -> (PleTier, PleEmbedShape) {
        let paged = PleEmbedShape {
            page_map_bytes: f.shape.page_map_bytes_for(),
            cache_pages,
            ..f.shape
        };
        // SAFETY: the test keeps `buf` alive and unmoved while the tier is used.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), buf.len() * 4) };
        let src = PleSource {
            files: f.files.clone(),
            shard_offsets: f.spans.clone(),
            shard_rows: f.shape.shard_rows,
            rows_per_page: f.shape.rows_per_page,
        };
        let t =
            unsafe { PleTier::new(bytes, &paged, f.hash.clone(), src, profile, [7; 16]) }.unwrap();
        (t, paged)
    }

    fn seq(rng: &mut Rng, n: usize, vocab: u64) -> Vec<u32> {
        (0..n)
            .map(|_| {
                let r = rng.next();
                if r % 11 == 0 {
                    5
                } else {
                    (r >> 8) as u32 % vocab as u32
                }
            })
            .collect()
    }

    /// Lookups through a cache far smaller than the table (constant eviction, pages crossing file
    /// boundaries) match the whole table bit for bit.
    fn lookups_match(
        f: &Fixture,
        t: &PleTier,
        paged: PleEmbedShape,
        buf: &[f32],
        rng: &mut Rng,
        rounds: usize,
        vocab: u64,
    ) {
        let b = CpuBackend;
        let flat_slots = velox_core::backend::bytes_slots(&f.flat);
        for round in 0..rounds {
            let n = 2 + 1 + (rng.next() % 12) as usize;
            let sq = seq(rng, n, vocab);
            // A next chunk for the prefetch thread, which then runs alongside the lookup below
            // and must not evict its pages.
            let nn = 2 + 1 + (rng.next() % 6) as usize;
            let next = seq(rng, nn, vocab);
            t.hint(&next);
            t.ensure(&sq).unwrap();
            let tokens = n - 2;
            let ids: Vec<f32> = sq[2..].iter().map(|&v| f32::from_bits(v)).collect();
            let hist: Vec<f32> = sq[..2].iter().map(|&v| f32::from_bits(v)).collect();
            let width = tokens * f.shape.width();
            let (mut want, mut got) = (vec![0.0; width], vec![0.0; width]);
            let (mut h1, mut h2) = (vec![0.0; 2], vec![0.0; 2]);
            let s_flat = PleEmbedShape { tokens, ..f.shape };
            let s_paged = PleEmbedShape { tokens, ..paged };
            b.ple_embed(
                &flat_slots,
                &f.lut,
                &f.ctl,
                &ids,
                0,
                &hist,
                &mut h1,
                &mut want,
                s_flat,
            )
            .unwrap();
            b.ple_embed(
                &buf.to_vec(),
                &f.lut,
                &f.ctl,
                &ids,
                0,
                &hist,
                &mut h2,
                &mut got,
                s_paged,
            )
            .unwrap();
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&want), "round {round}");
            assert_eq!(bits(&h1), bits(&h2));
        }
    }

    #[test]
    fn paged_lookups_match_the_whole_table_and_the_profile_preloads() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let f = fixture(&mut rng, "a");
        let (pages, cache) = (f.shape.table_pages(), 256);
        assert!(pages > 4 * cache);
        let len = (f.shape.page_map_bytes_for() + cache * PAGE) / 4;
        let profile = f._dir.join("profile.bin");
        let mut buf = vec![0f32; len];
        let (t, paged) = tier(&f, &mut buf, cache, Some(profile.clone()));
        // Few distinct ids: repeats hit, new n-grams evict.
        lookups_match(&f, &t, paged, &buf, &mut rng, 200, 300);
        t.save().unwrap();
        let resident = {
            let st = t.st.lock().unwrap();
            st.page_of_slot
                .iter()
                .filter(|&&p| p != PleEmbedShape::ABSENT)
                .count()
        };
        assert_eq!(resident, cache);
        drop(t);
        // A new cache preloads the profile: every slot filled, the map consistent with the slots.
        let mut buf2 = vec![0f32; len];
        let (t2, paged2) = tier(&f, &mut buf2, cache, Some(profile));
        {
            let st = t2.st.lock().unwrap();
            for (slot, &p) in st.page_of_slot.iter().enumerate() {
                assert_ne!(p, PleEmbedShape::ABSENT);
                assert_eq!(t2.map_get(p as usize), slot as u32);
            }
        }
        lookups_match(&f, &t2, paged2, &buf2, &mut rng, 50, 300);
        // A profile for another table is ignored.
        let mut buf3 = vec![0f32; len];
        let other = f._dir.join("other.bin");
        let mut raw = std::fs::read(f._dir.join("profile.bin")).unwrap();
        raw[8] ^= 1;
        std::fs::write(&other, raw).unwrap();
        let (t3, _) = tier(&f, &mut buf3, cache, Some(other));
        assert!(t3
            .st
            .lock()
            .unwrap()
            .page_of_slot
            .iter()
            .all(|&p| p == PleEmbedShape::ABSENT));
        let _ = std::fs::remove_dir_all(&f._dir);
    }

    #[test]
    fn a_hinted_chunk_is_read_ahead() {
        let mut rng = Rng(7);
        let f = fixture(&mut rng, "c");
        let cache = 512;
        let mut buf = vec![0f32; (f.shape.page_map_bytes_for() + cache * PAGE) / 4];
        let (t, _) = tier(&f, &mut buf, cache, None);
        let (a, b) = (seq(&mut rng, 12, 100_000), seq(&mut rng, 12, 100_000));
        t.hint(&b);
        t.ensure(&a).unwrap();
        let t0 = Instant::now();
        while t.st.lock().unwrap().stats.prefetched == 0 {
            assert!(t0.elapsed() < Duration::from_secs(10), "no prefetch");
            std::thread::sleep(Duration::from_millis(5));
        }
        let before = t.st.lock().unwrap().stats.misses;
        t.ensure(&b).unwrap();
        assert_eq!(
            t.st.lock().unwrap().stats.misses,
            before,
            "the hinted chunk was resident"
        );
        drop(t);
        let _ = std::fs::remove_dir_all(&f._dir);
    }

    /// Lookups that did not wait for the device keep their pages through later prefetches, until
    /// an `ensure` (which did wait) lets them go.
    #[test]
    fn pages_of_running_lookups_are_not_evicted() {
        let mut rng = Rng(11);
        let f = fixture(&mut rng, "r");
        let (a, b, c) = (
            seq(&mut rng, 6, 100_000),
            seq(&mut rng, 6, 100_000),
            seq(&mut rng, 12, 100_000),
        );
        let cache = 256;
        let mut buf = vec![0f32; (f.shape.page_map_bytes_for() + cache * PAGE) / 4];
        let (t, _) = tier(&f, &mut buf, cache, None);
        // As the prefetch thread fills: only pages no lookup may still read are evicted. Enough
        // rounds of new pages to turn the whole cache over.
        let churn = |rng: &mut Rng| {
            for _ in 0..12 {
                let pages = t.pages_of(&seq(rng, 12, 100_000));
                let mut st = t.st.lock().unwrap();
                st.epoch += 1;
                let (epoch, from) = (st.epoch, t.ensured.load(Ordering::SeqCst));
                let (pages0, last0) = (st.page_of_slot.clone(), st.last.clone());
                t.fill(&mut st, &pages, epoch, from, false).unwrap();
                // The pages it read are no running lookup's: free for the next round. Those it
                // found keep the mark they had.
                for s in 0..cache {
                    st.last[s] = if st.page_of_slot[s] == pages0[s] { last0[s] } else { 0 };
                }
            }
        };
        assert!(!t.ensure_running(&a).unwrap(), "absent pages need a wait");
        assert_eq!(t.st.lock().unwrap().epoch, 0, "a refusal changes nothing");
        t.ensure(&a).unwrap();
        t.ensure(&b).unwrap();
        assert!(t.ensure_running(&a).unwrap());
        assert!(t.ensure_running(&b).unwrap());
        churn(&mut rng);
        for q in [&a, &b] {
            assert!(t.pages_of(q).iter().all(|&p| t.map_get(p) != PleEmbedShape::ABSENT));
        }
        t.ensure(&c).unwrap();
        churn(&mut rng);
        assert!(
            t.pages_of(&a).iter().any(|&p| t.map_get(p) == PleEmbedShape::ABSENT),
            "a finished lookup's pages may go"
        );
        drop(t);
        let _ = std::fs::remove_dir_all(&f._dir);
    }

    /// Pages being read beside the device show in the map only once read, whoever waits for them.
    #[test]
    fn begun_pages_are_mapped_when_read() {
        let mut rng = Rng(23);
        let f = fixture(&mut rng, "p");
        let cache = 256;
        let mut buf = vec![0f32; (f.shape.page_map_bytes_for() + cache * PAGE) / 4];
        let (t, _) = tier(&f, &mut buf, cache, None);
        let resident = |q: &[u32]| t.pages_of(q).iter().all(|&p| t.map_get(p) != PleEmbedShape::ABSENT);
        for round in 0..60 {
            let (a, b) = (seq(&mut rng, 8, 100_000), seq(&mut rng, 8, 100_000));
            t.begin(&a).unwrap();
            if t.beside {
                assert!(!resident(&a), "round {round}: mapped before finish");
            }
            match round % 4 {
                // The plain order.
                0 => t.finish().unwrap(),
                // A step that failed before its lookup: the next one settles its pages.
                1 => t.ensure(&b).unwrap(),
                // Another caller needs the cache in between.
                2 => {
                    assert!(t.ensure_running(&a).unwrap());
                    t.finish().unwrap();
                }
                _ => {
                    t.prefetch(&b);
                    let t0 = Instant::now();
                    while !resident(&b) {
                        assert!(t0.elapsed() < Duration::from_secs(10), "no prefetch");
                        std::thread::yield_now();
                    }
                    t.finish().unwrap();
                }
            }
            assert!(resident(&a), "round {round}");
            for p in t.pages_of(&a) {
                let slot = t.map_get(p) as usize;
                let mut want = [0u8; PAGE];
                t.files.read_page(p, &mut want, &mut Bounce::new()).unwrap();
                // SAFETY: nothing reads or evicts meanwhile.
                assert_eq!(unsafe { SlotPtr(t.cache).slot(slot) }, &want);
            }
        }
        // Dropped with reads in flight.
        t.begin(&seq(&mut rng, 8, 100_000)).unwrap();
        drop(t);
        let _ = std::fs::remove_dir_all(&f._dir);
    }

    /// A page no file holds fails the lookup, and the cache works on.
    #[test]
    fn a_failed_read_is_reported_by_finish() {
        let mut rng = Rng(29);
        let f = fixture(&mut rng, "e");
        let cache = 256;
        let mut buf = vec![0f32; (f.shape.page_map_bytes_for() + cache * PAGE) / 4];
        let (t, _) = tier(&f, &mut buf, cache, None);
        let a = seq(&mut rng, 8, 100_000);
        for e in &f.files {
            std::fs::OpenOptions::new().write(true).open(&e.path).unwrap().set_len(0).unwrap();
        }
        t.begin(&a).unwrap();
        assert!(t.finish().is_err(), "the files are empty");
        assert!(t.st.lock().unwrap().page_of_slot.iter().all(|&p| p == PleEmbedShape::ABSENT));
        assert!(t.ensure(&a).is_err(), "still empty");
        drop(t);
        let _ = std::fs::remove_dir_all(&f._dir);
    }

    /// Reads through the page cache get the same bytes as direct ones.
    #[cfg(target_os = "linux")]
    #[test]
    fn page_cache_reads_match() {
        let mut rng = Rng(31);
        let f = fixture(&mut rng, "k");
        let open = || {
            Files::open(PleSource {
                files: f.files.clone(),
                shard_offsets: f.spans.clone(),
                shard_rows: f.shape.shard_rows,
                rows_per_page: f.shape.rows_per_page,
            })
            .unwrap()
        };
        let (direct, mut cached) = (open(), open());
        cached.through_page_cache();
        cached.warm();
        let (mut a, mut b, mut hits) = ([0u8; PAGE], [0u8; PAGE], 0);
        for page in 0..f.shape.table_pages() {
            direct.read_page(page, &mut a, &mut Bounce::new()).unwrap();
            if cached.read_cached(page, &mut b) {
                hits += 1;
                assert!(a == b, "page {page}");
            }
            cached.read_page(page, &mut b, &mut Bounce::new()).unwrap();
            assert!(a == b, "page {page}");
        }
        // Some file systems (a container's own, for one) cannot tell what is cached: every page is
        // then the readers' to read.
        assert!(hits == 0 || hits > f.shape.table_pages() / 2, "{hits} pages in the page cache");
        eprintln!("{hits} of {} pages came from the page cache", f.shape.table_pages());
        let _ = std::fs::remove_dir_all(&f._dir);
    }

    #[test]
    fn a_lookup_larger_than_the_cache_fails_loudly() {
        let mut rng = Rng(42);
        let f = fixture(&mut rng, "b");
        let cache = 8;
        let mut buf = vec![0f32; (f.shape.page_map_bytes_for() + cache * PAGE) / 4];
        let (t, _) = tier(&f, &mut buf, cache, None);
        let sq = seq(&mut rng, 40, 100_000);
        let e = t.ensure(&sq).unwrap_err().to_string();
        assert!(e.contains("too small"), "{e}");
        let _ = std::fs::remove_dir_all(&f._dir);
    }

    #[test]
    fn host_hash_matches_the_cpu_lookup_rows() {
        // The CPU lookup's rows for tokens after the n-gram context, head by head.
        let h = PleHash {
            m: [
                0x9e37_79b9_7f4a_7c15,
                0xc2b2_ae3d_27d4_eb4f,
                0x1656_67b1_9e37_79f9,
            ],
            vocab: (0..16).map(|i| 50 + i).collect(),
            offset: (0..16).map(|i| i * 70).collect(),
            heads_per_ngram: 8,
            eos: 7,
            rows: 16 * 70,
        };
        let seq = [3u32, 7, 11, 7, 7, 900, 12, 13];
        let mut rows = Vec::new();
        h.rows(&seq, &mut rows);
        assert_eq!(rows.len(), (seq.len() - 2) * 16);
        // Token 2 (id 11) follows an EOS: its 3-gram heads see EOS as the id before it too.
        let (x, p) = (11u64, 7u64);
        let u2 = x.wrapping_mul(h.m[0]) ^ p.wrapping_mul(h.m[1]);
        let u3 = u2 ^ 7u64.wrapping_mul(h.m[2]);
        assert_eq!(rows[0], ple_head_index(u2, h.vocab[0]));
        assert_eq!(rows[8], h.offset[8] + ple_head_index(u3, h.vocab[8]));
    }
}
