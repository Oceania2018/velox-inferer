//! CUDA backend.
//!
//! [`CudaBackend`] validates every call and forwards it to a [`CudaKernels`] implementation. Each
//! `CudaKernels` method defaults to the portable kernel, so a hardware branch overrides only the
//! ops it has tuned and inherits everything new that lands on main.

use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_void, CStr};
use std::sync::{Arc, Mutex};

use velox_core::backend::PoolShape;
use velox_core::backend::QkvRopeShape;
use velox_core::backend::{PrefixSeq, SeqsAttnShape};
use velox_core::backend::{
    ActQuant, Activation, AttnPrecision, AttnShape, Backend, BackendKind, BlockAttnShape, BlockWindow,
    Conv2dShape, ConvShape, Copy2dShape, CopySpec, DeformShape, DilatedConvShape, DynConvShape,
    ExpertBank, FullAttnShape, GdnReplayLayer, GdnShape, GeluKind, HcCombineIn, HcCombineShape,
    HcPreShape, Im2colShape, KvGatherShape, KvStoreShape, LinearDst, MoeRouteShape, NormKind,
    NormRopePart, NormRopeShape, PleEmbedShape, PrevGateShape, QsaPoolShape, QsaSelectShape,
    RmsResidualShape, RopePosShape, RopeShape, RowGateShape, SessionWindow, StoreRowsShape, UpsampleShape,
    WeightView, GRAPH_STATIC, SHARED_KERNEL_ROWS,
};
use velox_core::backend::{MoeSharedDown, ProbePoolShape, VitLayer, VitShape};
use velox_core::{
    check, profile, DeviceProfile, Error, GpuArch, KvFormat, Op, Result, StateFormat, VariantInfo,
};

pub mod portable;
mod shared;
mod stage;
pub use stage::reserve_moe_stage;
mod dspine2;
mod flexglue;
pub use dspine2::table as dspine2_table;
mod timing;

mod ffi {
    use super::*;

    extern "C" {
        pub fn velox_cuda_device_count(count: *mut i32) -> i32;
        pub fn velox_cuda_device_info(
            device: i32,
            name: *mut c_char,
            name_len: i32,
            major: *mut i32,
            minor: *mut i32,
            sm_count: *mut i32,
            total_mem: *mut usize,
        ) -> i32;
        pub fn velox_cuda_set_device(device: i32) -> i32;
        pub fn velox_cuda_mem_info(free: *mut usize, total: *mut usize) -> i32;
        pub fn velox_nvml_used(used: *mut usize, total: *mut usize) -> i32;
        pub fn velox_cuda_profiler(on: i32) -> i32;
        pub fn velox_cuda_malloc_zeroed(ptr: *mut *mut c_void, bytes: usize) -> i32;
        pub fn velox_cuda_host_alloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        pub fn velox_cuda_copy_batch(
            dsts: *const *mut c_void,
            srcs: *const *const c_void,
            sizes: *const usize,
            count: usize,
        ) -> i32;
        pub fn velox_cuda_free_host(ptr: *mut c_void) -> i32;
        pub fn velox_vmm_granularity(bytes: *mut usize) -> i32;
        pub fn velox_vmm_reserve(va: *mut *mut c_void, bytes: usize) -> i32;
        pub fn velox_vmm_free(va: *mut c_void, bytes: usize) -> i32;
        pub fn velox_vmm_create(handle: *mut u64, bytes: usize) -> i32;
        pub fn velox_vmm_release(handle: u64) -> i32;
        pub fn velox_vmm_map(va: *mut c_void, bytes: usize, handle: u64) -> i32;
        pub fn velox_vmm_unmap(va: *mut c_void, bytes: usize) -> i32;
        pub fn velox_cuda_free(ptr: *mut c_void) -> i32;
        pub fn velox_cuda_forget_words(ptr: *const c_void, bytes: usize);
        pub fn velox_cuda_shared_kernels(on: i32);
        pub fn velox_cuda_malloc_pooled(ptr: *mut *mut c_void, bytes: usize, from_pool: *mut i32) -> i32;
        pub fn velox_cuda_free_pooled(ptr: *mut c_void) -> i32;
        pub fn velox_cuda_pool_release() -> i32;
        pub fn velox_cuda_weight_memory(on: i32) -> i32;
        pub fn velox_cuda_htod(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn velox_cuda_dtoh(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn velox_cuda_htod_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn velox_cuda_stage(src: *const c_void, bytes: usize, dev: *mut *mut c_void) -> i32;
        pub fn velox_cuda_event_create(e: *mut *mut c_void) -> i32;
        pub fn velox_cuda_event_record(e: *mut c_void) -> i32;
        pub fn velox_cuda_event_elapsed(a: *mut c_void, b: *mut c_void, ms: *mut f32) -> i32;
        pub fn velox_cuda_event_destroy(e: *mut c_void) -> i32;
        pub fn velox_cuda_fence_record(e: *mut *mut c_void) -> i32;
        pub fn velox_cuda_fence_wait(e: *mut c_void) -> i32;
        pub fn velox_cuda_dtod(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn velox_cuda_window_fill(
            slot: i32,
            dsts: *const *mut c_void,
            srcs: *const *const c_void,
            sizes: *const usize,
            count: usize,
        ) -> i32;
        pub fn velox_cuda_window_wait(slot: i32) -> i32;
        pub fn velox_cuda_window_done(slot: i32) -> i32;
        pub fn velox_cuda_synchronize() -> i32;
        pub fn velox_cuda_error_string(code: i32) -> *const c_char;
        pub fn velox_cuda_runtime_version(v: *mut i32) -> i32;
        pub fn velox_cuda_driver_version(v: *mut i32) -> i32;
        pub fn velox_cuda_graph_begin(slot: i32) -> i32;
        pub fn velox_cuda_graph_branch(at: i32) -> i32;
        pub fn velox_cuda_graph_end_launch(slot: i32) -> i32;
        pub fn velox_cuda_graph_replay_begin(slot: i32) -> i32;
        pub fn velox_cuda_graph_replay_launch(slot: i32) -> i32;
        pub fn velox_cuda_graph_abort() -> i32;
        pub fn velox_cuda_graph_replay_defer(slot: i32) -> i32;
        pub fn velox_cuda_graph_launch_deferred() -> i32;
        pub fn velox_cuda_graph_drop_deferred();
        pub fn velox_cuda_set_scratch_bank(bank: i32);
        pub fn velox_cuda_graph_release(slot: i32) -> i32;
        pub fn velox_cuda_graph_bytes() -> usize;
        pub fn velox_cuda_graph_ahead(bytes: usize) -> i32;
        pub fn velox_cuda_scratch_reserve(bytes: usize) -> i32;
        pub fn velox_cuda_scratch_hand_over(token: *mut i32) -> i32;
        pub fn velox_cuda_scratch_take_over(token: i32);
        pub fn velox_cuda_scratch_growth(from_driver: *mut u64) -> u64;
        pub fn velox_cuda_pool_ahead(bytes: usize) -> i32;
        pub fn velox_cuda_ring_ahead() -> i32;
    }
}

/// Launcher return codes below zero (see velox_common.cuh).
const VELOX_ERR_UNSUPPORTED: i32 = -1;

/// VELOX_KV_DIRECT=0: attention_cached always runs kv_load + attention (A/B; the direct path is
/// bit-identical).
fn kv_direct() -> bool {
    static DIRECT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DIRECT.get_or_init(|| std::env::var("VELOX_KV_DIRECT").map_or(true, |v| v != "0"))
}

/// CUDA runtime errors that corrupt the context: once one is returned, every later call fails
/// too and only a new process recovers (illegal address, launch timeout, context destroyed,
/// device assert, the 714-719 kernel faults, unknown).
fn is_sticky(code: i32) -> bool {
    matches!(code, 700 | 702 | 709 | 710 | 714..=719 | 999)
}

/// Converts a CUDA/launcher return code into a Result. Public for variant launchers.
pub fn status(code: i32, what: &str) -> Result<()> {
    match code {
        0 => Ok(()),
        VELOX_ERR_UNSUPPORTED => Err(Error::Unsupported(format!(
            "{what}: shape not supported by this kernel"
        ))),
        c => {
            // SAFETY: cudaGetErrorString returns a static NUL-terminated string for any code.
            let msg = unsafe { CStr::from_ptr(ffi::velox_cuda_error_string(c)) };
            let m = format!("{what}: CUDA error {c}: {}", msg.to_string_lossy());
            if is_sticky(c) {
                velox_core::mark_device_lost(&m);
            }
            Err(Error::Backend(m))
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub index: i32,
    pub name: String,
    pub arch: GpuArch,
    pub sm_count: u32,
    pub total_mem: u64,
}

impl DeviceInfo {
    pub fn profile(&self) -> Option<&'static DeviceProfile> {
        profile::detect(self.arch, self.sm_count, self.total_mem)
    }
}

pub fn devices() -> Result<Vec<DeviceInfo>> {
    let mut count = 0;
    // SAFETY: out-pointer to a live local.
    status(
        unsafe { ffi::velox_cuda_device_count(&mut count) },
        "cudaGetDeviceCount",
    )?;
    (0..count)
        .map(|index| {
            let mut name = [0 as c_char; 256];
            let (mut major, mut minor, mut sms, mut total) = (0, 0, 0, 0usize);
            // SAFETY: all out-pointers are live locals; name length matches the buffer.
            status(
                unsafe {
                    ffi::velox_cuda_device_info(
                        index,
                        name.as_mut_ptr(),
                        256,
                        &mut major,
                        &mut minor,
                        &mut sms,
                        &mut total,
                    )
                },
                "cudaGetDeviceProperties",
            )?;
            // SAFETY: the shim always NUL-terminates within the buffer.
            let name = unsafe { CStr::from_ptr(name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            Ok(DeviceInfo {
                index,
                name,
                arch: GpuArch::Cuda {
                    major: major as u32,
                    minor: minor as u32,
                },
                sm_count: sms as u32,
                total_mem: total as u64,
            })
        })
        .collect()
}

/// (runtime, driver) versions as reported by CUDA, e.g. (13010, 13020).
pub fn versions() -> Result<(i32, i32)> {
    let (mut rt, mut drv) = (0, 0);
    // SAFETY: out-pointers to live locals.
    status(
        unsafe { ffi::velox_cuda_runtime_version(&mut rt) },
        "cudaRuntimeGetVersion",
    )?;
    status(
        unsafe { ffi::velox_cuda_driver_version(&mut drv) },
        "cudaDriverGetVersion",
    )?;
    Ok((rt, drv))
}

/// (free, total) bytes on the current device.
pub fn mem_info() -> Result<(u64, u64)> {
    let (mut free, mut total) = (0usize, 0usize);
    // SAFETY: out-pointers to live locals.
    status(
        unsafe { ffi::velox_cuda_mem_info(&mut free, &mut total) },
        "cudaMemGetInfo",
    )?;
    Ok((free as u64, total as u64))
}

/// Starts or stops collection by an external profiler started with collection off
/// (`ncu --profile-from-start off`).
pub fn profiler(on: bool) -> Result<()> {
    // SAFETY: no arguments besides the flag.
    status(
        unsafe { ffi::velox_cuda_profiler(i32::from(on)) },
        "cudaProfiler",
    )
}

/// Refuses to run a variant's arch-specific kernels on a device they were not compiled for.
/// `VELOX_ALLOW_ARCH_MISMATCH=1` lets PTX-carrying kernels JIT on another architecture; it exists
/// for correctness testing of one branch on another card, never for measurements.
pub fn require_arch(dev: &DeviceInfo, variant: &VariantInfo) -> Result<()> {
    if variant.runs_on(dev.arch)
        || std::env::var("VELOX_ALLOW_ARCH_MISMATCH").is_ok_and(|v| v == "1")
    {
        return Ok(());
    }
    let built: Vec<String> = variant.archs.iter().map(|a| a.to_string()).collect();
    let hint = dev
        .profile()
        .and_then(|p| p.tuned_branch)
        .map(|b| format!("check out branch '{b}'"))
        .unwrap_or_else(|| "use main (generic portable kernels)".into());
    Err(Error::Unsupported(format!(
        "this build is variant '{}' (branch '{}') compiled for {}; device {} is {}: {hint}",
        variant.id,
        variant.branch,
        built.join(", "),
        dev.name,
        dev.arch
    )))
}

/// Device allocation of f32 elements, freed on drop.
pub struct CudaBuffer {
    ptr: *mut f32,
    len: usize,
    /// Pinned, mapped system memory (see `Backend::alloc_host`) rather than device memory.
    host: bool,
    /// A piece of the pinned [`HOST_ARENA`] (returned to it on drop) rather than an allocation
    /// of its own.
    pooled: bool,
    /// A reserved address range backed chunk by chunk (see `Backend::alloc_virtual`).
    vm: Option<Box<VmRange>>,
    /// Device memory from the stream-ordered pool (freed with cudaFreeAsync; see
    /// `velox_cuda_malloc_pooled` in the shim) rather than cudaMalloc.
    stream_pool: bool,
    /// Values of another buffer (`Backend::alias`): nothing to free.
    borrowed: bool,
}

/// The chunks of a virtual [`CudaBuffer`]: which are mapped, and the range's size.
struct VmRange {
    chunk_bytes: usize,
    mapped: Vec<bool>,
}

/// Physical device memory of one virtual-memory chunk (released on drop; the memory stays alive
/// while a buffer still maps it).
pub struct CudaChunk {
    handle: u64,
}

impl Drop for CudaChunk {
    fn drop(&mut self) {
        // SAFETY: the handle came from cuMemCreate and is released exactly once.
        unsafe { ffi::velox_vmm_release(self.handle) };
        CHUNK_BYTES.fetch_sub(vm_chunk_bytes(), std::sync::atomic::Ordering::Relaxed);
    }
}

// SAFETY: a device pointer is a plain address; synchronisation is CUDA's stream ordering.
unsafe impl Send for CudaBuffer {}
unsafe impl Sync for CudaBuffer {}

/// A [`velox_core::backend::QueuePoint`]: a CUDA event (no timing), destroyed with it.
struct CudaFence(*mut c_void);

// SAFETY: a CUDA event handle may be waited on and destroyed from any thread.
unsafe impl Send for CudaFence {}
unsafe impl Sync for CudaFence {}

impl velox_core::backend::QueuePoint for CudaFence {
    fn wait(&self) -> Result<()> {
        // SAFETY: the event was created by velox_cuda_fence_record and is destroyed only on drop.
        status(
            unsafe { ffi::velox_cuda_fence_wait(self.0) },
            "cudaEventSynchronize (fence)",
        )
    }
}

impl Drop for CudaFence {
    fn drop(&mut self) {
        // SAFETY: created by velox_cuda_fence_record, destroyed exactly once; destroying an event
        // whose work is still queued is allowed (resources are freed once it completes).
        unsafe { ffi::velox_cuda_event_destroy(self.0) };
    }
}

/// Bytes of device buffers (cudaMalloc) alive and at their peak, and of physical chunks alive:
/// what the engine's memory log reports, to tell its own growth from the driver's.
static BUFFER_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static BUFFER_PEAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static CHUNK_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Pinned system memory reserved ahead of use ([`Backend::reserve_host`]): pinning costs about
/// 0.4 ms per MB under WSL, so a server pins its context-store budget at startup and host
/// storage asked for on the request path afterwards is carved from a slab or reused.
static HOST_ARENA: Mutex<HostArena> = Mutex::new(HostArena::new());

/// Host buffers pinned outside the [`HOST_ARENA`] (it had no room for them) and alive, with their
/// bytes: nothing bounds these, so the engine's memory log reports them.
static HOST_OUTSIDE_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static HOST_OUTSIDE_BUFFERS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Pieces are aligned like cudaHostAlloc's own allocations.
const HOST_ALIGN: usize = 4096;
/// Pinned per call while reserving: large single pins fail more readily under WSL.
const HOST_SLAB: usize = 256 << 20;

/// Address bookkeeping of the pinned slabs (no memory access, so it is testable without a
/// device). Returned pieces coalesce with free neighbours in their slab and serve any size (best
/// fit): storage returned as one kind of buffer (KV pages) can hold another (recurrent states).
/// Reuse by exact size alone stranded it: when a workload moved from long prompts to many short
/// ones, KV-page pieces sat free while every new state was pinned outside the arena, with no
/// bound (RTX 5090 under WSL: 7.7 GiB outside a 25.5 GiB arena after a day, then swapping).
#[derive(Clone)]
struct HostArena {
    /// Pinned slabs as (base, bytes, bytes carved), never freed: the process keeps them until
    /// it exits. Bytes past the carved mark are still zero from pinning.
    slabs: Vec<(usize, usize, usize)>,
    /// Free pieces by address (to their length), and the same pieces by (length, address) for
    /// best fit.
    free_by_addr: std::collections::BTreeMap<usize, usize>,
    free_by_size: std::collections::BTreeSet<(usize, usize)>,
    /// Sum of the free pieces' lengths.
    free_bytes: usize,
}

impl HostArena {
    const fn new() -> Self {
        HostArena {
            slabs: Vec::new(),
            free_by_addr: std::collections::BTreeMap::new(),
            free_by_size: std::collections::BTreeSet::new(),
            free_bytes: 0,
        }
    }

    /// The address of a piece of `bytes` (a multiple of [`HOST_ALIGN`]) and whether it needs
    /// clearing (a reused piece) or is still zero (freshly carved), if the arena has room. Free
    /// pieces go first (the smallest that fits, split), so the uncarved rest stays one block.
    fn take(&mut self, bytes: usize) -> Option<(usize, bool)> {
        if let Some(&(len, addr)) = self.free_by_size.range((bytes, 0)..).next() {
            self.unlink(addr, len);
            if len > bytes {
                self.link(addr + bytes, len - bytes);
            }
            return Some((addr, true));
        }
        let (base, _, used) = self
            .slabs
            .iter_mut()
            .find(|(_, cap, used)| *cap - *used >= bytes)?;
        let addr = *base + *used;
        *used += bytes;
        Some((addr, false))
    }

    /// Returns a piece [`Self::take`] handed out, merging it with free neighbours in its slab
    /// (never across slabs: a buffer must lie within one pinned allocation).
    fn give(&mut self, addr: usize, bytes: usize) {
        let Some(&(base, _, used)) = self
            .slabs
            .iter()
            .find(|(base, cap, _)| (*base..*base + *cap).contains(&addr))
        else {
            debug_assert!(false, "piece {addr:#x} is not in a slab");
            return;
        };
        let (mut start, mut len) = (addr, bytes);
        if let Some((&p, &pl)) = self.free_by_addr.range(..addr).next_back() {
            if p >= base && p + pl == addr {
                self.unlink(p, pl);
                start = p;
                len += pl;
            }
        }
        let end = addr + bytes;
        if end < base + used {
            if let Some(&nl) = self.free_by_addr.get(&end) {
                self.unlink(end, nl);
                len += nl;
            }
        }
        self.link(start, len);
    }

    fn link(&mut self, addr: usize, len: usize) {
        self.free_by_addr.insert(addr, len);
        self.free_by_size.insert((len, addr));
        self.free_bytes += len;
    }

    fn unlink(&mut self, addr: usize, len: usize) {
        self.free_by_addr.remove(&addr);
        self.free_by_size.remove(&(len, addr));
        self.free_bytes -= len;
    }

    /// Whether pieces of `sizes` bytes can all be taken, in that order.
    fn fits(&self, sizes: impl Iterator<Item = usize> + Clone) -> bool {
        // One slab with room for everything is the usual case until the arena is carved up.
        let total: usize = sizes.clone().map(|n| n.next_multiple_of(HOST_ALIGN)).sum();
        if self.slabs.iter().any(|(_, cap, used)| cap - used >= total) {
            return true;
        }
        if self.free_bytes + self.room() < total {
            return false;
        }
        let mut trial = self.clone();
        sizes
            .map(|n| n.next_multiple_of(HOST_ALIGN))
            .all(|n| n == 0 || trial.take(n).is_some())
    }

    /// Bytes pinned and not carved yet.
    fn room(&self) -> usize {
        self.slabs.iter().map(|(_, cap, used)| cap - used).sum()
    }

    /// Bytes pinned in slabs.
    fn pinned(&self) -> usize {
        self.slabs.iter().map(|(_, cap, _)| cap).sum()
    }
}

impl CudaBuffer {
    fn new(len: usize) -> Result<Self> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let mut from_pool = 0i32;
        if len > 0 {
            let bytes = len
                .checked_mul(4)
                .ok_or_else(|| Error::Shape("allocation size overflows".into()))?;
            // SAFETY: out-pointers to live locals.
            status(
                timed_alloc("device", bytes, || unsafe {
                    ffi::velox_cuda_malloc_pooled(&mut ptr, bytes, &mut from_pool)
                }),
                "cudaMalloc",
            )?;
            use std::sync::atomic::Ordering::Relaxed;
            let live = BUFFER_BYTES.fetch_add(bytes, Relaxed) + bytes;
            BUFFER_PEAK.fetch_max(live, Relaxed);
        }
        Ok(CudaBuffer {
            ptr: ptr.cast(),
            len,
            host: false,
            pooled: false,
            vm: None,
            stream_pool: from_pool != 0,
            borrowed: false,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_ptr(&self) -> *const f32 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut f32 {
        self.ptr
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if self.borrowed {
            return;
        }
        if let Some(vm) = self.vm.take() {
            // SAFETY: the range came from cuMemAddressReserve; mapped chunks are unmapped before
            // the range is freed. Callers synchronize before dropping a buffer work still uses.
            unsafe {
                for (i, _) in vm.mapped.iter().enumerate().filter(|(_, m)| **m) {
                    let va = self.ptr.cast::<u8>().add(i * vm.chunk_bytes);
                    ffi::velox_vmm_unmap(va.cast(), vm.chunk_bytes);
                }
                ffi::velox_vmm_free(self.ptr.cast(), vm.mapped.len() * vm.chunk_bytes);
            }
            return;
        }
        if !self.ptr.is_null() {
            // SAFETY: only the address range is used.
            unsafe { ffi::velox_cuda_forget_words(self.ptr.cast(), self.len * 4) };
            // SAFETY: ptr came from cudaMalloc (or cudaHostAlloc) and is freed exactly once.
            // Errors at teardown (e.g. after a sticky kernel fault) cannot be reported from Drop.
            unsafe {
                if self.pooled {
                    let bytes = (self.len * 4).next_multiple_of(HOST_ALIGN);
                    if let Ok(mut a) = HOST_ARENA.lock() {
                        a.give(self.ptr as usize, bytes);
                    }
                } else if self.host {
                    timed_alloc("pinned host free", self.len * 4, || {
                        ffi::velox_cuda_free_host(self.ptr.cast())
                    });
                    use std::sync::atomic::Ordering::Relaxed;
                    HOST_OUTSIDE_BYTES.fetch_sub(self.len * 4, Relaxed);
                    HOST_OUTSIDE_BUFFERS.fetch_sub(1, Relaxed);
                } else if self.stream_pool {
                    timed_alloc("pooled free", self.len * 4, || {
                        ffi::velox_cuda_free_pooled(self.ptr.cast())
                    });
                    BUFFER_BYTES.fetch_sub(self.len * 4, std::sync::atomic::Ordering::Relaxed);
                } else {
                    timed_alloc("device free", self.len * 4, || {
                        ffi::velox_cuda_free(self.ptr.cast())
                    });
                    BUFFER_BYTES.fetch_sub(self.len * 4, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
    }
}

impl CudaBuffer {
    /// Zeroed pinned host memory the device addresses directly: a piece of the [`HOST_ARENA`]
    /// when it has room, else pinned now.
    fn new_host(len: usize) -> Result<Self> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let mut pooled = false;
        if len > 0 {
            let bytes = len
                .checked_mul(4)
                .ok_or_else(|| Error::Shape("allocation size overflows".into()))?;
            let piece = HOST_ARENA
                .lock()
                .ok()
                .and_then(|mut a| a.take(bytes.next_multiple_of(HOST_ALIGN)));
            match piece {
                Some((addr, dirty)) => {
                    if dirty {
                        // SAFETY: a piece of a live slab, at least `bytes` long, no buffer owns.
                        unsafe { std::ptr::write_bytes(addr as *mut u8, 0, bytes) };
                    }
                    (ptr, pooled) = (addr as *mut c_void, true);
                }
                None => {
                    // SAFETY: out-pointer to a live local.
                    status(
                        timed_alloc("pinned host", bytes, || unsafe {
                            ffi::velox_cuda_host_alloc(&mut ptr, bytes)
                        }),
                        "cudaHostAlloc (mapped)",
                    )?;
                    use std::sync::atomic::Ordering::Relaxed;
                    HOST_OUTSIDE_BYTES.fetch_add(bytes, Relaxed);
                    HOST_OUTSIDE_BUFFERS.fetch_add(1, Relaxed);
                }
            }
        }
        Ok(CudaBuffer {
            ptr: ptr.cast(),
            len,
            host: true,
            pooled,
            vm: None,
            stream_pool: false,
            borrowed: false,
        })
    }

    /// Pins slabs into the [`HOST_ARENA`] until it holds `bytes` not carved yet; returns the
    /// bytes pinned. Stops early, keeping what it pinned, when the system refuses more.
    fn reserve_host(bytes: usize) -> usize {
        let mut pinned = 0;
        loop {
            let room = HOST_ARENA.lock().map_or(0, |a| a.room());
            if room >= bytes {
                return pinned;
            }
            let n = (bytes - room).min(HOST_SLAB).next_multiple_of(HOST_ALIGN);
            let mut ptr: *mut c_void = std::ptr::null_mut();
            // SAFETY: out-pointer to a live local.
            if unsafe { ffi::velox_cuda_host_alloc(&mut ptr, n) } != 0 {
                eprintln!(
                    "pinned host reserve: stopped at {} MiB of {} MiB",
                    room >> 20,
                    bytes >> 20
                );
                return pinned;
            }
            match HOST_ARENA.lock() {
                Ok(mut a) => a.slabs.push((ptr as usize, n, 0)),
                Err(_) => return pinned,
            }
            pinned += n;
        }
    }
}

/// Kernel set behind [`CudaBackend`]. Shapes are validated before these are called.
///
/// Every method defaults to the portable implementation. A hardware variant overrides the ops it
/// has tuned, may fall back to `portable::*` for shapes its kernel does not cover, and lists the
/// ops it overrides in [`CudaKernels::native_ops`].
#[allow(clippy::too_many_arguments)]
pub trait CudaKernels: Send + Sync {
    fn native_ops(&self) -> &'static [Op] {
        &[]
    }

    /// A DSpine2 op on a tuned kernel, or `Unsupported` for the portable one (which then runs
    /// it; [`velox_core::dspine2::Dsp2Op::TailWalk`] has no portable kernel, so its caller falls
    /// back to the per-step ops).
    fn dspine2(&self, _op: &mut velox_core::dspine2::Dsp2Op<'_, CudaBuffer>) -> Result<()> {
        Err(Error::Unsupported("dspine2: no tuned kernel".into()))
    }

    fn conv2d(
        &self,
        x: &CudaBuffer,
        w: &CudaBuffer,
        bias: Option<&CudaBuffer>,
        y: &mut CudaBuffer,
        shape: Conv2dShape,
    ) -> Result<()> {
        portable::conv2d(x, w, bias, y, shape)
    }

    fn conv2d_f16(
        &self,
        x: &CudaBuffer,
        w: &CudaBuffer,
        bias: Option<&CudaBuffer>,
        y: &mut CudaBuffer,
        shape: Conv2dShape,
    ) -> Result<()> {
        portable::conv2d_f16(x, w, bias, y, shape)
    }

    fn max_pool2d(&self, x: &CudaBuffer, y: &mut CudaBuffer, shape: Conv2dShape) -> Result<()> {
        portable::max_pool2d(x, y, shape)
    }

    fn upsample_bilinear(
        &self,
        x: &CudaBuffer,
        y: &mut CudaBuffer,
        shape: UpsampleShape,
    ) -> Result<()> {
        portable::upsample_bilinear(x, y, shape)
    }

    fn deform_sample(
        &self,
        x: &CudaBuffer,
        offsets: &CudaBuffer,
        y: &mut CudaBuffer,
        shape: DeformShape,
    ) -> Result<()> {
        portable::deform_sample(x, offsets, y, shape)
    }

    fn activate(&self, x: &CudaBuffer, y: &mut CudaBuffer, f: Activation, n: usize) -> Result<()> {
        portable::activate(x, y, f, n)
    }

    fn matmul(
        &self,
        x: &CudaBuffer,
        w: &CudaBuffer,
        y: &mut CudaBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        portable::matmul(x, w, y, m, n, k)
    }

    fn linear(
        &self,
        x: &CudaBuffer,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        m: usize,
    ) -> Result<()> {
        portable::linear(x, w, y, m)
    }

    /// The activation rounding `linear` applies; see [`Backend::linear_act`].
    fn linear_act(&self, _w: &WeightView<'_, CudaBuffer>, _m: usize) -> ActQuant {
        ActQuant::Exact
    }

    /// Whether `linears` serves these destinations at `m` rows (every part rounded as `linear`
    /// rounds it). When it does not, the backend composes the op from `linear` and `copy2d`.
    fn serves_linears(&self, _dsts: &[LinearDst<'_, '_, '_, CudaBuffer>], _m: usize) -> bool {
        false
    }

    /// [`Backend::linears`] without scratch, for destinations `serves_linears` accepted (`xb`:
    /// `x`'s bf16 twin when the caller has one).
    fn linears(
        &self,
        _x: &CudaBuffer,
        _xb: Option<&CudaBuffer>,
        _xq: Option<(&CudaBuffer, u32)>,
        _dsts: &mut [LinearDst<'_, '_, '_, CudaBuffer>],
        _m: usize,
    ) -> Result<()> {
        Err(Error::Unsupported("linears".into()))
    }

    /// See [`Backend::takes_bf16`].
    fn takes_bf16(&self, _w: &WeightView<'_, CudaBuffer>, _m: usize) -> bool {
        false
    }

    /// See [`Backend::linear_bf16`].
    fn linear_bf16(
        &self,
        _xb: &CudaBuffer,
        _w: &WeightView<'_, CudaBuffer>,
        _y: &mut CudaBuffer,
        _m: usize,
    ) -> Result<()> {
        Err(Error::Unsupported("linear_bf16".into()))
    }

    /// See [`Backend::swiglu_twin`].
    fn swiglu_twin(
        &self,
        _gate: &WeightView<'_, CudaBuffer>,
        _up: &WeightView<'_, CudaBuffer>,
        _m: usize,
    ) -> bool {
        false
    }

    /// See [`Backend::linear_swiglu_twin`].
    #[allow(clippy::too_many_arguments)]
    fn linear_swiglu_twin(
        &self,
        _xb: &CudaBuffer,
        _gate: &WeightView<'_, CudaBuffer>,
        _up: &WeightView<'_, CudaBuffer>,
        _out: &mut CudaBuffer,
        _outb: &mut CudaBuffer,
        _m: usize,
    ) -> Result<()> {
        Err(Error::Unsupported("linear_swiglu_twin".into()))
    }

    /// See [`Backend::int8_twin_layout`].
    fn int8_twin_layout(&self, _w: &WeightView<'_, CudaBuffer>, _m: usize) -> Option<u32> {
        None
    }
    /// See [`Backend::int8_twin_slots`].
    fn int8_twin_slots(&self, _m: usize, _k: usize, _layout: u32) -> usize {
        0
    }
    /// See [`Backend::add_rms_norm_q8`].
    #[allow(clippy::too_many_arguments)]
    fn add_rms_norm_q8(
        &self,
        _acc: &mut CudaBuffer,
        _x: &CudaBuffer,
        _weight: &CudaBuffer,
        _y: &mut CudaBuffer,
        _yq: &mut CudaBuffer,
        _layout: u32,
        _rows: usize,
        _dim: usize,
        _eps: f32,
        _kind: NormKind,
    ) -> Result<()> {
        Err(Error::Unsupported("add_rms_norm_q8".into()))
    }
    /// See [`Backend::linear_q8`].
    fn linear_q8(
        &self,
        _xq: &CudaBuffer,
        _layout: u32,
        _w: &WeightView<'_, CudaBuffer>,
        _y: &mut CudaBuffer,
        _m: usize,
    ) -> Result<()> {
        Err(Error::Unsupported("linear_q8".into()))
    }
    /// See [`Backend::linear_swiglu_q8`].
    fn linear_swiglu_q8(
        &self,
        _xq: &CudaBuffer,
        _layout: u32,
        _gate: &WeightView<'_, CudaBuffer>,
        _up: &WeightView<'_, CudaBuffer>,
        _out: &mut CudaBuffer,
        _m: usize,
    ) -> Result<()> {
        Err(Error::Unsupported("linear_swiglu_q8".into()))
    }

    /// See [`Backend::add_rms_norm_twin`].
    #[allow(clippy::too_many_arguments)]
    fn add_rms_norm_twin(
        &self,
        acc: &mut CudaBuffer,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        y: &mut CudaBuffer,
        yb: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        portable::add_rms_norm_twin(acc, x, weight, y, yb, rows, dim, eps, kind)
    }

    /// See [`Backend::rms_norm_gated_twin`].
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_gated_twin(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        gate: &mut CudaBuffer,
        gb: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        portable::rms_norm_gated_twin(x, weight, gate, gb, rows, dim, eps, kind)
    }

    /// See [`Backend::sigmoid_mul_twin`].
    fn sigmoid_mul_twin(
        &self,
        x: &mut CudaBuffer,
        gate: &CudaBuffer,
        xb: &mut CudaBuffer,
        len: usize,
    ) -> Result<()> {
        portable::sigmoid_mul_twin(x, gate, xb, len)
    }

    /// A fused [`Backend::linear_swiglu`] (no scratch). The default reports `Unsupported`, and the
    /// backend composes the op from `linear` and `swiglu`.
    fn linear_swiglu(
        &self,
        _x: &CudaBuffer,
        _gate: &WeightView<'_, CudaBuffer>,
        _up: &WeightView<'_, CudaBuffer>,
        _out: &mut CudaBuffer,
        _m: usize,
    ) -> Result<()> {
        Err(Error::Unsupported("fused linear_swiglu".into()))
    }

    /// The activation rounding a fused `linear_swiglu` applies, `None` when it is not fused at
    /// these rows (the backend then reports the composed op's).
    fn linear_swiglu_act(
        &self,
        _gate: &WeightView<'_, CudaBuffer>,
        _up: &WeightView<'_, CudaBuffer>,
        _m: usize,
    ) -> Option<ActQuant> {
        None
    }

    /// Whether [`Self::attention_cached`] serves `shape` (it must then never report `Unsupported`
    /// for it: callers stop providing f32 rows).
    fn attention_cached_direct(&self, _shape: AttnShape) -> bool {
        false
    }

    /// [`Backend::attention_cached`] reading the quantized cache directly (no f32 rows), equal bit
    /// for bit to `kv_load` then `attention` over f32 rows. `Unsupported` (the default) when this
    /// shape is not served so; the backend then runs the two.
    #[allow(clippy::too_many_arguments)]
    fn attention_cached(
        &self,
        _q: &CudaBuffer,
        _k_cache: &CudaBuffer,
        _v_cache: &CudaBuffer,
        _out: &mut CudaBuffer,
        _shape: AttnShape,
    ) -> Result<()> {
        Err(Error::Unsupported("direct cached attention".into()))
    }

    /// A fused [`Backend::swiglu_down`] (no intermediate), equal bit for bit to `linear_swiglu`
    /// then `linear` of `down`. `Unsupported` (the default) when these views or rows do not fit;
    /// the backend then runs the two. A kernel that has to give up after writing `y` reports
    /// `Unsupported` too: the composed run overwrites it.
    #[allow(clippy::too_many_arguments)]
    fn swiglu_down(
        &self,
        _x: &CudaBuffer,
        _gate: &WeightView<'_, CudaBuffer>,
        _up: &WeightView<'_, CudaBuffer>,
        _down: &WeightView<'_, CudaBuffer>,
        _y: &mut CudaBuffer,
        _m: usize,
    ) -> Result<()> {
        Err(Error::Unsupported("fused swiglu_down".into()))
    }

    fn embed(
        &self,
        ids: &[u32],
        table: &WeightView<'_, CudaBuffer>,
        out: &mut CudaBuffer,
    ) -> Result<()> {
        portable::embed(ids, table, out)
    }

    /// See [`Backend::embed_from`].
    fn embed_from(
        &self,
        ids: &CudaBuffer,
        offset: usize,
        count: usize,
        table: &WeightView<'_, CudaBuffer>,
        out: &mut CudaBuffer,
    ) -> Result<()> {
        portable::embed_from(ids, offset, count, table, out)
    }

    fn rms_norm(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        y: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        portable::rms_norm(x, weight, y, rows, dim, eps, kind)
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_norm_gated(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        gate: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        portable::rms_norm_gated(x, weight, gate, rows, dim, eps, kind)
    }

    /// Residual add then RMS norm in one pass; see [`Backend::add_rms_norm`].
    #[allow(clippy::too_many_arguments)]
    fn add_rms_norm(
        &self,
        acc: &mut CudaBuffer,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        y: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        portable::add_rms_norm(acc, x, weight, y, rows, dim, eps, kind)
    }

    fn rope(&self, x: &mut CudaBuffer, s: RopeShape) -> Result<()> {
        portable::rope(x, s)
    }

    fn silu_mul(&self, gate: &mut CudaBuffer, up: &CudaBuffer, len: usize) -> Result<()> {
        portable::silu_mul(gate, up, len)
    }

    fn sigmoid_mul(&self, x: &mut CudaBuffer, gate: &CudaBuffer, len: usize) -> Result<()> {
        portable::sigmoid_mul(x, gate, len)
    }

    fn add(&self, acc: &mut CudaBuffer, x: &CudaBuffer, len: usize) -> Result<()> {
        portable::add(acc, x, len)
    }

    fn copy(
        &self,
        src: &CudaBuffer,
        src_offset: usize,
        dst: &mut CudaBuffer,
        dst_offset: usize,
        len: usize,
    ) -> Result<()> {
        portable::copy(src, src_offset, dst, dst_offset, len)
    }

    fn attention(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        s: AttnShape,
    ) -> Result<()> {
        portable::attention(q, k, v, out, s)
    }

    /// The operand precision of `attention`; see [`Backend::attention_precision`].
    fn attention_precision(&self, _s: AttnShape) -> AttnPrecision {
        AttnPrecision::Exact
    }

    /// The operand precision of `attention_sparse`; see [`Backend::attention_sparse_precision`].
    fn attention_sparse_precision(&self, _s: &AttnShape) -> AttnPrecision {
        AttnPrecision::Exact
    }

    /// Whether `attention` of this shape may run in a replayed graph step; see
    /// [`Backend::attention_replays`]. The portable kernels stage their position and caches for
    /// any shape, but a variant that routes some shapes to kernels taking them by value must
    /// refuse those. The default keeps the windows below 16 tokens that every variant stages.
    fn attention_replays(&self, s: AttnShape) -> bool {
        s.tokens < 16
    }

    /// Encodes K/V rows into caches; see [`KvStoreShape`]. Must be bit-exact with
    /// `velox_core::kv::encode_row`.
    fn kv_store(
        &self,
        k: &CudaBuffer,
        v: &CudaBuffer,
        k_cache: &mut CudaBuffer,
        v_cache: &mut CudaBuffer,
        s: KvStoreShape,
    ) -> Result<()> {
        portable::kv_store(k, v, k_cache, v_cache, s)
    }

    /// Decodes cache rows to f32; see [`Backend::kv_load`].
    fn kv_load(
        &self,
        k_cache: &CudaBuffer,
        v_cache: &CudaBuffer,
        k: &mut CudaBuffer,
        v: &mut CudaBuffer,
        s: KvStoreShape,
    ) -> Result<()> {
        portable::kv_load(k_cache, v_cache, k, v, s)
    }

    /// Packs a recurrent state; see [`Backend::state_pack`]. Must be bit-exact with
    /// `velox_core::state::pack`.
    fn state_pack(
        &self,
        src: &CudaBuffer,
        dst: &mut CudaBuffer,
        n: usize,
        fmt: StateFormat,
    ) -> Result<()> {
        portable::state_pack(src, dst, n, fmt)
    }

    /// Unpacks a recurrent state; see [`Backend::state_unpack`].
    fn state_unpack(
        &self,
        src: &CudaBuffer,
        dst: &mut CudaBuffer,
        n: usize,
        fmt: StateFormat,
    ) -> Result<()> {
        portable::state_unpack(src, dst, n, fmt)
    }

    /// `state_in`: advance from this state instead of `state` (which receives the result).
    fn conv1d_silu(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        state_in: Option<&CudaBuffer>,
        state: &mut CudaBuffer,
        out: &mut CudaBuffer,
        s: ConvShape,
    ) -> Result<()> {
        portable::conv1d_silu(x, weight, state_in, state, out, s)
    }

    fn gated_delta_net(
        &self,
        qkv: &CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        state_in: Option<&CudaBuffer>,
        state: &mut CudaBuffer,
        out: &mut CudaBuffer,
        s: GdnShape,
    ) -> Result<()> {
        portable::gated_delta_net(qkv, ab, a_log, dt_bias, state_in, state, out, s)
    }

    /// [`Backend::conv1d_silu_gated_delta_net`]: the two ops; variants fuse them at prefill widths.
    #[allow(clippy::too_many_arguments)]
    fn conv1d_silu_gated_delta_net(
        &self,
        x: &CudaBuffer,
        conv_weight: &CudaBuffer,
        conv_state: &mut CudaBuffer,
        conv_out: &mut CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        state: &mut CudaBuffer,
        out: &mut CudaBuffer,
        conv: ConvShape,
        gdn: GdnShape,
    ) -> Result<()> {
        self.conv1d_silu(x, conv_weight, None, conv_state, conv_out, conv)?;
        self.gated_delta_net(conv_out, ab, a_log, dt_bias, None, state, out, gdn)
    }

    /// [`Backend::fused_verify_rows`].
    fn fused_verify_rows(&self) -> usize {
        16
    }

    /// [`Backend::conv1d_silu_sessions`].
    fn conv1d_silu_sessions(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        windows: &[SessionWindow<'_, CudaBuffer>],
        out: &mut CudaBuffer,
        s: ConvShape,
    ) -> Result<()> {
        portable::conv1d_silu_sessions(x, weight, windows, out, s)
    }

    /// [`Backend::gated_delta_net_sessions`]: a launch per window unless the variant has one for
    /// all of them.
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_net_sessions(
        &self,
        qkv: &CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        windows: &[SessionWindow<'_, CudaBuffer>],
        out: &mut CudaBuffer,
        s: GdnShape,
    ) -> Result<()> {
        for w in windows {
            let s = GdnShape { row0: w.row0, tokens: w.tokens, ..s };
            self.gated_delta_net_out(qkv, ab, a_log, dt_bias, w.state, out, s)?;
        }
        Ok(())
    }

    /// [`Backend::gated_delta_net_out`]: outputs from `state_in`, no state written.
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_net_out(
        &self,
        qkv: &CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        state_in: &CudaBuffer,
        out: &mut CudaBuffer,
        s: GdnShape,
    ) -> Result<()> {
        portable::gated_delta_net_out(qkv, ab, a_log, dt_bias, state_in, out, s)
    }

    /// [`Backend::conv1d_silu_windows`].
    fn conv1d_silu_windows(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        state_in: &CudaBuffer,
        out: &mut CudaBuffer,
        s: ConvShape,
        windows: usize,
    ) -> Result<()> {
        portable::conv1d_silu_windows(x, weight, state_in, out, s, windows)
    }

    /// [`Backend::gated_delta_net_windows`].
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_net_windows(
        &self,
        qkv: &CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        state_in: &CudaBuffer,
        out: &mut CudaBuffer,
        s: GdnShape,
        windows: usize,
    ) -> Result<()> {
        portable::gated_delta_net_windows(qkv, ab, a_log, dt_bias, state_in, out, s, windows)
    }

    /// The operand precision of `attention_windows`; see [`Backend::attention_windows_precision`].
    fn attention_windows_precision(&self, _s: AttnShape) -> AttnPrecision {
        AttnPrecision::Exact
    }

    /// [`Backend::attention_windows`].
    fn attention_windows(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        s: AttnShape,
        window: usize,
    ) -> Result<()> {
        portable::attention_windows(q, k, v, out, s, window)
    }

    fn gdn_replay(
        &self,
        layers: &mut [GdnReplayLayer<'_, CudaBuffer>],
        conv: ConvShape,
        gdn: GdnShape,
    ) -> Result<()> {
        portable::gdn_replay(layers, conv, gdn)
    }

    fn attention_full(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        s: FullAttnShape,
    ) -> Result<()> {
        portable::attention_full(q, k, v, out, s)
    }

    /// [`Backend::attention_full_seqs`]; the default launches the portable kernel per sequence.
    fn attention_full_seqs(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        s: FullAttnShape,
        seqs: usize,
    ) -> Result<()> {
        portable::attention_full_seqs(q, k, v, out, s, seqs)
    }

    /// [`Backend::lookup_u8`]; the default is the portable kernel.
    fn lookup_u8(&self, src: &CudaBuffer, lut: &CudaBuffer, dst: &mut CudaBuffer, len: usize) -> Result<()> {
        portable::lookup_u8(src, lut, dst, len)
    }

    /// [`Backend::probe_pool`]; the default is the portable kernel.
    fn probe_pool(
        &self,
        u: &CudaBuffer,
        x: &CudaBuffer,
        out: &mut CudaBuffer,
        s: ProbePoolShape,
        seqs: usize,
    ) -> Result<()> {
        portable::probe_pool(u, x, out, s, seqs)
    }

    /// [`Backend::attention_pool`]; the default is the portable kernel.
    fn attention_pool(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        s: FullAttnShape,
        seqs: usize,
    ) -> Result<()> {
        portable::attention_pool(q, k, v, out, s, seqs)
    }

    /// Scratch lengths when this kernel set runs [`Backend::vit_layers`] for `shape` itself, else
    /// `None` (the default): the backend then composes the stack from its other ops.
    fn vit_scratch(&self, _shape: VitShape) -> Option<Vec<usize>> {
        None
    }

    /// [`Backend::vit_layers`] in this kernel set's own kernels, for shapes [`Self::vit_scratch`]
    /// accepted (with scratch of those lengths). Never called otherwise.
    fn vit_layers(
        &self,
        _x: &mut CudaBuffer,
        _layers: &[VitLayer<'_, CudaBuffer>],
        _shape: VitShape,
        _scratch: &mut [CudaBuffer],
    ) -> Result<()> {
        Err(Error::Unsupported("vit_layers kernels".into()))
    }

    /// [`Backend::vit_layers_rope`] in this kernel set's own kernels, for shapes (with `rope`)
    /// [`Self::vit_scratch`] accepted. `table` is the [`Backend::rope_table`] of the positions.
    fn vit_layers_rope(
        &self,
        _x: &mut CudaBuffer,
        _layers: &[VitLayer<'_, CudaBuffer>],
        _shape: VitShape,
        _table: &CudaBuffer,
        _rope: RopePosShape,
        _scratch: &mut [CudaBuffer],
    ) -> Result<()> {
        Err(Error::Unsupported("vit_layers_rope kernels".into()))
    }

    /// The operand precision of `attention_full`; see [`Backend::attention_full_precision`].
    fn attention_full_precision(&self, _s: FullAttnShape) -> AttnPrecision {
        AttnPrecision::Exact
    }

    fn layer_norm(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        bias: &CudaBuffer,
        y: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        portable::layer_norm(x, weight, bias, y, rows, dim, eps)
    }

    fn add_bias(
        &self,
        x: &mut CudaBuffer,
        bias: &CudaBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        portable::add_bias(x, bias, rows, dim)
    }

    fn snake_beta(
        &self,
        x: &mut CudaBuffer,
        alpha: &CudaBuffer,
        inv_beta: &CudaBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        portable::snake_beta(x, alpha, inv_beta, rows, dim)
    }

    fn gelu(&self, x: &mut CudaBuffer, len: usize, kind: GeluKind) -> Result<()> {
        portable::gelu(x, len, kind)
    }

    fn rope_positions(&self, x: &mut CudaBuffer, positions: &[u32], s: RopePosShape) -> Result<()> {
        portable::rope_positions(x, positions, s)
    }

    fn rope_table(&self, positions: &[u32], s: RopePosShape) -> Result<CudaBuffer> {
        portable::rope_table(positions, s)
    }

    fn add_bias_rope(
        &self,
        x: &mut CudaBuffer,
        bias: Option<&CudaBuffer>,
        table: &CudaBuffer,
        s: RopePosShape,
    ) -> Result<()> {
        portable::add_bias_rope(x, bias, table, s)
    }

    fn add_bias_gelu(
        &self,
        x: &mut CudaBuffer,
        bias: &CudaBuffer,
        rows: usize,
        dim: usize,
        kind: GeluKind,
    ) -> Result<()> {
        portable::add_bias_gelu(x, bias, rows, dim, kind)
    }

    #[allow(clippy::too_many_arguments)]
    fn add_bias_add_layer_norm(
        &self,
        acc: &mut CudaBuffer,
        x: &mut CudaBuffer,
        bias: &CudaBuffer,
        weight: &CudaBuffer,
        norm_bias: &CudaBuffer,
        y: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        portable::add_bias_add_layer_norm(acc, x, bias, weight, norm_bias, y, rows, dim, eps)
    }

    fn top_k(
        &self,
        x: &CudaBuffer,
        rows: usize,
        row_len: usize,
        limit: usize,
        k: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        portable::top_k(x, rows, row_len, limit, k)
    }

    fn log_softmax_gather(
        &self,
        x: &CudaBuffer,
        rows: usize,
        row_len: usize,
        limit: usize,
        ids: &[u32],
    ) -> Result<Vec<f32>> {
        portable::log_softmax_gather(x, rows, row_len, limit, ids)
    }

    fn concat_cols(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        out: &mut CudaBuffer,
        rows: usize,
        a_cols: usize,
        b_cols: usize,
    ) -> Result<()> {
        portable::concat_cols(a, b, out, rows, a_cols, b_cols)
    }

    fn split_cols(
        &self,
        src: &CudaBuffer,
        rows: usize,
        src_cols: usize,
        outs: &mut [(&mut CudaBuffer, usize, usize)],
    ) -> Result<()> {
        portable::split_cols(src, rows, src_cols, outs)
    }

    #[allow(clippy::too_many_arguments)]
    fn swiglu(
        &self,
        src: &CudaBuffer,
        rows: usize,
        src_cols: usize,
        gate: usize,
        up: usize,
        width: usize,
        out: &mut CudaBuffer,
    ) -> Result<()> {
        portable::swiglu(src, rows, src_cols, gate, up, width, out)
    }

    fn copy2d(&self, src: &CudaBuffer, dst: &mut CudaBuffer, shape: Copy2dShape) -> Result<()> {
        portable::copy2d(src, dst, shape)
    }

    fn transpose_heads(
        &self,
        x: &CudaBuffer,
        y: &mut CudaBuffer,
        rows: usize,
        a: usize,
        b: usize,
        dim: usize,
    ) -> Result<()> {
        portable::transpose_heads(x, y, rows, a, b, dim)
    }

    fn im2col_3x3s2(&self, x: &CudaBuffer, y: &mut CudaBuffer, shape: Im2colShape) -> Result<()> {
        portable::im2col_3x3s2(x, y, shape)
    }

    fn kv_scatter(
        &self,
        k: &CudaBuffer,
        v: &CudaBuffer,
        kp: &mut CudaBuffer,
        vp: &mut CudaBuffer,
        dst: &[u32],
        shape: PoolShape,
    ) -> Result<()> {
        portable::kv_scatter(k, v, kp, vp, dst, shape)
    }

    fn rope_cos_sin(
        &self,
        positions: &[u32],
        head_dim: usize,
        theta: f32,
        table: &mut CudaBuffer,
    ) -> Result<()> {
        portable::rope_cos_sin(positions, head_dim, theta, table)
    }

    #[allow(clippy::too_many_arguments)]
    fn qk_norm_rope_kv(
        &self,
        qkv: &CudaBuffer,
        qn: &CudaBuffer,
        kn: &CudaBuffer,
        table: &CudaBuffer,
        q_out: &mut CudaBuffer,
        kp: &mut CudaBuffer,
        vp: &mut CudaBuffer,
        dst: &[u32],
        shape: QkvRopeShape,
    ) -> Result<()> {
        portable::qk_norm_rope_kv(qkv, qn, kn, table, q_out, kp, vp, dst, shape)
    }

    fn attention_ranges(
        &self,
        q: &CudaBuffer,
        kp: &CudaBuffer,
        vp: &CudaBuffer,
        out: &mut CudaBuffer,
        ranges: &[(u32, u32)],
        shape: PoolShape,
    ) -> Result<()> {
        portable::attention_ranges(q, kp, vp, out, ranges, shape)
    }

    /// [`Backend::attention_causal_seqs`]; the default is the portable tiled kernel.
    fn attention_causal_seqs(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        starts: &[u32],
        shape: SeqsAttnShape,
    ) -> Result<()> {
        portable::attention_causal_seqs(q, k, v, out, starts, shape)
    }

    /// [`Backend::attention_prefix_seqs`]; the default is the portable tiled kernel. `Ok(false)`:
    /// no kernel for the shape (the backend then runs the host reference).
    fn attention_prefix_seqs(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        seqs: &[PrefixSeq],
        shape: SeqsAttnShape,
    ) -> Result<bool> {
        portable::attention_prefix_seqs(q, k, v, out, seqs, shape)
    }

    fn dyn_conv(
        &self,
        x: &CudaBuffer,
        base: &CudaBuffer,
        delta: &CudaBuffer,
        out: &mut CudaBuffer,
        shape: DynConvShape,
    ) -> Result<()> {
        portable::dyn_conv(x, base, delta, out, shape)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_block(
        &self,
        q: &CudaBuffer,
        k_ctx: &CudaBuffer,
        v_ctx: &CudaBuffer,
        k_blk: &CudaBuffer,
        v_blk: &CudaBuffer,
        out: &mut CudaBuffer,
        shape: BlockAttnShape,
    ) -> Result<()> {
        portable::attention_block(q, k_ctx, v_ctx, k_blk, v_blk, out, shape)
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_norm_groups(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        y: &mut CudaBuffer,
        rows: usize,
        groups: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        portable::rms_norm_groups(x, weight, y, rows, groups, dim, eps)
    }

    fn silu(&self, x: &mut CudaBuffer, len: usize) -> Result<()> {
        portable::silu(x, len)
    }

    fn hc_mix(
        &self,
        xn: &CudaBuffer,
        gate: &CudaBuffer,
        out: &mut CudaBuffer,
        rows: usize,
        streams: usize,
        dim: usize,
    ) -> Result<()> {
        portable::hc_mix(xn, gate, out, rows, streams, dim)
    }

    /// [`Backend::hc_lo`]: the fused portable kernel for rows <= 16 (exact activations), otherwise
    /// the ops in sequence (activations rounded as `linear` rounds them).
    #[allow(clippy::too_many_arguments)]
    fn hc_lo(
        &self,
        r: &mut CudaBuffer,
        norm: &CudaBuffer,
        down: &WeightView<'_, CudaBuffer>,
        mut inject: Option<(&WeightView<'_, CudaBuffer>, &mut CudaBuffer)>,
        combine: Option<HcCombineIn<'_, CudaBuffer>>,
        xn: &mut CudaBuffer,
        lo: &mut CudaBuffer,
        shape: HcPreShape,
    ) -> Result<()> {
        // The portable fused kernel reads r from every CTA, so the write-back runs first.
        if let Some(c) = combine {
            portable::hc_combine(r, c.y, c.inject, c.shape(&shape))?;
        }
        let fused_inject = inject.as_mut().map(|(w, inj)| (*w, &mut **inj));
        if portable::hc_lo(r, norm, down, fused_inject, xn, lo, shape)? {
            return Ok(());
        }
        // Prefill widths: the ops in sequence through this implementation's own `linear`, so a
        // variant's tuned GEMMs (and the weight's activation policy) serve the projections.
        let t = shape.rows;
        self.rms_norm_groups(r, norm, xn, t, shape.streams, shape.dim, shape.eps)?;
        self.linear(xn, down, lo, t)?;
        self.silu(lo, t * down.rows)?;
        if let Some((w, inj)) = inject {
            self.linear(xn, w, inj, t)?;
        }
        Ok(())
    }

    /// [`Backend::hc_mix_up`]: the fused portable kernel for rows <= 16 (`gate` untouched),
    /// otherwise `linear` into `gate` and `hc_mix`.
    fn hc_mix_up(
        &self,
        xn: &CudaBuffer,
        lo: &CudaBuffer,
        up: &WeightView<'_, CudaBuffer>,
        gate: &mut CudaBuffer,
        h: &mut CudaBuffer,
        shape: HcPreShape,
    ) -> Result<()> {
        if portable::hc_mix_up(xn, lo, up, gate, h, shape)? {
            return Ok(());
        }
        self.linear(lo, up, gate, shape.rows)?;
        self.hc_mix(xn, gate, h, shape.rows, shape.streams, shape.dim)
    }

    /// [`Backend::hc_premix`]: [`Self::hc_lo`] then [`Self::hc_mix_up`]; variants fuse them at
    /// prefill widths.
    #[allow(clippy::too_many_arguments)]
    fn hc_premix(
        &self,
        r: &mut CudaBuffer,
        norm: &CudaBuffer,
        down: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        inject: Option<(&WeightView<'_, CudaBuffer>, &mut CudaBuffer)>,
        combine: Option<HcCombineIn<'_, CudaBuffer>>,
        xn: &mut CudaBuffer,
        lo: &mut CudaBuffer,
        gate: &mut CudaBuffer,
        h: &mut CudaBuffer,
        shape: HcPreShape,
    ) -> Result<()> {
        self.hc_lo(r, norm, down, inject, combine, xn, lo, shape)?;
        self.hc_mix_up(xn, lo, up, gate, h, shape)
    }

    /// [`Backend::serves_hc_bf16r`]: none here; variants fuse the bf16 residual at prefill
    /// widths.
    fn serves_hc_bf16r(&self, shape: &HcPreShape) -> bool {
        let _ = shape;
        false
    }

    /// [`Backend::f32_to_bf16`].
    fn f32_to_bf16(&self, src: &CudaBuffer, dst: &mut CudaBuffer, n: usize) -> Result<()> {
        portable::f32_to_bf16(src, dst, n)
    }

    /// [`Backend::bf16_to_f32`].
    fn bf16_to_f32(&self, src: &CudaBuffer, dst: &mut CudaBuffer, n: usize) -> Result<()> {
        portable::bf16_to_f32(src, dst, n)
    }

    /// [`Backend::hc_premix_bf16r`]: conversions around [`Self::hc_combine`] and
    /// [`Self::hc_premix`].
    #[allow(clippy::too_many_arguments)]
    fn hc_premix_bf16r(
        &self,
        rb: &mut CudaBuffer,
        r: &mut CudaBuffer,
        r_live: bool,
        norm: &CudaBuffer,
        down: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        inject: Option<(&WeightView<'_, CudaBuffer>, &mut CudaBuffer)>,
        combine: Option<HcCombineIn<'_, CudaBuffer>>,
        xn: &mut CudaBuffer,
        lo: &mut CudaBuffer,
        gate: &mut CudaBuffer,
        h: &mut CudaBuffer,
        shape: HcPreShape,
    ) -> Result<()> {
        let n = shape.rows * shape.streams * shape.dim;
        if !r_live {
            self.bf16_to_f32(rb, r, n)?;
        }
        if let Some(c) = combine {
            self.hc_combine(r, c.y, c.inject, c.shape(&shape))?;
        }
        self.f32_to_bf16(r, rb, n)?;
        self.bf16_to_f32(rb, r, n)?;
        self.hc_premix(r, norm, down, up, inject, None, xn, lo, gate, h, shape)
    }

    fn hc_combine(
        &self,
        res: &mut CudaBuffer,
        y: &CudaBuffer,
        inject: &CudaBuffer,
        shape: HcCombineShape,
    ) -> Result<()> {
        portable::hc_combine(res, y, inject, shape)
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_gate(
        &self,
        key_n: &CudaBuffer,
        q_n: &CudaBuffer,
        value: &CudaBuffer,
        out: &mut CudaBuffer,
        rows: usize,
        streams: usize,
        dim: usize,
    ) -> Result<()> {
        portable::ple_gate(key_n, q_n, value, out, rows, streams, dim)
    }

    fn conv1d_dilated_silu(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        state: &mut CudaBuffer,
        out: &mut CudaBuffer,
        shape: DilatedConvShape,
    ) -> Result<()> {
        portable::conv1d_dilated_silu(x, weight, state, out, shape)
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_mix(
        &self,
        key_gv: &mut CudaBuffer,
        r: &CudaBuffer,
        value: &CudaBuffer,
        norm_key: &CudaBuffer,
        norm_query: &CudaBuffer,
        norm_conv: &CudaBuffer,
        xn: &mut CudaBuffer,
        q_scratch: &mut CudaBuffer,
        rows: usize,
        streams: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        portable::ple_mix(
            key_gv, r, value, norm_key, norm_query, norm_conv, xn, q_scratch, rows, streams, dim, eps,
        )
    }

    fn conv1d_dilated_silu_add(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        state: &mut CudaBuffer,
        r: &mut CudaBuffer,
        gv: &CudaBuffer,
        shape: DilatedConvShape,
    ) -> Result<()> {
        portable::conv1d_dilated_silu_add(x, weight, state, r, gv, shape)
    }

    fn sigmoid_scale_rows(
        &self,
        x: &mut CudaBuffer,
        gate: &CudaBuffer,
        shape: RowGateShape,
    ) -> Result<()> {
        portable::sigmoid_scale_rows(x, gate, shape)
    }

    fn sigmoid_scale_rows_add(
        &self,
        x: &mut CudaBuffer,
        gate: &CudaBuffer,
        add: &CudaBuffer,
        shape: RowGateShape,
    ) -> Result<()> {
        portable::sigmoid_scale_rows_add(x, gate, add, shape)
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_norm_sigmoid_gated(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        gate: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        portable::rms_norm_sigmoid_gated(x, weight, gate, rows, dim, eps, kind)
    }

    /// [`Backend::rms_norm_sigmoid_gated_linear`]: the two ops; variants fuse them at prefill widths.
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_sigmoid_gated_linear(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        gate: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        tokens: usize,
    ) -> Result<()> {
        self.rms_norm_sigmoid_gated(x, weight, gate, rows, dim, eps, kind)?;
        self.linear(gate, w, y, tokens)
    }

    /// See [`Backend::sigmoid_mul_linear`].
    fn sigmoid_mul_linear(
        &self,
        x: &mut CudaBuffer,
        gate: &CudaBuffer,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        tokens: usize,
    ) -> Result<()> {
        self.sigmoid_mul(x, gate, tokens * w.k)?;
        self.linear(x, w, y, tokens)
    }

    /// `Error::Unsupported` (nothing written) sends the call to the composed ops.
    fn norm_rope(
        &self,
        parts: &mut [NormRopePart<'_, '_, CudaBuffer>],
        shape: NormRopeShape,
    ) -> Result<()> {
        portable::norm_rope(parts, shape)
    }

    fn prev_gate(
        &self,
        packed: &CudaBuffer,
        bias: &CudaBuffer,
        out: &mut CudaBuffer,
        shape: PrevGateShape,
    ) -> Result<()> {
        portable::prev_gate(packed, bias, out, shape)
    }

    fn rms_residual_add(
        &self,
        x: &mut CudaBuffer,
        delta: &CudaBuffer,
        rms: &mut CudaBuffer,
        shape: RmsResidualShape,
    ) -> Result<()> {
        portable::rms_residual_add(x, delta, rms, shape)
    }

    fn moe_route(
        &self,
        logits: &CudaBuffer,
        ids: &mut CudaBuffer,
        weights: &mut CudaBuffer,
        counts: Option<&mut CudaBuffer>,
        shape: MoeRouteShape,
    ) -> Result<()> {
        portable::moe_route(logits, ids, weights, counts, shape)
    }

    /// Whether these kernels read experts in system RAM from staged copies at prefill widths
    /// (`velox_moe_stage.cuh`).
    fn moe_stages(&self) -> bool {
        false
    }

    /// See [`Backend::moe_scratch_len`]; an override must cover its own kernels' needs.
    fn moe_scratch_len(&self, bank: &ExpertBank<'_, CudaBuffer>, rows: usize, k: usize) -> usize {
        portable::moe_scratch_len(bank, rows, k)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_experts(
        &self,
        x: &CudaBuffer,
        ids: &CudaBuffer,
        weights: &CudaBuffer,
        bank: &ExpertBank<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        portable::moe_experts(x, ids, weights, bank, y, scratch, rows, k)
    }

    /// See [`Backend::moe_experts_act`].
    fn moe_experts_act(&self, _bank: &ExpertBank<'_, CudaBuffer>, _rows: usize) -> ActQuant {
        ActQuant::Exact
    }

    /// See [`Backend::serves_moe_experts_shared`].
    fn serves_moe_experts_shared(
        &self,
        _bank: &ExpertBank<'_, CudaBuffer>,
        _shared: &MoeSharedDown<'_, CudaBuffer>,
        _rows: usize,
        _k: usize,
    ) -> bool {
        false
    }

    /// See [`Backend::moe_experts_shared`]; called only for operands `serves_moe_experts_shared`
    /// accepted (CudaBackend validated the extents).
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_shared(
        &self,
        _x: &CudaBuffer,
        _ids: &CudaBuffer,
        _weights: &CudaBuffer,
        _bank: &ExpertBank<'_, CudaBuffer>,
        _shared: &MoeSharedDown<'_, CudaBuffer>,
        _y: &mut CudaBuffer,
        _scratch: &mut CudaBuffer,
        _rows: usize,
        _k: usize,
    ) -> Result<()> {
        Err(Error::Unsupported("moe_experts_shared".into()))
    }

    /// See [`Backend::fills_reserved_slots`].
    fn fills_reserved_slots(&self, _bank: &ExpertBank<'_, CudaBuffer>, _rows: usize) -> bool {
        false
    }

    /// See [`Backend::serves_moe_route_experts_shared`].
    fn serves_moe_route_experts_shared(
        &self,
        _bank: &ExpertBank<'_, CudaBuffer>,
        _shared: &MoeSharedDown<'_, CudaBuffer>,
        _route: MoeRouteShape,
    ) -> bool {
        false
    }

    /// See [`Backend::serves_moe_add`]: true only where this backend's `linear_row_gate` and
    /// `moe_experts_add` serve the shapes natively.
    #[allow(clippy::too_many_arguments)]
    fn serves_moe_add(
        &self,
        _bank: &ExpertBank<'_, CudaBuffer>,
        _gate: &WeightView<'_, CudaBuffer>,
        _up: &WeightView<'_, CudaBuffer>,
        _down: &WeightView<'_, CudaBuffer>,
        _rows: usize,
        _k: usize,
    ) -> bool {
        false
    }

    /// See [`Backend::linear_row_gate`]. `Unsupported` (nothing written): CudaBackend composes
    /// `linear` and `sigmoid_scale_rows`.
    #[allow(clippy::too_many_arguments)]
    fn linear_row_gate(
        &self,
        _x: &CudaBuffer,
        _w: &WeightView<'_, CudaBuffer>,
        _y: &mut CudaBuffer,
        _m: usize,
        _gate: &CudaBuffer,
        _shape: RowGateShape,
    ) -> Result<()> {
        Err(Error::Unsupported("linear_row_gate".into()))
    }

    /// See [`Backend::moe_experts_add`]: `y += moe_experts(x)`. `Unsupported` (y untouched):
    /// CudaBackend composes `moe_experts` and `add`.
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_add(
        &self,
        _x: &CudaBuffer,
        _ids: &CudaBuffer,
        _weights: &CudaBuffer,
        _bank: &ExpertBank<'_, CudaBuffer>,
        _y: &mut CudaBuffer,
        _scratch: &mut CudaBuffer,
        _rows: usize,
        _k: usize,
    ) -> Result<()> {
        Err(Error::Unsupported("moe_experts_add".into()))
    }

    /// See [`Backend::gdn_bf16`].
    fn gdn_bf16(&self, _tokens: usize) -> bool {
        false
    }

    /// See [`Backend::linears_bf16`]; called only where `gdn_bf16` holds (CudaBackend checked
    /// the extents, bf16 destinations at half the slots).
    fn linears_bf16(
        &self,
        _x: &CudaBuffer,
        _dsts: &mut [LinearDst<'_, '_, '_, CudaBuffer>],
        _bf16: u32,
        _m: usize,
    ) -> Result<()> {
        Err(Error::Unsupported("linears_bf16".into()))
    }

    /// See [`Backend::conv1d_silu_gated_delta_net_bf16`].
    #[allow(clippy::too_many_arguments)]
    fn conv1d_silu_gated_delta_net_bf16(
        &self,
        _x16: &CudaBuffer,
        _conv_weight: &CudaBuffer,
        _conv_state: &mut CudaBuffer,
        _ab: &CudaBuffer,
        _a_log: &CudaBuffer,
        _dt_bias: &CudaBuffer,
        _state: &mut CudaBuffer,
        _out16: &mut CudaBuffer,
        _conv: ConvShape,
        _gdn: GdnShape,
    ) -> Result<()> {
        Err(Error::Unsupported(
            "conv1d_silu_gated_delta_net_bf16".into(),
        ))
    }

    /// See [`Backend::rms_norm_sigmoid_gated_linear_bf16`].
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_sigmoid_gated_linear_bf16(
        &self,
        _x16: &CudaBuffer,
        _weight: &CudaBuffer,
        _gate16: &CudaBuffer,
        _rows: usize,
        _dim: usize,
        _eps: f32,
        _kind: NormKind,
        _w: &WeightView<'_, CudaBuffer>,
        _y: &mut CudaBuffer,
        _tokens: usize,
    ) -> Result<()> {
        Err(Error::Unsupported(
            "rms_norm_sigmoid_gated_linear_bf16".into(),
        ))
    }

    /// See [`Backend::moe_route_experts_shared`]; called only for operands
    /// `serves_moe_route_experts_shared` accepted (CudaBackend validated the extents).
    #[allow(clippy::too_many_arguments)]
    fn moe_route_experts_shared(
        &self,
        _x: &CudaBuffer,
        _logits: &CudaBuffer,
        _ids: &mut CudaBuffer,
        _weights: &mut CudaBuffer,
        _bank: &ExpertBank<'_, CudaBuffer>,
        _shared: &MoeSharedDown<'_, CudaBuffer>,
        _y: &mut CudaBuffer,
        _scratch: &mut CudaBuffer,
        _route: MoeRouteShape,
        _counts: Option<&mut CudaBuffer>,
    ) -> Result<()> {
        Err(Error::Unsupported("moe_route_experts_shared".into()))
    }

    /// See [`Backend::moe_route_experts_shared_begin`]; same operands as `moe_route_experts_shared`.
    #[allow(clippy::too_many_arguments)]
    fn moe_route_experts_shared_begin(
        &self,
        _x: &CudaBuffer,
        _logits: &CudaBuffer,
        _ids: &mut CudaBuffer,
        _weights: &mut CudaBuffer,
        _bank: &ExpertBank<'_, CudaBuffer>,
        _shared: &MoeSharedDown<'_, CudaBuffer>,
        _y: &mut CudaBuffer,
        _scratch: &mut CudaBuffer,
        _route: MoeRouteShape,
        _counts: Option<&mut CudaBuffer>,
        _live: Option<&CudaBuffer>,
    ) -> Result<bool> {
        Ok(false)
    }

    /// See [`Backend::moe_route_experts_shared_finish`]; only after a `begin` that returned true.
    #[allow(clippy::too_many_arguments)]
    fn moe_route_experts_shared_finish(
        &self,
        _x: &CudaBuffer,
        _logits: &CudaBuffer,
        _ids: &mut CudaBuffer,
        _weights: &mut CudaBuffer,
        _bank: &ExpertBank<'_, CudaBuffer>,
        _shared: &MoeSharedDown<'_, CudaBuffer>,
        _y: &mut CudaBuffer,
        _scratch: &mut CudaBuffer,
        _route: MoeRouteShape,
    ) -> Result<()> {
        Err(Error::Unsupported("moe_route_experts_shared_finish".into()))
    }

    fn qsa_pool(
        &self,
        raw: Option<&CudaBuffer>,
        weight: &CudaBuffer,
        positions: Option<&CudaBuffer>,
        pooled: &mut CudaBuffer,
        shape: QsaPoolShape,
    ) -> Result<()> {
        portable::qsa_pool(raw, weight, positions, pooled, shape)
    }

    fn store_rows_bf16(
        &self,
        src: &CudaBuffer,
        dst: &mut CudaBuffer,
        shape: StoreRowsShape,
    ) -> Result<()> {
        portable::store_rows_bf16(src, dst, shape)
    }

    #[allow(clippy::too_many_arguments)]
    fn kv_gather(
        &self,
        k: &CudaBuffer,
        v: &CudaBuffer,
        k_far: &CudaBuffer,
        v_far: &CudaBuffer,
        sel: &CudaBuffer,
        k_out: &mut CudaBuffer,
        v_out: &mut CudaBuffer,
        sel_out: &mut CudaBuffer,
        shape: KvGatherShape,
    ) -> Result<()> {
        portable::kv_gather(k, v, k_far, v_far, sel, k_out, v_out, sel_out, shape)
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_embed(
        &self,
        table: &CudaBuffer,
        lut: &CudaBuffer,
        ctl: &CudaBuffer,
        ids: &CudaBuffer,
        ids_offset: usize,
        hist_in: &CudaBuffer,
        hist_out: &mut CudaBuffer,
        out: &mut CudaBuffer,
        shape: PleEmbedShape,
    ) -> Result<()> {
        portable::ple_embed(
            table, lut, ctl, ids, ids_offset, hist_in, hist_out, out, shape,
        )
    }

    /// See [`Backend::ple_embed_ahead`]: the portable kernel on a side stream (outside graphs;
    /// CudaBackend checks).
    #[allow(clippy::too_many_arguments)]
    fn ple_embed_ahead(
        &self,
        table: &CudaBuffer,
        lut: &CudaBuffer,
        ctl: &CudaBuffer,
        ids: &CudaBuffer,
        ids_offset: usize,
        hist_in: &CudaBuffer,
        hist_out: &mut CudaBuffer,
        out: &mut CudaBuffer,
        shape: PleEmbedShape,
    ) -> Result<()> {
        portable::ple_embed_ahead(
            table, lut, ctl, ids, ids_offset, hist_in, hist_out, out, shape,
        )
    }

    /// See [`Backend::ple_join`].
    fn ple_join(&self) -> Result<()> {
        portable::ple_join()
    }

    fn qsa_select(
        &self,
        q: &CudaBuffer,
        pooled: &CudaBuffer,
        sel: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        shape: QsaSelectShape,
    ) -> Result<()> {
        portable::qsa_select(q, pooled, sel, scratch, shape)
    }

    fn qsa_select_windows(
        &self,
        q: &CudaBuffer,
        pooled: &CudaBuffer,
        sel: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        shape: QsaSelectShape,
        wlen: usize,
        wshift: usize,
    ) -> Result<()> {
        portable::qsa_select_windows(q, pooled, sel, scratch, shape, wlen, wshift)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_sparse(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        sel: &CudaBuffer,
        sel_len: usize,
        out: &mut CudaBuffer,
        shape: AttnShape,
    ) -> Result<()> {
        portable::attention_sparse(q, k, v, sel, sel_len, out, shape)
    }
}

/// Every op on the portable kernels; the CUDA kernel set of the generic variant on main.
pub struct PortableKernels;

impl CudaKernels for PortableKernels {}

thread_local! {
    /// Inside [`Backend::on_shared_kernels`].
    static SHARED_KERNELS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub struct CudaBackend {
    device: DeviceInfo,
    profile: Option<&'static DeviceProfile>,
    variant: &'static VariantInfo,
    kernels: Arc<dyn CudaKernels>,
    timing: Option<timing::Timing>,
    /// CUDA graph slots by key, and keys seen once (run eagerly as warm-up); `None` when graphs
    /// are off (op timing, or `VELOX_NO_GRAPHS`).
    graphs: Option<Mutex<GraphKeys>>,
}

#[derive(Default)]
struct GraphKeys {
    /// Slot of each segment key (a step's key, then `key | segment << 56`).
    slots: HashMap<u64, i32>,
    seen: HashSet<u64>,
    /// Static keys recorded at least once: later runs replay.
    recorded: HashSet<u64>,
    /// Each step's segment slots and when it last ran: a budget releases whole steps, so a
    /// replay never meets a missing segment.
    steps: HashMap<u64, GraphStep>,
    /// Released slots, reused before new ones.
    free: Vec<i32>,
    /// Fresh slots this instance has taken (see [`fresh_slot`]).
    next: i32,
    clock: u64,
    /// Device bytes recorded graphs may hold (0: unbounded).
    budget: usize,
    released: usize,
    /// `VELOX_GRAPH_REUSE`: new static steps adopt a sibling's graphs ([`GraphKeys::adopt`]).
    reuse: bool,
    /// Steps that took over a sibling's graphs ([`GraphKeys::adopt`]).
    adoptions: usize,
}

#[derive(Default)]
struct GraphStep {
    segs: Vec<i32>,
    used: u64,
    /// Slots adopted from a sibling step (see [`GraphKeys::adopt`]) not yet given to a segment,
    /// last segment first.
    adopted: Vec<i32>,
}

/// The operand checks of `moe_route_experts_shared` and its two halves.
#[allow(clippy::too_many_arguments)]
fn check_moe_route_shared(
    x: &CudaBuffer,
    logits: &CudaBuffer,
    ids: &CudaBuffer,
    weights: &CudaBuffer,
    bank: &ExpertBank<'_, CudaBuffer>,
    shared: &MoeSharedDown<'_, CudaBuffer>,
    y: &CudaBuffer,
    route: MoeRouteShape,
    counts: Option<&CudaBuffer>,
) -> Result<()> {
    let (rows, k) = (route.rows, route.k);
    check::moe_route(logits.len, ids.len, weights.len, counts.map(|c| c.len), &route)?;
    let bufs = (bank.records.len, bank.slots.len, bank.map.len);
    check::moe_experts(x.len, ids.len, weights.len, bank, bufs, y.len, rows, k)?;
    let s = &shared.shape;
    if s.rows != rows || s.dim != bank.hidden() || shared.down.rows != s.dim {
        return Err(Error::Shape(format!(
            "moe_route_experts_shared: gate shape {s:?}, down [{}, {}] for {rows} rows of hidden {}",
            shared.down.rows,
            shared.down.k,
            bank.hidden()
        )));
    }
    check::linear(shared.mid.len, &shared.down, shared.down.buf.len, y.len, rows)?;
    check::row_gate(y.len, shared.gate.len, s)
}

/// Default size of the kernel scratch arena (`VELOX_SCRATCH_ARENA_MIB`): Qwen4-35B-A3B's CUA
/// replay grew 340 MiB of scratch in all.
const SCRATCH_ARENA_MIB: usize = 512;

/// Bits 24..40 of a static step's key: its KV bucket (see `velox_core::graph_kv_index`).
const GRAPH_KV_BITS: u64 = 0xffff << 24;

/// Bits 40..56 of a step's key: the session (or sessions) whose buffers it binds.
const GRAPH_SESSION_BITS: u64 = 0xffff << 40;

/// A step of another session is adopted only when it has not run in this many graph runs.
const ADOPT_IDLE_RUNS: u64 = 256;

/// On unless `VELOX_GRAPH_REUSE` is "0" or empty: see [`GraphKeys::adopt`].
fn graph_reuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VELOX_GRAPH_REUSE").map_or(true, |v| !v.is_empty() && v != "0"))
}

impl GraphKeys {
    /// The slot of segment `seg_key` of step `step`, taking a free one (releasing the least
    /// recently run other step when all are taken). `None`: no slot.
    fn slot_for(&mut self, seg_key: u64, step: u64) -> Option<i32> {
        if let Some(&s) = self.slots.get(&seg_key) {
            return Some(s);
        }
        if !self.steps.contains_key(&step) {
            self.adopt(step);
        }
        if let Some(s) = self.steps.get_mut(&step).and_then(|st| st.adopted.pop()) {
            self.slots.insert(seg_key, s);
            return Some(s);
        }
        let s = match self.free.pop() {
            Some(s) => s,
            None => match fresh_slot() {
                Some(s) => {
                    self.next += 1;
                    s
                }
                None => {
                    let victim = self.lru(step)?;
                    self.release(victim).ok()?;
                    self.free.pop()?
                }
            },
        };
        self.slots.insert(seg_key, s);
        self.steps.entry(step).or_default().segs.push(s);
        Some(s)
    }

    /// With `VELOX_GRAPH_REUSE`: a static step about to record for the first time takes over
    /// the slots of the least recently run step whose key differs only in its KV bucket (same
    /// kind, shape and session), so its recording patches those executable graphs
    /// (cudaGraphExecUpdate) instead of instantiating new ones; the sibling records again when
    /// it next runs. Executable graphs then stay one per kind, shape and session. On the RTX
    /// 5090 Laptop under WSL, cudaGraphInstantiate spent 0.1–4 s per new graph (up to 62 s
    /// right after a long prefill) in a WDDM allocation call (D3DKMTCreateAllocation2), and
    /// once never returned; an update allocates nothing. A failed update falls back to
    /// instantiating, as before.
    ///
    /// Failing that, a sibling of another session (key bits 40..56: the same step over other
    /// buffers, which an update repoints) that has not run in the last [`ADOPT_IDLE_RUNS`] graph
    /// runs: graphs recorded for one lane (warm-up) then serve the others, and a new pair of
    /// lanes verifying together updates another pair's graphs instead of instantiating its own.
    /// A step still in use keeps its graphs, so lanes running side by side never take turns
    /// re-recording one.
    fn adopt(&mut self, step: u64) {
        if step & GRAPH_STATIC == 0 || !self.reuse {
            return;
        }
        let base = step & !GRAPH_KV_BITS;
        let other = step & !(GRAPH_KV_BITS | GRAPH_SESSION_BITS);
        let idle = self.clock.saturating_sub(ADOPT_IDLE_RUNS);
        let siblings = |same: bool| {
            self.steps
                .iter()
                .filter(move |(&k, st)| {
                    k != step
                        && k & GRAPH_STATIC != 0
                        && if same {
                            k & !GRAPH_KV_BITS == base
                        } else {
                            k & !(GRAPH_KV_BITS | GRAPH_SESSION_BITS) == other && st.used < idle
                        }
                })
                .min_by_key(|(_, st)| st.used)
                .map(|(&k, _)| k)
        };
        let Some(sibling) = siblings(true).or_else(|| siblings(false)) else {
            return;
        };
        let Some(st) = self.steps.remove(&sibling) else {
            return;
        };
        self.slots.retain(|_, s| !st.segs.contains(s));
        self.recorded.remove(&sibling);
        let mut adopted = st.segs.clone();
        adopted.reverse();
        self.steps.insert(
            step,
            GraphStep {
                segs: st.segs,
                used: st.used,
                adopted,
            },
        );
        self.adoptions += 1;
        if std::env::var_os("VELOX_GRAPH_DEBUG").is_some() {
            eprintln!(
                "[graph] step {step:#x} adopts the graphs of {sibling:#x} ({} adoptions)",
                self.adoptions
            );
        }
    }

    fn touch(&mut self, step: u64) {
        self.clock += 1;
        let clock = self.clock;
        if let Some(st) = self.steps.get_mut(&step) {
            st.used = clock;
        }
    }

    /// The least recently run step other than `keep`.
    fn lru(&self, keep: u64) -> Option<u64> {
        self.steps
            .iter()
            .filter(|(&k, _)| k != keep)
            .min_by_key(|(_, st)| st.used)
            .map(|(&k, _)| k)
    }

    /// Releases every segment graph of `step`; its next run records again.
    fn release(&mut self, step: u64) -> Result<()> {
        let Some(st) = self.steps.remove(&step) else {
            return Ok(());
        };
        self.slots.retain(|_, s| !st.segs.contains(s));
        self.recorded.remove(&step);
        for s in st.segs {
            // SAFETY: `s` is a slot this map handed out (in the shim's range).
            status(unsafe { ffi::velox_cuda_graph_release(s) }, "graph release")?;
            self.free.push(s);
        }
        self.released += 1;
        Ok(())
    }

    /// Releases least recently run steps other than `keep` while graphs hold over the budget.
    fn enforce(&mut self, keep: u64) -> Result<()> {
        if self.budget == 0 {
            return Ok(());
        }
        // SAFETY: plain query.
        while unsafe { ffi::velox_cuda_graph_bytes() } > self.budget {
            let Some(victim) = self.lru(keep) else { break };
            self.release(victim)?;
        }
        Ok(())
    }
}

/// Device memory the driver gets for the graphs requests record (`velox_cuda_graph_ahead`). Runs of
/// 300 chats four at once took 16 to 22 MiB more than warm-up had left.
const GRAPHS_AHEAD: usize = 96 << 20;

/// Graph slots the shim keeps (`kGraphSlots`).
const GRAPH_SLOTS: i32 = 4096;

/// A slot no backend of this process has taken yet. The shim's slots are process-wide while each
/// backend keeps its own [`GraphKeys`]: two engines in one process (`serve --asr-gguf`) each
/// numbering from 0 overwrote each other's executable graphs and staging regions (CUDA error 700).
/// Slots a backend frees go back to its own free list only.
fn fresh_slot() -> Option<i32> {
    static NEXT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
    NEXT.try_update(
        std::sync::atomic::Ordering::Relaxed,
        std::sync::atomic::Ordering::Relaxed,
        |n| (n < GRAPH_SLOTS).then_some(n + 1),
    )
    .ok()
}

/// What this thread is doing inside [`Backend::graph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphMode {
    None,
    /// Recording: ops launch into the capture and stage per-call values in the step's region.
    Capture,
    /// Re-running a static step's host code: ops only stage their per-call values; the recorded
    /// graph is launched afterwards.
    Replay,
}

/// The KV bucket (in keys) a static graph step's key carries, while one is recorded or replayed.
/// Bytes of one virtual-memory chunk on the current device (0: none).
fn vm_chunk_bytes() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        if std::env::var_os("VELOX_NO_VMM").is_some() {
            return 0;
        }
        let mut b = 0usize;
        // SAFETY: out-pointer to a live local.
        match unsafe { ffi::velox_vmm_granularity(&mut b) } {
            0 => b,
            _ => 0,
        }
    })
}

pub(crate) fn static_kv_bucket() -> Option<usize> {
    if graph_mode() == GraphMode::None {
        return None;
    }
    let key = GRAPH_SEG.with(std::cell::Cell::get).0;
    (key & GRAPH_STATIC != 0).then(|| ((key >> 24) & 0xffff) as usize * velox_core::GRAPH_KV_BUCKET)
}

thread_local! {
    static GRAPH_MODE: std::cell::Cell<GraphMode> = const { std::cell::Cell::new(GraphMode::None) };
    /// The step being recorded or replayed: its key, current segment and that segment's slot.
    static GRAPH_SEG: std::cell::Cell<(u64, u64, i32)> = const { std::cell::Cell::new((0, 0, -1)) };
    /// Inside `graph_group`: replays are held and launched together at its end.
    static GRAPH_DEFER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn graph_mode() -> GraphMode {
    GRAPH_MODE.with(std::cell::Cell::get)
}

fn set_graph_mode(m: GraphMode) {
    GRAPH_MODE.with(|c| c.set(m));
}

/// Ops whose launches a replay skips return this.
trait Skipped {
    fn skipped() -> Self;
}

impl Skipped for Result<()> {
    fn skipped() -> Self {
        Ok(())
    }
}

/// `moe_route_experts_shared_begin`: the op that follows is skipped as well, whichever it is.
impl Skipped for Result<bool> {
    fn skipped() -> Self {
        Ok(true)
    }
}

impl<T> Skipped for Result<Vec<T>> {
    fn skipped() -> Self {
        Err(Error::Backend(
            "host readback inside a replayed graph step".into(),
        ))
    }
}

impl CudaBackend {
    /// Makes `device` current and binds the variant's kernels to it.
    pub fn new(
        device: DeviceInfo,
        profile: Option<&'static DeviceProfile>,
        variant: &'static VariantInfo,
        kernels: Arc<dyn CudaKernels>,
    ) -> Result<Self> {
        // SAFETY: plain value argument.
        status(
            unsafe { ffi::velox_cuda_set_device(device.index) },
            "cudaSetDevice",
        )?;
        // Kernel scratch grows from an arena set aside now, while the device is still empty:
        // under WSL a cudaMalloc once the attention pool has filled the device took up to 11 s
        // mid-request (Qwen4 CUA prefill). VELOX_SCRATCH_ARENA_MIB sizes it (0: none).
        let arena_mib = std::env::var("VELOX_SCRATCH_ARENA_MIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(SCRATCH_ARENA_MIB);
        // SAFETY: plain value argument; the arena is optional, so a failure only logs.
        let code = unsafe { ffi::velox_cuda_scratch_reserve(arena_mib << 20) };
        if code != 0 {
            eprintln!("cuda: scratch arena of {arena_mib} MiB not reserved (code {code})");
        }
        let timing = timing::Timing::from_env();
        Ok(CudaBackend {
            device,
            profile,
            variant,
            kernels,
            graphs: (timing.is_none() && std::env::var_os("VELOX_NO_GRAPHS").is_none()).then(
                || {
                    Mutex::new(GraphKeys {
                        reuse: graph_reuse(),
                        ..GraphKeys::default()
                    })
                },
            ),
            timing,
        })
    }

    pub fn device(&self) -> &DeviceInfo {
        &self.device
    }

    /// The kernels this thread's ops run on: the variant's, or the shared ones inside
    /// [`Backend::on_shared_kernels`].
    fn kernels(&self) -> &dyn CudaKernels {
        if SHARED_KERNELS.get() {
            &shared::SharedKernels
        } else {
            &*self.kernels
        }
    }

    /// Runs an op; a replay skips it (its launches are in the recorded graph).
    fn timed<T: Skipped>(&self, op: &str, f: impl FnOnce() -> T) -> T {
        if graph_mode() == GraphMode::Replay {
            return T::skipped();
        }
        self.staged(op, f)
    }

    /// Runs an op that stages per-call values: a replay runs it too (it returns after staging).
    fn staged<T>(&self, op: &str, f: impl FnOnce() -> T) -> T {
        match &self.timing {
            Some(t) => t.time(op, f),
            None => f(),
        }
    }
}

/// Queues `data` for upload through a pinned ring and returns its device address. The address
/// stays valid for kernels queued right after this call (the ring is recycled only after a stream
/// synchronize), so it suits per-call inputs such as token ids, not persistent data.
pub(crate) fn stage(data: &[u8]) -> Result<*const c_void> {
    let mut d: *mut c_void = std::ptr::null_mut();
    // SAFETY: the shim copies `data` into pinned memory before returning.
    status(
        unsafe { ffi::velox_cuda_stage(data.as_ptr().cast(), data.len(), &mut d) },
        "stage upload",
    )?;
    Ok(d)
}

/// Uploads raw bytes into a fresh buffer of `ceil(len / 4)` f32 slots (tail zeroed).
pub(crate) fn upload_raw(data: &[u8]) -> Result<CudaBuffer> {
    let buf = CudaBuffer::new(data.len().div_ceil(4))?;
    if !data.is_empty() {
        // SAFETY: buf holds at least data.len() bytes.
        status(
            unsafe { ffi::velox_cuda_htod(buf.ptr.cast(), data.as_ptr().cast(), data.len()) },
            "upload",
        )?;
    }
    Ok(buf)
}

/// An int8 twin must hold the `slots` its layout takes (0: no such twin here).
fn check_q8_twin(what: &str, twin: &CudaBuffer, slots: usize) -> Result<()> {
    if slots == 0 || twin.len < slots {
        return Err(Error::Shape(format!(
            "{what}: int8 twin of {} slots, layout needs {slots}",
            twin.len
        )));
    }
    Ok(())
}

impl Backend for CudaBackend {
    fn top_k(
        &self,
        x: &CudaBuffer,
        rows: usize,
        row_len: usize,
        limit: usize,
        k: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        self.timed("top_k", || self.kernels().top_k(x, rows, row_len, limit, k))
    }

    fn top_k_queue(
        &self,
        x: &CudaBuffer,
        rows: usize,
        row_len: usize,
        limit: usize,
        k: usize,
        slot: usize,
    ) -> Result<bool> {
        portable::top_k_queue(x, rows, row_len, limit, k, slot)
    }

    fn top_k_wait(&self, rows: usize, limit: usize, k: usize, slot: usize) -> Result<Option<Vec<Vec<(u32, f32)>>>> {
        portable::top_k_wait(rows, limit, k, slot)
    }

    fn log_softmax_gather(
        &self,
        x: &CudaBuffer,
        rows: usize,
        row_len: usize,
        limit: usize,
        ids: &[u32],
    ) -> Result<Vec<f32>> {
        self.timed("log_softmax_gather", || {
            self.kernels()
                .log_softmax_gather(x, rows, row_len, limit, ids)
        })
    }

    fn concat_cols(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        out: &mut CudaBuffer,
        rows: usize,
        a_cols: usize,
        b_cols: usize,
    ) -> Result<()> {
        check::concat_cols(a.len, b.len, out.len, rows, a_cols, b_cols)?;
        self.timed("concat_cols", || {
            self.kernels().concat_cols(a, b, out, rows, a_cols, b_cols)
        })
    }

    fn split_cols(
        &self,
        src: &CudaBuffer,
        rows: usize,
        src_cols: usize,
        outs: &mut [(&mut CudaBuffer, usize, usize)],
    ) -> Result<()> {
        self.timed("split_cols", || {
            self.kernels().split_cols(src, rows, src_cols, outs)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn swiglu(
        &self,
        src: &CudaBuffer,
        rows: usize,
        src_cols: usize,
        gate: usize,
        up: usize,
        width: usize,
        out: &mut CudaBuffer,
    ) -> Result<()> {
        check::swiglu(src.len, rows, src_cols, gate, up, width, out.len)?;
        self.timed("swiglu", || {
            self.kernels()
                .swiglu(src, rows, src_cols, gate, up, width, out)
        })
    }

    fn linears(
        &self,
        x: &CudaBuffer,
        xb: Option<&CudaBuffer>,
        xq: Option<(&CudaBuffer, u32)>,
        dsts: &mut [LinearDst<'_, '_, '_, CudaBuffer>],
        scratch: &mut CudaBuffer,
        m: usize,
    ) -> Result<()> {
        if !self.kernels().serves_linears(dsts, m) {
            return velox_core::backend::linears_composed(self, x, dsts, scratch, m);
        }
        for d in dsts.iter() {
            for p in d.parts {
                // A column range is checked as a view of `ld` rows over the destination.
                check::linear(x.len, &p.w, p.w.buf.len, d.y.len, m)?;
                if p.col + p.w.rows > d.ld || d.y.len < m * d.ld {
                    return Err(Error::Shape(format!(
                        "linears: columns {}..{} of {} x {} in {} values",
                        p.col,
                        p.col + p.w.rows,
                        m,
                        d.ld,
                        d.y.len
                    )));
                }
            }
        }
        let op = format!("linears m={}", if m <= 16 { "<=16" } else { ">16" });
        let k = dsts
            .iter()
            .flat_map(|d| d.parts.iter())
            .map(|p| p.w.k)
            .max()
            .unwrap_or(0);
        if let Some(xb) = xb {
            check::elementwise("linears bf16 twin", &[xb.len * 2], m * k)?;
        }
        if let Some((xq, layout)) = xq {
            check_q8_twin("linears", xq, self.kernels().int8_twin_slots(m, k, layout))?;
        }
        self.timed(&op, || self.kernels().linears(x, xb, xq, dsts, m))
    }

    fn bf16_twins(&self) -> bool {
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn add_rms_norm_twin(
        &self,
        acc: &mut CudaBuffer,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        y: &mut CudaBuffer,
        yb: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        check::rms_norm(acc.len, weight.len, y.len, rows, dim)?;
        check::elementwise("add_rms_norm", &[x.len], rows * dim)?;
        check::elementwise("add_rms_norm twin", &[yb.len * 2], rows * dim)?;
        self.timed("add_rms_norm", || {
            self.kernels()
                .add_rms_norm_twin(acc, x, weight, y, yb, rows, dim, eps, kind)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_norm_gated_twin(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        gate: &mut CudaBuffer,
        gb: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        check::rms_norm(x.len, weight.len, gate.len, rows, dim)?;
        check::elementwise("rms_norm_gated twin", &[gb.len * 2], rows * dim)?;
        self.timed("rms_norm_gated", || {
            self.kernels()
                .rms_norm_gated_twin(x, weight, gate, gb, rows, dim, eps, kind)
        })
    }

    fn sigmoid_mul_twin(
        &self,
        x: &mut CudaBuffer,
        gate: &CudaBuffer,
        xb: &mut CudaBuffer,
        len: usize,
    ) -> Result<()> {
        check::elementwise("sigmoid_mul", &[x.len, gate.len], len)?;
        check::elementwise("sigmoid_mul twin", &[xb.len * 2], len)?;
        self.timed("sigmoid_mul", || {
            self.kernels().sigmoid_mul_twin(x, gate, xb, len)
        })
    }

    fn takes_bf16(&self, w: &WeightView<'_, CudaBuffer>, m: usize) -> bool {
        self.kernels().takes_bf16(w, m)
    }

    fn linear_bf16(
        &self,
        xb: &CudaBuffer,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        m: usize,
    ) -> Result<()> {
        if !self.kernels().takes_bf16(w, m) {
            return Err(Error::Unsupported("linear_bf16 view".into()));
        }
        check::linear(xb.len * 2, w, w.buf.len, y.len, m)?;
        let op = format!(
            "linear {} m={} bf16 in",
            w.format.name(),
            if m <= 16 { "<=16" } else { ">16" }
        );
        self.timed(&op, || self.kernels().linear_bf16(xb, w, y, m))
    }

    fn swiglu_twin(
        &self,
        gate: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        m: usize,
    ) -> bool {
        self.kernels().swiglu_twin(gate, up, m)
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_swiglu_twin(
        &self,
        xb: &CudaBuffer,
        gate: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        out: &mut CudaBuffer,
        outb: &mut CudaBuffer,
        m: usize,
    ) -> Result<()> {
        if !self.kernels().swiglu_twin(gate, up, m) {
            return Err(Error::Unsupported("linear_swiglu_twin views".into()));
        }
        check::linear(xb.len * 2, gate, gate.buf.len, out.len, m)?;
        check::linear(xb.len * 2, up, up.buf.len, out.len, m)?;
        check::elementwise("linear_swiglu twin", &[outb.len * 2], m * gate.rows)?;
        let op = format!(
            "linear_swiglu {} m={m} [{}x{}] twin",
            gate.format.name(),
            gate.rows,
            gate.k
        );
        self.timed(&op, || {
            self.kernels().linear_swiglu_twin(xb, gate, up, out, outb, m)
        })
    }

    fn int8_twin_layout(&self, w: &WeightView<'_, CudaBuffer>, m: usize) -> Option<u32> {
        self.kernels().int8_twin_layout(w, m)
    }

    fn int8_twin_slots(&self, m: usize, k: usize, layout: u32) -> usize {
        self.kernels().int8_twin_slots(m, k, layout)
    }

    fn add_rms_norm_q8(
        &self,
        acc: &mut CudaBuffer,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        y: &mut CudaBuffer,
        yq: &mut CudaBuffer,
        layout: u32,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        check::rms_norm(acc.len, weight.len, y.len, rows, dim)?;
        check::elementwise("add_rms_norm", &[x.len], rows * dim)?;
        check_q8_twin(
            "add_rms_norm",
            yq,
            self.kernels().int8_twin_slots(rows, dim, layout),
        )?;
        self.timed("add_rms_norm", || {
            self.kernels()
                .add_rms_norm_q8(acc, x, weight, y, yq, layout, rows, dim, eps, kind)
        })
    }

    fn linear_q8(
        &self,
        xq: &CudaBuffer,
        layout: u32,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        m: usize,
    ) -> Result<()> {
        if self.kernels().int8_twin_layout(w, m) != Some(layout) {
            return Err(Error::Unsupported("linear_q8 view".into()));
        }
        check_q8_twin("linear", xq, self.kernels().int8_twin_slots(m, w.k, layout))?;
        check::linear(m * w.k, w, w.buf.len, y.len, m)?;
        let op = format!("linear {} m=>16 q8 in", w.format.name());
        self.timed(&op, || self.kernels().linear_q8(xq, layout, w, y, m))
    }

    fn linear_swiglu_q8(
        &self,
        xq: &CudaBuffer,
        layout: u32,
        gate: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        out: &mut CudaBuffer,
        m: usize,
    ) -> Result<()> {
        if self.kernels().int8_twin_layout(gate, m) != Some(layout) {
            return Err(Error::Unsupported("linear_swiglu_q8 views".into()));
        }
        check_q8_twin(
            "linear_swiglu",
            xq,
            self.kernels().int8_twin_slots(m, gate.k, layout),
        )?;
        check::linear(m * gate.k, gate, gate.buf.len, out.len, m)?;
        check::linear(m * up.k, up, up.buf.len, out.len, m)?;
        let op = format!(
            "linear_swiglu {} m={m} [{}x{}] q8 twin",
            gate.format.name(),
            gate.rows,
            gate.k
        );
        self.timed(&op, || {
            self.kernels().linear_swiglu_q8(xq, layout, gate, up, out, m)
        })
    }

    fn linear_swiglu(
        &self,
        x: &CudaBuffer,
        gate: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        out: &mut CudaBuffer,
        m: usize,
        scratch: &mut CudaBuffer,
    ) -> Result<()> {
        check::linear(x.len, gate, gate.buf.len, out.len, m)?;
        check::linear(x.len, up, up.buf.len, out.len, m)?;
        if self.kernels().linear_swiglu_act(gate, up, m).is_some() {
            let op = format!(
                "linear_swiglu {} m={m} [{}x{}]",
                gate.format.name(),
                gate.rows,
                gate.k
            );
            return self.timed(&op, || self.kernels().linear_swiglu(x, gate, up, out, m));
        }
        velox_core::backend::linear_swiglu_composed(self, x, gate, up, out, m, scratch)
    }

    fn swiglu_down(
        &self,
        x: &CudaBuffer,
        gate: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        down: &WeightView<'_, CudaBuffer>,
        mid: &mut CudaBuffer,
        y: &mut CudaBuffer,
        m: usize,
        scratch: &mut CudaBuffer,
    ) -> Result<()> {
        // VELOX_SWIGLU_DOWN=0: always the two calls (A/B; the fused kernel is bit-identical).
        static FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fused = *FUSED.get_or_init(|| std::env::var("VELOX_SWIGLU_DOWN").map_or(true, |v| v != "0"));
        if fused && self.kernels().linear_swiglu_act(gate, up, m).is_some() {
            check::linear(x.len, gate, gate.buf.len, mid.len, m)?;
            check::linear(x.len, up, up.buf.len, mid.len, m)?;
            check::linear(mid.len, down, down.buf.len, y.len, m)?;
            let op = format!(
                "swiglu_down {} m={m} [{}x{}]",
                gate.format.name(),
                gate.rows,
                gate.k
            );
            match self.timed(&op, || self.kernels().swiglu_down(x, gate, up, down, y, m)) {
                Err(Error::Unsupported(_)) => {}
                r => return r,
            }
        }
        self.linear_swiglu(x, gate, up, mid, m, scratch)?;
        self.linear(mid, down, y, m)
    }

    fn fuses_swiglu(
        &self,
        gate: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        m: usize,
    ) -> bool {
        self.kernels().linear_swiglu_act(gate, up, m).is_some()
    }

    fn linear_swiglu_act(
        &self,
        gate: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        m: usize,
    ) -> ActQuant {
        self.kernels()
            .linear_swiglu_act(gate, up, m)
            .unwrap_or_else(|| match velox_core::backend::swiglu_pair(gate, up) {
                Some((both, _, _)) => self.linear_act(&both, m),
                None => self.linear_act(gate, m),
            })
    }

    fn in_weight_memory<T>(&self, load: impl FnOnce() -> T) -> T {
        /// Restores the thread's setting, also when `load` panics.
        struct Scope(i32);
        impl Drop for Scope {
            fn drop(&mut self) {
                // SAFETY: plain value argument.
                unsafe { ffi::velox_cuda_weight_memory(self.0) };
            }
        }
        // SAFETY: plain value argument.
        let _scope = Scope(unsafe { ffi::velox_cuda_weight_memory(1) });
        load()
    }

    fn on_shared_kernels<T>(&self, run: impl FnOnce() -> T) -> T {
        /// Restores the thread's setting, also when `run` panics.
        struct Scope(bool);
        impl Drop for Scope {
            fn drop(&mut self) {
                SHARED_KERNELS.set(self.0);
                // SAFETY: plain value argument.
                unsafe { ffi::velox_cuda_shared_kernels(i32::from(self.0)) };
            }
        }
        let _scope = Scope(SHARED_KERNELS.replace(true));
        // SAFETY: plain value argument.
        unsafe { ffi::velox_cuda_shared_kernels(1) };
        run()
    }

    fn runs_shared_kernels(&self) -> bool {
        SHARED_KERNELS.get()
    }

    fn release_unused_memory(&self) -> Result<()> {
        // SAFETY: no arguments; waits for this thread's work and trims the pool.
        status(unsafe { ffi::velox_cuda_pool_release() }, "pool release")
    }

    fn forget_graphs(&self) -> Result<()> {
        let Some(graphs) = &self.graphs else {
            return Ok(());
        };
        let mut g = graphs
            .lock()
            .map_err(|_| Error::Backend("graph keys poisoned".into()))?;
        let steps: Vec<u64> = g.steps.keys().copied().collect();
        for s in steps {
            g.release(s)?;
        }
        g.seen.clear();
        g.recorded.clear();
        Ok(())
    }

    fn graph(&self, key: u64, f: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        let Some(graphs) = &self.graphs else {
            return f();
        };
        if graph_mode() != GraphMode::None || SHARED_KERNELS.get() {
            // Nested steps run inside the enclosing recording. A step on the shared kernels must
            // not replay one recorded on the card's own.
            return f();
        }
        let defer = GRAPH_DEFER.with(std::cell::Cell::get);
        if defer {
            // Only replays are held: anything else (an eager run, a recording, which may release
            // slots) first launches what is held.
            let held_ok = graphs
                .lock()
                .map_err(|_| Error::Backend("graph keys poisoned".into()))
                .map(|g| g.recorded.contains(&key) && g.slots.contains_key(&key))?;
            if !held_ok {
                // SAFETY: plain launch of held replays on this thread.
                status(unsafe { ffi::velox_cuda_graph_launch_deferred() }, "graph launch")?;
            }
        }
        // The first run of a key is eager: lazy allocations and caches settle outside capture.
        let (slot, replay) = {
            let mut g = graphs
                .lock()
                .map_err(|_| Error::Backend("graph keys poisoned".into()))?;
            if g.seen.insert(key) {
                (None, false)
            } else {
                let slot = g.slot_for(key, key);
                g.touch(key);
                (slot, key & GRAPH_STATIC != 0 && g.recorded.contains(&key))
            }
        };
        let Some(slot) = slot else {
            return f();
        };
        let mode = if replay {
            GraphMode::Replay
        } else {
            GraphMode::Capture
        };
        // VELOX_GRAPH_LOG: every recording (not replay) with its key and host time, to find
        // steps that record mid-request.
        let logged = (!replay && std::env::var_os("VELOX_GRAPH_LOG").is_some()).then(std::time::Instant::now);
        // SAFETY: slot is in the shim's range (checked above).
        let begun = unsafe {
            if replay {
                ffi::velox_cuda_graph_replay_begin(slot)
            } else {
                ffi::velox_cuda_graph_begin(slot)
            }
        };
        status(begun, "graph begin")?;
        set_graph_mode(mode);
        GRAPH_SEG.with(|c| c.set((key, 0, slot)));
        let r = f();
        set_graph_mode(GraphMode::None);
        if let Err(e) = r {
            // SAFETY: ends the capture or replay begun above.
            unsafe { ffi::velox_cuda_graph_abort() };
            if replay {
                // Forget the recording: the next run records again.
                if let Ok(mut g) = graphs.lock() {
                    g.recorded.remove(&key);
                }
            }
            return Err(e);
        }
        // The last segment (see `graph_break`) is the one still open.
        let slot = GRAPH_SEG.with(std::cell::Cell::get).2;
        // SAFETY: slot is in the shim's range and its graph was begun above.
        let launched = unsafe {
            if replay && defer {
                // Earlier segments (if any) went out on the stream already; the held one forks
                // after them.
                ffi::velox_cuda_graph_replay_defer(slot)
            } else if replay {
                ffi::velox_cuda_graph_replay_launch(slot)
            } else {
                ffi::velox_cuda_graph_end_launch(slot)
            }
        };
        status(launched, "graph launch")?;
        if let Some(t) = logged {
            eprintln!(
                "[graph] record {key:#018x} (static {}, kv bucket {}) {:.1} ms",
                key & GRAPH_STATIC != 0,
                ((key >> 24) & 0xffff) as usize * velox_core::GRAPH_KV_BUCKET,
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        if !replay {
            let mut g = graphs
                .lock()
                .map_err(|_| Error::Backend("graph keys poisoned".into()))?;
            if key & GRAPH_STATIC != 0 {
                g.recorded.insert(key);
            }
            g.enforce(key)?;
        }
        Ok(())
    }

    fn graph_break(&self) -> Result<()> {
        let (Some(graphs), mode) = (&self.graphs, graph_mode()) else {
            return Ok(());
        };
        if mode == GraphMode::None {
            return Ok(());
        }
        let (key, seg, slot) = GRAPH_SEG.with(std::cell::Cell::get);
        if seg + 1 >= 128 {
            return Ok(()); // the step stays one graph from here
        }
        let next_key = key | (seg + 1) << 56;
        let next = graphs
            .lock()
            .map_err(|_| Error::Backend("graph keys poisoned".into()))?
            .slot_for(next_key, key);
        let Some(next) = next else {
            return Ok(()); // out of slots: the step stays one graph
        };
        // SAFETY: both slots are in the shim's range; the current one was begun by `graph`.
        let r = unsafe {
            if mode == GraphMode::Replay {
                status(ffi::velox_cuda_graph_replay_launch(slot), "graph launch")
                    .and_then(|()| status(ffi::velox_cuda_graph_replay_begin(next), "graph begin"))
            } else {
                status(ffi::velox_cuda_graph_end_launch(slot), "graph launch")
                    .and_then(|()| status(ffi::velox_cuda_graph_begin(next), "graph begin"))
            }
        };
        GRAPH_SEG.with(|c| c.set((key, seg + 1, next)));
        r
    }

    fn graph_group(&self, f: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        if self.graphs.is_none() || graph_mode() != GraphMode::None || GRAPH_DEFER.with(std::cell::Cell::get) {
            return f();
        }
        GRAPH_DEFER.with(|c| c.set(true));
        let r = f();
        GRAPH_DEFER.with(|c| c.set(false));
        if let Err(e) = r {
            // SAFETY: clears this thread's held replays.
            unsafe { ffi::velox_cuda_graph_drop_deferred() };
            return Err(e);
        }
        // SAFETY: launches this thread's held replays (each on a side stream when several).
        status(unsafe { ffi::velox_cuda_graph_launch_deferred() }, "graph launch")
    }

    fn fused_verify_rows(&self) -> usize {
        self.kernels().fused_verify_rows()
    }

    fn graph_branches(&self, n: usize, f: &mut dyn FnMut(usize) -> Result<()>) -> Result<()> {
        if n < 2 || graph_mode() != GraphMode::Capture {
            return (0..n).try_for_each(f);
        }
        // SAFETY: `graph` is capturing on this thread's stream; an error ends that capture.
        let step = |at: i32| status(unsafe { ffi::velox_cuda_graph_branch(at) }, "graph branch");
        for i in 0..n {
            step(i32::from(i > 0))?;
            f(i)?;
        }
        step(2)
    }

    fn scratch_lane(&self, lane: usize) {
        // SAFETY: sets a thread-local index.
        unsafe { ffi::velox_cuda_set_scratch_bank((lane & 15) as i32) };
    }

    fn set_graph_budget(&self, bytes: usize) {
        if let Some(Ok(mut g)) = self.graphs.as_ref().map(Mutex::lock) {
            g.budget = bytes;
        }
    }

    fn graph_stats(&self) -> (usize, usize, usize) {
        match self.graphs.as_ref().map(Mutex::lock) {
            // SAFETY: plain query.
            Some(Ok(g)) => (
                g.steps.len(),
                unsafe { ffi::velox_cuda_graph_bytes() },
                g.released,
            ),
            _ => (0, 0, 0),
        }
    }

    fn mem_info(&self) -> Option<(usize, usize)> {
        mem_info().ok().map(|(f, t)| (f as usize, t as usize))
    }

    fn device_allocs(&self) -> Option<(usize, usize, usize)> {
        use std::sync::atomic::Ordering::Relaxed;
        Some((
            BUFFER_BYTES.load(Relaxed),
            BUFFER_PEAK.load(Relaxed),
            CHUNK_BYTES.load(Relaxed),
        ))
    }

    fn host_pinned(&self) -> Option<velox_core::backend::HostPinned> {
        use std::sync::atomic::Ordering::Relaxed;
        let (reserved, reserved_free) = HOST_ARENA
            .lock()
            .map_or((0, 0), |a| (a.pinned(), a.free_bytes + a.room()));
        Some(velox_core::backend::HostPinned {
            reserved,
            reserved_free,
            outside: HOST_OUTSIDE_BYTES.load(Relaxed),
            outside_buffers: HOST_OUTSIDE_BUFFERS.load(Relaxed),
        })
    }

    fn device_in_use(&self) -> Option<usize> {
        let (mut used, mut total) = (0usize, 0usize);
        // SAFETY: out-pointers to live locals.
        match unsafe { ffi::velox_nvml_used(&mut used, &mut total) } {
            0 => Some(used),
            _ => self.mem_info().map(|(free, total)| total - free),
        }
    }

    fn copy2d(&self, src: &CudaBuffer, dst: &mut CudaBuffer, shape: Copy2dShape) -> Result<()> {
        check::copy2d(src.len, dst.len, &shape)?;
        self.staged("copy2d", || self.kernels().copy2d(src, dst, shape))
    }

    fn transpose_heads(
        &self,
        x: &CudaBuffer,
        y: &mut CudaBuffer,
        rows: usize,
        a: usize,
        b: usize,
        dim: usize,
    ) -> Result<()> {
        check::transpose_heads(x.len, y.len, rows, a, b, dim)?;
        self.staged("transpose_heads", || {
            self.kernels().transpose_heads(x, y, rows, a, b, dim)
        })
    }

    fn conv2d(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        bias: Option<&CudaBuffer>,
        y: &mut CudaBuffer,
        shape: Conv2dShape,
    ) -> Result<()> {
        check::conv2d(x.len, weight.len, bias.map(|b| b.len), y.len, &shape)?;
        self.staged("conv2d", || self.kernels().conv2d(x, weight, bias, y, shape))
    }

    fn conv2d_f16(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        bias: Option<&CudaBuffer>,
        y: &mut CudaBuffer,
        shape: Conv2dShape,
    ) -> Result<()> {
        check::conv2d_f16(x.len, weight.len, bias.map(|b| b.len), y.len, &shape)?;
        self.staged("conv2d_f16", || self.kernels().conv2d_f16(x, weight, bias, y, shape))
    }

    fn max_pool2d(&self, x: &CudaBuffer, y: &mut CudaBuffer, shape: Conv2dShape) -> Result<()> {
        check::max_pool2d(x.len, y.len, &shape)?;
        self.staged("max_pool2d", || self.kernels().max_pool2d(x, y, shape))
    }

    fn upsample_bilinear(
        &self,
        x: &CudaBuffer,
        y: &mut CudaBuffer,
        shape: UpsampleShape,
    ) -> Result<()> {
        check::upsample_bilinear(x.len, y.len, &shape)?;
        self.staged("upsample_bilinear", || {
            self.kernels().upsample_bilinear(x, y, shape)
        })
    }

    fn deform_sample(
        &self,
        x: &CudaBuffer,
        offsets: &CudaBuffer,
        y: &mut CudaBuffer,
        shape: DeformShape,
    ) -> Result<()> {
        check::deform_sample(x.len, offsets.len, y.len, &shape)?;
        self.staged("deform_sample", || {
            self.kernels().deform_sample(x, offsets, y, shape)
        })
    }

    fn activate(&self, x: &CudaBuffer, y: &mut CudaBuffer, f: Activation, n: usize) -> Result<()> {
        check::activate(x.len, y.len, n)?;
        self.staged("activate", || self.kernels().activate(x, y, f, n))
    }

    fn im2col_3x3s2(&self, x: &CudaBuffer, y: &mut CudaBuffer, shape: Im2colShape) -> Result<()> {
        check::im2col_3x3s2(x.len, y.len, &shape)?;
        self.staged("im2col_3x3s2", || self.kernels().im2col_3x3s2(x, y, shape))
    }

    fn kv_scatter(
        &self,
        k: &CudaBuffer,
        v: &CudaBuffer,
        kp: &mut CudaBuffer,
        vp: &mut CudaBuffer,
        dst: &[u32],
        shape: PoolShape,
    ) -> Result<()> {
        check::kv_scatter(k.len, v.len, kp.len, vp.len, dst, &shape)?;
        self.staged("kv_scatter", || {
            self.kernels().kv_scatter(k, v, kp, vp, dst, shape)
        })
    }

    fn rope_cos_sin(
        &self,
        positions: &[u32],
        head_dim: usize,
        theta: f32,
        table: &mut CudaBuffer,
    ) -> Result<()> {
        check::rope_cos_sin(table.len, positions.len(), head_dim)?;
        self.staged("rope_cos_sin", || {
            self.kernels().rope_cos_sin(positions, head_dim, theta, table)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn qk_norm_rope_kv(
        &self,
        qkv: &CudaBuffer,
        qn: &CudaBuffer,
        kn: &CudaBuffer,
        table: &CudaBuffer,
        q_out: &mut CudaBuffer,
        kp: &mut CudaBuffer,
        vp: &mut CudaBuffer,
        dst: &[u32],
        shape: QkvRopeShape,
    ) -> Result<()> {
        check::qk_norm_rope_kv(
            [
                qkv.len, qn.len, kn.len, table.len, q_out.len, kp.len, vp.len,
            ],
            dst,
            &shape,
        )?;
        self.staged("qk_norm_rope_kv", || {
            self.kernels()
                .qk_norm_rope_kv(qkv, qn, kn, table, q_out, kp, vp, dst, shape)
        })
    }

    fn attention_ranges(
        &self,
        q: &CudaBuffer,
        kp: &CudaBuffer,
        vp: &CudaBuffer,
        out: &mut CudaBuffer,
        ranges: &[(u32, u32)],
        shape: PoolShape,
    ) -> Result<()> {
        check::attention_ranges(q.len, kp.len, vp.len, out.len, ranges, &shape)?;
        self.staged("attention_ranges", || {
            self.kernels().attention_ranges(q, kp, vp, out, ranges, shape)
        })
    }

    fn attention_causal_seqs(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        starts: &[u32],
        shape: SeqsAttnShape,
    ) -> Result<()> {
        check::attention_causal_seqs(q.len, k.len, v.len, out.len, starts, &shape)?;
        self.staged("attention_causal_seqs", || {
            self.kernels().attention_causal_seqs(q, k, v, out, starts, shape)
        })
    }

    fn attention_prefix_seqs(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        seqs: &[PrefixSeq],
        shape: SeqsAttnShape,
    ) -> Result<()> {
        check::attention_prefix_seqs(q.len, k.len, v.len, out.len, seqs, &shape)?;
        if self.staged("attention_prefix_seqs", || {
            self.kernels().attention_prefix_seqs(q, k, v, out, seqs, shape)
        })? {
            return Ok(());
        }
        // No kernel for this head size: the host reference.
        self.synchronize()?;
        let fetch = |b: &CudaBuffer| -> Result<Vec<f32>> {
            let mut h = vec![0f32; b.len];
            self.download(b, &mut h)?;
            Ok(h)
        };
        let (qh, kh, vh) = (fetch(q)?, fetch(k)?, fetch(v)?);
        let o = velox_core::backend::attention_prefix_seqs_host(&qh, &kh, &vh, seqs, shape);
        self.write_at(out, 0, &o)
    }

    fn dyn_conv(
        &self,
        x: &CudaBuffer,
        base: &CudaBuffer,
        delta: &CudaBuffer,
        out: &mut CudaBuffer,
        shape: DynConvShape,
    ) -> Result<()> {
        check::dyn_conv(x.len, base.len, delta.len, out.len, &shape)?;
        self.timed("dyn_conv", || {
            self.kernels().dyn_conv(x, base, delta, out, shape)
        })
    }

    fn attention_block(
        &self,
        q: &CudaBuffer,
        k_ctx: &CudaBuffer,
        v_ctx: &CudaBuffer,
        k_blk: &CudaBuffer,
        v_blk: &CudaBuffer,
        out: &mut CudaBuffer,
        shape: BlockAttnShape,
    ) -> Result<()> {
        check::attention_block(
            q.len, k_ctx.len, v_ctx.len, k_blk.len, v_blk.len, out.len, &shape,
        )?;
        self.staged("attention block", || {
            self.kernels()
                .attention_block(q, k_ctx, v_ctx, k_blk, v_blk, out, shape)
        })
    }

    fn serves_attention_block_sessions(&self, shape: BlockAttnShape) -> bool {
        portable::serves_attention_block_sessions(&shape)
    }

    fn attention_block_sessions(
        &self,
        q: &CudaBuffer,
        windows: &[BlockWindow<'_, CudaBuffer>],
        k_blk: &CudaBuffer,
        v_blk: &CudaBuffer,
        out: &mut CudaBuffer,
        shape: BlockAttnShape,
    ) -> Result<()> {
        self.staged("attention block sessions", || {
            portable::attention_block_sessions(q, windows, k_blk, v_blk, out, shape)
        })
    }

    fn write_at(&self, dst: &mut CudaBuffer, offset: usize, data: &[f32]) -> Result<()> {
        check::copy(data.len(), 0, dst.len, offset, data.len())?;
        if data.is_empty() {
            return Ok(());
        }
        if graph_mode() != GraphMode::None {
            // Inside a step: the values go to the step's staging region (a replay refreshes them
            // there) and a recorded copy moves them.
            // SAFETY: an f32 slice viewed as its bytes.
            let bytes =
                unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
            let src = stage(bytes)?;
            if graph_mode() == GraphMode::Replay {
                return Ok(());
            }
            // SAFETY: the destination range was validated; src holds data.len() * 4 bytes.
            return status(
                unsafe { ffi::velox_cuda_dtod(dst.ptr.add(offset).cast(), src, data.len() * 4) },
                "write_at (staged)",
            );
        }
        // SAFETY: the destination range was validated; the driver stages pageable sources before
        // returning, so `data` may be reused right away.
        status(
            unsafe {
                ffi::velox_cuda_htod_async(
                    dst.ptr.add(offset).cast(),
                    data.as_ptr().cast(),
                    data.len() * 4,
                )
            },
            "write_at",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_norm_groups(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        y: &mut CudaBuffer,
        rows: usize,
        groups: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        check::rms_norm_groups(x.len, weight.len, y.len, rows, groups, dim)?;
        self.timed("rms_norm_groups", || {
            self.kernels()
                .rms_norm_groups(x, weight, y, rows, groups, dim, eps)
        })
    }

    fn silu(&self, x: &mut CudaBuffer, len: usize) -> Result<()> {
        check::elementwise("silu", &[x.len], len)?;
        self.timed("silu", || self.kernels().silu(x, len))
    }

    fn hc_mix(
        &self,
        xn: &CudaBuffer,
        gate: &CudaBuffer,
        out: &mut CudaBuffer,
        rows: usize,
        streams: usize,
        dim: usize,
    ) -> Result<()> {
        check::hc_mix(xn.len, gate.len, out.len, rows, streams, dim)?;
        self.timed("hc_mix", || {
            self.kernels().hc_mix(xn, gate, out, rows, streams, dim)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_lo(
        &self,
        r: &mut CudaBuffer,
        norm: &CudaBuffer,
        down: &WeightView<'_, CudaBuffer>,
        inject: Option<(&WeightView<'_, CudaBuffer>, &mut CudaBuffer)>,
        combine: Option<HcCombineIn<'_, CudaBuffer>>,
        xn: &mut CudaBuffer,
        lo: &mut CudaBuffer,
        shape: HcPreShape,
    ) -> Result<()> {
        check::hc_lo(
            r.len,
            norm.len,
            down,
            down.buf.len,
            inject.as_ref().map(|(w, inj)| (*w, w.buf.len, inj.len)),
            combine.map(|c| (c.y.len, c.inject.len, c.shape(&shape))),
            xn.len,
            lo.len,
            &shape,
        )?;
        self.timed("hc_lo", || {
            self.kernels()
                .hc_lo(r, norm, down, inject, combine, xn, lo, shape)
        })
    }

    fn hc_mix_up(
        &self,
        xn: &CudaBuffer,
        lo: &CudaBuffer,
        up: &WeightView<'_, CudaBuffer>,
        gate: &mut CudaBuffer,
        h: &mut CudaBuffer,
        shape: HcPreShape,
    ) -> Result<()> {
        check::hc_mix_up(xn.len, lo.len, up, up.buf.len, gate.len, h.len, &shape)?;
        self.timed("hc_mix_up", || {
            self.kernels().hc_mix_up(xn, lo, up, gate, h, shape)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_premix(
        &self,
        r: &mut CudaBuffer,
        norm: &CudaBuffer,
        down: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        inject: Option<(&WeightView<'_, CudaBuffer>, &mut CudaBuffer)>,
        combine: Option<HcCombineIn<'_, CudaBuffer>>,
        xn: &mut CudaBuffer,
        lo: &mut CudaBuffer,
        gate: &mut CudaBuffer,
        h: &mut CudaBuffer,
        shape: HcPreShape,
    ) -> Result<()> {
        check::hc_lo(
            r.len,
            norm.len,
            down,
            down.buf.len,
            inject.as_ref().map(|(w, inj)| (*w, w.buf.len, inj.len)),
            combine.map(|c| (c.y.len, c.inject.len, c.shape(&shape))),
            xn.len,
            lo.len,
            &shape,
        )?;
        check::hc_mix_up(xn.len, lo.len, up, up.buf.len, gate.len, h.len, &shape)?;
        self.timed("hc_premix", || {
            self.kernels()
                .hc_premix(r, norm, down, up, inject, combine, xn, lo, gate, h, shape)
        })
    }

    fn serves_hc_bf16r(&self, shape: &HcPreShape) -> bool {
        self.kernels().serves_hc_bf16r(shape)
    }

    fn f32_to_bf16(&self, src: &CudaBuffer, dst: &mut CudaBuffer, n: usize) -> Result<()> {
        check::bf16_packed("f32_to_bf16", src.len, dst.len, n)?;
        self.timed("f32_to_bf16", || self.kernels().f32_to_bf16(src, dst, n))
    }

    fn bf16_to_f32(&self, src: &CudaBuffer, dst: &mut CudaBuffer, n: usize) -> Result<()> {
        check::bf16_packed("bf16_to_f32", dst.len, src.len, n)?;
        self.timed("bf16_to_f32", || self.kernels().bf16_to_f32(src, dst, n))
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_premix_bf16r(
        &self,
        rb: &mut CudaBuffer,
        r: &mut CudaBuffer,
        r_live: bool,
        norm: &CudaBuffer,
        down: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        inject: Option<(&WeightView<'_, CudaBuffer>, &mut CudaBuffer)>,
        combine: Option<HcCombineIn<'_, CudaBuffer>>,
        xn: &mut CudaBuffer,
        lo: &mut CudaBuffer,
        gate: &mut CudaBuffer,
        h: &mut CudaBuffer,
        shape: HcPreShape,
    ) -> Result<()> {
        if r_live && combine.is_some() {
            return Err(Error::Shape(
                "hc_premix_bf16r: a write-back needs the residual in rb".into(),
            ));
        }
        check::hc_lo(
            r.len,
            norm.len,
            down,
            down.buf.len,
            inject.as_ref().map(|(w, inj)| (*w, w.buf.len, inj.len)),
            combine.map(|c| (c.y.len, c.inject.len, c.shape(&shape))),
            xn.len,
            lo.len,
            &shape,
        )?;
        check::hc_mix_up(xn.len, lo.len, up, up.buf.len, gate.len, h.len, &shape)?;
        let n = shape.rows * shape.streams * shape.dim;
        check::bf16_packed("hc_premix_bf16r rb", r.len, rb.len, n)?;
        self.timed("hc_premix", || {
            self.kernels().hc_premix_bf16r(
                rb, r, r_live, norm, down, up, inject, combine, xn, lo, gate, h, shape,
            )
        })
    }

    fn hc_combine(
        &self,
        res: &mut CudaBuffer,
        y: &CudaBuffer,
        inject: &CudaBuffer,
        shape: HcCombineShape,
    ) -> Result<()> {
        check::hc_combine(res.len, y.len, inject.len, &shape)?;
        self.timed("hc_combine", || {
            self.kernels().hc_combine(res, y, inject, shape)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_gate(
        &self,
        key_n: &CudaBuffer,
        q_n: &CudaBuffer,
        value: &CudaBuffer,
        out: &mut CudaBuffer,
        rows: usize,
        streams: usize,
        dim: usize,
    ) -> Result<()> {
        check::ple_gate(key_n.len, q_n.len, value.len, out.len, rows, streams, dim)?;
        self.timed("ple_gate", || {
            self.kernels()
                .ple_gate(key_n, q_n, value, out, rows, streams, dim)
        })
    }

    fn conv1d_dilated_silu(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        state: &mut CudaBuffer,
        out: &mut CudaBuffer,
        shape: DilatedConvShape,
    ) -> Result<()> {
        check::conv1d_dilated(x.len, weight.len, state.len, out.len, &shape)?;
        // Stages its state for graph steps: runs (to stage) in replays too.
        self.staged("conv1d_dilated_silu", || {
            self.kernels()
                .conv1d_dilated_silu(x, weight, state, out, shape)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_mix(
        &self,
        key_gv: &mut CudaBuffer,
        r: &CudaBuffer,
        value: &CudaBuffer,
        norm_key: &CudaBuffer,
        norm_query: &CudaBuffer,
        norm_conv: &CudaBuffer,
        xn: &mut CudaBuffer,
        q_scratch: &mut CudaBuffer,
        rows: usize,
        streams: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        check::ple_mix(
            key_gv.len,
            r.len,
            value.len,
            [norm_key.len, norm_query.len, norm_conv.len],
            xn.len,
            q_scratch.len,
            rows,
            streams,
            dim,
        )?;
        self.timed("ple_mix", || {
            self.kernels().ple_mix(
                key_gv, r, value, norm_key, norm_query, norm_conv, xn, q_scratch, rows, streams, dim, eps,
            )
        })
    }

    fn conv1d_dilated_silu_add(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        state: &mut CudaBuffer,
        r: &mut CudaBuffer,
        gv: &CudaBuffer,
        conv: &mut CudaBuffer,
        shape: DilatedConvShape,
    ) -> Result<()> {
        check::conv1d_dilated(x.len, weight.len, state.len, conv.len, &shape)?;
        check::elementwise("conv1d_dilated_silu_add", &[r.len, gv.len], shape.tokens * shape.channels)?;
        // Stages its state for graph steps: runs (to stage) in replays too.
        self.staged("conv1d_dilated_silu_add", || {
            self.kernels().conv1d_dilated_silu_add(x, weight, state, r, gv, shape)
        })
    }

    fn sigmoid_scale_rows(
        &self,
        x: &mut CudaBuffer,
        gate: &CudaBuffer,
        shape: RowGateShape,
    ) -> Result<()> {
        check::row_gate(x.len, gate.len, &shape)?;
        self.timed("sigmoid_scale_rows", || {
            self.kernels().sigmoid_scale_rows(x, gate, shape)
        })
    }

    fn sigmoid_scale_rows_add(
        &self,
        x: &mut CudaBuffer,
        gate: &CudaBuffer,
        add: &CudaBuffer,
        shape: RowGateShape,
    ) -> Result<()> {
        check::row_gate(x.len, gate.len, &shape)?;
        check::elementwise("sigmoid_scale_rows_add", &[add.len], shape.rows * shape.dim)?;
        self.timed("sigmoid_scale_rows_add", || {
            self.kernels().sigmoid_scale_rows_add(x, gate, add, shape)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_norm_sigmoid_gated(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        gate: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        check::rms_norm(x.len, weight.len, gate.len, rows, dim)?;
        self.timed("rms_norm_sigmoid_gated", || {
            self.kernels()
                .rms_norm_sigmoid_gated(x, weight, gate, rows, dim, eps, kind)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_norm_sigmoid_gated_linear(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        gate: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        tokens: usize,
    ) -> Result<()> {
        check::rms_norm(x.len, weight.len, gate.len, rows, dim)?;
        check::linear(gate.len, w, w.buf.len, y.len, tokens)?;
        self.timed("rms_norm_sigmoid_gated_linear", || {
            self.kernels().rms_norm_sigmoid_gated_linear(
                x, weight, gate, rows, dim, eps, kind, w, y, tokens,
            )
        })
    }

    fn sigmoid_mul_linear(
        &self,
        x: &mut CudaBuffer,
        gate: &CudaBuffer,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        tokens: usize,
    ) -> Result<()> {
        check::elementwise("sigmoid_mul_linear", &[x.len, gate.len], tokens * w.k)?;
        check::linear(x.len, w, w.buf.len, y.len, tokens)?;
        self.timed("sigmoid_mul_linear", || {
            self.kernels().sigmoid_mul_linear(x, gate, w, y, tokens)
        })
    }

    fn norm_rope(
        &self,
        parts: &mut [NormRopePart<'_, '_, CudaBuffer>],
        shape: NormRopeShape,
    ) -> Result<()> {
        for p in parts.iter() {
            check::norm_rope_part(p.x.len, p.norm.map(|(w, _)| w.len), p.y.len, p, &shape)?;
        }
        // Staged: a replay refreshes the positions and output offsets.
        match self.staged("norm_rope", || self.kernels().norm_rope(parts, shape)) {
            Err(Error::Unsupported(_)) => {
                velox_core::backend::norm_rope_composed(self, parts, shape)
            }
            r => r,
        }
    }

    fn dspine2(&self, op: velox_core::dspine2::Dsp2Op<'_, CudaBuffer>) -> Result<()> {
        let mut op = op;
        self.timed(dspine2::name(&op), || match self.kernels().dspine2(&mut op) {
            Err(Error::Unsupported(_)) => dspine2::run(op),
            r => r,
        })
    }

    fn flexglue(&self, op: velox_core::flexglue::FlexOp<'_, CudaBuffer>) -> Result<()> {
        self.timed(op.name(), || flexglue::run(op))
    }

    fn prev_gate(
        &self,
        packed: &CudaBuffer,
        bias: &CudaBuffer,
        out: &mut CudaBuffer,
        shape: PrevGateShape,
    ) -> Result<()> {
        check::prev_gate(packed.len, bias.len, out.len, &shape)?;
        self.timed("prev_gate", || {
            self.kernels().prev_gate(packed, bias, out, shape)
        })
    }

    fn rms_residual_add(
        &self,
        x: &mut CudaBuffer,
        delta: &CudaBuffer,
        rms: &mut CudaBuffer,
        shape: RmsResidualShape,
    ) -> Result<()> {
        check::rms_residual(x.len, delta.len, rms.len, &shape)?;
        self.timed("rms_residual_add", || {
            self.kernels().rms_residual_add(x, delta, rms, shape)
        })
    }

    fn moe_route(
        &self,
        logits: &CudaBuffer,
        ids: &mut CudaBuffer,
        weights: &mut CudaBuffer,
        counts: Option<&mut CudaBuffer>,
        shape: MoeRouteShape,
    ) -> Result<()> {
        check::moe_route(
            logits.len,
            ids.len,
            weights.len,
            counts.as_ref().map(|c| c.len),
            &shape,
        )?;
        self.timed("moe_route", || {
            self.kernels().moe_route(logits, ids, weights, counts, shape)
        })
    }

    fn moe_lendable_slots(&self, bank: &ExpertBank<'_, CudaBuffer>) -> Result<usize> {
        if self.kernels.moe_stages() || shared::stages(bank) {
            Ok(stage::place(bank))
        } else {
            Ok(0)
        }
    }

    fn moe_lend_slots(&self, lend: bool) -> Result<()> {
        stage::lend(lend)
    }

    fn moe_map_written(&self, map: &CudaBuffer, slots: &[i32]) {
        stage::map_written(map, slots);
    }

    fn moe_uses_lent_slots(&self) -> bool {
        SHARED_KERNELS.get() || self.kernels.moe_stages()
    }

    fn moe_bank_whole(&self, whole: bool) -> Result<bool> {
        stage::whole(whole);
        Ok(true)
    }

    fn moe_scratch_len(&self, bank: &ExpertBank<'_, CudaBuffer>, rows: usize, k: usize) -> usize {
        // Enough for the shared kernels too, whichever kernels the step runs on.
        let shared = shared::SharedKernels.moe_scratch_len(bank, rows.min(SHARED_KERNEL_ROWS), k);
        self.kernels.moe_scratch_len(bank, rows, k).max(shared)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_experts(
        &self,
        x: &CudaBuffer,
        ids: &CudaBuffer,
        weights: &CudaBuffer,
        bank: &ExpertBank<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        let bufs = (bank.records.len, bank.slots.len, bank.map.len);
        check::moe_experts(x.len, ids.len, weights.len, bank, bufs, y.len, rows, k)?;
        self.timed("moe_experts", || {
            self.kernels()
                .moe_experts(x, ids, weights, bank, y, scratch, rows, k)
        })
    }

    fn moe_experts_act(&self, bank: &ExpertBank<'_, CudaBuffer>, rows: usize) -> ActQuant {
        self.kernels().moe_experts_act(bank, rows)
    }

    fn serves_moe_experts_shared(
        &self,
        bank: &ExpertBank<'_, CudaBuffer>,
        shared: &MoeSharedDown<'_, CudaBuffer>,
        rows: usize,
        k: usize,
    ) -> bool {
        self.kernels().serves_moe_experts_shared(bank, shared, rows, k)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_experts_shared(
        &self,
        x: &CudaBuffer,
        ids: &CudaBuffer,
        weights: &CudaBuffer,
        bank: &ExpertBank<'_, CudaBuffer>,
        shared: &MoeSharedDown<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        let bufs = (bank.records.len, bank.slots.len, bank.map.len);
        check::moe_experts(x.len, ids.len, weights.len, bank, bufs, y.len, rows, k)?;
        let s = &shared.shape;
        if s.rows != rows || s.dim != bank.hidden() || shared.down.rows != s.dim {
            return Err(Error::Shape(format!(
                "moe_experts_shared: gate shape {s:?}, down [{}, {}] for {rows} rows of hidden {}",
                shared.down.rows,
                shared.down.k,
                bank.hidden()
            )));
        }
        check::linear(shared.mid.len, &shared.down, shared.down.buf.len, y.len, rows)?;
        check::row_gate(y.len, shared.gate.len, s)?;
        if !self.kernels().serves_moe_experts_shared(bank, shared, rows, k) {
            return Err(Error::Unsupported("moe_experts_shared operands".into()));
        }
        self.timed("moe_experts_shared", || {
            self.kernels()
                .moe_experts_shared(x, ids, weights, bank, shared, y, scratch, rows, k)
        })
    }

    fn serves_moe_route_experts_shared(
        &self,
        bank: &ExpertBank<'_, CudaBuffer>,
        shared: &MoeSharedDown<'_, CudaBuffer>,
        route: MoeRouteShape,
    ) -> bool {
        self.kernels().serves_moe_route_experts_shared(bank, shared, route)
    }

    fn fills_reserved_slots(&self, bank: &ExpertBank<'_, CudaBuffer>, rows: usize) -> bool {
        self.kernels().fills_reserved_slots(bank, rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_route_experts_shared(
        &self,
        x: &CudaBuffer,
        logits: &CudaBuffer,
        ids: &mut CudaBuffer,
        weights: &mut CudaBuffer,
        bank: &ExpertBank<'_, CudaBuffer>,
        shared: &MoeSharedDown<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        route: MoeRouteShape,
        counts: Option<&mut CudaBuffer>,
    ) -> Result<()> {
        if !self.kernels().serves_moe_route_experts_shared(bank, shared, route) {
            self.moe_route(logits, ids, weights, counts, route)?;
            return self.moe_experts_shared(
                x, ids, weights, bank, shared, y, scratch, route.rows, route.k,
            );
        }
        let (rows, k) = (route.rows, route.k);
        check_moe_route_shared(x, logits, ids, weights, bank, shared, y, route, counts.as_deref())?;
        if !self.kernels().serves_moe_experts_shared(bank, shared, rows, k) {
            return Err(Error::Unsupported("moe_route_experts_shared operands".into()));
        }
        self.timed(&format!("moe_route_experts_shared m={rows}"), || {
            self.kernels().moe_route_experts_shared(
                x, logits, ids, weights, bank, shared, y, scratch, route, counts,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_route_experts_shared_begin(
        &self,
        x: &CudaBuffer,
        logits: &CudaBuffer,
        ids: &mut CudaBuffer,
        weights: &mut CudaBuffer,
        bank: &ExpertBank<'_, CudaBuffer>,
        shared: &MoeSharedDown<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        route: MoeRouteShape,
        counts: Option<&mut CudaBuffer>,
        live: Option<&CudaBuffer>,
    ) -> Result<bool> {
        if !self.kernels().serves_moe_route_experts_shared(bank, shared, route) {
            return Ok(false);
        }
        check_moe_route_shared(x, logits, ids, weights, bank, shared, y, route, counts.as_deref())?;
        if live.is_some_and(|l| l.len < route.rows) {
            return Err(Error::Shape(format!("moe_route_experts_shared: live flags for {} rows", route.rows)));
        }
        self.timed(&format!("moe_route_experts_shared begin m={}", route.rows), || {
            self.kernels()
                .moe_route_experts_shared_begin(x, logits, ids, weights, bank, shared, y, scratch, route, counts, live)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_route_experts_shared_finish(
        &self,
        x: &CudaBuffer,
        logits: &CudaBuffer,
        ids: &mut CudaBuffer,
        weights: &mut CudaBuffer,
        bank: &ExpertBank<'_, CudaBuffer>,
        shared: &MoeSharedDown<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        route: MoeRouteShape,
    ) -> Result<()> {
        check_moe_route_shared(x, logits, ids, weights, bank, shared, y, route, None)?;
        self.timed(&format!("moe_route_experts_shared finish m={}", route.rows), || {
            self.kernels()
                .moe_route_experts_shared_finish(x, logits, ids, weights, bank, shared, y, scratch, route)
        })
    }

    fn serves_moe_add(
        &self,
        bank: &ExpertBank<'_, CudaBuffer>,
        gate: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        down: &WeightView<'_, CudaBuffer>,
        rows: usize,
        k: usize,
    ) -> bool {
        self.kernels().serves_moe_add(bank, gate, up, down, rows, k)
    }

    fn linear_row_gate(
        &self,
        x: &CudaBuffer,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        m: usize,
        gate: &CudaBuffer,
        shape: RowGateShape,
    ) -> Result<()> {
        check::linear(x.len, w, w.buf.len, y.len, m)?;
        check::row_gate(y.len, gate.len, &shape)?;
        if shape.rows != m || shape.dim != w.rows {
            return Err(Error::Shape(format!(
                "linear_row_gate: gate shape {shape:?} for [{m}, {}]",
                w.rows
            )));
        }
        let op = format!("linear_row_gate {} m={m}", w.format.name());
        match self.timed(&op, || {
            self.kernels().linear_row_gate(x, w, y, m, gate, shape)
        }) {
            Err(Error::Unsupported(_)) => {}
            r => return r,
        }
        self.linear(x, w, y, m)?;
        self.sigmoid_scale_rows(y, gate, shape)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_experts_add(
        &self,
        x: &CudaBuffer,
        ids: &CudaBuffer,
        weights: &CudaBuffer,
        bank: &ExpertBank<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        routed: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        let bufs = (bank.records.len, bank.slots.len, bank.map.len);
        check::moe_experts(x.len, ids.len, weights.len, bank, bufs, y.len, rows, k)?;
        match self.timed("moe_experts_add", || {
            self.kernels()
                .moe_experts_add(x, ids, weights, bank, y, scratch, rows, k)
        }) {
            Err(Error::Unsupported(_)) => {}
            r => return r,
        }
        self.moe_experts(x, ids, weights, bank, routed, scratch, rows, k)?;
        self.add(y, routed, rows * bank.hidden())
    }

    fn gdn_bf16(&self, tokens: usize) -> bool {
        graph_mode() == GraphMode::None && self.kernels().gdn_bf16(tokens)
    }

    fn linears_bf16(
        &self,
        x: &CudaBuffer,
        dsts: &mut [LinearDst<'_, '_, '_, CudaBuffer>],
        bf16: u32,
        m: usize,
    ) -> Result<()> {
        for (i, d) in dsts.iter().enumerate() {
            // A bf16 destination holds two values per slot.
            let slots = if bf16 >> i & 1 == 1 {
                d.y.len * 2
            } else {
                d.y.len
            };
            for p in d.parts {
                check::linear(x.len, &p.w, p.w.buf.len, m * p.w.rows, m)?;
                if p.col + p.w.rows > d.ld || slots < m * d.ld {
                    return Err(Error::Shape(format!(
                        "linears_bf16: columns {}..{} of {} x {} in {} values",
                        p.col,
                        p.col + p.w.rows,
                        m,
                        d.ld,
                        slots
                    )));
                }
            }
        }
        self.timed("linears_bf16", || {
            self.kernels().linears_bf16(x, dsts, bf16, m)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn conv1d_silu_gated_delta_net_bf16(
        &self,
        x16: &CudaBuffer,
        conv_weight: &CudaBuffer,
        conv_state: &mut CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        state: &mut CudaBuffer,
        out16: &mut CudaBuffer,
        conv: ConvShape,
        gdn: GdnShape,
    ) -> Result<()> {
        // The f32 checks over the doubled extents of the bf16 operands.
        check::conv1d(
            x16.len * 2,
            conv_weight.len,
            conv_state.len,
            x16.len * 2,
            &conv,
        )?;
        check::gdn(
            x16.len * 2,
            ab.len,
            a_log.len,
            dt_bias.len,
            state.len,
            out16.len * 2,
            &gdn,
        )?;
        self.timed("conv1d_silu + gated_delta_net bf16", || {
            self.kernels().conv1d_silu_gated_delta_net_bf16(
                x16,
                conv_weight,
                conv_state,
                ab,
                a_log,
                dt_bias,
                state,
                out16,
                conv,
                gdn,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_norm_sigmoid_gated_linear_bf16(
        &self,
        x16: &CudaBuffer,
        weight: &CudaBuffer,
        gate16: &CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        tokens: usize,
    ) -> Result<()> {
        check::rms_norm(x16.len * 2, weight.len, gate16.len * 2, rows, dim)?;
        check::linear(rows * dim, w, w.buf.len, y.len, tokens)?;
        self.timed("rms_norm_sigmoid_gated_linear bf16", || {
            self.kernels().rms_norm_sigmoid_gated_linear_bf16(
                x16, weight, gate16, rows, dim, eps, kind, w, y, tokens,
            )
        })
    }

    fn qsa_pool(
        &self,
        raw: Option<&CudaBuffer>,
        weight: &CudaBuffer,
        positions: Option<&CudaBuffer>,
        pooled: &mut CudaBuffer,
        shape: QsaPoolShape,
    ) -> Result<()> {
        check::qsa_pool(
            raw.map_or(pooled.len, |r| r.len),
            weight.len,
            positions.map(|p| p.len),
            pooled.len,
            &shape,
        )?;
        if raw.is_none() {
            check::qsa_pool_in_place(&shape)?;
        }
        // Stages its first block, caches and positions for graph steps: runs (to stage) in
        // replays too.
        self.staged("qsa_pool", || {
            self.kernels().qsa_pool(raw, weight, positions, pooled, shape)
        })
    }

    fn store_rows_bf16(
        &self,
        src: &CudaBuffer,
        dst: &mut CudaBuffer,
        shape: StoreRowsShape,
    ) -> Result<()> {
        check::store_rows_bf16(src.len, dst.len, &shape)?;
        self.staged("store_rows_bf16", || {
            self.kernels().store_rows_bf16(src, dst, shape)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn kv_gather(
        &self,
        k: &CudaBuffer,
        v: &CudaBuffer,
        k_far: &CudaBuffer,
        v_far: &CudaBuffer,
        sel: &CudaBuffer,
        k_out: &mut CudaBuffer,
        v_out: &mut CudaBuffer,
        sel_out: &mut CudaBuffer,
        shape: KvGatherShape,
    ) -> Result<()> {
        check::kv_gather(
            k.len,
            v.len,
            k_far.len,
            v_far.len,
            sel.len,
            k_out.len,
            v_out.len,
            sel_out.len,
            &shape,
        )?;
        // Stages its caches, far pair and split for graph steps: runs (to stage) in replays too.
        self.staged("kv_gather", || {
            self.kernels()
                .kv_gather(k, v, k_far, v_far, sel, k_out, v_out, sel_out, shape)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_embed(
        &self,
        table: &CudaBuffer,
        lut: &CudaBuffer,
        ctl: &CudaBuffer,
        ids: &CudaBuffer,
        ids_offset: usize,
        hist_in: &CudaBuffer,
        hist_out: &mut CudaBuffer,
        out: &mut CudaBuffer,
        shape: PleEmbedShape,
    ) -> Result<()> {
        check::ple_embed(
            table.len,
            lut.len,
            ctl.len,
            ids.len,
            ids_offset,
            hist_in.len,
            hist_out.len,
            out.len,
            &shape,
        )?;
        self.staged("ple_embed", || {
            self.kernels().ple_embed(
                table, lut, ctl, ids, ids_offset, hist_in, hist_out, out, shape,
            )
        })
    }

    fn ple_embed_ahead(
        &self,
        table: &CudaBuffer,
        lut: &CudaBuffer,
        ctl: &CudaBuffer,
        ids: &CudaBuffer,
        ids_offset: usize,
        hist_in: &CudaBuffer,
        hist_out: &mut CudaBuffer,
        out: &mut CudaBuffer,
        shape: PleEmbedShape,
    ) -> Result<()> {
        // VELOX_PLE_AHEAD=0: the lookup in order (A/B). Graph steps stage it in order.
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("VELOX_PLE_AHEAD").map_or(true, |v| v != "0"));
        if !on || graph_mode() != GraphMode::None {
            return self.ple_embed(
                table, lut, ctl, ids, ids_offset, hist_in, hist_out, out, shape,
            );
        }
        self.timed("ple_embed_ahead", || {
            self.kernels().ple_embed_ahead(
                table, lut, ctl, ids, ids_offset, hist_in, hist_out, out, shape,
            )
        })
    }

    fn ple_join(&self) -> Result<()> {
        self.kernels().ple_join()
    }

    fn qsa_select(
        &self,
        q: &CudaBuffer,
        pooled: &CudaBuffer,
        sel: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        shape: QsaSelectShape,
    ) -> Result<()> {
        check::qsa_select(q.len, pooled.len, sel.len, scratch.len, &shape)?;
        // Stages its position and pooled cache for graph steps: runs (to stage) in replays too.
        self.staged("qsa_select", || {
            self.kernels().qsa_select(q, pooled, sel, scratch, shape)
        })
    }

    fn qsa_select_windows(
        &self,
        q: &CudaBuffer,
        pooled: &CudaBuffer,
        sel: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        shape: QsaSelectShape,
        wlen: usize,
        wshift: usize,
    ) -> Result<()> {
        // Scoring windows run eagerly on the portable kernels (no variant twin).
        portable::qsa_select_windows(q, pooled, sel, scratch, shape, wlen, wshift)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_sparse(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        sel: &CudaBuffer,
        sel_len: usize,
        out: &mut CudaBuffer,
        shape: AttnShape,
    ) -> Result<()> {
        check::attention_sparse(q.len, k.len, v.len, sel.len, sel_len, out.len, &shape)?;
        // Stages its caches for graph steps: runs (to stage) in replays too.
        self.staged("attention_sparse", || {
            self.kernels()
                .attention_sparse(q, k, v, sel, sel_len, out, shape)
        })
    }

    fn attention_selected(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        sel: &CudaBuffer,
        sel_len: usize,
        out: &mut CudaBuffer,
        shape: AttnShape,
    ) -> Result<()> {
        if !SHARED_KERNELS.get() {
            return self.attention_sparse(q, k, v, sel, sel_len, out, shape);
        }
        check::attention_sparse(q.len, k.len, v.len, sel.len, sel_len, out.len, &shape)?;
        let far = |q: &CudaBuffer, sel: &CudaBuffer, out: &mut CudaBuffer, s: AttnShape| {
            self.timed("attention_selected far", || portable::attention_sparse_in(q, k, v, sel, sel_len, out, s, false))
        };
        let fast = shared::selected_rows(&shape);
        if fast == 0 {
            return far(q, sel, out, shape);
        }
        let near = AttnShape { tokens: fast, ..shape };
        self.timed("attention_selected", || shared::attention_selected(q, k, v, sel, sel_len, out, near))?;
        if fast == shape.tokens {
            return Ok(());
        }
        let (row, left) = (shape.heads * shape.head_dim, shape.tokens - fast);
        // SAFETY: dropped before the buffers they look into, which nothing else uses meanwhile.
        let rest = unsafe { (self.alias(q, fast * row, left * row), self.alias(out, fast * row, left * row), self.alias(sel, fast * sel_len, left * sel_len)) };
        let (Some(q), Some(mut out), Some(sel)) = rest else {
            return Err(Error::Shape("attention_selected: rows past their buffers".into()));
        };
        far(&q, &sel, &mut out, AttnShape { tokens: left, pos0: shape.pos0 + fast, ..shape })
    }

    type Buffer = CudaBuffer;
    type Chunk = CudaChunk;

    fn kind(&self) -> BackendKind {
        BackendKind::Cuda
    }

    fn describe(&self) -> String {
        let profile = self
            .profile
            .map_or("unknown".to_string(), |p| p.id.to_string());
        format!(
            "cuda:{} {} ({}, profile {profile}) variant {}",
            self.device.index, self.device.name, self.device.arch, self.variant.id
        )
    }

    fn profile(&self) -> Option<&'static DeviceProfile> {
        self.profile
    }

    fn native_ops(&self) -> Vec<Op> {
        self.kernels().native_ops().to_vec()
    }

    fn alloc(&self, len: usize) -> Result<CudaBuffer> {
        alloc_trace(len);
        CudaBuffer::new(len)
    }

    fn upload(&self, data: &[f32]) -> Result<CudaBuffer> {
        // SAFETY: an f32 slice viewed as its bytes.
        upload_raw(unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() * 4) })
    }

    fn upload_bytes(&self, data: &[u8]) -> Result<CudaBuffer> {
        upload_raw(data)
    }

    fn alloc_host(&self, len: usize) -> Result<CudaBuffer> {
        CudaBuffer::new_host(len)
    }

    fn reserve_host(&self, bytes: usize) -> usize {
        CudaBuffer::reserve_host(bytes)
    }

    fn reserve_scratch(&self, bytes: usize) {
        // SAFETY: plain value argument.
        let code = unsafe { ffi::velox_cuda_scratch_reserve(bytes) };
        if code != 0 {
            eprintln!("cuda: {} MiB of kernel scratch not reserved (code {code})", bytes >> 20);
        }
    }

    fn hand_over_scratch(&self) -> Result<Option<i32>> {
        let mut token = -1;
        // SAFETY: `token` outlives the call.
        status(unsafe { ffi::velox_cuda_scratch_hand_over(&mut token) }, "kernel scratch hand-over")?;
        Ok(Some(token))
    }

    fn take_over_scratch(&self, token: i32) {
        // SAFETY: plain value argument; an unknown token does nothing.
        unsafe { ffi::velox_cuda_scratch_take_over(token) }
    }

    fn scratch_growth(&self) -> (u64, u64) {
        let mut from_driver = 0;
        // SAFETY: reads two counters of the calling thread; `from_driver` outlives the call.
        let grown = unsafe { ffi::velox_cuda_scratch_growth(&mut from_driver) };
        (grown, from_driver)
    }

    fn reserve_buffers(&self, bytes: usize) {
        // SAFETY: plain value argument.
        let pool = unsafe { ffi::velox_cuda_pool_ahead(bytes) };
        // SAFETY: no arguments.
        let ring = unsafe { ffi::velox_cuda_ring_ahead() };
        if pool != 0 || ring != 0 {
            eprintln!("cuda: {} MiB for request buffers not reserved (codes {pool}, {ring})", bytes >> 20);
        }
        if self.graphs.is_some() {
            // SAFETY: plain value argument; makes and destroys graphs of its own.
            let graphs = unsafe { ffi::velox_cuda_graph_ahead(GRAPHS_AHEAD) };
            if graphs != 0 {
                eprintln!("cuda: {} MiB for recorded graphs not reserved (code {graphs})", GRAPHS_AHEAD >> 20);
            }
        }
    }

    fn host_fits(&self, lens: &[usize]) -> bool {
        HOST_ARENA
            .lock()
            .map_or(true, |a| a.slabs.is_empty() || a.fits(lens.iter().map(|n| n * 4)))
    }

    fn vm_chunk_len(&self) -> usize {
        vm_chunk_bytes() / 4
    }

    fn alloc_virtual(&self, len: usize) -> Result<CudaBuffer> {
        let chunk = vm_chunk_bytes();
        if chunk == 0 {
            return Err(Error::Unsupported("virtual memory on this device".into()));
        }
        let chunks = (len.max(1) * 4).div_ceil(chunk);
        let mut va: *mut c_void = std::ptr::null_mut();
        // SAFETY: out-pointer to a live local.
        status(
            unsafe { ffi::velox_vmm_reserve(&mut va, chunks * chunk) },
            "cuMemAddressReserve",
        )?;
        Ok(CudaBuffer {
            ptr: va.cast(),
            len,
            host: false,
            pooled: false,
            vm: Some(Box::new(VmRange {
                chunk_bytes: chunk,
                mapped: vec![false; chunks],
            })),
            stream_pool: false,
            borrowed: false,
        })
    }

    fn alloc_chunk(&self) -> Result<CudaChunk> {
        let chunk = vm_chunk_bytes();
        if chunk == 0 {
            return Err(Error::Unsupported("virtual memory on this device".into()));
        }
        let mut handle = 0u64;
        // SAFETY: out-pointer to a live local.
        status(
            timed_alloc("chunk", chunk, || unsafe {
                ffi::velox_vmm_create(&mut handle, chunk)
            }),
            "cuMemCreate",
        )?;
        CHUNK_BYTES.fetch_add(chunk, std::sync::atomic::Ordering::Relaxed);
        Ok(CudaChunk { handle })
    }

    fn map_chunk(&self, buf: &mut CudaBuffer, index: usize, chunk: &CudaChunk) -> Result<()> {
        let ptr = buf.ptr;
        let vm = buf
            .vm
            .as_mut()
            .ok_or_else(|| Error::Shape("map_chunk on a buffer that is not virtual".into()))?;
        match vm.mapped.get(index) {
            None => {
                return Err(Error::Shape(format!(
                    "map_chunk: chunk {index} of {}",
                    vm.mapped.len()
                )))
            }
            Some(true) => return Err(Error::Shape(format!("chunk {index} is already mapped"))),
            Some(false) => {}
        }
        // SAFETY: the address lies inside the reserved range (checked index); the handle is live.
        let va = unsafe { ptr.cast::<u8>().add(index * vm.chunk_bytes) };
        status(
            timed_alloc("chunk map", vm.chunk_bytes, || unsafe {
                ffi::velox_vmm_map(va.cast(), vm.chunk_bytes, chunk.handle)
            }),
            "cuMemMap",
        )?;
        vm.mapped[index] = true;
        Ok(())
    }

    fn unmap_chunk(&self, buf: &mut CudaBuffer, index: usize) -> Result<()> {
        let ptr = buf.ptr;
        let vm = buf
            .vm
            .as_mut()
            .ok_or_else(|| Error::Shape("unmap_chunk on a buffer that is not virtual".into()))?;
        if !vm.mapped.get(index).copied().unwrap_or(false) {
            return Err(Error::Shape(format!("chunk {index} is not mapped")));
        }
        // SAFETY: a mapped chunk inside the reserved range; the caller synchronized its users.
        let va = unsafe { ptr.cast::<u8>().add(index * vm.chunk_bytes) };
        status(
            timed_alloc("chunk unmap", vm.chunk_bytes, || unsafe {
                ffi::velox_vmm_unmap(va.cast(), vm.chunk_bytes)
            }),
            "cuMemUnmap",
        )?;
        vm.mapped[index] = false;
        Ok(())
    }

    fn host_alloc(&self) -> Option<velox_core::backend::HostAlloc<CudaBuffer>> {
        let device = self.device.index;
        Some(std::sync::Arc::new(move |len| {
            // SAFETY: plain runtime call; the calling thread then allocates for this device.
            status(
                unsafe { ffi::velox_cuda_set_device(device) },
                "cudaSetDevice",
            )?;
            CudaBuffer::new_host(len)
        }))
    }

    fn upload_bytes_host(&self, data: &[u8]) -> Result<CudaBuffer> {
        let buf = CudaBuffer::new_host(data.len().div_ceil(4))?;
        if !data.is_empty() {
            // SAFETY: buf is host memory of at least data.len() bytes, not yet used by the device.
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), buf.ptr.cast::<u8>(), data.len())
            };
        }
        Ok(buf)
    }

    fn copy_batch(
        &self,
        dsts: &mut [&mut CudaBuffer],
        ops: &[CopySpec<'_, CudaBuffer>],
    ) -> Result<()> {
        if graph_mode() != GraphMode::None {
            // Recorded steps keep per-copy nodes (and staged offsets).
            for op in ops {
                let dst = dsts.get_mut(op.dst).ok_or_else(|| {
                    Error::Shape(format!("copy_batch: no destination {}", op.dst))
                })?;
                self.copy(op.src, op.src_offset, dst, op.dst_offset, op.len)?;
            }
            return Ok(());
        }
        let mut dp = Vec::with_capacity(ops.len());
        let mut sp = Vec::with_capacity(ops.len());
        let mut sizes = Vec::with_capacity(ops.len());
        for op in ops {
            let dst = dsts
                .get(op.dst)
                .ok_or_else(|| Error::Shape(format!("copy_batch: no destination {}", op.dst)))?;
            check::copy(op.src.len, op.src_offset, dst.len, op.dst_offset, op.len)?;
            if op.len == 0 {
                continue;
            }
            // SAFETY: offsets validated above.
            unsafe {
                dp.push(dst.ptr.add(op.dst_offset).cast::<c_void>());
                sp.push(op.src.ptr.add(op.src_offset).cast::<c_void>().cast_const());
            }
            sizes.push(op.len * 4);
        }
        self.timed("copy_batch", || {
            // SAFETY: arrays of equal length; every range validated above.
            status(
                unsafe {
                    ffi::velox_cuda_copy_batch(dp.as_ptr(), sp.as_ptr(), sizes.as_ptr(), dp.len())
                },
                "cudaMemcpyBatchAsync",
            )
        })
    }

    fn conv1d_silu_sessions(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        windows: &[SessionWindow<'_, CudaBuffer>],
        _scratch: &mut CudaBuffer,
        out: &mut CudaBuffer,
        s: ConvShape,
    ) -> Result<()> {
        self.staged("conv1d_silu_sessions", || {
            self.kernels().conv1d_silu_sessions(x, weight, windows, out, s)
        })
    }

    fn gated_delta_net_sessions(
        &self,
        qkv: &CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        windows: &[SessionWindow<'_, CudaBuffer>],
        _scratch: &mut CudaBuffer,
        out: &mut CudaBuffer,
        s: GdnShape,
    ) -> Result<()> {
        self.staged("gated_delta_net_sessions", || {
            self.kernels()
                .gated_delta_net_sessions(qkv, ab, a_log, dt_bias, windows, out, s)
        })
    }

    fn copy_batch_fixed(
        &self,
        dsts: &mut [&mut CudaBuffer],
        ops: &[CopySpec<'_, CudaBuffer>],
    ) -> Result<()> {
        let mut segs = Vec::with_capacity(ops.len());
        for op in ops.iter().filter(|op| op.len > 0) {
            let dst = dsts
                .get(op.dst)
                .ok_or_else(|| Error::Shape(format!("copy_batch: no destination {}", op.dst)))?;
            check::copy(op.src.len, op.src_offset, dst.len, op.dst_offset, op.len)?;
            // SAFETY: both ranges validated above.
            let (from, to) = unsafe { (op.src.ptr.add(op.src_offset), dst.ptr.add(op.dst_offset)) };
            // The kernel moves 16 bytes per thread.
            if op.len % 4 != 0 || from as usize % 16 != 0 || to as usize % 16 != 0 {
                return self.copy_batch(dsts, ops);
            }
            segs.push(portable::CopySeg::new(from, to, op.len));
        }
        self.timed("copy_batch_fixed", || {
            segs.chunks(portable::COPY_SEGS)
                .try_for_each(portable::copy_segs)
        })
    }

    unsafe fn alias(&self, buf: &CudaBuffer, offset: usize, len: usize) -> Option<CudaBuffer> {
        (offset.checked_add(len)? <= buf.len).then(|| CudaBuffer {
            // SAFETY: the range lies in `buf` (checked).
            ptr: unsafe { buf.ptr.add(offset) },
            len,
            host: buf.host,
            pooled: false,
            vm: None,
            stream_pool: false,
            borrowed: true,
        })
    }

    fn device_address(&self, buf: &CudaBuffer) -> Option<u64> {
        Some(buf.ptr as u64)
    }

    fn host_bytes<'a>(&self, buf: &'a CudaBuffer) -> Option<&'a [u8]> {
        // SAFETY: mapped host memory of len f32 slots, owned by buf for its lifetime.
        (buf.host && !buf.ptr.is_null())
            .then(|| unsafe { std::slice::from_raw_parts(buf.ptr.cast::<u8>(), buf.len * 4) })
    }

    fn host_bytes_mut<'a>(&self, buf: &'a mut CudaBuffer) -> Option<&'a mut [u8]> {
        // SAFETY: as above, borrowed mutably.
        (buf.host && !buf.ptr.is_null())
            .then(|| unsafe { std::slice::from_raw_parts_mut(buf.ptr.cast::<u8>(), buf.len * 4) })
    }

    fn resize_patchify(
        &self,
        src: &CudaBuffer,
        plan: &velox_core::backend::ResizePlan,
        tmp: &mut CudaBuffer,
        out: &mut CudaBuffer,
    ) -> Result<()> {
        self.timed("resize_patchify", || portable::resize_patchify(src, plan, tmp, out))
    }

    fn download(&self, buf: &CudaBuffer, out: &mut [f32]) -> Result<()> {
        check::elementwise("download", &[buf.len], out.len())?;
        if !out.is_empty() {
            // SAFETY: buf holds at least out.len() elements (checked above).
            status(
                unsafe {
                    ffi::velox_cuda_dtoh(out.as_mut_ptr().cast(), buf.ptr.cast(), out.len() * 4)
                },
                "download",
            )?;
        }
        Ok(())
    }

    fn len(&self, buf: &CudaBuffer) -> usize {
        buf.len
    }

    fn synchronize(&self) -> Result<()> {
        // SAFETY: no arguments.
        status(
            unsafe { ffi::velox_cuda_synchronize() },
            "cudaStreamSynchronize",
        )
    }

    fn fence(&self) -> Result<Option<velox_core::backend::Fence>> {
        let mut e: *mut c_void = std::ptr::null_mut();
        // SAFETY: out-pointer to a live local.
        status(
            unsafe { ffi::velox_cuda_fence_record(&mut e) },
            "cudaEventRecord (fence)",
        )?;
        Ok(Some(Arc::new(CudaFence(e))))
    }

    fn bind_thread(&self) -> Result<()> {
        // SAFETY: plain value argument.
        status(
            unsafe { ffi::velox_cuda_set_device(self.device.index) },
            "cudaSetDevice",
        )
    }

    fn matmul(
        &self,
        x: &CudaBuffer,
        w: &CudaBuffer,
        y: &mut CudaBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        check::matmul(x.len, w.len, y.len, m, n, k)?;
        self.timed("matmul", || self.kernels().matmul(x, w, y, m, n, k))
    }

    fn linear(
        &self,
        x: &CudaBuffer,
        w: &WeightView<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        m: usize,
    ) -> Result<()> {
        check::linear(x.len, w, w.buf.len, y.len, m)?;
        // Verify-sized calls carry their shape: per-matrix efficiency is what decode tuning needs.
        let op = match m {
            1 => format!("linear {} m=1", w.format.name()),
            2..=16 => format!("linear {} m<=16 [{}x{}]", w.format.name(), w.rows, w.k),
            _ => format!("linear {} m>16", w.format.name()),
        };
        self.timed(&op, || self.kernels().linear(x, w, y, m))
    }

    fn linear_act(&self, w: &WeightView<'_, CudaBuffer>, m: usize) -> ActQuant {
        self.kernels().linear_act(w, m)
    }

    fn embed(
        &self,
        ids: &[u32],
        table: &WeightView<'_, CudaBuffer>,
        out: &mut CudaBuffer,
    ) -> Result<()> {
        check::embed(ids, table, table.buf.len, out.len)?;
        self.staged("embed", || self.kernels().embed(ids, table, out))
    }

    fn embed_ahead(&self, ids: &[u32], table: &WeightView<'_, CudaBuffer>) -> Result<()> {
        portable::embed_ahead(ids, table)
    }

    fn embed_from(
        &self,
        ids: &CudaBuffer,
        offset: usize,
        count: usize,
        table: &WeightView<'_, CudaBuffer>,
        out: &mut CudaBuffer,
    ) -> Result<()> {
        check::embed_from(ids.len, offset, count, table, table.buf.len, out.len)?;
        self.timed("embed_from", || {
            self.kernels().embed_from(ids, offset, count, table, out)
        })
    }

    fn argmax_to(
        &self,
        x: &CudaBuffer,
        limit: usize,
        dst: &mut CudaBuffer,
        dst_offset: usize,
    ) -> Result<()> {
        self.timed("argmax_to", || {
            portable::argmax_to(x, limit, dst, dst_offset)
        })
    }

    fn argmax_rows_to(
        &self,
        x: &CudaBuffer,
        rows: usize,
        row_len: usize,
        limit: usize,
        dst: &mut CudaBuffer,
        dst_offset: usize,
    ) -> Result<()> {
        self.timed("argmax_rows_to", || {
            portable::argmax_rows_to(x, rows, row_len, limit, dst, dst_offset)
        })
    }

    fn sample_to(
        &self,
        x: &CudaBuffer,
        limit: usize,
        k: usize,
        temperature: f32,
        seed: u64,
        counter: u64,
        dst: &mut CudaBuffer,
        dst_offset: usize,
    ) -> Result<()> {
        check::sample_to(x.len, limit, k, dst.len, dst_offset)?;
        if temperature <= 0.0 || k == 1 {
            return self.argmax_to(x, limit, dst, dst_offset);
        }
        // Seed and counter are staged per call: a replayed graph samples with the new ones.
        let mut sc = [0u8; 16];
        sc[..8].copy_from_slice(&seed.to_le_bytes());
        sc[8..].copy_from_slice(&counter.to_le_bytes());
        self.staged("sample_to", || {
            let p = stage(&sc)?;
            if graph_mode() == GraphMode::Replay {
                return Ok(());
            }
            portable::sample_to(x, limit, k, temperature, p, dst, dst_offset)
        })
    }

    fn repetition_penalty_ids(
        &self,
        x: &mut CudaBuffer,
        len: usize,
        ids: &CudaBuffer,
        offset: usize,
        count: usize,
        penalty: f32,
    ) -> Result<()> {
        // The id count is staged per call (it grows every frame under one recorded graph).
        let n = i32::try_from(count)
            .map_err(|_| Error::Shape(format!("repetition_penalty_ids: count {count}")))?;
        self.staged("repetition_penalty_ids", || {
            let p = stage(&n.to_le_bytes())?;
            if graph_mode() == GraphMode::Replay {
                return Ok(());
            }
            portable::repetition_penalty_ids(x, len, ids, offset, count, p, penalty)
        })
    }

    fn fetch_u32_begin(&self, src: &CudaBuffer, offset: usize, slot: usize) -> Result<()> {
        portable::fetch_u32_begin(src, offset, slot)
    }

    fn fetch_u32(&self, _src: &CudaBuffer, _offset: usize, slot: usize) -> Result<u32> {
        portable::fetch_u32(slot)
    }

    fn rms_norm(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        y: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        check::rms_norm(x.len, weight.len, y.len, rows, dim)?;
        self.timed("rms_norm", || {
            self.kernels().rms_norm(x, weight, y, rows, dim, eps, kind)
        })
    }

    fn rms_norm_gated(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        gate: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        check::rms_norm(x.len, weight.len, gate.len, rows, dim)?;
        self.timed("rms_norm_gated", || {
            self.kernels()
                .rms_norm_gated(x, weight, gate, rows, dim, eps, kind)
        })
    }

    fn add_rms_norm(
        &self,
        acc: &mut CudaBuffer,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        y: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        check::rms_norm(acc.len, weight.len, y.len, rows, dim)?;
        check::elementwise("add_rms_norm", &[x.len], rows * dim)?;
        self.timed("add_rms_norm", || {
            self.kernels()
                .add_rms_norm(acc, x, weight, y, rows, dim, eps, kind)
        })
    }

    fn rope(&self, x: &mut CudaBuffer, s: RopeShape) -> Result<()> {
        check::rope(x.len, &s)?;
        self.staged("rope", || self.kernels().rope(x, s))
    }

    fn silu_mul(&self, gate: &mut CudaBuffer, up: &CudaBuffer, len: usize) -> Result<()> {
        check::elementwise("silu_mul", &[gate.len, up.len], len)?;
        self.timed("silu_mul", || self.kernels().silu_mul(gate, up, len))
    }

    fn sigmoid_mul(&self, x: &mut CudaBuffer, gate: &CudaBuffer, len: usize) -> Result<()> {
        check::elementwise("sigmoid_mul", &[x.len, gate.len], len)?;
        self.timed("sigmoid_mul", || self.kernels().sigmoid_mul(x, gate, len))
    }

    fn add(&self, acc: &mut CudaBuffer, x: &CudaBuffer, len: usize) -> Result<()> {
        check::elementwise("add", &[acc.len, x.len], len)?;
        self.timed("add", || self.kernels().add(acc, x, len))
    }

    fn copy(
        &self,
        src: &CudaBuffer,
        src_offset: usize,
        dst: &mut CudaBuffer,
        dst_offset: usize,
        len: usize,
    ) -> Result<()> {
        check::copy(src.len, src_offset, dst.len, dst_offset, len)?;
        self.staged("copy", || {
            self.kernels().copy(src, src_offset, dst, dst_offset, len)
        })
    }

    fn window_fill(
        &self,
        slot: usize,
        srcs: &[&CudaBuffer],
        dsts: &mut [CudaBuffer],
    ) -> Result<()> {
        if slot > 3 || srcs.len() != dsts.len() || srcs.iter().zip(&*dsts).any(|(s, d)| s.len > d.len) {
            return Err(Error::Shape("window_fill: slot or buffer sizes".into()));
        }
        let to: Vec<*mut std::ffi::c_void> = dsts.iter().map(|d| d.ptr.cast()).collect();
        let from: Vec<*const std::ffi::c_void> = srcs.iter().map(|s| s.ptr.cast_const().cast()).collect();
        let sizes: Vec<usize> = srcs.iter().map(|s| s.len * 4).collect();
        // SAFETY: extents checked above; the three arrays outlive the call, which only queues
        // copies between buffers the caller keeps alive until the stream drains.
        status(
            unsafe {
                ffi::velox_cuda_window_fill(
                    slot as i32,
                    to.as_ptr(),
                    from.as_ptr(),
                    sizes.as_ptr(),
                    sizes.len(),
                )
            },
            "window fill",
        )
    }

    fn window_wait(&self, slot: usize) -> Result<()> {
        if slot > 3 {
            return Err(Error::Shape("window_wait: slot".into()));
        }
        // SAFETY: no pointers; stream-ordered.
        status(unsafe { ffi::velox_cuda_window_wait(slot as i32) }, "window wait")
    }

    fn window_done(&self, slot: usize) -> Result<()> {
        if slot > 3 {
            return Err(Error::Shape("window_done: slot".into()));
        }
        // SAFETY: no pointers; stream-ordered.
        status(unsafe { ffi::velox_cuda_window_done(slot as i32) }, "window done")
    }

    fn copy_within(
        &self,
        buf: &mut CudaBuffer,
        src_offset: usize,
        dst_offset: usize,
        len: usize,
    ) -> Result<()> {
        check::copy_within(buf.len, src_offset, dst_offset, len)?;
        if len == 0 {
            return Ok(());
        }
        // SAFETY: both ranges validated above, inside one live allocation, not overlapping.
        let base = buf.as_mut_ptr();
        dtod(unsafe { base.add(dst_offset) }, unsafe { base.add(src_offset) }, len)
    }

    fn attention(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        s: AttnShape,
    ) -> Result<()> {
        check::attention(q.len, k.len, v.len, out.len, &s)?;
        let op = match (s.tokens, s.kv) {
            (1, KvFormat::F32) => "attention decode".to_string(),
            (2..=16, KvFormat::F32) => "attention verify".to_string(),
            (_, KvFormat::F32) => "attention prefill".to_string(),
            (1, f) => format!("attention decode kv {f}"),
            (2..=16, f) => format!("attention verify kv {f}"),
            (_, f) => format!("attention prefill kv {f}"),
        };
        if graph_mode() == GraphMode::Replay && !self.kernels().attention_replays(s) {
            // Tuned kernels that take the position by value would replay the recorded one.
            return Err(Error::Backend(format!(
                "attention over {} tokens in a replayed graph step",
                s.tokens
            )));
        }
        self.staged(&op, || self.kernels().attention(q, k, v, out, s))
    }

    fn attention_precision(&self, s: AttnShape) -> AttnPrecision {
        self.kernels().attention_precision(s)
    }

    fn attention_sparse_precision(&self, s: &AttnShape) -> AttnPrecision {
        self.kernels().attention_sparse_precision(s)
    }

    fn attention_replays(&self, s: AttnShape) -> bool {
        self.kernels().attention_replays(s)
    }

    fn attention_windows_precision(&self, s: AttnShape) -> AttnPrecision {
        self.kernels().attention_windows_precision(s)
    }

    fn kv_store(
        &self,
        k: &CudaBuffer,
        v: &CudaBuffer,
        k_cache: &mut CudaBuffer,
        v_cache: &mut CudaBuffer,
        s: KvStoreShape,
    ) -> Result<()> {
        check::kv_store(k.len, v.len, k_cache.len, v_cache.len, &s)?;
        self.staged("kv_store", || {
            self.kernels().kv_store(k, v, k_cache, v_cache, s)
        })
    }

    fn kv_load(
        &self,
        k_cache: &CudaBuffer,
        v_cache: &CudaBuffer,
        k: &mut CudaBuffer,
        v: &mut CudaBuffer,
        s: KvStoreShape,
    ) -> Result<()> {
        check::kv_load(k_cache.len, v_cache.len, k.len, v.len, &s)?;
        self.staged("kv_load", || {
            self.kernels().kv_load(k_cache, v_cache, k, v, s)
        })
    }

    fn attention_cached_direct(&self, shape: AttnShape) -> bool {
        kv_direct() && self.kernels().attention_cached_direct(shape)
    }

    fn attention_cached(
        &self,
        q: &CudaBuffer,
        k_cache: &CudaBuffer,
        v_cache: &CudaBuffer,
        kf: &mut CudaBuffer,
        vf: &mut CudaBuffer,
        out: &mut CudaBuffer,
        shape: AttnShape,
    ) -> Result<()> {
        if kv_direct() {
            check::attention(q.len, k_cache.len, v_cache.len, out.len, &shape)?;
            let op = format!("attention_cached {:?} t={}", shape.kv, shape.tokens);
            match self.timed(&op, || self.kernels().attention_cached(q, k_cache, v_cache, out, shape)) {
                Err(Error::Unsupported(_)) => {}
                r => return r,
            }
        }
        let all = KvStoreShape {
            tokens: shape.pos0 + shape.tokens,
            kv_heads: shape.kv_heads,
            head_dim: shape.head_dim,
            pos0: 0,
            format: shape.kv,
        };
        self.kv_load(k_cache, v_cache, kf, vf, all)?;
        self.attention(q, kf, vf, out, AttnShape { kv: KvFormat::F32, ..shape })
    }

    fn state_pack(
        &self,
        src: &CudaBuffer,
        dst: &mut CudaBuffer,
        n: usize,
        fmt: StateFormat,
    ) -> Result<()> {
        check::state_pack(src.len, dst.len, n, fmt)?;
        self.timed("state_pack", || self.kernels().state_pack(src, dst, n, fmt))
    }

    fn state_unpack(
        &self,
        src: &CudaBuffer,
        dst: &mut CudaBuffer,
        n: usize,
        fmt: StateFormat,
    ) -> Result<()> {
        check::state_unpack(src.len, dst.len, n, fmt)?;
        self.timed("state_unpack", || {
            self.kernels().state_unpack(src, dst, n, fmt)
        })
    }

    fn conv1d_silu(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        state: &mut CudaBuffer,
        out: &mut CudaBuffer,
        s: ConvShape,
    ) -> Result<()> {
        check::conv1d(x.len, weight.len, state.len, out.len, &s)?;
        self.staged("conv1d_silu", || {
            self.kernels().conv1d_silu(x, weight, None, state, out, s)
        })
    }

    fn conv1d_silu_from(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        state_in: &CudaBuffer,
        state_out: &mut CudaBuffer,
        out: &mut CudaBuffer,
        s: ConvShape,
    ) -> Result<()> {
        check::conv1d(x.len, weight.len, state_in.len, out.len, &s)?;
        self.staged("conv1d_silu", || {
            self.kernels()
                .conv1d_silu(x, weight, Some(state_in), state_out, out, s)
        })
    }

    fn gated_delta_net(
        &self,
        qkv: &CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        state: &mut CudaBuffer,
        out: &mut CudaBuffer,
        s: GdnShape,
    ) -> Result<()> {
        check::gdn(
            qkv.len,
            ab.len,
            a_log.len,
            dt_bias.len,
            state.len,
            out.len,
            &s,
        )?;
        let op = match s.tokens {
            1 => "gated_delta_net decode",
            2..=16 => "gated_delta_net verify",
            _ => "gated_delta_net prefill",
        };
        // Staged: graph steps stage the state (see `portable::gated_delta_net`).
        self.staged(op, || {
            self.kernels()
                .gated_delta_net(qkv, ab, a_log, dt_bias, None, state, out, s)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn conv1d_silu_gated_delta_net(
        &self,
        x: &CudaBuffer,
        conv_weight: &CudaBuffer,
        conv_state: &mut CudaBuffer,
        conv_out: &mut CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        state: &mut CudaBuffer,
        out: &mut CudaBuffer,
        conv: ConvShape,
        gdn: GdnShape,
    ) -> Result<()> {
        check::conv1d(x.len, conv_weight.len, conv_state.len, conv_out.len, &conv)?;
        check::gdn(
            conv_out.len,
            ab.len,
            a_log.len,
            dt_bias.len,
            state.len,
            out.len,
            &gdn,
        )?;
        self.staged("conv1d_silu + gated_delta_net", || {
            self.kernels().conv1d_silu_gated_delta_net(
                x,
                conv_weight,
                conv_state,
                conv_out,
                ab,
                a_log,
                dt_bias,
                state,
                out,
                conv,
                gdn,
            )
        })
    }

    fn gdn_replay(
        &self,
        layers: &mut [GdnReplayLayer<'_, CudaBuffer>],
        conv: ConvShape,
        gdn: GdnShape,
    ) -> Result<()> {
        for l in layers.iter() {
            check::gdn_replay_layer(
                l.qkv.len,
                l.conv_out.len,
                l.ab.len,
                l.a_log.len,
                l.dt_bias.len,
                l.conv_state.len,
                l.ssm.len,
                &conv,
                &gdn,
            )?;
        }
        self.timed("gdn_replay", || self.kernels().gdn_replay(layers, conv, gdn))
    }

    fn gated_delta_net_from(
        &self,
        qkv: &CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        state_in: &CudaBuffer,
        state_out: &mut CudaBuffer,
        out: &mut CudaBuffer,
        s: GdnShape,
    ) -> Result<()> {
        self.staged("gated_delta_net verify", || {
            self.kernels()
                .gated_delta_net(qkv, ab, a_log, dt_bias, Some(state_in), state_out, out, s)
        })
    }

    fn gated_delta_net_out(
        &self,
        qkv: &CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        state_in: &CudaBuffer,
        _scratch: &mut CudaBuffer,
        out: &mut CudaBuffer,
        s: GdnShape,
    ) -> Result<()> {
        self.staged("gated_delta_net verify", || {
            self.kernels()
                .gated_delta_net_out(qkv, ab, a_log, dt_bias, state_in, out, s)
        })
    }

    fn conv1d_silu_windows(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        state_in: &CudaBuffer,
        out: &mut CudaBuffer,
        s: ConvShape,
        windows: usize,
    ) -> Result<()> {
        self.staged("conv1d_silu_windows", || {
            self.kernels()
                .conv1d_silu_windows(x, weight, state_in, out, s, windows)
        })
    }

    fn gated_delta_net_windows(
        &self,
        qkv: &CudaBuffer,
        ab: &CudaBuffer,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        state_in: &CudaBuffer,
        out: &mut CudaBuffer,
        s: GdnShape,
        windows: usize,
    ) -> Result<()> {
        self.staged("gated_delta_net_windows", || {
            self.kernels()
                .gated_delta_net_windows(qkv, ab, a_log, dt_bias, state_in, out, s, windows)
        })
    }

    fn attention_windows(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        s: AttnShape,
        window: usize,
    ) -> Result<()> {
        check::attention_windows(q.len, k.len, v.len, out.len, &s, window)?;
        if graph_mode() == GraphMode::Replay {
            // The prefix length is a per-call value the kernel does not stage.
            return Err(Error::Backend(
                "attention_windows in a replayed graph step".into(),
            ));
        }
        self.timed("attention_windows", || {
            self.kernels().attention_windows(q, k, v, out, s, window)
        })
    }

    fn attention_full(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        s: FullAttnShape,
    ) -> Result<()> {
        check::attention_full(q.len, k.len, v.len, out.len, &s)?;
        self.timed("attention_full", || {
            self.kernels().attention_full(q, k, v, out, s)
        })
    }

    fn attention_full_precision(&self, s: FullAttnShape) -> AttnPrecision {
        self.kernels().attention_full_precision(s)
    }

    fn attention_pool(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        s: FullAttnShape,
        seqs: usize,
    ) -> Result<()> {
        check::attention_pool(q.len, k.len, v.len, out.len, &s, seqs)?;
        self.timed("attention_pool", || {
            self.kernels().attention_pool(q, k, v, out, s, seqs)
        })
    }

    fn probe_pool(
        &self,
        u: &CudaBuffer,
        x: &CudaBuffer,
        out: &mut CudaBuffer,
        s: ProbePoolShape,
        seqs: usize,
    ) -> Result<()> {
        check::probe_pool(u.len, x.len, out.len, &s, seqs)?;
        self.timed("probe_pool", || self.kernels().probe_pool(u, x, out, s, seqs))
    }

    fn lookup_u8(&self, src: &CudaBuffer, lut: &CudaBuffer, dst: &mut CudaBuffer, len: usize) -> Result<()> {
        check::lookup_u8(src.len, lut.len, dst.len, len)?;
        self.timed("lookup_u8", || self.kernels().lookup_u8(src, lut, dst, len))
    }

    fn vit_scratch(&self, shape: VitShape) -> Vec<usize> {
        self.kernels()
            .vit_scratch(shape)
            .unwrap_or_else(|| velox_core::backend::vit_scratch_composed(shape))
    }

    fn vit_layers(
        &self,
        x: &mut CudaBuffer,
        layers: &[VitLayer<'_, CudaBuffer>],
        shape: VitShape,
        scratch: &mut [CudaBuffer],
    ) -> Result<()> {
        check::vit_layers(x.len, shape)?;
        if self.kernels().vit_scratch(shape).is_some() {
            return self.timed("vit_layers", || {
                self.kernels().vit_layers(x, layers, shape, scratch)
            });
        }
        velox_core::backend::vit_layers_composed(self, x, layers, shape, scratch)
    }

    fn vit_layers_rope(
        &self,
        x: &mut CudaBuffer,
        layers: &[VitLayer<'_, CudaBuffer>],
        shape: VitShape,
        rope: velox_core::backend::VitRope<'_, CudaBuffer>,
        scratch: &mut [CudaBuffer],
    ) -> Result<()> {
        check::vit_layers_rope(x.len, shape, &rope.shape, rope.positions.len())?;
        if self.kernels().vit_scratch(shape).is_some() {
            return self.timed("vit_layers_rope", || {
                self.kernels().vit_layers_rope(x, layers, shape, rope.table, rope.shape, scratch)
            });
        }
        velox_core::backend::vit_layers_rope_composed(self, x, layers, shape, rope, scratch)
    }

    fn attention_full_seqs(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        s: FullAttnShape,
        seqs: usize,
    ) -> Result<()> {
        check::attention_full_seqs(q.len, k.len, v.len, out.len, &s, seqs)?;
        self.timed("attention_full", || {
            self.kernels().attention_full_seqs(q, k, v, out, s, seqs)
        })
    }

    fn layer_norm(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        bias: &CudaBuffer,
        y: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        check::layer_norm(x.len, weight.len, bias.len, y.len, rows, dim)?;
        self.timed("layer_norm", || {
            self.kernels().layer_norm(x, weight, bias, y, rows, dim, eps)
        })
    }

    fn add_bias(
        &self,
        x: &mut CudaBuffer,
        bias: &CudaBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        check::add_bias(x.len, bias.len, rows, dim)?;
        self.timed("add_bias", || self.kernels().add_bias(x, bias, rows, dim))
    }

    fn snake_beta(
        &self,
        x: &mut CudaBuffer,
        alpha: &CudaBuffer,
        inv_beta: &CudaBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        check::snake_beta(x.len, alpha.len, inv_beta.len, rows, dim)?;
        self.timed("snake_beta", || {
            self.kernels().snake_beta(x, alpha, inv_beta, rows, dim)
        })
    }

    fn gelu(&self, x: &mut CudaBuffer, len: usize, kind: GeluKind) -> Result<()> {
        check::elementwise("gelu", &[x.len], len)?;
        self.timed("gelu", || self.kernels().gelu(x, len, kind))
    }

    fn rope_positions(&self, x: &mut CudaBuffer, positions: &[u32], s: RopePosShape) -> Result<()> {
        check::rope_positions(x.len, positions, &s)?;
        self.staged("rope_positions", || {
            self.kernels().rope_positions(x, positions, s)
        })
    }

    fn rope_table(&self, positions: &[u32], s: RopePosShape) -> Result<CudaBuffer> {
        check::rope_positions(s.tokens * s.heads * s.head_dim, positions, &s)?;
        self.staged("rope_table", || self.kernels().rope_table(positions, s))
    }

    fn add_bias_rope(
        &self,
        x: &mut CudaBuffer,
        bias: Option<&CudaBuffer>,
        positions: &[u32],
        table: &CudaBuffer,
        s: RopePosShape,
    ) -> Result<()> {
        // No table (another backend's, or empty): the unfused ops.
        if table.len < s.tokens * s.rotary_dim {
            if let Some(b) = bias {
                self.add_bias(x, b, s.tokens, s.heads * s.head_dim)?;
            }
            return self.rope_positions(x, positions, s);
        }
        check::add_bias_rope(x.len, bias.map(|b| b.len), table.len, &s)?;
        self.timed("add_bias_rope", || {
            self.kernels().add_bias_rope(x, bias, table, s)
        })
    }

    fn add_bias_gelu(
        &self,
        x: &mut CudaBuffer,
        bias: &CudaBuffer,
        rows: usize,
        dim: usize,
        kind: GeluKind,
    ) -> Result<()> {
        check::add_bias(x.len, bias.len, rows, dim)?;
        self.timed("add_bias_gelu", || {
            self.kernels().add_bias_gelu(x, bias, rows, dim, kind)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn add_bias_add_layer_norm(
        &self,
        acc: &mut CudaBuffer,
        x: &mut CudaBuffer,
        bias: &CudaBuffer,
        weight: &CudaBuffer,
        norm_bias: &CudaBuffer,
        y: &mut CudaBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        check::add_bias(x.len, bias.len, rows, dim)?;
        check::layer_norm(acc.len, weight.len, norm_bias.len, y.len, rows, dim)?;
        self.timed("add_bias_add_layer_norm", || {
            self.kernels()
                .add_bias_add_layer_norm(acc, x, bias, weight, norm_bias, y, rows, dim, eps)
        })
    }
}

pub(crate) fn dtod(dst: *mut f32, src: *const f32, len: usize) -> Result<()> {
    // SAFETY: callers pass validated ranges inside live allocations.
    status(
        unsafe { ffi::velox_cuda_dtod(dst.cast(), src.cast(), len * 4) },
        "copy",
    )
}

#[cfg(test)]
mod host_arena_tests {
    use super::HostArena;

    const P: usize = 4096;

    fn arena(slabs: &[(usize, usize)]) -> HostArena {
        let mut a = HostArena::new();
        a.slabs = slabs.iter().map(|&(b, n)| (b, n, 0)).collect();
        a
    }

    #[test]
    fn carves_clean_then_reuses_dirty() {
        let mut a = arena(&[(0x10_0000, 8 * P)]);
        assert_eq!(a.take(2 * P), Some((0x10_0000, false)));
        a.give(0x10_0000, 2 * P);
        assert_eq!(a.take(2 * P), Some((0x10_0000, true)));
        assert_eq!(a.room(), 6 * P);
    }

    #[test]
    fn returned_pieces_of_one_size_serve_another() {
        // Three 2-page pieces (KV pages) come back; a 5-page piece (a state) fits in them once
        // they coalesce, without carving or pinning.
        let mut a = arena(&[(0x10_0000, 6 * P)]);
        let ps: Vec<usize> = (0..3).map(|_| a.take(2 * P).unwrap().0).collect();
        assert_eq!(a.take(P), None, "slab fully carved");
        for &p in &ps {
            a.give(p, 2 * P);
        }
        assert_eq!(a.free_by_addr.len(), 1, "neighbours merged");
        assert_eq!(a.take(5 * P), Some((0x10_0000, true)));
        assert_eq!(a.free_bytes, P);
        assert_eq!(a.take(P), Some((0x10_0000 + 5 * P, true)));
        assert_eq!(a.take(P), None);
    }

    #[test]
    fn coalesces_in_any_order_and_picks_best_fit() {
        let mut a = arena(&[(0x10_0000, 10 * P)]);
        let p: Vec<usize> = [1, 3, 1, 4, 1]
            .iter()
            .map(|&n| a.take(n * P).unwrap().0)
            .collect();
        // Free the 3-page and 4-page pieces: two holes, not adjacent.
        a.give(p[1], 3 * P);
        a.give(p[3], 4 * P);
        // Best fit: 3 pages go to the 3-page hole.
        assert_eq!(a.take(3 * P), Some((p[1], true)));
        a.give(p[1], 3 * P);
        // Freeing the 1-page pieces between them joins everything into one block.
        a.give(p[2], P);
        a.give(p[0], P);
        a.give(p[4], P);
        assert_eq!(
            a.free_by_addr.iter().collect::<Vec<_>>(),
            vec![(&0x10_0000, &(10 * P))]
        );
        assert_eq!(a.free_by_size.len(), 1);
        assert_eq!(a.free_bytes, 10 * P);
    }

    #[test]
    fn never_merges_across_slabs() {
        // Two slabs back to back in the address space stay separate allocations.
        let mut a = arena(&[(0x10_0000, 2 * P), (0x10_0000 + 2 * P, 2 * P)]);
        let x = a.take(2 * P).unwrap().0;
        let y = a.take(2 * P).unwrap().0;
        assert_eq!(y, x + 2 * P);
        a.give(x, 2 * P);
        a.give(y, 2 * P);
        assert_eq!(a.free_by_addr.len(), 2);
        assert_eq!(a.take(3 * P), None);
    }

    #[test]
    fn fits_only_what_take_could_serve() {
        // Free: a 3-page hole; uncarved: 2 pages.
        let mut a = arena(&[(0x10_0000, 8 * P)]);
        let p = a.take(3 * P).unwrap().0;
        a.take(3 * P).unwrap();
        a.give(p, 3 * P);
        assert!(a.fits([3 * P, 2 * P].into_iter()));
        assert!(a.fits([P, 2 * P, 2 * P].into_iter()));
        // Enough bytes in all, but no piece of 4 pages.
        assert!(!a.fits([4 * P].into_iter()));
        assert!(!a.fits([3 * P, 3 * P].into_iter()));
        // Sizes round up to whole pages; asking takes nothing.
        assert!(!a.fits([3 * P, 2 * P, 1].into_iter()));
        assert_eq!((a.free_bytes, a.room()), (3 * P, 2 * P));
    }
}

#[cfg(test)]
mod graph_key_tests {
    use super::*;

    fn keys(reuse: bool) -> GraphKeys {
        GraphKeys {
            reuse,
            ..GraphKeys::default()
        }
    }

    const STEP: u64 = GRAPH_STATIC | 3 << 16 | 16 | 7 << 40;

    fn bucket(b: u64) -> u64 {
        STEP | b << 24
    }

    #[test]
    fn a_new_bucket_adopts_its_siblings_segments_in_order() {
        let mut g = keys(true);
        let a = bucket(1);
        let segs: Vec<i32> = (0..3)
            .map(|i| g.slot_for(a | (i as u64) << 56, a).unwrap())
            .collect();
        g.recorded.insert(a);
        let b = bucket(9);
        let got: Vec<i32> = (0..3)
            .map(|i| g.slot_for(b | (i as u64) << 56, b).unwrap())
            .collect();
        assert_eq!(got, segs);
        assert!(!g.steps.contains_key(&a) && !g.recorded.contains(&a));
        assert!(g.slots.keys().all(|k| k & !(0x7f << 56) == b));
        assert_eq!(g.adoptions, 1);
        // The sibling's next recording adopts them back, still without new slots.
        let back: Vec<i32> = (0..3)
            .map(|i| g.slot_for(a | (i as u64) << 56, a).unwrap())
            .collect();
        assert_eq!(back, segs);
        assert_eq!(g.next, 3);
    }

    #[test]
    fn other_kinds_sessions_and_dynamic_keys_take_new_slots() {
        let mut g = keys(true);
        let a = bucket(1);
        g.slot_for(a, a).unwrap();
        for other in [
            bucket(2) ^ 1 << 40,
            bucket(2) ^ 1 << 16,
            bucket(2) ^ 1,
            bucket(2) & !GRAPH_STATIC,
        ] {
            g.slot_for(other, other).unwrap();
        }
        assert_eq!(g.adoptions, 0);
        assert_eq!(g.next, 5);
    }

    #[test]
    fn another_sessions_step_is_adopted_only_once_idle() {
        let mut g = keys(true);
        let lane0 = bucket(1);
        let seg = g.slot_for(lane0, lane0).unwrap();
        g.recorded.insert(lane0);
        g.touch(lane0);
        // Lane 1's first recording while lane 0 still runs: slots of its own.
        let lane1 = bucket(1) ^ 1 << 40;
        assert_ne!(g.slot_for(lane1, lane1).unwrap(), seg);
        assert_eq!(g.adoptions, 0);
        // Once lane 0 has been idle long enough, lane 2 updates its graphs instead.
        for _ in 0..=ADOPT_IDLE_RUNS {
            g.touch(lane1);
        }
        let lane2 = bucket(4) ^ 2 << 40;
        assert_eq!(g.slot_for(lane2, lane2).unwrap(), seg);
        assert_eq!(g.adoptions, 1);
        assert!(!g.steps.contains_key(&lane0) && !g.recorded.contains(&lane0));
        // A sibling of the same session (another bucket) still comes first, idle or not.
        let lane1_b = bucket(7) ^ 1 << 40;
        let lane1_seg = g.slots[&lane1];
        assert_eq!(g.slot_for(lane1_b, lane1_b).unwrap(), lane1_seg);
    }

    #[test]
    fn two_backends_never_share_a_slot() {
        // Two engines in one process (serve --asr-gguf): the shim's slots are process-wide.
        let (mut g, mut h) = (keys(false), keys(false));
        let mine: Vec<i32> = (1..6).map(|b| g.slot_for(bucket(b), bucket(b)).unwrap()).collect();
        let theirs: Vec<i32> = (1..6).map(|b| h.slot_for(bucket(b), bucket(b)).unwrap()).collect();
        assert!(mine.iter().all(|s| !theirs.contains(s)), "{mine:?} vs {theirs:?}");
    }

    #[test]
    fn off_by_default() {
        let mut g = keys(false);
        g.slot_for(bucket(1), bucket(1)).unwrap();
        g.slot_for(bucket(2), bucket(2)).unwrap();
        assert_eq!((g.adoptions, g.next), (0, 2));
    }
}

/// `VELOX_ALLOC_TRACE`: device allocations of 8 MiB and more to stderr with the velox frames
/// that asked for them (memory accounting; off by default).
fn alloc_trace(len: usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VELOX_ALLOC_TRACE").is_some()) || len * 4 < (8 << 20) {
        return;
    }
    eprintln!("alloc {:8.1} MiB  {}", (len * 4) as f64 / (1 << 20) as f64, velox_frames());
}

/// The innermost velox frames above the backend, for allocation logs.
fn velox_frames() -> String {
    let bt = std::backtrace::Backtrace::force_capture().to_string();
    let frames: Vec<&str> = bt
        .lines()
        .map(str::trim)
        .filter(|l| {
            (l.contains("velox_models::") || l.contains("velox_engine::") || l.contains("velox_cli::"))
                && !l.starts_with("at ")
        })
        .take(4)
        .collect();
    frames.join(" <- ")
}

/// Runs `f`, a driver call that may create or free an allocation, and logs it when it took at
/// least `VELOX_SLOW_ALLOC_MS` (default 500): under WSL such a call waits for the Windows driver,
/// for seconds at times, and the request it belongs to just looks slow.
fn timed_alloc<T>(what: &str, bytes: usize, f: impl FnOnce() -> T) -> T {
    static MIN: std::sync::OnceLock<u128> = std::sync::OnceLock::new();
    let min = *MIN.get_or_init(|| {
        std::env::var("VELOX_SLOW_ALLOC_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(500)
    });
    let t = std::time::Instant::now();
    let r = f();
    let ms = t.elapsed().as_millis();
    if ms >= min {
        eprintln!(
            "[slow alloc] {what} {:.1} MiB took {ms} ms: {}",
            bytes as f64 / (1 << 20) as f64,
            velox_frames()
        );
    }
    r
}
