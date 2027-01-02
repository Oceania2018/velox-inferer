// C ABI over the CUDA runtime. Rust binds only to these functions, never to cudaDeviceProp,
// whose layout changes between toolkit versions.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_profiler_api.h>

#include "velox_common.cuh"

VELOX_API int velox_cuda_device_count(int* count) { return static_cast<int>(cudaGetDeviceCount(count)); }

VELOX_API int velox_cuda_device_info(int device, char* name, int name_len, int* major, int* minor, int* sm_count,
                                     size_t* total_mem) {
    cudaDeviceProp p;
    cudaError_t e = cudaGetDeviceProperties(&p, device);
    if (e != cudaSuccess) return static_cast<int>(e);
    std::strncpy(name, p.name, static_cast<size_t>(name_len - 1));
    name[name_len - 1] = '\0';
    *major = p.major;
    *minor = p.minor;
    *sm_count = p.multiProcessorCount;
    *total_mem = p.totalGlobalMem;
    return 0;
}

VELOX_API int velox_cuda_set_device(int device) { return static_cast<int>(cudaSetDevice(device)); }

VELOX_API int velox_cuda_mem_info(size_t* free_bytes, size_t* total_bytes) {
    return static_cast<int>(cudaMemGetInfo(free_bytes, total_bytes));
}

// Device memory in use as nvidia-smi reports it (NVML, loaded at run time: no link dependency).
// Under WDDM cudaMemGetInfo also counts ~1 GiB the driver reserves, which nvidia-smi leaves out;
// budgets people set are in nvidia-smi's terms.
#ifdef _WIN32
VELOX_API int velox_nvml_used(size_t*, size_t*) { return VELOX_ERR_UNSUPPORTED; }
#else
#include <dlfcn.h>
namespace {
struct NvmlMemoryV1 {
    unsigned long long total, free, used;
};
struct NvmlMemoryV2 {
    unsigned int version;
    unsigned long long total, reserved, free, used;
};
using NvmlInit = int (*)();
using NvmlByPci = int (*)(const char*, void**);
using NvmlMemory = int (*)(void*, void*);
}  // namespace

VELOX_API int velox_nvml_used(size_t* used, size_t* total) {
    static void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (lib == nullptr) return VELOX_ERR_UNSUPPORTED;
    static const auto init = reinterpret_cast<NvmlInit>(dlsym(lib, "nvmlInit_v2"));
    static const auto by_pci = reinterpret_cast<NvmlByPci>(dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
    static const auto mem_v2 = reinterpret_cast<NvmlMemory>(dlsym(lib, "nvmlDeviceGetMemoryInfo_v2"));
    static const auto mem_v1 = reinterpret_cast<NvmlMemory>(dlsym(lib, "nvmlDeviceGetMemoryInfo"));
    static const int inited = init != nullptr ? init() : -1;
    if (inited != 0 || by_pci == nullptr) return VELOX_ERR_UNSUPPORTED;
    int dev = 0;
    char bus[32] = {0};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetPCIBusId(bus, sizeof bus, dev) != cudaSuccess)
        return VELOX_ERR_UNSUPPORTED;
    void* handle = nullptr;
    if (by_pci(bus, &handle) != 0) return VELOX_ERR_UNSUPPORTED;
    if (mem_v2 != nullptr) {
        NvmlMemoryV2 m{};
        m.version = static_cast<unsigned int>(sizeof(NvmlMemoryV2)) | (2u << 24);
        if (mem_v2(handle, &m) == 0) {
            *used = m.used;
            *total = m.total;
            return 0;
        }
    }
    if (mem_v1 != nullptr) {
        NvmlMemoryV1 m{};
        if (mem_v1(handle, &m) == 0) {
            *used = m.used;
            *total = m.total;
            return 0;
        }
    }
    return VELOX_ERR_UNSUPPORTED;
}
#endif

// Brackets the region an external profiler (ncu --profile-from-start off) collects.
VELOX_API int velox_cuda_profiler(int on) {
    return static_cast<int>(on ? cudaProfilerStart() : cudaProfilerStop());
}

// Zeroed pinned host memory mapped into the device address space (the same address on both
// sides under unified addressing, which is required).
VELOX_API int velox_cuda_host_alloc(void** ptr, size_t bytes) {
    void* h = nullptr;
    if (cudaError_t e = cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable))
        return static_cast<int>(e);
    void* d = nullptr;
    if (cudaError_t e = cudaHostGetDevicePointer(&d, h, 0)) {
        cudaFreeHost(h);
        return static_cast<int>(e);
    }
    if (d != h) {
        cudaFreeHost(h);
        return VELOX_ERR_UNSUPPORTED;
    }
    memset(h, 0, bytes);
    *ptr = h;
    return 0;
}

VELOX_API int velox_cuda_free_host(void* ptr) { return static_cast<int>(cudaFreeHost(ptr)); }

// Virtual memory (driver cuMem* API, fetched through the runtime so nothing links libcuda).
namespace {
struct Vmm {
    PFN_cuMemGetAllocationGranularity_v10020 granularity = nullptr;
    PFN_cuMemAddressReserve_v10020 reserve = nullptr;
    PFN_cuMemAddressFree_v10020 address_free = nullptr;
    PFN_cuMemCreate_v10020 create = nullptr;
    PFN_cuMemRelease_v10020 release = nullptr;
    PFN_cuMemMap_v10020 map = nullptr;
    PFN_cuMemUnmap_v10020 unmap = nullptr;
    PFN_cuMemSetAccess_v10020 set_access = nullptr;
    bool ok = false;
};
template <typename F>
bool vmm_entry(const char* name, F& f) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess)
        return false;
    f = reinterpret_cast<F>(p);
    return true;
}
const Vmm& vmm() {
    static const Vmm v = [] {
        Vmm v;
        v.ok = vmm_entry("cuMemGetAllocationGranularity", v.granularity) &&
               vmm_entry("cuMemAddressReserve", v.reserve) && vmm_entry("cuMemAddressFree", v.address_free) &&
               vmm_entry("cuMemCreate", v.create) && vmm_entry("cuMemRelease", v.release) &&
               vmm_entry("cuMemMap", v.map) && vmm_entry("cuMemUnmap", v.unmap) &&
               vmm_entry("cuMemSetAccess", v.set_access);
        return v;
    }();
    return v;
}
CUmemAllocationProp vmm_prop() {
    int dev = 0;
    cudaGetDevice(&dev);
    CUmemAllocationProp p = {};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = dev;
    return p;
}
// Driver codes share the runtime's numbering for the failures that matter here (2: out of memory).
int vmm_status(CUresult r) { return static_cast<int>(r); }
}  // namespace

// Chunk size in bytes (0: no virtual memory management on this device or driver).
VELOX_API int velox_vmm_granularity(size_t* bytes) {
    *bytes = 0;
    const Vmm& v = vmm();
    if (!v.ok) return 0;
    // Devices without virtual memory management fail the granularity query.
    const CUmemAllocationProp p = vmm_prop();
    return vmm_status(v.granularity(bytes, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
}

VELOX_API int velox_vmm_reserve(void** va, size_t bytes) {
    CUdeviceptr p = 0;
    const int e = vmm_status(vmm().reserve(&p, bytes, 0, 0, 0));
    *va = reinterpret_cast<void*>(p);
    return e;
}

VELOX_API int velox_vmm_free(void* va, size_t bytes) {
    return vmm_status(vmm().address_free(reinterpret_cast<CUdeviceptr>(va), bytes));
}

// Defined with the stream-ordered pool below.
static bool velox_pool_give_back();

VELOX_API int velox_vmm_create(unsigned long long* handle, size_t bytes) {
    const CUmemAllocationProp p = vmm_prop();
    CUmemGenericAllocationHandle h = 0;
    CUresult r = vmm().create(&h, bytes, &p, 0);
    // Out of memory: the stream-ordered pool may be holding freed blocks (see velox_pool_trim).
    if (r == CUDA_ERROR_OUT_OF_MEMORY && velox_pool_give_back()) r = vmm().create(&h, bytes, &p, 0);
    const int e = vmm_status(r);
    *handle = h;
    return e;
}

VELOX_API int velox_vmm_release(unsigned long long handle) { return vmm_status(vmm().release(handle)); }

VELOX_API int velox_vmm_map(void* va, size_t bytes, unsigned long long handle) {
    const Vmm& v = vmm();
    const CUdeviceptr p = reinterpret_cast<CUdeviceptr>(va);
    if (const int e = vmm_status(v.map(p, bytes, 0, handle, 0))) return e;
    CUmemAccessDesc a = {};
    a.location = vmm_prop().location;
    a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (const int e = vmm_status(v.set_access(p, bytes, &a, 1))) {
        v.unmap(p, bytes);
        return e;
    }
    return 0;
}

VELOX_API int velox_vmm_unmap(void* va, size_t bytes) {
    return vmm_status(vmm().unmap(reinterpret_cast<CUdeviceptr>(va), bytes));
}

VELOX_API int velox_cuda_malloc_zeroed(void** ptr, size_t bytes) {
    cudaError_t e = cudaMalloc(ptr, bytes);
    if (e == cudaErrorMemoryAllocation && velox_pool_give_back()) {
        cudaGetLastError();
        e = cudaMalloc(ptr, bytes);
    }
    if (e != cudaSuccess) return static_cast<int>(e);
    return static_cast<int>(cudaMemset(*ptr, 0, bytes));
}

static std::mutex g_words_mu;
static std::map<uintptr_t, float> g_words;

VELOX_API int velox_cuda_weight_word(const void* word, float* out) {
    const uintptr_t key = reinterpret_cast<uintptr_t>(word);
    std::lock_guard<std::mutex> lock(g_words_mu);
    auto it = g_words.find(key);
    if (it == g_words.end()) {
        float v = 0.0f;
        if (const cudaError_t e = cudaMemcpy(&v, word, 4, cudaMemcpyDefault)) return static_cast<int>(e);
        it = g_words.emplace(key, v).first;
    }
    *out = it->second;
    return 0;
}

// Before the buffer [ptr, ptr + bytes) is freed: see velox_cuda_weight_word.
VELOX_API void velox_cuda_forget_words(const void* ptr, size_t bytes) {
    const uintptr_t at = reinterpret_cast<uintptr_t>(ptr);
    std::lock_guard<std::mutex> lock(g_words_mu);
    g_words.erase(g_words.lower_bound(at), g_words.lower_bound(at + bytes));
}

VELOX_API int velox_cuda_free(void* ptr) { return static_cast<int>(cudaFree(ptr)); }

// Stream-ordered pool for small, short-lived device buffers (per-request inputs, vision outputs,
// tables). Under WDDM/WSL with the device nearly full, cudaMalloc/cudaFree block the engine thread
// for up to seconds (measured: a 12 ms image encode taking 0.3-2 s, all in allocation) while the
// GPU idles; the pool reuses freed memory in stream order instead. Every kernel and copy runs on
// the default stream, so a block freed with cudaFreeAsync is only reused by work queued after its
// last user. VELOX_POOL_ALLOC_MAX_MIB (default 256; 0 = off) caps the size served from the pool,
// VELOX_POOL_KEEP_MIB (default 1024) how much freed memory the pool keeps instead of returning it.
//
// "Freed" is the point: CUDA's release threshold counts every reserved byte, live ones included,
// so with more than the threshold in use each synchronize handed the blocks just freed back to the
// driver and the next allocation of that size mapped them again (WDDM: 0.4-0.5 s for a 98 MB
// vision output, every call). The threshold is therefore unlimited and a free trims the pool to
// its live bytes plus the keep; an allocation that runs out of memory elsewhere first takes back
// all of the pool's unused memory (`velox_pool_give_back`), so it never starves the rest.
struct VeloxPool {
    cudaMemPool_t pool = nullptr;
    size_t max_bytes = 0;
    unsigned long long keep = 0;
};
static const VeloxPool& velox_pool() {
    static const VeloxPool p = [] {
        VeloxPool p;
        const char* e = std::getenv("VELOX_POOL_ALLOC_MAX_MIB");
        long mib = e ? std::atol(e) : 256;
        if (mib <= 0) return p;
        int dev = 0;
        cudaMemPool_t pool;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetDefaultMemPool(&pool, dev) != cudaSuccess) {
            cudaGetLastError();
            return p;
        }
        const char* k = std::getenv("VELOX_POOL_KEEP_MIB");
        p.keep = static_cast<unsigned long long>(k ? std::atol(k) : 1024) << 20;
        unsigned long long unlimited = ~0ULL;
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &unlimited);
        p.pool = pool;
        p.max_bytes = static_cast<size_t>(mib) << 20;
        return p;
    }();
    return p;
}
// The spare bytes velox_cuda_pool_ahead keeps in the pool, and the pool size last seen: a growth past
// it is a driver allocation while serving, and is logged.
static std::atomic<unsigned long long> g_pool_ahead{0};
static std::atomic<unsigned long long> g_pool_seen{0};

static unsigned long long velox_pool_reserved() {
    unsigned long long n = 0;
    if (cudaMemPoolGetAttribute(velox_pool().pool, cudaMemPoolAttrReservedMemCurrent, &n) != cudaSuccess) cudaGetLastError();
    return n;
}

static size_t velox_pool_max_bytes() { return velox_pool().max_bytes; }

// Weights that leave the device while requests are served (a parked side model's) have a pool of
// their own: freed in the request pool, they left holes between live blocks that counted against
// VELOX_POOL_KEEP_MIB, so request buffers went back to the driver after every use.
static thread_local bool t_weight_memory = false;

static std::atomic<cudaMemPool_t> g_weight_pool{nullptr};

static cudaMemPool_t velox_weight_pool() {
    static const cudaMemPool_t made = [] {
        cudaMemPool_t pool = nullptr;
        cudaMemPoolProps props = {};
        props.allocType = cudaMemAllocationTypePinned;
        props.location.type = cudaMemLocationTypeDevice;
        unsigned long long unlimited = ~0ULL;
        if (cudaGetDevice(&props.location.id) != cudaSuccess || cudaMemPoolCreate(&pool, &props) != cudaSuccess) {
            cudaGetLastError();
            std::fprintf(stderr, "cuda: no memory pool for model weights; they share the request pool\n");
            return static_cast<cudaMemPool_t>(nullptr);
        }
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &unlimited);
        g_weight_pool = pool;
        return pool;
    }();
    return made;
}

// Every unused byte of the weight pool back to the driver. Returns whether anything went.
static bool velox_weight_pool_trim() {
    const cudaMemPool_t pool = g_weight_pool;
    if (!pool) return false;
    unsigned long long reserved = 0, used = 0;
    if (cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) != cudaSuccess ||
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (reserved <= used) return false;
    cudaMemPoolTrimTo(pool, used);
    cudaGetLastError();
    return true;
}

// Sets whether this thread's pooled allocations are model weights; returns the previous setting.
// Leaving the outermost scope gives back what loading used only for a while.
VELOX_API int velox_cuda_weight_memory(int on) {
    const bool before = t_weight_memory;
    t_weight_memory = on != 0;
    if (before && !on && g_weight_pool) {
        cudaStreamSynchronize(cudaStreamPerThread);
        cudaGetLastError();
        velox_weight_pool_trim();
    }
    return before;
}

// The pool's unused memory back to the driver (all of it, or all but `keep` bytes). Returns
// whether anything could be released.
static bool velox_pool_trim(unsigned long long keep) {
    const VeloxPool& p = velox_pool();
    if (!p.pool) return false;
    unsigned long long reserved = 0, used = 0;
    if (cudaMemPoolGetAttribute(p.pool, cudaMemPoolAttrReservedMemCurrent, &reserved) != cudaSuccess ||
        cudaMemPoolGetAttribute(p.pool, cudaMemPoolAttrUsedMemCurrent, &used) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (reserved <= used + keep) return false;
    cudaMemPoolTrimTo(p.pool, used + keep);
    cudaGetLastError();
    if (g_pool_ahead) g_pool_seen = velox_pool_reserved();
    return true;
}

// Before retrying an allocation that ran out of memory: wait for pending frees, then release
// every unused pool byte. Returns whether a retry can help.
static bool velox_pool_give_back() {
    if (!velox_pool().pool) return false;
    // This thread's pending frees (a device-wide wait fails while another engine thread captures).
    cudaStreamSynchronize(cudaStreamPerThread);
    cudaGetLastError();
    const bool weights = velox_weight_pool_trim();
    return velox_pool_trim(0) || weights;
}

// Zeroed device memory, from the stream-ordered pool when small enough (`*from_pool` = 1), else
// from cudaMalloc. Free pool blocks with velox_cuda_free_pooled.
VELOX_API int velox_cuda_malloc_pooled(void** ptr, size_t bytes, int* from_pool) {
    *from_pool = 0;
    size_t max_bytes = velox_pool_max_bytes();
    if (max_bytes && bytes <= max_bytes) {
        const cudaMemPool_t weights = t_weight_memory ? velox_weight_pool() : nullptr;
        const cudaError_t e = weights ? cudaMallocFromPoolAsync(ptr, bytes, weights, 0) : cudaMallocAsync(ptr, bytes, 0);
        if (e == cudaSuccess) {
            *from_pool = 1;
            if (g_pool_ahead && !weights) {
                const unsigned long long now = velox_pool_reserved();
                if (now > g_pool_seen.exchange(now)) {
                    unsigned long long used = 0;
                    if (cudaMemPoolGetAttribute(velox_pool().pool, cudaMemPoolAttrUsedMemCurrent, &used) != cudaSuccess) cudaGetLastError();
                    std::fprintf(stderr, "[slow alloc] buffer pool grew to %llu MiB (%llu MiB in use) for a %.1f MiB buffer\n",
                                 now >> 20, used >> 20, bytes / 1048576.0);
                }
            }
            return static_cast<int>(cudaMemsetAsync(*ptr, 0, bytes, 0));
        }
        cudaGetLastError(); // fall back to cudaMalloc
    }
    return velox_cuda_malloc_zeroed(ptr, bytes);
}

// Leaves `bytes` of unused memory in the pool, so short-lived buffers of requests (an image, a
// scoring pass) allocate nothing from the driver.
VELOX_API int velox_cuda_pool_ahead(size_t bytes) {
    if (!velox_pool().pool || bytes == 0) return 0;
    void* p = nullptr;
    if (cudaError_t e = cudaMallocAsync(&p, bytes, 0)) return static_cast<int>(e);
    cudaFreeAsync(p, 0);
    const cudaError_t e = cudaStreamSynchronize(cudaStreamPerThread);
    g_pool_seen = velox_pool_reserved();
    g_pool_ahead = bytes;
    return static_cast<int>(e);
}

// Every unused pool byte past velox_cuda_pool_ahead back to the driver (not just past
// VELOX_POOL_KEEP_MIB), after this thread's
// pending frees: for memory freed on purpose (a parked model), which other users of the device should
// get.
VELOX_API int velox_cuda_pool_release() {
    if (!velox_pool().pool) return 0;
    cudaStreamSynchronize(cudaStreamPerThread);
    cudaGetLastError();
    velox_pool_trim(g_pool_ahead);
    velox_weight_pool_trim();
    return 0;
}

VELOX_API int velox_cuda_free_pooled(void* ptr) {
    const cudaError_t e = cudaFreeAsync(ptr, 0);
    velox_pool_trim(velox_pool().keep);
    return static_cast<int>(e);
}

VELOX_API int velox_cuda_htod(void* dst, const void* src, size_t bytes) {
    return static_cast<int>(cudaMemcpy(dst, src, bytes, cudaMemcpyDefault));
}

// Stream-ordered upload from (pageable) host memory: the driver stages the source before returning.
VELOX_API int velox_cuda_htod_async(void* dst, const void* src, size_t bytes) {
    return static_cast<int>(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, 0));
}

VELOX_API int velox_cuda_dtoh(void* dst, const void* src, size_t bytes) {
    return static_cast<int>(cudaMemcpy(dst, src, bytes, cudaMemcpyDefault));
}

VELOX_API int velox_cuda_dtod(void* dst, const void* src, size_t bytes) {
    // Default: either side may be mapped host memory (unified addressing).
    return static_cast<int>(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, 0));
}

// Windows filled beside the queued work (Backend::window_fill), per thread: one side stream,
// and per window the event its last fill ends with and the one its last reader ends with.
struct VeloxWindows {
    cudaStream_t stream = nullptr;
    cudaEvent_t filled[4] = {}, done[4] = {};
    cudaError_t init() {
        if (stream != nullptr) return cudaSuccess;
        for (int i = 0; i < 4; ++i) {
            if (filled[i] == nullptr)
                if (cudaError_t e = cudaEventCreateWithFlags(&filled[i], cudaEventDisableTiming)) return e;
            if (done[i] == nullptr)
                if (cudaError_t e = cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming)) return e;
        }
        return cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    }
};
static thread_local VeloxWindows t_windows;

VELOX_API int velox_cuda_window_fill(int slot, void* const* dsts, const void* const* srcs, const size_t* sizes,
                                     size_t count) {
    VeloxWindows& w = t_windows;
    if (cudaError_t e = w.init()) return static_cast<int>(e);
    // An event never recorded counts as complete.
    if (cudaError_t e = cudaStreamWaitEvent(w.stream, w.done[slot], 0)) return static_cast<int>(e);
    for (size_t i = 0; i < count; ++i)
        if (cudaError_t e = cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyDefault, w.stream))
            return static_cast<int>(e);
    return static_cast<int>(cudaEventRecord(w.filled[slot], w.stream));
}

VELOX_API int velox_cuda_window_wait(int slot) {
    VeloxWindows& w = t_windows;
    if (cudaError_t e = w.init()) return static_cast<int>(e);
    return static_cast<int>(cudaStreamWaitEvent(cudaStreamPerThread, w.filled[slot], 0));
}

VELOX_API int velox_cuda_window_done(int slot) {
    VeloxWindows& w = t_windows;
    if (cudaError_t e = w.init()) return static_cast<int>(e);
    return static_cast<int>(cudaEventRecord(w.done[slot], cudaStreamPerThread));
}

// Many independent copies in one submission (CUDA 12.8+ batch API), on the per-thread stream.
VELOX_API int velox_cuda_copy_batch(void* const* dsts, const void* const* srcs, const size_t* sizes, size_t count) {
    if (count == 0) return 0;
    cudaMemcpyAttributes attr = {};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t idx = 0;
    return static_cast<int>(
        cudaMemcpyBatchAsync(dsts, srcs, sizes, count, &attr, &idx, 1, cudaStreamPerThread));
}

// Waits for the calling thread's work: every kernel and copy of an engine thread is queued on its
// per-thread default stream. Not the whole device: another engine thread of the same process
// (`serve --asr-gguf`) may be capturing a graph, and a device-wide wait then fails (CUDA error 900).
VELOX_API int velox_cuda_synchronize() { return static_cast<int>(cudaStreamSynchronize(cudaStreamPerThread)); }

VELOX_API const char* velox_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}

VELOX_API int velox_cuda_runtime_version(int* v) { return static_cast<int>(cudaRuntimeGetVersion(v)); }

VELOX_API int velox_cuda_driver_version(int* v) { return static_cast<int>(cudaDriverGetVersion(v)); }

// Small per-call uploads (token ids, positions, offsets) without cudaMalloc/cudaFree, whose free
// synchronizes the device. Outside graphs, bytes go through a pinned ring and an async copy queued
// on the default stream ahead of the kernel that reads them; when the ring wraps, the stream is
// synchronized once so no queued copy still reads a slot being overwritten.
//
// Inside a graph (capture or replay) bytes go to that graph's own pinned region instead, at the
// same offsets on every run, and no copy is queued: the graph's first node copies the whole region
// to the device when it executes. Replaying a graph therefore only rewrites the region on the host.
#include <mutex>
#include <utility>
#include <vector>

namespace {
struct StageRing {
    std::mutex mu;
    unsigned char* host = nullptr;
    unsigned char* dev = nullptr;
    size_t size = 0, off = 0;
};
StageRing g_stage;  // its mutex guards the graph slots; the rings are per thread (below)
constexpr size_t kStageBytes = 8u << 20;

// Each thread stages through its own ring, copied on its own (per-thread default) stream, so a
// wrap waits for that stream only. One shared ring had to wait for every thread's copies, and
// with two engines in one process (`serve --asr-gguf`) a device-wide wait fails while the other
// engine is capturing a graph (CUDA error 900). A ring outlives its thread on a free list.
struct ThreadRing {
    unsigned char* host = nullptr;
    unsigned char* dev = nullptr;
    size_t off = 0;
    ~ThreadRing();
};
std::mutex g_spare_mu;
std::vector<std::pair<unsigned char*, unsigned char*>> g_spare_rings;
ThreadRing::~ThreadRing() {
    if (!host) return;
    cudaStreamSynchronize(cudaStreamPerThread);  // its queued copies still read the ring
    cudaGetLastError();
    std::lock_guard<std::mutex> lock(g_spare_mu);
    g_spare_rings.emplace_back(host, dev);
}
thread_local ThreadRing t_ring;

constexpr size_t kRegionBytes = 64u << 10;
constexpr int kGraphSlots = 4096;
constexpr size_t kRegionBlock = 128;  // regions allocated at once (8 MiB)
struct GraphSlot {
    cudaGraphExec_t exec = nullptr;
    unsigned char* host = nullptr;  // pinned staging region
    unsigned char* dev = nullptr;
    cudaEvent_t done = nullptr;     // recorded after each launch
    bool launched = false;
    size_t bytes = 0;               // device memory its executable graph took (measured)
};
std::vector<GraphSlot> g_slots(kGraphSlots);
size_t g_graph_bytes = 0;  // sum of the slots' bytes
// Per thread: each engine thread captures and replays its own graphs on its own stream (two
// engines in one process, `serve --asr-gguf`); the slots themselves are disjoint between them
// (the Rust side hands out fresh slots process-wide).
thread_local int g_region = -1;  // slot whose region stage() fills, -1 outside graphs
thread_local size_t g_region_off = 0;

// Staging regions no slot has yet, allocated many at once: an allocation takes up to 20 s under
// WSL once the device is nearly full.
std::vector<std::pair<unsigned char*, unsigned char*>> g_regions;
int add_regions() {
    unsigned char *host = nullptr, *dev = nullptr;
    if (cudaError_t e = cudaMallocHost(&host, kRegionBlock * kRegionBytes)) return static_cast<int>(e);
    std::memset(host, 0, kRegionBlock * kRegionBytes);
    if (cudaError_t e = cudaMalloc(&dev, kRegionBlock * kRegionBytes)) {
        cudaFreeHost(host);
        return static_cast<int>(e);
    }
    for (size_t i = kRegionBlock; i-- > 0;) g_regions.emplace_back(host + i * kRegionBytes, dev + i * kRegionBytes);
    return 0;
}

// Allocates the slot's region and event on first use and waits until its previous launch has
// consumed the region, so the host may rewrite it.
int prepare_slot(int slot) {
    GraphSlot& s = g_slots[slot];
    if (!s.host) {
        VeloxSlow slow("graph region", 2 * kRegionBytes);
        if (g_regions.empty())
            if (const int e = add_regions()) return e;
        s.host = g_regions.back().first;
        s.dev = g_regions.back().second;
        g_regions.pop_back();
        if (cudaError_t e = cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming)) return static_cast<int>(e);
    }
    if (s.launched) {
        if (cudaError_t e = cudaEventSynchronize(s.done)) return static_cast<int>(e);
    }
    return 0;
}
}  // namespace

namespace {
// The scratch arena (velox_cuda_scratch_reserve): never freed, like the scratch it serves.
struct ScratchBlock {
    char* base;
    size_t cap, used;
};
struct ScratchArena {
    std::mutex mu;
    std::vector<ScratchBlock> blocks;
} g_arena;
}  // namespace

// Makes sure one block of the arena that VeloxScratch growth bump-allocates from has `bytes` free.
VELOX_API int velox_cuda_scratch_reserve(size_t bytes) {
    std::lock_guard<std::mutex> lock(g_arena.mu);
    if (bytes == 0) return 0;
    for (const ScratchBlock& b : g_arena.blocks)
        if (b.cap - b.used >= bytes) return 0;
    void* p = nullptr;
    if (cudaError_t e = cudaMalloc(&p, bytes)) return static_cast<int>(e);
    g_arena.blocks.push_back({static_cast<char*>(p), bytes, 0});
    return 0;
}

VELOX_API void* velox_cuda_scratch_take(size_t bytes) {
    std::lock_guard<std::mutex> lock(g_arena.mu);
    const size_t n = (bytes + 255) / 256 * 256;
    for (ScratchBlock& b : g_arena.blocks)
        if (b.cap - b.used >= n) {
            void* p = b.base + b.used;
            b.used += n;
            return p;
        }
    return nullptr;
}

namespace {
thread_local int g_scratch_bank = 0;
std::mutex g_handed_mu;
std::vector<VeloxScratchBuffers> g_handed;  // by token; empty once taken
}  // namespace

VeloxScratchBuffers& velox_scratch_buffers() {
    thread_local VeloxScratchBuffers mine;
    return mine;
}

namespace {
thread_local unsigned long long g_scratch_grown = 0, g_scratch_from_driver = 0;
}  // namespace
void velox_scratch_grew(bool from_driver) {
    ++g_scratch_grown;
    g_scratch_from_driver += from_driver;
}
VELOX_API unsigned long long velox_cuda_scratch_growth(unsigned long long* from_driver) {
    *from_driver = g_scratch_from_driver;
    return g_scratch_grown;
}

// Gives up the calling thread's scratch for another thread to take (velox_cuda_scratch_take_over): the
// engine warms up on one thread and serves on another, which would grow all of it again, on requests.
// Waits for the work that uses it. Returns a token.
VELOX_API int velox_cuda_scratch_hand_over(int* token) {
    if (cudaError_t e = cudaDeviceSynchronize()) return static_cast<int>(e);
    std::lock_guard<std::mutex> lock(g_handed_mu);
    *token = static_cast<int>(g_handed.size());
    g_handed.push_back(std::move(velox_scratch_buffers()));
    velox_scratch_buffers().clear();
    return 0;
}

// The calling thread takes the scratch behind `token`, where it has none of its own yet.
VELOX_API void velox_cuda_scratch_take_over(int token) {
    std::lock_guard<std::mutex> lock(g_handed_mu);
    if (token < 0 || token >= static_cast<int>(g_handed.size())) return;
    velox_scratch_buffers().merge(g_handed[token]);
    g_handed[token].clear();
}

// The calling thread's VeloxScratch bank (0..15): kernels launched (or recorded) under bank b use
// buffers of their own, so graphs recorded under different banks may run concurrently.
VELOX_API void velox_cuda_set_scratch_bank(int bank) { g_scratch_bank = bank & 15; }
VELOX_API int velox_cuda_scratch_bank() { return g_scratch_bank; }

// One staging ring ready for the next thread that stages (the engine worker starts after warm-up,
// with a ring of its own), and regions for the graph slots requests will add.
VELOX_API int velox_cuda_ring_ahead() {
    {
        std::lock_guard<std::mutex> lock(g_stage.mu);
        if (g_regions.size() < kRegionBlock)
            if (const int e = add_regions()) return e;
    }
    std::lock_guard<std::mutex> lock(g_spare_mu);
    if (!g_spare_rings.empty()) return 0;
    unsigned char* h = nullptr;
    unsigned char* d = nullptr;
    if (cudaError_t e = cudaMallocHost(&h, kStageBytes)) return static_cast<int>(e);
    if (cudaError_t e = cudaMalloc(&d, kStageBytes)) {
        cudaFreeHost(h);
        return static_cast<int>(e);
    }
    g_spare_rings.emplace_back(h, d);
    return 0;
}

VELOX_API int velox_cuda_stage(const void* src, size_t bytes, void** dev_out) {
    if (g_region >= 0) {
        std::lock_guard<std::mutex> lock(g_stage.mu);
        GraphSlot& s = g_slots[g_region];
        const size_t n = (bytes + 15) / 16 * 16;
        if (g_region_off + n > kRegionBytes) return VELOX_ERR_UNSUPPORTED;
        std::memcpy(s.host + g_region_off, src, bytes);
        *dev_out = s.dev + g_region_off;
        g_region_off += n;
        return 0;
    }
    if (bytes > kStageBytes / 2) return VELOX_ERR_UNSUPPORTED;
    ThreadRing& r = t_ring;
    if (!r.host) {
        {
            std::lock_guard<std::mutex> lock(g_spare_mu);
            if (!g_spare_rings.empty()) {
                r.host = g_spare_rings.back().first;
                r.dev = g_spare_rings.back().second;
                g_spare_rings.pop_back();
            }
        }
        if (!r.host) {
            VeloxSlow slow("staging ring", 2 * kStageBytes);
            unsigned char* h = nullptr;
            unsigned char* d = nullptr;
            if (cudaError_t e = cudaMallocHost(&h, kStageBytes)) return static_cast<int>(e);
            if (cudaError_t e = cudaMalloc(&d, kStageBytes)) {
                cudaFreeHost(h);
                return static_cast<int>(e);
            }
            r.host = h;
            r.dev = d;
        }
        r.off = 0;
    }
    const size_t n = (bytes + 255) / 256 * 256;
    if (r.off + n > kStageBytes) {
        // Only this thread's copies read this ring, all queued on its stream.
        if (cudaError_t e = cudaStreamSynchronize(cudaStreamPerThread)) return static_cast<int>(e);
        r.off = 0;
    }
    std::memcpy(r.host + r.off, src, bytes);
    void* d = r.dev + r.off;
    if (cudaError_t e = cudaMemcpyAsync(d, r.host + r.off, bytes, cudaMemcpyHostToDevice, cudaStreamPerThread))
        return static_cast<int>(e);
    r.off += n;
    *dev_out = d;
    return 0;
}

// 1 while a graph is being captured or replayed (its region is the staging target).
VELOX_API int velox_cuda_in_graph() {
    std::lock_guard<std::mutex> lock(g_stage.mu);
    return g_region >= 0 ? 1 : 0;
}

// CUDA events for op timing (VELOX_GPU_TIMING): recorded on the default stream around each op.
VELOX_API int velox_cuda_event_create(void** e) {
    return static_cast<int>(cudaEventCreate(reinterpret_cast<cudaEvent_t*>(e)));
}
VELOX_API int velox_cuda_event_record(void* e) { return static_cast<int>(cudaEventRecord(static_cast<cudaEvent_t>(e), 0)); }
VELOX_API int velox_cuda_event_elapsed(void* start, void* end, float* ms) {
    if (cudaError_t err = cudaEventSynchronize(static_cast<cudaEvent_t>(end))) return static_cast<int>(err);
    return static_cast<int>(cudaEventElapsedTime(ms, static_cast<cudaEvent_t>(start), static_cast<cudaEvent_t>(end)));
}
VELOX_API int velox_cuda_event_destroy(void* e) { return static_cast<int>(cudaEventDestroy(static_cast<cudaEvent_t>(e))); }

// Fences (Backend::fence): an event without timing recorded on the calling thread's default
// stream, after all of its prior work (everything an engine thread queues is on that stream). Not
// the legacy stream: it orders after every blocking stream, so it fails while another engine thread
// of the process is capturing a graph (CUDA error 900).
VELOX_API int velox_cuda_fence_record(void** e) {
    cudaEvent_t ev = nullptr;
    if (cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)) return static_cast<int>(err);
    if (cudaError_t err = cudaEventRecord(ev, cudaStreamPerThread)) {
        cudaEventDestroy(ev);
        return static_cast<int>(err);
    }
    *e = ev;
    return 0;
}
VELOX_API int velox_cuda_fence_wait(void* e) { return static_cast<int>(cudaEventSynchronize(static_cast<cudaEvent_t>(e))); }

// CUDA graphs over the (per-thread) default stream, one per slot. A step is captured (again
// whenever the caller cannot promise an identical recording), patched into the slot's executable
// graph (cudaGraphExecUpdate) or instantiated, and launched as one submission. A static step is
// afterwards replayed: the caller re-runs its host code with launches skipped, so staged inputs
// land in the slot's region, and the executable graph is launched as it is.

// Starts capturing slot `slot`; its region becomes the staging target and is copied to the device
// by the graph's first node. Relaxed mode lets grow-only scratch allocate during capture.
VELOX_API int velox_cuda_graph_begin(int slot) {
    if (slot < 0 || slot >= kGraphSlots) return VELOX_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> lock(g_stage.mu);
    if (const int e = prepare_slot(slot)) return e;
    if (cudaError_t e = cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeRelaxed))
        return static_cast<int>(e);
    GraphSlot& s = g_slots[slot];
    if (cudaError_t e = cudaMemcpyAsync(s.dev, s.host, kRegionBytes, cudaMemcpyHostToDevice, cudaStreamPerThread)) {
        cudaGraph_t g = nullptr;
        cudaStreamEndCapture(cudaStreamPerThread, &g);
        if (g != nullptr) cudaGraphDestroy(g);
        return static_cast<int>(e);
    }
    g_region = slot;
    g_region_off = 0;
    return 0;
}

namespace {
// Nodes a capturing stream's next node depends on, with the edges' data.
struct CaptureDeps {
    std::vector<cudaGraphNode_t> nodes;
    std::vector<cudaGraphEdgeData> edges;
    int append() {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        const cudaGraphNode_t* d = nullptr;
        const cudaGraphEdgeData* e = nullptr;
        size_t n = 0;
        if (cudaError_t r = cudaStreamGetCaptureInfo(cudaStreamPerThread, &st, nullptr, nullptr, &d, &e, &n))
            return static_cast<int>(r);
        if (st != cudaStreamCaptureStatusActive) return VELOX_ERR_UNSUPPORTED;
        for (size_t i = 0; i < n; ++i) {
            if (std::find(nodes.begin(), nodes.end(), d[i]) != nodes.end()) continue;
            nodes.push_back(d[i]);
            edges.push_back(e != nullptr ? e[i] : cudaGraphEdgeData{});
        }
        return 0;
    }
    int set() {
        return static_cast<int>(cudaStreamUpdateCaptureDependencies(cudaStreamPerThread, nodes.data(), edges.data(),
                                                                    nodes.size(), cudaStreamSetCaptureDependencies));
    }
};
thread_local CaptureDeps g_branch_fork, g_branch_ends;
}  // namespace

// Parallel branches of the graph this thread is capturing: 0 before the first one, 1 before each
// further one (it starts where the first did), 2 after the last (what follows waits for all).
VELOX_API int velox_cuda_graph_branch(int at) {
    if (at == 0) {
        g_branch_fork = {};
        g_branch_ends = {};
        return g_branch_fork.append();
    }
    if (const int e = g_branch_ends.append()) return e;
    return at == 1 ? g_branch_fork.set() : g_branch_ends.set();
}

// Starts a replay of slot `slot` (captured before): staging goes to its region again.
VELOX_API int velox_cuda_graph_replay_begin(int slot) {
    if (slot < 0 || slot >= kGraphSlots || g_slots[slot].exec == nullptr) return VELOX_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> lock(g_stage.mu);
    if (const int e = prepare_slot(slot)) return e;
    g_region = slot;
    g_region_off = 0;
    return 0;
}

namespace {
// VELOX_GAP_TRACE=1: GPU time between consecutive graph launches (the stream idles while the host
// prepares the next one), reported every 2000 launches; gaps over 20 ms (between requests) are
// left out.
struct GapTrace {
    bool on = getenv("VELOX_GAP_TRACE") != nullptr;
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> ev;
    void report() {
        double busy = 0, gaps = 0;
        int counted = 0;
        for (size_t i = 0; i < ev.size(); ++i) {
            float ms = 0;
            cudaEventSynchronize(ev[i].second);
            cudaEventElapsedTime(&ms, ev[i].first, ev[i].second);
            busy += ms;
            if (i + 1 < ev.size()) {
                float g = 0;
                cudaEventSynchronize(ev[i + 1].first);
                cudaEventElapsedTime(&g, ev[i].second, ev[i + 1].first);
                if (g < 20.0f) gaps += g, ++counted;
            }
        }
        fprintf(stderr, "[gaps] %zu launches: busy %.1f ms, gaps %.1f ms (%.1f us per gap)\n", ev.size(), busy, gaps,
                counted ? 1000.0 * gaps / counted : 0.0);
        for (auto& p : ev) cudaEventDestroy(p.first), cudaEventDestroy(p.second);
        ev.clear();
    }
};
GapTrace g_gaps;

int launch_slot(int slot) {
    GraphSlot& s = g_slots[slot];
    cudaEvent_t t0 = nullptr, t1 = nullptr;
    if (g_gaps.on) {
        cudaEventCreate(&t0);
        cudaEventRecord(t0, cudaStreamPerThread);
    }
    VeloxSlow slow("graph launch", 0);
    if (cudaError_t e = cudaGraphLaunch(s.exec, cudaStreamPerThread)) return static_cast<int>(e);
    if (g_gaps.on) {
        cudaEventCreate(&t1);
        cudaEventRecord(t1, cudaStreamPerThread);
        g_gaps.ev.emplace_back(t0, t1);
        if (g_gaps.ev.size() >= 2000) g_gaps.report();
    }
    s.launched = true;
    if (cudaError_t e = cudaEventRecord(s.done, cudaStreamPerThread)) return static_cast<int>(e);
    // WDDM (Windows, WSL) batches submissions until something flushes them; a stream query does,
    // so a step's first segment starts while the host still submits the rest.
    const cudaError_t q = cudaStreamQuery(cudaStreamPerThread);
    return q == cudaErrorNotReady ? 0 : static_cast<int>(q);
}
}  // namespace

// Ends the capture and launches it as slot `slot`'s graph.
VELOX_API int velox_cuda_graph_end_launch(int slot) {
    if (slot < 0 || slot >= kGraphSlots) return VELOX_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> lock(g_stage.mu);
    g_region = -1;
    cudaGraph_t g = nullptr;
    if (cudaError_t e = cudaStreamEndCapture(cudaStreamPerThread, &g)) return static_cast<int>(e);
    cudaGraphExec_t& exec = g_slots[slot].exec;
    if (exec != nullptr) {
        cudaGraphExecUpdateResultInfo info;
        VeloxSlow slow("graph update", 0);
        if (cudaGraphExecUpdate(exec, g, &info) != cudaSuccess) {
            (void)cudaGetLastError();
            if (getenv("VELOX_GRAPH_DEBUG"))
                fprintf(stderr, "[graph] slot %d update failed (result %d, node %p)\n", slot,
                        static_cast<int>(info.result), static_cast<void*>(info.errorNode));
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
    }
    if (exec == nullptr) {
        // Executable graphs take device memory the caller budgets (velox_cuda_graph_bytes): the
        // free-memory drop across instantiation is this graph's share (driver pages, so coarse).
        VeloxSlow slow("graph instantiate", 0);
        GraphSlot& s = g_slots[slot];
        g_graph_bytes -= s.bytes;
        s.bytes = 0;
        size_t before = 0, after = 0, total = 0;
        cudaMemGetInfo(&before, &total);
        auto t_inst = std::chrono::steady_clock::now();
        if (cudaError_t e = cudaGraphInstantiate(&exec, g, 0)) {
            cudaGraphDestroy(g);
            exec = nullptr;
            return static_cast<int>(e);
        }
        cudaMemGetInfo(&after, &total);
        if (getenv("VELOX_GRAPH_DEBUG")) {
            size_t nodes = 0;
            cudaGraphGetNodes(g, nullptr, &nodes);
            fprintf(stderr, "[graph] slot %d instantiate %.1f ms, %zu nodes, %zu MiB\n", slot,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_inst).count(),
                    nodes, (before > after ? before - after : 0) >> 20);
        }
        s.bytes = before > after ? before - after : 0;
        g_graph_bytes += s.bytes;
    }
    cudaGraphDestroy(g);
    return launch_slot(slot);
}

// Launches slot `slot`'s graph as captured, its region rewritten by the replayed host code.
VELOX_API int velox_cuda_graph_replay_launch(int slot) {
    if (slot < 0 || slot >= kGraphSlots || g_slots[slot].exec == nullptr) return VELOX_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> lock(g_stage.mu);
    g_region = -1;
    return launch_slot(slot);
}

namespace {
// Replays held for velox_cuda_graph_launch_deferred, and the side streams they run on.
thread_local std::vector<int> g_deferred;
thread_local std::vector<cudaStream_t> g_side;
thread_local cudaEvent_t g_fork = nullptr;
}  // namespace

// Ends a replay of slot `slot` like velox_cuda_graph_replay_launch, but holds its launch for
// velox_cuda_graph_launch_deferred.
VELOX_API int velox_cuda_graph_replay_defer(int slot) {
    if (slot < 0 || slot >= kGraphSlots || g_slots[slot].exec == nullptr) return VELOX_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> lock(g_stage.mu);
    g_region = -1;
    g_deferred.push_back(slot);
    return 0;
}

// Launches the held replays. One runs on the default stream as usual; several run each on a side
// stream of its own, at once: forked after all work queued so far and joined back before any later
// work. The caller guarantees they are independent (disjoint buffers, distinct scratch banks).
VELOX_API int velox_cuda_graph_launch_deferred() {
    std::lock_guard<std::mutex> lock(g_stage.mu);
    std::vector<int> slots;
    slots.swap(g_deferred);
    if (slots.empty()) return 0;
    if (slots.size() == 1) return launch_slot(slots[0]);
    if (g_fork == nullptr)
        if (cudaError_t e = cudaEventCreateWithFlags(&g_fork, cudaEventDisableTiming)) return static_cast<int>(e);
    while (g_side.size() < slots.size()) {
        cudaStream_t st = nullptr;
        if (cudaError_t e = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)) return static_cast<int>(e);
        g_side.push_back(st);
    }
    if (cudaError_t e = cudaEventRecord(g_fork, cudaStreamPerThread)) return static_cast<int>(e);
    for (size_t i = 0; i < slots.size(); ++i) {
        GraphSlot& s = g_slots[slots[i]];
        if (s.exec == nullptr) return VELOX_ERR_UNSUPPORTED;
        if (cudaError_t e = cudaStreamWaitEvent(g_side[i], g_fork, 0)) return static_cast<int>(e);
        VeloxSlow slow("graph launch", 0);
        if (cudaError_t e = cudaGraphLaunch(s.exec, g_side[i])) return static_cast<int>(e);
        s.launched = true;
        if (cudaError_t e = cudaEventRecord(s.done, g_side[i])) return static_cast<int>(e);
    }
    for (int slot : slots)
        if (cudaError_t e = cudaStreamWaitEvent(cudaStreamPerThread, g_slots[slot].done, 0)) return static_cast<int>(e);
    // WDDM batches submissions until something flushes them (see launch_slot).
    for (size_t i = 0; i < slots.size(); ++i) {
        const cudaError_t q = cudaStreamQuery(g_side[i]);
        if (q != cudaSuccess && q != cudaErrorNotReady) return static_cast<int>(q);
    }
    return 0;
}

// Forgets held replays without launching them (their host code failed).
VELOX_API void velox_cuda_graph_drop_deferred() {
    std::lock_guard<std::mutex> lock(g_stage.mu);
    g_deferred.clear();
}

// Releases slot `slot`'s executable graph (after its last launch completes); its staging region
// stays for the slot's next capture.
VELOX_API int velox_cuda_graph_release(int slot) {
    if (slot < 0 || slot >= kGraphSlots) return VELOX_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> lock(g_stage.mu);
    GraphSlot& s = g_slots[slot];
    if (s.launched) {
        if (cudaError_t e = cudaEventSynchronize(s.done)) return static_cast<int>(e);
        s.launched = false;
    }
    if (s.exec != nullptr) {
        if (cudaError_t e = cudaGraphExecDestroy(s.exec)) return static_cast<int>(e);
        s.exec = nullptr;
    }
    g_graph_bytes -= s.bytes;
    s.bytes = 0;
    return 0;
}

namespace {
struct FillArgs {
    void* p[24];
};
// Does nothing; four of them, as a graph's kernels are not all one.
template <int I>
__global__ void graph_fill_kernel(FillArgs a) {
    if (a.p[0] != nullptr) *static_cast<int*>(a.p[0]) = I;
}
}  // namespace

// Leaves the driver at least `bytes` of free memory for executable graphs. It keeps what a
// destroyed graph held and builds later ones in it, in 0.3-3 ms each; only when it has none left
// does it allocate device memory, which took up to 77 s mid-request under WSL. So graphs of a
// decode step's sizes are made here, while nothing waits, and destroyed.
VELOX_API int velox_cuda_graph_ahead(size_t bytes) {
    std::lock_guard<std::mutex> lock(g_stage.mu);
    std::vector<cudaGraphExec_t> made;
    size_t before = 0, now = 0, total = 0;
    cudaMemGetInfo(&before, &total);
    now = before;
    cudaError_t err = cudaSuccess;
    for (const int nodes : {720, 360, 80}) {
        cudaStream_t st = cudaStreamPerThread;
        if ((err = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed)) != cudaSuccess) break;
        const FillArgs a{};
        for (int i = 0; i < nodes; i += 4) {
            graph_fill_kernel<0><<<1, 64, 0, st>>>(a);
            graph_fill_kernel<1><<<1, 64, 0, st>>>(a);
            graph_fill_kernel<2><<<1, 64, 0, st>>>(a);
            graph_fill_kernel<3><<<1, 64, 0, st>>>(a);
        }
        cudaGraph_t g = nullptr;
        if ((err = cudaStreamEndCapture(st, &g)) != cudaSuccess) break;
        // A third of the bytes for each size. What the driver has free already is used up first.
        const size_t start = now;
        for (int i = 0; i < 1024 && start - std::min(start, now) < bytes / 3; ++i) {
            cudaGraphExec_t e = nullptr;
            if ((err = cudaGraphInstantiate(&e, g, 0)) != cudaSuccess) break;
            made.push_back(e);
            cudaMemGetInfo(&now, &total);
        }
        cudaGraphDestroy(g);
        if (err != cudaSuccess) break;
    }
    for (cudaGraphExec_t e : made) cudaGraphExecDestroy(e);
    if (getenv("VELOX_GRAPH_DEBUG"))
        fprintf(stderr, "[graph] %zu graphs made ahead, %zu MiB\n", made.size(), (before - std::min(before, now)) >> 20);
    (void)cudaGetLastError();
    return static_cast<int>(err);
}

// Device bytes the slots' executable graphs hold.
VELOX_API size_t velox_cuda_graph_bytes() {
    std::lock_guard<std::mutex> lock(g_stage.mu);
    return g_graph_bytes;
}

// Ends a capture or replay whose host code failed, discarding a capture.
VELOX_API int velox_cuda_graph_abort() {
    std::lock_guard<std::mutex> lock(g_stage.mu);
    g_region = -1;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
        cudaGraph_t g = nullptr;
        cudaStreamEndCapture(cudaStreamPerThread, &g);
        if (g != nullptr) cudaGraphDestroy(g);
    }
    return static_cast<int>(cudaGetLastError());
}
