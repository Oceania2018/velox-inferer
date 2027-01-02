// Early start: a kernel recorded into a graph may start while the kernel before it still runs
// (programmatic dependent launch), request its weights, and only then wait for its inputs.
//
// A verify pass alternates small kernels, which leave the memory pipes idle, with projections bound
// by reading their weights once. Started early, a projection reads weights while the small kernels
// before it run. The arithmetic and its order do not change, so the results are bit-identical.
//
// A kernel launched with launch_early must:
// - call early_wait() on every thread before it reads or writes anything an earlier kernel writes or
//   reads (weights are never written: they may be read before, and so may what was written before this
//   graph was launched, such as the pointers a step stages and a session state the graph only reads);
// - read such inputs after the wait with plain loads: early_ld, or a pointer that is not
//   `const __restrict__` (nvcc turns those loads, and __ldg, into ld.global.nc, which may be moved over
//   the wait or return what this SM cached before the writer finished).
// early_go() lets the kernel after it start; without it that kernel starts when this one ends. Both
// calls do nothing in a kernel launched plainly. Waits chain: a kernel has ended only after the one it
// waited for has.
#pragma once

#include <utility>

#include "velox_common.cuh"

__device__ __forceinline__ void early_go() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void early_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }

__device__ __forceinline__ float early_ld(const float* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];\n" : "=f"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ float4 early_ld(const float4* p) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

// Whether launches may start early: only while a graph is recorded (eager launches gain nothing under
// WSL, where the host is the bottleneck). VELOX_EARLY_START=0 turns it off.
static inline bool early_start_on() {
    static const bool off = [] {
        const char* v = std::getenv("VELOX_EARLY_START");
        return v != nullptr && v[0] == '0';
    }();
    cudaStreamCaptureStatus s = cudaStreamCaptureStatusNone;
    return !off && cudaStreamIsCapturing(cudaStreamPerThread, &s) == cudaSuccess && s == cudaStreamCaptureStatusActive;
}

// Passes of more rows start every kernel after the one before it: the small kernels compute longer there
// and blocks waiting beside them slow them down (a Qwen4 GDN layer, RTX 5090, early against plain: 34.2
// and 40.0 us at 2 rows, 41.7 and 47.4 at 8, 63.6 and 59.4 at 16).
constexpr int kEarlyRows = 8;

// Launches `kernel` on the calling thread's stream, in clusters of `cluster` CTAs, early if it can and
// the pass has at most kEarlyRows rows.
template <class... P, class... A>
int launch_early(int rows, void (*kernel)(P...), dim3 grid, unsigned threads, int cluster, A&&... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.stream = cudaStreamPerThread;
    cudaLaunchAttribute attr[2];
    int n = 0;
    if (cluster > 1) {
        attr[n].id = cudaLaunchAttributeClusterDimension;
        attr[n].val.clusterDim.x = cluster;
        attr[n].val.clusterDim.y = 1;
        attr[n].val.clusterDim.z = 1;
        ++n;
    }
    if (rows <= kEarlyRows && early_start_on()) {
        attr[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[n].val.programmaticStreamSerializationAllowed = 1;
        ++n;
    }
    cfg.attrs = attr;
    cfg.numAttrs = n;
    return static_cast<int>(cudaLaunchKernelEx(&cfg, kernel, std::forward<A>(args)...));
}
