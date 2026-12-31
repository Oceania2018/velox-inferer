// Top-k over logits rows for sampling: the k best (value desc, index asc; NaN lowest) of the first
// `limit` values of each row, so the host only receives a few candidates instead of the vocabulary.
//
// Two passes. Pass 1: blocks of 256 threads take 4096-value slices of a row and keep the top k of
// each. Pass 2: one 1024-thread block per row keeps the final top k of all slice candidates. Each
// pass selects by k block reductions for k <= kSelectMax (each picks the best value ranked after
// the previous pick), else by a bitonic sort in shared memory; both give the same top k.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <mutex>

#include "velox_common.cuh"

namespace {

constexpr int kSlicePer = 16, kMergePer = 4;
constexpr int kSlice = 256 * kSlicePer;     // values per pass-1 block (61 slices for a 248k vocabulary)
constexpr int kMergeCap = 1024 * kMergePer;  // candidates one pass-2 block can hold
constexpr int kSelectMax = 32;                // largest k selected by reductions

__device__ __forceinline__ float rank_key(float v) { return isnan(v) ? -INFINITY : v; }

// a ranks before b. Index -1 marks padding, which ranks after everything.
__device__ __forceinline__ bool before(float va, int ia, float vb, int ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return va > vb || (va == vb && ia < ib);
}

// Selects the top k of the n (value, index) pairs in shared memory sv/si (THREADS * PER slots,
// entries past n are padding) into out_v/out_i by a bitonic sort of all slots, best first:
// log2(N)^2 / 2 compare-exchange passes, each a single sweep by the block.
template <int THREADS, int PER>
__device__ void block_top_k(float* sv, int* si, int n, int k, float* out_v, int* out_i) {
    constexpr int N = THREADS * PER;
    for (int j = n + static_cast<int>(threadIdx.x); j < N; j += THREADS) sv[j] = -INFINITY, si[j] = -1;
    __syncthreads();
    for (int size = 2; size <= N; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int t = threadIdx.x; t < N / 2; t += THREADS) {
                const int i = 2 * t - (t & (stride - 1)), j = i + stride;
                const bool best_first = (i & size) == 0;
                if (best_first != before(sv[i], si[i], sv[j], si[j])) {
                    const float v = sv[i];
                    const int x = si[i];
                    sv[i] = sv[j], si[i] = si[j];
                    sv[j] = v, si[j] = x;
                }
            }
            __syncthreads();
        }
    }
    for (int r = threadIdx.x; r < k; r += THREADS) out_v[r] = sv[r], out_i[r] = si[r];
}

__device__ __forceinline__ void keep_best(float& v, int& i, float ov, int oi) {
    if (before(ov, oi, v, i)) v = ov, i = oi;
}

// The block-wide best of every thread's (v, i), returned to all threads.
template <int THREADS>
__device__ void block_best(float& v, int& i) {
    __shared__ float wv[THREADS / 32];
    __shared__ int wi[THREADS / 32];
    for (int o = 16; o > 0; o >>= 1) keep_best(v, i, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, i, o));
    if ((threadIdx.x & 31) == 0) wv[threadIdx.x / 32] = v, wi[threadIdx.x / 32] = i;
    __syncthreads();
    v = wv[0], i = wi[0];
    for (int w = 1; w < THREADS / 32; ++w) keep_best(v, i, wv[w], wi[w]);
    __syncthreads();
}

// The top k (k <= kSelectMax) of the pairs each thread holds in registers (index -1: padding)
// into out_v/out_i, best first: round r takes the best pair ranked after round r - 1's pick.
template <int THREADS, int PER>
__device__ void block_select(const float (&v)[PER], const int (&ix)[PER], int k, float* out_v, int* out_i) {
    float pv = INFINITY;
    int pi = -1;
    for (int r = 0; r < k; ++r) {
        float bv = -INFINITY;
        int bi = -1;
#pragma unroll
        for (int p = 0; p < PER; ++p)
            if (ix[p] >= 0 && (r == 0 || before(pv, pi, v[p], ix[p]))) keep_best(bv, bi, v[p], ix[p]);
        block_best<THREADS>(bv, bi);
        if (threadIdx.x == 0) out_v[r] = bv, out_i[r] = bi;
        pv = bv, pi = bi;
    }
}

__global__ void __launch_bounds__(256) top_k_select_slices(const float* __restrict__ x, long long row_len, int limit,
                                                           int k, float* __restrict__ cand_v, int* __restrict__ cand_i) {
    const int row = blockIdx.y, slice = blockIdx.x, slices = gridDim.x;
    const int lo = slice * kSlice;
    const int n = min(kSlice, limit - lo);
    const float* xr = x + row * row_len + lo;
    float v[kSlicePer];
    int ix[kSlicePer];
#pragma unroll
    for (int p = 0; p < kSlicePer; ++p) {
        const int j = p * 256 + threadIdx.x;
        v[p] = j < n ? rank_key(xr[j]) : -INFINITY;
        ix[p] = j < n ? lo + j : -1;
    }
    const long long out = (static_cast<long long>(row) * slices + slice) * k;
    block_select<256, kSlicePer>(v, ix, k, cand_v + out, cand_i + out);
}

__global__ void __launch_bounds__(1024) top_k_select_merge(const float* __restrict__ cand_v,
                                                           const int* __restrict__ cand_i, int n, int k,
                                                           float* __restrict__ out_v, int* __restrict__ out_i) {
    const int row = blockIdx.x;
    float v[kMergePer];
    int ix[kMergePer];
#pragma unroll
    for (int p = 0; p < kMergePer; ++p) {
        const int j = p * 1024 + threadIdx.x;
        v[p] = j < n ? cand_v[static_cast<long long>(row) * n + j] : -INFINITY;
        ix[p] = j < n ? cand_i[static_cast<long long>(row) * n + j] : -1;
    }
    block_select<1024, kMergePer>(v, ix, k, out_v + static_cast<long long>(row) * k, out_i + static_cast<long long>(row) * k);
}

__global__ void __launch_bounds__(256) top_k_slices(const float* __restrict__ x, long long row_len, int limit, int k,
                                                    float* __restrict__ cand_v, int* __restrict__ cand_i) {
    __shared__ float sv[kSlice];
    __shared__ int si[kSlice];
    const int row = blockIdx.y, slice = blockIdx.x, slices = gridDim.x;
    const int lo = slice * kSlice;
    const int n = min(kSlice, limit - lo);
    const float* xr = x + row * row_len + lo;
    for (int p = 0; p < kSlicePer; ++p) {
        const int j = p * 256 + threadIdx.x;
        if (j < n) sv[j] = rank_key(xr[j]), si[j] = lo + j;
    }
    __syncthreads();
    const long long out = (static_cast<long long>(row) * slices + slice) * k;
    block_top_k<256, kSlicePer>(sv, si, n, k, cand_v + out, cand_i + out);
}

__global__ void __launch_bounds__(1024) top_k_merge(const float* __restrict__ cand_v, const int* __restrict__ cand_i,
                                                    int n, int k, float* __restrict__ out_v, int* __restrict__ out_i) {
    __shared__ float sv[kMergeCap];
    __shared__ int si[kMergeCap];
    const int row = blockIdx.x;
    for (int p = 0; p < kMergePer; ++p) {
        const int j = p * 1024 + threadIdx.x;
        if (j < n) sv[j] = cand_v[static_cast<long long>(row) * n + j], si[j] = cand_i[static_cast<long long>(row) * n + j];
    }
    __syncthreads();
    block_top_k<1024, kMergePer>(sv, si, n, k, out_v + static_cast<long long>(row) * k, out_i + static_cast<long long>(row) * k);
}

// The top k through a threshold, without sorting the slices: the k-th largest of the maxima of
// disjoint groups is at most the row's k-th largest value (k groups hold a value that large), so
// the row's top k are among the values at or above it, usually a few hundred. Exact; a row where
// more than kPassCap values pass (flat logits) is reported and the caller sorts the slices.
constexpr int kGroupMax = 256;                      // values per group
constexpr int kSliceGroups = kSlice / kGroupMax;
constexpr int kPassCap = 1024;                      // values a row may pass on; also its most groups

__global__ void __launch_bounds__(256) top_k_group_max(const float* __restrict__ x, long long row_len, int limit,
                                                       float* __restrict__ gmax) {
    const int row = blockIdx.y, slice = blockIdx.x, lo = slice * kSlice, n = min(kSlice, limit - lo);
    const float* xr = x + row * row_len + lo;
    constexpr int PER = kSliceGroups / 8, VALS = kGroupMax / 32;  // groups per warp, values per lane of one
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    float m[PER];
#pragma unroll
    for (int g = 0; g < PER; ++g) {
        m[g] = -INFINITY;
#pragma unroll
        for (int i = 0; i < VALS; ++i) {
            const int j = (warp * PER + g) * kGroupMax + i * 32 + lane;
            if (j < n) m[g] = fmaxf(m[g], rank_key(xr[j]));
        }
    }
#pragma unroll
    for (int g = 0; g < PER; ++g) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m[g] = fmaxf(m[g], __shfl_xor_sync(0xffffffffu, m[g], o));
        if (lane == 0)
            gmax[(static_cast<long long>(row) * gridDim.x + slice) * kSliceGroups + warp * PER + g] = m[g];
    }
}

// thr[row] = the k-th largest group maximum; clears the row's count.
__global__ void __launch_bounds__(1024) top_k_threshold(const float* __restrict__ gmax, int n, int k,
                                                        float* __restrict__ thr, int* __restrict__ count) {
    __shared__ float sv[kPassCap];
    __shared__ int si[kPassCap];
    const int row = blockIdx.x;
    for (int j = threadIdx.x; j < n; j += 1024) sv[j] = gmax[static_cast<long long>(row) * n + j], si[j] = j;
    __syncthreads();
    block_top_k<1024, 1>(sv, si, n, 0, nullptr, nullptr);  // sorts sv; copies nothing out
    if (threadIdx.x == 0) thr[row] = sv[k - 1], count[row] = 0;
}

__global__ void __launch_bounds__(256) top_k_filter(const float* __restrict__ x, long long row_len, int limit,
                                                    const float* __restrict__ thr, int* __restrict__ count,
                                                    float* __restrict__ cand_v, int* __restrict__ cand_i) {
    const int row = blockIdx.y, lo = blockIdx.x * kSlice, n = min(kSlice, limit - lo), lane = threadIdx.x % 32;
    const float* xr = x + row * row_len + lo;
    const float t = thr[row];
#pragma unroll
    for (int p = 0; p < kSlicePer; ++p) {
        const int j = p * 256 + threadIdx.x;
        const float v = j < n ? rank_key(xr[j]) : -INFINITY;
        const unsigned pass = __ballot_sync(0xffffffffu, j < n && v >= t);
        if (pass == 0) continue;
        int at = lane == 0 ? atomicAdd(count + row, __popc(pass)) : 0;
        at = __shfl_sync(0xffffffffu, at, 0) + __popc(pass & ((1u << lane) - 1));
        if (((pass >> lane) & 1) && at < kPassCap)
            cand_v[static_cast<long long>(row) * kPassCap + at] = v, cand_i[static_cast<long long>(row) * kPassCap + at] = lo + j;
    }
}

__global__ void __launch_bounds__(1024) top_k_passed(const float* __restrict__ cand_v, const int* __restrict__ cand_i,
                                                     const int* __restrict__ count, int k, float* __restrict__ out_v,
                                                     int* __restrict__ out_i) {
    __shared__ float sv[kPassCap];
    __shared__ int si[kPassCap];
    const long long row = blockIdx.x;
    const int n = min(count[row], kPassCap);
    for (int j = threadIdx.x; j < n; j += 1024) sv[j] = cand_v[row * kPassCap + j], si[j] = cand_i[row * kPassCap + j];
    __syncthreads();
    block_top_k<1024, 1>(sv, si, n, k, out_v + row * k, out_i + row * k);
}

// k = 1 (greedy argmax, e.g. speculative verify): a reduction instead of sorting each slice.
// Same order as `before`: value desc, then index asc; NaN ranks lowest; index -1 is padding.

template <int THREADS>
__device__ void block_argmax(float v, int i, float* out_v, int* out_i) {
    __shared__ float wv[THREADS / 32];
    __shared__ int wi[THREADS / 32];
    for (int o = 16; o > 0; o >>= 1) keep_best(v, i, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, i, o));
    if ((threadIdx.x & 31) == 0) wv[threadIdx.x / 32] = v, wi[threadIdx.x / 32] = i;
    __syncthreads();
    if (threadIdx.x < 32) {
        v = threadIdx.x < THREADS / 32 ? wv[threadIdx.x] : -INFINITY;
        i = threadIdx.x < THREADS / 32 ? wi[threadIdx.x] : -1;
        for (int o = 16; o > 0; o >>= 1) keep_best(v, i, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, i, o));
        if (threadIdx.x == 0) *out_v = v, *out_i = i;
    }
}

__global__ void __launch_bounds__(256) argmax_slices(const float* __restrict__ x, long long row_len, int limit,
                                                     float* __restrict__ cand_v, int* __restrict__ cand_i) {
    const int row = blockIdx.y, slice = blockIdx.x;
    const int lo = slice * kSlice, n = min(kSlice, limit - lo);
    const float* xr = x + row * row_len + lo;
    float v = -INFINITY;
    int i = -1;
    for (int j = threadIdx.x; j < n; j += 256) keep_best(v, i, rank_key(xr[j]), lo + j);
    const long long out = static_cast<long long>(row) * gridDim.x + slice;
    block_argmax<256>(v, i, cand_v + out, cand_i + out);
}

__global__ void __launch_bounds__(256) argmax_merge(const float* __restrict__ cand_v, const int* __restrict__ cand_i,
                                                    int n, float* __restrict__ out_v, int* __restrict__ out_i) {
    const int row = blockIdx.x;
    float v = -INFINITY;
    int i = -1;
    for (int j = threadIdx.x; j < n; j += 256)
        keep_best(v, i, cand_v[static_cast<long long>(row) * n + j], cand_i[static_cast<long long>(row) * n + j]);
    block_argmax<256>(v, i, out_v + row, out_i + row);
}

struct Scratch {
    std::mutex mu;
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    uint8_t* get(size_t need) {
        if (need > bytes) {
            if (ptr) cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
            if (cudaMalloc(&ptr, need) != cudaSuccess) return nullptr;
            bytes = need;
        }
        return ptr;
    }
};
Scratch g_topk;

// Pinned staging for the results: one async copy and one stream synchronization per call (a
// pageable cudaMemcpy pays a full host round trip per array).
struct HostStage {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    uint8_t* get(size_t need) {
        if (need > bytes) {
            if (ptr) cudaFreeHost(ptr);
            ptr = nullptr;
            bytes = 0;
            if (cudaMallocHost(&ptr, need) != cudaSuccess) return nullptr;
            bytes = need;
        }
        return ptr;
    }
};
HostStage g_topk_host;

// Whether top_k_by_threshold serves this selection: enough groups that the k-th maximum is a cut.
bool top_k_threshold_fits(int limit, int k) {
    static const bool on = [] {
        const char* v = getenv("VELOX_TOPK_THRESHOLD");
        return v == nullptr || v[0] != '0';
    }();
    const int slices = (limit + kSlice - 1) / kSlice;
    return on && k > 1 && slices * k <= kMergeCap && slices * kSliceGroups <= kPassCap && limit / kGroupMax >= 2 * k;
}

// Queues the selection and the copy of its results to `stage`: values, indices, then per row how
// many values passed the threshold (more than kPassCap: that row's results are not valid).
int top_k_by_threshold(const float* x, int rows, long long row_len, int limit, int k, Scratch& scratch,
                       HostStage& host, uint8_t** staged) {
    const int slices = (limit + kSlice - 1) / kSlice, groups = slices * kSliceGroups;
    const size_t nr = static_cast<size_t>(rows), outn = nr * k, pass = nr * kPassCap;
    uint8_t* p = scratch.get((pass + outn) * 8 + nr * 8 + nr * groups * 4);
    uint8_t* stage = host.get(outn * 8 + nr * 4);
    if (!p || !stage) return static_cast<int>(cudaErrorMemoryAllocation);
    float* pass_v = reinterpret_cast<float*>(p);
    int* pass_i = reinterpret_cast<int*>(p + pass * 4);
    uint8_t* out = p + pass * 8;  // values, indices, counts: one copy brings them all
    int* count = reinterpret_cast<int*>(out + outn * 8);
    float* thr = reinterpret_cast<float*>(count + nr);
    float* gmax = thr + nr;
    top_k_group_max<<<dim3(slices, rows), 256>>>(x, row_len, limit, gmax);
    top_k_threshold<<<rows, 1024>>>(gmax, groups, k, thr, count);
    top_k_filter<<<dim3(slices, rows), 256>>>(x, row_len, limit, thr, count, pass_v, pass_i);
    top_k_passed<<<rows, 1024>>>(pass_v, pass_i, count, k, reinterpret_cast<float*>(out),
                                 reinterpret_cast<int*>(out + outn * 4));
    if (const int e = velox_launch_status()) return e;
    *staged = stage;
    return static_cast<int>(cudaMemcpyAsync(stage, out, outn * 8 + nr * 4, cudaMemcpyDeviceToHost, 0));
}

// The staged results of top_k_by_threshold, once its copy has finished; false: a row overflowed.
bool top_k_staged(const uint8_t* stage, size_t rows, int k, int* host_idx, float* host_val) {
    const size_t outn = rows * k;
    const int* n = reinterpret_cast<const int*>(stage + outn * 8);
    for (size_t r = 0; r < rows; ++r)
        if (n[r] > kPassCap) return false;
    memcpy(host_val, stage, outn * 4);
    memcpy(host_idx, stage + outn * 4, outn * 4);
    return true;
}

// A selection queued by velox_portable_top_k_queue, with memory of its own.
struct QueuedTopK {
    std::mutex mu;
    Scratch scratch;
    HostStage host;
    cudaEvent_t done = nullptr;
    uint8_t* stage = nullptr;
    size_t rows = 0;
    int k = 0;
};
constexpr int kQueuedTopK = 2;
QueuedTopK g_topk_queued[kQueuedTopK];

}  // namespace

// velox_portable_top_k without waiting for the results: velox_portable_top_k_wait(slot) reads
// them. A slot holds the last selection queued on it. VELOX_ERR_UNSUPPORTED (nothing queued) for
// shapes the threshold selection does not take.
VELOX_API int velox_portable_top_k_queue(const float* x, int rows, long long row_len, int limit, int k, int slot) {
    if (slot < 0 || slot >= kQueuedTopK || rows <= 0 || rows > 65535 || !top_k_threshold_fits(limit, k))
        return VELOX_ERR_UNSUPPORTED;
    QueuedTopK& q = g_topk_queued[slot];
    std::lock_guard<std::mutex> lock(q.mu);
    if (q.done == nullptr)
        if (cudaError_t e = cudaEventCreateWithFlags(&q.done, cudaEventDisableTiming)) return static_cast<int>(e);
    // A selection never read may still be running in the memory a larger one would replace.
    if (q.stage != nullptr)
        if (cudaError_t e = cudaEventSynchronize(q.done)) return static_cast<int>(e);
    q.stage = nullptr;
    uint8_t* stage = nullptr;
    if (const int e = top_k_by_threshold(x, rows, row_len, limit, k, q.scratch, q.host, &stage)) return e;
    if (cudaError_t e = cudaEventRecord(q.done, cudaStreamPerThread)) return static_cast<int>(e);
    q.stage = stage;
    q.rows = static_cast<size_t>(rows);
    q.k = k;
    // WDDM (Windows, WSL) batches submissions until something flushes them.
    const cudaError_t s = cudaStreamQuery(cudaStreamPerThread);
    return s == cudaErrorNotReady ? 0 : static_cast<int>(s);
}

// Waits for slot `slot`'s selection (not for work queued after it) and reads it.
// VELOX_ERR_UNSUPPORTED: none of this shape is queued, or a row overflowed.
VELOX_API int velox_portable_top_k_wait(int slot, int rows, int k, int* host_idx, float* host_val) {
    if (slot < 0 || slot >= kQueuedTopK) return VELOX_ERR_UNSUPPORTED;
    QueuedTopK& q = g_topk_queued[slot];
    std::lock_guard<std::mutex> lock(q.mu);
    if (q.stage == nullptr || q.rows != static_cast<size_t>(rows) || q.k != k) return VELOX_ERR_UNSUPPORTED;
    if (cudaError_t e = cudaEventSynchronize(q.done)) return static_cast<int>(e);
    const uint8_t* stage = q.stage;
    q.stage = nullptr;
    return top_k_staged(stage, q.rows, k, host_idx, host_val) ? 0 : VELOX_ERR_UNSUPPORTED;
}

// Writes rows * k (index, value) pairs to host arrays; index -1 marks a missing value. Returns
// VELOX_ERR_UNSUPPORTED when the candidates of one row do not fit the merge block.
VELOX_API int velox_portable_top_k(const float* x, int rows, long long row_len, int limit, int k, int* host_idx,
                                   float* host_val) {
    const int slices = (limit + kSlice - 1) / kSlice;
    if (slices * k > kMergeCap || rows <= 0 || rows > 65535) return VELOX_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> lock(g_topk.mu);
    const size_t outn = static_cast<size_t>(rows) * k;
    if (top_k_threshold_fits(limit, k)) {
        uint8_t* stage = nullptr;
        if (const int e = top_k_by_threshold(x, rows, row_len, limit, k, g_topk, g_topk_host, &stage)) return e;
        if (cudaError_t e = cudaStreamSynchronize(0)) return static_cast<int>(e);
        if (top_k_staged(stage, rows, k, host_idx, host_val)) return 0;
    }
    const size_t cand = static_cast<size_t>(rows) * slices * k;
    uint8_t* base = g_topk.get((cand + outn) * 8);
    if (!base) return static_cast<int>(cudaErrorMemoryAllocation);
    float* cand_v = reinterpret_cast<float*>(base);
    int* cand_i = reinterpret_cast<int*>(base + cand * 4);
    float* out_v = reinterpret_cast<float*>(base + cand * 8);
    int* out_i = reinterpret_cast<int*>(base + cand * 8 + outn * 4);
    if (k == 1) {
        argmax_slices<<<dim3(slices, rows), 256>>>(x, row_len, limit, cand_v, cand_i);
        argmax_merge<<<rows, 256>>>(cand_v, cand_i, slices, out_v, out_i);
    } else if (k <= kSelectMax) {
        top_k_select_slices<<<dim3(slices, rows), 256>>>(x, row_len, limit, k, cand_v, cand_i);
        top_k_select_merge<<<rows, 1024>>>(cand_v, cand_i, slices * k, k, out_v, out_i);
    } else {
        top_k_slices<<<dim3(slices, rows), 256>>>(x, row_len, limit, k, cand_v, cand_i);
        top_k_merge<<<rows, 1024>>>(cand_v, cand_i, slices * k, k, out_v, out_i);
    }
    if (const int e = velox_launch_status()) return e;
    // out_v and out_i are adjacent: one copy brings both.
    uint8_t* stage = g_topk_host.get(outn * 8);
    if (!stage) return static_cast<int>(cudaErrorMemoryAllocation);
    if (cudaError_t e = cudaMemcpyAsync(stage, out_v, outn * 8, cudaMemcpyDeviceToHost, 0)) return static_cast<int>(e);
    if (cudaError_t e = cudaStreamSynchronize(0)) return static_cast<int>(e);
    memcpy(host_val, stage, outn * 4);
    memcpy(host_idx, stage + outn * 4, outn * 4);
    return 0;
}

namespace {

// argmax_merge writing the best index as a u32 (the row's best is always found: limit >= 1).
__global__ void __launch_bounds__(256) argmax_merge_to(const float* __restrict__ cand_v, const int* __restrict__ cand_i,
                                                       int n, unsigned int* __restrict__ dst) {
    float v = -INFINITY;
    int i = -1;
    for (int j = threadIdx.x; j < n; j += 256) keep_best(v, i, cand_v[j], cand_i[j]);
    block_best<256>(v, i);
    if (threadIdx.x == 0) *dst = static_cast<unsigned int>(i < 0 ? 0 : i);
}

Scratch g_argmax;  // its own scratch: a captured step must keep its addresses

// Pinned slots the device writes u32 values into, each with an event the host waits on.
constexpr int kFetchSlots = 8;
struct FetchRing {
    std::mutex mu;
    unsigned int* host = nullptr;
    cudaEvent_t ev[kFetchSlots] = {};
    int init() {
        if (host) return 0;
        if (cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&host), kFetchSlots * sizeof(unsigned int),
                                          cudaHostAllocDefault))
            return static_cast<int>(e);
        for (int s = 0; s < kFetchSlots; ++s)
            if (cudaError_t e = cudaEventCreateWithFlags(&ev[s], cudaEventDisableTiming)) return static_cast<int>(e);
        return 0;
    }
} g_fetch;

}  // namespace

// The index of the best of the first `limit` values of one row (ranked as top_k: value desc,
// index asc, NaN last), written to dst as a u32 on the device, so the next step can read it there.
VELOX_API int velox_portable_argmax_to(const float* x, long long row_len, int limit, unsigned int* dst) {
    const int slices = (limit + kSlice - 1) / kSlice;
    if (limit <= 0 || row_len < limit) return VELOX_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> lock(g_argmax.mu);
    uint8_t* base = g_argmax.get(static_cast<size_t>(slices) * 8);
    if (!base) return static_cast<int>(cudaErrorMemoryAllocation);
    float* cand_v = reinterpret_cast<float*>(base);
    int* cand_i = reinterpret_cast<int*>(base + static_cast<size_t>(slices) * 4);
    argmax_slices<<<dim3(slices, 1), 256>>>(x, row_len, limit, cand_v, cand_i);
    argmax_merge_to<<<1, 256>>>(cand_v, cand_i, slices, dst);
    return velox_launch_status();
}

namespace {

// One block per row: the row's best of its first `limit` values (as argmax_slices + merge: value
// desc, index asc, NaN last) as a u32 into dst[row]. No scratch, so a recorded graph keeps no
// address that could move.
__global__ void __launch_bounds__(1024) argmax_rows_kernel(const float* __restrict__ x, long long row_len, int limit,
                                                           unsigned int* __restrict__ dst) {
    const float* xr = x + static_cast<long long>(blockIdx.x) * row_len;
    float v = -INFINITY;
    int i = -1;
    for (int j = threadIdx.x; j < limit; j += 1024) keep_best(v, i, rank_key(xr[j]), j);
    block_best<1024>(v, i);
    if (threadIdx.x == 0) dst[blockIdx.x] = static_cast<unsigned int>(i < 0 ? 0 : i);
}

}  // namespace

// See velox_core::Backend::argmax_rows_to.
VELOX_API int velox_portable_argmax_rows_to(const float* x, int rows, long long row_len, int limit,
                                            unsigned int* dst) {
    if (rows <= 0 || rows > 65535 || limit <= 0 || row_len < limit) return VELOX_ERR_UNSUPPORTED;
    argmax_rows_kernel<<<rows, 1024>>>(x, row_len, limit, dst);
    return velox_launch_status();
}

// Queues a copy of the u32 at src into pinned slot `slot` (0 <= slot < 8) behind the work queued
// so far, with an event; `velox_portable_fetch_u32_wait` waits for that event and reads the slot.
VELOX_API int velox_portable_fetch_u32_begin(const unsigned int* src, int slot) {
    if (slot < 0 || slot >= kFetchSlots) return VELOX_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> lock(g_fetch.mu);
    if (const int e = g_fetch.init()) return e;
    if (cudaError_t e = cudaMemcpyAsync(g_fetch.host + slot, src, sizeof(unsigned int), cudaMemcpyDeviceToHost, 0))
        return static_cast<int>(e);
    return static_cast<int>(cudaEventRecord(g_fetch.ev[slot], 0));
}

VELOX_API int velox_portable_fetch_u32_wait(int slot, unsigned int* out) {
    if (slot < 0 || slot >= kFetchSlots) return VELOX_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> lock(g_fetch.mu);
    if (const int e = g_fetch.init()) return e;
    if (cudaError_t e = cudaEventSynchronize(g_fetch.ev[slot])) return static_cast<int>(e);
    *out = g_fetch.host[slot];
    return 0;
}

namespace {

// Block-wide maximum for blockDim.x a multiple of VELOX_WARP and at most 1024 (see
// velox_block_sum). Every thread gets the result.
__device__ __forceinline__ float block_max(float v, float* scratch) {
    const int lane = threadIdx.x % VELOX_WARP;
    const int warp = threadIdx.x / VELOX_WARP;
    v = velox_warp_max(v);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    v = lane < static_cast<int>(blockDim.x) / VELOX_WARP ? scratch[lane] : -INFINITY;
    v = velox_warp_max(v);
    __syncthreads();
    return v;
}

// One block per row: the maximum of the first `limit` values, then the sum of exp(x - max) (NaN
// counts as -inf), then x[id] - max - log(sum) for each of the n ids.
__global__ void __launch_bounds__(1024) log_softmax_gather_rows(const float* __restrict__ x, long long row_len,
                                                                int limit, const unsigned int* __restrict__ ids,
                                                                int n, float* __restrict__ out) {
    __shared__ float scratch[VELOX_WARP];
    const float* xr = x + static_cast<long long>(blockIdx.x) * row_len;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < limit; j += blockDim.x) m = fmaxf(m, rank_key(xr[j]));
    m = block_max(m, scratch);
    const bool finite = isfinite(m);
    float s = 0.0f;
    if (finite)
        for (int j = threadIdx.x; j < limit; j += blockDim.x) s += expf(rank_key(xr[j]) - m);
    s = velox_block_sum(s, scratch);
    const float log_z = m + logf(s);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const unsigned int id = ids[j];
        out[static_cast<long long>(blockIdx.x) * n + j] =
            finite && id < static_cast<unsigned int>(limit) ? rank_key(xr[id]) - log_z : -INFINITY;
    }
}

Scratch g_gather;
HostStage g_gather_host;

}  // namespace

// Log-softmax over the first `limit` values of each of `rows` rows, read at the n host ids and
// written to host_out as [rows, n]. One upload of the ids and one download of the results.
VELOX_API int velox_portable_log_softmax_gather(const float* x, int rows, long long row_len, int limit,
                                                const unsigned int* host_ids, int n, float* host_out) {
    if (rows <= 0 || rows > 65535 || n <= 0 || limit <= 0 || row_len < limit) return VELOX_ERR_UNSUPPORTED;
    std::lock_guard<std::mutex> lock(g_gather.mu);
    const size_t id_bytes = static_cast<size_t>(n) * 4, out_bytes = static_cast<size_t>(rows) * n * 4;
    uint8_t* base = g_gather.get(id_bytes + out_bytes);
    uint8_t* stage = g_gather_host.get(id_bytes + out_bytes);
    if (!base || !stage) return static_cast<int>(cudaErrorMemoryAllocation);
    unsigned int* ids = reinterpret_cast<unsigned int*>(base);
    float* out = reinterpret_cast<float*>(base + id_bytes);
    memcpy(stage, host_ids, id_bytes);
    if (cudaError_t e = cudaMemcpyAsync(ids, stage, id_bytes, cudaMemcpyHostToDevice, 0)) return static_cast<int>(e);
    log_softmax_gather_rows<<<rows, 1024>>>(x, row_len, limit, ids, n, out);
    if (const int e = velox_launch_status()) return e;
    if (cudaError_t e = cudaMemcpyAsync(stage + id_bytes, out, out_bytes, cudaMemcpyDeviceToHost, 0))
        return static_cast<int>(e);
    if (cudaError_t e = cudaStreamSynchronize(0)) return static_cast<int>(e);
    memcpy(host_out, stage + id_bytes, out_bytes);
    return 0;
}

namespace {

constexpr int kSampleMax = 4096;  // velox_core::check::SAMPLE_MAX: one 1024-thread block sorts it

__device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
    unsigned long long z = x + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// velox_core::rng::counter_uniform: integer hash, then an exact 24-bit conversion.
__device__ __forceinline__ float counter_uniform(unsigned long long seed, unsigned long long counter, unsigned int index) {
    const unsigned long long h = splitmix64(splitmix64(seed ^ splitmix64(counter)) ^ static_cast<unsigned long long>(index));
    return (static_cast<float>(h >> 40) + 0.5f) * (1.0f / 16777216.0f);
}

// One block: sorts the first `limit` values (limit <= 4096) best first, then picks among the top
// k by Gumbel-max (velox_core::rng::gumbel_score, no FMA contraction), ties to the better rank.
// `sc` = {seed, counter} on the device (staged per call, so a recorded graph replays new ones).
__global__ void __launch_bounds__(1024) sample_top_k_to(const float* __restrict__ x, int limit, int k, float inv_t,
                                                        const unsigned long long* __restrict__ sc,
                                                        unsigned int* __restrict__ dst) {
    const unsigned long long seed = sc[0], counter = sc[1];
    __shared__ float sv[kSampleMax];
    __shared__ int si[kSampleMax];
    for (int j = threadIdx.x; j < limit; j += 1024) sv[j] = rank_key(x[j]), si[j] = j;
    block_top_k<1024, kSampleMax / 1024>(sv, si, limit, k, sv, si);
    __syncthreads();
    float best = -INFINITY;
    int rank = -1;
    for (int r = threadIdx.x; r < k; r += 1024) {
        const float v = sv[r];
        float s = -INFINITY;
        if (isfinite(v)) {
            const float u = counter_uniform(seed, counter, static_cast<unsigned int>(si[r]));
            s = __fsub_rn(__fmul_rn(v, inv_t), logf(-logf(u)));
        }
        keep_best(best, rank, s, r);
    }
    block_best<1024>(best, rank);
    if (threadIdx.x == 0) *dst = static_cast<unsigned int>(rank < 0 ? 0 : si[rank]);
}

// One block: applies the HF repetition penalty once per distinct id among ids[0..count) below len.
__global__ void __launch_bounds__(1024) repetition_penalty_ids_kernel(float* __restrict__ x, int len,
                                                                      const unsigned int* __restrict__ ids,
                                                                      const int* __restrict__ count_p, float penalty) {
    const int count = *count_p;
    __shared__ int seen[kSampleMax];
    for (int j = threadIdx.x; j < len; j += 1024) seen[j] = 0;
    __syncthreads();
    for (int j = threadIdx.x; j < count; j += 1024) {
        const unsigned int id = ids[j];
        if (id < static_cast<unsigned int>(len) && atomicExch(&seen[id], 1) == 0) {
            const float v = x[id];
            x[id] = v < 0.0f ? __fmul_rn(v, penalty) : __fdiv_rn(v, penalty);
        }
    }
}

}  // namespace

// See velox_core::Backend::sample_to (limit <= 4096, 1 <= k <= limit, temperature > 0); `sc` is
// {seed, counter} in device memory.
VELOX_API int velox_portable_sample_to(const float* x, int limit, int k, float inv_t, const void* sc,
                                       unsigned int* dst) {
    if (limit <= 0 || limit > kSampleMax || k <= 0 || k > limit) return VELOX_ERR_UNSUPPORTED;
    sample_top_k_to<<<1, 1024>>>(x, limit, k, inv_t, static_cast<const unsigned long long*>(sc), dst);
    return velox_launch_status();
}

// See velox_core::Backend::repetition_penalty_ids (len <= 4096); `count` is an int in device
// memory. Launched even for count 0, so a recorded graph keeps one structure.
VELOX_API int velox_portable_repetition_penalty_ids(float* x, int len, const unsigned int* ids, const void* count,
                                                    float penalty) {
    if (len <= 0 || len > kSampleMax) return VELOX_ERR_UNSUPPORTED;
    repetition_penalty_ids_kernel<<<1, 1024>>>(x, len, ids, static_cast<const int*>(count), penalty);
    return velox_launch_status();
}
