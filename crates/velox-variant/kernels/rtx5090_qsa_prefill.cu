// RTX 5090 QSA block selection at prefill widths (Qwen4-35B-A3B: 4 index heads of 128 channels over
// a bf16 pooled cache): scores on mma.m16n8k16, then one block per query picks the best `top`.
//
// Scores: an f32 query is staged as the sum of two bf16 values (hi = bf16(q), lo = bf16(q - hi), 16
// bits of mantissa together) and both products accumulate into one f32, so the scores keep close to
// the portable kernel's f32 precision (NInfer's indexer rounds the query to 8 bits). The heads'
// relu sum and the scaling are the portable kernel's.
//
// Pick: exactly the portable qsa_pick_kernel's result for the same scores (selected blocks' members
// ascending, ties to the lower block, then the tail, then -1). A query's scores are read once into
// shared memory; the threshold search and the prefix counts work there, one count per 32 blocks.
//
// RTX 5090, 4096 queries, both kernels: at row 4096 286 -> 181 us, at 12288 547 -> 347, at 20000
// 828 -> 515. Below about 1000 queries the portable pair is as fast.
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdlib.h>

#include "velox_common.cuh"

namespace {

constexpr int kSwDim = 128, kSwHeads = 4, kSwTQ = 16, kSwP = 64, kSwThreads = 128;
constexpr int kSwPart = 12;  // tiles per part of the pooled blocks
constexpr int kSwRow = kSwDim * 2;  // bytes per staged row

__device__ __forceinline__ int sw_at(int r, int byte) { return r * kSwRow + (byte ^ ((r & 7) << 4)); }
__device__ __forceinline__ uint32_t sw_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void sw_cp16(void* s, const void* g, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sw_addr(s)), "l"(g), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void sw_ldm(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sw_addr(p)));
}
__device__ __forceinline__ void sw_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Block (x, y): queries x * 16 .. + 16 against part y of the pooled blocks, 64 at a time.
__global__ void __launch_bounds__(kSwThreads)
qsa_score_mma_kernel(const float* __restrict__ q, const __nv_bfloat16* __restrict__ pooled, float* __restrict__ scores,
                     int tokens, int pos0, int ratio, long long pstride) {
    __shared__ __align__(128) uint8_t qs[2][kSwTQ * kSwHeads * kSwRow];
    __shared__ __align__(128) uint8_t ps[2][kSwP * kSwRow];
    __shared__ float out[kSwTQ][kSwP];
    const int nblocks = (pos0 + tokens) / ratio, tiles = (nblocks + kSwP - 1) / kSwP;
    const int t0 = blockIdx.x * kSwTQ;
    const int seen = min((pos0 + min(t0 + kSwTQ, tokens)) / ratio, nblocks);  // by the last query
    const int first = static_cast<int>(static_cast<long long>(blockIdx.y) * tiles / gridDim.y);
    const int last = min(static_cast<int>(static_cast<long long>(blockIdx.y + 1) * tiles / gridDim.y), (seen + kSwP - 1) / kSwP);
    if (first >= last) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    auto load = [&](int buf, int tile) {
#pragma unroll
        for (int i = tid; i < kSwP * 16; i += kSwThreads) {
            const int r = i / 16, c = i % 16, b = tile * kSwP + r;
            const bool ok = b < seen;
            sw_cp16(ps[buf] + sw_at(r, c * 16), pooled + (ok ? b : 0) * pstride + c * 8, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    load(0, first);
    {
        constexpr int N = kSwTQ * kSwHeads * kSwDim / 4 / kSwThreads;
        float4 v[N];
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const int at = tid + i * kSwThreads, r = at / 32;
            v[i] = t0 + r / kSwHeads < tokens
                       ? reinterpret_cast<const float4*>(q)[static_cast<long long>(t0) * kSwHeads * 32 + at]
                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const int at = tid + i * kSwThreads, r = at / 32, byte = (at % 32) * 8;
            const __nv_bfloat162 h0 = __floats2bfloat162_rn(v[i].x, v[i].y), h1 = __floats2bfloat162_rn(v[i].z, v[i].w);
            const float2 f0 = __bfloat1622float2(h0), f1 = __bfloat1622float2(h1);
            const __nv_bfloat162 l0 = __floats2bfloat162_rn(v[i].x - f0.x, v[i].y - f0.y);
            const __nv_bfloat162 l1 = __floats2bfloat162_rn(v[i].z - f1.x, v[i].w - f1.y);
            __nv_bfloat162* hi = reinterpret_cast<__nv_bfloat162*>(qs[0] + sw_at(r, byte));
            __nv_bfloat162* lo = reinterpret_cast<__nv_bfloat162*>(qs[1] + sw_at(r, byte));
            hi[0] = h0, hi[1] = h1, lo[0] = l0, lo[1] = l1;
        }
    }
    // 2 x 2 warps: 32 blocks (2 m16 tiles) by 8 queries (4 n8 tiles of 2 queries x 4 heads).
    const int wm = (warp & 1) * 32, wn = (warp >> 1) * 32;
    const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8, a_byte = (lane >> 4) * 16;
    const int b_row = (lane & 7) + (lane >> 4) * 8, b_byte = ((lane >> 3) & 1) * 16;
    const float norm = sqrtf(static_cast<float>(kSwDim));
    // The queries' fragments stay in registers: every tile of blocks meets the same ones.
    uint32_t qf[2][kSwDim / 16][2][4];
    __syncthreads();
#pragma unroll
    for (int part = 0; part < 2; ++part)
#pragma unroll
        for (int k = 0; k < kSwDim / 16; ++k)
#pragma unroll
            for (int j = 0; j < 2; ++j) sw_ldm(qf[part][k][j], qs[part] + sw_at(wn + j * 16 + b_row, k * 32 + b_byte));
    for (int tile = first, buf = 0; tile < last; ++tile, buf ^= 1) {
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (tile + 1 < last) load(buf ^ 1, tile + 1);
        float acc[2][4][4] = {};
#pragma unroll
        for (int k = 0; k < kSwDim / 16; ++k) {
            uint32_t a[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) sw_ldm(a[i], ps[buf] + sw_at(wm + i * 16 + a_row, k * 32 + a_byte));
#pragma unroll
            for (int part = 0; part < 2; ++part)
#pragma unroll
                for (int j = 0; j < 4; j += 2) {
                    const uint32_t(&b)[4] = qf[part][k][j / 2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        sw_mma(acc[i][j], a[i], b[0], b[1]);
                        sw_mma(acc[i][j + 1], a[i], b[2], b[3]);
                    }
                }
        }
        // Lane pairs hold heads (0, 1) and (2, 3) of one query: the odd lane sums them in order.
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float x = fmaxf(acc[i][j][2 * h], 0.0f), y = fmaxf(acc[i][j][2 * h + 1], 0.0f);
                    const float s01 = __shfl_xor_sync(0xffffffffu, x + y, 1);
                    if (lane & 1)
                        out[(wn + j * 8) / kSwHeads + ((lane >> 1) & 1)][wm + i * 16 + (lane >> 2) + h * 8] =
                            (s01 + x + y) / norm;
                }
        // Whole runs of 32 blocks per warp: scattered from the lanes above, the writes cost as much
        // as the products. Entries past what a query sees are written too (nothing reads them).
        __syncthreads();
#pragma unroll
        for (int i = tid; i < kSwTQ * kSwP; i += kSwThreads) {
            const int t = t0 + i / kSwP, b = tile * kSwP + i % kSwP;
            if (t < tokens && b < nblocks) scores[static_cast<long long>(t) * nblocks + b] = out[i / kSwP][i % kSwP];
        }
    }
}

constexpr int kPwThreads = 256, kPwWarps = kPwThreads / 32, kPwHist = 1024;

__device__ __forceinline__ int pw_warp_scan(int v) {  // inclusive
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int x = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += x;
    }
    return v;
}
// Inclusive prefix sum of one value per thread over the block; `sums` holds one int per warp.
__device__ __forceinline__ int pw_scan(int v, int* sums, int* total) {
    const int warp = threadIdx.x >> 5;
    v = pw_warp_scan(v);
    if ((threadIdx.x & 31) == 31) sums[warp] = v;
    __syncthreads();
    int before = 0, all = 0;
#pragma unroll
    for (int w = 0; w < kPwWarps; ++w) {
        if (w == warp) before = all;
        all += sums[w];
    }
    __syncthreads();
    *total = all;
    return before + v;
}
// before[w] = the set bits of bits[0 .. w).
__device__ __forceinline__ void pw_count(const unsigned* bits, int* before, int words, int* sums) {
    int carry = 0;
    for (int w0 = 0; w0 < words; w0 += kPwThreads) {
        const int w = w0 + threadIdx.x, n = w < words ? __popc(bits[w]) : 0;
        int total;
        const int upto = pw_scan(n, sums, &total);
        if (w < words) before[w] = carry + upto - n;
        carry += total;
    }
    __syncthreads();
}

__device__ __forceinline__ size_t pw_words(int nblocks) { return (nblocks + 31) / 32; }
size_t pw_smem(int nblocks) { return ((nblocks + 31) / 32 * 32 + kPwHist + 3 * ((nblocks + 31) / 32)) * 4; }

__global__ void __launch_bounds__(kPwThreads)
qsa_pick_wide_kernel(const float* __restrict__ scores, float* __restrict__ sel, int tokens, int pos0, int ratio, int top,
                     int sel_len) {
    extern __shared__ __align__(16) unsigned pw_mem[];
    __shared__ int sums[kPwWarps], s_bucket, s_before;
    const int nblocks = (pos0 + tokens) / ratio, t = blockIdx.x, nc = (pos0 + t + 1) / ratio;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, words = static_cast<int>(pw_words(nblocks));
    unsigned* v = pw_mem;                   // [words * 32]
    int* hist = reinterpret_cast<int*>(v + words * 32);
    unsigned* mask = reinterpret_cast<unsigned*>(hist + kPwHist);
    unsigned* equal = mask + words;
    int* before = reinterpret_cast<int*>(equal + words);
    const float* sc = scores + static_cast<size_t>(t) * nblocks;
    float* out = sel + static_cast<size_t>(t) * sel_len;
    const bool all = nc <= top;
    if (all) {
        for (int p = tid; p < nc * ratio; p += kPwThreads) out[p] = __uint_as_float(static_cast<unsigned>(p));
    } else {
        unsigned hi = 0;
        for (int b = tid; b < nc; b += kPwThreads) hi = max(hi, v[b] = __float_as_uint(sc[b]));
        hi = __reduce_max_sync(0xffffffffu, hi);
        if (lane == 0) sums[warp] = static_cast<int>(hi);
        __syncthreads();
#pragma unroll
        for (int w = 0; w < kPwWarps; ++w) hi = max(hi, static_cast<unsigned>(sums[w]));
        __syncthreads();
        // The window [base, end] holding the threshold, `need` of its best still to take. It starts
        // as the top four binades, where the threshold nearly always is; 1024 buckets a pass.
        unsigned end = hi, base = hi - min(hi, (1u << 25) - 1);
        int need = top;
        bool ties = false;
        for (;;) {
            const int width = 32 - __clz(end - base), shift = max(width - 10, 0);
#pragma unroll
            for (int i = 0; i < kPwHist / kPwThreads; ++i) hist[tid + i * kPwThreads] = 0;
            __syncthreads();
            for (int b = tid; b < nc; b += kPwThreads)
                if (v[b] - base <= end - base) atomicAdd(&hist[(v[b] - base) >> shift], 1);
            __syncthreads();
            constexpr int PER = kPwHist / kPwThreads;
            int own[PER], sum = 0, total;
#pragma unroll
            for (int i = 0; i < PER; ++i) sum += own[i] = hist[kPwHist - 1 - (tid * PER + i)];
            int seen = pw_scan(sum, sums, &total) - sum;
            if (total < need) {  // below the window (its base was above 0)
                need -= total;
                end = base - 1;
                base = 0;
                continue;
            }
            if (seen < need && seen + sum >= need) {
                int i = 0;
                for (; seen + own[i] < need; ++i) seen += own[i];
                s_bucket = kPwHist - 1 - (tid * PER + i);
                s_before = seen;
            }
            __syncthreads();
            need -= s_before;
            const int count = hist[s_bucket];
            base += static_cast<unsigned>(s_bucket) << shift;
            end = min(end, base + ((1u << shift) - 1));
            __syncthreads();
            if (count == need) break;
            if (base == end) {
                ties = true;
                break;
            }
        }
        // Taken: at or above base; of the scores tied with it only the first `need` blocks.
        const int nw = (nc + 31) / 32;
        for (int w = warp; w < nw; w += kPwWarps) {
            const int b = w * 32 + lane;
            const unsigned u = b < nc ? v[b] : 0;
            const unsigned m = __ballot_sync(0xffffffffu, b < nc && (ties ? u > base : u >= base));
            const unsigned e = ties ? __ballot_sync(0xffffffffu, b < nc && u == base) : 0;
            if (lane == 0) mask[w] = m, equal[w] = e;
        }
        __syncthreads();
        if (ties) {
            pw_count(equal, before, nw, sums);
            for (int w = tid; w < nw; w += kPwThreads) {
                unsigned e = equal[w], keep = 0;
                for (int left = need - before[w]; left > 0 && e; --left) keep |= e & -e, e &= e - 1;
                mask[w] |= keep;
            }
            __syncthreads();
        }
        pw_count(mask, before, nw, sums);
        for (int w = warp; w < nw; w += kPwWarps) {
            const unsigned m = mask[w];
            if (!((m >> lane) & 1u)) continue;
            const int at = before[w] + __popc(m & ((1u << lane) - 1)), b = w * 32 + lane;
            for (int i = 0; i < ratio; ++i) out[at * ratio + i] = __uint_as_float(static_cast<unsigned>(b * ratio + i));
        }
    }
    int n = min(nc, top) * ratio;
    for (int p = nc * ratio + tid; p <= pos0 + t; p += kPwThreads) out[n + p - nc * ratio] = __uint_as_float(static_cast<unsigned>(p));
    n += pos0 + t + 1 - nc * ratio;
    for (int i = n + tid; i < sel_len; i += kPwThreads) out[i] = __uint_as_float(0xffffffffu);
}

int pw_smem_limit() {
    static const int limit = [] {
        int n = 0;
        return cudaDeviceGetAttribute(&n, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) == cudaSuccess ? n : 0;
    }();
    return limit;
}

}  // namespace

// velox_portable_qsa_select's arguments, eager only (no staged positions): 4 heads of 128 over a
// bf16 cache whose rows are 16-byte aligned. VELOX_ERR_UNSUPPORTED otherwise.
VELOX_API int velox_5090_qsa_select_wide(const float* q, const void* pooled, float* sel, float* scratch, int tokens,
                                         int heads, int dim, int pos0, int ratio, int budget, long long poff,
                                         long long pstride) {
    const int nblocks = (pos0 + tokens) / ratio;
    const auto* p = static_cast<const __nv_bfloat16*>(pooled) + poff;
    // Shared memory of qsa_pick_wide_kernel's fixed arrays besides pw_smem.
    if (heads != kSwHeads || dim != kSwDim || nblocks < 1 || reinterpret_cast<uintptr_t>(p) % 16 != 0 || pstride % 8 != 0 ||
        reinterpret_cast<uintptr_t>(q) % 16 != 0 || pw_smem(nblocks) + 256 > static_cast<size_t>(pw_smem_limit()))
        return VELOX_ERR_UNSUPPORTED;
    static const cudaError_t attr =
        cudaFuncSetAttribute(qsa_pick_wide_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, pw_smem_limit() - 256);
    if (attr != cudaSuccess) return static_cast<int>(attr);
    const int tiles = (nblocks + kSwP - 1) / kSwP, parts = max(1, (tiles + kSwPart / 2) / kSwPart);
    qsa_score_mma_kernel<<<dim3((tokens + kSwTQ - 1) / kSwTQ, parts), kSwThreads>>>(q, p, scratch, tokens, pos0, ratio,
                                                                                  pstride);
    if (const int e = velox_launch_status()) return e;
    qsa_pick_wide_kernel<<<tokens, kPwThreads, pw_smem(nblocks)>>>(scratch, sel, tokens, pos0, ratio, budget / ratio,
                                                                  budget + ratio - 1);
    return velox_launch_status();
}
