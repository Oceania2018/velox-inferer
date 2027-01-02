// RTX 5090 skinny linear (1..64 tokens) for FP8 E4M3 row-scaled weights with bf16 activations
// (ActQuant::Bf16): decode, speculative verify and batched verify of several sequences.
//
// A block owns R = 16 * RW weight rows and every token; each stage streams R x BK weight codes and
// TOK x BK bf16 activations (rounded once per call, RNE) through a cp.async pipeline. Warp w takes
// row group w % RW and K slice w / RW (64 K values) of every stage; E4M3 codes widen exactly to
// bf16 (via f16) as the A operand of mma.m16n8k16, activations are the B operand (f32 accumulate).
// The K-slice warps of a row group meet in shared memory, and the row's BF16 scale multiplies the
// complete dot product. Large row tiles keep the activations' L2 traffic below the weights'; matrices
// with few row tiles split K across blocks (partial sums reduced in split order).
//
// Up to 8 tokens the stages hold the f32 activations themselves (F32 = true) and each B fragment
// is rounded to bf16 as it is read: the same RNE rounding as the bf16 pre-pass, so the products are
// bit-identical, without the pre-pass launch (the stages still fit 99 KB).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdlib.h>

#include "velox_common.cuh"

namespace {

constexpr int kWarpK = 64;  // K values per warp per stage

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src),
                 "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Two E4M3 codes (low byte first) as a bf16x2 word: E4M3 -> f16 is exact, f16 -> bf16 too
// (every E4M3 value has at most 4 significant bits and lies in bf16's range).
__device__ __forceinline__ uint32_t e4m3x2_bf16x2(uint16_t x) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(x));
    const __half2 hh = *reinterpret_cast<const __half2*>(&h);
    const __nv_bfloat162 b = __floats2bfloat162_rn(__low2float(hh), __high2float(hh));
    return *reinterpret_cast<const uint32_t*>(&b);
}

// BF16 scale of parent row `row` of an FP8 payload [parent_rows, k].
__device__ __forceinline__ float fp8_row_scale(const uint8_t* w, long long parent_rows, long long k, long long row) {
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(w + (parent_rows * k + 255) / 256 * 256);
    return __uint_as_float(static_cast<uint32_t>(sp[row]) << 16);
}

// The rows of one launch, as the kernels see them: `rows` launch rows, of which row r is real when
// live(r), with its codes at codes(r), its scale and its output for token t at out(t, r).
struct A16Args {
    const float* x;      // [m, k]
    const uint8_t* w;    // parent payload: [parent_rows, k] E4M3 codes, then BF16 row scales
    long long parent_rows, row_begin;
    int rows, m, k;
    float* y;            // [m, rows]

    __device__ __forceinline__ bool live(int r) const { return r < rows; }
    __device__ __forceinline__ const uint8_t* codes(int r) const { return w + (row_begin + r) * k; }
    __device__ __forceinline__ float scale(int r) const { return fp8_row_scale(w, parent_rows, k, row_begin + r); }
    __device__ __forceinline__ float* out(int t, int r) const { return y + static_cast<long long>(t) * rows + r; }
};

// Several weights of one K and one input in a launch: their rows end to end, each weight starting
// at a multiple of 16 (rows between a weight's end and the next multiple are not live).
constexpr int kA16Segs = 8;
struct A16Seg {
    const uint8_t* w;
    long long parent_rows, row_begin;
    float* y;
    long long ld;
    int rows, begin;  // begin: the segment's first launch row
};
struct A16Group {
    const float* x;
    int rows, m, k, nseg;
    A16Seg seg[kA16Segs];

    __device__ __forceinline__ const A16Seg& of(int r) const {
        int s = 0;
#pragma unroll
        for (int i = 1; i < kA16Segs; ++i)
            if (i < nseg && r >= seg[i].begin) s = i;
        return seg[s];
    }
    __device__ __forceinline__ bool live(int r) const {
        const A16Seg& s = of(r);
        return r - s.begin < s.rows;
    }
    __device__ __forceinline__ const uint8_t* codes(int r) const {
        const A16Seg& s = of(r);
        return s.w + (s.row_begin + r - s.begin) * k;
    }
    __device__ __forceinline__ float scale(int r) const {
        const A16Seg& s = of(r);
        return fp8_row_scale(s.w, s.parent_rows, k, s.row_begin + r - s.begin);
    }
    __device__ __forceinline__ float* out(int t, int r) const {
        const A16Seg& s = of(r);
        return s.y + t * s.ld + r - s.begin;
    }
};

template <int TOK, int RW, int KS, int ST, bool F32 = false>
struct TileGeo {
    static constexpr int R = 16 * RW;           // weight rows per block
    static constexpr int BK = KS * kWarpK;      // K per stage
    static constexpr int AS = BK + 8;           // activation row stride (elements): spreads banks
    static constexpr int ESZ = F32 ? 4 : 2;     // activation element bytes
    static constexpr int CODE = R * BK;         // bytes
    static constexpr int STAGE = CODE + TOK * AS * ESZ;
    static constexpr int PART = KS > 1 ? RW * KS * (TOK / 8) * 32 * 16 : 0;  // cross-warp partials
    static constexpr int SMEM = ST * STAGE > PART ? ST * STAGE : PART;
    static constexpr int THREADS = RW * KS * 32;
};

// Split-K: blockIdx.y takes stages [y * sps, (y + 1) * sps); with several splits it writes unscaled
// partial sums to part[y][t][row] for reduce_kernel, else the scaled outputs.
// F32: xb is unused, the stages take p.x (f32) and the fragments round it.
template <class Args, int TOK, int RW, int KS, int ST, bool F32 = false>
__global__ void __launch_bounds__(RW * KS * 32)
    a16_fp8_tile_kernel(const __grid_constant__ Args p, const __nv_bfloat16* __restrict__ xb, float* __restrict__ part, int sps) {
    using G = TileGeo<TOK, RW, KS, ST, F32>;
    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, lid = lane & 3;
    const int rg = warp % RW, ks = warp / RW;
    const int row0 = blockIdx.x * G::R;
    const int s0 = blockIdx.y * sps;
    const int stages = min(sps, p.k / G::BK - s0);

    auto stage = [&](int st, int k0) {
        uint8_t* cs = smem + st * G::STAGE;
        // Codes: R rows x BK bytes, 16-byte chunks XOR-swizzled by (row & 7).
        for (int i = tid; i < G::R * (G::BK / 16); i += G::THREADS) {
            const int r = i / (G::BK / 16), c = i % (G::BK / 16);
            const bool ok = p.live(row0 + r);
            cp_async16(cs + r * G::BK + ((c ^ (r & 7)) * 16), p.codes(ok ? row0 + r : 0) + k0 + c * 16, ok);
        }
        // Activations: TOK rows x BK bf16 (F32: f32) values (rows past m zero-filled).
        if constexpr (F32) {
            float* as = reinterpret_cast<float*>(cs + G::CODE);
            for (int i = tid; i < TOK * (G::BK / 4); i += G::THREADS) {
                const int t = i / (G::BK / 4), c = i % (G::BK / 4);
                const bool ok = t < p.m;
                cp_async16(as + t * G::AS + c * 4, p.x + static_cast<long long>(ok ? t : 0) * p.k + k0 + c * 4, ok);
            }
        } else {
            __nv_bfloat16* as = reinterpret_cast<__nv_bfloat16*>(cs + G::CODE);
            for (int i = tid; i < TOK * (G::BK / 8); i += G::THREADS) {
                const int t = i / (G::BK / 8), c = i % (G::BK / 8);
                const bool ok = t < p.m;
                cp_async16(as + t * G::AS + c * 8, xb + static_cast<long long>(ok ? t : 0) * p.k + k0 + c * 8, ok);
            }
        }
    };

    float acc[TOK / 8][4] = {};
#pragma unroll
    for (int st = 0; st < ST - 1; ++st) {
        if (st < stages) stage(st, (s0 + st) * G::BK);
        cp_commit();
    }
    const int r = rg * 16 + gid;  // block-local rows r and r + 8
    for (int g = 0; g < stages; ++g) {
        cp_wait<ST - 2>();
        __syncthreads();
        if (g + ST - 1 < stages) stage((g + ST - 1) % ST, (s0 + g + ST - 1) * G::BK);
        cp_commit();
        const uint8_t* cs = smem + (g % ST) * G::STAGE;
        auto pair = [&](int rr, int c) {
            return *reinterpret_cast<const uint16_t*>(cs + rr * G::BK + (((c >> 4) ^ (rr & 7)) * 16) + (c & 15));
        };
#pragma unroll
        for (int kk = 0; kk < kWarpK / 16; ++kk) {
            const int col = ks * kWarpK + kk * 16 + 2 * lid;  // within the stage
            const uint32_t a0 = e4m3x2_bf16x2(pair(r, col)), a1 = e4m3x2_bf16x2(pair(r + 8, col));
            const uint32_t a2 = e4m3x2_bf16x2(pair(r, col + 8)), a3 = e4m3x2_bf16x2(pair(r + 8, col + 8));
#pragma unroll
            for (int nt = 0; nt < TOK / 8; ++nt) {
                uint32_t b0, b1;
                if constexpr (F32) {
                    const float* xr = reinterpret_cast<const float*>(cs + G::CODE) + (nt * 8 + gid) * G::AS + col;
                    const float2 lo = *reinterpret_cast<const float2*>(xr), hi = *reinterpret_cast<const float2*>(xr + 8);
                    const __nv_bfloat162 bl = __floats2bfloat162_rn(lo.x, lo.y), bh = __floats2bfloat162_rn(hi.x, hi.y);
                    b0 = *reinterpret_cast<const uint32_t*>(&bl), b1 = *reinterpret_cast<const uint32_t*>(&bh);
                } else {
                    const __nv_bfloat16* xr =
                        reinterpret_cast<const __nv_bfloat16*>(cs + G::CODE) + (nt * 8 + gid) * G::AS + col;
                    b0 = *reinterpret_cast<const uint32_t*>(xr), b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
                }
                mma_bf16(acc[nt], a0, a1, a2, a3, b0, b1);
            }
        }
    }
    cp_wait<0>();
    if constexpr (KS > 1) {
        // The K-slice warps of each row group add up in slice order (warp ks == 0 finishes).
        __syncthreads();
        float* pt = reinterpret_cast<float*>(smem);
#pragma unroll
        for (int nt = 0; nt < TOK / 8; ++nt)
            *reinterpret_cast<float4*>(pt + (((ks * RW + rg) * (TOK / 8) + nt) * 32 + lane) * 4) =
                make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
        __syncthreads();
        if (ks != 0) return;
#pragma unroll
        for (int nt = 0; nt < TOK / 8; ++nt) {
            float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int q = 0; q < KS; ++q) {
                const float4 v = *reinterpret_cast<const float4*>(pt + (((q * RW + rg) * (TOK / 8) + nt) * 32 + lane) * 4);
                s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
            }
            acc[nt][0] = s.x, acc[nt][1] = s.y, acc[nt][2] = s.z, acc[nt][3] = s.w;
        }
    }
    const int ra = row0 + r, rb = ra + 8;
    const bool la = p.live(ra), lb = p.live(rb);
    float sa = 1.0f, sb = 1.0f;
    if (part == nullptr) sa = la ? p.scale(ra) : 0.0f, sb = lb ? p.scale(rb) : 0.0f;
    float* sums = part + static_cast<long long>(blockIdx.y) * p.m * p.rows;
    const auto out = [&](int t, int row) {
        return part != nullptr ? sums + static_cast<long long>(t) * p.rows + row : p.out(t, row);
    };
#pragma unroll
    for (int nt = 0; nt < TOK / 8; ++nt) {
        const int t = nt * 8 + 2 * lid;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (t + i >= p.m) continue;
            if (la) *out(t + i, ra) = acc[nt][i] * sa;
            if (lb) *out(t + i, rb) = acc[nt][2 + i] * sb;
        }
    }
}

// y[t][row] = scale(row) x the splits' partial sums, added in split order.
template <class Args>
__global__ void reduce_kernel(const __grid_constant__ Args p, const float* __restrict__ part, int splits) {
    const long long n = static_cast<long long>(p.m) * p.rows;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int t = static_cast<int>(i / p.rows), r = static_cast<int>(i % p.rows);
        if (!p.live(r)) continue;
        float s = 0.0f;
        for (int k = 0; k < splits; ++k) s += part[k * n + i];
        *p.out(t, r) = s * p.scale(r);
    }
}

__global__ void to_bf16_kernel(const float2* __restrict__ x, __nv_bfloat162* __restrict__ y, long long pairs) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < pairs;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const float2 v = x[i];
        y[i] = __floats2bfloat162_rn(v.x, v.y);
    }
}

// x rounded to bf16 in grow-only scratch (never freed, VeloxScratch: recorded graphs may hold it).
const __nv_bfloat16* to_bf16(const float* x, int m, int k) {
    static VeloxScratch scratch;
    const long long n = static_cast<long long>(m) * k;
    auto* xb = static_cast<__nv_bfloat16*>(scratch.get(static_cast<size_t>(n) * 2));
    if (xb != nullptr)
        to_bf16_kernel<<<velox_grid_1d(n / 2, 256), 256>>>(reinterpret_cast<const float2*>(x),
                                                           reinterpret_cast<__nv_bfloat162*>(xb), n / 2);
    return xb;
}

// Row tiles below this many get their K split across blocks (about two per SM).
constexpr int kMinBlocks = 164;

template <int TOK, int RW, int KS, int ST, bool F32 = false, class Args>
int launch_tile(const Args& a) {
    using G = TileGeo<TOK, RW, KS, ST, F32>;
    if (a.k % G::BK != 0) return VELOX_ERR_UNSUPPORTED;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(a16_fp8_tile_kernel<Args, TOK, RW, KS, ST, F32>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             G::SMEM);
        configured = true;
    }
    const __nv_bfloat16* xb = F32 ? nullptr : to_bf16(a.x, a.m, a.k);
    if (!F32 && xb == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    const int blocks = (a.rows + G::R - 1) / G::R, total = a.k / G::BK;
    int splits = (kMinBlocks + blocks - 1) / blocks;
    splits = splits < 1 ? 1 : splits > 8 ? 8 : splits;
    // Each split keeps at least two pipeline depths of stages (the 32-token tile four stages: K 2048
    // in 4 splits, not 2, evens out the SMs' shares).
    constexpr int kMinStages = TOK == 32 ? 4 : 2 * ST;
    while (splits > 1 && total / splits < kMinStages) --splits;
    const int sps = (total + splits - 1) / splits;
    splits = (total + sps - 1) / sps;
    float* part = nullptr;
    if (splits > 1) {
        static VeloxScratch parts;
        part = static_cast<float*>(parts.get(static_cast<size_t>(splits) * a.m * a.rows * sizeof(float)));
        if (part == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    }
    a16_fp8_tile_kernel<Args, TOK, RW, KS, ST, F32><<<dim3(blocks, splits), G::THREADS, G::SMEM>>>(a, xb, part, sps);
    if (splits > 1)
        reduce_kernel<<<velox_grid_1d(static_cast<long long>(a.m) * a.rows, 256), 256>>>(a, part, splits);
    return velox_launch_status();
}

}  // namespace

// y[m, rows] = bf16(x) . W[row_begin.., :]^T x row scale, for an FP8 row-scaled weight. Requires
// 1 <= m <= 64, k % 256 == 0 and 16-byte aligned x rows; returns VELOX_ERR_UNSUPPORTED otherwise.
VELOX_API int velox_5090_linear_a16_fp8(const float* x, int m, const uint8_t* w, long long parent_rows, long long k,
                                        long long row_begin, int rows, float* y) {
    if (m < 1 || m > 64 || k % 256 != 0 || k > 0x7fffffff || reinterpret_cast<uintptr_t>(x) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    const A16Args a{x, w, parent_rows, row_begin, rows, m, static_cast<int>(k), y};
    // Shapes measured on RTX 5090 (bench-linear --format fp8): 16 warps over two row groups and eight
    // K slices up to 16 tokens; wider batches trade K slices for row groups so stages fit. From 17
    // tokens, eight row groups (128 rows a block) halve the activations each weight row costs in
    // L2 traffic: m = 48 (us) [16384,5120] 106 -> 98, [5120,6144] 47.9 -> 43.0, [5120,17408] 103 -> 90.5.
    // Up to 8 tokens the f32 activations go straight into the stages (no bf16 pre-pass launch;
    // bit-identical). VELOX_A16_FP8_PREPASS keeps the pre-pass (A/B).
    static const bool prepass = getenv("VELOX_A16_FP8_PREPASS") != nullptr;
    // The 8 / 16-token tiles take K in 512-wide stages; K = 256 x odd (allowed above) runs the
    // 32-token tile (128-wide stages) instead. Callers block wider batches by 64 rows, so a 65-80
    // token prefill reaches this with a 1-16 row tail and must not be refused.
    const bool slices8 = k % TileGeo<16, 2, 8, 3>::BK == 0;
    if (m <= 8 && slices8) return prepass ? launch_tile<8, 2, 8, 3>(a) : launch_tile<8, 2, 8, 3, true>(a);
    if (m <= 16 && slices8) return launch_tile<16, 2, 8, 3>(a);
    if (m <= 32) return launch_tile<32, 8, 2, 3>(a);
    return launch_tile<64, 8, 2, 3>(a);
}

// One part of velox_5090_linears_a16_fp8 (C layout of the Rust `VeloxStreamPart`).
struct VeloxStreamPart {
    const uint8_t* w;
    long long parent_rows, row_begin;
    int rows;
    float* y;
    long long ld;
};

// velox_5090_linear_a16_fp8 for n (1..8) weights of one K and one input x[m, k] in one launch:
// y[t * ld + r] of each part. 17 <= m <= 64 (below, rtx5090_stream_group.cu's kernel is faster).
// VELOX_ERR_UNSUPPORTED for other shapes.
VELOX_API int velox_5090_linears_a16_fp8(const float* x, int m, long long k, int n, const VeloxStreamPart* parts) {
    if (m < 17 || m > 64 || n < 1 || n > kA16Segs || k % 256 != 0 || k > 0x7fffffff ||
        reinterpret_cast<uintptr_t>(x) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    A16Group a = {};
    a.x = x, a.m = m, a.k = static_cast<int>(k), a.nseg = n;
    for (int i = 0; i < n; ++i) {
        const VeloxStreamPart& q = parts[i];
        if (q.rows < 1 || q.ld < q.rows || q.row_begin < 0 || q.row_begin + q.rows > q.parent_rows)
            return VELOX_ERR_UNSUPPORTED;
        a.seg[i] = A16Seg{q.w, q.parent_rows, q.row_begin, q.y, q.ld, q.rows, a.rows};
        a.rows += (q.rows + 15) / 16 * 16;
    }
    return m <= 32 ? launch_tile<32, 8, 2, 2>(a) : launch_tile<64, 8, 2, 3>(a);
}
