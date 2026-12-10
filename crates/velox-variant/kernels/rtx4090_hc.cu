// RTX 4090 hyper-connection pre-mix (hc_premix) at prefill widths for Qwen4-35B-A3B's shape: 4
// streams of 2048, rank 256, FP8 row-scaled down and up, bf16 inject of 0 or 4 rows. The unfused
// path (hc_combine, rms_norm_groups, the down linear, silu, the inject linear, the up linear,
// hc_mix) streams the [rows, 4 x 2048] f32 residual or its normalised copy five times; here it is
// read twice and written once:
//
//   1. hc_pre_bf16_kernel: per row, the previous block's write-back r += y * 2 sigmoid(inject_prev),
//      the per-stream inverse norms (kept, [rows, 4]: the normalised copy is never stored), the
//      normalised row rounded to bf16 for the down GEMM, and the inject logits bf16(xn) . W_inj.
//   2. the down GEMM from those bf16 rows (rtx4090_bf16.cu's FP8 kernel, split over K: 256 output
//      rows alone fill few SMs), then silu, as lo (f32) and its bf16 rounding.
//   3. hc_mix_up_bf16_kernel: gate = bf16(lo) . U^T on bf16 tensor cores (U decoded exactly from
//      E4M3) and h = mean_s xn_s * sigmoid(gate_s), xn re-formed from r, the gate never stored.
//
// With the residual stored as bf16 (Backend::hc_premix_bf16r, `rb`), step 1 reads it from there (or
// from the f32 r, rounding it) and stores the rounded write-back to rb, and step 3 reads rb: half
// the residual's bytes.
//
// The rounding is the unfused path's on this card (ActQuant::Bf16 for every projection: Ada's E4M3
// MMA truncates): r, the norms and the bf16 activations are bit-identical; the projections are the
// same products summed in another order (f32).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "velox_common.cuh"

VELOX_API int velox_4090_fp8_gemm_bf16x(const void* xb, int m, int m_pad, int kp, const uint8_t* w, long long parent_rows,
                                        long long k, long long row_begin, int rows, float* part, int splits);

namespace {

constexpr int kHcStreams = 4, kHcDim = 2048, kHcRank = 256, kHcWide = kHcStreams * kHcDim;

__device__ __forceinline__ float hc_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// ---- 1. write-back, norms, bf16 rows, inject logits ----
//
// Thread t holds columns t + 256 i of every stream, the order rms_norm_groups_kernel sums them in,
// and each stream's sum goes through velox_block_sum's two warp stages.
constexpr int kHpThreads = 256, kHpRows = 4, kHpNps = kHcDim / kHpThreads, kHpWarps = kHpThreads / VELOX_WARP;

// RM (the residual's store): 0 f32 r, read and written back; 1 bf16 rb, read, and after the
// write-back rounded (RNE) and stored; 2 read from f32 r, rounded and stored to rb. With RM > 0 the
// norm and everything after it read the rounded values.
template <int IR, int RM>
__global__ void __launch_bounds__(kHpThreads)
hc_pre_bf16_kernel(float* __restrict__ r, __nv_bfloat16* __restrict__ rb, const float* __restrict__ gain,
                   const float* __restrict__ y,
                   const float* __restrict__ injp, int ld, int col, const __nv_bfloat16* __restrict__ injw,
                   float* __restrict__ inv_out, __nv_bfloat16* __restrict__ xb, float* __restrict__ inj, int m,
                   float eps) {
    constexpr int S = kHcStreams, NPS = kHpNps, DIM = kHcDim, K = kHcWide;
    __shared__ float red[S + IR][kHpWarps];
    const int tid = threadIdx.x, lane = tid % VELOX_WARP, warp = tid / VELOX_WARP;
    float w[IR > 0 ? IR : 1][S * NPS];
#pragma unroll
    for (int j = 0; j < IR; ++j)
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int i = 0; i < NPS; ++i)
                w[j][s * NPS + i] = __bfloat162float(injw[static_cast<long long>(j) * K + s * DIM + tid + kHpThreads * i]);
    const int row_end = min(m, (blockIdx.x + 1) * kHpRows);
    for (int row = blockIdx.x * kHpRows; row < row_end; ++row) {
        float* rr = r + static_cast<long long>(row) * K;
        __nv_bfloat16* rbr = rb + static_cast<long long>(row) * K;
        float x[S][NPS];
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int i = 0; i < NPS; ++i)
                x[s][i] = RM == 1 ? __bfloat162float(rbr[s * DIM + tid + kHpThreads * i]) : rr[s * DIM + tid + kHpThreads * i];
        if (RM > 0) {
            if (y != nullptr || RM == 2) {
                const float* yr = y + static_cast<long long>(row) * DIM;
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    const float g = y != nullptr ? 2.0f * hc_sigmoid(injp[static_cast<long long>(row) * ld + col + s]) : 0.0f;
#pragma unroll
                    for (int i = 0; i < NPS; ++i) {
                        if (y != nullptr) x[s][i] += yr[tid + kHpThreads * i] * g;
                        const __nv_bfloat16 v = __float2bfloat16_rn(x[s][i]);
                        x[s][i] = __bfloat162float(v);
                        rbr[s * DIM + tid + kHpThreads * i] = v;
                    }
                }
            }
        } else if (y != nullptr) {
            const float* yr = y + static_cast<long long>(row) * DIM;
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const float g = 2.0f * hc_sigmoid(injp[static_cast<long long>(row) * ld + col + s]);
#pragma unroll
                for (int i = 0; i < NPS; ++i) {
                    x[s][i] += yr[tid + kHpThreads * i] * g;
                    rr[s * DIM + tid + kHpThreads * i] = x[s][i];
                }
            }
        }
        float inv[S];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < NPS; ++i) ss += x[s][i] * x[s][i];
            ss = velox_warp_sum(ss);
            if (lane == 0) red[s][warp] = ss;
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const float v = velox_warp_sum(lane < kHpWarps ? red[s][lane] : 0.0f);
            inv[s] = rsqrtf(v / static_cast<float>(DIM) + eps);
        }
        if (tid < S) inv_out[static_cast<long long>(row) * S + tid] = inv[tid];
        float p[IR > 0 ? IR : 1];
#pragma unroll
        for (int j = 0; j < IR; ++j) p[j] = 0.0f;
        __nv_bfloat16* xr = xb + static_cast<long long>(row) * K;
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int i = 0; i < NPS; ++i) {
                const int c = s * DIM + tid + kHpThreads * i;
                const __nv_bfloat16 vb = __float2bfloat16_rn(x[s][i] * inv[s] * __ldg(gain + c));
                xr[c] = vb;
                if constexpr (IR > 0) {
                    const float vf = __bfloat162float(vb);
#pragma unroll
                    for (int j = 0; j < IR; ++j) p[j] = fmaf(vf, w[j][s * NPS + i], p[j]);
                }
            }
        if constexpr (IR > 0) {
            __syncthreads();  // red[0..S) was read above
#pragma unroll
            for (int j = 0; j < IR; ++j) {
                const float v = velox_warp_sum(p[j]);
                if (lane == 0) red[S + j][warp] = v;
            }
            __syncthreads();
            if (warp == 0) {
#pragma unroll
                for (int j = 0; j < IR; ++j) {
                    const float v = velox_warp_sum(lane < kHpWarps ? red[S + j][lane] : 0.0f);
                    if (lane == 0) inj[static_cast<long long>(row) * IR + j] = v;
                }
            }
        }
        __syncthreads();
    }
}

// ---- 2. split-K planes -> lo = silu(sum) and bf16(lo) ----
__global__ void hc_lo_reduce_kernel(const float* __restrict__ part, int splits, long long n, float* __restrict__ lo,
                                    __nv_bfloat16* __restrict__ lob) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        float v = part[i];
        for (int z = 1; z < splits; ++z) v += part[z * n + i];
        v = v * hc_sigmoid(v);
        lo[i] = v;
        lob[i] = __float2bfloat16_rn(v);
    }
}

// ---- 3. gate = bf16(lo) . U^T and the mix ----
//
// A block covers 64 tokens and 32 columns of every stream (U rows s * 2048 + d0 .. + 32); 8 warps,
// 2 along tokens (32 each: two m16 tiles) by 4 along columns (8 each, one n8 tile per stream). The
// fragments come straight from global memory (bf16(lo) is m x 512 bytes, U 2 MB: both stay in L2):
// the order of K inside a dot product is free, so lane (g, q) takes the 8 values 32 c + 8 q .. + 7
// of each K step c, one 16-byte load of A and one 8-byte load of U per row, as k 2q, 2q + 1,
// 2q + 8, 2q + 9 of the first m16n8k16 and the same of the second.
constexpr int kMxBM = 64, kMxCols = 32, kMxThreads = 256;

__device__ __forceinline__ void hc_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Two E4M3 codes (low 16 bits) as bf16x2, exact: E4M3 -> f16 (exact) -> f32 -> bf16 (exact: 3
// mantissa bits, exponents well inside bf16's range).
__device__ __forceinline__ uint32_t hc_e4m3x2_bf16x2(uint32_t two) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(static_cast<uint16_t>(two)));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&b);
}

// BF: the residual is read from its bf16 store (hc_pre_bf16_kernel's RM > 0).
template <bool BF>
__global__ void __launch_bounds__(kMxThreads, 2)
hc_mix_up_bf16_kernel(const __nv_bfloat16* __restrict__ a, const uint8_t* __restrict__ up, long long parent_rows,
                      long long urow0, const float* __restrict__ r, const __nv_bfloat16* __restrict__ rb,
                      const float* __restrict__ inv,
                      const float* __restrict__ gain, float* __restrict__ h, int m) {
    constexpr int S = kHcStreams, DIM = kHcDim, MT = 2;
    const int d0 = blockIdx.x * kMxCols, m0 = blockIdx.y * kMxBM;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wm = warp >> 2, wn = warp & 3, g = lane >> 2, q = lane & 3;
    const int dc = wn * 8 + 2 * q;  // this thread's column pair (epilogue)
    // Epilogue inputs first, so their loads overlap the products.
    float2 xv[MT][2][S];
    float4 iv[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int t = m0 + wm * 32 + mt * 16 + g + hh * 8;
            const bool ok = t < m;
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const long long at = (static_cast<long long>(t) * S + s) * DIM + d0 + dc;
                if (BF)
                    xv[mt][hh][s] = ok ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(rb + at))
                                       : make_float2(0.0f, 0.0f);
                else
                    xv[mt][hh][s] = ok ? *reinterpret_cast<const float2*>(r + at) : make_float2(0.0f, 0.0f);
            }
            iv[mt][hh] = ok ? *reinterpret_cast<const float4*>(inv + static_cast<long long>(t) * S)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    // A rows of this lane (clamped: rows past m compute garbage that is never stored).
    const uint4* ap[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int t = min(m0 + wm * 32 + mt * 16 + g + hh * 8, m - 1);
            ap[mt][hh] = reinterpret_cast<const uint4*>(a + static_cast<long long>(t) * kHcRank + 8 * q);
        }
    const uint2* bp[S];
#pragma unroll
    for (int s = 0; s < S; ++s)
        bp[s] = reinterpret_cast<const uint2*>(up + (urow0 + static_cast<long long>(s) * DIM + d0 + wn * 8 + g) * kHcRank +
                                               8 * q);
    float acc[MT][S][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < S; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) acc[i][j][v] = 0.0f;
#pragma unroll 2
    for (int c = 0; c < kHcRank / 32; ++c) {
        uint4 av[MT][2];
        uint2 bv[S];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) av[mt][hh] = __ldg(ap[mt][hh] + 4 * c);
#pragma unroll
        for (int s = 0; s < S; ++s) bv[s] = __ldg(bp[s] + 4 * c);
        uint32_t bf[S][4];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            bf[s][0] = hc_e4m3x2_bf16x2(bv[s].x);
            bf[s][1] = hc_e4m3x2_bf16x2(bv[s].x >> 16);
            bf[s][2] = hc_e4m3x2_bf16x2(bv[s].y);
            bf[s][3] = hc_e4m3x2_bf16x2(bv[s].y >> 16);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const uint32_t a0[4] = {av[mt][0].x, av[mt][1].x, av[mt][0].y, av[mt][1].y};
            const uint32_t a1[4] = {av[mt][0].z, av[mt][1].z, av[mt][0].w, av[mt][1].w};
#pragma unroll
            for (int s = 0; s < S; ++s) {
                hc_mma(acc[mt][s], a0, bf[s][0], bf[s][1]);
                hc_mma(acc[mt][s], a1, bf[s][2], bf[s][3]);
            }
        }
    }
    const uint16_t* wscale = reinterpret_cast<const uint16_t*>(up + (parent_rows * kHcRank + 255) / 256 * 256);
    float f[S][2], gn[S][2];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const long long row = urow0 + static_cast<long long>(s) * DIM + d0 + dc;
        f[s][0] = __uint_as_float(static_cast<uint32_t>(wscale[row]) << 16);
        f[s][1] = __uint_as_float(static_cast<uint32_t>(wscale[row + 1]) << 16);
        gn[s][0] = __ldg(gain + s * DIM + d0 + dc);
        gn[s][1] = __ldg(gain + s * DIM + d0 + dc + 1);
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int t = m0 + wm * 32 + mt * 16 + g + hh * 8;
            if (t >= m) continue;
            float o[2] = {0.0f, 0.0f};
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const float4 i4 = iv[mt][hh];
                const float ivs = s == 0 ? i4.x : s == 1 ? i4.y : s == 2 ? i4.z : i4.w;
                const float x0 = xv[mt][hh][s].x * ivs * gn[s][0], x1 = xv[mt][hh][s].y * ivs * gn[s][1];
                o[0] += x0 * hc_sigmoid(acc[mt][s][2 * hh] * f[s][0]);
                o[1] += x1 * hc_sigmoid(acc[mt][s][2 * hh + 1] * f[s][1]);
            }
            *reinterpret_cast<float2*>(h + static_cast<long long>(t) * DIM + d0 + dc) =
                make_float2(o[0] / static_cast<float>(S), o[1] / static_cast<float>(S));
        }
}

// Grow-only and never freed (VeloxScratch): recorded CUDA graphs may still reference old buffers.
VeloxScratch g_hc_xb, g_hc_part, g_hc_lob;

}  // namespace

// The whole hyper-connection pre-mix at prefill widths (see the top of this file). r [m, 4 x 2048]
// f32 (written back when y is given: r += y * 2 sigmoid(injp[t * ld + col + s])); gain the norm
// weights [4 x 2048]; down / up FP8 row-scaled (payload [parent_rows, k], bf16 row scales after it at
// a 256-byte boundary) with rows drow0 .. + 256 of K 8192 and urow0 .. + 8192 of K 256; injw bf16
// [*, 8192] rows irow0 .. + irows (0 or 4) into inj [m, irows]. inv [m, 4] receives the inverse
// norms, lo [m, 256] silu(down . xn), h [m, 2048] the mix. VELOX_ERR_UNSUPPORTED before anything is
// written for any other shape.
//
// rb non-null: the residual's store is bf16 [m, 4 x 2048] (Backend::hc_premix_bf16r): rmode 1 reads
// it from rb (r unused), 2 from the f32 r (no write-back then); either way rounded and stored to rb.
VELOX_API int velox_4090_hc_premix(float* r, const float* gain, const float* y, const float* injp, int ld, int col,
                                   const uint8_t* down, long long dparent, long long drow0, int drows,
                                   const uint8_t* injw, long long irow0, int irows, float* inj, const uint8_t* up,
                                   long long uparent, long long urow0, int rank, float* inv, float* lo, float* h, int m,
                                   int streams, int dim, float eps, uint16_t* rb, int rmode) {
    if (streams != kHcStreams || dim != kHcDim || drows != kHcRank || rank != kHcRank || m < kMxBM ||
        (irows != 0 && irows != 4) || (irows > 0 && (injw == nullptr || inj == nullptr)) ||
        (y != nullptr && injp == nullptr) || drow0 + drows > dparent || urow0 + streams * dim > uparent ||
        rmode < 0 || rmode > 2 || (rmode > 0 && (rb == nullptr || reinterpret_cast<uintptr_t>(rb) % 16 != 0)) ||
        (rmode == 2 && y != nullptr) || (rmode != 1 && reinterpret_cast<uintptr_t>(r) % 16 != 0) ||
        reinterpret_cast<uintptr_t>(inv) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(h) % 8 != 0 || reinterpret_cast<uintptr_t>(down) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(up) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    // The down GEMM's tiles are 128 tokens by 128 rows; split K until the grid covers the SMs.
    const int m_pad = (m + 127) / 128 * 128;
    const int tiles = (m_pad / 128) * (kHcRank / 128);
    const int splits = max(1, min(8, (128 + tiles - 1) / tiles));
    auto* xb = static_cast<__nv_bfloat16*>(g_hc_xb.get(static_cast<size_t>(m_pad) * kHcWide * 2));
    auto* part = static_cast<float*>(g_hc_part.get(static_cast<size_t>(splits) * m * kHcRank * 4));
    auto* lob = static_cast<__nv_bfloat16*>(g_hc_lob.get(static_cast<size_t>(m) * kHcRank * 2));
    if (xb == nullptr || part == nullptr || lob == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    const auto* iw = reinterpret_cast<const __nv_bfloat16*>(injw) + (irows > 0 ? irow0 * kHcWide : 0);
    const unsigned grid = static_cast<unsigned>((m + kHpRows - 1) / kHpRows);
    auto* rbb = reinterpret_cast<__nv_bfloat16*>(rb);
#define VELOX_HP(IR, RM) \
    hc_pre_bf16_kernel<IR, RM><<<grid, kHpThreads>>>(r, rbb, gain, y, injp, ld, col, iw, inv, xb, inj, m, eps)
    if (irows == 4) {
        if (rmode == 1) VELOX_HP(4, 1);
        else if (rmode == 2) VELOX_HP(4, 2);
        else VELOX_HP(4, 0);
    } else {
        if (rmode == 1) VELOX_HP(0, 1);
        else if (rmode == 2) VELOX_HP(0, 2);
        else VELOX_HP(0, 0);
    }
#undef VELOX_HP
    if (const int e = velox_launch_status()) return e;
    // The residual is written back from here on: a refusal must not send the caller to a fallback.
    int e = velox_4090_fp8_gemm_bf16x(xb, m, m_pad, kHcWide, down, dparent, kHcWide, drow0, drows, part, splits);
    if (e != 0) return e == VELOX_ERR_UNSUPPORTED ? static_cast<int>(cudaErrorNotSupported) : e;
    const long long n = static_cast<long long>(m) * kHcRank;
    hc_lo_reduce_kernel<<<velox_grid_1d(n, 256), 256>>>(part, splits, n, lo, lob);
    if ((e = velox_launch_status())) return e;
    const dim3 mgrid(kHcDim / kMxCols, (m + kMxBM - 1) / kMxBM);
    if (rmode > 0)
        hc_mix_up_bf16_kernel<true><<<mgrid, kMxThreads>>>(lob, up, uparent, urow0, r, rbb, inv, gain, h, m);
    else
        hc_mix_up_bf16_kernel<false><<<mgrid, kMxThreads>>>(lob, up, uparent, urow0, r, rbb, inv, gain, h, m);
    return velox_launch_status();
}
