// RTX 5090 hyper-connection layer boundary for up to 32 tokens: hc_lo (with the previous block's
// write-back folded in) as two kernels, hc_mix_up as one, all on f16 tensor cores.
//
// Numerics stay those of the portable fused kernels (activations exact to ~2^-22 of the row's
// largest): FP8 weights are exact in f16, and each activation enters the MMA as two f16 terms,
// hi = f16(x) and lo = f16(x - hi), accumulated in f32. Each token's activations are first scaled
// by a power of two that puts their largest magnitude near 2^14 (per 256-column slice for down,
// per row for up), so neither half overflows nor drops into f16 subnormals; the partial sums are
// scaled back. The down product's activations are r * gain; the inverse norm multiplies the
// per-stream sums, as in the portable kernel. bf16 inject rows (a few) use f32 FMA.
//
// hc5_down (grid: 256-column K slices x 64-row tiles, plus one inject tile; split K so ~160 SMs
//   stream the weights): stages the slice's combined residual (r + y * 2 sigmoid(inject_prev)) a
//   warp per token, writes the slice's sums of squares (tile 0) and each row's partial dot
//   products for every token; two warps split each row group's K.
// hc5_finish: per stream inverse norms; lo = silu(scale * sum_s inv_s * dot_s), inj likewise
//   without scale; then r (combined) and xn = (r * inv) * gain, each element by one thread. It is
//   a separate kernel so the in-place residual write cannot race the slices' reads.
// hc5_mix_up (grid: 16 columns of every stream, two warps per stream splitting K): gate rows from
//   lo (MMA), then h as hc_mix forms it, the streams summed in order.
//
// Tried and dropped (slower on the 5090): one clustered kernel per stream (32 SMs cannot stream
// the weights; each DSMEM / cluster-barrier step costs ~1 us) and folding hc5_finish into the
// down kernel through last-arriver tickets (each tail's single CTA or warp is bound by its own
// outstanding misses; ~2 us per tail).
//
// Fragments: lane (g = lane / 4, q = lane % 4) of an m16n8k16 holds A rows g and g + 8 at k
// 2q, 2q + 1, 2q + 8, 2q + 9. Inside a product the order of k is free, so k step 4 j + i of a
// 256-wide slice maps those four k to bytes 64 j + 16 q + 4 i + 0..3: one uint4 per (row, j)
// covers a lane's codes, and the activations' B fragments follow the same order.
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "velox_early.cuh"

namespace {

constexpr int kH5Slice = 256;    // K columns per down CTA
constexpr int kH5Rows = 64;      // down rows per CTA (4 row groups x 16)
constexpr int kH5Threads = 256;  // 8 warps: each row group's K in two halves
constexpr int kH5MaxInj = 16;
constexpr int kH5Tok = 32;       // most tokens of hc_lo (partial rows hold 16 or 32)
constexpr int kH5MixTok = 16;    // tokens of one hc_mix_up CTA
constexpr int kH5MaxSlices = 32;  // streams * dim <= 8192
constexpr int kH5FinishCtas = 64;

// 2^e with amax * 2^e in [2^13, 2^14) (1 for amax 0 or not finite).
__device__ __forceinline__ float h5_pow2_scale(float amax) {
    if (!(amax > 0.0f) || !isfinite(amax)) return 1.0f;
    int e;
    frexpf(amax, &e);  // amax = m * 2^e, m in [0.5, 1)
    return ldexpf(1.0f, 14 - e);
}

__device__ __forceinline__ float h5_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ uint32_t h5_e4m3x2(uint32_t two) {
    uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<uint16_t>(two)));
    return r;
}

__device__ __forceinline__ void h5_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                       uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// (a, b) as f16 pairs hi = f16(x), lo = f16(x - hi).
__device__ __forceinline__ void h5_split(float a, float b, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(a, b);
    const float2 f = __half22float2(h);
    const __half2 l = __floats2half2_rn(a - f.x, b - f.y);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}

__device__ __forceinline__ float h5_row_scale(const uint8_t* w, long long n, long long k, long long row) {
    const size_t plane = (static_cast<size_t>(n) * k + 255) & ~static_cast<size_t>(255);
    const unsigned short b = reinterpret_cast<const unsigned short*>(w + plane)[row];
    return __uint_as_float(static_cast<unsigned>(b) << 16);
}

// Writes the B fragments (hi, lo) of a 4-wide activation group at column p0 (of a 256 slice)
// for token tok: frag[nt][kk][lane] = {hi(k 2q..), hi(k 2q+8..), lo(..), lo(..)}.
__device__ __forceinline__ void h5_put(uint4 (*frag)[16][32], int tok, int p0, float4 a) {
    const int j = p0 / 64, q = (p0 % 64) / 16, i = (p0 % 16) / 4;
    uint32_t h0, l0, h1, l1;
    h5_split(a.x, a.y, h0, l0);
    h5_split(a.z, a.w, h1, l1);
    frag[tok / 8][4 * j + i][(tok % 8) * 4 + q] = make_uint4(h0, h1, l0, l1);
}

// A fragment registers of k steps 4 j + i, j = j0 .. j0 + JN - 1 (stopping at ksteps), from the
// two rows' uint4 of byte groups j. acc gets the hi terms, acc2 the lo terms (two independent MMA
// chains); the caller adds them.
template <int JN>
__device__ __forceinline__ void h5_mma_slice(float (&acc)[4], float (&acc2)[4], const uint4 (&w0)[JN],
                                             const uint4 (&w1)[JN], const uint4 (*frag)[32], int lane, int j0,
                                             int ksteps) {
#pragma unroll
    for (int jj = 0; jj < JN; ++jj) {
        const int j = j0 + jj;
        if (4 * j >= ksteps) break;
        const uint32_t x0[4] = {w0[jj].x, w0[jj].y, w0[jj].z, w0[jj].w};
        const uint32_t x1[4] = {w1[jj].x, w1[jj].y, w1[jj].z, w1[jj].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t a0 = h5_e4m3x2(x0[i]), a1 = h5_e4m3x2(x1[i]);
            const uint32_t a2 = h5_e4m3x2(x0[i] >> 16), a3 = h5_e4m3x2(x1[i] >> 16);
            const uint4 b = frag[4 * j + i][lane];
            h5_mma(acc, a0, a1, a2, a3, b.x, b.y);
            h5_mma(acc2, a0, a1, a2, a3, b.z, b.w);
        }
    }
}

// part: [slices][prow][TOK] (down rows 0..dpad, inject rows after); ss: [slices][TOK].
// Staging is per warp and token (lane l holds columns 8 l .. 8 l + 7 of the slice), so the
// token's scale, sum of squares and inject dots need warp reductions only: one CTA barrier, before
// the MMA reads the fragments. Warps w and w + 4 take the two K halves of row group w (two warps
// per sub-partition hide the conversions and MMAs of each other); the second adds its sums
// through shared memory.
template <int NT>
__global__ void __launch_bounds__(kH5Threads)
hc5_down_kernel(const float* r, const float* __restrict__ norm, const uint8_t* __restrict__ down,
                long long drow0, int drows, const uint8_t* __restrict__ injw, long long irow0, int irows,
                const float* y, const float* injp, int ld, int col,
                float* part, float* ss, int t, int streams, int dim, int prow, int dpad) {
    early_go();
    constexpr int TOK = NT <= 2 ? 16 : 32;  // tokens a partial row holds
    constexpr int WARPS = kH5Threads / VELOX_WARP, TPW = NT * 8 / WARPS;  // tokens per warp
    __shared__ uint4 frag[NT][16][32];
    __shared__ float scl[NT * 8];
    const int sl = blockIdx.x, tile = blockIdx.y;
    const int k = streams * dim, c0 = sl * kH5Slice, s = c0 / dim, cs = c0 - s * dim;
    const int tid = threadIdx.x, warp = tid / VELOX_WARP, lane = tid % VELOX_WARP, g = lane / 4, q = lane % 4;
    const bool is_inj = tile * kH5Rows >= dpad;
    float* out = part + static_cast<size_t>(sl) * prow * TOK;
    // This warp's weights before anything waits.
    const int rg = warp % 4, half = warp / 4;
    uint4 w0[2], w1[2];
    const int lr = tile * kH5Rows + rg * 16 + g;
    if (!is_inj) {
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int j = 2 * half + jj;
            w0[jj] = lr < drows ? __ldg(reinterpret_cast<const uint4*>(down + (drow0 + lr) * k + c0 + 64 * j + 16 * q))
                                : make_uint4(0u, 0u, 0u, 0u);
            w1[jj] = lr + 8 < drows
                         ? __ldg(reinterpret_cast<const uint4*>(down + (drow0 + lr + 8) * k + c0 + 64 * j + 16 * q))
                         : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const int cl = 8 * lane;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(norm + c0 + cl));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(norm + c0 + cl + 4));
    // Inject rows' weights (inject tile): rows ir < irows, the lane's 8 columns.
    uint4 iw[kH5MaxInj];
    if (is_inj) {
#pragma unroll
        for (int ir = 0; ir < kH5MaxInj; ++ir)
            iw[ir] = ir < irows ? __ldg(reinterpret_cast<const uint4*>(injw + 2 * ((irow0 + ir) * k + c0 + cl)))
                                : make_uint4(0u, 0u, 0u, 0u);
    }
    early_wait();
    // This warp's tokens: residual, block output, gate logit, all requested at once.
    float4 x[TPW][2], yv[TPW][2];
    float wl[TPW];
#pragma unroll
    for (int i = 0; i < TPW; ++i) {
        const int tok = warp + WARPS * i;
        const bool ok = tok < t, comb = ok && y != nullptr;
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4* rp = reinterpret_cast<const float4*>(r + static_cast<size_t>(tok) * k + c0 + cl);
        const float4* yp = reinterpret_cast<const float4*>(y + static_cast<size_t>(tok) * dim + cs + cl);
        x[i][0] = ok ? early_ld(rp) : z, x[i][1] = ok ? early_ld(rp + 1) : z;
        yv[i][0] = comb ? early_ld(yp) : z, yv[i][1] = comb ? early_ld(yp + 1) : z;
        wl[i] = comb ? early_ld(injp + static_cast<size_t>(tok) * ld + col + s) : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < TPW; ++i) {
        const int tok = warp + WARPS * i;
        float v[8] = {x[i][0].x, x[i][0].y, x[i][0].z, x[i][0].w, x[i][1].x, x[i][1].y, x[i][1].z, x[i][1].w};
        if (y != nullptr) {
            const float w = 2.0f * h5_sigmoid(wl[i]);
            const float yy[8] = {yv[i][0].x, yv[i][0].y, yv[i][0].z, yv[i][0].w,
                                 yv[i][1].x, yv[i][1].y, yv[i][1].z, yv[i][1].w};
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = fmaf(yy[e], w, v[e]);
        }
        const float gg[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
        float a[8], sq = 0.0f, m = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sq = fmaf(v[e], v[e], sq);
            a[e] = v[e] * gg[e];
            m = fmaxf(m, fabsf(a[e]));
        }
        if (tile == 0) {
            sq = velox_warp_sum(sq);
            if (lane == 0 && tok < t) ss[sl * TOK + tok] = sq;
        }
        if (is_inj) {
            // Exact f32 dots with the bf16 inject rows (gain on the weight, as the portable kernel).
#pragma unroll
            for (int ir = 0; ir < kH5MaxInj; ++ir) {
                if (ir >= irows) break;
                const uint32_t uw[4] = {iw[ir].x, iw[ir].y, iw[ir].z, iw[ir].w};
                float d = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    d = fmaf(__uint_as_float(e % 2 == 0 ? uw[e / 2] << 16 : uw[e / 2] & 0xffff0000u) * gg[e], v[e], d);
                d = velox_warp_sum(d);
                if (lane == 0) out[(dpad + ir) * TOK + tok] = d;
            }
            continue;
        }
#pragma unroll
        for (int o = VELOX_WARP / 2; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float c = h5_pow2_scale(m);
        if (lane == 0) scl[tok] = c;
        h5_put(frag, tok, cl, make_float4(a[0] * c, a[1] * c, a[2] * c, a[3] * c));
        h5_put(frag, tok, cl + 4, make_float4(a[4] * c, a[5] * c, a[6] * c, a[7] * c));
    }
    if (is_inj) return;
    __syncthreads();
    __shared__ float4 hi_half[4][NT][32];
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        float lo4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[nt][e] = 0.0f;
        h5_mma_slice<2>(acc[nt], lo4, w0, w1, frag[nt], lane, 2 * half, 16);
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[nt][e] += lo4[e];
        if (half == 1) hi_half[rg][nt][lane] = make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
    }
    __syncthreads();
    if (half == 1) return;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const float4 o = hi_half[rg][nt][lane];
        const int tok = nt * 8 + 2 * q;
        const float u0 = 1.0f / scl[tok], u1 = 1.0f / scl[tok + 1];  // powers of two: exact
        *reinterpret_cast<float2*>(out + lr * TOK + tok) =
            make_float2((acc[nt][0] + o.x) * u0, (acc[nt][1] + o.y) * u1);
        *reinterpret_cast<float2*>(out + (lr + 8) * TOK + tok) =
            make_float2((acc[nt][2] + o.z) * u0, (acc[nt][3] + o.w) * u1);
    }
}

template <int TOK>
__global__ void __launch_bounds__(256)
hc5_finish_kernel(float* r, const float* __restrict__ norm, const uint8_t* __restrict__ down,
                  long long dn, long long drow0, int drows, int irows, const float* y,
                  const float* injp, int ld, int col, const float* part,
                  const float* ss, float* __restrict__ xn, float* __restrict__ lo, float* __restrict__ inj,
                  int t, int streams, int dim, float eps, int prow, int dpad) {
    __shared__ float inv[TOK * 16];
    early_go();
    const int k = streams * dim, per = dim / kH5Slice, slices = streams * per;
    const int nthreads = gridDim.x * blockDim.x, gtid = blockIdx.x * blockDim.x + threadIdx.x;
    // This thread's first gains before it waits, then its first residual float4 (usually
    // its only one).
    const int n4 = t * k / 4;
    float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), y0 = r0, g0 = r0;
    float w0 = 0.0f;
    if (gtid < n4) {
        const int tok = gtid / (k / 4), c = 4 * (gtid % (k / 4)), s = c / dim;
        g0 = __ldg(reinterpret_cast<const float4*>(norm + c));
        early_wait();
        r0 = early_ld(reinterpret_cast<const float4*>(r) + gtid);
        if (y != nullptr) {
            y0 = early_ld(reinterpret_cast<const float4*>(y + static_cast<size_t>(tok) * dim + c - s * dim));
            w0 = early_ld(injp + static_cast<size_t>(tok) * ld + col + s);
        }
    }
    early_wait();
    // A warp per row (CTA-major, so the rows spread over the CTAs): lane p holds slice p's
    // partials for all TOK tokens (contiguous).
    const int warps = blockDim.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const int rr = blockIdx.x + gridDim.x * (threadIdx.x / VELOX_WARP);
    const bool row_ok = rr < drows + irows;
    float4 pv[TOK / 4];
    float rsc = 0.0f;
    if (row_ok) {
        const int pr = rr < drows ? rr : dpad + rr - drows;
#pragma unroll
        for (int i = 0; i < TOK / 4; ++i)
            pv[i] = lane < slices
                        ? __ldcg(reinterpret_cast<const float4*>(part + (static_cast<size_t>(lane) * prow + pr) * TOK) + i)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (rr < drows) rsc = h5_row_scale(down, dn, k, drow0 + rr);
    }
    (void)warps;
    // The sums of squares of this thread's first token and stream, with the loads above: one trip.
    float sv[kH5MaxSlices];
    {
        const int x = threadIdx.x, tok = x / streams, s = x % streams;
#pragma unroll
        for (int p = 0; p < kH5MaxSlices; ++p)
            sv[p] = x < t * streams && p < per ? __ldcg(ss + (s * per + p) * TOK + tok) : 0.0f;
    }
    for (int x = threadIdx.x; x < TOK * 16; x += blockDim.x) inv[x] = 0.0f;
    __syncthreads();
    for (int x = threadIdx.x; x < t * streams; x += blockDim.x) {
        const int tok = x / streams, s = x % streams;
        if (x != threadIdx.x)
#pragma unroll
            for (int p = 0; p < kH5MaxSlices; ++p) sv[p] = p < per ? __ldcg(ss + (s * per + p) * TOK + tok) : 0.0f;
        float v = 0.0f;
#pragma unroll
        for (int p = 0; p < kH5MaxSlices; ++p) v += sv[p];
        inv[tok * 16 + s] = rsqrtf(v / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    if (row_ok) {
        // Each slice's partial times its stream's inverse norm, then one fixed-order warp sum per
        // token; lane tok keeps token tok's total.
        const float* pf = reinterpret_cast<const float*>(pv);
        const int s = lane < slices ? lane / per : 0;
        // Branch-free over all TOK tokens (past t the partials are zero padding), so the
        // shuffle trees interleave.
        float v[TOK];
#pragma unroll
        for (int tok = 0; tok < TOK; ++tok) v[tok] = lane < slices ? pf[tok] * inv[tok * 16 + s] : 0.0f;
#pragma unroll
        for (int o = VELOX_WARP / 2; o > 0; o >>= 1)
#pragma unroll
            for (int tok = 0; tok < TOK; ++tok) v[tok] += __shfl_xor_sync(0xffffffffu, v[tok], o);
        float mine = 0.0f;
#pragma unroll
        for (int tok = 0; tok < TOK; ++tok) mine = lane == tok ? v[tok] : mine;
        if (lane < t) {
            if (rr < drows) {
                const float v = mine * rsc;
                lo[static_cast<size_t>(lane) * drows + rr] = v * h5_sigmoid(v);
            } else {
                inj[static_cast<size_t>(lane) * irows + rr - drows] = mine;
            }
        }
    }
    for (int i = gtid; i < n4; i += nthreads) {
        const int tok = i / (k / 4), c = 4 * (i % (k / 4)), s = c / dim;
        float4 v = r0, gn = g0, yv = y0;
        float wl = w0;
        if (i != gtid) {
            v = reinterpret_cast<const float4*>(r)[i];
            gn = __ldg(reinterpret_cast<const float4*>(norm + c));
            if (y != nullptr) {
                yv = *reinterpret_cast<const float4*>(y + static_cast<size_t>(tok) * dim + c - s * dim);
                wl = injp[static_cast<size_t>(tok) * ld + col + s];
            }
        }
        if (y != nullptr) {
            const float w = 2.0f * h5_sigmoid(wl);
            v.x = fmaf(yv.x, w, v.x), v.y = fmaf(yv.y, w, v.y), v.z = fmaf(yv.z, w, v.z), v.w = fmaf(yv.w, w, v.w);
            reinterpret_cast<float4*>(r)[i] = v;
        }
        const float iv = inv[tok * 16 + s];
        reinterpret_cast<float4*>(xn)[i] =
            make_float4(v.x * iv * gn.x, v.y * iv * gn.y, v.z * iv * gn.z, v.w * iv * gn.w);
    }
}

// One CTA per 16 columns d0.. of every stream; warps s and s + streams compute the two K halves of
// the gate rows s * dim + d0 + 0..15 (the second adds its sums through shared memory). Grid row y
// takes tokens kH5MixTok * y ..: more do not fit a block's static shared memory.
template <int NT>
__global__ void __launch_bounds__(512)
hc5_mix_up_kernel(const float* xn, const float* lo, const uint8_t* __restrict__ up,
                  long long un, long long urow0, int rank, float* __restrict__ h, int t, int streams, int dim) {
    early_go();
    __shared__ uint4 frag[NT][16][32];
    __shared__ float term[8][kH5MixTok * 16];
    const int d0 = blockIdx.x * 16, k = streams * dim;
    const size_t t0 = blockIdx.y * kH5MixTok;
    xn += t0 * k, lo += t0 * rank, h += t0 * dim;
    t = min(t - static_cast<int>(t0), kH5MixTok);
    const int tid = threadIdx.x, warp = tid / VELOX_WARP, lane = tid % VELOX_WARP, g = lane / 4, q = lane % 4;
    const int s = warp % streams, half = warp / streams, nwarps = 2 * streams;
    const long long row0 = urow0 + static_cast<long long>(s) * dim + d0 + g;
    uint4 w0[2], w1[2];
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
        const int j = 2 * half + jj;
        const bool ok = 64 * j < rank;
        w0[jj] = ok ? __ldg(reinterpret_cast<const uint4*>(up + row0 * rank + 64 * j + 16 * q))
                    : make_uint4(0u, 0u, 0u, 0u);
        w1[jj] = ok ? __ldg(reinterpret_cast<const uint4*>(up + (row0 + 8) * rank + 64 * j + 16 * q))
                    : make_uint4(0u, 0u, 0u, 0u);
    }
    const float rs0 = h5_row_scale(up, un, rank, row0), rs1 = h5_row_scale(up, un, rank, row0 + 8);
    early_wait();
    // The xn values this lane's gates multiply, requested now.
    float xv[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int tok = nt * 8 + 2 * q + (e & 1), c = g + 8 * (e >> 1);
            xv[nt][e] = tok < t && half == 0 ? early_ld(xn + static_cast<size_t>(tok) * k + static_cast<size_t>(s) * dim + d0 + c) : 0.0f;
        }
    // lo per warp and token (lane l holds values 8 l .. 8 l + 7): the token's scale by a warp
    // max, then its fragments; one CTA barrier before the MMA.
    __shared__ float scl[NT * 8];
    {
        constexpr int MAXT = NT;  // NT * 8 tokens over >= 8 warps
        float4 a[MAXT][2];
        const bool lane_ok = 8 * lane < rank;
#pragma unroll
        for (int i = 0; i < MAXT; ++i) {
            const int tok = warp + nwarps * i;
            const bool ok = tok < t && lane_ok;
            const float4* lp = reinterpret_cast<const float4*>(lo + static_cast<size_t>(tok) * rank + 8 * lane);
            a[i][0] = ok ? early_ld(lp) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            a[i][1] = ok ? early_ld(lp + 1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int i = 0; i < MAXT; ++i) {
            const int tok = warp + nwarps * i;
            if (tok >= NT * 8) break;
            float m = fmaxf(fmaxf(fmaxf(fabsf(a[i][0].x), fabsf(a[i][0].y)), fmaxf(fabsf(a[i][0].z), fabsf(a[i][0].w))),
                            fmaxf(fmaxf(fabsf(a[i][1].x), fabsf(a[i][1].y)), fmaxf(fabsf(a[i][1].z), fabsf(a[i][1].w))));
#pragma unroll
            for (int o = VELOX_WARP / 2; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float c = h5_pow2_scale(m);
            if (lane == 0) scl[tok] = c;
            if (lane_ok) {
                h5_put(frag, tok, 8 * lane, make_float4(a[i][0].x * c, a[i][0].y * c, a[i][0].z * c, a[i][0].w * c));
                h5_put(frag, tok, 8 * lane + 4,
                       make_float4(a[i][1].x * c, a[i][1].y * c, a[i][1].z * c, a[i][1].w * c));
            }
        }
    }
    __syncthreads();
    __shared__ float4 hi_half[8][NT][32];
    float accs[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        float lo4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int e = 0; e < 4; ++e) accs[nt][e] = 0.0f;
        h5_mma_slice<2>(accs[nt], lo4, w0, w1, frag[nt], lane, 2 * half, rank / 16);
#pragma unroll
        for (int e = 0; e < 4; ++e) accs[nt][e] += lo4[e];
        if (half == 1) hi_half[s][nt][lane] = make_float4(accs[nt][0], accs[nt][1], accs[nt][2], accs[nt][3]);
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if (half == 1) break;
        const float4 o = hi_half[s][nt][lane];
        const float acc[4] = {accs[nt][0] + o.x, accs[nt][1] + o.y, accs[nt][2] + o.z, accs[nt][3] + o.w};
        const float u0 = 1.0f / scl[nt * 8 + 2 * q], u1 = 1.0f / scl[nt * 8 + 2 * q + 1];
        const float gate[4] = {acc[0] * u0 * rs0, acc[1] * u1 * rs0, acc[2] * u0 * rs1, acc[3] * u1 * rs1};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int tok = nt * 8 + 2 * q + (e & 1), c = g + 8 * (e >> 1);
            if (tok < t) term[s][tok * 16 + c] = xv[nt][e] * h5_sigmoid(gate[e]);
        }
    }
    __syncthreads();
    for (int i = tid; i < t * 16; i += blockDim.x) {
        float acc = 0.0f;
        for (int st = 0; st < streams; ++st) acc += term[st][i];
        h[static_cast<size_t>(i / 16) * dim + d0 + i % 16] = acc / static_cast<float>(streams);
    }
}

struct H5Scratch {
    VeloxScratch part, ss;
};

}  // namespace

// hc_lo: down FP8-row (format 2) rows drow0.., inject bf16 (injw may be null); y null = no
// combine. t <= 32, dim % 256 == 0, streams * dim <= 8192, irows <= 16. VELOX_ERR_UNSUPPORTED
// otherwise.
extern "C" int velox_5090_hc_lo(float* r, const float* norm, const uint8_t* down, long long dn, long long drow0,
                                int drows, const uint8_t* injw, long long irow0, int irows, const float* y,
                                const float* injp, int ld, int col, float* xn, float* lo, float* inj, int t,
                                int streams, int dim, float eps) {
    if (t < 1 || t > kH5Tok || streams < 1 || streams * dim > kH5MaxSlices * kH5Slice || dim % kH5Slice != 0 ||
        drows < 1 ||
        irows < 0 || irows > kH5MaxInj || (irows > 0 && injw == nullptr) ||
        drows + irows > kH5FinishCtas * 8)
        return VELOX_ERR_UNSUPPORTED;
    static H5Scratch sc;
    const int slices = streams * dim / kH5Slice;
    const int dtiles = (drows + kH5Rows - 1) / kH5Rows, dpad = dtiles * kH5Rows;
    const int prow = dpad + kH5MaxInj;
    float* part = static_cast<float*>(sc.part.get(static_cast<size_t>(slices) * prow * kH5Tok * sizeof(float)));
    float* ss = static_cast<float*>(sc.ss.get(static_cast<size_t>(slices) * kH5Tok * sizeof(float)));
    if (part == nullptr || ss == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    const dim3 grid(slices, dtiles + (irows > 0 ? 1 : 0));
    const auto down_kernel = t <= 8 ? hc5_down_kernel<1> : t <= 16 ? hc5_down_kernel<2> : hc5_down_kernel<4>;
    if (const int e = launch_early(t, down_kernel, grid, kH5Threads, 1, r, norm, down, drow0, drows, injw, irow0, irows, y,
                                   injp, ld, col, part, ss, t, streams, dim, prow, dpad))
        return e;
    return launch_early(t, t <= 16 ? hc5_finish_kernel<16> : hc5_finish_kernel<32>,
                        dim3(t <= 16 ? kH5FinishCtas : 2 * kH5FinishCtas), 256, 1, r, norm, down, dn, drow0, drows, irows, y,
                        injp, ld, col, part, ss, xn, lo, inj, t, streams, dim, eps, prow, dpad);
}

// hc_mix_up: up FP8-row rows urow0 .. urow0 + streams * dim of [un, rank]. t <= 32, rank % 64 == 0
// and <= 256, 4 <= streams <= 8, dim % 16 == 0.
extern "C" int velox_5090_hc_mix_up(const float* xn, const float* lo, const uint8_t* up, long long un,
                                    long long urow0, int rank, float* h, int t, int streams, int dim) {
    if (t < 1 || t > kH5Tok || streams < 4 || streams > 8 || dim % 16 != 0 || rank % 64 != 0 || rank > 256)
        return VELOX_ERR_UNSUPPORTED;
    const dim3 grid(dim / 16, (t + kH5MixTok - 1) / kH5MixTok);
    return launch_early(t, t <= 8 ? hc5_mix_up_kernel<1> : hc5_mix_up_kernel<2>, grid, 2 * streams * VELOX_WARP, 1, xn, lo, up,
                        un, urow0, rank, h, t, streams, dim);
}

// ---------------------------------------------------------------------------------------------
// The whole pre-mix for up to 32 rows with E4M3 activations on both projections, the rounding the
// prefill widths have (velox_5090_hc_lo_a8 / hc_mix_up_a8); the residual stays f32. Four kernels:
//   h8_pre   (a CTA per row and stream): write-back into r, inverse norm, the stream's share of the
//            inject logits (exact f32 dots), xn's codes and their scale. xn itself is never stored.
//   h8_down  (a warp per 16 down rows x 256 K columns): partial dot products of every token.
//   h8_lat   (a CTA per row): sums the partials, SiLU, codes and row scale of the latent; inject logits.
//   h8_up    (a CTA per 16 columns, a warp per stream): the gates and the mix, xn formed again from r.
// Codes and weights go from global memory straight into MMA fragments: inside a product the order
// of k is free, so a lane's uint4 at byte 64 j + 16 q of a row serves k steps 2 j (words x, y) and
// 2 j + 1 (words z, w) on both sides.
namespace {

constexpr int kH8S = 4, kH8Dim = 2048, kH8K = kH8S * kH8Dim, kH8Rank = 256;
constexpr int kH8Slice = 256, kH8Slices = kH8K / kH8Slice, kH8DownWarps = 2;

__device__ __forceinline__ void h8_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                       uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0x7fu), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(0x7fu), "h"((uint16_t)0), "h"((uint16_t)0));
}

// Activation codes: A8 E4M3 (1 byte), else f16. Either way a row is scaled so its largest value sits
// at the format's top.
template <bool A8>
constexpr float kH8Top = A8 ? 448.0f : 32768.0f;
template <bool A8>
constexpr int kH8W = A8 ? 1 : 2;  // uint4 per 16 columns

// C += the 64 columns at byte group j of two weight rows (g, g + 8) x a token's activations b.
template <bool A8>
__device__ __forceinline__ void h8_mma_group(float (&c)[4], const uint4& w0, const uint4& w1, const uint4* b) {
    if constexpr (A8) {
        h8_mma(c, w0.x, w1.x, w0.y, w1.y, b[0].x, b[0].y);
        h8_mma(c, w0.z, w1.z, w0.w, w1.w, b[0].z, b[0].w);
    } else {
        const uint32_t x0[4] = {w0.x, w0.y, w0.z, w0.w}, x1[4] = {w1.x, w1.y, w1.z, w1.w};
        const uint32_t y[8] = {b[0].x, b[0].y, b[0].z, b[0].w, b[1].x, b[1].y, b[1].z, b[1].w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
            h5_mma(c, h5_e4m3x2(x0[i]), h5_e4m3x2(x1[i]), h5_e4m3x2(x0[i] >> 16), h5_e4m3x2(x1[i] >> 16), y[2 * i],
                   y[2 * i + 1]);
    }
}

__device__ __forceinline__ uint32_t h8_f16x2(float a, float b, float f) {
    const __half2 h = __floats2half2_rn(a * f, b * f);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t h8_codes(float a, float b, float c, float d, float f) {
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a * f, b * f), __NV_SATFINITE, __NV_E4M3);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c * f, d * f), __NV_SATFINITE, __NV_E4M3);
    return lo | (hi << 16);
}

// Block: one token (x) and stream (y); thread l holds the stream's columns 8 l .. 8 l + 7.
// dots: [t][4 streams][4 inject rows], the streams' shares of the inject logits.
template <bool A8>
__global__ void __launch_bounds__(256)
h8_pre_kernel(float* __restrict__ r, const float* __restrict__ norm, const uint8_t* __restrict__ injw, int irows,
              const float* __restrict__ y, const float* __restrict__ injp, int ld, int col, uint8_t* __restrict__ codes,
              float* __restrict__ scale, float* __restrict__ inv, float* __restrict__ dots, float eps) {
    __shared__ float red[6][VELOX_WARP];
    __shared__ float invs, qs;
    const int tok = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, warp = tid / VELOX_WARP, lane = tid % VELOX_WARP;
    const int c = s * kH8Dim + 8 * tid;
    float4* rp = reinterpret_cast<float4*>(r + static_cast<size_t>(tok) * kH8K + c);
    const float4 r0 = rp[0], r1 = rp[1];
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(norm + c));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(norm + c + 4));
    uint4 iw[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        iw[j] = j < irows ? __ldg(reinterpret_cast<const uint4*>(injw + 2 * (static_cast<size_t>(j) * kH8K + c)))
                          : make_uint4(0u, 0u, 0u, 0u);
    float v[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    if (y != nullptr) {
        const float4* yp = reinterpret_cast<const float4*>(y + static_cast<size_t>(tok) * kH8Dim + 8 * tid);
        const float4 y0 = __ldg(yp), y1 = __ldg(yp + 1);
        const float yy[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
        const float w = 2.0f * h5_sigmoid(__ldg(injp + static_cast<size_t>(tok) * ld + col + s));
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = fmaf(yy[e], w, v[e]);
        rp[0] = make_float4(v[0], v[1], v[2], v[3]);
        rp[1] = make_float4(v[4], v[5], v[6], v[7]);
    }
    const float gg[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    float a[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};  // inject dots, sum of squares, largest magnitude
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        a[4] = fmaf(v[e], v[e], a[4]);
        v[e] *= gg[e];
        a[5] = fmaxf(a[5], fabsf(v[e]));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = e < 2 ? iw[j].x : e < 4 ? iw[j].y : e < 6 ? iw[j].z : iw[j].w;
            a[j] = fmaf(__uint_as_float(e % 2 == 0 ? u << 16 : u & 0xffff0000u), v[e], a[j]);
        }
    }
    const auto reduce = [&](int from) {
#pragma unroll
        for (int o = VELOX_WARP / 2; o > 0; o >>= 1) {
            if (o > from) continue;
#pragma unroll
            for (int j = 0; j < 5; ++j) a[j] += __shfl_xor_sync(0xffffffffu, a[j], o);
            a[5] = fmaxf(a[5], __shfl_xor_sync(0xffffffffu, a[5], o));
        }
    };
    reduce(VELOX_WARP);
    if (lane == 0)
#pragma unroll
        for (int j = 0; j < 6; ++j) red[j][warp] = a[j];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j) a[j] = red[j][lane % 8];
        reduce(4);
        const float iv = rsqrtf(a[4] / static_cast<float>(kH8Dim) + eps);
        if (lane == 0) {
            const int at = tok * kH8S + s;
            invs = inv[at] = iv;
            qs = scale[at] = a[5] * iv / kH8Top<A8>;
            *reinterpret_cast<float4*>(dots + 4 * at) = make_float4(a[0] * iv, a[1] * iv, a[2] * iv, a[3] * iv);
        }
    }
    __syncthreads();
    const float f = qs > 0.0f ? invs / qs : 0.0f;
    uint8_t* out = codes + (static_cast<size_t>(tok) * kH8K + c) * kH8W<A8>;
    if constexpr (A8)
        *reinterpret_cast<uint2*>(out) = make_uint2(h8_codes(v[0], v[1], v[2], v[3], f), h8_codes(v[4], v[5], v[6], v[7], f));
    else
        *reinterpret_cast<uint4*>(out) = make_uint4(h8_f16x2(v[0], v[1], f), h8_f16x2(v[2], v[3], f),
                                                    h8_f16x2(v[4], v[5], f), h8_f16x2(v[6], v[7], f));
}

// part: [slices][NT * 8][rank].
template <int NT, bool A8>
__global__ void __launch_bounds__(kH8DownWarps * VELOX_WARP)
h8_down_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ down, float* __restrict__ part, int t) {
    const int lane = threadIdx.x % VELOX_WARP, g = lane / 4, q = lane % 4;
    const int c0 = blockIdx.x * kH8Slice, row = (blockIdx.y * kH8DownWarps + threadIdx.x / VELOX_WARP) * 16 + g;
    constexpr int W = kH8W<A8>;
    uint4 w0[4], w1[4], a[NT][4][W];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t* p = down + static_cast<size_t>(row) * kH8K + c0 + 64 * j + 16 * q;
        w0[j] = __ldg(reinterpret_cast<const uint4*>(p));
        w1[j] = __ldg(reinterpret_cast<const uint4*>(p + 8 * kH8K));
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int i = 0; i < 4 * W; ++i) {
            const size_t at = static_cast<size_t>(min(nt * 8 + g, t - 1)) * kH8K + c0 + 64 * (i / W) + 16 * q;
            a[nt][i / W][i % W] = __ldg(reinterpret_cast<const uint4*>(codes + at * W) + i % W);
        }
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[nt][e] = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) h8_mma_group<A8>(acc[nt], w0[j], w1[j], a[nt][j]);
    float* out = part + (static_cast<size_t>(blockIdx.x) * NT * 8 + 2 * q) * kH8Rank + row;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        float* o = out + nt * 8 * kH8Rank;
        o[0] = acc[nt][0], o[kH8Rank] = acc[nt][1], o[8] = acc[nt][2], o[kH8Rank + 8] = acc[nt][3];
    }
}

template <int NT, bool A8>
__global__ void __launch_bounds__(kH8Rank)
h8_lat_kernel(const float* __restrict__ part, const float* __restrict__ xscale, const uint16_t* __restrict__ rscale,
              const float* __restrict__ dots, float* __restrict__ inj, int irows, uint8_t* __restrict__ codes,
              float* __restrict__ scale) {
    __shared__ float mxw[VELOX_WARP], qs;
    const int tok = blockIdx.x, r = threadIdx.x, lane = r % VELOX_WARP;
    float pv[kH8Slices];
#pragma unroll
    for (int p = 0; p < kH8Slices; ++p) pv[p] = __ldg(part + (static_cast<size_t>(p) * NT * 8 + tok) * kH8Rank + r);
    const float rs = __uint_as_float(static_cast<uint32_t>(__ldg(rscale + r)) << 16);
    const float4 xs = __ldg(reinterpret_cast<const float4*>(xscale) + tok);
    if (r < irows) {
        float d = 0.0f;
#pragma unroll
        for (int s = 0; s < kH8S; ++s) d += __ldg(dots + (tok * kH8S + s) * 4 + r);
        inj[static_cast<size_t>(tok) * irows + r] = d;
    }
    float v = 0.0f;
#pragma unroll
    for (int s = 0; s < kH8S; ++s) {
        float u = 0.0f;
#pragma unroll
        for (int p = 0; p < kH8Slices / kH8S; ++p) u += pv[s * (kH8Slices / kH8S) + p];
        v = fmaf(u, s == 0 ? xs.x : s == 1 ? xs.y : s == 2 ? xs.z : xs.w, v);
    }
    v *= rs;
    v *= h5_sigmoid(v);
    const float m = velox_warp_max(fabsf(v));
    if (lane == 0) mxw[r / VELOX_WARP] = m;
    __syncthreads();
    if (r < VELOX_WARP) {
        const float top = velox_warp_max(lane < kH8Rank / VELOX_WARP ? mxw[lane] : 0.0f) / kH8Top<A8>;
        if (lane == 0) qs = scale[tok] = top;
    }
    __syncthreads();
    const float u = qs > 0.0f ? v / qs : 0.0f;
    const size_t at = static_cast<size_t>(tok) * kH8Rank + r;
    if constexpr (A8) codes[at] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(u, __NV_SATFINITE, __NV_E4M3));
    else reinterpret_cast<__half*>(codes)[at] = __float2half_rn(u);
}

// Warp s: stream s's gates for every token; then warp i sums the streams for tokens 8 i .. 8 i + 7.
template <int NT, bool A8>
__global__ void __launch_bounds__(kH8S * VELOX_WARP)
h8_up_kernel(const float* __restrict__ r, const float* __restrict__ norm, const float* __restrict__ inv,
             const uint8_t* __restrict__ codes, const float* __restrict__ scale, const uint8_t* __restrict__ up,
             const uint16_t* __restrict__ rscale, float* __restrict__ h, int t) {
    __shared__ float4 term[kH8S][NT][VELOX_WARP];
    const int lane = threadIdx.x % VELOX_WARP, s = threadIdx.x / VELOX_WARP, g = lane / 4, q = lane % 4;
    const int d = blockIdx.x * 16 + g;
    const size_t row = static_cast<size_t>(s) * kH8Dim + d;
    // The lane's outputs: tokens 8 nt + 2 q (+ 1), columns d, d + 8.
    constexpr int W = kH8W<A8>;
    uint4 w0[4], w1[4], a[NT][4][W];
    float x[NT][4], iv[NT][2], us[NT][2];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w0[j] = __ldg(reinterpret_cast<const uint4*>(up + row * kH8Rank + 64 * j + 16 * q));
        w1[j] = __ldg(reinterpret_cast<const uint4*>(up + (row + 8) * kH8Rank + 64 * j + 16 * q));
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        // Rows past the window read its last row: every load is unconditional, the results are dropped.
        const int ta = min(nt * 8 + g, t - 1), tk = nt * 8 + 2 * q;
#pragma unroll
        for (int i = 0; i < 4 * W; ++i) {
            const size_t at = static_cast<size_t>(ta) * kH8Rank + 64 * (i / W) + 16 * q;
            a[nt][i / W][i % W] = __ldg(reinterpret_cast<const uint4*>(codes + at * W) + i % W);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int tr = min(tk + i, t - 1);
            const float* rp = r + static_cast<size_t>(tr) * kH8K + row;
            x[nt][i] = __ldg(rp), x[nt][2 + i] = __ldg(rp + 8);
            iv[nt][i] = __ldg(inv + tr * kH8S + s);
            us[nt][i] = __ldg(scale + tr);
        }
    }
    const float gn[2] = {__ldg(norm + row), __ldg(norm + row + 8)};
    const float rs[2] = {__uint_as_float(static_cast<uint32_t>(__ldg(rscale + row)) << 16),
                         __uint_as_float(static_cast<uint32_t>(__ldg(rscale + row + 8)) << 16)};
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[nt][e] = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) h8_mma_group<A8>(acc[nt], w0[j], w1[j], a[nt][j]);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        float o[4];
#pragma unroll
        for (int e = 0; e < 4; ++e)
            o[e] = x[nt][e] * iv[nt][e & 1] * gn[e >> 1] * h5_sigmoid(acc[nt][e] * us[nt][e & 1] * rs[e >> 1]);
        term[s][nt][lane] = make_float4(o[0], o[1], o[2], o[3]);
    }
    __syncthreads();
    if (s >= NT) return;
    float4 o = term[0][s][lane];
#pragma unroll
    for (int i = 1; i < kH8S; ++i) {
        const float4 u = term[i][s][lane];
        o.x += u.x, o.y += u.y, o.z += u.z, o.w += u.w;
    }
    const int tk = s * 8 + 2 * q;
    float* hp = h + static_cast<size_t>(tk) * kH8Dim + d;
    if (tk < t) hp[0] = 0.25f * o.x, hp[8] = 0.25f * o.z;
    if (tk + 1 < t) hp[kH8Dim] = 0.25f * o.y, hp[kH8Dim + 8] = 0.25f * o.w;
}

}  // namespace

// hc_premix with E4M3 activations. Qwen4's shape: 4 streams of 2048, FP8-row down (256 rows) and up,
// 0 or 4 bf16 inject rows, t <= 32; VELOX_ERR_UNSUPPORTED otherwise, nothing written. y null: no
// write-back. inv: [t, 4] scratch.
extern "C" int velox_5090_hc_premix_a8v(float* r, const float* norm, const uint8_t* down, long long dn,
                                        long long drow0, int drows, const uint8_t* up, long long un, long long urow0,
                                        int rank, const uint8_t* injw, long long irow0, int irows, const float* y,
                                        const float* injp, int ld, int col, float* inv, float* inj, float* h, int t,
                                        int streams, int dim, float eps, int a8) {
    if (t < 1 || t > 32 || streams != kH8S || dim != kH8Dim || drows != kH8Rank || rank != kH8Rank ||
        (irows != 0 && irows != 4) || (irows > 0 && (injw == nullptr || inj == nullptr)) ||
        (y != nullptr && injp == nullptr))
        return VELOX_ERR_UNSUPPORTED;
    static VeloxScratch sc;
    const int nt = t <= 8 ? 1 : t <= 16 ? 2 : 4;
    const size_t part_n = static_cast<size_t>(kH8Slices) * kH8Rank * nt * 8;
    float* part = static_cast<float*>(sc.get((part_n + 32 * 21) * sizeof(float) + 64 * (kH8K + kH8Rank)));
    if (part == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    float *xs = part + part_n, *us = xs + 32 * 4, *dots = us + 32;
    uint8_t* xc = reinterpret_cast<uint8_t*>(dots + 32 * 16);
    uint8_t* uc = xc + 64 * kH8K;
    const auto scales = [](const uint8_t* w, long long n, long long k, long long row0) {
        return reinterpret_cast<const uint16_t*>(w + (n * k + 255) / 256 * 256) + row0;
    };
    (a8 ? h8_pre_kernel<true> : h8_pre_kernel<false>)<<<dim3(t, kH8S), 256>>>(r, norm, injw == nullptr ? nullptr : injw + 2 * irow0 * kH8K, irows, y, injp, ld, col, xc,
                               xs, inv, dots, eps);
    const dim3 dg(kH8Slices, kH8Rank / (16 * kH8DownWarps));
    const uint8_t* dw = down + drow0 * kH8K;
    const uint16_t* ds = scales(down, dn, kH8K, drow0);
    const uint8_t* uw = up + urow0 * kH8Rank;
    const uint16_t* uws = scales(up, un, kH8Rank, urow0);
#define VELOX_H8(NT, A8)                                                                    \
    h8_down_kernel<NT, A8><<<dg, kH8DownWarps * VELOX_WARP>>>(xc, dw, part, t);            \
    h8_lat_kernel<NT, A8><<<t, kH8Rank>>>(part, xs, ds, dots, inj, irows, uc, us);          \
    h8_up_kernel<NT, A8><<<kH8Dim / 16, kH8S * VELOX_WARP>>>(r, norm, inv, uc, us, uw, uws, h, t)
#define VELOX_H8_NT(NT) \
    if (a8) { VELOX_H8(NT, true); } \
    else { VELOX_H8(NT, false); }
    if (nt == 1) { VELOX_H8_NT(1) }
    else if (nt == 2) { VELOX_H8_NT(2) }
    else { VELOX_H8_NT(4) }
#undef VELOX_H8_NT
#undef VELOX_H8
    return velox_launch_status();
}
