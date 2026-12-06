// RTX 5090 hyper-connection layer boundary for up to 16 tokens: hc_lo (with the previous block's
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
// The three kernels chain with programmatic dependent launch (as NInfer's HC mix does): down
// triggers its dependents as it starts, so finish's CTAs are resident early and load what down does
// not write (residual, block output, gate logits, gains, down row scales) before
// griddepcontrol.wait; finish waits, then triggers mix_up, which loads its up weights before its
// own wait. Each kernel waits before it triggers (a trigger first let a captured graph read stale
// data in the MoE chain). Down itself launches without PDL (its predecessor may be a copy node).
// VELOX_HC_NO_PDL launches all three plainly (A/B; results are identical either way).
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
#include <stdint.h>
#include <stdlib.h>

#include <utility>

#include "velox_common.cuh"

namespace {

constexpr int kH5Slice = 256;    // K columns per down CTA
constexpr int kH5Rows = 64;      // down rows per CTA (4 row groups x 16)
constexpr int kH5Threads = 256;  // 8 warps: each row group's K in two halves
constexpr int kH5MaxInj = 16;
constexpr int kH5Tok = 16;       // partial rows hold 16 tokens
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

// Programmatic dependent launch: wait for the predecessor grid (a no-op without PDL), then let the
// successor's CTAs start.
__device__ __forceinline__ void h5_pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void h5_pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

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

// part: [slices][prow][16] (down rows 0..dpad, inject rows after); ss: [slices][16].
// Staging is per warp and token (lane l holds columns 8 l .. 8 l + 7 of the slice), so the
// token's scale, sum of squares and inject dots need warp reductions only: one CTA barrier, before
// the MMA reads the fragments. Warps w and w + 4 take the two K halves of row group w (two warps
// per sub-partition hide the conversions and MMAs of each other); the second adds its sums
// through shared memory.
template <int NT>
__global__ void __launch_bounds__(kH5Threads)
hc5_down_kernel(const float* __restrict__ r, const float* __restrict__ norm, const uint8_t* __restrict__ down,
                long long drow0, int drows, const uint8_t* __restrict__ injw, long long irow0, int irows,
                const float* __restrict__ y, const float* __restrict__ injp, int ld, int col,
                float* __restrict__ part, float* __restrict__ ss, int t, int streams, int dim, int prow, int dpad) {
    constexpr int WARPS = kH5Threads / VELOX_WARP, TPW = NT * 8 / WARPS;  // tokens per warp
    __shared__ uint4 frag[NT][16][32];
    __shared__ float scl[NT * 8];
    const int sl = blockIdx.x, tile = blockIdx.y;
    const int k = streams * dim, c0 = sl * kH5Slice, s = c0 / dim, cs = c0 - s * dim;
    const int tid = threadIdx.x, warp = tid / VELOX_WARP, lane = tid % VELOX_WARP, g = lane / 4, q = lane % 4;
    const bool is_inj = tile * kH5Rows >= dpad;
    float* out = part + static_cast<size_t>(sl) * prow * kH5Tok;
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
    // Launched without PDL, so the wait returns at once; finish may start now (it waits for this
    // grid before it reads the partials).
    h5_pdl_wait();
    h5_pdl_trigger();
    // This warp's tokens: residual, block output, gate logit, gains, all requested at once.
    const int cl = 8 * lane;
    float4 x[TPW][2], yv[TPW][2];
    float wl[TPW];
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(norm + c0 + cl));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(norm + c0 + cl + 4));
#pragma unroll
    for (int i = 0; i < TPW; ++i) {
        const int tok = warp + WARPS * i;
        const bool ok = tok < t, comb = ok && y != nullptr;
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4* rp = reinterpret_cast<const float4*>(r + static_cast<size_t>(tok) * k + c0 + cl);
        const float4* yp = reinterpret_cast<const float4*>(y + static_cast<size_t>(tok) * dim + cs + cl);
        x[i][0] = ok ? __ldg(rp) : z, x[i][1] = ok ? __ldg(rp + 1) : z;
        yv[i][0] = comb ? __ldg(yp) : z, yv[i][1] = comb ? __ldg(yp + 1) : z;
        wl[i] = comb ? __ldg(injp + static_cast<size_t>(tok) * ld + col + s) : 0.0f;
    }
    // Inject rows' weights (inject tile): rows ir < irows, the lane's 8 columns.
    uint4 iw[kH5MaxInj];
    if (is_inj) {
#pragma unroll
        for (int ir = 0; ir < kH5MaxInj; ++ir)
            iw[ir] = ir < irows ? __ldg(reinterpret_cast<const uint4*>(injw + 2 * ((irow0 + ir) * k + c0 + cl)))
                                : make_uint4(0u, 0u, 0u, 0u);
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
            if (lane == 0 && tok < t) ss[sl * kH5Tok + tok] = sq;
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
                if (lane == 0) out[(dpad + ir) * kH5Tok + tok] = d;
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
        *reinterpret_cast<float2*>(out + lr * kH5Tok + tok) =
            make_float2((acc[nt][0] + o.x) * u0, (acc[nt][1] + o.y) * u1);
        *reinterpret_cast<float2*>(out + (lr + 8) * kH5Tok + tok) =
            make_float2((acc[nt][2] + o.z) * u0, (acc[nt][3] + o.w) * u1);
    }
}

__global__ void __launch_bounds__(256)
hc5_finish_kernel(float* __restrict__ r, const float* __restrict__ norm, const uint8_t* __restrict__ down,
                  long long dn, long long drow0, int drows, int irows, const float* __restrict__ y,
                  const float* __restrict__ injp, int ld, int col, const float* __restrict__ part,
                  const float* __restrict__ ss, float* __restrict__ xn, float* __restrict__ lo, float* __restrict__ inj,
                  int t, int streams, int dim, float eps, int prow, int dpad) {
    __shared__ float inv[kH5Tok * 16];
    const int k = streams * dim, per = dim / kH5Slice, slices = streams * per;
    const int nthreads = gridDim.x * blockDim.x, gtid = blockIdx.x * blockDim.x + threadIdx.x;
    // This thread's first residual float4 (usually its only one), requested before anything waits.
    const int n4 = t * k / 4;
    float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), y0 = r0, g0 = r0;
    float w0 = 0.0f;
    if (gtid < n4) {
        const int tok = gtid / (k / 4), c = 4 * (gtid % (k / 4)), s = c / dim;
        r0 = reinterpret_cast<const float4*>(r)[gtid];
        g0 = __ldg(reinterpret_cast<const float4*>(norm + c));
        if (y != nullptr) {
            y0 = *reinterpret_cast<const float4*>(y + static_cast<size_t>(tok) * dim + c - s * dim);
            w0 = injp[static_cast<size_t>(tok) * ld + col + s];
        }
    }
    // A warp per row (CTA-major, so the rows spread over the CTAs): lane p holds slice p's
    // partials for all 16 tokens (64 contiguous bytes).
    const int warps = blockDim.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const int rr = blockIdx.x + gridDim.x * (threadIdx.x / VELOX_WARP);
    const bool row_ok = rr < drows + irows;
    float4 pv[kH5Tok / 4];
    const float rsc = row_ok && rr < drows ? h5_row_scale(down, dn, k, drow0 + rr) : 0.0f;
    // Everything above predates the down kernel; the partials and sums are its output.
    h5_pdl_wait();
    h5_pdl_trigger();
    if (row_ok) {
        const int pr = rr < drows ? rr : dpad + rr - drows;
#pragma unroll
        for (int i = 0; i < kH5Tok / 4; ++i)
            pv[i] = lane < slices
                        ? __ldcg(reinterpret_cast<const float4*>(part + (static_cast<size_t>(lane) * prow + pr) * kH5Tok) + i)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    (void)warps;
    for (int x = threadIdx.x; x < kH5Tok * 16; x += blockDim.x) inv[x] = 0.0f;
    __syncthreads();
    for (int x = threadIdx.x; x < t * streams; x += blockDim.x) {
        const int tok = x / streams, s = x % streams;
        float sv[kH5MaxSlices];
#pragma unroll
        for (int p = 0; p < kH5MaxSlices; ++p) sv[p] = p < per ? __ldcg(ss + (s * per + p) * kH5Tok + tok) : 0.0f;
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
        // Branch-free over all 16 tokens (past t the partials are zero padding), so the 16
        // shuffle trees interleave.
        float v[kH5Tok];
#pragma unroll
        for (int tok = 0; tok < kH5Tok; ++tok) v[tok] = lane < slices ? pf[tok] * inv[tok * 16 + s] : 0.0f;
#pragma unroll
        for (int o = VELOX_WARP / 2; o > 0; o >>= 1)
#pragma unroll
            for (int tok = 0; tok < kH5Tok; ++tok) v[tok] += __shfl_xor_sync(0xffffffffu, v[tok], o);
        float mine = 0.0f;
#pragma unroll
        for (int tok = 0; tok < kH5Tok; ++tok) mine = lane == tok ? v[tok] : mine;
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
// the gate rows s * dim + d0 + 0..15 (the second adds its sums through shared memory).
template <int NT>
__global__ void __launch_bounds__(512)
hc5_mix_up_kernel(const float* __restrict__ xn, const float* __restrict__ lo, const uint8_t* __restrict__ up,
                  long long un, long long urow0, int rank, float* __restrict__ h, int t, int streams, int dim) {
    __shared__ uint4 frag[NT][16][32];
    __shared__ float term[8][kH5Tok * 16];
    const int d0 = blockIdx.x * 16, k = streams * dim;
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
    // xn and lo are finish's output.
    h5_pdl_wait();
    // The xn values this lane's gates multiply, requested now.
    float xv[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int tok = nt * 8 + 2 * q + (e & 1), c = g + 8 * (e >> 1);
            xv[nt][e] = tok < t && half == 0 ? __ldg(xn + static_cast<size_t>(tok) * k + static_cast<size_t>(s) * dim + d0 + c) : 0.0f;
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
            a[i][0] = ok ? __ldg(lp) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            a[i][1] = ok ? __ldg(lp + 1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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

bool h5_pdl() {
    static const bool off = getenv("VELOX_HC_NO_PDL") != nullptr;
    return !off;
}

// Launches `kernel` on the per-thread stream, as a programmatic dependent of its predecessor when
// `pdl` (the kernel waits in-kernel before it reads the predecessor's outputs).
template <class... P, class... A>
cudaError_t h5_launch(void (*kernel)(P...), dim3 grid, unsigned threads, bool pdl, A&&... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.stream = cudaStreamPerThread;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<A>(args)...);
}

}  // namespace

// hc_lo: down FP8-row (format 2) rows drow0.., inject bf16 (injw may be null); y null = no
// combine. t <= 16, dim % 256 == 0, streams * dim <= 8192, irows <= 16. VELOX_ERR_UNSUPPORTED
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
    if (t <= 8)
        hc5_down_kernel<1><<<grid, kH5Threads>>>(r, norm, down, drow0, drows, injw, irow0, irows, y, injp, ld, col,
                                                 part, ss, t, streams, dim, prow, dpad);
    else
        hc5_down_kernel<2><<<grid, kH5Threads>>>(r, norm, down, drow0, drows, injw, irow0, irows, y, injp, ld, col,
                                                 part, ss, t, streams, dim, prow, dpad);
    if (cudaError_t e = h5_launch(hc5_finish_kernel, dim3(kH5FinishCtas), 256, h5_pdl(), r, norm, down, dn, drow0,
                                  drows, irows, y, injp, ld, col, static_cast<const float*>(part),
                                  static_cast<const float*>(ss), xn, lo, inj, t, streams, dim, eps, prow, dpad))
        return static_cast<int>(e);
    return velox_launch_status();
}

// hc_mix_up: up FP8-row rows urow0 .. urow0 + streams * dim of [un, rank]. t <= 16, rank % 64 == 0
// and <= 256, 4 <= streams <= 8, dim % 16 == 0.
extern "C" int velox_5090_hc_mix_up(const float* xn, const float* lo, const uint8_t* up, long long un,
                                    long long urow0, int rank, float* h, int t, int streams, int dim) {
    if (t < 1 || t > kH5Tok || streams < 4 || streams > 8 || dim % 16 != 0 || rank % 64 != 0 || rank > 256)
        return VELOX_ERR_UNSUPPORTED;
    auto kernel = t <= 8 ? hc5_mix_up_kernel<1> : hc5_mix_up_kernel<2>;
    if (cudaError_t e = h5_launch(kernel, dim3(dim / 16), 2 * streams * VELOX_WARP, h5_pdl(), xn, lo, up, un, urow0, rank,
                                  h, t, streams, dim))
        return static_cast<int>(e);
    return velox_launch_status();
}
