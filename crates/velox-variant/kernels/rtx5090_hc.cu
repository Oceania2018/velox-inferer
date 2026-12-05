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
// hc5_down (grid: 256-column K slices x 64-row tiles, plus one inject tile): stages the slice's
//   combined residual (r + y * 2 sigmoid(inject_prev)), writes the slice's sums of squares (tile
//   0) and each row's partial dot products for every token.
// hc5_finish: per stream inverse norms; lo = silu(scale * sum_s inv_s * dot_s), inj likewise
//   without scale; then r (combined) and xn = (r * inv) * gain, each element by one thread. It is
//   a separate kernel so the in-place residual write cannot race the slices' reads.
// hc5_mix_up (grid: 16 columns of every stream): gate rows from lo (MMA), then h as hc_mix forms
//   it, the streams summed in order.
//
// Fragments: lane (g = lane / 4, q = lane % 4) of an m16n8k16 holds A rows g and g + 8 at k
// 2q, 2q + 1, 2q + 8, 2q + 9. Inside a product the order of k is free, so k step 4 j + i of a
// 256-wide slice maps those four k to bytes 64 j + 16 q + 4 i + 0..3: one uint4 per (row, j)
// covers a lane's codes, and the activations' B fragments follow the same order.
#include <cuda_fp16.h>
#include <stdint.h>

#include "velox_common.cuh"

namespace {

constexpr int kH5Slice = 256;    // K columns per down CTA
constexpr int kH5Rows = 64;      // down rows per CTA (4 warps x 16)
constexpr int kH5Threads = 128;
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

// A fragment registers of k step 4 j + i from the two rows' uint4 of byte group j.
// acc gets the hi terms, acc2 the lo terms (two independent MMA chains); the caller adds them.
__device__ __forceinline__ void h5_mma_slice(float (&acc)[4], float (&acc2)[4], const uint4 (&w0)[4],
                                             const uint4 (&w1)[4], const uint4 (*frag)[32], int lane,
                                             int ksteps) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (4 * j >= ksteps) break;
        const uint32_t x0[4] = {w0[j].x, w0[j].y, w0[j].z, w0[j].w};
        const uint32_t x1[4] = {w1[j].x, w1[j].y, w1[j].z, w1[j].w};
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
template <int NT>
__global__ void __launch_bounds__(kH5Threads)
hc5_down_kernel(const float* __restrict__ r, const float* __restrict__ norm, const uint8_t* __restrict__ down,
                long long drow0, int drows, const uint8_t* __restrict__ injw, long long irow0, int irows,
                const float* __restrict__ y, const float* __restrict__ injp, int ld, int col,
                float* __restrict__ part, float* __restrict__ ss, int t, int streams, int dim, int prow, int dpad) {
    __shared__ uint4 frag[NT][16][32];
    __shared__ float4 xs4[NT * 8 * kH5Slice / 4];
    float* xs = reinterpret_cast<float*>(xs4);  // [NT * 8][256]: the combined residual
    const int sl = blockIdx.x, tile = blockIdx.y;
    const int k = streams * dim, c0 = sl * kH5Slice, s = c0 / dim, cs = c0 - s * dim;
    const int tid = threadIdx.x, warp = tid / VELOX_WARP, lane = tid % VELOX_WARP, g = lane / 4, q = lane % 4;
    const bool is_inj = tile * kH5Rows >= dpad;
    // This warp's weights before anything waits.
    uint4 w0[4], w1[4];
    const int lr = tile * kH5Rows + warp * 16 + g;
    if (!is_inj) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w0[j] = lr < drows ? __ldg(reinterpret_cast<const uint4*>(down + (drow0 + lr) * k + c0 + 64 * j + 16 * q))
                               : make_uint4(0u, 0u, 0u, 0u);
            w1[j] = lr + 8 < drows
                        ? __ldg(reinterpret_cast<const uint4*>(down + (drow0 + lr + 8) * k + c0 + 64 * j + 16 * q))
                        : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    // Stage the slice: combined residual (f32) and the down product's activation fragments.
    constexpr int QUADS = NT * 8 * kH5Slice / 4, PER = QUADS / kH5Threads;
    float4 x[PER], yv[PER], gv[PER];
    float wv[PER];
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int i = tid + p * kH5Threads, tok = i / 64, p0 = 4 * (i % 64);
        const bool ok = tok < t;
        x[p] = ok ? __ldg(reinterpret_cast<const float4*>(r + static_cast<size_t>(tok) * k + c0 + p0))
                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        yv[p] = ok && y != nullptr ? __ldg(reinterpret_cast<const float4*>(y + static_cast<size_t>(tok) * dim + cs + p0))
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        wv[p] = ok && y != nullptr ? __ldg(injp + static_cast<size_t>(tok) * ld + col + s) : 0.0f;
        gv[p] = __ldg(reinterpret_cast<const float4*>(norm + c0 + p0));
    }
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int i = tid + p * kH5Threads, tok = i / 64, p0 = 4 * (i % 64);
        float4 v = x[p];
        if (y != nullptr) {
            const float w = 2.0f * h5_sigmoid(wv[p]);
            v.x = fmaf(yv[p].x, w, v.x), v.y = fmaf(yv[p].y, w, v.y);
            v.z = fmaf(yv[p].z, w, v.z), v.w = fmaf(yv[p].w, w, v.w);
        }
        xs4[i] = v;
        x[p] = make_float4(v.x * gv[p].x, v.y * gv[p].y, v.z * gv[p].z, v.w * gv[p].w);
    }
    __syncthreads();
    // Per token: the slice's sum of squares (tile 0 writes it) and the activations' scale.
    __shared__ float scl[NT * 8];
    for (int tok = warp; tok < NT * 8; tok += kH5Threads / VELOX_WARP) {
        float v = 0.0f, m = 0.0f;
#pragma unroll
        for (int c = 0; c < kH5Slice / VELOX_WARP; ++c) {
            const float e = xs[tok * kH5Slice + lane + c * VELOX_WARP];
            v = fmaf(e, e, v);
            m = fmaxf(m, fabsf(e * __ldg(norm + c0 + lane + c * VELOX_WARP)));
        }
        v = velox_warp_sum(v);
#pragma unroll
        for (int o = VELOX_WARP / 2; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) {
            if (tile == 0 && tok < t) ss[sl * kH5Tok + tok] = v;
            scl[tok] = h5_pow2_scale(m);
        }
    }
    __syncthreads();
    if (!is_inj) {
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int i = tid + p * kH5Threads, tok = i / 64, p0 = 4 * (i % 64);
            const float c = scl[tok];
            h5_put(frag, tok, p0, make_float4(x[p].x * c, x[p].y * c, x[p].z * c, x[p].w * c));
        }
        __syncthreads();
    }
    float* out = part + static_cast<size_t>(sl) * prow * kH5Tok;
    if (!is_inj) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, lo4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            h5_mma_slice(acc, lo4, w0, w1, frag[nt], lane, 16);
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[e] += lo4[e];
            const int tok = nt * 8 + 2 * q;
            const float u0 = 1.0f / scl[tok], u1 = 1.0f / scl[tok + 1];  // powers of two: exact
            *reinterpret_cast<float2*>(out + lr * kH5Tok + tok) = make_float2(acc[0] * u0, acc[1] * u1);
            *reinterpret_cast<float2*>(out + (lr + 8) * kH5Tok + tok) = make_float2(acc[2] * u0, acc[3] * u1);
        }
        return;
    }
    // Inject rows (bf16): a warp per row, 8 columns per lane, exact f32 (no prescale).
    for (int ir = warp; ir < irows; ir += kH5Threads / VELOX_WARP) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(injw + 2 * ((irow0 + ir) * k + c0 + 8 * lane)));
        const float4 g0 = __ldg(reinterpret_cast<const float4*>(norm + c0 + 8 * lane));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(norm + c0 + 8 * lane + 4));
        const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
        const float gg[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
        float wn[8];
#pragma unroll
        for (int e = 0; e < 8; ++e)
            wn[e] = __uint_as_float(e % 2 == 0 ? uw[e / 2] << 16 : uw[e / 2] & 0xffff0000u) * gg[e];
        for (int tok = 0; tok < t; ++tok) {
            const float4 a = xs4[(tok * kH5Slice + 8 * lane) / 4], b = xs4[(tok * kH5Slice + 8 * lane) / 4 + 1];
            float v = wn[0] * a.x + wn[1] * a.y + wn[2] * a.z + wn[3] * a.w;
            v += wn[4] * b.x + wn[5] * b.y + wn[6] * b.z + wn[7] * b.w;
            v = velox_warp_sum(v);
            if (lane == 0) out[(dpad + ir) * kH5Tok + tok] = v;
        }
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
    // Row items spread over the CTAs first (item = CTA + grid * thread), partials all in flight.
    const int items = (drows + irows) * t;
    const int item = blockIdx.x + gridDim.x * threadIdx.x;
    float pv[kH5MaxSlices], rsc = 0.0f;
    if (item < items) {
        const int tok = item % t, rr = item / t, pr = rr < drows ? rr : dpad + rr - drows;
#pragma unroll
        for (int p = 0; p < kH5MaxSlices; ++p)
            pv[p] = p < slices ? __ldcg(part + (static_cast<size_t>(p) * prow + pr) * kH5Tok + tok) : 0.0f;
        if (rr < drows) rsc = h5_row_scale(down, dn, k, drow0 + rr);
    }
    for (int x = threadIdx.x; x < t * streams; x += blockDim.x) {
        const int tok = x / streams, s = x % streams;
        float sv[kH5MaxSlices];
#pragma unroll
        for (int p = 0; p < kH5MaxSlices; ++p) sv[p] = p < per ? __ldcg(ss + (s * per + p) * kH5Tok + tok) : 0.0f;
        float v = 0.0f;
#pragma unroll
        for (int p = 0; p < kH5MaxSlices; ++p) v += sv[p];
        inv[x] = rsqrtf(v / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    if (item < items) {
        const int tok = item % t, rr = item / t;
        float v = 0.0f;
        for (int s = 0; s < streams; ++s) {
            float d = 0.0f;
#pragma unroll
            for (int p = 0; p < kH5MaxSlices; ++p)
                if (p >= s * per && p < (s + 1) * per) d += pv[p];
            v += d * inv[tok * streams + s];
        }
        if (rr < drows) {
            v *= rsc;
            lo[static_cast<size_t>(tok) * drows + rr] = v * h5_sigmoid(v);
        } else {
            inj[static_cast<size_t>(tok) * irows + rr - drows] = v;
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
        const float iv = inv[tok * streams + s];
        reinterpret_cast<float4*>(xn)[i] =
            make_float4(v.x * iv * gn.x, v.y * iv * gn.y, v.z * iv * gn.z, v.w * iv * gn.w);
    }
}

// One CTA per 16 columns d0.. of every stream; warp s computes the gate rows s * dim + d0 + 0..15.
template <int NT>
__global__ void __launch_bounds__(256)
hc5_mix_up_kernel(const float* __restrict__ xn, const float* __restrict__ lo, const uint8_t* __restrict__ up,
                  long long un, long long urow0, int rank, float* __restrict__ h, int t, int streams, int dim) {
    __shared__ uint4 frag[NT][16][32];
    __shared__ float term[8][kH5Tok * 16];
    const int d0 = blockIdx.x * 16, k = streams * dim;
    const int tid = threadIdx.x, s = tid / VELOX_WARP, lane = tid % VELOX_WARP, g = lane / 4, q = lane % 4;
    const long long row0 = urow0 + static_cast<long long>(s) * dim + d0 + g;
    uint4 w0[4], w1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const bool ok = 64 * j < rank;
        w0[j] = ok ? __ldg(reinterpret_cast<const uint4*>(up + row0 * rank + 64 * j + 16 * q))
                   : make_uint4(0u, 0u, 0u, 0u);
        w1[j] = ok ? __ldg(reinterpret_cast<const uint4*>(up + (row0 + 8) * rank + 64 * j + 16 * q))
                   : make_uint4(0u, 0u, 0u, 0u);
    }
    const float rs0 = h5_row_scale(up, un, rank, row0), rs1 = h5_row_scale(up, un, rank, row0 + 8);
    // The xn values this lane's gates multiply, requested now.
    float xv[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int tok = nt * 8 + 2 * q + (e & 1), c = g + 8 * (e >> 1);
            xv[nt][e] = tok < t ? __ldg(xn + static_cast<size_t>(tok) * k + static_cast<size_t>(s) * dim + d0 + c) : 0.0f;
        }
    // lo (all tokens, zero padded): loads batched, then each token's scale, then the fragments.
    __shared__ float4 los4[NT * 8 * 256 / 4];
    __shared__ float scl[NT * 8];
    const int quads = NT * 8 * rank / 4;
    constexpr int PER = NT * 8 * 256 / 4 / 128;  // blockDim >= 128 (streams >= 4) covers it
    {
        float4 a[PER];
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int i = tid + p * 128, tok = i / (rank / 4), p0 = 4 * (i % (rank / 4));
            a[p] = i < quads && tok < t && tid < 128
                       ? __ldg(reinterpret_cast<const float4*>(lo + static_cast<size_t>(tok) * rank + p0))
                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int i = tid + p * 128;
            if (i < quads && tid < 128) los4[i] = a[p];
        }
    }
    __syncthreads();
    for (int tok = s; tok < NT * 8; tok += streams) {
        float m = 0.0f;
        for (int c = lane; c < rank; c += VELOX_WARP) m = fmaxf(m, fabsf(reinterpret_cast<const float*>(los4)[tok * rank + c]));
#pragma unroll
        for (int o = VELOX_WARP / 2; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) scl[tok] = h5_pow2_scale(m);
    }
    __syncthreads();
    for (int i = tid; i < quads; i += blockDim.x) {
        const int tok = i / (rank / 4), p0 = 4 * (i % (rank / 4));
        const float4 a = los4[i];
        const float c = scl[tok];
        h5_put(frag, tok, p0, make_float4(a.x * c, a.y * c, a.z * c, a.w * c));
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, lo4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        h5_mma_slice(acc, lo4, w0, w1, frag[nt], lane, rank / 16);
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] += lo4[e];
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
// combine. t <= 16, dim % 256 == 0, streams * dim <= 8192, irows <= 16. VELOX_ERR_UNSUPPORTED
// otherwise.
extern "C" int velox_5090_hc_lo(float* r, const float* norm, const uint8_t* down, long long dn, long long drow0,
                                int drows, const uint8_t* injw, long long irow0, int irows, const float* y,
                                const float* injp, int ld, int col, float* xn, float* lo, float* inj, int t,
                                int streams, int dim, float eps) {
    if (t < 1 || t > kH5Tok || streams < 1 || streams * dim > kH5MaxSlices * kH5Slice || dim % kH5Slice != 0 ||
        drows < 1 ||
        irows < 0 || irows > kH5MaxInj || (irows > 0 && injw == nullptr) ||
        (drows + irows) * t > kH5FinishCtas * 256)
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
    hc5_finish_kernel<<<kH5FinishCtas, 256>>>(r, norm, down, dn, drow0, drows, irows, y, injp, ld, col, part, ss, xn, lo, inj,
                                   t, streams, dim, eps, prow, dpad);
    return velox_launch_status();
}

// hc_mix_up: up FP8-row rows urow0 .. urow0 + streams * dim of [un, rank]. t <= 16, rank % 64 == 0
// and <= 256, 4 <= streams <= 8, dim % 16 == 0.
extern "C" int velox_5090_hc_mix_up(const float* xn, const float* lo, const uint8_t* up, long long un,
                                    long long urow0, int rank, float* h, int t, int streams, int dim) {
    if (t < 1 || t > kH5Tok || streams < 4 || streams > 8 || dim % 16 != 0 || rank % 64 != 0 || rank > 256)
        return VELOX_ERR_UNSUPPORTED;
    if (t <= 8)
        hc5_mix_up_kernel<1><<<dim / 16, streams * VELOX_WARP>>>(xn, lo, up, un, urow0, rank, h, t, streams, dim);
    else
        hc5_mix_up_kernel<2><<<dim / 16, streams * VELOX_WARP>>>(xn, lo, up, un, urow0, rank, h, t, streams, dim);
    return velox_launch_status();
}
