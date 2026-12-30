// RTX 5060 Ti chunked Gated DeltaNet at prefill widths on bf16 tensor cores: ninfer's mixed
// precision. The state S [v_dim, DK] of a head stays f32 in registers as mma accumulators; the four
// products of every 16-token chunk
//   Y = S [q | k]^T,   D^T = R^T T^T,   o^T = gamma y + D^T P^T,   S = gamma_last S + (D^T diag(w)) K
// run on mma.m16n8k16 with bf16 operands and f32 accumulation. The accumulator fragments of one
// product repack register-locally into the A operand of the next (the C layout's rows g / g + 8 at
// columns 2t, 2t + 1 are the A layout's k pairs), so only the chunk's inputs go through shared
// memory. The math is main's chunked kernel (see portable_model.cu: D = T R with T = (I + A)^-1
// from a prepare pass); the prepare pass here is that one, also emitting the normalized q/k as
// bf16 per key head. Main's exact f32 kernels serve decode widths and recorded steps.
//
// Qwen3.8 (48 heads, 128 x 128), 1024 tokens: 657 us exact f32 -> see kernels.rs.
#include <type_traits>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdlib.h>

#include "velox_common.cuh"

namespace {

constexpr int C = 16;       // tokens per chunk
constexpr int kThreads = 128;  // the prepare pass; the recurrence runs VT / 16 warps per block
// Per (head, chunk), in floats: T and P as bf16 [C][C] each (the recurrences' mma operands, rounded
// once here as they would round them), then gamma, decay_last, beta (f32).
constexpr int kPrep = C * C + 3 * C;
__device__ __forceinline__ __nv_bfloat16* prep_t(float* out) { return reinterpret_cast<__nv_bfloat16*>(out); }
__device__ __forceinline__ const __nv_bfloat16* prep_t(const float* out) {
    return reinterpret_cast<const __nv_bfloat16*>(out);
}

__device__ __forceinline__ uint32_t bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// An activation as f32: the f32 path's value, or a bf16 projection widened.
__device__ __forceinline__ float ldx(const float* p) { return *p; }
__device__ __forceinline__ float ldx(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ void stx(float* p, float a, float b) { *reinterpret_cast<float2*>(p) = make_float2(a, b); }
__device__ __forceinline__ void stx(__nv_bfloat16* p, float a, float b) {
    *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(a, b);
}
__device__ __forceinline__ void stx1(float* p, float a) { *p = a; }
__device__ __forceinline__ void stx1(__nv_bfloat16* p, float a) { *p = __float2bfloat16_rn(a); }

__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Four 8x8 b16 tiles, transposed: from a row-major [k][n] tile at `p` (this lane's row address),
// the B fragments (b0, b1) of n-tiles n0 and n0 + 8.
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const __nv_bfloat16* p) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

// The C fragment (rows g / g + 8, columns 2t, 2t + 1) of two adjacent n-tiles as the A fragment
// of a 16-wide k step, optionally scaled per column.
__device__ __forceinline__ void frag_a(uint32_t (&a)[4], const float (&c0)[4], const float (&c1)[4]) {
    a[0] = bf16x2(c0[0], c0[1]);
    a[1] = bf16x2(c0[2], c0[3]);
    a[2] = bf16x2(c1[0], c1[1]);
    a[3] = bf16x2(c1[2], c1[3]);
}

// The width-4 causal convolution + SiLU of raw qkv row `t`, channel `c`, as conv1d_silu_kernel
// forms it (main's portable_model.cu: the same products, sum order and SiLU, so the same float):
// rows before the call's first come from the rolling state [3, width].
struct ConvIn {
    const float* w;      // [4, width]
    const float* state;  // [3, width]
};
template <class T>
__device__ __forceinline__ float conv_silu_at(const T* __restrict__ x, ConvIn cv, size_t width, int t, int c) {
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int s = t - 3 + j;
        const float in =
            s >= 0 ? ldx(x + static_cast<size_t>(s) * width + c) : cv.state[static_cast<size_t>(t + j) * width + c];
        acc += cv.w[static_cast<size_t>(j) * width + c] * in;
    }
    return acc / (1.0f + expf(-acc));
}

// conv_silu_at for channels c .. c + 3 (c a multiple of 4) of bf16 rows, one load per row and per
// weight row instead of four: the same floats. x on 8 bytes, the weights and the state on 16.
__device__ __forceinline__ void conv_silu4(float (&out)[4], const __nv_bfloat16* __restrict__ x, ConvIn cv, size_t width,
                                           int t, int c) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int s = t - 3 + j;
        float4 in;
        if (s >= 0) {
            const uint2 v = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(s) * width + c);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            in = make_float4(a.x, a.y, b.x, b.y);
        } else {
            in = *reinterpret_cast<const float4*>(cv.state + static_cast<size_t>(t + j) * width + c);
        }
        const float4 w = __ldg(reinterpret_cast<const float4*>(cv.w + static_cast<size_t>(j) * width + c));
        acc[0] += w.x * in.x, acc[1] += w.y * in.y, acc[2] += w.z * in.z, acc[3] += w.w * in.w;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) out[e] = acc[e] / (1.0f + expf(-acc[e]));
}

// One block per (value head, chunk): L2-normalized q/k of the chunk (also stored as bf16 per key
// head for the recurrence), gates and their scan, A[r][s] = beta_r exp(G_r - G_s) k_r.k_s (s < r),
// P[r][s] = exp(G_r - G_s) q_r.k_s (s <= r), and T = (I + A)^-1 by forward substitution.
// CONV: qkv holds the raw projections and every q / k value is convolved as it is read.
template <int DK, bool CONV>
__global__ void __launch_bounds__(kThreads)
    gdn_prepare_kernel(const float* __restrict__ qkv, const float* __restrict__ ab, const float* __restrict__ a_log,
                       const float* __restrict__ dt_bias, float* __restrict__ prep, __nv_bfloat16* __restrict__ qk16,
                       int tokens, int k_heads, int v_heads, int v_dim, ConvIn cv) {
    constexpr int KS = DK + 4, AS = C + 4;
    __shared__ __align__(16) float ks[C * KS], qs[C * KS];
    __shared__ __align__(16) float at[C * AS];  // A transposed: at[s][r] = A[r][s]
    __shared__ float gs[C], betas[C];
    const int h = blockIdx.x, ci = blockIdx.y, t0 = ci * C, tid = threadIdx.x;
    const int lane = tid % VELOX_WARP, warp = tid / VELOX_WARP;
    const int hv = v_heads / k_heads, kh = h / hv;
    const int n = tokens - t0 < C ? tokens - t0 : C;
    const size_t width = static_cast<size_t>(2 * k_heads * DK + v_heads * v_dim);
    float* out = prep + (static_cast<size_t>(h) * gridDim.y + ci) * kPrep;

    // Rows: 8 threads per chunk row, each 4-wide pieces at dc * 4 + 32 j.
    {
        constexpr int NJ = DK / 32;
        const int r = tid / 8, dc = tid % 8;
        float q[NJ][4], k[NJ][4], qq = 0.0f, kk = 0.0f;
        const float* row = qkv + static_cast<size_t>(t0 + r) * width;
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int qc = kh * DK + dc * 4 + 32 * j + e, kc = (k_heads + kh) * DK + dc * 4 + 32 * j + e;
                if (CONV) {
                    q[j][e] = r < n ? conv_silu_at(qkv, cv, width, t0 + r, qc) : 0.0f;
                    k[j][e] = r < n ? conv_silu_at(qkv, cv, width, t0 + r, kc) : 0.0f;
                } else {
                    q[j][e] = r < n ? row[qc] : 0.0f;
                    k[j][e] = r < n ? row[kc] : 0.0f;
                }
                qq += q[j][e] * q[j][e];
                kk += k[j][e] * k[j][e];
            }
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            qq += __shfl_xor_sync(0xffffffffu, qq, o);
            kk += __shfl_xor_sync(0xffffffffu, kk, o);
        }
        const float qn = rsqrtf(qq + 1e-6f), kn = rsqrtf(kk + 1e-6f);
        // The key head's first value head writes the bf16 copies (padded rows: zeros).
        __nv_bfloat16* q16 = h % hv == 0 ? qk16 + (static_cast<size_t>(kh) * gridDim.y + ci) * 2 * C * DK : nullptr;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const float4 qv = make_float4(q[j][0] * qn, q[j][1] * qn, q[j][2] * qn, q[j][3] * qn);
            const float4 kv = make_float4(k[j][0] * kn, k[j][1] * kn, k[j][2] * kn, k[j][3] * kn);
            *reinterpret_cast<float4*>(&qs[r * KS + dc * 4 + 32 * j]) = qv;
            *reinterpret_cast<float4*>(&ks[r * KS + dc * 4 + 32 * j]) = kv;
            if (q16 != nullptr) {
                *reinterpret_cast<uint2*>(q16 + r * DK + dc * 4 + 32 * j) = make_uint2(bf16x2(qv.x, qv.y), bf16x2(qv.z, qv.w));
                *reinterpret_cast<uint2*>(q16 + C * DK + r * DK + dc * 4 + 32 * j) =
                    make_uint2(bf16x2(kv.x, kv.y), bf16x2(kv.z, kv.w));
            }
        }
    }
    // Gates (padded rows: g = 0, beta = 0, so they change nothing) and their in-chunk scan.
    if (warp == 0) {
        float g = 0.0f, beta = 0.0f;
        if (lane < n) {
            const float* abr = ab + static_cast<size_t>(t0 + lane) * 2 * v_heads;
            const float a = abr[h] + dt_bias[h];
            g = -expf(a_log[h]) * (a > 20.0f ? a : log1pf(expf(a)));
            beta = 1.0f / (1.0f + expf(-abr[v_heads + h]));
        }
#pragma unroll
        for (int o = 1; o < VELOX_WARP; o <<= 1) {
            const float u = __shfl_up_sync(0xffffffffu, g, o);
            if (lane >= o) g += u;
        }
        const float last = __shfl_sync(0xffffffffu, g, C - 1);
        if (lane < C) {
            gs[lane] = g;
            betas[lane] = beta;
            out[C * C + lane] = expf(g);
            out[C * C + C + lane] = expf(last - g);
            out[C * C + 2 * C + lane] = beta;
        }
    }
    __syncthreads();

    // A and P: one (r, s) pair per thread and step.
    for (int idx = tid; idx < C * C; idx += kThreads) {
        const int r = idx / C, c = idx % C;
        float kk = 0.0f, qk = 0.0f;
        if (c <= r) {
#pragma unroll 8
            for (int d = 0; d < DK; d += 4) {
                const float4 kc = *reinterpret_cast<const float4*>(&ks[c * KS + d]);
                const float4 kr = *reinterpret_cast<const float4*>(&ks[r * KS + d]);
                const float4 qr = *reinterpret_cast<const float4*>(&qs[r * KS + d]);
                kk += kc.x * kr.x + kc.y * kr.y + kc.z * kr.z + kc.w * kr.w;
                qk += kc.x * qr.x + kc.y * qr.y + kc.z * qr.z + kc.w * qr.w;
            }
        }
        const float dec = c <= r ? expf(gs[r] - gs[c]) : 0.0f;
        at[c * AS + r] = c < r ? betas[r] * dec * kk : 0.0f;
        prep_t(out)[C * C + r * C + c] = __float2bfloat16_rn(dec * qk);
    }
    __syncthreads();

    // T = (I + A)^-1; lane j owns column j.
    if (warp == 0) {
        float tc[C];
#pragma unroll
        for (int r = 0; r < C; ++r) tc[r] = r == lane ? 1.0f : 0.0f;
#pragma unroll
        for (int c = 0; c < C - 1; ++c) {
#pragma unroll
            for (int r = (c + 1) & ~3; r < C; r += 4) {
                const float4 a4 = *reinterpret_cast<const float4*>(&at[c * AS + r]);
                tc[r] -= a4.x * tc[c];
                tc[r + 1] -= a4.y * tc[c];
                tc[r + 2] -= a4.z * tc[c];
                tc[r + 3] -= a4.w * tc[c];
            }
        }
#pragma unroll
        for (int r = 0; r < C; ++r)
            if (lane < C) prep_t(out)[r * C + lane] = __float2bfloat16_rn(tc[r]);
    }
}

// gdn_prepare_kernel for the HV value heads of one key head at once: the q / k rows (conv, norm,
// bf16 copies) and the dot products k_r.k_s, q_r.k_s are formed once and shared, the gates, A, P
// and T per value head (warp j: head j). Every value is the same expression on the same operands
// as gdn_prepare_kernel forms it: bit-identical, with the per-key-head work done once.
template <int DK, bool CONV, int HV, class T = float>
__global__ void __launch_bounds__(kThreads)
    gdn_prepare_kh_kernel(const T* __restrict__ qkv, const float* __restrict__ ab, const float* __restrict__ a_log,
                          const float* __restrict__ dt_bias, float* __restrict__ prep, __nv_bfloat16* __restrict__ qk16,
                          int tokens, int k_heads, int v_heads, int v_dim, ConvIn cv) {
    static_assert(HV >= 1 && HV <= kThreads / VELOX_WARP, "a warp per value head");
    constexpr int KS = DK + 4, AS = C + 4, DS = C + 1;
    __shared__ __align__(16) float ks[C * KS], qs[C * KS];
    __shared__ __align__(16) float at[HV][C * AS];
    __shared__ float kkm[C * DS], qkm[C * DS];
    __shared__ float gs[HV][C], betas[HV][C];
    const int kh = blockIdx.x, ci = blockIdx.y, t0 = ci * C, tid = threadIdx.x;
    const int lane = tid % VELOX_WARP, warp = tid / VELOX_WARP;
    const int n = tokens - t0 < C ? tokens - t0 : C;
    const size_t width = static_cast<size_t>(2 * k_heads * DK + v_heads * v_dim);
    {
        constexpr int NJ = DK / 32;
        const int r = tid / 8, dc = tid % 8;
        float q[NJ][4], k[NJ][4], qq = 0.0f, kk = 0.0f;
        const T* row = qkv + static_cast<size_t>(t0 + r) * width;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            constexpr bool wide = CONV && sizeof(T) == 2;
            if constexpr (wide) {
#pragma unroll
                for (int e = 0; e < 4; ++e) q[j][e] = k[j][e] = 0.0f;
                if (r < n) {
                    conv_silu4(q[j], qkv, cv, width, t0 + r, kh * DK + dc * 4 + 32 * j);
                    conv_silu4(k[j], qkv, cv, width, t0 + r, (k_heads + kh) * DK + dc * 4 + 32 * j);
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int qc = kh * DK + dc * 4 + 32 * j + e, kc = (k_heads + kh) * DK + dc * 4 + 32 * j + e;
                if (wide) {
                    // read above
                } else if (CONV) {
                    q[j][e] = r < n ? conv_silu_at(qkv, cv, width, t0 + r, qc) : 0.0f;
                    k[j][e] = r < n ? conv_silu_at(qkv, cv, width, t0 + r, kc) : 0.0f;
                } else {
                    q[j][e] = r < n ? ldx(row + qc) : 0.0f;
                    k[j][e] = r < n ? ldx(row + kc) : 0.0f;
                }
                qq += q[j][e] * q[j][e];
                kk += k[j][e] * k[j][e];
            }
        }
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            qq += __shfl_xor_sync(0xffffffffu, qq, o);
            kk += __shfl_xor_sync(0xffffffffu, kk, o);
        }
        const float qn = rsqrtf(qq + 1e-6f), kn = rsqrtf(kk + 1e-6f);
        __nv_bfloat16* q16 = qk16 + (static_cast<size_t>(kh) * gridDim.y + ci) * 2 * C * DK;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const float4 qv = make_float4(q[j][0] * qn, q[j][1] * qn, q[j][2] * qn, q[j][3] * qn);
            const float4 kv = make_float4(k[j][0] * kn, k[j][1] * kn, k[j][2] * kn, k[j][3] * kn);
            *reinterpret_cast<float4*>(&qs[r * KS + dc * 4 + 32 * j]) = qv;
            *reinterpret_cast<float4*>(&ks[r * KS + dc * 4 + 32 * j]) = kv;
            *reinterpret_cast<uint2*>(q16 + r * DK + dc * 4 + 32 * j) = make_uint2(bf16x2(qv.x, qv.y), bf16x2(qv.z, qv.w));
            *reinterpret_cast<uint2*>(q16 + C * DK + r * DK + dc * 4 + 32 * j) =
                make_uint2(bf16x2(kv.x, kv.y), bf16x2(kv.z, kv.w));
        }
    }
    // Gates of value head kh * HV + warp.
    if (warp < HV) {
        const int h = kh * HV + warp;
        float* out = prep + (static_cast<size_t>(h) * gridDim.y + ci) * kPrep;
        float g = 0.0f, beta = 0.0f;
        if (lane < n) {
            const float* abr = ab + static_cast<size_t>(t0 + lane) * 2 * v_heads;
            const float a = abr[h] + dt_bias[h];
            g = -expf(a_log[h]) * (a > 20.0f ? a : log1pf(expf(a)));
            beta = 1.0f / (1.0f + expf(-abr[v_heads + h]));
        }
#pragma unroll
        for (int o = 1; o < VELOX_WARP; o <<= 1) {
            const float u = __shfl_up_sync(0xffffffffu, g, o);
            if (lane >= o) g += u;
        }
        const float last = __shfl_sync(0xffffffffu, g, C - 1);
        if (lane < C) {
            gs[warp][lane] = g;
            betas[warp][lane] = beta;
            out[C * C + lane] = expf(g);
            out[C * C + C + lane] = expf(last - g);
            out[C * C + 2 * C + lane] = beta;
        }
    }
    __syncthreads();
    // The dot products, once per key head.
    for (int idx = tid; idx < C * C; idx += kThreads) {
        const int r = idx / C, c = idx % C;
        float kk = 0.0f, qk = 0.0f;
        if (c <= r) {
#pragma unroll 8
            for (int d = 0; d < DK; d += 4) {
                const float4 kc = *reinterpret_cast<const float4*>(&ks[c * KS + d]);
                const float4 kr = *reinterpret_cast<const float4*>(&ks[r * KS + d]);
                const float4 qr = *reinterpret_cast<const float4*>(&qs[r * KS + d]);
                kk += kc.x * kr.x + kc.y * kr.y + kc.z * kr.z + kc.w * kr.w;
                qk += kc.x * qr.x + kc.y * qr.y + kc.z * qr.z + kc.w * qr.w;
            }
        }
        kkm[r * DS + c] = kk;
        qkm[r * DS + c] = qk;
    }
    __syncthreads();
    // A and P per value head.
    for (int idx = tid; idx < HV * C * C; idx += kThreads) {
        const int j = idx / (C * C), r = (idx / C) % C, c = idx % C;
        const float kk = kkm[r * DS + c], qk = qkm[r * DS + c];
        const float dec = c <= r ? expf(gs[j][r] - gs[j][c]) : 0.0f;
        at[j][c * AS + r] = c < r ? betas[j][r] * dec * kk : 0.0f;
        prep_t(prep + (static_cast<size_t>(kh * HV + j) * gridDim.y + ci) * kPrep)[C * C + r * C + c] =
            __float2bfloat16_rn(dec * qk);
    }
    __syncthreads();
    // T = (I + A)^-1 per value head; lane i owns column i.
    if (warp < HV) {
        float* out = prep + (static_cast<size_t>(kh * HV + warp) * gridDim.y + ci) * kPrep;
        float tc[C];
#pragma unroll
        for (int r = 0; r < C; ++r) tc[r] = r == lane ? 1.0f : 0.0f;
#pragma unroll
        for (int c = 0; c < C - 1; ++c) {
#pragma unroll
            for (int r = (c + 1) & ~3; r < C; r += 4) {
                const float4 a4 = *reinterpret_cast<const float4*>(&at[warp][c * AS + r]);
                tc[r] -= a4.x * tc[c];
                tc[r + 1] -= a4.y * tc[c];
                tc[r + 2] -= a4.z * tc[c];
                tc[r + 3] -= a4.w * tc[c];
            }
        }
#pragma unroll
        for (int r = 0; r < C; ++r)
            if (lane < C) prep_t(out)[r * C + lane] = __float2bfloat16_rn(tc[r]);
    }
}

// The recurrence: a block owns 64 state rows of one head, chunks in order. Warp w holds rows
// 16 w .. 16 w + 15 as DK / 8 accumulator fragments; the chunk's bf16 q/k, f32 values and bf16
// T/P are staged in registers while the previous chunk computes, then published to shared memory.
// VT state rows per block, one 16-row m-tile per warp. Rows are independent in the recurrence, so
// VT only sets how many blocks share each chunk's staging: every row's arithmetic is the same.
template <int DK, int VT>
__global__ void __launch_bounds__(VT * 2, 128 / VT)
    gdn_chunk_mma_kernel(const float* __restrict__ qkv, const float* __restrict__ prep,
                         const __nv_bfloat16* __restrict__ qk16, float* __restrict__ state, float* __restrict__ out,
                         int tokens, int k_heads, int v_heads, int v_dim) {
    constexpr int KS = DK + 8;  // bf16 row stride of the q/k tiles: ldmatrix rows on distinct banks
    constexpr int kThreads = VT * 2;
    constexpr int VS = VT + 1;  // f32 row stride of the value tile
    constexpr int TS = C + 8;   // bf16 row stride of T and P
    constexpr int NT = DK / 8;  // n-tiles over the state columns d
    constexpr int KK = DK / 16; // k steps over d
    constexpr int NQ = 2 * C * DK / 8 / kThreads;  // uint4 (8 bf16) of q | k per thread
    constexpr int NVV = C * VT / 4 / kThreads;     // float4 of values per thread
    constexpr int NTP = C * C / kThreads;          // T and P values per thread
    constexpr int NG = (3 * C + kThreads - 1) / kThreads;  // gate values per thread
    static_assert(NQ >= 1 && NVV == 2 && NTP * kThreads == C * C, "staging split");
    __shared__ __align__(16) __nv_bfloat16 qs[C * KS], ks[C * KS];
    __shared__ __align__(16) __nv_bfloat16 ts[C * TS], ps[C * TS];
    __shared__ float vs[C * VS];
    __shared__ float gam[C], dl[C], bet[C];

    const int h = blockIdx.x, i0 = blockIdx.y * VT, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hv = v_heads / k_heads, kh = h / hv;
    const int chunks = (tokens + C - 1) / C;
    const size_t width = static_cast<size_t>(2 * k_heads * DK + v_heads * v_dim);
    const float inv_sqrt_dk = rsqrtf(static_cast<float>(DK));
    const int lr_a = 16 * warp + g, lr_b = lr_a + 8;  // this lane's rows within the block
    const int row_a = i0 + lr_a, row_b = i0 + lr_b;
    const bool ok_a = row_a < v_dim, ok_b = row_b < v_dim;

    // S as accumulator fragments: s[nt][0..1] = row g, d = 8 nt + 2t, 2t + 1; s[nt][2..3] = row g + 8.
    float s[NT][4];
    {
        const float* sa = state + (static_cast<size_t>(h) * v_dim + row_a) * DK + 2 * t;
        const float* sb = state + (static_cast<size_t>(h) * v_dim + row_b) * DK + 2 * t;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float2 a = ok_a ? *reinterpret_cast<const float2*>(sa + 8 * nt) : make_float2(0.0f, 0.0f);
            const float2 b = ok_b ? *reinterpret_cast<const float2*>(sb + 8 * nt) : make_float2(0.0f, 0.0f);
            s[nt][0] = a.x, s[nt][1] = a.y, s[nt][2] = b.x, s[nt][3] = b.y;
        }
    }

    uint4 rqk[NQ];
    float4 rv[NVV];
    __nv_bfloat16 rt[NTP], rp[NTP];
    float rg[NG] = {};
    auto stage = [&](int ci) {
        const int t0 = ci * C, n = tokens - t0 < C ? tokens - t0 : C;
        const uint4* src = reinterpret_cast<const uint4*>(qk16 + (static_cast<size_t>(kh) * chunks + ci) * 2 * C * DK);
#pragma unroll
        for (int m = 0; m < NQ; ++m) rqk[m] = src[tid + kThreads * m];
#pragma unroll
        for (int m = 0; m < NVV; ++m) {
            const int e = tid + kThreads * m, c = e / (VT / 4), col = i0 + 4 * (e % (VT / 4));
            rv[m] = c < n && col + 3 < v_dim
                        ? *reinterpret_cast<const float4*>(qkv + static_cast<size_t>(t0 + c) * width +
                                                           2 * k_heads * DK + h * v_dim + col)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        const float* pr = prep + (static_cast<size_t>(h) * chunks + ci) * kPrep;
#pragma unroll
        for (int m = 0; m < NTP; ++m) {
            rt[m] = prep_t(pr)[tid + kThreads * m];
            rp[m] = prep_t(pr)[C * C + tid + kThreads * m];
        }
#pragma unroll
        for (int m = 0; m < NG; ++m)
            if (tid + kThreads * m < 3 * C) rg[m] = pr[C * C + tid + kThreads * m];
    };
    auto publish = [&]() {
#pragma unroll
        for (int m = 0; m < NQ; ++m) {
            const int e = tid + kThreads * m, per = C * DK / 8;
            const int which = e / per, rem = e % per, c = rem / (DK / 8), d8 = rem % (DK / 8);
            *reinterpret_cast<uint4*>((which ? ks : qs) + c * KS + 8 * d8) = rqk[m];
        }
#pragma unroll
        for (int m = 0; m < NVV; ++m) {
            const int e = tid + kThreads * m, c = e / (VT / 4), i4 = e % (VT / 4);
            float* d = vs + c * VS + 4 * i4;
            d[0] = rv[m].x, d[1] = rv[m].y, d[2] = rv[m].z, d[3] = rv[m].w;
        }
#pragma unroll
        for (int m = 0; m < NTP; ++m) {
            const int e = tid + kThreads * m, r = e / C, c = e % C;
            ts[r * TS + c] = rt[m];
            ps[r * TS + c] = rp[m];
        }
#pragma unroll
        for (int m = 0; m < NG; ++m) {
            const int e = tid + kThreads * m;
            if (e < C) gam[e] = rg[m];
            else if (e < 2 * C) dl[e - C] = rg[m];
            else if (e < 3 * C) bet[e - 2 * C] = rg[m];
        }
    };
    stage(0);

    for (int ci = 0; ci < chunks; ++ci) {
        publish();
        __syncthreads();
        if (ci + 1 < chunks) stage(ci + 1);
        const int t0 = ci * C, n = tokens - t0 < C ? tokens - t0 : C;

        // Y = S [q | k]^T: y[ct] / x[ct] hold (row g | g + 8, c = 8 ct + 2t, 2t + 1).
        float y[2][4], x[2][4];
#pragma unroll
        for (int ct = 0; ct < 2; ++ct)
#pragma unroll
            for (int j = 0; j < 4; ++j) y[ct][j] = x[ct][j] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
            uint32_t a[4];
            frag_a(a, s[2 * kk], s[2 * kk + 1]);
#pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                const __nv_bfloat16* qr = qs + (8 * ct + g) * KS + 16 * kk + 2 * t;
                const __nv_bfloat16* kr = ks + (8 * ct + g) * KS + 16 * kk + 2 * t;
                mma_bf16(y[ct], a[0], a[1], a[2], a[3], *reinterpret_cast<const uint32_t*>(qr),
                         *reinterpret_cast<const uint32_t*>(qr + 8));
                mma_bf16(x[ct], a[0], a[1], a[2], a[3], *reinterpret_cast<const uint32_t*>(kr),
                         *reinterpret_cast<const uint32_t*>(kr + 8));
            }
        }
        // R[c][row] = beta_c (v_c[row] - gamma_c x[row][c]), in x's layout.
        float rr[2][4];
#pragma unroll
        for (int ct = 0; ct < 2; ++ct)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 8 * ct + 2 * t + (j & 1), lr = j < 2 ? lr_a : lr_b;
                rr[ct][j] = bet[c] * (vs[c * VS + lr] - gam[c] * x[ct][j]);
            }
        // D^T = R^T T^T (rows, k = c, n = s): dt[st] holds (row, s = 8 st + 2t, 2t + 1).
        float dt[2][4];
        {
            uint32_t a[4];
            frag_a(a, rr[0], rr[1]);
#pragma unroll
            for (int st = 0; st < 2; ++st) {
                dt[st][0] = dt[st][1] = dt[st][2] = dt[st][3] = 0.0f;
                const __nv_bfloat16* tr = ts + (8 * st + g) * TS + 2 * t;  // T[s][c' = 2t, 2t + 1]
                mma_bf16(dt[st], a[0], a[1], a[2], a[3], *reinterpret_cast<const uint32_t*>(tr),
                         *reinterpret_cast<const uint32_t*>(tr + 8));
            }
        }
        // o^T = gamma_r y + D^T P^T (rows, k = s, n = r), scaled by 1 / sqrt(DK).
        {
            uint32_t a[4];
            frag_a(a, dt[0], dt[1]);
#pragma unroll
            for (int rt2 = 0; rt2 < 2; ++rt2) {
                float o[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) o[j] = gam[8 * rt2 + 2 * t + (j & 1)] * y[rt2][j];
                const __nv_bfloat16* pr = ps + (8 * rt2 + g) * TS + 2 * t;  // P[r][s = 2t, 2t + 1]
                mma_bf16(o, a[0], a[1], a[2], a[3], *reinterpret_cast<const uint32_t*>(pr),
                         *reinterpret_cast<const uint32_t*>(pr + 8));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r = 8 * rt2 + 2 * t + (j & 1), row = j < 2 ? row_a : row_b;
                    if (r < n && (j < 2 ? ok_a : ok_b))
                        out[(static_cast<size_t>(t0 + r) * v_heads + h) * v_dim + row] = o[j] * inv_sqrt_dk;
                }
            }
        }
        // S = gamma_last S + (D^T diag(decay_last)) K (rows, k = s, n = d).
        {
            const float gl = gam[C - 1];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int j = 0; j < 4; ++j) s[nt][j] *= gl;
            const float w0 = dl[2 * t], w1 = dl[2 * t + 1], w8 = dl[8 + 2 * t], w9 = dl[9 + 2 * t];
            const uint32_t a0 = bf16x2(dt[0][0] * w0, dt[0][1] * w1), a1 = bf16x2(dt[0][2] * w0, dt[0][3] * w1);
            const uint32_t a2 = bf16x2(dt[1][0] * w8, dt[1][1] * w9), a3 = bf16x2(dt[1][2] * w8, dt[1][3] * w9);
            const int krow = (lane & 7) + 8 * ((lane >> 3) & 1), kcol = 8 * (lane >> 4);
#pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                uint32_t b[4];
                ldmatrix_x4_trans(b, ks + krow * KS + 16 * np + kcol);
                mma_bf16(s[2 * np], a0, a1, a2, a3, b[0], b[1]);
                mma_bf16(s[2 * np + 1], a0, a1, a2, a3, b[2], b[3]);
            }
        }
        __syncthreads();  // the tiles are free for the next publish
    }

    float* sa = state + (static_cast<size_t>(h) * v_dim + row_a) * DK + 2 * t;
    float* sb = state + (static_cast<size_t>(h) * v_dim + row_b) * DK + 2 * t;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if (ok_a) *reinterpret_cast<float2*>(sa + 8 * nt) = make_float2(s[nt][0], s[nt][1]);
        if (ok_b) *reinterpret_cast<float2*>(sb + 8 * nt) = make_float2(s[nt][2], s[nt][3]);
    }
}

// The transposed recurrence's chunk packets: one producer warp fills a kWsStages ring with cp.async
// (q | k, T / P bf16, gates f32, the values) behind mbarriers; consumer warps walk the chunks as
// their packets land, with no block-wide barrier.
constexpr int kWsStages = 4;
constexpr int kTPS = C + 8;  // bf16 row stride of T and P: 16-byte rows

template <int DK, int VT>
struct alignas(16) WsStage {
    __nv_bfloat16 q[C * (DK + 8)], k[C * (DK + 8)];
    __nv_bfloat16 t[C * kTPS], p[C * kTPS];
    // The values ([C][VT + 4] f32), or (CONVV) the raw rows t0 - 3 .. t0 + 15 ([C + 3][VT + 4] f32
    // or [C + 3][VT + 8] bf16): rows 16-byte aligned.
    float v[(C + 3) * (VT + 4)];
    float g3[3 * C];        // gamma, decay_last, beta
};
template <int DK, int VT>
struct WsSmem {
    WsStage<DK, VT> st[kWsStages];
    uint64_t full[kWsStages], empty[kWsStages];
};

__device__ __forceinline__ unsigned ws_smem(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ws_cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(ws_smem(dst)), "l"(src), "r"(ok ? 16 : 0)
                 : "memory");
}
__device__ __forceinline__ void ws_mbar_wait(uint64_t* b, int parity) {
    asm volatile(
        "{\n.reg .pred p;\nWS_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra WS_WAIT_%=;\n}\n" ::"r"(ws_smem(b)),
        "r"(parity)
        : "memory");
}
__device__ __forceinline__ void ws_mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(ws_smem(b)) : "memory");
}

// The recurrence on the transposed state S^T [DK, VT] (keys x values, ninfer's layout): a consumer
// warp owns 8 value columns and every key, so a 16-token step is 26 mma per warp instead of 52 (the
// [values, keys] layout gives a warp 16 rows, the mma's least M) and twice the warps share a head.
// Every product is gdn_chunk_mma_kernel's with the operand roles swapped (C^T = B^T A^T): the same
// bf16 operands (S, R, D and D diag(decay) rounded as frag_a / bf16x2 round them; T, P, q, k), the
// same k order and f32 accumulators, the same element-wise expressions. Accumulators move into B
// operands by movmatrix transposes. CONVV: the producer stages the raw value rows (and the three
// before the chunk) and each consumer lane forms its values' conv + SiLU as conv_silu_at does.
// T: the projections' type (bf16: the bf16 GDN path, CONVV only); TO: the output's.
__device__ __forceinline__ uint32_t tr_pair(float lo, float hi) {
    uint32_t v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(v) : "r"(bf16x2(lo, hi)));
    return v;
}
// Two adjacent bf16 values (an even offset) as one mma operand register.
__device__ __forceinline__ uint32_t ld_pair(const __nv_bfloat16* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ void ldmatrix_x4_nt(uint32_t (&r)[4], const __nv_bfloat16* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(ws_smem(p)));
}

template <int DK, int VT, bool CONVV, class T = float, class TO = float>
__global__ void __launch_bounds__((VT / 8 + 1) * 32)
    gdn_chunk_tr_kernel(const T* __restrict__ vsrc, const float* __restrict__ prep,
                        const __nv_bfloat16* __restrict__ qk16, float* __restrict__ state, TO* __restrict__ out,
                        int tokens, int k_heads, int v_heads, int v_dim, ConvIn cv) {
    static_assert(CONVV || sizeof(T) == 4, "bf16 projections: the conv runs in the recurrence");
    constexpr int EPV = 16 / static_cast<int>(sizeof(T));  // values per 16-byte copy
    constexpr int KS = DK + 8, VS = VT + EPV, KK = DK / 16;
    constexpr int kConsumers = VT / 8;
    extern __shared__ __align__(16) uint8_t ws_raw[];
    WsSmem<DK, VT>& sm = *reinterpret_cast<WsSmem<DK, VT>*>(ws_raw);
    const int h = blockIdx.x, i0 = blockIdx.y * VT, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hv = v_heads / k_heads, kh = h / hv;
    const int chunks = (tokens + C - 1) / C;
    const size_t width = static_cast<size_t>(2 * k_heads * DK + v_heads * v_dim);
    const size_t vcol0 = static_cast<size_t>(2 * k_heads * DK) + static_cast<size_t>(h) * v_dim + i0;
    if (tid == 0) {
        for (int i = 0; i < kWsStages; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(ws_smem(&sm.full[i])), "r"(32));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(ws_smem(&sm.empty[i])), "r"(kConsumers));
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    if (warp == kConsumers) {
        for (int ci = 0; ci < chunks; ++ci) {
            const int slot = ci % kWsStages;
            if (ci >= kWsStages) ws_mbar_wait(&sm.empty[slot], ((ci / kWsStages) - 1) & 1);
            WsStage<DK, VT>& sg = sm.st[slot];
            const int t0 = ci * C, n = tokens - t0 < C ? tokens - t0 : C;
            const __nv_bfloat16* src = qk16 + (static_cast<size_t>(kh) * chunks + ci) * 2 * C * DK;
            constexpr int per = C * DK / 8;
#pragma unroll 4
            for (int e = lane; e < 2 * per; e += 32) {
                const int which = e / per, rem = e % per, c = rem / (DK / 8), d8 = rem % (DK / 8);
                ws_cp16((which ? sg.k : sg.q) + c * KS + 8 * d8, src + 8 * e, true);
            }
            const float* pr = prep + (static_cast<size_t>(h) * chunks + ci) * kPrep;
#pragma unroll
            for (int e = lane; e < 2 * C * C / 8; e += 32) {
                const int which = e / (C * C / 8), rem = e % (C * C / 8), r = rem / (C / 8), c8 = rem % (C / 8);
                ws_cp16((which ? sg.p : sg.t) + r * kTPS + 8 * c8, prep_t(pr) + which * C * C + r * C + 8 * c8, true);
            }
            if (lane < 3 * C / 4) ws_cp16(sg.g3 + 4 * lane, pr + C * C + 4 * lane, true);
            if (CONVV) {
                // Raw rows t0 - 3 .. t0 + 15. Before the call's first: the rolling conv state (f32;
                // with bf16 projections those rows are widened by the consumer's reads instead).
                T* vt = reinterpret_cast<T*>(sg.v);
#pragma unroll
                for (int e = lane; e < (C + 3) * VT / EPV; e += 32) {
                    const int rr = e / (VT / EPV), col = EPV * (e % (VT / EPV)), tk = t0 - 3 + rr;
                    const bool ok = i0 + col + EPV - 1 < v_dim && tk < tokens;
                    if (tk >= 0 || sizeof(T) == 4) {
                        const void* src = tk < 0 ? static_cast<const void*>(cv.state + static_cast<size_t>(tk + 3) * width + vcol0 + col)
                                                 : static_cast<const void*>(vsrc + static_cast<size_t>(tk) * width + vcol0 + col);
                        ws_cp16(vt + rr * VS + col, ok ? src : static_cast<const void*>(vsrc), ok);
                    }
                }
            } else {
#pragma unroll
                for (int e = lane; e < C * VT / 4; e += 32) {
                    const int c = e / (VT / 4), col = 4 * (e % (VT / 4));
                    const bool ok = c < n && i0 + col + 3 < v_dim;
                    ws_cp16(sg.v + c * VS + col, ok ? vsrc + static_cast<size_t>(t0 + c) * width + vcol0 + col : vsrc,
                            ok);
                }
            }
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(ws_smem(&sm.full[slot])) : "memory");
        }
        return;
    }

    const float inv_sqrt_dk = rsqrtf(static_cast<float>(DK));
    const int vl = 8 * warp + 2 * t;  // this lane's value columns vl, vl + 1 within the block
    const int v = i0 + vl;
    const bool ok0 = v < v_dim, ok1 = v + 1 < v_dim;
    // st[mi]: S^T at keys 16 mi + g (i < 2) / + 8 (i >= 2), values v + (i & 1).
    float st[KK][4];
#pragma unroll
    for (int mi = 0; mi < KK; ++mi)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = 16 * mi + g + 8 * (i >> 1), vv = v + (i & 1);
            st[mi][i] = vv < v_dim ? state[(static_cast<size_t>(h) * v_dim + vv) * DK + d] : 0.0f;
        }
    // CONVV: this lane's two channels' conv weights (conv_silu_at's operands).
    float cw[2][4];
    if (CONVV) {
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                cw[e][j] = v + e < v_dim ? cv.w[static_cast<size_t>(j) * width + vcol0 + vl + e] : 0.0f;
    }
    const int a_row = lane & 15, a_col = (lane >> 4) * 8;                          // ldmatrix A, [m][k]
    const int b_row = (lane & 7) + 8 * (lane >> 4), b_col = 8 * ((lane >> 3) & 1);  // ldmatrix.trans A
    // FIRST: the call's first chunk (bf16 projections: its rows before the call come from the f32
    // conv state), compiled apart so the other chunks carry no such branch.
    auto chunk = [&](int ci, auto first_tag) {
        constexpr bool FIRST = decltype(first_tag)::value;
        const int slot = ci % kWsStages;
        ws_mbar_wait(&sm.full[slot], (ci / kWsStages) & 1);
        const WsStage<DK, VT>& sg = sm.st[slot];
        const float *gam = sg.g3, *dl = sg.g3 + C, *bet = sg.g3 + 2 * C;
        const int t0 = ci * C, n = tokens - t0 < C ? tokens - t0 : C;

        // X = K S^T, Y = Q S^T: rows c = g / g + 8, values v, v + 1.
        float xa[4] = {0.0f, 0.0f, 0.0f, 0.0f}, ya[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int mi = 0; mi < KK; ++mi) {
            uint32_t ka[4], qa[4];
            ldmatrix_x4_nt(ka, sg.k + a_row * KS + 16 * mi + a_col);
            ldmatrix_x4_nt(qa, sg.q + a_row * KS + 16 * mi + a_col);
            const uint32_t b0 = tr_pair(st[mi][0], st[mi][1]), b1 = tr_pair(st[mi][2], st[mi][3]);
            mma_bf16(ya, qa[0], qa[1], qa[2], qa[3], b0, b1);
            mma_bf16(xa, ka[0], ka[1], ka[2], ka[3], b0, b1);
        }
        // R[c][v] = beta_c (v_c - gamma_c x[c][v]).
        float r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = g + 8 * (i >> 1);
            float vv;
            if (CONVV) {
                // conv_silu_at for token t0 + c: raw rows c .. c + 3 of the tile.
                const T* vt = reinterpret_cast<const T*>(sg.v);
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int tk = t0 - 3 + c + j, col = vl + (i & 1);
                    // bf16 projections: the rows before the call's first come from the f32 state.
                    const float in = FIRST && sizeof(T) == 2 && tk < 0
                                         ? (v + (i & 1) < v_dim ? cv.state[static_cast<size_t>(tk + 3) * width + vcol0 + col] : 0.0f)
                                         : ldx(vt + (c + j) * VS + col);
                    acc += cw[i & 1][j] * in;
                }
                vv = c < n ? acc / (1.0f + expf(-acc)) : 0.0f;
            } else {
                vv = sg.v[c * VS + vl + (i & 1)];
            }
            r[i] = bet[c] * (vv - gam[c] * xa[i]);
        }
        // D = T R: rows s, values.
        float dd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const __nv_bfloat16* t0p = sg.t + g * kTPS + 2 * t;
            const __nv_bfloat16* t8p = t0p + 8 * kTPS;
            mma_bf16(dd, ld_pair(t0p), ld_pair(t8p), ld_pair(t0p + 8), ld_pair(t8p + 8), tr_pair(r[0], r[1]),
                     tr_pair(r[2], r[3]));
        }
        // o = gamma_r y + P D, scaled by 1 / sqrt(DK).
        {
            float o[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = gam[g + 8 * (i >> 1)] * ya[i];
            const __nv_bfloat16* p0 = sg.p + g * kTPS + 2 * t;
            const __nv_bfloat16* p8 = p0 + 8 * kTPS;
            mma_bf16(o, ld_pair(p0), ld_pair(p8), ld_pair(p0 + 8), ld_pair(p8 + 8), tr_pair(dd[0], dd[1]),
                     tr_pair(dd[2], dd[3]));
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int rr = g + 8 * hh;
                if (rr >= n) continue;
                TO* dst = out + (static_cast<size_t>(t0 + rr) * v_heads + h) * v_dim + v;
                if (ok1) stx(dst, o[2 * hh] * inv_sqrt_dk, o[2 * hh + 1] * inv_sqrt_dk);
                else if (ok0) stx1(dst, o[2 * hh] * inv_sqrt_dk);
            }
        }
        // S^T = gamma_last S^T + K^T (diag(decay_last) D).
        {
            const float gl = gam[C - 1];
            const float w0 = dl[g], w8 = dl[g + 8];
            const uint32_t b0 = tr_pair(dd[0] * w0, dd[1] * w0), b1 = tr_pair(dd[2] * w8, dd[3] * w8);
#pragma unroll
            for (int mi = 0; mi < KK; ++mi) {
#pragma unroll
                for (int i = 0; i < 4; ++i) st[mi][i] *= gl;
                uint32_t a[4];
                ldmatrix_x4_trans(a, sg.k + b_row * KS + 16 * mi + b_col);
                mma_bf16(st[mi], a[0], a[1], a[2], a[3], b0, b1);
            }
        }
        // The producer refills the slot after this arrive: every read of it must have finished (without
        // the fence nvcc issues the arrive while the last ldmatrix are in flight, as in gemm_tma_kernel).
        __threadfence_block();
        __syncwarp();
        if (lane == 0) ws_mbar_arrive(&sm.empty[slot]);
    };
    for (int ci = 0; ci < chunks; ++ci) {
        if (sizeof(T) == 2 && ci == 0) chunk(ci, std::true_type{});
        else chunk(ci, std::false_type{});
    }
#pragma unroll
    for (int mi = 0; mi < KK; ++mi)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = 16 * mi + g + 8 * (i >> 1), vv = v + (i & 1);
            if (vv < v_dim) state[(static_cast<size_t>(h) * v_dim + vv) * DK + d] = st[mi][i];
        }
}

template <int DK, int VT, bool CONVV, class T = float, class TO = float>
void launch_tr(const T* vsrc, const float* prep, const __nv_bfloat16* qk16, float* state, TO* out, int tokens,
               int k_heads, int v_heads, int v_dim, ConvIn cv) {
    constexpr size_t smem = sizeof(WsSmem<DK, VT>);
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(gdn_chunk_tr_kernel<DK, VT, CONVV, T, TO>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem));
        configured = true;
    }
    gdn_chunk_tr_kernel<DK, VT, CONVV, T, TO><<<dim3(v_heads, (v_dim + VT - 1) / VT), (VT / 8 + 1) * 32, smem>>>(
        vsrc, prep, qk16, state, out, tokens, k_heads, v_heads, v_dim, cv);
}

// The value channels' conv + SiLU (channels c0 .. width - 1 of every row), as conv1d_silu_kernel
// forms them, into vout (same layout as x): the recurrence reads its values from there.
__global__ void conv_values_kernel(const float* __restrict__ x, ConvIn cv, float* __restrict__ vout, int tokens,
                                   int width, int c0) {
    const int nc = width - c0;
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(tokens) * nc) return;
    const int t = static_cast<int>(i / nc), c = c0 + static_cast<int>(i % nc);
    vout[static_cast<size_t>(t) * width + c] = conv_silu_at(x, cv, width, t, c);
}

// The rolling conv state after the call: the last 3 raw rows, the old state's rows shifted in when
// the call has fewer than 3 (one thread per channel reads before it writes).
template <class T>
__global__ void conv_state_tail_kernel(const T* __restrict__ x, float* __restrict__ state, int tokens, int width) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    float old[3], nw[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) old[j] = state[static_cast<size_t>(j) * width + c];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int tk = tokens - 3 + j;
        nw[j] = tk >= 0 ? ldx(x + static_cast<size_t>(tk) * width + c) : old[tokens + j];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) state[static_cast<size_t>(j) * width + c] = nw[j];
}

// CONV: qkv holds the raw projections; prepare convolves q / k as it reads them, the value channels
// are convolved into vout first (the recurrence reads them there), and the conv state advances last.
template <int DK, bool CONV>
int run(const float* qkv, const float* ab, const float* a_log, const float* dt_bias, float* state, float* out,
        int tokens, int k_heads, int v_heads, int v_dim, ConvIn cv, float* vout) {
    const int chunks = (tokens + C - 1) / C;
    static VeloxScratch scratch;
    const size_t prep_bytes = (static_cast<size_t>(v_heads) * chunks * kPrep * sizeof(float) + 255) / 256 * 256;
    const size_t qk_bytes = static_cast<size_t>(k_heads) * chunks * 2 * C * DK * sizeof(__nv_bfloat16);
    uint8_t* base = static_cast<uint8_t*>(scratch.get(prep_bytes + qk_bytes));
    if (base == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    float* prep = reinterpret_cast<float*>(base);
    __nv_bfloat16* qk16 = reinterpret_cast<__nv_bfloat16*>(base + prep_bytes);
    const int width = 2 * k_heads * DK + v_heads * v_dim, c0 = 2 * k_heads * DK;
    // The recurrence on the transposed state, the values' conv formed in it (VELOX_GDN_WS=0: the
    // block-synchronous kernel over values convolved to memory first; 3: the transposed kernel so).
    static const int ws = [] {
        const char* e = getenv("VELOX_GDN_WS");
        return e == nullptr ? 4 : atoi(e);
    }();
    const bool conv_in_rec = CONV && ws == 4;
    if (CONV && !conv_in_rec) {
        const long long n = static_cast<long long>(tokens) * (width - c0);
        conv_values_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(qkv, cv, vout, tokens, width, c0);
    }
    // One block per key head when its value heads fit a warp each (VELOX_GDN_PREP_KH=0: per value head).
    static const bool prep_kh = [] {
        const char* e = getenv("VELOX_GDN_PREP_KH");
        return e == nullptr || e[0] != '0';
    }();
    const int hv = v_heads / k_heads;
    if (prep_kh && hv == 2)
        gdn_prepare_kh_kernel<DK, CONV, 2><<<dim3(k_heads, chunks), kThreads>>>(qkv, ab, a_log, dt_bias, prep, qk16,
                                                                               tokens, k_heads, v_heads, v_dim, cv);
    else if (prep_kh && hv == 3)
        gdn_prepare_kh_kernel<DK, CONV, 3><<<dim3(k_heads, chunks), kThreads>>>(qkv, ab, a_log, dt_bias, prep, qk16,
                                                                               tokens, k_heads, v_heads, v_dim, cv);
    else
        gdn_prepare_kernel<DK, CONV><<<dim3(v_heads, chunks), kThreads>>>(qkv, ab, a_log, dt_bias, prep, qk16, tokens,
                                                                          k_heads, v_heads, v_dim, cv);
    const float* vsrc = CONV && !conv_in_rec ? vout : qkv;
    if (ws != 0) {
        if (conv_in_rec) launch_tr<DK, 32, true>(vsrc, prep, qk16, state, out, tokens, k_heads, v_heads, v_dim, cv);
        else launch_tr<DK, 32, false>(vsrc, prep, qk16, state, out, tokens, k_heads, v_heads, v_dim, cv);
    } else {
        // State rows per block: 64, or 32 when 64 leaves SMs without a block (Qwen4, 32 heads x
        // 128 rows: 64 blocks for 170 SMs). VELOX_GDN_VT overrides (16, 32, 64).
        static const int vt_env = [] {
            const char* e = getenv("VELOX_GDN_VT");
            return e == nullptr ? 0 : atoi(e);
        }();
        int vt = vt_env;
        if (vt != 16 && vt != 32 && vt != 64) {
            int dev = 0, sms = 170;
            if (cudaGetDevice(&dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
                sms = 170;
            vt = static_cast<long long>(v_heads) * ((v_dim + 63) / 64) >= 2LL * sms ? 64 : 32;
        }
        if (vt == 64)
            gdn_chunk_mma_kernel<DK, 64><<<dim3(v_heads, (v_dim + 63) / 64), 128>>>(vsrc, prep, qk16, state, out,
                                                                                   tokens, k_heads, v_heads, v_dim);
        else if (vt == 32)
            gdn_chunk_mma_kernel<DK, 32><<<dim3(v_heads, (v_dim + 31) / 32), 64>>>(vsrc, prep, qk16, state, out,
                                                                                  tokens, k_heads, v_heads, v_dim);
        else
            gdn_chunk_mma_kernel<DK, 16><<<dim3(v_heads, (v_dim + 15) / 16), 32>>>(vsrc, prep, qk16, state, out,
                                                                                  tokens, k_heads, v_heads, v_dim);
    }
    if (CONV)
        conv_state_tail_kernel<<<(width + 255) / 256, 256>>>(qkv, const_cast<float*>(cv.state), tokens, width);
    return velox_launch_status();
}

// The bf16 GDN prefill path: bf16 projections x16 in, bf16 outputs out16; the conv runs in the
// recurrence, every state stays f32 (the conv state takes the last raw rows, widened).
template <int DK>
int run_bf16(const __nv_bfloat16* x16, const float* ab, const float* a_log, const float* dt_bias, float* state,
             __nv_bfloat16* out16, int tokens, int k_heads, int v_heads, int v_dim, ConvIn cv) {
    const int hv = v_heads / k_heads;
    if (hv != 2 && hv != 3) return VELOX_ERR_UNSUPPORTED;
    const int chunks = (tokens + C - 1) / C;
    static VeloxScratch scratch;
    const size_t prep_bytes = (static_cast<size_t>(v_heads) * chunks * kPrep * sizeof(float) + 255) / 256 * 256;
    const size_t qk_bytes = static_cast<size_t>(k_heads) * chunks * 2 * C * DK * sizeof(__nv_bfloat16);
    uint8_t* base = static_cast<uint8_t*>(scratch.get(prep_bytes + qk_bytes));
    if (base == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    float* prep = reinterpret_cast<float*>(base);
    __nv_bfloat16* qk16 = reinterpret_cast<__nv_bfloat16*>(base + prep_bytes);
    const int width = 2 * k_heads * DK + v_heads * v_dim;
    // conv_silu4's loads.
    if (width % 4 != 0 || reinterpret_cast<uintptr_t>(x16) % 8 != 0 || reinterpret_cast<uintptr_t>(cv.w) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(cv.state) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    if (hv == 2)
        gdn_prepare_kh_kernel<DK, true, 2, __nv_bfloat16><<<dim3(k_heads, chunks), kThreads>>>(
            x16, ab, a_log, dt_bias, prep, qk16, tokens, k_heads, v_heads, v_dim, cv);
    else
        gdn_prepare_kh_kernel<DK, true, 3, __nv_bfloat16><<<dim3(k_heads, chunks), kThreads>>>(
            x16, ab, a_log, dt_bias, prep, qk16, tokens, k_heads, v_heads, v_dim, cv);
    launch_tr<DK, 32, true, __nv_bfloat16, __nv_bfloat16>(x16, prep, qk16, state, out16, tokens, k_heads, v_heads,
                                                           v_dim, cv);
    conv_state_tail_kernel<<<(width + 255) / 256, 256>>>(x16, const_cast<float*>(cv.state), tokens, width);
    return velox_launch_status();
}

}  // namespace

// Gated DeltaNet over `tokens` rows of qkv / ab (main's layouts), state updated in place from
// state_in (may alias state), outputs to out [tokens, v_heads, v_dim]. Prefill widths only
// (tokens >= 16), k_dim 32 / 64 / 128, v_dim a multiple of 4; VELOX_ERR_UNSUPPORTED otherwise.
VELOX_API int velox_5060_gdn_chunk(const float* qkv, const float* ab, const float* a_log, const float* dt_bias,
                                   const float* state_in, float* state, float* out, int tokens, int k_heads,
                                   int v_heads, int k_dim, int v_dim) {
    if (tokens < C || v_dim % 4 != 0 || v_dim <= 0 || k_heads <= 0 || v_heads % k_heads != 0 ||
        (k_dim != 32 && k_dim != 64 && k_dim != 128))
        return VELOX_ERR_UNSUPPORTED;
    if (state_in != state) {
        const size_t n = static_cast<size_t>(v_heads) * v_dim * k_dim;
        if (cudaError_t e = cudaMemcpyAsync(state, state_in, n * sizeof(float), cudaMemcpyDeviceToDevice, 0))
            return static_cast<int>(e);
    }
    const ConvIn none{nullptr, nullptr};
    if (k_dim == 32)
        return run<32, false>(qkv, ab, a_log, dt_bias, state, out, tokens, k_heads, v_heads, v_dim, none, nullptr);
    if (k_dim == 64)
        return run<64, false>(qkv, ab, a_log, dt_bias, state, out, tokens, k_heads, v_heads, v_dim, none, nullptr);
    return run<128, false>(qkv, ab, a_log, dt_bias, state, out, tokens, k_heads, v_heads, v_dim, none, nullptr);
}

// velox_5060_gdn_chunk over the raw projections x: the width-4 conv1d + SiLU (weights [4, width],
// rolling state [3, width], advanced in place to the last 3 rows of x) of q and k is applied as the
// prepare pass reads them; only the value channels are convolved to memory (into conv_out, x's
// layout; its q / k columns are left as they were). Bit-identical to velox_portable_conv1d_silu +
// velox_5060_gdn_chunk. Same limits; k_dim 128 only.
VELOX_API int velox_5060_gdn_chunk_conv(const float* x, const float* conv_w, float* conv_state, float* conv_out,
                                        const float* ab, const float* a_log, const float* dt_bias, float* state,
                                        float* out, int tokens, int k_heads, int v_heads, int k_dim, int v_dim) {
    if (tokens < C || v_dim % 4 != 0 || v_dim <= 0 || k_heads <= 0 || v_heads % k_heads != 0 || k_dim != 128)
        return VELOX_ERR_UNSUPPORTED;
    return run<128, true>(x, ab, a_log, dt_bias, state, out, tokens, k_heads, v_heads, v_dim,
                          ConvIn{conv_w, conv_state}, conv_out);
}

// velox_5060_gdn_chunk_conv over bf16 projections x16 (two per element of x's layout), outputs as
// bf16 into out16 ([tokens, v_heads * v_dim]): the bf16 GDN prefill path. The conv and recurrence
// states stay f32; k_dim 128, v_heads / k_heads 2 or 3.
VELOX_API int velox_5060_gdn_chunk_conv_bf16(const __nv_bfloat16* x16, const float* conv_w, float* conv_state,
                                             const float* ab, const float* a_log, const float* dt_bias, float* state,
                                             __nv_bfloat16* out16, int tokens, int k_heads, int v_heads, int k_dim,
                                             int v_dim) {
    if (tokens < 1 || v_dim % 8 != 0 || v_dim <= 0 || k_heads <= 0 || v_heads % k_heads != 0 || k_dim != 128)
        return VELOX_ERR_UNSUPPORTED;
    return run_bf16<128>(x16, ab, a_log, dt_bias, state, out16, tokens, k_heads, v_heads, v_dim,
                         ConvIn{conv_w, conv_state});
}
