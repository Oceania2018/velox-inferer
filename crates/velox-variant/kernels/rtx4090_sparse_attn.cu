// RTX 4090 QSA sparse attention (attention_sparse) for prefill chunks over an FP8 or NVFP4 cache,
// head_dim 256 and 8 query heads per KV head: tensor-core version of
// velox_portable_attention_sparse, ported from rtx-5090-32g's rtx5090_sparse_attn.cu.
//
// sm_89 has cvt.rn.f16x2.e4m3x2, mma.sync m16n8k16 and movmatrix, so the schedule is unchanged;
// only the E2M1 decode (cvt.rn.f16x2.e2m1x2 is sm_100+) is done in software with prmt lookups.
//
// Precision (velox_core::AttnPrecision::F16): Q (rotated, times the softmax scale) is rounded to
// f16; K stays exact (its E4M3 codes are f16 values, the row scale multiplies the f32 score); V is
// rounded to f16 as f16(code) * f16(scale); the softmax weights are f16 for the value product.
// Scores, the softmax state and the output accumulate in f32.
//
// Each token selects its own keys, but the 8 query heads of a KV head share them, so the score
// product runs transposed: S^T [16 keys x 8 heads] = K [16 keys x 256] * Q^T, one m16n8k16 per 16
// channels, and the value product as O^T [256 x 8 heads] += V^T [256 x 16 keys] * P^T, where P^T
// is the score accumulator moved into the B layout with movmatrix. Neither product wastes rows.
// The fragments read the cache rows straight from global memory (no shared memory): the channel
// order inside a product is free, so the score product walks the channels in the order that makes
// a lane's codes contiguous (Q follows the same order), and the value product's output rows are a
// permutation of the channels undone at the store.
//
// CTA = (KV head, token), 4 warps. Warp w takes the 16-key steps w, w + 4, ... of the token's
// selection with its own online softmax; the warps merge in a fixed order at the end, so the
// result is deterministic.
#include <cuda_fp16.h>
#include <stdint.h>

#include "velox_common.cuh"
#include "velox_kv.cuh"

namespace {

constexpr int kSpD = 256;     // head_dim
constexpr int kSpG = 8;       // query heads per KV head (the MMA's N)
constexpr int kSpWarps = 4;
constexpr int kSpThreads = kSpWarps * VELOX_WARP;
constexpr int kSpRow = 272;   // FP8 row bytes: 256 codes, the f32 scale, padding
constexpr int kSpOPad = kSpD + 4;
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ uint32_t sp_e4m3x2(uint32_t two) {  // low 16 bits: two E4M3 codes
    uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<uint16_t>(two)));
    return r;
}

__device__ __forceinline__ uint32_t sp_trans(uint32_t x) {
    uint32_t r;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}

__device__ __forceinline__ uint32_t sp_pack(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t sp_hmul2(uint32_t a, uint32_t b) {
    __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void sp_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Lane (g = lane / 4, q = lane % 4) of the score product holds K rows g and g + 8; channel step
// kk = 4 j + i reads bytes 64 j + 16 q + 4 i + 0..3 (two codes for A's k 2q, 2q + 1, two for k
// 2q + 8, 2q + 9). The value product's output row r of tile mt is channel 32 (r % 8) + 2 mt + r / 8,
// so lane g reads bytes 32 g .. 32 g + 31 of V rows 2q, 2q + 1, 2q + 8, 2q + 9.
__global__ void __launch_bounds__(kSpThreads, 2)
sparse_attn_fp8_kernel(const float* __restrict__ q, const unsigned char* __restrict__ k,
                       const unsigned char* __restrict__ v, const float* __restrict__ sel, int sel_len,
                       float* __restrict__ out, int heads, int kv_heads, float scale, float norm,
                       const long long* __restrict__ pp) {
    __shared__ float4 qs4[kSpG * kSpD / 4];
    __shared__ float os[kSpG * kSpOPad];
    __shared__ float wm[kSpWarps][kSpG], wl[kSpWarps][kSpG];
    if (pp != nullptr) {
        k = reinterpret_cast<const unsigned char*>(pp[0]);
        v = reinterpret_cast<const unsigned char*>(pp[1]);
    }
    float* qs = reinterpret_cast<float*>(qs4);
    const int kvh = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x, warp = tid / VELOX_WARP, lane = tid % VELOX_WARP;
    const int g = lane / 4, qd = lane % 4;
    const size_t head0 = static_cast<size_t>(t) * heads + static_cast<size_t>(kvh) * kSpG;
    // The group's queries, rotated as the cache's K, times scale * log2(e).
    for (int h = warp; h < kSpG; h += kSpWarps) {
        float x[kSpD / VELOX_WARP];
#pragma unroll
        for (int p = 0; p < kSpD / VELOX_WARP; ++p) x[p] = q[(head0 + h) * kSpD + lane + p * VELOX_WARP] * scale;
        kv_hadamard<kSpD / VELOX_WARP>(x, lane, norm);
#pragma unroll
        for (int p = 0; p < kSpD / VELOX_WARP; ++p) qs[h * kSpD + lane + p * VELOX_WARP] = x[p] * kLog2e;
    }
    __syncthreads();
    uint32_t qf[16][2];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 x = *reinterpret_cast<const float4*>(qs + g * kSpD + 64 * j + 16 * qd + 4 * i);
            qf[4 * j + i][0] = sp_pack(x.x, x.y);
            qf[4 * j + i][1] = sp_pack(x.z, x.w);
        }
    }
    float o[16][4];
#pragma unroll
    for (int mt = 0; mt < 16; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;  // heads 2 qd, 2 qd + 1
    const float* list = sel + static_cast<size_t>(t) * sel_len;
    const size_t stride = static_cast<size_t>(kv_heads) * kSpRow;
    const unsigned char* kb = k + static_cast<size_t>(kvh) * kSpRow;
    const unsigned char* vb = v + static_cast<size_t>(kvh) * kSpRow;
    for (int base = warp * 16; base < sel_len; base += kSpWarps * 16) {
        const int mine = base + (lane & 15) < sel_len ? static_cast<int>(__float_as_uint(list[base + (lane & 15)])) : -1;
        const int jk0 = __shfl_sync(0xffffffffu, mine, g), jk1 = __shfl_sync(0xffffffffu, mine, g + 8);
        int jv[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) jv[e] = __shfl_sync(0xffffffffu, mine, 2 * qd + (e & 1) + 8 * (e >> 1));
        // Every byte this lane needs, requested at once.
        uint4 kr[2][4], vr[4][2];
        float ks0 = 0.0f, ks1 = 0.0f, vsc[4];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int j = r == 0 ? jk0 : jk1;
            const uint4* p = reinterpret_cast<const uint4*>(kb + static_cast<size_t>(j) * stride + 16 * qd);
#pragma unroll
            for (int c = 0; c < 4; ++c) kr[r][c] = j >= 0 ? __ldg(p + 4 * c) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (jk0 >= 0) ks0 = __ldg(reinterpret_cast<const float*>(kb + static_cast<size_t>(jk0) * stride + kSpD));
        if (jk1 >= 0) ks1 = __ldg(reinterpret_cast<const float*>(kb + static_cast<size_t>(jk1) * stride + kSpD));
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const unsigned char* row = vb + static_cast<size_t>(jv[e] < 0 ? 0 : jv[e]) * stride;
            const uint4* p = reinterpret_cast<const uint4*>(row + 32 * g);
            vr[e][0] = jv[e] >= 0 ? __ldg(p) : make_uint4(0u, 0u, 0u, 0u);
            vr[e][1] = jv[e] >= 0 ? __ldg(p + 1) : make_uint4(0u, 0u, 0u, 0u);
            vsc[e] = jv[e] >= 0 ? __ldg(reinterpret_cast<const float*>(row + kSpD)) : 0.0f;
        }
        // Scores (log2 domain): rows keys g / g + 8, columns heads 2 qd, 2 qd + 1.
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t w0[4] = {kr[0][j].x, kr[0][j].y, kr[0][j].z, kr[0][j].w};
            const uint32_t w1[4] = {kr[1][j].x, kr[1][j].y, kr[1][j].z, kr[1][j].w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
                sp_mma(s, sp_e4m3x2(w0[i]), sp_e4m3x2(w1[i]), sp_e4m3x2(w0[i] >> 16), sp_e4m3x2(w1[i] >> 16),
                       qf[4 * j + i][0], qf[4 * j + i][1]);
        }
        s[0] = jk0 >= 0 ? s[0] * ks0 : -INFINITY;
        s[1] = jk0 >= 0 ? s[1] * ks0 : -INFINITY;
        s[2] = jk1 >= 0 ? s[2] * ks1 : -INFINITY;
        s[3] = jk1 >= 0 ? s[3] * ks1 : -INFINITY;
        float x0 = fmaxf(s[0], s[2]), x1 = fmaxf(s[1], s[3]);
#pragma unroll
        for (int off = 4; off < VELOX_WARP; off <<= 1) {
            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, off));
            x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, off));
        }
        const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
        const float u0 = n0 == -INFINITY ? 0.0f : n0, u1 = n1 == -INFINITY ? 0.0f : n1;
        const float c0 = exp2f(m0 - u0), c1 = exp2f(m1 - u1);
        m0 = n0, m1 = n1;
        const float p0 = exp2f(s[0] - u0), p1 = exp2f(s[1] - u1), p2 = exp2f(s[2] - u0), p3 = exp2f(s[3] - u1);
        l0 = l0 * c0 + p0 + p2;
        l1 = l1 * c1 + p1 + p3;
#pragma unroll
        for (int mt = 0; mt < 16; ++mt) {
            o[mt][0] *= c0, o[mt][1] *= c1, o[mt][2] *= c0, o[mt][3] *= c1;
        }
        // P^T in the B layout: keys 2 qd, 2 qd + 1 (and + 8) of head g.
        const uint32_t b0 = sp_trans(sp_pack(p0, p1)), b1 = sp_trans(sp_pack(p2, p3));
        const uint32_t sc01 = sp_pack(vsc[0], vsc[1]), sc23 = sp_pack(vsc[2], vsc[3]);
#pragma unroll
        for (int mt = 0; mt < 16; ++mt) {
            // Bytes 2 mt, 2 mt + 1 of each V row's 32-byte span: channels of rows g and g + 8.
            const int w = mt / 2;
            const uint32_t sel_b = (mt & 1) ? 0x7362u : 0x5140u;
            const uint32_t* r0 = reinterpret_cast<const uint32_t*>(&vr[0][w / 4]) + w % 4;
            const uint32_t* r1 = reinterpret_cast<const uint32_t*>(&vr[1][w / 4]) + w % 4;
            const uint32_t* r2 = reinterpret_cast<const uint32_t*>(&vr[2][w / 4]) + w % 4;
            const uint32_t* r3 = reinterpret_cast<const uint32_t*>(&vr[3][w / 4]) + w % 4;
            const uint32_t lo = __byte_perm(*r0, *r1, sel_b);  // keys 2qd, 2qd+1: [row g, row g+8]
            const uint32_t hi = __byte_perm(*r2, *r3, sel_b);  // keys 2qd+8, 2qd+9
            const uint32_t a0 = sp_hmul2(sp_e4m3x2(lo), sc01), a1 = sp_hmul2(sp_e4m3x2(lo >> 16), sc01);
            const uint32_t a2 = sp_hmul2(sp_e4m3x2(hi), sc23), a3 = sp_hmul2(sp_e4m3x2(hi >> 16), sc23);
            sp_mma(o[mt], a0, a1, a2, a3, b0, b1);
        }
    }
    // Merge the warps in order: a common maximum per head, then the rescaled sums.
#pragma unroll
    for (int off = 4; off < VELOX_WARP; off <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, off);
        l1 += __shfl_xor_sync(0xffffffffu, l1, off);
    }
    if (g == 0) {
        wm[warp][2 * qd] = m0, wm[warp][2 * qd + 1] = m1;
        wl[warp][2 * qd] = l0, wl[warp][2 * qd + 1] = l1;
    }
    __syncthreads();
    float mx0 = -INFINITY, mx1 = -INFINITY, lt0 = 0.0f, lt1 = 0.0f;
#pragma unroll
    for (int w = 0; w < kSpWarps; ++w) mx0 = fmaxf(mx0, wm[w][2 * qd]), mx1 = fmaxf(mx1, wm[w][2 * qd + 1]);
    const float v0 = mx0 == -INFINITY ? 0.0f : mx0, v1 = mx1 == -INFINITY ? 0.0f : mx1;
#pragma unroll
    for (int w = 0; w < kSpWarps; ++w) {
        lt0 += wl[w][2 * qd] * exp2f(wm[w][2 * qd] - v0);
        lt1 += wl[w][2 * qd + 1] * exp2f(wm[w][2 * qd + 1] - v1);
    }
    const float f0 = exp2f(m0 - v0) / (lt0 > 0.0f ? lt0 : 1.0f), f1 = exp2f(m1 - v1) / (lt1 > 0.0f ? lt1 : 1.0f);
    for (int w = 0; w < kSpWarps; ++w) {
        if (warp == w) {
#pragma unroll
            for (int mt = 0; mt < 16; ++mt) {
                const int d = 32 * g + 2 * mt;
                float* h0 = os + (2 * qd) * kSpOPad + d;
                float* h1 = os + (2 * qd + 1) * kSpOPad + d;
                if (w == 0) {
                    h0[0] = o[mt][0] * f0, h1[0] = o[mt][1] * f1, h0[1] = o[mt][2] * f0, h1[1] = o[mt][3] * f1;
                } else {
                    h0[0] += o[mt][0] * f0, h1[0] += o[mt][1] * f1, h0[1] += o[mt][2] * f0, h1[1] += o[mt][3] * f1;
                }
            }
        }
        __syncthreads();
    }
    for (int i = tid; i < kSpG * kSpD / 4; i += kSpThreads) {
        const int h = i / (kSpD / 4), c = i % (kSpD / 4);
        reinterpret_cast<float4*>(out + (head0 + h) * kSpD)[c] = *reinterpret_cast<const float4*>(os + h * kSpOPad + 4 * c);
    }
}

// ---- NVFP4 cache ----
//
// The same schedule over an NVFP4 cache (144-byte rows: 128 code bytes, element 2i in the low nibble,
// then one E4M3 scale per 16 values; K and V Hadamard-rotated). A cached value e2m1(code) *
// e4m3(scale) is exact in f16 (|x| in [2^-10, 2688], at most 6 significant bits), so both products
// read the cache exactly. With SPLIT (the default, AttnPrecision::Exact) the f32 operands are carried
// as two f16 terms, hi = f16(x) and lo = f16(x - hi), so each product is two MMAs and only the f32
// accumulation order differs from the portable kernel: Q per head times 2^e (amax below 2^14, the
// score times 2^-e after the MMAs; powers of two are exact) and the softmax weights times 2^8 (the
// output times 2^-8) keep the lo terms clear of f16 subnormals. Without SPLIT (VELOX_QSA_NVFP4_F16=1,
// AttnPrecision::F16) only the hi terms run, as the FP8 kernel rounds Q and P.
//
// Score product: lane (g, qd) holds K rows g and g + 8 and reads channels 64 qd .. 64 qd + 63 of
// each (32 code bytes, 4 scale bytes); channel step i takes channels 64 qd + 4 i + 0..3 (A's k 2qd,
// 2qd + 1 and 2qd + 8, 2qd + 9), and Q follows the same order. Value product: as the FP8 kernel,
// output row r of tile mt is channel 32 (r % 8) + 2 mt + r / 8, i.e. byte mt of the 16 code bytes
// 16 g .. 16 g + 15 lane g reads of V rows 2q, 2q + 1, 2q + 8, 2q + 9 (low nibble: row g, high:
// row g + 8). The accumulated output is rotated back by H (V rows are rotated) before the store.
constexpr int kSpRowNv = 144;

// Eight E2M1 codes (even element in the low nibble) as four f16x2 words, in element order. Every
// E2M1 value is an f16 with a zero low byte, so the high bytes come from an 8-entry prmt table
// (magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6) with the sign bit OR-ed in, then spread into the words.
__device__ __forceinline__ void sp_e2m1x8(uint32_t x, uint32_t (&h)[4]) {
    constexpr uint32_t kT0 = 0x3e3c3800u, kT1 = 0x46444240u;
    const uint32_t m = x & 0x77777777u;
    // Signs at bit 7 of each byte, bytes in element order: even elements from bit 3, odd from bit 7.
    const uint32_t se = (x << 4) & 0x80808080u, so = x & 0x80808080u;
    const uint32_t a = __byte_perm(kT0, kT1, m) | __byte_perm(se, so, 0x5140u);         // elements 0..3
    const uint32_t b = __byte_perm(kT0, kT1, m >> 16) | __byte_perm(se, so, 0x7362u);   // elements 4..7
    h[0] = __byte_perm(a, 0u, 0x1404u);
    h[1] = __byte_perm(a, 0u, 0x3424u);
    h[2] = __byte_perm(b, 0u, 0x1404u);
    h[3] = __byte_perm(b, 0u, 0x3424u);
}

// x * 2^e for an integer e in [-126, 127] (exact unless the result leaves the normal range).
__device__ __forceinline__ float sp_pow2(int e) { return __uint_as_float(static_cast<uint32_t>(127 + e) << 23); }

// f16x2 of (lo, hi) and of the remainders (lo - f16(lo), hi - f16(hi)) (exact in f32).
__device__ __forceinline__ void sp_split(float lo, float hi, uint32_t& h, uint32_t& l) {
    const __half2 x = __floats2half2_rn(lo, hi);
    const float2 r = __half22float2(x);
    h = *reinterpret_cast<const uint32_t*>(&x);
    l = sp_pack(lo - r.x, hi - r.y);
}

template <bool SPLIT>
__global__ void __launch_bounds__(kSpThreads, 2)
sparse_attn_nvfp4_kernel(const float* __restrict__ q, const unsigned char* __restrict__ k,
                         const unsigned char* __restrict__ v, const float* __restrict__ sel, int sel_len,
                         float* __restrict__ out, int heads, int kv_heads, float scale, float norm,
                         const long long* __restrict__ pp) {
    __shared__ float4 qs4[kSpG * kSpD / 4];
    __shared__ float os[kSpG * kSpOPad];
    __shared__ float wm[kSpWarps][kSpG], wl[kSpWarps][kSpG];
    __shared__ int qe[kSpG];
    if (pp != nullptr) {
        k = reinterpret_cast<const unsigned char*>(pp[0]);
        v = reinterpret_cast<const unsigned char*>(pp[1]);
    }
    float* qs = reinterpret_cast<float*>(qs4);
    const int kvh = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x, warp = tid / VELOX_WARP, lane = tid % VELOX_WARP;
    const int g = lane / 4, qd = lane % 4;
    const size_t head0 = static_cast<size_t>(t) * heads + static_cast<size_t>(kvh) * kSpG;
    // The group's queries, rotated as the cache's K, times scale * log2(e); per head the power of
    // two that brings its largest magnitude just below 2^14.
    for (int h = warp; h < kSpG; h += kSpWarps) {
        float x[kSpD / VELOX_WARP];
#pragma unroll
        for (int p = 0; p < kSpD / VELOX_WARP; ++p) x[p] = q[(head0 + h) * kSpD + lane + p * VELOX_WARP] * scale;
        kv_hadamard<kSpD / VELOX_WARP>(x, lane, norm);
        float amax = 0.0f;
#pragma unroll
        for (int p = 0; p < kSpD / VELOX_WARP; ++p) {
            x[p] *= kLog2e;
            qs[h * kSpD + lane + p * VELOX_WARP] = x[p];
            amax = fmaxf(amax, fabsf(x[p]));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if (lane == 0) {
            int e = 0;
            if (SPLIT && amax > 0.0f && amax < INFINITY) {
                int ex;
                frexpf(amax, &ex);  // amax < 2^ex
                e = max(-100, min(100, 14 - ex));
            }
            qe[h] = e;
        }
    }
    __syncthreads();
    uint32_t qh[16][2], ql[16][2];
    {
        const float sg = sp_pow2(qe[g]);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 x = *reinterpret_cast<const float4*>(qs + g * kSpD + 64 * qd + 4 * i);
            if (SPLIT) {
                sp_split(x.x * sg, x.y * sg, qh[i][0], ql[i][0]);
                sp_split(x.z * sg, x.w * sg, qh[i][1], ql[i][1]);
            } else {
                qh[i][0] = sp_pack(x.x, x.y);
                qh[i][1] = sp_pack(x.z, x.w);
                ql[i][0] = ql[i][1] = 0u;
            }
        }
    }
    // Score columns: heads 2 qd, 2 qd + 1.
    const float u0 = sp_pow2(-qe[2 * qd]), u1 = sp_pow2(-qe[2 * qd + 1]);
    constexpr float kPScale = SPLIT ? 256.0f : 1.0f;
    float o[16][4];
#pragma unroll
    for (int mt = 0; mt < 16; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;  // heads 2 qd, 2 qd + 1
    const float* list = sel + static_cast<size_t>(t) * sel_len;
    const size_t stride = static_cast<size_t>(kv_heads) * kSpRowNv;
    const unsigned char* kb = k + static_cast<size_t>(kvh) * kSpRowNv;
    const unsigned char* vb = v + static_cast<size_t>(kvh) * kSpRowNv;
    for (int base = warp * 16; base < sel_len; base += kSpWarps * 16) {
        const int mine = base + (lane & 15) < sel_len ? static_cast<int>(__float_as_uint(list[base + (lane & 15)])) : -1;
        const int jk0 = __shfl_sync(0xffffffffu, mine, g), jk1 = __shfl_sync(0xffffffffu, mine, g + 8);
        int jv[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) jv[e] = __shfl_sync(0xffffffffu, mine, 2 * qd + (e & 1) + 8 * (e >> 1));
        // Every byte this lane needs, requested at once.
        uint4 kr[2][2], vr[4];
        uint32_t ksc[2], vsc[4];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int j = r == 0 ? jk0 : jk1;
            const unsigned char* row = kb + static_cast<size_t>(j < 0 ? 0 : j) * stride;
            const uint4* p = reinterpret_cast<const uint4*>(row + 32 * qd);
            kr[r][0] = j >= 0 ? __ldg(p) : make_uint4(0u, 0u, 0u, 0u);
            kr[r][1] = j >= 0 ? __ldg(p + 1) : make_uint4(0u, 0u, 0u, 0u);
            ksc[r] = j >= 0 ? __ldg(reinterpret_cast<const uint32_t*>(row + kSpD / 2 + 4 * qd)) : 0u;
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const unsigned char* row = vb + static_cast<size_t>(jv[e] < 0 ? 0 : jv[e]) * stride;
            vr[e] = jv[e] >= 0 ? __ldg(reinterpret_cast<const uint4*>(row + 16 * g)) : make_uint4(0u, 0u, 0u, 0u);
            vsc[e] = jv[e] >= 0 ? __ldg(reinterpret_cast<const unsigned short*>(row + kSpD / 2 + 2 * g)) : 0u;
        }
        // Scores (log2 domain): rows keys g / g + 8, columns heads 2 qd, 2 qd + 1.
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int gi = 0; gi < 4; ++gi) {  // scale group 4 qd + gi: channel steps 4 gi .. 4 gi + 3
            const uint32_t s0 = sp_e4m3x2(((ksc[0] >> (8 * gi)) & 0xffu) * 0x101u);
            const uint32_t s1 = sp_e4m3x2(((ksc[1] >> (8 * gi)) & 0xffu) * 0x101u);
#pragma unroll
            for (int hw = 0; hw < 2; ++hw) {  // code word 2 gi + hw: channel steps 4 gi + 2 hw, + 1
                const int w = 2 * gi + hw;
                const uint32_t w0 = reinterpret_cast<const uint32_t*>(&kr[0][w / 4])[w % 4];
                const uint32_t w1 = reinterpret_cast<const uint32_t*>(&kr[1][w / 4])[w % 4];
                uint32_t c0[4], c1[4];
                sp_e2m1x8(w0, c0);
                sp_e2m1x8(w1, c1);
#pragma unroll
                for (int ii = 0; ii < 2; ++ii) {
                    const int i = 2 * w + ii;
                    const uint32_t a0 = sp_hmul2(c0[2 * ii], s0), a1 = sp_hmul2(c1[2 * ii], s1);
                    const uint32_t a2 = sp_hmul2(c0[2 * ii + 1], s0), a3 = sp_hmul2(c1[2 * ii + 1], s1);
                    sp_mma(s, a0, a1, a2, a3, qh[i][0], qh[i][1]);
                    if (SPLIT) sp_mma(s, a0, a1, a2, a3, ql[i][0], ql[i][1]);
                }
            }
        }
        s[0] = jk0 >= 0 ? s[0] * u0 : -INFINITY;
        s[1] = jk0 >= 0 ? s[1] * u1 : -INFINITY;
        s[2] = jk1 >= 0 ? s[2] * u0 : -INFINITY;
        s[3] = jk1 >= 0 ? s[3] * u1 : -INFINITY;
        float x0 = fmaxf(s[0], s[2]), x1 = fmaxf(s[1], s[3]);
#pragma unroll
        for (int off = 4; off < VELOX_WARP; off <<= 1) {
            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, off));
            x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, off));
        }
        const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
        const float z0 = n0 == -INFINITY ? 0.0f : n0, z1 = n1 == -INFINITY ? 0.0f : n1;
        const float c0 = exp2f(m0 - z0), c1 = exp2f(m1 - z1);
        m0 = n0, m1 = n1;
        const float p0 = exp2f(s[0] - z0), p1 = exp2f(s[1] - z1), p2 = exp2f(s[2] - z0), p3 = exp2f(s[3] - z1);
        l0 = l0 * c0 + p0 + p2;
        l1 = l1 * c1 + p1 + p3;
#pragma unroll
        for (int mt = 0; mt < 16; ++mt) {
            o[mt][0] *= c0, o[mt][1] *= c1, o[mt][2] *= c0, o[mt][3] *= c1;
        }
        // P^T in the B layout: keys 2 qd, 2 qd + 1 (and + 8) of head g.
        uint32_t ph01, ph23, pl01 = 0u, pl23 = 0u;
        if (SPLIT) {
            sp_split(p0 * kPScale, p1 * kPScale, ph01, pl01);
            sp_split(p2 * kPScale, p3 * kPScale, ph23, pl23);
        } else {
            ph01 = sp_pack(p0, p1);
            ph23 = sp_pack(p2, p3);
        }
        const uint32_t bh0 = sp_trans(ph01), bh1 = sp_trans(ph23);
        const uint32_t bl0 = SPLIT ? sp_trans(pl01) : 0u, bl1 = SPLIT ? sp_trans(pl23) : 0u;
        // Scales of keys (2q, 2q + 1) and (2q + 8, 2q + 9) for channel groups 2 g and 2 g + 1.
        uint32_t sc01[2], sc23[2];
#pragma unroll
        for (int gi = 0; gi < 2; ++gi) {
            sc01[gi] = sp_e4m3x2(((vsc[0] >> (8 * gi)) & 0xffu) | (((vsc[1] >> (8 * gi)) & 0xffu) << 8));
            sc23[gi] = sp_e4m3x2(((vsc[2] >> (8 * gi)) & 0xffu) | (((vsc[3] >> (8 * gi)) & 0xffu) << 8));
        }
#pragma unroll
        for (int w = 0; w < 4; ++w) {  // code bytes 4 w .. 4 w + 3: tiles mt = 4 w ..
            const uint32_t v0 = reinterpret_cast<const uint32_t*>(&vr[0])[w];
            const uint32_t v1 = reinterpret_cast<const uint32_t*>(&vr[1])[w];
            const uint32_t v2 = reinterpret_cast<const uint32_t*>(&vr[2])[w];
            const uint32_t v3 = reinterpret_cast<const uint32_t*>(&vr[3])[w];
            // Byte b of lo*: low nibble from the first key, high nibble from the second (row g);
            // hi*: their high nibbles (row g + 8).
            uint32_t lo01[4], hi01[4], lo23[4], hi23[4];
            sp_e2m1x8((v0 & 0x0f0f0f0fu) | ((v1 << 4) & 0xf0f0f0f0u), lo01);
            sp_e2m1x8(((v0 >> 4) & 0x0f0f0f0fu) | (v1 & 0xf0f0f0f0u), hi01);
            sp_e2m1x8((v2 & 0x0f0f0f0fu) | ((v3 << 4) & 0xf0f0f0f0u), lo23);
            sp_e2m1x8(((v2 >> 4) & 0x0f0f0f0fu) | (v3 & 0xf0f0f0f0u), hi23);
            const uint32_t s01 = sc01[w / 2], s23 = sc23[w / 2];  // group 2 g + mt / 8
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int mt = 4 * w + b;
                const uint32_t a0 = sp_hmul2(lo01[b], s01), a1 = sp_hmul2(hi01[b], s01);
                const uint32_t a2 = sp_hmul2(lo23[b], s23), a3 = sp_hmul2(hi23[b], s23);
                sp_mma(o[mt], a0, a1, a2, a3, bh0, bh1);
                if (SPLIT) sp_mma(o[mt], a0, a1, a2, a3, bl0, bl1);
            }
        }
    }
    // Merge the warps in order: a common maximum per head, then the rescaled sums.
#pragma unroll
    for (int off = 4; off < VELOX_WARP; off <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, off);
        l1 += __shfl_xor_sync(0xffffffffu, l1, off);
    }
    if (g == 0) {
        wm[warp][2 * qd] = m0, wm[warp][2 * qd + 1] = m1;
        wl[warp][2 * qd] = l0, wl[warp][2 * qd + 1] = l1;
    }
    __syncthreads();
    float mx0 = -INFINITY, mx1 = -INFINITY, lt0 = 0.0f, lt1 = 0.0f;
#pragma unroll
    for (int w = 0; w < kSpWarps; ++w) mx0 = fmaxf(mx0, wm[w][2 * qd]), mx1 = fmaxf(mx1, wm[w][2 * qd + 1]);
    const float v0 = mx0 == -INFINITY ? 0.0f : mx0, v1 = mx1 == -INFINITY ? 0.0f : mx1;
#pragma unroll
    for (int w = 0; w < kSpWarps; ++w) {
        lt0 += wl[w][2 * qd] * exp2f(wm[w][2 * qd] - v0);
        lt1 += wl[w][2 * qd + 1] * exp2f(wm[w][2 * qd + 1] - v1);
    }
    constexpr float kPInv = 1.0f / kPScale;
    const float f0 = exp2f(m0 - v0) / (lt0 > 0.0f ? lt0 : 1.0f) * kPInv;
    const float f1 = exp2f(m1 - v1) / (lt1 > 0.0f ? lt1 : 1.0f) * kPInv;
    for (int w = 0; w < kSpWarps; ++w) {
        if (warp == w) {
#pragma unroll
            for (int mt = 0; mt < 16; ++mt) {
                const int d = 32 * g + 2 * mt;
                float* h0 = os + (2 * qd) * kSpOPad + d;
                float* h1 = os + (2 * qd + 1) * kSpOPad + d;
                if (w == 0) {
                    h0[0] = o[mt][0] * f0, h1[0] = o[mt][1] * f1, h0[1] = o[mt][2] * f0, h1[1] = o[mt][3] * f1;
                } else {
                    h0[0] += o[mt][0] * f0, h1[0] += o[mt][1] * f1, h0[1] += o[mt][2] * f0, h1[1] += o[mt][3] * f1;
                }
            }
        }
        __syncthreads();
    }
    // V rows are rotated: the output is H times the normalised accumulator.
    for (int h = warp; h < kSpG; h += kSpWarps) {
        float x[kSpD / VELOX_WARP];
#pragma unroll
        for (int p = 0; p < kSpD / VELOX_WARP; ++p) x[p] = os[h * kSpOPad + lane + p * VELOX_WARP];
        kv_hadamard<kSpD / VELOX_WARP>(x, lane, norm);
#pragma unroll
        for (int p = 0; p < kSpD / VELOX_WARP; ++p) out[(head0 + h) * kSpD + lane + p * VELOX_WARP] = x[p];
    }
}

}  // namespace

// attention_sparse over an FP8 cache (rows rotated as velox_core::kv describes) for head_dim 256
// and heads == 8 * kv_heads; anything else is VELOX_ERR_UNSUPPORTED. pp, when not null, holds the
// staged cache pointers (graph steps).
extern "C" int velox_4090_attention_sparse_fp8(const float* q, const unsigned char* k, const unsigned char* v,
                                               const float* sel, int sel_len, float* out, int tokens, int heads,
                                               int kv_heads, int head_dim, float scale, float norm,
                                               const long long* pp) {
    if (head_dim != kSpD || kv_heads < 1 || heads != kSpG * kv_heads || tokens < 1 || tokens > 65535 ||
        sel_len < 1 || kv_row_bytes(VELOX_KV_FP8, head_dim) != kSpRow)
        return VELOX_ERR_UNSUPPORTED;
    sparse_attn_fp8_kernel<<<dim3(kv_heads, tokens), kSpThreads>>>(q, k, v, sel, sel_len, out, heads, kv_heads, scale,
                                                                   norm, pp);
    return velox_launch_status();
}

// attention_sparse over an NVFP4 cache for head_dim 256 and heads == 8 * kv_heads (Qwen4-35B-A3B's
// QSA layers at prefill widths); anything else is VELOX_ERR_UNSUPPORTED. `split`: the exact
// two-term products (AttnPrecision::Exact), else f16 Q and P (AttnPrecision::F16). pp, when not
// null, holds the staged cache pointers (graph steps).
extern "C" int velox_4090_attention_sparse_nvfp4(const float* q, const unsigned char* k, const unsigned char* v,
                                                 const float* sel, int sel_len, float* out, int tokens, int heads,
                                                 int kv_heads, int head_dim, float scale, float norm, int split,
                                                 const long long* pp) {
    if (head_dim != kSpD || kv_heads < 1 || heads != kSpG * kv_heads || tokens < 1 || tokens > 65535 ||
        sel_len < 1 || kv_row_bytes(VELOX_KV_NVFP4, head_dim) != kSpRowNv)
        return VELOX_ERR_UNSUPPORTED;
    const dim3 grid(kv_heads, tokens);
    if (split)
        sparse_attn_nvfp4_kernel<true><<<grid, kSpThreads>>>(q, k, v, sel, sel_len, out, heads, kv_heads, scale, norm, pp);
    else
        sparse_attn_nvfp4_kernel<false><<<grid, kSpThreads>>>(q, k, v, sel, sel_len, out, heads, kv_heads, scale, norm, pp);
    return velox_launch_status();
}
