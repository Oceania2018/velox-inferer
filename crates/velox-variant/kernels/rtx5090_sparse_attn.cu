// RTX 5090 QSA sparse attention (attention_sparse) for prefill chunks over an FP8 cache, head_dim
// 256 and 8 query heads per KV head: tensor-core version of velox_portable_attention_sparse.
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
// The fragments read the FP8 rows straight from global memory (each byte by one lane, no shared
// memory): the channel order inside a product is free, so the score product walks the channels in
// the order that makes a lane's codes contiguous (Q follows the same order), and the value
// product's output rows are a permutation of the channels undone at the store.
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

}  // namespace

// attention_sparse over an FP8 cache (rows rotated as velox_core::kv describes) for head_dim 256
// and heads == 8 * kv_heads; anything else is VELOX_ERR_UNSUPPORTED. pp, when not null, holds the
// staged cache pointers (graph steps).
extern "C" int velox_5090_attention_sparse_fp8(const float* q, const unsigned char* k, const unsigned char* v,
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
