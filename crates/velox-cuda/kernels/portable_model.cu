// Portable kernels for transformer/hybrid models: quantized-weight linear and embedding, sigmoid
// gating, causal depthwise convolution and the Gated DeltaNet recurrence. Simple and correct on
// every supported architecture; hardware branches replace them with tuned kernels.
#include <math.h>
#include <algorithm>
#include <vector>
#include <cuda_fp16.h>
#include <stdint.h>

#include "ggml_tables.cuh"
#include "velox_common.cuh"

// Weight formats; must match velox_cuda::portable::FORMAT_*.
#define VELOX_FMT_F32 0
#define VELOX_FMT_BF16 1
#define VELOX_FMT_FP8_ROW_BF16 2
#define VELOX_FMT_NVFP4 3
#define VELOX_FMT_Q4 4
#define VELOX_FMT_Q5 5
#define VELOX_FMT_Q6 6
#define VELOX_FMT_Q8 7
#define VELOX_FMT_IQ3_XXS 8
// GGML block types: base + position in velox_core::ggml::GgmlType::ALL
// (q2_k, q4_k, iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq4_xs, q2_0, iq4_nl, q6_k, q8_0, iq1_s).
#define VELOX_FMT_GGML_BASE 16
#define VELOX_FMT_GGML_END 30

namespace {

struct WDesc {
    const uint8_t* base;
    int format;
    long long n;  // parent rows
    long long k;
};

__device__ __forceinline__ long long align256(long long x) { return (x + 255) / 256 * 256; }

__device__ __forceinline__ float bf16_to_f32(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }

__device__ __forceinline__ float e4m3fn_to_f32(uint8_t b) {
    const int e = (b >> 3) & 0xf, m = b & 7;
    float v;
    if (e == 0) v = ldexpf(static_cast<float>(m), -9);
    else if (e == 15 && m == 7) v = __int_as_float(0x7fc00000);
    else v = ldexpf(1.0f + m * 0.125f, e - 7);
    return (b & 0x80) ? -v : v;
}

__device__ __forceinline__ float e2m1_to_f32(uint8_t c) {
    const float t[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = t[c & 7];
    return (c & 8) ? -v : v;
}

__device__ __forceinline__ long long nvfp4_scale_offset(long long n, long long g, long long k) {
    const long long k_tiles = k / 64;
    const long long row_tile = n / 128, row_inner = n % 128, scale_tile = g / 4, scale_lane = g % 4;
    return (row_tile * k_tiles + scale_tile) * 512 + (row_inner % 32) * 16 + (row_inner / 32) * 4 + scale_lane;
}

// llama.cpp iq3xxs_grid (ggml-common.h, MIT): four magnitudes per entry, little-endian bytes.
__constant__ uint32_t kIq3XxsGrid[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};

// iq3_xxs_planar_v1, as velox_core::format::iq3_xxs_at documents: a [n, k/256, 96] code plane, then
// the 256-byte aligned binary16 block scales [n, k/256].
__device__ float iq3_xxs_at(const WDesc& d, long long row, long long col) {
    const long long blocks = d.k / 256;
    const long long bi = row * blocks + col / 256;
    const uint8_t* code = d.base + bi * 96;
    const uint8_t* sp = d.base + align256(d.n * blocks * 96) + 2 * bi;
    const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(sp[0] | (sp[1] << 8))));
    const int s = static_cast<int>(col % 256) / 32, j = static_cast<int>(col % 32), e = j / 4;
    const uint32_t g = kIq3XxsGrid[code[16 * (e / 2) + 2 * s + (e & 1)]];
    const float magnitude = static_cast<float>((g >> (8 * (j & 3))) & 0xff);
    // Little-endian u64 lane words, read byte-wise: the view's base need not be 8-byte aligned.
    auto lane = [code](int q) {
        uint64_t w = 0;
        for (int b = 7; b >= 0; --b) w = (w << 8) | code[64 + 8 * q + b];
        return w;
    };
    const uint32_t sign7 = static_cast<uint32_t>(lane(j / 8) >> (7 * s)) & 127u;
    const uint32_t sign8 = sign7 | ((__popc(sign7) & 1u) << 7);
    const uint32_t ls = static_cast<uint32_t>(lane(s / 2) >> (56 + 4 * (s & 1))) & 15u;
    const float v = magnitude * scale * (0.25f + 0.5f * static_cast<float>(ls));
    return (sign8 >> (j & 7)) & 1u ? -v : v;
}

// GGML blocks (ggml_block_v1): a row is k / ggml_block_values(t) consecutive blocks of one type,
// as velox_core::ggml documents; decoding follows ggml's dequantize_row_* operation for operation.
// Block sizes are not multiples of 4, so multi-byte fields are assembled from bytes.
__host__ __device__ __forceinline__ int ggml_block_bytes(int t) {
    switch (t) {
        case 0: return 84;
        case 1: return 144;
        case 2: return 56;
        case 3: return 66;
        case 4: return 74;
        case 5: return 82;
        case 6: return 98;
        case 7: return 110;
        case 8: return 136;
        case 9: return 18;
        case 10: return 18;
        case 11: return 210;
        case 13: return 50;
        default: return 34;
    }
}

// Values per block: 256 (K-quant and i-quant super-blocks), 64 (Q2_0) or 32 (IQ4_NL, Q8_0).
__host__ __device__ __forceinline__ int ggml_block_values(int t) {
    switch (t) {
        case 9: return 64;
        case 10:
        case 12: return 32;
        default: return 256;
    }
}

__device__ __forceinline__ float ggml_f16(const uint8_t* p) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(p[0] | (p[1] << 8))));
}
__device__ __forceinline__ uint32_t ggml_u16(const uint8_t* p) { return p[0] | (static_cast<uint32_t>(p[1]) << 8); }
__device__ __forceinline__ uint32_t ggml_u32(const uint8_t* p) {
    return p[0] | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}
__device__ __forceinline__ uint32_t ggml_byte(uint64_t e, int j) { return static_cast<uint32_t>(e >> (8 * j)) & 0xffu; }
__device__ __forceinline__ float ggml_sign(uint32_t signs, int j) { return (signs >> j) & 1u ? -1.0f : 1.0f; }

// Value v (0 .. ggml_block_values(T) - 1) of one block x of type T (VELOX_FMT_GGML_BASE + T).
template <int T>
__device__ __forceinline__ float ggml_value(const uint8_t* __restrict__ x, int v) {
    const int ib = v / 32, j = v % 32, l = j / 8, jj = j % 8;
    if (T == 0) {  // Q2_K: scales[16] | qs[64] | d | dmin
        const int n = v / 128, w = v % 128, sh = 2 * (w / 32), h = (w % 32) / 16;
        const uint32_t sc = x[n * 8 + (w / 32) * 2 + h];
        const float dl = ggml_f16(x + 80) * static_cast<float>(sc & 0xf);
        const float ml = ggml_f16(x + 82) * static_cast<float>(sc >> 4);
        return dl * static_cast<float>((x[16 + 32 * n + (w % 32)] >> sh) & 3) - ml;
    } else if (T == 1) {  // Q4_K: d | dmin | scales[12] | qs[128]
        const int c = v / 64, hi = (v % 64) / 32, s = 2 * c + hi;
        const uint8_t* q = x + 4;
        uint32_t sc, m;
        if (s < 4) {
            sc = q[s] & 63, m = q[s + 4] & 63;
        } else {
            sc = (q[s + 4] & 0xf) | ((q[s - 4] >> 6) << 4);
            m = (q[s + 4] >> 4) | ((q[s] >> 6) << 4);
        }
        const uint32_t b = x[16 + 32 * c + v % 32];
        const float d1 = ggml_f16(x) * static_cast<float>(sc), m1 = ggml_f16(x + 2) * static_cast<float>(m);
        return d1 * static_cast<float>(hi ? b >> 4 : b & 0xf) - m1;
    } else if (T == 2) {  // IQ1_M: qs[32] | qh[16] | scales[8]
        const uint32_t s0 = ggml_u16(x + 48), s1 = ggml_u16(x + 50), s2 = ggml_u16(x + 52), s3 = ggml_u16(x + 54);
        const uint32_t dbits = (s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000);
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(dbits)));
        const uint32_t w = ggml_u16(x + 48 + 2 * (ib / 2));
        const float dl = d * static_cast<float>(2 * ((w >> (6 * (ib % 2) + (l < 2 ? 0 : 3))) & 7) + 1);
        const uint32_t qh = x[32 + 2 * ib + l / 2];
        const uint32_t idx = x[4 * ib + l] | ((qh << (l % 2 ? 4 : 8)) & 0x700);
        const float delta = qh & (l % 2 ? 0x80 : 0x08) ? -0.125f : 0.125f;
        const float g = static_cast<float>(static_cast<int8_t>(ggml_byte(kIq1SGrid[idx], jj)));
        return dl * (g + delta);
    } else if (T == 3) {  // IQ2_XXS: d | per 32: 4 grid bytes, u32 of 4 x 7 sign bits + scale
        const uint32_t a1 = ggml_u32(x + 6 + 8 * ib);
        const float db = ggml_f16(x) * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
        const uint64_t grid = kIq2XxsGrid[x[2 + 8 * ib + l]];
        return db * static_cast<float>(ggml_byte(grid, jj)) * ggml_sign(kKsignsIq2xs[(a1 >> (7 * l)) & 127], jj);
    } else if (T == 4) {  // IQ2_XS: d | qs[32] u16 | scales[8]
        const uint32_t s = x[66 + ib];
        const float db = ggml_f16(x) * (0.5f + static_cast<float>(l < 2 ? s & 0xf : s >> 4)) * 0.25f;
        const uint32_t q = ggml_u16(x + 2 + 2 * (4 * ib + l));
        return db * static_cast<float>(ggml_byte(kIq2XsGrid[q & 511], jj)) * ggml_sign(kKsignsIq2xs[q >> 9], jj);
    } else if (T == 5) {  // IQ2_S: d | qs[32] | signs[32] | qh[8] | scales[8]
        const uint32_t s = x[74 + ib];
        const float db = ggml_f16(x) * (0.5f + static_cast<float>(l < 2 ? s & 0xf : s >> 4)) * 0.25f;
        const uint32_t idx = x[2 + 4 * ib + l] | ((static_cast<uint32_t>(x[66 + ib]) << (8 - 2 * l)) & 0x300);
        return db * static_cast<float>(ggml_byte(kIq2SGrid[idx], jj)) * ggml_sign(x[34 + 4 * ib + l], jj);
    } else if (T == 6) {  // IQ3_XXS: d | qs[64] | 8 u32 of 4 x 7 sign bits + scale
        const uint32_t aux = ggml_u32(x + 66 + 4 * ib);
        const float db = ggml_f16(x) * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint32_t grid = kIq3XxsGrid[x[2 + 8 * ib + 2 * l + jj / 4]];
        return db * static_cast<float>(ggml_byte(grid, jj % 4)) * ggml_sign(kKsignsIq2xs[(aux >> (7 * l)) & 127], jj);
    } else if (T == 7) {  // IQ3_S: d | qs[64] | qh[8] | signs[32] | scales[4]
        const uint32_t s = x[106 + ib / 2];
        const float db = ggml_f16(x) * static_cast<float>(1 + 2 * (ib % 2 ? s >> 4 : s & 0xf));
        const uint32_t qh = x[66 + ib];
        const uint32_t idx = jj < 4 ? x[2 + 8 * ib + 2 * l] | ((qh << (8 - 2 * l)) & 256)
                                    : x[3 + 8 * ib + 2 * l] | ((qh << (7 - 2 * l)) & 256);
        return db * static_cast<float>(ggml_byte(kIq3SGrid[idx], jj % 4)) * ggml_sign(x[74 + 4 * ib + l], jj);
    } else if (T == 8) {  // IQ4_XS: d | scales_h u16 | scales_l[4] | qs[128]
        const int ls = static_cast<int>((x[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) |
                       (static_cast<int>((ggml_u16(x + 2) >> (2 * ib)) & 3) << 4);
        const float dl = ggml_f16(x) * static_cast<float>(ls - 32);
        const uint32_t b = x[8 + 16 * ib + j % 16];
        return dl * static_cast<float>(kValuesIq4nl[j < 16 ? b & 0xf : b >> 4]);
    } else if (T == 9) {  // Q2_0 (64 values): d | qs[16], codes 0..3 meaning -1, 0, +1, +2
        const int q = (x[2 + v / 4] >> (2 * (v % 4))) & 3;
        return static_cast<float>(q - 1) * ggml_f16(x);
    } else if (T == 10) {  // IQ4_NL (32 values): d | qs[16]
        const uint32_t b = x[2 + v % 16];
        return ggml_f16(x) * static_cast<float>(kValuesIq4nl[v < 16 ? b & 0xf : b >> 4]);
    } else if (T == 11) {  // Q6_K: ql[128] | qh[64] | scales[16] (int8) | d
        const int n = v / 128, quarter = (v % 128) / 32, l2 = v % 32;
        const uint32_t lo = x[64 * n + 32 * (quarter & 1) + l2];
        const uint32_t hi = (x[128 + 32 * n + l2] >> (2 * quarter)) & 3;
        const int q = static_cast<int>((quarter < 2 ? lo & 0xf : lo >> 4) | (hi << 4)) - 32;
        const float sc = static_cast<float>(static_cast<int8_t>(x[192 + 8 * n + l2 / 16 + 2 * quarter]));
        return ggml_f16(x + 208) * sc * static_cast<float>(q);
    } else if (T == 12) {  // Q8_0 (32 values): d | qs[32] (int8)
        return static_cast<float>(static_cast<int8_t>(x[2 + v])) * ggml_f16(x);
    } else {  // IQ1_S: d | qs[32] | qh[8] (u16: index bits 0..11, sub-scale 12..14, delta sign 15)
        const uint32_t qh = ggml_u16(x + 34 + 2 * ib);
        const float dl = ggml_f16(x) * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
        const uint32_t idx = x[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8);
        const float delta = qh & 0x8000 ? -0.125f : 0.125f;
        const float g = static_cast<float>(static_cast<int8_t>(ggml_byte(kIq1SGrid[idx], jj)));
        return dl * (g + delta);
    }
}

__device__ float ggml_at(const WDesc& d, long long row, long long col) {
    const int t = d.format - VELOX_FMT_GGML_BASE;
    const long long bb = ggml_block_bytes(t), bv = ggml_block_values(t);
    const uint8_t* x = d.base + (row * (d.k / bv) + col / bv) * bb;
    const int v = static_cast<int>(col % bv);
    switch (t) {
        case 0: return ggml_value<0>(x, v);
        case 1: return ggml_value<1>(x, v);
        case 2: return ggml_value<2>(x, v);
        case 3: return ggml_value<3>(x, v);
        case 4: return ggml_value<4>(x, v);
        case 5: return ggml_value<5>(x, v);
        case 6: return ggml_value<6>(x, v);
        case 7: return ggml_value<7>(x, v);
        case 8: return ggml_value<8>(x, v);
        case 9: return ggml_value<9>(x, v);
        case 10: return ggml_value<10>(x, v);
        case 11: return ggml_value<11>(x, v);
        case 12: return ggml_value<12>(x, v);
        default: return ggml_value<13>(x, v);
    }
}

// Decoded W[row, col] of the parent matrix.
__device__ float weight_at(const WDesc& d, long long row, long long col) {
    if (d.format >= VELOX_FMT_GGML_BASE) return ggml_at(d, row, col);
    switch (d.format) {
        case VELOX_FMT_F32:
            return reinterpret_cast<const float*>(d.base)[row * d.k + col];
        case VELOX_FMT_BF16:
            return bf16_to_f32(reinterpret_cast<const uint16_t*>(d.base)[row * d.k + col]);
        case VELOX_FMT_FP8_ROW_BF16: {
            const uint8_t* s = d.base + align256(d.n * d.k) + 2 * row;
            return e4m3fn_to_f32(d.base[row * d.k + col]) * bf16_to_f32(static_cast<uint16_t>(s[0] | (s[1] << 8)));
        }
        case VELOX_FMT_Q4:
        case VELOX_FMT_Q5:
        case VELOX_FMT_Q6:
        case VELOX_FMT_Q8: {  // row_split_k128_v1
            const int bits = d.format == VELOX_FMT_Q4 ? 4 : d.format == VELOX_FMT_Q5 ? 5 : d.format == VELOX_FMT_Q6 ? 6 : 8;
            const int group = bits == 8 ? 32 : 64;
            const int high = bits == 5 ? 8 : bits == 6 ? 16 : 0;
            const long long gpr = (d.k + 127) / 128 * 128 / group;
            const long long groups = d.n * gpr;
            const long long high_off = align256(groups * 32);
            const long long scale_off = high_off + align256(groups * high);
            const long long gi = row * gpr + col / group;
            const int lane = static_cast<int>(col % group);
            uint32_t u;
            if (bits == 8) {
                u = d.base[gi * 32 + lane];
            } else {
                const uint8_t byte = d.base[gi * 32 + lane / 2];
                u = (lane & 1) ? (byte >> 4) : (byte & 0xf);
            }
            const int hb = high > 0 ? bits - 4 : 0;  // Q5: 1, Q6: 2; Q4/Q8 have no high plane
            for (int j = 0; j < hb; ++j) {
                const int t = lane * hb + j;
                u |= static_cast<uint32_t>((d.base[high_off + gi * high + t / 8] >> (t % 8)) & 1) << (4 + j);
            }
            const int q = u >= (1u << (bits - 1)) ? static_cast<int>(u) - (1 << bits) : static_cast<int>(u);
            const uint8_t* s = d.base + scale_off + 2 * gi;
            return __half2float(__ushort_as_half(static_cast<unsigned short>(s[0] | (s[1] << 8)))) * static_cast<float>(q);
        }
        case VELOX_FMT_IQ3_XXS:
            return iq3_xxs_at(d, row, col);
        default: {  // NVFP4
            const uint8_t byte = d.base[(row * d.k + col) / 2];
            const uint8_t code = (col & 1) ? (byte >> 4) : (byte & 0xf);
            const long long scale_plane = align256(d.n * d.k / 2);
            const float scale = e4m3fn_to_f32(d.base[scale_plane + nvfp4_scale_offset(row, col / 16, d.k)]);
            const float divisor = *reinterpret_cast<const float*>(d.base + scale_plane + d.n * d.k / 16);
            return e2m1_to_f32(code) * scale / divisor;
        }
    }
}

// Whole pieces of a weight row at a time, for the tiled kernels: the same bits as weight_at, which decodes
// one value per call (two loads and, for NVFP4, a division each).

// NVFP4 codes c (sign | 2-bit exponent | mantissa) times scale over divisor: code * scale is exact, and
// every magnitude is 1 or 1.5 times a power of two, so two divisions serve all 16 codes of a scale.
struct NvScale {
    float one, three_halves;
};
__device__ __forceinline__ NvScale nv_scale(float scale, float divisor) {
    return {scale / divisor, 1.5f * scale / divisor};
}
__device__ __forceinline__ float nv_value(uint32_t c, const NvScale& s) {
    const uint32_t e = (c >> 1) & 3u;
    const float v = ((c & 1u) != 0u && e != 0u ? s.three_halves : s.one) * __uint_as_float((e + 126u) << 23);
    return __uint_as_float(((c & 7u) != 0u ? __float_as_uint(v) : 0u) | ((c & 8u) << 28));
}

// Columns [col, col + 4) of a row into out[4]; col a multiple of 4, d.base 4-byte aligned.
template <int F>
__device__ __forceinline__ void weight_x4(const WDesc& d, long long row, long long col, float* out) {
    if (F == VELOX_FMT_FP8_ROW_BF16) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(d.base + row * d.k + col);
        const float scale = bf16_to_f32(reinterpret_cast<const uint16_t*>(d.base + align256(d.n * d.k))[row]);
#pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = e4m3fn_to_f32(static_cast<uint8_t>(w >> (8 * i))) * scale;
    } else if (F == VELOX_FMT_NVFP4) {
        const uint32_t w = *reinterpret_cast<const uint16_t*>(d.base + (row * d.k + col) / 2);
        const long long plane = align256(d.n * d.k / 2);
        const NvScale s = nv_scale(e4m3fn_to_f32(d.base[plane + nvfp4_scale_offset(row, col / 16, d.k)]),
                                   *reinterpret_cast<const float*>(d.base + plane + d.n * d.k / 16));
#pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = nv_value((w >> (4 * i)) & 15u, s);
    } else if (F == VELOX_FMT_BF16) {
        const uint2 w = *reinterpret_cast<const uint2*>(d.base + 2 * (row * d.k + col));
        out[0] = __uint_as_float(w.x << 16), out[1] = __uint_as_float(w.x & 0xffff0000u);
        out[2] = __uint_as_float(w.y << 16), out[3] = __uint_as_float(w.y & 0xffff0000u);
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = weight_at(d, row, col + i);
    }
}

// The format weight_x4 has a path for, or -1 (weight_at).
int weight_x4_format(const WDesc& d) {
    if (d.format == VELOX_FMT_BF16) return d.k % 16 == 0 && reinterpret_cast<uintptr_t>(d.base) % 8 == 0 ? d.format : -1;
    const bool fits = d.k % 16 == 0 && reinterpret_cast<uintptr_t>(d.base) % 4 == 0;
    return fits && (d.format == VELOX_FMT_FP8_ROW_BF16 || d.format == VELOX_FMT_NVFP4) ? d.format : -1;
}

// y[m, rows] = x[m, k] . W[row_begin + r, :]^T, one warp per output element.
__global__ void linear_kernel(const float* __restrict__ x, WDesc w, long long row_begin, int rows, int m,
                              float* __restrict__ y) {
    const int r = blockIdx.x * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP;
    const int lane = threadIdx.x % VELOX_WARP;
    if (r >= rows) return;
    for (int i = blockIdx.y; i < m; i += gridDim.y) {
        const float* xr = x + static_cast<size_t>(i) * w.k;
        float acc = 0.0f;
        for (long long c = lane; c < w.k; c += VELOX_WARP) acc += xr[c] * weight_at(w, row_begin + r, c);
        acc = velox_warp_sum(acc);
        if (lane == 0) y[static_cast<size_t>(i) * rows + r] = acc;
    }
}

// Tiled y[m, rows] = x . W^T for larger m: each 64x64 output tile decodes its weight tile once
// into shared memory per K step, so weights are read m/64 times instead of m times.
constexpr int kTile = 64, kTileK = 16;

template <int F>
__global__ void __launch_bounds__(256)
linear_tiled_kernel(const float* __restrict__ x, WDesc w, long long row_begin, int rows, int m, float* __restrict__ y,
                    long long k_split) {
    // Split-K: block z covers [z * k_split, (z + 1) * k_split) and writes its own [m, rows] slice.
    const long long k_begin = blockIdx.z * k_split;
    const long long k_end = k_begin + k_split < w.k ? k_begin + k_split : w.k;
    y += static_cast<size_t>(blockIdx.z) * m * rows;
    __shared__ __align__(16) float Xs[kTileK][kTile + 4];
    __shared__ __align__(16) float Ws[kTileK][kTile + 4];
    const int t = threadIdx.x;
    const int m0 = blockIdx.y * kTile, n0 = blockIdx.x * kTile;
    const int lr = t / 4, lk = (t % 4) * 4;
    const int ty = t / 16, tx = t % 16;
    float acc[4][4] = {};
    for (long long k0 = k_begin; k0 < k_end; k0 += kTileK) {
        float wv[4] = {};
        // Weights of one format are read whole pieces at a time; k_split is a multiple of 16 there.
        if (F >= 0 && n0 + lr < rows && k0 + lk < k_end) weight_x4<F>(w, row_begin + n0 + lr, k0 + lk, wv);
        // Of these formats k is a multiple of 16 (weight_x4_format), so only x's own alignment remains to check.
        const bool whole = F >= 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0;
        float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (whole && m0 + lr < m && k0 + lk < k_end) xv = *reinterpret_cast<const float4*>(x + static_cast<size_t>(m0 + lr) * w.k + k0 + lk);
        const float xp[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const long long kk = k0 + lk + i;
            const int xm = m0 + lr, wn = n0 + lr;
            Xs[lk + i][lr] = whole ? xp[i] : (xm < m && kk < k_end) ? x[static_cast<size_t>(xm) * w.k + kk] : 0.0f;
            Ws[lk + i][lr] = F >= 0 ? wv[i] : (wn < rows && kk < k_end) ? weight_at(w, row_begin + wn, kk) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kTileK; ++kk) {
            const float4 av = *reinterpret_cast<const float4*>(&Xs[kk][ty * 4]);
            const float4 bv = *reinterpret_cast<const float4*>(&Ws[kk][tx * 4]);
            const float a[4] = {av.x, av.y, av.z, av.w}, b[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = m0 + ty * 4 + i;
        if (r >= m) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = n0 + tx * 4 + j;
            if (c < rows) y[static_cast<size_t>(r) * rows + c] = acc[i][j];
        }
    }
}

// Skinny y[m, rows] = x . W^T for many tokens and few rows (rows <= 16 * TN, e.g. the GDN a | b
// projection, 96 rows): a block covers every output row for 64 tokens, so x is read once rather
// than once per 64 rows. Each thread keeps 8 x TN sums and reads its operands as float4 / float2
// (5 shared loads per 48 FMAs at TN = 6), capped at 128 registers: four blocks per SM hide the
// global loads better than unbounded registers do (61 against 87 us for [96, 5120] at m = 2048 on
// an RTX 5090). Split K fills the GPU as in linear_tiled_kernel. x rows
// are read as float4: k must be a multiple of 4 and x 16-byte aligned.
constexpr int kSkM = 64, kSkK = 32, kSkThreads = 128;

// W[row, col] for the formats the skinny kernel takes (f32, bf16), decoded inline: weight_at would
// bring every GGML decoder into the kernel and its registers. FP8 rows re-reading their scale per
// element ran slower than the tiled kernel, so they stay there.
template <int FMT>
__device__ __forceinline__ float skinny_w(const WDesc& d, long long row, long long col) {
    if (FMT == VELOX_FMT_F32) return reinterpret_cast<const float*>(d.base)[row * d.k + col];
    return bf16_to_f32(reinterpret_cast<const uint16_t*>(d.base)[row * d.k + col]);
}

template <int TN, int FMT>
__global__ void __launch_bounds__(kSkThreads, 4)
linear_skinny_kernel(const float* __restrict__ x, WDesc w, long long row_begin, int rows, int m, float* __restrict__ y,
                     long long k_split) {
    constexpr int BN = 16 * TN;
    const long long k_begin = blockIdx.z * k_split;
    const long long k_end = k_begin + k_split < w.k ? k_begin + k_split : w.k;
    y += static_cast<size_t>(blockIdx.z) * m * rows;
    // [k][token] and [k][row]: pitches keep float4 / float2 reads aligned.
    __shared__ __align__(16) float Xs[kSkK][kSkM + 4];
    __shared__ __align__(16) float Ws[kSkK][BN + 2];
    const int t = threadIdx.x;
    const int m0 = blockIdx.y * kSkM;
    const int ty = t / 16, tx = t % 16;  // tokens ty * 8.., rows tx * TN..
    float acc[8][TN] = {};
    for (long long k0 = k_begin; k0 < k_end; k0 += kSkK) {
        // x tile: 8 threads read one token's 32 K values as float4.
#pragma unroll
        for (int i = 0; i < kSkM * kSkK / 4 / kSkThreads; ++i) {
            const int e = i * kSkThreads + t, r = e / 8, c = (e % 8) * 4;
            const long long kk = k0 + c;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m0 + r < m && kk < k_end) v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(m0 + r) * w.k + kk);
            Xs[c][r] = v.x, Xs[c + 1][r] = v.y, Xs[c + 2][r] = v.z, Xs[c + 3][r] = v.w;
        }
#pragma unroll
        for (int i = 0; i < BN * kSkK / kSkThreads; ++i) {
            const int e = i * kSkThreads + t, r = e / kSkK, c = e % kSkK;
            const long long kk = k0 + c;
            Ws[c][r] = (r < rows && kk < k_end) ? skinny_w<FMT>(w, row_begin + r, kk) : 0.0f;
        }
        __syncthreads();
#pragma unroll 4
        for (int kk = 0; kk < kSkK; ++kk) {
            float a[8], b[TN];
            const float4 a0 = *reinterpret_cast<const float4*>(&Xs[kk][ty * 8]);
            const float4 a1 = *reinterpret_cast<const float4*>(&Xs[kk][ty * 8 + 4]);
            a[0] = a0.x, a[1] = a0.y, a[2] = a0.z, a[3] = a0.w, a[4] = a1.x, a[5] = a1.y, a[6] = a1.z, a[7] = a1.w;
#pragma unroll
            for (int j = 0; j < TN; j += 2) {
                const float2 v = *reinterpret_cast<const float2*>(&Ws[kk][tx * TN + j]);
                b[j] = v.x, b[j + 1] = v.y;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = m0 + ty * 8 + i;
        if (r >= m) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int c = tx * TN + j;
            if (c < rows) y[static_cast<size_t>(r) * rows + c] = acc[i][j];
        }
    }
}

// Row-split (q4/q5/q6/q8) rows: a block stages its row's three byte ranges (codes, high plane,
// scales; each contiguous) in shared memory with 16-byte loads, then decodes from there. The
// table is often host-mapped, where the cost is per PCIe transaction: one round of wide loads per
// row instead of several narrow ones per element.
__global__ void embed_rs_kernel(const uint32_t* __restrict__ ids, WDesc d, long long row_begin, float* __restrict__ out) {
    extern __shared__ __align__(16) uint8_t em_smem[];
    const int bits = d.format == VELOX_FMT_Q4 ? 4 : d.format == VELOX_FMT_Q5 ? 5 : d.format == VELOX_FMT_Q6 ? 6 : 8;
    const int group = bits == 8 ? 32 : 64;
    const int hb = bits == 5 ? 1 : bits == 6 ? 2 : 0;  // high-plane bits per element
    const int high = hb * group / 8;                   // high-plane bytes per group
    const long long gpr = (d.k + 127) / 128 * 128 / group;
    const long long groups = d.n * gpr;
    const long long high_off = align256(groups * 32), scale_off = high_off + align256(groups * high);
    const long long row = row_begin + ids[blockIdx.x];
    if (row < 0 || row >= d.n) {  // ids written on the device are not checked by the host
        for (long long c = threadIdx.x; c < d.k; c += blockDim.x) out[blockIdx.x * d.k + c] = 0.0f;
        return;
    }
    const int rg = static_cast<int>((d.k + group - 1) / group);  // groups of this row
    uint8_t* sc = em_smem;                                           // [rg * 32]
    uint8_t* sh = em_smem + (rg * 32 + 15) / 16 * 16;                // [rg * high]
    uint8_t* ss = sh + (rg * high + 15) / 16 * 16;                   // [rg * 2]
    const uint8_t* codes = d.base + row * gpr * 32;
    const uint8_t* hp = d.base + high_off + row * gpr * high;
    const uint8_t* scp = d.base + scale_off + row * gpr * 2;
    for (int i = threadIdx.x; i < rg * 2; i += blockDim.x)
        reinterpret_cast<uint4*>(sc)[i] = reinterpret_cast<const uint4*>(codes)[i];
    for (int i = threadIdx.x; i < rg * high / 8; i += blockDim.x)
        reinterpret_cast<uint2*>(sh)[i] = reinterpret_cast<const uint2*>(hp)[i];
    for (int i = threadIdx.x; i < rg; i += blockDim.x)
        reinterpret_cast<uint16_t*>(ss)[i] = reinterpret_cast<const uint16_t*>(scp)[i];
    __syncthreads();
    float* o = out + static_cast<long long>(blockIdx.x) * d.k;
    for (int e = threadIdx.x; e < d.k; e += blockDim.x) {
        const int g = e / group, le = e % group;
        uint32_t u;
        if (bits == 8) {
            u = sc[g * 32 + le];
        } else {
            const uint8_t byte = sc[g * 32 + le / 2];
            u = (le & 1) ? (byte >> 4) : (byte & 0xf);
        }
        for (int b = 0; b < hb; ++b) {
            const int t = le * hb + b;
            u |= static_cast<uint32_t>((sh[g * high + t / 8] >> (t % 8)) & 1) << (4 + b);
        }
        const int q = u >= (1u << (bits - 1)) ? static_cast<int>(u) - (1 << bits) : static_cast<int>(u);
        const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(ss[2 * g] | (ss[2 * g + 1] << 8))));
        o[e] = scale * static_cast<float>(q);
    }
}

// Block (token, column slice): a few tokens still spread over the whole GPU.
__global__ void embed_kernel(const uint32_t* __restrict__ ids, WDesc w, long long row_begin, float* __restrict__ out) {
    const long long row = row_begin + ids[blockIdx.x];
    const bool valid = row >= 0 && row < w.n;  // ids written on the device are not checked by the host
    for (long long c = static_cast<long long>(blockIdx.y) * blockDim.x + threadIdx.x; c < w.k;
         c += static_cast<long long>(gridDim.y) * blockDim.x)
        out[blockIdx.x * w.k + c] = valid ? weight_at(w, row, c) : 0.0f;
}

// embed_kernel for FP8-row and bf16 tables with 16-byte aligned rows: each thread reads 16 bytes (16
// FP8 codes or 8 bf16 values). A host-mapped table is read per PCIe transaction, and byte-wide
// reads left 2048 FP8 rows of 5120 at 4.7 ms on an RTX 5090.
template <int FMT>
__global__ void embed_vec_kernel(const uint32_t* __restrict__ ids, WDesc w, long long row_begin, float* __restrict__ out) {
    constexpr int per = FMT == VELOX_FMT_BF16 ? 8 : 16;  // values per 16-byte load
    const long long row = row_begin + ids[blockIdx.x];
    const bool valid = row >= 0 && row < w.n;
    const long long c0 = (static_cast<long long>(blockIdx.y) * blockDim.x + threadIdx.x) * per;
    if (c0 >= w.k) return;
    float v[per] = {};
    if (valid) {
        if (FMT == VELOX_FMT_BF16) {
            const uint4 q = *reinterpret_cast<const uint4*>(w.base + (row * w.k + c0) * 2);
            const uint32_t u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[2 * i] = bf16_to_f32(static_cast<uint16_t>(u[i] & 0xffff));
                v[2 * i + 1] = bf16_to_f32(static_cast<uint16_t>(u[i] >> 16));
            }
        } else {
            const uint8_t* s = w.base + align256(w.n * w.k) + 2 * row;
            const float scale = bf16_to_f32(static_cast<uint16_t>(s[0] | (s[1] << 8)));
            const uint4 q = *reinterpret_cast<const uint4*>(w.base + row * w.k + c0);
            const uint32_t u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int i = 0; i < 16; ++i)
                v[i] = e4m3fn_to_f32(static_cast<uint8_t>(u[i / 4] >> (8 * (i % 4)))) * scale;
        }
    }
    float4* o = reinterpret_cast<float4*>(out + blockIdx.x * w.k + c0);
#pragma unroll
    for (int i = 0; i < per / 4; ++i) o[i] = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
}

// xb: null, or the result's bf16 twin.
__global__ void sigmoid_mul_kernel(float* __restrict__ x, const float* __restrict__ gate, long long len,
                                   unsigned short* __restrict__ xb) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < len;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const float v = x[i] / (1.0f + expf(-gate[i]));
        x[i] = v;
        if (xb != nullptr) xb[i] = velox_bf16_bits(v);
    }
}

constexpr int kMaxConvWidth = 8;

// One thread per (token, channel): tap j reads the input at time t - (width - 1) + j, from x when
// that is >= 0 and otherwise from the rolling state (oldest first). The state is advanced by
// conv1d_state_kernel afterwards, so every read here sees the state from before the call.
__global__ void conv1d_silu_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                   const float* __restrict__ state, float* __restrict__ out, int tokens, int channels,
                                   int width, const long long* __restrict__ pp) {
    if (pp != nullptr) state = reinterpret_cast<const float*>(pp[0]);  // staged [state_in, state_out]
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(tokens) * channels) return;
    const int t = static_cast<int>(i / channels), c = static_cast<int>(i % channels);
    float acc = 0.0f;
    for (int j = 0; j < width; ++j) {
        const int s = t - (width - 1) + j;
        const float in = s >= 0 ? x[static_cast<size_t>(s) * channels + c] : state[static_cast<size_t>(t + j) * channels + c];
        acc += w[static_cast<size_t>(j) * channels + c] * in;
    }
    out[i] = acc / (1.0f + expf(-acc));
}

// conv1d_silu_kernel for width 4, channels a multiple of 4 and rows on 16 bytes: a thread takes 4 channels of 8
// tokens in a row, so an input is read once or twice instead of four times. The same sums in the same order.
__global__ void conv1d_silu_wide_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                        const float* __restrict__ state, float* __restrict__ out, int tokens,
                                        int channels) {
    constexpr int W = 4, N = 8;
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int groups = channels / 4, t0 = static_cast<int>(i / groups) * N, c = static_cast<int>(i % groups) * 4;
    if (t0 >= tokens) return;
    float4 in[N + W - 1], wt[W];
#pragma unroll
    for (int j = 0; j < W; ++j) wt[j] = *reinterpret_cast<const float4*>(w + static_cast<size_t>(j) * channels + c);
#pragma unroll
    for (int j = 0; j < N + W - 1; ++j) {
        const int s = t0 - (W - 1) + j;
        in[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (s < tokens)
            in[j] = *reinterpret_cast<const float4*>(s >= 0 ? x + static_cast<size_t>(s) * channels + c
                                                            : state + static_cast<size_t>(s + W - 1) * channels + c);
    }
#pragma unroll
    for (int n = 0; n < N; ++n) {
        if (t0 + n >= tokens) return;
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < W; ++j) {
            const float4 v = in[n + j];
            a[0] += wt[j].x * v.x, a[1] += wt[j].y * v.y, a[2] += wt[j].z * v.z, a[3] += wt[j].w * v.w;
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) a[e] = a[e] / (1.0f + expf(-a[e]));
        *reinterpret_cast<float4*>(out + static_cast<size_t>(t0 + n) * channels + c) = make_float4(a[0], a[1], a[2], a[3]);
    }
}

// Few tokens (decode, verify): one thread per channel runs the window over its inputs and advances
// the state itself (each thread reads its channel's state before writing it, so state may alias
// state_in). A null state keeps none.
constexpr int kConvSmallTokens = 32;
__device__ __forceinline__ void conv1d_silu_small(const float* __restrict__ x, const float* __restrict__ w,
                                                  const float* state_in, float* state, float* __restrict__ out,
                                                  int tokens, int channels, int width, int c) {
    float win[kMaxConvWidth], wt[kMaxConvWidth];
#pragma unroll
    for (int j = 0; j < kMaxConvWidth; ++j) {
        wt[j] = j < width ? w[static_cast<size_t>(j) * channels + c] : 0.0f;
        win[j] = j < width - 1 ? state_in[static_cast<size_t>(j) * channels + c] : 0.0f;
    }
    // The inputs come eight tokens at a time, requested together: one at a time, each would wait out
    // the previous one's trip to memory.
    constexpr int AHEAD = 8;
    for (int t0 = 0; t0 < tokens; t0 += AHEAD) {
        float xs[AHEAD];
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) xs[i] = t0 + i < tokens ? x[static_cast<size_t>(t0 + i) * channels + c] : 0.0f;
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            const int t = t0 + i;
            if (t >= tokens) break;
            const float in = xs[i];
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < kMaxConvWidth - 1; ++j)
                if (j < width - 1) acc += wt[j] * win[j];
#pragma unroll
            for (int j = 0; j < kMaxConvWidth; ++j)
                if (j == width - 1) acc += wt[j] * in;
            out[static_cast<size_t>(t) * channels + c] = acc / (1.0f + expf(-acc));
#pragma unroll
            for (int j = 0; j < kMaxConvWidth - 2; ++j)
                if (j < width - 2) win[j] = win[j + 1];
#pragma unroll
            for (int j = 0; j < kMaxConvWidth - 1; ++j)
                if (j == width - 2) win[j] = in;
        }
    }
    if (state == nullptr) return;
#pragma unroll
    for (int j = 0; j < kMaxConvWidth - 1; ++j)
        if (j < width - 1) state[static_cast<size_t>(j) * channels + c] = win[j];
}

// Grid y counts scoring windows: window y reads and writes its own `tokens` rows, all from state_in.
__global__ void conv1d_silu_small_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                         const float* state_in, float* state, float* __restrict__ out, int tokens,
                                         int channels, int width, const long long* __restrict__ pp) {
    if (pp != nullptr) {  // staged by a graph step: [state_in, state_out]
        state_in = reinterpret_cast<const float*>(pp[0]);
        state = reinterpret_cast<float*>(pp[1]);
    }
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const size_t at = static_cast<size_t>(blockIdx.y) * tokens * channels;
    conv1d_silu_small(x + at, w, state_in, state, out + at, tokens, channels, width, c);
}

// Grid y counts the sequences' windows, each from its own state.
__global__ void conv1d_silu_sessions_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                            const __grid_constant__ VeloxSessions s, float* __restrict__ out,
                                            int channels, int width, const long long* __restrict__ pp) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (c >= channels) return;
    const float* state = pp != nullptr ? reinterpret_cast<const float*>(pp[y]) : s.state[y];
    const size_t at = static_cast<size_t>(s.row0[y]) * channels;
    conv1d_silu_small(x + at, w, state, nullptr, out + at, s.tokens[y], channels, width, c);
}

// state[j] <- input at time tokens - (width - 1) + j. Ascending j only reads indices >= j + tokens
// of the old state, which are not yet overwritten.
__global__ void conv1d_state_kernel(const float* __restrict__ x, const float* state_in, float* state, int tokens,
                                    int channels, int width, const long long* __restrict__ pp) {
    if (pp != nullptr) {  // staged by a graph step: [state_in, state_out]
        state_in = reinterpret_cast<const float*>(pp[0]);
        state = reinterpret_cast<float*>(pp[1]);
    }
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    for (int j = 0; j < width - 1; ++j) {
        const int s = tokens - (width - 1) + j;
        state[static_cast<size_t>(j) * channels + c] =
            s >= 0 ? x[static_cast<size_t>(s) * channels + c] : state_in[static_cast<size_t>(j + tokens) * channels + c];
    }
}

// Gated DeltaNet: state rows are independent, so one warp owns one row S[h][i][:] (lanes split
// k_dim, PER elements each, kept in registers for the whole call). `out` may be null (state only).
template <int PER>
__device__ __forceinline__ void gdn_rows(const float* __restrict__ qkv, const float* __restrict__ ab,
                                         const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                         const float* state_in, float* state, float* __restrict__ out, int tokens,
                                         int k_heads, int v_heads, int k_dim, int v_dim, int h, int i, int lane) {
    const int kh = h / (v_heads / k_heads);
    const int width = 2 * k_heads * k_dim + v_heads * v_dim;
    const float inv_sqrt_dk = rsqrtf(static_cast<float>(k_dim));
    const float neg_a = -expf(a_log[h]), bias = dt_bias[h];
    const size_t row_off = (static_cast<size_t>(h) * v_dim + i) * k_dim;
    // Written at the end (unless state is null: outputs only); read from state_in (may alias).
    float* row_state = state != nullptr ? state + row_off : nullptr;
    float s[PER];
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        s[p] = d < k_dim ? state_in[row_off + d] : 0.0f;
    }
    for (int t = 0; t < tokens; ++t) {
        const float* row = qkv + static_cast<size_t>(t) * width;
        float q[PER], k[PER], qq = 0.0f, kk = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            q[p] = d < k_dim ? row[kh * k_dim + d] : 0.0f;
            k[p] = d < k_dim ? row[(k_heads + kh) * k_dim + d] : 0.0f;
            qq += q[p] * q[p];
            kk += k[p] * k[p];
        }
        const float qn = rsqrtf(velox_warp_sum(qq) + 1e-6f), kn = rsqrtf(velox_warp_sum(kk) + 1e-6f);
        const float a = ab[static_cast<size_t>(t) * 2 * v_heads + h] + bias;
        const float b = ab[static_cast<size_t>(t) * 2 * v_heads + v_heads + h];
        const float alpha = expf(neg_a * (a > 20.0f ? a : log1pf(expf(a))));
        const float beta = 1.0f / (1.0f + expf(-b));
        float sk = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            s[p] *= alpha;
            sk += s[p] * k[p] * kn;
        }
        const float delta = beta * (row[2 * k_heads * k_dim + h * v_dim + i] - velox_warp_sum(sk));
        float o = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            s[p] += delta * k[p] * kn;
            o += s[p] * q[p] * qn;
        }
        if (out != nullptr) {
            o = velox_warp_sum(o);
            if (lane == 0) out[(static_cast<size_t>(t) * v_heads + h) * v_dim + i] = o * inv_sqrt_dk;
        }
    }
    if (row_state == nullptr) return;
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        if (d < k_dim) row_state[d] = s[p];
    }
}

// Windows up to this many tokens (decode, verify, replay) share their per-token head values
// through shared memory (`GdnHead`); longer ones recompute them per row warp (`gdn_rows`).
constexpr int kGdnRowsMaxT = 16;
constexpr int kGdnRowsWarps = 8;  // state rows per block of the per-row kernels

// One head's per-token values every row of it uses: q and k L2-normalized, alpha and beta.
template <int PER>
struct GdnHead {
    float q[kGdnRowsMaxT][PER * VELOX_WARP];
    float k[kGdnRowsMaxT][PER * VELOX_WARP];
    float alpha[kGdnRowsMaxT], beta[kGdnRowsMaxT];
};

// Fills `hd` for head h, one warp per token (the values `gdn_rows` computes in every row warp).
template <int PER>
__device__ __forceinline__ void gdn_head_prep(const float* __restrict__ qkv, const float* __restrict__ ab,
                                              const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                              int tokens, int k_heads, int v_heads, int k_dim, int v_dim, int h,
                                              GdnHead<PER>& hd) {
    const int warps = blockDim.x / VELOX_WARP, warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const int kh = h / (v_heads / k_heads);
    const int width = 2 * k_heads * k_dim + v_heads * v_dim;
    const float neg_a = -expf(a_log[h]), bias = dt_bias[h];
    for (int t = warp; t < tokens; t += warps) {
        const float* row = qkv + static_cast<size_t>(t) * width;
        float q[PER], k[PER], qq = 0.0f, kk = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            q[p] = d < k_dim ? row[kh * k_dim + d] : 0.0f;
            k[p] = d < k_dim ? row[(k_heads + kh) * k_dim + d] : 0.0f;
            qq += q[p] * q[p];
            kk += k[p] * k[p];
        }
        const float qn = rsqrtf(velox_warp_sum(qq) + 1e-6f), kn = rsqrtf(velox_warp_sum(kk) + 1e-6f);
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            hd.q[t][lane + p * VELOX_WARP] = q[p] * qn;
            hd.k[t][lane + p * VELOX_WARP] = k[p] * kn;
        }
        if (lane == 0) {
            const float a = ab[static_cast<size_t>(t) * 2 * v_heads + h] + bias;
            const float b = ab[static_cast<size_t>(t) * 2 * v_heads + v_heads + h];
            hd.alpha[t] = expf(neg_a * (a > 20.0f ? a : log1pf(expf(a))));
            hd.beta[t] = 1.0f / (1.0f + expf(-b));
        }
    }
}

// Lanes per state row of `gdn_rows_shared`: a warp updates 8 rows, and a row's dot products
// reduce over 4 lanes (2 shuffles) instead of a whole warp (5).
constexpr int kGdnRowLanes = 4;
constexpr int kGdnRowsPerBlock = kGdnRowsWarps * (VELOX_WARP / kGdnRowLanes);

// `gdn_rows` over a window of at most kGdnRowsMaxT tokens whose head values are in `hd`, for row
// i with kGdnRowLanes lanes; lane j of the row holds elements j, j + 4, ... (conflict-free
// shared reads: the row's lanes hit distinct banks, the warp's 8 rows broadcast).
template <int PER>
__device__ __forceinline__ void gdn_rows_shared(const float* __restrict__ qkv, const float* state_in, float* state,
                                                float* __restrict__ out, int tokens, int k_heads, int v_heads,
                                                int k_dim, int v_dim, int h, int i, int j,
                                                const GdnHead<PER>& hd) {
    constexpr int V = PER * VELOX_WARP / kGdnRowLanes;  // values per lane
    const int width = 2 * k_heads * k_dim + v_heads * v_dim;
    const float inv_sqrt_dk = rsqrtf(static_cast<float>(k_dim));
    const bool live = i < v_dim;  // dead lanes still join the shuffles
    const size_t row_off = (static_cast<size_t>(h) * v_dim + (live ? i : 0)) * k_dim;
    float s[V];
#pragma unroll
    for (int p = 0; p < V; ++p) {
        const int d = j + p * kGdnRowLanes;
        s[p] = live && d < k_dim ? state_in[row_off + d] : 0.0f;
    }
    auto row_sum = [](float x) {
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        return x + __shfl_xor_sync(0xffffffffu, x, 2);
    };
    for (int t = 0; t < tokens; ++t) {
        const float v = live ? qkv[static_cast<size_t>(t) * width + 2 * k_heads * k_dim + h * v_dim + i] : 0.0f;
        const float alpha = hd.alpha[t];
        float sk = 0.0f;
#pragma unroll
        for (int p = 0; p < V; ++p) {
            s[p] *= alpha;
            sk += s[p] * hd.k[t][j + p * kGdnRowLanes];
        }
        const float delta = hd.beta[t] * (v - row_sum(sk));
        float o = 0.0f;
#pragma unroll
        for (int p = 0; p < V; ++p) {
            s[p] += delta * hd.k[t][j + p * kGdnRowLanes];
            o += s[p] * hd.q[t][j + p * kGdnRowLanes];
        }
        if (out != nullptr) {
            o = row_sum(o);
            if (live && j == 0) out[(static_cast<size_t>(t) * v_heads + h) * v_dim + i] = o * inv_sqrt_dk;
        }
    }
    // Written at the end (unless state is null: outputs only); read from state_in (may alias).
    if (state == nullptr || !live) return;
#pragma unroll
    for (int p = 0; p < V; ++p) {
        const int d = j + p * kGdnRowLanes;
        if (d < k_dim) state[row_off + d] = s[p];
    }
}

// Grid: heads x row groups x scoring windows (window z reads and writes its own `tokens` rows,
// all from state_in; its callers pass a null state).
template <int PER>
__global__ void gated_delta_net_rows_kernel(const float* __restrict__ qkv, const float* __restrict__ ab,
                                            const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                            const float* state_in, float* state, float* __restrict__ out,
                                            int tokens, int k_heads, int v_heads, int k_dim, int v_dim,
                                            const long long* __restrict__ pp) {
    if (pp != nullptr) {  // staged by a graph step: [state_in, state_out]
        state_in = reinterpret_cast<const float*>(pp[0]);
        state = reinterpret_cast<float*>(pp[1]);
    }
    if (blockIdx.z > 0) {
        const size_t rows = static_cast<size_t>(blockIdx.z) * tokens;
        qkv += rows * (2 * k_heads * k_dim + v_heads * v_dim);
        ab += rows * 2 * v_heads;
        if (out != nullptr) out += rows * v_heads * v_dim;
    }
    const int warps = blockDim.x / VELOX_WARP;
    const int h = blockIdx.x, i = blockIdx.y * warps + threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    if (tokens <= kGdnRowsMaxT) {
        // Grid y counts blocks of kGdnRowsPerBlock rows here (see the launch).
        __shared__ GdnHead<PER> hd;
        gdn_head_prep<PER>(qkv, ab, a_log, dt_bias, tokens, k_heads, v_heads, k_dim, v_dim, h, hd);
        __syncthreads();
        const int row = blockIdx.y * kGdnRowsPerBlock + threadIdx.x / kGdnRowLanes;
        gdn_rows_shared<PER>(qkv, state_in, state, out, tokens, k_heads, v_heads, k_dim, v_dim, h, row,
                             threadIdx.x % kGdnRowLanes, hd);
        return;
    }
    if (i >= v_dim) return;
    gdn_rows<PER>(qkv, ab, a_log, dt_bias, state_in, state, out, tokens, k_heads, v_heads, k_dim, v_dim, h, i, lane);
}

// gdn_replay: per-layer buffers, passed by value as a kernel parameter (3.6 KB; graph launches
// capture it with the node).
constexpr int kGdnReplayMaxLayers = 64;
struct GdnReplayTable {
    const float* qkv[kGdnReplayMaxLayers];
    const float* conv_out[kGdnReplayMaxLayers];
    const float* ab[kGdnReplayMaxLayers];
    const float* a_log[kGdnReplayMaxLayers];
    const float* dt_bias[kGdnReplayMaxLayers];
    float* conv_state[kGdnReplayMaxLayers];
    float* ssm[kGdnReplayMaxLayers];
};

// Grid: heads x row groups x layers; the recurrent state advances in place, no output.
template <int PER>
__global__ void gdn_replay_rows_kernel(const __grid_constant__ GdnReplayTable t, int tokens, int k_heads, int v_heads,
                                       int k_dim, int v_dim) {
    const int warps = blockDim.x / VELOX_WARP, l = blockIdx.z;
    const int h = blockIdx.x, i = blockIdx.y * warps + threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    if (tokens <= kGdnRowsMaxT) {
        __shared__ GdnHead<PER> hd;
        gdn_head_prep<PER>(t.conv_out[l], t.ab[l], t.a_log[l], t.dt_bias[l], tokens, k_heads, v_heads, k_dim, v_dim, h,
                           hd);
        __syncthreads();
        const int row = blockIdx.y * kGdnRowsPerBlock + threadIdx.x / kGdnRowLanes;
        gdn_rows_shared<PER>(t.conv_out[l], t.ssm[l], t.ssm[l], nullptr, tokens, k_heads, v_heads, k_dim, v_dim, h,
                             row, threadIdx.x % kGdnRowLanes, hd);
        return;
    }
    if (i >= v_dim) return;
    gdn_rows<PER>(t.conv_out[l], t.ab[l], t.a_log[l], t.dt_bias[l], t.ssm[l], t.ssm[l], nullptr, tokens,
                  k_heads, v_heads, k_dim, v_dim, h, i, lane);
}

// Grid: channel blocks x layers. New conv state row j is row tokens + j of [old state; inputs];
// ascending j reads old rows at or above the ones it overwrites.
__global__ void gdn_replay_conv_kernel(const __grid_constant__ GdnReplayTable t, int tokens, int channels, int width) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, l = blockIdx.y;
    if (c >= channels) return;
    float* st = t.conv_state[l];
    const float* x = t.qkv[l];
    for (int j = 0; j < width - 1; ++j) {
        const int r = tokens + j;
        st[static_cast<size_t>(j) * channels + c] = r < width - 1 ? st[static_cast<size_t>(r) * channels + c]
                                                                  : x[static_cast<size_t>(r - (width - 1)) * channels + c];
    }
}


// Chunkwise-parallel Gated DeltaNet for prefill (the chunked delta rule in WY form). Within a chunk
// of C tokens let G be the in-chunk cumulative log decay and gamma = exp(G). The per-token deltas
// D_r = beta_r (v_r - S'_r k_r) (S'_r = decayed state before token r) solve (I + A) D = R with
//   A[r][s] = beta_r exp(G_r - G_s) k_r.k_s (s < r),   R_r = beta_r (v_r - gamma_r S0 k_r),
// so D = T R with T = (I + A)^-1, and then
//   o_r = gamma_r S0 q_r + sum_{s<=r} exp(G_r - G_s) (q_r.k_s) D_s
//   S_C = gamma_{C-1} S0 + sum_s exp(G_{C-1} - G_s) D_s k_s^T.
// The key-side quantities (gates, T = (I + A)^-1, P) do not depend on the state, so a prepare pass
// computes them for every (head, chunk) in parallel into scratch; the recurrence then owns head h
// and kGdnVt state rows (kept in registers across chunks; chunks run in order) and only does the
// state-dependent products.
constexpr int kGdnChunk = 16;
constexpr int kGdnVt = 16;
constexpr int kGdnThreads = 128;
// Below this many tokens the per-row recurrence is as fast (decode and MTP verify stay on it).
constexpr int kGdnChunkMinTokens = 16;

// Reduce-scatter over the 8 lanes of an aligned lane group: on return v[0] of lane g (g = lane % 8)
// holds the group sum of v[g].
__device__ __forceinline__ void gdn_reduce_scatter8(float (&v)[8], int g) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const bool hi = g & 4;
        const float send = hi ? v[k] : v[k + 4], keep = hi ? v[k + 4] : v[k];
        v[k] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const bool hi = g & 2;
        const float send = hi ? v[k] : v[k + 2], keep = hi ? v[k + 2] : v[k];
        v[k] = keep + __shfl_xor_sync(0xffffffffu, send, 2);
    }
    const bool hi = g & 1;
    const float send = hi ? v[0] : v[1], keep = hi ? v[1] : v[0];
    v[0] = keep + __shfl_xor_sync(0xffffffffu, send, 1);
}

// Per chunk in scratch: T[C][C] (row-major), P[C][C], gamma[C], decay_last[C], beta[C].
constexpr int kGdnPrep = 2 * kGdnChunk * kGdnChunk + 3 * kGdnChunk;

// One block per (value head, chunk): L2-normalized q/k of the chunk, gates and their scan,
// A[r][s] = beta_r exp(G_r - G_s) k_r.k_s (s < r), P[r][s] = exp(G_r - G_s) q_r.k_s (s <= r), and
// T = (I + A)^-1 by forward substitution.
template <int DK>
__global__ void __launch_bounds__(kGdnThreads)
    gated_delta_net_prepare_kernel(const float* __restrict__ qkv, const float* __restrict__ ab,
                                   const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                   float* __restrict__ prep, int tokens, int k_heads, int v_heads, int v_dim) {
    constexpr int C = kGdnChunk, KS = DK + 4, AS = C + 4;
    __shared__ __align__(16) float ks[C * KS], qs[C * KS];
    __shared__ __align__(16) float at[C * AS];  // A transposed: at[s][r] = A[r][s]
    __shared__ float gs[C], betas[C];
    const int h = blockIdx.x, ci = blockIdx.y, t0 = ci * C, tid = threadIdx.x;
    const int lane = tid % VELOX_WARP, warp = tid / VELOX_WARP;
    const int kh = h / (v_heads / k_heads);
    const int n = tokens - t0 < C ? tokens - t0 : C;
    const size_t width = static_cast<size_t>(2 * k_heads * DK + v_heads * v_dim);
    // blockIdx.z: scoring window (`tokens` rows each, its own prep); 0 for one sequence.
    const size_t win = blockIdx.z;
    qkv += win * tokens * width;
    ab += win * tokens * 2 * v_heads;
    prep += win * v_heads * gridDim.y * kGdnPrep;
    float* out = prep + (static_cast<size_t>(h) * gridDim.y + ci) * kGdnPrep;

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
                q[j][e] = r < n ? row[kh * DK + dc * 4 + 32 * j + e] : 0.0f;
                k[j][e] = r < n ? row[(k_heads + kh) * DK + dc * 4 + 32 * j + e] : 0.0f;
                qq += q[j][e] * q[j][e];
                kk += k[j][e] * k[j][e];
            }
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            qq += __shfl_xor_sync(0xffffffffu, qq, o);
            kk += __shfl_xor_sync(0xffffffffu, kk, o);
        }
        const float qn = rsqrtf(qq + 1e-6f), kn = rsqrtf(kk + 1e-6f);
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            *reinterpret_cast<float4*>(&qs[r * KS + dc * 4 + 32 * j]) =
                make_float4(q[j][0] * qn, q[j][1] * qn, q[j][2] * qn, q[j][3] * qn);
            *reinterpret_cast<float4*>(&ks[r * KS + dc * 4 + 32 * j]) =
                make_float4(k[j][0] * kn, k[j][1] * kn, k[j][2] * kn, k[j][3] * kn);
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
            out[2 * C * C + lane] = expf(g);
            out[2 * C * C + C + lane] = expf(last - g);
            out[2 * C * C + 2 * C + lane] = beta;
        }
    }
    __syncthreads();

    // A and P: one (r, s) pair per thread and step.
    for (int idx = tid; idx < C * C; idx += kGdnThreads) {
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
        out[C * C + r * C + c] = dec * qk;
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
            if (lane < C) out[r * C + lane] = tc[r];
    }
}

// The state-dependent part, chunks in order, from the prepare pass's per-chunk matrices. A block
// owns R * 16 state rows of one head; each thread holds R of them (rows si + 16 r) over 16 columns,
// so every shared key/query/T/P/D value it reads feeds R rows (the loop is bound by shared-memory
// reads, not FMAs).
template <int DK, int R>
__global__ void __launch_bounds__(kGdnThreads, R > 1 ? 2 : 3)
    gated_delta_net_chunk_kernel(const float* __restrict__ qkv, const float* __restrict__ prep,
                                 float* __restrict__ state, float* __restrict__ out, int tokens, int k_heads,
                                 int v_heads, int v_dim) {
    constexpr int C = kGdnChunk, VT = kGdnVt * R, KS = DK + 4, PS = C + 4, RS = VT + 1, NJ = DK / 32;
    constexpr int NV = C * VT / kGdnThreads;
    static_assert(kGdnThreads == kGdnVt * 8 && kGdnThreads == C * 8, "8 threads per state row group and chunk row");
    __shared__ __align__(16) float ks[C * KS];  // normalized keys
    __shared__ __align__(16) float qs[C * KS];  // normalized queries
    __shared__ __align__(16) float ts[C * PS];  // T
    __shared__ __align__(16) float ps[C * PS];  // P
    __shared__ float rs[C * RS];                // V, then R in place
    __shared__ float ds[C * RS];                // D
    __shared__ float gam[C], decay_last[C], betas[C];

    const int h = blockIdx.x, i0 = blockIdx.y * VT, tid = threadIdx.x;
    const int kh = h / (v_heads / k_heads);
    const int chunks = (tokens + C - 1) / C;
    const size_t width = static_cast<size_t>(2 * k_heads * DK + v_heads * v_dim);
    const float inv_sqrt_dk = rsqrtf(static_cast<float>(DK));
    // blockIdx.z: scoring window (`tokens` rows, its own prep and state copy); 0 for one sequence.
    {
        const size_t win = blockIdx.z;
        qkv += win * tokens * width;
        prep += win * v_heads * chunks * kGdnPrep;
        state += win * v_heads * v_dim * DK;
        out += win * tokens * v_heads * v_dim;
    }

    // Thread (si, dc) owns state rows si + 16 r (and chunk row si for loads) over columns
    // dc * 4 + 32 * j + e; its 8-thread group is lane-aligned within the warp.
    const int si = tid / 8, dc = tid % 8;
    bool row_ok[R];
    float s[R][NJ][4];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int col = si + kGdnVt * r;
        row_ok[r] = i0 + col < v_dim;
        const float* row_state = state + (static_cast<size_t>(h) * v_dim + i0 + col) * DK;
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) s[r][j][e] = row_ok[r] ? row_state[dc * 4 + 32 * j + e] : 0.0f;
    }

    // Raw inputs of a chunk, loaded into registers while the previous chunk finishes.
    float rq[NJ][4], rk[NJ][4], rv[NV], rt[2], rp[2], rg = 0.0f;
    auto load = [&](int ci) {
        const int t0 = ci * C, n = tokens - t0 < C ? tokens - t0 : C;
        const float* row = qkv + static_cast<size_t>(t0 + si) * width;
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                rq[j][e] = si < n ? row[kh * DK + dc * 4 + 32 * j + e] : 0.0f;
                rk[j][e] = si < n ? row[(k_heads + kh) * DK + dc * 4 + 32 * j + e] : 0.0f;
            }
#pragma unroll
        for (int m = 0; m < NV; ++m) {
            const int e = tid + kGdnThreads * m, c = e / VT, i = e % VT;
            const float* vrow = qkv + static_cast<size_t>(t0 + c) * width;
            rv[m] = c < n && i0 + i < v_dim ? vrow[2 * k_heads * DK + h * v_dim + i0 + i] : 0.0f;
        }
        const float* pr = prep + (static_cast<size_t>(h) * chunks + ci) * kGdnPrep;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            rt[m] = pr[tid + kGdnThreads * m];
            rp[m] = pr[C * C + tid + kGdnThreads * m];
        }
        if (tid < 3 * C) rg = pr[2 * C * C + tid];
    };
    load(0);

    for (int ci = 0; ci < chunks; ++ci) {
        const int t0 = ci * C, n = tokens - t0 < C ? tokens - t0 : C;
        // L2-normalize q and k of chunk row si (8-lane group reduction) and publish the chunk.
        {
            float qq = 0.0f, kk = 0.0f;
#pragma unroll
            for (int j = 0; j < NJ; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    qq += rq[j][e] * rq[j][e];
                    kk += rk[j][e] * rk[j][e];
                }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                qq += __shfl_xor_sync(0xffffffffu, qq, o);
                kk += __shfl_xor_sync(0xffffffffu, kk, o);
            }
            const float qn = rsqrtf(qq + 1e-6f), kn = rsqrtf(kk + 1e-6f);
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                *reinterpret_cast<float4*>(&qs[si * KS + dc * 4 + 32 * j]) =
                    make_float4(rq[j][0] * qn, rq[j][1] * qn, rq[j][2] * qn, rq[j][3] * qn);
                *reinterpret_cast<float4*>(&ks[si * KS + dc * 4 + 32 * j]) =
                    make_float4(rk[j][0] * kn, rk[j][1] * kn, rk[j][2] * kn, rk[j][3] * kn);
            }
#pragma unroll
            for (int m = 0; m < NV; ++m) {
                const int e = tid + kGdnThreads * m;
                rs[(e / VT) * RS + e % VT] = rv[m];
            }
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int e = tid + kGdnThreads * m;
                ts[(e / C) * PS + e % C] = rt[m];
                ps[(e / C) * PS + e % C] = rp[m];
            }
            if (tid < C) gam[tid] = rg;
            else if (tid < 2 * C) decay_last[tid - C] = rg;
            else if (tid < 3 * C) betas[tid - 2 * C] = rg;
        }
        __syncthreads();
        if (ci + 1 < chunks) load(ci + 1);

        // x = S0[row].k_c, y = S0[row].q_c for chunk rows c, 8 at a time (lane dc ends up owning
        // c = 8 g + dc): R[c][row] = beta_c (v_c - gamma_c x), and gamma_c y kept for o.
        float ys[R][C / 8];
#pragma unroll
        for (int g = 0; g < C / 8; ++g) {
            float x[R][8], y[R][8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int c = 8 * g + u;
#pragma unroll
                for (int r = 0; r < R; ++r) x[r][u] = y[r][u] = 0.0f;
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const float4 kv = *reinterpret_cast<const float4*>(&ks[c * KS + dc * 4 + 32 * j]);
                    const float4 qv = *reinterpret_cast<const float4*>(&qs[c * KS + dc * 4 + 32 * j]);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        x[r][u] += kv.x * s[r][j][0] + kv.y * s[r][j][1] + kv.z * s[r][j][2] + kv.w * s[r][j][3];
                        y[r][u] += qv.x * s[r][j][0] + qv.y * s[r][j][1] + qv.z * s[r][j][2] + qv.w * s[r][j][3];
                    }
                }
            }
            const int c = 8 * g + dc;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                gdn_reduce_scatter8(x[r], dc);
                gdn_reduce_scatter8(y[r], dc);
                const int col = si + kGdnVt * r;
                rs[c * RS + col] = betas[c] * (rs[c * RS + col] - gam[c] * x[r][0]);
                ys[r][g] = gam[c] * y[r][0];
            }
        }
        __syncthreads();

        // D = T R, o = gamma S0 q + P D, and the state update for this thread's rows (T and P are
        // lower triangular with explicit zeros).
        {
            float acc[R][C / 8];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int g = 0; g < C / 8; ++g) acc[r][g] = 0.0f;
#pragma unroll 2
            for (int u = 0; u < C; u += 4) {
                float rr[R][4];
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int v = 0; v < 4; ++v) rr[r][v] = rs[(u + v) * RS + si + kGdnVt * r];
#pragma unroll
                for (int g = 0; g < C / 8; ++g) {
                    const float4 t4 = *reinterpret_cast<const float4*>(&ts[(8 * g + dc) * PS + u]);
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        acc[r][g] += t4.x * rr[r][0] + t4.y * rr[r][1] + t4.z * rr[r][2] + t4.w * rr[r][3];
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int g = 0; g < C / 8; ++g) ds[(8 * g + dc) * RS + si + kGdnVt * r] = acc[r][g];
        }
        __syncthreads();
        {
            float acc[R][C / 8];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int g = 0; g < C / 8; ++g) acc[r][g] = ys[r][g];
#pragma unroll 2
            for (int u = 0; u < C; u += 4) {
                float dd[R][4];
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int v = 0; v < 4; ++v) dd[r][v] = ds[(u + v) * RS + si + kGdnVt * r];
#pragma unroll
                for (int g = 0; g < C / 8; ++g) {
                    const float4 p4 = *reinterpret_cast<const float4*>(&ps[(8 * g + dc) * PS + u]);
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        acc[r][g] += p4.x * dd[r][0] + p4.y * dd[r][1] + p4.z * dd[r][2] + p4.w * dd[r][3];
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int g = 0; g < C / 8; ++g) {
                    const int c = 8 * g + dc, col = si + kGdnVt * r;
                    if (c < n && row_ok[r])
                        out[(static_cast<size_t>(t0 + c) * v_heads + h) * v_dim + i0 + col] = acc[r][g] * inv_sqrt_dk;
                }
        }
        {
            const float gl = gam[C - 1];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int j = 0; j < NJ; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) s[r][j][e] *= gl;
            for (int c = 0; c < n; ++c) {
                float dv[R];
#pragma unroll
                for (int r = 0; r < R; ++r) dv[r] = ds[c * RS + si + kGdnVt * r] * decay_last[c];
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const float4 kv = *reinterpret_cast<const float4*>(&ks[c * KS + dc * 4 + 32 * j]);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        s[r][j][0] += dv[r] * kv.x;
                        s[r][j][1] += dv[r] * kv.y;
                        s[r][j][2] += dv[r] * kv.z;
                        s[r][j][3] += dv[r] * kv.w;
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!row_ok[r]) continue;
        float* row_state = state + (static_cast<size_t>(h) * v_dim + i0 + si + kGdnVt * r) * DK;
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) row_state[dc * 4 + 32 * j + e] = s[r][j][e];
    }
}

// Small-m linear for FP8-row and NVFP4: one warp per output row, codes decoded a group at a time
// (16 bytes of FP8 codes, or one 16-element NVFP4 group sharing a scale) and applied to all m
// rows, so each weight is read once.
constexpr int kGemvMaxM = 8;

__device__ __forceinline__ float fp8_lut(uint8_t b) { return e4m3fn_to_f32(b); }

template <int FMT>
__global__ void linear_gemv_kernel(const float* __restrict__ x, WDesc w, long long row_begin, int rows, int m,
                                   float* __restrict__ y) {
    const int r = blockIdx.x * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP;
    const int lane = threadIdx.x % VELOX_WARP;
    if (r >= rows) return;
    const long long row = row_begin + r, k = w.k;
    float acc[kGemvMaxM];
#pragma unroll
    for (int i = 0; i < kGemvMaxM; ++i) acc[i] = 0.0f;
    if (FMT == VELOX_FMT_FP8_ROW_BF16) {
        const uint8_t* codes = w.base + row * k;
        for (long long c0 = lane * 16LL; c0 < k; c0 += 16LL * VELOX_WARP) {
            const int n = static_cast<int>(k - c0 < 16 ? k - c0 : 16);
            float wv[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) wv[j] = j < n ? fp8_lut(codes[c0 + j]) : 0.0f;
#pragma unroll
            for (int i = 0; i < kGemvMaxM; ++i) {
                if (i < m) {
                    const float* xr = x + static_cast<size_t>(i) * k + c0;
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                        if (j < n) s += wv[j] * xr[j];
                    acc[i] += s;
                }
            }
        }
        const uint8_t* sp = w.base + align256(w.n * k) + 2 * row;
        const float scale = bf16_to_f32(static_cast<uint16_t>(sp[0] | (sp[1] << 8)));
#pragma unroll
        for (int i = 0; i < kGemvMaxM; ++i) acc[i] *= scale;
    } else {  // NVFP4: k % 64 == 0, so groups of 16 never straddle the row end
        const uint8_t* codes = w.base + row * k / 2;
        const long long scale_plane = align256(w.n * k / 2);
        const float inv_div = 1.0f / *reinterpret_cast<const float*>(w.base + scale_plane + w.n * k / 16);
        for (long long g = lane; g < k / 16; g += VELOX_WARP) {
            const float scale = e4m3fn_to_f32(w.base[scale_plane + nvfp4_scale_offset(row, g, k)]);
            float wv[16];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t byte = codes[g * 8 + j];
                wv[2 * j] = e2m1_to_f32(byte & 0xf) * scale;
                wv[2 * j + 1] = e2m1_to_f32(byte >> 4) * scale;
            }
#pragma unroll
            for (int i = 0; i < kGemvMaxM; ++i) {
                if (i < m) {
                    const float* xr = x + static_cast<size_t>(i) * k + g * 16;
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) s += wv[j] * xr[j];
                    acc[i] += s;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < kGemvMaxM; ++i) acc[i] *= inv_div;
    }
#pragma unroll
    for (int i = 0; i < kGemvMaxM; ++i) {
        const float s = velox_warp_sum(acc[i]);
        if (lane == 0 && i < m) y[static_cast<size_t>(i) * rows + r] = s;
    }
}

float* linear_split_scratch(size_t floats) {
    static VeloxScratch s;
    return static_cast<float*>(s.get(floats * sizeof(float)));
}

__global__ void sum_splits_kernel(const float* __restrict__ part, int splits, long long n, float* __restrict__ y) {
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        float s = 0.0f;
        for (int z = 0; z < splits; ++z) s += part[z * n + i];
        y[i] = s;
    }
}

// Vectorized small-m linear for FP8-row and NVFP4. Each warp owns R adjacent weight rows and
// streams them in 16-byte loads (16 FP8 or 32 NVFP4 codes per lane per row), so one x load feeds
// R rows and several loads per lane are in flight. Requires 16-byte aligned rows: k % 16 == 0
// for FP8; NVFP4 always qualifies (k % 64 == 0).
__device__ __forceinline__ uint4 velox_ld_stream(const void* p) {
    return __ldg(reinterpret_cast<const uint4*>(p));
}

// E4M3FN byte -> f32 by moving sign, exponent and mantissa into place and rebiasing (2^120 is
// exact, and covers the subnormals). NaN codes never occur in valid weights.
__device__ __forceinline__ float e4m3_bits(uint32_t word, int byte) {
    const uint32_t b = (word >> (8 * byte)) & 0xffu;
    return __uint_as_float(((b & 0x80u) << 24) | ((b & 0x7fu) << 20)) * 0x1p120f;
}

// The two E2M1 codes of the low byte of `t`, times 2^-14: each nibble's magnitude bits go to f16
// bits [11:9] and its sign to bit 15, so exponent e becomes 2^(e-15) and e = 0 a subnormal
// m * 2^-15, i.e. code value * 2^-14 exactly. Callers fold 2^14 into the block scale.
__device__ __forceinline__ float2 e2m1x2_scaled(uint32_t t) {
    const uint32_t h = ((t & 0x7u) << 9) | ((t & 0x8u) << 12) | ((t & 0x70u) << 21) | ((t & 0x80u) << 24);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

// KW warps share one row group and split its K (KW = 8 for matrices with few rows, where one warp
// per row would leave most SMs idle); their sums meet in shared memory.
template <int FMT, int R, int M, int KW>
__global__ void __launch_bounds__(256)
linear_gemv_vec_kernel(const float* __restrict__ x, WDesc w, long long row_begin, int rows, int m,
                       float* __restrict__ y) {
    __shared__ float red[KW][R][M];
    const int wid = blockIdx.x * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP;
    const int kw = (threadIdx.x / VELOX_WARP) % KW;
    const int lane = threadIdx.x % VELOX_WARP;
    const int r0 = (wid / KW) * R;
    if (r0 >= rows) return;  // whole row groups only, so KW > 1 blocks return together
    const long long k = w.k;
    // Groupwise Q4 / Q5 (group 64) / Q8 (group 32), row_split_k128_v1: a row's base plane is gpr
    // groups of 32 bytes over K padded to 128; one 16-byte chunk is half a group either way. Q5's
    // fifth bits follow in a high plane of 8 bytes per group, its FP16 scales after that.
    constexpr bool kRowSplit = FMT == VELOX_FMT_Q4 || FMT == VELOX_FMT_Q5 || FMT == VELOX_FMT_Q8;
    const long long gpr = (k + 127) / 128 * 128 / (FMT == VELOX_FMT_Q8 ? 32 : 64);
    const long long row_bytes = kRowSplit ? gpr * 32
                                : FMT == VELOX_FMT_NVFP4 ? k / 2
                                : FMT == VELOX_FMT_BF16  ? 2 * k
                                                         : k;
    constexpr int kElems = FMT == VELOX_FMT_NVFP4 || FMT == VELOX_FMT_Q4 || FMT == VELOX_FMT_Q5 ? 32
                           : FMT == VELOX_FMT_BF16                                            ? 8
                                                                                              : 16;
    // Only real columns are visited (the launcher requires k % kElems == 0 for row-split).
    const long long chunks = kRowSplit ? k / kElems : row_bytes / 16;
    const uint8_t* rp[R];
    bool live[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        live[r] = r0 + r < rows;
        rp[r] = w.base + (row_begin + (live[r] ? r0 + r : r0)) * row_bytes;
    }
    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int i = 0; i < M; ++i) acc[r][i] = 0.0f;
    const long long scale_plane = align256(w.n * k / 2);
    const uint8_t* sbase[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sbase[r] = w.base + scale_plane + nvfp4_scale_offset(row_begin + r0 + (live[r] ? r : 0), 0, k);
    // Row-split FP16 group scales follow the base plane, and Q5's high plane before them.
    const long long high_plane = align256(w.n * gpr * 32);
    const long long gscale_plane = high_plane + (FMT == VELOX_FMT_Q5 ? align256(w.n * gpr * 8) : 0);
    const uint16_t* gscale[R];
    const uint32_t* high[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const long long row = row_begin + r0 + (live[r] ? r : 0);
        gscale[r] = reinterpret_cast<const uint16_t*>(w.base + gscale_plane) + row * gpr;
        high[r] = reinterpret_cast<const uint32_t*>(w.base + high_plane) + row * gpr * 2;  // a u32 per chunk
    }

    for (long long c = kw * VELOX_WARP + lane; c < chunks; c += VELOX_WARP * KW) {
        uint4 wv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wv[r] = velox_ld_stream(rp[r] + c * 16);
        float sc[R][2];
        if (FMT == VELOX_FMT_NVFP4) {
            // Groups 2c and 2c+1 are adjacent bytes of one 4-byte scale word: 512-byte tiles per
            // 64 columns, so chunk c sits at (c / 2) * 512 + (c % 2) * 2 past the row's base.
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t s2 = *reinterpret_cast<const uint16_t*>(sbase[r] + (c >> 1) * 512 + (c & 1) * 2);
                sc[r][0] = e4m3_bits(s2, 0) * 16384.0f;  // e2m1x2_scaled is 2^-14 times the code
                sc[r][1] = e4m3_bits(s2, 1) * 16384.0f;
            }
        }
        if (kRowSplit) {
#pragma unroll
            for (int r = 0; r < R; ++r) sc[r][0] = __half2float(__ushort_as_half(gscale[r][c >> 1]));
        }
        uint32_t hw[R];
        if (FMT == VELOX_FMT_Q5) {
#pragma unroll
            for (int r = 0; r < R; ++r) hw[r] = __ldg(high[r] + c);
        }
#pragma unroll
        for (int i = 0; i < M; ++i) {
            if (i >= m) break;
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(i) * k + c * kElems);
            float xv[kElems];
#pragma unroll
            for (int q = 0; q < kElems / 4; ++q) {
                const float4 t = __ldg(xp + q);
                xv[4 * q] = t.x, xv[4 * q + 1] = t.y, xv[4 * q + 2] = t.z, xv[4 * q + 3] = t.w;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t words[4] = {wv[r].x, wv[r].y, wv[r].z, wv[r].w};
                if (FMT == VELOX_FMT_NVFP4) {
                    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                    for (int b = 0; b < 16; ++b) {
                        const float2 v = e2m1x2_scaled(words[b / 4] >> (8 * (b % 4)));
                        const float s = v.x * xv[2 * b] + v.y * xv[2 * b + 1];
                        if (b < 8) s0 += s; else s1 += s;
                    }
                    acc[r][i] += s0 * sc[r][0] + s1 * sc[r][1];
                } else if (FMT == VELOX_FMT_Q4) {
                    float s = 0.0f;
#pragma unroll
                    for (int b = 0; b < 16; ++b) {
                        const uint32_t byte = (words[b / 4] >> (8 * (b % 4))) & 0xffu;
                        const int lo = static_cast<int>(byte & 0xfu) - (byte & 0x8u ? 16 : 0);
                        const int hi = static_cast<int>(byte >> 4) - (byte & 0x80u ? 16 : 0);
                        s += static_cast<float>(lo) * xv[2 * b] + static_cast<float>(hi) * xv[2 * b + 1];
                    }
                    acc[r][i] += s * sc[r][0];
                } else if (FMT == VELOX_FMT_Q5) {
                    float s = 0.0f;
#pragma unroll
                    for (int b = 0; b < 16; ++b) {
                        const uint32_t byte = (words[b / 4] >> (8 * (b % 4))) & 0xffu;
                        const uint32_t lo = (byte & 0xfu) | (((hw[r] >> (2 * b)) & 1u) << 4);
                        const uint32_t hi = (byte >> 4) | (((hw[r] >> (2 * b + 1)) & 1u) << 4);
                        s += static_cast<float>(static_cast<int>(lo) - (lo & 0x10u ? 32 : 0)) * xv[2 * b] +
                             static_cast<float>(static_cast<int>(hi) - (hi & 0x10u ? 32 : 0)) * xv[2 * b + 1];
                    }
                    acc[r][i] += s * sc[r][0];
                } else if (FMT == VELOX_FMT_Q8) {
                    float s = 0.0f;
#pragma unroll
                    for (int b = 0; b < 16; ++b)
                        s += static_cast<float>(static_cast<int8_t>((words[b / 4] >> (8 * (b % 4))) & 0xffu)) * xv[b];
                    acc[r][i] += s * sc[r][0];
                } else if (FMT == VELOX_FMT_BF16) {
                    float s = 0.0f;
#pragma unroll
                    for (int b = 0; b < 4; ++b)
                        s += __uint_as_float(words[b] << 16) * xv[2 * b] + __uint_as_float(words[b] & 0xffff0000u) * xv[2 * b + 1];
                    acc[r][i] += s;
                } else {
                    float s = 0.0f;
#pragma unroll
                    for (int b = 0; b < 16; ++b) s += e4m3_bits(words[b / 4], b % 4) * xv[b];
                    acc[r][i] += s;
                }
            }
        }
    }
    if (KW > 1) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int i = 0; i < M; ++i) {
                const float s = velox_warp_sum(acc[r][i]);
                if (lane == 0) red[kw][r][i] = s;
            }
        __syncthreads();
        if (kw != 0) return;
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int i = 0; i < M; ++i) {
                float s = 0.0f;
                for (int j = 0; j < KW; ++j) s += red[j][r][i];
                acc[r][i] = lane == 0 ? s : 0.0f;  // the warp sum below then returns s
            }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!live[r]) continue;
        const long long row = row_begin + r0 + r;
        float post = 1.0f;
        if (FMT == VELOX_FMT_BF16 || kRowSplit) {
        } else if (FMT == VELOX_FMT_NVFP4) {
            post = 1.0f / *reinterpret_cast<const float*>(w.base + scale_plane + w.n * k / 16);
        } else {
            const uint8_t* sp = w.base + align256(w.n * k) + 2 * row;
            post = bf16_to_f32(static_cast<uint16_t>(sp[0] | (sp[1] << 8)));
        }
#pragma unroll
        for (int i = 0; i < M; ++i) {
            const float s = velox_warp_sum(acc[r][i]);
            if (lane == 0 && i < m) y[static_cast<size_t>(i) * rows + r0 + r] = s * post;
        }
    }
}

template <int FMT, int M>
int launch_gemv_vec(const float* x, const WDesc& d, long long row_begin, int rows, int m, float* y) {
    constexpr int kWarps = 8;
    // Few rows: a whole block (8 warps) per row, splitting K. Otherwise prefer more rows per warp
    // (more x reuse) while keeping enough warps to fill the GPU.
    if (rows < 2048) {
        linear_gemv_vec_kernel<FMT, 1, M, kWarps><<<rows, kWarps * VELOX_WARP>>>(x, d, row_begin, rows, m, y);
        return velox_launch_status();
    }
    const int r = rows >= 4 * 4096 ? 4 : rows >= 2 * 2048 ? 2 : 1;
    const int warps = (rows + r - 1) / r;
    const dim3 grid((warps + kWarps - 1) / kWarps);
    if (r == 4) linear_gemv_vec_kernel<FMT, 4, M, 1><<<grid, kWarps * VELOX_WARP>>>(x, d, row_begin, rows, m, y);
    else if (r == 2) linear_gemv_vec_kernel<FMT, 2, M, 1><<<grid, kWarps * VELOX_WARP>>>(x, d, row_begin, rows, m, y);
    else linear_gemv_vec_kernel<FMT, 1, M, 1><<<grid, kWarps * VELOX_WARP>>>(x, d, row_begin, rows, m, y);
    return velox_launch_status();
}

// Small-m linear for GGML blocks: one warp per output row, each lane decoding whole 32-value
// sub-blocks (one scale each; a 32-value block is one sub-block) and applying them to all m rows, so each weight is read once.
template <int T, int M>
__global__ void __launch_bounds__(256)
linear_gemv_ggml_kernel(const float* __restrict__ x, WDesc w, long long row_begin, int rows, int m,
                        float* __restrict__ y) {
    const int r = blockIdx.x * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP;
    const int lane = threadIdx.x % VELOX_WARP;
    if (r >= rows) return;
    const long long k = w.k, subs = k / 32;
    const int spb = ggml_block_values(T) / 32;  // 32-value sub-blocks per block
    const uint8_t* row = w.base + (row_begin + r) * (k / ggml_block_values(T)) * ggml_block_bytes(T);
    float acc[M];
#pragma unroll
    for (int i = 0; i < M; ++i) acc[i] = 0.0f;
    for (long long u = lane; u < subs; u += VELOX_WARP) {
        const uint8_t* blk = row + (u / spb) * ggml_block_bytes(T);
        const int v0 = static_cast<int>(u % spb) * 32;
        float wv[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) wv[j] = ggml_value<T>(blk, v0 + j);
#pragma unroll
        for (int i = 0; i < M; ++i) {
            if (i >= m) break;
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(i) * k + u * 32);
            float s = 0.0f;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float4 t = __ldg(xp + q);
                s += wv[4 * q] * t.x + wv[4 * q + 1] * t.y + wv[4 * q + 2] * t.z + wv[4 * q + 3] * t.w;
            }
            acc[i] += s;
        }
    }
#pragma unroll
    for (int i = 0; i < M; ++i) {
        const float s = velox_warp_sum(acc[i]);
        if (lane == 0 && i < m) y[static_cast<size_t>(i) * rows + r] = s;
    }
}

template <int T>
int launch_gemv_ggml_t(const float* x, const WDesc& d, long long row_begin, int rows, int m, float* y) {
    constexpr int kWarps = 8;
    const dim3 grid((rows + kWarps - 1) / kWarps);
    if (m == 1) linear_gemv_ggml_kernel<T, 1><<<grid, kWarps * VELOX_WARP>>>(x, d, row_begin, rows, m, y);
    else if (m == 2) linear_gemv_ggml_kernel<T, 2><<<grid, kWarps * VELOX_WARP>>>(x, d, row_begin, rows, m, y);
    else if (m <= 4) linear_gemv_ggml_kernel<T, 4><<<grid, kWarps * VELOX_WARP>>>(x, d, row_begin, rows, m, y);
    else linear_gemv_ggml_kernel<T, 8><<<grid, kWarps * VELOX_WARP>>>(x, d, row_begin, rows, m, y);
    return velox_launch_status();
}

int launch_gemv_ggml(const float* x, const WDesc& d, long long row_begin, int rows, int m, float* y) {
    switch (d.format - VELOX_FMT_GGML_BASE) {
        case 0: return launch_gemv_ggml_t<0>(x, d, row_begin, rows, m, y);
        case 1: return launch_gemv_ggml_t<1>(x, d, row_begin, rows, m, y);
        case 2: return launch_gemv_ggml_t<2>(x, d, row_begin, rows, m, y);
        case 3: return launch_gemv_ggml_t<3>(x, d, row_begin, rows, m, y);
        case 4: return launch_gemv_ggml_t<4>(x, d, row_begin, rows, m, y);
        case 5: return launch_gemv_ggml_t<5>(x, d, row_begin, rows, m, y);
        case 6: return launch_gemv_ggml_t<6>(x, d, row_begin, rows, m, y);
        case 7: return launch_gemv_ggml_t<7>(x, d, row_begin, rows, m, y);
        case 8: return launch_gemv_ggml_t<8>(x, d, row_begin, rows, m, y);
        case 9: return launch_gemv_ggml_t<9>(x, d, row_begin, rows, m, y);
        case 10: return launch_gemv_ggml_t<10>(x, d, row_begin, rows, m, y);
        case 11: return launch_gemv_ggml_t<11>(x, d, row_begin, rows, m, y);
        case 12: return launch_gemv_ggml_t<12>(x, d, row_begin, rows, m, y);
        default: return launch_gemv_ggml_t<13>(x, d, row_begin, rows, m, y);
    }
}

// Small-m linear for iq3_xxs_planar_v1 (decoded as iq3_xxs_at decodes it): a warp computes R
// consecutive output rows, each lane taking whole 32-value sub-blocks (eight grid codes, four sign
// words and a 4-bit scale per row), so each weight is read once and each activation load serves
// R rows. Values are decoded eight at a time to bound registers. Lanes index the grid divergently,
// which serializes __constant__ reads, so a block copies it to shared memory first. Needs 256
// threads and a 16-byte aligned base (the sign words are read as u64).
template <int R, int M>
__global__ void __launch_bounds__(256)
linear_gemv_iq3_xxs_kernel(const float* __restrict__ x, WDesc w, long long row_begin, int rows, int m,
                           float* __restrict__ y) {
    __shared__ uint32_t grid[256];
    grid[threadIdx.x] = kIq3XxsGrid[threadIdx.x];
    __syncthreads();
    const int r0 = (blockIdx.x * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP) * R;
    const int lane = threadIdx.x % VELOX_WARP;
    if (r0 >= rows) return;
    const long long k = w.k, blocks = k / 256, subs = k / 32;
    const uint8_t* codes[R];
    const uint8_t* scales[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const long long row = row_begin + min(r0 + r, rows - 1);  // tail rows repeat the last one
        codes[r] = w.base + row * blocks * 96;
        scales[r] = w.base + align256(w.n * blocks * 96) + 2 * row * blocks;
    }
    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int i = 0; i < M; ++i) acc[r][i] = 0.0f;
    for (long long u = lane; u < subs; u += VELOX_WARP) {
        const long long b = u / 8;
        const int s = static_cast<int>(u % 8);
        float dl[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint64_t* signs = reinterpret_cast<const uint64_t*>(codes[r] + b * 96 + 64);
            const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(scales[r] + 2 * b))));
            const uint32_t ls = static_cast<uint32_t>(__ldg(signs + s / 2) >> (56 + 4 * (s & 1))) & 15u;
            dl[r] = d * (0.25f + 0.5f * static_cast<float>(ls));
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float wv[R][8];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = codes[r] + b * 96;
                const uint32_t pair = __ldg(reinterpret_cast<const unsigned short*>(blk + 16 * p + 2 * s));
                const uint32_t sign7 =
                    static_cast<uint32_t>(__ldg(reinterpret_cast<const uint64_t*>(blk + 64) + p) >> (7 * s)) & 127u;
                const uint32_t sign8 = sign7 | ((__popc(sign7) & 1u) << 7);
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const uint32_t g = grid[(pair >> (8 * q)) & 0xff];
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const float v = static_cast<float>((g >> (8 * t)) & 0xff) * dl[r];
                        wv[r][4 * q + t] = (sign8 >> (4 * q + t)) & 1u ? -v : v;
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < M; ++i) {
                if (i >= m) break;
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(i) * k + u * 32 + 8 * p);
                const float4 a = __ldg(xp), c = __ldg(xp + 1);
#pragma unroll
                for (int r = 0; r < R; ++r)
                    acc[r][i] += wv[r][0] * a.x + wv[r][1] * a.y + wv[r][2] * a.z + wv[r][3] * a.w +
                                 wv[r][4] * c.x + wv[r][5] * c.y + wv[r][6] * c.z + wv[r][7] * c.w;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int i = 0; i < M; ++i) {
            const float s = velox_warp_sum(acc[r][i]);
            if (lane == 0 && i < m && r0 + r < rows) y[static_cast<size_t>(i) * rows + r0 + r] = s;
        }
}

template <int R>
int launch_gemv_iq3_xxs_r(const float* x, const WDesc& d, long long row_begin, int rows, int m, float* y) {
    constexpr int kWarps = 8;
    const dim3 grid((rows + kWarps * R - 1) / (kWarps * R));
    if (m == 1) linear_gemv_iq3_xxs_kernel<R, 1><<<grid, kWarps * VELOX_WARP>>>(x, d, row_begin, rows, m, y);
    else if (m == 2) linear_gemv_iq3_xxs_kernel<R, 2><<<grid, kWarps * VELOX_WARP>>>(x, d, row_begin, rows, m, y);
    else if (m <= 4) linear_gemv_iq3_xxs_kernel<R, 4><<<grid, kWarps * VELOX_WARP>>>(x, d, row_begin, rows, m, y);
    else linear_gemv_iq3_xxs_kernel<R, 8><<<grid, kWarps * VELOX_WARP>>>(x, d, row_begin, rows, m, y);
    return velox_launch_status();
}

// More rows per warp reuse each activation load across rows, while enough warps remain to fill
// the GPU; a single token has nothing to reuse.
int launch_gemv_iq3_xxs(const float* x, const WDesc& d, long long row_begin, int rows, int m, float* y) {
    if (rows >= 4096) return launch_gemv_iq3_xxs_r<4>(x, d, row_begin, rows, m, y);
    if (rows >= 2048) return launch_gemv_iq3_xxs_r<2>(x, d, row_begin, rows, m, y);
    return launch_gemv_iq3_xxs_r<1>(x, d, row_begin, rows, m, y);
}

template <int FMT>
int launch_gemv_vec_m(const float* x, const WDesc& d, long long row_begin, int rows, int m, float* y) {
    if (m == 1) return launch_gemv_vec<FMT, 1>(x, d, row_begin, rows, m, y);
    if (m == 2) return launch_gemv_vec<FMT, 2>(x, d, row_begin, rows, m, y);
    if (m <= 4) return launch_gemv_vec<FMT, 4>(x, d, row_begin, rows, m, y);
    return launch_gemv_vec<FMT, 8>(x, d, row_begin, rows, m, y);
}

}  // namespace

namespace {
// Few output rows (e.g. a 96-row gate projection) over a few tokens, bf16 weights, exact f32
// activations: a block computes kSnRows rows for every token, its threads splitting K, so the
// activations are read once per row group rather than once per row. Fixed-order reductions.
constexpr int kSnRows = 4, kSnThreads = 512, kSnMaxM = 16;

template <int M>
__global__ void __launch_bounds__(kSnThreads) linear_small_n_bf16_kernel(const float* __restrict__ x,
                                                                      const uint16_t* __restrict__ w, long long k,
                                                                      long long row_begin, int rows, int m,
                                                                      float* __restrict__ y) {
    __shared__ float red[kSnThreads / VELOX_WARP][kSnRows][M];
    const int r0 = blockIdx.x * kSnRows;
    float acc[kSnRows][M];
#pragma unroll
    for (int r = 0; r < kSnRows; ++r)
#pragma unroll
        for (int t = 0; t < M; ++t) acc[r][t] = 0.0f;
    const uint16_t* wr[kSnRows];
#pragma unroll
    for (int r = 0; r < kSnRows; ++r) wr[r] = w + (row_begin + min(r0 + r, rows - 1)) * k;
    // Four consecutive K values per step: one 8-byte weight load per row, one float4 per token.
    for (long long c = threadIdx.x; c < k / 4; c += kSnThreads) {
        float4 xv[M];
#pragma unroll
        for (int t = 0; t < M; ++t)
            xv[t] = t < m ? reinterpret_cast<const float4*>(x + t * k)[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int r = 0; r < kSnRows; ++r) {
            const uint2 b = reinterpret_cast<const uint2*>(wr[r])[c];
            const float w0 = __uint_as_float(b.x << 16), w1 = __uint_as_float(b.x & 0xffff0000u);
            const float w2 = __uint_as_float(b.y << 16), w3 = __uint_as_float(b.y & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < M; ++t) acc[r][t] += w0 * xv[t].x + w1 * xv[t].y + w2 * xv[t].z + w3 * xv[t].w;
        }
    }
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
#pragma unroll
    for (int r = 0; r < kSnRows; ++r)
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const float v = velox_warp_sum(acc[r][t]);
            if (lane == 0) red[warp][r][t] = v;
        }
    __syncthreads();
    for (int i = threadIdx.x; i < kSnRows * M; i += kSnThreads) {
        const int r = i / M, t = i % M;
        if (r0 + r >= rows || t >= m) continue;
        float s = 0.0f;
        for (int wi = 0; wi < kSnThreads / VELOX_WARP; ++wi) s += red[wi][r][t];
        y[static_cast<long long>(t) * rows + r0 + r] = s;
    }
}

template <int FMT>
void launch_skinny(dim3 grid, const float* x, const WDesc& d, long long row_begin, int rows, int m, float* y,
                   long long k_split) {
    if (rows <= 32) linear_skinny_kernel<2, FMT><<<grid, kSkThreads>>>(x, d, row_begin, rows, m, y, k_split);
    else if (rows <= 64) linear_skinny_kernel<4, FMT><<<grid, kSkThreads>>>(x, d, row_begin, rows, m, y, k_split);
    else if (rows <= 96) linear_skinny_kernel<6, FMT><<<grid, kSkThreads>>>(x, d, row_begin, rows, m, y, k_split);
    else linear_skinny_kernel<8, FMT><<<grid, kSkThreads>>>(x, d, row_begin, rows, m, y, k_split);
}

template <int M>
int launch_small_n(const float* x, const uint8_t* w, long long k, long long row_begin, int rows, int m, float* y) {
    linear_small_n_bf16_kernel<M><<<(rows + kSnRows - 1) / kSnRows, kSnThreads>>>(
        x, reinterpret_cast<const uint16_t*>(w), k, row_begin, rows, m, y);
    return velox_launch_status();
}
}  // namespace

VELOX_API int velox_portable_linear(const float* x, const uint8_t* w, int format, long long n, long long k,
                                    long long row_begin, int rows, int m, float* y) {
    const WDesc d{w, format, n, k};
    if (format == VELOX_FMT_BF16 && m >= 2 && m <= kSnMaxM && rows <= 4096 && k % 4 == 0 &&
        reinterpret_cast<uintptr_t>(x) % 16 == 0 && reinterpret_cast<uintptr_t>(w) % 8 == 0) {
        if (m <= 2) return launch_small_n<2>(x, w, k, row_begin, rows, m, y);
        if (m <= 4) return launch_small_n<4>(x, w, k, row_begin, rows, m, y);
        if (m <= 8) return launch_small_n<8>(x, w, k, row_begin, rows, m, y);
        return launch_small_n<16>(x, w, k, row_begin, rows, m, y);
    }
    // x rows are read as float4, so k must keep them 16-byte aligned too.
    if (m <= kGemvMaxM && k % 16 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0) {
        if (format == VELOX_FMT_NVFP4) return launch_gemv_vec_m<VELOX_FMT_NVFP4>(x, d, row_begin, rows, m, y);
        if (format == VELOX_FMT_FP8_ROW_BF16)
            return launch_gemv_vec_m<VELOX_FMT_FP8_ROW_BF16>(x, d, row_begin, rows, m, y);
        if (format == VELOX_FMT_BF16) return launch_gemv_vec_m<VELOX_FMT_BF16>(x, d, row_begin, rows, m, y);
        if (format == VELOX_FMT_Q4 && k % 32 == 0) return launch_gemv_vec_m<VELOX_FMT_Q4>(x, d, row_begin, rows, m, y);
        if (format == VELOX_FMT_Q5 && k % 32 == 0 && reinterpret_cast<uintptr_t>(w) % 4 == 0)
            return launch_gemv_vec_m<VELOX_FMT_Q5>(x, d, row_begin, rows, m, y);
        if (format == VELOX_FMT_Q8) return launch_gemv_vec_m<VELOX_FMT_Q8>(x, d, row_begin, rows, m, y);
        if (format >= VELOX_FMT_GGML_BASE && format < VELOX_FMT_GGML_END)
            return launch_gemv_ggml(x, d, row_begin, rows, m, y);
        if (format == VELOX_FMT_IQ3_XXS && reinterpret_cast<uintptr_t>(w) % 16 == 0)
            return launch_gemv_iq3_xxs(x, d, row_begin, rows, m, y);
    }
    if (m <= kGemvMaxM && (format == VELOX_FMT_FP8_ROW_BF16 || format == VELOX_FMT_NVFP4)) {
        constexpr int kWarps = 8;
        const dim3 grid((rows + kWarps - 1) / kWarps);
        if (format == VELOX_FMT_FP8_ROW_BF16)
            linear_gemv_kernel<VELOX_FMT_FP8_ROW_BF16><<<grid, kWarps * VELOX_WARP>>>(x, d, row_begin, rows, m, y);
        else
            linear_gemv_kernel<VELOX_FMT_NVFP4><<<grid, kWarps * VELOX_WARP>>>(x, d, row_begin, rows, m, y);
        return velox_launch_status();
    }
    // Many tokens over few rows: one block row covers every output row. Above 96 rows a few hundred
    // tokens leave too few blocks, and the tiled kernel stays faster until about 1K tokens.
    if ((format == VELOX_FMT_BF16 || format == VELOX_FMT_F32) && m >= kSkM && (rows <= 96 || (rows <= 128 && m >= 1024)) &&
        (m + kSkM - 1) / kSkM <= 65535 && k % 4 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0) {
        const long long blocks = (m + kSkM - 1) / kSkM;
        int splits = 1;
        while (blocks * splits < 320 && k / (splits * 2) >= 256) splits *= 2;
        const long long k_split = ((k + splits - 1) / splits + kSkK - 1) / kSkK * kSkK;
        splits = static_cast<int>((k + k_split - 1) / k_split);
        const dim3 grid(1, static_cast<unsigned>(blocks), splits);
        float* out = y;
        if (splits > 1) {
            out = linear_split_scratch(static_cast<size_t>(splits) * m * rows);
            if (out == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
        }
        if (format == VELOX_FMT_BF16) launch_skinny<VELOX_FMT_BF16>(grid, x, d, row_begin, rows, m, out, k_split);
        else launch_skinny<VELOX_FMT_F32>(grid, x, d, row_begin, rows, m, out, k_split);
        if (splits > 1) {
            const long long n = static_cast<long long>(m) * rows;
            sum_splits_kernel<<<velox_grid_1d(n, 256), 256>>>(out, splits, n, y);
        }
        return velox_launch_status();
    }
    // The tiled kernel needs enough output tiles to fill the GPU; skinny outputs (a few dozen rows,
    // e.g. GDN gate projections) go to the warp-per-output kernel instead.
    const long long tiles = static_cast<long long>((rows + kTile - 1) / kTile) * ((m + kTile - 1) / kTile);
    if (m >= 16 && (m + kTile - 1) / kTile <= 65535) {
        // Too few tiles to fill the GPU (skinny outputs such as GDN gate projections): split K into
        // slices written separately, then summed in a fixed order, so results stay deterministic.
        int splits = 1;
        while (tiles * splits < 256 && k / (splits * 2) >= 256) splits *= 2;
        const long long k_split = (k + splits - 1) / splits;
        const dim3 grid((rows + kTile - 1) / kTile, (m + kTile - 1) / kTile, splits);
        const int fast = k_split % 16 == 0 ? weight_x4_format(d) : -1;
        const auto launch = [&](float* out) {
            if (fast == VELOX_FMT_FP8_ROW_BF16)
                linear_tiled_kernel<VELOX_FMT_FP8_ROW_BF16><<<grid, 256>>>(x, d, row_begin, rows, m, out, k_split);
            else if (fast == VELOX_FMT_NVFP4)
                linear_tiled_kernel<VELOX_FMT_NVFP4><<<grid, 256>>>(x, d, row_begin, rows, m, out, k_split);
            else if (fast == VELOX_FMT_BF16)
                linear_tiled_kernel<VELOX_FMT_BF16><<<grid, 256>>>(x, d, row_begin, rows, m, out, k_split);
            else
                linear_tiled_kernel<-1><<<grid, 256>>>(x, d, row_begin, rows, m, out, k_split);
        };
        if (splits == 1) {
            launch(y);
        } else {
            float* part = linear_split_scratch(static_cast<size_t>(splits) * m * rows);
            if (part == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
            launch(part);
            const long long n = static_cast<long long>(m) * rows;
            sum_splits_kernel<<<velox_grid_1d(n, 256), 256>>>(part, splits, n, y);
        }
    } else {
        constexpr int kWarps = 8;
        const dim3 grid((rows + kWarps - 1) / kWarps, m < 65535 ? m : 65535);
        linear_kernel<<<grid, kWarps * VELOX_WARP>>>(x, d, row_begin, rows, m, y);
    }
    return velox_launch_status();
}

// The rows of the next chunk's ids, read ahead on a side stream while the current chunk runs: a
// table in host memory costs 1 ms of PCIe reads per 4096 rows of 2048, and the chunk's first layer
// waits for them. The rows land in device memory as a table of their own (codes, then scales).
namespace {
struct EmbedSide {
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr, taken = nullptr;
    uint8_t* rows = nullptr;    // [count, k] codes, then a bf16 scale per row (256-aligned)
    uint32_t* ids = nullptr;    // the ids to read
    uint32_t* order = nullptr;  // 0, 1, 2 ..: the ids of `rows` as a table
    int cap = 0;
    long long cap_k = 0;
    // What `rows` holds; no ids: nothing.
    std::vector<uint32_t> held;
    const uint8_t* w = nullptr;
    long long n = 0, k = 0, row_begin = 0;
};
EmbedSide g_embed_side;

__global__ void embed_gather_kernel(const uint32_t* __restrict__ ids, const uint8_t* __restrict__ w, long long n,
                                    long long k, long long row_begin, uint8_t* __restrict__ out, int count) {
    for (int t = blockIdx.x; t < count; t += gridDim.x) {
        const long long row = row_begin + ids[t];
        for (long long c = threadIdx.x; c < k / 16; c += blockDim.x)
            reinterpret_cast<uint4*>(out + t * k)[c] = reinterpret_cast<const uint4*>(w + row * k)[c];
        if (threadIdx.x == 0)
            reinterpret_cast<uint16_t*>(out + align256(count * k))[t] =
                reinterpret_cast<const uint16_t*>(w + align256(n * k))[row];
    }
}
__global__ void embed_order_kernel(uint32_t* out, int n) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) out[i] = i;
}
}  // namespace

// Reads the rows of `count` host ids (each below the view's rows, checked by the caller) ahead for
// the next velox_portable_embed_take of the same ids. FP8-row tables with 16-byte aligned rows;
// VELOX_ERR_UNSUPPORTED otherwise. No graph capture.
VELOX_API int velox_portable_embed_ahead(const uint32_t* ids, int count, const uint8_t* w, int format, long long n,
                                         long long k, long long row_begin) {
    if (count <= 0 || format != VELOX_FMT_FP8_ROW_BF16 || k % 16 != 0 || reinterpret_cast<uintptr_t>(w) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    EmbedSide& s = g_embed_side;
    s.held.clear();
    if (!s.stream) {
        if (cudaError_t e = cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming)) return static_cast<int>(e);
        if (cudaError_t e = cudaEventCreateWithFlags(&s.taken, cudaEventDisableTiming)) return static_cast<int>(e);
        if (cudaError_t e = cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking)) return static_cast<int>(e);
    }
    if (count > s.cap || k > s.cap_k) {
        // Rows taken earlier may still be read on the default stream.
        if (cudaError_t e = cudaEventSynchronize(s.taken)) return static_cast<int>(e);
        if (cudaError_t e = cudaStreamSynchronize(s.stream)) return static_cast<int>(e);
        cudaFree(s.rows), cudaFree(s.ids), cudaFree(s.order);
        s.rows = nullptr, s.ids = s.order = nullptr;
        const int cap = count > s.cap ? count : s.cap;
        const long long cap_k = k > s.cap_k ? k : s.cap_k;
        s.cap = 0, s.cap_k = 0;
        VeloxSlow slow("embedding read-ahead", cap * cap_k);
        if (cudaMalloc(&s.rows, ((cap * cap_k + 255) / 256 * 256) + 2ll * cap) != cudaSuccess ||
            cudaMalloc(&s.ids, 4ll * cap) != cudaSuccess || cudaMalloc(&s.order, 4ll * cap) != cudaSuccess) {
            (void)cudaGetLastError();
            return VELOX_ERR_UNSUPPORTED;  // no room: the rows are read when they are needed
        }
        s.cap = cap, s.cap_k = cap_k;
        embed_order_kernel<<<velox_grid_1d(cap, 256), 256, 0, s.stream>>>(s.order, cap);
    }
    // Pageable ids: the copy may wait for the stream, so it goes before the wait on the default one.
    if (cudaError_t e = cudaMemcpyAsync(s.ids, ids, 4ull * count, cudaMemcpyHostToDevice, s.stream)) return static_cast<int>(e);
    // The last rows are overwritten once the default stream has read them.
    if (cudaError_t e = cudaStreamWaitEvent(s.stream, s.taken, 0)) return static_cast<int>(e);
    embed_gather_kernel<<<count < 32 ? count : 32, 128, 0, s.stream>>>(s.ids, w, n, k, row_begin, s.rows, count);
    if (cudaError_t e = cudaGetLastError()) return static_cast<int>(e);
    if (cudaError_t e = cudaEventRecord(s.done, s.stream)) return static_cast<int>(e);
    s.held.assign(ids, ids + count);
    s.w = w, s.n = n, s.k = k, s.row_begin = row_begin;
    return 0;
}

// velox_portable_embed of `count` host ids from the rows read ahead, when they are the ones held
// (once); VELOX_ERR_UNSUPPORTED otherwise, nothing written.
VELOX_API int velox_portable_embed_take(const uint32_t* ids, int count, const uint8_t* w, int format, long long n,
                                        long long k, long long row_begin, float* out) {
    EmbedSide& s = g_embed_side;
    if (s.held.empty() || static_cast<size_t>(count) != s.held.size() || w != s.w || format != VELOX_FMT_FP8_ROW_BF16 ||
        n != s.n || k != s.k || row_begin != s.row_begin || reinterpret_cast<uintptr_t>(out) % 16 != 0 ||
        !std::equal(s.held.begin(), s.held.end(), ids))
        return VELOX_ERR_UNSUPPORTED;
    s.held.clear();
    if (cudaError_t e = cudaStreamWaitEvent(cudaStreamPerThread, s.done, 0)) return static_cast<int>(e);
    embed_vec_kernel<VELOX_FMT_FP8_ROW_BF16><<<dim3(count, static_cast<unsigned>((k / 16 + 127) / 128)), 128>>>(
        s.order, WDesc{s.rows, format, count, k}, 0, out);
    if (cudaError_t e = cudaGetLastError()) return static_cast<int>(e);
    return static_cast<int>(cudaEventRecord(s.taken, cudaStreamPerThread));
}

VELOX_API int velox_portable_embed(const uint32_t* ids, int count, const uint8_t* w, int format, long long n,
                                   long long k, long long row_begin, float* out) {
    if (count <= 0) return 0;
    if (format == VELOX_FMT_Q4 || format == VELOX_FMT_Q5 || format == VELOX_FMT_Q6 || format == VELOX_FMT_Q8) {
        const int group = format == VELOX_FMT_Q8 ? 32 : 64, high = format == VELOX_FMT_Q5 ? 8 : format == VELOX_FMT_Q6 ? 16 : 0;
        const long long rg = (k + group - 1) / group;
        const size_t smem = (rg * 32 + 15) / 16 * 16 + (rg * high + 15) / 16 * 16 + rg * 2;
        if (smem <= 48 * 1024) {
            embed_rs_kernel<<<count, 256, smem>>>(ids, WDesc{w, format, n, k}, row_begin, out);
            return velox_launch_status();
        }
    }
    const bool aligned = reinterpret_cast<uintptr_t>(w) % 16 == 0 && reinterpret_cast<uintptr_t>(out) % 16 == 0;
    if (aligned && format == VELOX_FMT_FP8_ROW_BF16 && k % 16 == 0 && k / 16 <= 65535L * 128) {
        embed_vec_kernel<VELOX_FMT_FP8_ROW_BF16>
            <<<dim3(count, static_cast<unsigned>((k / 16 + 127) / 128)), 128>>>(ids, WDesc{w, format, n, k}, row_begin, out);
        return velox_launch_status();
    }
    if (aligned && format == VELOX_FMT_BF16 && k % 8 == 0 && k / 8 <= 65535L * 128) {
        embed_vec_kernel<VELOX_FMT_BF16>
            <<<dim3(count, static_cast<unsigned>((k / 8 + 127) / 128)), 128>>>(ids, WDesc{w, format, n, k}, row_begin, out);
        return velox_launch_status();
    }
    const unsigned slices = static_cast<unsigned>((k + 255) / 256 < 65535 ? (k + 255) / 256 : 65535);
    embed_kernel<<<dim3(count, slices), 256>>>(ids, WDesc{w, format, n, k}, row_begin, out);
    return velox_launch_status();
}

VELOX_API int velox_portable_sigmoid_mul(float* x, const float* gate, long long len) {
    sigmoid_mul_kernel<<<velox_grid_1d(len, 256), 256>>>(x, gate, len, nullptr);
    return velox_launch_status();
}

// velox_portable_sigmoid_mul that also writes the result rounded to bf16 into xb.
VELOX_API int velox_portable_sigmoid_mul_twin(float* x, const float* gate, unsigned short* xb, long long len) {
    sigmoid_mul_kernel<<<velox_grid_1d(len, 256), 256>>>(x, gate, len, xb);
    return velox_launch_status();
}

// state_in: the rolling state before the call; the advanced state goes to `state` (may be the same buffer).
// pp: null, or device [state_in, state_out] staged by a graph step (the states are per-call values).
VELOX_API int velox_portable_conv1d_silu(const float* x, const float* w, const float* state_in, float* state, float* out,
                                         int tokens, int channels, int width, const long long* pp) {
    if (width > kMaxConvWidth) return VELOX_ERR_UNSUPPORTED;
    if (tokens <= kConvSmallTokens) {
        conv1d_silu_small_kernel<<<(channels + 127) / 128, 128>>>(x, w, state_in, state, out, tokens, channels, width,
                                                                  pp);
        return velox_launch_status();
    }
    auto on16 = [](const float* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
    if (pp == nullptr && width == 4 && channels % 4 == 0 && on16(x) && on16(w) && on16(state_in) && on16(out))
        conv1d_silu_wide_kernel<<<velox_grid_1d((tokens + 7) / 8 * static_cast<long long>(channels / 4), 256), 256>>>(
            x, w, state_in, out, tokens, channels);
    else
        conv1d_silu_kernel<<<velox_grid_1d(static_cast<long long>(tokens) * channels, 256), 256>>>(
            x, w, state_in, out, tokens, channels, width, pp);
    conv1d_state_kernel<<<(channels + 255) / 256, 256>>>(x, state_in, state, tokens, channels, width, pp);
    return velox_launch_status();
}

// state_in: the state before the call; the updated state goes to `state` (may be the same buffer;
// null: outputs only, per-row kernel). pp: null, or device [state_in, state_out] staged by a graph
// step; staged calls take the per-row kernel, which reads the states through it.
VELOX_API int velox_portable_gated_delta_net(const float* qkv, const float* ab, const float* a_log,
                                             const float* dt_bias, const float* state_in, float* state, float* out,
                                             int tokens, int k_heads, int v_heads, int k_dim, int v_dim,
                                             const long long* pp) {
    if (pp == nullptr && state != nullptr && tokens >= kGdnChunkMinTokens &&
        (k_dim == 32 || k_dim == 64 || k_dim == 128)) {
        if (state_in != state) {
            // The chunked kernel updates in place.
            const size_t n = static_cast<size_t>(v_heads) * v_dim * k_dim;
            if (cudaError_t e = cudaMemcpyAsync(state, state_in, n * sizeof(float), cudaMemcpyDeviceToDevice, 0))
                return static_cast<int>(e);
        }
        const int chunks = (tokens + kGdnChunk - 1) / kGdnChunk;
        static VeloxScratch scratch;
        float* prep = static_cast<float*>(scratch.get(static_cast<size_t>(v_heads) * chunks * kGdnPrep * sizeof(float)));
        if (prep == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
        // State rows per thread: 4 (64 per block) unless the heads are narrower. Qwen3.8 (48 heads,
        // 128 x 128), 1024 tokens with the prepare pass: 1381 us at 1, 996 at 2, 805 at 4.
        // 2 where the blocks still find an SM each: 1021 tokens of 32 heads, 285 -> 200 us on 170 SMs. A row's
        // arithmetic is the same either way.
        const int wide = v_dim >= 4 * kGdnVt && v_heads * ((v_dim + 2 * kGdnVt - 1) / (2 * kGdnVt)) > velox_device_sms();
        const int r = wide ? 4 : v_dim >= 2 * kGdnVt ? 2 : 1;
        const dim3 pgrid(v_heads, chunks), grid(v_heads, (v_dim + kGdnVt * r - 1) / (kGdnVt * r)), block(kGdnThreads);
#define VELOX_GDN_CHUNK_R(DK, R) \
    gated_delta_net_chunk_kernel<DK, R><<<grid, block>>>(qkv, prep, state, out, tokens, k_heads, v_heads, v_dim)
#define VELOX_GDN_CHUNK(DK)                                                                                       \
    gated_delta_net_prepare_kernel<DK><<<pgrid, block>>>(qkv, ab, a_log, dt_bias, prep, tokens, k_heads, v_heads, \
                                                         v_dim);                                                  \
    if (r == 4) VELOX_GDN_CHUNK_R(DK, 4);                                                                         \
    else if (r == 2) VELOX_GDN_CHUNK_R(DK, 2);                                                                    \
    else VELOX_GDN_CHUNK_R(DK, 1)
        if (k_dim == 32) {
            VELOX_GDN_CHUNK(32);
        } else if (k_dim == 64) {
            VELOX_GDN_CHUNK(64);
        } else {
            VELOX_GDN_CHUNK(128);
        }
#undef VELOX_GDN_CHUNK
#undef VELOX_GDN_CHUNK_R
        return velox_launch_status();
    }
    constexpr int kWarps = kGdnRowsWarps;
    // Short windows: kGdnRowsPerBlock rows per block (4 lanes each); longer: a warp per row.
    const int rows_per_block = tokens <= kGdnRowsMaxT ? kGdnRowsPerBlock : kWarps;
    const dim3 grid(v_heads, (v_dim + rows_per_block - 1) / rows_per_block), block(kWarps * VELOX_WARP);
#define VELOX_GDN(PER)                                                                                     \
    gated_delta_net_rows_kernel<PER><<<grid, block>>>(qkv, ab, a_log, dt_bias, state_in, state, out, tokens, k_heads, \
                                                      v_heads, k_dim, v_dim, pp)
    if (k_dim <= 32) VELOX_GDN(1);
    else if (k_dim <= 64) VELOX_GDN(2);
    else if (k_dim <= 128) VELOX_GDN(4);
    else if (k_dim <= 256) VELOX_GDN(8);
    else return VELOX_ERR_UNSUPPORTED;
#undef VELOX_GDN
    return velox_launch_status();
}

// Scoring windows: `windows` windows of `tokens` rows each (window w at row w * tokens of x and
// out), every one from state_in; no state is written. pp: as velox_portable_conv1d_silu.
VELOX_API int velox_portable_conv1d_silu_windows(const float* x, const float* w, const float* state_in, float* out,
                                                 int tokens, int windows, int channels, int width,
                                                 const long long* pp) {
    if (width > kMaxConvWidth || windows > 65535) return VELOX_ERR_UNSUPPORTED;
    conv1d_silu_small_kernel<<<dim3((channels + 127) / 128, windows), 128>>>(x, w, state_in, nullptr, out, tokens,
                                                                             channels, width, pp);
    return velox_launch_status();
}

// A window of each of several sequences; no state is written. pp: the states, staged by a graph step.
VELOX_API int velox_portable_conv1d_silu_sessions(const float* x, const float* w, const VeloxSessions* s, float* out,
                                                  int channels, int width, const long long* pp) {
    if (width > kMaxConvWidth || s->n < 1 || s->n > kVeloxSessions) return VELOX_ERR_UNSUPPORTED;
    conv1d_silu_sessions_kernel<<<dim3((channels + 127) / 128, s->n), 128>>>(x, w, *s, out, channels, width, pp);
    return velox_launch_status();
}

// dst[c * n + i] = src[i] for c < copies.
__global__ void broadcast_rows_kernel(const float* __restrict__ src, float* __restrict__ dst, long long n,
                                      int copies) {
    const long long total = n * copies;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<long long>(gridDim.x) * blockDim.x)
        dst[i] = src[i % n];
}

// Windows the chunked scoring path takes per launch: each needs its own state copy (3 MB on
// Qwen3.8) and prep, so the scratch stays bounded however many windows a pass holds.
constexpr int kGdnWindowGroup = 8;

// Scoring windows: `windows` windows of `tokens` rows each (window w at row w * tokens of qkv, ab
// and out), every one from state_in; no state is written. pp: as velox_portable_gated_delta_net.
// Windows longer than kGdnRowsMaxT take the chunked kernels (a copy of state_in each, in
// groups of kGdnWindowGroup) as a prefill does; the per-row recurrence would run every token of
// every window in order.
VELOX_API int velox_portable_gated_delta_net_windows(const float* qkv, const float* ab, const float* a_log,
                                                     const float* dt_bias, const float* state_in, float* out,
                                                     int tokens, int windows, int k_heads, int v_heads, int k_dim,
                                                     int v_dim, const long long* pp) {
    if (windows > 65535) return VELOX_ERR_UNSUPPORTED;
    if (pp == nullptr && tokens > kGdnRowsMaxT && (k_dim == 32 || k_dim == 64 || k_dim == 128)) {
        const long long sn = static_cast<long long>(v_heads) * v_dim * k_dim;
        const int chunks = (tokens + kGdnChunk - 1) / kGdnChunk;
        const int group = windows < kGdnWindowGroup ? windows : kGdnWindowGroup;
        static VeloxScratch state_scratch, prep_scratch;
        float* states = static_cast<float*>(state_scratch.get(static_cast<size_t>(group) * sn * sizeof(float)));
        float* prep = static_cast<float*>(
            prep_scratch.get(static_cast<size_t>(group) * v_heads * chunks * kGdnPrep * sizeof(float)));
        if (states == nullptr || prep == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
        const size_t width = static_cast<size_t>(2 * k_heads * k_dim + v_heads * v_dim);
        const int r = v_dim >= 4 * kGdnVt ? 4 : v_dim >= 2 * kGdnVt ? 2 : 1;
        const dim3 block(kGdnThreads);
        for (int w0 = 0; w0 < windows; w0 += group) {
            const int g = windows - w0 < group ? windows - w0 : group;
            const float* q = qkv + static_cast<size_t>(w0) * tokens * width;
            const float* a = ab + static_cast<size_t>(w0) * tokens * 2 * v_heads;
            float* o = out + static_cast<size_t>(w0) * tokens * v_heads * v_dim;
            broadcast_rows_kernel<<<velox_grid_1d(sn * g, 256), 256>>>(state_in, states, sn, g);
            const dim3 pgrid(v_heads, chunks, g), grid(v_heads, (v_dim + kGdnVt * r - 1) / (kGdnVt * r), g);
#define VELOX_GDN_WIN_R(DK, R) \
    gated_delta_net_chunk_kernel<DK, R><<<grid, block>>>(q, prep, states, o, tokens, k_heads, v_heads, v_dim)
#define VELOX_GDN_WIN(DK)                                                                                         \
    gated_delta_net_prepare_kernel<DK><<<pgrid, block>>>(q, a, a_log, dt_bias, prep, tokens, k_heads, v_heads,    \
                                                         v_dim);                                                  \
    if (r == 4) VELOX_GDN_WIN_R(DK, 4);                                                                           \
    else if (r == 2) VELOX_GDN_WIN_R(DK, 2);                                                                      \
    else VELOX_GDN_WIN_R(DK, 1)
            if (k_dim == 32) {
                VELOX_GDN_WIN(32);
            } else if (k_dim == 64) {
                VELOX_GDN_WIN(64);
            } else {
                VELOX_GDN_WIN(128);
            }
#undef VELOX_GDN_WIN
#undef VELOX_GDN_WIN_R
        }
        return velox_launch_status();
    }
    constexpr int kWarps = kGdnRowsWarps;
    const int rows_per_block = tokens <= kGdnRowsMaxT ? kGdnRowsPerBlock : kWarps;
    const dim3 grid(v_heads, (v_dim + rows_per_block - 1) / rows_per_block, windows), block(kWarps * VELOX_WARP);
#define VELOX_GDN(PER)                                                                                     \
    gated_delta_net_rows_kernel<PER><<<grid, block>>>(qkv, ab, a_log, dt_bias, state_in, nullptr, out, tokens, \
                                                      k_heads, v_heads, k_dim, v_dim, pp)
    if (k_dim <= 32) VELOX_GDN(1);
    else if (k_dim <= 64) VELOX_GDN(2);
    else if (k_dim <= 128) VELOX_GDN(4);
    else if (k_dim <= 256) VELOX_GDN(8);
    else return VELOX_ERR_UNSUPPORTED;
#undef VELOX_GDN
    return velox_launch_status();
}

// Pointer arrays hold `layers` entries each: qkv, conv_out, ab, a_log, dt_bias, conv_state, ssm.
VELOX_API int velox_portable_gdn_replay(const float* const* qkv, const float* const* conv_out, const float* const* ab,
                                        const float* const* a_log, const float* const* dt_bias,
                                        float* const* conv_state, float* const* ssm, int layers, int tokens,
                                        int channels, int width, int k_heads, int v_heads, int k_dim, int v_dim) {
    if (layers <= 0) return 0;
    if (layers > kGdnReplayMaxLayers || width > kMaxConvWidth || k_dim > 256) return VELOX_ERR_UNSUPPORTED;
    GdnReplayTable host{};
    for (int l = 0; l < layers; ++l) {
        host.qkv[l] = qkv[l];
        host.conv_out[l] = conv_out[l];
        host.ab[l] = ab[l];
        host.a_log[l] = a_log[l];
        host.dt_bias[l] = dt_bias[l];
        host.conv_state[l] = conv_state[l];
        host.ssm[l] = ssm[l];
    }
    const GdnReplayTable& t = host;
    gdn_replay_conv_kernel<<<dim3((channels + 255) / 256, layers), 256>>>(t, tokens, channels, width);
    constexpr int kWarps = kGdnRowsWarps;
    const int rows_per_block = tokens <= kGdnRowsMaxT ? kGdnRowsPerBlock : kWarps;
    const dim3 grid(v_heads, (v_dim + rows_per_block - 1) / rows_per_block, layers), block(kWarps * VELOX_WARP);
#define VELOX_GDN_REPLAY(PER) \
    gdn_replay_rows_kernel<PER><<<grid, block>>>(t, tokens, k_heads, v_heads, k_dim, v_dim)
    if (k_dim <= 32) VELOX_GDN_REPLAY(1);
    else if (k_dim <= 64) VELOX_GDN_REPLAY(2);
    else if (k_dim <= 128) VELOX_GDN_REPLAY(4);
    else VELOX_GDN_REPLAY(8);
#undef VELOX_GDN_REPLAY
    return velox_launch_status();
}

// ---- Vision-tower ops ------------------------------------------------------------------------

namespace {

// Non-causal MHA: one warp per (token, head), keys visited in order with an online softmax.
template <int PER>
__global__ void attention_full_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                      const float* __restrict__ v, float* __restrict__ out, int tokens, int heads,
                                      int head_dim, float scale) {
    const int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const size_t q_off = (static_cast<size_t>(t) * heads + h) * head_dim;
    float qr[PER], acc[PER];
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        qr[p] = d < head_dim ? q[q_off + d] * scale : 0.0f;
        acc[p] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (int j = 0; j < tokens; ++j) {
        const size_t kv_off = (static_cast<size_t>(j) * heads + h) * head_dim;
        float s = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            if (d < head_dim) s += qr[p] * k[kv_off + d];
        }
        s = velox_warp_sum(s);
        const float m_new = fmaxf(m, s);
        const float corr = expf(m - m_new), pj = expf(s - m_new);
        l = l * corr + pj;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            if (d < head_dim) acc[p] = acc[p] * corr + pj * v[kv_off + d];
        }
        m = m_new;
    }
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        if (d < head_dim) out[q_off + d] = acc[p] / l;
    }
}

// Probe pooling (Backend::probe_pool): per sequence and head, softmax over tokens of u[h] . x[t],
// then the weighted sum of the rows. One 256-thread block per (sequence, PP_HEADS heads): the
// heads' probes sit in shared memory, tokens go in chunks of PP_CHUNK (scores by warps, then an
// online-softmax update), and each thread accumulates its COLS columns for every head.
constexpr int PP_HEADS = 4, PP_CHUNK = 32, PP_THREADS = 256;

template <int COLS>
__global__ void __launch_bounds__(PP_THREADS) probe_pool_kernel(const float* __restrict__ u,
                                                                const float* __restrict__ x,
                                                                float* __restrict__ out, int tokens, int heads,
                                                                int width) {
    extern __shared__ float pp_smem[];
    float* su = pp_smem;                        // [PP_HEADS][width]
    float* ss = su + PP_HEADS * width;          // [PP_CHUNK][PP_HEADS]: scores, then weights
    float* sm = ss + PP_CHUNK * PP_HEADS;       // running max
    float* sl = sm + PP_HEADS;                  // running sum
    float* sa = sl + PP_HEADS;                  // this chunk's rescale
    const int seq = blockIdx.x, h0 = blockIdx.y * PP_HEADS, tid = threadIdx.x;
    const int nh = min(PP_HEADS, heads - h0);
    const int lane = tid & (VELOX_WARP - 1), warp = tid / VELOX_WARP;
    for (int i = tid; i < PP_HEADS * width; i += PP_THREADS) {
        const int hh = i / width;
        su[i] = hh < nh ? u[static_cast<size_t>(h0 + hh) * width + i % width] : 0.0f;
    }
    if (tid < PP_HEADS) sm[tid] = -INFINITY, sl[tid] = 0.0f;
    float acc[PP_HEADS][COLS];
#pragma unroll
    for (int hh = 0; hh < PP_HEADS; ++hh)
#pragma unroll
        for (int c = 0; c < COLS; ++c) acc[hh][c] = 0.0f;
    const float* xs = x + static_cast<size_t>(seq) * tokens * width;
    __syncthreads();
    for (int t0 = 0; t0 < tokens; t0 += PP_CHUNK) {
        for (int j = warp; j < PP_CHUNK; j += PP_THREADS / VELOX_WARP) {
            const int t = t0 + j;
            float d[PP_HEADS] = {};
            if (t < tokens) {
                const float* xr = xs + static_cast<size_t>(t) * width;
                for (int w = lane; w < width; w += VELOX_WARP) {
                    const float xv = xr[w];
#pragma unroll
                    for (int hh = 0; hh < PP_HEADS; ++hh) d[hh] += su[hh * width + w] * xv;
                }
            }
#pragma unroll
            for (int hh = 0; hh < PP_HEADS; ++hh) {
                const float v = velox_warp_sum(d[hh]);
                if (lane == 0) ss[j * PP_HEADS + hh] = t < tokens && hh < nh ? v : -INFINITY;
            }
        }
        __syncthreads();
        if (tid < PP_HEADS) {
            float mx = sm[tid];
            for (int j = 0; j < PP_CHUNK; ++j) mx = fmaxf(mx, ss[j * PP_HEADS + tid]);
            sa[tid] = mx == -INFINITY ? 0.0f : expf(sm[tid] - mx);  // exp(-inf) = 0 on the first chunk
            sm[tid] = mx;
        }
        __syncthreads();
        for (int i = tid; i < PP_CHUNK * PP_HEADS; i += PP_THREADS) {
            const float mx = sm[i % PP_HEADS];
            ss[i] = mx == -INFINITY ? 0.0f : expf(ss[i] - mx);
        }
        __syncthreads();
        if (tid < PP_HEADS) {
            float sum = 0.0f;
            for (int j = 0; j < PP_CHUNK; ++j) sum += ss[j * PP_HEADS + tid];
            sl[tid] = sl[tid] * sa[tid] + sum;
        }
#pragma unroll
        for (int hh = 0; hh < PP_HEADS; ++hh) {
            const float a = sa[hh];
#pragma unroll
            for (int c = 0; c < COLS; ++c) acc[hh][c] *= a;
        }
        const int n = min(PP_CHUNK, tokens - t0);
        for (int j = 0; j < n; ++j) {
            const float* xr = xs + static_cast<size_t>(t0 + j) * width;
            float p[PP_HEADS];
#pragma unroll
            for (int hh = 0; hh < PP_HEADS; ++hh) p[hh] = ss[j * PP_HEADS + hh];
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                const int col = tid + c * PP_THREADS;
                if (col < width) {
                    const float xv = xr[col];
#pragma unroll
                    for (int hh = 0; hh < PP_HEADS; ++hh) acc[hh][c] += p[hh] * xv;
                }
            }
        }
        __syncthreads();
    }
    for (int hh = 0; hh < nh; ++hh) {
        const float inv = 1.0f / sl[hh];
        float* o = out + (static_cast<size_t>(seq) * heads + h0 + hh) * width;
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const int col = tid + c * PP_THREADS;
            if (col < width) o[col] = acc[hh][c] * inv;
        }
    }
}

// Attention pooling (Backend::attention_pool): one shared query per head over each sequence's
// keys. One warp per (head, sequence), online softmax like attention_full_kernel.
template <int PER>
__global__ void attention_pool_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                      const float* __restrict__ v, float* __restrict__ out, int tokens, int heads,
                                      int head_dim, float scale) {
    const int h = blockIdx.x, seq = blockIdx.y, lane = threadIdx.x;
    float qr[PER], acc[PER];
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        qr[p] = d < head_dim ? q[static_cast<size_t>(h) * head_dim + d] * scale : 0.0f;
        acc[p] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (int j = 0; j < tokens; ++j) {
        const size_t kv_off = ((static_cast<size_t>(seq) * tokens + j) * heads + h) * head_dim;
        float s = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            if (d < head_dim) s += qr[p] * k[kv_off + d];
        }
        s = velox_warp_sum(s);
        const float m_new = fmaxf(m, s);
        const float corr = expf(m - m_new), pj = expf(s - m_new);
        l = l * corr + pj;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            if (d < head_dim) acc[p] = acc[p] * corr + pj * v[kv_off + d];
        }
        m = m_new;
    }
    const size_t o_off = (static_cast<size_t>(seq) * heads + h) * head_dim;
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        if (d < head_dim) out[o_off + d] = acc[p] / l;
    }
}

__global__ void layer_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                                  float* __restrict__ y, int dim, float eps) {
    __shared__ float scratch[VELOX_WARP];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
    float* yr = y + static_cast<size_t>(blockIdx.x) * dim;
    float s = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) s += xr[i];
    const float mean = velox_block_sum(s, scratch) / dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float d = xr[i] - mean;
        ss += d * d;
    }
    const float inv = rsqrtf(velox_block_sum(ss, scratch) / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

__global__ void add_bias_kernel(float* __restrict__ x, const float* __restrict__ bias, long long len, int dim) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < len;
         i += static_cast<long long>(gridDim.x) * blockDim.x)
        x[i] += bias[i % dim];
}

// SnakeBeta: x += inv_beta[c] * sin(x * alpha[c])^2, c = i % dim. sinf, not __sinf: arguments
// reach ~1e2 and the fast path loses accuracy there.
__global__ void snake_beta_kernel(float* __restrict__ x, const float* __restrict__ alpha,
                                  const float* __restrict__ inv_beta, long long len, int dim) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < len;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(i % dim);
        const float v = x[i];
        const float s = sinf(v * alpha[c]);
        x[i] = v + inv_beta[c] * s * s;
    }
}

__global__ void gelu_kernel(float* __restrict__ x, long long len, int erf_kind) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < len;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const float a = x[i];
        x[i] = erf_kind ? 0.5f * a * (1.0f + erff(a * 0.70710678118654752f))
                        : 0.5f * a * (1.0f + tanhf(0.79788456080286536f * (a + 0.044715f * a * a * a)));
    }
}

// layout 0: interleaved (axis i % axes, freq theta^(-2i/R)); 1: blocked (see RopeLayout).
// One block per token: the token's angles (double, slow on consumer GPUs) are computed once per pair
// into shared memory, then every head applies them.
__global__ void rope_positions_kernel(float* __restrict__ x, const uint32_t* __restrict__ pos, int tokens, int heads,
                                      int head_dim, int rotary_dim, float theta, int axes, int layout) {
    extern __shared__ float cs[];  // [half] cos, then [half] sin
    const int half = rotary_dim / 2, t = blockIdx.x;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        int axis;
        double freq;
        if (layout == 0) {
            axis = i % axes;
            freq = pow(static_cast<double>(theta), -2.0 * i / rotary_dim);
        } else {
            const int per = half / axes;
            axis = i / per;
            freq = pow(static_cast<double>(theta), -2.0 * (i % per) / (static_cast<double>(rotary_dim) / axes));
        }
        double s, c;
        sincos(static_cast<double>(pos[static_cast<size_t>(axis) * tokens + t]) * freq, &s, &c);
        cs[i] = static_cast<float>(c);
        cs[half + i] = static_cast<float>(s);
    }
    __syncthreads();
    for (int p = threadIdx.x; p < heads * half; p += blockDim.x) {
        const int h = p / half, i = p % half;
        float* base = x + (static_cast<size_t>(t) * heads + h) * head_dim;
        const float a = base[i], b = base[i + half], c = cs[i], s = cs[half + i];
        base[i] = a * c - b * s;
        base[i + half] = a * s + b * c;
    }
}

}  // namespace

VELOX_API int velox_portable_attention_full(const float* q, const float* k, const float* v, float* out, int tokens,
                                            int heads, int head_dim) {
    if (tokens > 65535) return VELOX_ERR_UNSUPPORTED;
    const dim3 grid(heads, tokens);
    const float scale = rsqrtf(static_cast<float>(head_dim));
    if (head_dim <= 32) attention_full_kernel<1><<<grid, VELOX_WARP>>>(q, k, v, out, tokens, heads, head_dim, scale);
    else if (head_dim <= 64) attention_full_kernel<2><<<grid, VELOX_WARP>>>(q, k, v, out, tokens, heads, head_dim, scale);
    else if (head_dim <= 128) attention_full_kernel<4><<<grid, VELOX_WARP>>>(q, k, v, out, tokens, heads, head_dim, scale);
    else if (head_dim <= 256) attention_full_kernel<8><<<grid, VELOX_WARP>>>(q, k, v, out, tokens, heads, head_dim, scale);
    else return VELOX_ERR_UNSUPPORTED;
    return velox_launch_status();
}

__global__ void lookup_u8_kernel(const uint8_t* __restrict__ src, const float* __restrict__ lut, float* __restrict__ dst,
                                 long long len) {
    __shared__ float t[256];
    t[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < len;
         i += static_cast<long long>(gridDim.x) * blockDim.x)
        dst[i] = t[src[i]];
}

VELOX_API int velox_portable_lookup_u8(const uint8_t* src, const float* lut, float* dst, long long len) {
    if (len <= 0) return 0;
    lookup_u8_kernel<<<velox_grid_1d(len, 256), 256>>>(src, lut, dst, len);
    return velox_launch_status();
}

VELOX_API int velox_portable_attention_pool(const float* q, const float* k, const float* v, float* out, int tokens,
                                            int heads, int head_dim, int seqs) {
    if (seqs > 65535 || heads > 65535) return VELOX_ERR_UNSUPPORTED;
    const dim3 grid(heads, seqs);
    const float scale = rsqrtf(static_cast<float>(head_dim));
    if (head_dim <= 32) attention_pool_kernel<1><<<grid, VELOX_WARP>>>(q, k, v, out, tokens, heads, head_dim, scale);
    else if (head_dim <= 64) attention_pool_kernel<2><<<grid, VELOX_WARP>>>(q, k, v, out, tokens, heads, head_dim, scale);
    else if (head_dim <= 128) attention_pool_kernel<4><<<grid, VELOX_WARP>>>(q, k, v, out, tokens, heads, head_dim, scale);
    else if (head_dim <= 256) attention_pool_kernel<8><<<grid, VELOX_WARP>>>(q, k, v, out, tokens, heads, head_dim, scale);
    else return VELOX_ERR_UNSUPPORTED;
    return velox_launch_status();
}

VELOX_API int velox_portable_probe_pool(const float* u, const float* x, float* out, int tokens, int heads, int width,
                                        int seqs) {
    if (seqs > 2147483647 || heads <= 0 || width <= 0 || (heads + PP_HEADS - 1) / PP_HEADS > 65535)
        return VELOX_ERR_UNSUPPORTED;
    const dim3 grid(seqs, (heads + PP_HEADS - 1) / PP_HEADS);
    const size_t smem = (static_cast<size_t>(PP_HEADS) * width + PP_CHUNK * PP_HEADS + 3 * PP_HEADS) * sizeof(float);
    if (smem > 48 * 1024) return VELOX_ERR_UNSUPPORTED;  // width <= ~3000 without the opt-in attribute
    if (width <= 256) probe_pool_kernel<1><<<grid, PP_THREADS, smem>>>(u, x, out, tokens, heads, width);
    else if (width <= 512) probe_pool_kernel<2><<<grid, PP_THREADS, smem>>>(u, x, out, tokens, heads, width);
    else if (width <= 768) probe_pool_kernel<3><<<grid, PP_THREADS, smem>>>(u, x, out, tokens, heads, width);
    else if (width <= 1024) probe_pool_kernel<4><<<grid, PP_THREADS, smem>>>(u, x, out, tokens, heads, width);
    else return VELOX_ERR_UNSUPPORTED;
    return velox_launch_status();
}

VELOX_API int velox_portable_layer_norm(const float* x, const float* w, const float* b, float* y, int rows, int dim,
                                        float eps) {
    layer_norm_kernel<<<rows, 256>>>(x, w, b, y, dim, eps);
    return velox_launch_status();
}

VELOX_API int velox_portable_add_bias(float* x, const float* bias, long long len, int dim) {
    add_bias_kernel<<<velox_grid_1d(len, 256), 256>>>(x, bias, len, dim);
    return velox_launch_status();
}

VELOX_API int velox_portable_snake_beta(float* x, const float* alpha, const float* inv_beta, long long len, int dim) {
    snake_beta_kernel<<<velox_grid_1d(len, 256), 256>>>(x, alpha, inv_beta, len, dim);
    return velox_launch_status();
}

VELOX_API int velox_portable_gelu(float* x, long long len, int erf_kind) {
    gelu_kernel<<<velox_grid_1d(len, 256), 256>>>(x, len, erf_kind);
    return velox_launch_status();
}

VELOX_API int velox_portable_rope_positions(float* x, const uint32_t* pos, int tokens, int heads, int head_dim,
                                            int rotary_dim, float theta, int axes, int layout) {
    if (tokens <= 0) return 0;
    rope_positions_kernel<<<tokens, 256, rotary_dim * sizeof(float)>>>(x, pos, tokens, heads, head_dim, rotary_dim,
                                                                       theta, axes, layout);
    return velox_launch_status();
}

// ---- Fused vision ops (Backend::rope_table, add_bias_rope, add_bias_gelu, add_bias_add_layer_norm) ----
//
// A vision encode runs every layer's elementwise steps as separate passes over [patches, width],
// and rope_positions_kernel recomputes its angles in double precision on every call although the
// positions are the same in every layer. Each fused kernel keeps its parts' rounding order, so the
// results match the unfused ops.

// rope_positions_kernel's per-token cos / sin, computed once: row t holds [half] cos then [half] sin.
__global__ void rope_table_kernel(const uint32_t* __restrict__ pos, int tokens, int rotary_dim, float theta, int axes,
                                  int layout, float* __restrict__ table) {
    const int half = rotary_dim / 2, t = blockIdx.x;
    float* row = table + static_cast<size_t>(t) * rotary_dim;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        int axis;
        double freq;
        if (layout == 0) {
            axis = i % axes;
            freq = pow(static_cast<double>(theta), -2.0 * i / rotary_dim);
        } else {
            const int per = half / axes;
            axis = i / per;
            freq = pow(static_cast<double>(theta), -2.0 * (i % per) / (static_cast<double>(rotary_dim) / axes));
        }
        double s, c;
        sincos(static_cast<double>(pos[static_cast<size_t>(axis) * tokens + t]) * freq, &s, &c);
        row[i] = static_cast<float>(c);
        row[half + i] = static_cast<float>(s);
    }
}

// x += bias (per column, when given), then rope_positions_kernel's rotation from the table.
__global__ void add_bias_rope_kernel(float* __restrict__ x, const float* __restrict__ bias,
                                     const float* __restrict__ table, int heads, int head_dim, int rotary_dim) {
    const int half = rotary_dim / 2, tail = head_dim - rotary_dim, per = half + tail, t = blockIdx.x;
    const float* cs = table + static_cast<size_t>(t) * rotary_dim;
    for (int p = threadIdx.x; p < heads * per; p += blockDim.x) {
        const int h = p / per, i = p % per;
        float* base = x + (static_cast<size_t>(t) * heads + h) * head_dim;
        const float* bb = bias ? bias + h * head_dim : nullptr;
        if (i < half) {
            float a = base[i], b = base[i + half];
            if (bb) a += bb[i], b += bb[i + half];
            const float c = cs[i], s = cs[half + i];
            base[i] = a * c - b * s;
            base[i + half] = a * s + b * c;
        } else if (bb) {  // past the rotary dims: the bias only
            const int j = rotary_dim + (i - half);
            base[j] += bb[j];
        }
    }
}

__global__ void add_bias_gelu_kernel(float* __restrict__ x, const float* __restrict__ bias, long long len, int dim,
                                     int erf_kind) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < len;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const float a = x[i] + bias[i % dim];
        x[i] = erf_kind ? 0.5f * a * (1.0f + erff(a * 0.70710678118654752f))
                        : 0.5f * a * (1.0f + tanhf(0.79788456080286536f * (a + 0.044715f * a * a * a)));
    }
}

// x += bias, acc += x, y = layer_norm(acc): layer_norm_kernel's reduction over the updated row.
__global__ void add_bias_add_layer_norm_kernel(float* __restrict__ acc, float* __restrict__ x,
                                               const float* __restrict__ bias, const float* __restrict__ w,
                                               const float* __restrict__ b, float* __restrict__ y, int dim,
                                               float eps) {
    __shared__ float scratch[VELOX_WARP];
    float* ar = acc + static_cast<size_t>(blockIdx.x) * dim;
    float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
    float* yr = y + static_cast<size_t>(blockIdx.x) * dim;
    float s = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xr[i] + bias[i];
        xr[i] = v;
        const float a = ar[i] + v;
        ar[i] = a;
        s += a;
    }
    const float mean = velox_block_sum(s, scratch) / dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float d = ar[i] - mean;
        ss += d * d;
    }
    const float inv = rsqrtf(velox_block_sum(ss, scratch) / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = (ar[i] - mean) * inv * w[i] + b[i];
}

VELOX_API int velox_portable_rope_table(const uint32_t* pos, int tokens, int rotary_dim, float theta, int axes,
                                        int layout, float* table) {
    if (tokens <= 0) return 0;
    rope_table_kernel<<<tokens, 64>>>(pos, tokens, rotary_dim, theta, axes, layout, table);
    return velox_launch_status();
}

VELOX_API int velox_portable_add_bias_rope(float* x, const float* bias, const float* table, int tokens, int heads,
                                           int head_dim, int rotary_dim) {
    if (tokens <= 0) return 0;
    add_bias_rope_kernel<<<tokens, 256>>>(x, bias, table, heads, head_dim, rotary_dim);
    return velox_launch_status();
}

VELOX_API int velox_portable_add_bias_gelu(float* x, const float* bias, long long len, int dim, int erf_kind) {
    add_bias_gelu_kernel<<<velox_grid_1d(len, 256), 256>>>(x, bias, len, dim, erf_kind);
    return velox_launch_status();
}

VELOX_API int velox_portable_add_bias_add_layer_norm(float* acc, float* x, const float* bias, const float* w,
                                                     const float* b, float* y, int rows, int dim, float eps) {
    add_bias_add_layer_norm_kernel<<<rows, 256>>>(acc, x, bias, w, b, y, dim, eps);
    return velox_launch_status();
}

// ---- MoE experts (Backend::moe_experts) ----
//
// Pairs p = r * k + j (row r, its j-th expert) are grouped by expert with a counting sort, then each
// expert runs tiled GEMMs over its gathered rows: jobs of 16 pairs (few rows choose any one expert) for one
// in a device slot, of 64 for one in mapped system RAM, whose weights cross PCIe once per job. Every pair
// writes its own scratch row, each dot product runs over k in order, and the final sum runs over j in
// order, so results depend neither on the grouping order nor on where an expert is.
namespace {

struct ExpertDesc {
    const uint8_t* records;
    const uint8_t* slots;
    const float* map;  // i32 bits: slot of expert e, or -1
    long long record_bytes, slot_bytes;
    int gate_fmt, up_fmt, down_fmt;
    long long gate_off, up_off, down_off;
    int width, hidden;
};

__device__ __forceinline__ const uint8_t* expert_record(const ExpertDesc& d, int e) {
    const int slot = static_cast<int>(__float_as_uint(d.map[e]));
    return slot >= 0 ? d.slots + static_cast<long long>(slot) * d.slot_bytes
                     : d.records + static_cast<long long>(e) * d.record_bytes;
}

__global__ void moe_count_kernel(const float* __restrict__ ids, int pairs, int experts, int* __restrict__ counts) {
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < pairs; p += gridDim.x * blockDim.x) {
        const unsigned e = __float_as_uint(ids[p]);
        if (e < static_cast<unsigned>(experts)) atomicAdd(counts + e, 1);
    }
}

// Pairs of a job: of an expert in a device slot, and of one in system RAM.
constexpr int kMoeNear = 16, kMoeFar = 64;

// Jobs a list must have room for: one part-filled per expert.
__host__ __device__ __forceinline__ int moe_jobs(int experts, int pairs) { return experts + pairs / kMoeNear + 1; }

// Single thread: offsets[e] = sum of counts below e; cursors reset. The jobs (expert, first of its pairs):
// the near ones from the front of `jobs`, the far ones from its back, the rest -1.
__global__ void moe_scan_kernel(const int* __restrict__ counts, const float* __restrict__ map, int* __restrict__ offsets,
                                int* __restrict__ cursor, int2* __restrict__ jobs, int experts, int room) {
    if (threadIdx.x != 0) return;
    int acc = 0, near = 0, far = room;
    for (int e = 0; e < experts; ++e) {
        offsets[e] = acc;
        cursor[e] = 0;
        acc += counts[e];
        const bool here = static_cast<int>(__float_as_uint(map[e])) >= 0;
        for (int p0 = 0; p0 < counts[e]; p0 += here ? kMoeNear : kMoeFar) jobs[here ? near++ : --far] = make_int2(e, p0);
    }
    offsets[experts] = acc;
    for (int i = near; i < far; ++i) jobs[i].x = -1;
}

__global__ void moe_fill_kernel(const float* __restrict__ ids, int pairs, int experts, const int* __restrict__ offsets,
                                int* __restrict__ cursor, int* __restrict__ list) {
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < pairs; p += gridDim.x * blockDim.x) {
        const unsigned e = __float_as_uint(ids[p]);
        if (e < static_cast<unsigned>(experts)) list[offsets[e] + atomicAdd(cursor + e, 1)] = p;
    }
}

// One job (P pairs of an expert) for 64 output rows of its gate and up (MATS 2, input x of the pair's token:
// out[p][i] = silu(gate_i . x) * (up_i . x)) or of its down (MATS 1, input the pair's own row of `in`).
// F: the format of the matrices (weight_x4), or -1.
template <int F, int MATS, int P>
__global__ void __launch_bounds__(4 * P)
moe_job_kernel(const float* __restrict__ in, ExpertDesc d, const int* __restrict__ offsets, const int* __restrict__ list,
               const int2* __restrict__ jobs, int k, float* __restrict__ out) {
    const long long rows = MATS == 2 ? d.width : d.hidden, cols = MATS == 2 ? d.hidden : d.width;
    const int tiles = static_cast<int>((rows + kTile - 1) / kTile);
    const int2 job = jobs[blockIdx.x / tiles];
    const int e = job.x;
    // A job of the other size (its expert is elsewhere) is the other launch's.
    if (e < 0 || (static_cast<int>(__float_as_uint(d.map[e])) >= 0) != (P == kMoeNear)) return;
    const uint8_t* rec = expert_record(d, e);
    const WDesc w[2] = {{rec + (MATS == 2 ? d.gate_off : d.down_off), MATS == 2 ? d.gate_fmt : d.down_fmt, rows, cols},
                        {rec + d.up_off, d.up_fmt, rows, cols}};
    const int begin = offsets[e] + job.y, count = min(offsets[e + 1] - begin, P);
    const int n0 = blockIdx.x % tiles * kTile, t = threadIdx.x;
    __shared__ __align__(16) float Xs[kTileK][P + 4];
    __shared__ __align__(16) float Ws[MATS][kTileK][kTile + 4];
    // Staging: a thread takes 4 columns of a pair's input and 4 P / 64 pieces of 4 weights.
    const int xr = t / 4, xk = (t % 4) * 4;
    const int xp = xr < count ? list[begin + xr] : -1;
    const float* xin = in + static_cast<size_t>(xp < 0 ? 0 : MATS == 2 ? xp / k : xp) * cols;
    constexpr int kPieces = P == 64 ? 1 : 4;  // 64 rows x 4 pieces of 4 columns over 4 P threads
    const int ty = t / 16, tx = t % 16;
    float acc[MATS][4][4] = {};
    for (long long k0 = 0; k0 < cols; k0 += kTileK) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const long long kk = k0 + xk + i;
            Xs[xk + i][xr] = xp >= 0 && kk < cols ? xin[kk] : 0.0f;
        }
#pragma unroll
        for (int q = 0; q < kPieces; ++q) {
            const int piece = t + q * 4 * P, wr = piece / 4, wk = (piece % 4) * 4;
#pragma unroll
            for (int a = 0; a < MATS; ++a) {
                float v[4] = {};
                if (n0 + wr < rows) {
                    if (F >= 0) {
                        weight_x4<F>(w[a], n0 + wr, k0 + wk, v);
                    } else {
                        for (int i = 0; i < 4; ++i) v[i] = k0 + wk + i < cols ? weight_at(w[a], n0 + wr, k0 + wk + i) : 0.0f;
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) Ws[a][wk + i][wr] = v[i];
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kTileK; ++kk) {
            const float4 xv = *reinterpret_cast<const float4*>(&Xs[kk][ty * 4]);
            const float x4[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int a = 0; a < MATS; ++a) {
                const float4 wv = *reinterpret_cast<const float4*>(&Ws[a][kk][tx * 4]);
                const float w4[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[a][i][j] += x4[i] * w4[j];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (ty * 4 + i >= count) continue;
        float* row = out + static_cast<size_t>(list[begin + ty * 4 + i]) * rows;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = n0 + tx * 4 + j;
            if (c >= rows) continue;
            const float g = acc[0][i][j];
            row[c] = MATS == 2 ? g / (1.0f + expf(-g)) * acc[MATS - 1][i][j] : g;
        }
    }
}

template <int F, int MATS>
void launch_moe_jobs(const float* in, const ExpertDesc& d, const int* offsets, const int* list, const int2* jobs,
                     int room, int k, float* out) {
    const int blocks = ((MATS == 2 ? d.width : d.hidden) + kTile - 1) / kTile * room;
    moe_job_kernel<F, MATS, kMoeNear><<<blocks, 4 * kMoeNear>>>(in, d, offsets, list, jobs, k, out);
    moe_job_kernel<F, MATS, kMoeFar><<<blocks, 4 * kMoeFar>>>(in, d, offsets, list, jobs, k, out);
}

__global__ void moe_combine_kernel(const float* __restrict__ o, const float* __restrict__ w, int rows, int k,
                                   int hidden, float* __restrict__ y) {
    const long long n = static_cast<long long>(rows) * hidden;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long r = i / hidden, c = i % hidden;
        float acc = 0.0f;
        for (int j = 0; j < k; ++j) acc += w[r * k + j] * o[(r * k + j) * hidden + c];
        y[i] = acc;
    }
}

}  // namespace

// f32 slots of scratch velox_portable_moe_experts needs.
VELOX_API long long velox_portable_moe_scratch(int experts, int pairs, int width, int hidden) {
    // counts, offsets, cursors, the pair list, the jobs (8-byte aligned), then h and o.
    return 3LL * experts + 1 + pairs + 1 + 2LL * moe_jobs(experts, pairs) + static_cast<long long>(pairs) * (width + hidden);
}

VELOX_API int velox_portable_moe_experts(const float* x, const float* ids, const float* w, const uint8_t* records,
                                         const uint8_t* slots, const float* map, long long record_bytes,
                                         long long slot_bytes, int experts,
                                         int gate_fmt, long long gate_off, int up_fmt, long long up_off, int down_fmt,
                                         long long down_off, int width, int hidden, int rows, int k, float* y,
                                         float* scratch) {
    const int pairs = rows * k;
    int* counts = reinterpret_cast<int*>(scratch);
    int* offsets = counts + experts;
    int* cursor = offsets + experts + 1;
    int* list = cursor + experts;
    const int room = moe_jobs(experts, pairs);
    int2* jobs = reinterpret_cast<int2*>((reinterpret_cast<uintptr_t>(list + pairs) + 7) / 8 * 8);
    float* h = scratch + 3LL * experts + 1 + pairs + 1 + 2LL * room;
    float* o = h + static_cast<size_t>(pairs) * width;
    if (cudaError_t e = cudaMemsetAsync(counts, 0, sizeof(int) * experts, 0)) return static_cast<int>(e);
    moe_count_kernel<<<velox_grid_1d(pairs, 256), 256>>>(ids, pairs, experts, counts);
    moe_scan_kernel<<<1, 32>>>(counts, map, offsets, cursor, jobs, experts, room);
    moe_fill_kernel<<<velox_grid_1d(pairs, 256), 256>>>(ids, pairs, experts, offsets, cursor, list);
    const ExpertDesc d{records, slots,  map,     record_bytes, slot_bytes, gate_fmt, up_fmt,
                       down_fmt, gate_off, up_off, down_off, width,      hidden};
    const auto nv = [&](int fmt, long long off, long long cols) {
        return weight_x4_format(WDesc{records + off, fmt, 1, cols}) == VELOX_FMT_NVFP4 &&
               weight_x4_format(WDesc{slots + off, fmt, 1, cols}) == VELOX_FMT_NVFP4 && record_bytes % 4 == 0 && slot_bytes % 4 == 0;
    };
    if (nv(gate_fmt, gate_off, hidden) && nv(up_fmt, up_off, hidden))
        launch_moe_jobs<VELOX_FMT_NVFP4, 2>(x, d, offsets, list, jobs, room, k, h);
    else
        launch_moe_jobs<-1, 2>(x, d, offsets, list, jobs, room, k, h);
    if (nv(down_fmt, down_off, width))
        launch_moe_jobs<VELOX_FMT_NVFP4, 1>(h, d, offsets, list, jobs, room, k, o);
    else
        launch_moe_jobs<-1, 1>(h, d, offsets, list, jobs, room, k, o);
    moe_combine_kernel<<<velox_grid_1d(static_cast<long long>(rows) * hidden, 256), 256>>>(o, w, rows, k, hidden, y);
    return velox_launch_status();
}

// ---- Image resize and patchify (Backend::resize_patchify) ----
//
// velox_frontend::image::preprocess on the device, the same arithmetic value for value: the
// intrinsics keep every product and sum separately rounded (no FMA contraction).

// Words per image in the job table: see velox_portable_resize_patchify.
#define VELOX_RESIZE_WORDS 11
// src, width, height, out_width, out_height, x_spans, y_spans, tmp, patch, first row-pass item,
// first output pixel.

__device__ __forceinline__ const uint32_t* resize_job(const uint32_t* jobs, int count, uint32_t item, int key) {
    int lo = 0, hi = count - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (jobs[mid * VELOX_RESIZE_WORDS + key] <= item) lo = mid;
        else hi = mid - 1;
    }
    return jobs + lo * VELOX_RESIZE_WORDS;
}

__global__ void resize_rows_kernel(const uint8_t* src, const uint32_t* jobs, int count, const uint32_t* spans,
                                   const float* weights, uint8_t* tmp, uint32_t total) {
    const uint32_t item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= total) return;
    const uint32_t* j = resize_job(jobs, count, item, 9);
    const uint32_t local = item - j[9], width = j[1], out_w = j[3];
    const uint32_t y = local / out_w, x = local % out_w;
    const uint32_t* span = spans + 3 * (j[5] + x);
    const uint8_t* from = src + j[0] + (size_t)(y * width + span[0]) * 3;
    uint8_t* to = tmp + j[7] + (size_t)local * 3;
    const float* w = weights + span[2];
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
    for (uint32_t k = 0; k < span[1]; k++, from += 3) {
        acc0 = __fadd_rn(acc0, __fmul_rn(w[k], (float)from[0]));
        acc1 = __fadd_rn(acc1, __fmul_rn(w[k], (float)from[1]));
        acc2 = __fadd_rn(acc2, __fmul_rn(w[k], (float)from[2]));
    }
    to[0] = (uint8_t)fminf(fmaxf(rintf(acc0), 0.f), 255.f);
    to[1] = (uint8_t)fminf(fmaxf(rintf(acc1), 0.f), 255.f);
    to[2] = (uint8_t)fminf(fmaxf(rintf(acc2), 0.f), 255.f);
}

__global__ void resize_patch_kernel(const uint8_t* tmp, const uint32_t* jobs, int count, const uint32_t* spans,
                                    const float* weights, const float* lut, float* out, uint32_t total) {
    const uint32_t item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= total) return;
    const uint32_t* j = resize_job(jobs, count, item, 10);
    const uint32_t local = item - j[10], out_w = j[3];
    const uint32_t y = local / out_w, x = local % out_w;
    const uint32_t* span = spans + 3 * (j[6] + y);
    const uint8_t* from = tmp + j[7] + (size_t)(span[0] * out_w + x) * 3;
    const float* w = weights + span[2];
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
    for (uint32_t k = 0; k < span[1]; k++, from += out_w * 3) {
        acc0 = __fadd_rn(acc0, __fmul_rn(w[k], (float)from[0]));
        acc1 = __fadd_rn(acc1, __fmul_rn(w[k], (float)from[1]));
        acc2 = __fadd_rn(acc2, __fmul_rn(w[k], (float)from[2]));
    }
    // 16 x 16 patches in 2 x 2 merge groups, then channel, temporal slot, row, column.
    const uint32_t group = (y / 32) * (out_w / 32) + x / 32;
    const uint32_t patch = j[8] + group * 4 + ((y / 16) % 2) * 2 + (x / 16) % 2;
    float* to = out + (size_t)patch * 1536 + (y % 16) * 16 + x % 16;
    const float v0 = lut[(uint32_t)fminf(fmaxf(rintf(acc0), 0.f), 255.f)];
    const float v1 = lut[(uint32_t)fminf(fmaxf(rintf(acc1), 0.f), 255.f)];
    const float v2 = lut[(uint32_t)fminf(fmaxf(rintf(acc2), 0.f), 255.f)];
    to[0] = v0;
    to[256] = v0;
    to[512] = v1;
    to[768] = v1;
    to[1024] = v2;
    to[1280] = v2;
}

// `jobs`: VELOX_RESIZE_WORDS per image; `rows` and `pixels` the two passes' item counts.
VELOX_API int velox_portable_resize_patchify(const uint8_t* src, const uint32_t* jobs, int count, const uint32_t* spans,
                                             const float* weights, const float* lut, uint8_t* tmp, float* out,
                                             uint32_t rows, uint32_t pixels) {
    if (count <= 0) return 0;
    resize_rows_kernel<<<(rows + 255) / 256, 256>>>(src, jobs, count, spans, weights, tmp, rows);
    resize_patch_kernel<<<(pixels + 255) / 256, 256>>>(tmp, jobs, count, spans, weights, lut, out, pixels);
    return velox_launch_status();
}
