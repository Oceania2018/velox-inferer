// Quantized KV cache rows: formats, scalar codecs and the warp row loader shared by the portable
// KV kernels (portable_kv.cu) and variant kernels that read caches directly. Moved here from
// portable_kv.cu unchanged, so every reader decodes a row with the same arithmetic (bit for bit).
// Formats are specified in velox-core/src/kv.rs; the row layout is described in portable_kv.cu.
#pragma once

#include <math.h>

#include <cuda_fp16.h>

#include "velox_common.cuh"

#define VELOX_KV_F32 0
#define VELOX_KV_BF16 1
#define VELOX_KV_FP8 2
#define VELOX_KV_NVFP4 3

namespace {

__host__ __device__ inline int kv_row_bytes(int fmt, int d) {
    switch (fmt) {
        case VELOX_KV_BF16: return (2 * d + 15) & ~15;
        case VELOX_KV_FP8: return (d + 4 + 15) & ~15;
        case VELOX_KV_NVFP4: return (d / 2 + d / 16 + 15) & ~15;
        default: return 4 * d;
    }
}

// ---- scalar codecs (match velox_core::quant / format bit for bit) ----

__device__ __forceinline__ float kv_bf16_to_f32(unsigned b) { return __uint_as_float(b << 16); }

__device__ __forceinline__ unsigned short kv_f32_to_bf16(float v) {
    const unsigned b = __float_as_uint(v);
    if (isnan(v)) return static_cast<unsigned short>((b >> 16) | 0x40);
    return static_cast<unsigned short>((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float kv_e4m3_to_f32(unsigned b) {
    const unsigned e = (b >> 3) & 15u, m = b & 7u;
    if ((b & 0x7fu) == 0x7fu) return NAN;
    const float v = e == 0 ? static_cast<float>(m) * 0x1p-9f : __uint_as_float(((e + 120u) << 23) | (m << 20));
    return (b & 0x80u) ? -v : v;
}

// f32 -> E4M3FN, round to nearest even, saturating to 448; NaN -> 0x7f.
__device__ __forceinline__ unsigned kv_f32_to_e4m3(float x) {
    if (isnan(x)) return 0x7fu;
    const unsigned sign = (__float_as_uint(x) >> 24) & 0x80u;
    const float a = fabsf(x);
    unsigned code;
    if (a < 0x1p-6f) {
        code = static_cast<unsigned>(__float2int_rn(a * 512.0f));  // subnormal step 2^-9
    } else if (a > 448.0f) {
        code = 0x7eu;
    } else {
        const unsigned ua = __float_as_uint(a);
        int e = static_cast<int>(ua >> 23) - 127;
        unsigned q = (ua >> 20) & 7u;
        const unsigned rem = ua & 0xfffffu;
        if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) ++q;
        if (q == 8u) {
            q = 0;
            ++e;
        }
        code = (static_cast<unsigned>(e + 7) << 3) | q;
        if (code > 0x7eu) code = 0x7eu;
    }
    return sign | code;
}

__device__ __forceinline__ float kv_e2m1_to_f32(unsigned c) {
    const unsigned e = (c >> 1) & 3u, m = c & 1u;
    const float v = e == 0 ? (m ? 0.5f : 0.0f) : __uint_as_float(((e + 126u) << 23) | (m << 22));
    return (c & 8u) ? -v : v;
}

// f32 -> E2M1 (low nibble), round to nearest even, saturating to 6.
__device__ __forceinline__ unsigned kv_f32_to_e2m1(float x) {
    const unsigned sign = (__float_as_uint(x) >> 28) & 8u;
    const float a = fabsf(x);
    unsigned c;
    if (isnan(a)) {
        c = 7;
    } else if (a < 1.0f) {
        c = static_cast<unsigned>(__float2int_rn(a * 2.0f));
    } else if (a < 2.0f) {
        c = 2u + static_cast<unsigned>(__float2int_rn((a - 1.0f) * 2.0f));
    } else if (a < 4.0f) {
        c = 4u + static_cast<unsigned>(__float2int_rn(a - 2.0f));
    } else {
        const float r = rintf((a - 4.0f) * 0.5f);
        c = r >= 1.0f ? 7u : 6u;
    }
    return sign | c;
}

// f32 -> f16 -> f32 (RNE) for a positive value in [2^-24, 65504].
__device__ __forceinline__ float kv_round_f16(float x) {
    if (x < 0x1p-14f) return rintf(x * 0x1p24f) * 0x1p-24f;
    const unsigned u = __float_as_uint(x);
    return __uint_as_float((u + 0xfffu + ((u >> 13) & 1u)) & ~0x1fffu);
}

// Normalized Sylvester-Hadamard transform of one 32*PER row held as x[p] = row[lane + 32p], in
// ascending stride order (lane bits, then register bits), then one multiply by `norm`. Every lane
// of the warp must call it.
template <int PER>
__device__ __forceinline__ void kv_hadamard(float (&x)[PER], int lane, float norm) {
#pragma unroll
    for (int s = 1; s < VELOX_WARP; s <<= 1) {
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const float peer = __shfl_xor_sync(0xffffffffu, x[p], s);
            x[p] = (lane & s) ? __fsub_rn(peer, x[p]) : __fadd_rn(x[p], peer);
        }
    }
#pragma unroll
    for (int span = 1; span < PER; span <<= 1) {
#pragma unroll
        for (int base = 0; base < PER; base += 2 * span) {
#pragma unroll
            for (int o = 0; o < span; ++o) {
                const float lo = x[base + o], hi = x[base + o + span];
                x[base + o] = __fadd_rn(lo, hi);
                x[base + o + span] = __fsub_rn(lo, hi);
            }
        }
    }
#pragma unroll
    for (int p = 0; p < PER; ++p) x[p] = __fmul_rn(x[p], norm);
}

template <int FMT>
struct KvRot {
    static constexpr bool k = FMT == VELOX_KV_FP8 || FMT == VELOX_KV_NVFP4;
    static constexpr bool v = FMT == VELOX_KV_NVFP4;
};

// ---- row loaders ----

// Lane `lane`'s elements x[p] = row[lane + 32p] (zero past head_dim).
template <int FMT, int PER>
__device__ __forceinline__ void kv_load_lane(const unsigned char* __restrict__ row, int d, int lane,
                                             float (&x)[PER]) {
    if (FMT == VELOX_KV_F32) {
        const float* w = reinterpret_cast<const float*>(row);
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int i = lane + p * VELOX_WARP;
            x[p] = i < d ? w[i] : 0.0f;
        }
    } else if (FMT == VELOX_KV_BF16) {
        const unsigned short* w = reinterpret_cast<const unsigned short*>(row);
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int i = lane + p * VELOX_WARP;
            x[p] = i < d ? kv_bf16_to_f32(w[i]) : 0.0f;
        }
    } else if (FMT == VELOX_KV_FP8) {
        const float s = *reinterpret_cast<const float*>(row + d);
#pragma unroll
        for (int p = 0; p < PER; ++p) x[p] = kv_e4m3_to_f32(row[lane + p * VELOX_WARP]) * s;
    } else {
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int i = lane + p * VELOX_WARP;
            const unsigned byte = row[i >> 1];
            x[p] = kv_e2m1_to_f32((lane & 1) ? byte >> 4 : byte & 15u) * kv_e4m3_to_f32(row[d / 2 + (i >> 4)]);
        }
    }
}

}  // namespace
