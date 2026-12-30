// RTX 5090 tensor-core linear for prefill: activations are rounded on the fly to the precision the
// artifact allows (NVFP4 for AllowA4 + NVFP4 weights, E4M3 for AllowA8 + FP8 weights) and
// multiplied with block-scaled MMA on sm_120a:
//
//   A4 x W4: mma.sync.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 (E2M1, UE4M3 per 16)
//   A8 x W8: mma.sync.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32 with unit UE8M0 scales,
//            which runs at full rate with FP32 accumulation; row scales are applied after.
//
// Both operands are 32 bytes of codes per row per MMA k-step, so one tile loop serves both. The
// host-side reference rounding is velox_core::quant; the quantizers below perform the same
// single-precision operations in the same order.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

#include <mutex>
#include <unordered_map>

#include "velox_common.cuh"

namespace {

// ---------------------------------------------------------------------------------------------
// Activation quantizers.

__device__ __forceinline__ uint8_t to_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float from_e4m3(uint8_t b) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(__half(h));
}

// Two E2M1 codes in one byte: `lo` in bits 0-3, `hi` in bits 4-7 (RNE, saturating).
__device__ __forceinline__ uint32_t e2m1x2(float lo, float hi) {
    uint32_t r;
    asm("{\n.reg .b8 b;\ncvt.rn.satfinite.e2m1x2.f32 b, %1, %2;\ncvt.u32.u8 %0, b;\n}"
        : "=r"(r)
        : "f"(hi), "f"(lo));
    return r;
}

// One thread per 16-element group. Rows in [m, m_pad) are written as zeros so the GEMM can read
// whole tiles. codes: [m_pad, k/2], scales: [m_pad, k/16].
// KMAJOR (the TMA path): scales[(k64 * m_pad + row) * 4 + q] for group 4 * k64 + q, so a k64 step's
// words for consecutive rows are contiguous.
template <bool KMAJOR = false>
__global__ void quant_nvfp4_kernel(const float* __restrict__ x, int m, int m_pad, int k, float divisor,
                                   uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const int groups = k / 16;
    const long long g = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= static_cast<long long>(m_pad) * groups) return;
    const int row = static_cast<int>(g / groups), grp = static_cast<int>(g % groups);
    uint2 packed = make_uint2(0, 0);
    uint8_t s = 0;
    if (row < m) {
        const float4* src = reinterpret_cast<const float4*>(x + static_cast<long long>(row) * k + grp * 16);
        float v[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 t = src[q];
            v[4 * q] = t.x, v[4 * q + 1] = t.y, v[4 * q + 2] = t.z, v[4 * q + 3] = t.w;
        }
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
        s = to_e4m3(__fdiv_rn(__fmul_rn(divisor, amax), 6.0f));
        if (s != 0) {
            const float ds = from_e4m3(s);
            uint32_t w[2] = {0, 0};
#pragma unroll
            for (int i = 0; i < 16; i += 2) {
                const float a = __fdiv_rn(__fmul_rn(v[i], divisor), ds);
                const float b = __fdiv_rn(__fmul_rn(v[i + 1], divisor), ds);
                w[i / 8] |= e2m1x2(a, b) << (8 * ((i / 2) % 4));
            }
            packed = make_uint2(w[0], w[1]);
        }
    }
    *reinterpret_cast<uint2*>(codes + g * 8) = packed;
    if (KMAJOR) scales[(static_cast<long long>(grp / 4) * m_pad + row) * 4 + grp % 4] = s;
    else scales[g] = s;
}

// One block per row: scale = amax / 448, codes = e4m3(x * (1 / scale)). codes: [m_pad, k].
__global__ void quant_fp8_kernel(const float* __restrict__ x, int m, int k, uint8_t* __restrict__ codes,
                                 float* __restrict__ row_scale) {
    __shared__ float scratch[VELOX_WARP];
    const int row = blockIdx.x;
    uint8_t* out = codes + static_cast<long long>(row) * k;
    if (row >= m) {
        for (int c = threadIdx.x * 4; c < k; c += blockDim.x * 4) *reinterpret_cast<uint32_t*>(out + c) = 0;
        if (threadIdx.x == 0) row_scale[row] = 0.0f;
        return;
    }
    const float* xr = x + static_cast<long long>(row) * k;
    float amax = 0.0f;
    for (int c = threadIdx.x * 4; c < k; c += blockDim.x * 4) {
        const float4 t = *reinterpret_cast<const float4*>(xr + c);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)), fmaxf(fabsf(t.z), fabsf(t.w))));
    }
    // Block max via the sum helper's pattern.
    amax = velox_warp_max(amax);
    if (threadIdx.x % VELOX_WARP == 0) scratch[threadIdx.x / VELOX_WARP] = amax;
    __syncthreads();
    if (threadIdx.x < VELOX_WARP) {
        float v = threadIdx.x < blockDim.x / VELOX_WARP ? scratch[threadIdx.x] : 0.0f;
        v = velox_warp_max(v);
        if (threadIdx.x == 0) scratch[0] = v;
    }
    __syncthreads();
    const float scale = __fdiv_rn(scratch[0], 448.0f);
    const float inv = scale > 0.0f ? __fdiv_rn(1.0f, scale) : 0.0f;
    for (int c = threadIdx.x * 4; c < k; c += blockDim.x * 4) {
        const float4 t = *reinterpret_cast<const float4*>(xr + c);
        const uint32_t w = to_e4m3(__fmul_rn(t.x, inv)) | (to_e4m3(__fmul_rn(t.y, inv)) << 8) |
                           (to_e4m3(__fmul_rn(t.z, inv)) << 16) | (static_cast<uint32_t>(to_e4m3(__fmul_rn(t.w, inv))) << 24);
        *reinterpret_cast<uint32_t*>(out + c) = w;
    }
    if (threadIdx.x == 0) row_scale[row] = scale;
}

// quant_fp8_kernel of silu(x) (x * sigmoid(x), the values the portable silu_kernel stores), rows < m
// only; x is left as it was.
__device__ __forceinline__ float q8_silu(float v) { return v * (1.0f / (1.0f + expf(-v))); }

__global__ void quant_fp8_silu_kernel(const float* __restrict__ x, int k, uint8_t* __restrict__ codes,
                                      float* __restrict__ row_scale) {
    __shared__ float scratch[VELOX_WARP];
    const int row = blockIdx.x;
    uint8_t* out = codes + static_cast<long long>(row) * k;
    const float* xr = x + static_cast<long long>(row) * k;
    float amax = 0.0f;
    for (int c = threadIdx.x * 4; c < k; c += blockDim.x * 4) {
        const float4 t = *reinterpret_cast<const float4*>(xr + c);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(q8_silu(t.x)), fabsf(q8_silu(t.y))),
                                 fmaxf(fabsf(q8_silu(t.z)), fabsf(q8_silu(t.w)))));
    }
    amax = velox_warp_max(amax);
    if (threadIdx.x % VELOX_WARP == 0) scratch[threadIdx.x / VELOX_WARP] = amax;
    __syncthreads();
    if (threadIdx.x < VELOX_WARP) {
        float v = threadIdx.x < blockDim.x / VELOX_WARP ? scratch[threadIdx.x] : 0.0f;
        v = velox_warp_max(v);
        if (threadIdx.x == 0) scratch[0] = v;
    }
    __syncthreads();
    const float scale = __fdiv_rn(scratch[0], 448.0f);
    const float inv = scale > 0.0f ? __fdiv_rn(1.0f, scale) : 0.0f;
    for (int c = threadIdx.x * 4; c < k; c += blockDim.x * 4) {
        const float4 t = *reinterpret_cast<const float4*>(xr + c);
        const uint32_t w = to_e4m3(__fmul_rn(q8_silu(t.x), inv)) | (to_e4m3(__fmul_rn(q8_silu(t.y), inv)) << 8) |
                           (to_e4m3(__fmul_rn(q8_silu(t.z), inv)) << 16) |
                           (static_cast<uint32_t>(to_e4m3(__fmul_rn(q8_silu(t.w), inv))) << 24);
        *reinterpret_cast<uint32_t*>(out + c) = w;
    }
    if (threadIdx.x == 0) row_scale[row] = scale;
}

// ---------------------------------------------------------------------------------------------
// GEMM. Tile configurations: Cfg<WM, WN, MT, .., NT> has WM x WN warps, each covering MT x 16
// tokens and NT x 8 weight rows, so a block is BM = WM * MT * 16 tokens by BN = WN * NT * 8 rows.
//   Wide:  256 x 128, 256 threads, 64 x 64 per warp (prefill grids of at least kWideBlocks)
//   Big:   128 x 128, 256 threads, 64 x 32 per warp (smaller prefill grids)
//   Small:  16 / 32 / 64 x 64, 64 threads (verify, drafts, short chunks: m <= 64), with split-K so a
//           handful of tokens still spreads the weight stream over every SM.


enum Kind { kFp4 = 0, kFp8 = 1 };

template <int WM_, int WN_, int MT_, int ST_, int KS_, int NT_ = 4>
struct Cfg {
    // ST: cp.async pipeline stages. KS: MMA k-steps (32 code bytes each) per stage, so each weight
    // row is read in BK-byte contiguous pieces; longer pieces keep DRAM pages open for skinny m.
    // NT: n8 tiles per warp (each warp covers MT x 16 tokens by NT x 8 weight rows).
    static constexpr int WM = WM_, WN = WN_, MT = MT_, ST = ST_, KS = KS_, BK = KS_ * 32, NT = NT_;
    static constexpr int BM = WM * MT * 16, BN = WN * NT * 8, THREADS = WM * WN * 32;
};
// Prefill. Wide's 64 x 64 warp tiles issue 32 MMAs per k-step per warp (Big: 16) and reuse each
// operand fragment more, but a quarter-size grid under-fills 170 SMs on narrow outputs. RTX 5090,
// m = 512 / 2048 (us): NVFP4 [34816,5120] Big 340 / 1300, Wide 293 / 946; [5120,17408] Big
// 114 / 468, Wide 201 / 485; FP8 [16384,5120] Big 247 / 733, Wide 221 / 725.
using Wide = Cfg<4, 2, 4, 3, 2, 8>;
using Big = Cfg<2, 4, 4, 3, 2>;
// Narrow outputs at prefill widths (HC down: 256 rows): 64 x 64 tiles fill the SMs.
using Mid64 = Cfg<2, 2, 2, 3, 2, 4>;
// HC down at prefill widths: 64 x 128 tiles over 8 warps, so each activation tile feeds twice the
// weight rows (k-steps of every output in order, as Mid64: bit-identical). bench-hc t = 6576,
// hc_premix_bf16r 480 -> 462 us; 64 x 128 on 4 warps and 64 x 64 on 8 warps gained less.
using Mid128 = Cfg<2, 4, 2, 3, 2, 4>;
// Skinny m (decode, verify, drafts) is weight-streaming: 64 rows per block, 128 contiguous bytes
// per row per stage and four stages measured best on the RTX 5090 (m = 8: lm_head 1.05 -> 1.53
// TB/s, MLP gate|up 0.96 -> 1.29 TB/s).
// The tile is as tall as the batch (16 / 32 / 64 tokens), so a batched verify of several lanes
// still streams the weights once (16-row tiles took two or four passes at m = 17..64).
template <int MT>
using SmallT = Cfg<1, 2, MT, 4, 4>;
template <int MT>
using Small64T = Cfg<1, 2, MT, 3, 2>;  // K whose code bytes are not a multiple of SmallT::BK
using Small = SmallT<1>;

template <class C, bool SW>
struct Smem {
    uint8_t a[C::ST][C::BM * C::BK];
    uint8_t b[C::ST][C::BN * C::BK];
    uint32_t a_scale[C::ST][C::BM][C::KS];  // FP4: per row, the scale word of each of the stage's k64 steps
    // FP4: the weight's swizzled 128x4 scale tiles, as stored (SwiGLU: gate's, then up's).
    uint8_t b_scale[C::ST][C::KS][SW ? 2 : 1][512];
};

// 16-byte chunk c of row r lives at chunk c ^ ((r >> 1) & 3) for 64-byte rows and c ^ (r & 7) for
// 128 bytes and wider: ldmatrix over 8 rows is conflict-free either way.
template <int BK>
__device__ __forceinline__ int swz(int row, int byte) {
    constexpr int chunks = BK / 16;
    const int x = BK == 64 ? (row >> 1) & 3 : row & 7;
    return row * BK + ((((byte >> 4) ^ x) & (chunks - 1)) << 4) + (byte & 15);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// A shared-memory word. The tile structs are reached through a uintptr_t-aligned cast, so plain
// reads of their scale words compiled to generic LD (ncu, NVFP4 SwiGLU m = 2048: 24 per stage per
// thread); ld.shared took 1.5-2.7% off the prefill GEMMs at m = 2048 and 0.5% off a 24k prefill.
__device__ __forceinline__ uint32_t lds32(const void* p) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(p)));
    return v;
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src),
                 "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma_fp4(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                        uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0),
          "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

__device__ __forceinline__ void mma_fp8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0x7fu), "h"((uint16_t)0),
          "h"((uint16_t)0), "r"(0x7fu), "h"((uint16_t)0), "h"((uint16_t)0));
}

struct GemmArgs {
    const uint8_t* a;         // [m_pad, kb] activation codes
    const uint8_t* a_scales;  // FP4: [m_pad, k/16] UE4M3;  FP8: unused
    const float* a_row;       // FP8: [m_pad] row scales
    const uint8_t* w;         // weight payload (parent)
    long long parent_rows;
    long long row_begin;
    int rows;                 // view rows
    int m;
    int k;                    // logical K
    int kb;                   // code bytes per row
    float alpha;              // FP4: 1 / (input divisor * weight divisor)
    int kt_per_split;         // stages per blockIdx.z slice
    float* y;                 // [m, rows], or [splits, m, rows] partials when split
    // SwiGLU (y = silu(x . gate^T) * (x . up^T)): w / parent_rows / row_begin / alpha are gate's,
    // these up's; rows counts output columns.
    const uint8_t* w2;
    long long parent_rows2;
    long long row_begin2;
    float alpha2;
    int m_pad;                // TMA path: activation rows as quantized (its scales are k64-major)
    int m_major;              // block order (block_order); 0: weight tiles fastest
    // SwiGLU only (velox_5090_swiglu_down_a4): when q_codes is set the epilogue writes, instead of
    // the f32 output, that output as the next projection's NVFP4 input: exactly the codes and
    // scales quantize_a4 writes from the f32 values (divisor q_div, scales k64-major when
    // q_kmajor, rows padded to q_m_pad; padding rows are left unwritten, their products unused).
    uint8_t* q_codes;
    uint8_t* q_scales;
    float q_div;
    int q_m_pad;
    int q_kmajor;
    // Plain epilogue (velox_5090_linear_a8_gate): y = v * sigmoid(rgate[rg_off + t * rg_stride]),
    // the product rounded as velox_portable_sigmoid_scale_rows rounds it after the plain store.
    // Split-K grids apply it after the partials are summed (sum_splits_gate).
    const float* rgate;
    long long rg_off;
    long long rg_stride;
    // Plain epilogue: y holds bf16 (RNE of the f32 value, [m, rows] packed); never split.
    int bf16_out;
};

// sigmoid as portable_qwen4.cu's sigmoidf_ computes it (bit-identical gates).
__device__ __forceinline__ float rg_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ const uint8_t* fp4_scale_plane(const uint8_t* w, long long parent_rows, int kb) {
    return w + (parent_rows * kb + 255) / 256 * 256;
}

// SwiGLU tiles: a block computes BN / 2 output columns from n0. Each warp's NT x 8 weight rows are
// the gate rows of its NT x 4 columns followed by the up rows of the same columns, so a thread
// holds both accumulators of every output it writes. B row `row` of the tile: (up?, column).
template <class C>
__device__ __forceinline__ void swiglu_row(int row, int& half, int& col) {
    constexpr int per_warp = C::NT * 8, half_rows = C::NT * 4;
    const int within = row % per_warp;
    half = within / half_rows;
    col = (row / per_warp) * half_rows + within % half_rows;
}

template <class C, int KIND, bool SW>
__device__ __forceinline__ void load_stage(Smem<C, SW>& s, const GemmArgs& p, int stage, int kt, int m0, int n0) {
    const int t = threadIdx.x;
    constexpr int chunks = C::BK / 16;
    const int kbyte = kt * C::BK;
#pragma unroll
    for (int idx = t; idx < C::BM * chunks; idx += C::THREADS) {
        const int row = idx / chunks, chunk = idx % chunks;
        cp_async16(s.a[stage] + swz<C::BK>(row, chunk * 16),
                   p.a + static_cast<long long>(m0 + row) * p.kb + kbyte + chunk * 16, true);
    }
#pragma unroll
    for (int idx = t; idx < C::BN * chunks; idx += C::THREADS) {
        const int row = idx / chunks, chunk = idx % chunks;
        const uint8_t* w = p.w;
        long long wrow;
        bool ok;
        if (SW) {
            int half, col;
            swiglu_row<C>(row, half, col);
            ok = n0 + col < p.rows;
            w = half ? p.w2 : p.w;
            wrow = (half ? p.row_begin2 : p.row_begin) + n0 + col;
        } else {
            wrow = p.row_begin + n0 + row;
            ok = wrow < p.parent_rows;
        }
        cp_async16(s.b[stage] + swz<C::BK>(row, chunk * 16), w + (ok ? wrow : 0) * p.kb + kbyte + chunk * 16, ok);
    }
    if (KIND == kFp4) {
        // KS k64 steps per stage. A: 8-byte copies of two scale words per row. B: KS contiguous
        // 512-byte tiles (SwiGLU: gate's and up's; a block's BN / 2 columns lie in one tile).
        const int k64 = kt * C::KS;
        for (int idx = t; idx < C::BM * (C::KS / 2); idx += C::THREADS) {
            const int row = idx / (C::KS / 2), pair = idx % (C::KS / 2);
            cp_async8(&s.a_scale[stage][row][2 * pair],
                      p.a_scales + static_cast<long long>(m0 + row) * (p.k / 16) + (k64 + 2 * pair) * 4);
        }
        constexpr int tiles = SW ? 2 : 1;
        for (int idx = t; idx < C::KS * tiles * 32; idx += C::THREADS) {
            const int step = idx / (tiles * 32), half = (idx >> 5) % tiles, off = (idx & 31) * 16;
            const uint8_t* plane = half ? fp4_scale_plane(p.w2, p.parent_rows2, p.kb) : fp4_scale_plane(p.w, p.parent_rows, p.kb);
            const long long tile = ((half ? p.row_begin2 : p.row_begin) + n0) / 128;
            cp_async16(&s.b_scale[stage][step][half][off], plane + (tile * (p.k / 64) + k64 + step) * 512 + off, true);
        }
    }
}

// The SwiGLU epilogue writing the next projection's NVFP4 input (GemmArgs::q_codes). A warp's
// output columns come in 16-wide groups (n8 tiles 2j and 2j + 1 of its NT / 2): one NVFP4 block of
// the next projection's K. A lane holds 4 of its 16 values per row (columns 2q, 2q + 1, 8 + 2q,
// 9 + 2q), the block's amax is the quad's, and every value goes through quant_nvfp4_kernel's
// arithmetic (the f32 values are the ones the plain SwiGLU epilogue stores), so codes and scales
// match quantize_a4 of that output bit for bit.
template <class C, int KIND>
__device__ __forceinline__ void swiglu_store_a4(const float (&acc)[C::MT][C::NT][4], const GemmArgs& p, int m0,
                                                int n0, int wm, int wn, int lane) {
    static_assert(C::NT % 4 == 0, "SwiGLU NVFP4 epilogue: a warp's columns must be whole 16-column groups");
    constexpr int WROWS = C::MT * 16;
    const int g = lane >> 2, q = lane & 3;
    const int kq = p.rows;  // the next projection's K
    const uint16_t* gs = reinterpret_cast<const uint16_t*>(p.w + (p.parent_rows * p.kb + 255) / 256 * 256);
    const uint16_t* us = reinterpret_cast<const uint16_t*>(p.w2 + (p.parent_rows2 * p.kb + 255) / 256 * 256);
#pragma unroll
    for (int j = 0; j < C::NT / 4; ++j) {
        const int col0 = n0 + wn * (C::NT * 4) + j * 16;  // the group's first column
        float fg[2][2], fu[2][2];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int n = col0 + s * 8 + 2 * q;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                fg[s][e] = p.alpha, fu[s][e] = p.alpha2;
                if (KIND == kFp8) {
                    const bool in = n + e < p.rows;
                    fg[s][e] = in ? __uint_as_float(static_cast<uint32_t>(gs[p.row_begin + n + e]) << 16) : 0.0f;
                    fu[s][e] = in ? __uint_as_float(static_cast<uint32_t>(us[p.row_begin2 + n + e]) << 16) : 0.0f;
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                // Every lane computes (the quad's shuffles need all 32); only real rows store.
                const int t = m0 + wm * WROWS + mt * 16 + g + h * 8;
                const float xs = KIND == kFp8 && t < p.m ? p.a_row[t] : 1.0f;
                float v[2][2];
                float amax = 0.0f;
#pragma unroll
                for (int s = 0; s < 2; ++s) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float gv = acc[mt][2 * j + s][2 * h + e] * fg[s][e] * xs;
                        const float uv = acc[mt][2 * j + s + C::NT / 2][2 * h + e] * fu[s][e] * xs;
                        v[s][e] = gv / (1.0f + expf(-gv)) * uv;
                        amax = fmaxf(amax, fabsf(v[s][e]));
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const uint8_t sc = to_e4m3(__fdiv_rn(__fmul_rn(p.q_div, amax), 6.0f));
                uint32_t lo = 0, hi = 0;
                if (sc != 0) {
                    const float ds = from_e4m3(sc);
                    const auto f = [&](float x) { return __fdiv_rn(__fmul_rn(x, p.q_div), ds); };
                    lo = e2m1x2(f(v[0][0]), f(v[0][1])) << (8 * q);
                    hi = e2m1x2(f(v[1][0]), f(v[1][1])) << (8 * q);
                }
                lo |= __shfl_xor_sync(0xffffffffu, lo, 1);
                lo |= __shfl_xor_sync(0xffffffffu, lo, 2);
                hi |= __shfl_xor_sync(0xffffffffu, hi, 1);
                hi |= __shfl_xor_sync(0xffffffffu, hi, 2);
                if (q == 0 && t < p.m && col0 < kq) {
                    *reinterpret_cast<uint2*>(p.q_codes + static_cast<long long>(t) * (kq / 2) + col0 / 2) =
                        make_uint2(lo, hi);
                    const int grp = col0 / 16;
                    if (p.q_kmajor)
                        p.q_scales[(static_cast<long long>(grp / 4) * p.q_m_pad + t) * 4 + grp % 4] = sc;
                    else
                        p.q_scales[static_cast<long long>(t) * (kq / 16) + grp] = sc;
                }
            }
        }
    }
}

// Writes a block's tile from its warps' accumulators.
// Epilogue: c0,c1 at (row g, cols 2q, 2q+1); c2,c3 at row g+8. Scales are linear in the
// accumulator, so split-K partials can be scaled before they are summed.
template <class C, int KIND, bool SW>
__device__ __forceinline__ void store_tile(const float (&acc)[C::MT][C::NT][4], const GemmArgs& p, float* y, int m0,
                                           int n0, int wm, int wn, int lane) {
    constexpr int WROWS = C::MT * 16;
    const int g = lane >> 2, q = lane & 3;
    if constexpr (SW && C::NT % 4 == 0) {
        if (p.q_codes) {
            swiglu_store_a4<C, KIND>(acc, p, m0, n0, wm, wn, lane);
            return;
        }
    }
    if (SW) {
        // out = silu(gate) * up, as the portable swiglu kernel computes it from the sums scaled as
        // the plain epilogue below scales them (FP4: alpha; FP8: weight row scale, then token's).
        const uint16_t* gs = reinterpret_cast<const uint16_t*>(p.w + (p.parent_rows * p.kb + 255) / 256 * 256);
        const uint16_t* us = reinterpret_cast<const uint16_t*>(p.w2 + (p.parent_rows2 * p.kb + 255) / 256 * 256);
#pragma unroll
        for (int nt = 0; nt < C::NT / 2; ++nt) {
            const int n = n0 + wn * (C::NT * 4) + nt * 8 + 2 * q;
            float fg[2] = {p.alpha, p.alpha}, fu[2] = {p.alpha2, p.alpha2};
            if (KIND == kFp8) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const bool in = n + e < p.rows;
                    fg[e] = in ? __uint_as_float(static_cast<uint32_t>(gs[p.row_begin + n + e]) << 16) : 0.0f;
                    fu[e] = in ? __uint_as_float(static_cast<uint32_t>(us[p.row_begin2 + n + e]) << 16) : 0.0f;
                }
            }
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int t = m0 + wm * WROWS + mt * 16 + g + h * 8;
                    if (t >= p.m) continue;
                    const float xs = KIND == kFp8 ? p.a_row[t] : 1.0f;
                    float v[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float gv = acc[mt][nt][2 * h + e] * fg[e] * xs;
                        const float uv = acc[mt][nt + C::NT / 2][2 * h + e] * fu[e] * xs;
                        v[e] = gv / (1.0f + expf(-gv)) * uv;
                    }
                    float* out = y + static_cast<long long>(t) * p.rows + n;
                    if (n + 1 < p.rows && (p.rows & 1) == 0) {
                        *reinterpret_cast<float2*>(out) = make_float2(v[0], v[1]);
                    } else {
                        if (n < p.rows) out[0] = v[0];
                        if (n + 1 < p.rows) out[1] = v[1];
                    }
                }
            }
        }
        return;
    }
    // Every scale is loaded before the first store: the stores go through a plain float pointer the
    // compiler cannot tell apart from the scale arrays, so a load after a store would wait out its
    // L2 latency once per column group (the epilogue was ~30% of a large FP8 GEMM). Same products.
    const uint16_t* wscale =
        reinterpret_cast<const uint16_t*>(p.w + (p.parent_rows * p.kb + 255) / 256 * 256);  // FP8 BF16 row scales
    float f[C::NT][2], xs[C::MT][2], sg[C::MT][2];
    const bool gated = p.rgate != nullptr && gridDim.z == 1;
#pragma unroll
    for (int nt = 0; nt < C::NT; ++nt) {
        const int n = n0 + wn * (C::NT * 8) + nt * 8 + 2 * q;
        f[nt][0] = f[nt][1] = p.alpha;
        if (KIND == kFp8) {
            const long long r0 = p.row_begin + n;
            f[nt][0] = n < p.rows ? __uint_as_float(static_cast<uint32_t>(wscale[r0]) << 16) : 0.0f;
            f[nt][1] = n + 1 < p.rows ? __uint_as_float(static_cast<uint32_t>(wscale[r0 + 1]) << 16) : 0.0f;
        }
    }
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = m0 + wm * WROWS + mt * 16 + g + h * 8;
            xs[mt][h] = KIND == kFp8 && t < p.m ? p.a_row[t] : 1.0f;
            sg[mt][h] = gated && t < p.m ? p.rgate[p.rg_off + static_cast<long long>(t) * p.rg_stride] : 0.0f;
        }
    if (gated) {
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) sg[mt][h] = rg_sigmoid(sg[mt][h]);
    }
#pragma unroll
    for (int nt = 0; nt < C::NT; ++nt) {
        const int n = n0 + wn * (C::NT * 8) + nt * 8 + 2 * q;
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = m0 + wm * WROWS + mt * 16 + g + h * 8;
                if (t >= p.m) continue;
                float* out = y + static_cast<long long>(t) * p.rows + n;
                float v0 = acc[mt][nt][2 * h] * f[nt][0] * xs[mt][h], v1 = acc[mt][nt][2 * h + 1] * f[nt][1] * xs[mt][h];
                if (gated) {
                    v0 = __fmul_rn(v0, sg[mt][h]);
                    v1 = __fmul_rn(v1, sg[mt][h]);
                }
                if (p.bf16_out) {
                    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(y) + static_cast<long long>(t) * p.rows + n;
                    if (n + 1 < p.rows && (p.rows & 1) == 0) {
                        *reinterpret_cast<__nv_bfloat162*>(ob) = __floats2bfloat162_rn(v0, v1);
                    } else {
                        if (n < p.rows) ob[0] = __float2bfloat16_rn(v0);
                        if (n + 1 < p.rows) ob[1] = __float2bfloat16_rn(v1);
                    }
                    continue;
                }
                if (n + 1 < p.rows && (p.rows & 1) == 0) {
                    *reinterpret_cast<float2*>(out) = make_float2(v0, v1);
                } else {
                    if (n < p.rows) out[0] = v0;
                    if (n + 1 < p.rows) out[1] = v1;
                }
            }
        }
    }
}

template <class C, int KIND, bool SW>
__global__ void __launch_bounds__(C::THREADS, 1) gemm_kernel(GemmArgs p) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    Smem<C, SW>& s = *reinterpret_cast<Smem<C, SW>*>(smem_raw);
    // p.m_major: consecutive blocks walk the m tiles of one weight tile (see block_order).
    const int tile = blockIdx.y * gridDim.x + blockIdx.x;
    const int nb = p.m_major ? tile / gridDim.y : blockIdx.x, mb = p.m_major ? tile % gridDim.y : blockIdx.y;
    const int n0 = nb * (SW ? C::BN / 2 : C::BN), m0 = mb * C::BM;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wm = warp / C::WN, wn = warp % C::WN;
    const int kt_begin = blockIdx.z * p.kt_per_split;
    const int kt_end = min(p.kb / C::BK, kt_begin + p.kt_per_split);
    const int kt_count = kt_end - kt_begin;

#pragma unroll
    for (int st = 0; st < C::ST - 1; ++st) {
        if (st < kt_count) load_stage<C, KIND, SW>(s, p, st, kt_begin + st, m0, n0);
        cp_commit();
    }

    float acc[C::MT][C::NT][4];
#pragma unroll
    for (int i = 0; i < C::MT; ++i)
#pragma unroll
        for (int j = 0; j < C::NT; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) acc[i][j][v] = 0.0f;

    // ldmatrix lane roles. A x4: matrices (rows 0-7 | 8-15) x (bytes 0-15 | 16-31).
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3), a_byte = (lane >> 4) << 4;
    // B x4 covers two n8 tiles: matrices (tile0 lo, tile0 hi, tile1 lo, tile1 hi).
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_byte = ((lane >> 3) & 1) << 4;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row = lane >> 2;
    constexpr int WROWS = C::MT * 16;

    for (int i = 0; i < kt_count; ++i) {
        cp_wait<C::ST - 2>();
        __syncthreads();
        const int next = i + C::ST - 1;
        if (next < kt_count) load_stage<C, KIND, SW>(s, p, next % C::ST, kt_begin + next, m0, n0);
        cp_commit();
        const int st = i % C::ST;
#pragma unroll
        for (int ks = 0; ks < C::KS; ++ks) {
            uint32_t af[C::MT][4], bf[C::NT][2], sfa[C::MT], sfb[C::NT];
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt) {
                const int r = wm * WROWS + mt * 16 + a_row;
                ldmatrix_x4(af[mt], s.a[st] + swz<C::BK>(r, ks * 32 + a_byte));
                if (KIND == kFp4) sfa[mt] = lds32(&s.a_scale[st][wm * WROWS + mt * 16 + sfa_row][ks]);
            }
#pragma unroll
            for (int nt = 0; nt < C::NT; nt += 2) {
                const int r = wn * (C::NT * 8) + nt * 8 + b_row;
                uint32_t t4[4];
                ldmatrix_x4(t4, s.b[st] + swz<C::BK>(r, ks * 32 + b_byte));
                bf[nt][0] = t4[0], bf[nt][1] = t4[1], bf[nt + 1][0] = t4[2], bf[nt + 1][1] = t4[3];
            }
            if (KIND == kFp4) {
#pragma unroll
                for (int nt = 0; nt < C::NT; ++nt) {
                    int half = 0, r;
                    if (SW) {
                        int col;
                        swiglu_row<C>(wn * (C::NT * 8) + nt * 8 + sfb_row, half, col);
                        r = static_cast<int>(((half ? p.row_begin2 : p.row_begin) + n0 + col) & 127);
                    } else {
                        r = static_cast<int>((p.row_begin + n0) & 127) + wn * (C::NT * 8) + nt * 8 + sfb_row;
                    }
                    sfb[nt] = lds32(&s.b_scale[st][ks][half][(r & 31) * 16 + (r >> 5) * 4]);
                }
            }
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < C::NT; ++nt) {
                    if (KIND == kFp4) mma_fp4(acc[mt][nt], af[mt], bf[nt][0], bf[nt][1], sfa[mt], sfb[nt]);
                    else mma_fp8(acc[mt][nt], af[mt], bf[nt][0], bf[nt][1]);
                }
        }
    }
    cp_wait<0>();
    store_tile<C, KIND, SW>(acc, p, p.y + static_cast<long long>(blockIdx.z) * p.m * p.rows, m0, n0, wm, wn, lane);
}

// ---------------------------------------------------------------------------------------------
// TMA prefill GEMM (Wide and Big tiles): thread 0 feeds the stages with TMA (2D tensor maps for the code
// tiles, whose 64-byte swizzle is swz<64>; 1D bulk copies for the scales) and mbarriers; every warp
// only runs ldmatrix and MMA. In the cp.async kernel every thread computed and issued its share of
// each stage's copies, and the copies kept the shared-memory pipe the top stall (ncu, NVFP4
// [34816,5120] m = 1536: MIO throttle 28%). A separate producer warp capped the 288-thread kernel
// at 168 registers and spilled the accumulators.

// Stages per tile: Wide fills three within the shared-memory limit; Big tiles finish a stage in half
// the time, so they keep more in flight.
template <class C>
__host__ __device__ constexpr int tma_stages() {
    return C::BM >= 256 ? 3 : 5;
}

template <class C, bool SW, int kTmaStages = tma_stages<C>()>
struct TmaSmem {
    // Code tiles first, each a multiple of 1024 bytes from a 1024-aligned base (the swizzle atom).
    uint8_t a[kTmaStages][C::BM * C::BK];
    uint8_t b[kTmaStages][C::BN * C::BK];
    uint32_t a_scale[kTmaStages][C::KS][C::BM];           // FP4: k64-major activation scale words
    uint8_t b_scale[kTmaStages][C::KS][SW ? 2 : 1][512];  // FP4: the weight's 128x4 tiles, as stored
    uint64_t full[kTmaStages], empty[kTmaStages];
};

__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(b)), "r"(bytes)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, int parity) {
    asm volatile(
        "{\n.reg .pred p;\nVELOX_MBAR_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra VELOX_MBAR_WAIT_%=;\n}\n" ::"r"(smem_u32(b)),
        "r"(parity)
        : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(
            smem_u32(dst)),
        "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(smem_u32(bar))
        : "memory");
}
__device__ __forceinline__ void bulk_1d(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                     smem_u32(dst)),
                 "l"(src), "r"(bytes), "r"(smem_u32(bar))
                 : "memory");
}

// tm_a: activation codes [m_pad, kb], box BK x BM. tm_b / tm_b2: weight (gate / up) codes
// [parent_rows, kb], box BK x BN (SwiGLU: BK x NT * 4, one per warp column group and half).
template <class C, int KIND, bool SW>
__global__ void __launch_bounds__(C::THREADS, 1)
    gemm_tma_kernel(const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_b,
                    const __grid_constant__ CUtensorMap tm_b2, GemmArgs p) {
    static_assert(C::BK == 64, "the 64-byte TMA swizzle is swz<64>");
    constexpr int kTmaStages = tma_stages<C>();
    extern __shared__ uint8_t smem_raw[];
    TmaSmem<C, SW>& s =
        *reinterpret_cast<TmaSmem<C, SW>*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    // p.m_major: consecutive blocks walk the m tiles of one weight tile (see block_order).
    const int tile = blockIdx.y * gridDim.x + blockIdx.x;
    const int nb = p.m_major ? tile / gridDim.y : blockIdx.x, mb = p.m_major ? tile % gridDim.y : blockIdx.y;
    const int n0 = nb * (SW ? C::BN / 2 : C::BN), m0 = mb * C::BM;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int kConsumers = C::WM * C::WN;  // every warp computes; thread 0 also issues the copies
    // Split-K: blockIdx.z takes stages [z * kt_per_split, ...) and writes its partial sums.
    const int kt_begin = blockIdx.z * p.kt_per_split;
    const int kt_count = min(p.kb / C::BK, kt_begin + p.kt_per_split) - kt_begin;
    float* y = p.y + static_cast<long long>(blockIdx.z) * p.m * p.rows;
    if (threadIdx.x == 0) {
        for (int i = 0; i < kTmaStages; ++i) {
            mbar_init(&s.full[i], 1);
            mbar_init(&s.empty[i], kConsumers);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    // One thread issues a stage: the code tiles by tensor map, the FP4 scales by bulk copy.
    auto issue = [&](int i) {
        const int st = i % kTmaStages;
        constexpr uint32_t kTiles = C::BM * C::BK + C::BN * C::BK;
        constexpr uint32_t kScales = KIND == kFp4 ? C::KS * (C::BM * 4 + (SW ? 2 : 1) * 512) : 0;
        mbar_expect_tx(&s.full[st], kTiles + kScales);
        const int kbyte = (kt_begin + i) * C::BK;
        tma_2d(s.a[st], &tm_a, kbyte, m0, &s.full[st]);
        if (SW) {
            constexpr int half_rows = C::NT * 4;
#pragma unroll
            for (int g = 0; g < C::WN; ++g)
#pragma unroll
                for (int half = 0; half < 2; ++half)
                    tma_2d(s.b[st] + (g * C::NT * 8 + half * half_rows) * C::BK, half ? &tm_b2 : &tm_b, kbyte,
                           static_cast<int>((half ? p.row_begin2 : p.row_begin) + n0 + g * half_rows), &s.full[st]);
        } else {
            tma_2d(s.b[st], &tm_b, kbyte, static_cast<int>(p.row_begin + n0), &s.full[st]);
        }
        if (KIND == kFp4) {
            const int k64 = (kt_begin + i) * C::KS;
#pragma unroll
            for (int ks = 0; ks < C::KS; ++ks) {
                bulk_1d(s.a_scale[st][ks], p.a_scales + (static_cast<long long>(k64 + ks) * p.m_pad + m0) * 4,
                        C::BM * 4, &s.full[st]);
#pragma unroll
                for (int half = 0; half < (SW ? 2 : 1); ++half) {
                    const uint8_t* plane = half ? fp4_scale_plane(p.w2, p.parent_rows2, p.kb)
                                                : fp4_scale_plane(p.w, p.parent_rows, p.kb);
                    const long long tile = ((half ? p.row_begin2 : p.row_begin) + n0) / 128;
                    bulk_1d(s.b_scale[st][ks][half], plane + (tile * (p.k / 64) + k64 + ks) * 512, 512, &s.full[st]);
                }
            }
        }
    };
    if (threadIdx.x == 0)
        for (int i = 0; i < kTmaStages - 1 && i < kt_count; ++i) issue(i);

    const int wm = warp / C::WN, wn = warp % C::WN;
    float acc[C::MT][C::NT][4];
#pragma unroll
    for (int i = 0; i < C::MT; ++i)
#pragma unroll
        for (int j = 0; j < C::NT; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) acc[i][j][v] = 0.0f;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3), a_byte = (lane >> 4) << 4;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_byte = ((lane >> 3) & 1) << 4;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row = lane >> 2;
    constexpr int WROWS = C::MT * 16;

    for (int i = 0; i < kt_count; ++i) {
        const int st = i % kTmaStages;
        // Refill the buffer stage i - 1 used once every warp has released it.
        if (threadIdx.x == 0 && i + kTmaStages - 1 < kt_count) {
            if (i > 0) mbar_wait(&s.empty[(i - 1) % kTmaStages], ((i - 1) / kTmaStages) & 1);
            issue(i + kTmaStages - 1);
        }
        mbar_wait(&s.full[st], (i / kTmaStages) & 1);
#pragma unroll
        for (int ks = 0; ks < C::KS; ++ks) {
            uint32_t af[C::MT][4], bf[C::NT][2], sfa[C::MT], sfb[C::NT];
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt) {
                const int r = wm * WROWS + mt * 16 + a_row;
                ldmatrix_x4(af[mt], s.a[st] + swz<C::BK>(r, ks * 32 + a_byte));
                if (KIND == kFp4) sfa[mt] = lds32(&s.a_scale[st][ks][wm * WROWS + mt * 16 + sfa_row]);
            }
#pragma unroll
            for (int nt = 0; nt < C::NT; nt += 2) {
                const int r = wn * (C::NT * 8) + nt * 8 + b_row;
                uint32_t t4[4];
                ldmatrix_x4(t4, s.b[st] + swz<C::BK>(r, ks * 32 + b_byte));
                bf[nt][0] = t4[0], bf[nt][1] = t4[1], bf[nt + 1][0] = t4[2], bf[nt + 1][1] = t4[3];
            }
            if (KIND == kFp4) {
#pragma unroll
                for (int nt = 0; nt < C::NT; ++nt) {
                    int half = 0, r;
                    if (SW) {
                        int col;
                        swiglu_row<C>(wn * (C::NT * 8) + nt * 8 + sfb_row, half, col);
                        r = static_cast<int>(((half ? p.row_begin2 : p.row_begin) + n0 + col) & 127);
                    } else {
                        r = static_cast<int>((p.row_begin + n0) & 127) + wn * (C::NT * 8) + nt * 8 + sfb_row;
                    }
                    sfb[nt] = lds32(&s.b_scale[st][ks][half][(r & 31) * 16 + (r >> 5) * 4]);
                }
            }
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < C::NT; ++nt) {
                    if (KIND == kFp4) mma_fp4(acc[mt][nt], af[mt], bf[nt][0], bf[nt][1], sfa[mt], sfb[nt]);
                    else mma_fp8(acc[mt][nt], af[mt], bf[nt][0], bf[nt][1]);
                }
        }
        // The arrive lets thread 0 refill this stage: every read of it must have finished. Without the
        // fence nvcc issues the arrive while the last ldmatrix are in flight (its wait mask is empty),
        // and the refill overwrites them when other kernels slow the SM down.
        __threadfence_block();
        __syncwarp();
        if (lane == 0) mbar_arrive(&s.empty[st]);
    }
    store_tile<C, KIND, SW>(acc, p, y, m0, n0, wm, wn, lane);
}

__global__ void sum_splits(const float* __restrict__ part, int splits, long long n, float* __restrict__ y) {
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        float s = 0.0f;
        for (int z = 0; z < splits; ++z) s += part[z * n + i];
        y[i] = s;
    }
}

// sum_splits then the row gate of GemmArgs::rgate (rows = output columns per row).
__global__ void sum_splits_gate(const float* __restrict__ part, int splits, long long n, float* __restrict__ y,
                                int rows, const float* __restrict__ rgate, long long rg_off, long long rg_stride) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        float s = 0.0f;
        for (int z = 0; z < splits; ++z) s += part[z * n + i];
        y[i] = __fmul_rn(s, rg_sigmoid(rgate[rg_off + (i / rows) * rg_stride]));
    }
}

// Grow-only and never freed (VeloxScratch): recorded CUDA graphs may still reference old buffers.
struct Scratch {
    VeloxScratch s;
    uint8_t* get(size_t need) { return static_cast<uint8_t*>(s.get(need)); }
};
Scratch g_scratch;  // quantized activations
Scratch g_part;     // split-K partial sums
Scratch g_next;     // the down projection's codes a SwiGLU epilogue writes (velox_5090_swiglu_down_a4)

constexpr int kSms = 170;

// Block order. Weight tiles fastest (the default) lets the resident blocks share one activation
// tile, but when a grid has more weight tiles than SMs, each weight tile then comes back for every
// m tile after the whole weight has streamed past, which outgrows the L2. M-major order then
// reads each weight tile from DRAM about once. RTX 5090, [34816,5120] at m = 1489 / 2048 (us):
// NVFP4 562 / 737 -> 461 / 601, FP8 974 / 1278 -> 856 / 1120; a 24k-token Qwen3.8-27B prefill in
// 2048-token chunks 2.26 -> 2.17 s. Grids within the SMs keep the default order.
inline int block_order(int weight_tiles) { return weight_tiles > kSms ? 1 : 0; }

constexpr int kSmallMaxM = 64;  // skinny tiles up to here; prefill tiles (and fused SwiGLU) above

// Wide tiles when their grid fills the GPU about one and a half times over, and for at least two
// tile rows of tokens (m = 128 padded to one Wide tile: [34816,5120] 110 -> 150 us).
constexpr long long kWideBlocks = 256;
constexpr int kWideMinM = 2 * Wide::BM;

bool use_wide(int m, int rows) {
    return m >= kWideMinM &&
           static_cast<long long>((rows + Wide::BN - 1) / Wide::BN) * ((m + Wide::BM - 1) / Wide::BM) >= kWideBlocks;
}

// Token rows the quantizers pad to: the tile height of the configuration launch_gemm picks.
int m_tile(int m, int rows) {
    if (m <= kSmallMaxM) return m <= 16 ? 16 : m <= 32 ? 32 : 64;
    return use_wide(m, rows) ? Wide::BM : Big::BM;
}

// Plain FP8 GEMMs with K <= 1024 at prefill widths (the Qwen4 shared expert's down, K = 512) take
// Big tiles: Wide's 256-token tiles leave too few k-steps to fill its pipeline. Each output's
// k-steps run in order either way (bit-identical); cold 32K Qwen4 prefill about -3 ms.
bool short_k(long long k) { return k <= 1024; }

template <class C, int KIND, bool SW = false>
int launch_cfg(GemmArgs p) {
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(gemm_kernel<C, KIND, SW>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             sizeof(Smem<C, SW>));
        configured = true;
    }
    const int kt_total = p.kb / C::BK;
    const int bn = SW ? C::BN / 2 : C::BN;  // output columns per block
    const long long blocks = static_cast<long long>((p.rows + bn - 1) / bn) * ((p.m + C::BM - 1) / C::BM);
    // Split K until the grid covers the GPU twice, keeping at least 8 stages per slice.
    int splits = 1;
    // The small tile always may split; the large one only when its grid is badly under-filled,
    // since the partial pass costs more than it saves on prefill-sized grids. SwiGLU never splits
    // (its epilogue needs the whole sums).
    while (!SW && !p.bf16_out && (C::WM == 1 || blocks < 64) && blocks * splits < 2 * kSms &&
           kt_total * C::BK / (splits * 2) >= 512)
        splits *= 2;
    p.kt_per_split = (kt_total + splits - 1) / splits;
    float* y = p.y;
    if (splits > 1) {
        p.y = reinterpret_cast<float*>(g_part.get(static_cast<size_t>(splits) * p.m * p.rows * sizeof(float)));
        if (!p.y) return static_cast<int>(cudaErrorMemoryAllocation);
    }
    const dim3 grid((p.rows + bn - 1) / bn, (p.m + C::BM - 1) / C::BM, splits);
    p.m_major = block_order(static_cast<int>(grid.x));
    gemm_kernel<C, KIND, SW><<<grid, C::THREADS, sizeof(Smem<C, SW>)>>>(p);
    if (splits > 1) {
        const long long n = static_cast<long long>(p.m) * p.rows;
        if (p.rgate)
            sum_splits_gate<<<velox_grid_1d(n, 256), 256>>>(p.y, splits, n, y, p.rows, p.rgate, p.rg_off,
                                                            p.rg_stride);
        else
            sum_splits<<<velox_grid_1d(n, 256), 256>>>(p.y, splits, n, y);
    }
    return velox_launch_status();
}

template <int KIND>
int launch_gemm(const GemmArgs& p) {
    if (use_wide(p.m, p.rows)) return launch_cfg<Wide, KIND>(p);
    if (p.m > kSmallMaxM) return launch_cfg<Big, KIND>(p);
    if (p.kb % Small::BK != 0) {
        if (p.m <= 16) return launch_cfg<Small64T<1>, KIND>(p);
        return p.m <= 32 ? launch_cfg<Small64T<2>, KIND>(p) : launch_cfg<Small64T<4>, KIND>(p);
    }
    if (p.m <= 16) return launch_cfg<SmallT<1>, KIND>(p);
    return p.m <= 32 ? launch_cfg<SmallT<2>, KIND>(p) : launch_cfg<SmallT<4>, KIND>(p);
}

// Quantizes x to NVFP4 codes and scales padded to the tile height mt; returns the codes (scales
// follow at codes + m_pad * k / 2), or null when the scratch could not grow.
uint8_t* quantize_a4(const float* x, int m, int mt, long long k, float input_divisor, bool kmajor = false) {
    const int m_pad = (m + mt - 1) / mt * mt;
    const size_t code_bytes = static_cast<size_t>(m_pad) * k / 2;
    uint8_t* buf = g_scratch.get(code_bytes + static_cast<size_t>(m_pad) * k / 16);
    if (!buf) return nullptr;
    const long long groups = static_cast<long long>(m_pad) * (k / 16);
    if (kmajor)
        quant_nvfp4_kernel<true><<<velox_grid_1d(groups, 256), 256>>>(x, m, m_pad, static_cast<int>(k), input_divisor,
                                                                      buf, buf + code_bytes);
    else
        quant_nvfp4_kernel<<<velox_grid_1d(groups, 256), 256>>>(x, m, m_pad, static_cast<int>(k), input_divisor, buf,
                                                            buf + code_bytes);
    return buf;
}

// The weight divisor is the FP32 word after the scale plane; weights are immutable, so it is read
// from the device once per parent and cached (a read per call would synchronize).
int weight_divisor(const uint8_t* w, long long parent_rows, long long k, float& out) {
    static std::mutex mu;
    static std::unordered_map<const uint8_t*, float> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(w);
    if (it == cache.end()) {
        const long long scale_plane = (parent_rows * k / 2 + 255) / 256 * 256;
        float d;
        if (const cudaError_t e = cudaMemcpy(&d, w + scale_plane + parent_rows * k / 16, 4, cudaMemcpyDeviceToHost))
            return static_cast<int>(e);
        it = cache.emplace(w, d).first;
    }
    out = it->second;
    return 0;
}

// TMA tensor maps. The encoder is the driver's cuTensorMapEncodeTiled, looked up at run time (no
// link-time dependency on libcuda).
using EncodeTiled = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                 const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeTiled encoder() {
    static const EncodeTiled fn = []() -> EncodeTiled {
        void* f = nullptr;
        cudaDriverEntryPointQueryResult q;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &q) !=
                cudaSuccess ||
            q != cudaDriverEntryPointSuccess)
            return nullptr;
        return reinterpret_cast<EncodeTiled>(f);
    }();
    return fn;
}

// VELOX_NO_TMA=1 keeps the cp.async kernel for every tile (A/B).
bool tma_enabled() {
    static const bool on = getenv("VELOX_NO_TMA") == nullptr && encoder() != nullptr;
    return on;
}

// A [rows, row_bytes] byte matrix read in box_bytes x box_rows boxes, swizzled over box_bytes (64 or 128); rows
// past the end read as zeros.
bool encode_map(CUtensorMap* map, const void* base, long long rows, long long row_bytes, int box_bytes,
                int box_rows) {
    const cuuint64_t dims[2] = {static_cast<cuuint64_t>(row_bytes), static_cast<cuuint64_t>(rows)};
    const cuuint64_t strides[1] = {static_cast<cuuint64_t>(row_bytes)};
    const cuuint32_t box[2] = {static_cast<cuuint32_t>(box_bytes), static_cast<cuuint32_t>(box_rows)};
    const cuuint32_t elem[2] = {1, 1};
    return encoder()(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dims, strides, box, elem,
                     CU_TENSOR_MAP_INTERLEAVE_NONE,
                     box_bytes == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B,
                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// Weights are immutable: one map per (parent, box), encoded once.
bool weight_map(CUtensorMap* out, const uint8_t* w, long long parent_rows, int kb, int box_rows,
                int box_bytes = 64) {
    struct Key {
        const uint8_t* w;
        long long rows;
        int kb, box, bytes;
        bool operator==(const Key& o) const {
            return w == o.w && rows == o.rows && kb == o.kb && box == o.box && bytes == o.bytes;
        }
    };
    struct Hash {
        size_t operator()(const Key& k) const {
            return std::hash<const void*>()(k.w) ^ (static_cast<size_t>(k.rows) << 1) ^
                   (static_cast<size_t>(k.box) << 40) ^ (static_cast<size_t>(k.bytes) << 52);
        }
    };
    static std::mutex mu;
    static std::unordered_map<Key, CUtensorMap, Hash> cache;
    std::lock_guard<std::mutex> lock(mu);
    const Key key{w, parent_rows, kb, box_rows, box_bytes};
    auto it = cache.find(key);
    if (it == cache.end()) {
        CUtensorMap map;
        if (!encode_map(&map, w, parent_rows, kb, box_bytes, box_rows)) return false;
        it = cache.emplace(key, map).first;
    }
    *out = it->second;
    return true;
}

// Wide FP8 prefill GEMM: 112 tokens x 256 weight rows per block, operands in 128-byte K tiles.
// Reading fewer operand bytes per product than Wide's 256 x 128, and 112-token tiles leave less of
// the last wave empty at 4096 tokens. One warp only streams (TMA), eight multiply (7 x 4 MMAs a
// k-step each), and the output leaves through shared memory in 16-byte stores. Outputs up to
// 128 x 256 were tried: they spill at this thread count (168 registers) and lose. Every output's
// k-steps run in order with the same scaling, so results equal gemm_tma_kernel's bit for bit.
// RTX 5090, m = 4096 (us, Wide -> this): [8192,2048] bf16 218 -> 213, [4096,2048] bf16 138 -> 119,
// [2048,4096] f32 117 -> 106.
struct A8Wide {
    static constexpr int BT = 112, BR = 256, S = 2, BK = 128, WARPS = 8, THREADS = 32 + WARPS * 32;
    static constexpr int MT = BT / 16, NT = BR / WARPS / 8;
    static constexpr int BYTES = S * (BT + BR) * BK;  // the staged output (either type) fits in it
};

template <int N, int STEP, int I = 0>
__device__ __forceinline__ void ldm_x4_rows(uint32_t (*r)[4], uint32_t p) {
    if constexpr (I < N) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+%5];\n"
                     : "=r"(r[I][0]), "=r"(r[I][1]), "=r"(r[I][2]), "=r"(r[I][3])
                     : "r"(p), "n"(I * STEP));
        ldm_x4_rows<N, STEP, I + 1>(r, p);
    }
}
template <int N, int STEP, int I = 0>
__device__ __forceinline__ void ldm_x2_rows(uint32_t (*r)[2], uint32_t p) {
    if constexpr (I < N) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2+%3];\n"
                     : "=r"(r[I][0]), "=r"(r[I][1])
                     : "r"(p), "n"(I * STEP));
        ldm_x2_rows<N, STEP, I + 1>(r, p);
    }
}

// The consumer warps' barrier: the streaming warp has returned.
__device__ __forceinline__ void a8_wide_sync() {
    asm volatile("bar.sync 1, %0;" ::"r"(A8Wide::WARPS * 32) : "memory");
}

// GATE: p.rgate as store_tile applies it (its own instance: the extra registers would spill).
template <bool BF, bool GATE>
__global__ void __launch_bounds__(A8Wide::THREADS, 1)
    gemm_a8_wide_kernel(const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_b,
                        GemmArgs p, int ntile) {
    using C = A8Wide;
    // The kernel's only shared memory, so it starts at offset 0 and TMA's swizzle phase is the row's.
    extern __shared__ __align__(128) uint8_t s[];
    uint64_t *full = reinterpret_cast<uint64_t*>(s + C::BYTES), *empty = full + C::S;
    const int n0 = (blockIdx.x % ntile) * C::BR, m0 = (blockIdx.x / ntile) * C::BT;
    const int kt = p.kb / C::BK;
    if (threadIdx.x == 0) {
        for (int i = 0; i < C::S; ++i) {
            mbar_init(&full[i], 1);
            mbar_init(&empty[i], C::WARPS);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        if (threadIdx.x == 0)
            for (int k = 0; k < kt; ++k) {
                const int st = k % C::S;
                if (k >= C::S) mbar_wait(&empty[st], (k / C::S - 1) & 1);
                mbar_expect_tx(&full[st], (C::BT + C::BR) * C::BK);
                tma_2d(s + st * C::BT * C::BK, &tm_a, k * C::BK, m0, &full[st]);
                tma_2d(s + (C::S * C::BT + st * C::BR) * C::BK, &tm_b, k * C::BK,
                       static_cast<int>(p.row_begin) + n0, &full[st]);
            }
        return;
    }
    const int tid = threadIdx.x - 32, warp = tid >> 5, lane = tid & 31;
    const int a_row = lane & 15, a_byte = (lane >> 4) << 4, b_byte = ((lane >> 3) & 1) << 4;
    const int sw = (lane & 7) << 4, r0 = warp * C::NT * 8;
    // 32-bit bases plus immediate row offsets keep the address registers off the accumulators' budget.
    const uint32_t s0 = smem_u32(s);
    const uint32_t a0 = s0 + a_row * C::BK, b0 = s0 + (C::S * C::BT + r0 + (lane & 7)) * C::BK;
    float acc[C::MT][C::NT][4] = {};
    for (int k = 0; k < kt; ++k) {
        const int st = k % C::S;
        const uint32_t a = a0 + st * C::BT * C::BK, b = b0 + st * C::BR * C::BK;
        mbar_wait(&full[st], (k / C::S) & 1);
        uint32_t af[C::MT][4], bf[C::NT][2];
#pragma unroll
        for (int ks = 0; ks < C::BK / 32; ++ks) {
            ldm_x4_rows<C::MT, 16 * C::BK>(af, a + ((ks * 32 + a_byte) ^ sw));
            ldm_x2_rows<C::NT, 8 * C::BK>(bf, b + ((ks * 32 + b_byte) ^ sw));
#pragma unroll
            for (int i = 0; i < C::MT; ++i)
#pragma unroll
                for (int j = 0; j < C::NT; ++j) mma_fp8(acc[i][j], af[i], bf[j][0], bf[j][1]);
        }
        __threadfence_block();  // see gemm_tma_kernel: every read of the stage before its release
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[st]);
    }
    a8_wide_sync();  // the output reuses the operand tiles

    // Scales first, every load before the first store (see store_tile).
    const int g = lane >> 2, q = 2 * (lane & 3);
    const uint32_t* ws =
        reinterpret_cast<const uint32_t*>(p.w + (p.parent_rows * p.kb + 255) / 256 * 256) + p.row_begin / 2;
#pragma unroll
    for (int i = 0; i < C::MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = m0 + i * 16 + g + h * 8;
            const float xs = t < p.m ? __ldg(p.a_row + t) : 0.0f;
            float sg = 1.0f;
            if (GATE && t < p.m) sg = rg_sigmoid(__ldg(p.rgate + p.rg_off + static_cast<long long>(t) * p.rg_stride));
#pragma unroll
            for (int j = 0; j < C::NT; ++j) {
                const int n = n0 + r0 + j * 8 + q;
                const uint32_t w2 = n < p.rows ? __ldg(ws + n / 2) : 0u;
                acc[i][j][2 * h] = acc[i][j][2 * h] * __uint_as_float(w2 << 16) * xs;
                acc[i][j][2 * h + 1] = acc[i][j][2 * h + 1] * __uint_as_float(w2 & 0xffff0000u) * xs;
                if (GATE) {
                    acc[i][j][2 * h] = __fmul_rn(acc[i][j][2 * h], sg);
                    acc[i][j][2 * h + 1] = __fmul_rn(acc[i][j][2 * h + 1], sg);
                }
            }
        }
    // f32 tiles do not fit whole: two passes of 128 columns.
    constexpr int PASS = BF ? C::BR : 128, VAL = BF ? 8 : 4, LD = PASS + VAL;  // the pad spreads banks
    static_assert(C::BT * LD * (BF ? 2 : 4) <= C::BYTES, "staged output");
    for (int c0 = 0; c0 < C::BR; c0 += PASS) {
        if (c0 > 0) a8_wide_sync();
        if (r0 >= c0 && r0 < c0 + PASS) {
#pragma unroll
            for (int j = 0; j < C::NT; ++j)
#pragma unroll
                for (int i = 0; i < C::MT; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int e = (i * 16 + g + h * 8) * LD + r0 + j * 8 + q - c0;
                        const float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
                        if (BF) reinterpret_cast<__nv_bfloat162*>(s)[e / 2] = __floats2bfloat162_rn(v0, v1);
                        else reinterpret_cast<float2*>(s)[e / 2] = make_float2(v0, v1);
                    }
        }
        a8_wide_sync();
        constexpr int V = PASS / VAL;
        for (int x = tid; x < C::BT * V; x += C::WARPS * 32) {
            const int t = x / V, v = x % V, n = n0 + c0 + v * VAL;
            if (m0 + t >= p.m || n >= p.rows) continue;
            const long long o = (static_cast<long long>(m0 + t) * p.rows + n) / VAL;
            reinterpret_cast<uint4*>(p.y)[o] = reinterpret_cast<const uint4*>(s)[(t * LD) / VAL + v];
        }
    }
}

// The blocks of a grid run in waves of one per SM, so a GEMM takes about its wave count times the
// block size: A8Wide where that is less than Wide's. The rule named the faster kernel at every
// ungated shape measured (2048 to 8192 rows, 777 to 4096 tokens), such as [8192,2048] at 3072
// tokens (Wide 5% faster) and at 2048 (A8Wide 16% faster).
// VELOX_A8_WIDE=0 keeps gemm_tma_kernel (A/B; same bits).
bool a8_wide_takes(const GemmArgs& p) {
    static const bool on = [] {
        const char* v = getenv("VELOX_A8_WIDE");
        return v == nullptr || v[0] != '0';
    }();
    const int val = p.bf16_out ? 8 : 4;
    const auto cost = [&](int bt, int br) {
        const long long blocks = static_cast<long long>((p.m + bt - 1) / bt) * ((p.rows + br - 1) / br);
        return (blocks + kSms - 1) / kSms * bt * br;
    };
    return on && cost(A8Wide::BT, A8Wide::BR) < cost(Wide::BM, Wide::BN) && !(p.bf16_out && p.rgate) &&
           p.kb % A8Wide::BK == 0 && p.rows % val == 0 && p.row_begin % 2 == 0 &&
           reinterpret_cast<uintptr_t>(p.y) % 16 == 0;
}

int launch_a8_wide(const GemmArgs& p) {
    using C = A8Wide;
    CUtensorMap ta, tb;
    if (!encode_map(&ta, p.a, p.m_pad, p.kb, C::BK, C::BT) || !weight_map(&tb, p.w, p.parent_rows, p.kb, C::BR, C::BK))
        return VELOX_ERR_UNSUPPORTED;
    constexpr size_t smem = C::BYTES + 2 * C::S * sizeof(uint64_t);
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(gemm_a8_wide_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(gemm_a8_wide_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(gemm_a8_wide_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        configured = true;
    }
    const int ntile = (p.rows + C::BR - 1) / C::BR, blocks = ntile * ((p.m + C::BT - 1) / C::BT);
    if (p.bf16_out) gemm_a8_wide_kernel<true, false><<<blocks, C::THREADS, smem>>>(ta, tb, p, ntile);
    else if (p.rgate) gemm_a8_wide_kernel<false, true><<<blocks, C::THREADS, smem>>>(ta, tb, p, ntile);
    else gemm_a8_wide_kernel<false, false><<<blocks, C::THREADS, smem>>>(ta, tb, p, ntile);
    return velox_launch_status();
}

// A prefill tile (Wide or Big) through the TMA kernel. p.a: [m_pad, kb] codes (FP4: k64-major scales
// at p.a_scales); returns VELOX_ERR_UNSUPPORTED when a map cannot be encoded (the caller falls back).
template <class C, int KIND, bool SW>
int launch_tma(GemmArgs p) {
    if constexpr (KIND == kFp8 && !SW && C::BM == Wide::BM) {
        if (a8_wide_takes(p)) return launch_a8_wide(p);
    }
    CUtensorMap ta, tb, tb2;
    const int box_b = SW ? C::NT * 4 : C::BN;
    if (!encode_map(&ta, p.a, p.m_pad, p.kb, C::BK, C::BM) || !weight_map(&tb, p.w, p.parent_rows, p.kb, box_b))
        return VELOX_ERR_UNSUPPORTED;
    if (SW) {
        if (!weight_map(&tb2, p.w2, p.parent_rows2, p.kb, box_b)) return VELOX_ERR_UNSUPPORTED;
    } else {
        tb2 = tb;
    }
    constexpr size_t smem = sizeof(TmaSmem<C, SW>) + 1024;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(gemm_tma_kernel<C, KIND, SW>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        configured = true;
    }
    const int bn = SW ? C::BN / 2 : C::BN;
    const int kt_total = p.kb / C::BK;
    const long long blocks = static_cast<long long>((p.rows + bn - 1) / bn) * ((p.m + C::BM - 1) / C::BM);
    // Split K as launch_cfg does for an under-filled grid (never for SwiGLU).
    int splits = 1;
    while (!SW && !p.bf16_out && blocks < 64 && blocks * splits < 2 * kSms && kt_total * C::BK / (splits * 2) >= 512)
        splits *= 2;
    p.kt_per_split = (kt_total + splits - 1) / splits;
    float* y = p.y;
    if (splits > 1) {
        p.y = reinterpret_cast<float*>(g_part.get(static_cast<size_t>(splits) * p.m * p.rows * sizeof(float)));
        if (!p.y) return static_cast<int>(cudaErrorMemoryAllocation);
    }
    const dim3 grid((p.rows + bn - 1) / bn, (p.m + C::BM - 1) / C::BM, splits);
    p.m_major = block_order(static_cast<int>(grid.x));
    gemm_tma_kernel<C, KIND, SW><<<grid, C::THREADS, smem>>>(ta, tb, tb2, p);
    if (splits > 1) {
        const long long n = static_cast<long long>(p.m) * p.rows;
        if (p.rgate)
            sum_splits_gate<<<velox_grid_1d(n, 256), 256>>>(p.y, splits, n, y, p.rows, p.rgate, p.rg_off,
                                                            p.rg_stride);
        else
            sum_splits<<<velox_grid_1d(n, 256), 256>>>(p.y, splits, n, y);
    }
    return velox_launch_status();
}

// Several NVFP4 quantizations of one x (velox_5090_linears_a4): per projection its own divisor,
// row padding and scale layout, as quantize_a4 writes for it.
constexpr int kMaxA4Parts = 8;
struct MultiA4 {
    uint8_t* codes[kMaxA4Parts];
    uint8_t* scales[kMaxA4Parts];
    float divisor[kMaxA4Parts];
    int m_pad[kMaxA4Parts];
    int kmajor[kMaxA4Parts];
    int n;
    int m_pad_max;
};

// quant_nvfp4_kernel for every part at once: a 16-value group of x is read and its amax taken
// once, then each part's scale and codes follow quant_nvfp4_kernel's arithmetic with its divisor
// (rows in [m, m_pad) of a part are zeros, as there), so every part's codes and scales equal
// quantize_a4's for it bit for bit.
__global__ void quant_nvfp4_multi_kernel(const float* __restrict__ x, int m, int k, MultiA4 q) {
    const int groups = k / 16;
    const long long g = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= static_cast<long long>(q.m_pad_max) * groups) return;
    const int row = static_cast<int>(g / groups), grp = static_cast<int>(g % groups);
    float v[16];
    float amax = 0.0f;
    if (row < m) {
        const float4* src = reinterpret_cast<const float4*>(x + static_cast<long long>(row) * k + grp * 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 t = src[i];
            v[4 * i] = t.x, v[4 * i + 1] = t.y, v[4 * i + 2] = t.z, v[4 * i + 3] = t.w;
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    }
    for (int p = 0; p < q.n; ++p) {
        if (row >= q.m_pad[p]) continue;
        uint2 packed = make_uint2(0, 0);
        uint8_t s = 0;
        if (row < m) {
            const float divisor = q.divisor[p];
            s = to_e4m3(__fdiv_rn(__fmul_rn(divisor, amax), 6.0f));
            if (s != 0) {
                const float ds = from_e4m3(s);
                uint32_t w[2] = {0, 0};
#pragma unroll
                for (int i = 0; i < 16; i += 2) {
                    const float a = __fdiv_rn(__fmul_rn(v[i], divisor), ds);
                    const float b = __fdiv_rn(__fmul_rn(v[i + 1], divisor), ds);
                    w[i / 8] |= e2m1x2(a, b) << (8 * ((i / 2) % 4));
                }
                packed = make_uint2(w[0], w[1]);
            }
        }
        const long long gp = static_cast<long long>(row) * groups + grp;  // this part's group index
        *reinterpret_cast<uint2*>(q.codes[p] + gp * 8) = packed;
        if (q.kmajor[p])
            q.scales[p][(static_cast<long long>(grp / 4) * q.m_pad[p] + row) * 4 + grp % 4] = s;
        else
            q.scales[p][gp] = s;
    }
}

Scratch g_multi;  // velox_5090_linears_a4's per-part codes

}  // namespace

// One NVFP4 projection of velox_5090_linears_a4 (layout shared with the Rust side).
struct VeloxA4Part {
    const uint8_t* w;
    long long parent_rows;
    long long row_begin;
    int rows;
    float input_divisor;
    float* y;  // [m, rows]
};

// velox_5090_linear_a4 for each of `n` NVFP4 views of the same x (several projections of one
// input, each with its own activation divisor): x is read and each group's amax taken once for
// all of them (quant_nvfp4_multi_kernel), then each GEMM as velox_5090_linear_a4 runs it. Every
// output equals velox_5090_linear_a4's bit for bit. Same requirements per part; n <= 8.
VELOX_API int velox_5090_linears_a4(const float* x, int m, long long k, int n, const VeloxA4Part* parts) {
    if (n < 1 || n > kMaxA4Parts || k % 128 != 0 || m <= 0 || reinterpret_cast<uintptr_t>(x) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    MultiA4 q{};
    q.n = n;
    size_t off[kMaxA4Parts], total = 0;
    int mt[kMaxA4Parts];
    float wd[kMaxA4Parts];
    for (int i = 0; i < n; ++i) {
        if (parts[i].row_begin % 128 != 0) return VELOX_ERR_UNSUPPORTED;
        mt[i] = m_tile(m, parts[i].rows);
        q.m_pad[i] = (m + mt[i] - 1) / mt[i] * mt[i];
        q.m_pad_max = q.m_pad[i] > q.m_pad_max ? q.m_pad[i] : q.m_pad_max;
        q.kmajor[i] = tma_enabled() && mt[i] == Wide::BM ? 1 : 0;
        q.divisor[i] = parts[i].input_divisor;
        if (const int e = weight_divisor(parts[i].w, parts[i].parent_rows, k, wd[i])) return e;
        off[i] = total;
        total += (static_cast<size_t>(q.m_pad[i]) * k / 2 + static_cast<size_t>(q.m_pad[i]) * k / 16 + 255) / 256 * 256;
    }
    uint8_t* buf = g_multi.get(total);
    if (!buf) return static_cast<int>(cudaErrorMemoryAllocation);
    for (int i = 0; i < n; ++i) {
        q.codes[i] = buf + off[i];
        q.scales[i] = buf + off[i] + static_cast<size_t>(q.m_pad[i]) * k / 2;
    }
    const long long groups = static_cast<long long>(q.m_pad_max) * (k / 16);
    quant_nvfp4_multi_kernel<<<velox_grid_1d(groups, 256), 256>>>(x, m, static_cast<int>(k), q);
    if (const int e = velox_launch_status()) return e;
    for (int i = 0; i < n; ++i) {
        const VeloxA4Part& pt = parts[i];
        GemmArgs p{q.codes[i], q.scales[i], nullptr, pt.w, pt.parent_rows, pt.row_begin, pt.rows, m,
                   static_cast<int>(k), static_cast<int>(k / 2), 1.0f / (pt.input_divisor * wd[i]), 0, pt.y};
        p.m_pad = q.m_pad[i];
        if (q.kmajor[i]) {
            if (const int e = launch_tma<Wide, kFp4, false>(p); e != VELOX_ERR_UNSUPPORTED) {
                if (e) return e;
                continue;
            }
            // As velox_5090_linear_a4: row-major scales for the cp.async kernel.
            uint8_t* codes = quantize_a4(x, m, mt[i], k, pt.input_divisor);
            if (!codes) return static_cast<int>(cudaErrorMemoryAllocation);
            p.a = codes;
            p.a_scales = codes + static_cast<size_t>(q.m_pad[i]) * k / 2;
        }
        if (const int e = launch_gemm<kFp4>(p)) return e;
    }
    return 0;
}

// y[m, rows] = nvfp4(x) . W[row_begin.., :]^T for an NVFP4 weight. Requires k % 128 == 0,
// row_begin % 128 == 0 and 16-byte aligned x rows; returns VELOX_ERR_UNSUPPORTED otherwise.
VELOX_API int velox_5090_linear_a4(const float* x, int m, const uint8_t* w, long long parent_rows, long long k,
                                   long long row_begin, int rows, float input_divisor, float* y) {
    if (k % 128 != 0 || row_begin % 128 != 0 || m <= 0 || reinterpret_cast<uintptr_t>(x) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    const int mt = m_tile(m, rows);
    const int m_pad = (m + mt - 1) / mt * mt;
    float wd;
    if (const int e = weight_divisor(w, parent_rows, k, wd)) return e;
    // NVFP4 on 128 x 128 tiles stays on cp.async: the long-K down projection measured 5-9% slower
    // through TMA there (RTX 5090, [5120,17408] m = 256 / 1536: 101 / 354 -> 110 / 377 us).
    const bool tma = tma_enabled() && mt == Wide::BM;
    uint8_t* codes = quantize_a4(x, m, mt, k, input_divisor, tma);
    if (!codes) return static_cast<int>(cudaErrorMemoryAllocation);
    GemmArgs p{codes, codes + static_cast<size_t>(m_pad) * k / 2, nullptr, w, parent_rows, row_begin, rows, m,
               static_cast<int>(k), static_cast<int>(k / 2), 1.0f / (input_divisor * wd), 0, y};
    p.m_pad = m_pad;
    if (const int e = velox_launch_status()) return e;
    if (tma) {
        if (const int e = launch_tma<Wide, kFp4, false>(p); e != VELOX_ERR_UNSUPPORTED) return e;
        quantize_a4(x, m, mt, k, input_divisor);  // row-major scales for the cp.async kernel
    }
    return launch_gemm<kFp4>(p);
}

// y[m, rows] = silu(nvfp4(x) . G^T) * (nvfp4(x) . U^T) for NVFP4 gate / up views of `rows` rows
// (possibly of one parent), prefill widths only (m > 32). Each product is exactly what
// velox_5090_linear_a4 computes for that view, and the epilogue applies the portable swiglu's
// arithmetic, so the result matches linear_a4 + swiglu bit for bit without the [m, 2 * rows]
// intermediate. Requires k % 128 == 0 and row_begin % 128 == 0 for both views.
VELOX_API int velox_5090_linear_swiglu_a4(const float* x, int m, const uint8_t* wg, long long parent_rows_g,
                                          long long row_begin_g, const uint8_t* wu, long long parent_rows_u,
                                          long long row_begin_u, long long k, int rows, float input_divisor,
                                          float* y) {
    if (k % 128 != 0 || row_begin_g % 128 != 0 || row_begin_u % 128 != 0 || m <= kSmallMaxM ||
        reinterpret_cast<uintptr_t>(x) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    // The tile the composed path would pick for the fused [2 * rows] view.
    const bool wide = use_wide(m, 2 * rows);
    const int mt = wide ? Wide::BM : Big::BM;
    const int m_pad = (m + mt - 1) / mt * mt;
    const bool tma = tma_enabled();
    uint8_t* codes = quantize_a4(x, m, mt, k, input_divisor, tma);
    if (!codes) return static_cast<int>(cudaErrorMemoryAllocation);
    float dg, du;
    if (const int e = weight_divisor(wg, parent_rows_g, k, dg)) return e;
    if (const int e = weight_divisor(wu, parent_rows_u, k, du)) return e;
    GemmArgs p{codes, codes + static_cast<size_t>(m_pad) * k / 2, nullptr, wg, parent_rows_g, row_begin_g, rows, m,
               static_cast<int>(k), static_cast<int>(k / 2), 1.0f / (input_divisor * dg), 0, y,
               wu, parent_rows_u, row_begin_u, 1.0f / (input_divisor * du), m_pad};
    if (const int e = velox_launch_status()) return e;
    if (tma) {
        const int e = wide ? launch_tma<Wide, kFp4, true>(p) : launch_tma<Big, kFp4, true>(p);
        if (e != VELOX_ERR_UNSUPPORTED) return e;
        quantize_a4(x, m, mt, k, input_divisor);
    }
    return wide ? launch_cfg<Wide, kFp4, true>(p) : launch_cfg<Big, kFp4, true>(p);
}

// A SwiGLU FFN at prefill widths, all NVFP4: y[m, rows_d] = nvfp4(silu(nvfp4(x) . G^T) *
// (nvfp4(x) . U^T)) . D^T. velox_5090_linear_swiglu_a4 whose epilogue writes its output as the
// down projection's NVFP4 input (the codes and scales velox_5090_linear_a4 would quantize from it:
// divisor input_divisor_d, that call's tile padding and scale layout), then that call's GEMM from
// them: bit for bit linear_swiglu_a4 + linear_a4, without the [m, rows] f32 intermediate and its
// quantization pass. VELOX_ERR_UNSUPPORTED (nothing usable written to y) when a shape or tile does
// not fit; the caller then runs the two calls.
VELOX_API int velox_5090_swiglu_down_a4(const float* x, int m, const uint8_t* wg, long long parent_rows_g,
                                        long long row_begin_g, const uint8_t* wu, long long parent_rows_u,
                                        long long row_begin_u, long long k, int rows, float input_divisor,
                                        const uint8_t* wd, long long parent_rows_d, long long row_begin_d, int rows_d,
                                        float input_divisor_d, float* y) {
    if (k % 128 != 0 || row_begin_g % 128 != 0 || row_begin_u % 128 != 0 || m <= kSmallMaxM ||
        reinterpret_cast<uintptr_t>(x) % 16 != 0 || rows % 128 != 0 || row_begin_d % 128 != 0 || rows_d <= 0)
        return VELOX_ERR_UNSUPPORTED;
    // The down projection's input as velox_5090_linear_a4 would quantize it: K = rows.
    const int mt_d = m_tile(m, rows_d);
    const int m_pad_d = (m + mt_d - 1) / mt_d * mt_d;
    const bool tma_d = tma_enabled() && mt_d == Wide::BM;
    float wdd;
    if (const int e = weight_divisor(wd, parent_rows_d, rows, wdd)) return e;
    const size_t code_bytes_d = static_cast<size_t>(m_pad_d) * rows / 2;
    uint8_t* next = g_next.get(code_bytes_d + static_cast<size_t>(m_pad_d) * rows / 16);
    if (!next) return static_cast<int>(cudaErrorMemoryAllocation);

    // Gate | up exactly as velox_5090_linear_swiglu_a4.
    const bool wide = use_wide(m, 2 * rows);
    const int mt = wide ? Wide::BM : Big::BM;
    const int m_pad = (m + mt - 1) / mt * mt;
    const bool tma = tma_enabled();
    uint8_t* codes = quantize_a4(x, m, mt, k, input_divisor, tma);
    if (!codes) return static_cast<int>(cudaErrorMemoryAllocation);
    float dg, du;
    if (const int e = weight_divisor(wg, parent_rows_g, k, dg)) return e;
    if (const int e = weight_divisor(wu, parent_rows_u, k, du)) return e;
    GemmArgs p{codes, codes + static_cast<size_t>(m_pad) * k / 2, nullptr, wg, parent_rows_g, row_begin_g, rows, m,
               static_cast<int>(k), static_cast<int>(k / 2), 1.0f / (input_divisor * dg), 0, nullptr,
               wu, parent_rows_u, row_begin_u, 1.0f / (input_divisor * du), m_pad};
    p.q_codes = next;
    p.q_scales = next + code_bytes_d;
    p.q_div = input_divisor_d;
    p.q_m_pad = m_pad_d;
    p.q_kmajor = tma_d ? 1 : 0;
    if (const int e = velox_launch_status()) return e;
    int st = VELOX_ERR_UNSUPPORTED;
    if (tma) {
        st = wide ? launch_tma<Wide, kFp4, true>(p) : launch_tma<Big, kFp4, true>(p);
        if (st == VELOX_ERR_UNSUPPORTED) quantize_a4(x, m, mt, k, input_divisor);
    }
    if (st == VELOX_ERR_UNSUPPORTED) st = wide ? launch_cfg<Wide, kFp4, true>(p) : launch_cfg<Big, kFp4, true>(p);
    if (st) return st;

    // Down from the codes the epilogue wrote, as velox_5090_linear_a4 runs it.
    GemmArgs pd{next, next + code_bytes_d, nullptr, wd, parent_rows_d, row_begin_d, rows_d, m, rows, rows / 2,
                1.0f / (input_divisor_d * wdd), 0, y};
    pd.m_pad = m_pad_d;
    if (tma_d) return launch_tma<Wide, kFp4, false>(pd);  // codes are k64-major: no cp.async fallback
    return launch_gemm<kFp4>(pd);
}

// y[m, rows] = e4m3(x) . W^T for an FP8 row-scaled weight. Requires k % 64 == 0.
VELOX_API int velox_5090_linear_a8(const float* x, int m, const uint8_t* w, long long parent_rows, long long k,
                                   long long row_begin, int rows, float* y) {
    if (k % 64 != 0 || m <= 0 || reinterpret_cast<uintptr_t>(x) % 16 != 0) return VELOX_ERR_UNSUPPORTED;
    const int mt = m_tile(m, rows);
    const int m_pad = (m + mt - 1) / mt * mt;
    const size_t code_bytes = static_cast<size_t>(m_pad) * k;
    uint8_t* buf = g_scratch.get(code_bytes + static_cast<size_t>(m_pad) * 4);
    if (!buf) return static_cast<int>(cudaErrorMemoryAllocation);
    float* row_scale = reinterpret_cast<float*>(buf + code_bytes);
    quant_fp8_kernel<<<m_pad, 256>>>(x, m, static_cast<int>(k), buf, row_scale);
    if (const int e = velox_launch_status()) return e;
    GemmArgs p{buf, nullptr, row_scale, w, parent_rows, row_begin, rows, m, static_cast<int>(k),
               static_cast<int>(k), 1.0f, 0, y};
    p.m_pad = m_pad;
    if (tma_enabled() && m > kSmallMaxM) {
        const int e = mt == Wide::BM && !short_k(k) ? launch_tma<Wide, kFp8, false>(p) : launch_tma<Big, kFp8, false>(p);
        if (e != VELOX_ERR_UNSUPPORTED) return e;
    }
    return launch_gemm<kFp8>(p);
}

// velox_5090_linear_a8 then velox_portable_sigmoid_scale_rows of y, bit for bit: the gate applied in
// the GEMM's epilogue (after the split-K sum when it splits), so y is written once.
VELOX_API int velox_5090_linear_a8_gate(const float* x, int m, const uint8_t* w, long long parent_rows, long long k,
                                        long long row_begin, int rows, float* y, const float* gate, long long goff,
                                        long long gstride) {
    if (k % 64 != 0 || m <= kSmallMaxM || gate == nullptr || reinterpret_cast<uintptr_t>(x) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    const int mt = m_tile(m, rows);
    const int m_pad = (m + mt - 1) / mt * mt;
    const size_t code_bytes = static_cast<size_t>(m_pad) * k;
    uint8_t* buf = g_scratch.get(code_bytes + static_cast<size_t>(m_pad) * 4);
    if (!buf) return static_cast<int>(cudaErrorMemoryAllocation);
    float* row_scale = reinterpret_cast<float*>(buf + code_bytes);
    quant_fp8_kernel<<<m_pad, 256>>>(x, m, static_cast<int>(k), buf, row_scale);
    if (const int e = velox_launch_status()) return e;
    GemmArgs p{buf, nullptr, row_scale, w, parent_rows, row_begin, rows, m, static_cast<int>(k),
               static_cast<int>(k), 1.0f, 0, y};
    p.m_pad = m_pad;
    p.rgate = gate;
    p.rg_off = goff;
    p.rg_stride = gstride;
    if (tma_enabled()) {
        const int e = mt == Wide::BM && !short_k(k) ? launch_tma<Wide, kFp8, false>(p) : launch_tma<Big, kFp8, false>(p);
        if (e != VELOX_ERR_UNSUPPORTED) return e;
    }
    return launch_gemm<kFp8>(p);
}

// velox_5090_linear_a8 for each of `n` FP8 row-scaled views of the same x (the projections of one
// input, such as a GDN layer's qkv and z): x is quantized once, rows padded for the largest tile any
// part uses (the extra rows are zero codes no GEMM reads), then each GEMM as velox_5090_linear_a8
// runs it. Every output equals velox_5090_linear_a8's bit for bit. input_divisor is unused; n <= 8.
VELOX_API int velox_5090_linears_a8_mask(const float* x, int m, long long k, int n, const VeloxA4Part* parts,
                                         unsigned bf16_mask);
VELOX_API int velox_5090_linears_a8(const float* x, int m, long long k, int n, const VeloxA4Part* parts) {
    return velox_5090_linears_a8_mask(x, m, k, n, parts, 0);
}

// velox_5090_linears_a8 with part i written as bf16 when bit i of bf16_mask is set (the bf16 GDN
// prefill path's qkv and z).
VELOX_API int velox_5090_linears_a8_mask(const float* x, int m, long long k, int n, const VeloxA4Part* parts,
                                         unsigned bf16_mask) {
    if (k % 64 != 0 || m <= 0 || n < 1 || n > 8 || reinterpret_cast<uintptr_t>(x) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    int pad = 0;
    for (int i = 0; i < n; ++i) {
        const int mt = m_tile(m, parts[i].rows);
        pad = max(pad, (m + mt - 1) / mt * mt);
    }
    const size_t code_bytes = static_cast<size_t>(pad) * k;
    uint8_t* buf = g_scratch.get(code_bytes + static_cast<size_t>(pad) * 4);
    if (!buf) return static_cast<int>(cudaErrorMemoryAllocation);
    float* row_scale = reinterpret_cast<float*>(buf + code_bytes);
    quant_fp8_kernel<<<pad, 256>>>(x, m, static_cast<int>(k), buf, row_scale);
    if (const int e = velox_launch_status()) return e;
    for (int i = 0; i < n; ++i) {
        const VeloxA4Part& q = parts[i];
        const int mt = m_tile(m, q.rows);
        GemmArgs p{buf, nullptr, row_scale, q.w, q.parent_rows, q.row_begin, q.rows, m, static_cast<int>(k),
                   static_cast<int>(k), 1.0f, 0, q.y};
        p.m_pad = (m + mt - 1) / mt * mt;
        p.bf16_out = (bf16_mask >> i) & 1;
        int e = VELOX_ERR_UNSUPPORTED;
        if (tma_enabled() && m > kSmallMaxM) e = mt == Wide::BM ? launch_tma<Wide, kFp8, false>(p) : launch_tma<Big, kFp8, false>(p);
        if (e == VELOX_ERR_UNSUPPORTED) e = launch_gemm<kFp8>(p);
        // A refusal after earlier parts ran is an error, not a fallback.
        if (e != 0) return e == VELOX_ERR_UNSUPPORTED ? static_cast<int>(cudaErrorNotSupported) : e;
    }
    return 0;
}

namespace {

// Qwen4's hyper-connection pre-mix at prefill widths, one pass over the residual instead of four
// (hc_combine, rms_norm_groups, quant_fp8, the bf16 inject linear): per row, the previous block's
// write-back r += y * 2 sigmoid(inject_prev) (y optional), per-stream inv = rsqrt(mean r^2 + eps),
// xn = (r * inv) * gain (written: hc_mix reads it), xn's E4M3 codes and row scale as
// quant_fp8_kernel writes them, and the inject logits bf16(xn) . W_inj (IR bf16 rows).
//
// Thread t holds columns t + 256 i of every stream, the order rms_norm_groups_kernel sums them in,
// and the stream sums go through velox_block_sum's two warp stages: r, inv, xn and the codes are
// bit-identical to the four-kernel path. The inject dot products are the same bf16 products summed
// in another order (f32, as the bf16 tensor-core kernel accumulates them).
constexpr int kHpThreads = 256;
constexpr int kHpRows = 4;  // rows per CTA: the inject weights stay in registers across them

// XN false: xn receives the per-stream inverse norms [m, S] instead (hc_mix_up_a8 recomputes xn).
// RM (the residual's store): 0 f32 r, read and written back; 1 bf16 rb, read, and after the
// write-back rounded (RNE) and stored; 2 read from f32 r, rounded and stored to rb. With RM > 0 the
// norm and everything after it read the rounded values.
template <int S, int NPS, int IR, bool XN, int RM>
__global__ void __launch_bounds__(kHpThreads)
hc_pre_a8_kernel(float* __restrict__ r, __nv_bfloat16* __restrict__ rb, const float* __restrict__ gain,
                 const float* __restrict__ y, const float* __restrict__ injp, int ld, int col,
                 const __nv_bfloat16* __restrict__ injw, float* __restrict__ xn, uint8_t* __restrict__ codes,
                 float* __restrict__ row_scale, float* __restrict__ inj, int m, int m_pad, float eps) {
    constexpr int DIM = NPS * kHpThreads, K = S * DIM, WARPS = kHpThreads / VELOX_WARP;
    constexpr int NRED = S + 1 + IR;
    __shared__ float red[NRED][WARPS];
    const int tid = threadIdx.x, lane = tid % VELOX_WARP, warp = tid / VELOX_WARP;
    __nv_bfloat16 w[IR > 0 ? IR : 1][S * NPS];
#pragma unroll
    for (int j = 0; j < IR; ++j)
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int i = 0; i < NPS; ++i) w[j][s * NPS + i] = injw[static_cast<long long>(j) * K + s * DIM + tid + kHpThreads * i];
    const int row_end = min(m_pad, (blockIdx.x + 1) * kHpRows);
    for (int row = blockIdx.x * kHpRows; row < row_end; ++row) {
        uint8_t* out = codes + static_cast<long long>(row) * K;
        if (row >= m) {  // quant_fp8_kernel's padding rows
#pragma unroll
            for (int s = 0; s < S; ++s)
#pragma unroll
                for (int i = 0; i < NPS; ++i) out[s * DIM + tid + kHpThreads * i] = 0;
            if (tid == 0) row_scale[row] = 0.0f;
            continue;
        }
        float* rr = r + static_cast<long long>(row) * K;
        __nv_bfloat16* rbr = rb + static_cast<long long>(row) * K;
        float x[S][NPS];
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int i = 0; i < NPS; ++i)
                x[s][i] = RM == 1 ? __bfloat162float(rbr[s * DIM + tid + kHpThreads * i])
                                  : rr[s * DIM + tid + kHpThreads * i];
        if (RM > 0) {
            if (y != nullptr || RM == 2) {
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    const float g = y != nullptr
                                        ? 2.0f * (1.0f / (1.0f + expf(-injp[static_cast<long long>(row) * ld + col + s])))
                                        : 0.0f;
#pragma unroll
                    for (int i = 0; i < NPS; ++i) {
                        if (y != nullptr) x[s][i] += y[static_cast<long long>(row) * DIM + tid + kHpThreads * i] * g;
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
                const float g = 2.0f * (1.0f / (1.0f + expf(-injp[static_cast<long long>(row) * ld + col + s])));
#pragma unroll
                for (int i = 0; i < NPS; ++i) {
                    x[s][i] += yr[tid + kHpThreads * i] * g;
                    rr[s * DIM + tid + kHpThreads * i] = x[s][i];
                }
            }
        }
        // Per-stream sums of squares, as velox_block_sum forms them.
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
            const float v = velox_warp_sum(lane < WARPS ? red[s][lane] : 0.0f);
            inv[s] = rsqrtf(v / static_cast<float>(DIM) + eps);
            if (!XN && tid == s) xn[static_cast<long long>(row) * S + s] = inv[s];
        }
        __syncthreads();
        float amax = 0.0f, p[IR > 0 ? IR : 1];
#pragma unroll
        for (int j = 0; j < IR; ++j) p[j] = 0.0f;
        float* xr = xn + static_cast<long long>(row) * K;
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int i = 0; i < NPS; ++i) {
                const int c = s * DIM + tid + kHpThreads * i;
                const float v = x[s][i] * inv[s] * __ldg(gain + c);
                x[s][i] = v;
                if (XN) xr[c] = v;
                amax = fmaxf(amax, fabsf(v));
                if constexpr (IR > 0) {
                    const float vb = __bfloat162float(__float2bfloat16_rn(v));
#pragma unroll
                    for (int j = 0; j < IR; ++j) p[j] = fmaf(vb, __bfloat162float(w[j][s * NPS + i]), p[j]);
                }
            }
        amax = velox_warp_max(amax);
        if (lane == 0) red[S][warp] = amax;
#pragma unroll
        for (int j = 0; j < IR; ++j) {
            const float v = velox_warp_sum(p[j]);
            if (lane == 0) red[S + 1 + j][warp] = v;
        }
        __syncthreads();
        amax = velox_warp_max(lane < WARPS ? red[S][lane] : 0.0f);
        if (warp == 0 && IR > 0) {
#pragma unroll
            for (int j = 0; j < IR; ++j) {
                float v = lane < WARPS ? red[S + 1 + j][lane] : 0.0f;
                v = velox_warp_sum(v);
                if (lane == 0) inj[static_cast<long long>(row) * IR + j] = v;
            }
        }
        const float scale = __fdiv_rn(amax, 448.0f);
        const float qi = scale > 0.0f ? __fdiv_rn(1.0f, scale) : 0.0f;
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int i = 0; i < NPS; ++i) out[s * DIM + tid + kHpThreads * i] = to_e4m3(__fmul_rn(x[s][i], qi));
        if (tid == 0) row_scale[row] = scale;
        __syncthreads();
    }
}

}  // namespace

// The hyper-connection pre-mix's first half at prefill widths (m > 64): hc_pre_a8_kernel, then
// lo = down . xn from its codes as velox_5090_linear_a8 runs it (lo before SiLU; the caller applies
// it). y null: no write-back. write_xn 0: xn receives the inverse norms [m, streams] in place of the
// normalised rows (for velox_5090_hc_mix_up_a8 with r). Qwen4's shape only (4 streams of 2048, inject rows 0 or 4, bf16);
// VELOX_ERR_UNSUPPORTED otherwise, nothing written.
//
// rb non-null: the residual's store is bf16 (hc_pre_a8_kernel's RM): rmode 1 reads it from rb (r
// unused), 2 from the f32 r (no write-back then); either way rounded and stored to rb.
VELOX_API int velox_5090_hc_lo_a8(float* r, const float* gain, const float* y, const float* injp, int ld, int col,
                                  const uint8_t* down, long long parent_rows, long long row_begin, int drows,
                                  const uint8_t* injw, long long irow0, int irows, float* xn, float* lo, float* inj,
                                  int m, int streams, int dim, float eps, int write_xn, uint16_t* rb, int rmode) {
    if (streams != 4 || dim != 2048 || m <= kSmallMaxM || (irows != 0 && irows != 4) ||
        (irows > 0 && (injw == nullptr || inj == nullptr)) || (y != nullptr && injp == nullptr) ||
        (rmode != 1 && reinterpret_cast<uintptr_t>(r) % 16 != 0) || rmode < 0 || rmode > 2 ||
        (rmode > 0 && rb == nullptr) || (rmode == 2 && y != nullptr))
        return VELOX_ERR_UNSUPPORTED;
    const int k = streams * dim;
    const int mt = m_tile(m, drows);
    const int m_pad = (m + mt - 1) / mt * mt;
    const size_t code_bytes = static_cast<size_t>(m_pad) * k;
    uint8_t* buf = g_scratch.get(code_bytes + static_cast<size_t>(m_pad) * 4);
    if (!buf) return static_cast<int>(cudaErrorMemoryAllocation);
    float* row_scale = reinterpret_cast<float*>(buf + code_bytes);
    const auto* iw = reinterpret_cast<const __nv_bfloat16*>(injw) + (irows > 0 ? irow0 * k : 0);
    const unsigned grid = static_cast<unsigned>((m_pad + kHpRows - 1) / kHpRows);
    auto* rbb = reinterpret_cast<__nv_bfloat16*>(rb);
#define VELOX_HP(IR, XN, RM) \
    hc_pre_a8_kernel<4, 8, IR, XN, RM><<<grid, kHpThreads>>>(r, rbb, gain, y, injp, ld, col, iw, xn, buf, row_scale, \
                                                            inj, m, m_pad, eps)
#define VELOX_HP_RM(IR, XN)          \
    if (rmode == 1) VELOX_HP(IR, XN, 1); \
    else if (rmode == 2) VELOX_HP(IR, XN, 2); \
    else VELOX_HP(IR, XN, 0)
    if (irows == 4) {
        if (write_xn) { VELOX_HP_RM(4, true); }
        else { VELOX_HP_RM(4, false); }
    } else {
        if (write_xn) { VELOX_HP_RM(0, true); }
        else { VELOX_HP_RM(0, false); }
    }
#undef VELOX_HP_RM
#undef VELOX_HP
    if (const int e = velox_launch_status()) return e;
    GemmArgs p{buf, nullptr, row_scale, down, parent_rows, row_begin, drows, m, k, k, 1.0f, 0, lo};
    p.m_pad = m_pad;
    // Down has 256 rows: 64-token tiles fill the SMs (m = 4096: 128 blocks of Mid128; Big's
    // 128 x 128 gave 64), same accumulation order (bit-identical). VELOX_HC_DOWN_BIG=1: Big.
    static const bool big = [] {
        const char* e = getenv("VELOX_HC_DOWN_BIG");
        return e != nullptr && e[0] == '1';
    }();
    if (tma_enabled()) {
        const int e = !big && drows <= 512 ? launch_tma<Mid128, kFp8, false>(p)
                      : mt == Wide::BM     ? launch_tma<Wide, kFp8, false>(p)
                                           : launch_tma<Big, kFp8, false>(p);
        if (e != VELOX_ERR_UNSUPPORTED) return e;
    }
    // The residual is already written back: a refusal here must not send the caller to its fallback.
    const int e = launch_gemm<kFp8>(p);
    return e == VELOX_ERR_UNSUPPORTED ? static_cast<int>(cudaErrorNotSupported) : e;
}

namespace {

// hc_mix_up at prefill widths: gate = e4m3(lo) . U^T (FP8 row-scaled up, K = rank = 256) and
// h = mean_s xn_s * sigmoid(gate_s), with gate never leaving registers. A block covers 64 tokens
// and 32 columns of every stream (U rows s * dim + d0 .. + 32): the whole K is staged at once
// (cp.async, 48 KB: two blocks per SM) while each thread loads its own xn values (and inverse
// norms) straight into registers, so those reads overlap the staging and the MMA. Each warp's fragments, MMA (k-steps in order) and the scaling acc * row scale * token
// scale are those of gemm_tma_kernel + store_tile, and the mix is hc_mix_kernel's: bit-identical
// to linear_a8 + hc_mix.
constexpr int kMxBM = 64, kMxCols = 32, kMxRank = 256, kMxStreams = 4, kMxThreads = 256;
constexpr int kMxSmem = (kMxBM + kMxStreams * kMxCols) * kMxRank;

// FROM_R: xn is the residual r and xn = (r * inv) * gain is formed here, as hc_pre_a8_kernel forms it.
// BF: that residual is stored as bf16 (FROM_R only).
template <bool FROM_R, bool BF>
__global__ void __launch_bounds__(kMxThreads, 2)
hc_mix_up_a8_kernel(const uint8_t* __restrict__ a, const float* __restrict__ a_scale, const uint8_t* __restrict__ up,
                    long long parent_rows, long long urow0, const float* __restrict__ xn, const float* __restrict__ inv,
                    const float* __restrict__ gain, float* __restrict__ h, int m, int dim) {
    extern __shared__ __align__(128) uint8_t mx_smem[];
    uint8_t* sa = mx_smem;                                             // [kMxBM][kMxRank]
    uint8_t* sb = sa + kMxBM * kMxRank;                                // [wn][s / 2][s % 2][8 cols][kMxRank]
    const int d0 = blockIdx.x * kMxCols, m0 = blockIdx.y * kMxBM;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    constexpr int CH = kMxRank / 16;  // 16-byte chunks per code row
    for (int i = tid; i < kMxBM * CH; i += kMxThreads) {
        const int r = i / CH, c = i % CH;
        const bool ok = m0 + r < m;
        cp_async16(sa + swz<kMxRank>(r, c * 16), a + static_cast<long long>(ok ? m0 + r : 0) * kMxRank + c * 16, ok);
    }
    for (int i = tid; i < kMxStreams * kMxCols * CH; i += kMxThreads) {
        const int r = i / CH, c = i % CH;
        const int s = 2 * ((r >> 4) & 1) + ((r >> 3) & 1), col = (r >> 5) * 8 + (r & 7);
        const long long row = urow0 + static_cast<long long>(s) * dim + d0 + col;
        cp_async16(sb + swz<kMxRank>(r, c * 16), up + row * kMxRank + c * 16, true);
    }
    cp_commit();
    // 2 x 4 warps: 32 tokens (2 m16 tiles) by 8 columns of each stream (n8 tile s).
    const int wm = warp >> 2, wn = warp & 3;
    constexpr int MT = 2, NT = kMxStreams;
    // This thread's epilogue inputs: tokens wm * 32 + mt * 16 + g (+ 8), column pair dc of each stream.
    const int g = lane >> 2, q = lane & 3;
    const int dc = wn * 8 + 2 * q;
    float2 xv[MT][2][kMxStreams];
    float4 iv[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int t = m0 + wm * 32 + mt * 16 + g + hh * 8;
            const bool ok = t < m;
#pragma unroll
            for (int s = 0; s < kMxStreams; ++s) {
                const long long at = (static_cast<long long>(t) * kMxStreams + s) * dim + d0 + dc;
                if (BF)
                    xv[mt][hh][s] = ok ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                                             reinterpret_cast<const __nv_bfloat16*>(xn) + at))
                                       : make_float2(0.0f, 0.0f);
                else
                    xv[mt][hh][s] = ok ? *reinterpret_cast<const float2*>(xn + at) : make_float2(0.0f, 0.0f);
            }
            if (FROM_R)
                iv[mt][hh] = ok ? *reinterpret_cast<const float4*>(inv + static_cast<long long>(t) * kMxStreams)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) acc[i][j][v] = 0.0f;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3), a_byte = (lane >> 4) << 4;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_byte = ((lane >> 3) & 1) << 4;
    cp_wait<0>();
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < kMxRank / 32; ++ks) {
        uint32_t af[MT][4], bf[NT][2];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldmatrix_x4(af[mt], sa + swz<kMxRank>(wm * 32 + mt * 16 + a_row, ks * 32 + a_byte));
#pragma unroll
        for (int nt = 0; nt < NT; nt += 2) {
            uint32_t t4[4];
            ldmatrix_x4(t4, sb + swz<kMxRank>(wn * 32 + (nt / 2) * 16 + b_row, ks * 32 + b_byte));
            bf[nt][0] = t4[0], bf[nt][1] = t4[1], bf[nt + 1][0] = t4[2], bf[nt + 1][1] = t4[3];
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) mma_fp8(acc[mt][nt], af[mt], bf[nt][0], bf[nt][1]);
    }
    const uint16_t* wscale = reinterpret_cast<const uint16_t*>(up + (parent_rows * kMxRank + 255) / 256 * 256);
    float f[NT][2], gn[NT][2];
#pragma unroll
    for (int s = 0; s < NT; ++s) {
        const long long row = urow0 + static_cast<long long>(s) * dim + d0 + dc;
        f[s][0] = __uint_as_float(static_cast<uint32_t>(wscale[row]) << 16);
        f[s][1] = __uint_as_float(static_cast<uint32_t>(wscale[row + 1]) << 16);
        if (FROM_R) {
            gn[s][0] = __ldg(gain + s * dim + d0 + dc);
            gn[s][1] = __ldg(gain + s * dim + d0 + dc + 1);
        }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int tl = wm * 32 + mt * 16 + g + hh * 8, t = m0 + tl;
            if (t >= m) continue;
            const float xs = a_scale[t];
            float o[2] = {0.0f, 0.0f};
#pragma unroll
            for (int s = 0; s < kMxStreams; ++s) {
                float2 x2 = xv[mt][hh][s];
                if (FROM_R) {
                    const float4 i4 = iv[mt][hh];
                    const float ivs = s == 0 ? i4.x : s == 1 ? i4.y : s == 2 ? i4.z : i4.w;
                    x2.x = x2.x * ivs * gn[s][0];
                    x2.y = x2.y * ivs * gn[s][1];
                }
                const float g0 = acc[mt][s][2 * hh] * f[s][0] * xs;
                const float g1 = acc[mt][s][2 * hh + 1] * f[s][1] * xs;
                o[0] += x2.x * (1.0f / (1.0f + expf(-g0)));
                o[1] += x2.y * (1.0f / (1.0f + expf(-g1)));
            }
            *reinterpret_cast<float2*>(h + static_cast<long long>(t) * dim + d0 + dc) =
                make_float2(o[0] / static_cast<float>(kMxStreams), o[1] / static_cast<float>(kMxStreams));
        }
}

}  // namespace

// hc_mix_up at prefill widths (m > 64): h[m, dim] = mean_s xn[:, s, :] * sigmoid(e4m3(lo) . U_s^T)
// for an FP8 row-scaled up of rows urow0 + s * dim + d, K = rank. 4 streams, rank 256, dim % 32 == 0;
// VELOX_ERR_UNSUPPORTED otherwise, nothing written.
// inv non-null: xn is the residual r, inv the inverse norms velox_5090_hc_lo_a8 left (write_xn 0)
// and gain the norm weights; the normalised rows are formed as that kernel forms them. silu_lo:
// lo is before SiLU (as velox_5090_hc_lo_a8 leaves it), applied here as silu_kernel would.
// xn_bf16 (with inv): the residual is bf16 (velox_5090_hc_lo_a8's rb).
VELOX_API int velox_5090_hc_mix_up_a8(const float* xn, const float* lo, const uint8_t* up, long long parent_rows,
                                      long long urow0, int rank, float* h, int m, int streams, int dim,
                                      const float* inv, const float* gain, int silu_lo, int xn_bf16) {
    if (streams != kMxStreams || rank != kMxRank || dim % kMxCols != 0 || m <= kSmallMaxM ||
        reinterpret_cast<uintptr_t>(lo) % 16 != 0 || reinterpret_cast<uintptr_t>(xn) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(h) % 8 != 0)
        return VELOX_ERR_UNSUPPORTED;
    const size_t code_bytes = static_cast<size_t>(m) * rank;
    uint8_t* buf = g_scratch.get(code_bytes + static_cast<size_t>(m) * 4);
    if (!buf) return static_cast<int>(cudaErrorMemoryAllocation);
    float* row_scale = reinterpret_cast<float*>(buf + code_bytes);
    if ((inv != nullptr && gain == nullptr) || (xn_bf16 && inv == nullptr)) return VELOX_ERR_UNSUPPORTED;
    if (silu_lo) quant_fp8_silu_kernel<<<m, 256>>>(lo, rank, buf, row_scale);
    else quant_fp8_kernel<<<m, 256>>>(lo, m, rank, buf, row_scale);
    static std::once_flag configured;
    std::call_once(configured, [] {
        cudaFuncSetAttribute(hc_mix_up_a8_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMxSmem);
        cudaFuncSetAttribute(hc_mix_up_a8_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMxSmem);
        cudaFuncSetAttribute(hc_mix_up_a8_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMxSmem);
    });
    const dim3 grid(dim / kMxCols, (m + kMxBM - 1) / kMxBM);
    if (xn_bf16)
        hc_mix_up_a8_kernel<true, true><<<grid, kMxThreads, kMxSmem>>>(buf, row_scale, up, parent_rows, urow0, xn, inv,
                                                                       gain, h, m, dim);
    else if (inv != nullptr)
        hc_mix_up_a8_kernel<true, false><<<grid, kMxThreads, kMxSmem>>>(buf, row_scale, up, parent_rows, urow0, xn, inv,
                                                                        gain, h, m, dim);
    else
        hc_mix_up_a8_kernel<false, false><<<grid, kMxThreads, kMxSmem>>>(buf, row_scale, up, parent_rows, urow0, xn,
                                                                         nullptr, nullptr, h, m, dim);
    return velox_launch_status();
}

namespace {

// The GDN gated norm feeding its out projection at prefill widths: per token, every head's
// gate = (x * inv * (offset + w)) / (1 + exp(-gate)) as rms_norm_sigmoid_gated_reg_kernel<4> forms it
// (a warp per 128-wide head, lane l holding l + 32 j, the same sum and expressions), then the
// token's E4M3 codes and row scale as quant_fp8_kernel writes them. The gated rows stay in
// registers: bit-identical to the two kernels without their [rows, heads * 128] round trip.
constexpr int kGlThreads = 256, kGlWarps = kGlThreads / VELOX_WARP, kGlDim = 128, kGlPer = kGlDim / VELOX_WARP;

__device__ __forceinline__ float gl_ld(const float* p) { return *p; }
__device__ __forceinline__ float gl_ld(const __nv_bfloat16* p) { return __bfloat162float(*p); }

// T: the type of x and gate (bf16: the bf16 GDN prefill path, the same expressions on the widened
// values).
// NORM false: x itself is gated (weight, eps and offset unused), as sigmoid_mul rounds it.
template <int HPW, class T = float, bool NORM = true>
__global__ void __launch_bounds__(kGlThreads)
gated_quant_kernel(const T* __restrict__ x, const float* __restrict__ weight, const T* __restrict__ gate,
                   int m, float eps, float offset, uint8_t* __restrict__ codes, float* __restrict__ row_scale) {
    constexpr int K = HPW * kGlWarps * kGlDim;
    __shared__ float red[kGlWarps];
    const int row = blockIdx.x, lane = threadIdx.x % VELOX_WARP, warp = threadIdx.x / VELOX_WARP;
    uint8_t* out = codes + static_cast<long long>(row) * K;
    if (row >= m) {
#pragma unroll
        for (int hh = 0; hh < HPW; ++hh)
#pragma unroll
            for (int j = 0; j < kGlPer; ++j) out[(warp * HPW + hh) * kGlDim + lane + j * VELOX_WARP] = 0;
        if (threadIdx.x == 0) row_scale[row] = 0.0f;
        return;
    }
    float v[HPW][kGlPer];
    float amax = 0.0f;
#pragma unroll
    for (int hh = 0; hh < HPW; ++hh) {
        const long long base = static_cast<long long>(row) * K + (warp * HPW + hh) * kGlDim;
        float xv[kGlPer], gv[kGlPer], wv[kGlPer];
#pragma unroll
        for (int j = 0; j < kGlPer; ++j) {
            const int i = lane + j * VELOX_WARP;
            xv[j] = gl_ld(x + base + i);
            gv[j] = gl_ld(gate + base + i);
            wv[j] = NORM ? weight[i] : 0.0f;
        }
        float inv = 1.0f;
        if (NORM) {
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < kGlPer; ++j) ss += xv[j] * xv[j];
            ss = velox_warp_sum(ss);
            inv = rsqrtf(ss / kGlDim + eps);
        }
#pragma unroll
        for (int j = 0; j < kGlPer; ++j) {
            const float y = NORM ? xv[j] * inv * (offset + wv[j]) : xv[j];
            v[hh][j] = y / (1.0f + expf(-gv[j]));
            amax = fmaxf(amax, fabsf(v[hh][j]));
        }
    }
    amax = velox_warp_max(amax);
    if (lane == 0) red[warp] = amax;
    __syncthreads();
    amax = velox_warp_max(lane < kGlWarps ? red[lane] : 0.0f);
    const float scale = __fdiv_rn(amax, 448.0f);
    const float qi = scale > 0.0f ? __fdiv_rn(1.0f, scale) : 0.0f;
#pragma unroll
    for (int hh = 0; hh < HPW; ++hh)
#pragma unroll
        for (int j = 0; j < kGlPer; ++j)
            out[(warp * HPW + hh) * kGlDim + lane + j * VELOX_WARP] = to_e4m3(__fmul_rn(v[hh][j], qi));
    if (threadIdx.x == 0) row_scale[row] = scale;
}

}  // namespace

// y[m, rows] = e4m3(gated) . W^T for the GDN gated norm (x, weight, gate: [m * heads, 128], offset
// 0 or 1) at prefill widths (m > 64), W FP8 row-scaled with K = heads * 128: bit-identical to
// velox_portable_rms_norm_sigmoid_gated + velox_5090_linear_a8, gate left as it was. heads one of
// 8, 16, 32, 64; VELOX_ERR_UNSUPPORTED otherwise, nothing written. weight null: x is gated without
// a norm (velox_portable_sigmoid_mul + velox_5090_linear_a8), heads = K / 128 = 32 only.
template <class T>
int gated_linear_a8(const T* x, const float* weight, const T* gate, int m, int heads,
                                         float eps, float offset, const uint8_t* w, long long parent_rows,
                                         long long row_begin, int rows, float* y) {
    if (m <= kSmallMaxM || (heads != 8 && heads != 16 && heads != 32 && heads != 64)) return VELOX_ERR_UNSUPPORTED;
    if (weight == nullptr && heads != 32) return VELOX_ERR_UNSUPPORTED;
    const int k = heads * kGlDim;
    const int mt = m_tile(m, rows);
    const int m_pad = (m + mt - 1) / mt * mt;
    const size_t code_bytes = static_cast<size_t>(m_pad) * k;
    uint8_t* buf = g_scratch.get(code_bytes + static_cast<size_t>(m_pad) * 4);
    if (!buf) return static_cast<int>(cudaErrorMemoryAllocation);
    float* row_scale = reinterpret_cast<float*>(buf + code_bytes);
    switch (heads) {
        case 8: gated_quant_kernel<1, T><<<m_pad, kGlThreads>>>(x, weight, gate, m, eps, offset, buf, row_scale); break;
        case 16: gated_quant_kernel<2, T><<<m_pad, kGlThreads>>>(x, weight, gate, m, eps, offset, buf, row_scale); break;
        case 32:
            if (weight == nullptr)
                gated_quant_kernel<4, T, false><<<m_pad, kGlThreads>>>(x, weight, gate, m, eps, offset, buf, row_scale);
            else
                gated_quant_kernel<4, T><<<m_pad, kGlThreads>>>(x, weight, gate, m, eps, offset, buf, row_scale);
            break;
        default: gated_quant_kernel<8, T><<<m_pad, kGlThreads>>>(x, weight, gate, m, eps, offset, buf, row_scale); break;
    }
    if (const int e = velox_launch_status()) return e;
    GemmArgs p{buf, nullptr, row_scale, w, parent_rows, row_begin, rows, m, k, k, 1.0f, 0, y};
    p.m_pad = m_pad;
    if (tma_enabled()) {
        const int e = mt == Wide::BM && !short_k(k) ? launch_tma<Wide, kFp8, false>(p) : launch_tma<Big, kFp8, false>(p);
        if (e != VELOX_ERR_UNSUPPORTED) return e;
    }
    const int e = launch_gemm<kFp8>(p);
    return e == VELOX_ERR_UNSUPPORTED ? static_cast<int>(cudaErrorNotSupported) : e;
}

VELOX_API int velox_5090_gated_linear_a8(const float* x, const float* weight, const float* gate, int m, int heads,
                                         float eps, float offset, const uint8_t* w, long long parent_rows,
                                         long long row_begin, int rows, float* y) {
    return gated_linear_a8(x, weight, gate, m, heads, eps, offset, w, parent_rows, row_begin, rows, y);
}

// velox_5090_gated_linear_a8 over bf16 x and gate (the bf16 GDN prefill path).
VELOX_API int velox_5090_gated_linear_a8_bf16(const __nv_bfloat16* x, const float* weight, const __nv_bfloat16* gate,
                                              int m, int heads, float eps, float offset, const uint8_t* w,
                                              long long parent_rows, long long row_begin, int rows, float* y) {
    return gated_linear_a8(x, weight, gate, m, heads, eps, offset, w, parent_rows, row_begin, rows, y);
}

// y[m, rows] = silu(e4m3(x) . G^T) * (e4m3(x) . U^T) for FP8 row-scaled gate / up views of `rows`
// rows (possibly of one parent), prefill widths only (m > 32); equals linear_a8 + swiglu (see
// velox_5090_linear_swiglu_a4). Requires k % 64 == 0.
VELOX_API int velox_5090_linear_swiglu_a8(const float* x, int m, const uint8_t* wg, long long parent_rows_g,
                                          long long row_begin_g, const uint8_t* wu, long long parent_rows_u,
                                          long long row_begin_u, long long k, int rows, float* y) {
    if (k % 64 != 0 || m <= kSmallMaxM || reinterpret_cast<uintptr_t>(x) % 16 != 0) return VELOX_ERR_UNSUPPORTED;
    const bool wide = use_wide(m, 2 * rows);
    const int mt = wide ? Wide::BM : Big::BM;
    const int m_pad = (m + mt - 1) / mt * mt;
    const size_t code_bytes = static_cast<size_t>(m_pad) * k;
    uint8_t* buf = g_scratch.get(code_bytes + static_cast<size_t>(m_pad) * 4);
    if (!buf) return static_cast<int>(cudaErrorMemoryAllocation);
    float* row_scale = reinterpret_cast<float*>(buf + code_bytes);
    quant_fp8_kernel<<<m_pad, 256>>>(x, m, static_cast<int>(k), buf, row_scale);
    if (const int e = velox_launch_status()) return e;
    GemmArgs p{buf, nullptr, row_scale, wg, parent_rows_g, row_begin_g, rows, m, static_cast<int>(k),
               static_cast<int>(k), 1.0f, 0, y, wu, parent_rows_u, row_begin_u, 1.0f, m_pad};
    if (tma_enabled()) {
        const int e = wide ? launch_tma<Wide, kFp8, true>(p) : launch_tma<Big, kFp8, true>(p);
        if (e != VELOX_ERR_UNSUPPORTED) return e;
    }
    return wide ? launch_cfg<Wide, kFp8, true>(p) : launch_cfg<Big, kFp8, true>(p);
}
