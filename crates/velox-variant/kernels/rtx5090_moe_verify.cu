// RTX 5090 routed experts (Backend::moe_experts) at speculative-verify widths (2..32 rows) for
// NVFP4 expert banks. Records as rtx5060_moe_nvfp4.cu reads them: [gate | up | down], each an
// NVFP4 matrix [n, K] = E2M1 codes [n, K / 2] (low nibble = even column) padded to 256 bytes, the
// E4M3 per-16 scales in the BlockScaleK16M128x4 swizzle, then the f32 tensor divisor.
//
// Design ported from NInfer's RTX 5090 h2048 small-batch MoE path (Apache-2.0;
// src/ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_small_batch.cuh, h2048_shared.cu):
//  1. mv_route_kernel compacts the routes into one record per routed expert (a token bitmask and
//     each token's route slot): no sort, no global atomics. Under A4 its other blocks quantize x.
//  2. mv_gate_kernel runs tiles of (routed expert, 16 rows): a warp holds two gate rows and the
//     matching up rows in registers and reuses them for every token routed to the expert, SwiGLU
//     fused (under A4 the product is re-quantized to NVFP4 in the tile's epilogue). A block that
//     is done takes the next tile from a global counter: a tile's work follows its tokens.
//  3. mv_down_kernel runs tiles of output rows: each warp takes the next routed expert, each pair's
//     contribution (times its routing weight) kept in shared memory, summed per token in route
//     order in the epilogue, which writes y. Deterministic: every sum has a fixed order.
// The kernels chain with programmatic dependent launch (each waits on its predecessor before it
// reads its outputs). Each selected expert's weights are read once per call.
//
// Precision: under ActPolicy::AllowA4 { divisor } (ActQuant::Nvfp4) x and the SwiGLU product are
// quantized per 16 values with the static divisor (s = e4m3(divisor * amax / 6), codes
// e2m1(v * divisor / s): velox_core::quant's single-precision operations in the same order), and
// every dot product is a block-scaled FP4 MMA (mma.m16n8k64 kind::mxf4nvf4, scales applied by the
// tensor core) of which only the diagonal is used: A rows g and g + 8 hold K segment g of two
// weight rows, B column g segment g of the activation, so C[g][g] and C[g + 8][g] are partial dots
// that three xor-shuffles over the diagonal lanes sum (NInfer's PackedRowPair). Otherwise
// activations and the product stay f32 (ActQuant::Exact): codes x scales expand in registers and
// multiply on the FP32 pipes, same tiling, same weight stream.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <mutex>
#include <unordered_map>
#include <utility>

#include "velox_common.cuh"

namespace {

constexpr int kMvThreads = 256;  // 8 warps
constexpr int kMvMaxRows = 32;   // tokens per call: one bit each in a routed expert's mask
constexpr int kMvMaxK = 64;      // route slots per token
constexpr int kMvMaxExperts = 4096;
constexpr int kMvDownRows = 8;   // output rows per down block

struct MvDesc {
    const uint8_t* records;
    const uint8_t* slots;
    const float* map;  // i32 bits: slot of expert e, or -1
    long long record_bytes, slot_bytes;
    long long off[3];  // gate, up, down matrix offsets inside a record
    int width, hidden, experts;
    // Device copies of this call's experts without a slot (mv_stage_kernel), or null.
    const uint8_t* stage;
};

// One routed expert: the tokens that chose it (bit t) and each one's route slot j (pair t k + j).
struct alignas(8) MvGroup {
    int expert;
    unsigned tokens;
    uint8_t slot[kMvMaxRows];
    int stage;  // index in d.stage of this call's copy, or -1: read the slot or the record
};

__device__ __forceinline__ const uint8_t* mv_record(const MvDesc& d, int e) {
    const int slot = static_cast<int>(__float_as_uint(__ldg(d.map + e)));
    return slot >= 0 ? d.slots + static_cast<long long>(slot) * d.slot_bytes
                     : d.records + static_cast<long long>(e) * d.record_bytes;
}

// The record a group reads: its staged copy, else its slot, else system RAM.
__device__ __forceinline__ const uint8_t* mv_group_record(const MvDesc& d, const MvGroup& g) {
    return g.stage >= 0 ? d.stage + static_cast<long long>(g.stage) * d.record_bytes : mv_record(d, g.expert);
}

__host__ __device__ __forceinline__ long long mv_align256(long long x) { return (x + 255) / 256 * 256; }
__host__ __forceinline__ long long mv_round(long long bytes) { return (bytes + 63) / 64 * 64; }

// Byte offset of the scale of (row, 16-group grp) in the BlockScaleK16M128x4 plane of a [n, K]
// matrix: 512-byte tiles of 128 rows x 4 groups, row r % 32 owns 16 bytes, quarter (r % 128) / 32
// four of them, one per group.
__device__ __forceinline__ long long mv_sb(int row, int grp, int K) {
    return (static_cast<long long>(row >> 7) * (K >> 6) + (grp >> 2)) * 512 + (row & 31) * 16 + ((row & 127) >> 5) * 4 +
           (grp & 3);
}

struct MvMat {
    const uint8_t* codes;
    const uint8_t* scales;
    float div;
    bool al16;  // codes 16-byte aligned (records place matrices 4-byte aligned in general)
};

__device__ __forceinline__ MvMat mv_mat(const uint8_t* base, int n, int K) {
    MvMat m;
    m.codes = base;
    m.scales = base + mv_align256(static_cast<long long>(n) * (K / 2));
    m.div = *reinterpret_cast<const float*>(m.scales + static_cast<long long>(n) * K / 16);
    m.al16 = (reinterpret_cast<uintptr_t>(base) & 15) == 0;
    return m;
}

__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

__device__ __forceinline__ uint4 ld16(const uint8_t* p, bool al16) {
    if (al16) return *reinterpret_cast<const uint4*>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
    return make_uint4(q[0], q[1], q[2], q[3]);
}

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

__device__ __forceinline__ uint8_t mv_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float mv_from_e4m3(uint32_t b) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(__half(h));
}

// Two E2M1 codes in one byte: `lo` in bits 0-3, `hi` in bits 4-7 (RNE, saturating).
__device__ __forceinline__ uint32_t mv_e2m1x2(float lo, float hi) {
    uint32_t r;
    asm("{\n.reg .b8 b;\ncvt.rn.satfinite.e2m1x2.f32 b, %1, %2;\ncvt.u32.u8 %0, b;\n}" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

// NVFP4 scale of a 16-group with maximum magnitude `amax` under `divisor`, and a code pair:
// velox_core::quant::quantize_activations (ActQuant::Nvfp4) in the same f32 operations.
__device__ __forceinline__ uint8_t mv_a4_scale(float amax, float divisor) {
    return mv_e4m3(__fdiv_rn(__fmul_rn(divisor, amax), 6.0f));
}
__device__ __forceinline__ uint32_t mv_a4_pair(float a, float b, float divisor, float ds) {
    return mv_e2m1x2(__fdiv_rn(__fmul_rn(a, divisor), ds), __fdiv_rn(__fmul_rn(b, divisor), ds));
}

__device__ __forceinline__ void mma_fp4(float (&c)[4], const uint4& a, uint32_t b0, uint32_t b1, uint32_t sfa,
                                        uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

// ---- A4: diagonal block-scaled FP4 MMAs ---------------------------------------------------------

// Two weight rows (ra of a, rb of b) for the diagonal MMA, C k64-chunks of 8 segments: lane quad
// g = lane / 4 holds segment i * 8 + g of both rows (A rows g and g + 8), and the A scale lanes
// (4 g for row g, 4 g + 1 for row g + 8) hold that segment's four E4M3 scales.
template <int C>
struct Fp4Pair {
    uint4 codes[C];
    uint32_t scales[C];

    __device__ __forceinline__ void load(const MvMat& a, int ra, const MvMat& b, int rb, int K, int lane) {
        const uint8_t* pa = a.codes + static_cast<long long>(ra) * (K / 2) + (lane % 4) * 4;
        const uint8_t* pb = b.codes + static_cast<long long>(rb) * (K / 2) + (lane % 4) * 4;
#pragma unroll
        for (int i = 0; i < C; ++i) {
            const int seg = i * 8 + lane / 4;
            codes[i] = make_uint4(ld32(pa + seg * 32), ld32(pb + seg * 32), ld32(pa + seg * 32 + 16), ld32(pb + seg * 32 + 16));
            scales[i] = (lane & 1) ? ld32(b.scales + mv_sb(rb, seg * 4, K)) : ld32(a.scales + mv_sb(ra, seg * 4, K));
        }
    }

    // (row a, row b) . activation (codes [K / 2], scales [K / 16]), unscaled by the divisors;
    // valid in lane 0 (every diagonal lane).
    __device__ __forceinline__ float2 dot(const uint8_t* xc, const uint8_t* xs, int lane) const {
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int g = lane / 4;
#pragma unroll
        for (int i = 0; i < C; ++i) {
            const int seg = i * 8 + g;
            const uint8_t* b = xc + seg * 32 + (lane % 4) * 4;
            mma_fp4(c, codes[i], ld32(b), ld32(b + 16), scales[i], ld32(xs + seg * 4));
        }
        // C[g][g] sits in lane 4 g + g / 2, element g % 2: lanes 0, 4, 9, 13, 18, 22, 27, 31, a set
        // closed under xor with 4, 9 and 18.
        float lo = (g & 1) ? c[1] : c[0], hi = (g & 1) ? c[3] : c[2];
        lo += __shfl_xor_sync(0xffffffffu, lo, 4);
        hi += __shfl_xor_sync(0xffffffffu, hi, 4);
        lo += __shfl_xor_sync(0xffffffffu, lo, 9);
        hi += __shfl_xor_sync(0xffffffffu, hi, 9);
        lo += __shfl_xor_sync(0xffffffffu, lo, 18);
        hi += __shfl_xor_sync(0xffffffffu, hi, 18);
        return make_float2(lo, hi);
    }
};

// v / (input divisor * weight divisor), as NInfer's rescale: one reciprocal when it is finite.
__device__ __forceinline__ float mv_rescale(float v, float factor, float wdiv, float idiv) {
    return isfinite(factor) && factor != 0.0f ? v * factor : static_cast<float>(static_cast<double>(v) / wdiv / idiv);
}

// ---- Exact: f32 activations -----------------------------------------------------------------------

// Four E2M1 codes (code i in bits 4i..4i+3) -> bf16 pairs (codes 0,1) and (2,3), exact.
__device__ __forceinline__ void mv_e2m1x4_bf16(uint32_t c, uint32_t& p01, uint32_t& p23) {
    const uint32_t sel = c & 0x7777;
    const uint32_t hi = __byte_perm(0x3F3F3F00u, 0x40404040u, sel);
    const uint32_t lo = __byte_perm(0xC0800000u, 0xC0804000u, sel);
    p01 = __byte_perm(lo, hi, 0x5140) | ((c & 0x8u) << 12) | ((c & 0x80u) << 24);
    p23 = __byte_perm(lo, hi, 0x7362) | ((c & 0x800u) << 4) | ((c & 0x8000u) << 16);
}

// s + sum_i code_i * x_i over 8 codes (code i in bits 4i..) and x0 = x[0..3], x1 = x[4..7].
__device__ __forceinline__ float mv_dot8(uint32_t w, const float4& x0, const float4& x1, float s) {
    uint32_t a, b, c, e;
    mv_e2m1x4_bf16(w & 0xffff, a, b);
    mv_e2m1x4_bf16(w >> 16, c, e);
    s = fmaf(__uint_as_float(a << 16), x0.x, s);
    s = fmaf(__uint_as_float(a & 0xffff0000u), x0.y, s);
    s = fmaf(__uint_as_float(b << 16), x0.z, s);
    s = fmaf(__uint_as_float(b & 0xffff0000u), x0.w, s);
    s = fmaf(__uint_as_float(c << 16), x1.x, s);
    s = fmaf(__uint_as_float(c & 0xffff0000u), x1.y, s);
    s = fmaf(__uint_as_float(e << 16), x1.z, s);
    return fmaf(__uint_as_float(e & 0xffff0000u), x1.w, s);
}

// 32 values (two 16-groups) of one row: codes, and the two scales in the low 16 bits.
struct F32Chunk {
    uint4 codes;
    uint32_t scales;
};

__device__ __forceinline__ F32Chunk f32_chunk(const MvMat& m, int row, int c, int K) {
    F32Chunk r;
    r.codes = ld16(m.codes + static_cast<long long>(row) * (K / 2) + c * 16, m.al16);
    r.scales = *reinterpret_cast<const uint16_t*>(m.scales + mv_sb(row, 2 * c, K));  // groups 2c, 2c + 1
    return r;
}

// acc[r] += w[r] . x over the 32 values of each row's chunk, x (f32, 32 values) at xp; one
// 16-group of x is live at a time.
template <int NR>
__device__ __forceinline__ void f32_dots(const F32Chunk* w, const float* xp, float* acc) {
#pragma unroll
    for (int gq = 0; gq < 2; ++gq) {
        float4 xv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) xv[q] = __ldg(reinterpret_cast<const float4*>(xp) + gq * 4 + q);
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            uint32_t w0 = gq ? w[r].codes.z : w[r].codes.x, w1 = gq ? w[r].codes.w : w[r].codes.y;
            // Opaque per call: keeps the code expansion inside the token loop instead of hoisting
            // every expanded weight into registers (which spills).
            asm volatile("" : "+r"(w0), "+r"(w1));
            const float s = mv_dot8(w1, xv[2], xv[3], mv_dot8(w0, xv[0], xv[1], 0.0f));
            acc[r] = fmaf(s, mv_from_e4m3((w[r].scales >> (8 * gq)) & 0xff), acc[r]);
        }
    }
}

__device__ __forceinline__ float mv_silu_mul(float g, float u) { return g / (1.0f + __expf(-g)) * u; }

// ---- Kernels ----------------------------------------------------------------------------------------

// Routing from logits inside the route kernel (moe_route folded in): logits [rows, row_len], the
// first `experts` columns ranked; ids (u32 bits in f32 slots) and wts [rows, k] are written as
// moe_route writes them.
struct MvRouteIn {
    const float* logits;
    int row_len;
    float* ids;
    float* wts;
    float* counts;  // nullable: selections per expert += 1 per routed pair (moe_route's counts)
    int phase;      // 0: the whole op; 1: up to the SwiGLU product; 2: the down kernels, after a call of 1
    const float* live;  // nullable: [rows], a row at 0 routes nothing (ids ~0, weights 0, not counted)
};
constexpr int kMvRoutePer = 16;  // logits per lane: experts <= 16 * 32
constexpr int kMvRouteMaxK = 32;

// Top-k of one logits row by one warp, then lane 0 writes ids / wts: portable_qwen4.cu's
// moe_route_kernel<16> operation for operation (k rounds of a register scan and a warp argmax, ties
// to the lower id, NaN below every number; weights expf(v_j - v_0) / sum in slot order), so ids
// and weights are bit-identical to it. sel (shared) receives the ids for the compaction.
__device__ __forceinline__ void mv_topk_row(const float* __restrict__ row, int experts, int k, int lane,
                                            float* ids, float* wts, unsigned* sel_out, float* counts) {
    float v[kMvRoutePer];
#pragma unroll
    for (int i = 0; i < kMvRoutePer; ++i) {
        const int e = lane + i * VELOX_WARP;
        const float x = e < experts ? row[e] : -INFINITY;
        v[i] = x != x ? -INFINITY : x;
    }
    unsigned taken = 0;
#pragma unroll
    for (int i = 0; i < kMvRoutePer; ++i)
        if (lane + i * VELOX_WARP >= experts) taken |= 1u << i;
    int sel[kMvRouteMaxK];
    float val[kMvRouteMaxK];
    for (int j = 0; j < k; ++j) {
        float best = -INFINITY;
        int best_i = -1;
#pragma unroll
        for (int i = 0; i < kMvRoutePer; ++i)
            if (!(taken >> i & 1u) && (best_i < 0 || v[i] > best)) best = v[i], best_i = i;
        int best_id = best_i < 0 ? 0x7fffffff : lane + best_i * VELOX_WARP;
        for (int o = VELOX_WARP / 2; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, best_id, o);
            if (ob > best || (ob == best && oi < best_id)) best = ob, best_id = oi;
        }
        sel[j] = best_id;
        val[j] = best;
        if (best_id % VELOX_WARP == lane) taken |= 1u << (best_id / VELOX_WARP);
    }
    if (lane != 0) return;
    float sum = 0.0f;
    for (int j = 0; j < k; ++j) sum += expf(val[j] - val[0]);
    for (int j = 0; j < k; ++j) {
        ids[j] = __uint_as_float(static_cast<unsigned>(sel[j]));
        wts[j] = expf(val[j] - val[0]) / sum;
        sel_out[j] = static_cast<unsigned>(sel[j]);
        if (counts != nullptr) atomicAdd(counts + sel[j], 1.0f);
    }
}

// Block 0: groups[i] for the routed experts in ascending id order, *count of them. Pairs whose id
// is not an expert are skipped (as the portable kernel does). Ids of one row must be distinct
// (moe_route's top-k are). ROUTE: block 0 first ranks the logits (rt), warp w taking rows w, w + 8,
// ..., and compacts the ids it chose. Blocks 1..: under A4, x quantized to codes [rows, H / 2] and
// scales [rows, H / 16], one thread per 16-group. map non-null: count[2] = the routed experts without a slot.
template <bool A4, bool ROUTE, int TH>
__global__ void __launch_bounds__(TH)
    mv_route_kernel(const float* ids, int pairs, int k, int experts, MvGroup* __restrict__ groups,
                    int* __restrict__ count, const float* x, int rows, int H, float divisor,
                    uint8_t* __restrict__ xc, uint8_t* __restrict__ xs, MvRouteIn rt, const float* __restrict__ map) {
    pdl_trigger();
    pdl_wait();
    if (A4 && blockIdx.x > 0) {
        const int gpr = H / 16, g = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
        if (g >= rows * gpr) return;
        const int row = g / gpr, grp = g % gpr;
        const float4* src = reinterpret_cast<const float4*>(x + static_cast<long long>(row) * H + grp * 16);
        float v[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 t = src[q];
            v[4 * q] = t.x, v[4 * q + 1] = t.y, v[4 * q + 2] = t.z, v[4 * q + 3] = t.w;
        }
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
        const uint8_t s = mv_a4_scale(amax, divisor);
        uint32_t w[2] = {0, 0};
        if (s != 0) {
            const float ds = mv_from_e4m3(s);
#pragma unroll
            for (int i = 0; i < 16; i += 2) w[i / 8] |= mv_a4_pair(v[i], v[i + 1], divisor, ds) << (8 * ((i / 2) % 4));
        }
        *reinterpret_cast<uint2*>(xc + static_cast<long long>(row) * (H / 2) + grp * 8) = make_uint2(w[0], w[1]);
        xs[static_cast<long long>(row) * (H / 16) + grp] = s;
        return;
    }
    if (blockIdx.x > 0) return;
    extern __shared__ unsigned mv_smem[];
    unsigned* mask = mv_smem;                                // [experts] token bitmasks
    int* index = reinterpret_cast<int*>(mv_smem + experts);  // [experts] list position
    __shared__ int wsum[TH / VELOX_WARP];
    __shared__ unsigned chosen[ROUTE ? kMvMaxRows * kMvRouteMaxK : 1];
    const auto id_at = [&](int p) -> unsigned { return ROUTE ? chosen[p] : __float_as_uint(ids[p]); };
    if constexpr (ROUTE) {
        const int lane = threadIdx.x % VELOX_WARP;
        for (int r = threadIdx.x / VELOX_WARP; r < rows; r += TH / VELOX_WARP) {
            if (rt.live != nullptr && rt.live[r] == 0.0f) {
                if (lane < k) {
                    rt.ids[static_cast<long long>(r) * k + lane] = __uint_as_float(~0u);
                    rt.wts[static_cast<long long>(r) * k + lane] = 0.0f;
                    chosen[r * k + lane] = ~0u;
                }
                continue;
            }
            mv_topk_row(rt.logits + static_cast<long long>(r) * rt.row_len, experts, k, lane,
                        rt.ids + static_cast<long long>(r) * k, rt.wts + static_cast<long long>(r) * k, chosen + r * k, rt.counts);
        }
    }
    for (int e = threadIdx.x; e < experts; e += blockDim.x) mask[e] = 0;
    if (threadIdx.x == 0) count[2] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const unsigned e = id_at(p);
        if (e < static_cast<unsigned>(experts)) atomicOr(mask + e, 1u << (p / k));
    }
    __syncthreads();
    // Thread t takes a contiguous run of experts; a block scan of the run counts orders the list.
    const int per = (experts + blockDim.x - 1) / blockDim.x, e0 = threadIdx.x * per;
    int n = 0;
    for (int i = 0; i < per && e0 + i < experts; ++i) n += mask[e0 + i] != 0;
    const int lane = threadIdx.x % VELOX_WARP, warp = threadIdx.x / VELOX_WARP;
    int incl = n;
#pragma unroll
    for (int o = 1; o < VELOX_WARP; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += v;
    }
    if (lane == VELOX_WARP - 1) wsum[warp] = incl;
    __syncthreads();
    int base = 0;
    for (int w = 0; w < warp; ++w) base += wsum[w];
    int at = base + incl - n;
    for (int i = 0; i < per && e0 + i < experts; ++i) {
        const unsigned m = mask[e0 + i];
        if (m) {
            index[e0 + i] = at;
            groups[at].expert = e0 + i;
            groups[at].tokens = m;
            groups[at].stage = -1;
            if (map != nullptr && static_cast<int>(__float_as_uint(__ldg(map + e0 + i))) < 0) atomicAdd(count + 2, 1);
            ++at;
        }
    }
    if (threadIdx.x == blockDim.x - 1) count[0] = at, count[1] = 0;  // count[1]: next tile of mv_gate_kernel
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const unsigned e = id_at(p);
        if (e < static_cast<unsigned>(experts)) groups[index[e]].slot[p / k] = static_cast<uint8_t>(p % k);
    }
}

// Routed experts one call stages at most (larger misses read system RAM in place).
constexpr int kMvStageMax = 64;
constexpr int kMvStageUnroll = 4;  // 16-byte loads in flight per thread

// Between route and gate when the bank has experts in system RAM: copies the routed experts
// without a slot (the first `cap`) into d.stage and points their groups there. The gate and down
// kernels read a missing expert in small scattered pieces, latency-bound over PCIe (measured
// ~195 us per 1.69 MiB record at verify widths); one grid of wide unrolled loads streams it at
// the link's rate first (~65 us). Every block recomputes the miss list (at most a few hundred
// groups), so the copy needs no second launch; block 0 writes the groups' stage indices.
__global__ void __launch_bounds__(kMvThreads)
    mv_stage_kernel(MvDesc d, MvGroup* __restrict__ groups, const int* __restrict__ count, int cap) {
    pdl_trigger();
    pdl_wait();
    if (count[2] == 0) return;  // every routed expert has a slot (the route kernel's count)
    __shared__ int list[kMvStageMax];
    __shared__ int nmiss;
    const int lane = threadIdx.x % VELOX_WARP;
    if (threadIdx.x < VELOX_WARP) {
        const int n = *count;
        int m = 0;
        for (int g0 = 0; g0 < n; g0 += VELOX_WARP) {
            const int g = g0 + lane;
            const int e = g < n ? groups[g].expert : 0;
            const bool miss = g < n && static_cast<int>(__float_as_uint(__ldg(d.map + e))) < 0;
            const unsigned ballot = __ballot_sync(0xffffffffu, miss);
            const int at = m + __popc(ballot & ((1u << lane) - 1));
            int st = -1;
            if (miss && at < cap) {
                st = at;
                list[at] = e;
            }
            if (blockIdx.x == 0 && g < n) groups[g].stage = st;
            m += __popc(ballot);
        }
        if (lane == 0) nmiss = m < cap ? m : cap;
    }
    __syncthreads();
    const long long words = d.record_bytes / 16;
    const long long total = nmiss * words;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    const uint4* src = reinterpret_cast<const uint4*>(d.records);
    uint4* dst = reinterpret_cast<uint4*>(const_cast<uint8_t*>(d.stage));
    for (long long base = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; base < total;
         base += stride * kMvStageUnroll) {
        uint4 v[kMvStageUnroll];
#pragma unroll
        for (int u = 0; u < kMvStageUnroll; ++u) {
            const long long i = base + u * stride;
            if (i < total) v[u] = src[static_cast<long long>(list[i / words]) * words + i % words];
        }
#pragma unroll
        for (int u = 0; u < kMvStageUnroll; ++u) {
            const long long i = base + u * stride;
            if (i < total) dst[i] = v[u];
        }
    }
}

// Gate and up of tiles (routed expert, rows first .. first + 15): warp w owns rows first + w and
// first + 8 + w of both matrices. Exact: h[pair][row] = silu(g) * u, f32. A4: the tile's 16
// products of each routed token become one NVFP4 group of the product (codes hc [pairs, W / 2],
// scales hs [pairs, W / 16], divisor dn).
template <bool A4, int CH>
__global__ void __launch_bounds__(kMvThreads, 2)
    mv_gate_kernel(MvDesc d, const MvGroup* __restrict__ groups, const int* __restrict__ count, int* __restrict__ next, int k,
                   const float* __restrict__ x, const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xs, float gu,
                   float dn, float* __restrict__ h, uint8_t* __restrict__ hc, uint8_t* __restrict__ hs) {
    constexpr int H = CH * 1024;
    const int W = d.width, tpe = W / 16;
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    __shared__ float vals[A4 ? kMvMaxRows : 1][16];
    // Wait before triggering: with the trigger first, a PDL-launched down kernel captured in a CUDA
    // graph read stale gate output (graph-only; direct launches were fine).
    pdl_wait();
    pdl_trigger();
    // The first tile is the block's own; each further one is the next nobody took (a tile's work
    // grows with its expert's tokens), asked for while the current one runs.
    const int tiles = *count * tpe;
    __shared__ int taken;
    for (int tile = blockIdx.x; tile < tiles;) {
        int ahead = threadIdx.x == 0 ? static_cast<int>(gridDim.x) + atomicAdd(next, 1) : 0;
        const MvGroup grp = groups[tile / tpe];
        const int first = (tile % tpe) * 16;
        const uint8_t* rec = mv_group_record(d, grp);
        const MvMat mg = mv_mat(rec + d.off[0], W, H), mu = mv_mat(rec + d.off[1], W, H);
        if constexpr (A4) {
            Fp4Pair<2 * CH> pr[2];
#pragma unroll
            for (int p = 0; p < 2; ++p) pr[p].load(mg, first + p * 8 + warp, mu, first + p * 8 + warp, H, lane);
            const float fg = 1.0f / (gu * mg.div), fu = 1.0f / (gu * mu.div);
            for (unsigned live = grp.tokens; live; live &= live - 1) {
                const int t = __ffs(live) - 1;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const float2 v = pr[p].dot(xc + static_cast<long long>(t) * (H / 2), xs + static_cast<long long>(t) * (H / 16), lane);
                    if (lane == 0)
                        vals[t][p * 8 + warp] =
                            mv_silu_mul(mv_rescale(v.x, fg, mg.div, gu), mv_rescale(v.y, fu, mu.div, gu));
                }
            }
            __syncthreads();
            // Thread (t, q): values 2q, 2q + 1 of token t; eight lanes share the group's maximum.
            const int t = threadIdx.x / 8, q = threadIdx.x % 8;
            const bool live = t < kMvMaxRows && ((grp.tokens >> t) & 1);
            const unsigned peers = __ballot_sync(0xffffffffu, live);
            if (live) {
                const float a = vals[t][2 * q], b = vals[t][2 * q + 1];
                float m = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) m = fmaxf(m, __shfl_xor_sync(peers, m, o, 8));
                const uint8_t s = mv_a4_scale(m, dn);
                const long long pa = static_cast<long long>(t) * k + grp.slot[t];
                hc[pa * (W / 2) + first / 2 + q] = s ? static_cast<uint8_t>(mv_a4_pair(a, b, dn, mv_from_e4m3(s))) : 0;
                if (q == 0) hs[pa * (W / 16) + first / 16] = s;
            }
            __syncthreads();
        } else {
            // w[i][r]: chunk i of rows (gate p0, up p0, gate p1, up p1).
            F32Chunk w[CH][4];
#pragma unroll
            for (int i = 0; i < CH; ++i)
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    w[i][r] = f32_chunk(r & 1 ? mu : mg, first + (r >> 1) * 8 + warp, lane + 32 * i, H);
            for (unsigned live = grp.tokens; live; live &= live - 1) {
                const int t = __ffs(live) - 1;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int i = 0; i < CH; ++i) f32_dots<4>(w[i], x + static_cast<long long>(t) * H + (lane + 32 * i) * 32, acc);
                const long long pa = static_cast<long long>(t) * k + grp.slot[t];
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const float gv = velox_warp_sum(acc[2 * p]) / mg.div, uv = velox_warp_sum(acc[2 * p + 1]) / mu.div;
                    if (lane == 0) h[pa * W + first + p * 8 + warp] = mv_silu_mul(gv, uv);
                }
            }
        }
        if (threadIdx.x == 0) taken = ahead;
        __syncthreads();
        tile = taken;
        __syncthreads();
    }
}

// A gated shared expert's down projection beside the routed experts (moe_experts_shared, NInfer's
// DecodeSharedDown in vector_down): FP8 E4M3 row-scaled [hidden, 512] rows row_begin.., the
// shared SwiGLU product mid [rows, 512] (f32, rounded to bf16 as linear rounds it), and the gate
// logit of token t at gate[goff + t * gstride].
struct MvShared {
    const uint8_t* w;
    long long parent_rows, row_begin;
    const float* mid;
    const float* gate;
    long long goff, gstride;
};
constexpr int kMvSharedK = 512;    // shared expert width the shared warps take (16 values per lane)
// Extra warps of a down block that run the shared rows, one row each (VELOX_MV_SHARED_WARPS 2 or 4
// for A/B). 8 measured faster than 2: mv_down 15.6 -> 13.6 us at 4 rows, 24.7 -> 22.2 us at 8 rows.
constexpr int kMvSharedWarps = 8;

__device__ __forceinline__ float mv_bf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// Shared warp sw (of kMvSharedWarps) of a down block: dense[t][r] = (bf16(mid_t) . down_row) *
// row scale for its R / kMvSharedWarps rows of the block's R, every token. The products bf16 x
// E4M3 are exact in f32; the sum is f32 (as the composed linear's MMA accumulates).
template <int R, int SW>
__device__ __forceinline__ void mv_shared_rows(const MvShared& sh, int first, int rows, int sw, int lane,
                                               float (*dense)[R]) {
    const long long scale_plane = mv_align256(sh.parent_rows * kMvSharedK);
#pragma unroll
    for (int q = 0; q < R / SW; ++q) {
        const int r = sw * (R / SW) + q;
        const long long prow = sh.row_begin + first + r;
        const uint4 c = *reinterpret_cast<const uint4*>(sh.w + prow * kMvSharedK + lane * 16);
        float wf[16];
        const uint32_t words[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) wf[4 * i + j] = mv_from_e4m3((words[i] >> (8 * j)) & 0xffu);
        const unsigned short sb = *reinterpret_cast<const unsigned short*>(sh.w + scale_plane + 2 * prow);
        const float scale = __uint_as_float(static_cast<uint32_t>(sb) << 16);
        for (int t = 0; t < rows; ++t) {
            const float4* mp =
                reinterpret_cast<const float4*>(sh.mid + static_cast<long long>(t) * kMvSharedK + lane * 16);
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 m = __ldg(mp + i);
                s = fmaf(mv_bf16(m.x), wf[4 * i], s);
                s = fmaf(mv_bf16(m.y), wf[4 * i + 1], s);
                s = fmaf(mv_bf16(m.z), wf[4 * i + 2], s);
                s = fmaf(mv_bf16(m.w), wf[4 * i + 3], s);
            }
            s = velox_warp_sum(s);
            if (lane == 0) dense[t][r] = s * scale;
        }
    }
}

__device__ __forceinline__ void mv_mma_bf16(float (&c)[4], uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(0), "r"(a2), "r"(0), "r"(b0), "r"(b1));
}

// Two E4M3 bytes as a bf16 pair (exact).
__device__ __forceinline__ uint32_t mv_bf16x2(uint32_t two) {
    return (__float_as_uint(mv_from_e4m3(two & 0xffu)) >> 16) | (__float_as_uint(mv_from_e4m3((two >> 8) & 0xffu)) & 0xffff0000u);
}

// mv_shared_rows for 8 rows on tensor cores: warp sw (of 8) takes 64 columns of every row, for
// every token; psh[sw][t][r] are its partial sums, which the caller adds in warp order and scales.
// Same operands (E4M3 weights, bf16 activations) and exact products; only the order of the f32 sum
// differs. A fragment holds K 16 q + 4 i + 0..3 of the 64: the order inside a product is free.
__device__ __forceinline__ void mv_shared_mma(const MvShared& sh, int first, int rows, int sw, int lane,
                                              float (*psh)[kMvMaxRows][8]) {
    const int g = lane / 4, q = lane % 4, k0 = sw * 64 + 16 * q;
    const uint4 w = *reinterpret_cast<const uint4*>(sh.w + (sh.row_begin + first + g) * kMvSharedK + k0);
    const uint32_t words[4] = {w.x, w.y, w.z, w.w};
    uint32_t a0[4], a2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) a0[i] = mv_bf16x2(words[i]), a2[i] = mv_bf16x2(words[i] >> 16);
    for (int t0 = 0; t0 < rows; t0 += 8) {
        const int t = t0 + g < rows ? t0 + g : t0;  // a missing token repeats one; its column is dropped
        const float4* mp = reinterpret_cast<const float4*>(sh.mid + static_cast<long long>(t) * kMvSharedK + k0);
        float4 m[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) m[i] = __ldg(mp + i);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(m[i].x, m[i].y), b1 = __floats2bfloat162_rn(m[i].z, m[i].w);
            mv_mma_bf16(acc, a0[i], a2[i], *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
        }
        if (t0 + 2 * q < rows) psh[sw][t0 + 2 * q][g] = acc[0];
        if (t0 + 2 * q + 1 < rows) psh[sw][t0 + 2 * q + 1][g] = acc[1];
    }
}

__device__ __forceinline__ float mv_shared_scale(const MvShared& sh, int row) {
    const long long plane = mv_align256(sh.parent_rows * kMvSharedK);
    return __uint_as_float(static_cast<uint32_t>(
                               *reinterpret_cast<const unsigned short*>(sh.w + plane + 2 * (sh.row_begin + row))) << 16);
}

// Down of output rows first .. first + R - 1 (R = kMvDownRows): every warp takes the next routed
// expert when it is done with one (they differ widely in tokens; part's order does not depend on
// who computes it); part[pair][r] = weight * (down_r . h[pair]); y[t][r] = sum over j of part[t k + j][r]
// in route order. Exact: half-warp per row (rows first + 2 q + lane / 16). A4: diagonal MMAs over
// row pairs (first + 2 q, first + 2 q + 1). SH: kMvSharedWarps more warps run the shared expert's
// down rows first, and the epilogue writes y = routed + sigmoid(gate) * shared (the product,
// then the sum, each rounded, as sigmoid_scale_rows_add forms them).
template <bool A4, int CD, bool SH, int SW, int R, int RW, int MINB>
__global__ void __launch_bounds__((RW + (SH ? SW : 0)) * VELOX_WARP, MINB)
    mv_down_kernel(MvDesc d, const MvGroup* __restrict__ groups, const int* __restrict__ count, int rows, int k,
                   const float* __restrict__ wts, float dn, const float* __restrict__ h, const uint8_t* __restrict__ hc,
                   const uint8_t* __restrict__ hs, float* __restrict__ y, MvShared sh) {
    constexpr int W = CD * 512;
    constexpr int kRouted = RW;
    extern __shared__ float part[];  // [rows * k][R]
    constexpr bool MMA = SH && SW == 8 && R == 8;
    __shared__ float dense[SH && !MMA ? kMvMaxRows : 1][R];
    __shared__ float psh[MMA ? 8 : 1][kMvMaxRows][8];
    __shared__ float rscale[R];
    __shared__ int next;
    const int H = d.hidden, first = blockIdx.x * R;
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    for (int i = threadIdx.x; i < rows * k * R; i += blockDim.x) part[i] = 0.0f;
    if (threadIdx.x == 0) next = 0;
    __syncthreads();
    pdl_wait();
    if constexpr (SH) {
        if constexpr (MMA) {
            if (threadIdx.x < R) rscale[threadIdx.x] = mv_shared_scale(sh, first + threadIdx.x);
            if (warp >= kRouted) mv_shared_mma(sh, first, rows, warp - kRouted, lane, psh);
        } else {
            if (warp >= kRouted) mv_shared_rows<R, SW>(sh, first, rows, warp - kRouted, lane, dense);
        }
    }
    const int n = *count;
    while (true) {
        int gi = lane == 0 ? atomicAdd(&next, 1) : 0;
        gi = __shfl_sync(0xffffffffu, gi, 0);
        if (gi >= n) break;
        const MvGroup grp = groups[gi];
        const MvMat m = mv_mat(mv_group_record(d, grp) + d.off[2], H, W);
        if constexpr (A4) {
            Fp4Pair<CD> pr[R / 2];
#pragma unroll
            for (int q = 0; q < R / 2; ++q) pr[q].load(m, first + 2 * q, m, first + 2 * q + 1, W, lane);
            for (unsigned live = grp.tokens; live; live &= live - 1) {
                const int t = __ffs(live) - 1;
                const long long pa = static_cast<long long>(t) * k + grp.slot[t];
                const float coef = __ldg(wts + pa), factor = coef / (m.div * dn);
#pragma unroll
                for (int q = 0; q < R / 2; ++q) {
                    const float2 v = pr[q].dot(hc + pa * (W / 2), hs + pa * (W / 16), lane);
                    if (lane == 0) {
                        // NInfer's rescale with the routing weight folded into the factor.
                        const bool ok = isfinite(factor) && (factor != 0.0f || coef == 0.0f);
                        part[pa * R + 2 * q] = ok ? v.x * factor : static_cast<float>(static_cast<double>(v.x) * coef / m.div / dn);
                        part[pa * R + 2 * q + 1] = ok ? v.y * factor : static_cast<float>(static_cast<double>(v.y) * coef / m.div / dn);
                    }
                }
            }
        } else {
            F32Chunk w[CD][R / 2];
#pragma unroll
            for (int i = 0; i < CD; ++i)
#pragma unroll
                for (int q = 0; q < R / 2; ++q) w[i][q] = f32_chunk(m, first + 2 * q + lane / 16, lane % 16 + 16 * i, W);
            for (unsigned live = grp.tokens; live; live &= live - 1) {
                const int t = __ffs(live) - 1;
                const long long pa = static_cast<long long>(t) * k + grp.slot[t];
                float acc[R / 2];
#pragma unroll
                for (int q = 0; q < R / 2; ++q) acc[q] = 0.0f;
#pragma unroll
                for (int i = 0; i < CD; ++i) f32_dots<R / 2>(w[i], h + pa * W + (lane % 16 + 16 * i) * 32, acc);
                const float coef = __ldg(wts + pa);
#pragma unroll
                for (int q = 0; q < R / 2; ++q) {
                    float v = acc[q];
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                    if (lane % 16 == 0) part[pa * R + 2 * q + lane / 16] = v / m.div * coef;
                }
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < rows * R; i += blockDim.x) {
        const int t = i / R, r = i % R;
        float v = 0.0f;
        for (int j = 0; j < k; ++j) v += part[(t * k + j) * R + r];
        if constexpr (SH) {
            const float g = sh.gate[sh.goff + static_cast<long long>(t) * sh.gstride];
            float shared = 0.0f;
            if constexpr (MMA) {
#pragma unroll
                for (int w = 0; w < 8; ++w) shared += psh[w][t][r];
                shared *= rscale[r];
            } else {
                shared = dense[t][r];
            }
            v = __fadd_rn(v, __fmul_rn(shared, 1.0f / (1.0f + expf(-g))));
        }
        y[static_cast<long long>(t) * H + first + r] = v;
    }
}

// ---- Grouped A4 tiles through shared memory (NInfer's nvfp4_grouped_mma, reimplemented) -----------
//
// One small block (4 warps) per tile of 128 weight rows of one routed expert: its codes stream in
// K steps of 256 through a two-stage cp.async pipeline (16 bytes per thread and request, where the
// register loads above ask for 4), then full block-scaled FP4 MMAs against every token of the
// expert. Fragments, scales and rounding are those of Fp4Pair and mv_gate_kernel; only the order
// of the f32 K sum differs.
constexpr int kMtThreads = 128;
constexpr int kMtK = 256;  // K columns per stage

template <int TN>
struct MtTile {
    uint8_t w[2][128][kMtK / 2];
    uint8_t x[2][TN][kMtK / 2];
    uint32_t ws[2][128 * kMtK / 64];
    uint32_t xs[2][TN * kMtK / 64];
};

__device__ __forceinline__ uint32_t mt_smem(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint64_t mt_stream_policy() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ void mt_cp16_stream(void* dst, const void* src, uint64_t policy) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 16, %2;\n" ::"r"(mt_smem(dst)), "l"(src),
                 "l"(policy));
}
__device__ __forceinline__ void mt_cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(mt_smem(dst)), "l"(src));
}
__device__ __forceinline__ void mt_cp8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(mt_smem(dst)), "l"(src));
}
// 16-byte columns of a 128-byte shared row, swizzled so eight rows hit different banks.
__device__ __forceinline__ int mt_swz(int row, int col) { return col ^ ((row & 7) << 4); }

// K stage kt of a tile, its weights: rows of `a` (row0 .. + 128), or with GATE 64 rows of `a` then 64 of `b`.
template <int TN, bool GATE>
__device__ __forceinline__ void mt_stage_weights(MtTile<TN>& tile, int st, int kt, int row0, const MvMat& a, const MvMat& b,
                                                 int K, uint64_t policy) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int u = 0; u < 128 * 8 / kMtThreads; ++u) {
        const int task = tid + u * kMtThreads, row = task / 8, seg = task % 8;
        const uint8_t* codes = GATE && row >= 64 ? b.codes : a.codes;
        const int wr = row0 + (GATE ? row % 64 : row);
        mt_cp16_stream(&tile.w[st][row][mt_swz(row, seg * 16)],
                       codes + static_cast<long long>(wr) * (K / 2) + kt * (kMtK / 2) + seg * 16, policy);
    }
    // Scales: word (r % 32) * 4 + r / 32 of a K64 group's 512 bytes holds row r's four.
    if constexpr (GATE) {
        for (int task = tid; task < 4 * 64; task += kMtThreads) {
            const int sub = task % 32, part = (task / 32) % 2, g = task / 64;
            mt_cp8(&tile.ws[st][g * 128 + sub * 4 + part * 2],
                   (part ? b.scales : a.scales) + mv_sb(row0 + sub, kt * 16 + g * 4, K));
        }
    } else {
        const int sub = tid % 32, g = tid / 32;
        mt_cp16(&tile.ws[st][g * 128 + sub * 4], a.scales + mv_sb(row0 + sub, kt * 16 + g * 4, K));
    }
}

// Its activations, rows src[0 .. n), ending the stage's group of copies.
template <int TN>
__device__ __forceinline__ void mt_stage_rows(MtTile<TN>& tile, int st, int kt, int K, const uint8_t* xc,
                                              const uint8_t* xs, const int* src, int n) {
    const int tid = threadIdx.x;
    for (int task = tid; task < n * 8; task += kMtThreads) {
        const int col = task / 8, seg = task % 8;
        mt_cp16(&tile.x[st][col][mt_swz(col, seg * 16)],
                xc + static_cast<long long>(src[col]) * (K / 2) + kt * (kMtK / 2) + seg * 16);
    }
    for (int task = tid; task < n * 2; task += kMtThreads) {
        const int col = task / 2, part = task % 2;
        mt_cp8(&tile.xs[st][col * 4 + part * 2], xs + static_cast<long long>(src[col]) * (K / 16) + kt * 16 + part * 8);
    }
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int TN, bool GATE>
__device__ __forceinline__ void mt_stage(MtTile<TN>& tile, int st, int kt, int row0, const MvMat& a, const MvMat& b, int K,
                                         const uint8_t* xc, const uint8_t* xs, const int* src, int n, uint64_t policy) {
    mt_stage_weights<TN, GATE>(tile, st, kt, row0, a, b, K, policy);
    mt_stage_rows(tile, st, kt, K, xc, xs, src, n);
}

// Waits for the kernel before this one between the first two stages' weights and their activations.
// acc[m][n]: rows warp * 16 (+ 64 for m = 1) with GATE, warp * 32 + m * 16 otherwise; columns 8 n ...
template <int TN, bool GATE>
__device__ __forceinline__ void mt_contract(MtTile<TN>& tile, int row0, const MvMat& a, const MvMat& b, int K,
                                            const uint8_t* xc, const uint8_t* xs, const int* src, int n,
                                            float (&acc)[2][TN / 8][4]) {
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP, steps = K / kMtK;
    const uint64_t policy = mt_stream_policy();
    mt_stage_weights<TN, GATE>(tile, 0, 0, row0, a, b, K, policy);
    if (steps > 1) mt_stage_weights<TN, GATE>(tile, 1, 1, row0, a, b, K, policy);
    asm volatile("cp.async.commit_group;\n" ::);
    pdl_wait();
    pdl_trigger();
    mt_stage_rows(tile, 0, 0, K, xc, xs, src, n);
    if (steps > 1) mt_stage_rows(tile, 1, 1, K, xc, xs, src, n);
    else asm volatile("cp.async.commit_group;\n" ::);
#pragma unroll 1
    for (int kt = 0; kt < steps; ++kt) {
        const int st = kt % 2;
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
#pragma unroll
        for (int ki = 0; ki < kMtK / 64; ++ki) {
            uint4 af[2];
            uint32_t as[2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int base = GATE ? warp * 16 + m * 64 : warp * 32 + m * 16;
                const int r = base + lane % 16, sr = base + (lane & 1) * 8 + lane / 4;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(af[m].x), "=r"(af[m].y), "=r"(af[m].z), "=r"(af[m].w)
                             : "r"(mt_smem(&tile.w[st][r][mt_swz(r, ki * 32 + (lane / 16) * 16)])));
                as[m] = tile.ws[st][ki * 128 + (sr % 32) * 4 + sr / 32];
            }
#pragma unroll
            for (int c = 0; c < TN / 8; ++c) {
                if (c * 8 >= n) continue;
                const int col = c * 8 + lane % 8;
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1)
                             : "r"(mt_smem(&tile.x[st][col][mt_swz(col, ki * 32 + ((lane / 8) % 2) * 16)])));
                const uint32_t bs = tile.xs[st][(c * 8 + lane / 4) * 4 + ki];
#pragma unroll
                for (int m = 0; m < 2; ++m) mma_fp4(acc[m][c], af[m], b0, b1, as[m], bs);
            }
        }
        __syncthreads();
        if (kt + 2 < steps) mt_stage<TN, GATE>(tile, st, kt + 2, row0, a, b, K, xc, xs, src, n, policy);
        else asm volatile("cp.async.commit_group;\n" ::);
    }
}

// mv_gate_kernel's A4 product over tiles (routed expert, rows 64 i ..).
template <int TN>
__global__ void __launch_bounds__(kMtThreads, 2)
    mt_gate_kernel(MvDesc d, const MvGroup* groups, const int* count, int k, const uint8_t* xc, const uint8_t* xs, float gu,
                   float dn, uint8_t* hc, uint8_t* hs) {
    __shared__ __align__(16) MtTile<TN> tile;
    __shared__ int src[TN];
    pdl_wait();
    pdl_trigger();
    const int W = d.width, H = d.hidden, tpe = W / 64, tiles = *count * tpe;
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
        const MvGroup grp = groups[t / tpe];
        const int row0 = (t % tpe) * 64, n = __popc(grp.tokens), first = row0 + warp * 16;
        const uint8_t* rec = mv_group_record(d, grp);
        const MvMat mg = mv_mat(rec + d.off[0], W, H), mu = mv_mat(rec + d.off[1], W, H);
        if (threadIdx.x < kMvMaxRows && ((grp.tokens >> threadIdx.x) & 1))
            src[__popc(grp.tokens & ((1u << threadIdx.x) - 1))] = threadIdx.x;
        __syncthreads();
        float acc[2][TN / 8][4] = {};
        mt_contract<TN, true>(tile, row0, mg, mu, H, xc, xs, src, n, acc);
        const float fg = 1.0f / (gu * mg.div), fu = 1.0f / (gu * mu.div);
#pragma unroll
        for (int c = 0; c < TN / 8; ++c) {
            if (c * 8 >= n) continue;
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                const int col = c * 8 + (lane % 4) * 2 + z;
                const float a = mv_silu_mul(mv_rescale(acc[0][c][z], fg, mg.div, gu), mv_rescale(acc[1][c][z], fu, mu.div, gu));
                const float b = mv_silu_mul(mv_rescale(acc[0][c][2 + z], fg, mg.div, gu),
                                            mv_rescale(acc[1][c][2 + z], fu, mu.div, gu));
                float m = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
                const uint8_t s = mv_a4_scale(m, dn);
                const uint32_t p = s ? mv_a4_pair(a, b, dn, mv_from_e4m3(s)) : 0u;
                uint32_t lo = (p & 15u) << (lane / 4 * 4), hi = ((p >> 4) & 15u) << (lane / 4 * 4);
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    lo |= __shfl_xor_sync(0xffffffffu, lo, o);
                    hi |= __shfl_xor_sync(0xffffffffu, hi, o);
                }
                if (lane < 4 && col < n) {
                    const int tok = src[col];
                    const long long pa = static_cast<long long>(tok) * k + grp.slot[tok];
                    *reinterpret_cast<uint2*>(hc + pa * (W / 2) + first / 2) = make_uint2(lo, hi);
                    hs[pa * (W / 16) + first / 16] = s;
                }
            }
        }
        __syncthreads();
    }
}

// Down of tiles (routed expert, rows 128 i ..): part[pair][row], times the routing weight.
template <int TN>
__global__ void __launch_bounds__(kMtThreads, 2)
    mt_down_kernel(MvDesc d, const MvGroup* groups, const int* count, int k, const float* wts, float dn, const uint8_t* hc,
                   const uint8_t* hs, float* part) {
    __shared__ __align__(16) MtTile<TN> tile;
    __shared__ int src[TN];
    // The kernel before this one (mt_gate_kernel) let it start after its own wait: the groups, the routing
    // weights and the staged experts are complete, only hc and hs are not. mt_contract waits for those.
    const int W = d.width, H = d.hidden, tpe = H / 128, tiles = *count * tpe;
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
        const MvGroup grp = groups[t / tpe];
        const int row0 = (t % tpe) * 128, n = __popc(grp.tokens);
        const MvMat m = mv_mat(mv_group_record(d, grp) + d.off[2], H, W);
        if (threadIdx.x < kMvMaxRows && ((grp.tokens >> threadIdx.x) & 1))
            src[__popc(grp.tokens & ((1u << threadIdx.x) - 1))] = threadIdx.x * k + grp.slot[threadIdx.x];
        __syncthreads();
        float acc[2][TN / 8][4] = {};
        mt_contract<TN, false>(tile, row0, m, m, W, hc, hs, src, n, acc);
#pragma unroll
        for (int c = 0; c < TN / 8; ++c)
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                const int col = c * 8 + (lane % 4) * 2 + z;
                if (col >= n) continue;
                const long long p = src[col];
                const float coef = wts[p], factor = coef / (m.div * dn);
                const bool ok = isfinite(factor) && (factor != 0.0f || coef == 0.0f);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v = acc[i >> 1][c][z + 2 * (i & 1)];
                    part[p * H + row0 + warp * 32 + i * 8 + lane / 4] =
                        ok ? v * factor : static_cast<float>(static_cast<double>(v) * coef / m.div / dn);
                }
            }
        __syncthreads();
    }
    pdl_wait();  // blocks without a tile too
}

// y[t][r] = sum over j of part[t k + j][r] in route order (mv_down_kernel's sums), plus the gated
// shared expert's down, whose rows run before the wait.
template <bool SH>
__global__ void __launch_bounds__(kMvSharedWarps* VELOX_WARP)
    mv_sum_kernel(const float* __restrict__ ids, int experts, int rows, int k, int H, const float* __restrict__ part,
                  float* __restrict__ y, MvShared sh) {
    pdl_trigger();
    constexpr int R = kMvDownRows;
    __shared__ float psh[SH ? 8 : 1][kMvMaxRows][8];
    __shared__ float rscale[R];
    const int first = blockIdx.x * R;
    if constexpr (SH) {
        if (threadIdx.x < R) rscale[threadIdx.x] = mv_shared_scale(sh, first + threadIdx.x);
        mv_shared_mma(sh, first, rows, threadIdx.x / VELOX_WARP, threadIdx.x % VELOX_WARP, psh);
    }
    pdl_wait();
    __syncthreads();
    for (int i = threadIdx.x; i < rows * R; i += blockDim.x) {
        const int t = i / R, r = i % R;
        float v = 0.0f;
        for (int j = 0; j < k; ++j) {
            const long long pa = static_cast<long long>(t) * k + j;
            v += __float_as_uint(ids[pa]) < static_cast<unsigned>(experts) ? part[pa * H + first + r] : 0.0f;
        }
        if constexpr (SH) {
            const float g = sh.gate[sh.goff + static_cast<long long>(t) * sh.gstride];
            float shared = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) shared += psh[w][t][r];
            v = __fadd_rn(v, __fmul_rn(shared * rscale[r], 1.0f / (1.0f + expf(-g))));
        }
        y[static_cast<long long>(t) * H + first + r] = v;
    }
}

// Launches `kernel` on the per-thread stream; `pdl` lets it start while its predecessor drains (it
// waits in-kernel before reading the predecessor's outputs).
template <class... P, class... A>
cudaError_t mv_launch_n(void (*kernel)(P...), unsigned grid, unsigned threads, size_t smem, bool pdl, A&&... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = cudaStreamPerThread;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<A>(args)...);
}

// Scratch: count, groups, A4 x codes / scales, the product (f32, or A4 codes / scales).
struct MvScratch {
    long long count, groups, xc, xs, h, hc, hs, part, total;
    MvScratch(int rows, int k, int width, int hidden, int experts, bool a4) {
        const long long pairs = static_cast<long long>(rows) * k;
        const long long ng = pairs < experts ? pairs : experts;
        count = 0;
        groups = 64;
        xc = groups + mv_round(ng * static_cast<long long>(sizeof(MvGroup)));
        xs = xc + (a4 ? mv_round(static_cast<long long>(rows) * hidden / 2) : 0);
        h = xs + (a4 ? mv_round(static_cast<long long>(rows) * hidden / 16) : 0);
        hc = h + (a4 ? 0 : mv_round(4 * pairs * width));
        hs = hc + (a4 ? mv_round(pairs * width / 2) : 0);
        part = hs + (a4 ? mv_round(pairs * width / 16) : 0);
        total = part + (a4 ? mv_round(4 * pairs * hidden) : 0);
    }
};

bool mv_supported(int rows, int k, int width, int hidden, int experts) {
    return rows >= 1 && rows <= kMvMaxRows && k >= 1 && k <= kMvMaxK && experts >= 1 && experts <= kMvMaxExperts &&
           hidden % 1024 == 0 && hidden / 1024 >= 1 && hidden / 1024 <= 4 && width % 512 == 0 && width / 512 >= 1 &&
           width / 512 <= 2;
}

template <bool A4, int CH, int CD>
int mv_run(const MvDesc& d, const float* x, const float* ids, const float* wts, int rows, int k, float gu, float dn,
           float* y, uint8_t* p, const MvShared* sh, const MvRouteIn* rt) {
    const int W = d.width, H = d.hidden, E = d.experts, pairs = rows * k;
    const MvScratch s(rows, k, W, H, E, A4);
    auto* count = reinterpret_cast<int*>(p + s.count);
    auto* groups = reinterpret_cast<MvGroup*>(p + s.groups);
    uint8_t *xc = p + s.xc, *xs = p + s.xs, *hc = p + s.hc, *hs = p + s.hs;
    float* h = reinterpret_cast<float*>(p + s.h);
    // Routing ranks one row per warp: a wide block past 8 rows.
    const int route_threads = rt && rows > 8 ? 1024 : kMvThreads;
    auto* kr = !rt ? mv_route_kernel<A4, false, kMvThreads>
               : route_threads == 1024 ? mv_route_kernel<A4, true, 1024> : mv_route_kernel<A4, true, kMvThreads>;
    auto* kg = mv_gate_kernel<A4, CH>;
    // Gate blocks: one resident wave (SMs x occupancy) by default; VELOX_MV_GATE_BLOCKS_PER_SM
    // launches that many per SM instead (NInfer launches 6 per SM, one tile each; A/B knob).
    static const int gate_grid = [&] {
        int sms = 0, per = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) return 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kg, kMvThreads, 0) != cudaSuccess) return 0;
        if (const char* v = getenv("VELOX_MV_GATE_BLOCKS_PER_SM")) {
            const int n = atoi(v);
            if (n > 0 && n <= 64) per = n;
        }
        return sms * per;
    }();
    if (gate_grid <= 0) return VELOX_ERR_UNSUPPORTED;
    const int qblocks = A4 ? (rows * (H / 16) + route_threads - 1) / route_threads : 0;
    const int max_tiles = (pairs < E ? pairs : E) * (W / 16);
    const size_t route_smem = 2 * sizeof(int) * E;
    // Passes of up to 8 rows start the route and the down tiles early too (velox_early.cuh): behind a
    // copy, or kernels that do not let them, those launches wait as plain ones do.
    static const bool no_early = [] {
        const char* v = getenv("VELOX_EARLY_START");
        return v && v[0] == '0';
    }();
    const bool early = rows <= 8 && !no_early;
    const MvRouteIn no_route{};
    const int phase = rt ? rt->phase : 0;
    const bool wide = rows > 16;
    // A4 on grouped tiles (mt_*), whose 16-byte copies need the matrices aligned.
    const bool tiles = A4 && ((d.off[0] | d.off[1] | d.off[2]) % 16) == 0;
    const bool down_pdl = phase != 2 || (early && tiles);
    if (phase != 2) {
    if (cudaError_t e = mv_launch_n(kr, 1 + qblocks, route_threads, route_smem, early, ids, pairs, k, E, groups, count, x,
                                    rows, H, gu, xc, xs, rt ? *rt : no_route,
                                    d.stage != nullptr ? d.map : static_cast<const float*>(nullptr)))
        return static_cast<int>(e);
    if (d.stage != nullptr) {
        static const int stage_grid = [] {
            const char* v = getenv("VELOX_MV_STAGE_BLOCKS");
            const int n = v ? atoi(v) : 32;
            return n > 0 && n <= 1024 ? n : 32;
        }();
        if (cudaError_t e = mv_launch_n(mv_stage_kernel, stage_grid, kMvThreads, 0, true, d, groups,
                                        static_cast<const int*>(count), kMvStageMax))
            return static_cast<int>(e);
    }
    if (tiles) {
        if (cudaError_t e = mv_launch_n(wide ? mt_gate_kernel<32> : mt_gate_kernel<16>, (pairs < E ? pairs : E) * (W / 64),
                                        kMtThreads, 0, true, d, groups, count, k, xc, xs, gu, dn, hc, hs))
            return static_cast<int>(e);
    } else if (cudaError_t e = mv_launch_n(kg, max_tiles < gate_grid ? max_tiles : gate_grid, kMvThreads, 0, true, d,
                                    static_cast<const MvGroup*>(groups), static_cast<const int*>(count), count + 1, k, x,
                                    static_cast<const uint8_t*>(xc), static_cast<const uint8_t*>(xs), gu, dn, h, hc, hs))
        return static_cast<int>(e);
    }
    if (phase == 1) return velox_launch_status();
    const MvShared none{};
    const auto down = [&](auto kernel, int R, int warps, const MvShared& shared) {
        return mv_launch_n(kernel, H / R, warps * VELOX_WARP, sizeof(float) * pairs * R, down_pdl, d,
                           static_cast<const MvGroup*>(groups), static_cast<const int*>(count), rows, k, wts, dn,
                           static_cast<const float*>(h), static_cast<const uint8_t*>(hc),
                           static_cast<const uint8_t*>(hs), y, shared);
    };
    cudaError_t e = cudaSuccess;
    if (tiles) {
        float* part = reinterpret_cast<float*>(p + s.part);
        e = mv_launch_n(wide ? mt_down_kernel<32> : mt_down_kernel<16>, (pairs < E ? pairs : E) * (H / 128), kMtThreads, 0,
                        down_pdl, d, groups, count, k, wts, dn, hc, hs, part);
        if (e) return static_cast<int>(e);
        const auto sum = [&](auto kernel, const MvShared& shared) {
            return mv_launch_n(kernel, H / kMvDownRows, kMvSharedWarps * VELOX_WARP, 0, true, rt ? rt->ids : ids, E, rows, k,
                               H, static_cast<const float*>(part), y, shared);
        };
        e = sh ? sum(mv_sum_kernel<true>, *sh) : sum(mv_sum_kernel<false>, none);
    } else {
        constexpr int R = kMvDownRows, RW = 8, SW = kMvSharedWarps;
        e = sh ? down(mv_down_kernel<A4, CD, true, SW, R, RW, 2>, R, RW + SW, *sh)
               : down(mv_down_kernel<A4, CD, false, SW, R, RW, 2>, R, RW, none);
    }
    if (e)
        return static_cast<int>(e);
    return velox_launch_status();
}

template <bool A4, int CD>
int mv_dispatch_h(const MvDesc& d, const float* x, const float* ids, const float* wts, int rows, int k, float gu,
                  float dn, float* y, uint8_t* p, const MvShared* sh, const MvRouteIn* rt) {
    switch (d.hidden / 1024) {
        case 1: return mv_run<A4, 1, CD>(d, x, ids, wts, rows, k, gu, dn, y, p, sh, rt);
        case 2: return mv_run<A4, 2, CD>(d, x, ids, wts, rows, k, gu, dn, y, p, sh, rt);
        case 3: return mv_run<A4, 3, CD>(d, x, ids, wts, rows, k, gu, dn, y, p, sh, rt);
        case 4: return mv_run<A4, 4, CD>(d, x, ids, wts, rows, k, gu, dn, y, p, sh, rt);
        default: return VELOX_ERR_UNSUPPORTED;
    }
}

template <bool A4>
int mv_dispatch(const MvDesc& d, const float* x, const float* ids, const float* wts, int rows, int k, float gu, float dn,
                float* y, uint8_t* p, const MvShared* sh, const MvRouteIn* rt) {
    return d.width == 512 ? mv_dispatch_h<A4, 1>(d, x, ids, wts, rows, k, gu, dn, y, p, sh, rt)
                          : mv_dispatch_h<A4, 2>(d, x, ids, wts, rows, k, gu, dn, y, p, sh, rt);
}

}  // namespace

// Bytes of scratch velox_5090_moe_verify needs (see there); 0 when it does not cover the shape.
VELOX_API long long velox_5090_moe_verify_scratch(int rows, int k, int width, int hidden, int experts, int a4) {
    if (!mv_supported(rows, k, width, hidden, experts)) return 0;
    return MvScratch(rows, k, width, hidden, experts, a4 != 0).total;
}

namespace {

// The staging buffer for a bank whose records are mapped system RAM (kMvStageMax records of the
// first such bank's size), or null: records on the device, staging off (VELOX_MV_STAGE=0), or a
// wider bank than the buffer. Allocated on first use, never freed: captured graphs keep its
// address (capture runs in relaxed mode, where cudaMalloc is allowed).
const uint8_t* mv_stage_buffer(const uint8_t* records, long long record_bytes) {
    static const bool enabled = [] {
        const char* v = getenv("VELOX_MV_STAGE");
        return !(v && v[0] == '0');
    }();
    if (!enabled) return nullptr;
    static std::mutex mu;
    static std::unordered_map<const void*, bool> mapped;
    static uint8_t* buf = nullptr;
    static long long buf_record = 0;
    static bool failed = false;
    std::lock_guard<std::mutex> lock(mu);
    auto it = mapped.find(records);
    if (it == mapped.end()) {
        cudaPointerAttributes attr;
        bool host = false;
        if (cudaPointerGetAttributes(&attr, records) == cudaSuccess)
            host = attr.type == cudaMemoryTypeHost;
        else
            cudaGetLastError();
        it = mapped.emplace(records, host).first;
    }
    if (!it->second) return nullptr;
    if (buf == nullptr && !failed) {
        if (cudaMalloc(&buf, static_cast<size_t>(kMvStageMax) * record_bytes) == cudaSuccess) {
            buf_record = record_bytes;
            fprintf(stderr, "moe verify staging: %d records (%.1f MiB device) for experts in system RAM\n",
                    kMvStageMax, kMvStageMax * record_bytes / 1048576.0);
        } else {
            cudaGetLastError();
            buf = nullptr;
            failed = true;
        }
    }
    return buf != nullptr && record_bytes <= buf_record ? buf : nullptr;
}

int mv_entry(const float* x, const float* ids, const float* wts, const uint8_t* records, const uint8_t* slots,
             const float* map, long long record_bytes, long long slot_bytes, long long gate_off, long long up_off,
             long long down_off, int width, int hidden, int rows, int k, int experts, int a4, float gate_up_divisor,
             float down_divisor, float* y, void* scratch, const MvShared* sh, const MvRouteIn* rt) {
    if (!mv_supported(rows, k, width, hidden, experts) || (gate_off | up_off | down_off) % 4 != 0 ||
        (record_bytes | slot_bytes) % 16 != 0 || reinterpret_cast<uintptr_t>(scratch) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(x) % 16 != 0 || reinterpret_cast<uintptr_t>(records) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(slots) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    MvDesc d{records, slots, map, record_bytes, slot_bytes, {gate_off, up_off, down_off}, width, hidden, experts};
    d.stage = mv_stage_buffer(records, record_bytes);
    auto* p = static_cast<uint8_t*>(scratch);
    if (rt && (experts > kMvRoutePer * VELOX_WARP || k > kMvRouteMaxK || rt->row_len < experts ||
               rt->logits == nullptr || rt->ids == nullptr || rt->wts == nullptr))
        return VELOX_ERR_UNSUPPORTED;
    return a4 ? mv_dispatch<true>(d, x, ids, wts, rows, k, gate_up_divisor, down_divisor, y, p, sh, rt)
              : mv_dispatch<false>(d, x, ids, wts, rows, k, 0.0f, 0.0f, y, p, sh, rt);
}

}  // namespace

// moe_experts at verify widths for NVFP4 gate, up and down at the given record offsets: hidden a
// multiple of 1024 up to 4096, width 512 or 1024, rows <= 32, k <= 64, experts <= 4096. a4: x and
// the SwiGLU product quantized to NVFP4 with divisors gate_up_divisor and down_divisor
// (ActQuant::Nvfp4); otherwise exact f32 activations. VELOX_ERR_UNSUPPORTED for anything else.
VELOX_API int velox_5090_moe_verify(const float* x, const float* ids, const float* wts, const uint8_t* records,
                                    const uint8_t* slots, const float* map, long long record_bytes, long long slot_bytes,
                                    long long gate_off, long long up_off, long long down_off, int width, int hidden,
                                    int rows, int k, int experts, int a4, float gate_up_divisor, float down_divisor,
                                    float* y, void* scratch) {
    return mv_entry(x, ids, wts, records, slots, map, record_bytes, slot_bytes, gate_off, up_off, down_off, width,
                    hidden, rows, k, experts, a4, gate_up_divisor, down_divisor, y, scratch, nullptr, nullptr);
}

// velox_5090_moe_verify plus a gated shared expert's down projection in the down kernel (two more
// warps per block): y = routed + sigmoid(gate[goff + t * gstride]) * (bf16(mid_t) . W_r) * scale_r
// for the FP8 E4M3 row-scaled shared down W (rows row_begin.. of [parent_rows, 512], one row per
// hidden output), mid [rows, 512] f32. The product, then the sum, rounded as linear then
// sigmoid_scale_rows_add round them. logits non-null: the op routes first (moe_route over [rows,
// row_len] logits, experts <= 512, k <= 32), writing ids and wts, and counts when non-null; rows
// whose `live` (non-null) is 0 route nothing. VELOX_ERR_UNSUPPORTED
// for other shapes.
VELOX_API int velox_5090_moe_verify_shared(const float* x, const float* ids, const float* wts,
                                           const uint8_t* records, const uint8_t* slots, const float* map,
                                           long long record_bytes, long long slot_bytes, long long gate_off,
                                           long long up_off, long long down_off, int width, int hidden, int rows,
                                           int k, int experts, int a4, float gate_up_divisor, float down_divisor,
                                           const uint8_t* shared_w, long long shared_parent_rows,
                                           long long shared_row_begin, int shared_k, const float* mid,
                                           const float* gate, long long goff, long long gstride, float* y,
                                           void* scratch, const float* logits, int row_len, float* counts, int phase,
                                           const float* live) {
    if (shared_k != kMvSharedK || shared_row_begin < 0 || shared_row_begin + hidden > shared_parent_rows ||
        reinterpret_cast<uintptr_t>(shared_w) % 16 != 0 || reinterpret_cast<uintptr_t>(mid) % 16 != 0 ||
        goff < 0 || gstride < 0)
        return VELOX_ERR_UNSUPPORTED;
    const MvShared sh{shared_w, shared_parent_rows, shared_row_begin, mid, gate, goff, gstride};
    // logits: route here (moe_route folded into the route kernel), writing ids and wts.
    const MvRouteIn rt{logits, row_len, const_cast<float*>(ids), const_cast<float*>(wts), counts, phase, live};
    return mv_entry(x, ids, wts, records, slots, map, record_bytes, slot_bytes, gate_off, up_off, down_off, width,
                    hidden, rows, k, experts, a4, gate_up_divisor, down_divisor, y, scratch, &sh,
                    logits ? &rt : nullptr);
}
