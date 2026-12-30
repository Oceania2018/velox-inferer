// RTX 5090 routed experts (Backend::moe_experts) at prefill widths (rows > 16) for NVFP4 expert
// banks whose gate/up and down inputs both allow A4: native block-scaled FP4 x FP4 tensor-core
// GEMMs. Records as rtx5060_moe_nvfp4.cu reads them: [gate | up | down], each an NVFP4 matrix
// [n, K] = E2M1 codes [n, K / 2] (low nibble = even column) padded to 256 bytes, the E4M3 per-16
// scales in the BlockScaleK16M128x4 swizzle, then the f32 tensor divisor. Every expert must be in
// device memory (the records themselves, or a device slot); matrices 16-byte aligned in a record.
//
// Ported from NInfer's RTX 5090 h2048 grouped TMA path (Apache-2.0;
// src/ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/tma.cuh, h2048_tma.cu,
// h2048_i512_e256_k8.cu and ../../grouping.cuh), same tiles and schedules:
//  1. pf_count / pf_scan / pf_pack group the routed pairs by expert (counts, offsets, jobs of
//     `columns` packed pairs, each pair's packed row); pf_quant_x quantizes each token's x once and
//     stores it at its pairs' packed rows, so an expert's inputs are contiguous rows.
//  2. pf_kernel<gate>: tasks (job, 64 gate rows and the matching up rows). One producer thread
//     streams each K step's input rows, weight codes and weight scales into a stage ring with TMA
//     (the weights through 3-D tensor maps over the records and over the slots, so any expert
//     placement is one coordinate); the consumer warps run ldmatrix and mma.m16n8k64
//     kind::mxf4nvf4 block_scale (scales applied by the tensor core). SwiGLU and the product's
//     NVFP4 quantization (down's own divisor) are fused in the epilogue.
//  3. pf_kernel<down>: tasks (job, 128 output rows) over the packed products. Each pair's
//     contribution (times its routing weight) goes to its own row of a [pairs, hidden] buffer.
//  4. By default the down epilogue adds each contribution into y with float atomics (as NInfer),
//     y zeroed first, each rounded to kPfGrid so that the order they land in does not show.
//     VELOX_MOE_ATOMIC=0 instead writes each pair's row and pf_sum adds a token's contributions in
//     route order. Both repeat exactly: a pair's dot products never depend on which other pairs
//     share its tiles.
//
// Precision (ActQuant::Nvfp4): x (gate/up's divisor) and the SwiGLU product (down's divisor) are
// quantized per 16 values exactly as velox_core::quant::quantize_activations, in the same f32
// operations as rtx5090_moe_verify.cu; dot products accumulate in f32 and the divisors apply in
// the epilogues.
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <mutex>
#include <unordered_map>

#include "velox_common.cuh"

namespace {

constexpr int kPfHidden = 2048, kPfWidth = 512;  // the geometry served (Qwen4-35B-A3B)
constexpr int kPfMaxExperts = 1024;              // pf_scan: one thread per expert
constexpr int kPfMaxK = 64;
constexpr int kPfHistPairs = 1024;  // pairs per pf_count block
constexpr long long kPfRowPad = 256;  // packed planes padded so a TMA box never leaves them

__host__ __device__ __forceinline__ long long pf_align256(long long x) { return (x + 255) / 256 * 256; }

__device__ __forceinline__ uint32_t pf_smem(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// ---- mbarriers and TMA ------------------------------------------------------------------------

__device__ __forceinline__ void pf_mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(pf_smem(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void pf_mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(pf_smem(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void pf_mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(pf_smem(b)) : "memory");
}
__device__ __forceinline__ void pf_mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile(
        "{\n.reg .pred p;\nPF_MBAR_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra PF_MBAR_WAIT_%=;\n}\n" ::"r"(pf_smem(b)),
        "r"(parity)
        : "memory");
}
__device__ __forceinline__ void pf_tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(
            pf_smem(dst)),
        "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(pf_smem(bar))
        : "memory");
}
__device__ __forceinline__ void pf_tma_3d(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], "
        "[%5];\n" ::"r"(pf_smem(dst)),
        "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(pf_smem(bar))
        : "memory");
}

__device__ __forceinline__ void pf_ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void pf_ldsm_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}

// D += A (16 x 64 E2M1, scales sfa) x B (64 x 8 E2M1, scales sfb), E4M3 scale per 16 values.
__device__ __forceinline__ void pf_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sfa,
                                       uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

// ---- NVFP4 activation quantization (velox_core::quant, as rtx5090_moe_verify.cu) ----------------

__device__ __forceinline__ uint8_t pf_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}
__device__ __forceinline__ float pf_from_e4m3(uint32_t b) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(__half(h));
}
// Two E2M1 codes in one byte: `lo` in bits 0-3, `hi` in bits 4-7 (RNE, saturating).
__device__ __forceinline__ uint32_t pf_e2m1x2(float lo, float hi) {
    uint32_t r;
    asm("{\n.reg .b8 b;\ncvt.rn.satfinite.e2m1x2.f32 b, %1, %2;\ncvt.u32.u8 %0, b;\n}" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ uint8_t pf_a4_scale(float amax, float divisor) {
    return pf_e4m3(__fdiv_rn(__fmul_rn(divisor, amax), 6.0f));
}
__device__ __forceinline__ uint32_t pf_a4_pair(float a, float b, float divisor, float ds) {
    return pf_e2m1x2(__fdiv_rn(__fmul_rn(a, divisor), ds), __fdiv_rn(__fmul_rn(b, divisor), ds));
}
// v / (input divisor * weight divisor), as NInfer's rescale: one reciprocal when it is finite.
__device__ __forceinline__ float pf_rescale(float v, float factor, float wdiv, float idiv) {
    return isfinite(factor) && factor != 0.0f ? v * factor : static_cast<float>(static_cast<double>(v) / wdiv / idiv);
}
__device__ __forceinline__ float pf_silu_mul(float g, float u) { return g / (1.0f + __expf(-g)) * u; }

// ---- Grouping ----------------------------------------------------------------------------------

// Block b: histogram of the expert ids of pairs b * kPfHistPairs .. (ids past the bank skipped).
__global__ void __launch_bounds__(256) pf_count(const float* __restrict__ ids, int pairs, int experts, int* __restrict__ hist) {
    extern __shared__ int pf_cnt[];
    for (int e = threadIdx.x; e < experts; e += blockDim.x) pf_cnt[e] = 0;
    __syncthreads();
    const int begin = blockIdx.x * kPfHistPairs, end = min(begin + kPfHistPairs, pairs);
    for (int a = begin + threadIdx.x; a < end; a += blockDim.x) {
        const unsigned e = __float_as_uint(ids[a]);
        if (e < static_cast<unsigned>(experts)) atomicAdd(pf_cnt + e, 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < experts; e += blockDim.x) hist[static_cast<long long>(blockIdx.x) * experts + e] = pf_cnt[e];
}

// One block of 1024 threads, thread e for expert e: counts, exclusive offsets (offsets[experts] =
// routed pairs), cursors for pf_pack, and the jobs (expert, first packed pair of `columns`) in
// expert order; *jobs = their number.
__global__ void __launch_bounds__(1024)
    pf_scan(const int* __restrict__ hist, int tiles, int experts, int columns, int* __restrict__ counts,
            int* __restrict__ offsets, int* __restrict__ cursors, int* __restrict__ job_experts,
            int* __restrict__ job_columns, int* __restrict__ jobs) {
    __shared__ int2 wsum[32];
    const int e = threadIdx.x, lane = e % 32, warp = e / 32;
    int c = 0;
    if (e < experts)
        for (int t = 0; t < tiles; ++t) c += hist[static_cast<long long>(t) * experts + e];
    const int nj = (c + columns - 1) / columns;
    int ic = c, ij = nj;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int vc = __shfl_up_sync(0xffffffffu, ic, o), vj = __shfl_up_sync(0xffffffffu, ij, o);
        if (lane >= o) ic += vc, ij += vj;
    }
    if (lane == 31) wsum[warp] = make_int2(ic, ij);
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x / 32;
        int2 v = lane < nw ? wsum[lane] : make_int2(0, 0);
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int vc = __shfl_up_sync(0xffffffffu, v.x, o), vj = __shfl_up_sync(0xffffffffu, v.y, o);
            if (lane >= o) v.x += vc, v.y += vj;
        }
        if (lane < nw) wsum[lane] = v;  // inclusive warp totals
    }
    __syncthreads();
    const int2 before = warp > 0 ? wsum[warp - 1] : make_int2(0, 0);
    const int oc = before.x + ic - c, oj = before.y + ij - nj;
    if (e < experts) {
        counts[e] = c;
        offsets[e] = oc;
        cursors[e] = oc;
        for (int j = 0; j < nj; ++j) {
            job_experts[oj + j] = e;
            job_columns[oj + j] = j * columns;
        }
    }
    if (e == static_cast<int>(blockDim.x) - 1) {
        offsets[experts] = before.x + ic;
        *jobs = before.y + ij;
    }
}

// Each routed pair a takes the next packed row of its expert: assignments[row] = a,
// packed_routes[a] = row (-1 for ids past the bank). The order within an expert varies; every
// pair's result is independent of it.
__global__ void pf_pack(const float* __restrict__ ids, int pairs, int experts, int* __restrict__ cursors,
                        int* __restrict__ assignments, int* __restrict__ packed_routes) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= pairs) return;
    const unsigned e = __float_as_uint(ids[a]);
    int row = -1;
    if (e < static_cast<unsigned>(experts)) {
        row = atomicAdd(cursors + e, 1);
        assignments[row] = a;
    }
    packed_routes[a] = row;
}

// Block t, thread g: 16-group g of token t's x quantized to NVFP4 (gate/up's divisor), stored at
// each of the token's packed rows (codes [rows, H / 2], scales [rows, H / 16]).
__global__ void __launch_bounds__(kPfHidden / 16)
    pf_quant_x(const float* __restrict__ x, int k, float divisor, const int* __restrict__ packed_routes,
               uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    constexpr int H = kPfHidden;
    const int t = blockIdx.x, grp = threadIdx.x;
    const float4* src = reinterpret_cast<const float4*>(x + static_cast<long long>(t) * H + grp * 16);
    float v[16];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 f = src[q];
        v[4 * q] = f.x, v[4 * q + 1] = f.y, v[4 * q + 2] = f.z, v[4 * q + 3] = f.w;
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const uint8_t s = pf_a4_scale(amax, divisor);
    uint32_t w[2] = {0, 0};
    if (s != 0) {
        const float ds = pf_from_e4m3(s);
#pragma unroll
        for (int i = 0; i < 16; i += 2) w[i / 8] |= pf_a4_pair(v[i], v[i + 1], divisor, ds) << (8 * ((i / 2) % 4));
    }
    for (int j = 0; j < k; ++j) {
        const int row = packed_routes[t * k + j];
        if (row < 0) continue;
        *reinterpret_cast<uint2*>(codes + static_cast<long long>(row) * (H / 2) + grp * 8) = make_uint2(w[0], w[1]);
        scales[static_cast<long long>(row) * (H / 16) + grp] = s;
    }
}

// y[t] = sum over j in route order of o[t k + j] (rows of pairs whose id is past the bank skipped).
// ADD: y += the sum (add_kernel's rounding: one __fadd_rn onto y), for velox_5090_moe_prefill's
// add mode.
template <bool ADD = false>
__global__ void pf_sum(const float* __restrict__ o, const float* __restrict__ ids, int rows, int k, int experts,
                       float* __restrict__ y) {
    constexpr int C4 = kPfHidden / 4;
    const long long n = static_cast<long long>(rows) * C4;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long t = i / C4, c = i % C4;
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int j = 0; j < k; ++j) {
            const long long a = t * k + j;
            if (__float_as_uint(ids[a]) >= static_cast<unsigned>(experts)) continue;
            const float4 v = __ldg(reinterpret_cast<const float4*>(o) + a * C4 + c);
            s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
        }
        if (ADD) {
            const float4 b = reinterpret_cast<const float4*>(y)[i];
            s = make_float4(__fadd_rn(b.x, s.x), __fadd_rn(b.y, s.y), __fadd_rn(b.z, s.z), __fadd_rn(b.w, s.w));
        }
        reinterpret_cast<float4*>(y)[i] = s;
    }
}

// The grid contributions are rounded to before they are added into y with float atomics: multiples
// of 2^-18 add without rounding while every partial sum stays below 2^6, so the sum does not depend
// on the order the atomics land in. (Qwen4: partial sums reach 6.7, rows' rms is 0.012 and up, so
// the grid's error is ~1e-4 of the output, far below the FP4 activations'.) An element past 2^6
// is still summed right; only its last bits may then vary by run.
constexpr float kPfGrid = 262144.0f;
__device__ __forceinline__ float pf_on_grid(float v) {
    return rintf(v * kPfGrid) * (1.0f / kPfGrid);
}
__device__ __forceinline__ void pf_add_on_grid(float* dst, float4 v) {
    atomicAdd(reinterpret_cast<float4*>(dst), make_float4(pf_on_grid(v.x), pf_on_grid(v.y), pf_on_grid(v.z), pf_on_grid(v.w)));
}

// What y holds already (add mode), put on the grid before the atomics.
__global__ void pf_grid(float4* y, long long n) {
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const float4 v = y[i];
        y[i] = make_float4(pf_on_grid(v.x), pf_on_grid(v.y), pf_on_grid(v.z), pf_on_grid(v.w));
    }
}

// ---- Grouped block-scaled contraction (NInfer tma.cuh) ------------------------------------------

// A contraction: gate (x [packed, H] against gate and up [W, H], SwiGLU) or down (the product
// [packed, W] against down [H, W]). Tasks are (job of Columns packed rows, Features weight rows);
// RowWarps x TokenWarps consumer warps split them, one producer warp (one thread) feeds the stages.
// Persistent: blocks loop over task pairs, keeping the stage phase across tasks.
template <bool Gate, int Columns, int Features, int Stages, int RowWarps, int TokenWarps, bool Persistent, int Step,
          bool Coalesced, int BlocksPerSm>
struct PfShape {
    static constexpr bool gate = Gate, persistent = Persistent, coalesced = Coalesced;
    static constexpr int blocks_per_sm = BlocksPerSm;
    static constexpr int hidden = kPfHidden, width = kPfWidth;
    static constexpr int columns = Columns, features = Features, stages = Stages, row_warps = RowWarps;
    static constexpr int k = Gate ? hidden : width;
    static constexpr int step_k = Step, code_bytes = Step / 2, steps = k / Step;
    static constexpr int scale_step = Step / 64, scale_box_rows = scale_step * 32, scale_box_bytes = 16 * scale_box_rows;
    static constexpr int scale_pack_steps = 256 / Step;  // K steps one 16-byte input scale load covers
    static constexpr int rows = Gate ? width : hidden;
    static constexpr int branches = Gate ? 2 : 1;
    static constexpr int warps = RowWarps * TokenWarps, threads = (warps + 1) * 32;
    static constexpr int warp_columns = Columns / TokenWarps, warp_features = Features / RowWarps;
    static constexpr int mmas_tokens = warp_columns / 16, mmas_rows = warp_features / 8;
    static constexpr int product_scale_stride = width / 16;
    static constexpr int input_scale_stride = Gate ? hidden / 16 : product_scale_stride;
    static_assert(Step == 128 || Step == 256, "K step");
    static_assert(Stages >= 2 && (!Persistent || steps % 2 == 0), "stages");
    static_assert(rows % Features == 0 && 128 % Features == 0, "a task's rows lie in one 128-row scale tile");
    static_assert(warp_columns % 16 == 0 && warp_features % (Gate ? 32 : 8) == 0, "warp tile");
    static_assert(!Coalesced || (Persistent && !Gate), "coalesced down epilogue");
    static_assert(width % 256 == 0 && Columns <= 256, "planes");
};

template <class S>
struct PfTile {
    // Code tiles at 1024-byte boundaries (the swizzle atom) from a 1024-aligned base.
    alignas(1024) uint8_t input[S::stages][S::columns * S::code_bytes];
    alignas(1024) uint8_t weights[S::stages][S::branches][S::features * S::code_bytes];
    alignas(128) uint32_t input_scales[S::stages][S::columns][4];
    alignas(128) uint32_t weight_scales[S::stages][S::branches][S::scale_box_bytes / 4];
    uint64_t full[S::stages], empty[S::stages];
};

// Tensor maps: the input codes and scales, and per branch (gate, up; or down) the weight codes and
// scales over the records (source 0, coordinate = expert) and over the slots (1, slot).
struct alignas(64) PfMaps {
    CUtensorMap input, input_scales;
    CUtensorMap codes[2][2], scales[2][2];
};

struct PfArgs {
    const float* map;  // i32 bits: slot of expert e, or -1
    const uint8_t* records;
    const uint8_t* slots;
    long long record_bytes, slot_bytes;
    long long off[2];  // matrix offsets of the branches inside a record
    const int* counts;
    const int* offsets;
    const int* job_experts;
    const int* job_columns;
    const int* jobs;
    const int* assignments;  // packed row -> pair
    const float* coefs;      // routing weights [pairs] (down)
    float in_div, prod_div;  // the input's divisor; gate: the product's
    uint8_t* product;        // gate: codes [packed, W / 2]
    uint8_t* product_scales; // gate: scales [packed, W / 16]
    float* out;              // down: contributions [pairs, H]; with atomic_k, y [rows, H]
    int atomic_k;            // down, > 0: add each contribution into y[pair / atomic_k] (atomics on kPfGrid)
};

template <class S>
__device__ __forceinline__ int pf_swizzle(int row, int column) {
    if constexpr (S::step_k == 128) return row * 64 + (((column / 16) ^ ((row / 2) & 3)) * 16);
    else return row * 128 + (((column / 16) ^ (row & 7)) * 16);
}

struct PfJob {
    int expert, packed, columns, row_begin, src, coord;
};

template <class S>
__device__ __forceinline__ PfJob pf_job(const PfArgs& a, int task) {
    constexpr int row_tiles = S::rows / S::features;
    const int j = task / row_tiles;
    const int e = a.job_experts[j], count = a.counts[e];
    int relative = a.job_columns[j], row = task % row_tiles;
    if constexpr (S::persistent) {
        // Within an expert, adjacent tasks share a weight row tile.
        const int grouped = (count + S::columns - 1) / S::columns;
        const int index = (relative / S::columns) * row_tiles + row;
        row = index / grouped;
        relative = index % grouped * S::columns;
    }
    const int slot = static_cast<int>(__float_as_uint(__ldg(a.map + e)));
    return {e, a.offsets[e] + relative, min(S::columns, count - relative), row * S::features, slot >= 0 ? 1 : 0,
            slot >= 0 ? slot : e};
}

// The f32 divisor of branch b's matrix of the job's expert.
template <class S>
__device__ __forceinline__ float pf_divisor(const PfArgs& a, const PfJob& job, int b) {
    const uint8_t* base = job.src ? a.slots + static_cast<long long>(job.coord) * a.slot_bytes
                                  : a.records + static_cast<long long>(job.coord) * a.record_bytes;
    constexpr long long half = static_cast<long long>(S::rows) * (S::k / 2);
    return __ldg(reinterpret_cast<const float*>(base + a.off[b] + pf_align256(half) + half / 8));
}

template <class S>
__device__ void pf_produce(PfTile<S>& tile, const PfMaps& maps, const PfJob& job, int epoch) {
    constexpr int bytes = (S::columns + S::branches * S::features) * S::code_bytes + S::branches * S::scale_box_bytes;
#pragma unroll 1
    for (int kt = 0; kt < S::steps; ++kt) {
        const int step = (S::persistent ? epoch * S::steps : 0) + kt;
        const int stage = step % S::stages;
        const int scale_slot = (step / S::scale_pack_steps) % S::stages;
        pf_mbar_wait(&tile.empty[stage], 1 ^ ((step / S::stages) & 1));
        const bool read_scales = kt % S::scale_pack_steps == 0;
        uint64_t* full = &tile.full[stage];
        pf_mbar_expect_tx(full, bytes + (read_scales ? S::columns * 16 : 0));
        pf_tma_2d(tile.input[stage], &maps.input, kt * S::code_bytes, job.packed, full);
#pragma unroll
        for (int b = 0; b < S::branches; ++b) {
            pf_tma_3d(tile.weights[stage][b], &maps.codes[b][job.src], kt * S::code_bytes, job.row_begin, job.coord, full);
            const int scale = ((job.row_begin / 128) * (S::k / 64) + kt * S::scale_step) * 32;
            pf_tma_3d(tile.weight_scales[stage][b], &maps.scales[b][job.src], 0, scale, job.coord, full);
        }
        // One input scale load covers 256 values; with K128 steps its slot is next written two
        // stage cycles later, after the odd step's readers released it.
        if (read_scales)
            pf_tma_2d(tile.input_scales[scale_slot], &maps.input_scales, (kt / S::scale_pack_steps) * 16, job.packed, full);
    }
}

template <class S>
__device__ __forceinline__ void pf_consume(PfTile<S>& tile, int row_begin, int lane, int warp, int columns,
                                           float (&acc)[S::mmas_tokens][S::branches][S::mmas_rows][4], int epoch) {
    const int warp_m = warp / S::row_warps, warp_n = warp % S::row_warps;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) * 8), a_byte = (lane >> 4) * 16;
    const int b_row = lane & 7, b_byte = ((lane >> 3) & 1) * 16;
    const int a_scale_row = ((lane & 1) * 8) + (lane >> 2), b_scale_row = lane >> 2;
    const int column_begin = warp_m * S::warp_columns;
#pragma unroll 1
    for (int kt = 0; kt < S::steps; ++kt) {
        const int step = (S::persistent ? epoch * S::steps : 0) + kt;
        const int stage = step % S::stages;
        const int scale_slot = (step / S::scale_pack_steps) % S::stages;
        pf_mbar_wait(&tile.full[stage], (step / S::stages) & 1);
        if (column_begin >= columns) {
            if (!lane) pf_mbar_arrive(&tile.empty[stage]);
            continue;
        }
#pragma unroll
        for (int half = 0; half < S::scale_step; ++half) {
            uint32_t af[S::mmas_tokens][4], ax[S::mmas_tokens];
#pragma unroll
            for (int m = 0; m < S::mmas_tokens; ++m) {
                const int base = column_begin + m * 16;
                if (base >= columns) continue;
                pf_ldsm_x4(af[m], pf_smem(tile.input[stage] + pf_swizzle<S>(base + a_row, half * 32 + a_byte)));
                ax[m] = tile.input_scales[scale_slot][base + a_scale_row][(kt % S::scale_pack_steps) * S::scale_step + half];
            }
#pragma unroll
            for (int b = 0; b < S::branches; ++b) {
                auto load_weight = [&](int n, uint32_t& w0, uint32_t& w1, uint32_t& ws) {
                    const int base = warp_n * S::warp_features + n * 8;
                    pf_ldsm_x2(w0, w1, pf_smem(tile.weights[stage][b] + pf_swizzle<S>(base + b_row, half * 32 + b_byte)));
                    const int row = (row_begin & 127) + base + b_scale_row;
                    ws = tile.weight_scales[stage][b][(half * 32 + (row & 31)) * 4 + ((row & 127) / 32)];
                };
                uint32_t w0, w1, ws;
                load_weight(0, w0, w1, ws);
#pragma unroll
                for (int n = 0; n < S::mmas_rows; ++n) {
                    const uint32_t c0 = w0, c1 = w1, cs = ws;
                    if (n + 1 < S::mmas_rows) load_weight(n + 1, w0, w1, ws);
#pragma unroll
                    for (int m = 0; m < S::mmas_tokens; ++m) {
                        if (column_begin + m * 16 >= columns) continue;
                        pf_mma(acc[m][b][n], af[m], c0, c1, ax[m], cs);
                    }
                }
            }
        }
        __syncwarp();
        if (!lane) pf_mbar_arrive(&tile.empty[stage]);
    }
}

// Sixteen SwiGLU products of one token (two n8 tiles a, b: lane quad q holds features 2 q, 2 q + 1
// of each) as one NVFP4 group: codes in lo (features 0-7) and hi (8-15), valid in lane quad 0.
struct PfGroup {
    uint32_t lo, hi;
    uint32_t scale;
};

__device__ __forceinline__ PfGroup pf_encode(float2 a, float2 b, float divisor, int lane) {
    float m = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    const uint8_t s = pf_a4_scale(m, divisor);
    uint32_t ac = 0, bc = 0;
    if (s != 0) {
        const float ds = pf_from_e4m3(s);
        ac = pf_a4_pair(a.x, a.y, divisor, ds);
        bc = pf_a4_pair(b.x, b.y, divisor, ds);
    }
    uint32_t pair = (ac | (bc << 16)) << ((lane & 1) * 8);
    pair |= __shfl_xor_sync(0xffffffffu, pair, 1);
    const uint32_t other = __shfl_xor_sync(0xffffffffu, pair, 2);
    return {(pair & 0xffffu) | (other << 16), (pair >> 16) | (other & 0xffff0000u), s};
}

// Gate epilogue: h = silu(gate) * up per (token, feature), quantized per 16 features with down's
// divisor into the packed product rows.
template <class S>
__device__ __forceinline__ void pf_emit_gate(const PfArgs& a, const PfJob& job, int lane, int warp,
                                             const float (&acc)[S::mmas_tokens][2][S::mmas_rows][4]) {
    const int warp_column = (warp / S::row_warps) * S::warp_columns + lane / 4;
    const int warp_row = job.row_begin + (warp % S::row_warps) * S::warp_features;
    if ((warp / S::row_warps) * S::warp_columns >= job.columns) return;
    const float wg = pf_divisor<S>(a, job, 0), wu = pf_divisor<S>(a, job, 1);
    const float fg = 1.0f / (a.in_div * wg), fu = 1.0f / (a.in_div * wu);
#pragma unroll
    for (int m = 0; m < S::mmas_tokens; ++m) {
        if ((warp / S::row_warps) * S::warp_columns + m * 16 >= job.columns) break;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int column = warp_column + m * 16 + p * 8;
#pragma unroll
            for (int n = 0; n < S::mmas_rows; n += 4) {
                float2 v[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float* g = acc[m][0][n + q];
                    const float* u = acc[m][1][n + q];
                    v[q] = make_float2(pf_silu_mul(pf_rescale(g[2 * p], fg, wg, a.in_div), pf_rescale(u[2 * p], fu, wu, a.in_div)),
                                       pf_silu_mul(pf_rescale(g[2 * p + 1], fg, wg, a.in_div),
                                                   pf_rescale(u[2 * p + 1], fu, wu, a.in_div)));
                }
                const PfGroup ga = pf_encode(v[0], v[1], a.prod_div, lane), gb = pf_encode(v[2], v[3], a.prod_div, lane);
                if (!(lane & 3) && column < job.columns) {
                    const long long out = job.packed + column;
                    const int row = warp_row + n * 8;
                    *reinterpret_cast<uint4*>(a.product + out * (S::width / 2) + row / 2) = make_uint4(ga.lo, ga.hi, gb.lo, gb.hi);
                    *reinterpret_cast<uint16_t*>(a.product_scales + out * S::product_scale_stride + row / 16) =
                        static_cast<uint16_t>(ga.scale | (gb.scale << 8));
                }
            }
        }
    }
}

// Down contribution v * weight / (down divisor * product divisor), as rtx5090_moe_verify.cu.
struct PfScale {
    float factor, coef, wdiv, idiv;
    bool ok;
    __device__ __forceinline__ PfScale(float c, float wd, float id) : coef(c), wdiv(wd), idiv(id) {
        factor = c / (wd * id);
        ok = isfinite(factor) && (factor != 0.0f || c == 0.0f);
    }
    __device__ __forceinline__ float operator()(float v) const {
        return ok ? v * factor : static_cast<float>(static_cast<double>(v) * coef / wdiv / idiv);
    }
};

// Down epilogue: each lane pair writes four adjacent rows of a pair's contribution row.
template <class S>
__device__ __forceinline__ void pf_emit_down(const PfArgs& a, const PfJob& job, const int* rows_of, const float* coef_of,
                                             int lane, int warp, const float (&acc)[S::mmas_tokens][1][S::mmas_rows][4]) {
    const int warp_column = (warp / S::row_warps) * S::warp_columns + lane / 4;
    const int warp_row = job.row_begin + (warp % S::row_warps) * S::warp_features;
    if ((warp / S::row_warps) * S::warp_columns >= job.columns) return;
    const float wd = pf_divisor<S>(a, job, 0);
#pragma unroll
    for (int m = 0; m < S::mmas_tokens; ++m) {
        if ((warp / S::row_warps) * S::warp_columns + m * 16 >= job.columns) break;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int column = warp_column + m * 16 + p * 8;
            const bool live = column < job.columns;
            const long long dst = live ? rows_of[column] : 0;
            const PfScale sc(live ? coef_of[column] : 0.0f, wd, a.in_div);
#pragma unroll
            for (int n = 0; n < S::mmas_rows; ++n) {
                const float x = sc(acc[m][0][n][2 * p]), y = sc(acc[m][0][n][2 * p + 1]);
                const float z = __shfl_xor_sync(0xffffffffu, x, 1), w = __shfl_xor_sync(0xffffffffu, y, 1);
                if (live && !(lane & 1)) {
                    if (a.atomic_k > 0)
                        pf_add_on_grid(a.out + dst / a.atomic_k * S::hidden + warp_row + n * 8 + (lane & 3) * 2,
                                       make_float4(x, y, z, w));
                    else
                        *reinterpret_cast<float4*>(a.out + dst * S::hidden + warp_row + n * 8 + (lane & 3) * 2) =
                            make_float4(x, y, z, w);
                }
            }
        }
    }
}

// Down epilogue through shared memory: a warp stages 16 pairs x its rows, then writes whole
// 16-byte runs of each pair's row.
template <class S>
__device__ __forceinline__ void pf_emit_coalesced(const PfArgs& a, const PfJob& job, const int* rows_of,
                                                  const float* coef_of, float* scratch, int lane, int warp,
                                                  const float (&acc)[S::mmas_tokens][1][S::mmas_rows][4]) {
    constexpr int rows = S::warp_features, stride = rows + 4;
    const int first_col = (warp / S::row_warps) * S::warp_columns;
    const int first_row = job.row_begin + (warp % S::row_warps) * rows;
    if (first_col >= job.columns) return;
    const float wd = pf_divisor<S>(a, job, 0);
    float* t = scratch + warp * 16 * stride;
#pragma unroll
    for (int m = 0; m < S::mmas_tokens; ++m) {
        const int base = first_col + m * 16;
        if (base >= job.columns) break;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int fc = lane / 4 + p * 8, col = base + fc;
            const PfScale sc(col < job.columns ? coef_of[col] : 0.0f, wd, a.in_div);
#pragma unroll
            for (int n = 0; n < S::mmas_rows; ++n)
                *reinterpret_cast<float2*>(t + fc * stride + n * 8 + (lane & 3) * 2) =
                    make_float2(sc(acc[m][0][n][2 * p]), sc(acc[m][0][n][2 * p + 1]));
        }
        __syncwarp();
#pragma unroll
        for (int idx = lane; idx < 16 * (rows / 4); idx += 32) {
            const int lc = idx / (rows / 4), row = (idx % (rows / 4)) * 4, col = base + lc;
            if (col < job.columns) {
                const float4 v = *reinterpret_cast<const float4*>(t + lc * stride + row);
                if (a.atomic_k > 0)
                    pf_add_on_grid(a.out + static_cast<long long>(rows_of[col] / a.atomic_k) * S::hidden + first_row + row, v);
                else
                    *reinterpret_cast<float4*>(a.out + static_cast<long long>(rows_of[col]) * S::hidden + first_row +
                                               row) = v;
            }
        }
        __syncwarp();
    }
}

template <class S>
constexpr int pf_epilogue_bytes() {
    return S::coalesced ? 16 * (S::warp_features + 4) * S::warps * static_cast<int>(sizeof(float)) : 0;
}

template <class S>
__global__ void __launch_bounds__(S::threads, 1) pf_kernel(const __grid_constant__ PfMaps maps, const __grid_constant__ PfArgs a) {
    constexpr int row_tiles = S::rows / S::features;
    const int tasks = *a.jobs * row_tiles;
    constexpr int chunk = S::persistent ? 2 : 1;
    const auto task_at = [&](int item) {
        return (static_cast<int>(blockIdx.x) + item / chunk * static_cast<int>(gridDim.x)) * chunk + item % chunk;
    };
    if (task_at(0) >= tasks) return;
    extern __shared__ uint8_t pf_raw[];
    uint8_t* buffer = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(pf_raw) + 1023) & ~uintptr_t(1023));
    auto& tile = *reinterpret_cast<PfTile<S>*>(buffer);
    __shared__ int rows_of[S::gate ? 1 : S::columns];
    __shared__ float coef_of[S::gate ? 1 : S::columns];
    if constexpr (!S::gate && !S::persistent) {
        const PfJob job = pf_job<S>(a, task_at(0));
        if (static_cast<int>(threadIdx.x) < job.columns) {
            const int pair = a.assignments[job.packed + threadIdx.x];
            rows_of[threadIdx.x] = pair;
            coef_of[threadIdx.x] = a.coefs[pair];
        }
    }
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < S::stages; ++s) {
            pf_mbar_init(&tile.full[s], 1);
            pf_mbar_init(&tile.empty[s], S::warps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        // The producer keeps the stage phase across tasks, so it fills the next task's stages as
        // soon as the consumers release them (during their epilogue too).
        if (threadIdx.x != 0) return;
        int epoch = 0;
        for (int i = 0, task; (task = task_at(i)) < tasks; ++i) {
            pf_produce<S>(tile, maps, pf_job<S>(a, task), epoch++);
            if constexpr (!S::persistent) break;
        }
        return;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32 - 1;
    constexpr int consumers = S::warps * 32;
    int epoch = 0;
    for (int i = 0, task; (task = task_at(i)) < tasks; ++i) {
        const PfJob job = pf_job<S>(a, task);
        float acc[S::mmas_tokens][S::branches][S::mmas_rows][4];
#pragma unroll
        for (int m = 0; m < S::mmas_tokens; ++m)
#pragma unroll
            for (int b = 0; b < S::branches; ++b)
#pragma unroll
                for (int n = 0; n < S::mmas_rows; ++n) acc[m][b][n][0] = acc[m][b][n][1] = acc[m][b][n][2] = acc[m][b][n][3] = 0.0f;
        if constexpr (!S::gate && S::persistent) {
            for (int c = threadIdx.x - 32; c < job.columns; c += consumers) {
                const int pair = a.assignments[job.packed + c];
                rows_of[c] = pair;
                coef_of[c] = a.coefs[pair];
            }
            asm volatile("bar.sync 1, %0;" ::"r"(consumers) : "memory");
        }
        pf_consume<S>(tile, job.row_begin, lane, warp, job.columns, acc, epoch++);
        if constexpr (S::gate) {
            pf_emit_gate<S>(a, job, lane, warp, acc);
        } else if constexpr (S::coalesced) {
            pf_emit_coalesced<S>(a, job, rows_of, coef_of, reinterpret_cast<float*>(buffer + sizeof(PfTile<S>)), lane,
                                 warp, acc);
        } else {
            pf_emit_down<S>(a, job, rows_of, coef_of, lane, warp, acc);
        }
        if constexpr (!S::gate && S::persistent) asm volatile("bar.sync 1, %0;" ::"r"(consumers) : "memory");
        if constexpr (!S::persistent) break;
    }
}

// ---- Host -------------------------------------------------------------------------------------

using PfEncodeTiled = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

// The driver's cuTensorMapEncodeTiled, looked up at run time (no link-time dependency on libcuda).
PfEncodeTiled pf_encoder() {
    static const PfEncodeTiled fn = []() -> PfEncodeTiled {
        void* f = nullptr;
        cudaDriverEntryPointQueryResult q;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess)
            return nullptr;
        return reinterpret_cast<PfEncodeTiled>(f);
    }();
    return fn;
}

// A byte tensor of rank 2 or 3: dims[0] bytes per row, strides of dims 1.. in bytes.
struct PfMapKey {
    const void* base;
    unsigned long long dims[3], strides[2];
    unsigned box[3];
    int rank, swizzle, promotion;
    bool operator==(const PfMapKey& o) const { return memcmp(this, &o, sizeof(*this)) == 0; }
};
struct PfMapHash {
    size_t operator()(const PfMapKey& k) const {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(&k);
        size_t h = 1469598103934665603ull;
        for (size_t i = 0; i < sizeof(k); ++i) h = (h ^ p[i]) * 1099511628211ull;
        return h;
    }
};

PfMapKey pf_key(const void* base, int rank, const unsigned long long* dims, const unsigned long long* strides,
                const unsigned* box, CUtensorMapSwizzle sw, CUtensorMapL2promotion l2) {
    PfMapKey k;
    memset(&k, 0, sizeof(k));
    k.base = base;
    k.rank = rank;
    for (int i = 0; i < rank; ++i) k.dims[i] = dims[i], k.box[i] = box[i];
    for (int i = 0; i + 1 < rank; ++i) k.strides[i] = strides[i];
    k.swizzle = static_cast<int>(sw);
    k.promotion = static_cast<int>(l2);
    return k;
}

bool pf_encode_key(CUtensorMap* out, const PfMapKey& k) {
    const PfEncodeTiled enc = pf_encoder();
    if (!enc) return false;
    cuuint64_t dims[3], strides[2];
    cuuint32_t box[3], elem[3] = {1, 1, 1};
    for (int i = 0; i < k.rank; ++i) dims[i] = k.dims[i], box[i] = k.box[i];
    for (int i = 0; i + 1 < k.rank; ++i) strides[i] = k.strides[i];
    return enc(out, CU_TENSOR_MAP_DATA_TYPE_UINT8, static_cast<cuuint32_t>(k.rank), const_cast<void*>(k.base), dims,
               strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE, static_cast<CUtensorMapSwizzle>(k.swizzle),
               static_cast<CUtensorMapL2promotion>(k.promotion), CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// Weights are immutable and scratch pointers recur: maps are encoded once per key.
bool pf_map(CUtensorMap* out, const PfMapKey& k) {
    static std::mutex mu;
    static std::unordered_map<PfMapKey, CUtensorMap, PfMapHash> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(k);
    if (it == cache.end()) {
        CUtensorMap m;
        if (!pf_encode_key(&m, k)) return false;
        if (cache.size() > 4096) cache.clear();
        it = cache.emplace(k, m).first;
    }
    *out = it->second;
    return true;
}

struct PfBank {
    const uint8_t* records;
    const uint8_t* slots;
    long long record_bytes, slot_bytes;
    int slot_count, experts;
};

// Weight maps of the matrix at `off` ([n, K]) over the records and the slots: codes as [K / 2, n,
// experts] boxes of code_bytes x features, scales as [16, n K / 256, experts] boxes of
// scale_box_rows 16-byte rows (four k64 tiles' scales of 32 rows each per 512 bytes).
template <class S>
bool pf_weight_maps(PfMaps& maps, int b, const PfBank& bank, long long off, CUtensorMapL2promotion l2) {
    constexpr auto sw = S::step_k == 128 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
    constexpr unsigned long long n = S::rows, K = S::k;
    for (int src = 0; src < 2; ++src) {
        const uint8_t* base = (src ? bank.slots : bank.records) + off;
        const unsigned long long count = src ? (bank.slot_count > 0 ? bank.slot_count : 1) : bank.experts;
        const unsigned long long stride = src ? bank.slot_bytes : bank.record_bytes;
        const unsigned long long cd[3] = {K / 2, n, count}, cs[2] = {K / 2, stride};
        const unsigned cb[3] = {S::code_bytes, S::features, 1};
        const unsigned long long sd[3] = {16, n * K / 256, count}, ss[2] = {16, stride};
        const unsigned sb[3] = {16, S::scale_box_rows, 1};
        if (!pf_map(&maps.codes[b][src], pf_key(base, 3, cd, cs, cb, sw, l2)) ||
            !pf_map(&maps.scales[b][src],
                    pf_key(base + pf_align256(static_cast<long long>(n * K / 2)), 3, sd, ss, sb, CU_TENSOR_MAP_SWIZZLE_NONE, l2)))
            return false;
    }
    return true;
}

int pf_sms() {
    static const int sms = [] {
        int n = 0;
        return cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess ? n : 0;
    }();
    return sms;
}

// One contraction: `in` codes [prows, K / 2] and `in_scales` [prows, input_scale_stride]; jobs_ub
// bounds the jobs pf_scan publishes.
template <class S>
int pf_contract(const PfArgs& a, const PfBank& bank, const long long (&off)[2], const uint8_t* in,
                const uint8_t* in_scales, long long prows, int jobs_ub) {
    constexpr auto sw = S::step_k == 128 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
    constexpr auto l2 = S::gate || !S::persistent ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE;
    PfMaps maps;
    memset(&maps, 0, sizeof(maps));
    {
        const unsigned long long d[2] = {S::k / 2, static_cast<unsigned long long>(prows)}, s[1] = {S::k / 2};
        const unsigned b[2] = {S::code_bytes, S::columns};
        if (!pf_map(&maps.input, pf_key(in, 2, d, s, b, sw, CU_TENSOR_MAP_L2_PROMOTION_NONE))) return VELOX_ERR_UNSUPPORTED;
    }
    {
        const unsigned long long d[2] = {S::input_scale_stride, static_cast<unsigned long long>(prows)},
                                 s[1] = {S::input_scale_stride};
        const unsigned b[2] = {16, S::columns};
        if (!pf_map(&maps.input_scales, pf_key(in_scales, 2, d, s, b, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE)))
            return VELOX_ERR_UNSUPPORTED;
    }
    for (int b = 0; b < S::branches; ++b)
        if (!pf_weight_maps<S>(maps, b, bank, off[b], l2)) return VELOX_ERR_UNSUPPORTED;
    constexpr int smem = static_cast<int>(sizeof(PfTile<S>)) + pf_epilogue_bytes<S>() + 1024;
    static_assert(smem <= 99 * 1024, "shared memory");
    static const cudaError_t attr = cudaFuncSetAttribute(pf_kernel<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (attr != cudaSuccess) return static_cast<int>(attr);
    const long long tasks = static_cast<long long>(jobs_ub) * (S::rows / S::features);
    long long blocks = tasks;
    if (S::persistent) {
        const long long cap = static_cast<long long>(S::blocks_per_sm) * pf_sms();
        blocks = (tasks + 1) / 2 < cap ? (tasks + 1) / 2 : cap;
    }
    if (blocks <= 0) return VELOX_ERR_UNSUPPORTED;
    pf_kernel<S><<<static_cast<unsigned>(blocks), S::threads, smem>>>(maps, a);
    return velox_launch_status();
}

// Tiles (NInfer's contract_h2048): Columns packed pairs per job by chunk size.
template <bool Gate, int Columns>
struct PfTiles;
template <>
struct PfTiles<true, 32> {
    using S = PfShape<true, 32, 64, 2, 2, 1, false, 128, false, 2>;
};
template <>
struct PfTiles<false, 32> {
    using S = PfShape<false, 32, 128, 2, 4, 1, false, 128, false, 2>;
};
template <>
struct PfTiles<true, 64> {
    using S = PfShape<true, 64, 64, 3, 2, 2, true, 128, false, 2>;
};
template <>
struct PfTiles<false, 64> {
    using S = PfShape<false, 64, 128, 2, 4, 2, false, 128, false, 2>;
};
template <>
struct PfTiles<true, 128> {
    using S = PfShape<true, 128, 64, 2, 2, 4, true, 256, false, 2>;
};
template <>
struct PfTiles<false, 128> {
    using S = PfShape<false, 128, 128, 2, 4, 2, true, 256, true, 2>;
};

int pf_columns(int rows) { return rows >= 512 ? 128 : rows >= 128 ? 64 : 32; }

// Scratch layout (byte offsets, 256-aligned): grouping, packed input and product planes (rows
// padded to kPfRowPad), the [pairs, H] contributions.
// Contributions go straight into y with atomics on kPfGrid unless VELOX_MOE_ATOMIC=0 (see
// velox_5090_moe_prefill); only that path needs the [pairs, H] rows in the scratch.
static bool pf_atomic() {
    static const bool atomic = [] {
        const char* e = getenv("VELOX_MOE_ATOMIC");
        return e == nullptr || e[0] != '0';
    }();
    return atomic;
}

struct PfScratch {
    long long hist, counts, offsets, cursors, jobs, job_experts, job_columns, assignments, packed_routes;
    long long in_codes, in_scales, prod_codes, prod_scales, out, total;
    long long prows;
    int tiles, jobs_ub;
    PfScratch(int rows, int k, int experts) {
        const long long pairs = static_cast<long long>(rows) * k;
        const int columns = pf_columns(rows);
        tiles = static_cast<int>((pairs + kPfHistPairs - 1) / kPfHistPairs);
        jobs_ub = static_cast<int>(pairs / columns + (pairs < experts ? pairs : experts));
        prows = (pairs + kPfRowPad - 1) / kPfRowPad * kPfRowPad;
        long long at = 0;
        auto take = [&](long long bytes) {
            const long long here = at;
            at += pf_align256(bytes);
            return here;
        };
        hist = take(4LL * tiles * experts);
        counts = take(4LL * experts);
        offsets = take(4LL * (experts + 1));
        cursors = take(4LL * experts);
        jobs = take(4);
        job_experts = take(4LL * jobs_ub);
        job_columns = take(4LL * jobs_ub);
        assignments = take(4 * pairs);
        packed_routes = take(4 * pairs);
        in_codes = take(prows * (kPfHidden / 2));
        in_scales = take(prows * (kPfHidden / 16));
        prod_codes = take(prows * (kPfWidth / 2));
        prod_scales = take(prows * (kPfWidth / 16));
        // 256 MiB at 4096 rows x k 8: left out on the default atomic path.
        out = take(pf_atomic() ? 0 : 4 * pairs * kPfHidden);
        total = at;
    }
};

bool pf_supported(int rows, int k, int width, int hidden, int experts) {
    return rows > 16 && k >= 1 && k <= kPfMaxK && experts >= 1 && experts <= kPfMaxExperts && width == kPfWidth &&
           hidden == kPfHidden && static_cast<long long>(rows) * k <= (1 << 24);
}

template <int Columns>
int pf_run(const PfArgs& base, const PfBank& bank, const long long (&off)[3], const PfScratch& s, uint8_t* p, float gu,
           float dn) {
    PfArgs g = base;
    g.off[0] = off[0];
    g.off[1] = off[1];
    g.in_div = gu;
    g.prod_div = dn;
    const long long go[2] = {off[0], off[1]};
    if (int e = pf_contract<typename PfTiles<true, Columns>::S>(g, bank, go, p + s.in_codes, p + s.in_scales, s.prows, s.jobs_ub))
        return e;
    PfArgs d = base;
    d.off[0] = off[2];
    d.off[1] = off[2];
    d.in_div = dn;
    d.prod_div = dn;
    const long long dof[2] = {off[2], off[2]};
    return pf_contract<typename PfTiles<false, Columns>::S>(d, bank, dof, p + s.prod_codes, p + s.prod_scales, s.prows,
                                                            s.jobs_ub);
}

// ---- Staging tier: experts in system RAM at prefill widths ----------------------------------
//
// TMA cannot stream pinned mapped system RAM fast (small boxes over PCIe: 20K-token prefill 1.0K
// tok/s, vs 4.6K on the portable path), so experts without a device slot are first copied into a
// device staging buffer indexed by expert: stage[e] is record e, and the kernels read it as their
// "records" (source 0, coordinate = expert), unchanged. Two buffers alternate by layer: while
// layer l's GEMMs run, a copy kernel on a side stream fills layer l + 1's buffer with every expert
// of l + 1 without a slot (a prefill chunk of >= VELOX_MOE_STAGE_PREFETCH_ROWS rows selects nearly
// all of them). A copy kernel, not the copy engine: under WSL2 a kernel's 16-byte loads of mapped
// memory reach 26.7 GB/s with 16 blocks, cudaMemcpyAsync 13-17 GB/s.
//
// tags[e] names the layer whose record stage[e] holds (0: none). In stream, before each layer's
// GEMMs, a fixup pass copies every expert the chunk selected that has no slot and is not tagged
// for this layer: the first chunk, small chunks (no prefetch), and experts the cache evicted
// after the prefetch. Records never change, so a tag match means stage[e] is exact; residency
// never changes results. VELOX_MOE_STAGE=0 turns the tier off (system RAM experts then take the
// portable path again).

__global__ void pf_stage(const uint8_t* __restrict__ records, const float* __restrict__ map, const int* __restrict__ counts,
                         int experts, long long record_bytes, uint8_t* __restrict__ stage, unsigned* tags, unsigned tag) {
    for (int e = blockIdx.x; e < experts; e += gridDim.x) {
        const int slot = static_cast<int>(__float_as_uint(map[e]));
        if (slot >= 0 || tags[e] == tag || (counts != nullptr && counts[e] == 0)) continue;  // uniform per block
        const int4* src = reinterpret_cast<const int4*>(records + e * record_bytes);
        int4* dst = reinterpret_cast<int4*>(stage + e * record_bytes);
        for (long long i = threadIdx.x; i < record_bytes / 16; i += blockDim.x) dst[i] = src[i];
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            tags[e] = tag;
        }
        __syncthreads();
    }
}

struct PfStageLayer {
    unsigned tag;           // 1 + first-seen order of the layer's map
    const uint8_t* records;
    const float* next_map;  // the layer the last chunk ran after this one
};

struct PfStage {
    std::mutex mu;
    bool reserved = false, failed = false;
    // The buffers are the first slots of the expert cache; `active`: they are the tier's now
    // (velox_5090_moe_stage_lend), not holding cached experts. Buffers of its own: always active.
    bool in_slots = false, active = true;
    // Every expert has a slot (velox_5090_moe_stage_whole): the kernels never read `records`.
    bool whole = false;
    int experts = 0;
    long long record_bytes = 0;
    uint8_t* buf[2] = {nullptr, nullptr};
    unsigned* tags[2] = {nullptr, nullptr};
    cudaStream_t side = nullptr;
    cudaEvent_t go = nullptr, ready[2] = {nullptr, nullptr};
    bool pending[2] = {false, false};
    std::unordered_map<const float*, PfStageLayer> layers;
    const float* last_map = nullptr;
};

PfStage& pf_stage_state() {
    static PfStage s;
    return s;
}

bool pf_stage_enabled() {
    static const bool on = [] {
        const char* v = getenv("VELOX_MOE_STAGE");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

int pf_prefetch_rows() {
    static const int rows = [] {
        const char* v = getenv("VELOX_MOE_STAGE_PREFETCH_ROWS");
        return v != nullptr ? atoi(v) : 2048;
    }();
    return rows;
}

bool pf_is_host_mapped(const void* p) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, p) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost && attr.devicePointer == p;
}

// Stages layer `map`'s experts for this chunk (counts: the chunk's selections per expert) and
// starts the next layer's prefetch. Returns the buffer the kernels read as records, or nullptr
// (caller declines). Called with the routing kernels already queued.
const uint8_t* pf_stage_layer(const uint8_t* records, const float* map, const int* counts, int experts,
                              long long record_bytes, int rows) {
    PfStage& s = pf_stage_state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.reserved || !(s.active || s.whole) || experts > s.experts || record_bytes != s.record_bytes) return nullptr;
    auto it = s.layers.find(map);
    if (it == s.layers.end())
        it = s.layers.emplace(map, PfStageLayer{static_cast<unsigned>(s.layers.size() + 1), records, nullptr}).first;
    if (s.last_map != nullptr && s.last_map != map) s.layers[s.last_map].next_map = map;
    s.last_map = map;
    const PfStageLayer& L = it->second;
    const int b = static_cast<int>(L.tag % 2);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(cudaStreamPerThread, &cap);
    const bool capturing = cap != cudaStreamCaptureStatusNone;
    // Nothing to copy. A recorded graph keeps the pass: it may replay once experts have left.
    if (s.whole && !capturing) return s.buf[b];
    if (s.pending[b] && !capturing) {
        cudaStreamWaitEvent(cudaStreamPerThread, s.ready[b], 0);
        s.pending[b] = false;
    }
    pf_stage<<<64, 512>>>(records, map, counts, experts, record_bytes, s.buf[b], s.tags[b], L.tag);
    if (!capturing && rows >= pf_prefetch_rows() && L.next_map != nullptr) {
        auto nx = s.layers.find(L.next_map);
        const int nb = nx == s.layers.end() ? b : static_cast<int>(nx->second.tag % 2);
        if (nb != b && !s.pending[nb]) {
            // After everything queued so far (the previous layer, which read buffer nb, and any
            // cache moves), before this layer's GEMMs: they overlap the copy.
            cudaEventRecord(s.go, cudaStreamPerThread);
            cudaStreamWaitEvent(s.side, s.go, 0);
            pf_stage<<<16, 512, 0, s.side>>>(nx->second.records, L.next_map, nullptr, experts, record_bytes, s.buf[nb],
                                              s.tags[nb], nx->second.tag);
            cudaEventRecord(s.ready[nb], s.side);
            s.pending[nb] = true;
        }
    }
    return velox_launch_status() == 0 ? s.buf[b] : nullptr;
}

}  // namespace

// Reserves the staging tier for experts in system RAM (pinned, mapped) at prefill widths:
// two device buffers of `experts` records. 1 when the tier serves `records` (now or from an
// earlier call with the same shape), 0 otherwise. Call before sizing workspaces: the buffers are
// device memory the budget must see. `slots` non-null: the buffers are the first 2 x `experts`
// records there instead (lent by the expert cache); 2 when they were placed so.
VELOX_API int velox_5090_moe_stage_reserve(const void* records, long long record_bytes, int experts, uint8_t* slots) {
    if (!pf_stage_enabled() || !pf_is_host_mapped(records) || record_bytes % 16 != 0 || experts <= 0 ||
        experts > kPfMaxExperts)
        return 0;
    PfStage& s = pf_stage_state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.reserved) return experts <= s.experts && record_bytes == s.record_bytes ? 1 : 0;
    if (s.failed) return 0;
    const size_t bytes = static_cast<size_t>(experts) * record_bytes;
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    bool ok = true;
    for (int b = 0; b < 2 && ok; ++b) {
        if (slots != nullptr)
            s.buf[b] = slots + b * bytes;
        else
            ok = cudaMalloc(&s.buf[b], bytes) == cudaSuccess;
        ok = ok && cudaMalloc(&s.tags[b], experts * sizeof(unsigned)) == cudaSuccess &&
             cudaMemset(s.tags[b], 0, experts * sizeof(unsigned)) == cudaSuccess &&
             cudaEventCreateWithFlags(&s.ready[b], cudaEventDisableTiming) == cudaSuccess;
    }
    ok = ok && cudaStreamCreateWithPriority(&s.side, cudaStreamNonBlocking, hi) == cudaSuccess &&
         cudaEventCreateWithFlags(&s.go, cudaEventDisableTiming) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        for (int b = 0; b < 2; ++b) {
            if (s.buf[b] && slots == nullptr) cudaFree(s.buf[b]);
            if (s.tags[b]) cudaFree(s.tags[b]);
            s.buf[b] = nullptr;
            s.tags[b] = nullptr;
        }
        s.failed = true;
        fprintf(stderr, "moe prefill staging: could not reserve 2 x %.1f MiB; system RAM experts take the portable path\n",
                bytes / 1048576.0);
        return 0;
    }
    s.reserved = true;
    s.in_slots = slots != nullptr;
    s.experts = experts;
    s.record_bytes = record_bytes;
    fprintf(stderr, "moe prefill staging: 2 x %d records (%.1f MiB %s) for experts in system RAM\n", experts,
            2.0 * bytes / 1048576.0, s.in_slots ? "lent by the expert slots" : "device");
    return s.in_slots ? 2 : 1;
}

// Buffers lent by the expert slots: lend 1 hands them to the tier (no map names those slots any
// more), 0 gives them back. Stream-ordered: work queued before either call still sees the old
// owner's bytes, and a prefetch in flight on the side stream lands before the slots are reused.
VELOX_API int velox_5090_moe_stage_lend(int lend) {
    PfStage& s = pf_stage_state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.reserved || !s.in_slots || s.active == (lend != 0)) return 0;
    for (int b = 0; b < 2; ++b) {
        if (s.pending[b]) {
            if (cudaError_t e = cudaStreamWaitEvent(cudaStreamPerThread, s.ready[b], 0)) return static_cast<int>(e);
            s.pending[b] = false;
        }
        // Whatever the tags name was (or is about to be) overwritten.
        if (cudaError_t e = cudaMemsetAsync(s.tags[b], 0, s.experts * sizeof(unsigned), cudaStreamPerThread))
            return static_cast<int>(e);
    }
    s.active = lend != 0;
    return 0;
}

// whole 1: every expert of every bank the tier serves has a slot, until the next call with 0.
VELOX_API void velox_5090_moe_stage_whole(int whole) {
    PfStage& s = pf_stage_state();
    std::lock_guard<std::mutex> lock(s.mu);
    s.whole = whole != 0;
}

// Bytes of scratch velox_5090_moe_prefill needs; 0 when it does not cover the shape.
VELOX_API long long velox_5090_moe_prefill_scratch(int rows, int k, int width, int hidden, int experts) {
    if (!pf_supported(rows, k, width, hidden, experts)) return 0;
    return PfScratch(rows, k, experts).total;
}

// 1 when the kernels can read records at `p`: device memory (TMA reads them directly), or
// system RAM the staging tier serves (velox_5090_moe_stage_reserve succeeded for it); 0 otherwise.
VELOX_API int velox_5090_moe_prefill_device(const void* p) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, p) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    if (attr.type == cudaMemoryTypeDevice) return 1;
    if (attr.type != cudaMemoryTypeHost || attr.devicePointer != p) return 0;
    PfStage& s = pf_stage_state();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.reserved ? 1 : 0;
}

// moe_experts at prefill widths for NVFP4 gate, up and down at the given record offsets (16-byte
// aligned), every expert in device memory (records on the device, or a slot): hidden 2048, width
// 512, rows > 16, k <= 64, experts <= 1024. x and the SwiGLU product are quantized to NVFP4 with
// divisors gate_up_divisor and down_divisor (ActQuant::Nvfp4). VELOX_ERR_UNSUPPORTED for anything
// else (the caller falls back).
VELOX_API int velox_5090_moe_prefill(const float* x, const float* ids, const float* wts, const uint8_t* records,
                                     const uint8_t* slots, const float* map, long long record_bytes, long long slot_bytes,
                                     int slot_count, long long gate_off, long long up_off, long long down_off, int width,
                                     int hidden, int rows, int k, int experts, float gate_up_divisor, float down_divisor,
                                     float* y, void* scratch, int add) {
    if (!pf_supported(rows, k, width, hidden, experts) || (gate_off | up_off | down_off) % 16 != 0 ||
        (record_bytes | slot_bytes) % 16 != 0 || slot_count < 0 || reinterpret_cast<uintptr_t>(scratch) % 256 != 0 ||
        reinterpret_cast<uintptr_t>(x) % 16 != 0 || reinterpret_cast<uintptr_t>(y) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(records) % 16 != 0 || reinterpret_cast<uintptr_t>(slots) % 16 != 0 ||
        !velox_5090_moe_prefill_device(records) || pf_encoder() == nullptr || pf_sms() <= 0)
        return VELOX_ERR_UNSUPPORTED;
    const PfScratch s(rows, k, experts);
    auto* p = static_cast<uint8_t*>(scratch);
    const int pairs = rows * k, columns = pf_columns(rows);
    int* hist = reinterpret_cast<int*>(p + s.hist);
    int* counts = reinterpret_cast<int*>(p + s.counts);
    int* offsets = reinterpret_cast<int*>(p + s.offsets);
    int* cursors = reinterpret_cast<int*>(p + s.cursors);
    int* jobs = reinterpret_cast<int*>(p + s.jobs);
    int* job_experts = reinterpret_cast<int*>(p + s.job_experts);
    int* job_columns = reinterpret_cast<int*>(p + s.job_columns);
    int* assignments = reinterpret_cast<int*>(p + s.assignments);
    int* packed_routes = reinterpret_cast<int*>(p + s.packed_routes);
    float* out = reinterpret_cast<float*>(p + s.out);
    pf_count<<<s.tiles, 256, sizeof(int) * experts>>>(ids, pairs, experts, hist);
    pf_scan<<<1, 1024>>>(hist, s.tiles, experts, columns, counts, offsets, cursors, job_experts, job_columns, jobs);
    pf_pack<<<(pairs + 255) / 256, 256>>>(ids, pairs, experts, cursors, assignments, packed_routes);
    pf_quant_x<<<rows, kPfHidden / 16>>>(x, k, gate_up_divisor, packed_routes, p + s.in_codes, p + s.in_scales);
    if (int e = velox_launch_status()) return e;
    // Experts in system RAM: the kernels read the staged copies (counts: this chunk's selections).
    if (pf_is_host_mapped(records)) {
        records = pf_stage_layer(records, map, counts, experts, record_bytes, rows);
        if (records == nullptr) return VELOX_ERR_UNSUPPORTED;
    }
    const PfBank bank{records, slots, record_bytes, slot_bytes, slot_count, experts};
    PfArgs a{};
    a.map = map;
    a.records = records;
    a.slots = slots;
    a.record_bytes = record_bytes;
    a.slot_bytes = slot_bytes;
    a.counts = counts;
    a.offsets = offsets;
    a.job_experts = job_experts;
    a.job_columns = job_columns;
    a.jobs = jobs;
    a.assignments = assignments;
    a.coefs = wts;
    a.product = p + s.prod_codes;
    a.product_scales = p + s.prod_scales;
    // Contributions go straight into y with float atomics, as NInfer adds them: no [pairs, H] round
    // trip and no pf_sum. Rounded to kPfGrid first, they add exactly, so the order the atomics land
    // in does not show. VELOX_MOE_ATOMIC=0: unrounded per-pair rows, added in route order by pf_sum.
    const bool atomic = pf_atomic();
    a.out = atomic ? y : out;
    a.atomic_k = atomic ? k : 0;
    // add: y already holds what the sum goes onto (the gated shared expert): no clearing pass.
    if (atomic && !add) cudaMemsetAsync(y, 0, static_cast<size_t>(rows) * kPfHidden * sizeof(float));
    if (atomic && add) {
        const long long n = static_cast<long long>(rows) * (kPfHidden / 4);
        pf_grid<<<velox_grid_1d(n, 256), 256>>>(reinterpret_cast<float4*>(y), n);
    }
    const long long off[3] = {gate_off, up_off, down_off};
    int e;
    switch (columns) {
        case 32: e = pf_run<32>(a, bank, off, s, p, gate_up_divisor, down_divisor); break;
        case 64: e = pf_run<64>(a, bank, off, s, p, gate_up_divisor, down_divisor); break;
        default: e = pf_run<128>(a, bank, off, s, p, gate_up_divisor, down_divisor); break;
    }
    if (e) return e;
    if (atomic) return velox_launch_status();
    const unsigned blocks = velox_grid_1d(static_cast<long long>(rows) * (kPfHidden / 4), 256);
    if (add)
        pf_sum<true><<<blocks, 256>>>(out, ids, rows, k, experts, y);
    else
        pf_sum<<<blocks, 256>>>(out, ids, rows, k, experts, y);
    return velox_launch_status();
}
