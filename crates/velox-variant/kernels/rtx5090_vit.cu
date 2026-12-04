// RTX 5090 fused ViT encoder layer (Backend::vit_layers: FG-CLIP 2 / SigLIP towers; vit_layers_rope:
// the Qwen3.5 vision tower, 2D RoPE on q / k, head_dim 72, FFN 4304): FP8 row-scaled
// weights x MXFP8 activations (E4M3, one UE8M0 scale per 32 columns) on block-scaled MMA, with
// every elementwise step and every activation quantization fused into the kernel that produces
// the values, so no f32 / bf16 [tokens, width] intermediate is written and re-read:
//
//   ln_quant      x (f32)         -> layer_norm -> MX codes                            (LN1, LN2)
//   gemm<QKV>     codes x Wqkv    -> + q|k|v bias -> f16 [tokens, 3h]
//   vit_attn      f16 q|k|v       -> softmax(q k^T / 8) v per head and image -> MX codes
//   gemm<RES>     codes x Wout    -> + bias, x += (f32 residual stream, in place)
//   gemm<GELU>    codes x Wfc1    -> + bias, gelu_tanh -> MX codes [tokens, inter]
//   gemm<RES>     (fc2)
//
// The GEMM is the cp.async / ldmatrix / mma.sync kind::mxf8f6f4 loop of rtx5090_gemm.cu on
// 128 x 128 tiles: activation block scales go to the MMA (full rate, FP32 accumulation), weight
// row scales are applied in the epilogue. A 32-column block's scale is the smallest power of two
// that maps its max to <= 448, so codes never saturate.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <type_traits>

#include "velox_common.cuh"

namespace {

__device__ __forceinline__ uint8_t to_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src),
                 "r"(valid ? 16 : 0));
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
__device__ __forceinline__ void ldmatrix_x4_t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
// A carries MX block scales (UE8M0, one per row per 32 k): with thread-id selector 0, lane 4g
// supplies row g and lane 4g + 1 row g + 8 (measured on sm_120a), byte `bid` of `sfa`. B is unit.
__device__ __forceinline__ void mma_fp8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sfa,
                                        uint16_t bid) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(bid), "h"((uint16_t)0),
          "r"(0x7f7f7f7fu), "h"((uint16_t)0), "h"((uint16_t)0));
}

// MX scale for a 32-value block with max |v| = amax: the smallest power of two 2^e with
// amax / 2^e <= 448 (E4M3 max), as the biased UE8M0 byte; `inv` = 2^-e (exact).
__device__ __forceinline__ uint32_t mx_scale(float amax, float& inv) {
    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
    uint32_t e = (bits >> 23) + ((bits & 0x7fffffu) != 0u);  // ceil(log2), biased by 127
    e = e > 253u ? 253u : e;
    inv = __uint_as_float((254u - e) << 23);
    return e;
}
__device__ __forceinline__ uint32_t e4m3x2(float a, float b) {
    return static_cast<uint32_t>(to_e4m3(a)) | (static_cast<uint32_t>(to_e4m3(b)) << 8);
}
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

// Bytes per row of MX scales for `width` columns: ceil(width / 32), rounded up to 4 so a GEMM reads
// a k tile's scales as one aligned word (equals width / 32 for widths that are multiples of 128).
__host__ __device__ __forceinline__ int sf_stride(int width) { return (width + 127) / 128 * 4; }

// ---------------------------------------------------------------------------------------------
// Activations are MXFP8: E4M3 codes [rows, width] and one UE8M0 scale per row and 32 columns
// ([rows, width / 32] bytes), produced by the kernel that computes them (layer norm, attention,
// fc1 epilogue) and consumed by the MMA's block scaling. Rows past `rows` are never read (the GEMM
// zero-fills them).

// One warp per row; lane owns elements lane*4 + 128*j .. +3, so a 32-column block is 8 lanes.
template <int PER>  // values per lane: width / 32
__device__ __forceinline__ void store_row_codes(const float (&v)[PER], int lane, uint8_t* out, uint8_t* sf) {
#pragma unroll
    for (int j = 0; j < PER / 4; ++j) {
        float amax = fmaxf(fmaxf(fabsf(v[4 * j]), fabsf(v[4 * j + 1])), fmaxf(fabsf(v[4 * j + 2]), fabsf(v[4 * j + 3])));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        float inv;
        const uint32_t e = mx_scale(amax, inv);
        const uint32_t w = e4m3x2(v[4 * j] * inv, v[4 * j + 1] * inv) | (e4m3x2(v[4 * j + 2] * inv, v[4 * j + 3] * inv) << 16);
        *reinterpret_cast<uint32_t*>(out + j * 128 + lane * 4) = w;
        if ((lane & 7) == 0) sf[j * 4 + (lane >> 3)] = static_cast<uint8_t>(e);
    }
}

// One FP32 scale for the whole row (amax / 448, the operations of quant_fp8_kernel), block scales
// all 1: the row's largest value -- in a ViT residual stream usually one of a few outlier channels
// that dominate the next product -- is then exact, which a power-of-two block scale cannot promise.
template <int PER>
__device__ __forceinline__ void store_row_codes_rowscale(const float (&v)[PER], int lane, uint8_t* out, uint8_t* sf,
                                                         float* row_scale) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) amax = fmaxf(amax, fabsf(v[i]));
    amax = velox_warp_max(amax);
    const float scale = __fdiv_rn(amax, 448.0f);
    const float inv = scale > 0.0f ? __fdiv_rn(1.0f, scale) : 0.0f;
#pragma unroll
    for (int j = 0; j < PER / 4; ++j) {
        const uint32_t w = e4m3x2(__fmul_rn(v[4 * j], inv), __fmul_rn(v[4 * j + 1], inv)) |
                           (e4m3x2(__fmul_rn(v[4 * j + 2], inv), __fmul_rn(v[4 * j + 3], inv)) << 16);
        *reinterpret_cast<uint32_t*>(out + j * 128 + lane * 4) = w;
    }
    if (lane < PER / 4) sf[lane * 4] = 127, sf[lane * 4 + 1] = 127, sf[lane * 4 + 2] = 127, sf[lane * 4 + 3] = 127;
    if (lane == 0) *row_scale = scale;
}

// x: [rows, W] f32 -> layer norm (population variance) -> codes [rows, W], block scales
// [rows, W / 32]; with `row_scale`, one FP32 scale per row instead (store_row_codes_rowscale).
template <int W>
__global__ void ln_quant_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                                int rows, float eps, uint8_t* __restrict__ codes, uint8_t* __restrict__ sf,
                                float* __restrict__ row_scale) {
    constexpr int PER = W / 32;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (row >= rows) return;
    uint8_t* out = codes + static_cast<long long>(row) * W;
    const float* xr = x + static_cast<long long>(row) * W;
    float v[PER];
#pragma unroll
    for (int j = 0; j < PER / 4; ++j) {
        const float4 t = *reinterpret_cast<const float4*>(xr + j * 128 + lane * 4);
        v[4 * j] = t.x, v[4 * j + 1] = t.y, v[4 * j + 2] = t.z, v[4 * j + 3] = t.w;
    }
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) s += v[i];
    const float mean = velox_warp_sum(s) / W;
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const float d = v[i] - mean;
        ss += d * d;
    }
    const float inv = rsqrtf(velox_warp_sum(ss) / W + eps);
#pragma unroll
    for (int j = 0; j < PER / 4; ++j) {
        const float4 tw = *reinterpret_cast<const float4*>(w + j * 128 + lane * 4);
        const float4 tb = *reinterpret_cast<const float4*>(b + j * 128 + lane * 4);
        v[4 * j] = (v[4 * j] - mean) * inv * tw.x + tb.x;
        v[4 * j + 1] = (v[4 * j + 1] - mean) * inv * tw.y + tb.y;
        v[4 * j + 2] = (v[4 * j + 2] - mean) * inv * tw.z + tb.z;
        v[4 * j + 3] = (v[4 * j + 3] - mean) * inv * tw.w + tb.w;
    }
    if (row_scale)
        store_row_codes_rowscale<PER>(v, lane, out, sf + static_cast<long long>(row) * sf_stride(W), row_scale + row);
    else
        store_row_codes<PER>(v, lane, out, sf + static_cast<long long>(row) * sf_stride(W));
}

// ---------------------------------------------------------------------------------------------
// GEMM: y[t, n] = (sum_k a[t, k] w[row_begin + n, k]) * a_scale[t] * w_scale[row_begin + n] + bias[n],
// then the epilogue. 128 x 128 tiles, 8 warps of 64 x 32, BK = 64 bytes per stage, 4 stages.

#ifndef VIT_MINB
#define VIT_MINB 2
#endif
#ifndef VIT_ST
#define VIT_ST 4
#endif
#ifndef VIT_BK
#define VIT_BK 64
#endif
constexpr int BM = 128, BN = 128, BK = VIT_BK, ST = VIT_ST, WM = 2, WN = 4, MT = 4, NT = 4, KS = BK / 32;
// The GEMM kernel takes its rows per warp tile (MTT x 16) as a parameter: 64-row tiles (MTT 2)
// for narrow, short-K products whose 128-row grid leaves the last wave mostly empty.
constexpr int GEMM_THREADS = WM * WN * 32;

enum Epi { kQkv = 0, kRes = 1, kGelu = 2 };

struct GemmArgs {
    const uint8_t* a;        // [m, k] MX codes
    const uint8_t* a_sf;     // [m, k / 32] UE8M0 scales
    const float* a_scale;    // [m] FP32 row scales applied in the epilogue, or null (1)
    const uint8_t* w;        // parent payload: [parent_rows, k] codes, then BF16 row scales at align256
    long long parent_rows;
    long long row_begin;
    int n;                   // output columns (view rows)
    int m;
    int k;
    const float* bias0;      // bias of columns [0, n0_len) (QKV: q, k, v biases of h each)
    const float* bias1;
    const float* bias2;
    int split;               // QKV: h (columns per bias); else n
    void* y;                 // QKV: f16 [m, n]; RES: f32 [m, n] (+=); GELU: MX codes [m, n]
    uint8_t* y_sf;           // GELU: [m, n / 32] scales
};

template <int MTT>
struct GemmSmem {
    static constexpr int TBM = WM * MTT * 16;
    uint8_t a[ST][TBM * BK];
    uint8_t b[ST][BN * BK];
};

// 16-byte chunk c of row r lives at chunk c ^ ((r >> 1) & 3) for 64-byte rows and c ^ (r & 7)
// for 128-byte rows (see rtx5090_gemm.cu): ldmatrix over 8 rows is conflict-free either way.
__device__ __forceinline__ int swz64(int row, int byte) {
    constexpr int chunks = BK / 16;
    const int x = BK == 64 ? (row >> 1) & 3 : row & 7;
    return row * BK + ((((byte >> 4) ^ x) & (chunks - 1)) << 4) + (byte & 15);
}

template <int MTT>
__device__ __forceinline__ void gemm_load(GemmSmem<MTT>& s, const GemmArgs& p, int stage, int kt, int m0, int n0) {
    constexpr int CH = BK / 16;
    const int kbyte = kt * BK;
#pragma unroll
    for (int idx = threadIdx.x; idx < GemmSmem<MTT>::TBM * CH; idx += GEMM_THREADS) {
        const int row = idx / CH, c = idx % CH;
        // Past the last row or past k (the tail tile of a k no tile divides): zeros.
        const bool ok = m0 + row < p.m && kbyte + c * 16 < p.k;
        cp_async16(s.a[stage] + swz64(row, c * 16),
                   p.a + (ok ? static_cast<long long>(m0 + row) * p.k + kbyte + c * 16 : 0), ok);
    }
#pragma unroll
    for (int idx = threadIdx.x; idx < BN * CH; idx += GEMM_THREADS) {
        const int row = idx / CH, c = idx % CH;
        const bool ok = n0 + row < p.n && kbyte + c * 16 < p.k;
        const long long wr = p.row_begin + n0 + row;
        cp_async16(s.b[stage] + swz64(row, c * 16), p.w + (ok ? wr * p.k + kbyte + c * 16 : 0), ok);
    }
}

template <int EPI, int MTT>
__global__ void __launch_bounds__(GEMM_THREADS, VIT_MINB) vit_gemm_kernel(GemmArgs p) {
    constexpr int MT = MTT;
    extern __shared__ __align__(128) uint8_t smem_raw[];
    GemmSmem<MTT>& s = *reinterpret_cast<GemmSmem<MTT>*>(smem_raw);
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * GemmSmem<MTT>::TBM;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int kt_count = (p.k + BK - 1) / BK;
#pragma unroll
    for (int st = 0; st < ST - 1; ++st) {
        if (st < kt_count) gemm_load(s, p, st, st, m0, n0);
        cp_commit();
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
    constexpr int WROWS = MT * 16;
    // This lane's A scale rows (lanes 4g, 4g + 1 matter; see mma_fp8), a k tile (KS bytes) ahead.
    static_assert(KS == 2 || KS == 4, "BK 64 or 128");
    using SfWord = std::conditional_t<KS == 2, uint16_t, uint32_t>;
    const int kb = sf_stride(p.k), blocks = (p.k + 31) / 32;
    const int sf_row = m0 + wm * WROWS + (lane >> 2) + ((lane & 1) << 3);
    uint32_t sfa[MT], sfa_next[MT];
    auto load_sf = [&](int kt, uint32_t (&dst)[MT]) {
        // Blocks past k (the row's padding) scale by 1: their codes are zero-filled, but a stale
        // byte could be 0xff, which is NaN.
        uint32_t pad = 0;
#pragma unroll
        for (int j = 0; j < KS; ++j)
            if (kt * KS + j >= blocks) pad |= 0xffu << (8 * j);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int r = sf_row + mt * 16;
            const uint32_t w =
                r < p.m ? __ldg(reinterpret_cast<const SfWord*>(p.a_sf + static_cast<long long>(r) * kb + kt * KS))
                        : 0x7f7f7f7fu;
            dst[mt] = (w & ~pad) | (0x7f7f7f7fu & pad);
        }
    };
    load_sf(0, sfa);
    for (int i = 0; i < kt_count; ++i) {
        if (i + 1 < kt_count) load_sf(i + 1, sfa_next);
        cp_wait<ST - 2>();
        __syncthreads();
        const int next = i + ST - 1;
        if (next < kt_count) gemm_load(s, p, next % ST, next, m0, n0);
        cp_commit();
        const int st = i % ST;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            uint32_t af[MT][4], bf[NT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                ldmatrix_x4(af[mt], s.a[st] + swz64(wm * WROWS + mt * 16 + a_row, ks * 32 + a_byte));
#pragma unroll
            for (int nt = 0; nt < NT; nt += 2) {
                uint32_t t4[4];
                ldmatrix_x4(t4, s.b[st] + swz64(wn * (NT * 8) + nt * 8 + b_row, ks * 32 + b_byte));
                bf[nt][0] = t4[0], bf[nt][1] = t4[1], bf[nt + 1][0] = t4[2], bf[nt + 1][1] = t4[3];
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
                    mma_fp8(acc[mt][nt], af[mt], bf[nt][0], bf[nt][1], sfa[mt], static_cast<uint16_t>(ks));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) sfa[mt] = sfa_next[mt];
    }
    cp_wait<0>();

    // Epilogue: c0, c1 at (row g, cols 2q, 2q + 1); c2, c3 at row g + 8. n is even and the output
    // widths are multiples of 8, so a pair is either wholly in range or wholly out.
    const uint16_t* wscale =
        reinterpret_cast<const uint16_t*>(p.w + (p.parent_rows * p.k + 255) / 256 * 256) + p.row_begin;
    const int g = lane >> 2, q = lane & 3;
    if (EPI == kGelu) {
        // The warp's 32 columns are one MX block: a row's 8 values per lane, 4 lanes (q) per row.
        // Columns past n (a width no tile divides) are zero and not stored; n is even, so a pair
        // is wholly in range or wholly out.
        float f[NT][2], bb[NT][2];
        bool in[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int n = n0 + wn * (NT * 8) + nt * 8 + 2 * q;
            in[nt] = n < p.n;
            f[nt][0] = in[nt] ? __uint_as_float(static_cast<uint32_t>(wscale[n]) << 16) : 0.0f;
            f[nt][1] = in[nt] ? __uint_as_float(static_cast<uint32_t>(wscale[n + 1]) << 16) : 0.0f;
            bb[nt][0] = in[nt] ? p.bias0[n] : 0.0f, bb[nt][1] = in[nt] ? p.bias0[n + 1] : 0.0f;
        }
        uint8_t* codes = static_cast<uint8_t*>(p.y);
        const int blk = (n0 + wn * (NT * 8)) / 32, kbo = sf_stride(p.n);
        const bool blk_in = blk * 32 < p.n;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = m0 + wm * WROWS + mt * 16 + g + h * 8;
                const float xs = p.a_scale && t < p.m ? p.a_scale[t] : 1.0f;
                float v[NT][2], amax = 0.0f;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    v[nt][0] = gelu_tanh(acc[mt][nt][2 * h] * f[nt][0] * xs + bb[nt][0]);
                    v[nt][1] = gelu_tanh(acc[mt][nt][2 * h + 1] * f[nt][1] * xs + bb[nt][1]);
                    amax = fmaxf(amax, fmaxf(fabsf(v[nt][0]), fabsf(v[nt][1])));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                float inv;
                const uint32_t e = mx_scale(amax, inv);
                if (t >= p.m) continue;
                uint8_t* row = codes + static_cast<long long>(t) * p.n + n0 + wn * (NT * 8) + 2 * q;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
                    if (in[nt])
                        *reinterpret_cast<uint16_t*>(row + nt * 8) =
                            static_cast<uint16_t>(e4m3x2(v[nt][0] * inv, v[nt][1] * inv));
                if (q == 0 && blk_in) p.y_sf[static_cast<long long>(t) * kbo + blk] = static_cast<uint8_t>(e);
            }
        }
        return;
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int n = n0 + wn * (NT * 8) + nt * 8 + 2 * q;
        if (n >= p.n) continue;
        const float f0 = __uint_as_float(static_cast<uint32_t>(wscale[n]) << 16);
        const float f1 = __uint_as_float(static_cast<uint32_t>(wscale[n + 1]) << 16);
        float b0, b1;
        if (EPI == kQkv) {
            const int part = n / p.split, c = n - part * p.split;
            const float* bp = part == 0 ? p.bias0 : part == 1 ? p.bias1 : p.bias2;
            b0 = bp[c], b1 = bp[c + 1];
        } else {
            b0 = p.bias0[n], b1 = p.bias0[n + 1];
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = m0 + wm * WROWS + mt * 16 + g + h * 8;
                if (t >= p.m) continue;
                const float xs = p.a_scale ? p.a_scale[t] : 1.0f;
                const float v0 = acc[mt][nt][2 * h] * f0 * xs + b0;
                const float v1 = acc[mt][nt][2 * h + 1] * f1 * xs + b1;
                const long long o = static_cast<long long>(t) * p.n + n;
                if (EPI == kQkv) {
                    *reinterpret_cast<__half2*>(static_cast<__half*>(p.y) + o) = __floats2half2_rn(v0, v1);
                } else if (EPI == kRes) {
                    float2* y = reinterpret_cast<float2*>(static_cast<float*>(p.y) + o);
                    float2 r = *y;
                    r.x += v0, r.y += v1;
                    *y = r;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Attention: FlashAttention-2 on f16 tensor cores (rtx5090_vit_attn.cu's schedule), reading q | k | v
// straight from the QKV GEMM's packed f16 rows. HD 64: each head's output is two MX blocks, written
// as MX codes here. Other head dims (72: the Qwen3.5 vision tower) are padded to a multiple of 16
// for the MMAs (zero columns) and written as bf16, which quant_bf16_kernel turns into MX codes:
// their heads do not align with the 32-column MX blocks.

constexpr int A_BM = 64, A_BN = 64, A_WARPS = 4, A_THREADS = A_WARPS * 32;

template <int HD>
struct AttnDims {
    static constexpr int DP = (HD + 15) / 16 * 16;  // padded head dim
    static constexpr int SD = DP + 8;                // smem row (halves), conflict-free ldmatrix
    static constexpr int KSTEPS = DP / 16, NO = HD / 8;
};

template <int HD>
struct AttnSmem {
    __half k[2][A_BN * AttnDims<HD>::SD];
    __half v[2][A_BN * AttnDims<HD>::SD];
};

struct AttnArgs {
    const __half* qkv;     // [seqs * tokens, 3 * hidden]
    uint8_t* out;          // HD 64: [seqs * tokens, hidden] MX codes
    uint8_t* out_sf;       // HD 64: [seqs * tokens, sf_stride(hidden)] scales
    __nv_bfloat16* out_bf; // other HD: [seqs * tokens, hidden] bf16
    int tokens, heads, hidden;
    float scale_log2;
};

template <int HD>
__device__ __forceinline__ void attn_load(AttnSmem<HD>& s, const AttnArgs& p, int stage, int kt, int h) {
    constexpr int CH = HD / 8, SD = AttnDims<HD>::SD;
    const long long stride = 3LL * p.hidden;
    for (int idx = threadIdx.x; idx < A_BN * CH; idx += A_THREADS) {
        const int row = idx / CH, c = idx % CH;
        const int key = kt * A_BN + row;
        const bool ok = key < p.tokens;
        const long long base = (static_cast<long long>(blockIdx.z) * p.tokens + (ok ? key : 0)) * stride + h * HD + c * 8;
        cp_async16(s.k[stage] + row * SD + c * 8, p.qkv + base + p.hidden, ok);
        cp_async16(s.v[stage] + row * SD + c * 8, p.qkv + base + 2 * p.hidden, ok);
    }
}

template <int HD>
__global__ void __launch_bounds__(A_THREADS) vit_attn_kernel(AttnArgs p) {
    using Dm = AttnDims<HD>;
    constexpr int KSTEPS = Dm::KSTEPS, NO = Dm::NO, SD = Dm::SD, DP = Dm::DP;
    extern __shared__ __align__(128) uint8_t smem_raw[];
    AttnSmem<HD>& s = *reinterpret_cast<AttnSmem<HD>*>(smem_raw);
    const int h = blockIdx.y, t0 = blockIdx.x * A_BM;
    const long long seq_row = static_cast<long long>(blockIdx.z) * p.tokens;
    const long long stride = 3LL * p.hidden;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, q4 = lane & 3;
    const int r0 = t0 + warp * 16 + g, r1 = r0 + 8;
    if (DP != HD) {
        // The padding columns stay zero (the loads never write them).
        for (int idx = threadIdx.x; idx < 2 * A_BN * (DP - HD); idx += A_THREADS) {
            const int st = idx / (A_BN * (DP - HD)), r = idx % (A_BN * (DP - HD));
            const int row = r / (DP - HD), c = HD + r % (DP - HD);
            s.k[st][row * SD + c] = __float2half(0.0f);
            s.v[st][row * SD + c] = __float2half(0.0f);
        }
    }

    uint32_t qf[KSTEPS][4];
    {
        const __half* q0 = p.qkv + (seq_row + (r0 < p.tokens ? r0 : 0)) * stride + h * HD;
        const __half* q1 = p.qkv + (seq_row + (r1 < p.tokens ? r1 : 0)) * stride + h * HD;
#pragma unroll
        for (int ks = 0; ks < KSTEPS; ++ks) {
            const int c = ks * 16 + 2 * q4;
            const bool lo = c < HD, hi = c + 8 < HD;
            qf[ks][0] = r0 < p.tokens && lo ? *reinterpret_cast<const uint32_t*>(q0 + c) : 0u;
            qf[ks][1] = r1 < p.tokens && lo ? *reinterpret_cast<const uint32_t*>(q1 + c) : 0u;
            qf[ks][2] = r0 < p.tokens && hi ? *reinterpret_cast<const uint32_t*>(q0 + c + 8) : 0u;
            qf[ks][3] = r1 < p.tokens && hi ? *reinterpret_cast<const uint32_t*>(q1 + c + 8) : 0u;
        }
    }
    float o[NO][4];
#pragma unroll
    for (int i = 0; i < NO; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int n_tiles = (p.tokens + A_BN - 1) / A_BN;

    attn_load<HD>(s, p, 0, 0, h);
    cp_commit();
    for (int kt = 0; kt < n_tiles; ++kt) {
        const int st = kt & 1;
        if (kt + 1 < n_tiles) {
            attn_load<HD>(s, p, st ^ 1, kt + 1, h);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        float sc[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < KSTEPS; ++ks) {
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b[4];
                const int row = np * 16 + (lane & 7) + ((lane >> 4) << 3);
                ldmatrix_x4(b, s.k[st] + row * SD + ks * 16 + (((lane >> 3) & 1) << 3));
                mma_f16(sc[2 * np], qf[ks], b[0], b[1]);
                mma_f16(sc[2 * np + 1], qf[ks], b[2], b[3]);
            }
        }
        const int key0 = kt * A_BN;
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const bool ok = key0 + nt * 8 + 2 * q4 + e < p.tokens;
                sc[nt][e] = ok ? sc[nt][e] * p.scale_log2 : -INFINITY;
                sc[nt][2 + e] = ok ? sc[nt][2 + e] * p.scale_log2 : -INFINITY;
                mx0 = fmaxf(mx0, sc[nt][e]);
                mx1 = fmaxf(mx1, sc[nt][2 + e]);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float ref0 = mn0 == -INFINITY ? 0.0f : mn0, ref1 = mn1 == -INFINITY ? 0.0f : mn1;
        const float al0 = exp2f(m0 - ref0), al1 = exp2f(m1 - ref1);
        m0 = mn0, m1 = mn1;
        float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            sc[nt][0] = exp2f(sc[nt][0] - ref0);
            sc[nt][1] = exp2f(sc[nt][1] - ref0);
            sc[nt][2] = exp2f(sc[nt][2] - ref1);
            sc[nt][3] = exp2f(sc[nt][3] - ref1);
            ps0 += sc[nt][0] + sc[nt][1];
            ps1 += sc[nt][2] + sc[nt][3];
        }
        l0 = l0 * al0 + ps0;
        l1 = l1 * al1 + ps1;
#pragma unroll
        for (int i = 0; i < NO; ++i) {
            o[i][0] *= al0, o[i][1] *= al0;
            o[i][2] *= al1, o[i][3] *= al1;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t a[4] = {pack_h2(sc[2 * j][0], sc[2 * j][1]), pack_h2(sc[2 * j][2], sc[2 * j][3]),
                                   pack_h2(sc[2 * j + 1][0], sc[2 * j + 1][1]),
                                   pack_h2(sc[2 * j + 1][2], sc[2 * j + 1][3])};
            const int vrow = j * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
#pragma unroll
            for (int dn = 0; dn < DP / 16; ++dn) {
                uint32_t b[4];
                ldmatrix_x4_t(b, s.v[st] + vrow * SD + dn * 16 + ((lane >> 4) << 3));
                mma_f16(o[2 * dn], a, b[0], b[1]);
                if (2 * dn + 1 < NO) mma_f16(o[2 * dn + 1], a, b[2], b[3]);
            }
        }
        __syncthreads();
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, inv1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    if constexpr (HD != 64) {
#pragma unroll
        for (int nt = 0; nt < NO; ++nt) {
            const int c = h * HD + nt * 8 + 2 * q4;
            if (r0 < p.tokens)
                *reinterpret_cast<__nv_bfloat162*>(p.out_bf + (seq_row + r0) * p.hidden + c) =
                    __floats2bfloat162_rn(o[nt][0] * inv0, o[nt][1] * inv0);
            if (r1 < p.tokens)
                *reinterpret_cast<__nv_bfloat162*>(p.out_bf + (seq_row + r1) * p.hidden + c) =
                    __floats2bfloat162_rn(o[nt][2] * inv1, o[nt][3] * inv1);
        }
        return;
    } else {
    // The head's 64 columns are two MX blocks (nt 0..3, 4..7); a row's block spans the 4 lanes q4.
    const int kbo = sf_stride(p.hidden);
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int nt = blk * 4; nt < blk * 4 + 4; ++nt) {
            o[nt][0] *= inv0, o[nt][1] *= inv0, o[nt][2] *= inv1, o[nt][3] *= inv1;
            a0 = fmaxf(a0, fmaxf(fabsf(o[nt][0]), fabsf(o[nt][1])));
            a1 = fmaxf(a1, fmaxf(fabsf(o[nt][2]), fabsf(o[nt][3])));
        }
        a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, 1));
        a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, 2));
        a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, 1));
        a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, 2));
        float s0, s1;
        const uint32_t e0 = mx_scale(a0, s0), e1 = mx_scale(a1, s1);
#pragma unroll
        for (int nt = blk * 4; nt < blk * 4 + 4; ++nt) {
            const int c = h * HD + nt * 8 + 2 * q4;
            if (r0 < p.tokens)
                *reinterpret_cast<uint16_t*>(p.out + (seq_row + r0) * p.hidden + c) =
                    static_cast<uint16_t>(e4m3x2(o[nt][0] * s0, o[nt][1] * s0));
            if (r1 < p.tokens)
                *reinterpret_cast<uint16_t*>(p.out + (seq_row + r1) * p.hidden + c) =
                    static_cast<uint16_t>(e4m3x2(o[nt][2] * s1, o[nt][3] * s1));
        }
        if (q4 == 0) {
            if (r0 < p.tokens) p.out_sf[(seq_row + r0) * kbo + h * 2 + blk] = static_cast<uint8_t>(e0);
            if (r1 < p.tokens) p.out_sf[(seq_row + r1) * kbo + h * 2 + blk] = static_cast<uint8_t>(e1);
        }
    }
    }
}

// q and k of the packed f16 q | k | v rows rotated in place (rotate-half over the first `rotary`
// dims of each head, add_bias_rope_kernel's rotation): `table` row t is [rotary / 2] cos then sin.
__global__ void rope_qk_kernel(__half* __restrict__ qkv, const float* __restrict__ table, int heads, int hd,
                               int rotary, int hidden) {
    const int half = rotary / 2, t = blockIdx.x;
    const float* cs = table + static_cast<size_t>(t) * rotary;
    __half* row = qkv + static_cast<size_t>(t) * 3 * hidden;
    for (int p = threadIdx.x; p < 2 * heads * half; p += blockDim.x) {
        const int which = p / (heads * half), r = p % (heads * half), h = r / half, i = r % half;
        __half* base = row + which * hidden + h * hd;
        const float a = __half2float(base[i]), b = __half2float(base[i + half]);
        const float c = cs[i], s = cs[half + i];
        base[i] = __float2half(a * c - b * s);
        base[i + half] = __float2half(a * s + b * c);
    }
}

// x: [rows, W] bf16 -> MX codes [rows, W], scales [rows, sf_stride(W)] (one warp per row).
template <int W>
__global__ void quant_bf16_kernel(const __nv_bfloat16* __restrict__ x, int rows, uint8_t* __restrict__ codes,
                                  uint8_t* __restrict__ sf) {
    constexpr int PER = W / 32;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const __nv_bfloat16* xr = x + static_cast<long long>(row) * W;
    float v[PER];
#pragma unroll
    for (int j = 0; j < PER / 4; ++j) {
        const uint2 t = *reinterpret_cast<const uint2*>(xr + j * 128 + lane * 4);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&t.x));
        const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&t.y));
        v[4 * j] = a.x, v[4 * j + 1] = a.y, v[4 * j + 2] = c.x, v[4 * j + 3] = c.y;
    }
    store_row_codes<PER>(v, lane, codes + static_cast<long long>(row) * W, sf + static_cast<long long>(row) * sf_stride(W));
}

// ---------------------------------------------------------------------------------------------

template <int EPI, int MTT>
int launch_gemm_t(const GemmArgs& a) {
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(vit_gemm_kernel<EPI, MTT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             sizeof(GemmSmem<MTT>));
        configured = true;
    }
    constexpr int TBM = GemmSmem<MTT>::TBM;
    const dim3 grid((a.n + BN - 1) / BN, (a.m + TBM - 1) / TBM);
    vit_gemm_kernel<EPI, MTT><<<grid, GEMM_THREADS, sizeof(GemmSmem<MTT>)>>>(a);
    return velox_launch_status();
}

// 64-row tiles for short-K products, opt-in (VELOX_VIT_TILE64=1): measured slower for the 768 x 768
// output projection at 16k rows (0.163 vs 0.130 ms), so 128 rows stay the default.
template <int EPI>
int launch_gemm(const GemmArgs& a) {
    static const bool small = [] {
        const char* v = getenv("VELOX_VIT_TILE64");
        return v && v[0] == '1';
    }();
    if (small && a.k <= 1024 && a.n <= 1024) return launch_gemm_t<EPI, 2>(a);
    return launch_gemm_t<EPI, 4>(a);
}

template <class F>
int dispatch_width(int w, F&& f) {
    switch (w) {
        // Row kernels give each lane 4 consecutive values per 128: widths are multiples of 128.
        case 256: return f(std::integral_constant<int, 256>{});
        case 512: return f(std::integral_constant<int, 512>{});
        case 768: return f(std::integral_constant<int, 768>{});
        case 1024: return f(std::integral_constant<int, 1024>{});
        case 1152: return f(std::integral_constant<int, 1152>{});
        case 1536: return f(std::integral_constant<int, 1536>{});
        case 3072: return f(std::integral_constant<int, 3072>{});
        case 4096: return f(std::integral_constant<int, 4096>{});
        default: return VELOX_ERR_UNSUPPORTED;
    }
}

bool width_ok(int w) {
    return dispatch_width(w, [](auto) { return 0; }) == 0;
}

size_t align256(size_t x) { return (x + 255) / 256 * 256; }

}  // namespace

// One encoder layer's parameters (see velox_core::backend::VitLayer). Weight pointers are parent
// payloads (FP8 codes, then BF16 row scales); `*_row_begin` the view's first row.
struct VeloxVitLayer {
    const float* ln1_w;
    const float* ln1_b;
    const uint8_t* qkv_w;
    long long qkv_parent_rows;
    long long qkv_row_begin;
    const float* q_b;
    const float* k_b;
    const float* v_b;
    const uint8_t* out_w;
    long long out_parent_rows;
    long long out_row_begin;
    const float* out_b;
    const float* ln2_w;
    const float* ln2_b;
    const uint8_t* fc1_w;
    long long fc1_parent_rows;
    long long fc1_row_begin;
    const float* fc1_b;
    const uint8_t* fc2_w;
    long long fc2_parent_rows;
    long long fc2_row_begin;
    const float* fc2_b;
};

// Scratch layout (velox_5090_vit_layer): hidden-wide MX codes + scales (LN1, attention output,
// LN2), the QKV f16 output, which the fc1 MX codes alias (q|k|v is dead after attention), and
// the fc1 scales.
// The attention output, bf16 (head dims other than 64), is its own buffer.
struct VitScratch {
    size_t codes, sf, rs, big, sf2, att, total;
    VitScratch(size_t rows, size_t hidden, size_t inter) {
        codes = 0;
        sf = align256(rows * hidden);
        rs = sf + align256(rows * sf_stride(static_cast<int>(hidden)));
        big = rs + align256(rows * 4);
        const size_t qkv = rows * 3 * hidden * 2;
        sf2 = big + align256(qkv > rows * inter ? qkv : rows * inter);
        att = sf2 + align256(rows * sf_stride(static_cast<int>(inter)));
        total = att + align256(rows * hidden * 2);
    }
};

// Bytes of scratch velox_5090_vit_layer needs (0: shape unsupported): head_dim 64 or 72, a hidden
// width the row kernels take (multiples of 128), an FFN width of whole 16-byte chunks.
VELOX_API long long velox_5090_vit_scratch(int tokens, int hidden, int heads, int inter) {
    if (tokens <= 0 || heads <= 0 || hidden % heads || !width_ok(hidden) || hidden % BK || inter <= 0 || inter % 16)
        return 0;
    const int hd = hidden / heads;
    if (hd != 64 && hd != 72) return 0;
    return static_cast<long long>(VitScratch(tokens, hidden, inter).total);
}

// One pre-norm layer over x ([seqs * tokens_per_seq, hidden] f32, in place).
// `rope_table` (or null): the rope_table of the positions, rotating the first `rotary` dims of each
// q and k head after their biases (vit_layers_rope).
VELOX_API int velox_5090_vit_layer(float* x, const VeloxVitLayer* l, int rows, int seqs, int hidden, int heads,
                                   int inter, float eps, void* scratch, long long scratch_bytes,
                                   const float* rope_table, int rotary) {
    if (seqs <= 0 || rows % seqs) return VELOX_ERR_UNSUPPORTED;
    const long long need = velox_5090_vit_scratch(rows, hidden, heads, inter);
    if (need == 0 || need > scratch_bytes || seqs > 65535 || heads > 65535) return VELOX_ERR_UNSUPPORTED;
    const VitScratch lay(rows, hidden, inter);
    uint8_t* base = static_cast<uint8_t*>(scratch);
    uint8_t* codes = base + lay.codes;
    uint8_t* sf = base + lay.sf;
    __half* qkv = reinterpret_cast<__half*>(base + lay.big);
    uint8_t* fc = base + lay.big;
    uint8_t* sf2 = base + lay.sf2;
    __nv_bfloat16* att = reinterpret_cast<__nv_bfloat16*>(base + lay.att);
    const int hd = hidden / heads;
    if (rope_table && (rotary <= 0 || rotary % 2 || rotary > hd)) return VELOX_ERR_UNSUPPORTED;
    // Layer-norm outputs take one FP32 scale per row (exact outliers; see store_row_codes_rowscale);
    // VELOX_VIT_LN_MX=1 gives them MX block scales like the other activations.
    static const bool ln_mx = [] {
        const char* v = getenv("VELOX_VIT_LN_MX");
        return v && v[0] == '1';
    }();
    float* rs = ln_mx ? nullptr : reinterpret_cast<float*>(base + lay.rs);

    const int row_blocks = (rows + 7) / 8;  // 8 warps (rows) per 256-thread block
    int st;
    auto ln = [&](const float* w, const float* b) {
        return dispatch_width(hidden, [&](auto W) {
            ln_quant_kernel<decltype(W)::value><<<row_blocks, 256>>>(x, w, b, rows, eps, codes, sf, rs);
            return velox_launch_status();
        });
    };
    // VELOX_VIT_PROF=1: per-stage device time (events), printed every 64 layers.
    static const bool prof = getenv("VELOX_VIT_PROF") != nullptr;
    static double acc_ms[7] = {0};
    static int calls = 0;
    cudaEvent_t ev[8];
    int evn = 0;
    auto mark = [&]() {
        if (!prof) return;
        cudaEventCreate(&ev[evn]);
        cudaEventRecord(ev[evn]);
        ++evn;
    };
    mark();
    GemmArgs g{};
    g.a = codes;
    g.a_sf = sf;
    g.a_scale = rs;
    g.m = rows;

    // Attention block.
    if ((st = ln(l->ln1_w, l->ln1_b))) return st;
    mark();
    g.w = l->qkv_w, g.parent_rows = l->qkv_parent_rows, g.row_begin = l->qkv_row_begin;
    g.n = 3 * hidden, g.k = hidden, g.bias0 = l->q_b, g.bias1 = l->k_b, g.bias2 = l->v_b, g.split = hidden, g.y = qkv;
    if ((st = launch_gemm<kQkv>(g))) return st;
    if (rope_table) {
        rope_qk_kernel<<<rows, 256>>>(qkv, rope_table, heads, hd, rotary, hidden);
        if ((st = velox_launch_status())) return st;
    }
    mark();
    {
        const int tokens = rows / seqs;
        const AttnArgs a{qkv, codes, sf, att, tokens, heads, hidden, 1.4426950408889634f / sqrtf(static_cast<float>(hd))};
        const dim3 grid((tokens + A_BM - 1) / A_BM, heads, seqs);
        auto run = [&](auto HDc) {
            constexpr int HD = decltype(HDc)::value;
            static bool configured = false;
            if (!configured) {
                cudaFuncSetAttribute(vit_attn_kernel<HD>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     sizeof(AttnSmem<HD>));
                configured = true;
            }
            vit_attn_kernel<HD><<<grid, A_THREADS, sizeof(AttnSmem<HD>)>>>(a);
            return velox_launch_status();
        };
        if (hd == 64) {
            if ((st = run(std::integral_constant<int, 64>{}))) return st;
        } else {
            if ((st = run(std::integral_constant<int, 72>{}))) return st;
            // Heads of 72 do not align with MX blocks: quantize the bf16 output by rows.
            if ((st = dispatch_width(hidden, [&](auto W) {
                     quant_bf16_kernel<decltype(W)::value><<<row_blocks, 256>>>(att, rows, codes, sf);
                     return velox_launch_status();
                 })))
                return st;
        }
    }
    mark();
    g.a_scale = nullptr;  // attention output: MX only
    g.w = l->out_w, g.parent_rows = l->out_parent_rows, g.row_begin = l->out_row_begin;
    g.n = hidden, g.k = hidden, g.bias0 = l->out_b, g.split = hidden, g.y = x;
    if ((st = launch_gemm<kRes>(g))) return st;
    mark();

    // MLP block.
    if ((st = ln(l->ln2_w, l->ln2_b))) return st;
    mark();
    g.a_scale = rs;
    g.w = l->fc1_w, g.parent_rows = l->fc1_parent_rows, g.row_begin = l->fc1_row_begin;
    g.n = inter, g.k = hidden, g.bias0 = l->fc1_b, g.split = inter, g.y = fc, g.y_sf = sf2;
    if ((st = launch_gemm<kGelu>(g))) return st;
    mark();
    g.a = fc, g.a_sf = sf2, g.a_scale = nullptr;
    g.w = l->fc2_w, g.parent_rows = l->fc2_parent_rows, g.row_begin = l->fc2_row_begin;
    g.n = hidden, g.k = inter, g.bias0 = l->fc2_b, g.split = hidden, g.y = x;
    if ((st = launch_gemm<kRes>(g))) return st;
    mark();
    if (prof) {
        cudaEventSynchronize(ev[evn - 1]);
        for (int i = 0; i + 1 < evn; ++i) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev[i], ev[i + 1]);
            acc_ms[i] += ms;
        }
        for (int i = 0; i < evn; ++i) cudaEventDestroy(ev[i]);
        if (++calls % 64 == 0) {
            static const char* names[7] = {"ln1", "qkv", "attn", "out", "ln2", "fc1", "fc2"};
            fprintf(stderr, "[vit-prof] %d layers, rows %d:", calls, rows);
            for (int i = 0; i < 7; ++i)fprintf(stderr, " %s %.3f", names[i], acc_ms[i] / calls);
            fprintf(stderr, " ms/layer%c", 10);
        }
    }
    return 0;
}
