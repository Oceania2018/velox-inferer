// RTX 5060 Ti bf16 linear for prefill widths: y[m, rows] = bf16(x) . W^T with W stored bf16, on
// mma.m16n8k16 (bf16 inputs, f32 accumulation). Activations are rounded to bf16 (RNE) as the tile
// is staged, which every activation policy permits (ActQuant::Bf16). Qwen3.8-Flash-Next's
// hyper-connection, PLE and router projections are bf16 [320, 10240], [10240, 320], [10240, 2560].
//
// Block: 128 tokens x 64 weight rows, 8 warps (4 along tokens x 2 along rows, 32 x 32 each), K in
// steps of 32 double-buffered: weights by cp.async, activations converted through registers. A K
// that is a multiple of 16 but not 32 (Qwen3-VL's ViT fc2, K = 4304) zero-fills the last step's
// upper half, which adds exact zeros.
#include <cuda_bf16.h>
#include <stdint.h>

#include "velox_common.cuh"

namespace {

constexpr int kBM = 128, kBN = 64, kBK = 32, kPad = 8, kThreads = 256;

__device__ __forceinline__ void cp16(void* smem, const void* gmem) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

struct Smem {
    __nv_bfloat16 a[2][kBM][kBK + kPad];
    __nv_bfloat16 b[2][kBN][kBK + kPad];
};

__global__ void __launch_bounds__(kThreads)
    bf16_gemm_kernel(const float* __restrict__ x, int m, const __nv_bfloat16* __restrict__ w, int k, int rows,
                     float* __restrict__ y, long long ldy) {
    __shared__ __align__(16) Smem s;
    const int m0 = blockIdx.x * kBM, n0 = blockIdx.y * kBN;
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const int wm = (warp % 4) * 32, wn = (warp / 4) * 32;
    // Weights: 64 rows x 32 values = 256 chunks of 16 bytes, one per thread.
    const int br = threadIdx.x / 4, bc = (threadIdx.x % 4) * 8;
    const __nv_bfloat16* wsrc = w + static_cast<long long>(min(n0 + br, rows - 1)) * k + bc;
    auto load_b = [&](int buf, int k0) {
        if (k0 + bc < k)
            cp16(&s.b[buf][br][bc], wsrc + k0);
        else
            *reinterpret_cast<int4*>(&s.b[buf][br][bc]) = make_int4(0, 0, 0, 0);
    };
    // Activations: 128 rows x 32 floats = 1024 float4, four per thread.
    float4 ra[4];
    auto load_a = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = threadIdx.x + i * kThreads, r = idx / 8, c = (idx % 8) * 4;
            ra[i] = m0 + r < m && k0 + c < k ? *reinterpret_cast<const float4*>(x + static_cast<long long>(m0 + r) * k + k0 + c)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    auto store_a = [&](int buf) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = threadIdx.x + i * kThreads, r = idx / 8, c = (idx % 8) * 4;
            __nv_bfloat162* d = reinterpret_cast<__nv_bfloat162*>(&s.a[buf][r][c]);
            d[0] = __floats2bfloat162_rn(ra[i].x, ra[i].y);
            d[1] = __floats2bfloat162_rn(ra[i].z, ra[i].w);
        }
    };
    // Tensor-core accumulation is not IEEE-exact over long K: the mma accumulators restart every
    // 1024 values and fold into `tot` with ordinary f32 adds.
    float acc[2][4][4] = {}, tot[2][4][4] = {};
    const int steps = (k + kBK - 1) / kBK;
    load_a(0);
    load_b(0, 0);
    cp_commit();
    store_a(0);
    for (int st = 0; st < steps; ++st) {
        const int cur = st & 1;
        cp_wait0();
        __syncthreads();
        if (st + 1 < steps) {
            load_b(cur ^ 1, (st + 1) * kBK);
            cp_commit();
            load_a((st + 1) * kBK);
        }
#pragma unroll
        for (int kk = 0; kk < kBK; kk += 16) {
            uint32_t af[2][4], bfr[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                ldsm_x4(af[i], &s.a[cur][wm + i * 16 + (lane % 16)][kk + (lane / 16) * 8]);
            // B (stored [n][k]): x4 covers two n8 tiles x k16.
#pragma unroll
            for (int j = 0; j < 2; ++j)
                ldsm_x4(bfr[j], &s.b[cur][wn + j * 16 + (lane % 8) + (lane / 16) * 8][kk + ((lane / 8) % 2) * 8]);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma_bf16(acc[i][j], af[i], bfr[j / 2][(j % 2) * 2], bfr[j / 2][(j % 2) * 2 + 1]);
        }
        if (st + 1 < steps) store_a(cur ^ 1);
        if ((st + 1) % (1024 / kBK) == 0 || st + 1 == steps) {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        tot[i][j][q] += acc[i][j][q];
                        acc[i][j][q] = 0.0f;
                    }
        }
    }
    const int g = lane / 4, t = lane % 4;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + wm + i * 16 + g + h * 8;
                const int c = n0 + wn + j * 8 + 2 * t;
                if (r >= m) continue;
                if (c < rows) y[static_cast<long long>(r) * ldy + c] = tot[i][j][2 * h];
                if (c + 1 < rows) y[static_cast<long long>(r) * ldy + c + 1] = tot[i][j][2 * h + 1];
            }
}

}  // namespace

// y[t * ldy + r] = bf16(x[t]) . W[row_begin + r] for bf16 weights of K values per row (k % 16 == 0,
// 16-byte aligned rows). VELOX_ERR_UNSUPPORTED otherwise.
VELOX_API int velox_4090_linear_bf16_mma(const float* x, int m, const uint16_t* w, long long k, long long row_begin,
                                         int rows, float* y, long long ldy) {
    if (m < 1 || rows < 1 || k % 16 != 0 || k > (1 << 30) || reinterpret_cast<uintptr_t>(x) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(w) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    const dim3 grid((m + kBM - 1) / kBM, (rows + kBN - 1) / kBN);
    if (grid.y > 65535) return VELOX_ERR_UNSUPPORTED;
    bf16_gemm_kernel<<<grid, kThreads>>>(x, m, reinterpret_cast<const __nv_bfloat16*>(w) + row_begin * k,
                                         static_cast<int>(k), rows, y, ldy);
    return velox_launch_status();
}

// ---------------------------------------------------------------------------------------------
// FP8 row-scaled weights (Fp8RowBf16) at prefill widths: y[m, rows] = bf16(x) . W^T x row scale.
//
// Ada's E4M3 MMA truncates inside each k32 step, so the activations stay bf16 (ActQuant::Bf16) and
// the weight is decoded exactly to bf16 as it is staged: E4M3 has 3 mantissa bits, bf16 7. The row
// scale multiplies in the epilogue. Before this kernel these shapes took the exact portable path
// (the text reranker's 4096-row passes, FG-CLIP 2).
//
// Activations are rounded to bf16 once into grow-only scratch [m_pad, kp] (zero padded), so the
// tile loads them with cp.async and every column block re-reads half the bytes (L2-resident at the
// reranker's widths). Block: 128 tokens x 128 weight rows, 8 warps (2 along tokens x 4 along rows,
// 64 x 32 each), K in steps of 32 double-buffered; weights through registers (16 bytes per thread).
namespace {

constexpr int kF8BM = 128, kF8BN = 128, kF8BK = 32, kF8Pad = 8, kF8Threads = 256;

struct F8Smem {
    __nv_bfloat16 a[2][kF8BM][kF8BK + kF8Pad];
    __nv_bfloat16 b[2][kF8BN][kF8BK + kF8Pad];
};

// E4M3FN byte -> bf16 bits, exact: sign, exponent and mantissa moved into an f32's fields and
// rebiased by 2^120 (an exponent field of 0, a subnormal E4M3, lands on an f32 subnormal of the
// same scale), then truncated to bf16, which drops only zero bits. Weights carry no NaN.
__device__ __forceinline__ uint32_t e4m3_to_bf16_bits(uint32_t b) {
    const float f = __uint_as_float(((b & 0x80u) << 24) | ((b & 0x7fu) << 20)) * 0x1p120f;
    return __float_as_uint(f) >> 16;
}
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t word, int sh) {
    return e4m3_to_bf16_bits((word >> sh) & 0xffu) | (e4m3_to_bf16_bits((word >> (sh + 8)) & 0xffu) << 16);
}

// x [m, k] f32 -> [m_pad, kp] bf16 (RNE), zero padded in both dimensions; four values per thread
// (k % 16 == 0 and kp % 32 == 0, so a group of four is all inside k or all padding).
__global__ void f8_act_bf16(const float4* __restrict__ x, int m, int k4, int m_pad, int kp4, uint2* __restrict__ y) {
    const long long n = static_cast<long long>(m_pad) * kp4;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int r = static_cast<int>(i / kp4), c = static_cast<int>(i - static_cast<long long>(r) * kp4);
        const float4 v = r < m && c < k4 ? x[static_cast<long long>(r) * k4 + c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
        y[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
}

__global__ void __launch_bounds__(kF8Threads)
    fp8_gemm_kernel(const __nv_bfloat16* __restrict__ xb, int m, int kp, const uint8_t* __restrict__ w, int k,
                    int rows, const uint16_t* __restrict__ scale, float* __restrict__ y, long long ldy, int kchunk) {
    __shared__ __align__(16) F8Smem s;
    const int m0 = blockIdx.x * kF8BM, n0 = blockIdx.y * kF8BN;
    // Split-K (grid z): this block's K range starts at kb; its partial goes to plane z of y.
    const int kb = blockIdx.z * kchunk;
    y += static_cast<long long>(blockIdx.z) * m * ldy;
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const int wm = (warp % 2) * 64, wn = (warp / 2) * 32;
    // Weights: 128 rows x 32 bytes, 16 bytes (16 values) per thread.
    const int br = threadIdx.x / 2, bc = (threadIdx.x % 2) * 16;
    const uint8_t* wsrc = w + static_cast<long long>(min(n0 + br, rows - 1)) * k + bc;
    uint4 rb;
    auto load_b = [&](int k0) {
        rb = kb + k0 + bc < k ? *reinterpret_cast<const uint4*>(wsrc + kb + k0) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_b = [&](int buf) {
        const uint32_t v[4] = {rb.x, rb.y, rb.z, rb.w};
        uint32_t o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = e4m3x2_to_bf16x2(v[i / 2], (i % 2) * 16);
        uint4* d = reinterpret_cast<uint4*>(&s.b[buf][br][bc]);
        d[0] = make_uint4(o[0], o[1], o[2], o[3]);
        d[1] = make_uint4(o[4], o[5], o[6], o[7]);
    };
    // Activations: 128 rows x 32 bf16 = 512 chunks of 16 bytes, two per thread (rows m0.. exist in
    // the padded scratch).
    auto load_a = [&](int buf, int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = threadIdx.x + i * kF8Threads, r = idx / 4, c = (idx % 4) * 8;
            cp16(&s.a[buf][r][c], xb + static_cast<long long>(m0 + r) * kp + kb + k0 + c);
        }
    };
    // The mma accumulators restart every 1024 values and fold into `tot` with ordinary f32 adds.
    float acc[4][4][4] = {}, tot[4][4][4] = {};
    const int steps = min(kchunk, kp - kb) / kF8BK;
    load_a(0, 0);
    cp_commit();
    load_b(0);
    store_b(0);
    for (int st = 0; st < steps; ++st) {
        const int cur = st & 1;
        cp_wait0();
        __syncthreads();
        if (st + 1 < steps) {
            load_a(cur ^ 1, (st + 1) * kF8BK);
            cp_commit();
            load_b((st + 1) * kF8BK);
        }
#pragma unroll
        for (int kk = 0; kk < kF8BK; kk += 16) {
            uint32_t af[4][4], bfr[2][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ldsm_x4(af[i], &s.a[cur][wm + i * 16 + (lane % 16)][kk + (lane / 16) * 8]);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                ldsm_x4(bfr[j], &s.b[cur][wn + j * 16 + (lane % 8) + (lane / 16) * 8][kk + ((lane / 8) % 2) * 8]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma_bf16(acc[i][j], af[i], bfr[j / 2][(j % 2) * 2], bfr[j / 2][(j % 2) * 2 + 1]);
        }
        if (st + 1 < steps) store_b(cur ^ 1);
        if ((st + 1) % (1024 / kF8BK) == 0 || st + 1 == steps) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        tot[i][j][q] += acc[i][j][q];
                        acc[i][j][q] = 0.0f;
                    }
        }
    }
    const int g = lane / 4, t = lane % 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = n0 + wn + j * 8 + 2 * t;
        const float s0 = c < rows ? __uint_as_float(static_cast<uint32_t>(scale[c]) << 16) : 0.0f;
        const float s1 = c + 1 < rows ? __uint_as_float(static_cast<uint32_t>(scale[c + 1]) << 16) : 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + wm + i * 16 + g + h * 8;
                if (r >= m) continue;
                if (c < rows) y[static_cast<long long>(r) * ldy + c] = tot[i][j][2 * h] * s0;
                if (c + 1 < rows) y[static_cast<long long>(r) * ldy + c + 1] = tot[i][j][2 * h + 1] * s1;
            }
    }
}

// Grow-only and never freed (VeloxScratch): recorded CUDA graphs may still reference old buffers.
VeloxScratch g_f8_act;

}  // namespace

// y[t * ldy + r] = bf16(x[t]) . W[row_begin + r] * scale[row_begin + r] for an Fp8RowBf16 weight
// (E4M3FN payload [parent_rows, k], then at align256(parent_rows * k) one bf16 scale per row).
// k % 16 == 0, 16-byte aligned x and weight rows (k % 16 and a 256-aligned payload give the latter);
// VELOX_ERR_UNSUPPORTED otherwise.
VELOX_API int velox_4090_linear_fp8_mma(const float* x, int m, const uint8_t* w, long long parent_rows, long long k,
                                        long long row_begin, int rows, float* y, long long ldy) {
    if (m < 1 || rows < 1 || k % 16 != 0 || k > (1 << 30) || row_begin + rows > parent_rows ||
        reinterpret_cast<uintptr_t>(w) % 16 != 0 || reinterpret_cast<uintptr_t>(x) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    const dim3 grid((m + kF8BM - 1) / kF8BM, (rows + kF8BN - 1) / kF8BN);
    if (grid.y > 65535) return VELOX_ERR_UNSUPPORTED;
    const long long kp = (k + kF8BK - 1) / kF8BK * kF8BK;
    const long long m_pad = static_cast<long long>(grid.x) * kF8BM;
    auto* xb = static_cast<__nv_bfloat16*>(g_f8_act.get(static_cast<size_t>(m_pad * kp * 2)));
    if (xb == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    f8_act_bf16<<<velox_grid_1d(m_pad * kp / 4, 256), 256>>>(reinterpret_cast<const float4*>(x), m,
                                                             static_cast<int>(k / 4), static_cast<int>(m_pad),
                                                             static_cast<int>(kp / 4), reinterpret_cast<uint2*>(xb));
    const long long scale_off = (parent_rows * k + 255) / 256 * 256;
    const uint16_t* scale = reinterpret_cast<const uint16_t*>(w + scale_off) + row_begin;
    fp8_gemm_kernel<<<grid, kF8Threads>>>(xb, m, static_cast<int>(kp), w + row_begin * k, static_cast<int>(k), rows,
                                          scale, y, ldy, static_cast<int>(kp));
    return velox_launch_status();
}

// velox_4090_linear_fp8_mma's GEMM from activations already rounded to bf16 (xb [m_pad, kp], zero
// padded, m_pad a multiple of 128 and kp of 32), split over K into `splits` partial planes
// part[z][m][rows] (each times the row scale: the planes sum to y). For narrow outputs (the
// hyper-connection down, 256 rows) the 128 x 128 tiles alone leave most SMs idle.
VELOX_API int velox_4090_fp8_gemm_bf16x(const void* xb, int m, int m_pad, int kp, const uint8_t* w, long long parent_rows,
                                        long long k, long long row_begin, int rows, float* part, int splits) {
    if (m < 1 || rows < 1 || splits < 1 || k % 16 != 0 || kp % kF8BK != 0 || kp < k || m_pad % kF8BM != 0 ||
        m_pad < m || row_begin + rows > parent_rows || reinterpret_cast<uintptr_t>(w) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    const int kchunk = (kp / kF8BK + splits - 1) / splits * kF8BK;
    if ((splits - 1) * kchunk >= kp) return VELOX_ERR_UNSUPPORTED;  // an empty split
    const dim3 grid(m_pad / kF8BM, (rows + kF8BN - 1) / kF8BN, splits);
    if (grid.y > 65535) return VELOX_ERR_UNSUPPORTED;
    const long long scale_off = (parent_rows * k + 255) / 256 * 256;
    const uint16_t* scale = reinterpret_cast<const uint16_t*>(w + scale_off) + row_begin;
    fp8_gemm_kernel<<<grid, kF8Threads>>>(static_cast<const __nv_bfloat16*>(xb), m, kp, w + row_begin * k,
                                          static_cast<int>(k), rows, scale, part, rows, kchunk);
    return velox_launch_status();
}
