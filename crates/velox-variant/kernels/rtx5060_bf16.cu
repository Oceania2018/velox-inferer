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
#include <stdlib.h>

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

template <int BN>
struct Smem {
    __nv_bfloat16 a[2][kBM][kBK + kPad];
    __nv_bfloat16 b[2][BN][kBK + kPad];
};

// BN weight rows per block (64, or 128 for wide weights such as the Qwen4 PLE key [8192, 2048]:
// the f32 activations then cross L2 half as often). Every output's mma sequence and folds are the
// same for either BN: bit-identical.
template <int BN = kBN>
__global__ void __launch_bounds__(kThreads)
    bf16_gemm_kernel(const float* __restrict__ x, int m, const __nv_bfloat16* __restrict__ w, int k, int rows,
                     float* __restrict__ y, long long ldy) {
    constexpr int WN = BN / 2, NJ = WN / 8;  // rows per warp, n8 tiles per warp
    __shared__ __align__(16) Smem<BN> s;
    const int m0 = blockIdx.x * kBM, n0 = blockIdx.y * BN;
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const int wm = (warp % 4) * 32, wn = (warp / 4) * WN;
    // Weights: BN rows x 32 values = BN * 4 chunks of 16 bytes, BN / 64 per thread.
    const int br = threadIdx.x / 4, bc = (threadIdx.x % 4) * 8;
    auto load_b = [&](int buf, int k0) {
#pragma unroll
        for (int i = 0; i < BN / 64; ++i) {
            const int r = br + 64 * i;
            if (k0 + bc < k)
                cp16(&s.b[buf][r][bc], w + static_cast<long long>(min(n0 + r, rows - 1)) * k + bc + k0);
            else
                *reinterpret_cast<int4*>(&s.b[buf][r][bc]) = make_int4(0, 0, 0, 0);
        }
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
    float acc[2][NJ][4] = {}, tot[2][NJ][4] = {};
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
            uint32_t af[2][4], bfr[NJ / 2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                ldsm_x4(af[i], &s.a[cur][wm + i * 16 + (lane % 16)][kk + (lane / 16) * 8]);
            // B (stored [n][k]): x4 covers two n8 tiles x k16.
#pragma unroll
            for (int j = 0; j < NJ / 2; ++j)
                ldsm_x4(bfr[j], &s.b[cur][wn + j * 16 + (lane % 8) + (lane / 16) * 8][kk + ((lane / 8) % 2) * 8]);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < NJ; ++j)
                    mma_bf16(acc[i][j], af[i], bfr[j / 2][(j % 2) * 2], bfr[j / 2][(j % 2) * 2 + 1]);
        }
        if (st + 1 < steps) store_a(cur ^ 1);
        if ((st + 1) % (1024 / kBK) == 0 || st + 1 == steps) {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < NJ; ++j)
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
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + wm + i * 16 + g + h * 8;
                const int c = n0 + wn + j * 8 + 2 * t;
                if (r >= m) continue;
                if (c < rows) y[static_cast<long long>(r) * ldy + c] = tot[i][j][2 * h];
                if (c + 1 < rows) y[static_cast<long long>(r) * ldy + c + 1] = tot[i][j][2 * h + 1];
            }
}


// All of a short weight (such as a 257-row MoE router) per block: the activations stream once
// instead of once per 64-row slice. BM tokens (BM / 16 / MI warps along tokens with MI m16 tiles
// each, the rest along rows with NT n8 tiles each), K in steps of 32 through an S-stage cp.async
// ring; activations are
// staged f32 and rounded to bf16 (RNE) as the fragments are formed, the same values and the same
// mma sequence per output as bf16_gemm_kernel, so the results are bit-identical.
constexpr int kTAPad = 8;

template <int BM, int NT, int S = 2, int MI = 1, bool CVT = false>
struct TallCfg {
    static constexpr int WM = BM / 16 / MI, WN = 8 / WM, N = WN * NT * 8;
    static constexpr int A_BYTES = BM * (kBK + kTAPad) * 4, B_BYTES = N * (kBK + kPad) * 2;
    // CVT: the stage's activations rounded to bf16 once per block (all warps then ldmatrix them).
    static constexpr int ABF_BYTES = CVT ? BM * (kBK + kPad) * 2 : 0;
    static constexpr int STAGE = A_BYTES + B_BYTES, SMEM = S * STAGE + ABF_BYTES;
};

__device__ __forceinline__ void cp16_zfill(void* smem, const void* gmem, bool ok) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a), "l"(gmem), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void ldsm_x2(uint32_t (&r)[2], const void* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ uint32_t pack_bf16(float2 v) {
    __nv_bfloat162 h = __floats2bfloat162_rn(v.x, v.y);
    return *reinterpret_cast<uint32_t*>(&h);
}

// KS = 2: blockIdx.y takes one half of K = 2048 (one 1024-value fold each) and adds its total into
// y, zeroed first: 0 + a + b is the same float whichever half lands first, and equals the one-block
// fold (0 + a) + b.
template <int BM, int NT, int S, int KS, int MI, bool CVT = false>
__global__ void __launch_bounds__(kThreads)
    bf16_tall_kernel(const float* __restrict__ x, int m, const __nv_bfloat16* __restrict__ w, int k, int rows,
                     float* __restrict__ y, long long ldy) {
    using C = TallCfg<BM, NT, S, MI, CVT>;
    constexpr int kTS = S;
    extern __shared__ __align__(16) unsigned char smem[];
    const int m0 = blockIdx.x * BM;
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const int wm = (warp % C::WM) * 16 * MI, wn = (warp / C::WM) * (NT * 8);
    auto a_at = [&](int st) { return reinterpret_cast<float(*)[kBK + kTAPad]>(smem + st * C::STAGE); };
    auto b_at = [&](int st) {
        return reinterpret_cast<__nv_bfloat16(*)[kBK + kPad]>(smem + st * C::STAGE + C::A_BYTES);
    };
    auto load = [&](int st, int k0) {
        float(*as)[kBK + kTAPad] = a_at(st);
        for (int idx = threadIdx.x; idx < BM * 8; idx += kThreads) {
            const int r = idx / 8, c = (idx % 8) * 4;
            const bool ok = m0 + r < m && k0 + c < k;
            cp16_zfill(&as[r][c], x + static_cast<long long>(ok ? m0 + r : 0) * k + (ok ? k0 + c : 0), ok);
        }
        __nv_bfloat16(*bs)[kBK + kPad] = b_at(st);
        for (int idx = threadIdx.x; idx < C::N * 4; idx += kThreads) {
            const int r = idx / 4, c = (idx % 4) * 8;
            const bool ok = k0 + c < k;
            cp16_zfill(&bs[r][c], w + static_cast<long long>(min(r, rows - 1)) * k + (ok ? k0 + c : 0), ok);
        }
    };
    float acc[MI][NT][4] = {}, tot[MI][NT][4] = {};
    const int steps = (k / KS + kBK - 1) / kBK, kb = blockIdx.y * (k / KS);
#pragma unroll
    for (int st = 0; st < kTS - 1; ++st) {
        if (st < steps) load(st, kb + st * kBK);
        cp_commit();
    }
    const int g = lane / 4, t = lane % 4;
    for (int st = 0; st < steps; ++st) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(kTS - 2));
        __syncthreads();
        if (st + kTS - 1 < steps) load((st + kTS - 1) % kTS, kb + (st + kTS - 1) * kBK);
        cp_commit();
        float(*as)[kBK + kTAPad] = a_at(st % kTS);
        __nv_bfloat16(*bs)[kBK + kPad] = b_at(st % kTS);
        __nv_bfloat16(*abf)[kBK + kPad] = reinterpret_cast<__nv_bfloat16(*)[kBK + kPad]>(smem + kTS * C::STAGE);
        if (CVT) {
            // The same RNE rounding each fragment applied, once per value.
            for (int idx = threadIdx.x; idx < BM * (kBK / 2); idx += kThreads) {
                const int r = idx / (kBK / 2), c = (idx % (kBK / 2)) * 2;
                *reinterpret_cast<uint32_t*>(&abf[r][c]) = pack_bf16(*reinterpret_cast<const float2*>(&as[r][c]));
            }
            __syncthreads();
        }
#pragma unroll
        for (int kk = 0; kk < kBK; kk += 16) {
            uint32_t af[MI][4];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                if (CVT) {
                    ldsm_x4(af[i], &abf[wm + i * 16 + (lane % 16)][kk + (lane / 16) * 8]);
                    continue;
                }
                const int r = wm + i * 16 + g;
                af[i][0] = pack_bf16(*reinterpret_cast<const float2*>(&as[r][kk + 2 * t]));
                af[i][1] = pack_bf16(*reinterpret_cast<const float2*>(&as[r + 8][kk + 2 * t]));
                af[i][2] = pack_bf16(*reinterpret_cast<const float2*>(&as[r][kk + 2 * t + 8]));
                af[i][3] = pack_bf16(*reinterpret_cast<const float2*>(&as[r + 8][kk + 2 * t + 8]));
            }
#pragma unroll
            for (int j = 0; j + 1 < NT; j += 2) {
                if (wn + j * 8 >= rows) break;
                uint32_t b[4];
                ldsm_x4(b, &bs[wn + j * 8 + (lane % 8) + (lane / 16) * 8][kk + ((lane / 8) % 2) * 8]);
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    mma_bf16(acc[i][j], af[i], b[0], b[1]);
                    if (wn + j * 8 + 8 < rows) mma_bf16(acc[i][j + 1], af[i], b[2], b[3]);
                }
            }
            if (NT % 2 == 1 && wn + (NT - 1) * 8 < rows) {
                uint32_t b[2];
                ldsm_x2(b, &bs[wn + (NT - 1) * 8 + (lane % 8)][kk + ((lane / 8) % 2) * 8]);
#pragma unroll
                for (int i = 0; i < MI; ++i) mma_bf16(acc[i][NT - 1], af[i], b[0], b[1]);
            }
        }
        if ((st + 1) % (1024 / kBK) == 0 || st + 1 == steps) {
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        tot[i][j][q] += acc[i][j][q];
                        acc[i][j][q] = 0.0f;
                    }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + wm + i * 16 + g + h * 8;
            const int c = wn + j * 8 + 2 * t;
            if (r >= m) continue;
            float* o = y + static_cast<long long>(r) * ldy + c;
            if (KS == 1) {
                if (c < rows) o[0] = tot[i][j][2 * h];
                if (c + 1 < rows) o[1] = tot[i][j][2 * h + 1];
            } else {
                if (c < rows) atomicAdd(o, tot[i][j][2 * h]);
                if (c + 1 < rows) atomicAdd(o + 1, tot[i][j][2 * h + 1]);
            }
        }
}

template <int BM, int NT, int S, int KS, int MI = 1, bool CVT = false>
int launch_tall(const float* x, int m, const __nv_bfloat16* w, int k, int rows, float* y, long long ldy) {
    using C = TallCfg<BM, NT, S, MI, CVT>;
    static const cudaError_t attr = cudaFuncSetAttribute(bf16_tall_kernel<BM, NT, S, KS, MI, CVT>,
                                                         cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    if (attr != cudaSuccess) return static_cast<int>(attr);
    if (KS > 1) {
        // y rows are ldy apart: zero the whole [m, ldy] span the kernel adds into (columns past
        // `rows` belong to the caller only when ldy > rows; refuse that instead).
        if (ldy != rows) return VELOX_ERR_UNSUPPORTED;
        if (const cudaError_t e = cudaMemsetAsync(y, 0, static_cast<size_t>(m) * rows * sizeof(float)))
            return static_cast<int>(e);
    }
    bf16_tall_kernel<BM, NT, S, KS, MI, CVT><<<dim3((m + BM - 1) / BM, KS), kThreads, C::SMEM>>>(x, m, w, k, rows, y, ldy);
    return velox_launch_status();
}

// Short weights (65..288 rows) at wide prefill chunks in small blocks, several per SM: BM tokens x
// BN rows x one 1024-value half of K, on activations rounded to bf16 by their own launch. The load
// ring's latency, not the arithmetic, sets the time, so more blocks in flight finish sooner than
// one block that holds every row. Every output's mma sequence and fold are bf16_tall_kernel's
// (KS = 2): bit-identical.
constexpr int kTileBK = 64;

constexpr int kPackPer = 8;  // float4s per thread, 256 apart
__global__ void __launch_bounds__(256) bf16_pack_kernel(const float4* __restrict__ x, uint2* __restrict__ out, int n) {
    const int i0 = blockIdx.x * 256 * kPackPer + threadIdx.x;
#pragma unroll
    for (int j = 0; j < kPackPer; ++j) {
        const int i = i0 + 256 * j;
        if (i >= n) return;
        const float4 v = x[i];
        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
        out[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    }
}

// Byte offset of 16-byte chunk `c` in row `r` of a 128-byte-row stage: conflict-free ldmatrix.
__device__ __forceinline__ int tile_at(int r, int byte) { return r * kTileBK * 2 + (byte ^ ((r & 7) << 4)); }

template <int BM, int BN, int S, int WM, int WN>
__global__ void __launch_bounds__(WM * WN * 32)
    bf16_tile_kernel(const __nv_bfloat16* __restrict__ x, int m, const __nv_bfloat16* __restrict__ w, int rows,
                     float* __restrict__ y) {
    constexpr int THREADS = WM * WN * 32, K = 2048, HALF = 1024, MI = BM / 16 / WM, NT = BN / 8 / WN;
    constexpr int CH = kTileBK / 8, STEPS = HALF / kTileBK;
    __shared__ __align__(128) uint8_t sa[S][BM * kTileBK * 2];
    __shared__ __align__(128) uint8_t sb[S][BN * kTileBK * 2];
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN, kb = blockIdx.z * HALF;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int wm = (warp % WM) * 16 * MI, wn = (warp / WM) * 8 * NT;
    auto load = [&](int st, int k0) {
#pragma unroll
        for (int i = tid; i < BM * CH; i += THREADS) {
            const int r = i / CH, c = i % CH;
            const bool ok = m0 + r < m;
            cp16_zfill(sa[st] + tile_at(r, c * 16), x + static_cast<long long>(ok ? m0 + r : 0) * K + k0 + c * 8, ok);
        }
#pragma unroll
        for (int i = tid; i < BN * CH; i += THREADS) {
            const int r = i / CH, c = i % CH;
            const bool ok = n0 + r < rows;
            cp16_zfill(sb[st] + tile_at(r, c * 16), w + static_cast<long long>(ok ? n0 + r : 0) * K + k0 + c * 8, ok);
        }
    };
#pragma unroll
    for (int st = 0; st < S - 1; ++st) {
        load(st, kb + st * kTileBK);
        cp_commit();
    }
    float acc[MI][NT][4] = {};
#pragma unroll 1
    for (int st = 0; st < STEPS; ++st) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(S - 2));
        __syncthreads();
        if (st + S - 1 < STEPS) load((st + S - 1) % S, kb + (st + S - 1) * kTileBK);
        cp_commit();
        const uint8_t *a = sa[st % S], *b = sb[st % S];
#pragma unroll
        for (int kk = 0; kk < kTileBK; kk += 16) {
            uint32_t af[MI][4];
#pragma unroll
            for (int i = 0; i < MI; ++i)
                ldsm_x4(af[i], a + tile_at(wm + i * 16 + (lane % 16), kk * 2 + (lane / 16) * 16));
#pragma unroll
            for (int j = 0; j < NT; j += 2) {
                uint32_t bf[4];
                ldsm_x4(bf, b + tile_at(wn + j * 8 + (lane % 8) + (lane / 16) * 8, kk * 2 + ((lane / 8) % 2) * 16));
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    mma_bf16(acc[i][j], af[i], bf[0], bf[1]);
                    mma_bf16(acc[i][j + 1], af[i], bf[2], bf[3]);
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    const int g = lane / 4, t = lane % 4;
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + wm + i * 16 + g + h * 8, c = n0 + wn + j * 8 + 2 * t;
                if (r >= m) continue;
                float* o = y + static_cast<long long>(r) * rows + c;
                if (c < rows) atomicAdd(o, acc[i][j][2 * h]);
                if (c + 1 < rows) atomicAdd(o + 1, acc[i][j][2 * h + 1]);
            }
}

// VELOX_ERR_UNSUPPORTED when there is no memory for the rounded activations.
template <int BM, int BN, int S, int WM, int WN>
int launch_tile(const float* x, int m, const __nv_bfloat16* w, int rows, float* y) {
    static VeloxScratch scratch;  // grow-only: recorded graphs may hold it
    const int n = m * (2048 / 4);
    auto* xb = static_cast<__nv_bfloat16*>(scratch.get(static_cast<size_t>(n) * 8));
    if (xb == nullptr) return VELOX_ERR_UNSUPPORTED;
    if (const cudaError_t e = cudaMemsetAsync(y, 0, static_cast<size_t>(m) * rows * sizeof(float)))
        return static_cast<int>(e);
    bf16_pack_kernel<<<(n + 256 * kPackPer - 1) / (256 * kPackPer), 256>>>(reinterpret_cast<const float4*>(x),
                                                                          reinterpret_cast<uint2*>(xb), n);
    bf16_tile_kernel<BM, BN, S, WM, WN><<<dim3((m + BM - 1) / BM, (rows + BN - 1) / BN, 2), WM * WN * 32>>>(xb, m, w,
                                                                                                         rows, y);
    return velox_launch_status();
}

}  // namespace

// y[t * ldy + r] = bf16(x[t]) . W[row_begin + r] for bf16 weights of K values per row (k % 16 == 0,
// 16-byte aligned rows). VELOX_ERR_UNSUPPORTED otherwise.
VELOX_API int velox_5060_linear_bf16_mma(const float* x, int m, const uint16_t* w, long long k, long long row_begin,
                                         int rows, float* y, long long ldy) {
    if (m < 1 || rows < 1 || k % 16 != 0 || k > (1 << 30) || reinterpret_cast<uintptr_t>(x) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(w) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    // Short weights (65..288 rows, such as the 257-row Qwen4 router) at wide prefill chunks: one
    // block holds every row, so the activations stream once (4096 x 257 x 2048: 96 -> 74 us).
    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(w) + row_begin * k;
    if (m >= 3072 && rows > kBN && rows <= TallCfg<64, 9, 3, 2>::N && k <= (1 << 24) && ldy == rows) {
        const int ki = static_cast<int>(k);
        // RTX 5090, 257 x 2048: m = 4096 75 -> 54 us, 3548 64 -> 46 us (VELOX_BF16_TILE=0: off).
        static const bool tile = [] {
            const char* e = getenv("VELOX_BF16_TILE");
            return e == nullptr || atoi(e) != 0;
        }();
        if (tile && k == 2048) {
            const int e = launch_tile<64, 96, 2, 4, 2>(x, m, wb, rows, y);
            if (e != VELOX_ERR_UNSUPPORTED) return e;
        }
        // Once the 64-token blocks (two K halves each) no longer fit one wave, 128-token blocks
        // that round the activations to bf16 once per stage (not per warp) run in one wave: same
        // values, same mma sequence (bit-identical). RTX 5090, 257 x 2048: m = 6576 123 -> 110 us,
        // 8220 143 -> 117 us; below about 5400 tokens the 64-token blocks stay faster.
        static const int sms = [] {
            int n = 0;
            return cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess ? n : 0;
        }();
        if (k == 2048 && sms > 0 && 2 * ((m + 63) / 64) > sms)
            return launch_tall<128, 9, 2, 2, 4, true>(x, m, wb, ki, rows, y, ldy);
        return k == 2048 ? launch_tall<64, 9, 3, 2, 2>(x, m, wb, ki, rows, y, ldy)
                         : launch_tall<64, 9, 3, 1, 2>(x, m, wb, ki, rows, y, ldy);
    }
    // Wide weights at prefill widths: 128-row blocks (VELOX_BF16_BN=64 keeps 64).
    static const bool bn64 = [] {
        const char* e = getenv("VELOX_BF16_BN");
        return e != nullptr && atoi(e) == 64;
    }();
    if (!bn64 && rows >= 2048 && m >= 1024) {
        const dim3 grid((m + kBM - 1) / kBM, (rows + 127) / 128);
        if (grid.y > 65535) return VELOX_ERR_UNSUPPORTED;
        bf16_gemm_kernel<128><<<grid, kThreads>>>(x, m, wb, static_cast<int>(k), rows, y, ldy);
        return velox_launch_status();
    }
    const dim3 grid((m + kBM - 1) / kBM, (rows + kBN - 1) / kBN);
    if (grid.y > 65535) return VELOX_ERR_UNSUPPORTED;
    bf16_gemm_kernel<<<grid, kThreads>>>(x, m, wb, static_cast<int>(k), rows, y, ldy);
    return velox_launch_status();
}
