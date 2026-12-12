// RTX 5060 Ti linear for bf16 weights with few output rows (the GDN gate projections a/b, 2 x 48
// rows) at prefill widths, on bf16 tensor cores (ActQuant::Bf16).
//
// Tokens are the A operand of mma.m16n8k16 (16 per block) and weight rows the B operand (up to 128
// per block, 16 n-tiles). Fragments come straight from global memory: K is permuted inside every
// 32-value step so a lane's values are contiguous (MMA k-indices 2t, 2t+1, 2t+8, 2t+9 of half h
// are values 8t + 4h .. 8t + 4h + 3; the dot product is order independent), which makes a lane's
// share one 16-byte weight load and two float4 activation loads per row, rounded to bf16 (RNE) in
// registers. Warps split K and reduce in a fixed order, so results are deterministic.
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdlib.h>

#include "velox_common.cuh"

namespace {

constexpr int kW = 8;         // warps per block, splitting K (prefill)
constexpr int kWSmall = 32;   // the same up to one token tile, where a dozen blocks cover all rows
constexpr int kTokens = 16;   // tokens per block (one MMA tile)
constexpr int kSmallTiles = 4;  // token tiles the small form serves (batched verify, 4 lanes)

// VELOX_BF16_SKINNY_BATCH=0: only one token tile takes the small form (the previous dispatch, A/B).
bool small_one_tile_only() {
    static const bool on = [] {
        const char* e = getenv("VELOX_BF16_SKINNY_BATCH");
        return e != nullptr && e[0] == '0';
    }();
    return on;
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// NT: n-tiles of 8 rows this block computes (rows of the last block may be fewer; they are
// skipped warp-uniformly).
// X: float (rounded to bf16 here) or __nv_bfloat16 (a twin already holding those roundings: the same
// fragments, so the same results).
template <int NT, int W, typename X = float>
__global__ void __launch_bounds__(W * 32) bf16_skinny_kernel(const X* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                              int m, int k, int rows, float* __restrict__ y,
                                                              long long ldy) {
    constexpr int kRows = 8 * NT;  // weight rows per block
    __shared__ float sum[kTokens][kRows];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int n0 = blockIdx.x * kRows, t0 = blockIdx.y * kTokens;
    const int tiles = min(NT, (rows - n0 + 7) / 8);
    // This lane's token rows g and g + 8 (zero past m) and weight rows n0 + 8 nt + g.
    const bool ok0 = t0 + g < m, ok1 = t0 + g + 8 < m;
    const X* x0 = x + static_cast<long long>(ok0 ? t0 + g : 0) * k + 8 * t;
    const X* x1 = x + static_cast<long long>(ok1 ? t0 + g + 8 : 0) * k + 8 * t;
    constexpr bool kBf = sizeof(X) == 2;
    const __nv_bfloat16* wr[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int r = n0 + 8 * nt + g;
        wr[nt] = w + static_cast<long long>(r < rows ? r : 0) * k + 8 * t;
    }
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    const int steps = k / 32;
#pragma unroll 2
    for (int s = warp; s < steps; s += W) {
        const int k0 = s * 32;
        float4 a[2][2];
        uint4 ab[2];
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (kBf) {
            const uint4 zb = make_uint4(0u, 0u, 0u, 0u);
            ab[0] = ok0 ? __ldg(reinterpret_cast<const uint4*>(x0 + k0)) : zb;
            ab[1] = ok1 ? __ldg(reinterpret_cast<const uint4*>(x1 + k0)) : zb;
        } else {
            a[0][0] = ok0 ? __ldg(reinterpret_cast<const float4*>(x0 + k0)) : z;
            a[0][1] = ok0 ? __ldg(reinterpret_cast<const float4*>(x0 + k0) + 1) : z;
            a[1][0] = ok1 ? __ldg(reinterpret_cast<const float4*>(x1 + k0)) : z;
            a[1][1] = ok1 ? __ldg(reinterpret_cast<const float4*>(x1 + k0) + 1) : z;
        }
        uint4 b[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            if (nt < tiles) b[nt] = __ldg(reinterpret_cast<const uint4*>(wr[nt] + k0));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t a0, a1, a2, a3;
            if constexpr (kBf) {
                a0 = h ? ab[0].z : ab[0].x, a2 = h ? ab[0].w : ab[0].y;
                a1 = h ? ab[1].z : ab[1].x, a3 = h ? ab[1].w : ab[1].y;
            } else {
                const float4 r0 = a[0][h], r1 = a[1][h];
                a0 = bf16x2(r0.x, r0.y), a1 = bf16x2(r1.x, r1.y);
                a2 = bf16x2(r0.z, r0.w), a3 = bf16x2(r1.z, r1.w);
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                if (nt < tiles)
                    mma_bf16(acc[nt], a0, a1, a2, a3, h ? b[nt].z : b[nt].x, h ? b[nt].w : b[nt].y);
        }
    }

    const int n_here = min(kRows, rows - n0);
    if constexpr (NT == 1) {
        // One tile: every warp parks its partial, then one thread per output sums them in warp order.
        __shared__ float part[W][kTokens][8];
#pragma unroll
        for (int j = 0; j < 4; ++j) part[warp][g + 8 * (j >> 1)][2 * t + (j & 1)] = acc[0][j];
        __syncthreads();
        if (threadIdx.x < kTokens * 8) {
            const int tt = threadIdx.x / 8, r = threadIdx.x % 8;
            float d = part[0][tt][r];
            for (int wi = 1; wi < W; ++wi) d += part[wi][tt][r];
            if (t0 + tt < m && r < n_here) y[static_cast<long long>(t0 + tt) * ldy + n0 + r] = d;
        }
        return;
    }
    // Fixed-order cross-warp sum: c0, c1 = token g, rows 2t, 2t + 1 of the tile; c2, c3 = token g + 8.
    for (int wi = 0; wi < W; ++wi) {
        if (warp == wi) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if (nt >= tiles) continue;
                const int c = 8 * nt + 2 * t;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float& d = sum[g + 8 * (j >> 1)][c + (j & 1)];
                    d = wi == 0 ? acc[nt][j] : d + acc[nt][j];
                }
            }
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < kTokens * n_here; i += W * 32) {
        const int tt = i / n_here, r = i % n_here;
        if (t0 + tt < m) y[static_cast<long long>(t0 + tt) * ldy + n0 + r] = sum[tt][r];
    }
}

}  // namespace

// y[t * ldy + r] = bf16(x) . W[row_begin + r, :] for a contiguous bf16 weight [parent_rows, k],
// r < rows <= ldy; k % 32 == 0, x and the weight 16-byte aligned. VELOX_ERR_UNSUPPORTED otherwise.
VELOX_API int velox_5060_linear_bf16_skinny(const float* x, int m, const uint8_t* w, long long k, long long row_begin,
                                            int rows, float* y, long long ldy) {
    if (m <= 0 || rows <= 0 || ldy < rows || k % 32 != 0 || k > (1ll << 30) || reinterpret_cast<uintptr_t>(x) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(w) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    const auto* wb = reinterpret_cast<const __nv_bfloat16*>(w) + row_begin * k;
    // Prefill: 128 rows per block (16 n-tiles). Up to one token tile: 8 rows per block, so a few
    // dozen rows still spread over a dozen SMs, and 32 warps per block to keep enough loads in
    // flight on those few SMs (bench-linear at 8 tokens: GDN a|b [96, 5120] 18.9 -> 10.6 us,
    // [256, 5120] 15.3 -> 9.6 us).
    // Batched verify (up to kSmallTiles token tiles: 4 lanes x 16 rows) keeps the small form, one
    // token tile per blockIdx.y. Each tile computes exactly what a lone 16-token call computes, so a
    // lane's rows do not depend on what it is batched with. The prefill form here gave GDN a|b
    // [96, 5120] two blocks at m = 32 (38.6 us vs 9.3 at m = 16, ncu, RTX 5090).
    if (m <= (small_one_tile_only() ? 1 : kSmallTiles) * kTokens) {
        const dim3 grid((rows + 7) / 8, (m + kTokens - 1) / kTokens);
        bf16_skinny_kernel<1, kWSmall><<<grid, kWSmall * 32>>>(x, wb, m, static_cast<int>(k), rows, y, ldy);
    } else {
        const dim3 grid((rows + 127) / 128, (m + kTokens - 1) / kTokens);
        bf16_skinny_kernel<16, kW><<<grid, kW * 32>>>(x, wb, m, static_cast<int>(k), rows, y, ldy);
    }
    return velox_launch_status();
}

// velox_5060_linear_bf16_skinny with x given as its bf16 twin (RNE-rounded values, [m, k] bf16): the
// same fragments and order, so the same results. Prefill widths only (m > kSmallTiles * kTokens);
// VELOX_ERR_UNSUPPORTED otherwise.
VELOX_API int velox_5060_linear_bf16_skinny_bf16(const uint16_t* xb, int m, const uint8_t* w, long long k,
                                                 long long row_begin, int rows, float* y, long long ldy) {
    if (m <= (small_one_tile_only() ? 1 : kSmallTiles) * kTokens || rows <= 0 || ldy < rows || k % 32 != 0 ||
        k > (1ll << 30) || reinterpret_cast<uintptr_t>(xb) % 16 != 0 || reinterpret_cast<uintptr_t>(w) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    const auto* wb = reinterpret_cast<const __nv_bfloat16*>(w) + row_begin * k;
    const dim3 grid((rows + 127) / 128, (m + kTokens - 1) / kTokens);
    bf16_skinny_kernel<16, kW, __nv_bfloat16><<<grid, kW * 32>>>(reinterpret_cast<const __nv_bfloat16*>(xb), wb, m,
                                                                 static_cast<int>(k), rows, y, ldy);
    return velox_launch_status();
}
