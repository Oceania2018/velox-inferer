// RTX 4090 grouped weight-streaming linear for decode and verify widths (1..16 tokens, bf16
// activations: ActQuant::Bf16): several FP8 E4M3 row-scaled or bf16 projections of one input in one
// launch, and the SwiGLU of one gate / up pair (from rtx-5090-32g's rtx5090_stream_group.cu and
// rtx5090_stream.cu).
//
// These widths are bound by launches and by reading the weights once. A warp owns a 16-row tile and a
// K range; each lane streams 16 contiguous bytes of rows g and g + 8 (g = lane / 4) per step straight
// into registers, widens them exactly to bf16 and feeds mma.m16n8k16 with them as the A operand. The
// dot product does not care about the order of K: lane (g, c) supplies the MMA's logical K
// {2c, 2c+1, 2c+8, 2c+9} from the bytes it loaded and reads the activations (B, token g) at the same
// physical K. No shared-memory staging, no activation pre-pass.
//
// The row tiles of all projections are laid end to end, a block per tile. Its eight warps always split
// K evenly, whatever the launch holds, and their partials are summed in shared memory in order: a row's
// bits do not depend on what it is grouped with. Every MMA starts from zero and a plain f32 add
// accumulates it: Ada's MMA loses bits when it accumulates, and this takes the RMS error to a quarter
// of the a16-FP8 kernel's (random full-range codes, K = 2048) for 0.1 us a launch.
//
// In a CUDA graph at 3 rows, K = 2048, against one a16-FP8 launch pair per projection: Qwen4's shared
// expert gate | up with its product 11.3 -> 3.9 us, a QSA layer's six projections (9856 rows) 44.1 ->
// 24.8 us, a GDN layer's qkv, z and bf16 a | b 37.8 -> 30.0 us, a lone [512, 2048] 5.1 -> 3.1 us. A
// lone [2048, 4096] ties at 3 rows and loses from 8.
//
// SwiGLU: a block holds one gate tile and the matching up tile, and its epilogue writes
// silu(gate) * up, bit-identical to the launch over both followed by the swiglu kernel.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "velox_common.cuh"

namespace {

constexpr int KS = 8;       // warps that split K, for every row tile
constexpr int kUnroll = 4;  // steps whose weight loads are issued together
constexpr int kMaxSegs = 8;
constexpr int kStepK = 64;  // K values of a row per step

// One projection: rows row_begin.. of a parent [parent_rows, k], into y[t * ld + r].
struct Seg {
    const uint8_t* w;
    long long parent_rows, row_begin;
    float* y;
    long long ld;
    int rows, tile_begin;  // tile_begin: first 16-row tile of this segment in the launch
    int bf16;              // bf16 values, else E4M3 codes with bf16 row scales
};

struct Args {
    const float* x;
    int m, nseg, tiles;
    long long k;
    Seg seg[kMaxSegs];
};

__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Two E4M3 codes (low byte first) as bf16x2: exact through f16.
__device__ __forceinline__ uint32_t e4m3x2_bf16x2(uint32_t x) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(static_cast<uint16_t>(x)));
    const __half2 hh = *reinterpret_cast<const __half2*>(&h);
    return pack_bf16(__low2float(hh), __high2float(hh));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t word(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

__device__ __forceinline__ int seg_of(const Args& p, int tile) {
    int s = 0;
#pragma unroll
    for (int i = 1; i < kMaxSegs; ++i)
        if (i < p.nseg && tile >= p.seg[i].tile_begin) s = i;
    return s;
}

__device__ __forceinline__ float row_scale(const Args& p, const Seg& s, int row) {
    if (s.bf16) return 1.0f;
    const uint8_t* plane = s.w + (s.parent_rows * p.k + 255) / 256 * 256;
    return __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(plane)[s.row_begin + row]) << 16);
}

// Accumulates steps s_begin..s_end of one 16-row tile against every token. B2: bf16 weights.
template <int NT, bool B2>
__device__ __forceinline__ void stream(const Args& p, const Seg& sg, int r0, int s_begin, int s_end, int lane,
                                       float (&acc)[NT / 8][4]) {
    constexpr int W = B2 ? 2 : 1;  // uint4 per lane, row and step
    const int g = lane / 4, c = lane % 4;
    const long long k = p.k;
    const int ra = min(r0 + g, sg.rows - 1), rb = min(r0 + g + 8, sg.rows - 1);
    const uint8_t* wa = sg.w + (sg.row_begin + ra) * k * W + c * 16 * W;
    const uint8_t* wb = sg.w + (sg.row_begin + rb) * k * W + c * 16 * W;
    const float* xa = p.x + static_cast<size_t>(g) * k + c * 16;
    const float* xb = xa + static_cast<size_t>(8) * k;
    const bool ta = g < p.m, tb = NT > 8 && g + 8 < p.m;
    for (int s0 = s_begin; s0 < s_end; s0 += kUnroll) {
        uint4 va[kUnroll][W], vb[kUnroll][W];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
            if (s0 + u < s_end)
#pragma unroll
                for (int i = 0; i < W; ++i) {
                    va[u][i] = reinterpret_cast<const uint4*>(wa + static_cast<long long>(s0 + u) * kStepK * W)[i];
                    vb[u][i] = reinterpret_cast<const uint4*>(wb + static_cast<long long>(s0 + u) * kStepK * W)[i];
                }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            if (s0 + u >= s_end) break;
            const long long kb = static_cast<long long>(s0 + u) * kStepK;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float dot[NT / 8][4] = {};
                uint32_t a0, a1, a2, a3;
                if constexpr (B2) {
                    a0 = word(va[u][j / 2], 2 * (j % 2)), a2 = word(va[u][j / 2], 2 * (j % 2) + 1);
                    a1 = word(vb[u][j / 2], 2 * (j % 2)), a3 = word(vb[u][j / 2], 2 * (j % 2) + 1);
                } else {
                    const uint32_t wra = word(va[u][0], j), wrb = word(vb[u][0], j);
                    a0 = e4m3x2_bf16x2(wra), a2 = e4m3x2_bf16x2(wra >> 16);
                    a1 = e4m3x2_bf16x2(wrb), a3 = e4m3x2_bf16x2(wrb >> 16);
                }
                const float4 v = ta ? __ldg(reinterpret_cast<const float4*>(xa + kb + 4 * j)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                mma_bf16(dot[0], a0, a1, a2, a3, pack_bf16(v.x, v.y), pack_bf16(v.z, v.w));
                if constexpr (NT > 8) {
                    const float4 q = tb ? __ldg(reinterpret_cast<const float4*>(xb + kb + 4 * j)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    mma_bf16(dot[1], a0, a1, a2, a3, pack_bf16(q.x, q.y), pack_bf16(q.z, q.w));
                }
#pragma unroll
                for (int t = 0; t < NT / 8; ++t)
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[t][i] += dot[t][i];
            }
        }
    }
}

// NT token columns (8 or 16). SW: seg 0 is the gate and seg 1 the up; warps 0..7 take the gate tile
// blockIdx.x and 8..15 the matching up tile, and seg 0's y receives the product.
template <int NT, bool SW>
__global__ void __launch_bounds__((SW ? 2 : 1) * KS * VELOX_WARP) stream_kernel(const Args p) {
    __shared__ float red[SW ? 2 : 1][KS][16][NT];
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const int half = warp / KS, ks = warp % KS, steps = static_cast<int>(p.k / kStepK);
    const int tile = static_cast<int>(blockIdx.x) + (SW ? half * p.seg[1].tile_begin : 0);
    const Seg sg = p.seg[SW ? half : seg_of(p, tile)];
    const int r0 = (tile - sg.tile_begin) * 16, sb = steps * ks / KS, se = steps * (ks + 1) / KS;
    float acc[NT / 8][4] = {};
    if (sg.bf16) stream<NT, true>(p, sg, r0, sb, se, lane, acc);
    else stream<NT, false>(p, sg, r0, sb, se, lane, acc);
    // C fragment: acc[t][0..1] = row g, tokens 8t + 2c, +1; acc[t][2..3] = row g + 8.
#pragma unroll
    for (int t = 0; t < NT / 8; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            red[half][ks][lane / 4 + (i >= 2 ? 8 : 0)][8 * t + 2 * (lane % 4) + (i & 1)] = acc[t][i];
    __syncthreads();
    const auto sum = [&](int h, int r, int tok) {
        float v = 0.0f;
#pragma unroll
        for (int j = 0; j < KS; ++j) v += red[h][j][r][tok];
        return v;
    };
    for (int e = threadIdx.x; e < 16 * NT; e += blockDim.x) {
        const int r = e / NT, tok = e % NT, row = (SW ? static_cast<int>(blockIdx.x) * 16 : r0) + r;
        const Seg& s = p.seg[SW ? 0 : seg_of(p, tile)];
        if (tok >= p.m || row >= s.rows) continue;
        float v = sum(0, r, tok) * row_scale(p, s, row);
        if constexpr (SW) v = v / (1.0f + expf(-v)) * (sum(1, r, tok) * row_scale(p, p.seg[1], row));
        s.y[static_cast<size_t>(tok) * s.ld + row] = v;
    }
}

template <int NT>
int launch(const Args& p, bool swiglu) {
    if (swiglu) stream_kernel<NT, true><<<p.seg[1].tile_begin, 2 * KS * VELOX_WARP>>>(p);
    else stream_kernel<NT, false><<<p.tiles, KS * VELOX_WARP>>>(p);
    return velox_launch_status();
}

}  // namespace

// One part of velox_4090_linears_stream (C layout of the Rust `VeloxStreamPart`).
struct VeloxStreamPart {
    const uint8_t* w;
    long long parent_rows, row_begin;
    int rows, bf16;
    float* y;
    long long ld;
};

// For each of n (1..8) parts: y[t * ld + r] = bf16(x[t, :]) . W[row_begin + r, :]^T * row scale, over
// FP8 E4M3 row-scaled (or bf16, no scale) parents of the common K (a multiple of 64), 1 <= m <= 16, in
// one launch. swiglu: n = 2 parts of equal rows, gate and up; parts[0].y = silu(gate) * up.
// VELOX_ERR_UNSUPPORTED for other shapes.
VELOX_API int velox_4090_linears_stream(const float* x, int m, long long k, int n, const VeloxStreamPart* parts, int swiglu) {
    if (m < 1 || m > 16 || n < 1 || n > kMaxSegs || k < kStepK * 4 || k % kStepK != 0 || reinterpret_cast<uintptr_t>(x) % 16 != 0 ||
        (swiglu && (n != 2 || parts[0].rows != parts[1].rows)))
        return VELOX_ERR_UNSUPPORTED;
    Args p = {};
    p.x = x, p.m = m, p.k = k, p.nseg = n;
    for (int i = 0; i < n; ++i) {
        const VeloxStreamPart& q = parts[i];
        if (q.rows < 1 || q.row_begin < 0 || q.row_begin + q.rows > q.parent_rows || reinterpret_cast<uintptr_t>(q.w) % 16 != 0)
            return VELOX_ERR_UNSUPPORTED;
        p.seg[i] = Seg{q.w, q.parent_rows, q.row_begin, q.y, q.ld, q.rows, p.tiles, q.bf16};
        p.tiles += (q.rows + 15) / 16;
    }
    return m <= 8 ? launch<8>(p, swiglu != 0) : launch<16>(p, swiglu != 0);
}
