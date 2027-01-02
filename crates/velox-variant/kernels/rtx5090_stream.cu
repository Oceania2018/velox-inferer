// RTX 5090 weight-streaming linear for decode and speculative verify (1..16 tokens): NVFP4 and FP8
// E4M3 row-scaled weights, bf16 activations (ActQuant::Bf16), one launch.
//
// These widths are bound by reading the weights once, so the kernel keeps as many 16-byte weight
// loads in flight as it can and does nothing else between them: no shared-memory staging, no
// activation pre-pass, no separate split-K reduction. A warp owns a 16-row tile and a K range;
// each lane streams 16 contiguous bytes of rows g and g + 8 (g = lane / 4) per step, decodes them
// exactly to bf16 (E4M3 widens exactly; E2M1 times its E4M3 block scale needs at most 5
// significant bits) and feeds mma.m16n8k16 with them as the A operand.
//
// The dot product does not care about the order of K, so the MMA's logical K is a permutation of
// the physical one: lane (g, c) supplies logical K {2c, 2c+1, 2c+8, 2c+9} of MMA j from physical
// K base + 16c + 4j + {0, 1, 2, 3} (FP8; NVFP4 uses 32c), i.e. from the 16 bytes it loaded, and
// reads the activations (B operand, token g) at the same physical K as one float4. Matrices with
// few row tiles split K over the warps of a block, which sum their partials in shared memory in a
// fixed order, so results are deterministic. Matrices with fewer row tiles than it takes to fill the
// GPU (HC-style [256 x 8192], small shared-expert downs) also split K over the CTAs of a thread-block
// cluster: each CTA reduces its warps' partials, then cluster rank 0 sums the CTAs' sums through
// distributed shared memory, again in a fixed order. Cluster size 1 is the plain kernel.
//
// SwiGLU (SW): y = silu(gate) * up for a gate / up pair stored as one [gate; up] (or [up; gate])
// parent range. Each warp streams the same K range of its gate tile and of the matching up tile,
// with the K split the plain launch over all 2 x width rows would choose, so both dot products are
// summed exactly as that launch sums them; the epilogue then forms g / (1 + exp(-g)) * u as the
// portable swiglu kernel does. Bit-identical to linear + swiglu, one launch instead of two.
//
// Recorded launches start early (velox_early.cuh): a warp requests its first kUnroll steps of weights,
// all of them where K is split that far, before it waits for the activations.
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stdlib.h>

#include "velox_early.cuh"

namespace {

constexpr int kFp8 = 0, kNvfp4 = 1;
constexpr int kWarps = 8;
constexpr int kUnroll = 4;  // steps whose weight loads are issued together
// Warps a launch splits K for before it stops adding cluster CTAs (about 12 per SM, as the K split inside a block aims for).
constexpr int kClusterWarps = 2048;

struct StreamArgs {
    const float* x;
    int m;
    const uint8_t* w;
    long long parent_rows, k, row_begin;
    int rows;
    float* y;
    long long up_begin;  // SW: the up rows' first parent row (gate rows start at row_begin)
};

__device__ __forceinline__ long long align256(long long v) { return (v + 255) / 256 * 256; }

// Same tiling as velox_core::format's block_scale_k16_m128x4_v1 (portable nvfp4_scale_offset).
__device__ __forceinline__ long long nvfp4_scale_offset(long long n, long long g, long long k) {
    const long long k_tiles = k / 64;
    const long long row_tile = n / 128, row_inner = n % 128, scale_tile = g / 4, scale_lane = g % 4;
    return (row_tile * k_tiles + scale_tile) * 512 + (row_inner % 32) * 16 + (row_inner / 32) * 4 + scale_lane;
}

__device__ __forceinline__ uint4 ld_stream(const uint8_t* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float e4m3_f32(uint32_t b) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b & 0xffu), __NV_E4M3);
    return __half2float(__half(h));
}

// The two E4M3 codes in the low 16 bits of t as a bf16 pair.
__device__ __forceinline__ uint32_t fp8x2_bf16(uint32_t t) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(t & 0xffffu), __NV_E4M3);
    const float2 f = __half22float2(__half2(h));
    return pack_bf16(f.x, f.y);
}

// The two E2M1 codes in the low byte of t times s as a bf16 pair. Each nibble's magnitude bits go
// to f16 bits [11:9] and its sign to bit 15, giving the code value times 2^-14; s carries 2^14.
__device__ __forceinline__ uint32_t fp4x2_bf16(uint32_t t, float s) {
    const uint32_t h = ((t & 0x7u) << 9) | ((t & 0x8u) << 12) | ((t & 0x70u) << 21) | ((t & 0x80u) << 24);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    return pack_bf16(f.x * s, f.y * s);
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

// NT token columns (8, 16 or 32), KS warps per row tile splitting K, CS CTAs of a cluster splitting it
// further (each CTA takes K range rank of CS, its warps split that).
// SW: SwiGLU over p.rows gate rows (see the header); NS = 2 row sets per warp (gate, up).
template <int FMT, int NT, int KS, int CS, bool SW = false>
__global__ void __launch_bounds__(kWarps * VELOX_WARP) stream_kernel(StreamArgs p) {
    early_go();
    constexpr int kStepK = FMT == kFp8 ? 64 : 128;  // K per step (a quad's 64 bytes of a row)
    constexpr int kLaneK = kStepK / 4;              // K per lane per step
    constexpr int kMmas = kLaneK / 4;               // MMAs per step
    constexpr int kTiles = kWarps / KS;
    constexpr int kSplit = KS * CS;
    constexpr int NS = SW ? 2 : 1;
    __shared__ float red[NS][KS > 1 ? kWarps : 1][16][NT];
    __shared__ float part[NS][CS > 1 ? kTiles : 1][16][NT];

    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const int g = lane / 4, c = lane % 4;
    const int rank = CS > 1 ? static_cast<int>(blockIdx.x % CS) : 0;
    const int group = CS > 1 ? static_cast<int>(blockIdx.x / CS) : static_cast<int>(blockIdx.x);
    const int r0 = (group * kTiles + warp / KS) * 16;
    const int ks = rank * KS + warp % KS;
    const long long k = p.k;
    const int steps = static_cast<int>(k / kStepK);
    const int s_begin = steps * ks / kSplit, s_end = r0 < p.rows ? steps * (ks + 1) / kSplit : s_begin;

    const int ra = min(r0 + g, p.rows - 1), rb = min(r0 + g + 8, p.rows - 1);
    const long long pa = p.row_begin + ra, pb = p.row_begin + rb;
    const long long row_bytes = FMT == kFp8 ? k : k / 2;
    const uint8_t* wa = p.w + pa * row_bytes + c * 16;
    const uint8_t* wb = p.w + pb * row_bytes + c * 16;
    // SW: the up rows of the same tile (second row set).
    const long long ua = p.up_begin + ra, ub = p.up_begin + rb;
    const uint8_t* wua = p.w + ua * row_bytes + c * 16;
    const uint8_t* wub = p.w + ub * row_bytes + c * 16;
    const long long scale_plane = align256(p.parent_rows * k / 2);
    const float* xa = p.x + static_cast<size_t>(g) * k + c * kLaneK;

    float acc[NS][NT / 8][4];
#pragma unroll
    for (int n = 0; n < NS; ++n)
#pragma unroll
        for (int t = 0; t < NT / 8; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[n][t][i] = 0.0f;

    for (int s0 = s_begin; s0 < s_end; s0 += kUnroll) {
        uint4 va[kUnroll], vb[kUnroll], vua[SW ? kUnroll : 1], vub[SW ? kUnroll : 1];
        float sa[kUnroll][2], sb[kUnroll][2];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            if (s0 + u < s_end) {
                va[u] = ld_stream(wa + static_cast<long long>(s0 + u) * 64);
                vb[u] = ld_stream(wb + static_cast<long long>(s0 + u) * 64);
                if constexpr (SW) {
                    vua[u] = ld_stream(wua + static_cast<long long>(s0 + u) * 64);
                    vub[u] = ld_stream(wub + static_cast<long long>(s0 + u) * 64);
                }
            }
        }
        if (FMT == kNvfp4) {
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                if (s0 + u < s_end) {
                    // This lane's 32 values are 16-value groups gi and gi + 1 (gi even): adjacent bytes.
                    const long long gi = static_cast<long long>(s0 + u) * 8 + 2 * c;
                    const uint32_t qa = __ldg(reinterpret_cast<const unsigned short*>(
                        p.w + scale_plane + nvfp4_scale_offset(pa, gi, k)));
                    const uint32_t qb = __ldg(reinterpret_cast<const unsigned short*>(
                        p.w + scale_plane + nvfp4_scale_offset(pb, gi, k)));
                    sa[u][0] = e4m3_f32(qa) * 16384.0f, sa[u][1] = e4m3_f32(qa >> 8) * 16384.0f;
                    sb[u][0] = e4m3_f32(qb) * 16384.0f, sb[u][1] = e4m3_f32(qb >> 8) * 16384.0f;
                }
            }
        }
        if (s0 == s_begin) early_wait();
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            if (s0 + u >= s_end) break;
            const long long kb = static_cast<long long>(s0 + u) * kStepK;
#pragma unroll
            for (int j = 0; j < kMmas; ++j) {
                uint32_t a0, a1, a2, a3;
                if (FMT == kFp8) {
                    const uint32_t ta4 = word(va[u], j), tb4 = word(vb[u], j);
                    a0 = fp8x2_bf16(ta4), a2 = fp8x2_bf16(ta4 >> 16);
                    a1 = fp8x2_bf16(tb4), a3 = fp8x2_bf16(tb4 >> 16);
                } else {
                    const uint32_t ta2 = word(va[u], j / 2) >> (16 * (j & 1));
                    const uint32_t tb2 = word(vb[u], j / 2) >> (16 * (j & 1));
                    const float sca = sa[u][j / 4], scb = sb[u][j / 4];
                    a0 = fp4x2_bf16(ta2, sca), a2 = fp4x2_bf16(ta2 >> 8, sca);
                    a1 = fp4x2_bf16(tb2, scb), a3 = fp4x2_bf16(tb2 >> 8, scb);
                }
                // SW (FP8 only): the up tile's A fragments.
                uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
                if constexpr (SW) {
                    const uint32_t ta4 = word(vua[u], j), tb4 = word(vub[u], j);
                    u0 = fp8x2_bf16(ta4), u2 = fp8x2_bf16(ta4 >> 16);
                    u1 = fp8x2_bf16(tb4), u3 = fp8x2_bf16(tb4 >> 16);
                }
#pragma unroll
                for (int t = 0; t < NT / 8; ++t) {
                    const float4 v = g + 8 * t < p.m ? early_ld(reinterpret_cast<const float4*>(xa + 8 * t * k + kb + 4 * j))
                                                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const uint32_t b0 = pack_bf16(v.x, v.y), b1 = pack_bf16(v.z, v.w);
                    mma_bf16(acc[0][t], a0, a1, a2, a3, b0, b1);
                    if constexpr (SW) mma_bf16(acc[NS - 1][t], u0, u1, u2, u3, b0, b1);
                }
            }
        }
    }

    early_wait();  // warps without a step too: nothing is written before the kernel before this one ended

    // Output scale of a parent row: FP8's bf16 row scale, NVFP4's 1 / global divisor.
    auto post = [&](long long prow) {
        if (FMT == kFp8) {
            const unsigned short s =
                *reinterpret_cast<const unsigned short*>(p.w + align256(p.parent_rows * k) + 2 * prow);
            return __uint_as_float(static_cast<uint32_t>(s) << 16);
        }
        return 1.0f / *reinterpret_cast<const float*>(p.w + scale_plane + p.parent_rows * k / 16);
    };
    // SW: the output of gate row `row` from its gate and up sums (each times its row scale), as
    // linear's outputs then the swiglu kernel form it.
    auto emit = [&](int row, int tok, float sg, float su) {
        const float yg = sg * post(p.row_begin + row);
        if constexpr (SW) {
            const float yu = su * post(p.up_begin + row);
            p.y[static_cast<size_t>(tok) * p.rows + row] = yg / (1.0f + expf(-yg)) * yu;
        } else {
            (void)su;
            p.y[static_cast<size_t>(tok) * p.rows + row] = yg;
        }
    };
    // C fragment: acc[t][0..1] = rows g, tokens 8t + 2c, +1; acc[t][2..3] = row g + 8.
    if (KS == 1 && CS == 1) {
#pragma unroll
        for (int t = 0; t < NT / 8; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = r0 + g + (i >= 2 ? 8 : 0), tok = 8 * t + 2 * c + (i & 1);
                if (row < p.rows && tok < p.m) emit(row, tok, acc[0][t][i], acc[NS - 1][t][i]);
            }
        return;
    }
#pragma unroll
    for (int n = 0; n < NS; ++n)
#pragma unroll
        for (int t = 0; t < NT / 8; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = g + (i >= 2 ? 8 : 0), tok = 8 * t + 2 * c + (i & 1);
                if (KS > 1)
                    red[n][warp][r][tok] = acc[n][t][i];
                else
                    part[n][warp][r][tok] = acc[n][t][i];  // KS 1 (then CS > 1): the warp's sum is the CTA's
            }
    __syncthreads();
    if (KS > 1) {
        for (int e = threadIdx.x; e < kTiles * 16 * NT; e += kWarps * VELOX_WARP) {
            const int tile = e / (16 * NT), r = (e / NT) % 16, tok = e % NT;
            float sn[NS];
#pragma unroll
            for (int n = 0; n < NS; ++n) {
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < KS; ++j) s += red[n][tile * KS + j][r][tok];
                sn[n] = s;
                if (CS > 1) part[n][CS > 1 ? tile : 0][r][tok] = s;
            }
            if (CS > 1) continue;
            const int row = (group * kTiles + tile) * 16 + r;
            if (row < p.rows && tok < p.m) emit(row, tok, sn[0], sn[NS - 1]);
        }
    }
    if (CS == 1) return;
    // The cluster's CTAs hold partial sums over their K ranges; rank 0 adds them in rank order.
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    if (rank == 0) {
        for (int e = threadIdx.x; e < kTiles * 16 * NT; e += kWarps * VELOX_WARP) {
            const int tile = e / (16 * NT), r = (e / NT) % 16, tok = e % NT;
            const int row = (group * kTiles + tile) * 16 + r;
            if (row >= p.rows || tok >= p.m) continue;
            float sn[NS];
#pragma unroll
            for (int n = 0; n < NS; ++n) {
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < CS; ++j) s += cluster.map_shared_rank(&part[n][0][0][0], j)[e];
                sn[n] = s;
            }
            emit(row, tok, sn[0], sn[NS - 1]);
        }
    }
    // Keep every CTA's shared memory alive until rank 0 has read it.
    cluster.sync();
}

// stream_kernel<kFp8, NT, KS, CS, SW> where KS * CS is 16 and a warp has at most kUnroll steps (a 4096 ->
// 2048 projection, a shared expert's gate and up): one CTA of 16 warps per row tile. Everything that is
// not an activation is read before the wait, and the partials meet in the CTA's own shared memory: after
// the wait there is one trip to memory instead of four (activations, two cluster barriers, row scales).
// The partials and the order they are summed in are stream_kernel's: bit-identical.
constexpr int kWideWarps = 16;
template <int NT, int KS, bool SW>
__global__ void __launch_bounds__(kWideWarps * VELOX_WARP) stream_wide_kernel(StreamArgs p) {
    constexpr int NS = SW ? 2 : 1, CS = kWideWarps / KS;
    early_go();
    __shared__ float red[NS][kWideWarps][16][NT];
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP, g = lane / 4, c = lane % 4;
    const int r0 = blockIdx.x * 16, steps = static_cast<int>(p.k / 64);
    const int s0 = steps * warp / kWideWarps, n = steps * (warp + 1) / kWideWarps - s0;
    const long long first[2] = {p.row_begin, p.up_begin};
    uint4 va[NS][kUnroll], vb[NS][kUnroll];
    // The output this thread forms: row er of the tile, token et.
    const int e = threadIdx.x, er = e / NT % 16, et = e % NT;
    const bool out = e < 16 * NT && r0 + er < p.rows && et < p.m;
    float scale[NS];
    const unsigned short* scales = reinterpret_cast<const unsigned short*>(p.w + align256(p.parent_rows * p.k));
#pragma unroll
    for (int i = 0; i < NS; ++i) {
        const uint8_t* wa = p.w + (first[i] + min(r0 + g, p.rows - 1)) * p.k + c * 16;
        const uint8_t* wb = p.w + (first[i] + min(r0 + g + 8, p.rows - 1)) * p.k + c * 16;
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
            if (u < n) {
                va[i][u] = ld_stream(wa + static_cast<long long>(s0 + u) * 64);
                vb[i][u] = ld_stream(wb + static_cast<long long>(s0 + u) * 64);
            }
        scale[i] = out ? __uint_as_float(static_cast<uint32_t>(__ldg(scales + first[i] + r0 + er)) << 16) : 0.0f;
    }
    early_wait();
    const float* xa = p.x + static_cast<size_t>(g) * p.k + c * 16;
    float acc[NS][NT / 8][4];
#pragma unroll
    for (int i = 0; i < NS; ++i)
#pragma unroll
        for (int t = 0; t < NT / 8; ++t)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][t][j] = 0.0f;
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
        if (u >= n) break;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int t = 0; t < NT / 8; ++t) {
                const float4 v = g + 8 * t < p.m ? early_ld(reinterpret_cast<const float4*>(
                                                       xa + 8 * t * p.k + static_cast<long long>(s0 + u) * 64 + 4 * j))
                                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const uint32_t b0 = pack_bf16(v.x, v.y), b1 = pack_bf16(v.z, v.w);
#pragma unroll
                for (int i = 0; i < NS; ++i) {
                    const uint32_t ta = word(va[i][u], j), tb = word(vb[i][u], j);
                    mma_bf16(acc[i][t], fp8x2_bf16(ta), fp8x2_bf16(tb), fp8x2_bf16(ta >> 16), fp8x2_bf16(tb >> 16), b0,
                             b1);
                }
            }
    }
#pragma unroll
    for (int i = 0; i < NS; ++i)
#pragma unroll
        for (int t = 0; t < NT / 8; ++t)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                red[i][warp][g + (j >= 2 ? 8 : 0)][8 * t + 2 * c + (j & 1)] = acc[i][t][j];
    __syncthreads();
    if (!out) return;
    float y[NS];
#pragma unroll
    for (int i = 0; i < NS; ++i) {
        float total = 0.0f;
#pragma unroll
        for (int r = 0; r < CS; ++r) {
            float part = 0.0f;
#pragma unroll
            for (int j = 0; j < KS; ++j) part += red[i][r * KS + j][er][et];
            total += part;
        }
        y[i] = total * scale[i];
    }
    float& d = p.y[static_cast<size_t>(et) * p.rows + r0 + er];
    if constexpr (SW) d = y[0] / (1.0f + expf(-y[0])) * y[1];
    else d = y[0];
}

template <int FMT, int NT, int KS, int CS, bool SW>
int launch_cs(const StreamArgs& p, int groups) {
    if constexpr (FMT == kFp8 && NT <= 16 && KS * CS == kWideWarps && CS > 1) {
        static const bool off = getenv("VELOX_STREAM_NO_WIDE") != nullptr;
        if (!off && p.k / 64 <= kWideWarps * kUnroll)
            return launch_early(p.m, stream_wide_kernel<NT, KS, SW>, dim3((p.rows + 15) / 16), kWideWarps * VELOX_WARP, 1, p);
    }
    return launch_early(p.m, stream_kernel<FMT, NT, KS, CS, SW>, dim3(groups * CS), kWarps * VELOX_WARP, CS, p);
}

template <int FMT, int NT, int KS, bool SW>
int launch_ks(const StreamArgs& p, int cs, int groups) {
    switch (cs) {
        case 1: return launch_cs<FMT, NT, KS, 1, SW>(p, groups);
        case 2: return launch_cs<FMT, NT, KS, 2, SW>(p, groups);
        case 4: return launch_cs<FMT, NT, KS, 4, SW>(p, groups);
        default: return launch_cs<FMT, NT, KS, 8, SW>(p, groups);
    }
}

template <int FMT, int NT, bool SW = false>
int launch_nt(const StreamArgs& p, int ks, int cs, int tiles) {
    const int groups = (tiles + kWarps / ks - 1) / (kWarps / ks);
    switch (ks) {
        case 1:
        case 2:
            // 32 tokens of a SwiGLU pair at one or two warps per tile do not fit the block's static
            // shared memory (48 KB): callers split K at least four ways there.
            if constexpr (SW && NT > 16) return VELOX_ERR_UNSUPPORTED;
            else return ks == 1 ? launch_ks<FMT, NT, 1, SW>(p, cs, groups) : launch_ks<FMT, NT, 2, SW>(p, cs, groups);
        case 4: return launch_ks<FMT, NT, 4, SW>(p, cs, groups);
        default: return launch_ks<FMT, NT, 8, SW>(p, cs, groups);
    }
}

// The K split (warps per row tile, CTAs per cluster) of a plain launch over `tiles` row tiles.
void stream_split(int tiles, int steps, int& ks, int& cs) {
    ks = 1;
    while (ks < 8 && tiles * ks < 2048 && steps / (ks * 2) >= 2 * kUnroll) ks *= 2;
    // Still too few warps (a few row tiles): split K over up to 8 CTAs of a cluster, each warp
    // keeping at least two steps. Only inside a graph capture: an eager cluster launch costs the
    // host several times a plain one (WSL), more than the kernel saves. `VELOX_STREAM_NO_CLUSTER`
    // keeps one CTA per row group.
    static const bool no_cluster = getenv("VELOX_STREAM_NO_CLUSTER") != nullptr;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const bool capturing = !no_cluster && cudaStreamIsCapturing(cudaStreamPerThread, &capture) == cudaSuccess &&
                           capture == cudaStreamCaptureStatusActive;
    cs = 1;
    while (capturing && cs < 8 && tiles * ks * cs * 2 <= kClusterWarps && steps / (ks * cs * 2) >= 2) cs *= 2;
}

}  // namespace

// y[m, rows] = bf16(x[m, k]) . W[row_begin + r, :]^T for 1 <= m <= 16. fmt 0: FP8 E4M3
// row-scaled (K % 64 == 0), 1: NVFP4 (K % 128 == 0). Returns VELOX_ERR_UNSUPPORTED for other shapes.
VELOX_API int velox_5090_linear_stream(const float* x, int m, const uint8_t* w, long long parent_rows, long long k,
                                       long long row_begin, int rows, int fmt, float* y) {
    const int step = fmt == kFp8 ? 64 : 128;
    if (m < 1 || m > 16 || rows < 1 || k % step != 0 || reinterpret_cast<uintptr_t>(w) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(x) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    const StreamArgs p{x, m, w, parent_rows, k, row_begin, rows, y, 0};
    const int tiles = (rows + 15) / 16;
    // Enough warps in flight to cover the memory latency (about 12 per SM on 170 SMs), while each
    // keeps at least two unrolled batches of K.
    const int steps = static_cast<int>(k / step);
    int ks, cs;
    stream_split(tiles, steps, ks, cs);
    if (fmt == kFp8)
        return m <= 8 ? launch_nt<kFp8, 8>(p, ks, cs, tiles) : launch_nt<kFp8, 16>(p, ks, cs, tiles);
    return m <= 8 ? launch_nt<kNvfp4, 8>(p, ks, cs, tiles) : launch_nt<kNvfp4, 16>(p, ks, cs, tiles);
}

// y[m, width] = silu(g) * u with g = bf16(x) . W[gate_begin + r, :]^T and u likewise from up_begin,
// for an FP8 E4M3 row-scaled pair of one parent, 1 <= m <= 32, width % 16 == 0, K % 64 == 0:
// bit-identical to velox_5090_linear_stream over the 2 x width rows of the pair, then swiglu.
// VELOX_ERR_UNSUPPORTED otherwise.
VELOX_API int velox_5090_linear_swiglu_stream(const float* x, int m, const uint8_t* w, long long parent_rows,
                                              long long k, long long gate_begin, long long up_begin, int width,
                                              float* y) {
    if (m < 1 || m > 32 || width < 16 || width % 16 != 0 || k % 64 != 0 ||
        reinterpret_cast<uintptr_t>(w) % 16 != 0 || reinterpret_cast<uintptr_t>(x) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    const StreamArgs p{x, m, w, parent_rows, k, gate_begin, width, y, up_begin};
    int ks, cs;
    // The split of the plain launch over both halves' 2 x width rows.
    stream_split(2 * width / 16, static_cast<int>(k / 64), ks, cs);
    if (m > 16) {
        if (k < 4 * 64) return VELOX_ERR_UNSUPPORTED;
        ks = ks < 4 ? 4 : ks;
        return launch_nt<kFp8, 32, true>(p, ks, cs, width / 16);
    }
    return m <= 8 ? launch_nt<kFp8, 8, true>(p, ks, cs, width / 16) : launch_nt<kFp8, 16, true>(p, ks, cs, width / 16);
}
