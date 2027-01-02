// RTX 5090 grouped weight-streaming linear: several FP8 E4M3 row-scaled projections of the same
// decode / verify activations (2..16 tokens, bf16 activations: ActQuant::Bf16) in one launch.
//
// rtx5090_stream.cu's kernel with a segment table: the row tiles of every projection are laid end
// to end and the K split is chosen once for all of them, so the launch keeps the GPU's memory
// pipes full where one small projection alone cannot (the ramp-up and tail of a 1-4 MB launch cost
// as much as streaming it). A Qwen4 attention layer's q / gate / k / v / index projections (9856
// rows of K 2048) take 14 us in one launch against 29 us in six; NInfer concatenates them into one
// matrix (fp8_a16_sliced_k_mma, grid 616) for the same reason.
//
// Precision is the stream kernel's: E4M3 widens exactly to bf16, x is rounded to bf16 (RNE),
// mma.m16n8k16 accumulates in f32, row scales apply in the epilogue. Only the K split (and so the
// order of the f32 partial sums) can differ from a standalone launch, which already differs between
// eager and captured launches (cluster splits only inside captures). Deterministic: fixed order.
// Recorded launches start early, as rtx5090_stream.cu's do.
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stdlib.h>

#include "velox_early.cuh"

namespace {

constexpr int kWarps = 8;
constexpr int kUnroll = 4;
constexpr int kClusterWarps = 2048;
constexpr int kMaxSegs = 8;
// Up to this many rows the kernels after this one may start with it; past it only once its sums are
// formed: they compute longer there, and blocks waiting beside them slow them down (a GDN layer at 8
// rows: 45.0 -> 41.9 us, at 2 rows 34.3 against 36.3, RTX 5090).
constexpr int kGoFirstRows = 4;
constexpr int kStepK = 64;  // FP8: a quad's 64 bytes of a row per step

// One projection: rows row_begin.. of an FP8 parent [parent_rows, k], into y[t * ld + r].
struct GroupSeg {
    const uint8_t* w;
    long long parent_rows, row_begin;
    float* y;
    long long ld;
    int rows, tile_begin;  // tile_begin: first 16-row tile of this segment in the launch
};

struct GroupArgs {
    const float* x;
    int m, nseg, tiles;
    long long k;
    GroupSeg seg[kMaxSegs];
};

__device__ __forceinline__ long long align256(long long v) { return (v + 255) / 256 * 256; }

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

__device__ __forceinline__ uint32_t fp8x2_bf16(uint32_t t) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(t & 0xffffu), __NV_E4M3);
    const float2 f = __half22float2(__half2(h));
    return pack_bf16(f.x, f.y);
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

// The segment holding global row tile `tile` (tiles past the last fall in the last segment).
__device__ __forceinline__ int seg_of(const GroupArgs& p, int tile) {
    int s = 0;
#pragma unroll
    for (int i = 1; i < kMaxSegs; ++i)
        if (i < p.nseg && tile >= p.seg[i].tile_begin) s = i;
    return s;
}

// FP8 row scale (bf16) of parent row `prow` of segment s.
__device__ __forceinline__ float row_scale(const GroupArgs& p, const GroupSeg& s, long long prow) {
    const unsigned short v = *reinterpret_cast<const unsigned short*>(s.w + align256(s.parent_rows * p.k) + 2 * prow);
    return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

// NT token columns (8 or 16), KS warps per row tile splitting K, CS CTAs of a cluster splitting it
// further: rtx5090_stream.cu's stream_kernel<kFp8, NT, KS, CS> over the segments' tiles.
template <int NT, int KS, int CS>
__global__ void __launch_bounds__(kWarps * VELOX_WARP) stream_group_kernel(const __grid_constant__ GroupArgs p) {
    if (p.m <= kGoFirstRows) early_go();
    constexpr int kLaneK = kStepK / 4;
    constexpr int kMmas = kLaneK / 4;
    constexpr int kTiles = kWarps / KS;
    constexpr int kSplit = KS * CS;
    __shared__ float red[KS > 1 ? kWarps : 1][16][NT];
    __shared__ float part[CS > 1 ? kTiles : 1][16][NT];

    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const int g = lane / 4, c = lane % 4;
    const int rank = CS > 1 ? static_cast<int>(blockIdx.x % CS) : 0;
    const int group = CS > 1 ? static_cast<int>(blockIdx.x / CS) : static_cast<int>(blockIdx.x);
    const int tile = group * kTiles + warp / KS;
    const GroupSeg& sg = p.seg[seg_of(p, tile)];
    const int r0 = (tile - sg.tile_begin) * 16;
    const int ks = rank * KS + warp % KS;
    const long long k = p.k;
    const int steps = static_cast<int>(k / kStepK);
    const bool live = tile < p.tiles && r0 < sg.rows;
    const int s_begin = steps * ks / kSplit, s_end = live ? steps * (ks + 1) / kSplit : s_begin;

    const int ra = min(r0 + g, sg.rows - 1), rb = min(r0 + g + 8, sg.rows - 1);
    const uint8_t* wa = sg.w + (sg.row_begin + ra) * k + c * 16;
    const uint8_t* wb = sg.w + (sg.row_begin + rb) * k + c * 16;
    const float* xa = p.x + static_cast<size_t>(g) * k + c * kLaneK;
    const float* xb = p.x + static_cast<size_t>(g + 8) * k + c * kLaneK;
    const bool ta = g < p.m, tb = NT > 8 && g + 8 < p.m;

    // The row scale of the one output this thread forms after the sums, where it forms one (KS > 1 and
    // at most 256 outputs a block), before the wait.
    constexpr bool kScaleFirst = KS > 1 && CS == 1 && kTiles * 16 * NT <= kWarps * VELOX_WARP;
    float own_scale = 0.0f;
    if constexpr (kScaleFirst) {
        const int e = threadIdx.x, t = group * kTiles + e / (16 * NT);
        if (e < kTiles * 16 * NT && t < p.tiles) {
            const GroupSeg& s = p.seg[seg_of(p, t)];
            const int row = (t - s.tile_begin) * 16 + (e / NT) % 16;
            if (row < s.rows)
                own_scale = __uint_as_float(static_cast<uint32_t>(__ldg(
                                reinterpret_cast<const unsigned short*>(s.w + align256(s.parent_rows * p.k)) +
                                s.row_begin + row)) << 16);
        }
    }

    float acc[NT / 8][4];
#pragma unroll
    for (int t = 0; t < NT / 8; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] = 0.0f;

    for (int s0 = s_begin; s0 < s_end; s0 += kUnroll) {
        uint4 va[kUnroll], vb[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            if (s0 + u < s_end) {
                va[u] = ld_stream(wa + static_cast<long long>(s0 + u) * 64);
                vb[u] = ld_stream(wb + static_cast<long long>(s0 + u) * 64);
            }
        }
        if (s0 == s_begin) early_wait();
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            if (s0 + u >= s_end) break;
            const long long kb = static_cast<long long>(s0 + u) * kStepK;
#pragma unroll
            for (int j = 0; j < kMmas; ++j) {
                const uint32_t ta4 = word(va[u], j), tb4 = word(vb[u], j);
                const uint32_t a0 = fp8x2_bf16(ta4), a2 = fp8x2_bf16(ta4 >> 16);
                const uint32_t a1 = fp8x2_bf16(tb4), a3 = fp8x2_bf16(tb4 >> 16);
                {
                    const float4 v = ta ? early_ld(reinterpret_cast<const float4*>(xa + kb + 4 * j))
                                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    mma_bf16(acc[0], a0, a1, a2, a3, pack_bf16(v.x, v.y), pack_bf16(v.z, v.w));
                }
                if (NT > 8) {
                    const float4 v = tb ? early_ld(reinterpret_cast<const float4*>(xb + kb + 4 * j))
                                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    mma_bf16(acc[NT / 8 - 1], a0, a1, a2, a3, pack_bf16(v.x, v.y), pack_bf16(v.z, v.w));
                }
            }
        }
    }

    early_wait();  // warps without a step too

    // Row `r` (of 16) of block tile `bt`, token `tok`: its sum times the row scale into its segment.
    auto emit = [&](int bt, int r, int tok, float v) {
        const int t = group * kTiles + bt;
        if (t >= p.tiles || tok >= p.m) return;
        const GroupSeg& s = p.seg[seg_of(p, t)];
        const int row = (t - s.tile_begin) * 16 + r;
        if (row < s.rows) 
            s.y[static_cast<size_t>(tok) * s.ld + row] = v * (kScaleFirst ? own_scale : row_scale(p, s, s.row_begin + row));
    };
    // C fragment: acc[t][0..1] = rows g, tokens 8t + 2c, +1; acc[t][2..3] = row g + 8.
    if (KS == 1 && CS == 1) {
#pragma unroll
        for (int t = 0; t < NT / 8; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) emit(warp, g + (i >= 2 ? 8 : 0), 8 * t + 2 * c + (i & 1), acc[t][i]);
        return;
    }
#pragma unroll
    for (int t = 0; t < NT / 8; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = g + (i >= 2 ? 8 : 0), tok = 8 * t + 2 * c + (i & 1);
            if (KS > 1)
                red[warp][r][tok] = acc[t][i];
            else
                part[warp][r][tok] = acc[t][i];
        }
    __syncthreads();
    early_go();
    if (KS > 1) {
        for (int e = threadIdx.x; e < kTiles * 16 * NT; e += kWarps * VELOX_WARP) {
            const int bt = e / (16 * NT), r = (e / NT) % 16, tok = e % NT;
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < KS; ++j) s += red[bt * KS + j][r][tok];
            if (CS > 1)
                part[CS > 1 ? bt : 0][r][tok] = s;
            else
                emit(bt, r, tok, s);
        }
    }
    if (CS == 1) return;
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    if (rank == 0) {
        for (int e = threadIdx.x; e < kTiles * 16 * NT; e += kWarps * VELOX_WARP) {
            const int bt = e / (16 * NT), r = (e / NT) % 16, tok = e % NT;
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < CS; ++j) s += cluster.map_shared_rank(&part[0][0][0], j)[e];
            emit(bt, r, tok, s);
        }
    }
    cluster.sync();
}

template <int NT, int KS, int CS>
int launch_cs(const GroupArgs& p, int groups) {
    return launch_early(p.m, stream_group_kernel<NT, KS, CS>, dim3(groups * CS), kWarps * VELOX_WARP, CS, p);
}

template <int NT, int KS>
int launch_ks(const GroupArgs& p, int cs, int groups) {
    switch (cs) {
        case 1: return launch_cs<NT, KS, 1>(p, groups);
        case 2: return launch_cs<NT, KS, 2>(p, groups);
        case 4: return launch_cs<NT, KS, 4>(p, groups);
        default: return launch_cs<NT, KS, 8>(p, groups);
    }
}

template <int NT>
int launch_nt(const GroupArgs& p, int ks, int cs) {
    const int groups = (p.tiles + kWarps / ks - 1) / (kWarps / ks);
    switch (ks) {
        case 1: return launch_ks<NT, 1>(p, cs, groups);
        case 2: return launch_ks<NT, 2>(p, cs, groups);
        case 4: return launch_ks<NT, 4>(p, cs, groups);
        default: return launch_ks<NT, 8>(p, cs, groups);
    }
}

// rtx5090_stream.cu's stream_split: warps per row tile, then cluster CTAs (graph captures only).
void group_split(int tiles, int steps, int& ks, int& cs) {
    ks = 1;
    while (ks < 8 && tiles * ks < 2048 && steps / (ks * 2) >= 2 * kUnroll) ks *= 2;
    static const bool no_cluster = getenv("VELOX_STREAM_NO_CLUSTER") != nullptr;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const bool capturing = !no_cluster && cudaStreamIsCapturing(cudaStreamPerThread, &capture) == cudaSuccess &&
                           capture == cudaStreamCaptureStatusActive;
    cs = 1;
    while (capturing && cs < 8 && tiles * ks * cs * 2 <= kClusterWarps && steps / (ks * cs * 2) >= 2) cs *= 2;
}

}  // namespace

// One part of velox_5090_linears_stream (C layout of the Rust `VeloxStreamPart`).
struct VeloxStreamPart {
    const uint8_t* w;
    long long parent_rows, row_begin;
    int rows;
    float* y;
    long long ld;
};

// For each of n (1..8) parts: y[t * ld + r] = bf16(x[t, :]) . W[row_begin + r, :]^T * scale[row_begin + r]
// over FP8 E4M3 row-scaled parents of the common K (a multiple of 64), 1 <= m <= 16, in one launch.
// VELOX_ERR_UNSUPPORTED for other shapes.
VELOX_API int velox_5090_linears_stream(const float* x, int m, long long k, int n, const VeloxStreamPart* parts) {
    if (m < 1 || m > 16 || n < 1 || n > kMaxSegs || k < kStepK || k % kStepK != 0 ||
        reinterpret_cast<uintptr_t>(x) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    GroupArgs p = {};
    p.x = x;
    p.m = m;
    p.k = k;
    p.nseg = n;
    int tiles = 0;
    for (int i = 0; i < n; ++i) {
        const VeloxStreamPart& q = parts[i];
        if (q.rows < 1 || q.ld < q.rows || q.row_begin < 0 || q.row_begin + q.rows > q.parent_rows ||
            reinterpret_cast<uintptr_t>(q.w) % 16 != 0)
            return VELOX_ERR_UNSUPPORTED;
        p.seg[i] = GroupSeg{q.w, q.parent_rows, q.row_begin, q.y, q.ld, q.rows, tiles};
        tiles += (q.rows + 15) / 16;
    }
    p.tiles = tiles;
    int ks, cs;
    group_split(tiles, static_cast<int>(k / kStepK), ks, cs);
    return m <= 8 ? launch_nt<8>(p, ks, cs) : launch_nt<16>(p, ks, cs);
}
