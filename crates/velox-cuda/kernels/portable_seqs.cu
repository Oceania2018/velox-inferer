// Causal self-attention of sequences packed back to back, nothing cached
// (velox_core::Backend::attention_causal_seqs): the prefill of many independent texts at once,
// e.g. an embedding model's batch. A sequence may also continue a prefix packed earlier in the
// same call (Backend::attention_prefix_seqs): its rows first attend to every row of the prefix,
// then causally to their own.
//
// Block (query tile of kSqBq rows of one sequence, query head); tiles never cross sequences
// (the host lists them). Key tiles of kSqBk rows (the prefix's, then from the sequence's start to
// the tile's last row) go through shared memory; an online softmax keeps the running max / sum per
// row. 256 threads:
// thread t owns rows 4 * (t / 16) .. + 3 of the tile, scores keys 2 * (t % 16) .. + 1 of each key
// tile and accumulates head dims (D / 16) * (t % 16) .. of the output, so the 16 threads of a
// half-warp share four rows (row max / sum by shuffles within the half-warp, probabilities through
// shared memory read back by the same half-warp). FP32 throughout (exact like attention_ranges,
// within summation order). Q and K are stored transposed so a thread reads four rows / two keys
// per head dim with one vector load.
#include <math.h>
#include <stdint.h>

#include "velox_common.cuh"

namespace {

constexpr int kSqBq = 64, kSqBk = 32, kSqThreads = 256;
constexpr int kSqLq = kSqBq + 4, kSqLk = kSqBk + 2, kSqLp = kSqBq + 4;

template <int D>
constexpr size_t seqs_smem_floats() {
    return static_cast<size_t>(D) * kSqLq + static_cast<size_t>(D) * kSqLk + static_cast<size_t>(kSqBk) * D +
           static_cast<size_t>(kSqBk) * kSqLp;
}

template <int D>
__global__ void __launch_bounds__(kSqThreads)
attention_seqs_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                      float* __restrict__ out, const uint32_t* __restrict__ tiles, int heads, int kv_heads,
                      float scale) {
    constexpr int kDpt = D / 16;  // output dims per thread
    extern __shared__ __align__(16) float sm[];
    float* qt = sm;                  // [D][kSqLq]: qt[d * kSqLq + row]
    float* kt = qt + D * kSqLq;      // [D][kSqLk]: kt[d * kSqLk + key]
    float* vs = kt + D * kSqLk;      // [kSqBk][D]
    float* pt = vs + kSqBk * D;      // [kSqBk][kSqLp]: probabilities, pt[key * kSqLp + row]
    const int tile = blockIdx.x, h = blockIdx.y, kh = h / (heads / kv_heads);
    const int q0 = static_cast<int>(tiles[5 * tile]), q1 = static_cast<int>(tiles[5 * tile + 1]);
    const int s0 = static_cast<int>(tiles[5 * tile + 2]);
    const int p0 = static_cast<int>(tiles[5 * tile + 3]), p1 = static_cast<int>(tiles[5 * tile + 4]);
    const int tid = threadIdx.x, cg = tid % 16, r0 = 4 * (tid / 16), dc = kDpt * cg;
    const long long qs = static_cast<long long>(heads) * D, ks = static_cast<long long>(kv_heads) * D;
    const int last = q1 - 1;
    // Rows of this thread's warp: 8 of them (two row groups); its key tiles past them are skipped.
    const int warp_last = q0 + 8 * (tid / 32) + 7;

    for (int i = tid; i < kSqBq * D; i += kSqThreads) {
        const int r = i / D, d = i % D;
        qt[d * kSqLq + r] = q0 + r < q1 ? q[(q0 + r) * qs + static_cast<long long>(h) * D + d] * scale : 0.0f;
    }
    float o[4][kDpt], m[4], l[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        m[i] = -INFINITY, l[i] = 0.0f;
#pragma unroll
        for (int e = 0; e < kDpt; ++e) o[i][e] = 0.0f;
    }
    // Key tiles: the prefix's (every row sees all of them), then the sequence's own (causal).
    const int prefix_tiles = (p1 - p0 + kSqBk - 1) / kSqBk;
    for (int kt_i = 0;; ++kt_i) {
        const bool own = kt_i >= prefix_tiles;
        const int k0 = own ? s0 + (kt_i - prefix_tiles) * kSqBk : p0 + kt_i * kSqBk;
        if (own && k0 > last) break;
        // Keys of this tile are rows k0 .. key_end (inclusive).
        const int key_end = own ? last : p1 - 1;
        __syncthreads();  // the previous tile's readers are done (and the Q tile is written)
        for (int i = tid; i < kSqBk * D; i += kSqThreads) {
            const int j = i / D, d = i % D, key = k0 + j;
            float kv = 0.0f, vv = 0.0f;
            if (key <= key_end) {
                const long long at = key * ks + static_cast<long long>(kh) * D + d;
                kv = k[at];
                vv = v[at];
            }
            kt[d * kSqLk + j] = kv;
            vs[j * D + d] = vv;
        }
        __syncthreads();
        if (own && k0 > warp_last) continue;  // every row of this warp is before the tile: all masked
        float s[4][2];
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i][0] = s[i][1] = 0.0f;
#pragma unroll 8
        for (int d = 0; d < D; ++d) {
            const float4 a = *reinterpret_cast<const float4*>(&qt[d * kSqLq + r0]);
            const float2 b = *reinterpret_cast<const float2*>(&kt[d * kSqLk + 2 * cg]);
            s[0][0] += a.x * b.x, s[0][1] += a.x * b.y;
            s[1][0] += a.y * b.x, s[1][1] += a.y * b.y;
            s[2][0] += a.z * b.x, s[2][1] += a.z * b.y;
            s[3][0] += a.w * b.x, s[3][1] += a.w * b.y;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = q0 + r0 + i;
            float mx = -INFINITY;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int key = k0 + 2 * cg + c;
                if (key > key_end || (own && key > row)) s[i][c] = -INFINITY;
                mx = fmaxf(mx, s[i][c]);
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            const float mn = fmaxf(m[i], mx);
            // A row with no key yet in this tile keeps its state (mn == m, finite after the
            // first tile, which always holds the prefix's or the sequence's first key).
            const float alpha = mn == -INFINITY ? 1.0f : __expf(m[i] - mn);
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const float p = s[i][c] == -INFINITY ? 0.0f : __expf(s[i][c] - mn);
                pt[(2 * cg + c) * kSqLp + r0 + i] = p;
                sum += p;
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            l[i] = l[i] * alpha + sum;
            m[i] = mn;
#pragma unroll
            for (int e = 0; e < kDpt; ++e) o[i][e] *= alpha;
        }
        __syncwarp();
#pragma unroll 4
        for (int j = 0; j < kSqBk; ++j) {
            const float4 p = *reinterpret_cast<const float4*>(&pt[j * kSqLp + r0]);
#pragma unroll
            for (int e = 0; e < kDpt; e += 4) {
                const float4 w = *reinterpret_cast<const float4*>(&vs[j * D + dc + e]);
                o[0][e] += p.x * w.x, o[0][e + 1] += p.x * w.y, o[0][e + 2] += p.x * w.z, o[0][e + 3] += p.x * w.w;
                o[1][e] += p.y * w.x, o[1][e + 1] += p.y * w.y, o[1][e + 2] += p.y * w.z, o[1][e + 3] += p.y * w.w;
                o[2][e] += p.z * w.x, o[2][e + 1] += p.z * w.y, o[2][e + 2] += p.z * w.z, o[2][e + 3] += p.z * w.w;
                o[3][e] += p.w * w.x, o[3][e + 1] += p.w * w.y, o[3][e + 2] += p.w * w.z, o[3][e + 3] += p.w * w.w;
            }
        }
        __syncwarp();  // pt is rewritten by the next tile's softmax
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = q0 + r0 + i;
        if (row >= q1) continue;
        const float inv = 1.0f / l[i];
        float* dst = out + row * qs + static_cast<long long>(h) * D + dc;
#pragma unroll
        for (int e = 0; e < kDpt; ++e) dst[e] = o[i][e] * inv;
    }
}

template <int D>
int launch_seqs(const float* q, const float* k, const float* v, float* out, const uint32_t* tiles, int n_tiles,
                int heads, int kv_heads) {
    const size_t smem = seqs_smem_floats<D>() * sizeof(float);
    static bool configured = false;
    if (!configured) {
        if (cudaError_t e = cudaFuncSetAttribute(attention_seqs_kernel<D>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 static_cast<int>(smem)))
            return static_cast<int>(e);
        configured = true;
    }
    attention_seqs_kernel<D><<<dim3(n_tiles, heads), kSqThreads, smem>>>(q, k, v, out, tiles, heads, kv_heads,
                                                                         rsqrtf(static_cast<float>(D)));
    return velox_launch_status();
}

}  // namespace

// Query tiles of kSqBq rows the host lists as (first row, end row, sequence start, prefix start,
// prefix end) tuples; prefix start == end: no prefix.
VELOX_API int velox_portable_attention_seqs_tile_rows() { return kSqBq; }

VELOX_API int velox_portable_attention_seqs(const float* q, const float* k, const float* v, float* out,
                                            const uint32_t* tiles, int n_tiles, int heads, int kv_heads, int d) {
    if (n_tiles == 0) return 0;
    if (kv_heads <= 0 || heads % kv_heads != 0) return VELOX_ERR_UNSUPPORTED;
    switch (d) {
        case 64:
            return launch_seqs<64>(q, k, v, out, tiles, n_tiles, heads, kv_heads);
        case 128:
            return launch_seqs<128>(q, k, v, out, tiles, n_tiles, heads, kv_heads);
        default:
            return VELOX_ERR_UNSUPPORTED;
    }
}
