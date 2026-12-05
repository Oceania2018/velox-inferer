// Portable kernels for Qwen4-Exp (docs/qwen4_exp.md): hyper-connection streams, PLE gating and its
// dilated convolution, MoE routing, the QSA indexer's pooling and selection. Simple and correct on
// every supported architecture; hardware branches replace them with tuned kernels.
#include <math.h>
#include <stdint.h>

#include "velox_common.cuh"

namespace {

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float siluf_(float x) { return x * sigmoidf_(x); }

__device__ __forceinline__ float bf16_f32_(unsigned b) { return __uint_as_float(b << 16); }

// ---- rms_norm_groups: one block per (row, group) ----

__global__ void rms_norm_groups_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                                       int groups, int dim, float eps) {
    __shared__ float scratch[VELOX_WARP];
    const size_t base = static_cast<size_t>(blockIdx.x) * dim;
    const float* wg = w + static_cast<size_t>(blockIdx.x % groups) * dim;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) ss += x[base + c] * x[base + c];
    ss = velox_block_sum(ss, scratch);
    const float inv = rsqrtf(ss / static_cast<float>(dim) + eps);
    for (int c = threadIdx.x; c < dim; c += blockDim.x) y[base + c] = x[base + c] * inv * wg[c];
}

__global__ void silu_kernel(float* __restrict__ x, long long len) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < len;
         i += static_cast<long long>(gridDim.x) * blockDim.x)
        x[i] = siluf_(x[i]);
}

// out[r][d] = mean_s xn[r][s][d] * sigmoid(gate[r][s][d])
__global__ void hc_mix_kernel(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ out,
                              long long rows, int streams, int dim) {
    const long long n = rows * dim;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long r = i / dim, d = i % dim;
        float acc = 0.0f;
        for (int s = 0; s < streams; ++s) {
            const long long j = (r * streams + s) * dim + d;
            acc += xn[j] * sigmoidf_(gate[j]);
        }
        out[i] = acc / static_cast<float>(streams);
    }
}

// res[r][s][d] += y[r][d] * 2 sigmoid(inject[r * ld + col + s])
__global__ void hc_combine_kernel(float* __restrict__ res, const float* __restrict__ y, const float* __restrict__ inj,
                                  long long rows, int streams, int dim, int ld, int col) {
    const long long n = rows * streams * dim;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long d = i % dim, rs = i / dim, s = rs % streams, r = rs / streams;
        res[i] += y[r * dim + d] * (2.0f * sigmoidf_(inj[r * ld + col + s]));
    }
}

// One block per (row, stream): the gate from the stream's key . query, then the gated value.
__global__ void ple_gate_kernel(const float* __restrict__ key, const float* __restrict__ q,
                                const float* __restrict__ value, float* __restrict__ out, int streams, int dim) {
    __shared__ float scratch[VELOX_WARP];
    const size_t at = static_cast<size_t>(blockIdx.x) * dim;
    const float* v = value + static_cast<size_t>(blockIdx.x / streams) * dim;
    float s = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) s += key[at + c] * q[at + c];
    const float g = velox_block_sum(s, scratch) / sqrtf(static_cast<float>(dim));
    const float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
    const float gate = sigmoidf_(g > 0.0f ? mag : g < 0.0f ? -mag : 0.0f);
    for (int c = threadIdx.x; c < dim; c += blockDim.x) out[at + c] = v[c] * gate;
}

// out[t][c] = silu(sum_j w[j][c] u[t + j dil][c]) with u = [state; x].
__global__ void conv1d_dilated_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                      const float* __restrict__ state, float* __restrict__ out, int tokens,
                                      int channels, int width, int dil, const long long* __restrict__ pp) {
    if (pp != nullptr) state = reinterpret_cast<const float*>(pp[0]);
    const long long n = static_cast<long long>(tokens) * channels;
    const int hist = (width - 1) * dil;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int t = static_cast<int>(i / channels), c = static_cast<int>(i % channels);
        float acc = 0.0f;
        for (int j = 0; j < width; ++j) {
            const int u = t + j * dil;
            const float v = u < hist ? state[static_cast<size_t>(u) * channels + c]
                                     : x[static_cast<size_t>(u - hist) * channels + c];
            acc += w[static_cast<size_t>(j) * channels + c] * v;
        }
        out[i] = siluf_(acc);
    }
}

// New state row i is row tokens + i of u = [state; x]; ascending i only reads rows not yet written.
__global__ void conv1d_dilated_state_kernel(const float* __restrict__ x, float* __restrict__ state, int tokens,
                                            int channels, int hist, const long long* __restrict__ pp) {
    if (pp != nullptr) state = reinterpret_cast<float*>(pp[0]);
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    for (int i = 0; i < hist; ++i) {
        const int u = tokens + i;
        state[static_cast<size_t>(i) * channels + c] =
            u < hist ? state[static_cast<size_t>(u) * channels + c] : x[static_cast<size_t>(u - hist) * channels + c];
    }
}

__global__ void sigmoid_scale_rows_kernel(float* __restrict__ x, const float* __restrict__ gate, long long rows,
                                          int dim, long long goff, long long gstride) {
    const long long n = rows * dim;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x)
        x[i] *= sigmoidf_(gate[goff + (i / dim) * gstride]);
}

// ---- moe_route: one warp per row; k rounds of a warp argmax (ties to the lower id) ----

constexpr int kMoeKMax = 32;

// Lane l holds logits l, l + 32, ... of its row in registers (PER <= 32 per lane) and a mask of
// the selected ones. Each of the k rounds is a register scan and a warp argmax (ties to the lower
// id).
template <int PER>
__global__ void moe_route_kernel(const float* __restrict__ logits, float* __restrict__ ids, float* __restrict__ wts,
                                 float* __restrict__ counts, int rows, int row_len, int experts, int k) {
    const int r = blockIdx.x * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP;
    const int lane = threadIdx.x % VELOX_WARP;
    if (r >= rows) return;
    const float* row = logits + static_cast<size_t>(r) * row_len;
    float v[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int e = lane + i * VELOX_WARP;
        const float x = e < experts ? row[e] : -INFINITY;
        v[i] = x != x ? -INFINITY : x;  // NaN ranks below every number
    }
    unsigned taken = 0;  // bit i: this lane's expert lane + 32 i is selected (or past `experts`)
#pragma unroll
    for (int i = 0; i < PER; ++i)
        if (lane + i * VELOX_WARP >= experts) taken |= 1u << i;
    int sel[kMoeKMax];
    float val[kMoeKMax];
    for (int j = 0; j < k; ++j) {
        float best = -INFINITY;
        int best_i = -1;
#pragma unroll
        for (int i = 0; i < PER; ++i)  // ascending i: ties keep the lower id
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
        ids[static_cast<size_t>(r) * k + j] = __uint_as_float(static_cast<unsigned>(sel[j]));
        wts[static_cast<size_t>(r) * k + j] = expf(val[j] - val[0]) / sum;
        if (counts != nullptr) atomicAdd(counts + sel[j], 1.0f);
    }
}

// Larger expert counts: logits re-read from memory each round.
__global__ void moe_route_wide_kernel(const float* __restrict__ logits, float* __restrict__ ids, float* __restrict__ wts,
                                      float* __restrict__ counts, int rows, int row_len, int experts, int k) {
    const int r = blockIdx.x * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP;
    const int lane = threadIdx.x % VELOX_WARP;
    if (r >= rows) return;
    const float* row = logits + static_cast<size_t>(r) * row_len;
    int sel[kMoeKMax];
    float val[kMoeKMax];
    for (int j = 0; j < k; ++j) {
        float best = -INFINITY;
        int best_id = 0x7fffffff;
        for (int e = lane; e < experts; e += VELOX_WARP) {
            bool taken = false;
            for (int i = 0; i < j; ++i) taken |= sel[i] == e;
            const float v = row[e];
            const float key = v != v ? -INFINITY : v;
            if (!taken && (key > best || (key == best && e < best_id))) {
                best = key;
                best_id = e;
            }
        }
        for (int o = VELOX_WARP / 2; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, best_id, o);
            if (ob > best || (ob == best && oi < best_id)) {
                best = ob;
                best_id = oi;
            }
        }
        sel[j] = best_id;
        val[j] = best;
    }
    if (lane != 0) return;
    float sum = 0.0f;
    for (int j = 0; j < k; ++j) sum += expf(val[j] - val[0]);
    for (int j = 0; j < k; ++j) {
        ids[static_cast<size_t>(r) * k + j] = __uint_as_float(static_cast<unsigned>(sel[j]));
        wts[static_cast<size_t>(r) * k + j] = expf(val[j] - val[0]) / sum;
        if (counts != nullptr) atomicAdd(counts + sel[j], 1.0f);
    }
}

// ---- QSA pooling: one block per block row; dim <= 1024 ----
// Caches are strided (element offsets / strides) and hold f32 or bf16 (BF16) elements. Positions:
// `positions` [axes, blocks] (axis-major, i32 bits; pair i uses axis i % axes) or, when null,
// b * ratio + pos_delta for every axis.

__device__ __forceinline__ long long qsa_pool_pos(const float* positions, int axes, int blocks, int i, int pair,
                                                  int b, int ratio, long long delta) {
    if (positions != nullptr) return static_cast<int>(__float_as_uint(positions[(pair % axes) * blocks + i]));
    return static_cast<long long>(b) * ratio + delta;
}

// (sin, cos) of pair j's angle pos * theta^(-j/half): the f64 phase reduced to [-pi, pi] (as NInfer's
// indexer), then the f32 sine/cosine (`fast`: __sincosf, NInfer's; otherwise sincosf).
__device__ __forceinline__ void qsa_pool_sincos(long long pos, float theta, int j, int half, bool fast, float* sn,
                                                float* cs) {
    const double phase = static_cast<double>(pos) *
                         pow(static_cast<double>(theta), -static_cast<double>(j) / static_cast<double>(half));
    if (phase <= 2147483647.0) {
        const double inv_two_pi = 0.15915494309189533577, two_pi = 6.2831853071795864769;
        const float reduced = static_cast<float>(phase - nearbyint(phase * inv_two_pi) * two_pi);
        if (fast)
            __sincosf(reduced, sn, cs);
        else
            sincosf(reduced, sn, cs);
    } else {
        double sd, cd;
        sincos(phase, &sd, &cd);
        *sn = static_cast<float>(sd);
        *cs = static_cast<float>(cd);
    }
}

// One pooled block: block index i of the call, block b = block0 + i.
template <bool BF16>
__device__ __forceinline__ void qsa_pool_block(const void* __restrict__ raw, const float* __restrict__ w,
                                               const float* __restrict__ positions, void* __restrict__ pooled, int i,
                                               int b, int ratio, int dim, int rotary, float theta, float eps,
                                               long long raw_off, long long raw_stride, long long pooled_off,
                                               long long pooled_stride, long long pos_delta, int axes, int blocks,
                                               float* scratch, float* v) {
    const int c = threadIdx.x;
    const int half = rotary / 2;
    const long long out_at = pooled_off + static_cast<long long>(b) * pooled_stride + c;
    if constexpr (BF16) {
        // NInfer's indexer: f32 mean of bf16 rows -> bf16 -> f32 RMS norm * weight -> f32 rotation -> bf16.
        const unsigned short* r = static_cast<const unsigned short*>(raw);
        float x = 0.0f;
        if (c < dim) {
            const float inv_ratio = 1.0f / static_cast<float>(ratio);
            for (int j = 0; j < ratio; ++j) {
                const long long at = raw_off + (static_cast<long long>(b) * ratio + j) * raw_stride + c;
                x = __fadd_rn(x, __fmul_rn(bf16_f32_(r[at]), inv_ratio));
            }
            x = bf16_f32_(velox_bf16_bits(x));
        }
        const float ss = velox_block_sum(c < dim ? x * x : 0.0f, scratch);
        const float inv = rsqrtf(ss * (1.0f / static_cast<float>(dim)) + eps);
        if (c < dim) v[c] = __fmul_rn(__fmul_rn(x, inv), w[c]);
        __syncthreads();
        if (c >= dim) return;
        float out = v[c];
        if (c < rotary) {
            const int j = c < half ? c : c - half;
            const long long pos = qsa_pool_pos(positions, axes, blocks, i, j, b, ratio, pos_delta);
            float sn, cs;
            qsa_pool_sincos(pos, theta, j, half, true, &sn, &cs);
            out = c < half ? __fsub_rn(__fmul_rn(v[c], cs), __fmul_rn(v[c + half], sn))
                           : __fadd_rn(__fmul_rn(v[c], cs), __fmul_rn(v[c - half], sn));
        }
        static_cast<unsigned short*>(pooled)[out_at] = velox_bf16_bits(out);
    } else {
        const float* r = static_cast<const float*>(raw);
        float mean = 0.0f;
        if (c < dim) {
            for (int j = 0; j < ratio; ++j)
                mean += r[raw_off + (static_cast<long long>(b) * ratio + j) * raw_stride + c];
            mean /= static_cast<float>(ratio);
        }
        const float ss = velox_block_sum(c < dim ? mean * mean : 0.0f, scratch);
        const float inv = rsqrtf(ss / static_cast<float>(dim) + eps);
        if (c < dim) v[c] = mean * inv * w[c];
        __syncthreads();
        if (c >= dim) return;
        float out = v[c];
        if (c < rotary) {
            const int j = c < half ? c : c - half;
            const long long pos = qsa_pool_pos(positions, axes, blocks, i, j, b, ratio, pos_delta);
            float sn, cs;
            qsa_pool_sincos(pos, theta, j, half, false, &sn, &cs);
            out = c < half ? v[c] * cs - v[c + half] * sn : v[c] * cs + v[c - half] * sn;
        }
        static_cast<float*>(pooled)[out_at] = out;
    }
}

template <bool BF16>
__global__ void qsa_pool_kernel(const void* __restrict__ raw, const float* __restrict__ w,
                                const float* __restrict__ positions, void* __restrict__ pooled, int block0,
                                int ratio, int dim, int rotary, float theta, float eps, long long raw_off,
                                long long raw_stride, long long pooled_off, long long pooled_stride,
                                long long pos_delta, int axes, int blocks, const long long* __restrict__ pp) {
    __shared__ float scratch[VELOX_WARP];
    extern __shared__ float v[];
    if (pp != nullptr) {
        block0 = static_cast<int>(pp[0]);
        raw = reinterpret_cast<const void*>(pp[1]);
        pooled = reinterpret_cast<void*>(pp[2]);
        pos_delta = pp[3];
        positions = reinterpret_cast<const float*>(pp[4]);
        blocks = static_cast<int>(pp[5]);
    }
    // Each CTA loops over blocks, so a recorded grid serves any staged block count (0 included).
    for (int i = blockIdx.x; i < blocks; i += gridDim.x) {
        qsa_pool_block<BF16>(raw, w, positions, pooled, i, block0 + i, ratio, dim, rotary, theta, eps, raw_off,
                             raw_stride, pooled_off, pooled_stride, pos_delta, axes, blocks, scratch, v);
        __syncthreads();
    }
}

// ---- store_rows_bf16: dst[offset + (row0 + t) * stride + c] = bf16(src[t][c]) ----

__global__ void store_rows_bf16_kernel(const float* __restrict__ src, unsigned short* __restrict__ dst, int rows,
                                       int dim, long long row0, long long stride, long long offset,
                                       const long long* __restrict__ pp) {
    if (pp != nullptr) {
        row0 = pp[0];
        dst = reinterpret_cast<unsigned short*>(pp[1]);
    }
    const long long n = static_cast<long long>(rows) * dim;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long t = i / dim, c = i % dim;
        dst[offset + (row0 + t) * stride + c] = velox_bf16_bits(src[i]);
    }
}

// ---- ple_embed: one warp per (token, head); the 72-byte row is read in one coalesced request ----

constexpr int kPleWarps = 4;
constexpr int kPleRowWords = 1024;  // row bytes <= 4096

__device__ __forceinline__ unsigned long long ple_ctl(const float* ctl, int i) {
    return static_cast<unsigned long long>(__float_as_uint(ctl[2 * i])) |
           static_cast<unsigned long long>(__float_as_uint(ctl[2 * i + 1])) << 32;
}

// NInfer: the non-negative remainder of u read as a signed i64.
__device__ __forceinline__ unsigned long long ple_index(unsigned long long u, unsigned long long vocab) {
    if (vocab == 0) return 0;
    const bool negative = u >> 63;
    const unsigned long long index = (negative ? 0ull - u : u) % vocab;
    return negative && index ? vocab - index : index;
}

__global__ void __launch_bounds__(kPleWarps * VELOX_WARP)
ple_embed_kernel(const unsigned char* __restrict__ table, const float* __restrict__ lut, const float* __restrict__ ctl,
                 const float* __restrict__ ids, long long ids_offset, const float* __restrict__ hist_in,
                 float* __restrict__ hist_out, float* __restrict__ out, int tokens, int hpn, int row_dim,
                 unsigned eos, long long rows, long long shard_rows, long long shard_stride, int rows_per_page,
                 int row_bytes, const long long* __restrict__ pp) {
    __shared__ unsigned long long rowbuf[kPleWarps][kPleRowWords / 2];
    if (pp != nullptr) {
        ids_offset = pp[0];
        hist_in = reinterpret_cast<const float*>(pp[1]);
        hist_out = reinterpret_cast<float*>(pp[2]);
    }
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const int heads = 2 * hpn;
    const long long item = static_cast<long long>(blockIdx.x) * kPleWarps + warp;
    // Id k of hist_in ++ ids.
    auto tok = [&](long long k) -> unsigned long long {
        return __float_as_uint(k < 2 ? hist_in[k] : ids[ids_offset + k - 2]);
    };
    if (item == 0 && lane == 0) {
        hist_out[0] = __uint_as_float(static_cast<unsigned>(tok(tokens)));
        hist_out[1] = __uint_as_float(static_cast<unsigned>(tok(tokens + 1)));
    }
    if (item >= static_cast<long long>(tokens) * heads) return;
    const int t = static_cast<int>(item / heads), h = static_cast<int>(item % heads);
    const unsigned long long x = tok(t + 2), p = tok(t + 1), o = p == eos ? eos : tok(t);
    unsigned long long u = x * ple_ctl(ctl, 0) ^ p * ple_ctl(ctl, 1);
    if (h >= hpn) u ^= o * ple_ctl(ctl, 2);
    const unsigned long long r = ple_ctl(ctl, 3 + heads + h) + ple_index(u, ple_ctl(ctl, 3 + h));
    float* dst = out + static_cast<long long>(t) * heads * row_dim + static_cast<long long>(h) * row_dim;
    if (r >= static_cast<unsigned long long>(rows)) {
        for (int i = lane; i < row_dim; i += VELOX_WARP) dst[i] = 0.0f;
        return;
    }
    const long long shard = static_cast<long long>(r / shard_rows), l = static_cast<long long>(r % shard_rows);
    const unsigned char* src = table + shard * shard_stride + (l / rows_per_page) * 4096 + (l % rows_per_page) * row_bytes;
    unsigned char* rb = reinterpret_cast<unsigned char*>(rowbuf[warp]);
    const unsigned long long a = reinterpret_cast<unsigned long long>(src) | static_cast<unsigned long long>(row_bytes);
    if ((a & 7) == 0) {
        for (int i = lane; i < row_bytes / 8; i += VELOX_WARP)
            rowbuf[warp][i] = reinterpret_cast<const unsigned long long*>(src)[i];
    } else if ((a & 3) == 0) {
        for (int i = lane; i < row_bytes / 4; i += VELOX_WARP)
            reinterpret_cast<unsigned*>(rb)[i] = reinterpret_cast<const unsigned*>(src)[i];
    } else {
        for (int i = lane; i < row_bytes; i += VELOX_WARP) rb[i] = src[i];
    }
    __syncwarp();
    const float* lt = lut + shard * 127 * 16;
    for (int i = lane; i < row_dim; i += VELOX_WARP) {
        const unsigned code = (rb[i / 2] >> (4 * (i & 1))) & 15u;
        const unsigned scale = min(static_cast<unsigned>(rb[row_dim / 2 + i / 16]), 126u);
        dst[i] = lt[scale * 16 + code];
    }
}

// ---- QSA selection ----

__device__ __forceinline__ float qsa_cache_at(const void* p, long long i, bool bf16) {
    return bf16 ? bf16_f32_(static_cast<const unsigned short*>(p)[i]) : static_cast<const float*>(p)[i];
}

// scores[t][b] = sum_h relu(q[t][h] . pooled[b]) / sqrt(dim) for the blocks query t sees.
template <bool BF16>
__global__ void qsa_score_kernel(const float* __restrict__ q, const void* __restrict__ pooled,
                                 float* __restrict__ scores, int tokens, int heads, int dim, int pos0, int ratio,
                                 long long poff, long long pstride, const long long* __restrict__ pp) {
    if (pp != nullptr) {
        pos0 = static_cast<int>(pp[0]);
        pooled = reinterpret_cast<const void*>(pp[1]);
    }
    const int nblocks = (pos0 + tokens) / ratio;
    const long long n = static_cast<long long>(tokens) * nblocks;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int t = static_cast<int>(i / nblocks), b = static_cast<int>(i % nblocks);
        if (b >= (pos0 + t + 1) / ratio) continue;
        const long long pb = poff + static_cast<long long>(b) * pstride;
        float sum = 0.0f;
        for (int h = 0; h < heads; ++h) {
            const float* qh = q + (static_cast<size_t>(t) * heads + h) * dim;
            float d = 0.0f;
            for (int c = 0; c < dim; ++c) d += qh[c] * qsa_cache_at(pooled, pb + c, BF16);
            sum += fmaxf(d, 0.0f);
        }
        scores[i] = sum / sqrtf(static_cast<float>(dim));
    }
}

// Tiled scoring for prefill chunks: a CTA scores 32 queries x 64 blocks, staging dim chunks of q
// and of the pooled rows in shared memory; each thread owns 2 queries x 4 blocks x H heads. The dot
// products accumulate in dim order (fmaf), as qsa_score_kernel does.
constexpr int kScoreTT = 32, kScoreTB = 64, kScoreKC = 32, kScoreThreads = 256;

template <int H, bool BF16>
__global__ void __launch_bounds__(kScoreThreads)
qsa_score_tiled_kernel(const float* __restrict__ q, const void* __restrict__ pooled, float* __restrict__ scores,
                       int tokens, int dim, int pos0, int ratio, long long poff, long long pstride,
                       const long long* __restrict__ pp) {
    constexpr int R = kScoreTT * H;
    __shared__ float qs[kScoreKC * (R + 1)];
    __shared__ float ps[kScoreKC * (kScoreTB + 1)];
    if (pp != nullptr) {
        pos0 = static_cast<int>(pp[0]);
        pooled = reinterpret_cast<const void*>(pp[1]);
    }
    const int nblocks = (pos0 + tokens) / ratio;
    const int t0 = blockIdx.y * kScoreTT, b0 = blockIdx.x * kScoreTB;
    const int t_last = min(t0 + kScoreTT, tokens) - 1;
    // Every block of this tile is past what its last query sees: nothing to score.
    if (b0 >= (pos0 + t_last + 1) / ratio) return;
    const int tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
    float acc[2][H][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int h = 0; h < H; ++h)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][h][j] = 0.0f;
    for (int c0 = 0; c0 < dim; c0 += kScoreKC) {
        for (int idx = tid; idx < R * kScoreKC; idx += kScoreThreads) {
            const int r = idx / kScoreKC, k = idx % kScoreKC, t = t0 + r / H;
            qs[k * (R + 1) + r] =
                t < tokens ? q[(static_cast<long long>(t0) * H + r) * dim + c0 + k] : 0.0f;
        }
        for (int idx = tid; idx < kScoreTB * kScoreKC; idx += kScoreThreads) {
            const int r = idx / kScoreKC, k = idx % kScoreKC, b = b0 + r;
            ps[k * (kScoreTB + 1) + r] =
                b < nblocks ? qsa_cache_at(pooled, poff + static_cast<long long>(b) * pstride + c0 + k, BF16) : 0.0f;
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < kScoreKC; ++k) {
            float pv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) pv[j] = ps[k * (kScoreTB + 1) + tx + 16 * j];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int h = 0; h < H; ++h) {
                    const float qv = qs[k * (R + 1) + (2 * ty + i) * H + h];
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][h][j] = fmaf(qv, pv[j], acc[i][h][j]);
                }
        }
        __syncthreads();
    }
    const float norm = sqrtf(static_cast<float>(dim));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int t = t0 + 2 * ty + i;
        if (t >= tokens) continue;
        const int nc = (pos0 + t + 1) / ratio;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = b0 + tx + 16 * j;
            if (b >= nc) continue;
            float sum = 0.0f;
#pragma unroll
            for (int h = 0; h < H; ++h) sum += fmaxf(acc[i][h][j], 0.0f);
            scores[static_cast<long long>(t) * nblocks + b] = sum / norm;
        }
    }
}

template <bool BF16>
int qsa_score_launch(const float* q, const void* pooled, float* scores, int tokens, int heads, int dim, int pos0,
                     int ratio, long long poff, long long pstride, int grid_blocks, const long long* pp) {
    if (dim % kScoreKC == 0 && (heads == 1 || heads == 2 || heads == 4 || heads == 8)) {
        const dim3 grid((grid_blocks + kScoreTB - 1) / kScoreTB, (tokens + kScoreTT - 1) / kScoreTT);
        switch (heads) {
            case 1:
                qsa_score_tiled_kernel<1, BF16><<<grid, kScoreThreads>>>(q, pooled, scores, tokens, dim, pos0, ratio,
                                                                        poff, pstride, pp);
                break;
            case 2:
                qsa_score_tiled_kernel<2, BF16><<<grid, kScoreThreads>>>(q, pooled, scores, tokens, dim, pos0, ratio,
                                                                        poff, pstride, pp);
                break;
            case 4:
                qsa_score_tiled_kernel<4, BF16><<<grid, kScoreThreads>>>(q, pooled, scores, tokens, dim, pos0, ratio,
                                                                        poff, pstride, pp);
                break;
            default:
                qsa_score_tiled_kernel<8, BF16><<<grid, kScoreThreads>>>(q, pooled, scores, tokens, dim, pos0, ratio,
                                                                        poff, pstride, pp);
        }
        return velox_launch_status();
    }
    const long long n = static_cast<long long>(tokens) * (grid_blocks > 0 ? grid_blocks : 1);
    qsa_score_kernel<BF16><<<velox_grid_1d(n, 256), 256>>>(q, pooled, scores, tokens, heads, dim, pos0, ratio, poff,
                                                           pstride, pp);
    return velox_launch_status();
}

constexpr int kSelThreads = 256;

// Exclusive prefix sum of one value per thread over the block; returns the total in `total`.
__device__ __forceinline__ int block_scan(int v, int* sh, int* total) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int o = 1; o < kSelThreads; o <<= 1) {
        const int add = threadIdx.x >= o ? sh[threadIdx.x - o] : 0;
        __syncthreads();
        sh[threadIdx.x] += add;
        __syncthreads();
    }
    const int incl = sh[threadIdx.x];
    *total = sh[kSelThreads - 1];
    __syncthreads();
    return incl - v;
}

// One block per query: radix-select the threshold of the best `top` blocks (scores are >= 0, so
// their bits order as unsigned), then emit selected blocks' members in ascending order, then the
// tail, then -1 padding.
__global__ void __launch_bounds__(kSelThreads)
qsa_pick_kernel(const float* __restrict__ scores, float* __restrict__ sel, int tokens, int pos0, int ratio, int top,
                int sel_len, const long long* __restrict__ pp) {
    __shared__ int hist[256];
    __shared__ int sh[kSelThreads];
    __shared__ unsigned s_prefix;
    __shared__ int s_need;
    if (pp != nullptr) pos0 = static_cast<int>(pp[0]);
    const int nblocks = (pos0 + tokens) / ratio;
    const int t = blockIdx.x;
    const int nc = (pos0 + t + 1) / ratio;
    const float* sc = scores + static_cast<size_t>(t) * nblocks;
    float* out = sel + static_cast<size_t>(t) * sel_len;
    const bool all = nc <= top;
    // Threshold bits and how many blocks equal to it still get in.
    unsigned prefix = 0;
    int need = top;
    if (!all) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = threadIdx.x; i < 256; i += kSelThreads) hist[i] = 0;
            __syncthreads();
            const unsigned mask = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
            for (int b = threadIdx.x; b < nc; b += kSelThreads) {
                const unsigned u = __float_as_uint(sc[b]);
                if ((u & mask) == (prefix & mask)) atomicAdd(&hist[(u >> shift) & 255u], 1);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                int acc = 0, d = 255;
                for (; d > 0; --d) {
                    if (acc + hist[d] >= need) break;
                    acc += hist[d];
                }
                s_prefix = prefix | (static_cast<unsigned>(d) << shift);
                s_need = need - acc;
            }
            __syncthreads();
            prefix = s_prefix;
            need = s_need;
        }
    }
    // Emit selected block members in ascending block order.
    int written = 0, equal_seen = 0;
    for (int b0 = 0; b0 < nc; b0 += kSelThreads) {
        const int b = b0 + threadIdx.x;
        bool gt = false, eq = false;
        if (b < nc && !all) {
            const unsigned u = __float_as_uint(sc[b]);
            gt = u > prefix;
            eq = u == prefix;
        }
        int eq_total;
        const int eq_rank = block_scan(eq ? 1 : 0, sh, &eq_total);
        const bool take = b < nc && (all || gt || (eq && equal_seen + eq_rank < need));
        int taken;
        const int at = block_scan(take ? 1 : 0, sh, &taken);
        if (take)
            for (int i = 0; i < ratio; ++i)
                out[(written + at) * ratio + i] = __uint_as_float(static_cast<unsigned>(b * ratio + i));
        written += taken;
        equal_seen += eq_total;
    }
    // Tail, then padding.
    int n = written * ratio;
    for (int p = nc * ratio + threadIdx.x; p <= pos0 + t; p += kSelThreads)
        out[n + p - nc * ratio] = __uint_as_float(static_cast<unsigned>(p));
    n += pos0 + t + 1 - nc * ratio;
    for (int i = n + threadIdx.x; i < sel_len; i += kSelThreads) out[i] = __uint_as_float(0xffffffffu);
}

}  // namespace

VELOX_API int velox_portable_rms_norm_groups(const float* x, const float* w, float* y, int rows, int groups, int dim,
                                             float eps) {
    rms_norm_groups_kernel<<<static_cast<unsigned>(rows) * groups, 256>>>(x, w, y, groups, dim, eps);
    return velox_launch_status();
}

VELOX_API int velox_portable_silu(float* x, long long len) {
    if (len <= 0) return 0;
    silu_kernel<<<velox_grid_1d(len, 256), 256>>>(x, len);
    return velox_launch_status();
}

VELOX_API int velox_portable_hc_mix(const float* xn, const float* gate, float* out, long long rows, int streams,
                                    int dim) {
    hc_mix_kernel<<<velox_grid_1d(rows * dim, 256), 256>>>(xn, gate, out, rows, streams, dim);
    return velox_launch_status();
}

VELOX_API int velox_portable_hc_combine(float* res, const float* y, const float* inj, long long rows, int streams,
                                        int dim, int ld, int col) {
    hc_combine_kernel<<<velox_grid_1d(rows * streams * dim, 256), 256>>>(res, y, inj, rows, streams, dim, ld, col);
    return velox_launch_status();
}

VELOX_API int velox_portable_ple_gate(const float* key, const float* q, const float* value, float* out, int rows,
                                      int streams, int dim) {
    ple_gate_kernel<<<static_cast<unsigned>(rows) * streams, 256>>>(key, q, value, out, streams, dim);
    return velox_launch_status();
}

// params: null, or device [state] staged by a graph step (a recording serves any session).
VELOX_API int velox_portable_conv1d_dilated(const float* x, const float* w, float* state, float* out, int tokens,
                                            int channels, int width, int dil, const long long* params) {
    const long long n = static_cast<long long>(tokens) * channels;
    conv1d_dilated_kernel<<<velox_grid_1d(n, 256), 256>>>(x, w, state, out, tokens, channels, width, dil, params);
    if (const int e = velox_launch_status()) return e;
    conv1d_dilated_state_kernel<<<(channels + 255) / 256, 256>>>(x, state, tokens, channels, (width - 1) * dil,
                                                                  params);
    return velox_launch_status();
}

VELOX_API int velox_portable_sigmoid_scale_rows(float* x, const float* gate, long long rows, int dim,
                                                long long goff, long long gstride) {
    sigmoid_scale_rows_kernel<<<velox_grid_1d(rows * dim, 256), 256>>>(x, gate, rows, dim, goff, gstride);
    return velox_launch_status();
}

VELOX_API int velox_portable_moe_route(const float* logits, float* ids, float* wts, float* counts, int rows,
                                       int row_len, int experts, int k) {
    if (k > kMoeKMax) return VELOX_ERR_UNSUPPORTED;
    const int warps = 4;
    const unsigned grid = (rows + warps - 1) / warps;
    if (experts <= 16 * VELOX_WARP)
        moe_route_kernel<16><<<grid, warps * VELOX_WARP>>>(logits, ids, wts, counts, rows, row_len, experts, k);
    else if (experts <= 32 * VELOX_WARP)
        moe_route_kernel<32><<<grid, warps * VELOX_WARP>>>(logits, ids, wts, counts, rows, row_len, experts, k);
    else
        moe_route_wide_kernel<<<grid, warps * VELOX_WARP>>>(logits, ids, wts, counts, rows, row_len, experts, k);
    return velox_launch_status();
}

// params: null, or device [block0, raw, pooled, pos_delta, positions, blocks] staged by a graph step; the
// grid recorded then serves any staged block count (0: nothing to pool).
VELOX_API int velox_portable_qsa_pool(const void* raw, const float* w, const float* positions, void* pooled,
                                      int block0, int blocks, int ratio, int dim, int rotary, float theta, float eps,
                                      long long raw_off, long long raw_stride, long long pooled_off,
                                      long long pooled_stride, int bf16, long long pos_delta, int axes,
                                      const long long* params) {
    if (dim > 1024) return VELOX_ERR_UNSUPPORTED;
    if (blocks <= 0 && params == nullptr) return 0;
    const int grid = blocks > 0 ? blocks : 1;
    const int threads = (dim + VELOX_WARP - 1) / VELOX_WARP * VELOX_WARP;
    const size_t smem = dim * sizeof(float);
    if (bf16)
        qsa_pool_kernel<true><<<grid, threads, smem>>>(raw, w, positions, pooled, block0, ratio, dim, rotary, theta,
                                                       eps, raw_off, raw_stride, pooled_off, pooled_stride, pos_delta,
                                                       axes, blocks, params);
    else
        qsa_pool_kernel<false><<<grid, threads, smem>>>(raw, w, positions, pooled, block0, ratio, dim, rotary, theta,
                                                        eps, raw_off, raw_stride, pooled_off, pooled_stride, pos_delta,
                                                        axes, blocks, params);
    return velox_launch_status();
}

// params: null, or device [row0, dst] staged by a graph step.
VELOX_API int velox_portable_store_rows_bf16(const float* src, void* dst, int rows, int dim, long long row0,
                                             long long stride, long long offset, const long long* params) {
    const long long n = static_cast<long long>(rows) * dim;
    store_rows_bf16_kernel<<<velox_grid_1d(n, 256), 256>>>(src, static_cast<unsigned short*>(dst), rows, dim, row0,
                                                            stride, offset, params);
    return velox_launch_status();
}

// params: null, or device [ids_offset, hist_in, hist_out] staged by a graph step.
VELOX_API int velox_portable_ple_embed(const void* table, const float* lut, const float* ctl, const float* ids,
                                       long long ids_offset, const float* hist_in, float* hist_out, float* out,
                                       int tokens, int hpn, int row_dim, unsigned eos, long long rows,
                                       long long shard_rows, long long shard_stride, int rows_per_page, int row_bytes,
                                       const long long* params) {
    if (row_bytes > 4 * kPleRowWords) return VELOX_ERR_UNSUPPORTED;
    const long long items = static_cast<long long>(tokens) * 2 * hpn;
    const long long grid = (items + kPleWarps - 1) / kPleWarps;
    if (grid > 0x7fffffffLL) return VELOX_ERR_UNSUPPORTED;
    ple_embed_kernel<<<static_cast<unsigned>(grid), kPleWarps * VELOX_WARP>>>(
        static_cast<const unsigned char*>(table), lut, ctl, ids, ids_offset, hist_in, hist_out, out, tokens, hpn,
        row_dim, eos, rows, shard_rows, shard_stride, rows_per_page, row_bytes, params);
    return velox_launch_status();
}

// params: null, or device [pos0, pooled] staged by a graph step; grid_blocks then sizes the score
// grid (the step's bucket), the kernels read the block count from the staged position.
VELOX_API int velox_portable_qsa_select(const float* q, const void* pooled, float* sel, float* scratch, int tokens,
                                        int heads, int dim, int pos0, int ratio, int budget, long long poff,
                                        long long pstride, int bf16, int grid_blocks, const long long* params) {
    const int sel_len = budget + ratio - 1;
    if (grid_blocks > 0 || params != nullptr) {
        const int gb = grid_blocks > 0 ? grid_blocks : 1;
        const int e = bf16 ? qsa_score_launch<true>(q, pooled, scratch, tokens, heads, dim, pos0, ratio, poff, pstride,
                                                    gb, params)
                           : qsa_score_launch<false>(q, pooled, scratch, tokens, heads, dim, pos0, ratio, poff,
                                                     pstride, gb, params);
        if (e) return e;
    }
    qsa_pick_kernel<<<tokens, kSelThreads>>>(scratch, sel, tokens, pos0, ratio, budget / ratio, sel_len, params);
    return velox_launch_status();
}
