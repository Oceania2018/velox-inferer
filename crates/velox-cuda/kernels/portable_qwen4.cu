// Portable kernels for Qwen4-Exp (docs/qwen4_exp.md): hyper-connection streams, PLE gating and its
// dilated convolution, MoE routing, the QSA indexer's pooling and selection. Simple and correct on
// every supported architecture; hardware branches replace them with tuned kernels.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include <mutex>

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

// The PLE block's step after its key / value projections, one block (256 threads) per (row, stream):
// rms_norm_groups of the key (norm_key) and of the residual (norm_query), ple_gate with the row's
// value, then rms_norm_groups of the gated values (norm_conv): `key_gv` in, gated values out (in
// place), the convolution input to `xn`. Thread t holds columns t + 256 i (dim <= 256 kPleMixPer)
// and every sum runs in rms_norm_groups_kernel's / ple_gate_kernel's order (ascending i, then
// velox_block_sum), each product rounded as those kernels round it: the results equal the four
// kernels' with one read of the key and the residual.
constexpr int kPleMixPer = 8;

__global__ void __launch_bounds__(256)
    ple_mix_kernel(float* __restrict__ key_gv, const float* __restrict__ r, const float* __restrict__ value,
                   const float* __restrict__ norm_key, const float* __restrict__ norm_query,
                   const float* __restrict__ norm_conv, float* __restrict__ xn, int streams, int dim, float eps) {
    __shared__ float scratch[VELOX_WARP];
    const size_t at = static_cast<size_t>(blockIdx.x) * dim;
    const size_t w = static_cast<size_t>(blockIdx.x % streams) * dim;
    const float* v = value + static_cast<size_t>(blockIdx.x / streams) * dim;
    float kv[kPleMixPer], qv[kPleMixPer];
    float ssk = 0.0f, ssq = 0.0f;
#pragma unroll
    for (int i = 0; i < kPleMixPer; ++i) {
        const int c = threadIdx.x + i * 256;
        kv[i] = c < dim ? key_gv[at + c] : 0.0f;
        qv[i] = c < dim ? r[at + c] : 0.0f;
        if (c < dim) {
            ssk += kv[i] * kv[i];
            ssq += qv[i] * qv[i];
        }
    }
    const float invk = rsqrtf(velox_block_sum(ssk, scratch) / static_cast<float>(dim) + eps);
    const float invq = rsqrtf(velox_block_sum(ssq, scratch) / static_cast<float>(dim) + eps);
    float sg = 0.0f;
#pragma unroll
    for (int i = 0; i < kPleMixPer; ++i) {
        const int c = threadIdx.x + i * 256;
        if (c < dim) {
            const float kn = kv[i] * invk * norm_key[w + c];
            const float qn = qv[i] * invq * norm_query[w + c];
            sg += kn * qn;
        }
    }
    const float g = velox_block_sum(sg, scratch) / sqrtf(static_cast<float>(dim));
    const float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
    const float gate = sigmoidf_(g > 0.0f ? mag : g < 0.0f ? -mag : 0.0f);
    float ssc = 0.0f;
#pragma unroll
    for (int i = 0; i < kPleMixPer; ++i) {
        const int c = threadIdx.x + i * 256;
        kv[i] = c < dim ? v[c] * gate : 0.0f;
        if (c < dim) ssc += kv[i] * kv[i];
    }
    const float invc = rsqrtf(velox_block_sum(ssc, scratch) / static_cast<float>(dim) + eps);
#pragma unroll
    for (int i = 0; i < kPleMixPer; ++i) {
        const int c = threadIdx.x + i * 256;
        if (c < dim) {
            key_gv[at + c] = kv[i];
            xn[at + c] = kv[i] * invc * norm_conv[w + c];
        }
    }
}

// conv1d_dilated_kernel, then r = (r + gv) + its output: the two add_kernel passes, rounded as they
// round (the PLE block's residual update).
__global__ void conv1d_dilated_add_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                          const float* __restrict__ state, float* __restrict__ r,
                                          const float* __restrict__ gv, int tokens, int channels, int width, int dil,
                                          const long long* __restrict__ pp) {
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
        // __fadd_rn: silu's product is rounded before the add (no fused multiply-add), as written.
        r[i] = __fadd_rn(__fadd_rn(r[i], gv[i]), siluf_(acc));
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

// x = add + x * sigmoid(gate row): sigmoid_scale_rows_kernel's product, rounded, then add_kernel's
// sum (explicit roundings: no fused multiply-add).
__global__ void sigmoid_scale_rows_add_kernel(float* __restrict__ x, const float* __restrict__ gate,
                                              const float* __restrict__ add, long long rows, int dim, long long goff,
                                              long long gstride) {
    const long long n = rows * dim;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x)
        x[i] = __fadd_rn(add[i], __fmul_rn(x[i], sigmoidf_(gate[goff + (i / dim) * gstride])));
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
__device__ __forceinline__ void qsa_pool_block(const void* raw, const float* __restrict__ w,
                                               const float* __restrict__ positions, void* pooled, int i,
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
__global__ void qsa_pool_kernel(const void* raw, const float* __restrict__ w,
                                const float* __restrict__ positions, void* pooled, int block0,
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
                 int row_bytes, long long page_map_bytes, long long cache_pages, const long long* __restrict__ pp) {
    __shared__ unsigned long long rowbuf[kPleWarps][kPleRowWords / 2];
    if (pp != nullptr) {
        ids_offset = pp[0];
        hist_in = reinterpret_cast<const float*>(pp[1]);
        hist_out = reinterpret_cast<float*>(pp[2]);
    }
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const int heads = 2 * hpn;
    // Id k of hist_in ++ ids.
    auto tok = [&](long long k) -> unsigned long long {
        return __float_as_uint(k < 2 ? hist_in[k] : ids[ids_offset + k - 2]);
    };
    if (blockIdx.x == 0 && warp == 0 && lane == 0) {
        hist_out[0] = __uint_as_float(static_cast<unsigned>(tok(tokens)));
        hist_out[1] = __uint_as_float(static_cast<unsigned>(tok(tokens + 1)));
    }
    // Grid-stride over (token, head) items: one pass when the grid covers them (the in-order
    // launch); the side-stream launch caps its grid to leave the SMs to the layers it overlaps.
    const long long items = static_cast<long long>(tokens) * heads;
    for (long long item = static_cast<long long>(blockIdx.x) * kPleWarps + warp; item < items;
         item += static_cast<long long>(gridDim.x) * kPleWarps) {
    const int t = static_cast<int>(item / heads), h = static_cast<int>(item % heads);
    const unsigned long long x = tok(t + 2), p = tok(t + 1), o = p == eos ? eos : tok(t);
    unsigned long long u = x * ple_ctl(ctl, 0) ^ p * ple_ctl(ctl, 1);
    if (h >= hpn) u ^= o * ple_ctl(ctl, 2);
    const unsigned long long r = ple_ctl(ctl, 3 + heads + h) + ple_index(u, ple_ctl(ctl, 3 + h));
    float* dst = out + static_cast<long long>(t) * heads * row_dim + static_cast<long long>(h) * row_dim;
    if (r >= static_cast<unsigned long long>(rows)) {
        for (int i = lane; i < row_dim; i += VELOX_WARP) dst[i] = 0.0f;
        continue;
    }
    const long long shard = static_cast<long long>(r / shard_rows), l = static_cast<long long>(r % shard_rows);
    const unsigned char* src;
    if (page_map_bytes > 0) {
        // Paged table: the page's cache slot from the map at the table's start (absent: +0).
        const long long page = shard * ((shard_rows + rows_per_page - 1) / rows_per_page) + l / rows_per_page;
        const unsigned slot = reinterpret_cast<const unsigned*>(table)[page];
        if (slot == 0xffffffffu || static_cast<long long>(slot) >= cache_pages) {
            for (int i = lane; i < row_dim; i += VELOX_WARP) dst[i] = 0.0f;
            continue;
        }
        src = table + page_map_bytes + static_cast<long long>(slot) * 4096 + (l % rows_per_page) * row_bytes;
    } else {
        src = table + shard * shard_stride + (l / rows_per_page) * 4096 + (l % rows_per_page) * row_bytes;
    }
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
    // rowbuf[warp] is rewritten by the next item.
    __syncwarp();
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
                                 long long poff, long long pstride, const long long* __restrict__ pp, int cap,
                                 int stride) {
    if (pp != nullptr) {
        pos0 = static_cast<int>(pp[0]);
        pooled = reinterpret_cast<const void*>(pp[1]);
    }
    // cap >= 0 (scoring windows): only blocks below cap, rows `stride` apart.
    const int nblocks = cap >= 0 ? cap : (pos0 + tokens) / ratio;
    if (cap < 0) stride = nblocks;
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
        scores[static_cast<long long>(t) * stride + b] = sum / sqrtf(static_cast<float>(dim));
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
                       const long long* __restrict__ pp, int cap, int stride) {
    constexpr int R = kScoreTT * H;
    __shared__ float qs[kScoreKC * (R + 1)];
    __shared__ float ps[kScoreKC * (kScoreTB + 1)];
    if (pp != nullptr) {
        pos0 = static_cast<int>(pp[0]);
        pooled = reinterpret_cast<const void*>(pp[1]);
    }
    // cap >= 0 (scoring windows): only blocks below cap, rows `stride` apart.
    const int nblocks = cap >= 0 ? cap : (pos0 + tokens) / ratio;
    if (cap < 0) stride = nblocks;
    const int t0 = blockIdx.y * kScoreTT, b0 = blockIdx.x * kScoreTB;
    const int t_last = min(t0 + kScoreTT, tokens) - 1;
    // Every block of this tile is past what its last query sees: nothing to score.
    if (b0 >= min((pos0 + t_last + 1) / ratio, nblocks)) return;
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
        const int nc = min((pos0 + t + 1) / ratio, nblocks);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = b0 + tx + 16 * j;
            if (b >= nc) continue;
            float sum = 0.0f;
#pragma unroll
            for (int h = 0; h < H; ++h) sum += fmaxf(acc[i][h][j], 0.0f);
            scores[static_cast<long long>(t) * stride + b] = sum / norm;
        }
    }
}

template <bool BF16>
int qsa_score_launch(const float* q, const void* pooled, float* scores, int tokens, int heads, int dim, int pos0,
                     int ratio, long long poff, long long pstride, int grid_blocks, const long long* pp,
                     int cap = -1, int stride = 0) {
    if (dim % kScoreKC == 0 && (heads == 1 || heads == 2 || heads == 4 || heads == 8)) {
        const dim3 grid((grid_blocks + kScoreTB - 1) / kScoreTB, (tokens + kScoreTT - 1) / kScoreTT);
        switch (heads) {
            case 1:
                qsa_score_tiled_kernel<1, BF16><<<grid, kScoreThreads>>>(q, pooled, scores, tokens, dim, pos0, ratio,
                                                                        poff, pstride, pp, cap, stride);
                break;
            case 2:
                qsa_score_tiled_kernel<2, BF16><<<grid, kScoreThreads>>>(q, pooled, scores, tokens, dim, pos0, ratio,
                                                                        poff, pstride, pp, cap, stride);
                break;
            case 4:
                qsa_score_tiled_kernel<4, BF16><<<grid, kScoreThreads>>>(q, pooled, scores, tokens, dim, pos0, ratio,
                                                                        poff, pstride, pp, cap, stride);
                break;
            default:
                qsa_score_tiled_kernel<8, BF16><<<grid, kScoreThreads>>>(q, pooled, scores, tokens, dim, pos0, ratio,
                                                                        poff, pstride, pp, cap, stride);
        }
        return velox_launch_status();
    }
    const long long n = static_cast<long long>(tokens) * (grid_blocks > 0 ? grid_blocks : 1);
    qsa_score_kernel<BF16><<<velox_grid_1d(n, 256), 256>>>(q, pooled, scores, tokens, heads, dim, pos0, ratio, poff,
                                                           pstride, pp, cap, stride);
    return velox_launch_status();
}

// Scoring windows: scores[r][b] for the blocks b >= b0 window r / wlen completes itself (logical
// block b is physical block b + (r / wlen) * wblocks), up to what query r sees.
template <bool BF16>
__global__ void qsa_score_win_kernel(const float* __restrict__ q, const void* __restrict__ pooled,
                                     float* __restrict__ scores, int tokens, int heads, int dim, int pos0, int ratio,
                                     long long poff, long long pstride, int wlen, int wblocks, int stride) {
    const int b0 = pos0 / ratio, kmax = stride - b0;
    const long long n = static_cast<long long>(tokens) * kmax;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int r = static_cast<int>(i / kmax), b = b0 + static_cast<int>(i % kmax);
        if (b >= (pos0 + r % wlen + 1) / ratio) continue;
        const long long pb = poff + static_cast<long long>(b + (r / wlen) * wblocks) * pstride;
        float sum = 0.0f;
        for (int h = 0; h < heads; ++h) {
            const float* qh = q + (static_cast<size_t>(r) * heads + h) * dim;
            float d = 0.0f;
            for (int c = 0; c < dim; ++c) d += qh[c] * qsa_cache_at(pooled, pb + c, BF16);
            sum += fmaxf(d, 0.0f);
        }
        scores[static_cast<long long>(r) * stride + b] = sum / sqrtf(static_cast<float>(dim));
    }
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
                int sel_len, const long long* __restrict__ pp, int wlen, int wshift) {
    __shared__ int hist[256];
    __shared__ int sh[kSelThreads];
    __shared__ unsigned s_prefix;
    __shared__ int s_need;
    if (pp != nullptr) pos0 = static_cast<int>(pp[0]);
    int nblocks = (pos0 + tokens) / ratio;
    const int row = blockIdx.x;
    // Scoring windows (wlen > 0): query `row` is token j of window w, at logical position
    // pos0 + j; positions from pos0 on are window w's, `wshift` rows further per window.
    int t = row, shift = 0;
    if (wlen > 0) {
        t = row % wlen;
        shift = (row / wlen) * wshift;
        nblocks = (pos0 + wlen) / ratio;
    }
    const int nc = (pos0 + t + 1) / ratio;
    const float* sc = scores + static_cast<size_t>(row) * nblocks;
    float* out = sel + static_cast<size_t>(row) * sel_len;
    auto phys = [&](int p) { return static_cast<unsigned>(p >= pos0 ? p + shift : p); };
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
                out[(written + at) * ratio + i] = __uint_as_float(phys(b * ratio + i));
        written += taken;
        equal_seen += eq_total;
    }
    // Tail, then padding.
    int n = written * ratio;
    for (int p = nc * ratio + threadIdx.x; p <= pos0 + t; p += kSelThreads)
        out[n + p - nc * ratio] = __uint_as_float(phys(p));
    n += pos0 + t + 1 - nc * ratio;
    for (int i = n + threadIdx.x; i < sel_len; i += kSelThreads) out[i] = __uint_as_float(0xffffffffu);
}

// ---- fused hyper-connection pre-mix (hc_lo, hc_mix_up) for rows <= 16 ----
//
// Weight rows are FP8-row (format 2: E4M3 codes, a bf16 scale per row after the 256-aligned code
// plane) or bf16 (format 1). Products and sums are f32 like the portable linear kernels; only the
// order of the partial sums differs from the unfused sequence.

constexpr int kHcThreads = 256, kHcWarps = kHcThreads / VELOX_WARP;
constexpr int kHcMixCols = 16;    // output columns per hc_mix_up CTA
constexpr int kHcMixBatch = 8;    // rows per warp with weights in flight together
constexpr int kHcMixMaxRank = 256;

// E4M3FN code `b` (the low byte of `b`; NaN codes are not decoded): its sign, exponent and mantissa
// moved into binary32 position, then scaled by 2^120, exact for normal and subnormal codes alike.
__device__ __forceinline__ float hc_e4m3(unsigned b) {
    return __uint_as_float(((b & 0x80u) << 24) | ((b & 0x7fu) << 20)) * 0x1p120f;
}

__device__ __forceinline__ long long hc_align256(long long n) { return (n + 255) / 256 * 256; }

// Row `row` of a [n, k] weight: scale (1 for bf16).
template <int FMT>
__device__ __forceinline__ float hc_row_scale(const uint8_t* w, long long n, long long k, long long row) {
    if (FMT == 1) return 1.0f;
    const uint8_t* sp = w + hc_align256(n * k) + 2 * row;
    return bf16_f32_(static_cast<unsigned>(sp[0]) | (static_cast<unsigned>(sp[1]) << 8));
}

// N (8 or 16) consecutive weights of row `row` from column c0 (16-byte aligned for FP8 N = 16, 8-byte
// for N = 8; bf16 16-byte aligned), unscaled.
template <int FMT, int N>
__device__ __forceinline__ void hc_load_w(const uint8_t* w, long long k, long long row, long long c0, float (&v)[N]) {
    if (FMT == 2) {
        const uint8_t* p = w + row * k + c0;
        unsigned u[N / 4];
        if (N == 16) {
            const uint4 q = __ldg(reinterpret_cast<const uint4*>(p));
            u[0] = q.x, u[1] = q.y, u[2] = q.z, u[3] = q.w;
        } else {
            const uint2 q = __ldg(reinterpret_cast<const uint2*>(p));
            u[0] = q.x, u[1] = q.y;
        }
#pragma unroll
        for (int j = 0; j < N; ++j) v[j] = hc_e4m3(u[j / 4] >> (8 * (j % 4)));
    } else {
        const uint4* p = reinterpret_cast<const uint4*>(w + 2 * (row * k + c0));
#pragma unroll
        for (int h = 0; h < N / 8; ++h) {
            const uint4 q = __ldg(p + h);
            const unsigned u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[h * 8 + 2 * j] = __uint_as_float(u[j] << 16);
                v[h * 8 + 2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u);
            }
        }
    }
}

// Warp sums of N (a power of two <= 32) values at once, halving the set at each exchange (31
// shuffles for 32 values instead of 160): lane l ends with the sum of v[l >> (5 - log2 N)].
// Each halving is its own instantiation, so every index is a compile-time constant (registers).
template <int N, int O>
__device__ __forceinline__ void hc_warp_halve(float (&v)[32], int lane) {
    if constexpr (O >= 1) {
        if constexpr (N > 1) {
            constexpr int H = N / 2;
            const bool upper = (lane & O) != 0;
#pragma unroll
            for (int i = 0; i < H; ++i) {
                const float send = upper ? v[i] : v[i + H];
                const float keep = upper ? v[i + H] : v[i];
                v[i] = keep + __shfl_xor_sync(0xffffffffu, send, O);
            }
            hc_warp_halve<H, O / 2>(v, lane);
        } else {
            v[0] += __shfl_xor_sync(0xffffffffu, v[0], O);
            hc_warp_halve<1, O / 2>(v, lane);
        }
    }
}

template <int N>
__device__ __forceinline__ float hc_warp_sums(const float (&in)[N]) {
    float v[32];
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = in[i];
    hc_warp_halve<N, VELOX_WARP / 2>(v, threadIdx.x % VELOX_WARP);
    return v[0];
}

// Copies n float4 from global (src(i) gives the address of the i-th) to shared dst[i], eight loads
// in flight per thread before the first store (a plain loop waits a round trip per element).
template <class Src>
__device__ __forceinline__ void hc_stage4(float4* __restrict__ dst, int n, Src src) {
    constexpr int B = 8;
    for (int base = threadIdx.x; base < n; base += B * kHcThreads) {
        float4 v[B];
#pragma unroll
        for (int p = 0; p < B; ++p) {
            const int i = base + p * kHcThreads;
            if (i < n) v[p] = __ldg(src(i));
        }
#pragma unroll
        for (int p = 0; p < B; ++p) {
            const int i = base + p * kHcThreads;
            if (i < n) dst[i] = v[p];
        }
    }
}

// hc_lo, split over K: one CTA per (group of kHcLoRows weight rows, slice of `slice` columns inside
// one stream); see hc_lo_slice for the work split. A CTA leaves per row and token the dot product
// of the weights (times the norm gain: w * gain) with the unnormalised r, and per token the slice's
// sum of squares, in `part`. The last CTA of a row group to finish (an atomic counter it resets,
// so the kernel replays from a graph) forms each stream's inverse norm from its slices' sums (slice
// order), sums inv_s * (sum of stream s's slice dots) in stream order, applies the row scale (and
// silu for down), and writes its share of xn as rms_norm_groups does, (x * inv) * gain. Every group
// sees the same sums of squares (same data, same order), so lo, inj and xn agree on inv. Against
// the unfused ops only rounding moves: the gain multiplies the weight and the inverse norm the
// sum, and the sums run in another order.
constexpr int kHcLoRows = kHcWarps;
constexpr int kHcCols = 8;  // columns per thread
constexpr int kHcSlice = kHcCols * kHcThreads;
constexpr int kHcMaxGroups = 4096;  // row groups (counters)
constexpr int kHcMaxSlices = 64;
constexpr int kHcMaxStreams = 16;

// part: [groups][slices][kHcLoRows + 1][T]: the rows' dots, then the slice's sums of squares.
// Thread i owns kHcCols consecutive columns c0 + kHcCols i .. of the slice for all kHcLoRows rows:
// its weights (times the gain) are requested at once, each residual value is read by one thread
// only, and per token one 16-way warp reduction leaves the rows' and the sum of squares' warp
// partials in red[warp * T + tt][0 .. kHcLoRows].
template <int T, int FMT>
__device__ __forceinline__ void hc_lo_slice(const float* __restrict__ r, const float* __restrict__ norm,
                                            const uint8_t* __restrict__ w, long long row0, int nvalid, int t, int k,
                                            int c0, int slice, float (*red)[kHcLoRows + 1]) {
    const int tid = threadIdx.x, lane = tid % VELOX_WARP, warp = tid / VELOX_WARP;
    const bool mine = kHcCols * tid < slice;
    const long long c = c0 + kHcCols * tid;
    constexpr int WORDS = FMT == 2 ? 2 : 4;  // 8 FP8 codes or 8 bf16 values
    unsigned raw[kHcLoRows][WORDS];
#pragma unroll
    for (int i = 0; i < kHcLoRows; ++i) {
#pragma unroll
        for (int q = 0; q < WORDS; ++q) raw[i][q] = 0u;
        if (mine && i < nvalid) {
            const long long row = row0 + i;
            if (FMT == 2) {
                const uint2 u = __ldg(reinterpret_cast<const uint2*>(w + row * k + c));
                raw[i][0] = u.x, raw[i][1] = u.y;
            } else {
                const uint4 u = __ldg(reinterpret_cast<const uint4*>(w + 2 * (row * k + c)));
                raw[i][0] = u.x, raw[i][1 % WORDS] = u.y, raw[i][2 % WORDS] = u.z, raw[i][WORDS - 1] = u.w;
            }
        }
    }
    float4 g0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), g1 = g0;
    if (mine) {
        g0 = __ldg(reinterpret_cast<const float4*>(norm + c));
        g1 = __ldg(reinterpret_cast<const float4*>(norm + c + 4));
    }
    const float gain[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    float wn[kHcLoRows][8];
#pragma unroll
    for (int i = 0; i < kHcLoRows; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v;
            if (FMT == 2) {
                v = hc_e4m3(raw[i][j / 4] >> (8 * (j % 4)));
            } else {
                const unsigned u = raw[i][j / 2];
                v = __uint_as_float(j % 2 == 0 ? u << 16 : u & 0xffff0000u);
            }
            wn[i][j] = v * gain[j];
        }
#pragma unroll
    for (int tt = 0; tt < T; ++tt) {
        if (tt < t) {
            float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), x1 = x0;
            if (mine) {
                const float* xr = r + static_cast<size_t>(tt) * k + c;
                x0 = __ldg(reinterpret_cast<const float4*>(xr));
                x1 = __ldg(reinterpret_cast<const float4*>(xr + 4));
            }
            const float x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            float p[16];
#pragma unroll
            for (int i = 0; i < kHcLoRows; ++i) {
                float d = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) d += wn[i][j] * x[j];
                p[i] = d;
            }
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) ss += x[j] * x[j];
            p[kHcLoRows] = ss;
#pragma unroll
            for (int i = kHcLoRows + 1; i < 16; ++i) p[i] = 0.0f;
            const float v = hc_warp_sums<16>(p);  // lane l: entry l / 2
            if (lane % 2 == 0 && lane / 2 <= kHcLoRows) red[warp * T + tt][lane / 2] = v;
        }
    }
}

template <int T, int DFMT, int IFMT>
__global__ void __launch_bounds__(kHcThreads)
hc_lo_kernel(const float* __restrict__ r, const float* __restrict__ norm, const uint8_t* __restrict__ down,
             long long dn, long long drow0, int drows, const uint8_t* __restrict__ injw, long long in_, long long irow0,
             int irows, float* __restrict__ xn, float* __restrict__ lo, float* __restrict__ inj, int t, int streams,
             int dim, int slice, float eps, int down_groups, float* __restrict__ part, int* __restrict__ counters) {
    __shared__ float ps[kHcMaxSlices * (kHcLoRows + 1) * T];
    __shared__ float inv[kHcMaxStreams * T];
    __shared__ bool last;
    const int g = blockIdx.x, sl = blockIdx.y, slices = gridDim.y, groups = gridDim.x;
    const int k = streams * dim, c0 = sl * slice;
    const bool is_down = g < down_groups;
    const int l0 = (is_down ? g : g - down_groups) * kHcLoRows, nrows = is_down ? drows : irows;
    __shared__ float red[kHcWarps * T][kHcLoRows + 1];
    if (is_down)
        hc_lo_slice<T, DFMT>(r, norm, down, drow0 + l0, nrows - l0, t, k, c0, slice, red);
    else
        hc_lo_slice<T, IFMT>(r, norm, injw, irow0 + l0, nrows - l0, t, k, c0, slice, red);
    __syncthreads();
    // The warps' partials in warp order.
    float* mine = part + (static_cast<size_t>(g) * slices + sl) * (kHcLoRows + 1) * T;
    for (int x = threadIdx.x; x < (kHcLoRows + 1) * T; x += kHcThreads) {
        const int i = x / T, tt = x % T;
        if (tt < t) {
            float v = 0.0f;
#pragma unroll
            for (int q = 0; q < kHcWarps; ++q) v += red[q * T + tt][i];
            mine[x] = v;
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&counters[g], 1) == slices - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    {
        const float* grp = part + static_cast<size_t>(g) * slices * (kHcLoRows + 1) * T;
        const int n = slices * (kHcLoRows + 1) * T;
        constexpr int B = 8;
        for (int base = threadIdx.x; base < n; base += B * kHcThreads) {
            float v[B];
#pragma unroll
            for (int p = 0; p < B; ++p)
                if (base + p * kHcThreads < n) v[p] = __ldcg(grp + base + p * kHcThreads);
#pragma unroll
            for (int p = 0; p < B; ++p)
                if (base + p * kHcThreads < n) ps[base + p * kHcThreads] = v[p];
        }
    }
    __syncthreads();
    const int per_stream = dim / slice;
    for (int x = threadIdx.x; x < streams * T; x += kHcThreads) {
        const int s = x / T, tt = x % T;
        float ss = 0.0f;
        for (int q = 0; q < per_stream; ++q) ss += ps[((s * per_stream + q) * (kHcLoRows + 1) + kHcLoRows) * T + tt];
        inv[x] = rsqrtf(ss / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    if (threadIdx.x < kHcLoRows * T) {
        const int i = threadIdx.x / T, tt = threadIdx.x % T, lrow = l0 + i;
        if (lrow < nrows && tt < t) {
            float v2 = 0.0f;
            for (int s = 0; s < streams; ++s) {
                float d = 0.0f;
                for (int q = 0; q < per_stream; ++q) d += ps[((s * per_stream + q) * (kHcLoRows + 1) + i) * T + tt];
                v2 += d * inv[s * T + tt];
            }
            if (is_down) {
                v2 *= hc_row_scale<DFMT>(down, dn, k, drow0 + lrow);
                lo[static_cast<size_t>(tt) * drows + lrow] = siluf_(v2);
            } else {
                v2 *= hc_row_scale<IFMT>(injw, in_, k, irow0 + lrow);
                inj[static_cast<size_t>(tt) * irows + lrow] = v2;
            }
        }
    }
    if (threadIdx.x == 0) counters[g] = 0;
    // This group's share of xn, float4 at a time with the loads batched.
    {
        const int n4 = t * k / 4, share = (n4 + groups - 1) / groups;
        const int b0 = g * share, b1 = min(n4, b0 + share);
        constexpr int B = 4;
        for (int base = b0 + threadIdx.x; base < b1; base += B * kHcThreads) {
            float4 x[B], w4[B];
#pragma unroll
            for (int p = 0; p < B; ++p) {
                const int i = base + p * kHcThreads;
                if (i < b1) {
                    x[p] = __ldg(reinterpret_cast<const float4*>(r) + i);
                    w4[p] = __ldg(reinterpret_cast<const float4*>(norm) + (i % (k / 4)));
                }
            }
#pragma unroll
            for (int p = 0; p < B; ++p) {
                const int i = base + p * kHcThreads;
                if (i < b1) {
                    const int tt = i / (k / 4), s = (i % (k / 4)) * 4 / dim;
                    const float iv = inv[s * T + tt];
                    reinterpret_cast<float4*>(xn)[i] =
                        make_float4(x[p].x * iv * w4[p].x, x[p].y * iv * w4[p].y, x[p].z * iv * w4[p].z,
                                    x[p].w * iv * w4[p].w);
                }
            }
        }
    }
}

// One CTA per kHcMixCols output columns d: gate rows s * dim + d for every stream (dot products
// over lo, staged in shared memory), then h exactly as hc_mix forms it.
template <int T, int FMT>
__global__ void __launch_bounds__(kHcThreads)
hc_mix_up_kernel(const float* __restrict__ xn, const float* __restrict__ lo, const uint8_t* __restrict__ up,
                 long long un, long long urow0, int rank, float* __restrict__ h, int t, int streams, int dim) {
    extern __shared__ float4 hc_sm4[];
    float* los = reinterpret_cast<float*>(hc_sm4);  // [T][rank]
    float* gs = los + T * rank;                      // [streams * kHcMixCols][T]
    float* xs = gs + streams * kHcMixCols * T;       // [T][streams][kHcMixCols]
    const int tid = threadIdx.x, warp = tid / VELOX_WARP, lane = tid % VELOX_WARP;
    const int d0 = blockIdx.x * kHcMixCols, nrows = streams * kHcMixCols;
    // A warp's rows are q = warp + 8 i; batches of kHcMixBatch rows have their weights (raw codes,
    // lane l holding columns 8 l + 256 c + 0..7) in flight before any is used.
    constexpr int CH = kHcMixMaxRank / (VELOX_WARP * 8);
    constexpr int WORDS = FMT == 2 ? 2 : 4;  // 8 FP8 codes or 8 bf16 values
    unsigned raw[kHcMixBatch][CH][WORDS];
    auto fetch = [&](int q0) {
#pragma unroll
        for (int b = 0; b < kHcMixBatch; ++b) {
            const int q = q0 + b * kHcWarps;
            const long long row = urow0 + static_cast<long long>(q / kHcMixCols) * dim + d0 + q % kHcMixCols;
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                const int c0 = lane * 8 + c * VELOX_WARP * 8;
                if (q < nrows && c0 < rank) {
                    if (FMT == 2) {
                        const uint2 u = __ldg(reinterpret_cast<const uint2*>(up + row * rank + c0));
                        raw[b][c][0] = u.x, raw[b][c][WORDS - 1] = u.y;
                    } else {
                        const uint4 u = __ldg(reinterpret_cast<const uint4*>(up + 2 * (row * rank + c0)));
                        raw[b][c][0] = u.x, raw[b][c][1 % WORDS] = u.y, raw[b][c][2 % WORDS] = u.z;
                        raw[b][c][WORDS - 1] = u.w;
                    }
                }
            }
        }
    };
    fetch(warp);
    // lo, and the xn values the mix reads ([t][streams][kHcMixCols]), staged with the weights in flight.
    hc_stage4(reinterpret_cast<float4*>(los), t * rank / 4,
              [&](int i) { return reinterpret_cast<const float4*>(lo) + i; });
    constexpr int C4 = kHcMixCols / 4;
    hc_stage4(reinterpret_cast<float4*>(xs), t * streams * C4, [&](int i) {
        return reinterpret_cast<const float4*>(xn + static_cast<size_t>(i / C4) * dim + d0) + i % C4;
    });
    __syncthreads();
    for (int q0 = warp; q0 < nrows; q0 += kHcMixBatch * kHcWarps) {
        if (q0 != warp) fetch(q0);
        // Decode the batch's rows once; then per token one pass over lo (shared by the 8 rows) and
        // one 8-way warp reduction: lane l ends with row b = l / 4's dot product.
        const int c0 = lane * 8;
        float wv[kHcMixBatch][8];
#pragma unroll
        for (int b = 0; b < kHcMixBatch; ++b) {
            const bool ok = q0 + b * kHcWarps < nrows && c0 < rank;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float x;
                if (FMT == 2) {
                    x = hc_e4m3(raw[b][0][j / 4] >> (8 * (j % 4)));
                } else {
                    const unsigned u = raw[b][0][j / 2];
                    x = __uint_as_float(j % 2 == 0 ? u << 16 : u & 0xffff0000u);
                }
                wv[b][j] = ok ? x : 0.0f;
            }
        }
        const int mine = q0 + (lane / 4) * kHcWarps;  // the row this lane reports
        float scale = 0.0f;
        if (lane % 4 == 0 && mine < nrows)
            scale = hc_row_scale<FMT>(up, un, rank,
                                      urow0 + static_cast<long long>(mine / kHcMixCols) * dim + d0 + mine % kHcMixCols);
#pragma unroll
        for (int tt = 0; tt < T; ++tt) {
            if (tt < t) {
                float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), x1 = x0;
                if (c0 < rank) {
                    x0 = *reinterpret_cast<const float4*>(los + tt * rank + c0);
                    x1 = *reinterpret_cast<const float4*>(los + tt * rank + c0 + 4);
                }
                float p[kHcMixBatch];
#pragma unroll
                for (int b = 0; b < kHcMixBatch; ++b) {
                    float d = 0.0f;
                    d += wv[b][0] * x0.x;
                    d += wv[b][1] * x0.y;
                    d += wv[b][2] * x0.z;
                    d += wv[b][3] * x0.w;
                    d += wv[b][4] * x1.x;
                    d += wv[b][5] * x1.y;
                    d += wv[b][6] * x1.z;
                    d += wv[b][7] * x1.w;
                    p[b] = d;
                }
                const float v = hc_warp_sums<kHcMixBatch>(p);
                if (lane % 4 == 0 && mine < nrows) gs[mine * T + tt] = v * scale;
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < kHcMixCols * t; i += kHcThreads) {
        const int tt = i / kHcMixCols, d = i % kHcMixCols;
        float a = 0.0f;
        for (int s = 0; s < streams; ++s)
            a += xs[(tt * streams + s) * kHcMixCols + d] * sigmoidf_(gs[(s * kHcMixCols + d) * T + tt]);
        h[static_cast<size_t>(tt) * dim + d0 + d] = a / static_cast<float>(streams);
    }
}

struct HcLoScratch {
    std::once_flag once;
    int* counters = nullptr;
    VeloxScratch part;
};

template <int T, int DFMT, int IFMT>
int hc_lo_launch(const float* r, const float* norm, const uint8_t* down, long long dn, long long drow0, int drows,
                 const uint8_t* injw, long long in_, long long irow0, int irows, float* xn, float* lo, float* inj,
                 int t, int streams, int dim, float eps) {
    static HcLoScratch sc;
    std::call_once(sc.once, [] {
        if (cudaMalloc(&sc.counters, kHcMaxGroups * sizeof(int)) == cudaSuccess)
            cudaMemset(sc.counters, 0, kHcMaxGroups * sizeof(int));
        else
            sc.counters = nullptr;
    });
    int slice = kHcSlice;
    while (dim % slice != 0) slice /= 2;  // dim % 128 == 0, so this ends at 128 at the latest
    const int slices = streams * dim / slice;
    const int down_groups = (drows + kHcLoRows - 1) / kHcLoRows;
    const int groups = down_groups + (irows + kHcLoRows - 1) / kHcLoRows;
    if (sc.counters == nullptr || groups > kHcMaxGroups || slices > kHcMaxSlices)
        return VELOX_ERR_UNSUPPORTED;
    float* part = static_cast<float*>(
        sc.part.get(static_cast<size_t>(groups) * slices * (kHcLoRows + 1) * T * sizeof(float)));
    if (part == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    hc_lo_kernel<T, DFMT, IFMT><<<dim3(groups, slices), kHcThreads>>>(r, norm, down, dn, drow0, drows, injw, in_,
                                                                      irow0, irows, xn, lo, inj, t, streams, dim,
                                                                      slice, eps, down_groups, part, sc.counters);
    return velox_launch_status();
}

template <int DFMT, int IFMT>
int hc_lo_dispatch(const float* r, const float* norm, const uint8_t* down, long long dn, long long drow0, int drows,
                   const uint8_t* injw, long long in_, long long irow0, int irows, float* xn, float* lo, float* inj,
                   int t, int streams, int dim, float eps) {
#define VELOX_HC_LO(T)                                                                                              \
    return hc_lo_launch<T, DFMT, IFMT>(r, norm, down, dn, drow0, drows, injw, in_, irow0, irows, xn, lo, inj, t, \
                                       streams, dim, eps)
    if (t <= 1) VELOX_HC_LO(1);
    if (t <= 2) VELOX_HC_LO(2);
    if (t <= 4) VELOX_HC_LO(4);
    if (t <= 8) VELOX_HC_LO(8);
    VELOX_HC_LO(16);
#undef VELOX_HC_LO
}

template <int T, int FMT>
int hc_mix_up_launch(const float* xn, const float* lo, const uint8_t* up, long long un, long long urow0, int rank,
                     float* h, int t, int streams, int dim) {
    const size_t smem = (static_cast<size_t>(T) * rank + 2 * static_cast<size_t>(streams) * kHcMixCols * T) * sizeof(float);
    hc_mix_up_kernel<T, FMT><<<dim / kHcMixCols, kHcThreads, smem>>>(xn, lo, up, un, urow0, rank, h, t, streams, dim);
    return velox_launch_status();
}

template <int FMT>
int hc_mix_up_dispatch(const float* xn, const float* lo, const uint8_t* up, long long un, long long urow0, int rank,
                       float* h, int t, int streams, int dim) {
    if (t <= 1) return hc_mix_up_launch<1, FMT>(xn, lo, up, un, urow0, rank, h, t, streams, dim);
    if (t <= 2) return hc_mix_up_launch<2, FMT>(xn, lo, up, un, urow0, rank, h, t, streams, dim);
    if (t <= 4) return hc_mix_up_launch<4, FMT>(xn, lo, up, un, urow0, rank, h, t, streams, dim);
    if (t <= 8) return hc_mix_up_launch<8, FMT>(xn, lo, up, un, urow0, rank, h, t, streams, dim);
    return hc_mix_up_launch<16, FMT>(xn, lo, up, un, urow0, rank, h, t, streams, dim);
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

// dst[i] = bf16(src[i]) (RNE) for i < n, two per 32-bit slot: value 2j low, 2j + 1 high.
__global__ void f32_to_bf16_kernel(const float* __restrict__ src, uint32_t* __restrict__ dst, long long n) {
    const long long slots = (n + 1) / 2;
    for (long long j = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; j < slots;
         j += static_cast<long long>(gridDim.x) * blockDim.x) {
        const float a = src[2 * j], b = 2 * j + 1 < n ? src[2 * j + 1] : 0.0f;
        const uint32_t lo = __bfloat16_as_ushort(__float2bfloat16_rn(a));
        const uint32_t hi = __bfloat16_as_ushort(__float2bfloat16_rn(b));
        dst[j] = lo | (hi << 16);
    }
}

__global__ void bf16_to_f32_kernel(const uint32_t* __restrict__ src, float* __restrict__ dst, long long n) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const uint32_t v = src[i / 2];
        dst[i] = __uint_as_float(i % 2 == 0 ? v << 16 : v & 0xffff0000u);
    }
}

VELOX_API int velox_portable_f32_to_bf16(const float* src, float* dst, long long n) {
    f32_to_bf16_kernel<<<velox_grid_1d((n + 1) / 2, 256), 256>>>(src, reinterpret_cast<uint32_t*>(dst), n);
    return velox_launch_status();
}

VELOX_API int velox_portable_bf16_to_f32(const float* src, float* dst, long long n) {
    bf16_to_f32_kernel<<<velox_grid_1d(n, 256), 256>>>(reinterpret_cast<const uint32_t*>(src), dst, n);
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

// Returns VELOX_ERR_UNSUPPORTED for dim > 256 * kPleMixPer (callers compose the four ops instead).
VELOX_API int velox_portable_ple_mix(float* key_gv, const float* r, const float* value, const float* norm_key,
                                     const float* norm_query, const float* norm_conv, float* xn, int rows, int streams,
                                     int dim, float eps) {
    if (dim < 1 || dim > 256 * kPleMixPer || streams < 1) return VELOX_ERR_UNSUPPORTED;
    ple_mix_kernel<<<static_cast<unsigned>(rows) * streams, 256>>>(key_gv, r, value, norm_key, norm_query, norm_conv,
                                                                    xn, streams, dim, eps);
    return velox_launch_status();
}

// velox_portable_conv1d_dilated with r = (r + gv) + the convolution instead of writing it out.
VELOX_API int velox_portable_conv1d_dilated_add(const float* x, const float* w, float* state, float* r,
                                                const float* gv, int tokens, int channels, int width, int dil,
                                                const long long* params) {
    const long long n = static_cast<long long>(tokens) * channels;
    conv1d_dilated_add_kernel<<<velox_grid_1d(n, 256), 256>>>(x, w, state, r, gv, tokens, channels, width, dil,
                                                              params);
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

VELOX_API int velox_portable_sigmoid_scale_rows_add(float* x, const float* gate, const float* add, long long rows,
                                                    int dim, long long goff, long long gstride) {
    sigmoid_scale_rows_add_kernel<<<velox_grid_1d(rows * dim, 256), 256>>>(x, gate, add, rows, dim, goff, gstride);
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
                                       long long page_map_bytes, long long cache_pages, const long long* params) {
    if (row_bytes > 4 * kPleRowWords) return VELOX_ERR_UNSUPPORTED;
    const long long items = static_cast<long long>(tokens) * 2 * hpn;
    const long long grid = (items + kPleWarps - 1) / kPleWarps;
    if (grid > 0x7fffffffLL) return VELOX_ERR_UNSUPPORTED;
    ple_embed_kernel<<<static_cast<unsigned>(grid), kPleWarps * VELOX_WARP>>>(
        static_cast<const unsigned char*>(table), lut, ctl, ids, ids_offset, hist_in, hist_out, out, tokens, hpn,
        row_dim, eos, rows, shard_rows, shard_stride, rows_per_page, row_bytes, page_map_bytes, cache_pages, params);
    return velox_launch_status();
}

// velox_portable_ple_embed on a side stream, after the work queued so far on this thread's default
// stream (the ids it reads): the lookup (PCIe-latency-bound reads of the host table) overlaps the
// layers queued after it. velox_portable_ple_join makes the default stream wait for it; a lookup
// still pending when another is queued is joined first. No graph capture (params must be null).
namespace {
struct PleSide {
    cudaStream_t stream = nullptr;
    cudaEvent_t queued = nullptr, done = nullptr;
    bool pending = false;
};
PleSide g_ple_side;
}  // namespace

VELOX_API int velox_portable_ple_join() {
    PleSide& s = g_ple_side;
    if (!s.pending) return 0;
    s.pending = false;
    return static_cast<int>(cudaStreamWaitEvent(cudaStreamPerThread, s.done, 0));
}

VELOX_API int velox_portable_ple_embed_ahead(const void* table, const float* lut, const float* ctl, const float* ids,
                                             long long ids_offset, const float* hist_in, float* hist_out, float* out,
                                             int tokens, int hpn, int row_dim, unsigned eos, long long rows,
                                             long long shard_rows, long long shard_stride, int rows_per_page,
                                             int row_bytes, long long page_map_bytes, long long cache_pages) {
    if (row_bytes > 4 * kPleRowWords) return VELOX_ERR_UNSUPPORTED;
    const long long items = static_cast<long long>(tokens) * 2 * hpn;
    const long long grid = (items + kPleWarps - 1) / kPleWarps;
    if (grid > 0x7fffffffLL) return VELOX_ERR_UNSUPPORTED;
    // VELOX_PLE_BLOCKS: the side launch's grid cap, in blocks of kPleWarps warps. Default 16 for a
    // host table (32 and more crowded the layers it overlaps); 32 for a paged one, whose lookup at
    // 16 finished 1.5 ms after the layers before the PLE block (4096 rows, RTX 5090; 256 crowds).
    static const long long set = [] {
        const char* e = getenv("VELOX_PLE_BLOCKS");
        return e ? atoll(e) : 0LL;
    }();
    const long long cap = set > 0 ? set : page_map_bytes > 0 ? 32LL : 16LL;
    PleSide& s = g_ple_side;
    if (!s.stream) {
        if (cudaError_t e = cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking)) return static_cast<int>(e);
        if (cudaError_t e = cudaEventCreateWithFlags(&s.queued, cudaEventDisableTiming)) return static_cast<int>(e);
        if (cudaError_t e = cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming)) return static_cast<int>(e);
    }
    if (const int e = velox_portable_ple_join()) return e;
    if (cudaError_t e = cudaEventRecord(s.queued, cudaStreamPerThread)) return static_cast<int>(e);
    if (cudaError_t e = cudaStreamWaitEvent(s.stream, s.queued, 0)) return static_cast<int>(e);
    ple_embed_kernel<<<static_cast<unsigned>(grid < cap ? grid : cap), kPleWarps * VELOX_WARP, 0, s.stream>>>(
        static_cast<const unsigned char*>(table), lut, ctl, ids, ids_offset, hist_in, hist_out, out, tokens, hpn,
        row_dim, eos, rows, shard_rows, shard_stride, rows_per_page, row_bytes, page_map_bytes, cache_pages, nullptr);
    if (cudaError_t e = cudaGetLastError()) return static_cast<int>(e);
    if (cudaError_t e = cudaEventRecord(s.done, s.stream)) return static_cast<int>(e);
    s.pending = true;
    return 0;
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
    qsa_pick_kernel<<<tokens, kSelThreads>>>(scratch, sel, tokens, pos0, ratio, budget / ratio, sel_len, params, 0, 0);
    return velox_launch_status();
}

// QSA selection of scoring windows: `tokens` queries, `wlen` per window, every window at logical
// positions pos0 .. pos0 + wlen after the same prefix, window w's own rows (and pooled blocks) at
// physical positions `wshift` (a whole number of blocks) times w past the logical ones. Selected
// positions come out physical. Eager only.
VELOX_API int velox_portable_qsa_select_windows(const float* q, const void* pooled, float* sel, float* scratch,
                                                int tokens, int heads, int dim, int pos0, int ratio, int budget,
                                                long long poff, long long pstride, int bf16, int wlen, int wshift) {
    if (wlen < 1 || tokens % wlen != 0 || wshift % ratio != 0 || wshift < wlen) return VELOX_ERR_UNSUPPORTED;
    const int sel_len = budget + ratio - 1;
    const int b0 = pos0 / ratio, stride = (pos0 + wlen) / ratio;
    if (b0 > 0) {
        // The prefix's complete blocks, shared by every window.
        const int e = bf16 ? qsa_score_launch<true>(q, pooled, scratch, tokens, heads, dim, pos0, ratio, poff, pstride,
                                                    b0, nullptr, b0, stride)
                           : qsa_score_launch<false>(q, pooled, scratch, tokens, heads, dim, pos0, ratio, poff,
                                                     pstride, b0, nullptr, b0, stride);
        if (e) return e;
    }
    if (stride > b0) {
        const long long n = static_cast<long long>(tokens) * (stride - b0);
        if (bf16)
            qsa_score_win_kernel<true><<<velox_grid_1d(n, 256), 256>>>(q, pooled, scratch, tokens, heads, dim, pos0,
                                                                     ratio, poff, pstride, wlen, wshift / ratio, stride);
        else
            qsa_score_win_kernel<false><<<velox_grid_1d(n, 256), 256>>>(q, pooled, scratch, tokens, heads, dim, pos0,
                                                                      ratio, poff, pstride, wlen, wshift / ratio, stride);
        const int e = velox_launch_status();
        if (e) return e;
    }
    qsa_pick_kernel<<<tokens, kSelThreads>>>(scratch, sel, tokens, pos0, ratio, budget / ratio, sel_len, nullptr, wlen,
                                             wshift);
    return velox_launch_status();
}

// Fused hc_lo for rows <= 16: down / inject formats 1 (bf16) or 2 (FP8-row), dim % 128 == 0,
// streams <= 16; injw may be null (irows 0). VELOX_ERR_UNSUPPORTED otherwise (callers fall back to
// the unfused ops).
VELOX_API int velox_portable_hc_lo(const float* r, const float* norm, const uint8_t* down, int dfmt, long long dn,
                                   long long drow0, int drows, const uint8_t* injw, int ifmt, long long in_,
                                   long long irow0, int irows, float* xn, float* lo, float* inj, int t, int streams,
                                   int dim, float eps) {
    if (t < 1 || t > 16 || streams < 1 || streams > kHcMaxStreams || dim % 128 != 0 || drows < 1 ||
        (dfmt != 1 && dfmt != 2) || (irows > 0 && ifmt != 1 && ifmt != 2) ||
        reinterpret_cast<uintptr_t>(down) % 16 != 0 || (irows > 0 && reinterpret_cast<uintptr_t>(injw) % 16 != 0) ||
        reinterpret_cast<uintptr_t>(r) % 16 != 0 || reinterpret_cast<uintptr_t>(norm) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(xn) % 16 != 0)
        return VELOX_ERR_UNSUPPORTED;
    if (irows == 0) ifmt = dfmt;
    if (dfmt == 2 && ifmt == 2)
        return hc_lo_dispatch<2, 2>(r, norm, down, dn, drow0, drows, injw, in_, irow0, irows, xn, lo, inj, t, streams, dim, eps);
    if (dfmt == 2)
        return hc_lo_dispatch<2, 1>(r, norm, down, dn, drow0, drows, injw, in_, irow0, irows, xn, lo, inj, t, streams, dim, eps);
    if (ifmt == 2)
        return hc_lo_dispatch<1, 2>(r, norm, down, dn, drow0, drows, injw, in_, irow0, irows, xn, lo, inj, t, streams, dim, eps);
    return hc_lo_dispatch<1, 1>(r, norm, down, dn, drow0, drows, injw, in_, irow0, irows, xn, lo, inj, t, streams, dim, eps);
}

// Fused hc_mix_up for rows <= 16: up format 1 or 2 with rank (its k) % 8 == 0 and at most 256,
// dim % 16 == 0, up rows = streams * dim. VELOX_ERR_UNSUPPORTED otherwise.
VELOX_API int velox_portable_hc_mix_up(const float* xn, const float* lo, const uint8_t* up, int fmt, long long un,
                                       long long urow0, int rank, float* h, int t, int streams, int dim) {
    if (t < 1 || t > 16 || streams < 1 || dim % 16 != 0 || rank < 8 || rank % 8 != 0 || rank > kHcMixMaxRank ||
        (fmt != 1 && fmt != 2) || reinterpret_cast<uintptr_t>(up) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(lo) % 16 != 0 || reinterpret_cast<uintptr_t>(xn) % 16 != 0 || static_cast<long long>(streams) * kHcMixCols * 16 * 2 > 8192)
        return VELOX_ERR_UNSUPPORTED;
    if (fmt == 2) return hc_mix_up_dispatch<2>(xn, lo, up, un, urow0, rank, h, t, streams, dim);
    return hc_mix_up_dispatch<1>(xn, lo, up, un, urow0, rank, h, t, streams, dim);
}
