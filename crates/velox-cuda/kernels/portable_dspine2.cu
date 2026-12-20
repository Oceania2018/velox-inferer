// Kernels of the DSpine2 drafter's step (velox-models qwen3_5/dspine2.rs): the pieces between its
// projections, which run through `linear`. Token ids and cache positions travel as i32 / u32 bits in
// f32 slots. Per-step values the host changes between replays (anchor position, boundary validity)
// are read from a device `meta` buffer, so one recorded graph serves every step of a session:
//   meta[0] rotary position of the anchor, meta[1] its cache position (= context length),
//   meta[2] valid boundary rows (0..3), meta[3] 1 when the target attended densely.
#include <math.h>
#include <stdint.h>

#include "velox_common.cuh"

namespace {

__device__ __forceinline__ float d2_sig(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float d2_silu(float x) { return x * d2_sig(x); }
__device__ __forceinline__ int d2_bits(float x) { return __float_as_int(x); }
__device__ __forceinline__ float d2_from_bits(int x) { return __int_as_float(x); }
__device__ __forceinline__ float d2_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float d2_e4m3(unsigned b) {
    const unsigned e = (b >> 3) & 15u, m = b & 7u;
    const float v = e == 0 ? static_cast<float>(m) * 0x1p-9f : __uint_as_float(((e + 120u) << 23) | (m << 20));
    return (b & 0x80u) ? -v : v;
}

// One row of a weight table: format 0 f32, 1 bf16, 2 fp8_e4m3fn_row_bf16 (codes [n, k] then, at
// `scale_off` bytes, one bf16 multiplier per row).
struct D2Table {
    const unsigned char* base;
    int format;
    int k;
    long long scale_off;
};

__device__ __forceinline__ float d2_row_scale(const D2Table& t, long long row) {
    if (t.format != 2) return 1.0f;
    const unsigned short s = reinterpret_cast<const unsigned short*>(t.base + t.scale_off)[row];
    return __uint_as_float(static_cast<unsigned>(s) << 16);
}

__device__ __forceinline__ float d2_at(const D2Table& t, long long row, int c) {
    switch (t.format) {
        case 0: return reinterpret_cast<const float*>(t.base)[row * t.k + c];
        case 1: return __uint_as_float(static_cast<unsigned>(reinterpret_cast<const unsigned short*>(t.base)[row * t.k + c]) << 16);
        default: return d2_e4m3(t.base[row * t.k + c]);
    }
}

// ---- conv2: DFlash2's two-tap dynamic convolution (group 16) ----
__global__ void d2_conv2_kernel(const float* __restrict__ x, int xld, const float* __restrict__ k, int kld, int off0,
                                int off1, const float* __restrict__ base, int b0, int b1, float* __restrict__ out,
                                int rows, int dim) {
    const long long n = static_cast<long long>(rows) * dim;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int s = static_cast<int>(i / dim), d = static_cast<int>(i % dim), g = d / 16;
        float v = (base[b0 + d] + k[s * kld + off0 + g]) * x[static_cast<long long>(s) * xld + d];
        if (s > 0) v += (base[b1 + d] + k[s * kld + off1 + g]) * x[static_cast<long long>(s - 1) * xld + d];
        out[i] = v;
    }
}

// ---- head_prep: per-head RMS norm, NeoX rotary on the first `rot` dims, optional per-head scale ----
// One block of `hd` threads per (row, head). x[row * xld + xoff + head * hstride + d].
__global__ void d2_head_prep_kernel(const float* __restrict__ x, int xld, int xoff, int hstride,
                                    const float* __restrict__ w, const float* __restrict__ scale,
                                    float* __restrict__ out, int heads, int hd, int rot, float theta, float eps,
                                    const float* __restrict__ meta) {
    __shared__ float scratch[VELOX_WARP];
    __shared__ float nrm[512];
    const int row = blockIdx.x / heads, head = blockIdx.x % heads, d = threadIdx.x;
    const float v = x[static_cast<long long>(row) * xld + xoff + head * hstride + d];
    const float ss = velox_block_sum(v * v, scratch);
    const float n = v * rsqrtf(ss / static_cast<float>(hd) + eps) * w[d];
    nrm[d] = n;
    __syncthreads();
    float o = n;
    const int half = rot / 2;
    if (d < rot) {
        const int i = d < half ? d : d - half;
        const float pos = static_cast<float>(d2_bits(meta[0]) + row);
        const float inv = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rot));
        float sn, cs;
        sincosf(pos * inv, &sn, &cs);
        if (d < half) o = nrm[d] * cs - nrm[d + half] * sn;
        else o = nrm[d] * cs + nrm[d - half] * sn;
    }
    if (scale != nullptr) o *= scale[head * hd + d];
    out[(static_cast<long long>(row) * heads + head) * hd + d] = o;
}

// ---- build_sel: the positions the QSA reader attends to, replicated for `rows` rows ----
// Dense: [0, a). Else the target's selection below the local window, then the window [a - 512, a).
__global__ void d2_build_sel_kernel(const float* __restrict__ sel, int sel_len, const float* __restrict__ meta,
                                    float* __restrict__ out, int len, int rows, int local) {
    const int a = d2_bits(meta[1]);
    const bool dense = d2_bits(meta[3]) != 0;
    const int lo = max(0, a - local);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += gridDim.x * blockDim.x) {
        int p;
        if (dense) {
            const int first = max(0, a - len);
            p = first + i < a ? first + i : -1;
        } else if (i < sel_len) {
            p = d2_bits(sel[i]);
            if (p < 0 || p >= lo) p = -1;
        } else {
            const int j = lo + (i - sel_len);
            p = j < a ? j : -1;
        }
        for (int r = 0; r < rows; ++r) out[static_cast<long long>(r) * len + i] = d2_from_bits(p);
    }
}

// ---- qsa_combine: in-block causal attention merged with the prefix and the sink, gated ----
// One block of `hd` threads per (row, head).
__global__ void d2_qsa_combine_kernel(const float* __restrict__ q, const float* __restrict__ kn,
                                      const float* __restrict__ v, int vld, const float* __restrict__ graw, int gld,
                                      int goff, int gstride, const float* __restrict__ o_pre,
                                      const float* __restrict__ lse_pre, const float* __restrict__ sink,
                                      float* __restrict__ ao, float* __restrict__ stats, int heads, int kv_heads,
                                      int hd, float scale) {
    __shared__ float scratch[VELOX_WARP];
    const int row = blockIdx.x / heads, h = blockIdx.x % heads, d = threadIdx.x;
    const int kvh = h / (heads / kv_heads);
    const float qd = q[(static_cast<long long>(row) * heads + h) * hd + d];
    float sc[8];
    float mx = -INFINITY;
    for (int j = 0; j <= row; ++j) {
        const float kd = kn[(static_cast<long long>(j) * kv_heads + kvh) * hd + d];
        sc[j] = velox_block_sum(qd * kd, scratch) * scale;
        mx = fmaxf(mx, sc[j]);
    }
    float l = 0.0f, ob = 0.0f;
    for (int j = 0; j <= row; ++j) {
        const float p = expf(sc[j] - mx);
        l += p;
        ob += p * v[static_cast<long long>(j) * vld + kvh * hd + d];
    }
    ob /= l;
    const float lse_blk = mx + logf(l);
    const float lp = lse_pre[row * heads + h];
    const float lse_kv = fmaxf(lp, lse_blk) + log1pf(expf(-fabsf(lp - lse_blk)));
    const float sk = sink[h];
    const float lse_all = fmaxf(lse_kv, sk) + log1pf(expf(-fabsf(lse_kv - sk)));
    const float wp = expf(lp - lse_all), wb = expf(lse_blk - lse_all);
    const float g = d2_sig(graw[static_cast<long long>(row) * gld + h * gstride + goff + d]);
    const float op = o_pre[(static_cast<long long>(row) * heads + h) * hd + d];
    ao[static_cast<long long>(row) * heads * hd + h * hd + d] = (wp * op + wb * ob) * g;
    if (d == 0) {
        stats[row * 2 * heads + h] = d2_sig(sk - lse_kv);
        stats[row * 2 * heads + heads + h] = tanhf(0.1f * lse_kv);
    }
}

// ---- gdn_conv: width-4 causal conv over [3 boundary rows; rows], SiLU, optional per-group L2 ----
// One block of `group` threads per (row, channel group); w is [channels, 4] (tap 3 = current row).
__global__ void d2_gdn_conv_kernel(const float* __restrict__ cur, int cld, int coff, const float* __restrict__ bnd,
                                   int bld, int boff, const float* __restrict__ w, const float* __restrict__ meta,
                                   float* __restrict__ out, int channels, int group, int l2) {
    __shared__ float scratch[VELOX_WARP];
    const int groups = channels / group;
    const int row = blockIdx.x / groups, c = (blockIdx.x % groups) * group + threadIdx.x;
    const int valid = d2_bits(meta[2]);
    auto val = [&](int r) -> float {  // r indexes [3 boundary rows; rows]
        if (r >= 3) return cur[static_cast<long long>(r - 3) * cld + coff + c];
        return r >= 3 - valid ? bnd[static_cast<long long>(r) * bld + boff + c] : 0.0f;
    };
    const int r = row + 3;
    float acc = w[c * 4 + 3] * val(r) + w[c * 4 + 2] * val(r - 1) + w[c * 4 + 1] * val(r - 2) + w[c * 4 + 0] * val(r - 3);
    acc = d2_silu(acc);
    if (l2) {
        const float ss = velox_block_sum(acc * acc, scratch);
        acc *= rsqrtf(ss + 1e-6f);
    }
    out[static_cast<long long>(row) * channels + c] = acc;
}

// ---- gdn_read: the target's recurrent state read (and, in-block, advanced on a private copy) ----
// One warp per (value head h, value row vr); the warp holds S[h][vr][:] (128 key dims, 4 a lane).
// q, k: [rows, kheads * 128]; v: [rows, vheads * 128]; ab: [rows, 2 * vheads] (a | b) or null.
__global__ void d2_gdn_read_kernel(const float* __restrict__ state, const float* __restrict__ q,
                                   const float* __restrict__ k, const float* __restrict__ v,
                                   const float* __restrict__ ab, const float* __restrict__ a_neg,
                                   const float* __restrict__ dt_bias, float* __restrict__ out, int rows, int vheads,
                                   int kheads, float scale) {
    constexpr int D = 128, PER = D / VELOX_WARP;
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    if (wid >= vheads * D) return;
    const int h = wid / D, vr = wid % D, kh = h / (vheads / kheads);
    float s[PER];
    const float* sp = state + (static_cast<long long>(h) * D + vr) * D;
#pragma unroll
    for (int p = 0; p < PER; ++p) s[p] = sp[lane + p * VELOX_WARP];
    for (int t = 0; t < rows; ++t) {
        const float* qt = q + static_cast<long long>(t) * kheads * D + kh * D;
        if (ab != nullptr) {
            const float* kt = k + static_cast<long long>(t) * kheads * D + kh * D;
            const float g = a_neg[h] * d2_softplus(ab[t * 2 * vheads + h] + dt_bias[h]);
            const float beta = d2_sig(ab[t * 2 * vheads + vheads + h]);
            const float decay = expf(g);
            float kv = 0.0f;
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                s[p] *= decay;
                kv += s[p] * kt[lane + p * VELOX_WARP];
            }
            kv = velox_warp_sum(kv);
            const float delta = beta * (v[static_cast<long long>(t) * vheads * D + h * D + vr] - kv);
#pragma unroll
            for (int p = 0; p < PER; ++p) s[p] += delta * kt[lane + p * VELOX_WARP];
        }
        float o = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) o += s[p] * qt[lane + p * VELOX_WARP];
        o = velox_warp_sum(o);
        if (lane == 0) out[static_cast<long long>(t) * vheads * D + h * D + vr] = o * scale;
    }
}

// ---- elementwise ----
// mode 0: x = silu(x + y + bias[i % cols]); 1: x += y * (bias[i % cols] + 0.5 tanh(z)); 2: x += alpha y[off + i];
// 3: x[i] += y[off + i % cols] (a row broadcast).
__global__ void d2_ew_kernel(int mode, float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                             const float* __restrict__ bias, float* __restrict__ out, float alpha, long long n, int cols,
                             int off) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(i % cols);
        switch (mode) {
            case 0: x[i] = d2_silu(x[i] + y[i] + (bias ? bias[c] : 0.0f)); break;
            case 1: x[i] += y[i] * (bias[c] + 0.5f * tanhf(z[i])); break;
            case 2: x[i] += alpha * y[off + i]; break;
            default: x[i] += y[off + c]; break;
        }
    }
}

// ---- rms_rows: out[r][ooff + c] = x[r][xoff + c] * rsqrt(mean² + eps) * w[c] ----
__global__ void d2_rms_rows_kernel(const float* __restrict__ x, int xld, int xoff, const float* __restrict__ w,
                                   float* __restrict__ out, int old, int ooff, int dim, float eps) {
    __shared__ float scratch[VELOX_WARP];
    const int r = blockIdx.x;
    const float* xr = x + static_cast<long long>(r) * xld + xoff;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) ss += xr[c] * xr[c];
    const float inv = rsqrtf(velox_block_sum(ss, scratch) / static_cast<float>(dim) + eps);
    float* o = out + static_cast<long long>(r) * old + ooff;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) o[c] = xr[c] * inv * w[c];
}

// ---- rms_write: h = h + rms(h) * scale * delta (+ add[c]) ----
__global__ void d2_rms_write_kernel(float* __restrict__ h, const float* __restrict__ delta, float scale,
                                    const float* __restrict__ add, int cols) {
    __shared__ float scratch[VELOX_WARP];
    float* hr = h + static_cast<long long>(blockIdx.x) * cols;
    const float* dr = delta + static_cast<long long>(blockIdx.x) * cols;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) ss += hr[c] * hr[c];
    const float rms = sqrtf(fmaxf(velox_block_sum(ss, scratch) / static_cast<float>(cols), 1e-30f));
    for (int c = threadIdx.x; c < cols; c += blockDim.x) hr[c] += rms * scale * dr[c] + (add ? add[c] : 0.0f);
}

// ---- slot_init: h[1 + j] = rms(e) * (slot_embed[j] + tail[j][j * cols ..]) for j < slots ----
__global__ void d2_slot_init_kernel(const float* __restrict__ e, const float* __restrict__ embed,
                                    const float* __restrict__ tail, int tld, float* __restrict__ h, int cols) {
    __shared__ float scratch[VELOX_WARP];
    const int j = blockIdx.x;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) ss += e[c] * e[c];
    const float r = sqrtf(fmaxf(velox_block_sum(ss, scratch) / static_cast<float>(cols), 1e-6f));
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        h[static_cast<long long>(1 + j) * cols + c] =
            r * (embed[static_cast<long long>(j) * cols + c] + tail[static_cast<long long>(j) * tld + static_cast<long long>(j) * cols + c]);
}

// ---- mix_rows: out[l] = base + Σ_j probs[l][j] taps[j] ----
__global__ void d2_mix_rows_kernel(const float* __restrict__ taps, const float* __restrict__ probs,
                                   const float* __restrict__ base, float* __restrict__ out, int out_rows, int in_rows,
                                   int cols) {
    const long long n = static_cast<long long>(out_rows) * cols;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int l = static_cast<int>(i / cols), c = static_cast<int>(i % cols);
        float acc = base[c];
        for (int j = 0; j < in_rows; ++j) acc += probs[l * in_rows + j] * taps[static_cast<long long>(j) * cols + c];
        out[i] = acc;
    }
}

// ---- top2_clusters: per row the two best clusters' token ids (-1 where not novel) ----
// One block of 1024 threads per row; table holds f32 token ids [clusters, cap] (-1: masked).
__global__ void d2_top2_kernel(const float* __restrict__ logits, int clusters, const float* __restrict__ table,
                               int cap, float* __restrict__ out, int old, int ooff) {
    __shared__ float sv[VELOX_WARP];
    __shared__ int si[VELOX_WARP];
    __shared__ int best[2];
    const int row = blockIdx.x;
    const float* lr = logits + static_cast<long long>(row) * clusters;
    for (int round = 0; round < 2; ++round) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int c = threadIdx.x; c < clusters; c += blockDim.x) {
            if (round == 1 && c == best[0]) continue;
            const float x = lr[c];
            if (x > bv || (x == bv && c < bi)) {
                bv = x;
                bi = c;
            }
        }
        for (int o = VELOX_WARP / 2; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
        if (lane == 0) {
            sv[warp] = bv;
            si[warp] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const int warps = blockDim.x / VELOX_WARP;
            float v = sv[0];
            int ix = si[0];
            for (int w = 1; w < warps; ++w)
                if (sv[w] > v || (sv[w] == v && si[w] < ix)) {
                    v = sv[w];
                    ix = si[w];
                }
            best[round] = ix;
        }
        __syncthreads();
    }
    for (int j = threadIdx.x; j < 2 * cap; j += blockDim.x) {
        const int c = best[j / cap];
        const float t = table[static_cast<long long>(c) * cap + j % cap];
        const int id = t < 0.0f ? -1 : static_cast<int>(t);
        out[static_cast<long long>(row) * old + ooff + j] = d2_from_bits(id);
    }
}

// ---- gather_dot: out[r][ooff + i] = table[ids[r][i]] . x[r] (masked where the id is negative) ----
// One warp per (row, i).
__global__ void d2_gather_dot_kernel(D2Table t, const float* __restrict__ ids, int ild, const float* __restrict__ x,
                                     int xld, float* __restrict__ out, int old, int ooff, int rows, int n,
                                     float masked) {
    const long long wid = (blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x) / VELOX_WARP;
    const int lane = threadIdx.x % VELOX_WARP;
    if (wid >= static_cast<long long>(rows) * n) return;
    const int r = static_cast<int>(wid / n), i = static_cast<int>(wid % n);
    const int id = d2_bits(ids[static_cast<long long>(r) * ild + i]);
    float acc = 0.0f;
    if (id >= 0) {
        const float* xr = x + static_cast<long long>(r) * xld;
        if (t.format == 2) {
            const uchar4* row = reinterpret_cast<const uchar4*>(t.base + static_cast<long long>(id) * t.k);
            for (int c = lane; c < t.k / 4; c += VELOX_WARP) {
                const uchar4 q = row[c];
                const float4 xv = reinterpret_cast<const float4*>(xr)[c];
                acc += d2_e4m3(q.x) * xv.x + d2_e4m3(q.y) * xv.y + d2_e4m3(q.z) * xv.z + d2_e4m3(q.w) * xv.w;
            }
        } else {
            for (int c = lane; c < t.k; c += VELOX_WARP) acc += d2_at(t, id, c) * xr[c];
        }
        acc = velox_warp_sum(acc) * d2_row_scale(t, id);
    }
    if (lane == 0) out[static_cast<long long>(r) * old + ooff + i] = id >= 0 ? acc : masked;
}

// The shared-ids form (ild == 0, at most 8 rows): one warp per id reads its table row once for all rows.
__global__ void d2_gather_dot_shared_kernel(D2Table t, const float* __restrict__ ids, const float* __restrict__ x,
                                            int xld, float* __restrict__ out, int old, int ooff, int rows, int n,
                                            float masked) {
    constexpr int MAXR = 8;
    const long long wid = (blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x) / VELOX_WARP;
    const int lane = threadIdx.x % VELOX_WARP;
    if (wid >= n) return;
    const int i = static_cast<int>(wid);
    const int id = d2_bits(ids[i]);
    float acc[MAXR];
#pragma unroll
    for (int r = 0; r < MAXR; ++r) acc[r] = 0.0f;
    if (id >= 0) {
        if (t.format == 2) {
            const uchar4* row = reinterpret_cast<const uchar4*>(t.base + static_cast<long long>(id) * t.k);
            for (int c = lane; c < t.k / 4; c += VELOX_WARP) {
                const uchar4 q = row[c];
                const float a = d2_e4m3(q.x), b = d2_e4m3(q.y), cc = d2_e4m3(q.z), d = d2_e4m3(q.w);
#pragma unroll
                for (int r = 0; r < MAXR; ++r) {
                    if (r >= rows) break;
                    const float4 xv = reinterpret_cast<const float4*>(x + static_cast<long long>(r) * xld)[c];
                    acc[r] += a * xv.x + b * xv.y + cc * xv.z + d * xv.w;
                }
            }
        } else {
            for (int c = lane; c < t.k; c += VELOX_WARP) {
                const float v = d2_at(t, id, c);
#pragma unroll
                for (int r = 0; r < MAXR; ++r)
                    if (r < rows) acc[r] += v * x[static_cast<long long>(r) * xld + c];
            }
        }
    }
    const float sc = id >= 0 ? d2_row_scale(t, id) : 0.0f;
#pragma unroll
    for (int r = 0; r < MAXR; ++r) {
        if (r >= rows) break;
        const float v = velox_warp_sum(acc[r]) * sc;
        if (lane == 0) out[static_cast<long long>(r) * old + ooff + i] = id >= 0 ? v : masked;
    }
}

// ---- softmax_rows: x[r] = softmax(beta x[r]) in place; one block per row ----
__global__ void d2_softmax_kernel(float* __restrict__ x, int cols, float beta) {
    __shared__ float scratch[VELOX_WARP];
    __shared__ float red[VELOX_WARP];
    float* xr = x + static_cast<long long>(blockIdx.x) * cols;
    float mx = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) mx = fmaxf(mx, beta * xr[c]);
    mx = velox_warp_max(mx);
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = lane < blockDim.x / VELOX_WARP ? red[lane] : -INFINITY;
    mx = velox_warp_max(mx);
    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += expf(beta * xr[c] - mx);
    s = velox_block_sum(s, scratch);
    const float inv = 1.0f / s;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) xr[c] = expf(beta * xr[c] - mx) * inv;
}

// Ids per block: small, so the reads of many rows (host-resident tables over PCIe) overlap.
constexpr int D2_GA_CHUNK = 16;
// The shared form reads device rows; a larger chunk keeps its atomics down.
constexpr int D2_GAS_CHUNK = 64;

// ---- gather_axpy: out[r] += Σ_i p[r][i] table[ids[r][i]] ----
// Grid (rows, chunks of 256 ids); 256 threads, each owning cols / 256 columns.
__global__ void d2_gather_axpy_kernel(D2Table t, const float* __restrict__ ids, int ild, const float* __restrict__ p,
                                      int pld, float* __restrict__ out, int n, int cols, float min_p) {
    const int r = blockIdx.x, i0 = blockIdx.y * D2_GA_CHUNK, i1 = min(n, i0 + D2_GA_CHUNK);
    constexpr int MAXC = 16;
    float acc[MAXC];
    const int per = cols / blockDim.x;
#pragma unroll
    for (int j = 0; j < MAXC; ++j) acc[j] = 0.0f;
    for (int i = i0; i < i1; ++i) {
        const int id = d2_bits(ids[static_cast<long long>(r) * ild + i]);
        const float pi = p[static_cast<long long>(r) * pld + i];
        if (id < 0 || pi <= min_p) continue;
        const float w = pi * d2_row_scale(t, id);
#pragma unroll
        for (int j = 0; j < MAXC; ++j)
            if (j < per) acc[j] += w * d2_at(t, id, threadIdx.x + j * blockDim.x);
    }
#pragma unroll
    for (int j = 0; j < MAXC; ++j)
        if (j < per) atomicAdd(out + static_cast<long long>(r) * cols + threadIdx.x + j * blockDim.x, acc[j]);
}

// The shared-ids form (every row weighs the same ids): each table row is read once for all rows.
// Grid (chunks of 256 ids); 256 threads, each owning cols / 256 columns of every row.
__global__ void d2_gather_axpy_shared_kernel(D2Table t, const float* __restrict__ ids, const float* __restrict__ p,
                                             int pld, float* __restrict__ out, int rows, int n, int cols,
                                             float min_p) {
    constexpr int MAXC = 8, MAXR = 8;
    const int i0 = blockIdx.x * D2_GAS_CHUNK, i1 = min(n, i0 + D2_GAS_CHUNK);
    const int per = cols / blockDim.x;
    float acc[MAXR][MAXC];
#pragma unroll
    for (int r = 0; r < MAXR; ++r)
#pragma unroll
        for (int j = 0; j < MAXC; ++j) acc[r][j] = 0.0f;
    for (int i = i0; i < i1; ++i) {
        const int id = d2_bits(ids[i]);
        if (id < 0) continue;
        float pr[MAXR];
        bool any = false;
#pragma unroll
        for (int r = 0; r < MAXR; ++r) {
            pr[r] = r < rows ? p[static_cast<long long>(r) * pld + i] : 0.0f;
            if (pr[r] > min_p) any = true;
            else pr[r] = 0.0f;
        }
        if (!any) continue;
        const float sc = d2_row_scale(t, id);
#pragma unroll
        for (int j = 0; j < MAXC; ++j) {
            if (j >= per) break;
            const float v = d2_at(t, id, threadIdx.x + j * blockDim.x) * sc;
#pragma unroll
            for (int r = 0; r < MAXR; ++r) acc[r][j] += pr[r] * v;
        }
    }
#pragma unroll
    for (int r = 0; r < MAXR; ++r) {
        if (r >= rows) break;
#pragma unroll
        for (int j = 0; j < MAXC; ++j)
            if (j < per) atomicAdd(out + static_cast<long long>(r) * cols + threadIdx.x + j * blockDim.x, acc[r][j]);
    }
}

// ---- spine: the bridge's causal message attention (8 heads x 64, ALiBi) and its gates ----
// One block of 512 threads per row i. hn: [rows, 1536] (q | gq | ctx); en: [rows, 2560]
// (k | v | adj | gate_e | steer_e). u_prev may alias u (each thread reads its slot before writing).
__global__ void d2_spine_kernel(const float* __restrict__ hn, const float* __restrict__ en,
                                const float* __restrict__ gate_bias, const float* __restrict__ rec_g,
                                const float* u_prev, float* u, float* __restrict__ u_mod,
                                float* __restrict__ steer_in) {
    constexpr int R = 512, HD = 64, HN = 1536, EN = 2560;
    __shared__ float sc[8][8];
    const int i = blockIdx.x, tid = threadIdx.x, h = tid / HD;
    const float q = hn[i * HN + tid];
    if (tid < 64) sc[tid / 8][tid % 8] = 0.0f;
    __syncthreads();
    for (int j = 0; j <= i; ++j) {
        float part = q * en[j * EN + tid];
        part = velox_warp_sum(part);
        if ((tid % VELOX_WARP) == 0) atomicAdd(&sc[h][j], part);
    }
    __syncthreads();
    const float slope = -0.25f * exp2f(static_cast<float>(h) / 7.0f);
    float mx = -INFINITY;
    for (int j = 0; j <= i; ++j) mx = fmaxf(mx, sc[h][j] * 0.125f + slope * static_cast<float>(i - j));
    float l = 0.0f, agg = 0.0f;
    for (int j = 0; j <= i; ++j) {
        const float p = expf(sc[h][j] * 0.125f + slope * static_cast<float>(i - j) - mx);
        l += p;
        agg += p * en[j * EN + R + tid];
    }
    agg /= l;
    const float gate = d2_sig(hn[i * HN + R + tid] + en[i * EN + 3 * R + tid] + gate_bias[tid]);
    const float msg = gate * (agg + en[i * EN + 2 * R + tid]);
    const float ui = rec_g ? rec_g[tid] * u_prev[i * R + tid] + msg : msg;
    u[i * R + tid] = ui;
    u_mod[i * R + tid] = ui * (1.0f + tanhf(hn[i * HN + 2 * R + tid]));
    steer_in[i * 2 * R + tid] = en[i * EN + 4 * R + tid];
    steer_in[i * 2 * R + R + tid] = ui;
}

// ---- cand_topk: per row the top 8 of each 1024-wide tile, then the best `k` of those ----
// Order: greater value first, ties to the lower index.
__device__ __forceinline__ bool d2_before(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}

// The warp's best of (v, i) per lane; every lane gets it.
__device__ __forceinline__ void d2_warp_best(float& v, int& i) {
    for (int o = VELOX_WARP / 2; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (d2_before(ov, oi, v, i)) {
            v = ov;
            i = oi;
        }
    }
}

// 256 threads per (row, tile): each warp's top 8 of its 128 values by shuffles, then warp 0's
// top 8 of those 64.
__global__ void d2_tile_top8_kernel(const float* __restrict__ logits, int vocab, float* __restrict__ tv,
                                    float* __restrict__ ti, int tiles) {
    constexpr int PER = 4, WARPS = 8;
    __shared__ float wv[WARPS * 8];
    __shared__ int wi[WARPS * 8];
    const int row = blockIdx.x / tiles, tile = blockIdx.x % tiles;
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const float* lr = logits + static_cast<long long>(row) * vocab;
    float v[PER];
    int ix[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int id = tile * 1024 + warp * 128 + j * VELOX_WARP + lane;
        ix[j] = id;
        v[j] = id < vocab ? lr[id] : -INFINITY;
    }
    for (int k = 0; k < 8; ++k) {
        float bv = v[0];
        int bi = ix[0], bj = 0;
#pragma unroll
        for (int j = 1; j < PER; ++j)
            if (d2_before(v[j], ix[j], bv, bi)) {
                bv = v[j];
                bi = ix[j];
                bj = j;
            }
        const int own = bi;
        d2_warp_best(bv, bi);
        if (bi == own) {
#pragma unroll
            for (int j = 0; j < PER; ++j)
                if (j == bj) v[j] = -INFINITY, ix[j] = 0x7fffffff;
        }
        if (lane == 0) {
            wv[warp * 8 + k] = bv;
            wi[warp * 8 + k] = bi;
        }
    }
    __syncthreads();
    if (warp != 0) return;
    float a = wv[lane], b = wv[lane + 32];
    int ia = wi[lane], ib = wi[lane + 32];
    for (int k = 0; k < 8; ++k) {
        float bv = a;
        int bi = ia;
        const bool first = !d2_before(b, ib, a, ia);
        if (!first) {
            bv = b;
            bi = ib;
        }
        const int own = bi;
        d2_warp_best(bv, bi);
        if (bi == own) {
            if (first) a = -INFINITY, ia = 0x7fffffff;
            else b = -INFINITY, ib = 0x7fffffff;
        }
        if (lane == 0) {
            const long long o = (static_cast<long long>(row) * tiles + tile) * 8 + k;
            tv[o] = bv;
            ti[o] = d2_from_bits(bi < vocab && bv > -INFINITY ? bi : -1);
        }
    }
}

// Grid (rows, n / 256): each thread ranks one tile winner against all `n` and writes it to
// `cand[rank]` when it is among the best `k`.
__global__ void d2_cand_sort_kernel(const float* __restrict__ tv, const float* __restrict__ ti, int n,
                                    float* __restrict__ cand, int k) {
    __shared__ float v[2048];
    __shared__ int ix[2048];
    const int row = blockIdx.x;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        float x = tv[static_cast<long long>(row) * n + c];
        if (!(x > -INFINITY)) x = -INFINITY;
        v[c] = x;
        ix[c] = d2_bits(ti[static_cast<long long>(row) * n + c]);
    }
    __syncthreads();
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= n) return;
    // Ties by token id (-1 for empty slots, after every real id).
    const float mine = v[c];
    const int mid = ix[c] < 0 ? 0x7fffffff : ix[c];
    int rank = 0;
    for (int o = 0; o < n; ++o) {
        const int oi = ix[o] < 0 ? 0x7fffffff : ix[o];
        rank += d2_before(v[o], oi, mine, mid) || (v[o] == mine && oi == mid && o < c);
    }
    if (rank < k)
        cand[static_cast<long long>(row) * k + rank] = mine > -INFINITY ? d2_from_bits(ix[c]) : d2_from_bits(-1);
}

// ---- tail_attn: step `step`'s prefix attention over steps 0..step (16 heads x 128, ALiBi) ----
// One block of 128 threads per head.
__global__ void d2_tail_attn_kernel(const float* __restrict__ q, float* __restrict__ kb, float* __restrict__ vb,
                                    float* __restrict__ out, int step, int heads) {
    __shared__ float scratch[VELOX_WARP];
    constexpr int HD = 128;
    const int h = blockIdx.x, d = threadIdx.x, w = heads * HD;
    // This step's k and v (q | k | v in q); each thread reads back only what it wrote.
    kb[step * w + h * HD + d] = q[w + h * HD + d];
    vb[step * w + h * HD + d] = q[2 * w + h * HD + d];
    const float qd = q[h * HD + d];
    float sc[8];
    const float slope = -0.25f * exp2f(static_cast<float>(h) / 15.0f);
    float mx = -INFINITY;
    for (int j = 0; j <= step; ++j) {
        sc[j] = velox_block_sum(qd * kb[j * w + h * HD + d], scratch) * rsqrtf(static_cast<float>(HD)) +
                slope * static_cast<float>(step - j);
        mx = fmaxf(mx, sc[j]);
    }
    float l = 0.0f, o = 0.0f;
    for (int j = 0; j <= step; ++j) {
        const float p = expf(sc[j] - mx);
        l += p;
        o += p * vb[j * w + h * HD + d];
    }
    out[h * HD + d] = o / l;
}

// ---- tail_prep: the tail step's normed inputs from its token in one pass (256 threads) ----
__global__ void d2_tail_prep_kernel(D2Table emb, D2Table head, const float* __restrict__ meta, int tok,
                                    const float* __restrict__ e_in, const float* __restrict__ u,
                                    const float* __restrict__ w_embed, const float* __restrict__ w_lm,
                                    const float* __restrict__ w_innov, const float* __restrict__ w_spine,
                                    float* __restrict__ tcat, float* __restrict__ innov, int dim, int spine,
                                    float eps) {
    __shared__ float scratch[VELOX_WARP];
    constexpr int PER = 8, SPER = 4;
    const int id = d2_bits(meta[tok]);
    const float es = d2_row_scale(emb, id), hs = d2_row_scale(head, id);
    float te[PER], tw[PER], td[PER], uu[SPER];
    float se = 0.0f, sw = 0.0f, sd = 0.0f, su = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int c = threadIdx.x + j * blockDim.x;
        te[j] = tw[j] = td[j] = 0.0f;
        if (c < dim) {
            te[j] = d2_at(emb, id, c) * es;
            tw[j] = d2_at(head, id, c) * hs;
            td[j] = te[j] - e_in[c];
        }
        se += te[j] * te[j];
        sw += tw[j] * tw[j];
        sd += td[j] * td[j];
    }
#pragma unroll
    for (int j = 0; j < SPER; ++j) {
        const int c = threadIdx.x + j * blockDim.x;
        uu[j] = c < spine ? u[c] : 0.0f;
        su += uu[j] * uu[j];
    }
    const float ie = rsqrtf(velox_block_sum(se, scratch) / static_cast<float>(dim) + eps);
    const float iw = rsqrtf(velox_block_sum(sw, scratch) / static_cast<float>(dim) + eps);
    const float id_ = rsqrtf(velox_block_sum(sd, scratch) / static_cast<float>(dim) + eps);
    const float iu = rsqrtf(velox_block_sum(su, scratch) / static_cast<float>(spine) + eps);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int c = threadIdx.x + j * blockDim.x;
        if (c < dim) {
            tcat[dim + c] = te[j] * ie * w_embed[c];
            tcat[2 * dim + c] = tw[j] * iw * w_lm[c];
            innov[c] = td[j] * id_ * w_innov[c];
        }
    }
#pragma unroll
    for (int j = 0; j < SPER; ++j) {
        const int c = threadIdx.x + j * blockDim.x;
        if (c < spine) innov[dim + c] = uu[j] * iu * w_spine[c];
    }
}

// ---- add_rms: acc[r] = (base[r] or acc[r]) + x[r]; out[r] = rms(acc[r]) w (256 threads per row) ----
__global__ void d2_add_rms_kernel(float* __restrict__ acc, const float* __restrict__ base, int bld, int boff,
                                  const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                                  int old, int ooff, int dim, float eps) {
    __shared__ float scratch[VELOX_WARP];
    constexpr int PER = 8;
    const int r = blockIdx.x;
    float* ar = acc + static_cast<long long>(r) * dim;
    const float* src = base ? base + static_cast<long long>(r) * bld + boff : ar;
    const float* xr = x + static_cast<long long>(r) * dim;
    float v[PER], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int c = threadIdx.x + j * blockDim.x;
        v[j] = c < dim ? src[c] + xr[c] : 0.0f;
        ss += v[j] * v[j];
    }
    const float inv = rsqrtf(velox_block_sum(ss, scratch) / static_cast<float>(dim) + eps);
    float* o = out + static_cast<long long>(r) * old + ooff;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int c = threadIdx.x + j * blockDim.x;
        if (c < dim) {
            ar[c] = v[j];
            o[c] = v[j] * inv * w[c];
        }
    }
}

// ---- argmax_id: out[ooff] = cand[argmax scores] (ties to the lower index); with poff >= 0 also
// out[poff] = the pick's softmax probability over scores[..n] (masked -inf scores count 0) ----
__global__ void d2_argmax_id_kernel(const float* __restrict__ scores, const float* __restrict__ cand, int n,
                                    float* __restrict__ out, int ooff, int poff) {
    __shared__ float rv[VELOX_WARP];
    __shared__ int ri[VELOX_WARP];
    __shared__ float top;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        const float x = scores[c];
        if (x > bv || (x == bv && c < bi)) {
            bv = x;
            bi = c;
        }
    }
    for (int o = VELOX_WARP / 2; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    if (lane == 0) {
        rv[warp] = bv;
        ri[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = rv[0];
        int ix = ri[0];
        for (int w = 1; w < static_cast<int>(blockDim.x / VELOX_WARP); ++w)
            if (rv[w] > v || (rv[w] == v && ri[w] < ix)) {
                v = rv[w];
                ix = ri[w];
            }
        int id = ix < n ? d2_bits(cand[ix]) : 0;
        if (id < 0) id = 0;
        out[ooff] = d2_from_bits(id);
        top = v;
    }
    if (poff < 0) return;  // uniform across the block
    __syncthreads();
    const float m = top;
    float z = 0.0f;
    if (m > -INFINITY)
        for (int c = threadIdx.x; c < n; c += blockDim.x) z += expf(scores[c] - m);
    for (int o = VELOX_WARP / 2; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    if (lane == 0) rv[warp] = z;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < static_cast<int>(blockDim.x / VELOX_WARP); ++w) s += rv[w];
        out[poff] = s > 0.0f ? 1.0f / s : 0.0f;
    }
}

}  // namespace

VELOX_API int velox_dspine2_conv2(const float* x, int xld, const float* k, int kld, int off0, int off1,
                                  const float* base, int b0, int b1, float* out, int rows, int dim) {
    d2_conv2_kernel<<<velox_grid_1d(static_cast<long long>(rows) * dim, 256), 256>>>(x, xld, k, kld, off0, off1, base,
                                                                                   b0, b1, out, rows, dim);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_head_prep(const float* x, int xld, int xoff, int hstride, const float* w,
                                      const float* scale, float* out, int rows, int heads, int hd, int rot,
                                      float theta, float eps, const float* meta) {
    if (hd > 512 || hd % VELOX_WARP) return VELOX_ERR_UNSUPPORTED;
    d2_head_prep_kernel<<<rows * heads, hd>>>(x, xld, xoff, hstride, w, scale, out, heads, hd, rot, theta, eps, meta);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_build_sel(const float* sel, int sel_len, const float* meta, float* out, int len, int rows,
                                      int local) {
    d2_build_sel_kernel<<<(len + 255) / 256, 256>>>(sel, sel_len, meta, out, len, rows, local);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_qsa_combine(const float* q, const float* kn, const float* v, int vld, const float* graw,
                                        int gld, int goff, int gstride, const float* o_pre, const float* lse_pre,
                                        const float* sink, float* ao, float* stats, int rows, int heads, int kv_heads,
                                        int hd, float scale) {
    if (rows > 8 || hd % VELOX_WARP || hd > 1024) return VELOX_ERR_UNSUPPORTED;
    d2_qsa_combine_kernel<<<rows * heads, hd>>>(q, kn, v, vld, graw, gld, goff, gstride, o_pre, lse_pre, sink, ao,
                                                stats, heads, kv_heads, hd, scale);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_gdn_conv(const float* cur, int cld, int coff, const float* bnd, int bld, int boff,
                                     const float* w, const float* meta, float* out, int rows, int channels, int group,
                                     int l2) {
    if (channels % group || group % VELOX_WARP) return VELOX_ERR_UNSUPPORTED;
    d2_gdn_conv_kernel<<<rows * (channels / group), group>>>(cur, cld, coff, bnd, bld, boff, w, meta, out, channels,
                                                             group, l2);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_gdn_read(const float* state, const float* q, const float* k, const float* v,
                                     const float* ab, const float* a_neg, const float* dt_bias, float* out, int rows,
                                     int vheads, int kheads, float scale) {
    const int warps = vheads * 128;
    d2_gdn_read_kernel<<<(warps * VELOX_WARP + 255) / 256, 256>>>(state, q, k, v, ab, a_neg, dt_bias, out, rows,
                                                                  vheads, kheads, scale);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_ew(int mode, float* x, const float* y, const float* z, const float* bias, float* out,
                               float alpha, long long n, int cols, int off) {
    d2_ew_kernel<<<velox_grid_1d(n, 256), 256>>>(mode, x, y, z, bias, out, alpha, n, cols, off);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_rms_rows(const float* x, int xld, int xoff, const float* w, float* out, int old, int ooff,
                                     int rows, int dim, float eps) {
    d2_rms_rows_kernel<<<rows, 256>>>(x, xld, xoff, w, out, old, ooff, dim, eps);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_rms_write(float* h, const float* delta, float scale, const float* add, int rows,
                                      int cols) {
    d2_rms_write_kernel<<<rows, 256>>>(h, delta, scale, add, cols);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_slot_init(const float* e, const float* embed, const float* tail, int tld, float* h,
                                      int slots, int cols) {
    d2_slot_init_kernel<<<slots, 256>>>(e, embed, tail, tld, h, cols);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_mix_rows(const float* taps, const float* probs, const float* base, float* out,
                                     int out_rows, int in_rows, int cols) {
    d2_mix_rows_kernel<<<velox_grid_1d(static_cast<long long>(out_rows) * cols, 256), 256>>>(taps, probs, base, out,
                                                                                           out_rows, in_rows, cols);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_top2(const float* logits, int rows, int clusters, const float* table, int cap, float* out,
                                 int old, int ooff) {
    d2_top2_kernel<<<rows, 1024>>>(logits, clusters, table, cap, out, old, ooff);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_gather_dot(const unsigned char* table, int format, int k, long long scale_off,
                                       const float* ids, int ild, const float* x, int xld, float* out, int old,
                                       int ooff, int rows, int n, float masked) {
    if (format == 2 && k % 4) return VELOX_ERR_UNSUPPORTED;
    const D2Table t{table, format, k, scale_off};
    if (ild == 0) {
        if (rows > 8 || (format == 2 && xld % 4)) return VELOX_ERR_UNSUPPORTED;
        const long long sthreads = static_cast<long long>(n) * VELOX_WARP;
        d2_gather_dot_shared_kernel<<<static_cast<unsigned>((sthreads + 255) / 256), 256>>>(t, ids, x, xld, out, old,
                                                                                         ooff, rows, n, masked);
        return velox_launch_status();
    }
    const long long threads = static_cast<long long>(rows) * n * VELOX_WARP;
    d2_gather_dot_kernel<<<static_cast<unsigned>((threads + 255) / 256), 256>>>(t, ids, ild, x, xld, out, old, ooff,
                                                                               rows, n, masked);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_softmax(float* x, int rows, int cols, float beta) {
    d2_softmax_kernel<<<rows, 1024>>>(x, cols, beta);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_gather_axpy(const unsigned char* table, int format, int k, long long scale_off,
                                        const float* ids, int ild, const float* p, int pld, float* out, int rows,
                                        int n, float min_p) {
    if (k % 256 || k / 256 > 16) return VELOX_ERR_UNSUPPORTED;
    const D2Table t{table, format, k, scale_off};
    if (ild == 0) {
        if (rows > 8 || k / 256 > 8) return VELOX_ERR_UNSUPPORTED;
        d2_gather_axpy_shared_kernel<<<(n + D2_GAS_CHUNK - 1) / D2_GAS_CHUNK, 256>>>(t, ids, p, pld, out, rows, n, k, min_p);
        return velox_launch_status();
    }
    const dim3 grid(rows, (n + D2_GA_CHUNK - 1) / D2_GA_CHUNK);
    d2_gather_axpy_kernel<<<grid, 256>>>(t, ids, ild, p, pld, out, n, k, min_p);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_spine(const float* hn, const float* en, const float* gate_bias, const float* rec_g,
                                  const float* u_prev, float* u, float* u_mod, float* steer_in, int rows) {
    if (rows > 8) return VELOX_ERR_UNSUPPORTED;
    d2_spine_kernel<<<rows, 512>>>(hn, en, gate_bias, rec_g, u_prev, u, u_mod, steer_in);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_cand_topk(const float* logits, int rows, int vocab, float* tv, float* ti, float* cand,
                                      int k) {
    const int tiles = (vocab + 1023) / 1024;
    if (tiles * 8 > 2048 || k > 2048) return VELOX_ERR_UNSUPPORTED;
    d2_tile_top8_kernel<<<rows * tiles, 256>>>(logits, vocab, tv, ti, tiles);
    if (const int e = velox_launch_status()) return e;
    d2_cand_sort_kernel<<<dim3(rows, (tiles * 8 + 255) / 256), 256>>>(tv, ti, tiles * 8, cand, k);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_tail_attn(const float* q, float* kb, float* vb, float* out, int step,
                                      int heads) {
    if (step > 7) return VELOX_ERR_UNSUPPORTED;
    d2_tail_attn_kernel<<<heads, 128>>>(q, kb, vb, out, step, heads);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_tail_prep(const unsigned char* emb, int efmt, long long escale,
                                      const unsigned char* head, int hfmt, long long hscale, const float* meta,
                                      int tok, const float* e_in, const float* u, const float* w_embed,
                                      const float* w_lm, const float* w_innov, const float* w_spine, float* tcat,
                                      float* innov, int dim, int spine, float eps) {
    if (dim > 8 * 256 || spine > 4 * 256) return VELOX_ERR_UNSUPPORTED;
    const D2Table e{emb, efmt, dim, escale}, h{head, hfmt, dim, hscale};
    d2_tail_prep_kernel<<<1, 256>>>(e, h, meta, tok, e_in, u, w_embed, w_lm, w_innov, w_spine, tcat, innov, dim,
                                    spine, eps);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_add_rms(float* acc, const float* base, int bld, int boff, const float* x, const float* w,
                                    float* out, int old, int ooff, int rows, int dim, float eps) {
    if (dim > 8 * 256) return VELOX_ERR_UNSUPPORTED;
    d2_add_rms_kernel<<<rows, 256>>>(acc, base, bld, boff, x, w, out, old, ooff, dim, eps);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_argmax_id(const float* scores, const float* cand, int n, float* out, int ooff, int poff) {
    d2_argmax_id_kernel<<<1, 1024>>>(scores, cand, n, out, ooff, poff);
    return velox_launch_status();
}
