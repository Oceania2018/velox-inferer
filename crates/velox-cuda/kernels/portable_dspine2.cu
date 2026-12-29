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
                                      float* __restrict__ ao, int heads, int kv_heads, int hd, float scale) {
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

// ---- fused passes: one block of 256 threads per row, D2_PER columns a thread ----
constexpr int D2_PER = 8;

// out[c] = v rsqrt(mean(v^2) + eps) w[c] for the row's columns `v`.
__device__ __forceinline__ void d2_norm_row(const float (&v)[D2_PER], const float* w, float* o, int dim, float eps,
                                            float* scratch) {
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < D2_PER; ++j) ss += v[j] * v[j];
    const float inv = rsqrtf(velox_block_sum(ss, scratch) / static_cast<float>(dim) + eps);
#pragma unroll
    for (int j = 0; j < D2_PER; ++j) {
        const int c = threadIdx.x + j * blockDim.x;
        if (c < dim) o[c] = v[j] * inv * w[c];
    }
}

// h += conv2(x (+ a0) (+ a1)) (+ hadd), out = rms(h) w, and for the first `n2` rows out2 = rms(h) w2.
__global__ void d2_conv_residual_kernel(const float* __restrict__ x, const float* __restrict__ a0,
                                        const float* __restrict__ a1, const float* __restrict__ k, int kld, int off0,
                                        int off1, const float* __restrict__ base, int b0, int b1,
                                        float* __restrict__ h, const float* __restrict__ hadd,
                                        const float* __restrict__ w, float* __restrict__ out,
                                        const float* __restrict__ w2, float* __restrict__ out2, int n2, int dim,
                                        float eps) {
    __shared__ float scratch[VELOX_WARP];
    const int s = blockIdx.x;
    const float* kr = k + static_cast<long long>(s) * kld;
    float* hr = h + static_cast<long long>(s) * dim;
    auto val = [&](int r, int c) -> float {
        const long long at = static_cast<long long>(r) * dim + c;
        float y = x[at];
        if (a0) y += a0[at];
        if (a1) y += a1[at];
        return y;
    };
    float v[D2_PER], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < D2_PER; ++j) {
        const int c = threadIdx.x + j * blockDim.x, g = c / 16;
        v[j] = 0.0f;
        if (c >= dim) continue;
        float y = (base[b0 + c] + kr[off0 + g]) * val(s, c);
        if (s > 0) y += (base[b1 + c] + kr[off1 + g]) * val(s - 1, c);
        if (hadd) y += hadd[c];
        v[j] = hr[c] + y;
        hr[c] = v[j];
        ss += v[j] * v[j];
    }
    const float inv = rsqrtf(velox_block_sum(ss, scratch) / static_cast<float>(dim) + eps);
#pragma unroll
    for (int j = 0; j < D2_PER; ++j) {
        const int c = threadIdx.x + j * blockDim.x;
        if (c >= dim) continue;
        out[static_cast<long long>(s) * dim + c] = v[j] * inv * w[c];
        if (s < n2) out2[static_cast<long long>(s) * dim + c] = v[j] * inv * w2[c];
    }
}

// h += rms(h) scale delta, out = rms(h) w.
__global__ void d2_write_norm_kernel(float* __restrict__ h, const float* __restrict__ delta, float scale,
                                     const float* __restrict__ w, float* __restrict__ out, int dim, float eps) {
    __shared__ float scratch[VELOX_WARP];
    float* hr = h + static_cast<long long>(blockIdx.x) * dim;
    const float* dr = delta + static_cast<long long>(blockIdx.x) * dim;
    float v[D2_PER], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < D2_PER; ++j) {
        const int c = threadIdx.x + j * blockDim.x;
        v[j] = c < dim ? hr[c] : 0.0f;
        ss += v[j] * v[j];
    }
    const float rms = sqrtf(fmaxf(velox_block_sum(ss, scratch) / static_cast<float>(dim), 1e-30f));
    __syncthreads();
#pragma unroll
    for (int j = 0; j < D2_PER; ++j) {
        const int c = threadIdx.x + j * blockDim.x;
        if (c >= dim) continue;
        v[j] += rms * scale * dr[c];
        hr[c] = v[j];
    }
    d2_norm_row(v, w, out + static_cast<long long>(blockIdx.x) * dim, dim, eps, scratch);
}

// The bridge's soft tokens: one block of 256 threads per output row. Row 0 is `first`; row r is
// Σ p_i table[i] over the 16 best of logits row r - 1, p = softmax(beta logits) over those.
__global__ void d2_soft_tokens_kernel(const float* __restrict__ logits, int n, float beta,
                                      const unsigned short* __restrict__ table, const float* __restrict__ first,
                                      const float* __restrict__ w, float* __restrict__ out, int dim, float eps) {
    constexpr int M = 16, WARPS = 8;
    __shared__ float wv[WARPS * M];
    __shared__ int wi[WARPS * M];
    __shared__ float p[M];
    __shared__ int id[M];
    __shared__ float scratch[VELOX_WARP];
    const int r = blockIdx.x, warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    float v[D2_PER];
    if (r == 0) {
#pragma unroll
        for (int j = 0; j < D2_PER; ++j) {
            const int c = threadIdx.x + j * blockDim.x;
            v[j] = c < dim ? first[c] : 0.0f;
        }
        d2_norm_row(v, w, out, dim, eps, scratch);
        return;
    }
    const float* lr = logits + static_cast<long long>(r - 1) * n;
    // The k-th pick of a warp is its best value after the (k - 1)-th in (value, index) order, so
    // nothing has to be marked as taken.
    float pv = INFINITY;
    int pi = -1;
    for (int m = 0; m < M; ++m) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int c = threadIdx.x; c < n; c += blockDim.x) {
            const float x = lr[c];
            if (d2_before(pv, pi, x, c) && d2_before(x, c, bv, bi)) bv = x, bi = c;
        }
        d2_warp_best(bv, bi);
        pv = bv;
        pi = bi;
        if (lane == 0) wv[warp * M + m] = bv, wi[warp * M + m] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float qv = INFINITY, top = 0.0f, sum = 0.0f;
        int qi = -1;
        for (int m = 0; m < M; ++m) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            for (int c = lane; c < WARPS * M; c += VELOX_WARP)
                if (d2_before(qv, qi, wv[c], wi[c]) && d2_before(wv[c], wi[c], bv, bi)) bv = wv[c], bi = wi[c];
            d2_warp_best(bv, bi);
            qv = bv;
            qi = bi;
            if (m == 0) top = bv;
            const float e = bi < n ? expf(beta * (bv - top)) : 0.0f;
            sum += e;
            if (lane == 0) p[m] = e, id[m] = bi < n ? bi : 0;
        }
        __syncwarp();
        if (lane < M) p[lane] /= sum;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < D2_PER; ++j) v[j] = 0.0f;
    for (int m = 0; m < M; ++m) {
        const unsigned short* t = table + static_cast<long long>(id[m]) * dim;
        const float pm = p[m];
#pragma unroll
        for (int j = 0; j < D2_PER; ++j) {
            const int c = threadIdx.x + j * blockDim.x;
            if (c < dim) v[j] += pm * __uint_as_float(static_cast<unsigned>(t[c]) << 16);
        }
    }
    d2_norm_row(v, w, out + static_cast<long long>(r) * dim, dim, eps, scratch);
}

// The bridge's causal attention (8 heads x 64, ALiBi): one block of 512 threads per row i.
// q: [rows, 512]; kv: [rows, 1024] (k | v).
__global__ void d2_spine_kernel(const float* __restrict__ q, const float* __restrict__ kv, float* __restrict__ u) {
    constexpr int R = 512, HD = 64;
    __shared__ float part[R / VELOX_WARP][8];
    const int i = blockIdx.x, tid = threadIdx.x, h = tid / HD, warp = tid / VELOX_WARP;
    const float qi = q[i * R + tid];
    for (int j = 0; j <= i; ++j) {
        const float x = velox_warp_sum(qi * kv[j * 2 * R + tid]);
        if (tid % VELOX_WARP == 0) part[warp][j] = x;
    }
    __syncthreads();
    const float slope = -0.25f * exp2f(static_cast<float>(h) / 7.0f);
    float sc[8], mx = -INFINITY;
    for (int j = 0; j <= i; ++j) {
        sc[j] = (part[2 * h][j] + part[2 * h + 1][j]) * 0.125f + slope * static_cast<float>(i - j);
        mx = fmaxf(mx, sc[j]);
    }
    float l = 0.0f, agg = 0.0f;
    for (int j = 0; j <= i; ++j) {
        const float e = expf(sc[j] - mx);
        l += e;
        agg += e * kv[j * 2 * R + R + tid];
    }
    u[i * R + tid] = agg / l;
}

// out = [rms(hn) w_h, rms(embed[meta[tok]]) w_embed].
__global__ void d2_tail_prep_kernel(D2Table emb, const float* __restrict__ meta, int tok,
                                    const float* __restrict__ hn, const float* __restrict__ w_h,
                                    const float* __restrict__ w_embed, float* __restrict__ out, int dim, float eps) {
    __shared__ float scratch[VELOX_WARP];
    const int id = d2_bits(meta[tok]);
    const float es = d2_row_scale(emb, id);
    float a[D2_PER], e[D2_PER];
#pragma unroll
    for (int j = 0; j < D2_PER; ++j) {
        const int c = threadIdx.x + j * blockDim.x;
        a[j] = c < dim ? hn[c] : 0.0f;
        e[j] = c < dim ? d2_at(emb, id, c) * es : 0.0f;
    }
    d2_norm_row(a, w_h, out, dim, eps, scratch);
    __syncthreads();
    d2_norm_row(e, w_embed, out + dim, dim, eps, scratch);
}

struct D2Rows5 {
    float* p[5];
};

__global__ void d2_context_rows_kernel(const float* __restrict__ taps, const float* __restrict__ probs,
                                       const float* __restrict__ base, const float* __restrict__ w, D2Rows5 out,
                                       int in_rows, int dim, float eps) {
    __shared__ float scratch[VELOX_WARP];
    const int l = blockIdx.x;
    float v[D2_PER];
#pragma unroll
    for (int j = 0; j < D2_PER; ++j) {
        const int c = threadIdx.x + j * blockDim.x;
        v[j] = 0.0f;
        if (c >= dim) continue;
        v[j] = base[c];
        for (int t = 0; t < in_rows; ++t) v[j] += probs[l * in_rows + t] * taps[static_cast<long long>(t) * dim + c];
    }
    d2_norm_row(v, w, out.p[l], dim, eps, scratch);
}

__global__ void d2_entry_rows_kernel(const float* __restrict__ e, const float* __restrict__ delta,
                                     const float* __restrict__ embed, const float* __restrict__ tail, int tld,
                                     const float* __restrict__ add, const float* __restrict__ w,
                                     float* __restrict__ h, float* __restrict__ out, int dim, float eps) {
    __shared__ float scratch[VELOX_WARP];
    const int r = blockIdx.x;
    const long long j0 = r - 1;
    float v[D2_PER], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < D2_PER; ++j) {
        const int c = threadIdx.x + j * blockDim.x;
        v[j] = c < dim ? e[c] : 0.0f;
        ss += v[j] * v[j];
    }
    const float rms = sqrtf(fmaxf(velox_block_sum(ss, scratch) / static_cast<float>(dim), 1e-6f));
    __syncthreads();
    float* hr = h + static_cast<long long>(r) * dim;
#pragma unroll
    for (int j = 0; j < D2_PER; ++j) {
        const int c = threadIdx.x + j * blockDim.x;
        if (c >= dim) continue;
        v[j] = r == 0 ? v[j] + delta[c] : rms * (embed[j0 * dim + c] + tail[j0 * tld + j0 * dim + c]);
        v[j] += add[c];
        hr[c] = v[j];
    }
    d2_norm_row(v, w, out + static_cast<long long>(r) * dim, dim, eps, scratch);
}

// One block of `hd` threads per (row, head).
__global__ void d2_head_gate_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                    const float* __restrict__ gate, int gld, int goff, float* __restrict__ out,
                                    int heads, int hd, float eps) {
    __shared__ float scratch[VELOX_WARP];
    const int row = blockIdx.x / heads, head = blockIdx.x % heads, d = threadIdx.x;
    const long long at = (static_cast<long long>(row) * heads + head) * hd + d;
    const float v = x[at];
    const float inv = rsqrtf(velox_block_sum(v * v, scratch) / static_cast<float>(hd) + eps);
    out[at] = v * inv * w[d] / (1.0f + expf(-gate[static_cast<long long>(row) * gld + goff + head * hd + d]));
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
                                        const float* sink, float* ao, int rows, int heads, int kv_heads, int hd,
                                        float scale) {
    if (rows > 8 || hd % VELOX_WARP || hd > 1024) return VELOX_ERR_UNSUPPORTED;
    d2_qsa_combine_kernel<<<rows * heads, hd>>>(q, kn, v, vld, graw, gld, goff, gstride, o_pre, lse_pre, sink, ao,
                                                heads, kv_heads, hd, scale);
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

VELOX_API int velox_dspine2_rms_rows(const float* x, int xld, int xoff, const float* w, float* out, int old, int ooff,
                                     int rows, int dim, float eps) {
    d2_rms_rows_kernel<<<rows, 256>>>(x, xld, xoff, w, out, old, ooff, dim, eps);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_gather_dot(const unsigned char* table, int format, int k, long long scale_off,
                                       const float* ids, int ild, const float* x, int xld, float* out, int old,
                                       int ooff, int rows, int n, float masked) {
    if (format == 2 && k % 4) return VELOX_ERR_UNSUPPORTED;
    const D2Table t{table, format, k, scale_off};
    const long long threads = static_cast<long long>(rows) * n * VELOX_WARP;
    d2_gather_dot_kernel<<<static_cast<unsigned>((threads + 255) / 256), 256>>>(t, ids, ild, x, xld, out, old, ooff,
                                                                               rows, n, masked);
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

VELOX_API int velox_dspine2_argmax_id(const float* scores, const float* cand, int n, float* out, int ooff, int poff) {
    d2_argmax_id_kernel<<<1, 1024>>>(scores, cand, n, out, ooff, poff);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_context_rows(const float* taps, const float* probs, const float* base, const float* w,
                                         float* const* out, int in_rows, int dim, float eps) {
    if (dim > D2_PER * 256) return VELOX_ERR_UNSUPPORTED;
    D2Rows5 o;
    for (int l = 0; l < 5; ++l) o.p[l] = out[l];
    d2_context_rows_kernel<<<5, 256>>>(taps, probs, base, w, o, in_rows, dim, eps);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_entry_rows(const float* e, const float* delta, const float* embed, const float* tail,
                                       int tld, const float* add, const float* w, float* h, float* out, int slots,
                                       int dim, float eps) {
    if (dim > D2_PER * 256) return VELOX_ERR_UNSUPPORTED;
    d2_entry_rows_kernel<<<slots + 1, 256>>>(e, delta, embed, tail, tld, add, w, h, out, dim, eps);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_head_gate(const float* x, const float* w, const float* gate, int gld, int goff,
                                      float* out, int rows, int heads, int hd, float eps) {
    if (hd > 1024 || hd % VELOX_WARP) return VELOX_ERR_UNSUPPORTED;
    d2_head_gate_kernel<<<rows * heads, hd>>>(x, w, gate, gld, goff, out, heads, hd, eps);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_conv_residual(const float* x, const float* a0, const float* a1, const float* k, int kld,
                                          int off0, int off1, const float* base, int b0, int b1, float* h,
                                          const float* hadd, const float* w, float* out, const float* w2, float* out2,
                                          int rows2, int rows, int dim, float eps) {
    if (dim > D2_PER * 256) return VELOX_ERR_UNSUPPORTED;
    d2_conv_residual_kernel<<<rows, 256>>>(x, a0, a1, k, kld, off0, off1, base, b0, b1, h, hadd, w, out, w2, out2,
                                           rows2, dim, eps);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_soft_tokens(const float* logits, int n, float beta, const float* table, const float* first,
                                        const float* w, float* out, int rows, int dim, float eps) {
    if (dim > D2_PER * 256 || n < 16) return VELOX_ERR_UNSUPPORTED;
    d2_soft_tokens_kernel<<<rows, 256>>>(logits, n, beta, reinterpret_cast<const unsigned short*>(table), first, w,
                                         out, dim, eps);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_spine(const float* q, const float* kv, float* u, int rows) {
    if (rows > 8) return VELOX_ERR_UNSUPPORTED;
    d2_spine_kernel<<<rows, 512>>>(q, kv, u);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_write_norm(float* h, const float* delta, float scale, const float* w, float* out, int rows,
                                       int dim, float eps) {
    if (dim > D2_PER * 256) return VELOX_ERR_UNSUPPORTED;
    d2_write_norm_kernel<<<rows, 256>>>(h, delta, scale, w, out, dim, eps);
    return velox_launch_status();
}

VELOX_API int velox_dspine2_tail_prep(const unsigned char* emb, int efmt, long long escale, const float* meta, int tok,
                                      const float* hn, const float* w_h, const float* w_embed, float* out, int dim,
                                      float eps) {
    if (dim > D2_PER * 256) return VELOX_ERR_UNSUPPORTED;
    d2_tail_prep_kernel<<<1, 256>>>(D2Table{emb, efmt, dim, escale}, meta, tok, hn, w_h, w_embed, out, dim, eps);
    return velox_launch_status();
}
