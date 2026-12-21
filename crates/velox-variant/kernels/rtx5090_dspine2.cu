// RTX 5090: the DSpine2 drafter's tail walk (velox_core::dspine2::Dsp2Op::TailWalk) in one launch.
//
// The walk is 7 dependent steps of single-row work (six NVFP4 GEMVs, norms, a 16-head attention
// over the steps so far, a 1024-candidate head scoring and an argmax): about 15 launches a step on
// the per-op path, each too small to fill the GPU, so the step costs launches, not bandwidth. Here
// a persistent grid of TW_BLOCKS blocks walks every step, meeting at a grid barrier between the
// phases that need a whole vector (8 a step). Vectors every block needs whole (norm inputs, the
// attention, the argmax) are recomputed by each block from the previous phase's output instead of
// paying a barrier; the GEMVs split their rows over all warps of the grid. The tail's matrices
// (about 24 MB) stay in L2 after the first step.
//
// Math is the per-op path's: f32 activations, NVFP4 decoded exactly as the portable GEMV does
// (E2M1 pairs times 2^-14, block scales times 2^14, the global divisor last), f32 sums (in another
// order, so values differ in the last bits). Ties in the argmax go to the lower candidate index.
//
// The barrier needs every block resident at once. TW_BLOCKS blocks of 512 threads with at most 64
// registers and ~36 KB shared memory fit 2 a SM, so even 4 lanes drafting at once (4 x 64 blocks)
// stay below the 340 slots of 170 SMs while other kernels come and go.
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#include "velox_common.cuh"

namespace {

constexpr int TW_BLOCKS = 64;
constexpr int TW_THREADS = 512;
constexpr int TW_WARPS = TW_THREADS / VELOX_WARP;
constexpr int TW_DIM = 2048;
constexpr int TW_SPINE = 512;
constexpr int TW_IDN = 384;
constexpr int TW_INTER = 2048;
constexpr int TW_QKV = 3 * TW_DIM;
constexpr int TW_CAND = 1024;
constexpr int TW_HEADS = 16;
constexpr int TW_HD = 128;
constexpr int TW_MAX_STEPS = 8;
// The widest GEMV input (gate_up's [h | embed | head]), padded 4 floats a 32-value chunk so the
// float4 reads of 8 lanes at a 36-float stride hit distinct banks.
constexpr int TW_XS = TW_QKV / 32 * 36;
// Scratch layout (floats): barrier (count, generation), then the phases' outputs.
constexpr int OFF_IDN = 32;
constexpr int OFF_IDU = OFF_IDN + TW_IDN;
constexpr int OFF_ACT = OFF_IDU + TW_DIM;
constexpr int OFF_TDN = OFF_ACT + TW_INTER;
constexpr int OFF_QKV = OFF_TDN + TW_DIM;
constexpr int OFF_TPFX = OFF_QKV + TW_QKV;
constexpr int OFF_SCORES = OFF_TPFX + TW_DIM;
// The step token's embedding and head rows (row scales applied): read once by the grid, since
// the embedding usually lives in system RAM and 64 blocks reading it byte by byte over PCIe cost
// milliseconds.
constexpr int OFF_EROW = OFF_SCORES + TW_CAND;
constexpr int OFF_HROW = OFF_EROW + TW_DIM;
constexpr int TW_SCRATCH = OFF_HROW + TW_DIM;
static_assert(TW_SCRATCH <= 24 * 1024, "velox_core::dspine2::TAIL_WALK_SCRATCH");
static_assert(TW_WARPS == TW_HEADS, "a warp per tail attention head");
static_assert(TW_SPINE == TW_THREADS, "a thread per spine value");

struct TwMat {
    const uint8_t* base;
    long long n, k, row_begin;
};

// format 0 f32, 1 bf16, 2 fp8_e4m3fn_row_bf16 (bf16 row multipliers at scale_off bytes).
struct TwTable {
    const uint8_t* base;
    int format;
    long long scale_off;
};

struct TwArgs {
    TwTable emb, head;
    float* meta;
    int tok, conf;
    const float *e_in, *u, *hn, *cand;
    const float *w_embed, *w_lm, *w_innov, *w_spine, *w_h, *w_pfx;
    TwMat innov_down, innov_up, gate_up, down, qkv, o;
    float *kb, *vb, *g;
    int steps;
    float eps;
};

__device__ __forceinline__ int xs_at(int i) { return i + (i >> 5) * 4; }

__device__ __forceinline__ float tw_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ long long tw_align256(long long v) { return (v + 255) / 256 * 256; }

__device__ __forceinline__ long long tw_scale_offset(long long n, long long g, long long k) {
    const long long k_tiles = k / 64;
    const long long row_tile = n / 128, row_inner = n % 128, scale_tile = g / 4, scale_lane = g % 4;
    return (row_tile * k_tiles + scale_tile) * 512 + (row_inner % 32) * 16 + (row_inner / 32) * 4 + scale_lane;
}

__device__ __forceinline__ float tw_e4m3_bits(uint32_t word, int byte) {
    const uint32_t b = (word >> (8 * byte)) & 0xffu;
    return __uint_as_float(((b & 0x80u) << 24) | ((b & 0x7fu) << 20)) * 0x1p120f;
}

__device__ __forceinline__ float2 tw_e2m1x2(uint32_t t) {
    const uint32_t h = ((t & 0x7u) << 9) | ((t & 0x8u) << 12) | ((t & 0x70u) << 21) | ((t & 0x80u) << 24);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

// The vocabulary tables' E4M3 (d2_e4m3 of the portable kernels).
__device__ __forceinline__ float tw_e4m3(unsigned b) {
    const unsigned e = (b >> 3) & 15u, m = b & 7u;
    const float v = e == 0 ? static_cast<float>(m) * 0x1p-9f : __uint_as_float(((e + 120u) << 23) | (m << 20));
    return (b & 0x80u) ? -v : v;
}

__device__ __forceinline__ float tw_row_scale(const TwTable& t, long long row) {
    if (t.format != 2) return 1.0f;
    const unsigned short s = reinterpret_cast<const unsigned short*>(t.base + t.scale_off)[row];
    return __uint_as_float(static_cast<unsigned>(s) << 16);
}

__device__ __forceinline__ float tw_at(const TwTable& t, long long row, int c) {
    switch (t.format) {
        case 0: return reinterpret_cast<const float*>(t.base)[row * TW_DIM + c];
        case 1: return __uint_as_float(static_cast<unsigned>(reinterpret_cast<const unsigned short*>(t.base)[row * TW_DIM + c]) << 16);
        default: return tw_e4m3(t.base[row * TW_DIM + c]);
    }
}

// Values another block wrote in this launch: through L2 (L1 is not coherent).
__device__ __forceinline__ float ld_cg(const float* p) { return __ldcg(p); }

// Every block of the grid meets here; writes before it are visible to every block after it.
__device__ __forceinline__ void tw_sync(unsigned* bar) {
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned* gen = bar + 1;
        const unsigned g = *gen;
        __threadfence();
        if (atomicAdd(bar, 1u) == gridDim.x - 1) {
            atomicExch(bar, 0u);
            __threadfence();
            atomicAdd(bar + 1, 1u);
        } else {
            unsigned now;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(bar + 1) : "memory");
            } while (now == g);
        }
        __threadfence();
    }
    __syncthreads();
}

#ifndef TW_R
#define TW_R 2
#endif
// Rows rows[0..R) of NVFP4 `w` times the padded shared vector xs (k values), each summed over the
// warp (every lane gets them), before the matrix's global divisor. The R rows' loads of a step are
// issued together, so a lane keeps R x 16 bytes in flight.
template <int R>
__device__ __forceinline__ void tw_dot(const TwMat& w, const int* rows, const float* xs, int lane, float* out) {
    const long long k = w.k;
    const uint8_t* sp = w.base + tw_align256(w.n * k / 2);
    const uint8_t* rp[R];
    const uint8_t* sb[R];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const long long pr = w.row_begin + rows[r];
        rp[r] = w.base + pr * (k / 2);
        sb[r] = sp + tw_scale_offset(pr, 0, k);
        acc[r] = 0.0f;
    }
    for (int c = lane; c < k / 32; c += VELOX_WARP) {
        uint4 wv[R];
        uint32_t s2[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wv[r] = __ldg(reinterpret_cast<const uint4*>(rp[r] + static_cast<long long>(c) * 16));
            s2[r] = *reinterpret_cast<const uint16_t*>(sb[r] + (c >> 1) * 512 + (c & 1) * 2);
        }
        const float4* xp = reinterpret_cast<const float4*>(xs + c * 36);
        float s0[R], s1[R];
#pragma unroll
        for (int r = 0; r < R; ++r) s0[r] = s1[r] = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float4 x4 = xp[q];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t word = q < 2 ? wv[r].x : q < 4 ? wv[r].y : q < 6 ? wv[r].z : wv[r].w;
                const float2 a = tw_e2m1x2(word >> (16 * (q % 2)));
                const float2 b = tw_e2m1x2(word >> (16 * (q % 2) + 8));
                const float s = a.x * x4.x + a.y * x4.y + b.x * x4.z + b.y * x4.w;
                if (q < 4) s0[r] += s;
                else s1[r] += s;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
            acc[r] += s0[r] * (tw_e4m3_bits(s2[r], 0) * 16384.0f) + s1[r] * (tw_e4m3_bits(s2[r], 1) * 16384.0f);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) out[r] = velox_warp_sum(acc[r]);
}

__device__ __forceinline__ float tw_post(const TwMat& w) {
    return 1.0f / *reinterpret_cast<const float*>(w.base + tw_align256(w.n * w.k / 2) + w.n * w.k / 16);
}

// y[r] = act(row r . xs * post) for r < rows, rows split over the warps of the grid in groups of
// TW_R (a group's missing rows repeat its first).
template <int ACT>  // 0 none, 1 silu
__device__ __forceinline__ void tw_gemv(const TwMat& w, int rows, const float* xs, float* y) {
    const int lane = threadIdx.x % VELOX_WARP;
    const int gw = blockIdx.x * TW_WARPS + threadIdx.x / VELOX_WARP, nw = gridDim.x * TW_WARPS;
    const float post = tw_post(w);
    for (int r0 = gw * TW_R; r0 < rows; r0 += nw * TW_R) {
        int rr[TW_R];
#pragma unroll
        for (int r = 0; r < TW_R; ++r) rr[r] = r0 + r < rows ? r0 + r : r0;
        float s[TW_R];
        tw_dot<TW_R>(w, rr, xs, lane, s);
#pragma unroll
        for (int r = 0; r < TW_R; ++r) {
            float v = s[r] * post;
            if (ACT == 1) v = v * tw_sigmoid(v);
            if (lane == 0 && r0 + r < rows) y[r0 + r] = v;
        }
    }
}

// xs[i] = src[i] for i < n (another block's output).
__device__ __forceinline__ void tw_load(float* xs, const float* src, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) xs[xs_at(i)] = ld_cg(src + i);
    __syncthreads();
}

__global__ void __launch_bounds__(TW_THREADS, 2) tw_kernel(TwArgs a) {
    __shared__ __align__(16) float xs[TW_XS];
    __shared__ __align__(16) float thb[TW_DIM];
    __shared__ float scratch[VELOX_WARP];
    __shared__ float bv_s[TW_WARPS];
    __shared__ int bi_s[TW_WARPS];
    __shared__ int tok_s;
    __shared__ float top_s;
    float* g = a.g;
    unsigned* bar = reinterpret_cast<unsigned*>(g);
    const int tid = threadIdx.x, lane = tid % VELOX_WARP, warp = tid / VELOX_WARP;
    const float eps = a.eps;

    for (int st = 0; st <= a.steps; ++st) {
        // ---- this step's token: the anchor, or the previous step's pick (every block finds it) ----
        if (st == 0) {
            if (tid == 0) tok_s = __float_as_int(a.meta[a.tok]);
            __syncthreads();
        } else {
            const float* scores = g + OFF_SCORES;
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            for (int c = tid; c < TW_CAND; c += blockDim.x) {
                const float x = ld_cg(scores + c);
                if (x > bv || (x == bv && c < bi)) bv = x, bi = c;
            }
            for (int o = VELOX_WARP / 2; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
            }
            if (lane == 0) bv_s[warp] = bv, bi_s[warp] = bi;
            __syncthreads();
            if (tid == 0) {
                float v = bv_s[0];
                int ix = bi_s[0];
                for (int w = 1; w < TW_WARPS; ++w)
                    if (bv_s[w] > v || (bv_s[w] == v && bi_s[w] < ix)) v = bv_s[w], ix = bi_s[w];
                int id = ix < TW_CAND ? __float_as_int(a.cand[(st - 1) * TW_CAND + ix]) : 0;
                if (id < 0) id = 0;
                tok_s = id;
                top_s = v;
            }
            __syncthreads();
            if (blockIdx.x == 0) {
                const float m = top_s;
                float z = 0.0f;
                if (m > -INFINITY)
                    for (int c = tid; c < TW_CAND; c += blockDim.x) z += expf(ld_cg(scores + c) - m);
                z = velox_block_sum(z, scratch);
                if (tid == 0) {
                    a.meta[a.tok + st] = __int_as_float(tok_s);
                    a.meta[a.conf + st - 1] = z > 0.0f ? 1.0f / z : 0.0f;
                }
            }
        }
        if (st == a.steps) break;
        const int t = tok_s;
        {
            const float es = tw_row_scale(a.emb, t), hs = tw_row_scale(a.head, t);
            for (int c = blockIdx.x * blockDim.x + tid; c < TW_DIM; c += gridDim.x * blockDim.x) {
                g[OFF_EROW + c] = tw_at(a.emb, t, c) * es;
                g[OFF_HROW + c] = tw_at(a.head, t, c) * hs;
            }
        }
        tw_sync(bar);

        // ---- P1: innov = [rms(embed[t] - e_in) w_innov, rms(u) w_spine]; idn = silu(innov_down innov) ----
        {
            float dv[TW_DIM / TW_THREADS], sd = 0.0f;
#pragma unroll
            for (int j = 0; j < TW_DIM / TW_THREADS; ++j) {
                const int c = tid + j * TW_THREADS;
                dv[j] = ld_cg(g + OFF_EROW + c) - a.e_in[st * TW_DIM + c];
                sd += dv[j] * dv[j];
            }
            const float uv = a.u[st * TW_SPINE + tid];
            const float id_ = rsqrtf(velox_block_sum(sd, scratch) / static_cast<float>(TW_DIM) + eps);
            const float iu = rsqrtf(velox_block_sum(uv * uv, scratch) / static_cast<float>(TW_SPINE) + eps);
#pragma unroll
            for (int j = 0; j < TW_DIM / TW_THREADS; ++j) {
                const int c = tid + j * TW_THREADS;
                xs[xs_at(c)] = dv[j] * id_ * a.w_innov[c];
            }
            xs[xs_at(TW_DIM + tid)] = uv * iu * a.w_spine[tid];
            __syncthreads();
            tw_gemv<1>(a.innov_down, TW_IDN, xs, g + OFF_IDN);
        }
        tw_sync(bar);

        // ---- P2: idu = innov_up idn ----
        tw_load(xs, g + OFF_IDN, TW_IDN);
        tw_gemv<0>(a.innov_up, TW_DIM, xs, g + OFF_IDU);
        tw_sync(bar);

        // ---- P3: thb = hn + idu; act = swiglu(gate_up [rms(thb) w_h, rms(embed[t]) w_embed, rms(head[t]) w_lm]) ----
        {
            constexpr int PER = TW_DIM / TW_THREADS;
            float hv[PER], ev[PER], wv[PER], sh = 0.0f, se = 0.0f, sw = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int c = tid + j * TW_THREADS;
                hv[j] = a.hn[st * TW_DIM + c] + ld_cg(g + OFF_IDU + c);
                ev[j] = ld_cg(g + OFF_EROW + c);
                wv[j] = ld_cg(g + OFF_HROW + c);
                sh += hv[j] * hv[j];
                se += ev[j] * ev[j];
                sw += wv[j] * wv[j];
            }
            const float ih = rsqrtf(velox_block_sum(sh, scratch) / static_cast<float>(TW_DIM) + eps);
            const float ie = rsqrtf(velox_block_sum(se, scratch) / static_cast<float>(TW_DIM) + eps);
            const float iw = rsqrtf(velox_block_sum(sw, scratch) / static_cast<float>(TW_DIM) + eps);
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int c = tid + j * TW_THREADS;
                thb[c] = hv[j];
                xs[xs_at(c)] = hv[j] * ih * a.w_h[c];
                xs[xs_at(TW_DIM + c)] = ev[j] * ie * a.w_embed[c];
                xs[xs_at(2 * TW_DIM + c)] = wv[j] * iw * a.w_lm[c];
            }
            __syncthreads();
            const int gw = blockIdx.x * TW_WARPS + warp, nw = gridDim.x * TW_WARPS;
            const float post = tw_post(a.gate_up);
            // TW_R / 2 gate rows and their up rows together.
            constexpr int P = TW_R / 2;
            for (int r0 = gw * P; r0 < TW_INTER; r0 += nw * P) {
                int rr[TW_R];
#pragma unroll
                for (int r = 0; r < P; ++r) {
                    const int row = r0 + r < TW_INTER ? r0 + r : r0;
                    rr[r] = row;
                    rr[P + r] = TW_INTER + row;
                }
                float sv[TW_R];
                tw_dot<TW_R>(a.gate_up, rr, xs, lane, sv);
#pragma unroll
                for (int r = 0; r < P; ++r) {
                    const float gs = sv[r] * post, us = sv[P + r] * post;
                    if (lane == 0 && r0 + r < TW_INTER) g[OFF_ACT + r0 + r] = gs / (1.0f + expf(-gs)) * us;
                }
            }
        }
        tw_sync(bar);

        // ---- P4: tdn = down act ----
        tw_load(xs, g + OFF_ACT, TW_INTER);
        tw_gemv<0>(a.down, TW_DIM, xs, g + OFF_TDN);
        tw_sync(bar);

        // ---- P5: thb += tdn; qkv = qkv rms(thb) w_pfx ----
        {
            constexpr int PER = TW_DIM / TW_THREADS;
            float hv[PER], sh = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int c = tid + j * TW_THREADS;
                hv[j] = thb[c] + ld_cg(g + OFF_TDN + c);
                sh += hv[j] * hv[j];
            }
            const float ih = rsqrtf(velox_block_sum(sh, scratch) / static_cast<float>(TW_DIM) + eps);
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int c = tid + j * TW_THREADS;
                thb[c] = hv[j];
                xs[xs_at(c)] = hv[j] * ih * a.w_pfx[c];
            }
            __syncthreads();
            tw_gemv<0>(a.qkv, TW_QKV, xs, g + OFF_QKV);
        }
        tw_sync(bar);

        // ---- P6: attention of this step over steps 0..st (warp = head, ALiBi); tpfx = o attn ----
        {
            const int h = warp;  // TW_WARPS == TW_HEADS
            const float* qkv = g + OFF_QKV;
            const int d0 = h * TW_HD + lane * 4;
            float q[4], kc[4], vc[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                q[i] = ld_cg(qkv + d0 + i);
                kc[i] = ld_cg(qkv + TW_DIM + d0 + i);
                vc[i] = ld_cg(qkv + 2 * TW_DIM + d0 + i);
            }
            const float slope = -0.25f * exp2f(static_cast<float>(h) / 15.0f);
            float sc[TW_MAX_STEPS];
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < TW_MAX_STEPS; ++j) {
                if (j > st) break;
                float p = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) p += q[i] * (j == st ? kc[i] : ld_cg(a.kb + j * TW_DIM + d0 + i));
                sc[j] = velox_warp_sum(p) * rsqrtf(static_cast<float>(TW_HD)) + slope * static_cast<float>(st - j);
                mx = fmaxf(mx, sc[j]);
            }
            float l = 0.0f, o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < TW_MAX_STEPS; ++j) {
                if (j > st) break;
                const float p = expf(sc[j] - mx);
                l += p;
#pragma unroll
                for (int i = 0; i < 4; ++i) o[i] += p * (j == st ? vc[i] : ld_cg(a.vb + j * TW_DIM + d0 + i));
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) xs[xs_at(d0 + i)] = o[i] / l;
            if (blockIdx.x == 0) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    a.kb[st * TW_DIM + d0 + i] = kc[i];
                    a.vb[st * TW_DIM + d0 + i] = vc[i];
                }
            }
            __syncthreads();
            tw_gemv<0>(a.o, TW_DIM, xs, g + OFF_TPFX);
        }
        tw_sync(bar);

        // ---- P7: thb += tpfx; scores[i] = head[cand[i]] . thb ----
        {
            for (int c = tid; c < TW_DIM; c += blockDim.x) thb[c] += ld_cg(g + OFF_TPFX + c);
            __syncthreads();
            const int gw = blockIdx.x * TW_WARPS + warp, nw = gridDim.x * TW_WARPS;
            for (int i = gw; i < TW_CAND; i += nw) {
                const int id = __float_as_int(a.cand[st * TW_CAND + i]);
                float acc = 0.0f;
                if (id >= 0) {
                    if (a.head.format == 2) {
                        const uchar4* row = reinterpret_cast<const uchar4*>(a.head.base + static_cast<long long>(id) * TW_DIM);
                        for (int c = lane; c < TW_DIM / 4; c += VELOX_WARP) {
                            const uchar4 w = __ldg(row + c);
                            const float4 x = reinterpret_cast<const float4*>(thb)[c];
                            acc += tw_e4m3(w.x) * x.x + tw_e4m3(w.y) * x.y + tw_e4m3(w.z) * x.z + tw_e4m3(w.w) * x.w;
                        }
                    } else {
                        for (int c = lane; c < TW_DIM; c += VELOX_WARP) acc += tw_at(a.head, id, c) * thb[c];
                    }
                    acc = velox_warp_sum(acc) * tw_row_scale(a.head, id);
                }
                if (lane == 0) g[OFF_SCORES + i] = id >= 0 ? acc : -INFINITY;
            }
        }
        tw_sync(bar);
    }
}

}  // namespace

// Mirrors velox-variant's VeloxTailWalk (repr(C)).
struct VeloxTailWalk {
    TwArgs a;
};

VELOX_API int velox_5090_dsp2_tail_walk(const VeloxTailWalk* p) {
    if (p->a.steps < 1 || p->a.steps > TW_MAX_STEPS) return VELOX_ERR_UNSUPPORTED;
    tw_kernel<<<TW_BLOCKS, TW_THREADS>>>(p->a);
    return velox_launch_status();
}
