// RTX 5090 QSA (Qwen4-35B-A3B sparse attention) at decode and speculative-verify widths: the index
// scoring and top-k selection (qsa_select) and the sparse attention over an FP8 cache
// (attention_sparse), for 1..16 query rows (attention: 1..31) over long contexts.
//
// Structure after NInfer's RTX 5090 QSA path (Apache-2.0), src/ops/softmax_attention/qsa/:
// indexer/rtx5090/{launch.cu,plan.cpp,radix.cuh,finish.cuh,score_simt.cuh}, indexer/{select.cuh,
// score.cuh,work_map.cuh} (score the pooled keys over many CTAs into an f32 row per query, then one
// CTA per query selects its top blocks with a radix select instead of a serial scan) and
// sparse_gqa/rtx5090/{launch.cu,plan.cpp,split_d.cu,block_union.cu}, sparse_gqa/{kernel.cuh,
// merge.cuh} (split each query's selection over many CTAs, a query-head group per KV row read, and
// merge the splits' softmax partials). Velox's own formats are kept: f32 queries, bf16 pooled keys
// in strided rows of the paged index cache, FP8 E4M3 K/V rows with an f32 row scale (K Hadamard-
// rotated) and the selection contract of qsa_select (selected blocks' members ascending, then the
// tail, then -1). Unlike NInfer's indexer (bf16 query, tensor-core scores) and sparse GQA (bf16/f16
// tensor-core products), every product here is f32 so both ops keep the portable precision:
//
// * qsa_score_verify_kernel computes the same f32 operations in the same order as the portable
//   qsa_score_tiled_kernel (fmaf over the dims in order per head, relu sum over heads in order,
//   divided by sqrtf(dim)), so the scores are bit-identical and qsa_pick_verify_kernel, which
//   implements the portable qsa_pick_kernel's contract (ties to the lower block), selects the same
//   blocks: the selection is bit-identical to the portable path.
// * attention_sparse_verify_kernel is f32 throughout (AttnPrecision::Exact); only the order of the
//   sums differs from the portable kernels. Its NVFP4 instantiation (NV) reads the 144-byte NVFP4
//   rows instead: each value is e2m1(code) * e4m3(group scale), formed exactly (in f16, then f32)
//   as the portable kv_load_lane forms it, and the output is rotated back by H (NVFP4 V rows are
//   Hadamard-rotated) after the normalisation, as the portable kernel does.
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include <mutex>

#include "velox_common.cuh"
#include "velox_kv.cuh"

namespace {

// ---- qsa_select: scoring ----

constexpr int kQsBlocks = 32;    // pooled blocks per CTA (one per lane)
constexpr int kQsLanes = 8;      // token lanes (warps): token t is handled by warp t % 8
constexpr int kQsThreads = kQsBlocks * kQsLanes;
constexpr int kQsMaxTokens = 16;

__device__ __forceinline__ float qsa_bf16(unsigned b) { return __uint_as_float(b << 16); }

// scores[t][b] for the blocks b < (pos0 + t + 1) / ratio of the CTA's kQsBlocks: the pooled rows and
// the queries are staged in shared memory as f32; lane b of warp w owns block b0 + b for tokens
// w, w + 8 (TPT of them).
template <int H, int DIM, int TPT>
__global__ void __launch_bounds__(kQsThreads)
qsa_score_verify_kernel(const float* __restrict__ q, const unsigned short* __restrict__ pooled,
                        float* __restrict__ scores, int tokens, int pos0, int ratio, long long poff,
                        long long pstride, const long long* __restrict__ pp) {
    constexpr int PR = DIM + 4;  // padded row: lanes' float4 reads hit distinct banks
    extern __shared__ float4 qs_smem[];
    float* ps = reinterpret_cast<float*>(qs_smem);  // [kQsBlocks][PR]
    float* qs = ps + kQsBlocks * PR;                 // [tokens][H][DIM]
    if (pp != nullptr) {
        pos0 = static_cast<int>(pp[0]);
        pooled = reinterpret_cast<const unsigned short*>(pp[1]);
    }
    const int nblocks = (pos0 + tokens) / ratio;
    const int b0 = blockIdx.x * kQsBlocks;
    if (b0 >= nblocks) return;
    const int tid = threadIdx.x;
    constexpr int CH = DIM / 8;  // 16-byte chunks of a pooled row
    for (int i = tid; i < kQsBlocks * CH; i += kQsThreads) {
        const int r = i / CH, c = i % CH, b = b0 + r;
        uint4 w = make_uint4(0u, 0u, 0u, 0u);
        if (b < nblocks) w = __ldg(reinterpret_cast<const uint4*>(pooled + poff + static_cast<long long>(b) * pstride) + c);
        float4* dst = reinterpret_cast<float4*>(ps + r * PR + 8 * c);
        dst[0] = make_float4(qsa_bf16(w.x & 0xffffu), qsa_bf16(w.x >> 16), qsa_bf16(w.y & 0xffffu), qsa_bf16(w.y >> 16));
        dst[1] = make_float4(qsa_bf16(w.z & 0xffffu), qsa_bf16(w.z >> 16), qsa_bf16(w.w & 0xffffu), qsa_bf16(w.w >> 16));
    }
    const int nq = tokens * H * DIM / 4;
    for (int i = tid; i < nq; i += kQsThreads) reinterpret_cast<float4*>(qs)[i] = __ldg(reinterpret_cast<const float4*>(q) + i);
    __syncthreads();
    const int lane = tid % kQsBlocks, w = tid / kQsBlocks, b = b0 + lane;
    float acc[TPT][H];
#pragma unroll
    for (int i = 0; i < TPT; ++i)
#pragma unroll
        for (int h = 0; h < H; ++h) acc[i][h] = 0.0f;
    const float* pr = ps + lane * PR;
#pragma unroll 4
    for (int c = 0; c < DIM; c += 4) {
        const float4 p = *reinterpret_cast<const float4*>(pr + c);
#pragma unroll
        for (int i = 0; i < TPT; ++i) {
            const int t = min(w + kQsLanes * i, tokens - 1);  // warp-uniform: the q reads broadcast
#pragma unroll
            for (int h = 0; h < H; ++h) {
                const float4 x = *reinterpret_cast<const float4*>(qs + (t * H + h) * DIM + c);
                acc[i][h] = fmaf(x.x, p.x, acc[i][h]);
                acc[i][h] = fmaf(x.y, p.y, acc[i][h]);
                acc[i][h] = fmaf(x.z, p.z, acc[i][h]);
                acc[i][h] = fmaf(x.w, p.w, acc[i][h]);
            }
        }
    }
    const float norm = sqrtf(static_cast<float>(DIM));
#pragma unroll
    for (int i = 0; i < TPT; ++i) {
        const int t = w + kQsLanes * i;
        if (t >= tokens || b >= (pos0 + t + 1) / ratio) continue;
        float sum = 0.0f;
#pragma unroll
        for (int h = 0; h < H; ++h) sum += fmaxf(acc[i][h], 0.0f);
        scores[static_cast<long long>(t) * nblocks + b] = sum / norm;
    }
}

// ---- qsa_select: selection ----

constexpr int kPkThreads = 1024;
constexpr int kPkWarps = kPkThreads / VELOX_WARP;

// Inclusive scan of v over the block's threads (all must call), through warp shuffles and one
// shared-memory pass over the warp totals; returns the inclusive prefix and the block total.
__device__ __forceinline__ unsigned pk_block_scan(unsigned v, unsigned* warp_tot, unsigned* total) {
    const int lane = threadIdx.x % VELOX_WARP, warp = threadIdx.x / VELOX_WARP;
#pragma unroll
    for (int o = 1; o < VELOX_WARP; o <<= 1) {
        const unsigned u = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += u;
    }
    if (lane == VELOX_WARP - 1) warp_tot[warp] = v;
    __syncthreads();
    if (warp == 0) {
        unsigned x = lane < kPkWarps ? warp_tot[lane] : 0u;
#pragma unroll
        for (int o = 1; o < VELOX_WARP; o <<= 1) {
            const unsigned u = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += u;
        }
        if (lane < kPkWarps) warp_tot[lane] = x;  // inclusive warp prefixes
    }
    __syncthreads();
    const unsigned before = warp > 0 ? warp_tot[warp - 1] : 0u;
    *total = warp_tot[kPkWarps - 1];
    __syncthreads();  // warp_tot is reused by the next call
    return v + before;
}

// One CTA per query, the portable qsa_pick_kernel's contract: the members of the best `top` blocks
// (ties to the lower block) in ascending order, then the tail, then -1 padding. Thread i owns the
// IPT consecutive blocks i * IPT ..; a key is the score's bits + 1 (scores are >= 0, so the bits
// order as unsigned; 0 marks no block). Radix select over 8-bit digits, most significant first, two
// barriers per pass: the histogram (one atomic per warp when its digits agree, as in the leading
// passes, else one per key; the other buffer is cleared for the next pass meanwhile), then warp 0
// finds the boundary digit (8 bins per lane, one warp scan). It stops early once the whole boundary
// bin is taken. Emission: one block-wide scan of (greater, equal) counts per thread.
template <int IPT>
__global__ void __launch_bounds__(kPkThreads)
qsa_pick_verify_kernel(const float* __restrict__ scores, float* __restrict__ sel, int tokens, int pos0, int ratio,
                       int top, int sel_len, const long long* __restrict__ pp) {
    __shared__ unsigned hist[2][256];
    __shared__ unsigned warp_tot[kPkWarps];
    __shared__ unsigned s_digit, s_above, s_count;
    if (pp != nullptr) pos0 = static_cast<int>(pp[0]);
    const int nblocks = (pos0 + tokens) / ratio;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid % VELOX_WARP, warp = tid / VELOX_WARP;
    const int nc = (pos0 + t + 1) / ratio;
    const float* row = scores + static_cast<long long>(t) * nblocks;
    float* out = sel + static_cast<long long>(t) * sel_len;
    const int first = tid * IPT;
    unsigned key[IPT];
#pragma unroll
    for (int j = 0; j < IPT; ++j) key[j] = first + j < nc ? __float_as_uint(row[first + j]) + 1u : 0u;
    const bool all = nc <= top;
    unsigned prefix = 0, mask = 0, need = static_cast<unsigned>(top);
    if (!all) {
        if (tid < 256) hist[0][tid] = 0;
        __syncthreads();
        int buf = 0;
        for (int shift = 24; shift >= 0; shift -= 8, buf ^= 1) {
            unsigned* h = hist[buf];
            if (tid < 256) hist[buf ^ 1][tid] = 0;
#pragma unroll
            for (int j = 0; j < IPT; ++j) {
                const bool in = key[j] != 0u && (key[j] & mask) == prefix;
                const unsigned d = in ? (key[j] >> shift) & 255u : 256u;
                const unsigned d0 = __shfl_sync(0xffffffffu, d, 0);
                if (__all_sync(0xffffffffu, d == d0)) {
                    if (lane == 0 && d0 < 256u) atomicAdd(&h[d0], static_cast<unsigned>(VELOX_WARP));
                } else if (in) {
                    atomicAdd(&h[d], 1u);
                }
            }
            __syncthreads();
            if (warp == 0) {
                // Lane l: digits 255 - 8l down to 248 - 8l. The boundary digit is where the count
                // of keys at or above it first reaches `need`.
                unsigned c[8], sum = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    c[i] = h[255 - 8 * lane - i];
                    sum += c[i];
                }
                unsigned incl = sum;
#pragma unroll
                for (int o = 1; o < VELOX_WARP; o <<= 1) {
                    const unsigned u = __shfl_up_sync(0xffffffffu, incl, o);
                    if (lane >= o) incl += u;
                }
                unsigned acc = incl - sum;
                if (acc < need && need <= incl) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (acc + c[i] >= need) {
                            s_digit = 255u - 8u * lane - i;
                            s_above = acc;
                            s_count = c[i];
                            break;
                        }
                        acc += c[i];
                    }
                }
            }
            __syncthreads();
            prefix |= s_digit << shift;
            mask |= 255u << shift;
            need -= s_above;
            if (s_count == need) break;  // block-uniform: the whole boundary bin is taken
        }
    }
    // Per thread: keys strictly above the boundary (masked) and keys on it.
    unsigned gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < IPT; ++j) {
        if (key[j] == 0u) continue;
        const unsigned m = key[j] & mask;
        if (all || m > prefix)
            ++gt;
        else if (m == prefix)
            ++eq;
    }
    unsigned total;
    const unsigned packed = (gt << 16) | eq;
    const unsigned excl = pk_block_scan(packed, warp_tot, &total) - packed;
    unsigned eq_seen = excl & 0xffffu;
    unsigned o = (excl >> 16) + min(need, eq_seen);
#pragma unroll
    for (int j = 0; j < IPT; ++j) {
        if (key[j] == 0u) continue;
        const unsigned m = key[j] & mask;
        bool take = all || m > prefix;
        if (!take && m == prefix) take = eq_seen++ < need;
        if (take) {
            const int b = first + j;
            for (int i = 0; i < ratio; ++i)
                out[o * ratio + i] = __uint_as_float(static_cast<unsigned>(b * ratio + i));
            ++o;
        }
    }
    // Tail, then padding.
    const int written = (all ? nc : top) * ratio;
    for (int p = nc * ratio + tid; p <= pos0 + t; p += kPkThreads)
        out[written + p - nc * ratio] = __uint_as_float(static_cast<unsigned>(p));
    const int n = written + pos0 + t + 1 - nc * ratio;
    for (int i = n + tid; i < sel_len; i += kPkThreads) out[i] = __uint_as_float(0xffffffffu);
}

template <class K>
void qsa_set_smem(K kernel, int bytes) {
    if (bytes > 48 * 1024) cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}

template <int TPT>
int qsa_score_launch(const float* q, const unsigned short* pooled, float* scratch, int tokens, int pos0, int ratio,
                     long long poff, long long pstride, int grid_blocks, const long long* pp) {
    constexpr int H = 4, DIM = 128;
    constexpr int smem_max = (kQsBlocks * (DIM + 4) + kQsMaxTokens * H * DIM) * 4;
    static std::once_flag once;
    std::call_once(once, [] { qsa_set_smem(qsa_score_verify_kernel<H, DIM, TPT>, smem_max); });
    const int smem = (kQsBlocks * (DIM + 4) + tokens * H * DIM) * 4;
    const int grid = (grid_blocks + kQsBlocks - 1) / kQsBlocks;
    qsa_score_verify_kernel<H, DIM, TPT>
        <<<grid > 0 ? grid : 1, kQsThreads, smem>>>(q, pooled, scratch, tokens, pos0, ratio, poff, pstride, pp);
    return velox_launch_status();
}

// ---- attention_sparse at decode / verify widths over an FP8 cache ----
//
// One thread-block cluster of CS CTAs per (KV head, token); the token's selection is split evenly
// over the cluster's CS * 8 warps. A lane owns 8 consecutive channels of all 8 query heads of the
// KV head (the queries, rotated and scaled, and the output accumulators in registers), so each K/V
// row is read from global memory once (8 bytes per lane, 256 contiguous bytes per warp) and serves
// the whole head group. Keys go in chunks of 8 with every load issued up front and no branch per
// key (an unused slot reads nothing and scores -inf), so the 8 head-score reductions of the chunk
// (lane l ends with head l / 4) overlap; the chunk updates each head's online softmax once, then
// runs the value product. Warps leave their rescaled partials in shared memory and the CTA sums
// them in warp order; CTA rank r then combines heads r * 8 / CS .. of the cluster's CTAs through
// distributed shared memory, in rank order: deterministic.

constexpr int kAvD = 256, kAvG = 8, kAvRow = 272, kAvRowNv = 144;  // FP8 / NVFP4 row bytes
constexpr int kAvWarps = 8, kAvThreads = kAvWarps * VELOX_WARP;
constexpr float kAvLog2e = 1.4426950408889634f;
constexpr int kAvSmem = (kAvWarps + 1) * kAvG * kAvD * 4;  // warp partials + the CTA's output

__device__ __forceinline__ float2 av_e4m3x2(unsigned two) {  // low 16 bits: two E4M3 codes (exact)
    unsigned r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<unsigned short>(two)));
    return __half22float2(*reinterpret_cast<const __half2*>(&r));
}

__device__ __forceinline__ void av_decode8(uint2 w, float (&x)[8]) {
    float2 a = av_e4m3x2(w.x), b = av_e4m3x2(w.x >> 16), c = av_e4m3x2(w.y), d = av_e4m3x2(w.y >> 16);
    x[0] = a.x, x[1] = a.y, x[2] = b.x, x[3] = b.y, x[4] = c.x, x[5] = c.y, x[6] = d.x, x[7] = d.y;
}

// Eight NVFP4 values (four code bytes, element 2i in the low nibble, and their group's E4M3 scale)
// as f32: e2m1 and e4m3 are exact in f16 and so is their product (|x| in [2^-10, 2688]), so x is
// exactly the portable kv_load_lane's e2m1(code) * e4m3(scale).
__device__ __forceinline__ void av_decode8_nv(unsigned codes, unsigned scale, float (&x)[8]) {
    unsigned h[4], s2;
    asm("{\n.reg .b8 b0, b1, b2, b3;\nmov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\ncvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\ncvt.rn.f16x2.e2m1x2 %3, b3;\n}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(codes));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(s2) : "h"(static_cast<unsigned short>(scale * 0x101u)));
    const __half2 sc = *reinterpret_cast<const __half2*>(&s2);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h[i]), sc));
        x[2 * i] = f.x, x[2 * i + 1] = f.y;
    }
}

// Sum over the warp of 8 values per lane; lane l ends with the sum of v[l / 4] (9 shuffles).
__device__ __forceinline__ float av_warp_sums8(float (&v)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool up = lane & 16;
        const float send = up ? v[i] : v[i + 4], keep = up ? v[i + 4] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool up = lane & 8;
        const float send = up ? v[i] : v[i + 2], keep = up ? v[i + 2] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    {
        const bool up = lane & 4;
        const float send = up ? v[0] : v[1], keep = up ? v[1] : v[0];
        v[0] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    }
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 2);
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
    return v[0];
}

struct AvState {
    float qr[kAvG][8], acc[kAvG][8];
    float m, l;  // head lane / 4
};

// KC selection entries list[i .. i + KC) (KC <= 32; entries past `end` are unused slots).
// NV: NVFP4 rows (lane l: code bytes 4l .. 4l + 3, scale byte kAvD / 2 + l / 2; no row scale).
template <int KC, bool NV>
__device__ __forceinline__ void av_chunk(AvState& st, const float* __restrict__ list, int i, int end,
                                         const unsigned char* __restrict__ kb, const unsigned char* __restrict__ vb,
                                         size_t stride, int lane) {
    const int mine = lane < KC && i + lane < end ? static_cast<int>(__float_as_uint(list[i + lane])) : -1;
    int j[KC];
    bool any = false;
#pragma unroll
    for (int c = 0; c < KC; ++c) {
        j[c] = __shfl_sync(0xffffffffu, mine, c);
        any |= j[c] >= 0;
    }
    if (!any) return;  // warp-uniform
    uint2 kr[KC], vr[KC];
    float ks[KC], vs[KC];
#pragma unroll
    for (int c = 0; c < KC; ++c) {
        kr[c] = vr[c] = make_uint2(0u, 0u);
        ks[c] = vs[c] = 0.0f;
        if (j[c] >= 0) {
            const size_t off = static_cast<size_t>(j[c]) * stride;
            if constexpr (NV) {
                kr[c].x = __ldg(reinterpret_cast<const unsigned*>(kb + off + 4 * lane));
                vr[c].x = __ldg(reinterpret_cast<const unsigned*>(vb + off + 4 * lane));
                kr[c].y = __ldg(kb + off + kAvD / 2 + lane / 2);
                vr[c].y = __ldg(vb + off + kAvD / 2 + lane / 2);
            } else {
                kr[c] = __ldg(reinterpret_cast<const uint2*>(kb + off + 8 * lane));
                vr[c] = __ldg(reinterpret_cast<const uint2*>(vb + off + 8 * lane));
                ks[c] = __ldg(reinterpret_cast<const float*>(kb + off + kAvD));
                vs[c] = __ldg(reinterpret_cast<const float*>(vb + off + kAvD));
            }
        }
    }
    float sc[KC], mx = -INFINITY;
#pragma unroll
    for (int c = 0; c < KC; ++c) {
        float kx[8], d[kAvG];
        if constexpr (NV)
            av_decode8_nv(kr[c].x, kr[c].y, kx);
        else
            av_decode8(kr[c], kx);
#pragma unroll
        for (int h = 0; h < kAvG; ++h) {
            float s = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) s = fmaf(st.qr[h][e], kx[e], s);
            d[h] = s;
        }
        float s = av_warp_sums8(d, lane);
        if constexpr (!NV) s *= ks[c];
        sc[c] = j[c] >= 0 ? s : -INFINITY;
        mx = fmaxf(mx, sc[c]);
    }
    const float m_new = fmaxf(st.m, mx);  // finite: the chunk has a key
    const float corr = exp2f(st.m - m_new);
    float p[KC], psum = 0.0f;
#pragma unroll
    for (int c = 0; c < KC; ++c) {
        p[c] = exp2f(sc[c] - m_new);
        psum += p[c];
    }
    st.l = st.l * corr + psum;
    st.m = m_new;
    if (__any_sync(0xffffffffu, corr != 1.0f)) {
#pragma unroll
        for (int h = 0; h < kAvG; ++h) {
            const float ch = __shfl_sync(0xffffffffu, corr, 4 * h);
#pragma unroll
            for (int e = 0; e < 8; ++e) st.acc[h][e] *= ch;
        }
    }
#pragma unroll
    for (int c = 0; c < KC; ++c) {
        float vx[8];
        if constexpr (NV)
            av_decode8_nv(vr[c].x, vr[c].y, vx);
        else
            av_decode8(vr[c], vx);
        const float pv = NV ? p[c] : p[c] * vs[c];
#pragma unroll
        for (int h = 0; h < kAvG; ++h) {
            const float ph = __shfl_sync(0xffffffffu, pv, 4 * h);
#pragma unroll
            for (int e = 0; e < 8; ++e) st.acc[h][e] = fmaf(ph, vx[e], st.acc[h][e]);
        }
    }
}

template <int CS, bool NV>
__global__ void __cluster_dims__(CS, 1, 1) __launch_bounds__(kAvThreads, 1)
attention_sparse_verify_kernel(const float* __restrict__ q, const unsigned char* __restrict__ k,
                               const unsigned char* __restrict__ v, const float* __restrict__ sel, int sel_len,
                               float* __restrict__ out, int heads, int kv_heads, float scale, float norm,
                               const long long* __restrict__ pp) {
    constexpr int HPR = kAvG / CS;  // output heads per rank
    extern __shared__ float4 av_smem4[];
    float* slab = reinterpret_cast<float*>(av_smem4);  // [kAvWarps][kAvG][kAvD]; first the queries
    float* os = slab + kAvWarps * kAvG * kAvD;         // [kAvG][kAvD]
    __shared__ float wm[kAvWarps][kAvG], wl[kAvWarps][kAvG];
    __shared__ float s_m[kAvG], s_l[kAvG];
    if (pp != nullptr) {
        k = reinterpret_cast<const unsigned char*>(pp[0]);
        v = reinterpret_cast<const unsigned char*>(pp[1]);
    }
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = static_cast<int>(cluster.block_rank());
    const int kvh = blockIdx.x / CS, t = blockIdx.y;
    const int tid = threadIdx.x, warp = tid / VELOX_WARP, lane = tid % VELOX_WARP;
    const size_t head0 = static_cast<size_t>(t) * heads + static_cast<size_t>(kvh) * kAvG;
    // Queries of the group, times the softmax scale, rotated as the cache's K, times log2(e).
    for (int h = warp; h < kAvG; h += kAvWarps) {
        float x[kAvD / VELOX_WARP];
#pragma unroll
        for (int p = 0; p < kAvD / VELOX_WARP; ++p) x[p] = q[(head0 + h) * kAvD + lane + p * VELOX_WARP] * scale;
        kv_hadamard<kAvD / VELOX_WARP>(x, lane, norm);
#pragma unroll
        for (int p = 0; p < kAvD / VELOX_WARP; ++p) slab[h * kAvD + lane + p * VELOX_WARP] = x[p] * kAvLog2e;
    }
    __syncthreads();
    AvState st;
#pragma unroll
    for (int h = 0; h < kAvG; ++h) {
        const float4 a = *reinterpret_cast<const float4*>(slab + h * kAvD + 8 * lane);
        const float4 b = *reinterpret_cast<const float4*>(slab + h * kAvD + 8 * lane + 4);
        st.qr[h][0] = a.x, st.qr[h][1] = a.y, st.qr[h][2] = a.z, st.qr[h][3] = a.w;
        st.qr[h][4] = b.x, st.qr[h][5] = b.y, st.qr[h][6] = b.z, st.qr[h][7] = b.w;
#pragma unroll
        for (int e = 0; e < 8; ++e) st.acc[h][e] = 0.0f;
    }
    st.m = -INFINITY;
    st.l = 0.0f;
    // This warp's share of the selection: sel_len / units entries, one more for the first
    // sel_len % units warps.
    const int units = CS * kAvWarps, unit = rank * kAvWarps + warp;
    const int base = sel_len / units, rem = sel_len % units;
    const int i0 = unit * base + min(unit, rem), i1 = i0 + base + (unit < rem ? 1 : 0);
    const float* list = sel + static_cast<size_t>(t) * sel_len;
    constexpr int row = NV ? kAvRowNv : kAvRow;
    const size_t stride = static_cast<size_t>(kv_heads) * row;
    const unsigned char* kb = k + static_cast<size_t>(kvh) * row;
    const unsigned char* vb = v + static_cast<size_t>(kvh) * row;
    int i = i0;
#pragma unroll 1
    for (; i + 8 <= i1; i += 8) av_chunk<8, NV>(st, list, i, i1, kb, vb, stride, lane);
    if (i + 4 <= i1) {
        av_chunk<4, NV>(st, list, i, i1, kb, vb, stride, lane);
        i += 4;
    }
    if (i < i1) av_chunk<4, NV>(st, list, i, i1, kb, vb, stride, lane);
    // Warps -> CTA: a common maximum per head, the rescaled partials, summed in warp order.
    if (lane % 4 == 0) {
        wm[warp][lane / 4] = st.m;
        wl[warp][lane / 4] = st.l;
    }
    __syncthreads();
    float* mine = slab + warp * kAvG * kAvD;
#pragma unroll
    for (int h = 0; h < kAvG; ++h) {
        float mm = -INFINITY;
#pragma unroll
        for (int w = 0; w < kAvWarps; ++w) mm = fmaxf(mm, wm[w][h]);
        const float f = wm[warp][h] == -INFINITY ? 0.0f : exp2f(wm[warp][h] - mm);
        float4* dst = reinterpret_cast<float4*>(mine + h * kAvD + 8 * lane);
        dst[0] = make_float4(f * st.acc[h][0], f * st.acc[h][1], f * st.acc[h][2], f * st.acc[h][3]);
        dst[1] = make_float4(f * st.acc[h][4], f * st.acc[h][5], f * st.acc[h][6], f * st.acc[h][7]);
        if (tid == h) {
            float ll = 0.0f;
            for (int w = 0; w < kAvWarps; ++w)
                if (wm[w][h] != -INFINITY) ll += wl[w][h] * exp2f(wm[w][h] - mm);
            s_m[h] = mm;
            s_l[h] = ll;
        }
    }
    __syncthreads();
    for (int e = tid; e < kAvG * kAvD / 4; e += kAvThreads) {
        float4 s = reinterpret_cast<const float4*>(slab)[e];
#pragma unroll
        for (int w = 1; w < kAvWarps; ++w) {
            const float4 x = reinterpret_cast<const float4*>(slab + w * kAvG * kAvD)[e];
            s = make_float4(s.x + x.x, s.y + x.y, s.z + x.z, s.w + x.w);
        }
        reinterpret_cast<float4*>(os)[e] = s;
    }
    // CTAs -> output: rank r combines its heads over the cluster in rank order.
    cluster.sync();
#pragma unroll
    for (int hh = 0; hh < HPR; ++hh) {
        const int h = rank * HPR + hh;
        float mc[CS], mm = -INFINITY;
#pragma unroll
        for (int c = 0; c < CS; ++c) {
            mc[c] = cluster.map_shared_rank(s_m, c)[h];
            mm = fmaxf(mm, mc[c]);
        }
        float wgt[CS], ll = 0.0f;
#pragma unroll
        for (int c = 0; c < CS; ++c) {
            wgt[c] = mc[c] == -INFINITY ? 0.0f : exp2f(mc[c] - mm);
            ll += wgt[c] * cluster.map_shared_rank(s_l, c)[h];
        }
        const float inv = ll > 0.0f ? 1.0f / ll : 0.0f;
        for (int d = tid; d < kAvD; d += kAvThreads) {
            float o = 0.0f;
#pragma unroll
            for (int c = 0; c < CS; ++c) o += wgt[c] * cluster.map_shared_rank(os, c)[h * kAvD + d];
            if constexpr (NV)
                slab[hh * kAvD + d] = o * inv;  // the warp partials are consumed: os holds their sum
            else
                out[(head0 + h) * kAvD + d] = o * inv;
        }
    }
    if constexpr (NV) {
        // NVFP4 V rows are rotated: the output is H times the normalised accumulator.
        __syncthreads();
        if (warp < HPR) {
            float x[kAvD / VELOX_WARP];
#pragma unroll
            for (int p = 0; p < kAvD / VELOX_WARP; ++p) x[p] = slab[warp * kAvD + lane + p * VELOX_WARP];
            kv_hadamard<kAvD / VELOX_WARP>(x, lane, norm);
            const int h = rank * HPR + warp;
#pragma unroll
            for (int p = 0; p < kAvD / VELOX_WARP; ++p) out[(head0 + h) * kAvD + lane + p * VELOX_WARP] = x[p];
        }
    }
    cluster.sync();  // peers' shared memory stays alive until every rank has read it
}

template <int CS, bool NV>
int attention_sparse_verify_launch(const float* q, const unsigned char* k, const unsigned char* v, const float* sel,
                                   int sel_len, float* out, int tokens, int heads, int kv_heads, float scale,
                                   float norm, const long long* pp) {
    static std::once_flag once;
    std::call_once(once, [] {
        cudaFuncSetAttribute(attention_sparse_verify_kernel<CS, NV>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             kAvSmem);
    });
    attention_sparse_verify_kernel<CS, NV><<<dim3(CS * kv_heads, tokens), kAvThreads, kAvSmem>>>(
        q, k, v, sel, sel_len, out, heads, kv_heads, scale, norm, pp);
    return velox_launch_status();
}

// The cluster size keeps the grid near one wave of one CTA per SM.
template <bool NV>
int attention_sparse_verify_dispatch(const float* q, const unsigned char* k, const unsigned char* v,
                                     const float* sel, int sel_len, float* out, int tokens, int heads, int kv_heads,
                                     float scale, float norm, const long long* pp) {
    static int sms = [] {
        int dev = 0, n = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        return n > 0 ? n : 170;
    }();
    const int pairs = tokens * kv_heads;
    if (pairs * 8 <= sms)
        return attention_sparse_verify_launch<8, NV>(q, k, v, sel, sel_len, out, tokens, heads, kv_heads, scale, norm, pp);
    if (pairs * 4 <= sms)
        return attention_sparse_verify_launch<4, NV>(q, k, v, sel, sel_len, out, tokens, heads, kv_heads, scale, norm, pp);
    return attention_sparse_verify_launch<2, NV>(q, k, v, sel, sel_len, out, tokens, heads, kv_heads, scale, norm, pp);
}

// ---- qsa_pool over bf16 caches ----
//
// The portable qsa_pool_kernel<BF16 = true> operation for operation, except that each pair's
// frequency theta^(-j/half) (an f64 pow, the bulk of the portable kernel's time at verify widths:
// FP64 runs at 1/64 rate) comes from a table filled by the same pow call, so the pooled keys are
// bit-identical.

constexpr int kPoolMaxHalf = 512;
__device__ double g_qsa_pool_freq[kPoolMaxHalf];

__global__ void qsa_pool_freq_kernel(float theta, int half) {
    for (int j = threadIdx.x; j < half; j += blockDim.x)
        g_qsa_pool_freq[j] = pow(static_cast<double>(theta), -static_cast<double>(j) / static_cast<double>(half));
}

__global__ void qsa_pool_bf16_kernel(const unsigned short* __restrict__ raw, const float* __restrict__ w,
                                     const float* __restrict__ positions, unsigned short* __restrict__ pooled,
                                     int block0, int ratio, int dim, int rotary, float eps, long long raw_off,
                                     long long raw_stride, long long pooled_off, long long pooled_stride,
                                     long long pos_delta, int axes, int blocks, const long long* __restrict__ pp) {
    __shared__ float scratch[VELOX_WARP];
    extern __shared__ float v[];
    if (pp != nullptr) {
        block0 = static_cast<int>(pp[0]);
        raw = reinterpret_cast<const unsigned short*>(pp[1]);
        pooled = reinterpret_cast<unsigned short*>(pp[2]);
        pos_delta = pp[3];
        positions = reinterpret_cast<const float*>(pp[4]);
        blocks = static_cast<int>(pp[5]);
    }
    const int c = threadIdx.x, half = rotary / 2;
    for (int i = blockIdx.x; i < blocks; i += gridDim.x) {
        const int b = block0 + i;
        float x = 0.0f;
        if (c < dim) {
            const float inv_ratio = 1.0f / static_cast<float>(ratio);
            for (int j = 0; j < ratio; ++j) {
                const long long at = raw_off + (static_cast<long long>(b) * ratio + j) * raw_stride + c;
                x = __fadd_rn(x, __fmul_rn(qsa_bf16(raw[at]), inv_ratio));
            }
            x = qsa_bf16(velox_bf16_bits(x));
        }
        const float ss = velox_block_sum(c < dim ? x * x : 0.0f, scratch);
        const float inv = rsqrtf(ss * (1.0f / static_cast<float>(dim)) + eps);
        if (c < dim) v[c] = __fmul_rn(__fmul_rn(x, inv), w[c]);
        __syncthreads();
        if (c < dim) {
            float out = v[c];
            if (c < rotary) {
                const int j = c < half ? c : c - half;
                const long long pos = positions != nullptr
                                          ? static_cast<int>(__float_as_uint(positions[(j % axes) * blocks + i]))
                                          : static_cast<long long>(b) * ratio + pos_delta;
                const double phase = static_cast<double>(pos) * g_qsa_pool_freq[j];
                float sn, cs;
                if (phase <= 2147483647.0) {
                    const double inv_two_pi = 0.15915494309189533577, two_pi = 6.2831853071795864769;
                    const float reduced = static_cast<float>(phase - nearbyint(phase * inv_two_pi) * two_pi);
                    __sincosf(reduced, &sn, &cs);
                } else {
                    double sd, cd;
                    sincos(phase, &sd, &cd);
                    sn = static_cast<float>(sd);
                    cs = static_cast<float>(cd);
                }
                out = c < half ? __fsub_rn(__fmul_rn(v[c], cs), __fmul_rn(v[c + half], sn))
                               : __fadd_rn(__fmul_rn(v[c], cs), __fmul_rn(v[c - half], sn));
            }
            pooled[pooled_off + static_cast<long long>(b) * pooled_stride + c] = velox_bf16_bits(out);
        }
        __syncthreads();
    }
}

}  // namespace

// qsa_pool over bf16 caches (dim <= 1024, rotary / 2 <= 512); the arguments of
// velox_portable_qsa_pool. `capturing`: the call is recorded into a graph, which (if the frequency
// table is not filled for this theta yet) records the fill too without counting it as done.
extern "C" int velox_5090_qsa_pool(const void* raw, const float* w, const float* positions, void* pooled, int block0,
                                   int blocks, int ratio, int dim, int rotary, float theta, float eps,
                                   long long raw_off, long long raw_stride, long long pooled_off,
                                   long long pooled_stride, int bf16, long long pos_delta, int axes,
                                   const long long* params, int capturing) {
    if (!bf16 || dim < 1 || dim > 1024 || rotary < 0 || rotary > dim || rotary / 2 > kPoolMaxHalf || axes < 1)
        return VELOX_ERR_UNSUPPORTED;
    if (blocks <= 0 && params == nullptr) return 0;
    static std::mutex mu;
    static float filled_theta = 0.0f;
    static int filled_half = -1;
    const int half = rotary / 2;
    if (half > 0) {
        std::lock_guard<std::mutex> lock(mu);
        if (half != filled_half || theta != filled_theta) {
            qsa_pool_freq_kernel<<<1, 256>>>(theta, half);
            if (const int e = velox_launch_status()) return e;
            if (!capturing) filled_theta = theta, filled_half = half;
        }
    }
    const int grid = blocks > 0 ? blocks : 1;
    const int threads = (dim + VELOX_WARP - 1) / VELOX_WARP * VELOX_WARP;
    qsa_pool_bf16_kernel<<<grid, threads, dim * sizeof(float)>>>(
        static_cast<const unsigned short*>(raw), w, positions, static_cast<unsigned short*>(pooled), block0, ratio,
        dim, rotary, eps, raw_off, raw_stride, pooled_off, pooled_stride, pos_delta, axes, blocks, params);
    return velox_launch_status();
}

// qsa_select for 1..16 queries, 4 index heads of 128 channels over a bf16 pooled cache whose rows
// start 16-byte aligned (poff, pstride multiples of 8), at most 32768 blocks (grid_blocks bounds
// the blocks of every replay of a recording). params: null, or device [pos0, pooled] staged by a
// graph step. VELOX_ERR_UNSUPPORTED otherwise (the caller checks the same conditions first).
extern "C" int velox_5090_qsa_select(const float* q, const void* pooled, float* sel, float* scratch, int tokens,
                                     int heads, int dim, int pos0, int ratio, int budget, long long poff,
                                     long long pstride, int bf16, int grid_blocks, const long long* params) {
    if (tokens < 1 || tokens > kQsMaxTokens || heads != 4 || dim != 128 || !bf16 || ratio < 1 || budget < ratio ||
        poff % 8 != 0 || pstride % 8 != 0 || reinterpret_cast<uintptr_t>(pooled) % 16 != 0 || grid_blocks < 0 ||
        grid_blocks > 32 * kPkThreads)
        return VELOX_ERR_UNSUPPORTED;
    const auto* pk = static_cast<const unsigned short*>(pooled);
    const int e = tokens <= kQsLanes
                      ? qsa_score_launch<1>(q, pk, scratch, tokens, pos0, ratio, poff, pstride, grid_blocks, params)
                      : qsa_score_launch<2>(q, pk, scratch, tokens, pos0, ratio, poff, pstride, grid_blocks, params);
    if (e) return e;
    const int sel_len = budget + ratio - 1, top = budget / ratio;
#define VELOX_QSA_PICK(N)                                                                                      \
    qsa_pick_verify_kernel<N><<<tokens, kPkThreads>>>(scratch, sel, tokens, pos0, ratio, top, sel_len, params); \
    break
    switch ((grid_blocks + kPkThreads - 1) / kPkThreads) {
        case 0:
        case 1: VELOX_QSA_PICK(1);
        case 2: VELOX_QSA_PICK(2);
        case 3:
        case 4: VELOX_QSA_PICK(4);
        case 5:
        case 6:
        case 7:
        case 8: VELOX_QSA_PICK(8);
        case 9:
        case 10:
        case 11:
        case 12:
        case 13:
        case 14:
        case 15:
        case 16: VELOX_QSA_PICK(16);
        default: VELOX_QSA_PICK(32);
    }
#undef VELOX_QSA_PICK
    return velox_launch_status();
}

// attention_sparse over an FP8 cache for head_dim 256, heads == 8 * kv_heads and 1..31 tokens,
// f32 throughout. pp, when not null, holds the staged cache pointers (graph steps). The cluster
// size keeps the grid near one wave of one CTA per SM.
extern "C" int velox_5090_attention_sparse_verify_fp8(const float* q, const unsigned char* k, const unsigned char* v,
                                                      const float* sel, int sel_len, float* out, int tokens,
                                                      int heads, int kv_heads, int head_dim, float scale, float norm,
                                                      const long long* pp) {
    if (head_dim != kAvD || kv_heads < 1 || heads != kAvG * kv_heads || tokens < 1 || tokens > 31 || sel_len < 1 ||
        kv_row_bytes(VELOX_KV_FP8, head_dim) != kAvRow)
        return VELOX_ERR_UNSUPPORTED;
    return attention_sparse_verify_dispatch<false>(q, k, v, sel, sel_len, out, tokens, heads, kv_heads, scale, norm,
                                                   pp);
}

// The same over an NVFP4 cache (K and V rows Hadamard-rotated, E4M3 scale per 16 values),
// AttnPrecision::Exact.
extern "C" int velox_5090_attention_sparse_verify_nvfp4(const float* q, const unsigned char* k,
                                                        const unsigned char* v, const float* sel, int sel_len,
                                                        float* out, int tokens, int heads, int kv_heads, int head_dim,
                                                        float scale, float norm, const long long* pp) {
    if (head_dim != kAvD || kv_heads < 1 || heads != kAvG * kv_heads || tokens < 1 || tokens > 31 || sel_len < 1 ||
        kv_row_bytes(VELOX_KV_NVFP4, head_dim) != kAvRowNv)
        return VELOX_ERR_UNSUPPORTED;
    return attention_sparse_verify_dispatch<true>(q, k, v, sel, sel_len, out, tokens, heads, kv_heads, scale, norm,
                                                  pp);
}

// ---- kv_store into an NVFP4 cache, head_dim 256 ----
//
// The portable kv_store_kernel's NVFP4 encoding operation for operation (so the bytes match
// velox_core::kv::encode_row), but one warp per row instead of one per (K, V) pair and two warps per
// CTA, one CTA per (token, KV head): at verify widths (16 rows) the portable grid ran two CTAs whose
// warps encoded K and then V, two Hadamard transforms and 16 group scales in series.
namespace {
constexpr int kKsD = 256, kKsPer = kKsD / VELOX_WARP, kKsRow = 144;

__global__ void __launch_bounds__(2 * VELOX_WARP)
kv_store_nvfp4_kernel(const float* __restrict__ k, const float* __restrict__ v, unsigned char* __restrict__ kc,
                      unsigned char* __restrict__ vc, int kv_heads, long long pos0, float norm,
                      const long long* __restrict__ pp) {
    if (pp != nullptr) {  // staged by a graph step: [pos0, k_cache, v_cache]
        pos0 = pp[0];
        kc = reinterpret_cast<unsigned char*>(pp[1]);
        vc = reinterpret_cast<unsigned char*>(pp[2]);
    }
    const int unit = blockIdx.x;  // token * kv_heads + kv_head
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const float* src = (warp == 0 ? k : v) + static_cast<size_t>(unit) * kKsD;
    unsigned char* dst = (warp == 0 ? kc : vc) + (static_cast<size_t>(pos0) * kv_heads + unit) * kKsRow;
    float x[kKsPer];
#pragma unroll
    for (int p = 0; p < kKsPer; ++p) x[p] = src[lane + p * VELOX_WARP];
    kv_hadamard<kKsPer>(x, lane, norm);  // NVFP4 rotates K and V
    // Register p holds groups 2p (lanes 0..15) and 2p + 1 (lanes 16..31).
#pragma unroll
    for (int p = 0; p < kKsPer; ++p) {
        float amax = fabsf(x[p]);
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        unsigned sc = 0, code = 0;
        if (amax > 0.0f) {
            sc = kv_f32_to_e4m3(fminf(448.0f, fmaxf(0x1p-9f, __fdiv_rn(amax, 6.0f))));
            code = kv_f32_to_e2m1(__fdiv_rn(x[p], kv_e4m3_to_f32(sc)));
        }
        const unsigned hi = __shfl_down_sync(0xffffffffu, code, 1);
        const int i = lane + p * VELOX_WARP;
        if ((lane & 1) == 0) dst[i >> 1] = static_cast<unsigned char>(code | (hi << 4));
        if ((lane & 15) == 0) dst[kKsD / 2 + (i >> 4)] = static_cast<unsigned char>(sc);
    }
}
}  // namespace

// kv_store into NVFP4 caches for head_dim 256 (the arguments of velox_portable_kv_store);
// VELOX_ERR_UNSUPPORTED otherwise.
extern "C" int velox_5090_kv_store_nvfp4(const float* k, const float* v, unsigned char* kc, unsigned char* vc,
                                         int tokens, int kv_heads, int head_dim, long long pos0, float norm,
                                         const long long* pp) {
    if (head_dim != kKsD || kv_heads < 1 || tokens < 0 || kv_row_bytes(VELOX_KV_NVFP4, head_dim) != kKsRow)
        return VELOX_ERR_UNSUPPORTED;
    const long long units = static_cast<long long>(tokens) * kv_heads;
    if (units == 0) return 0;
    if (units > 0x7fffffffLL) return VELOX_ERR_UNSUPPORTED;
    kv_store_nvfp4_kernel<<<static_cast<unsigned>(units), 2 * VELOX_WARP>>>(k, v, kc, vc, kv_heads, pos0, norm, pp);
    return velox_launch_status();
}
