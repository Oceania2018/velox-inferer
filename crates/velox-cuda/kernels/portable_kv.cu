// Portable kernels for quantized KV caches: `kv_store` (encode K/V rows) and causal attention that
// reads packed rows directly. Formats and their exact encoding are specified in
// velox-core/src/kv.rs; the writers here are bit-exact with `kv::encode_row`.
//
// Row layout (one (position, kv_head) row, rows contiguous, row stride kv_row_bytes, padded to 16
// bytes for the packed formats):
//   bf16  : head_dim bf16 words
//   fp8   : head_dim E4M3 codes, f32 scale (an f16 value); K rows Hadamard-rotated
//   nvfp4 : head_dim/2 E2M1 code bytes (even element in the low nibble), head_dim/16 E4M3 scales;
//           K and V rows Hadamard-rotated
// Element d of a row lives in lane d % 32, register d / 32 (the attention kernels' layout), so the
// warp-wide Hadamard transform needs no shared memory. Attention rotates the query instead of the
// keys ((Hq).k' = q.(Hk')) and the accumulated output instead of every value row.
#include <math.h>

#include <cuda_fp16.h>

#include "velox_common.cuh"

#include "velox_kv.cuh"

namespace {

// ---- kv_store ----

// Encodes one row (`src`, head_dim values) into `dst`. One warp per row.
template <int FMT, int PER>
__device__ __forceinline__ void kv_store_row(const float* __restrict__ src, unsigned char* __restrict__ dst, int d,
                                             int lane, float norm, bool rotate) {
    float x[PER];
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int i = lane + p * VELOX_WARP;
        x[p] = i < d ? src[i] : 0.0f;
    }
    if (rotate) kv_hadamard<PER>(x, lane, norm);  // warp-uniform
    if (FMT == VELOX_KV_F32) {
        float* w = reinterpret_cast<float*>(dst);
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int i = lane + p * VELOX_WARP;
            if (i < d) w[i] = x[p];
        }
    } else if (FMT == VELOX_KV_BF16) {
        unsigned short* w = reinterpret_cast<unsigned short*>(dst);
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int i = lane + p * VELOX_WARP;
            if (i < d) w[i] = kv_f32_to_bf16(x[p]);
        }
    } else if (FMT == VELOX_KV_FP8) {
        // d == 32 * PER (checked on the host).
        float amax = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) amax = fmaxf(amax, fabsf(x[p]));
        amax = velox_warp_max(amax);
        float scale = 0.0f, inv = 0.0f;
        if (amax > 0.0f) {
            scale = kv_round_f16(fminf(65504.0f, fmaxf(0x1p-24f, __fdiv_rn(amax, 448.0f))));
            inv = __fdiv_rn(1.0f, scale);
        }
#pragma unroll
        for (int p = 0; p < PER; ++p)
            dst[lane + p * VELOX_WARP] =
                inv == 0.0f ? 0 : static_cast<unsigned char>(kv_f32_to_e4m3(__fmul_rn(x[p], inv)));
        if (lane == 0) *reinterpret_cast<float*>(dst + d) = scale;
    } else {
        // NVFP4: register p holds groups 2p (lanes 0..15) and 2p+1 (lanes 16..31).
#pragma unroll
        for (int p = 0; p < PER; ++p) {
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
            if ((lane & 15) == 0) dst[d / 2 + (i >> 4)] = static_cast<unsigned char>(sc);
        }
    }
}

constexpr int kStoreWarps = 8;

template <int FMT, int PER>
__global__ void __launch_bounds__(kStoreWarps* VELOX_WARP)
    kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, unsigned char* __restrict__ kc,
                    unsigned char* __restrict__ vc, int units, int kv_heads, int head_dim, long long pos0, float norm,
                    const long long* __restrict__ pp) {
    if (pp != nullptr) {  // staged by a graph step: [pos0, k_cache, v_cache]
        pos0 = pp[0];
        kc = reinterpret_cast<unsigned char*>(pp[1]);
        vc = reinterpret_cast<unsigned char*>(pp[2]);
    }
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const int unit = blockIdx.x * kStoreWarps + warp;  // token * kv_heads + kv_head
    if (unit >= units) return;                         // warp-uniform
    const size_t src = static_cast<size_t>(unit) * head_dim;
    const size_t row = static_cast<size_t>(pos0) * kv_heads + unit;
    const size_t rb = static_cast<size_t>(kv_row_bytes(FMT, head_dim));
    kv_store_row<FMT, PER>(k + src, kc + row * rb, head_dim, lane, norm, KvRot<FMT>::k);
    kv_store_row<FMT, PER>(v + src, vc + row * rb, head_dim, lane, norm, KvRot<FMT>::v);
}

template <int FMT>
int kv_store_launch(const float* k, const float* v, unsigned char* kc, unsigned char* vc, int tokens, int kv_heads,
                    int head_dim, long long pos0, float norm, const long long* pp) {
    const int units = tokens * kv_heads;
    const unsigned grid = static_cast<unsigned>((units + kStoreWarps - 1) / kStoreWarps);
    const dim3 block(kStoreWarps * VELOX_WARP);
    if (head_dim <= 32)
        kv_store_kernel<FMT, 1><<<grid, block>>>(k, v, kc, vc, units, kv_heads, head_dim, pos0, norm, pp);
    else if (head_dim <= 64)
        kv_store_kernel<FMT, 2><<<grid, block>>>(k, v, kc, vc, units, kv_heads, head_dim, pos0, norm, pp);
    else if (head_dim <= 128)
        kv_store_kernel<FMT, 4><<<grid, block>>>(k, v, kc, vc, units, kv_heads, head_dim, pos0, norm, pp);
    else
        kv_store_kernel<FMT, 8><<<grid, block>>>(k, v, kc, vc, units, kv_heads, head_dim, pos0, norm, pp);
    return velox_launch_status();
}


// Elements of one 16-byte code chunk, per format.
template <int FMT>
struct KvChunk {
    static constexpr int elems = FMT == VELOX_KV_F32 ? 4 : FMT == VELOX_KV_BF16 ? 8 : FMT == VELOX_KV_FP8 ? 16 : 32;
};

// Scale bits chunk `c` of a row needs (fp8: the row's f32 scale; nvfp4: its two E4M3 group scales).
template <int FMT>
__device__ __forceinline__ unsigned kv_chunk_scale(const unsigned char* __restrict__ row, int d, int c) {
    if (FMT == VELOX_KV_FP8) return *reinterpret_cast<const unsigned*>(row + d);
    if (FMT == VELOX_KV_NVFP4) return *reinterpret_cast<const unsigned short*>(row + d / 2 + 2 * c);
    return 0;
}

// Two E4M3 codes (low 16 bits of x) as f32 values times 2^-8: the code bits placed into f16
// exponent/mantissa fields (subnormals included), then converted. Finite codes only.
__device__ __forceinline__ float2 kv_e4m3x2_f16_scaled(unsigned x) {
    const unsigned h = ((x & 0x7fu) << 7) | ((x & 0x80u) << 8) | ((x & 0x7f00u) << 15) | ((x & 0x8000u) << 16);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

// Two E2M1 codes (low 8 bits of x) as f32 values times 2^-14, as above.
__device__ __forceinline__ float2 kv_e2m1x2_f16_scaled(unsigned x) {
    const unsigned h = ((x & 7u) << 9) | ((x & 8u) << 12) | ((x & 0x70u) << 21) | ((x & 0x80u) << 24);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

// Dequantizes one chunk (16 code bytes `w`, scale bits `sc`) into dst[0 .. elems] (16-byte aligned).
// Products of a code and its scale are exact in f32, so this equals the reference decode.
template <int FMT>
__device__ __forceinline__ void kv_dequant_chunk(uint4 w, unsigned sc, float* __restrict__ dst) {
    float4* o = reinterpret_cast<float4*>(dst);
    const unsigned u[4] = {w.x, w.y, w.z, w.w};
    if (FMT == VELOX_KV_F32) {
        o[0] = make_float4(__uint_as_float(u[0]), __uint_as_float(u[1]), __uint_as_float(u[2]), __uint_as_float(u[3]));
    } else if (FMT == VELOX_KV_BF16) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
            o[j] = make_float4(__uint_as_float(u[2 * j] << 16), __uint_as_float(u[2 * j] & 0xffff0000u),
                               __uint_as_float(u[2 * j + 1] << 16), __uint_as_float(u[2 * j + 1] & 0xffff0000u));
    } else if (FMT == VELOX_KV_FP8) {
        const float s = __uint_as_float(sc) * 256.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 a = kv_e4m3x2_f16_scaled(u[j]), b = kv_e4m3x2_f16_scaled(u[j] >> 16);
            o[j] = make_float4(a.x * s, a.y * s, b.x * s, b.y * s);
        }
    } else {
        // Words 0-1: group 0 (elements 0..15); words 2-3: group 1.
        const float s0 = kv_e4m3_to_f32(sc & 0xffu) * 16384.0f, s1 = kv_e4m3_to_f32((sc >> 8) & 0xffu) * 16384.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float s = j < 2 ? s0 : s1;
            const float2 a = kv_e2m1x2_f16_scaled(u[j]), b = kv_e2m1x2_f16_scaled(u[j] >> 8),
                         c = kv_e2m1x2_f16_scaled(u[j] >> 16), d = kv_e2m1x2_f16_scaled(u[j] >> 24);
            o[2 * j] = make_float4(a.x * s, a.y * s, b.x * s, b.y * s);
            o[2 * j + 1] = make_float4(c.x * s, c.y * s, d.x * s, d.y * s);
        }
    }
}

// Sums x[0..8] over the warp and scatters the result: lane l returns the total of x[l & 7].
__device__ __forceinline__ float kv_reduce8(const float (&x)[8], int lane) {
    const unsigned full = 0xffffffffu;
    float a[4], c[2];
    const bool b2 = lane & 4, b1 = lane & 2, b0 = lane & 1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float send = b2 ? x[i] : x[i + 4];
        a[i] = (b2 ? x[i + 4] : x[i]) + __shfl_xor_sync(full, send, 4);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float send = b1 ? a[i] : a[i + 2];
        c[i] = (b1 ? a[i + 2] : a[i]) + __shfl_xor_sync(full, send, 2);
    }
    float s = (b0 ? c[1] : c[0]) + __shfl_xor_sync(full, b0 ? c[0] : c[1], 1);
    s += __shfl_xor_sync(full, s, 8);
    s += __shfl_xor_sync(full, s, 16);
    return s;
}

// ---- attention ----

// Grow-only scratch for split partials (engine work is serialized).
float* kvq_scratch(size_t floats) {
    static VeloxScratch s;
    return static_cast<float*>(s.get(floats * sizeof(float)));
}

// Merges split partials; with ROT the merged row is un-rotated (H applied) before it is written.
template <int PER, bool ROT>
__global__ void kvq_combine_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_ml,
                                   float* __restrict__ out, int heads, int head_dim, int splits, float norm) {
    const int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const size_t base = (static_cast<size_t>(t) * heads + h) * splits;
    float gm = -INFINITY;
    for (int sp = 0; sp < splits; ++sp)
        if (part_ml[2 * (base + sp) + 1] > 0.0f) gm = fmaxf(gm, part_ml[2 * (base + sp)]);
    float acc[PER], gl = 0.0f;
#pragma unroll
    for (int p = 0; p < PER; ++p) acc[p] = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
        const float l = part_ml[2 * (base + sp) + 1];
        if (l <= 0.0f) continue;  // a split past the causal limit saw no keys
        const float w = expf(part_ml[2 * (base + sp)] - gm);
        gl += l * w;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            if (d < head_dim) acc[p] += part_acc[(base + sp) * head_dim + d] * w;
        }
    }
#pragma unroll
    for (int p = 0; p < PER; ++p) acc[p] /= gl;
    if (ROT) kv_hadamard<PER>(acc, lane, norm);
    const size_t o_off = (static_cast<size_t>(t) * heads + h) * head_dim;
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        if (d < head_dim) out[o_off + d] = acc[p];
    }
}

// Query row `qp` (head_dim values) scaled, rotated when the keys are.
template <int FMT, int PER>
__device__ __forceinline__ void kvq_load_query(const float* __restrict__ qp, bool valid, int d, int lane, float scale,
                                               float norm, float (&qr)[PER]) {
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int i = lane + p * VELOX_WARP;
        qr[p] = valid && i < d ? qp[i] * scale : 0.0f;
    }
    if (KvRot<FMT>::k) kv_hadamard<PER>(qr, lane, norm);
}

// One warp per (token, head, split): online softmax over its keys, rows dequantized in registers.
template <int FMT, int PER>
__global__ void kvq_partial_kernel(const float* __restrict__ q, const unsigned char* __restrict__ k,
                                   const unsigned char* __restrict__ v, float* __restrict__ part_acc,
                                   float* __restrict__ part_ml, int heads, int kv_heads, int head_dim, int pos0,
                                   float scale, int splits, int split_keys, float norm) {
    const int h = blockIdx.x, t = blockIdx.y, sp = blockIdx.z, lane = threadIdx.x;
    const int kvh = h / (heads / kv_heads);
    const size_t rb = static_cast<size_t>(kv_row_bytes(FMT, head_dim));
    const int visible = pos0 + t + 1;
    const int j0 = sp * split_keys, j1 = min(j0 + split_keys, visible);
    float qr[PER], acc[PER];
    kvq_load_query<FMT, PER>(q + (static_cast<size_t>(t) * heads + h) * head_dim, true, head_dim, lane, scale, norm,
                             qr);
#pragma unroll
    for (int p = 0; p < PER; ++p) acc[p] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    for (int j = j0; j < j1; ++j) {
        const size_t row = (static_cast<size_t>(j) * kv_heads + kvh) * rb;
        float kx[PER], vx[PER];
        kv_load_lane<FMT, PER>(k + row, head_dim, lane, kx);
        kv_load_lane<FMT, PER>(v + row, head_dim, lane, vx);
        float s = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) s += qr[p] * kx[p];
        s = velox_warp_sum(s);
        const float m_new = fmaxf(m, s);
        const float corr = expf(m - m_new), pj = expf(s - m_new);
        l = l * corr + pj;
#pragma unroll
        for (int p = 0; p < PER; ++p) acc[p] = acc[p] * corr + pj * vx[p];
        m = m_new;
    }
    const size_t idx = (static_cast<size_t>(t) * heads + h) * splits + sp;
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        if (d < head_dim) part_acc[idx * head_dim + d] = acc[p];
    }
    if (lane == 0) {
        part_ml[2 * idx] = m;
        part_ml[2 * idx + 1] = l;
    }
}

// Verify / decode attention (few tokens, GQA): one block owns a KV head, a key split and up to
// 8 * RW query rows (token x head of the group). Each K/V tile is read from global memory once with
// 16-byte loads, dequantized into shared memory, and served to every row. Scores avoid per-key
// warp reductions: a warp keeps RW query rows in registers (lane holds elements lane + 32p),
// forms partial dot products for 8 keys at a time and reduce-scatters them, so lane l ends with the
// score of key l % 8.
constexpr int kVerifyWarps = 8;

template <int FMT>
struct KvTile {
    // 16 keys: K+V tiles take 32 KB of the ~100 KB of shared memory an SM has (sm_89, sm_120),
    // leaving room for three resident blocks.
    static constexpr int keys = 16;
    // 16-byte chunks each thread loads per tile (K and V) at head_dim 256.
    static constexpr int loads = (2 * keys * (256 / KvChunk<FMT>::elems) + kVerifyWarps * VELOX_WARP - 1) /
                                 (kVerifyWarps * VELOX_WARP);
};

// Scores are kept in the log2 domain (the query is pre-scaled by log2(e)) so softmax uses exp2.
// Resident blocks per SM each row count is compiled for (bounds registers per thread).
template <int RW>
struct kVerifyMinBlocks {
    static constexpr int value = RW <= 2 ? 3 : RW <= 3 ? 2 : 1;
};

constexpr float kLog2e = 1.4426950408889634f, kLn2 = 0.6931471805599453f;

template <int FMT, int PER, int RW>
__global__ void __launch_bounds__(kVerifyWarps* VELOX_WARP, kVerifyMinBlocks<RW>::value)
    kvq_verify_kernel(const float* __restrict__ q, const unsigned char* __restrict__ k,
                      const unsigned char* __restrict__ v, float* __restrict__ part_acc, float* __restrict__ part_ml,
                      int tokens, int heads, int kv_heads, int pos0, float scale, int splits, int split_keys,
                      float norm, const long long* __restrict__ pp) {
    if (pp != nullptr) {  // staged by a graph step: [pos0, k_cache, v_cache]
        pos0 = static_cast<int>(pp[0]);
        k = reinterpret_cast<const unsigned char*>(pp[1]);
        v = reinterpret_cast<const unsigned char*>(pp[2]);
    }
    constexpr int D = PER * VELOX_WARP;  // head_dim
    constexpr int TK = KvTile<FMT>::keys, EPC = KvChunk<FMT>::elems, CPR = D / EPC;
    constexpr int THREADS = kVerifyWarps * VELOX_WARP;
    constexpr int LOADS = (2 * TK * CPR + THREADS - 1) / THREADS;
    extern __shared__ float4 kvq_tile4[];
    float* ks = reinterpret_cast<float*>(kvq_tile4);
    float* vs = ks + TK * D;
    const int rg = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z;
    const int group = heads / kv_heads, rows = tokens * group;
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const size_t rb = static_cast<size_t>(kv_row_bytes(FMT, D));
    float qr[RW][PER], acc[RW][PER], m[RW], l[RW];
    int last[RW], wlast = -1;
#pragma unroll
    for (int i = 0; i < RW; ++i) {
        const int r = (rg * kVerifyWarps + warp) * RW + i;
        const int t = r / group, h = kvh * group + r % group;
        last[i] = r < rows ? pos0 + t : -1;
        wlast = max(wlast, last[i]);
        m[i] = -INFINITY;
        l[i] = 0.0f;
        kvq_load_query<FMT, PER>(q + (static_cast<size_t>(t) * heads + h) * D, r < rows, D, lane, scale * kLog2e,
                                 norm, qr[i]);
#pragma unroll
        for (int p = 0; p < PER; ++p) acc[i][p] = 0.0f;
    }
    const int j0 = sp * split_keys, j1 = min(j0 + split_keys, pos0 + tokens);
    // The next tile's packed bytes are loaded into registers (several 16-byte loads in flight per
    // thread) while the current tile is computed, then dequantized into shared memory. Keys past
    // `n` are zero-filled so the compute loops need no bounds checks.
    uint4 raw[LOADS];
    unsigned sc[LOADS];
    auto load_tile = [&](int base, int n) {
#pragma unroll
        for (int f = 0; f < LOADS; ++f) {
            const int idx = threadIdx.x + f * THREADS;
            const int which = idx / (TK * CPR), key = idx / CPR % TK, c = idx % CPR;
            raw[f] = make_uint4(0, 0, 0, 0);
            sc[f] = 0;
            if (which < 2 && key < n) {
                const unsigned char* row = (which ? v : k) + (static_cast<size_t>(base + key) * kv_heads + kvh) * rb;
                raw[f] = *reinterpret_cast<const uint4*>(row + 16 * c);
                sc[f] = kv_chunk_scale<FMT>(row, D, c);
            }
        }
    };
    if (j0 < j1) load_tile(j0, min(TK, j1 - j0));
    for (int base = j0; base < j1; base += TK) {
        const int n = min(TK, j1 - base);
        __syncthreads();
#pragma unroll
        for (int f = 0; f < LOADS; ++f) {
            const int idx = threadIdx.x + f * THREADS;
            const int which = idx / (TK * CPR), key = idx / CPR % TK, c = idx % CPR;
            if (which < 2) kv_dequant_chunk<FMT>(raw[f], sc[f], (which ? vs : ks) + key * D + c * EPC);
        }
        __syncthreads();
        if (base + TK < j1) load_tile(base + TK, min(TK, j1 - base - TK));
        const int stop = min(n, wlast - base + 1);  // warp-uniform
        for (int kc = 0; kc < stop; kc += 8) {
            float part[RW][8];
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const float* kr = ks + (kc + jj) * D + lane;
                float kx[PER];
#pragma unroll
                for (int p = 0; p < PER; ++p) kx[p] = kr[p * VELOX_WARP];
#pragma unroll
                for (int i = 0; i < RW; ++i) {
                    float s = 0.0f;
#pragma unroll
                    for (int p = 0; p < PER; ++p) s = fmaf(qr[i][p], kx[p], s);
                    part[i][jj] = s;
                }
            }
            const int key = base + kc + (lane & 7);
            const bool in_tile = kc + (lane & 7) < n;
            float pj[RW];
#pragma unroll
            for (int i = 0; i < RW; ++i) {
                float s = kv_reduce8(part[i], lane);
                s = in_tile && key <= last[i] ? s : -INFINITY;
                float cm = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, 1));
                cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, 2));
                cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, 4));
                if (cm > m[i]) {  // warp-uniform: rescale only when the running max grows
                    const float corr = exp2f(m[i] - cm);
                    l[i] *= corr;
#pragma unroll
                    for (int p = 0; p < PER; ++p) acc[i][p] *= corr;
                    m[i] = cm;
                }
                pj[i] = s == -INFINITY ? 0.0f : exp2f(s - m[i]);
                float ls = pj[i] + __shfl_xor_sync(0xffffffffu, pj[i], 1);
                ls += __shfl_xor_sync(0xffffffffu, ls, 2);
                ls += __shfl_xor_sync(0xffffffffu, ls, 4);
                l[i] += ls;
            }
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const float* vr = vs + (kc + jj) * D + lane;
                float vx[PER];
#pragma unroll
                for (int p = 0; p < PER; ++p) vx[p] = vr[p * VELOX_WARP];
#pragma unroll
                for (int i = 0; i < RW; ++i) {
                    const float w = __shfl_sync(0xffffffffu, pj[i], jj);
#pragma unroll
                    for (int p = 0; p < PER; ++p) acc[i][p] = fmaf(w, vx[p], acc[i][p]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RW; ++i) {
        const int r = (rg * kVerifyWarps + warp) * RW + i;
        if (r >= rows) continue;
        const int t = r / group, h = kvh * group + r % group;
        const size_t idx = (static_cast<size_t>(t) * heads + h) * splits + sp;
#pragma unroll
        for (int p = 0; p < PER; ++p) part_acc[idx * D + lane + p * VELOX_WARP] = acc[i][p];
        if (lane == 0) {
            part_ml[2 * idx] = m[i] * kLn2;  // natural-log domain for the combine kernel
            part_ml[2 * idx + 1] = l[i];
        }
    }
}

// The SMs a step on the shared kernels is split for, whatever the card has (an RTX 5090's): the
// partial sums of another split round differently.
constexpr int kSharedSms = 170;
thread_local bool t_shared_kernels = false;

int kvq_sm_count() {
    // VELOX_SHARED_SMS=0: as before, split for the card (to reproduce what cards answered then).
    static const bool fixed = [] {
        const char* v = std::getenv("VELOX_SHARED_SMS");
        return !(v != nullptr && v[0] == '0');
    }();
    if (t_shared_kernels && fixed) return kSharedSms;
    static int sms = 0;
    if (sms == 0) {
        // VELOX_SM_COUNT: split as a card with so many SMs would (tests).
        const char* pretend = std::getenv("VELOX_SM_COUNT");
        if (pretend != nullptr && std::atoi(pretend) > 0) return sms = std::atoi(pretend);
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0)
            sms = 128;
    }
    return sms;
}

template <int FMT, int PER, int RW>
int kvq_verify(const float* q, const unsigned char* k, const unsigned char* v, float* out, int tokens, int heads,
               int kv_heads, int head_dim, int pos0, float scale, float norm, const long long* pp, int kv_grid) {
    constexpr int TK = KvTile<FMT>::keys;
    // Graph steps size the grid for their KV bucket; the kernel reads the actual position.
    // Sized for the KV bucket in every mode, so eager and recorded steps reduce in the same order.
    const int kv = kv_grid >= pos0 + tokens ? kv_grid : pos0 + tokens;
    const int rows = tokens * (heads / kv_heads);
    const int rgs = (rows + kVerifyWarps * RW - 1) / (kVerifyWarps * RW);
    // One wave of resident blocks; splits of whole tiles.
    const int want = (kVerifyMinBlocks<RW>::value * kvq_sm_count() + kv_heads * rgs - 1) / (kv_heads * rgs);
    int split_keys = (kv + want - 1) / want;
    split_keys = (split_keys + TK - 1) / TK * TK;
    const int splits = (kv + split_keys - 1) / split_keys;
    const size_t parts = static_cast<size_t>(tokens) * heads * splits;
    float* scratch = kvq_scratch(parts * (head_dim + 2));
    if (scratch == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    float* part_acc = scratch;
    float* part_ml = scratch + parts * head_dim;
    const size_t smem = static_cast<size_t>(2) * TK * head_dim * sizeof(float);
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kvq_verify_kernel<FMT, PER, RW>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(2 * TK * 256 * sizeof(float)));
        // Without a full carveout the driver may leave room for only one block per SM.
        cudaFuncSetAttribute(kvq_verify_kernel<FMT, PER, RW>, cudaFuncAttributePreferredSharedMemoryCarveout,
                             static_cast<int>(cudaSharedmemCarveoutMaxShared));
        configured = true;
    }
    kvq_verify_kernel<FMT, PER, RW><<<dim3(rgs, kv_heads, splits), kVerifyWarps * VELOX_WARP, smem>>>(
        q, k, v, part_acc, part_ml, tokens, heads, kv_heads, pos0, scale, splits, split_keys, norm, pp);
    kvq_combine_kernel<PER, KvRot<FMT>::v><<<dim3(heads, tokens), VELOX_WARP>>>(part_acc, part_ml, out, heads,
                                                                               head_dim, splits, norm);
    return velox_launch_status();
}

// One warp per (token, head) over all its keys (large prefill chunks).
template <int FMT, int PER>
__global__ void kvq_warp_kernel(const float* __restrict__ q, const unsigned char* __restrict__ k,
                                const unsigned char* __restrict__ v, float* __restrict__ out, int heads, int kv_heads,
                                int head_dim, int pos0, float scale, float norm) {
    const int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const int kvh = h / (heads / kv_heads);
    const size_t q_off = (static_cast<size_t>(t) * heads + h) * head_dim;
    const size_t rb = static_cast<size_t>(kv_row_bytes(FMT, head_dim));
    float qr[PER], acc[PER];
    kvq_load_query<FMT, PER>(q + q_off, true, head_dim, lane, scale, norm, qr);
#pragma unroll
    for (int p = 0; p < PER; ++p) acc[p] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    const int visible = pos0 + t + 1;
    for (int j = 0; j < visible; ++j) {
        const size_t row = (static_cast<size_t>(j) * kv_heads + kvh) * rb;
        float kx[PER], vx[PER];
        kv_load_lane<FMT, PER>(k + row, head_dim, lane, kx);
        kv_load_lane<FMT, PER>(v + row, head_dim, lane, vx);
        float s = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) s += qr[p] * kx[p];
        s = velox_warp_sum(s);
        const float m_new = fmaxf(m, s);
        const float corr = expf(m - m_new), pj = expf(s - m_new);
        l = l * corr + pj;
#pragma unroll
        for (int p = 0; p < PER; ++p) acc[p] = acc[p] * corr + pj * vx[p];
        m = m_new;
    }
#pragma unroll
    for (int p = 0; p < PER; ++p) acc[p] /= l;
    if (KvRot<FMT>::v) kv_hadamard<PER>(acc, lane, norm);
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        if (d < head_dim) out[q_off + d] = acc[p];
    }
}

// Most query rows a verify warp keeps in registers (6: a whole 8-token x 6-head window per block).
constexpr int kVerifyMaxRw = 6;

template <int FMT, int PER>
int kvq_attention(const float* q, const unsigned char* k, const unsigned char* v, float* out, int tokens, int heads,
                  int kv_heads, int head_dim, int pos0, float scale, float norm, const long long* pp, int kv_grid) {
    const int kv = pos0 + tokens;
    const int group = heads / kv_heads;
    const bool verify = tokens <= 16 && head_dim == 32 * PER && group > 1;
    if (pp != nullptr && !verify) return VELOX_ERR_UNSUPPORTED;  // only the verify path stages
    if (verify) {
        // Fewest row groups (each re-reads K/V), then the fewest rows per warp that cover them.
        const int rows = tokens * group;
        const int rgs = (rows + kVerifyWarps * kVerifyMaxRw - 1) / (kVerifyWarps * kVerifyMaxRw);
        const int rw = (rows + kVerifyWarps * rgs - 1) / (kVerifyWarps * rgs);
        switch (rw) {
            case 1: return kvq_verify<FMT, PER, 1>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, norm, pp, kv_grid);
            case 2: return kvq_verify<FMT, PER, 2>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, norm, pp, kv_grid);
            case 3: return kvq_verify<FMT, PER, 3>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, norm, pp, kv_grid);
            case 4: return kvq_verify<FMT, PER, 4>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, norm, pp, kv_grid);
            case 5: return kvq_verify<FMT, PER, 5>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, norm, pp, kv_grid);
            default:
                return kvq_verify<FMT, PER, 6>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, norm, pp, kv_grid);
        }
    }
    if (tokens * heads > 2048) {
        kvq_warp_kernel<FMT, PER><<<dim3(heads, tokens), VELOX_WARP>>>(q, k, v, out, heads, kv_heads, head_dim, pos0,
                                                                      scale, norm);
        return velox_launch_status();
    }
    // ~4096 partial warps, 16..256 keys each.
    const int want = (4096 + tokens * heads - 1) / (tokens * heads);
    int split_keys = (kv + want - 1) / want;
    split_keys = split_keys < 16 ? 16 : split_keys > 256 ? 256 : split_keys;
    const int splits = (kv + split_keys - 1) / split_keys;
    const size_t parts = static_cast<size_t>(tokens) * heads * splits;
    float* scratch = kvq_scratch(parts * (head_dim + 2));
    if (scratch == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    float* part_acc = scratch;
    float* part_ml = scratch + parts * head_dim;
    kvq_partial_kernel<FMT, PER><<<dim3(heads, tokens, splits), VELOX_WARP>>>(
        q, k, v, part_acc, part_ml, heads, kv_heads, head_dim, pos0, scale, splits, split_keys, norm);
    kvq_combine_kernel<PER, KvRot<FMT>::v><<<dim3(heads, tokens), VELOX_WARP>>>(part_acc, part_ml, out, heads,
                                                                               head_dim, splits, norm);
    return velox_launch_status();
}

template <int FMT>
int kvq_dispatch(const float* q, const unsigned char* k, const unsigned char* v, float* out, int tokens, int heads,
                 int kv_heads, int head_dim, int pos0, float scale, float norm, const long long* pp,
                 int kv_grid) {
    if (head_dim <= 32) return kvq_attention<FMT, 1>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, norm, pp, kv_grid);
    if (head_dim <= 64) return kvq_attention<FMT, 2>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, norm, pp, kv_grid);
    if (head_dim <= 128)
        return kvq_attention<FMT, 4>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, norm, pp, kv_grid);
    return kvq_attention<FMT, 8>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, norm, pp, kv_grid);
}

}  // namespace

// Whether this thread's steps run on the kernels every build shares (`Backend::on_shared_kernels`).
VELOX_API void velox_cuda_shared_kernels(int on) { t_shared_kernels = on != 0; }

// Rotated formats need head_dim a power of two in 32..256 (validated by velox_core::check).
// params: null, or device [pos0, k_cache, v_cache] staged by a graph step.
VELOX_API int velox_portable_kv_store(const float* k, const float* v, unsigned char* k_cache, unsigned char* v_cache,
                                      int tokens, int kv_heads, int head_dim, long long pos0, int format, float norm,
                                      const long long* params) {
    if (tokens <= 0) return 0;
    if (head_dim > 256) return VELOX_ERR_UNSUPPORTED;
    switch (format) {
        case VELOX_KV_F32:
            return kv_store_launch<VELOX_KV_F32>(k, v, k_cache, v_cache, tokens, kv_heads, head_dim, pos0, norm, params);
        case VELOX_KV_BF16:
            return kv_store_launch<VELOX_KV_BF16>(k, v, k_cache, v_cache, tokens, kv_heads, head_dim, pos0, norm, params);
        case VELOX_KV_FP8:
            return kv_store_launch<VELOX_KV_FP8>(k, v, k_cache, v_cache, tokens, kv_heads, head_dim, pos0, norm, params);
        case VELOX_KV_NVFP4:
            return kv_store_launch<VELOX_KV_NVFP4>(k, v, k_cache, v_cache, tokens, kv_heads, head_dim, pos0, norm, params);
        default: return VELOX_ERR_UNSUPPORTED;
    }
}

// params: null, or device [pos0, k_cache, v_cache] staged by a graph step, with kv_grid >= pos0 + tokens
// sizing the grid.
VELOX_API int velox_portable_attention_kv(const float* q, const unsigned char* k, const unsigned char* v, float* out,
                                          int tokens, int heads, int kv_heads, int head_dim, int pos0, float scale,
                                          int format, float norm, const long long* params, int kv_grid) {
    if (tokens > 65535 || head_dim > 256) return VELOX_ERR_UNSUPPORTED;
    switch (format) {
        case VELOX_KV_F32:
            return kvq_dispatch<VELOX_KV_F32>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, norm, params, kv_grid);
        case VELOX_KV_BF16:
            return kvq_dispatch<VELOX_KV_BF16>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, norm, params, kv_grid);
        case VELOX_KV_FP8:
            return kvq_dispatch<VELOX_KV_FP8>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, norm, params, kv_grid);
        case VELOX_KV_NVFP4:
            return kvq_dispatch<VELOX_KV_NVFP4>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, norm, params, kv_grid);
        default: return VELOX_ERR_UNSUPPORTED;
    }
}

// ---- kv_load ----

namespace {
// One warp per (row, kv head): the represented row (rotated formats rotate back; the normalized
// Hadamard transform is its own inverse).
template <int FMT, int PER>
__global__ void __launch_bounds__(kStoreWarps* VELOX_WARP)
    kv_load_kernel(const unsigned char* __restrict__ kc, const unsigned char* __restrict__ vc, float* __restrict__ k,
                   float* __restrict__ v, int units, int kv_heads, int head_dim, long long pos0, float norm,
                   const long long* __restrict__ pp) {
    if (pp != nullptr) {  // staged by a graph step: [pos0, k_cache, v_cache]
        pos0 = pp[0];
        kc = reinterpret_cast<const unsigned char*>(pp[1]);
        vc = reinterpret_cast<const unsigned char*>(pp[2]);
    }
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const int unit = blockIdx.x * kStoreWarps + warp;  // token * kv_heads + kv_head
    if (unit >= units) return;                         // warp-uniform
    const size_t rb = static_cast<size_t>(kv_row_bytes(FMT, head_dim));
    const size_t row = static_cast<size_t>(pos0) * kv_heads + unit;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
        float x[PER];
        kv_load_lane<FMT, PER>((side ? vc : kc) + row * rb, head_dim, lane, x);
        if (side ? KvRot<FMT>::v : KvRot<FMT>::k) kv_hadamard<PER>(x, lane, norm);
        float* dst = (side ? v : k) + static_cast<size_t>(unit) * head_dim;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int i = lane + p * VELOX_WARP;
            if (i < head_dim) dst[i] = x[p];
        }
    }
}

template <int FMT>
int kv_load_launch(const unsigned char* kc, const unsigned char* vc, float* k, float* v, int tokens, int kv_heads,
                   int head_dim, long long pos0, float norm, const long long* pp) {
    const int units = tokens * kv_heads;
    const unsigned grid = static_cast<unsigned>((units + kStoreWarps - 1) / kStoreWarps);
    const dim3 block(kStoreWarps * VELOX_WARP);
    if (head_dim <= 32)
        kv_load_kernel<FMT, 1><<<grid, block>>>(kc, vc, k, v, units, kv_heads, head_dim, pos0, norm, pp);
    else if (head_dim <= 64)
        kv_load_kernel<FMT, 2><<<grid, block>>>(kc, vc, k, v, units, kv_heads, head_dim, pos0, norm, pp);
    else if (head_dim <= 128)
        kv_load_kernel<FMT, 4><<<grid, block>>>(kc, vc, k, v, units, kv_heads, head_dim, pos0, norm, pp);
    else
        kv_load_kernel<FMT, 8><<<grid, block>>>(kc, vc, k, v, units, kv_heads, head_dim, pos0, norm, pp);
    return velox_launch_status();
}
}  // namespace

// params: null, or device [pos0, k_cache, v_cache] staged by a graph step (as kv_store's).
VELOX_API int velox_portable_kv_load(const unsigned char* k_cache, const unsigned char* v_cache, float* k, float* v,
                                     int tokens, int kv_heads, int head_dim, long long pos0, int format, float norm,
                                     const long long* params) {
    if (tokens <= 0) return 0;
    if (head_dim > 256) return VELOX_ERR_UNSUPPORTED;
    switch (format) {
        case VELOX_KV_F32:
            return kv_load_launch<VELOX_KV_F32>(k_cache, v_cache, k, v, tokens, kv_heads, head_dim, pos0, norm, params);
        case VELOX_KV_BF16:
            return kv_load_launch<VELOX_KV_BF16>(k_cache, v_cache, k, v, tokens, kv_heads, head_dim, pos0, norm, params);
        case VELOX_KV_FP8:
            return kv_load_launch<VELOX_KV_FP8>(k_cache, v_cache, k, v, tokens, kv_heads, head_dim, pos0, norm, params);
        case VELOX_KV_NVFP4:
            return kv_load_launch<VELOX_KV_NVFP4>(k_cache, v_cache, k, v, tokens, kv_heads, head_dim, pos0, norm, params);
        default: return VELOX_ERR_UNSUPPORTED;
    }
}

// ---- attention_sparse ----
// params: null, or device [k, v] staged by a graph step (the selection carries the positions).

namespace {
// One warp per (token, head) over the cache positions its selection lists (negative entries skipped).
template <int FMT, int PER>
__global__ void kvq_sparse_kernel(const float* __restrict__ q, const unsigned char* __restrict__ k,
                                  const unsigned char* __restrict__ v, const float* __restrict__ sel, int sel_len,
                                  float* __restrict__ out, int heads, int kv_heads, int head_dim, float scale,
                                  float norm, const long long* __restrict__ pp) {
    if (pp != nullptr) {
        k = reinterpret_cast<const unsigned char*>(pp[0]);
        v = reinterpret_cast<const unsigned char*>(pp[1]);
    }
    const int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const int kvh = h / (heads / kv_heads);
    const size_t q_off = (static_cast<size_t>(t) * heads + h) * head_dim;
    const size_t rb = static_cast<size_t>(kv_row_bytes(FMT, head_dim));
    float qr[PER], acc[PER];
    kvq_load_query<FMT, PER>(q + q_off, true, head_dim, lane, scale, norm, qr);
#pragma unroll
    for (int p = 0; p < PER; ++p) acc[p] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    const float* list = sel + static_cast<size_t>(t) * sel_len;
    for (int i = 0; i < sel_len; ++i) {
        const int j = static_cast<int>(__float_as_uint(list[i]));
        if (j < 0) continue;
        const size_t row = (static_cast<size_t>(j) * kv_heads + kvh) * rb;
        float kx[PER], vx[PER];
        kv_load_lane<FMT, PER>(k + row, head_dim, lane, kx);
        kv_load_lane<FMT, PER>(v + row, head_dim, lane, vx);
        float s = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) s += qr[p] * kx[p];
        s = velox_warp_sum(s);
        const float m_new = fmaxf(m, s);
        const float corr = expf(m - m_new), pj = expf(s - m_new);
        l = l * corr + pj;
#pragma unroll
        for (int p = 0; p < PER; ++p) acc[p] = acc[p] * corr + pj * vx[p];
        m = m_new;
    }
#pragma unroll
    for (int p = 0; p < PER; ++p) acc[p] = l > 0.0f ? acc[p] / l : 0.0f;
    if (KvRot<FMT>::v) kv_hadamard<PER>(acc, lane, norm);
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        if (d < head_dim) out[q_off + d] = acc[p];
    }
}

// The faster path, FlashAttention-style in SIMT: one CTA per (kv head, token, split) with one warp
// per query head of the group. Tiles of 16 selected keys are decoded once per CTA into shared
// memory; lane (key, half) forms half of one score, so the softmax reduces once per tile instead of
// once per key; lanes then own output dims lane + 32p. Long selections are split across CTAs
// (flash-decoding) and merged by kvq_sparse_merge_kernel. A partial is [m, l, acc[head_dim]] (acc not
// yet divided by l).
constexpr int kSparseTile = 16;

template <int FMT, int PER>
__global__ void kvq_sparse_split_kernel(const float* __restrict__ q, const unsigned char* __restrict__ k,
                                        const unsigned char* __restrict__ v, const float* __restrict__ sel,
                                        int sel_len, float* __restrict__ out, float* __restrict__ part, int heads,
                                        int kv_heads, int head_dim, float scale, float norm, int splits,
                                        const long long* __restrict__ pp) {
    constexpr int D = PER * VELOX_WARP;  // padded head dim
    extern __shared__ float sm[];
    float* ks = sm;                              // [tile][D + 1]
    float* vs = ks + kSparseTile * (D + 1);      // [tile][D]
    float* qs = vs + kSparseTile * D;            // [group][D]
    __shared__ int js[kSparseTile];
    if (pp != nullptr) {
        k = reinterpret_cast<const unsigned char*>(pp[0]);
        v = reinterpret_cast<const unsigned char*>(pp[1]);
    }
    const int group = heads / kv_heads, warps = group;
    const int kvh = blockIdx.x, t = blockIdx.y, split = blockIdx.z;
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP, h = kvh * group + warp;
    const size_t q_off = (static_cast<size_t>(t) * heads + h) * head_dim;
    const size_t rb = static_cast<size_t>(kv_row_bytes(FMT, head_dim));
    {
        float qr[PER];
        kvq_load_query<FMT, PER>(q + q_off, true, head_dim, lane, scale, norm, qr);
#pragma unroll
        for (int p = 0; p < PER; ++p) qs[warp * D + lane + p * VELOX_WARP] = qr[p];
    }
    float acc[PER];
#pragma unroll
    for (int p = 0; p < PER; ++p) acc[p] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    const float* list = sel + static_cast<size_t>(t) * sel_len;
    const int per = (sel_len + splits - 1) / splits;
    const int i0 = split * per, i1 = min(sel_len, i0 + per);
    const int key = lane % kSparseTile, half = lane / kSparseTile;
    const float* qh = qs + warp * D;
    for (int i = i0; i < i1; i += kSparseTile) {
        __syncthreads();  // the previous tile is consumed (and qs written, on the first)
        if (threadIdx.x < kSparseTile) {
            const int at = i + threadIdx.x;
            js[threadIdx.x] = at < i1 ? static_cast<int>(__float_as_uint(list[at])) : -1;
        }
        __syncthreads();
        for (int r = warp; r < kSparseTile; r += warps) {
            const int j = js[r];
            float kx[PER], vx[PER];
            if (j >= 0) {
                const size_t row = (static_cast<size_t>(j) * kv_heads + kvh) * rb;
                kv_load_lane<FMT, PER>(k + row, head_dim, lane, kx);
                kv_load_lane<FMT, PER>(v + row, head_dim, lane, vx);
            } else {
#pragma unroll
                for (int p = 0; p < PER; ++p) kx[p] = vx[p] = 0.0f;
            }
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                ks[r * (D + 1) + lane + p * VELOX_WARP] = kx[p];
                vs[r * D + lane + p * VELOX_WARP] = vx[p];
            }
        }
        __syncthreads();
        // Score of key `key`: this lane sums dims [half * D/2, (half + 1) * D/2).
        float sc = 0.0f;
        const float* kr = ks + key * (D + 1) + half * (D / 2);
        const float* qp = qh + half * (D / 2);
#pragma unroll 16
        for (int c = 0; c < D / 2; ++c) sc = fmaf(qp[c], kr[c], sc);
        sc += __shfl_xor_sync(0xffffffffu, sc, kSparseTile);
        const bool valid = js[key] >= 0;
        float tmax = valid ? sc : -INFINITY;
        for (int o = kSparseTile / 2; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
        if (tmax == -INFINITY) continue;  // no key in this tile (block-uniform: js is shared)
        const float m_new = fmaxf(m, tmax);
        const float corr = expf(m - m_new);
        const float pk = valid ? expf(sc - m_new) : 0.0f;
        float psum = pk;
        for (int o = kSparseTile / 2; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);
        l = l * corr + psum;
#pragma unroll
        for (int p = 0; p < PER; ++p) acc[p] *= corr;
#pragma unroll 4
        for (int r = 0; r < kSparseTile; ++r) {
            const float pr = __shfl_sync(0xffffffffu, pk, r);
#pragma unroll
            for (int p = 0; p < PER; ++p) acc[p] = fmaf(pr, vs[r * D + lane + p * VELOX_WARP], acc[p]);
        }
        m = m_new;
    }
    if (splits > 1) {
        float* dst = part + ((static_cast<size_t>(t) * heads + h) * splits + split) * (2 + head_dim);
        if (lane == 0) {
            dst[0] = m;
            dst[1] = l;
        }
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            if (d < head_dim) dst[2 + d] = acc[p];
        }
        return;
    }
#pragma unroll
    for (int p = 0; p < PER; ++p) acc[p] = l > 0.0f ? acc[p] / l : 0.0f;
    if (KvRot<FMT>::v) kv_hadamard<PER>(acc, lane, norm);
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        if (d < head_dim) out[q_off + d] = acc[p];
    }
}

// Grouped prefill/decode path for head_dim D in {32, 64, 128, 256} and G = heads / kv_heads in {1, 2, 4,
// 8}: 256 threads per (kv head, token, split). Tiles of 32 selected keys are decoded once into shared
// memory; warp w scores keys 4w..4w+3 for all G heads (lane = key x eighth of the dims, float4 reads,
// so each K value serves G heads; lane e reads float4 columns e, e + 8, ...); warp h < G runs the online softmax of head h over the tile; thread
// d then accumulates output dim d of all G heads (each V value serves G heads). Partials as above.
constexpr int kV2Keys = 32, kV2Threads = 256;

template <int FMT, int PER, int G>
__global__ void __launch_bounds__(kV2Threads)
kvq_sparse_v2_kernel(const float* __restrict__ q, const unsigned char* __restrict__ k,
                     const unsigned char* __restrict__ v, const float* __restrict__ sel, int sel_len,
                     float* __restrict__ out, float* __restrict__ part, int heads, int kv_heads, float scale,
                     float norm, int splits, const long long* __restrict__ pp) {
    constexpr int D = PER * VELOX_WARP, KP = D + 4, E = D / 8;
    extern __shared__ float4 sm4[];
    float* ks = reinterpret_cast<float*>(sm4);  // [32][KP]
    float* vs = ks + kV2Keys * KP;              // [32][D]
    float* qs = vs + kV2Keys * D;               // [G][D]
    float* ss = qs + G * D;                     // [G][32]: scores, then probabilities
    __shared__ float s_m[G], s_l[G], s_corr[G];
    __shared__ int js[kV2Keys];
    if (pp != nullptr) {
        k = reinterpret_cast<const unsigned char*>(pp[0]);
        v = reinterpret_cast<const unsigned char*>(pp[1]);
    }
    const int kvh = blockIdx.x, t = blockIdx.y, split = blockIdx.z;
    const int tid = threadIdx.x, warp = tid / VELOX_WARP, lane = tid % VELOX_WARP;
    const size_t rb = static_cast<size_t>(kv_row_bytes(FMT, D));
    const size_t head0 = static_cast<size_t>(t) * heads + static_cast<size_t>(kvh) * G;
    if (warp < G) {
        float qr[PER];
        kvq_load_query<FMT, PER>(q + (head0 + warp) * D, true, D, lane, scale, norm, qr);
#pragma unroll
        for (int p = 0; p < PER; ++p) qs[warp * D + lane + p * VELOX_WARP] = qr[p];
    }
    if (tid < G) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const float* list = sel + static_cast<size_t>(t) * sel_len;
    const int per = (sel_len + splits - 1) / splits;
    const int i0 = split * per, i1 = min(sel_len, i0 + per);
    const int qkey = warp * 4 + lane / 8, eighth = lane % 8;
    for (int i = i0; i < i1; i += kV2Keys) {
        __syncthreads();
        if (tid < kV2Keys) js[tid] = i + tid < i1 ? static_cast<int>(__float_as_uint(list[i + tid])) : -1;
        __syncthreads();
        for (int r = warp; r < kV2Keys; r += kV2Threads / VELOX_WARP) {
            const int j = js[r];
            float kx[PER], vx[PER];
            if (j >= 0) {
                const size_t row = (static_cast<size_t>(j) * kv_heads + kvh) * rb;
                kv_load_lane<FMT, PER>(k + row, D, lane, kx);
                kv_load_lane<FMT, PER>(v + row, D, lane, vx);
            } else {
#pragma unroll
                for (int p = 0; p < PER; ++p) kx[p] = vx[p] = 0.0f;
            }
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                ks[r * KP + lane + p * VELOX_WARP] = kx[p];
                vs[r * D + lane + p * VELOX_WARP] = vx[p];
            }
        }
        __syncthreads();
        {
            float sc[G];
#pragma unroll
            for (int h = 0; h < G; ++h) sc[h] = 0.0f;
            // Lane `eighth` takes float4 columns eighth, eighth + 8, ...: the 8 lanes of a key read 128
            // contiguous bytes, so neither K nor Q reads conflict.
            const float4* kr = reinterpret_cast<const float4*>(ks + qkey * KP) + eighth;
#pragma unroll
            for (int c = 0; c < E / 4; ++c) {
                const float4 kk = kr[c * 8];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qq = reinterpret_cast<const float4*>(qs + h * D)[c * 8 + eighth];
                    sc[h] = fmaf(qq.x, kk.x, sc[h]);
                    sc[h] = fmaf(qq.y, kk.y, sc[h]);
                    sc[h] = fmaf(qq.z, kk.z, sc[h]);
                    sc[h] = fmaf(qq.w, kk.w, sc[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < G; ++h)
                for (int o = 1; o < 8; o <<= 1) sc[h] += __shfl_xor_sync(0xffffffffu, sc[h], o);
            if (eighth == 0) {
                const bool valid = js[qkey] >= 0;
#pragma unroll
                for (int h = 0; h < G; ++h) ss[h * kV2Keys + qkey] = valid ? sc[h] : -INFINITY;
            }
        }
        __syncthreads();
        if (warp < G) {
            const float x = ss[warp * kV2Keys + lane];
            const float tmax = velox_warp_max(x);
            const float m_old = s_m[warp];
            float corr = 1.0f, p = 0.0f, m_new = m_old;
            if (tmax != -INFINITY) {
                m_new = fmaxf(m_old, tmax);
                corr = expf(m_old - m_new);
                p = x == -INFINITY ? 0.0f : expf(x - m_new);
            }
            const float psum = velox_warp_sum(p);
            ss[warp * kV2Keys + lane] = p;
            if (lane == 0) {
                s_l[warp] = s_l[warp] * corr + psum;
                s_m[warp] = m_new;
                s_corr[warp] = corr;
            }
        }
        __syncthreads();
        if (tid < D) {
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] *= s_corr[h];
#pragma unroll 2
            for (int r = 0; r < kV2Keys; r += 4) {
                const float v0 = vs[r * D + tid], v1 = vs[(r + 1) * D + tid];
                const float v2 = vs[(r + 2) * D + tid], v3 = vs[(r + 3) * D + tid];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 p4 = reinterpret_cast<const float4*>(ss + h * kV2Keys)[r / 4];
                    acc[h] = fmaf(p4.x, v0, acc[h]);
                    acc[h] = fmaf(p4.y, v1, acc[h]);
                    acc[h] = fmaf(p4.z, v2, acc[h]);
                    acc[h] = fmaf(p4.w, v3, acc[h]);
                }
            }
        }
    }
    __syncthreads();
    if (splits > 1) {
        if (tid < D) {
#pragma unroll
            for (int h = 0; h < G; ++h) {
                float* dst = part + ((head0 + h) * splits + split) * (2 + D);
                dst[2 + tid] = acc[h];
            }
        }
        if (tid < G) {
            float* dst = part + ((head0 + tid) * splits + split) * (2 + D);
            dst[0] = s_m[tid];
            dst[1] = s_l[tid];
        }
        return;
    }
    if (!KvRot<FMT>::v) {
        if (tid < D) {
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float l = s_l[h];
                out[(head0 + h) * D + tid] = l > 0.0f ? acc[h] / l : 0.0f;
            }
        }
        return;
    }
    // Rotated values: back through the Hadamard transform, one warp per head.
    if (tid < D) {
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            qs[h * D + tid] = l > 0.0f ? acc[h] / l : 0.0f;
        }
    }
    __syncthreads();
    if (warp < G) {
        float x[PER];
#pragma unroll
        for (int p = 0; p < PER; ++p) x[p] = qs[warp * D + lane + p * VELOX_WARP];
        kv_hadamard<PER>(x, lane, norm);
#pragma unroll
        for (int p = 0; p < PER; ++p) out[(head0 + warp) * D + lane + p * VELOX_WARP] = x[p];
    }
}

// One once_flag per instantiation: the shared-memory opt-in is per kernel.
template <int FMT, int PER, int G>
void kvq_sparse_v2_launch(dim3 grid, size_t smem, const float* q, const unsigned char* k, const unsigned char* v,
                          const float* sel, int sel_len, float* out, float* part, int heads, int kv_heads,
                          float scale, float norm, int splits, const long long* pp) {
    static std::once_flag once;
    std::call_once(once, [smem] {
        if (smem > 48 * 1024)
            cudaFuncSetAttribute(kvq_sparse_v2_kernel<FMT, PER, G>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem));
    });
    kvq_sparse_v2_kernel<FMT, PER, G><<<grid, kV2Threads, smem>>>(q, k, v, sel, sel_len, out, part, heads, kv_heads,
                                                                   scale, norm, splits, pp);
}

// One warp per (token, head): combines the splits' partials.
template <int FMT, int PER>
__global__ void kvq_sparse_merge_kernel(const float* __restrict__ part, float* __restrict__ out, int rows,
                                        int head_dim, int splits, float norm) {
    const int r = blockIdx.x * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP;
    const int lane = threadIdx.x % VELOX_WARP;
    if (r >= rows) return;
    const float* src = part + static_cast<size_t>(r) * splits * (2 + head_dim);
    float mx = -INFINITY;
    for (int s = 0; s < splits; ++s) mx = fmaxf(mx, src[s * (2 + head_dim)]);
    float acc[PER], l = 0.0f;
#pragma unroll
    for (int p = 0; p < PER; ++p) acc[p] = 0.0f;
    if (mx != -INFINITY) {
        for (int s = 0; s < splits; ++s) {
            const float* ps = src + s * (2 + head_dim);
            if (ps[0] == -INFINITY) continue;
            const float w = expf(ps[0] - mx);
            l += w * ps[1];
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                const int d = lane + p * VELOX_WARP;
                if (d < head_dim) acc[p] += w * ps[2 + d];
            }
        }
    }
#pragma unroll
    for (int p = 0; p < PER; ++p) acc[p] = l > 0.0f ? acc[p] / l : 0.0f;
    if (KvRot<FMT>::v) kv_hadamard<PER>(acc, lane, norm);
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        if (d < head_dim) out[static_cast<size_t>(r) * head_dim + d] = acc[p];
    }
}

template <int FMT, int PER>
int kvq_sparse_split(const float* q, const unsigned char* k, const unsigned char* v, const float* sel, int sel_len,
                     float* out, int tokens, int heads, int kv_heads, int head_dim, float scale, float norm,
                     const long long* pp) {
    // Enough CTAs to fill the device, each with at least 64 selected keys.
    const int ctas = tokens * kv_heads;
    int splits = (512 + ctas - 1) / ctas;
    splits = max(1, min(splits, sel_len / 64));
    float* part = nullptr;
    if (splits > 1) {
        static VeloxScratch scratch;
        const size_t bytes = static_cast<size_t>(tokens) * heads * splits * (2 + head_dim) * sizeof(float);
        part = static_cast<float*>(scratch.get(bytes));
        if (part == nullptr) return VELOX_ERR_UNSUPPORTED;
    }
    const int group = heads / kv_heads;
    const int D = PER * VELOX_WARP;
    if (head_dim == D && (group == 1 || group == 2 || group == 4 || group == 8)) {
        const size_t smem2 =
            (static_cast<size_t>(kV2Keys) * (2 * D + 4) + static_cast<size_t>(group) * (D + kV2Keys)) * sizeof(float);
        const dim3 grid(kv_heads, tokens, splits);
        switch (group) {
            case 1: kvq_sparse_v2_launch<FMT, PER, 1>(grid, smem2, q, k, v, sel, sel_len, out, part, heads, kv_heads, scale, norm, splits, pp); break;
            case 2: kvq_sparse_v2_launch<FMT, PER, 2>(grid, smem2, q, k, v, sel, sel_len, out, part, heads, kv_heads, scale, norm, splits, pp); break;
            case 4: kvq_sparse_v2_launch<FMT, PER, 4>(grid, smem2, q, k, v, sel, sel_len, out, part, heads, kv_heads, scale, norm, splits, pp); break;
            default: kvq_sparse_v2_launch<FMT, PER, 8>(grid, smem2, q, k, v, sel, sel_len, out, part, heads, kv_heads, scale, norm, splits, pp); break;
        }
        if (splits == 1) return velox_launch_status();
        if (const int e = velox_launch_status()) return e;
        const int rows = tokens * heads;
        kvq_sparse_merge_kernel<FMT, PER><<<(rows + 3) / 4, 4 * VELOX_WARP>>>(part, out, rows, head_dim, splits, norm);
        return velox_launch_status();
    }
    const size_t smem = (static_cast<size_t>(kSparseTile) * (2 * D + 1) + static_cast<size_t>(group) * D) * sizeof(float);
    if (smem > 48 * 1024) {
        static std::once_flag once;
        std::call_once(once, [] {
            cudaFuncSetAttribute(kvq_sparse_split_kernel<FMT, PER>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 99 * 1024);
        });
    }
    const dim3 grid(kv_heads, tokens, splits);
    kvq_sparse_split_kernel<FMT, PER><<<grid, group * VELOX_WARP, smem>>>(
        q, k, v, sel, sel_len, out, part, heads, kv_heads, head_dim, scale, norm, splits, pp);
    if (splits == 1) return velox_launch_status();
    if (const int e = velox_launch_status()) return e;
    const int rows = tokens * heads;
    kvq_sparse_merge_kernel<FMT, PER><<<(rows + 3) / 4, 4 * VELOX_WARP>>>(part, out, rows, head_dim, splits, norm);
    return velox_launch_status();
}

template <int FMT>
int kvq_sparse(const float* q, const unsigned char* k, const unsigned char* v, const float* sel, int sel_len,
               float* out, int tokens, int heads, int kv_heads, int head_dim, float scale, float norm,
               const long long* pp) {
    if (heads / kv_heads <= 32 && tokens <= 65535) {
        if (head_dim <= 32)
            return kvq_sparse_split<FMT, 1>(q, k, v, sel, sel_len, out, tokens, heads, kv_heads, head_dim, scale, norm, pp);
        if (head_dim <= 64)
            return kvq_sparse_split<FMT, 2>(q, k, v, sel, sel_len, out, tokens, heads, kv_heads, head_dim, scale, norm, pp);
        if (head_dim <= 128)
            return kvq_sparse_split<FMT, 4>(q, k, v, sel, sel_len, out, tokens, heads, kv_heads, head_dim, scale, norm, pp);
        return kvq_sparse_split<FMT, 8>(q, k, v, sel, sel_len, out, tokens, heads, kv_heads, head_dim, scale, norm, pp);
    }
    const dim3 grid(heads, tokens);
    if (head_dim <= 32)
        kvq_sparse_kernel<FMT, 1><<<grid, VELOX_WARP>>>(q, k, v, sel, sel_len, out, heads, kv_heads, head_dim, scale, norm, pp);
    else if (head_dim <= 64)
        kvq_sparse_kernel<FMT, 2><<<grid, VELOX_WARP>>>(q, k, v, sel, sel_len, out, heads, kv_heads, head_dim, scale, norm, pp);
    else if (head_dim <= 128)
        kvq_sparse_kernel<FMT, 4><<<grid, VELOX_WARP>>>(q, k, v, sel, sel_len, out, heads, kv_heads, head_dim, scale, norm, pp);
    else
        kvq_sparse_kernel<FMT, 8><<<grid, VELOX_WARP>>>(q, k, v, sel, sel_len, out, heads, kv_heads, head_dim, scale, norm, pp);
    return velox_launch_status();
}
}  // namespace

VELOX_API int velox_portable_attention_sparse(const float* q, const unsigned char* k, const unsigned char* v,
                                              const float* sel, int sel_len, float* out, int tokens, int heads,
                                              int kv_heads, int head_dim, float scale, int format, float norm,
                                              const long long* params) {
    if (tokens > 65535 || head_dim > 256) return VELOX_ERR_UNSUPPORTED;
    switch (format) {
        case VELOX_KV_F32:
            return kvq_sparse<VELOX_KV_F32>(q, k, v, sel, sel_len, out, tokens, heads, kv_heads, head_dim, scale, norm, params);
        case VELOX_KV_BF16:
            return kvq_sparse<VELOX_KV_BF16>(q, k, v, sel, sel_len, out, tokens, heads, kv_heads, head_dim, scale, norm, params);
        case VELOX_KV_FP8:
            return kvq_sparse<VELOX_KV_FP8>(q, k, v, sel, sel_len, out, tokens, heads, kv_heads, head_dim, scale, norm, params);
        case VELOX_KV_NVFP4:
            return kvq_sparse<VELOX_KV_NVFP4>(q, k, v, sel, sel_len, out, tokens, heads, kv_heads, head_dim, scale, norm, params);
        default: return VELOX_ERR_UNSUPPORTED;
    }
}

// ---- recurrent-state checkpoints: `state_pack` / `state_unpack` ----
// Formats and their exact encoding are specified in velox-core/src/state.rs; these are bit-exact
// with `state::pack` / `state::unpack`. Either side may be mapped host memory (a context-store
// checkpoint): the kernels then read or write system RAM over PCIe directly. n is a multiple of
// 128 (one row of an S[h] matrix); each thread handles 4 consecutive values.

#define VELOX_STATE_F32 0
#define VELOX_STATE_BF16 1
#define VELOX_STATE_NVFP4 2

namespace {

__device__ __forceinline__ long long state_tid() { return blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; }
__device__ __forceinline__ long long state_stride() { return static_cast<long long>(gridDim.x) * blockDim.x; }

__global__ void state_copy_kernel(const float4* __restrict__ src, float4* __restrict__ dst, long long quads) {
    for (long long q = state_tid(); q < quads; q += state_stride()) dst[q] = src[q];
}

__global__ void state_pack_bf16_kernel(const float4* __restrict__ src, uint2* __restrict__ dst, long long quads) {
    for (long long q = state_tid(); q < quads; q += state_stride()) {
        const float4 x = src[q];
        dst[q] = make_uint2(static_cast<unsigned>(kv_f32_to_bf16(x.x)) | static_cast<unsigned>(kv_f32_to_bf16(x.y)) << 16,
                            static_cast<unsigned>(kv_f32_to_bf16(x.z)) | static_cast<unsigned>(kv_f32_to_bf16(x.w)) << 16);
    }
}

__global__ void state_unpack_bf16_kernel(const uint2* __restrict__ src, float4* __restrict__ dst, long long quads) {
    for (long long q = state_tid(); q < quads; q += state_stride()) {
        const uint2 w = src[q];
        dst[q] = make_float4(kv_bf16_to_f32(w.x & 0xffffu), kv_bf16_to_f32(w.x >> 16), kv_bf16_to_f32(w.y & 0xffffu),
                             kv_bf16_to_f32(w.y >> 16));
    }
}

// One warp per row of 128: lane l holds values 4l .. 4l + 3, so a group of 16 is 4 lanes.
__global__ void state_pack_nvfp4_kernel(const float* __restrict__ src, unsigned char* __restrict__ dst, long long n) {
    const long long rows = n / 128;
    unsigned short* codes = reinterpret_cast<unsigned short*>(dst);
    unsigned char* scales = dst + n / 2;
    float* divs = reinterpret_cast<float*>(dst + n / 2 + n / 16);
    const int lane = threadIdx.x % VELOX_WARP;
    for (long long r = state_tid() / VELOX_WARP; r < rows; r += state_stride() / VELOX_WARP) {
        const float4 x = reinterpret_cast<const float4*>(src + r * 128)[lane];
        const float a = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
        float ga = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
        ga = fmaxf(ga, __shfl_xor_sync(0xffffffffu, ga, 2));
        const float amax = velox_warp_max(a);
        float d = amax > 0.0f ? __fdiv_rn(2688.0f, amax) : 0.0f;
        if (!isfinite(d)) d = 0.0f;
        const unsigned sc = kv_f32_to_e4m3(__fdiv_rn(__fmul_rn(d, ga), 6.0f));
        const float s = kv_e4m3_to_f32(sc);
        const float v[4] = {x.x, x.y, x.z, x.w};
        unsigned packed = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const unsigned c = s == 0.0f ? 0u : kv_f32_to_e2m1(__fdiv_rn(__fmul_rn(v[p], d), s));
            packed |= c << (4 * p);
        }
        codes[r * 32 + lane] = static_cast<unsigned short>(packed);  // 32 code words (64 bytes) per row
        if (lane % 4 == 0) scales[r * 8 + lane / 4] = static_cast<unsigned char>(sc);
        if (lane == 0) divs[r] = d;
    }
}

__global__ void state_unpack_nvfp4_kernel(const unsigned char* __restrict__ src, float4* __restrict__ dst, long long n) {
    const unsigned short* codes = reinterpret_cast<const unsigned short*>(src);
    const unsigned char* scales = src + n / 2;
    const float* divs = reinterpret_cast<const float*>(src + n / 2 + n / 16);
    for (long long q = state_tid(); q < n / 4; q += state_stride()) {
        const float d = divs[q / 32];
        const float s = kv_e4m3_to_f32(scales[q / 4]);
        const unsigned w = codes[q];
        float v[4];
#pragma unroll
        for (int p = 0; p < 4; ++p)
            v[p] = (d == 0.0f || s == 0.0f) ? 0.0f
                                            : __fdiv_rn(__fmul_rn(kv_e2m1_to_f32((w >> (4 * p)) & 15u), s), d);
        dst[q] = make_float4(v[0], v[1], v[2], v[3]);
    }
}
}  // namespace

VELOX_API int velox_portable_state_pack(const float* src, unsigned char* dst, long long n, int format) {
    if (n <= 0) return 0;
    if (n % 128 != 0) return VELOX_ERR_UNSUPPORTED;
    const long long quads = n / 4;
    switch (format) {
        case VELOX_STATE_F32:
            state_copy_kernel<<<velox_grid_1d(quads, 256), 256>>>(reinterpret_cast<const float4*>(src),
                                                                  reinterpret_cast<float4*>(dst), quads);
            break;
        case VELOX_STATE_BF16:
            state_pack_bf16_kernel<<<velox_grid_1d(quads, 256), 256>>>(reinterpret_cast<const float4*>(src),
                                                                       reinterpret_cast<uint2*>(dst), quads);
            break;
        case VELOX_STATE_NVFP4:
            state_pack_nvfp4_kernel<<<velox_grid_1d(n / 128 * VELOX_WARP, 256), 256>>>(src, dst, n);
            break;
        default: return VELOX_ERR_UNSUPPORTED;
    }
    return velox_launch_status();
}

VELOX_API int velox_portable_state_unpack(const unsigned char* src, float* dst, long long n, int format) {
    if (n <= 0) return 0;
    if (n % 128 != 0) return VELOX_ERR_UNSUPPORTED;
    const long long quads = n / 4;
    switch (format) {
        case VELOX_STATE_F32:
            state_copy_kernel<<<velox_grid_1d(quads, 256), 256>>>(reinterpret_cast<const float4*>(src),
                                                                  reinterpret_cast<float4*>(dst), quads);
            break;
        case VELOX_STATE_BF16:
            state_unpack_bf16_kernel<<<velox_grid_1d(quads, 256), 256>>>(reinterpret_cast<const uint2*>(src),
                                                                         reinterpret_cast<float4*>(dst), quads);
            break;
        case VELOX_STATE_NVFP4:
            state_unpack_nvfp4_kernel<<<velox_grid_1d(quads, 256), 256>>>(src, reinterpret_cast<float4*>(dst), n);
            break;
        default: return VELOX_ERR_UNSUPPORTED;
    }
    return velox_launch_status();
}

// ---- pooled decode over a quantized KV pool (velox_core::Backend::qk_norm_rope_kv /
// attention_ranges with a non-F32 PoolShape::kv). Pool row p holds kv_heads encoded rows at
// (p * kv_heads + head) * kv_row_bytes. F32 pools keep the kernels in portable.cu. ----

namespace {

// One block per (row, head of q | k | v), as qk_norm_rope_kv_kernel: q heads normed and rotated
// into q_out; k heads normed, rotated, staged in shared memory and encoded by warp 0 into pool row
// dst[r]; v heads encoded straight from the projection.
template <int FMT, int PER>
__global__ void qk_norm_rope_kvq_kernel(const float* __restrict__ qkv, const float* __restrict__ qn,
                                        const float* __restrict__ kn, const float* __restrict__ table,
                                        float* __restrict__ q_out, unsigned char* __restrict__ kp,
                                        unsigned char* __restrict__ vp, const uint32_t* __restrict__ dst, int heads,
                                        int kv_heads, int d, float eps, float norm) {
    __shared__ float y[32 * PER];  // normed values
    __shared__ float z[32 * PER];  // rotated k head
    __shared__ float scratch[VELOX_WARP];
    const int r = blockIdx.x, g = blockIdx.y, lane = threadIdx.x % VELOX_WARP;
    const size_t row = static_cast<size_t>(heads + 2 * kv_heads) * d;
    const float* x = qkv + r * row + static_cast<size_t>(g) * d;
    const size_t rb = static_cast<size_t>(kv_row_bytes(FMT, d));
    if (g >= heads + kv_heads) {
        if (threadIdx.x < VELOX_WARP) {
            const size_t prow = static_cast<size_t>(dst[r]) * kv_heads + (g - heads - kv_heads);
            kv_store_row<FMT, PER>(x, vp + prow * rb, d, lane, norm, KvRot<FMT>::v);
        }
        return;
    }
    const bool is_q = g < heads;
    const float* w = is_q ? qn + static_cast<size_t>(g) * d : kn + static_cast<size_t>(g - heads) * d;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) ss += x[c] * x[c];
    ss = velox_block_sum(ss, scratch);
    const float inv = rsqrtf(ss / static_cast<float>(d) + eps);
    for (int c = threadIdx.x; c < d; c += blockDim.x) y[c] = x[c] * inv * w[c];
    __syncthreads();
    float* out = is_q ? q_out + (static_cast<size_t>(r) * heads + g) * d : z;
    const float* cs = table + static_cast<size_t>(r) * d;
    const int half = d / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float a = y[i], b = y[i + half], c = cs[i], s = cs[half + i];
        out[i] = a * c - b * s;
        out[i + half] = a * s + b * c;
    }
    if (is_q) return;  // block-uniform
    __syncthreads();
    if (threadIdx.x < VELOX_WARP) {
        const size_t prow = static_cast<size_t>(dst[r]) * kv_heads + (g - heads);
        kv_store_row<FMT, PER>(z, kp + prow * rb, d, lane, norm, KvRot<FMT>::k);
    }
}

template <int FMT>
int qk_norm_rope_kvq_launch(const float* qkv, const float* qn, const float* kn, const float* table, float* q_out,
                            unsigned char* kp, unsigned char* vp, const uint32_t* dst, int rows, int heads,
                            int kv_heads, int d, float eps, float norm) {
    const dim3 grid(rows, heads + 2 * kv_heads);
    const int threads = d >= 128 ? 128 : d;  // d is a power of two >= 32
    if (d <= 32)
        qk_norm_rope_kvq_kernel<FMT, 1><<<grid, threads>>>(qkv, qn, kn, table, q_out, kp, vp, dst, heads, kv_heads, d, eps, norm);
    else if (d <= 64)
        qk_norm_rope_kvq_kernel<FMT, 2><<<grid, threads>>>(qkv, qn, kn, table, q_out, kp, vp, dst, heads, kv_heads, d, eps, norm);
    else if (d <= 128)
        qk_norm_rope_kvq_kernel<FMT, 4><<<grid, threads>>>(qkv, qn, kn, table, q_out, kp, vp, dst, heads, kv_heads, d, eps, norm);
    else
        qk_norm_rope_kvq_kernel<FMT, 8><<<grid, threads>>>(qkv, qn, kn, table, q_out, kp, vp, dst, heads, kv_heads, d, eps, norm);
    return velox_launch_status();
}

constexpr int kRqWarps = 4, kRqMaxGroup = 8;

// Lane `lane`'s elements x[e] = row[lane * PER + e] of a packed row (d == 32 * PER): one vector
// load and branch-free conversion (the f16 exponent trick of kv_dequant_chunk; products of a code
// and its scale are exact, so this equals the reference decode).
template <int FMT, int PER>
__device__ __forceinline__ void kv_load_contig(const unsigned char* __restrict__ row, int d, int lane,
                                               float (&x)[PER]) {
    const int e0 = lane * PER;
    if (FMT == VELOX_KV_BF16) {
        if (PER == 1) {
            x[0] = kv_bf16_to_f32(reinterpret_cast<const unsigned short*>(row)[e0]);
        } else {
#pragma unroll
            for (int j = 0; j < PER / 2; ++j) {
                const unsigned w = reinterpret_cast<const unsigned*>(row)[e0 / 2 + j];
                x[2 * j] = __uint_as_float(w << 16);
                x[2 * j + 1] = __uint_as_float(w & 0xffff0000u);
            }
        }
    } else if (FMT == VELOX_KV_FP8) {
        const float s = *reinterpret_cast<const float*>(row + d) * 256.0f;
        if (PER >= 4) {
#pragma unroll
            for (int j = 0; j < PER / 4; ++j) {
                const unsigned w = reinterpret_cast<const unsigned*>(row)[e0 / 4 + j];
                const float2 a = kv_e4m3x2_f16_scaled(w), b = kv_e4m3x2_f16_scaled(w >> 16);
                x[4 * j] = a.x * s, x[4 * j + 1] = a.y * s, x[4 * j + 2] = b.x * s, x[4 * j + 3] = b.y * s;
            }
        } else {
            const unsigned w = PER == 2 ? reinterpret_cast<const unsigned short*>(row)[lane] : row[lane];
            const float2 a = kv_e4m3x2_f16_scaled(w);
            x[0] = a.x * s;
            if (PER == 2) x[PER - 1] = a.y * s;
        }
    } else {  // NVFP4: PER / 2 code bytes per lane, all in one group of 16 (PER <= 16)
        const float s = kv_e4m3_to_f32(row[d / 2 + e0 / 16]) * 16384.0f;
        if (PER == 1) {
            const unsigned byte = row[lane >> 1];
            x[0] = kv_e2m1_to_f32((lane & 1) ? byte >> 4 : byte & 15u) * (s * 0x1p-14f);
        } else {
            unsigned w;
            if (PER == 2) w = row[lane];
            else if (PER == 4) w = reinterpret_cast<const unsigned short*>(row)[lane];
            else w = reinterpret_cast<const unsigned*>(row)[lane];
#pragma unroll
            for (int j = 0; j < PER / 2; ++j) {
                const float2 a = kv_e2m1x2_f16_scaled(w >> (8 * j));
                x[2 * j] = a.x * s, x[2 * j + 1] = a.y * s;
            }
        }
    }
}

// attention_ranges_kernel over packed rows: block (row, kv head), the group's query heads together
// (rotated when K is) so each K / V row is dequantized once per warp; warps split the keys with an
// online softmax and combine through shared memory; with rotated V the result is un-rotated.
template <int FMT, int PER>
__global__ void __launch_bounds__(kRqWarps * 32)
    attention_ranges_kvq_kernel(const float* __restrict__ q, const unsigned char* __restrict__ k,
                                const unsigned char* __restrict__ v, float* __restrict__ out,
                                const uint32_t* __restrict__ ranges, int heads, int kv_heads, int d, float scale,
                                float norm) {
    const int r = blockIdx.x, kh = blockIdx.y, g = heads / kv_heads;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const long long start = ranges[2 * r], len = ranges[2 * r + 1];
    const size_t rb = static_cast<size_t>(kv_row_bytes(FMT, d));
    __shared__ float sm_m[kRqWarps][kRqMaxGroup], sm_l[kRqWarps][kRqMaxGroup];
    __shared__ float sm_acc[kRqWarps][kRqMaxGroup][PER * 32];
    __shared__ float sm_q[kRqMaxGroup][PER * 32];
    // Scaled (and rotated, when K is) query heads, computed in the Hadamard layout (element
    // lane + 32p) by warp hg % kRqWarps, then read back contiguously (element lane * PER + e) to
    // match kv_load_contig.
    for (int hg = warp; hg < g; hg += kRqWarps) {
        float t[PER];
        kvq_load_query<FMT, PER>(q + (static_cast<long long>(r) * heads + kh * g + hg) * d, true, d, lane, scale,
                                 norm, t);
#pragma unroll
        for (int p = 0; p < PER; ++p) sm_q[hg][lane + 32 * p] = t[p];
    }
    __syncthreads();
    float qv[kRqMaxGroup][PER], acc[kRqMaxGroup][PER], m[kRqMaxGroup], l[kRqMaxGroup];
#pragma unroll
    for (int hg = 0; hg < kRqMaxGroup; ++hg) {
        m[hg] = -INFINITY, l[hg] = 0.0f;
#pragma unroll
        for (int e = 0; e < PER; ++e) {
            acc[hg][e] = 0.0f;
            qv[hg][e] = hg < g ? sm_q[hg][lane * PER + e] : 0.0f;
        }
    }
    for (long long j = warp; j < len; j += kRqWarps) {
        const size_t off = (static_cast<size_t>(start + j) * kv_heads + kh) * rb;
        float kk[PER], vv[PER];
        kv_load_contig<FMT, PER>(k + off, d, lane, kk);
        kv_load_contig<FMT, PER>(v + off, d, lane, vv);
#pragma unroll
        for (int hg = 0; hg < kRqMaxGroup; ++hg) {
            if (hg >= g) break;
            float sc = 0.0f;
#pragma unroll
            for (int e = 0; e < PER; ++e) sc += qv[hg][e] * kk[e];
            sc = velox_warp_sum(sc);
            const float mn = fmaxf(m[hg], sc), c = __expf(m[hg] - mn), p = __expf(sc - mn);
            l[hg] = l[hg] * c + p;
#pragma unroll
            for (int e = 0; e < PER; ++e) acc[hg][e] = acc[hg][e] * c + p * vv[e];
            m[hg] = mn;
        }
    }
#pragma unroll
    for (int hg = 0; hg < kRqMaxGroup; ++hg) {
        if (hg >= g) break;
        if (lane == 0) sm_m[warp][hg] = m[hg], sm_l[warp][hg] = l[hg];
#pragma unroll
        for (int e = 0; e < PER; ++e) sm_acc[warp][hg][lane * PER + e] = acc[hg][e];  // by element index
    }
    __syncthreads();
    // Warp w merges heads w, w + kRqWarps, ...: lane holds elements lane + 32p (the Hadamard layout).
    for (int hg = warp; hg < g; hg += kRqWarps) {
        float mx = -INFINITY;
        for (int w = 0; w < kRqWarps; ++w) mx = fmaxf(mx, sm_m[w][hg]);
        float f[kRqWarps], lsum = 0.0f;
#pragma unroll
        for (int w = 0; w < kRqWarps; ++w) {
            f[w] = sm_m[w][hg] == -INFINITY ? 0.0f : __expf(sm_m[w][hg] - mx);
            lsum += sm_l[w][hg] * f[w];
        }
        float o[PER];
#pragma unroll
        for (int e = 0; e < PER; ++e) {
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < kRqWarps; ++w) a += sm_acc[w][hg][lane + 32 * e] * f[w];
            o[e] = a / lsum;
        }
        if (KvRot<FMT>::v) kv_hadamard<PER>(o, lane, norm);
        const size_t o_off = (static_cast<size_t>(r) * heads + kh * g + hg) * d;
#pragma unroll
        for (int e = 0; e < PER; ++e) out[o_off + lane + 32 * e] = o[e];
    }
}

template <int FMT>
int attention_ranges_kvq_launch(const float* q, const unsigned char* k, const unsigned char* v, float* out,
                                const uint32_t* ranges, int rows, int heads, int kv_heads, int d, float norm) {
    const dim3 grid(rows, kv_heads);
    const float scale = rsqrtf(static_cast<float>(d));
    if (d == 32)
        attention_ranges_kvq_kernel<FMT, 1><<<grid, kRqWarps * 32>>>(q, k, v, out, ranges, heads, kv_heads, d, scale, norm);
    else if (d == 64)
        attention_ranges_kvq_kernel<FMT, 2><<<grid, kRqWarps * 32>>>(q, k, v, out, ranges, heads, kv_heads, d, scale, norm);
    else if (d == 128)
        attention_ranges_kvq_kernel<FMT, 4><<<grid, kRqWarps * 32>>>(q, k, v, out, ranges, heads, kv_heads, d, scale, norm);
    else
        attention_ranges_kvq_kernel<FMT, 8><<<grid, kRqWarps * 32>>>(q, k, v, out, ranges, heads, kv_heads, d, scale, norm);
    return velox_launch_status();
}

}  // namespace

// Packed pools need head_dim a power of two in 32..256 (validated by velox_core::check).
VELOX_API int velox_portable_qk_norm_rope_kvq(const float* qkv, const float* qn, const float* kn, const float* table,
                                              float* q_out, unsigned char* kp, unsigned char* vp,
                                              const uint32_t* dst, int rows, int heads, int kv_heads, int d, float eps,
                                              int format, float norm) {
    if (rows == 0) return 0;
    if (d < 32 || d > 256 || (d & (d - 1)) != 0 || rows > 65535) return VELOX_ERR_UNSUPPORTED;
    switch (format) {
        case VELOX_KV_BF16:
            return qk_norm_rope_kvq_launch<VELOX_KV_BF16>(qkv, qn, kn, table, q_out, kp, vp, dst, rows, heads, kv_heads, d, eps, norm);
        case VELOX_KV_FP8:
            return qk_norm_rope_kvq_launch<VELOX_KV_FP8>(qkv, qn, kn, table, q_out, kp, vp, dst, rows, heads, kv_heads, d, eps, norm);
        case VELOX_KV_NVFP4:
            return qk_norm_rope_kvq_launch<VELOX_KV_NVFP4>(qkv, qn, kn, table, q_out, kp, vp, dst, rows, heads, kv_heads, d, eps, norm);
        default: return VELOX_ERR_UNSUPPORTED;
    }
}

VELOX_API int velox_portable_attention_ranges_kvq(const float* q, const unsigned char* k, const unsigned char* v,
                                                  float* out, const uint32_t* ranges, int rows, int heads,
                                                  int kv_heads, int d, int format, float norm) {
    if (rows == 0) return 0;
    if (d < 32 || d > 256 || (d & (d - 1)) != 0 || kv_heads <= 0 || heads % kv_heads != 0 ||
        heads / kv_heads > kRqMaxGroup || rows > 65535)
        return VELOX_ERR_UNSUPPORTED;
    switch (format) {
        case VELOX_KV_BF16:
            return attention_ranges_kvq_launch<VELOX_KV_BF16>(q, k, v, out, ranges, rows, heads, kv_heads, d, norm);
        case VELOX_KV_FP8:
            return attention_ranges_kvq_launch<VELOX_KV_FP8>(q, k, v, out, ranges, rows, heads, kv_heads, d, norm);
        case VELOX_KV_NVFP4:
            return attention_ranges_kvq_launch<VELOX_KV_NVFP4>(q, k, v, out, ranges, rows, heads, kv_heads, d, norm);
        default: return VELOX_ERR_UNSUPPORTED;
    }
}

// ---- kv_gather: the rows a QSA selection names, copied into a compact K/V pair ----

namespace {

// One warp per selection entry: its K row then its V row as `words` words each (16-byte words
// when the row width and every base allow, else 4-byte ones). Rows below `split` come from the far
// pair (streamed KV: pinned host memory, PCIe reads); the 32 lanes keep a whole row's words in
// flight at once.
template <typename W>
__global__ void kv_gather_kernel(const W* __restrict__ k, const W* __restrict__ v, const W* __restrict__ kf,
                                 const W* __restrict__ vf, const int* __restrict__ sel, W* __restrict__ ko,
                                 W* __restrict__ vo, int* __restrict__ so, long long n, int words, long long split,
                                 const long long* __restrict__ pp) {
    if (pp != nullptr) {
        k = reinterpret_cast<const W*>(pp[0]);
        v = reinterpret_cast<const W*>(pp[1]);
        kf = reinterpret_cast<const W*>(pp[2]);
        vf = reinterpret_cast<const W*>(pp[3]);
        split = pp[4];
    }
    const long long i = static_cast<long long>(blockIdx.x) * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP;
    if (i >= n) return;
    const int lane = threadIdx.x % VELOX_WARP;
    const int p = sel[i];
    if (lane == 0) so[i] = p < 0 ? p : static_cast<int>(i);
    if (p < 0) return;
    const bool far = p < split;
    const W* ks = (far ? kf : k) + static_cast<long long>(p) * words;
    const W* vs = (far ? vf : v) + static_cast<long long>(p) * words;
    W* kd = ko + i * words;
    W* vd = vo + i * words;
    for (int w = lane; w < 2 * words; w += VELOX_WARP) {
        if (w < words)
            kd[w] = ks[w];
        else
            vd[w - words] = vs[w - words];
    }
}

constexpr int kGatherWarps = 8;

template <typename W>
int kv_gather_launch(const void* k, const void* v, const void* kf, const void* vf, const float* sel, void* ko,
                     void* vo, float* so, long long n, int words, long long split, const long long* params) {
    const long long grid = (n + kGatherWarps - 1) / kGatherWarps;
    if (grid > 0x7fffffffLL) return VELOX_ERR_UNSUPPORTED;
    kv_gather_kernel<W><<<static_cast<unsigned>(grid), kGatherWarps * VELOX_WARP>>>(
        static_cast<const W*>(k), static_cast<const W*>(v), static_cast<const W*>(kf), static_cast<const W*>(vf),
        reinterpret_cast<const int*>(sel), static_cast<W*>(ko), static_cast<W*>(vo), reinterpret_cast<int*>(so), n,
        words, split, params);
    return velox_launch_status();
}

}  // namespace

// Rows of `row_slots` f32 slots. params: null, or device [k, v, k_far, v_far, split] staged by a
// graph step. `wide`: the caller checked every base (here and in each replay) is 16-byte aligned
// and row_slots a multiple of 4.
VELOX_API int velox_portable_kv_gather(const void* k, const void* v, const void* k_far, const void* v_far,
                                       const float* sel, void* k_out, void* v_out, float* sel_out, long long n,
                                       int row_slots, long long split, int wide, const long long* params) {
    if (n <= 0) return 0;
    if (wide)
        return kv_gather_launch<uint4>(k, v, k_far, v_far, sel, k_out, v_out, sel_out, n, row_slots / 4, split,
                                       params);
    return kv_gather_launch<float>(k, v, k_far, v_far, sel, k_out, v_out, sel_out, n, row_slots, split, params);
}

// ---- DSpine2's prefix read: sparse attention over a position list, with its log-sum-exp ----
// The grouped sparse kernel's split partials ([m, l, acc] per (token, head, split)) merged into the
// output (back through the Hadamard transform when V rows are rotated) and lse = m + log(l) of the
// scaled scores (-1e30 when no key was visible).

namespace {
// One block of 256 threads per (token, head): the parts' weights first, all at once, then a thread
// per output dim sums the parts (its loads independent of each other).
constexpr int kDsp2MaxSplits = 128;

template <int FMT, int PER>
__global__ void dsp2_prefix_merge_kernel(const float* __restrict__ part, float* __restrict__ out,
                                         float* __restrict__ lse, int splits, float norm) {
    constexpr int D = PER * VELOX_WARP;
    __shared__ float w[kDsp2MaxSplits], x[D], s_mx;
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid % VELOX_WARP, warp = tid / VELOX_WARP;
    const float* src = part + static_cast<size_t>(r) * splits * (2 + D);
    const bool mine = tid < splits;
    const float m = mine ? src[tid * (2 + D)] : -INFINITY, l0 = mine ? src[tid * (2 + D) + 1] : 0.0f;
    float mx = velox_warp_max(m);
    if (lane == 0) x[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        mx = velox_warp_max(lane < PER ? x[lane] : -INFINITY);
        if (lane == 0) s_mx = mx;
    }
    __syncthreads();
    mx = s_mx;
    const float wt = m == -INFINITY ? 0.0f : expf(m - mx);
    if (mine) w[tid] = wt;
    const float lw = velox_warp_sum(wt * l0);
    if (lane == 0) x[warp] = lw;
    __syncthreads();
    float l = 0.0f, acc = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) l += x[i];
    __syncthreads();
#pragma unroll 8
    for (int s = 0; s < splits; ++s) {
        // A part no key was visible in left its values unwritten.
        const float v = src[s * (2 + D) + 2 + tid], ws = w[s];
        acc += ws == 0.0f ? 0.0f : ws * v;
    }
    x[tid] = l > 0.0f ? acc / l : 0.0f;
    __syncthreads();
    float o[PER];
#pragma unroll
    for (int p = 0; p < PER; ++p) o[p] = warp == 0 || KvRot<FMT>::v ? x[lane + p * VELOX_WARP] : 0.0f;
    if (KvRot<FMT>::v) kv_hadamard<PER>(o, lane, norm);
    out[static_cast<size_t>(r) * D + tid] = KvRot<FMT>::v ? o[warp] : x[tid];
    if (tid == 0) lse[r] = l > 0.0f ? mx + logf(l) : -1e30f;
}

// The drafter's rows all attend to the same positions, so one block reads a tile of 32 keys once for
// every query of its kv head: up to kDsp2Q = 7 rows x 8 heads. The selection is cut fine enough that
// a block sees a tile or two; blocks without a visible key leave at once. Scores and value sums run
// on tensor cores in bf16 (as the reference does), sums in f32: each of the 8 warps scores 16 queries
// by 16 keys and sums 32 output dims of all the queries.
constexpr int kDsp2Keys = 32, kDsp2Q = 56, kDsp2QPad = 64, kDsp2Threads = 256;

// c[16, 8] += a[16, 16] . b[16, 8] (bf16 inputs, f32 sums).
__device__ __forceinline__ void dsp2_mma(float (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int FMT, int PER>
__global__ void __launch_bounds__(kDsp2Threads)
dsp2_prefix_kernel(const float* __restrict__ q, const unsigned char* __restrict__ k,
                   const unsigned char* __restrict__ v, const float* __restrict__ sel, int sel_len,
                   float* __restrict__ part, int tokens, int heads, int kv_heads, float scale, float norm,
                   int splits) {
    constexpr int D = PER * VELOX_WARP, WARPS = kDsp2Threads / VELOX_WARP, QT = kDsp2QPad / 16;
    static_assert(D == kDsp2Threads && WARPS == 8, "one output dim a thread");
    extern __shared__ float4 sm4[];
    float* ss = reinterpret_cast<float*>(sm4);                                  // [64][32] scores
    unsigned short* qs = reinterpret_cast<unsigned short*>(ss + kDsp2QPad * kDsp2Keys);  // [64][D]
    unsigned short* ks = qs + kDsp2QPad * D;                                    // [32][D]
    unsigned short* vs = ks + kDsp2Keys * D;                                    // [16][D][2]: key pairs
    unsigned short* ps = vs + kDsp2Keys * D;                                    // [64][32] probabilities
    __shared__ float s_m[kDsp2QPad], s_l[kDsp2QPad], s_corr[kDsp2QPad];
    __shared__ int js[kDsp2Keys];
    const int kvh = blockIdx.x, split = blockIdx.y, tid = threadIdx.x;
    const int warp = tid / VELOX_WARP, lane = tid % VELOX_WARP;
    const int group = heads / kv_heads, nq = tokens * group;
    const size_t rb = static_cast<size_t>(kv_row_bytes(FMT, D));
    // Query g is head kvh * group + g % group of row g / group.
    const auto query = [&](int g) { return static_cast<size_t>(g / group) * heads + kvh * group + g % group; };
    const int per = (sel_len + splits - 1) / splits;
    const int i0 = split * per, i1 = min(sel_len, i0 + per);
    bool any = false;
    for (int i = i0 + tid; i < i1; i += kDsp2Threads) any |= static_cast<int>(__float_as_uint(sel[i])) >= 0;
    if (!__syncthreads_or(any)) {
        if (tid < nq) {
            float* dst = part + (query(tid) * splits + split) * (2 + D);
            dst[0] = -INFINITY;
            dst[1] = 0.0f;
        }
        return;
    }
    for (int g = warp; g < kDsp2QPad; g += WARPS) {
        float qr[PER];
#pragma unroll
        for (int p = 0; p < PER; ++p) qr[p] = 0.0f;
        if (g < nq) kvq_load_query<FMT, PER>(q + query(g) * D, true, D, lane, scale, norm, qr);
#pragma unroll
        for (int p = 0; p < PER; ++p) qs[g * D + lane + p * VELOX_WARP] = kv_f32_to_bf16(qr[p]);
    }
    if (tid < kDsp2QPad) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    // Patch coordinates of m16n8k16: rows mr and mr + 8, pair column mc of 8 (16 for the high half).
    const int mr = lane / 4, mc = (lane % 4) * 2;
    // This warp's output dims: 4 columns groups of 8 for each of the 4 query tiles.
    float acc[QT][4][4];
#pragma unroll
    for (int t = 0; t < QT; ++t)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[t][n][c] = 0.0f;
    for (int i = i0; i < i1; i += kDsp2Keys) {
        __syncthreads();
        if (tid < kDsp2Keys) js[tid] = i + tid < i1 ? static_cast<int>(__float_as_uint(sel[i + tid])) : -1;
        __syncthreads();
        for (int r = warp; r < kDsp2Keys; r += WARPS) {
            const int j = js[r];
            float kx[PER], vx[PER];
            if (j >= 0) {
                const size_t row = (static_cast<size_t>(j) * kv_heads + kvh) * rb;
                kv_load_lane<FMT, PER>(k + row, D, lane, kx);
                kv_load_lane<FMT, PER>(v + row, D, lane, vx);
            } else {
#pragma unroll
                for (int p = 0; p < PER; ++p) kx[p] = vx[p] = 0.0f;
            }
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                const int d = lane + p * VELOX_WARP;
                ks[r * D + d] = kv_f32_to_bf16(kx[p]);
                vs[((r / 2) * D + d) * 2 + (r & 1)] = kv_f32_to_bf16(vx[p]);
            }
        }
        __syncthreads();
        {
            // Warp w: query tile w / 2, key tiles 2 (w % 2) and 2 (w % 2) + 1.
            const int qt = warp / 2, kt = (warp % 2) * 2;
            float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const unsigned* q32 = reinterpret_cast<const unsigned*>(qs + (qt * 16 + mr) * D);
            const unsigned* k32 = reinterpret_cast<const unsigned*>(ks + (kt * 8 + mr) * D);
#pragma unroll 4
            for (int d = 0; d < D; d += 16) {
                const int lo = (d + mc) / 2, hi = lo + 4;
                const unsigned a[4] = {q32[lo], q32[4 * D + lo], q32[hi], q32[4 * D + hi]};
                const unsigned b0[2] = {k32[lo], k32[hi]}, b1[2] = {k32[4 * D + lo], k32[4 * D + hi]};
                dsp2_mma(c0, a, b0);
                dsp2_mma(c1, a, b1);
            }
            float* dst = ss + (qt * 16 + mr) * kDsp2Keys + kt * 8 + mc;
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                const bool ok0 = js[kt * 8 + mc + o] >= 0, ok1 = js[kt * 8 + 8 + mc + o] >= 0;
                dst[o] = ok0 ? c0[o] : -INFINITY;
                dst[8 * kDsp2Keys + o] = ok0 ? c0[2 + o] : -INFINITY;
                dst[8 + o] = ok1 ? c1[o] : -INFINITY;
                dst[8 * kDsp2Keys + 8 + o] = ok1 ? c1[2 + o] : -INFINITY;
            }
        }
        __syncthreads();
        for (int g = warp; g < kDsp2QPad; g += WARPS) {
            const float x = ss[g * kDsp2Keys + lane];
            const float tmax = velox_warp_max(x);
            const float m_old = s_m[g];
            float corr = 1.0f, p = 0.0f, m_new = m_old;
            if (tmax != -INFINITY) {
                m_new = fmaxf(m_old, tmax);
                corr = expf(m_old - m_new);
                p = x == -INFINITY ? 0.0f : expf(x - m_new);
            }
            const float psum = velox_warp_sum(p);
            ps[g * kDsp2Keys + lane] = kv_f32_to_bf16(p);
            __syncwarp();
            if (lane == 0) {
                s_l[g] = s_l[g] * corr + psum;
                s_m[g] = m_new;
                s_corr[g] = corr;
            }
            __syncwarp();
        }
        __syncthreads();
        unsigned bv[4][2][2];
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned* v32 = reinterpret_cast<const unsigned*>(vs) + warp * VELOX_WARP + n * 8 + mr;
                bv[n][h][0] = v32[(h * 8 + mc / 2) * D];
                bv[n][h][1] = v32[(h * 8 + 4 + mc / 2) * D];
            }
#pragma unroll
        for (int t = 0; t < QT; ++t) {
            const float r0 = s_corr[t * 16 + mr], r1 = s_corr[t * 16 + mr + 8];
#pragma unroll
            for (int n = 0; n < 4; ++n) acc[t][n][0] *= r0, acc[t][n][1] *= r0, acc[t][n][2] *= r1, acc[t][n][3] *= r1;
            const unsigned* p32 = reinterpret_cast<const unsigned*>(ps + (t * 16 + mr) * kDsp2Keys);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lo = h * 8 + mc / 2, hi = lo + 4, dn = 4 * kDsp2Keys;
                const unsigned a[4] = {p32[lo], p32[dn + lo], p32[hi], p32[dn + hi]};
#pragma unroll
                for (int n = 0; n < 4; ++n) dsp2_mma(acc[t][n], a, bv[n][h]);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < QT; ++t)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int g = t * 16 + mr + half * 8;
            if (g >= nq) continue;
            float* dst = part + (query(g) * splits + split) * (2 + D) + 2 + warp * VELOX_WARP + mc;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                dst[n * 8] = acc[t][n][half * 2];
                dst[n * 8 + 1] = acc[t][n][half * 2 + 1];
            }
        }
    if (tid < nq) {
        float* dst = part + (query(tid) * splits + split) * (2 + D);
        dst[0] = s_m[tid];
        dst[1] = s_l[tid];
    }
}

template <int FMT>
int dsp2_prefix(const float* q, const unsigned char* k, const unsigned char* v, const float* sel, int sel_len,
                float* out, float* lse, float* part, int splits, int tokens, int heads, int kv_heads, float scale,
                float norm) {
    constexpr int PER = 8, D = 256;
    if (heads % kv_heads != 0 || tokens * (heads / kv_heads) > kDsp2Q || splits < 2 ||
        splits > kDsp2MaxSplits) return VELOX_ERR_UNSUPPORTED;
    constexpr size_t smem = static_cast<size_t>(kDsp2QPad) * kDsp2Keys * 6 + (kDsp2QPad + 2 * kDsp2Keys) * D * 2;
    static std::once_flag once;
    std::call_once(once, [] {
        cudaFuncSetAttribute(dsp2_prefix_kernel<FMT, PER>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem));
    });
    dsp2_prefix_kernel<FMT, PER><<<dim3(kv_heads, splits), kDsp2Threads, smem>>>(
        q, k, v, sel, sel_len, part, tokens, heads, kv_heads, scale, norm, splits);
    if (const int e = velox_launch_status()) return e;
    dsp2_prefix_merge_kernel<FMT, PER><<<tokens * heads, D>>>(part, out, lse, splits, norm);
    return velox_launch_status();
}
}  // namespace

VELOX_API int velox_dspine2_prefix(const float* q, const unsigned char* k, const unsigned char* v, const float* sel,
                                   int sel_len, float* out, float* lse, float* part, int splits, int tokens,
                                   int heads, int kv_heads, int head_dim, float scale, int format, float norm) {
    if (head_dim != 256) return VELOX_ERR_UNSUPPORTED;
    switch (format) {
        case VELOX_KV_F32:
            return dsp2_prefix<VELOX_KV_F32>(q, k, v, sel, sel_len, out, lse, part, splits, tokens, heads, kv_heads, scale, norm);
        case VELOX_KV_BF16:
            return dsp2_prefix<VELOX_KV_BF16>(q, k, v, sel, sel_len, out, lse, part, splits, tokens, heads, kv_heads, scale, norm);
        case VELOX_KV_FP8:
            return dsp2_prefix<VELOX_KV_FP8>(q, k, v, sel, sel_len, out, lse, part, splits, tokens, heads, kv_heads, scale, norm);
        case VELOX_KV_NVFP4:
            return dsp2_prefix<VELOX_KV_NVFP4>(q, k, v, sel, sel_len, out, lse, part, splits, tokens, heads, kv_heads, scale, norm);
        default: return VELOX_ERR_UNSUPPORTED;
    }
}
