// Wide linears, routed experts and prefill attention of the kernel set every card shares (Backend::on_shared_kernels): int8
// tensor cores, chosen because an integer product is exact. Floating-point tensor cores leave the order of
// their sums to the hardware, so two card generations may round apart; s8 x s8 -> s32 cannot, and the few
// f32 operations around it are IEEE in an order the code fixes. Every card gives the same bits.
//
//  * Activations (ActQuant::Int8G256): rounded to bf16, then int8 per token and 256 values.
//  * Weights: 16 values share a scale. An NVFP4 code is an integer in halves (0 .. 12), exact, times the
//    block's own scale. An FP8 value becomes an integer in units of 2^-3 of the power of two under its
//    group's largest: exact down to 1/16 of that, rounded to nearest even below.
//  * y = post * sum over 256-value groups of sx * (sum over 16-value groups of sw * (int8 dot product)),
//    both sums in ascending order. No sum crosses tokens or output rows, so a result does not depend on
//    which others share its tile.
//
// mma.m16n8k16.s8 is one scale group per step. It is inline PTX, which portable code otherwise avoids: a
// port without it can form the same integers with plain loops and get the same results.
#include <stdint.h>
#include <stdlib.h>

#include <mutex>
#include <unordered_map>

#include "velox_common.cuh"

namespace {

constexpr int kFp8 = 2, kNvfp4 = 0;  // format codes (portable.rs format_code), checked by the launchers
constexpr int kN = 64, kK = 64;      // output rows of a block; columns of a step (four scale groups)

__host__ __device__ __forceinline__ long long align256(long long x) { return (x + 255) / 256 * 256; }

// The integer 0 biased so that its bits are the float 1.5 * 2^23: s32 sums below 2^22 become f32 by one
// exact subtraction.
constexpr int kBias = 0x4B400000;
constexpr float kBiasF = 12582912.0f;

__device__ __forceinline__ void mma_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b));
}

// E4M3 bits (sign ignored by callers that want magnitudes) to f32, exact.
__device__ __forceinline__ float e4m3(uint32_t b) {
    return __uint_as_float(((b & 0x80u) << 24) | ((b & 0x7fu) << 20)) * 0x1p120f;
}

__device__ __forceinline__ float bf16_at(const uint8_t* p) {
    return __uint_as_float((static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8)) << 16);
}

// The byte of row r, 16-value block b (of a row of k values) in an NVFP4 scale plane (128 x 4 tiles).
__device__ __forceinline__ long long nv_scale_offset(long long r, long long b, long long k) {
    return r / 128 * (k / 64) * 512 + b / 4 * 512 + r % 32 * 16 + r % 128 / 32 * 4 + b % 4;
}

// Four NVFP4 codes (the low 16 bits) to four signed bytes, in halves.
__device__ __forceinline__ uint32_t nv_bytes(uint32_t codes) {
    const uint32_t mag = codes & 0x7777u;
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, mag);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, mag);
    const uint32_t mask = __byte_perm(0x0000FF00u, 0u, (codes >> 3) & 0x1111u);
    return (pos & ~mask) | (neg & mask);
}

// A weight matrix: rows [row_begin, ..) of `base` in format F, k values a row.
struct Mat {
    const uint8_t* base;
    long long n, k, row_begin;
};

// What follows the integer products of an output row: FP8's row scale, NVFP4's divisor.
template <int F>
__device__ __forceinline__ float post_scale(const Mat& w, long long r) {
    if (F == kFp8) return bf16_at(w.base + align256(w.n * w.k) + 2 * (w.row_begin + r));
    return 1.0f / *reinterpret_cast<const float*>(w.base + align256(w.n * w.k / 2) + w.n * w.k / 16);
}

// The raw codes of 16 values, fetched one step ahead of their use.
struct Raw {
    uint4 w;
    uint32_t scale;
};
template <int F>
__device__ __forceinline__ Raw fetch(const Mat& w, long long r, long long col) {
    const long long row = w.row_begin + r;
    Raw v = {};
    if (F == kFp8) {
        v.w = *reinterpret_cast<const uint4*>(w.base + row * w.k + col);
    } else {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(w.base + (row * w.k + col) / 2);
        v.w.x = p[0], v.w.y = p[1];
        v.scale = w.base[align256(w.n * w.k / 2) + nv_scale_offset(row, col / 16, w.k)];
    }
    return v;
}

// 16 values as bytes q[j] (values 4 j .. 4 j + 3) and their scale.
template <int F>
__device__ __forceinline__ float to_int8(const Raw& v, uint32_t (&q)[4]) {
    if (F != kFp8) {
        q[0] = nv_bytes(v.w.x), q[1] = nv_bytes(v.w.x >> 16);
        q[2] = nv_bytes(v.w.y), q[3] = nv_bytes(v.w.y >> 16);
        return 0.5f * e4m3(v.scale);
    }
    const uint32_t u[4] = {v.w.x, v.w.y, v.w.z, v.w.w};
    uint32_t top = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) top = max(top, (u[j] >> (8 * i)) & 0x7fu);
    // The group's largest value lies in [2^p, 2^(p + 1)), p = e - 7 for its exponent field e (subnormals as
    // e = 1); the unit is 2^(p - 6), so it becomes 64 .. 120.
    const int p = max(static_cast<int>(top >> 3), 1) - 7;
    const float inv = __uint_as_float(static_cast<uint32_t>(6 - p + 127) << 23);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t b[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) b[i] = __float_as_uint(e4m3((u[j] >> (8 * i)) & 0xffu) * inv + kBiasF);  // exact product: a power of two
        q[j] = __byte_perm(__byte_perm(b[0], b[1], 0x0040), __byte_perm(b[2], b[3], 0x0040), 0x5410);
    }
    return __uint_as_float(static_cast<uint32_t>(p - 6 + 127) << 23);
}

// ---- Activations ------------------------------------------------------------------------------
//
// xq: [m][k] bytes, a step's 64 values stored as [4 quad positions][4 groups] words, so the thread at quad
// position j of an mma (values 4 j .. 4 j + 3 of every group) reads its four words as one uint4. sx:
// [m][k / 256]. One warp per 256 values.
// A warp's 256 values, eight a lane, to bytes at xq[0, 64) and their scale.
__device__ __forceinline__ void quantize_group(const float (&x)[8], int lane, uint32_t* xq, float* sx) {
    float v[8], amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __uint_as_float(static_cast<uint32_t>(velox_bf16_bits(x[i])) << 16);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = velox_warp_max(amax);
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    if (lane == 0) *sx = amax / 127.0f;
    uint32_t* out = xq + lane / 8 * 16;  // this lane's step
    const int word = lane % 8 * 2;       // of its 16 words, in value order
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t w = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            w |= (static_cast<uint32_t>(static_cast<int>(rintf(v[4 * h + i] * inv))) & 0xffu) << (8 * i);
        const int i = word + h;
        out[i % 4 * 4 + i / 4] = w;
    }
}

__global__ void quantize_kernel(const float* __restrict__ x, long long groups, uint32_t* __restrict__ xq,
                                float* __restrict__ sx) {
    const int lane = threadIdx.x % VELOX_WARP;
    for (long long g = static_cast<long long>(blockIdx.x) * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP;
         g < groups; g += static_cast<long long>(gridDim.x) * (blockDim.x / VELOX_WARP)) {
        const float4* p = reinterpret_cast<const float4*>(x + g * 256 + lane * 8);
        const float4 a = p[0], b = p[1];
        const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        quantize_group(v, lane, xq + g * 64, sx + g);
    }
}

void quantize(const float* x, long long m, long long k, uint32_t* xq, float* sx) {
    const long long groups = m * k / 256;
    quantize_kernel<<<velox_grid_1d(groups * VELOX_WARP, 256), 256>>>(x, groups, xq, sx);
}

// ---- The product ------------------------------------------------------------------------------

// Inputs of token i of a block: its quantized row.
struct Token {
    const uint4* xq;
    const float* sx;
};

// acc[a][n][t] += ... for MATS matrices over columns [k0, k1) (multiples of 256), a block of 4 P threads
// taking kN output rows n0 .. (those below `rows`) and P tokens (P = 16 or 64; token(i).xq null: none).
// Warp w owns rows 32 (w % 2) .. + 32 and tokens 16 (w / 2) .. + 16; thread i of it ends with the results of
// rows 16 R + i / 4 + 8 h and tokens 8 T + 2 (i % 4) + c of its share in acc[a][R][T][2 h + c].
template <int F, int MATS, int P, class TokenOf>
__device__ __forceinline__ void product(const Mat (&w)[MATS], int n0, long long rows, long long k0, long long k1,
                                        TokenOf token, float (&acc)[MATS][2][2][4]) {
    __shared__ uint4 Ws[MATS][kN][4];    // [row][quad position]: the step's four groups
    __shared__ float4 Ss[MATS][kN];      // [row]: their scales
    __shared__ uint4 Xs[P][4];
    const int t = threadIdx.x, lane = t % VELOX_WARP, warp = t / VELOX_WARP, quad = lane / 4, pos = lane % 4;
    const int r0 = warp % 2 * 32, t0 = warp / 2 * 16;
    constexpr int kPieces = P == 64 ? 1 : 4;  // 64 rows x 4 groups over 4 P threads
    const Token mine = token(t / 4);
    Token col[2][2];  // the tokens of this thread's results
#pragma unroll
    for (int T = 0; T < 2; ++T)
#pragma unroll
        for (int c = 0; c < 2; ++c) col[T][c] = token(t0 + 8 * T + 2 * pos + c);
    Raw next[MATS][kPieces];
    uint4 xnext = {};
    auto load = [&](long long k) {
#pragma unroll
        for (int a = 0; a < MATS; ++a)
#pragma unroll
            for (int p = 0; p < kPieces; ++p) {
                const int piece = t + p * 4 * P, r = piece / 4;
                next[a][p] = n0 + r < rows ? fetch<F>(w[a], n0 + r, k + piece % 4 * 16) : Raw{};
            }
        xnext = mine.xq != nullptr ? mine.xq[k / 16 + t % 4] : make_uint4(0u, 0u, 0u, 0u);
    };
    load(k0);
    float part[MATS][2][2][4] = {};
    for (long long k = k0; k < k1; k += kK) {
#pragma unroll
        for (int a = 0; a < MATS; ++a)
#pragma unroll
            for (int p = 0; p < kPieces; ++p) {
                const int piece = t + p * 4 * P, r = piece / 4, g = piece % 4;
                uint32_t q[4];
                const float s = to_int8<F>(next[a][p], q);
#pragma unroll
                for (int j = 0; j < 4; ++j) reinterpret_cast<uint32_t*>(&Ws[a][r][j])[g] = q[j];
                reinterpret_cast<float*>(&Ss[a][r])[g] = s;
            }
        Xs[t / 4][t % 4] = xnext;
        __syncthreads();
        if (k + kK < k1) load(k + kK);
        uint32_t b[2][4];
#pragma unroll
        for (int T = 0; T < 2; ++T) {
            const uint4 v = Xs[t0 + 8 * T + quad][pos];
            b[T][0] = v.x, b[T][1] = v.y, b[T][2] = v.z, b[T][3] = v.w;
        }
#pragma unroll
        for (int a = 0; a < MATS; ++a)
#pragma unroll
            for (int R = 0; R < 2; ++R) {
                const int r = r0 + 16 * R + quad;
                const uint4 lo = Ws[a][r][pos], hi = Ws[a][r + 8][pos];
                const float4 sl = Ss[a][r], sh = Ss[a][r + 8];
                const uint32_t a0[4] = {lo.x, lo.y, lo.z, lo.w}, a1[4] = {hi.x, hi.y, hi.z, hi.w};
                const float s0[4] = {sl.x, sl.y, sl.z, sl.w}, s1[4] = {sh.x, sh.y, sh.z, sh.w};
#pragma unroll
                for (int g = 0; g < 4; ++g)
#pragma unroll
                    for (int T = 0; T < 2; ++T) {
                        int c[4] = {kBias, kBias, kBias, kBias};
                        mma_s8(c, a0[g], a1[g], b[T][g]);
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            part[a][R][T][i] = fmaf(__int_as_float(c[i]) - kBiasF, i < 2 ? s0[g] : s1[g], part[a][R][T][i]);
                    }
            }
        if ((k + kK) % 256 == 0) {
#pragma unroll
            for (int T = 0; T < 2; ++T)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const float s = col[T][c].xq != nullptr ? col[T][c].sx[k / 256] : 0.0f;
#pragma unroll
                    for (int a = 0; a < MATS; ++a)
#pragma unroll
                        for (int R = 0; R < 2; ++R)
#pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                acc[a][R][T][2 * h + c] = fmaf(part[a][R][T][2 * h + c], s, acc[a][R][T][2 * h + c]);
                                part[a][R][T][2 * h + c] = 0.0f;
                            }
                }
        }
        __syncthreads();
    }
}

// The output row and token of result [R][T][i] of a thread (see product), inside its block.
__device__ __forceinline__ int row_of(int R, int i) {
    return threadIdx.x / VELOX_WARP % 2 * 32 + 16 * R + threadIdx.x % VELOX_WARP / 4 + 8 * (i / 2);
}
__device__ __forceinline__ int token_of(int T, int i) {
    return threadIdx.x / VELOX_WARP / 2 * 16 + 8 * T + threadIdx.x % 4 * 2 + i % 2;
}

// ---- linear -----------------------------------------------------------------------------------

template <int F>
__global__ void __launch_bounds__(256)
linear_kernel(const uint32_t* __restrict__ xq, const float* __restrict__ sx, Mat w, int rows, int m, long long k_split,
              float* __restrict__ y) {
    const int n0 = blockIdx.x * kN, m0 = blockIdx.y * 64;
    const long long k0 = blockIdx.z * k_split, k1 = min(k0 + k_split, w.k);
    const Mat mats[1] = {w};
    float acc[1][2][2][4] = {};
    product<F, 1, 64>(mats, n0, rows, k0, k1, [&](int i) {
        const long long r = m0 + i;
        return r < m ? Token{reinterpret_cast<const uint4*>(xq + r * w.k / 4), sx + r * w.k / 256} : Token{nullptr, nullptr};
    }, acc);
    y += static_cast<size_t>(blockIdx.z) * m * rows;
#pragma unroll
    for (int R = 0; R < 2; ++R)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = n0 + row_of(R, 2 * h);
            if (r >= rows) continue;
            const float post = post_scale<F>(w, r);
#pragma unroll
            for (int T = 0; T < 2; ++T)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int tk = m0 + token_of(T, c);
                    if (tk < m) y[static_cast<size_t>(tk) * rows + r] = acc[0][R][T][2 * h + c] * post;
                }
        }
}

__global__ void sum_splits_kernel(const float* __restrict__ part, int splits, long long n, float* __restrict__ y) {
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        float s = 0.0f;
        for (int z = 0; z < splits; ++z) s += part[z * n + i];
        y[i] = s;
    }
}

bool aligned(const void* p, int n) { return reinterpret_cast<uintptr_t>(p) % n == 0; }

// ---- experts ----------------------------------------------------------------------------------

struct Experts {
    const uint8_t* records;
    const uint8_t* slots;
    const float* map;  // i32 bits: slot of expert e, or negative
    long long record_bytes, slot_bytes;
    long long off[3];  // gate, up, down
    int width, hidden;
    bool local;  // `records` is the staging buffer: device memory
};

// Pairs of a job. A wide one decodes its weights once for 64 pairs: used while more than 32 of the expert's
// pairs are left, and always for an expert in system RAM (read over PCIe once per job).
constexpr int kNear = 16, kFar = 64;
__host__ __device__ __forceinline__ bool wide_job(bool here, int left) { return !here || left > 32; }
__host__ __device__ __forceinline__ int job_room(int experts, int pairs) { return experts + pairs / kNear + 1; }

__global__ void count_kernel(const float* __restrict__ ids, int pairs, int experts, int* __restrict__ counts) {
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < pairs; p += gridDim.x * blockDim.x) {
        const unsigned e = __float_as_uint(ids[p]);
        if (e < static_cast<unsigned>(experts)) atomicAdd(counts + e, 1);
    }
}

// Single thread: offsets (the sums of the counts below), cursors reset, and the jobs (expert, first pair):
// narrow ones from the front, wide ones from the back, -1 between.
__global__ void plan_kernel(const int* __restrict__ counts, const float* __restrict__ map, int* __restrict__ offsets,
                            int* __restrict__ cursor, int2* __restrict__ jobs, int experts, int room, bool local) {
    if (threadIdx.x != 0) return;
    int acc = 0, near = 0, far = room;
    for (int e = 0; e < experts; ++e) {
        offsets[e] = acc;
        cursor[e] = 0;
        acc += counts[e];
        const bool here = local || static_cast<int>(__float_as_uint(map[e])) >= 0;
        for (int p0 = 0; p0 < counts[e];) {
            const bool wide = wide_job(here, counts[e] - p0);
            jobs[wide ? --far : near++] = make_int2(e, p0);
            p0 += wide ? kFar : kNear;
        }
    }
    offsets[experts] = acc;
    for (int i = near; i < far; ++i) jobs[i].x = -1;
}

__global__ void fill_kernel(const float* __restrict__ ids, int pairs, int experts, const int* __restrict__ offsets,
                            int* __restrict__ cursor, int* __restrict__ list) {
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < pairs; p += gridDim.x * blockDim.x) {
        const unsigned e = __float_as_uint(ids[p]);
        if (e < static_cast<unsigned>(experts)) list[offsets[e] + atomicAdd(cursor + e, 1)] = p;
    }
}

// One job for kN output rows of its gate and up (MATS 2; pair p reads token p / k; out[p][r] =
// silu(gate_r . x) * (up_r . x)) or of its down (MATS 1; pair p reads row p).
template <int MATS, int P>
__global__ void __launch_bounds__(4 * P)
job_kernel(const uint32_t* __restrict__ xq, const float* __restrict__ sx, Experts d, const int* __restrict__ offsets,
           const int* __restrict__ list, const int2* __restrict__ jobs, int k, float* __restrict__ out) {
    const long long rows = MATS == 2 ? d.width : d.hidden, cols = MATS == 2 ? d.hidden : d.width;
    const int tiles = static_cast<int>((rows + kN - 1) / kN);
    const int2 job = jobs[blockIdx.x / tiles];
    const int e = job.x;
    if (e < 0) return;
    const int slot = static_cast<int>(__float_as_uint(d.map[e]));
    const int left = offsets[e + 1] - offsets[e] - job.y;
    if (wide_job(d.local || slot >= 0, left) != (P == kFar)) return;  // the other launch's
    const uint8_t* rec = slot >= 0 ? d.slots + static_cast<long long>(slot) * d.slot_bytes
                                   : d.records + static_cast<long long>(e) * d.record_bytes;
    Mat w[MATS];
#pragma unroll
    for (int a = 0; a < MATS; ++a) w[a] = Mat{rec + d.off[MATS == 2 ? a : 2], rows, cols, 0};
    const int* mine = list + offsets[e] + job.y;
    const int count = min(left, P), n0 = blockIdx.x % tiles * kN;
    float acc[MATS][2][2][4] = {};
    product<kNvfp4, MATS, P>(w, n0, rows, 0, cols, [&](int i) {
        if (i >= count) return Token{nullptr, nullptr};
        const long long r = MATS == 2 ? mine[i] / k : mine[i];
        return Token{reinterpret_cast<const uint4*>(xq + r * cols / 4), sx + r * cols / 256};
    }, acc);
    float post[MATS];
#pragma unroll
    for (int a = 0; a < MATS; ++a) post[a] = post_scale<kNvfp4>(w[a], 0);
#pragma unroll
    for (int R = 0; R < 2; ++R)
#pragma unroll
        for (int T = 0; T < 2; ++T)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = n0 + row_of(R, i), tk = token_of(T, i);
                if (r >= rows || tk >= count) continue;
                const float g = acc[0][R][T][i] * post[0];
                out[static_cast<size_t>(mine[tk]) * rows + r] =
                    MATS == 2 ? g / (1.0f + expf(-g)) * (acc[MATS - 1][R][T][i] * post[MATS - 1]) : g;
            }
}

__global__ void combine_kernel(const float* __restrict__ o, const float* __restrict__ w, int rows, int k, int hidden,
                               float* __restrict__ y) {
    const long long n = static_cast<long long>(rows) * hidden;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long r = i / hidden, c = i % hidden;
        float acc = 0.0f;
        for (int j = 0; j < k; ++j) acc = fmaf(w[r * k + j], o[(r * k + j) * hidden + c], acc);
        y[i] = acc;
    }
}

template <int MATS>
void launch_jobs(const uint32_t* xq, const float* sx, const Experts& d, const int* offsets, const int* list,
                 const int2* jobs, int room, int k, float* out) {
    const int blocks = ((MATS == 2 ? d.width : d.hidden) + kN - 1) / kN * room;
    job_kernel<MATS, kNear><<<blocks, 4 * kNear>>>(xq, sx, d, offsets, list, jobs, k, out);
    job_kernel<MATS, kFar><<<blocks, 4 * kFar>>>(xq, sx, d, offsets, list, jobs, k, out);
}

// ---- staging: experts in system RAM -----------------------------------------------------------
//
// The jobs above read a weight in small pieces, which PCIe serves slowly. So the experts a chunk selected that
// have no slot are first copied whole into a buffer of one record per expert, and the jobs read it as `records`.
// Two buffers alternate by layer: while layer l computes, a side stream fills layer l + 1's with the experts that
// layer selected last time. tags[e] names the layer whose record buf[e] holds (0: none); before a layer's jobs a
// pass in stream copies what the guess missed. Only where bytes are read from changes, never a result.
//
// The buffers are slots the expert cache lends (Backend::moe_lend_slots). A variant may stage there too, so the
// caller hands them over: velox_shared_moe_stage_take / _leave.
constexpr int kStageLayers = 128;

__global__ void stage_kernel(const uint8_t* __restrict__ records, const float* __restrict__ map,
                             const int* __restrict__ counts, int experts, long long record_bytes,
                             uint8_t* __restrict__ buf, unsigned* tags, unsigned tag) {
    for (int e = blockIdx.x; e < experts; e += gridDim.x) {
        if (static_cast<int>(__float_as_uint(map[e])) >= 0 || tags[e] == tag || counts[e] == 0) continue;
        const int4* src = reinterpret_cast<const int4*>(records + e * record_bytes);
        int4* dst = reinterpret_cast<int4*>(buf + e * record_bytes);
        for (long long i = threadIdx.x; i < record_bytes / 16; i += blockDim.x) dst[i] = src[i];
        __syncthreads();
        if (threadIdx.x == 0) tags[e] = tag;
        __syncthreads();
    }
}

struct StageLayer {
    unsigned tag;  // 1 + first-seen order of the layer's map
    const uint8_t* records;
    const float* next;  // the map of the layer that ran after this one
};

struct Stage {
    std::mutex mu;
    const uint8_t* slots = nullptr;  // null: none
    int experts = 0;
    long long record_bytes = 0;
    bool lent = false, mine = false;  // the cache lent the slots; the shared kernels hold them
    uint8_t* buf[2] = {};
    unsigned* tags[2] = {};
    int* seen = nullptr;  // [kStageLayers, experts]: selections of the layer's last chunk
    cudaStream_t side = nullptr;
    cudaEvent_t go = nullptr, ready[2] = {};
    bool pending[2] = {};
    std::unordered_map<const float*, StageLayer> layers;
    const float* last = nullptr;

    // Copies in flight land before anything queued from here on.
    int settle() {
        for (int b = 0; b < 2; ++b)
            if (pending[b]) {
                if (cudaError_t e = cudaStreamWaitEvent(cudaStreamPerThread, ready[b], 0)) return static_cast<int>(e);
                pending[b] = false;
            }
        return 0;
    }
};

Stage& stage() {
    static Stage s;
    return s;
}

bool capturing() {
    cudaStreamCaptureStatus c = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(cudaStreamPerThread, &c);
    return c != cudaStreamCaptureStatusNone;
}

bool host_mapped(const void* p) {
    cudaPointerAttributes a;
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return a.type == cudaMemoryTypeHost && a.devicePointer == p;
}

bool stage_ahead() {
    static const bool on = [] {
        const char* v = getenv("VELOX_SHARED_STAGE_AHEAD");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// The buffer to read as records for this chunk, its missing experts copied; null: read them in place.
const uint8_t* stage_layer(const uint8_t* records, const uint8_t* slots, const float* map, const int* counts,
                           int experts, long long record_bytes) {
    Stage& s = stage();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.mine || slots != s.slots || experts != s.experts || record_bytes != s.record_bytes || capturing() ||
        !host_mapped(records))
        return nullptr;
    auto it = s.layers.find(map);
    if (it == s.layers.end())
        it = s.layers.emplace(map, StageLayer{static_cast<unsigned>(s.layers.size() + 1), records, nullptr}).first;
    if (s.last != nullptr && s.last != map) s.layers[s.last].next = map;
    s.last = map;
    const StageLayer L = it->second;
    const int b = static_cast<int>(L.tag % 2);
    if (s.pending[b]) {
        cudaStreamWaitEvent(cudaStreamPerThread, s.ready[b], 0);
        s.pending[b] = false;
    }
    stage_kernel<<<64, 512>>>(records, map, counts, experts, record_bytes, s.buf[b], s.tags[b], L.tag);
    if (stage_ahead() && L.next != nullptr) {
        const StageLayer N = s.layers[L.next];
        const int nb = static_cast<int>(N.tag % 2);
        // Not from the last layer to the first: the pass may be the request's last.
        if (nb != b && !s.pending[nb] && N.tag > L.tag && N.tag <= kStageLayers) {
            // After what is queued so far (the previous layer read buffer nb), beside this layer's jobs.
            cudaEventRecord(s.go, cudaStreamPerThread);
            cudaStreamWaitEvent(s.side, s.go, 0);
            stage_kernel<<<16, 512, 0, s.side>>>(N.records, L.next, s.seen + (N.tag - 1) * static_cast<size_t>(experts),
                                                 experts, record_bytes, s.buf[nb], s.tags[nb], N.tag);
            cudaEventRecord(s.ready[nb], s.side);
            s.pending[nb] = true;
        }
    }
    if (L.tag <= kStageLayers)
        cudaMemcpyAsync(s.seen + (L.tag - 1) * static_cast<size_t>(experts), counts, sizeof(int) * experts,
                        cudaMemcpyDeviceToDevice, cudaStreamPerThread);
    return velox_launch_status() == 0 ? s.buf[b] : nullptr;
}

// ---- attention --------------------------------------------------------------------------------
//
// Prefill over f32 caches. A block owns kAr (token x head) rows of one KV head and walks the keys in tiles of
// kAk: the scores as a register-blocked product (4 rows x 1 key x 128 dimensions a thread, D / 128 parts added
// in order), an online softmax per tile, then the values (4 rows x 8 dimensions a thread).
constexpr int kAr = 32, kAk = 16;

// Shared memory of a block: past the 48 KiB a kernel may declare statically.
template <int D>
struct AttnTile {
    // What a warp reads at once is contiguous (no bank conflicts): queries and keys by column first.
    float4 Q[D / 4][4][kAr / 4], K[D / 4][kAk], V[kAk][D / 4];  // Q: row 4 quad + i at [column][i][quad]
    float4 S[D / 128][kAr / 4][kAk], P[kAk][kAr / 4];           // scores by part, weights
    float C[kAr], L[kAr];
};
extern __shared__ float4 attn_smem[];

template <int D>
__global__ void __launch_bounds__(D)
attention_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                 float* __restrict__ out, int tokens, int heads, int kv_heads, int pos0, float scale) {
    constexpr int H = D / 128, D4 = D / 4, RW = 8 / H;  // parts; float4s of a row; rows of a warp
    AttnTile<D>& smem = *reinterpret_cast<AttnTile<D>*>(attn_smem);
    auto& Q = smem.Q;
    auto& K = smem.K;
    auto& V = smem.V;
    auto& S = smem.S;
    auto& P = smem.P;
    auto& C = smem.C;
    auto& L = smem.L;
    const int t = threadIdx.x, lane = t % VELOX_WARP, warp = t / VELOX_WARP;
    const int kvh = blockIdx.x, group = heads / kv_heads, r0 = blockIdx.y * kAr, rows = tokens * group;
    auto at = [&](int i) { return (static_cast<size_t>((r0 + i) / group) * heads + kvh * group + (r0 + i) % group) * D; };
    for (int i = t; i < kAr * D4; i += D) {
        const int r = i / D4;
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r0 + r < rows) x = reinterpret_cast<const float4*>(q + at(r))[i % D4];
        Q[i % D4][r % 4][r / 4] = make_float4(__fmul_rn(x.x, scale), __fmul_rn(x.y, scale), __fmul_rn(x.z, scale), __fmul_rn(x.w, scale));
    }
    const int keys = pos0 + min(rows - 1, r0 + kAr - 1) / group + 1;  // visible to the block's last row
    const int quad = t % 8, key = t / 8 % kAk, part = t / 128;        // of the scores
    const int col = t / 8 * 2;                                        // of the values: float4s col, col + 1
    float m[RW], l[RW], acc[4][8] = {};
#pragma unroll
    for (int i = 0; i < RW; ++i) m[i] = -INFINITY, l[i] = 0.0f;
    for (int base = 0; base < keys; base += kAk) {
        __syncthreads();
        for (int i = t; i < kAk * D4; i += D) {
            const float4 none = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            auto row = [&](int j) { return (static_cast<size_t>(base + j) * kv_heads + kvh) * D; };
            const int kj = i % kAk, vj = i / D4;
            K[i / kAk][kj] = base + kj < keys ? reinterpret_cast<const float4*>(k + row(kj))[i / kAk] : none;
            V[vj][i % D4] = base + vj < keys ? reinterpret_cast<const float4*>(v + row(vj))[i % D4] : none;
        }
        __syncthreads();
        float s[4] = {};
#pragma unroll 4
        for (int c = 0; c < 32; ++c) {
            const float4 kc = K[part * 32 + c][key];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 qc = Q[part * 32 + c][i][quad];
                s[i] = fmaf(qc.w, kc.w, fmaf(qc.z, kc.z, fmaf(qc.y, kc.y, fmaf(qc.x, kc.x, s[i]))));
            }
        }
        S[part][quad][key] = make_float4(s[0], s[1], s[2], s[3]);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < RW; ++i) {
            const int r = warp * RW + i;
            float x = -INFINITY;
            if (lane < kAk && base + lane <= pos0 + (r0 + r) / group) {
                x = reinterpret_cast<const float*>(&S[0][r / 4][lane])[r % 4];
#pragma unroll
                for (int h = 1; h < H; ++h) x = __fadd_rn(x, reinterpret_cast<const float*>(&S[h][r / 4][lane])[r % 4]);
            }
            const float top = fmaxf(m[i], velox_warp_max(x)), keep = expf(__fsub_rn(m[i], top));
            const float p = expf(__fsub_rn(x, top));
            l[i] = fmaf(l[i], keep, velox_warp_sum(p));
            m[i] = top;
            if (lane < kAk) reinterpret_cast<float*>(P[lane])[r] = p;
            if (lane == 0) C[r] = keep, L[r] = l[i];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float c = C[4 * quad + i];
#pragma unroll
            for (int d = 0; d < 8; ++d) acc[i][d] = __fmul_rn(acc[i][d], c);
        }
#pragma unroll 4
        for (int j = 0; j < kAk; ++j) {
            const float4 p4 = P[j][quad], a = V[j][col], b = V[j][col + 1];
            const float p[4] = {p4.x, p4.y, p4.z, p4.w}, x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int d = 0; d < 8; ++d) acc[i][d] = fmaf(p[i], x[d], acc[i][d]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = 4 * quad + i;
        if (r0 + r >= rows) continue;
        float* o = out + at(r) + 4 * col;
#pragma unroll
        for (int d = 0; d < 8; ++d) o[d] = acc[i][d] / L[r];
    }
}

template <int D>
int launch_attention(const float* q, const float* k, const float* v, float* out, int tokens, int heads, int kv_heads,
                     int pos0, float scale) {
    constexpr int bytes = sizeof(AttnTile<D>);
    static const cudaError_t set = cudaFuncSetAttribute(attention_kernel<D>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (set != cudaSuccess) return static_cast<int>(set);
    const dim3 grid(kv_heads, (tokens * (heads / kv_heads) + kAr - 1) / kAr);
    attention_kernel<D><<<grid, D, bytes>>>(q, k, v, out, tokens, heads, kv_heads, pos0, scale);
    return velox_launch_status();
}

}  // namespace

VELOX_API int velox_portable_kv_load(const unsigned char* k_cache, const unsigned char* v_cache, float* k, float* v,
                                     int tokens, int kv_heads, int head_dim, long long pos0, int format, float norm,
                                     const long long* params);

// Backend::attention; head_dim 128 or 256. A quantized cache (format != 0: a KV format code) is decoded once,
// not once per query row.
VELOX_API int velox_shared_attention(const float* q, const uint8_t* k, const uint8_t* v, float* out, int tokens,
                                     int heads, int kv_heads, int head_dim, int pos0, float scale, int format,
                                     float norm) {
    if (heads % kv_heads != 0 || !aligned(q, 16) || !aligned(k, 16) || !aligned(v, 16)) return VELOX_ERR_UNSUPPORTED;
    const float *kf = reinterpret_cast<const float*>(k), *vf = reinterpret_cast<const float*>(v);
    if (format != 0) {
        const size_t n = static_cast<size_t>(pos0 + tokens) * kv_heads * head_dim;
        static VeloxScratch scratch;
        float* s = static_cast<float*>(scratch.get(2 * n * sizeof(float)));
        if (s == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
        const int e = velox_portable_kv_load(k, v, s, s + n, pos0 + tokens, kv_heads, head_dim, 0, format, norm, nullptr);
        if (e != 0) return e;
        kf = s, vf = s + n;
    }
    if (head_dim == 128) return launch_attention<128>(q, kf, vf, out, tokens, heads, kv_heads, pos0, scale);
    if (head_dim == 256) return launch_attention<256>(q, kf, vf, out, tokens, heads, kv_heads, pos0, scale);
    return VELOX_ERR_UNSUPPORTED;
}


// y[m, rows] = x[m, k] . W[row_begin + r, :]^T, `fp8`: FP8-row weights, else NVFP4. k a multiple of 256;
// VELOX_ERR_UNSUPPORTED (nothing written) for operands it does not take.
namespace {

// velox_shared_linear, of `x` or of its quantized rows (pre_xq, pre_sx).
int shared_linear(const float* x, const uint32_t* pre_xq, const float* pre_sx, const uint8_t* w, int fp8, long long n, long long k,
                                  long long row_begin, int rows, int m, float* y) {
    const long long nt = (rows + kN - 1) / kN, mt = (m + 63) / 64;
    if (k % 256 != 0 || (pre_xq == nullptr && !aligned(x, 16)) || !aligned(w, 16) || nt > 65535 || mt > 65535) return VELOX_ERR_UNSUPPORTED;
    // Too few tiles to fill a GPU: slices of K, summed in order. A rule of the shape alone, never of the card.
    int splits = 1;
    while (nt * mt * splits < 512 && k / (splits * 2) >= 512 && k / 256 % (splits * 2) == 0) splits *= 2;
    const size_t xq_bytes = static_cast<size_t>(m) * k, sx_floats = static_cast<size_t>(m) * k / 256;
    static VeloxScratch scratch;
    uint8_t* s = static_cast<uint8_t*>(
        scratch.get(xq_bytes + sizeof(float) * (sx_floats + (splits > 1 ? static_cast<size_t>(splits) * m * rows : 0))));
    if (s == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    uint32_t* xq = reinterpret_cast<uint32_t*>(s);
    float* sx = reinterpret_cast<float*>(s + xq_bytes);
    float* out = splits > 1 ? sx + sx_floats : y;
    if (pre_xq != nullptr) xq = const_cast<uint32_t*>(pre_xq), sx = const_cast<float*>(pre_sx);
    else quantize(x, m, k, xq, sx);
    const Mat d{w, n, k, row_begin};
    const dim3 grid(static_cast<unsigned>(nt), static_cast<unsigned>(mt), splits);
    if (fp8) linear_kernel<kFp8><<<grid, 256>>>(xq, sx, d, rows, m, k / splits, out);
    else linear_kernel<kNvfp4><<<grid, 256>>>(xq, sx, d, rows, m, k / splits, out);
    if (splits > 1) {
        const long long total = static_cast<long long>(m) * rows;
        sum_splits_kernel<<<velox_grid_1d(total, 256), 256>>>(out, splits, total, y);
    }
    return velox_launch_status();
}

// ---- hyper-connections ------------------------------------------------------------------------
//
// One pass over the residual for what hc_lo does with it: the write-back of the previous block
// (res += y * 2 sigmoid(inject)), the per-stream norm into xn, xn quantized for the down projection, and its
// products with the rows of a bf16 inject projection. A block is a (row, stream), a warp 256 of its columns.
struct HcIn {
    const float *y, *inj;  // the write-back's inputs, y null: none
    int ld, col;
};

__device__ __forceinline__ float shared_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

template <int WARPS>
__global__ void __launch_bounds__(WARPS * VELOX_WARP)
hc_pre_kernel(float* __restrict__ res, const float* __restrict__ norm, HcIn in, const uint16_t* __restrict__ iw, int irows,
              float eps, int streams, float* __restrict__ xn, uint32_t* __restrict__ xq, float* __restrict__ sx,
              float* __restrict__ part) {
    constexpr int dim = WARPS * 256;
    __shared__ float sums[VELOX_WARP];
    const int lane = threadIdx.x % VELOX_WARP, warp = threadIdx.x / VELOX_WARP;
    const int row = blockIdx.x / streams, stream = blockIdx.x % streams;
    const int c0 = warp * 256 + lane * 8;
    const size_t at = static_cast<size_t>(blockIdx.x) * dim + c0;
    float v[8];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float4 a = reinterpret_cast<const float4*>(res + at)[h];
        v[4 * h] = a.x, v[4 * h + 1] = a.y, v[4 * h + 2] = a.z, v[4 * h + 3] = a.w;
    }
    if (in.y != nullptr) {
        const float g = __fmul_rn(2.0f, shared_sigmoid(in.inj[static_cast<size_t>(row) * in.ld + in.col + stream]));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float4 a = reinterpret_cast<const float4*>(in.y + static_cast<size_t>(row) * dim + c0)[h];
            v[4 * h] = fmaf(a.x, g, v[4 * h]), v[4 * h + 1] = fmaf(a.y, g, v[4 * h + 1]);
            v[4 * h + 2] = fmaf(a.z, g, v[4 * h + 2]), v[4 * h + 3] = fmaf(a.w, g, v[4 * h + 3]);
            reinterpret_cast<float4*>(res + at)[h] = make_float4(v[4 * h], v[4 * h + 1], v[4 * h + 2], v[4 * h + 3]);
        }
    }
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
    ss = velox_block_sum(ss, sums);
    const float inv = rsqrtf(ss / static_cast<float>(dim) + eps);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float4 w = reinterpret_cast<const float4*>(norm + stream * dim + c0)[h];
        v[4 * h] = __fmul_rn(__fmul_rn(v[4 * h], inv), w.x), v[4 * h + 1] = __fmul_rn(__fmul_rn(v[4 * h + 1], inv), w.y);
        v[4 * h + 2] = __fmul_rn(__fmul_rn(v[4 * h + 2], inv), w.z), v[4 * h + 3] = __fmul_rn(__fmul_rn(v[4 * h + 3], inv), w.w);
        reinterpret_cast<float4*>(xn + at)[h] = make_float4(v[4 * h], v[4 * h + 1], v[4 * h + 2], v[4 * h + 3]);
    }
    for (int r = 0; r < irows; ++r) {
        const uint16_t* w = iw + (static_cast<size_t>(r) * streams + stream) * dim + c0;
        const uint4 b = *reinterpret_cast<const uint4*>(w);
        const uint32_t u[4] = {b.x, b.y, b.z, b.w};
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            acc = fmaf(v[2 * i + 1], __uint_as_float(u[i] & 0xffff0000u), fmaf(v[2 * i], __uint_as_float(u[i] << 16), acc));
        acc = velox_block_sum(acc, sums);
        if (threadIdx.x == 0) part[static_cast<size_t>(blockIdx.x) * irows + r] = acc;
    }
    quantize_group(v, lane, xq + at / 4 - lane * 2, sx + at / 256);
}

__global__ void hc_inject_kernel(const float* __restrict__ part, int streams, int irows, int rows, float* __restrict__ inj) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * irows; i += gridDim.x * blockDim.x) {
        const int row = i / irows, r = i % irows;
        float s = 0.0f;
        for (int k = 0; k < streams; ++k) s = __fadd_rn(s, part[(row * streams + k) * irows + r]);
        inj[i] = s;
    }
}

__global__ void hc_silu_kernel(float* __restrict__ x, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        x[i] = __fmul_rn(x[i], shared_sigmoid(x[i]));
}

// out[r][d] = mean over streams of xn * sigmoid(gate), four columns a thread.
__global__ void hc_mix4_kernel(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ out,
                               int rows, int streams, int dim) {
    const float scale = 1.0f / static_cast<float>(streams);
    const int d4 = dim / 4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * d4; i += gridDim.x * blockDim.x) {
        const size_t r = i / d4, d = i % d4;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < streams; ++s) {
            const size_t j = (r * streams + s) * d4 + d;
            const float4 x = reinterpret_cast<const float4*>(xn)[j], g = reinterpret_cast<const float4*>(gate)[j];
            a.x = fmaf(x.x, shared_sigmoid(g.x), a.x), a.y = fmaf(x.y, shared_sigmoid(g.y), a.y);
            a.z = fmaf(x.z, shared_sigmoid(g.z), a.z), a.w = fmaf(x.w, shared_sigmoid(g.w), a.w);
        }
        reinterpret_cast<float4*>(out)[i] = make_float4(__fmul_rn(a.x, scale), __fmul_rn(a.y, scale), __fmul_rn(a.z, scale), __fmul_rn(a.w, scale));
    }
}

}  // namespace

VELOX_API int velox_shared_linear(const float* x, const uint8_t* w, int fp8, long long n, long long k,
                                  long long row_begin, int rows, int m, float* y) {
    return shared_linear(x, nullptr, nullptr, w, fp8, n, k, row_begin, rows, m, y);
}

// Backend::hc_premix for FP8 projections and a bf16 inject (iw null: none; inj then unused); dim 2048 or 1024,
// streams a power of two.
VELOX_API int velox_shared_hc_premix(float* r, const float* norm, const uint8_t* down, long long dn, long long dbegin,
                                     int rank, const uint8_t* up, long long un, long long ubegin, const uint8_t* iw,
                                     int irows, float* inj, const float* y, const float* yinj, int ld, int col,
                                     float* xn, float* lo, float* gate, float* h, int rows, int streams, int dim,
                                     float eps) {
    if ((dim != 2048 && dim != 1024) || (streams & (streams - 1)) != 0 || !aligned(r, 16) || !aligned(norm, 16) ||
        !aligned(iw, 16) || !aligned(y, 16) || !aligned(xn, 16) || !aligned(gate, 16) || !aligned(h, 16))
        return VELOX_ERR_UNSUPPORTED;
    const size_t wide = static_cast<size_t>(rows) * streams * dim;
    static VeloxScratch scratch;
    uint8_t* s = static_cast<uint8_t*>(scratch.get(wide + sizeof(float) * (wide / 256 + static_cast<size_t>(rows) * streams * irows)));
    if (s == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    uint32_t* xq = reinterpret_cast<uint32_t*>(s);
    float *sx = reinterpret_cast<float*>(s + wide), *part = sx + wide / 256;
    const HcIn in{y, yinj, ld, col};
    const uint16_t* w = reinterpret_cast<const uint16_t*>(iw);
    if (dim == 2048) hc_pre_kernel<8><<<rows * streams, 256>>>(r, norm, in, w, irows, eps, streams, xn, xq, sx, part);
    else hc_pre_kernel<4><<<rows * streams, 128>>>(r, norm, in, w, irows, eps, streams, xn, xq, sx, part);
    if (irows > 0) hc_inject_kernel<<<velox_grid_1d(static_cast<long long>(rows) * irows, 256), 256>>>(part, streams, irows, rows, inj);
    int e = shared_linear(nullptr, xq, sx, down, 1, dn, static_cast<long long>(streams) * dim, dbegin, rank, rows, lo);
    if (e != 0) return e;
    hc_silu_kernel<<<velox_grid_1d(static_cast<long long>(rows) * rank, 256), 256>>>(lo, rows * rank);
    e = shared_linear(lo, nullptr, nullptr, up, 1, un, rank, ubegin, streams * dim, rows, gate);
    if (e != 0) return e;
    hc_mix4_kernel<<<velox_grid_1d(static_cast<long long>(rows) * dim / 4, 256), 256>>>(xn, gate, h, rows, streams, dim);
    return velox_launch_status();
}


// Says that the first 2 x `experts` slots of the pool at `slots` are the ones the cache lends for staging `records`
// (system RAM). They start lent. 1: placed (or placed before), 0: not these.
VELOX_API int velox_shared_moe_stage_place(const uint8_t* records, uint8_t* slots, long long record_bytes, int experts) {
    if (experts <= 0 || record_bytes % 16 != 0 || !aligned(records, 16) || !aligned(slots, 16) || !host_mapped(records)) return 0;
    Stage& s = stage();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.slots != nullptr) return s.slots == slots && s.experts == experts && s.record_bytes == record_bytes;
    const size_t n = static_cast<size_t>(experts);
    int low = 0, high = 0;
    cudaDeviceGetStreamPriorityRange(&low, &high);
    unsigned* mem = nullptr;
    if (cudaMalloc(&mem, sizeof(int) * n * (2 + kStageLayers)) != cudaSuccess ||
        cudaMemset(mem, 0, sizeof(int) * n * (2 + kStageLayers)) != cudaSuccess ||
        cudaStreamCreateWithPriority(&s.side, cudaStreamNonBlocking, high) != cudaSuccess ||
        cudaEventCreateWithFlags(&s.go, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&s.ready[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&s.ready[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        if (mem != nullptr) cudaFree(mem);
        return 0;
    }
    s.tags[0] = mem, s.tags[1] = mem + n, s.seen = reinterpret_cast<int*>(mem + 2 * n);
    s.buf[0] = slots, s.buf[1] = slots + n * record_bytes;
    s.slots = slots, s.experts = experts, s.record_bytes = record_bytes, s.lent = true;
    return 1;
}

// The cache lends the slots (1) or takes them back (0). Stream-ordered.
VELOX_API int velox_shared_moe_stage_lend(int lend) {
    Stage& s = stage();
    std::lock_guard<std::mutex> lock(s.mu);
    s.lent = lend != 0, s.mine = false;
    return s.settle();
}

// 1 when the slots are lent and not the shared kernels' yet.
VELOX_API int velox_shared_moe_stage_free(void) {
    Stage& s = stage();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.slots != nullptr && s.lent && !s.mine && !capturing();
}

// The shared kernels stage in the lent slots from here on; what they held is unknown.
VELOX_API int velox_shared_moe_stage_take(void) {
    Stage& s = stage();
    std::lock_guard<std::mutex> lock(s.mu);
    if (cudaError_t e = cudaMemsetAsync(s.tags[0], 0, 2 * sizeof(unsigned) * s.experts, cudaStreamPerThread)) return static_cast<int>(e);
    s.mine = true, s.last = nullptr;
    return 0;
}

// Ends that. 1 when they had them, 0 when not, negative on an error.
VELOX_API int velox_shared_moe_stage_leave(void) {
    Stage& s = stage();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.mine) return 0;
    s.mine = false;
    return s.settle() == 0 ? 1 : -1;
}

// f32 slots of scratch velox_shared_moe_experts needs: the plan, h and o, and the quantized inputs.
VELOX_API long long velox_shared_moe_scratch(int experts, int rows, int k, int width, int hidden) {
    const long long pairs = static_cast<long long>(rows) * k, plan = 3LL * experts + 1 + pairs + 2LL * job_room(experts, static_cast<int>(pairs));
    const long long x = static_cast<long long>(rows) * hidden, h = pairs * width;
    return plan + 16 + h + pairs * hidden + (x + h) / 4 + (x + h) / 256;
}

// Backend::moe_experts for NVFP4 records; hidden and width multiples of 256.
VELOX_API int velox_shared_moe_experts(const float* x, const float* ids, const float* w, const uint8_t* records,
                                       const uint8_t* slots, const float* map, long long record_bytes,
                                       long long slot_bytes, int experts, long long gate_off, long long up_off,
                                       long long down_off, int width, int hidden, int rows, int k, float* y,
                                       float* scratch) {
    if (width % 256 != 0 || hidden % 256 != 0 || !aligned(x, 16) || !aligned(records, 4) || !aligned(slots, 4) ||
        record_bytes % 4 != 0 || slot_bytes % 4 != 0 || (gate_off | up_off | down_off) % 4 != 0)
        return VELOX_ERR_UNSUPPORTED;
    const int pairs = rows * k, room = job_room(experts, pairs);
    // 16-byte aligned from here; the slack is in velox_shared_moe_scratch.
    float* s = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(scratch) + 15) / 16 * 16);
    float* h = s;
    uint32_t* xq = reinterpret_cast<uint32_t*>(h + static_cast<size_t>(pairs) * width);
    uint32_t* hq = xq + static_cast<size_t>(rows) * hidden / 4;
    float* o = reinterpret_cast<float*>(hq + static_cast<size_t>(pairs) * width / 4);
    float* sx = o + static_cast<size_t>(pairs) * hidden;
    float* sh = sx + static_cast<size_t>(rows) * hidden / 256;
    int2* jobs = reinterpret_cast<int2*>((reinterpret_cast<uintptr_t>(sh + static_cast<size_t>(pairs) * width / 256) + 7) / 8 * 8);
    int* counts = reinterpret_cast<int*>(jobs + room);
    int* offsets = counts + experts;
    int* cursor = offsets + experts + 1;
    int* list = cursor + experts;
    if (cudaError_t e = cudaMemsetAsync(counts, 0, sizeof(int) * experts, 0)) return static_cast<int>(e);
    count_kernel<<<velox_grid_1d(pairs, 256), 256>>>(ids, pairs, experts, counts);
    const uint8_t* staged = stage_layer(records, slots, map, counts, experts, record_bytes);
    if (staged != nullptr) records = staged;
    plan_kernel<<<1, 32>>>(counts, map, offsets, cursor, jobs, experts, room, staged != nullptr);
    fill_kernel<<<velox_grid_1d(pairs, 256), 256>>>(ids, pairs, experts, offsets, cursor, list);
    const Experts d{records, slots, map, record_bytes, slot_bytes, {gate_off, up_off, down_off}, width, hidden, staged != nullptr};
    quantize(x, rows, hidden, xq, sx);
    launch_jobs<2>(xq, sx, d, offsets, list, jobs, room, k, h);
    quantize(h, pairs, width, hq, sh);
    launch_jobs<1>(hq, sh, d, offsets, list, jobs, room, k, o);
    combine_kernel<<<velox_grid_1d(static_cast<long long>(rows) * hidden, 256), 256>>>(o, w, rows, k, hidden, y);
    return velox_launch_status();
}
