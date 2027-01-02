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
//  * Attention rounds its queries, keys, values and softmax weights to integers too: see there.
//
// mma.m16n8k16.s8 is one scale group per step. It is inline PTX, which portable code otherwise avoids: a
// port without it can form the same integers with plain loops and get the same results.
#include <stdint.h>

#include "velox_common.cuh"
#include "velox_moe_stage.cuh"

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

// Copies N (4 or 16) bytes of device memory to shared memory without holding registers, done once the thread
// has waited for the group it commits next. cp.async must not read mapped system RAM.
template <int N>
__device__ __forceinline__ void copy_async(void* dst, const void* src) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    if (N == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
    else asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(src));
}

// 16 FP8 values as bytes q[j] (values 4 j .. 4 j + 3) and their scale.
__device__ __forceinline__ float fp8_to_int8(const uint4& v, uint32_t (&q)[4]) {
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
    float x[4][4], top = 0.0f;  // the values times 2^-120: their bits moved into a float's place
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j][0] = __uint_as_float((u[j] << 24 & 0x80000000u) | (u[j] << 20 & 0x07f00000u));
        x[j][1] = __uint_as_float((u[j] << 16 & 0x80000000u) | (u[j] << 12 & 0x07f00000u));
        x[j][2] = __uint_as_float((u[j] << 8 & 0x80000000u) | (u[j] << 4 & 0x07f00000u));
        x[j][3] = __uint_as_float((u[j] & 0x80000000u) | (u[j] >> 4 & 0x07f00000u));
#pragma unroll
        for (int i = 0; i < 4; ++i) top = fmaxf(top, fabsf(x[j][i]));
    }
    // The group's largest value lies in [2^p, 2^(p + 1)), p = e - 7 for its exponent field e (subnormals as
    // e = 1); the unit is 2^(p - 6), so it becomes 64 .. 120.
    const int p = max(static_cast<int>(__float_as_uint(top) >> 23), 1) - 7;
    // To the nearest integer, ties to even, in the low bits of a float whose last place is 2^-10: one exact step, and
    // the factor stays in range.
    const float to_units = __uint_as_float(static_cast<uint32_t>(120 + 6 - p - 10 + 127) << 23);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t b[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) b[i] = __float_as_uint(fmaf(x[j][i], to_units, 0x1.8p13f));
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

// Both products below: acc[..][n][t] += ... over columns [k0, k1) (multiples of 256), a block of 4 P threads taking kN
// output rows n0 .. (those below `rows`) and P tokens (token(i).xq null: none). Warp w owns rows 32 (w % 2) .. + 32
// and tokens 16 (w / 2) .. + 16; thread i of it ends with the results of rows 16 R + i / 4 + 8 h and tokens
// 8 T + 2 (i % 4) + c of its share in acc[..][R][T][2 h + c].
//
// Weights go from device memory straight to shared memory, ahead of their use: a block holds many registers, so few
// blocks fit an SM, and they must not wait for memory.

// The scale of a token's 256 values from column k on; 0 without the token.
__device__ __forceinline__ float token_scale(const Token& x, long long k) { return x.xq != nullptr ? x.sx[k / 256] : 0.0f; }

// part += scale * (integer product of 16 rows, 8 tokens, 16 columns).
__device__ __forceinline__ void add_group(float (&part)[4], uint32_t lo, uint32_t hi, uint32_t x, float slo, float shi) {
    int c[4] = {kBias, kBias, kBias, kBias};
    mma_s8(c, lo, hi, x);
#pragma unroll
    for (int i = 0; i < 4; ++i) part[i] = fmaf(__int_as_float(c[i]) - kBiasF, i < 2 ? slo : shi, part[i]);
}

__device__ __forceinline__ void commit_copies() { asm volatile("cp.async.commit_group;\n" ::); }
// Waits for all of this thread's copies but the last N groups.
template <int N>
__device__ __forceinline__ void wait_copies() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// The default of both products' `each`: a group of 256 columns goes straight into acc. Otherwise each(k, part), part
// [..][n][t] as acc, is given every group's sum before the token's scale, and acc stays as it was.
struct Accumulate {};
template <class T> constexpr bool kAccumulates = false;
template <> constexpr bool kAccumulates<Accumulate> = true;

// One FP8 matrix, 64 tokens; the block's output row r is the matrix's row row_at(r) (negative: none).
template <int kAhead, class RowOf, class TokenOf, class Each = Accumulate>
__device__ __forceinline__ void product_fp8(const Mat& w, RowOf row_at, long long k0, long long k1, TokenOf token,
                                            float (&acc)[2][2][4], Each each = {}) {
    __shared__ uint4 Wr[kAhead][kN][4];  // [row][group]: a step's raw codes
    __shared__ uint4 Xs[kAhead][64][4];
    __shared__ uint4 Ws[kN][4];          // [row][quad position]: the step's four groups as int8
    __shared__ float4 Ss[kN];            // [row]: their scales
    const int t = threadIdx.x, lane = t % VELOX_WARP, warp = t / VELOX_WARP, quad = lane / 4, pos = lane % 4;
    const int r0 = warp % 2 * 32, t0 = warp / 2 * 16;
    const int row = t / 4, g = t % 4;  // the group this thread copies and converts; likewise its token's
    const long long from = row_at(row);
    const Token mine = token(t / 4);
    Token col[2][2];  // the tokens of this thread's results
#pragma unroll
    for (int T = 0; T < 2; ++T)
#pragma unroll
        for (int c = 0; c < 2; ++c) col[T][c] = token(t0 + 8 * T + 2 * pos + c);
    const int steps = static_cast<int>((k1 - k0) / kK);
    auto load = [&](int step) {
        const long long k = k0 + static_cast<long long>(step) * kK;
        if (step < steps) {
            if (from >= 0) copy_async<16>(&Wr[step % kAhead][row][g], w.base + from * w.k + k + 16 * g);
            if (mine.xq != nullptr) copy_async<16>(&Xs[step % kAhead][row][g], mine.xq + k / 16 + g);
            else Xs[step % kAhead][row][g] = make_uint4(0u, 0u, 0u, 0u);
        }
        commit_copies();
    };
#pragma unroll
    for (int i = 0; i < kAhead; ++i) load(i);
    float part[2][2][4] = {};
    for (int step = 0; step < steps; ++step) {
        const int at = step % kAhead;
        const long long k = k0 + static_cast<long long>(step) * kK;
        wait_copies<kAhead - 1>();
        uint32_t q[4] = {};
        float s = 0.0f;
        if (from >= 0) s = fp8_to_int8(Wr[at][row][g], q);
#pragma unroll
        for (int j = 0; j < 4; ++j) reinterpret_cast<uint32_t*>(&Ws[row][j])[g] = q[j];
        reinterpret_cast<float*>(&Ss[row])[g] = s;
        __syncthreads();
        uint32_t b[2][4];
#pragma unroll
        for (int T = 0; T < 2; ++T) {
            const uint4 v = Xs[at][t0 + 8 * T + quad][pos];
            b[T][0] = v.x, b[T][1] = v.y, b[T][2] = v.z, b[T][3] = v.w;
        }
#pragma unroll
        for (int R = 0; R < 2; ++R) {
            const int r = r0 + 16 * R + quad;
            const uint4 lo = Ws[r][pos], hi = Ws[r + 8][pos];
            const float4 sl = Ss[r], sh = Ss[r + 8];
            const uint32_t a0[4] = {lo.x, lo.y, lo.z, lo.w}, a1[4] = {hi.x, hi.y, hi.z, hi.w};
            const float s0[4] = {sl.x, sl.y, sl.z, sl.w}, s1[4] = {sh.x, sh.y, sh.z, sh.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int T = 0; T < 2; ++T) add_group(part[R][T], a0[i], a1[i], b[T][i], s0[i], s1[i]);
        }
        if ((k + kK) % 256 == 0) {
            if constexpr (!kAccumulates<Each>) each(k, part);
#pragma unroll
            for (int T = 0; T < 2; ++T)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float x = kAccumulates<Each> ? token_scale(col[T][i % 2], k) : 0.0f;
#pragma unroll
                    for (int R = 0; R < 2; ++R) acc[R][T][i] = fmaf(part[R][T][i], x, acc[R][T][i]), part[R][T][i] = 0.0f;
                }
        }
        __syncthreads();
        load(step + kAhead);
    }
}

// 16 bytes, which packed matrices only align to 4.
__device__ __forceinline__ uint4 load16(const uint8_t* p) {
    if (reinterpret_cast<uintptr_t>(p) % 16 == 0) return *reinterpret_cast<const uint4*>(p);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(p);
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// MATS NVFP4 matrices; P = 16, 32 or 64. Tokens are packed from 0. Weights are copied 128 columns at a time: a
// step's 32 bytes of a row per read would leave most of the memory bandwidth unused. `async` false for weights in
// system RAM, which cp.async reads slowly, and for ones it cannot read: not on 16 bytes.
template <int MATS, int P, class TokenOf, class Each = Accumulate>
__device__ __forceinline__ void product_nvfp4(const Mat (&w)[MATS], int n0, long long rows, long long k0, long long k1,
                                              TokenOf token, float (&acc)[MATS][2][2][4], bool async, Each each = {}) {
    constexpr int kCols = 128, kRing = 2, kSteps = kCols / kK, kChunks = kCols / 32;  // 16-byte pieces of a row
    __shared__ uint4 Ws[MATS][kN][4];    // [row][quad position]: the step's four groups as int8
    __shared__ float4 Ss[MATS][kN];      // [row]: their scales
    __shared__ uint4 Wr[kRing][MATS][kN][kChunks];
    __shared__ uint32_t Sr[kRing][MATS][kN][kSteps];  // [row][step]: its four scale bytes
    __shared__ uint4 Xs[P][4];
    const int t = threadIdx.x, lane = t % VELOX_WARP, warp = t / VELOX_WARP, quad = lane / 4, pos = lane % 4;
    const int r0 = warp % 2 * 32, t0 = warp / 2 * 16;
    const Token mine = token(t / 4);
    Token col[2][2];  // the tokens of this thread's results
#pragma unroll
    for (int T = 0; T < 2; ++T)
#pragma unroll
        for (int c = 0; c < 2; ++c) col[T][c] = token(t0 + 8 * T + 2 * pos + c);
    const bool live[2] = {token(t0).xq != nullptr, token(t0 + 8).xq != nullptr};  // whether tile T has tokens
    auto load = [&](int run) {
        const int at = run % kRing;
        const long long k = k0 + static_cast<long long>(run) * kCols;
        if (k < k1) {
#pragma unroll
            for (int a = 0; a < MATS; ++a) {
                const uint8_t* codes = w[a].base + ((w[a].row_begin + n0) * w[a].k + k) / 2;
                const uint8_t* scales = w[a].base + align256(w[a].n * w[a].k / 2);
#pragma unroll 1
                for (int i = t; i < kN * kChunks; i += 4 * P) {
                    const int r = i / kChunks, c = i % kChunks;
                    if (n0 + r >= rows) break;
                    const uint8_t* src = codes + r * w[a].k / 2 + 16 * c;
                    if (async) copy_async<16>(&Wr[at][a][r][c], src);
                    else Wr[at][a][r][c] = load16(src);
                }
#pragma unroll 1
                for (int i = t; i < kN * kSteps; i += 4 * P) {
                    const int r = i / kSteps, c = i % kSteps;
                    if (n0 + r >= rows) break;
                    const uint8_t* src = scales + nv_scale_offset(w[a].row_begin + n0 + r, k / 16 + 4 * c, w[a].k);
                    if (async) copy_async<4>(&Sr[at][a][r][c], src);
                    else Sr[at][a][r][c] = *reinterpret_cast<const uint32_t*>(src);
                }
            }
        }
        commit_copies();
    };
    uint4 xnext = {};
    auto load_x = [&](long long k) { xnext = mine.xq != nullptr ? mine.xq[k / 16 + t % 4] : make_uint4(0u, 0u, 0u, 0u); };
#pragma unroll
    for (int i = 0; i < kRing; ++i) load(i);
    load_x(k0);
    float part[MATS][2][2][4] = {};
#pragma unroll 1
    for (long long k = k0; k < k1; k += kK) {
        const int step = static_cast<int>((k - k0) / kK), run = step / kSteps, at = run % kRing, in = step % kSteps;
        if (in == 0) {
            wait_copies<kRing - 1>();
            __syncthreads();
        }
#pragma unroll
        for (int a = 0; a < MATS; ++a)
#pragma unroll
            for (int p = 0; p < 64 / P; ++p) {  // 64 rows x 4 groups over 4 P threads
                const int piece = t + p * 4 * P, r = piece / 4, g = piece % 4;
                uint32_t q[4] = {};
                float s = 0.0f;
                if (n0 + r < rows) {
                    const uint2 u = reinterpret_cast<const uint2*>(Wr[at][a][r])[4 * in + g];
                    q[0] = nv_bytes(u.x), q[1] = nv_bytes(u.x >> 16), q[2] = nv_bytes(u.y), q[3] = nv_bytes(u.y >> 16);
                    s = 0.5f * e4m3((Sr[at][a][r][in] >> (8 * g)) & 0xffu);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) reinterpret_cast<uint32_t*>(&Ws[a][r][j])[g] = q[j];
                reinterpret_cast<float*>(&Ss[a][r])[g] = s;
            }
        Xs[t / 4][t % 4] = xnext;
        __syncthreads();
        if (k + kK < k1) load_x(k + kK);
#pragma unroll
        for (int T = 0; T < 2; ++T) {
            if (!live[T]) continue;
            const uint4 v = Xs[t0 + 8 * T + quad][pos];
            const uint32_t b[4] = {v.x, v.y, v.z, v.w};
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
                    for (int g = 0; g < 4; ++g) add_group(part[a][R][T], a0[g], a1[g], b[g], s0[g], s1[g]);
                }
        }
        if ((k + kK) % 256 == 0) {
            if constexpr (!kAccumulates<Each>) each(k, part[0]);
#pragma unroll
            for (int T = 0; T < 2; ++T)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float x = kAccumulates<Each> ? token_scale(col[T][i % 2], k) : 0.0f;
#pragma unroll
                    for (int a = 0; a < MATS; ++a)
#pragma unroll
                        for (int R = 0; R < 2; ++R)
                            acc[a][R][T][i] = fmaf(part[a][R][T][i], x, acc[a][R][T][i]), part[a][R][T][i] = 0.0f;
                }
        }
        __syncthreads();
        if (in == kSteps - 1) load(run + kRing);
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

// Two blocks an SM: at most 128 registers a thread. With one, each barrier idles the SM.
template <int F>
__global__ void __launch_bounds__(256, 2)
linear_kernel(const uint32_t* __restrict__ xq, const float* __restrict__ sx, Mat w, int rows, int m, float* __restrict__ y) {
    const int n0 = blockIdx.x * kN, m0 = blockIdx.y * 64;
    const Mat mats[1] = {w};
    float acc[1][2][2][4] = {};
    auto token = [&](int i) {
        const long long r = m0 + i;
        return r < m ? Token{reinterpret_cast<const uint4*>(xq + r * w.k / 4), sx + r * w.k / 256} : Token{nullptr, nullptr};
    };
    if constexpr (F == kFp8) product_fp8<4>(w, [&](int r) { return n0 + r < rows ? w.row_begin + n0 + r : -1LL; }, 0, w.k, token, acc[0]);
    else product_nvfp4<1, 64>(mats, n0, rows, 0, w.k, token, acc, true);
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

// A narrow product has too few blocks to fill a GPU, so its columns are shared among more of them. That must not move a
// bit: `part` [k / 256][m][rows] takes every group's sum, and sum_groups_kernel adds them up as linear_kernel does.
template <int F>
__global__ void __launch_bounds__(256, 2)
linear_groups_kernel(const uint32_t* __restrict__ xq, Mat w, int rows, int m, long long k_split, float* __restrict__ out) {
    const int n0 = blockIdx.x * kN, m0 = blockIdx.y * 64;
    const long long k0 = blockIdx.z * k_split, k1 = min(k0 + k_split, w.k);
    const Mat mats[1] = {w};
    float acc[1][2][2][4] = {};
    auto token = [&](int i) {
        const long long r = m0 + i;
        return r < m ? Token{reinterpret_cast<const uint4*>(xq + r * w.k / 4), nullptr} : Token{nullptr, nullptr};
    };
    auto each = [&](long long k, const float (&part)[2][2][4]) {
        float* y = out + static_cast<size_t>(k / 256) * m * rows;
#pragma unroll
        for (int R = 0; R < 2; ++R)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = n0 + row_of(R, 2 * h);
                if (r >= rows) continue;
#pragma unroll
                for (int T = 0; T < 2; ++T)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int tk = m0 + token_of(T, c);
                        if (tk < m) y[static_cast<size_t>(tk) * rows + r] = part[R][T][2 * h + c];
                    }
            }
    };
    if constexpr (F == kFp8) product_fp8<4>(w, [&](int r) { return n0 + r < rows ? w.row_begin + n0 + r : -1LL; }, k0, k1, token, acc[0], each);
    else product_nvfp4<1, 64>(mats, n0, rows, k0, k1, token, acc, true, each);
}

template <int F>
__global__ void sum_groups_kernel(const float* __restrict__ part, const float* __restrict__ sx, Mat w, int rows, int m,
                                  float* __restrict__ y) {
    const long long n = static_cast<long long>(m) * rows;
    const int groups = static_cast<int>(w.k / 256);
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long tk = i / rows, r = i % rows;
        float s = 0.0f;
        for (int g = 0; g < groups; ++g) s = fmaf(part[g * n + i], sx[tk * groups + g], s);
        y[i] = s * post_scale<F>(w, r);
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

// Pairs of a job: the smallest size that takes what is left of the expert's pairs, so that a job reads and decodes
// the weights once for as many pairs as it can. Always the widest for an expert in system RAM (read over PCIe).
constexpr int kNear = 16, kMid = 32, kFar = 64;
__host__ __device__ __forceinline__ int job_pairs(bool here, int left) {
    return !here || left > kMid ? kFar : left > kNear ? kMid : kNear;
}
__host__ __device__ __forceinline__ int job_room(int experts, int pairs) { return experts + pairs / kFar + 1; }

__global__ void count_kernel(const float* __restrict__ ids, int pairs, int experts, int* __restrict__ counts) {
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < pairs; p += gridDim.x * blockDim.x) {
        const unsigned e = __float_as_uint(ids[p]);
        if (e < static_cast<unsigned>(experts)) atomicAdd(counts + e, 1);
    }
}

// Single thread: offsets (the sums of the counts below), cursors reset, and the jobs (expert, first pair), -1 past
// the last.
__global__ void plan_kernel(const int* __restrict__ counts, const float* __restrict__ map, int* __restrict__ offsets,
                            int* __restrict__ cursor, int2* __restrict__ jobs, int experts, int room, bool local) {
    // The counts come over in parallel, then one thread walks them in shared memory.
    extern __shared__ int2 smem[];  // [experts]: count, whether the expert has a slot
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        smem[e] = make_int2(counts[e], local || static_cast<int>(__float_as_uint(map[e])) >= 0);
        cursor[e] = 0;
    }
    for (int i = threadIdx.x; i < room; i += blockDim.x) jobs[i].x = -1;
    __syncthreads();
    if (threadIdx.x != 0) return;
    int acc = 0, n = 0;
    for (int e = 0; e < experts; ++e) {
        offsets[e] = acc;
        const int2 c = smem[e];
        acc += c.x;
        for (int p0 = 0; p0 < c.x; p0 += job_pairs(c.y, c.x - p0)) jobs[n++] = make_int2(e, p0);
    }
    offsets[experts] = acc;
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
    if (job_pairs(d.local || slot >= 0, left) != P) return;  // another launch's
    const uint8_t* rec = slot >= 0 ? d.slots + static_cast<long long>(slot) * d.slot_bytes
                                   : d.records + static_cast<long long>(e) * d.record_bytes;
    Mat w[MATS];
#pragma unroll
    for (int a = 0; a < MATS; ++a) w[a] = Mat{rec + d.off[MATS == 2 ? a : 2], rows, cols, 0};
    bool async = d.local || slot >= 0;
#pragma unroll
    for (int a = 0; a < MATS; ++a) async = async && reinterpret_cast<uintptr_t>(w[a].base) % 16 == 0;
    const int* mine = list + offsets[e] + job.y;
    const int count = min(left, P), n0 = blockIdx.x % tiles * kN;
    float acc[MATS][2][2][4] = {};
    product_nvfp4<MATS, P>(w, n0, rows, 0, cols, [&](int i) {
        if (i >= count) return Token{nullptr, nullptr};
        const long long r = MATS == 2 ? mine[i] / k : mine[i];
        return Token{reinterpret_cast<const uint4*>(xq + r * cols / 4), sx + r * cols / 256};
    }, acc, async);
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
    job_kernel<MATS, kMid><<<blocks, 4 * kMid>>>(xq, sx, d, offsets, list, jobs, k, out);
    job_kernel<MATS, kFar><<<blocks, 4 * kFar>>>(xq, sx, d, offsets, list, jobs, k, out);
}

// ---- attention --------------------------------------------------------------------------------
//
// Prefill over int8 caches. Queries and keys are int8 with a scale per 128 values, values int8 with a scale per row
// of the cache, softmax weights (times their value's scale) integers up to kTop in two signed bytes. A block owns kAr
// (token x head) rows of one KV head and walks the keys in tiles of kAk: scores, an online softmax per tile, then the
// values. A warp owns 16 rows throughout, with 16 keys of the scores and D / 4 dimensions of the values.
constexpr int kAr = 64, kAk = 64, kAg = 4;  // kAg: groups of 16 rows, of 16 keys
constexpr int kAttnThreads = kAg * kAg * VELOX_WARP;
constexpr int kSeenKeys = 8192;  // most cache rows of velox_shared_attention_selected
constexpr float kTop = 32512.0f;  // 127 * 256

// A cache as the attention reads it, by KV head, `room` (a multiple of kAk) rows each, zeros past the last.
struct AttnCache {
    uint32_t *k, *v;  // k: [kv_heads][room][D / 4] words of a row; v: [kv_heads][room / 4][D] words of four rows
    float *sk, *sv;   // [kv_heads][room][D / 128], [kv_heads][room]
    int room;
};

template <int D>
struct AttnTile {
    uint32_t K[kAk][D / 4], V[kAk / 4][D];
    uint32_t Q[kAr][D / 4];
    uint32_t P[2][kAr][kAk / 4];  // weights: high and low bytes, words of four keys
    float SK[kAk][D / 128], SV[kAk], SQ[kAr][D / 128];
    float M[kAr][kAg], L[kAr][kAg], W[kAr][kAg];  // by group of keys: largest score, sum, largest scaled weight
    float keep[kAr], unit[kAr], sum[kAr];
};
extern __shared__ float4 attn_smem[];

__device__ __forceinline__ uint32_t pack_s8(const float (&x)[4], float inv) {
    uint32_t w = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) w |= (static_cast<uint32_t>(static_cast<int>(rintf(__fmul_rn(x[i], inv)))) & 0xffu) << (8 * i);
    return w;
}

// A warp per four cache rows of a KV head: lane owns D / 32 values of each.
template <int D>
__global__ void attn_cache_kernel(const float* __restrict__ k, const float* __restrict__ v, int keys, int kv_heads, AttnCache c) {
    constexpr int H = D / 128, PER = D / VELOX_WARP;
    const int lane = threadIdx.x % VELOX_WARP, quads = c.room / 4;
    for (int u = blockIdx.x * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP; u < quads * kv_heads;
         u += gridDim.x * (blockDim.x / VELOX_WARP)) {
        const int kvh = u / quads, j0 = u % quads * 4;
        uint32_t vw[PER] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = j0 + i;
            const size_t from = (static_cast<size_t>(j) * kv_heads + kvh) * D, to = static_cast<size_t>(kvh) * c.room + j;
#pragma unroll
            for (int h = 0; h < H; ++h) {
                float x[4] = {}, top = 0.0f;
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    if (j < keys) x[d] = k[from + h * 128 + lane * 4 + d];
                    top = fmaxf(top, fabsf(x[d]));
                }
                top = velox_warp_max(top);
                c.k[to * (D / 4) + h * 32 + lane] = pack_s8(x, top > 0.0f ? 127.0f / top : 0.0f);
                if (lane == 0) c.sk[to * H + h] = top / 127.0f;
            }
            float x[PER] = {}, top = 0.0f;
#pragma unroll
            for (int d = 0; d < PER; ++d) {
                if (j < keys) x[d] = v[from + lane * PER + d];
                top = fmaxf(top, fabsf(x[d]));
            }
            top = velox_warp_max(top);
            const float inv = top > 0.0f ? 127.0f / top : 0.0f;
#pragma unroll
            for (int d = 0; d < PER; ++d)
                vw[d] |= (static_cast<uint32_t>(static_cast<int>(rintf(__fmul_rn(x[d], inv)))) & 0xffu) << (8 * i);
            if (lane == 0) c.sv[to] = top / 127.0f;
        }
        uint32_t* o = c.v + (static_cast<size_t>(kvh) * quads + j0 / 4) * D + lane * PER;
#pragma unroll
        for (int d = 0; d < PER; ++d) o[d] = vw[d];
    }
}

__device__ __forceinline__ float quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
}
__device__ __forceinline__ float quad_sum(float x) {
    x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, 1));
    return __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, 2));
}

// SEL: a token attends only to the keys its bits in `seen` [tokens][words] name. The tiles stay the cache's own, and
// one without a key for a row leaves that row as it was: what a row gets depends on no other row.
template <int D, bool SEL>
__global__ void __launch_bounds__(kAttnThreads)
attention_kernel(const float* __restrict__ q, AttnCache c, float* __restrict__ out, int tokens, int heads, int kv_heads,
                 int pos0, float scale, int sms, const uint32_t* __restrict__ seen, int words) {
    constexpr int H = D / 128, NV = D / 4 / 8;  // parts of a row; output columns of a warp, by eight
    AttnTile<D>& s = *reinterpret_cast<AttnTile<D>*>(attn_smem);
    const int t = threadIdx.x, lane = t % VELOX_WARP, warp = t / VELOX_WARP;
    const int rg = warp / kAg, kg = warp % kAg, quad = lane % 4;
    const int mine[2] = {rg * 16 + lane / 4, rg * 16 + lane / 4 + 8};  // this thread's rows
    // Later rows see more keys. The longest blocks start first, and every other round of one block an SM runs
    // backwards, so that each SM gets long and short ones. Only an order: no result depends on `sms`.
    const int n = gridDim.x, round = blockIdx.x / sms, back = min(sms * (round + 1), n) - 1 - blockIdx.x % sms;
    const int at_block = n - 1 - (round % 2 ? back : blockIdx.x);
    const int kvh = at_block % kv_heads, group = heads / kv_heads, r0 = at_block / kv_heads * kAr, rows = tokens * group;
    auto at = [&](int i) { return (static_cast<size_t>((r0 + i) / group) * heads + kvh * group + (r0 + i) % group) * D; };
    for (int r = warp; r < kAr; r += kAg * kAg)
#pragma unroll
        for (int h = 0; h < H; ++h) {
            float x[4] = {}, top = 0.0f;
            if (r0 + r < rows) {
                const float4 f = reinterpret_cast<const float4*>(q + at(r))[h * 32 + lane];
                x[0] = f.x, x[1] = f.y, x[2] = f.z, x[3] = f.w;
            }
#pragma unroll
            for (int d = 0; d < 4; ++d) top = fmaxf(top, fabsf(x[d]));
            top = velox_warp_max(top);
            s.Q[r][h * 32 + lane] = pack_s8(x, top > 0.0f ? 127.0f / top : 0.0f);
            if (lane == 0) s.SQ[r][h] = __fmul_rn(top / 127.0f, scale);
        }
    __syncthreads();
    uint32_t qr[D / 16][2];
#pragma unroll
    for (int i = 0; i < D / 16; ++i) qr[i][0] = s.Q[mine[0]][4 * i + quad], qr[i][1] = s.Q[mine[1]][4 * i + quad];
    float sq[2][H];
#pragma unroll
    for (int h = 0; h < H; ++h) sq[0][h] = s.SQ[mine[0]][h], sq[1][h] = s.SQ[mine[1]][h];
    const int token[2] = {(r0 + mine[0]) / group, (r0 + mine[1]) / group};
    const int last = min(rows - 1, r0 + kAr - 1) / group;
    const int keys = pos0 + last + 1;  // visible to the block's last row
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {}, acc[NV][4] = {};
    auto tile = [&](int tok, int key) { return seen[static_cast<size_t>(tok) * words + key / 32]; };
    for (int base = 0; base < keys; base += kAk) {
        if (SEL) {
            uint32_t any = 0;
            for (int tok = r0 / group; tok <= last; ++tok) {
                any |= tile(tok, base);
                if (base / 32 + 1 < words) any |= tile(tok, base + 32);
            }
            if (any == 0) continue;
        }
        __syncthreads();
        {
            const size_t row = static_cast<size_t>(kvh) * c.room + base;
            const uint32_t *kf = c.k + row * (D / 4), *vf = c.v + row / 4 * D;
            for (int i = t; i < kAk * D / 16; i += kAttnThreads) {
                copy_async<16>(&s.K[0][0] + 4 * i, kf + 4 * i);
                copy_async<16>(&s.V[0][0] + 4 * i, vf + 4 * i);
            }
            if (t < kAk * H) copy_async<4>(&s.SK[0][0] + t, c.sk + row * H + t);
            if (t < kAk) copy_async<4>(s.SV + t, c.sv + row + t);
        }
        commit_copies();
        wait_copies<0>();
        __syncthreads();
        float x[2][4];  // scores, then weights: [row][key], keys col[0 .. 3]
        const int k0 = kg * 16;
        const int col[4] = {k0 + 2 * quad, k0 + 2 * quad + 1, k0 + 8 + 2 * quad, k0 + 9 + 2 * quad};
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint32_t* kw = s.K[k0 + 8 * b + lane / 4] + quad;
            float y[4] = {};
#pragma unroll
            for (int h = 0; h < H; ++h) {
                int e[4] = {kBias, kBias, kBias, kBias};
#pragma unroll
                for (int i = 0; i < 8; ++i) mma_s8(e, qr[8 * h + i][0], qr[8 * h + i][1], kw[4 * (8 * h + i)]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    y[i] = fmaf(__fmul_rn(sq[i / 2][h], s.SK[col[2 * b + i % 2]][h]), __fsub_rn(__int_as_float(e[i]), kBiasF), y[i]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) x[i / 2][2 * b + i % 2] = y[i];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint32_t bits = ~0u;
            if (SEL) bits = r0 + mine[i] < rows && (base + k0) / 32 < words ? tile(token[i], base + k0) : 0u;
            float top = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool sees = base + col[j] <= pos0 + token[i] && (!SEL || (bits >> (col[j] % 32) & 1u) != 0);
                if (!sees) x[i][j] = -INFINITY;
                top = fmaxf(top, x[i][j]);
            }
            top = quad_max(top);
            if (quad == 0) s.M[mine[i]][kg] = top;
        }
        __syncthreads();
        float keep[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float* g = s.M[mine[i]];
            const float top = fmaxf(m[i], fmaxf(fmaxf(g[0], g[1]), fmaxf(g[2], g[3])));
            const bool none = top == -INFINITY;  // no key up to here
            keep[i] = none ? 1.0f : expf(__fsub_rn(m[i], top));
            m[i] = top;
            float sum = 0.0f, most = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p = none ? 0.0f : expf(__fsub_rn(x[i][j], top));
                sum = __fadd_rn(sum, p);
                x[i][j] = __fmul_rn(p, s.SV[col[j]]);
                most = fmaxf(most, x[i][j]);
            }
            sum = quad_sum(sum), most = quad_max(most);
            if (quad == 0) s.L[mine[i]][kg] = sum, s.W[mine[i]][kg] = most;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = mine[i];
            const float *a = s.L[r], *g = s.W[r];
            l[i] = fmaf(l[i], keep[i], __fadd_rn(__fadd_rn(__fadd_rn(a[0], a[1]), a[2]), a[3]));
            const float most = fmaxf(fmaxf(g[0], g[1]), fmaxf(g[2], g[3]));
            const float inv = most > 0.0f ? kTop / most : 0.0f;
            if (kg == 0 && quad == 0) s.keep[r] = keep[i], s.unit[r] = most / kTop;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int w = static_cast<int>(rintf(__fmul_rn(x[i][j], inv)));
                const int key = col[j];
                reinterpret_cast<uint8_t*>(s.P[0][r])[key] = static_cast<uint8_t>((w + 128) >> 8);
                reinterpret_cast<uint8_t*>(s.P[1][r])[key] = static_cast<uint8_t>(w);
            }
        }
        __syncthreads();
        uint32_t p[2][kAk / 16][2];
#pragma unroll
        for (int i = 0; i < kAk / 16; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) p[h][i][0] = s.P[h][mine[0]][4 * i + quad], p[h][i][1] = s.P[h][mine[1]][4 * i + quad];
        const float kp[2] = {s.keep[mine[0]], s.keep[mine[1]]}, un[2] = {s.unit[mine[0]], s.unit[mine[1]]};
#pragma unroll
        for (int b = 0; b < NV; ++b) {
            int hi[4] = {}, lo[4] = {};
#pragma unroll
            for (int i = 0; i < kAk / 16; ++i) {
                const uint32_t w = s.V[4 * i + quad][kg * (D / 4) + 8 * b + lane / 4];
                mma_s8(hi, p[0][i][0], p[0][i][1], w);
                mma_s8(lo, p[1][i][0], p[1][i][1], w);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
                acc[b][i] = fmaf(acc[b][i], kp[i / 2], __fmul_rn(static_cast<float>(hi[i] * 256 + lo[i]), un[i / 2]));
        }
    }
    __syncthreads();
    if (kg == 0 && quad == 0) s.sum[mine[0]] = l[0], s.sum[mine[1]] = l[1];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (r0 + mine[i] >= rows) continue;
        float* o = out + at(mine[i]) + kg * (D / 4) + 2 * quad;
        const float sum = s.sum[mine[i]];
#pragma unroll
        for (int b = 0; b < NV; ++b)
#pragma unroll
            for (int j = 0; j < 2; ++j) o[8 * b + j] = sum == 0.0f ? 0.0f : acc[b][2 * i + j] / sum;
    }
}

// The keys each token selected (`sel` [tokens][sel_len], negative: none) as bits.
__global__ void seen_kernel(const float* __restrict__ sel, int sel_len, int words, uint32_t* __restrict__ seen) {
    __shared__ uint32_t bits[kSeenKeys / 32];
    for (int i = threadIdx.x; i < words; i += blockDim.x) bits[i] = 0;
    __syncthreads();
    const float* mine = sel + static_cast<size_t>(blockIdx.x) * sel_len;
    for (int i = threadIdx.x; i < sel_len; i += blockDim.x) {
        const int j = static_cast<int>(__float_as_uint(mine[i]));
        if (j >= 0 && j < words * 32) atomicOr(&bits[j / 32], 1u << (j % 32));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < words; i += blockDim.x) seen[static_cast<size_t>(blockIdx.x) * words + i] = bits[i];
}

// f32 values of scratch the int8 form of a cache takes.
size_t attn_cache_floats(int keys, int kv_heads, int D) {
    const size_t rows = static_cast<size_t>((keys + kAk - 1) / kAk * kAk) * kv_heads;
    return rows * (D / 4 * 2 + D / 128 + 1);
}

template <int D, bool SEL>
int launch_attention(const float* q, const float* k, const float* v, float* room, float* out, int tokens, int heads,
                     int kv_heads, int pos0, float scale, const uint32_t* seen, int words) {
    constexpr int bytes = sizeof(AttnTile<D>);
    static const cudaError_t set = cudaFuncSetAttribute(attention_kernel<D, SEL>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (set != cudaSuccess) return static_cast<int>(set);
    AttnCache c;
    c.room = (pos0 + tokens + kAk - 1) / kAk * kAk;
    const size_t rows = static_cast<size_t>(c.room) * kv_heads;
    c.k = reinterpret_cast<uint32_t*>(room), c.v = c.k + rows * (D / 4);
    c.sk = reinterpret_cast<float*>(c.v + rows * (D / 4)), c.sv = c.sk + rows * (D / 128);
    attn_cache_kernel<D><<<velox_grid_1d(static_cast<long long>(rows / 4) * VELOX_WARP, 256), 256>>>(k, v, pos0 + tokens, kv_heads, c);
    const int grid = kv_heads * ((tokens * (heads / kv_heads) + kAr - 1) / kAr);
    attention_kernel<D, SEL><<<grid, kAttnThreads, bytes>>>(q, c, out, tokens, heads, kv_heads, pos0, scale, velox_device_sms(), seen, words);
    return velox_launch_status();
}

}  // namespace

VELOX_API int velox_portable_kv_load(const unsigned char* k_cache, const unsigned char* v_cache, float* k, float* v,
                                     int tokens, int kv_heads, int head_dim, long long pos0, int format, float norm,
                                     const long long* params);

namespace {

// `sel` null: tokens see every key up to their own.
int shared_attention(const float* q, const uint8_t* k, const uint8_t* v, const float* sel, int sel_len, float* out, int tokens,
                     int heads, int kv_heads, int head_dim, int pos0, float scale, int format, float norm) {
    const int keys = pos0 + tokens, words = sel != nullptr ? (keys + 31) / 32 : 0;
    if (heads % kv_heads != 0 || (head_dim != 128 && head_dim != 256) || !aligned(q, 16) || !aligned(k, 16) || !aligned(v, 16))
        return VELOX_ERR_UNSUPPORTED;
    const size_t n = format != 0 ? static_cast<size_t>(keys) * kv_heads * head_dim : 0;
    const size_t cache = attn_cache_floats(keys, kv_heads, head_dim);
    static VeloxScratch scratch;
    float* s = static_cast<float*>(scratch.get((cache + 2 * n + static_cast<size_t>(tokens) * words) * sizeof(float)));
    if (s == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    const float *kf = reinterpret_cast<const float*>(k), *vf = reinterpret_cast<const float*>(v);
    if (format != 0) {
        float* d = s + cache;
        const int e = velox_portable_kv_load(k, v, d, d + n, keys, kv_heads, head_dim, 0, format, norm, nullptr);
        if (e != 0) return e;
        kf = d, vf = d + n;
    }
    if (sel == nullptr) {
        if (head_dim == 128) return launch_attention<128, false>(q, kf, vf, s, out, tokens, heads, kv_heads, pos0, scale, nullptr, 0);
        return launch_attention<256, false>(q, kf, vf, s, out, tokens, heads, kv_heads, pos0, scale, nullptr, 0);
    }
    uint32_t* seen = reinterpret_cast<uint32_t*>(s + cache + 2 * n);
    seen_kernel<<<tokens, 256>>>(sel, sel_len, words, seen);
    if (head_dim == 128) return launch_attention<128, true>(q, kf, vf, s, out, tokens, heads, kv_heads, pos0, scale, seen, words);
    return launch_attention<256, true>(q, kf, vf, s, out, tokens, heads, kv_heads, pos0, scale, seen, words);
}

}  // namespace

// Backend::attention; head_dim 128 or 256. A quantized cache (format != 0: a KV format code) is decoded once,
// not once per query row.
VELOX_API int velox_shared_attention(const float* q, const uint8_t* k, const uint8_t* v, float* out, int tokens,
                                     int heads, int kv_heads, int head_dim, int pos0, float scale, int format,
                                     float norm) {
    return shared_attention(q, k, v, nullptr, 0, out, tokens, heads, kv_heads, head_dim, pos0, scale, format, norm);
}

// Backend::attention_selected over at most kSeenKeys cache rows: velox_shared_attention for tokens that see only the
// keys `sel` lists.
VELOX_API int velox_shared_attention_selected(const float* q, const uint8_t* k, const uint8_t* v, const float* sel,
                                              int sel_len, float* out, int tokens, int heads, int kv_heads, int head_dim,
                                              int pos0, float scale, int format, float norm) {
    if (pos0 + tokens > kSeenKeys) return VELOX_ERR_UNSUPPORTED;
    return shared_attention(q, k, v, sel, sel_len, out, tokens, heads, kv_heads, head_dim, pos0, scale, format, norm);
}

// y[m, rows] = x[m, k] . W[row_begin + r, :]^T, `fp8`: FP8-row weights, else NVFP4. k a multiple of 256;
// VELOX_ERR_UNSUPPORTED (nothing written) for operands it does not take.
namespace {

// Tiles that fill a GPU, and the most f32 values of group sums worth it (32 MiB). Speed only: neither moves a bit.
constexpr int kTiles = 512;
constexpr size_t kPartFloats = size_t{8} << 20;

// velox_shared_linear, of `x` or of its quantized rows (pre_xq, pre_sx).
int shared_linear(const float* x, const uint32_t* pre_xq, const float* pre_sx, const uint8_t* w, int fp8, long long n, long long k,
                                  long long row_begin, int rows, int m, float* y) {
    const long long nt = (rows + kN - 1) / kN, mt = (m + 63) / 64;
    if (k % 256 != 0 || (pre_xq == nullptr && !aligned(x, 16)) || !aligned(w, 16) || nt > 65535 || mt > 65535) return VELOX_ERR_UNSUPPORTED;
    // Too few tiles to fill a GPU: the columns are shared out too (linear_groups_kernel), where its sums take little room.
    const size_t part_floats = static_cast<size_t>(k / 256) * m * rows;
    int splits = 1;
    if (part_floats <= kPartFloats)
        while (nt * mt * splits < kTiles && k / (splits * 2) >= 512 && k / 256 % (splits * 2) == 0) splits *= 2;
    const size_t xq_bytes = static_cast<size_t>(m) * k, sx_floats = static_cast<size_t>(m) * k / 256;
    static VeloxScratch scratch;
    uint8_t* s = static_cast<uint8_t*>(scratch.get(xq_bytes + sizeof(float) * (sx_floats + (splits > 1 ? part_floats : 0))));
    if (s == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    uint32_t* xq = reinterpret_cast<uint32_t*>(s);
    float* sx = reinterpret_cast<float*>(s + xq_bytes);
    float* part = sx + sx_floats;
    if (pre_xq != nullptr) xq = const_cast<uint32_t*>(pre_xq), sx = const_cast<float*>(pre_sx);
    else quantize(x, m, k, xq, sx);
    const Mat d{w, n, k, row_begin};
    const dim3 grid(static_cast<unsigned>(nt), static_cast<unsigned>(mt), splits);
    if (splits == 1) {
        if (fp8) linear_kernel<kFp8><<<grid, 256>>>(xq, sx, d, rows, m, y);
        else linear_kernel<kNvfp4><<<grid, 256>>>(xq, sx, d, rows, m, y);
    } else {
        const dim3 all = velox_grid_1d(static_cast<long long>(m) * rows, 256);
        if (fp8) {
            linear_groups_kernel<kFp8><<<grid, 256>>>(xq, d, rows, m, k / splits, part);
            sum_groups_kernel<kFp8><<<all, 256>>>(part, sx, d, rows, m, y);
        } else {
            linear_groups_kernel<kNvfp4><<<grid, 256>>>(xq, d, rows, m, k / splits, part);
            sum_groups_kernel<kNvfp4><<<all, 256>>>(part, sx, d, rows, m, y);
        }
    }
    return velox_launch_status();
}

// ---- hyper-connections ------------------------------------------------------------------------
//
// One pass over the residual for what hc_lo does with it: the write-back of the previous block
// (res += y * 2 sigmoid(inject)), the per-stream norm (its factor into inv), the normalized residual quantized for the
// down projection, and its products with the rows of a bf16 inject projection. A block is a (row, stream), a warp 256
// of its columns.
struct HcIn {
    const float *y, *inj;  // the write-back's inputs, y null: none
    int ld, col;
};

__device__ __forceinline__ float shared_sigmoid(float x) { return __frcp_rn(1.0f + expf(-x)); }

template <int WARPS>
__global__ void __launch_bounds__(WARPS * VELOX_WARP)
hc_pre_kernel(float* __restrict__ res, const float* __restrict__ norm, HcIn in, const uint16_t* __restrict__ iw, int irows,
              float eps, int streams, float* __restrict__ invs, uint32_t* __restrict__ xq, float* __restrict__ sx,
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
    if (threadIdx.x == 0) invs[blockIdx.x] = inv;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float4 w = reinterpret_cast<const float4*>(norm + stream * dim + c0)[h];
        v[4 * h] = __fmul_rn(__fmul_rn(v[4 * h], inv), w.x), v[4 * h + 1] = __fmul_rn(__fmul_rn(v[4 * h + 1], inv), w.y);
        v[4 * h + 2] = __fmul_rn(__fmul_rn(v[4 * h + 2], inv), w.z), v[4 * h + 3] = __fmul_rn(__fmul_rn(v[4 * h + 3], inv), w.w);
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

constexpr int kStreams = 4;

// The up projection as the mix reads it, converted once a call rather than once a block. Blocks of kDims columns: the
// 64 output rows of one are columns d = 8 (r / 32) + r % 8 of stream r / 8 % 4, so that a thread ends up with every
// stream of its columns.
constexpr int kDims = kN / kStreams, kRank = 256;
constexpr int kUpTokens = 128, kUpThreads = 4 * kUpTokens;
struct UpRows {
    uint4 w[kN][4][4];   // [row][step][quad position]: int8, its four groups
    float4 s[kN][4];     // [row][step]: their scales
    float post[kN], norm[kN];
};
struct UpTile {
    UpRows up;
    uint4 xs[kUpTokens][4][4];                // [token][step][quad position]
    float4 res[kUpTokens][kStreams][kDims / 4];  // the residual
    float inv[kUpTokens][kStreams], sx[kUpTokens];
};
extern __shared__ float4 up_smem[];

__global__ void hc_up_rows_kernel(Mat up, const float* __restrict__ norm, int dim, UpRows* __restrict__ out) {
    const int t = threadIdx.x, r = t / 16, step = t / 4 % 4, g = t % 4;  // 1024 threads: 16 values each
    const int d = blockIdx.x * kDims + r / 32 * 8 + r % 8, stream = r / 8 % 4;
    const long long row = up.row_begin + static_cast<long long>(stream) * dim + d;
    UpRows& o = out[blockIdx.x];
    uint32_t q[4];
    const float s = fp8_to_int8(load16(up.base + row * up.k + 64 * step + 16 * g), q);
#pragma unroll
    for (int j = 0; j < 4; ++j) reinterpret_cast<uint32_t*>(&o.w[r][step][j])[g] = q[j];
    reinterpret_cast<float*>(&o.s[r][step])[g] = s;
    if (t % 16 == 0) o.post[r] = post_scale<kFp8>(up, row - up.row_begin), o.norm[r] = norm[stream * dim + d];
}

// h[t][d] = mean over the 4 streams s of xn[t][s][d] * sigmoid(gate[t][s][d]), gate = lo . up^T: the product and the
// mix in one pass. gate never goes to memory, and xn comes from the residual again, which costs one read instead of a
// write and a read. A block takes 64 tokens and kDims columns.
__global__ void __launch_bounds__(kUpThreads)
hc_up_mix_kernel(const uint32_t* __restrict__ xq, const float* __restrict__ sx, const UpRows* __restrict__ up,
                 const float* __restrict__ res, const float* __restrict__ invs, float* __restrict__ h, int dim, int m) {
    UpTile& s = *reinterpret_cast<UpTile*>(up_smem);
    const int t = threadIdx.x, lane = t % VELOX_WARP, warp = t / VELOX_WARP, quad = lane / 4, pos = lane % 4;
    const int d0 = blockIdx.x * kDims, m0 = blockIdx.y * kUpTokens, r0 = warp % 2 * 32, t0 = warp / 2 * 16;
#pragma unroll
    for (int i = t; i < static_cast<int>(sizeof(UpRows) / 16); i += kUpThreads)
        copy_async<16>(reinterpret_cast<uint4*>(&s.up) + i, reinterpret_cast<const uint4*>(up + blockIdx.x) + i);
    const int mine = t / 4, piece = t % 4;
    if (m0 + mine < m) {
        const long long row = m0 + mine;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            copy_async<16>(&s.xs[mine][i][piece], reinterpret_cast<const uint4*>(xq) + row * (kRank / 16) + 4 * i + piece);
            copy_async<16>(&s.res[mine][i][piece], res + (static_cast<size_t>(row) * kStreams + i) * dim + d0 + 4 * piece);
        }
        copy_async<4>(&s.inv[mine][piece], invs + row * kStreams + piece);
        if (piece == 0) copy_async<4>(&s.sx[mine], sx + row);
    }
    commit_copies();
    wait_copies<0>();
    __syncthreads();
    float part[2][2][4] = {};
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        uint4 v[2];
#pragma unroll
        for (int T = 0; T < 2; ++T) v[T] = s.xs[t0 + 8 * T + quad][step][pos];
#pragma unroll
        for (int R = 0; R < 2; ++R) {
            const int r = r0 + 16 * R + quad;
            const uint4 lo = s.up.w[r][step][pos], hi = s.up.w[r + 8][step][pos];
            const float4 sl = s.up.s[r][step], sh = s.up.s[r + 8][step];
#pragma unroll
            for (int T = 0; T < 2; ++T) {
                add_group(part[R][T], lo.x, hi.x, v[T].x, sl.x, sh.x);
                add_group(part[R][T], lo.y, hi.y, v[T].y, sl.y, sh.y);
                add_group(part[R][T], lo.z, hi.z, v[T].z, sl.z, sh.z);
                add_group(part[R][T], lo.w, hi.w, v[T].w, sl.w, sh.w);
            }
        }
    }
    const int d = warp % 2 * 8 + quad;
    float post[4], norm[4];
#pragma unroll
    for (int k = 0; k < kStreams; ++k) post[k] = s.up.post[r0 + 8 * k + quad], norm[k] = s.up.norm[r0 + 8 * k + quad];
#pragma unroll
    for (int T = 0; T < 2; ++T)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tk = t0 + 8 * T + 2 * pos + c;
            if (m0 + tk >= m) continue;
            const float scale = s.sx[tk];
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < kStreams; ++k) {
                const float gate = __fmul_rn(__fmul_rn(part[k / 2][T][2 * (k % 2) + c], scale), post[k]);
                const float x = __fmul_rn(__fmul_rn(reinterpret_cast<const float*>(s.res[tk][k])[d], s.inv[tk][k]), norm[k]);
                v = fmaf(x, shared_sigmoid(gate), v);
            }
            h[static_cast<size_t>(m0 + tk) * dim + d0 + d] = __fmul_rn(v, 1.0f / kStreams);
        }
}

}  // namespace

VELOX_API int velox_shared_linear(const float* x, const uint8_t* w, int fp8, long long n, long long k,
                                  long long row_begin, int rows, int m, float* y) {
    return shared_linear(x, nullptr, nullptr, w, fp8, n, k, row_begin, rows, m, y);
}

// Backend::hc_premix for FP8 projections and a bf16 inject (iw null: none; inj then unused); dim 2048 or 1024, 4
// streams.
VELOX_API int velox_shared_hc_premix(float* r, const float* norm, const uint8_t* down, long long dn, long long dbegin,
                                     int rank, const uint8_t* up, long long un, long long ubegin, const uint8_t* iw,
                                     int irows, float* inj, const float* y, const float* yinj, int ld, int col,
                                     float* lo, float* h, int rows, int streams, int dim, float eps) {
    if ((dim != 2048 && dim != 1024) || streams != kStreams || rank != kRank || !aligned(r, 16) || !aligned(norm, 16) ||
        !aligned(iw, 16) || !aligned(y, 16) || !aligned(lo, 16) || !aligned(up, 16))
        return VELOX_ERR_UNSUPPORTED;
    const size_t wide = static_cast<size_t>(rows) * streams * dim, heads = static_cast<size_t>(rows) * streams;
    const size_t lo_bytes = static_cast<size_t>(rows) * rank, up_bytes = sizeof(UpRows) * (dim / kDims);
    static VeloxScratch scratch;
    uint8_t* s = static_cast<uint8_t*>(
        scratch.get(up_bytes + wide + lo_bytes + sizeof(float) * (wide / 256 + lo_bytes / 256 + heads + heads * irows)));
    if (s == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    UpRows* upr = reinterpret_cast<UpRows*>(s);
    s += up_bytes;
    uint32_t *xq = reinterpret_cast<uint32_t*>(s), *lq = reinterpret_cast<uint32_t*>(s + wide);
    float *sx = reinterpret_cast<float*>(s + wide + lo_bytes), *ls = sx + wide / 256, *invs = ls + lo_bytes / 256;
    float* part = invs + heads;
    const HcIn in{y, yinj, ld, col};
    const uint16_t* w = reinterpret_cast<const uint16_t*>(iw);
    if (dim == 2048) hc_pre_kernel<8><<<rows * streams, 256>>>(r, norm, in, w, irows, eps, streams, invs, xq, sx, part);
    else hc_pre_kernel<4><<<rows * streams, 128>>>(r, norm, in, w, irows, eps, streams, invs, xq, sx, part);
    if (irows > 0) hc_inject_kernel<<<velox_grid_1d(static_cast<long long>(rows) * irows, 256), 256>>>(part, streams, irows, rows, inj);
    const int e = shared_linear(nullptr, xq, sx, down, 1, dn, static_cast<long long>(streams) * dim, dbegin, rank, rows, lo);
    if (e != 0) return e;
    hc_silu_kernel<<<velox_grid_1d(static_cast<long long>(rows) * rank, 256), 256>>>(lo, rows * rank);
    quantize(lo, rows, rank, lq, ls);
    hc_up_rows_kernel<<<dim / kDims, 1024>>>(Mat{up, un, rank, ubegin}, norm, dim, upr);
    static const cudaError_t set = cudaFuncSetAttribute(hc_up_mix_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(UpTile));
    if (set != cudaSuccess) return static_cast<int>(set);
    hc_up_mix_kernel<<<dim3(dim / kDims, (rows + kUpTokens - 1) / kUpTokens), kUpThreads, sizeof(UpTile)>>>(lq, ls, upr, r, invs, h, dim, rows);
    return velox_launch_status();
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
    const uint8_t* staged = velox_host_mapped(records) ? velox_moe_stage_layer(records, map, counts, experts, record_bytes, rows) : nullptr;
    if (staged != nullptr) records = staged;
    plan_kernel<<<1, 256, sizeof(int2) * experts>>>(counts, map, offsets, cursor, jobs, experts, room, staged != nullptr);
    fill_kernel<<<velox_grid_1d(pairs, 256), 256>>>(ids, pairs, experts, offsets, cursor, list);
    const Experts d{records, slots, map, record_bytes, slot_bytes, {gate_off, up_off, down_off}, width, hidden, staged != nullptr};
    quantize(x, rows, hidden, xq, sx);
    launch_jobs<2>(xq, sx, d, offsets, list, jobs, room, k, h);
    quantize(h, pairs, width, hq, sh);
    launch_jobs<1>(hq, sh, d, offsets, list, jobs, room, k, o);
    combine_kernel<<<velox_grid_1d(static_cast<long long>(rows) * hidden, 256), 256>>>(o, w, rows, k, hidden, y);
    return velox_launch_status();
}
