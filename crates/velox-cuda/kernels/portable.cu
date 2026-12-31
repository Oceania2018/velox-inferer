// Portable kernels: correct on every supported NVIDIA architecture, simple rather than fast.
// They are the fallback for any op a hardware branch has not tuned yet, so a feature added on main
// works on every branch immediately. Shapes are validated on the Rust side before launch.
#include <cuda_fp16.h>
#include <math.h>

#include <mutex>
#include <vector>

#include "velox_common.cuh"

namespace {

// y[m, n] = x[m, k] . w[n, k]^T. One warp per output element.
__global__ void matmul_warp_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                                   int m, int n, int k) {
    const int col = blockIdx.x * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP;
    const int lane = threadIdx.x % VELOX_WARP;
    if (col >= n) return;
    const float* wr = w + static_cast<size_t>(col) * k;
    for (int row = blockIdx.y; row < m; row += gridDim.y) {
        const float* xr = x + static_cast<size_t>(row) * k;
        float acc = 0.0f;
        for (int i = lane; i < k; i += VELOX_WARP) acc += xr[i] * wr[i];
        acc = velox_warp_sum(acc);
        if (lane == 0) y[static_cast<size_t>(row) * n + col] = acc;
    }
}

__global__ void rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ weight, float* __restrict__ y,
                                int dim, float eps, float offset) {
    __shared__ float scratch[VELOX_WARP];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
    float* yr = y + static_cast<size_t>(blockIdx.x) * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
    ss = velox_block_sum(ss, scratch);
    const float inv = rsqrtf(ss / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = xr[i] * inv * (offset + weight[i]);
}

__global__ void rms_norm_warp_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                     float* __restrict__ y, int rows, int dim, float eps, float offset) {
    const int row = blockIdx.x * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP;
    const int lane = threadIdx.x % VELOX_WARP;
    if (row >= rows) return;
    const float* xr = x + static_cast<size_t>(row) * dim;
    float* yr = y + static_cast<size_t>(row) * dim;
    float ss = 0.0f;
    for (int i = lane; i < dim; i += VELOX_WARP) ss += xr[i] * xr[i];
    ss = velox_warp_sum(ss);
    const float inv = rsqrtf(ss / dim + eps);
    for (int i = lane; i < dim; i += VELOX_WARP) yr[i] = xr[i] * inv * (offset + weight[i]);
}

// gate = silu(gate) * rms_norm(x): one warp per row. gb: null, or the result's bf16 twin.
__global__ void rms_norm_gated_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                      float* __restrict__ gate, int rows, int dim, float eps, float offset,
                                      unsigned short* __restrict__ gb) {
    const int row = blockIdx.x * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP;
    const int lane = threadIdx.x % VELOX_WARP;
    if (row >= rows) return;
    const float* xr = x + static_cast<size_t>(row) * dim;
    float* gr = gate + static_cast<size_t>(row) * dim;
    float ss = 0.0f;
    for (int i = lane; i < dim; i += VELOX_WARP) ss += xr[i] * xr[i];
    ss = velox_warp_sum(ss);
    const float inv = rsqrtf(ss / dim + eps);
    for (int i = lane; i < dim; i += VELOX_WARP) {
        const float g = gr[i];
        const float v = g / (1.0f + expf(-g)) * (xr[i] * inv * (offset + weight[i]));
        gr[i] = v;
        if (gb != nullptr) gb[static_cast<size_t>(row) * dim + i] = velox_bf16_bits(v);
    }
}

// gate = rms_norm(x) * sigmoid(gate), rounded as rms_norm then sigmoid_mul round it: the norm's
// value as rms_norm_warp_kernel / rms_norm_kernel form it, then sigmoid_mul_kernel's division.
__global__ void rms_norm_sigmoid_gated_warp_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                                   float* __restrict__ gate, int rows, int dim, float eps,
                                                   float offset) {
    const int row = blockIdx.x * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP;
    const int lane = threadIdx.x % VELOX_WARP;
    if (row >= rows) return;
    const float* xr = x + static_cast<size_t>(row) * dim;
    float* gr = gate + static_cast<size_t>(row) * dim;
    float ss = 0.0f;
    for (int i = lane; i < dim; i += VELOX_WARP) ss += xr[i] * xr[i];
    ss = velox_warp_sum(ss);
    const float inv = rsqrtf(ss / dim + eps);
    for (int i = lane; i < dim; i += VELOX_WARP) {
        const float y = xr[i] * inv * (offset + weight[i]);
        gr[i] = y / (1.0f + expf(-gr[i]));
    }
}

// rms_norm_sigmoid_gated_warp_kernel for dim == 32 * PER: every operand loaded into registers
// before the reduction (one memory round trip instead of two), same sum order and expressions.
template <int PER>
__global__ void rms_norm_sigmoid_gated_reg_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                                  float* __restrict__ gate, int rows, int dim, float eps,
                                                  float offset) {
    const int row = blockIdx.x * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP;
    const int lane = threadIdx.x % VELOX_WARP;
    if (row >= rows) return;
    const float* xr = x + static_cast<size_t>(row) * dim;
    float* gr = gate + static_cast<size_t>(row) * dim;
    float xv[PER], gv[PER], wv[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = lane + j * VELOX_WARP;
        xv[j] = xr[i];
        gv[j] = gr[i];
        wv[j] = weight[i];
    }
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) ss += xv[j] * xv[j];
    ss = velox_warp_sum(ss);
    const float inv = rsqrtf(ss / dim + eps);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const float y = xv[j] * inv * (offset + wv[j]);
        gr[lane + j * VELOX_WARP] = y / (1.0f + expf(-gv[j]));
    }
}

__global__ void rms_norm_sigmoid_gated_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                              float* __restrict__ gate, int dim, float eps, float offset) {
    __shared__ float scratch[VELOX_WARP];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
    float* gr = gate + static_cast<size_t>(blockIdx.x) * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
    ss = velox_block_sum(ss, scratch);
    const float inv = rsqrtf(ss / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float y = xr[i] * inv * (offset + weight[i]);
        gr[i] = y / (1.0f + expf(-gr[i]));
    }
}

// The angle is formed in double: positions reach 1e5+, where a float angle loses ~1e-2 rad.
// One block per token: the token's rotary/2 angles are formed once (in double) into shared
// memory, then every head applies them. Double is slow on consumer GPUs, so it runs once per
// pair per token rather than once per pair per head.
// The cos/sin of one position, as the table stores and the kernels apply them.
__device__ __forceinline__ float2 rope_angle(int pos, int i, int rotary_dim, float theta) {
    const double freq = pow(static_cast<double>(theta), -2.0 * i / rotary_dim);
    double s, c;
    sincos(static_cast<double>(pos) * freq, &s, &c);
    return make_float2(static_cast<float>(c), static_cast<float>(s));
}

// table: [table_len][half] (cos, sin) of positions 0.., or null; positions past it are computed.
__global__ void rope_kernel(float* __restrict__ x, int heads, int head_dim, int rotary_dim, int pos0, float theta,
                            const long long* __restrict__ params, const float2* __restrict__ table, int table_len) {
    if (params != nullptr) pos0 = static_cast<int>(params[0]);  // staged by a graph step
    extern __shared__ float cs[];  // [half] cos, then [half] sin
    const int half = rotary_dim / 2, t = blockIdx.x, pos = pos0 + t;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float2 a = pos < table_len ? table[static_cast<size_t>(pos) * half + i] : rope_angle(pos, i, rotary_dim, theta);
        cs[i] = a.x;
        cs[half + i] = a.y;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < heads * half; p += blockDim.x) {
        const int h = p / half, i = p % half;
        float* base = x + (static_cast<size_t>(t) * heads + h) * head_dim;
        const float a = base[i], b = base[i + half], c = cs[i], s = cs[half + i];
        base[i] = a * c - b * s;
        base[i + half] = a * s + b * c;
    }
}

__global__ void silu_mul_kernel(float* __restrict__ gate, const float* __restrict__ up, long long len) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < len;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const float g = gate[i];
        gate[i] = g / (1.0f + expf(-g)) * up[i];
    }
}

__global__ void add_kernel(float* __restrict__ acc, const float* __restrict__ x, long long len) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < len;
         i += static_cast<long long>(gridDim.x) * blockDim.x)
        acc[i] += x[i];
}

// One warp per (token, head); keys are visited sequentially with an online softmax. Each lane owns
// PER elements of the head dimension.
template <int PER>
__global__ void attention_warp_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                      const float* __restrict__ v, float* __restrict__ out, int heads, int kv_heads,
                                      int head_dim, int pos0, float scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    const int kvh = h / (heads / kv_heads);
    const size_t q_off = (static_cast<size_t>(t) * heads + h) * head_dim;

    float qr[PER], acc[PER];
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        qr[p] = d < head_dim ? q[q_off + d] * scale : 0.0f;
        acc[p] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    const int visible = pos0 + t + 1;
    for (int j = 0; j < visible; ++j) {
        const size_t kv_off = (static_cast<size_t>(j) * kv_heads + kvh) * head_dim;
        float s = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            if (d < head_dim) s += qr[p] * k[kv_off + d];
        }
        s = velox_warp_sum(s);
        const float m_new = fmaxf(m, s);
        const float corr = expf(m - m_new);
        const float pj = expf(s - m_new);
        l = l * corr + pj;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            if (d < head_dim) acc[p] = acc[p] * corr + pj * v[kv_off + d];
        }
        m = m_new;
    }
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        if (d < head_dim) out[q_off + d] = acc[p] / l;
    }
}

}  // namespace

VELOX_API int velox_portable_matmul(const float* x, const float* w, float* y, int m, int n, int k) {
    constexpr int kWarps = 8;
    dim3 grid((n + kWarps - 1) / kWarps, m < 65535 ? m : 65535);
    matmul_warp_kernel<<<grid, kWarps * VELOX_WARP>>>(x, w, y, m, n, k);
    return velox_launch_status();
}

namespace {
// Residual add fused with the RMS norm that follows it: acc += x, y = norm(acc). One block per
// row; float4 accesses when the width allows. yb: null, or y's bf16 twin.
__global__ void add_rms_norm_kernel(float* __restrict__ acc, const float* __restrict__ x, const float* __restrict__ weight,
                                    float* __restrict__ y, int dim, float eps, float offset,
                                    unsigned short* __restrict__ yb) {
    __shared__ float scratch[VELOX_WARP];
    const size_t base = static_cast<size_t>(blockIdx.x) * dim;
    float ss = 0.0f;
    if ((dim & 3) == 0) {
        float4* a4 = reinterpret_cast<float4*>(acc + base);
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        for (int i = threadIdx.x; i < dim / 4; i += blockDim.x) {
            float4 a = a4[i];
            const float4 b = x4[i];
            a.x += b.x, a.y += b.y, a.z += b.z, a.w += b.w;
            a4[i] = a;
            ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            const float a = acc[base + i] + x[base + i];
            acc[base + i] = a;
            ss += a * a;
        }
    }
    ss = velox_block_sum(ss, scratch);
    const float inv = rsqrtf(ss / dim + eps);
    // Each thread re-reads only the elements it wrote, so no barrier is needed before this pass.
    if ((dim & 3) == 0) {
        const float4* a4 = reinterpret_cast<const float4*>(acc + base);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        float4* y4 = reinterpret_cast<float4*>(y + base);
        for (int i = threadIdx.x; i < dim / 4; i += blockDim.x) {
            const float4 a = a4[i], w = w4[i];
            const float4 v = make_float4(a.x * inv * (offset + w.x), a.y * inv * (offset + w.y),
                                         a.z * inv * (offset + w.z), a.w * inv * (offset + w.w));
            y4[i] = v;
            if (yb != nullptr) {
                const unsigned int lo = velox_bf16_bits(v.x) | (static_cast<unsigned int>(velox_bf16_bits(v.y)) << 16);
                const unsigned int hi = velox_bf16_bits(v.z) | (static_cast<unsigned int>(velox_bf16_bits(v.w)) << 16);
                reinterpret_cast<uint2*>(yb + base)[i] = make_uint2(lo, hi);
            }
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            const float v = acc[base + i] * inv * (offset + weight[i]);
            y[base + i] = v;
            if (yb != nullptr) yb[base + i] = velox_bf16_bits(v);
        }
    }
}
}  // namespace

VELOX_API int velox_portable_add_rms_norm(float* acc, const float* x, const float* weight, float* y, int rows, int dim,
                                          float eps, int offset) {
    if (rows <= 0) return 0;
    // Few rows per call (the residual stream): the widest block shortens each row's serial work.
    add_rms_norm_kernel<<<rows, 1024>>>(acc, x, weight, y, dim, eps, offset ? 1.0f : 0.0f, nullptr);
    return velox_launch_status();
}

// velox_portable_add_rms_norm that also writes y rounded to bf16 into yb ([rows, dim], 8-byte
// aligned).
VELOX_API int velox_portable_add_rms_norm_twin(float* acc, const float* x, const float* weight, float* y,
                                               unsigned short* yb, int rows, int dim, float eps, int offset) {
    if (rows <= 0) return 0;
    add_rms_norm_kernel<<<rows, 1024>>>(acc, x, weight, y, dim, eps, offset ? 1.0f : 0.0f, yb);
    return velox_launch_status();
}

VELOX_API int velox_portable_rms_norm(const float* x, const float* weight, float* y, int rows, int dim, float eps,
                                      int offset) {
    if (dim <= 1024) {
        // Many short rows (per-head norms): one warp per row, 8 rows per block.
        rms_norm_warp_kernel<<<(rows + 7) / 8, 256>>>(x, weight, y, rows, dim, eps, offset ? 1.0f : 0.0f);
        return velox_launch_status();
    }
    // Wide rows: few of them per call (the residual stream), so give each the most threads.
    rms_norm_kernel<<<rows, 1024>>>(x, weight, y, dim, eps, offset ? 1.0f : 0.0f);
    return velox_launch_status();
}

VELOX_API int velox_portable_rms_norm_sigmoid_gated(const float* x, const float* weight, float* gate, int rows,
                                                    int dim, float eps, int offset) {
    // The widths rms_norm takes each kernel at, so the norm sums in the same order.
    const float off = offset ? 1.0f : 0.0f;
    const int blocks = (rows + 7) / 8;
    if (dim == 128)
        rms_norm_sigmoid_gated_reg_kernel<4><<<blocks, 256>>>(x, weight, gate, rows, dim, eps, off);
    else if (dim == 256)
        rms_norm_sigmoid_gated_reg_kernel<8><<<blocks, 256>>>(x, weight, gate, rows, dim, eps, off);
    else if (dim == 64)
        rms_norm_sigmoid_gated_reg_kernel<2><<<blocks, 256>>>(x, weight, gate, rows, dim, eps, off);
    else if (dim <= 1024)
        rms_norm_sigmoid_gated_warp_kernel<<<blocks, 256>>>(x, weight, gate, rows, dim, eps, off);
    else
        rms_norm_sigmoid_gated_kernel<<<rows, 1024>>>(x, weight, gate, dim, eps, offset ? 1.0f : 0.0f);
    return velox_launch_status();
}

VELOX_API int velox_portable_rms_norm_gated(const float* x, const float* weight, float* gate, int rows, int dim,
                                            float eps, int offset) {
    rms_norm_gated_kernel<<<(rows + 7) / 8, 256>>>(x, weight, gate, rows, dim, eps, offset ? 1.0f : 0.0f, nullptr);
    return velox_launch_status();
}

// velox_portable_rms_norm_gated that also writes the result rounded to bf16 into gb.
VELOX_API int velox_portable_rms_norm_gated_twin(const float* x, const float* weight, float* gate,
                                                 unsigned short* gb, int rows, int dim, float eps, int offset) {
    rms_norm_gated_kernel<<<(rows + 7) / 8, 256>>>(x, weight, gate, rows, dim, eps, offset ? 1.0f : 0.0f, gb);
    return velox_launch_status();
}

namespace {
__global__ void rope_table_kernel(float2* __restrict__ table, int len, int rotary_dim, float theta) {
    const int half = rotary_dim / 2;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < static_cast<long long>(len) * half;
         i += static_cast<long long>(gridDim.x) * blockDim.x)
        table[i] = rope_angle(static_cast<int>(i / half), static_cast<int>(i % half), rotary_dim, theta);
}

// Angle tables per (theta, rotary_dim), grown in steps of kRopeTableStep positions. Grow-only and never
// freed: recorded graphs keep the pointer and length they were captured with (positions past that
// length are computed in the kernel), so an outgrown table stays valid for them.
constexpr int kRopeTableStep = 1 << 16;
struct RopeTable {
    float theta;
    int rotary_dim;
    float2* table;
    int len;
};
std::mutex g_rope_mu;
std::vector<RopeTable> g_rope_tables;

RopeTable rope_table(int needed, int rotary_dim, float theta) {
    std::lock_guard<std::mutex> lock(g_rope_mu);
    RopeTable* t = nullptr;
    for (auto& e : g_rope_tables)
        if (e.theta == theta && e.rotary_dim == rotary_dim) t = &e;
    if (t != nullptr && t->len >= needed) return *t;
    const int len = (needed + kRopeTableStep - 1) / kRopeTableStep * kRopeTableStep;
    float2* table = nullptr;
    if (cudaMalloc(&table, static_cast<size_t>(len) * (rotary_dim / 2) * sizeof(float2)) != cudaSuccess) {
        (void)cudaGetLastError();
        return t ? *t : RopeTable{theta, rotary_dim, nullptr, 0};  // the kernel computes what is missing
    }
    rope_table_kernel<<<velox_grid_1d(static_cast<long long>(len) * (rotary_dim / 2), 256), 256>>>(table, len, rotary_dim,
                                                                                                    theta);
    if (t == nullptr) {
        g_rope_tables.push_back(RopeTable{theta, rotary_dim, table, len});
        return g_rope_tables.back();
    }
    t->table = table;
    t->len = len;
    return *t;
}
}  // namespace

// params: null, or device [pos0] (graph steps stage per-call values; see velox_cuda_stage).
VELOX_API int velox_portable_rope(float* x, int tokens, int heads, int head_dim, int rotary_dim, int pos0, float theta,
                                  const long long* params) {
    if (tokens <= 0) return 0;
    // Cover this call's positions (a recorded step covers its KV bucket the same way).
    const RopeTable tab = rope_table(pos0 + tokens + 1024, rotary_dim, theta);
    rope_kernel<<<tokens, 256, rotary_dim * sizeof(float)>>>(x, heads, head_dim, rotary_dim, pos0, theta, params,
                                                             tab.table, tab.len);
    return velox_launch_status();
}

// ---- norm_rope: column blocks of projections, per-head RMS norm and rotation, in one launch ----

namespace {
constexpr int kNormRopeParts = 4;

struct NormRopeParts {
    const float* x[kNormRopeParts];
    const float* w[kNormRopeParts];  // null: no norm
    float* y[kNormRopeParts];
    long long x_ld[kNormRopeParts];
    long long x_col[kNormRopeParts];
    long long y_off[kNormRopeParts];
    int heads[kNormRopeParts];
    int head_dim[kNormRopeParts];
    float offset[kNormRopeParts];
    int rope[kNormRopeParts];
};

// One block per (token, part, group of 8 heads), one warp per head. The norm is rms_norm_warp_kernel's (same sum
// order and expression), stored, then rope_kernel's rotation of the stored values (each warp
// reads back only its own head's writes). params: null, or device [pos0, y_off of each part].
template <int HP>
__global__ void norm_rope_kernel(NormRopeParts p, int rotary_dim, int pos0, float theta, float eps,
                                 const long long* __restrict__ params, const float2* __restrict__ table, int table_len) {
    const int t = blockIdx.x, part = blockIdx.y;
    long long y_off = p.y_off[part];
    if (params != nullptr) {  // staged by a graph step
        pos0 = static_cast<int>(params[0]);
        y_off = params[1 + part];
    }
    extern __shared__ float cs[];  // [half] cos, then [half] sin
    const int half = rotary_dim / 2, pos = pos0 + t;
    const bool rope = p.rope[part] != 0;
    if (rope) {
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            const float2 a = pos < table_len ? table[static_cast<size_t>(pos) * half + i] : rope_angle(pos, i, rotary_dim, theta);
            cs[i] = a.x;
            cs[half + i] = a.y;
        }
        __syncthreads();
    }
    const int heads = p.heads[part], dim = p.head_dim[part];
    const float* w = p.w[part];
    const float offset = p.offset[part];
    const int warps = blockDim.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    // Heads of up to 256 values in whole warp strides, rotated pairs in one lane (HP: half / 32):
    // every operand in registers, one memory round trip. Otherwise through y in memory.
    const int per = dim / VELOX_WARP;
    const bool regs = dim % VELOX_WARP == 0 && per <= 8 && (!rope || half == HP * VELOX_WARP);
    for (int h = blockIdx.z * warps + threadIdx.x / VELOX_WARP; h < heads; h += warps * gridDim.z) {
        const float* xr = p.x[part] + static_cast<size_t>(t) * p.x_ld[part] + p.x_col[part] + static_cast<size_t>(h) * dim;
        float* yr = p.y[part] + y_off + (static_cast<size_t>(t) * heads + h) * dim;
        if (regs) {
            float v[8], wv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (j < per) {
                    v[j] = xr[lane + j * VELOX_WARP];
                    if (w != nullptr) wv[j] = w[lane + j * VELOX_WARP];
                }
            if (w != nullptr) {
                float ss = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (j < per) ss += v[j] * v[j];
                ss = velox_warp_sum(ss);
                const float inv = rsqrtf(ss / dim + eps);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (j < per) v[j] = v[j] * inv * (offset + wv[j]);
            }
            if (HP > 0 && rope) {
#pragma unroll
                for (int j = 0; j < HP; ++j) {
                    const int i = lane + j * VELOX_WARP;
                    const float a = v[j], b = v[j + HP], c = cs[i], s = cs[half + i];
                    v[j] = a * c - b * s;
                    v[j + HP] = a * s + b * c;
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (j < per) yr[lane + j * VELOX_WARP] = v[j];
            continue;
        }
        if (w != nullptr) {
            float ss = 0.0f;
            for (int i = lane; i < dim; i += VELOX_WARP) ss += xr[i] * xr[i];
            ss = velox_warp_sum(ss);
            const float inv = rsqrtf(ss / dim + eps);
            for (int i = lane; i < dim; i += VELOX_WARP) yr[i] = xr[i] * inv * (offset + w[i]);
        } else {
            for (int i = lane; i < dim; i += VELOX_WARP) yr[i] = xr[i];
        }
        if (rope) {
            __syncwarp();
            for (int i = lane; i < half; i += VELOX_WARP) {
                const float a = yr[i], b = yr[i + half], c = cs[i], s = cs[half + i];
                yr[i] = a * c - b * s;
                yr[i + half] = a * s + b * c;
            }
        }
    }
}
}  // namespace

// Up to kNormRopeParts parts per launch (arrays of n). w[i] null: part i is not normed; offset[i]
// selects NormKind::Offset. params: null, or device [pos0, y_off[0 .. n]].
VELOX_API int velox_portable_norm_rope(int n, const float* const* x, const long long* x_ld, const long long* x_col,
                                       const float* const* w, const int* offset, float* const* y,
                                       const long long* y_off, const int* heads, const int* head_dim,
                                       const int* rope, int tokens, int rotary_dim, int pos0, float theta, float eps,
                                       const long long* params) {
    if (tokens <= 0 || n <= 0) return 0;
    if (n > kNormRopeParts) return VELOX_ERR_UNSUPPORTED;
    NormRopeParts p{};
    bool any_rope = false;
    for (int i = 0; i < n; ++i) {
        // Norms over rows wider than a warp's kernel take rms_norm_kernel's sum order: not fused.
        if (w[i] != nullptr && head_dim[i] > 1024) return VELOX_ERR_UNSUPPORTED;
        p.x[i] = x[i];
        p.w[i] = w[i];
        p.y[i] = y[i];
        p.x_ld[i] = x_ld[i];
        p.x_col[i] = x_col[i];
        p.y_off[i] = y_off[i];
        p.heads[i] = heads[i];
        p.head_dim[i] = head_dim[i];
        p.offset[i] = offset[i] ? 1.0f : 0.0f;
        p.rope[i] = rope[i];
        any_rope = any_rope || rope[i] != 0;
    }
    // rope_kernel's angle table (velox_portable_rope covers the same positions).
    const RopeTable tab = any_rope ? rope_table(pos0 + tokens + 1024, rotary_dim, theta) : RopeTable{theta, rotary_dim, nullptr, 0};
    // One warp per head: blocks of 8 warps, head groups across grid.z.
    int max_heads = 1;
    for (int i = 0; i < n; ++i) max_heads = heads[i] > max_heads ? heads[i] : max_heads;
    const dim3 grid(tokens, n, (max_heads + 7) / 8);
    const size_t smem = any_rope ? rotary_dim * sizeof(float) : 0;
    const int hp = rotary_dim % (2 * VELOX_WARP) == 0 ? rotary_dim / (2 * VELOX_WARP) : 0;
    if (hp == 1)
        norm_rope_kernel<1><<<grid, 256, smem>>>(p, rotary_dim, pos0, theta, eps, params, tab.table, tab.len);
    else if (hp == 2)
        norm_rope_kernel<2><<<grid, 256, smem>>>(p, rotary_dim, pos0, theta, eps, params, tab.table, tab.len);
    else if (hp == 4)
        norm_rope_kernel<4><<<grid, 256, smem>>>(p, rotary_dim, pos0, theta, eps, params, tab.table, tab.len);
    else
        norm_rope_kernel<0><<<grid, 256, smem>>>(p, rotary_dim, pos0, theta, eps, params, tab.table, tab.len);
    return velox_launch_status();
}

VELOX_API int velox_portable_silu_mul(float* gate, const float* up, long long len) {
    silu_mul_kernel<<<velox_grid_1d(len, 256), 256>>>(gate, up, len);
    return velox_launch_status();
}

VELOX_API int velox_portable_add(float* acc, const float* x, long long len) {
    add_kernel<<<velox_grid_1d(len, 256), 256>>>(acc, x, len);
    return velox_launch_status();
}

namespace {

// Split-KV (flash-decoding) attention for few queries over a long cache: each (token, head, split)
// warp reduces kSplitKeys keys to a partial (max, sum, acc), then one warp per (token, head)
// merges the splits.
constexpr int kSplitKeys = 256;  // widest split; short caches use narrower ones

template <int PER>
__global__ void attention_partial_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                         const float* __restrict__ v, float* __restrict__ part_acc,
                                         float* __restrict__ part_ml, int heads, int kv_heads, int head_dim, int pos0,
                                         float scale, int splits, int split_keys) {
    const int h = blockIdx.x, t = blockIdx.y, sp = blockIdx.z, lane = threadIdx.x;
    const int kvh = h / (heads / kv_heads);
    const size_t q_off = (static_cast<size_t>(t) * heads + h) * head_dim;
    const int visible = pos0 + t + 1;
    const int j0 = sp * split_keys, j1 = min(j0 + split_keys, visible);
    float qr[PER], acc[PER];
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        qr[p] = d < head_dim ? q[q_off + d] * scale : 0.0f;
        acc[p] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (int j = j0; j < j1; ++j) {
        const size_t kv_off = (static_cast<size_t>(j) * kv_heads + kvh) * head_dim;
        float s = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            if (d < head_dim) s += qr[p] * k[kv_off + d];
        }
        s = velox_warp_sum(s);
        const float m_new = fmaxf(m, s);
        const float corr = expf(m - m_new), pj = expf(s - m_new);
        l = l * corr + pj;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            if (d < head_dim) acc[p] = acc[p] * corr + pj * v[kv_off + d];
        }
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

template <int PER>
__global__ void attention_combine_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_ml,
                                         float* __restrict__ out, int heads, int head_dim, int splits) {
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
    const size_t o_off = (static_cast<size_t>(t) * heads + h) * head_dim;
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        if (d < head_dim) out[o_off + d] = acc[p] / gl;
    }
}

// Grow-only scratch for split partials. Engine work is serialized, so one buffer suffices.
float* split_scratch(size_t floats) {
    static VeloxScratch s;
    return static_cast<float*>(s.get(floats * sizeof(float)));
}

template <int PER>
int attention_split(const float* q, const float* k, const float* v, float* out, int tokens, int heads, int kv_heads,
                    int head_dim, int pos0, float scale) {
    // Aim for ~4096 partial warps: each warp walks its keys serially (a dependent load chain per
    // key), so short splits are what hides memory latency. 16..256 keys each.
    const int kv = pos0 + tokens;
    const int want = (4096 + tokens * heads - 1) / (tokens * heads);
    int split_keys = (kv + want - 1) / want;
    split_keys = split_keys < 16 ? 16 : split_keys > kSplitKeys ? kSplitKeys : split_keys;
    const int splits = (kv + split_keys - 1) / split_keys;
    const size_t parts = static_cast<size_t>(tokens) * heads * splits;
    float* scratch = split_scratch(parts * (head_dim + 2));
    if (scratch == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    float* part_acc = scratch;
    float* part_ml = scratch + parts * head_dim;
    attention_partial_kernel<PER><<<dim3(heads, tokens, splits), VELOX_WARP>>>(q, k, v, part_acc, part_ml, heads,
                                                                              kv_heads, head_dim, pos0, scale, splits, split_keys);
    attention_combine_kernel<PER><<<dim3(heads, tokens), VELOX_WARP>>>(part_acc, part_ml, out, heads, head_dim,
                                                                       splits);
    return velox_launch_status();
}

// GQA-packed split attention for few tokens over a long cache (decode, speculative verify): one
// block owns a KV head, a key split and up to kGqaRows query rows (token x head of that group),
// stages each K/V tile in shared memory once and serves every row from it, instead of every
// (token, head) warp re-reading the same keys.
constexpr int kGqaWarps = 8, kGqaRowsPerWarp = 4, kGqaRows = kGqaWarps * kGqaRowsPerWarp;

template <int PER, int TK>
__global__ void __launch_bounds__(kGqaWarps* VELOX_WARP)
    attention_gqa_partial_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                 const float* __restrict__ v, float* __restrict__ part_acc,
                                 float* __restrict__ part_ml, int tokens, int heads, int kv_heads, int head_dim,
                                 int pos0, float scale, int splits, int split_keys,
                                 const long long* __restrict__ params) {
    if (params != nullptr) {  // staged by a graph step: [pos0, k_cache, v_cache]
        pos0 = static_cast<int>(params[0]);
        k = reinterpret_cast<const float*>(params[1]);
        v = reinterpret_cast<const float*>(params[2]);
    }
    extern __shared__ float gqa_smem[];
    float* ks = gqa_smem;
    float* vs = gqa_smem + TK * head_dim;
    const int kvh = blockIdx.x, sp = blockIdx.y, rg = blockIdx.z;
    const int group = heads / kv_heads, rows = tokens * group;
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    float qr[kGqaRowsPerWarp][PER], acc[kGqaRowsPerWarp][PER], m[kGqaRowsPerWarp], l[kGqaRowsPerWarp];
    int last[kGqaRowsPerWarp];  // last visible key, -1 for a padding row
#pragma unroll
    for (int i = 0; i < kGqaRowsPerWarp; ++i) {
        const int r = rg * kGqaRows + warp * kGqaRowsPerWarp + i;
        const int t = r / group, h = kvh * group + r % group;
        last[i] = r < rows ? pos0 + t : -1;
        m[i] = -INFINITY;
        l[i] = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            qr[i][p] = r < rows && d < head_dim ? q[(static_cast<size_t>(t) * heads + h) * head_dim + d] * scale : 0.0f;
            acc[i][p] = 0.0f;
        }
    }
    const int j0 = sp * split_keys, j1 = min(j0 + split_keys, pos0 + tokens);
    const int vec = head_dim / 4;
    for (int base = j0; base < j1; base += TK) {
        const int n = min(TK, j1 - base);
        __syncthreads();
        for (int idx = threadIdx.x; idx < n * vec; idx += blockDim.x) {
            const int key = idx / vec, d4 = idx % vec;
            const size_t off = (static_cast<size_t>(base + key) * kv_heads + kvh) * head_dim;
            reinterpret_cast<float4*>(ks)[key * vec + d4] = reinterpret_cast<const float4*>(k + off)[d4];
            reinterpret_cast<float4*>(vs)[key * vec + d4] = reinterpret_cast<const float4*>(v + off)[d4];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kGqaRowsPerWarp; ++i) {
            const int stop = min(n, last[i] - base + 1);  // warp-uniform
            for (int jj = 0; jj < stop; ++jj) {
                const float* kr = ks + jj * head_dim;
                float s = 0.0f;
#pragma unroll
                for (int p = 0; p < PER; ++p)
                    if (lane + p * VELOX_WARP < head_dim) s += qr[i][p] * kr[lane + p * VELOX_WARP];
                s = velox_warp_sum(s);
                const float m_new = fmaxf(m[i], s);
                const float corr = expf(m[i] - m_new), pj = expf(s - m_new);
                l[i] = l[i] * corr + pj;
                const float* vr = vs + jj * head_dim;
#pragma unroll
                for (int p = 0; p < PER; ++p)
                    if (lane + p * VELOX_WARP < head_dim) acc[i][p] = acc[i][p] * corr + pj * vr[lane + p * VELOX_WARP];
                m[i] = m_new;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < kGqaRowsPerWarp; ++i) {
        const int r = rg * kGqaRows + warp * kGqaRowsPerWarp + i;
        if (r >= rows) continue;
        const int t = r / group, h = kvh * group + r % group;
        const size_t idx = (static_cast<size_t>(t) * heads + h) * splits + sp;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            if (d < head_dim) part_acc[idx * head_dim + d] = acc[i][p];
        }
        if (lane == 0) {
            part_ml[2 * idx] = m[i];
            part_ml[2 * idx + 1] = l[i];
        }
    }
}

template <int PER>
int attention_gqa(const float* q, const float* k, const float* v, float* out, int tokens, int heads, int kv_heads,
                  int head_dim, int pos0, float scale, const long long* params, int kv_grid) {
    constexpr int TK = PER >= 8 ? 16 : 32;
    // Graph steps size the grid for a bucket of context lengths (kv_grid); the kernel reads the
    // actual position and leaves splits past it empty.
    // Sized for the KV bucket in every mode, so eager and recorded steps reduce in the same order.
    const int kv = kv_grid >= pos0 + tokens ? kv_grid : pos0 + tokens;
    const int group_rows = tokens * (heads / kv_heads);
    const int rgs = (group_rows + kGqaRows - 1) / kGqaRows;
    // About two blocks per SM, at least two tiles of keys per split.
    const int want = (340 + kv_heads * rgs - 1) / (kv_heads * rgs);
    int split_keys = (kv + want - 1) / want;
    split_keys = (split_keys < 2 * TK ? 2 * TK : split_keys + TK - 1) / TK * TK;
    const int splits = (kv + split_keys - 1) / split_keys;
    const size_t parts = static_cast<size_t>(tokens) * heads * splits;
    float* scratch = split_scratch(parts * (head_dim + 2));
    if (scratch == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    float* part_acc = scratch;
    float* part_ml = scratch + parts * head_dim;
    const size_t smem = static_cast<size_t>(2) * TK * head_dim * sizeof(float);
    attention_gqa_partial_kernel<PER, TK><<<dim3(kv_heads, splits, rgs), kGqaWarps * VELOX_WARP, smem>>>(
        q, k, v, part_acc, part_ml, tokens, heads, kv_heads, head_dim, pos0, scale, splits, split_keys, params);
    attention_combine_kernel<PER><<<dim3(heads, tokens), VELOX_WARP>>>(part_acc, part_ml, out, heads, head_dim,
                                                                       splits);
    return velox_launch_status();
}

// Scoring windows over a shared prefix (see Backend::attention_windows): query token t = w * window + j
// sees the prefix keys [0, pos0) and its window's keys [pos0 + w * window, pos0 + t]. As in the GQA
// kernel, a block owns a KV head, a split of the prefix and up to kGqaRows (token x head) rows, and
// stages each K/V tile once for all of them; split 0 also walks the window keys of its rows.
template <int PER, int TK>
__global__ void __launch_bounds__(kGqaWarps* VELOX_WARP)
    attention_windows_partial_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                     const float* __restrict__ v, float* __restrict__ part_acc,
                                     float* __restrict__ part_ml, int tokens, int heads, int kv_heads,
                                     int head_dim, int pos0, int window, float scale, int splits,
                                     int split_keys) {
    extern __shared__ float win_smem[];
    float* ks = win_smem;
    float* vs = win_smem + TK * head_dim;
    const int kvh = blockIdx.x, sp = blockIdx.y, rg = blockIdx.z;
    const int group = heads / kv_heads, rows = tokens * group;
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    float qr[kGqaRowsPerWarp][PER], acc[kGqaRowsPerWarp][PER], m[kGqaRowsPerWarp], l[kGqaRowsPerWarp];
    int lo[kGqaRowsPerWarp], last[kGqaRowsPerWarp];  // the row's window keys; last -1 for a padding row
#pragma unroll
    for (int i = 0; i < kGqaRowsPerWarp; ++i) {
        const int r = rg * kGqaRows + warp * kGqaRowsPerWarp + i;
        const int t = r / group, h = kvh * group + r % group;
        last[i] = r < rows ? pos0 + t : -1;
        lo[i] = pos0 + t / window * window;
        m[i] = -INFINITY;
        l[i] = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            qr[i][p] = r < rows && d < head_dim ? q[(static_cast<size_t>(t) * heads + h) * head_dim + d] * scale : 0.0f;
            acc[i][p] = 0.0f;
        }
    }
    // The block's tokens, and so the window keys any of its rows sees.
    const int r0 = rg * kGqaRows, r1 = min(rows, r0 + kGqaRows) - 1;
    const int t_lo = r0 / group, t_hi = r1 / group;
    const int vec = head_dim / 4;
    for (int part = 0; part < 2; ++part) {
        // Part 0: this split's share of the prefix; part 1 (split 0): the window keys.
        const int a = part == 0 ? min(sp * split_keys, pos0) : sp == 0 ? pos0 + t_lo / window * window : 0;
        const int b = part == 0 ? min(a + split_keys, pos0) : sp == 0 ? pos0 + t_hi + 1 : 0;
        for (int base = a; base < b; base += TK) {
            const int n = min(TK, b - base);
            __syncthreads();
            for (int idx = threadIdx.x; idx < n * vec; idx += blockDim.x) {
                const int key = idx / vec, d4 = idx % vec;
                const size_t off = (static_cast<size_t>(base + key) * kv_heads + kvh) * head_dim;
                reinterpret_cast<float4*>(ks)[key * vec + d4] = reinterpret_cast<const float4*>(k + off)[d4];
                reinterpret_cast<float4*>(vs)[key * vec + d4] = reinterpret_cast<const float4*>(v + off)[d4];
            }
            __syncthreads();
            if (part == 0) {
                // Every row sees every prefix key (a padding row's results are never written):
                // four keys of all the warp's rows at a time, so their sixteen reductions overlap.
                int jj = 0;
                for (; jj + 4 <= n; jj += 4) {
                    float s[kGqaRowsPerWarp][4];
#pragma unroll
                    for (int i = 0; i < kGqaRowsPerWarp; ++i)
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const float* kr = ks + (jj + u) * head_dim;
                            float x = 0.0f;
#pragma unroll
                            for (int p = 0; p < PER; ++p)
                                if (lane + p * VELOX_WARP < head_dim) x += qr[i][p] * kr[lane + p * VELOX_WARP];
                            s[i][u] = x;
                        }
#pragma unroll
                    for (int o = VELOX_WARP / 2; o > 0; o >>= 1)
#pragma unroll
                        for (int i = 0; i < kGqaRowsPerWarp; ++i)
#pragma unroll
                            for (int u = 0; u < 4; ++u) s[i][u] += __shfl_xor_sync(0xffffffffu, s[i][u], o);
#pragma unroll
                    for (int i = 0; i < kGqaRowsPerWarp; ++i) {
                        const float m_new = fmaxf(fmaxf(m[i], fmaxf(s[i][0], s[i][1])), fmaxf(s[i][2], s[i][3]));
                        const float corr = expf(m[i] - m_new);
                        float pu[4];
#pragma unroll
                        for (int u = 0; u < 4; ++u) pu[u] = expf(s[i][u] - m_new);
                        l[i] = l[i] * corr + (pu[0] + pu[1]) + (pu[2] + pu[3]);
#pragma unroll
                        for (int p = 0; p < PER; ++p) {
                            const int d = lane + p * VELOX_WARP;
                            if (d >= head_dim) continue;
                            float a = acc[i][p] * corr;
#pragma unroll
                            for (int u = 0; u < 4; ++u) a += pu[u] * vs[(jj + u) * head_dim + d];
                            acc[i][p] = a;
                        }
                        m[i] = m_new;
                    }
                }
                for (; jj < n; ++jj) {
#pragma unroll
                    for (int i = 0; i < kGqaRowsPerWarp; ++i) {
                        const float* kr = ks + jj * head_dim;
                        float x = 0.0f;
#pragma unroll
                        for (int p = 0; p < PER; ++p)
                            if (lane + p * VELOX_WARP < head_dim) x += qr[i][p] * kr[lane + p * VELOX_WARP];
                        x = velox_warp_sum(x);
                        const float m_new = fmaxf(m[i], x);
                        const float corr = expf(m[i] - m_new), pj = expf(x - m_new);
                        l[i] = l[i] * corr + pj;
                        const float* vr = vs + jj * head_dim;
#pragma unroll
                        for (int p = 0; p < PER; ++p)
                            if (lane + p * VELOX_WARP < head_dim)
                                acc[i][p] = acc[i][p] * corr + pj * vr[lane + p * VELOX_WARP];
                        m[i] = m_new;
                    }
                }
                continue;
            }
#pragma unroll
            for (int i = 0; i < kGqaRowsPerWarp; ++i) {
                // Warp-uniform: the row's own window keys.
                const int start = max(0, lo[i] - base);
                const int stop = min(n, last[i] - base + 1);
                for (int jj = start; jj < stop; ++jj) {
                    const float* kr = ks + jj * head_dim;
                    float s = 0.0f;
#pragma unroll
                    for (int p = 0; p < PER; ++p)
                        if (lane + p * VELOX_WARP < head_dim) s += qr[i][p] * kr[lane + p * VELOX_WARP];
                    s = velox_warp_sum(s);
                    const float m_new = fmaxf(m[i], s);
                    const float corr = expf(m[i] - m_new), pj = expf(s - m_new);
                    l[i] = l[i] * corr + pj;
                    const float* vr = vs + jj * head_dim;
#pragma unroll
                    for (int p = 0; p < PER; ++p)
                        if (lane + p * VELOX_WARP < head_dim)
                            acc[i][p] = acc[i][p] * corr + pj * vr[lane + p * VELOX_WARP];
                    m[i] = m_new;
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < kGqaRowsPerWarp; ++i) {
        const int r = rg * kGqaRows + warp * kGqaRowsPerWarp + i;
        if (r >= rows) continue;
        const int t = r / group, h = kvh * group + r % group;
        const size_t idx = (static_cast<size_t>(t) * heads + h) * splits + sp;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            if (d < head_dim) part_acc[idx * head_dim + d] = acc[i][p];
        }
        if (lane == 0) {
            part_ml[2 * idx] = m[i];
            part_ml[2 * idx + 1] = l[i];
        }
    }
}

template <int PER>
int attention_windows(const float* q, const float* k, const float* v, float* out, int tokens, int window, int heads,
                      int kv_heads, int head_dim, int pos0, float scale) {
    constexpr int TK = PER >= 8 ? 16 : 32;
    const int rgs = (tokens * (heads / kv_heads) + kGqaRows - 1) / kGqaRows;
    // About two blocks per SM: the prefix splits when the windows alone do not fill the GPU.
    const int want = (340 + kv_heads * rgs - 1) / (kv_heads * rgs);
    int split_keys = (pos0 + want - 1) / want;
    split_keys = (split_keys < 2 * TK ? 2 * TK : split_keys + TK - 1) / TK * TK;
    const int splits = pos0 > 0 ? (pos0 + split_keys - 1) / split_keys : 1;
    if (rgs > 65535 || splits > 65535) return VELOX_ERR_UNSUPPORTED;
    const size_t parts = static_cast<size_t>(tokens) * heads * splits;
    float* scratch = split_scratch(parts * (head_dim + 2));
    if (scratch == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    float* part_acc = scratch;
    float* part_ml = scratch + parts * head_dim;
    const size_t smem = static_cast<size_t>(2) * TK * head_dim * sizeof(float);
    attention_windows_partial_kernel<PER, TK><<<dim3(kv_heads, splits, rgs), kGqaWarps * VELOX_WARP, smem>>>(
        q, k, v, part_acc, part_ml, tokens, heads, kv_heads, head_dim, pos0, window, scale, splits, split_keys);
    attention_combine_kernel<PER><<<dim3(heads, tokens), VELOX_WARP>>>(part_acc, part_ml, out, heads, head_dim,
                                                                       splits);
    return velox_launch_status();
}

}  // namespace

// Scoring windows over a shared prefix (see Backend::attention_windows); f32 k and v hold the prefix
// at rows 0 .. pos0 and window w at rows pos0 + w * window.
VELOX_API int velox_portable_attention_windows(const float* q, const float* k, const float* v, float* out, int tokens,
                                               int window, int heads, int kv_heads, int head_dim, int pos0,
                                               float scale) {
    if (window <= 0 || tokens % window != 0 || tokens > 65535 || head_dim % 32 != 0 || head_dim > 256 ||
        heads % kv_heads != 0)
        return VELOX_ERR_UNSUPPORTED;
    if (head_dim <= 64)
        return attention_windows<2>(q, k, v, out, tokens, window, heads, kv_heads, head_dim, pos0, scale);
    if (head_dim <= 128)
        return attention_windows<4>(q, k, v, out, tokens, window, heads, kv_heads, head_dim, pos0, scale);
    return attention_windows<8>(q, k, v, out, tokens, window, heads, kv_heads, head_dim, pos0, scale);
}

// params: null, or device [pos0, k_cache, v_cache] staged by a graph step, with kv_grid >= pos0 + tokens
// sizing the grid (only the GQA decode / verify path reads it).
VELOX_API int velox_portable_attention(const float* q, const float* k, const float* v, float* out, int tokens,
                                       int heads, int kv_heads, int head_dim, int pos0, float scale,
                                       const long long* params, int kv_grid) {
    if (tokens > 65535) return VELOX_ERR_UNSUPPORTED;
    const bool gqa = tokens <= 16 && head_dim % 32 == 0 && head_dim <= 256 && heads % kv_heads == 0 &&
                     heads / kv_heads > 1;
    if (params != nullptr && !gqa) return VELOX_ERR_UNSUPPORTED;
    // Decode / verify: share each K/V tile across the query heads of its group and the tokens.
    if (gqa) {
        if (head_dim <= 64)
            return attention_gqa<2>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, params, kv_grid);
        if (head_dim <= 128)
            return attention_gqa<4>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, params, kv_grid);
        return attention_gqa<8>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale, params, kv_grid);
    }
    // Few queries over a long cache: split the keys so the whole GPU works on them.
    if (tokens * heads <= 2048 && head_dim <= 256) {
        if (head_dim <= 64) return attention_split<2>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale);
        if (head_dim <= 128) return attention_split<4>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale);
        return attention_split<8>(q, k, v, out, tokens, heads, kv_heads, head_dim, pos0, scale);
    }
    dim3 grid(heads, tokens);
    if (head_dim <= 32) {
        attention_warp_kernel<1><<<grid, VELOX_WARP>>>(q, k, v, out, heads, kv_heads, head_dim, pos0, scale);
    } else if (head_dim <= 64) {
        attention_warp_kernel<2><<<grid, VELOX_WARP>>>(q, k, v, out, heads, kv_heads, head_dim, pos0, scale);
    } else if (head_dim <= 128) {
        attention_warp_kernel<4><<<grid, VELOX_WARP>>>(q, k, v, out, heads, kv_heads, head_dim, pos0, scale);
    } else if (head_dim <= 256) {
        attention_warp_kernel<8><<<grid, VELOX_WARP>>>(q, k, v, out, heads, kv_heads, head_dim, pos0, scale);
    } else {
        return VELOX_ERR_UNSUPPORTED;
    }
    return velox_launch_status();
}

namespace {
// Block attention partials (DFlash drafts): token t's keys are its visible context positions
// [ctx_start(t), pos0), read from the ring at p % ring, then the block's own rows.
template <int PER>
__global__ void attention_block_partial_kernel(const float* __restrict__ q, const float* __restrict__ k_ctx,
                                               const float* __restrict__ v_ctx, const float* __restrict__ k_blk,
                                               const float* __restrict__ v_blk, float* __restrict__ part_acc,
                                               float* __restrict__ part_ml, int tokens, int heads, int kv_heads,
                                               int head_dim, long long pos0, long long ctx_lo, int window, int ring,
                                               float scale, int splits, int split_keys, int causal) {
    const int h = blockIdx.x, t = blockIdx.y, sp = blockIdx.z, lane = threadIdx.x;
    const int kvh = h / (heads / kv_heads);
    const size_t q_off = (static_cast<size_t>(t) * heads + h) * head_dim;
    long long start = pos0 + t + 1 - window;
    if (start < ctx_lo) start = ctx_lo;
    const int n_ctx = static_cast<int>(pos0 - start);
    // Causal blocks: token t sees block rows 0 ..= t.
    const int total = n_ctx + (causal ? t + 1 : tokens);
    const int j0 = sp * split_keys, j1 = min(j0 + split_keys, total);
    float qr[PER], acc[PER];
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int d = lane + p * VELOX_WARP;
        qr[p] = d < head_dim ? q[q_off + d] * scale : 0.0f;
        acc[p] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (int j = j0; j < j1; ++j) {
        const float* kr;
        const float* vr;
        if (j < n_ctx) {
            const size_t row = static_cast<size_t>((start + j) % ring);
            kr = k_ctx + (row * kv_heads + kvh) * head_dim;
            vr = v_ctx + (row * kv_heads + kvh) * head_dim;
        } else {
            const size_t row = static_cast<size_t>(j - n_ctx);
            kr = k_blk + (row * kv_heads + kvh) * head_dim;
            vr = v_blk + (row * kv_heads + kvh) * head_dim;
        }
        float s = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            if (d < head_dim) s += qr[p] * kr[d];
        }
        s = velox_warp_sum(s);
        const float m_new = fmaxf(m, s);
        const float corr = expf(m - m_new), pj = expf(s - m_new);
        l = l * corr + pj;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int d = lane + p * VELOX_WARP;
            if (d < head_dim) acc[p] = acc[p] * corr + pj * vr[d];
        }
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

// GQA-packed block attention: a block owns a KV head, a key split and up to kGqaRows query rows
// (token x head of the group), so each K/V tile is read once into shared memory for all of them.
// Keys are indexed over token 0's view (the widest): context positions [start0, pos0), then the
// block's rows; a row skips context keys before its own window start.
//
// Within a tile of kGqaTile keys a lane owns one key: it forms that key's score against each of
// its warp's rows (the row's query read through L1, the key padded in shared memory so the lanes
// hit distinct banks), the tile's softmax is one warp reduction per row, and the value sum walks
// the tile with each probability broadcast from its lane. A lane's output slice is dims
// 4 (lane + 32 c) .. + 3, so value rows are read as float4. This is ~3x fewer instructions than a
// warp reduction per (row, key).
constexpr int kGqaTile = VELOX_WARP;  // keys per tile: one per lane

__device__ __forceinline__ float gqa_warp_max(float v) {
    for (int o = VELOX_WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

template <int PER>
__global__ void __launch_bounds__(kGqaWarps* VELOX_WARP)
    attention_block_gqa_kernel(const float* __restrict__ q, const float* __restrict__ k_ctx,
                               const float* __restrict__ v_ctx, const float* __restrict__ k_blk,
                               const float* __restrict__ v_blk, float* __restrict__ part_acc,
                               float* __restrict__ part_ml, int tokens, int heads, int kv_heads, int head_dim,
                               long long pos0, long long start0, int window, int ring, float scale, int splits,
                               int split_keys, int causal, int row_groups,
                               const long long* __restrict__ params) {
    // Several sequences' blocks in one grid: z = sequence * row_groups + row group.
    const int seq = blockIdx.z / row_groups;
    q += static_cast<size_t>(seq) * tokens * heads * head_dim;
    k_blk += static_cast<size_t>(seq) * tokens * kv_heads * head_dim;
    v_blk += static_cast<size_t>(seq) * tokens * kv_heads * head_dim;
    part_acc += static_cast<size_t>(seq) * tokens * heads * splits * head_dim;
    part_ml += static_cast<size_t>(seq) * tokens * heads * splits * 2;
    if (params != nullptr) {
        params += 4 * seq;
        // Staged by a graph step: the block's position, context start (window-clamped here) and
        // context rings, so one recording serves any sequence.
        pos0 = params[0];
        start0 = pos0 + 1 - window;
        if (start0 < params[1]) start0 = params[1];
        k_ctx = reinterpret_cast<const float*>(params[2]);
        v_ctx = reinterpret_cast<const float*>(params[3]);
    }
    constexpr int KS = PER * VELOX_WARP + 4;  // padded key stride (floats): lanes on distinct banks
    constexpr int NV = PER >= 4 ? PER / 4 : 1;  // float4 chunks of a lane's output slice
    extern __shared__ float gqa_smem[];
    float* ks = gqa_smem;                     // [kGqaTile][KS]
    float* vs = gqa_smem + kGqaTile * KS;     // [kGqaTile][PER * VELOX_WARP]
    const int kvh = blockIdx.x, sp = blockIdx.y, rg = blockIdx.z - seq * row_groups;
    const int group = heads / kv_heads, rows = tokens * group;
    const int warp = threadIdx.x / VELOX_WARP, lane = threadIdx.x % VELOX_WARP;
    const int n_ctx = static_cast<int>(pos0 - start0);
    const float* qrow[kGqaRowsPerWarp];
    float acc[kGqaRowsPerWarp][NV * 4], m[kGqaRowsPerWarp], l[kGqaRowsPerWarp];
    int first[kGqaRowsPerWarp];  // first visible key index; rows past `rows` see nothing
    int last[kGqaRowsPerWarp];   // one past the last visible key index (causal blocks)
#pragma unroll
    for (int i = 0; i < kGqaRowsPerWarp; ++i) {
        const int r = rg * kGqaRows + warp * kGqaRowsPerWarp + i;
        const int t = r / group, h = kvh * group + r % group;
        long long start = pos0 + t + 1 - window;
        if (start < start0) start = start0;
        first[i] = r < rows ? static_cast<int>(start - start0) : 0x7fffffff;
        last[i] = causal ? n_ctx + t + 1 : 0x7fffffff;
        qrow[i] = q + (r < rows ? (static_cast<size_t>(t) * heads + h) * head_dim : 0);
        m[i] = -INFINITY;
        l[i] = 0.0f;
#pragma unroll
        for (int e = 0; e < NV * 4; ++e) acc[i][e] = 0.0f;
    }
    const int j0 = sp * split_keys, j1 = min(j0 + split_keys, n_ctx + tokens);
    const int vec = head_dim / 4;
    for (int base = j0; base < j1; base += kGqaTile) {
        const int n = min(kGqaTile, j1 - base);
        __syncthreads();
        for (int idx = threadIdx.x; idx < n * vec; idx += blockDim.x) {
            const int key = idx / vec, d4 = idx % vec, j = base + key;
            const size_t row = j < n_ctx ? static_cast<size_t>((start0 + j) % ring) : static_cast<size_t>(j - n_ctx);
            const float* kb = j < n_ctx ? k_ctx : k_blk;
            const float* vb = j < n_ctx ? v_ctx : v_blk;
            const size_t off = (row * kv_heads + kvh) * head_dim;
            *reinterpret_cast<float4*>(ks + key * KS + 4 * d4) = reinterpret_cast<const float4*>(kb + off)[d4];
            reinterpret_cast<float4*>(vs)[key * vec + d4] = reinterpret_cast<const float4*>(vb + off)[d4];
        }
        __syncthreads();
        // Scores: this lane's key against the warp's rows.
        const int j = base + lane;
        float s[kGqaRowsPerWarp];
#pragma unroll
        for (int i = 0; i < kGqaRowsPerWarp; ++i) s[i] = 0.0f;
        const float* kr = ks + lane * KS;
#pragma unroll 4
        for (int d4 = 0; d4 < vec; ++d4) {
            const float4 kv = *reinterpret_cast<const float4*>(kr + 4 * d4);
#pragma unroll
            for (int i = 0; i < kGqaRowsPerWarp; ++i) {
                const float4 qv = __ldg(reinterpret_cast<const float4*>(qrow[i]) + d4);
                s[i] = fmaf(qv.x, kv.x, s[i]);
                s[i] = fmaf(qv.y, kv.y, s[i]);
                s[i] = fmaf(qv.z, kv.z, s[i]);
                s[i] = fmaf(qv.w, kv.w, s[i]);
            }
        }
        // The tile's softmax per row, folded into the running (m, l, acc).
        float p[kGqaRowsPerWarp];
#pragma unroll
        for (int i = 0; i < kGqaRowsPerWarp; ++i) {
            const bool vis = lane < n && j >= first[i] && j < last[i];
            s[i] = vis ? s[i] * scale : -INFINITY;
            const float mt = gqa_warp_max(s[i]);
            if (mt == -INFINITY) {  // warp-uniform: the row sees no key of this tile
                p[i] = 0.0f;
                continue;
            }
            const float m_new = fmaxf(m[i], mt);
            const float corr = expf(m[i] - m_new);
            p[i] = expf(s[i] - m_new);
            l[i] = l[i] * corr + velox_warp_sum(p[i]);
            m[i] = m_new;
#pragma unroll
            for (int e = 0; e < NV * 4; ++e) acc[i][e] *= corr;
        }
        for (int jj = 0; jj < n; ++jj) {
            float pj[kGqaRowsPerWarp];
#pragma unroll
            for (int i = 0; i < kGqaRowsPerWarp; ++i) pj[i] = __shfl_sync(0xffffffffu, p[i], jj);
#pragma unroll
            for (int c = 0; c < NV; ++c) {
                const int d0 = 4 * (lane + VELOX_WARP * c);
                if (d0 < head_dim) {
                    const float4 vv = *reinterpret_cast<const float4*>(vs + jj * head_dim + d0);
#pragma unroll
                    for (int i = 0; i < kGqaRowsPerWarp; ++i) {
                        acc[i][4 * c] = fmaf(pj[i], vv.x, acc[i][4 * c]);
                        acc[i][4 * c + 1] = fmaf(pj[i], vv.y, acc[i][4 * c + 1]);
                        acc[i][4 * c + 2] = fmaf(pj[i], vv.z, acc[i][4 * c + 2]);
                        acc[i][4 * c + 3] = fmaf(pj[i], vv.w, acc[i][4 * c + 3]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < kGqaRowsPerWarp; ++i) {
        const int r = rg * kGqaRows + warp * kGqaRowsPerWarp + i;
        if (r >= rows) continue;
        const int t = r / group, h = kvh * group + r % group;
        const size_t idx = (static_cast<size_t>(t) * heads + h) * splits + sp;
#pragma unroll
        for (int c = 0; c < NV; ++c) {
            const int d0 = 4 * (lane + VELOX_WARP * c);
            if (d0 < head_dim)
                *reinterpret_cast<float4*>(part_acc + idx * head_dim + d0) =
                    make_float4(acc[i][4 * c], acc[i][4 * c + 1], acc[i][4 * c + 2], acc[i][4 * c + 3]);
        }
        if (lane == 0) {
            part_ml[2 * idx] = m[i];
            part_ml[2 * idx + 1] = l[i];
        }
    }
}

template <int PER>
int attention_block_gqa(const float* q, const float* k_ctx, const float* v_ctx, const float* k_blk,
                        const float* v_blk, float* out, int tokens, int heads, int kv_heads, int head_dim,
                        long long pos0, long long ctx_lo, int window, int ring, int causal,
                        const long long* params, int sequences = 1) {
    constexpr int TK = kGqaTile;
    long long start0 = pos0 + 1 - window;  // token 0 sees the most context
    if (start0 < ctx_lo) start0 = ctx_lo;
    // Graph steps size the grid for a full window; the kernel reads the actual span.
    // Sized for a full window in every mode, so eager and recorded steps reduce in the same order.
    const int kv = window - 1 + tokens;
    const int rgs = (tokens * (heads / kv_heads) + kGqaRows - 1) / kGqaRows;
    // About two blocks per SM and sequence, at least two tiles of keys per split.
    const int want = (340 + kv_heads * rgs - 1) / (kv_heads * rgs);
    int split_keys = (kv + want - 1) / want;
    split_keys = (split_keys < 2 * TK ? 2 * TK : split_keys + TK - 1) / TK * TK;
    const int splits = (kv + split_keys - 1) / split_keys;
    const size_t parts = static_cast<size_t>(tokens) * sequences * heads * splits;
    float* scratch = split_scratch(parts * (head_dim + 2));
    if (scratch == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    float* part_acc = scratch;
    float* part_ml = scratch + parts * head_dim;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    const size_t smem = static_cast<size_t>(kGqaTile) * (PER * VELOX_WARP + 4 + PER * VELOX_WARP) * sizeof(float);
    if (smem > 48 * 1024) {
        static bool opted = false;  // engine work is serialized
        if (!opted) {
            if (cudaError_t e = cudaFuncSetAttribute(attention_block_gqa_kernel<PER>,
                                                     cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)))
                return static_cast<int>(e);
            opted = true;
        }
    }
    attention_block_gqa_kernel<PER><<<dim3(kv_heads, splits, rgs * sequences), kGqaWarps * VELOX_WARP, smem>>>(
        q, k_ctx, v_ctx, k_blk, v_blk, part_acc, part_ml, tokens, heads, kv_heads, head_dim, pos0, start0, window,
        ring, scale, splits, split_keys, causal, rgs, params);
    attention_combine_kernel<PER><<<dim3(heads, tokens * sequences), VELOX_WARP>>>(part_acc, part_ml, out, heads, head_dim,
                                                                       splits);
    return velox_launch_status();
}

template <int PER>
int attention_block_split(const float* q, const float* k_ctx, const float* v_ctx, const float* k_blk,
                          const float* v_blk, float* out, int tokens, int heads, int kv_heads, int head_dim,
                          long long pos0, long long ctx_lo, int window, int ring, int causal) {
    long long most = pos0 - ctx_lo;  // token 0 sees the most context
    if (most > window - 1) most = window - 1;
    const int kv = static_cast<int>(most) + tokens;
    const int want = (4096 + tokens * heads - 1) / (tokens * heads);
    int split_keys = (kv + want - 1) / want;
    split_keys = split_keys < 16 ? 16 : split_keys > kSplitKeys ? kSplitKeys : split_keys;
    const int splits = (kv + split_keys - 1) / split_keys;
    const size_t parts = static_cast<size_t>(tokens) * heads * splits;
    float* scratch = split_scratch(parts * (head_dim + 2));
    if (scratch == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    float* part_acc = scratch;
    float* part_ml = scratch + parts * head_dim;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    attention_block_partial_kernel<PER><<<dim3(heads, tokens, splits), VELOX_WARP>>>(
        q, k_ctx, v_ctx, k_blk, v_blk, part_acc, part_ml, tokens, heads, kv_heads, head_dim, pos0, ctx_lo, window,
        ring, scale, splits, split_keys, causal);
    attention_combine_kernel<PER><<<dim3(heads, tokens), VELOX_WARP>>>(part_acc, part_ml, out, heads, head_dim,
                                                                       splits);
    return velox_launch_status();
}

__global__ void dyn_conv_kernel(const float* __restrict__ x, const float* __restrict__ base,
                                const float* __restrict__ delta, float* __restrict__ out, int rows, int channels,
                                int group, int side, int accumulate, int block) {
    const long long n = static_cast<long long>(rows) * channels;
    const int g_n = channels / group;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n;
         idx += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int i = static_cast<int>(idx / channels), h = static_cast<int>(idx % channels), g = h / group;
        const float* d = delta + static_cast<size_t>(i) * 4 * g_n;
        const int t0 = 2 * side, t1 = 2 * side + 1;
        float y = (base[t0 * channels + h] + d[t0 * g_n + g]) * x[idx];
        if (i % block > 0) y += (base[t1 * channels + h] + d[t1 * g_n + g]) * x[idx - channels];
        out[idx] = accumulate ? out[idx] + y : y;
    }
}
}  // namespace

VELOX_API int velox_portable_attention_block(const float* q, const float* k_ctx, const float* v_ctx,
                                             const float* k_blk, const float* v_blk, float* out, int tokens,
                                             int heads, int kv_heads, int head_dim, long long pos0, long long ctx_lo,
                                             int window, int ring, int causal, const long long* params) {
    if (tokens > 65535 || head_dim > 256) return VELOX_ERR_UNSUPPORTED;
    const bool gqa = tokens <= 16 && head_dim % 32 == 0 && heads % kv_heads == 0 && heads / kv_heads > 1;
    // params: null, or device [pos0, ctx_lo, k_ctx, v_ctx] staged by a graph step (GQA path only).
    if (params != nullptr && !gqa) return VELOX_ERR_UNSUPPORTED;
    // Draft blocks: share each K/V tile across the group's query heads and the block's tokens.
    if (gqa) {
        if (head_dim <= 64)
            return attention_block_gqa<2>(q, k_ctx, v_ctx, k_blk, v_blk, out, tokens, heads, kv_heads, head_dim, pos0,
                                          ctx_lo, window, ring, causal, params);
        if (head_dim <= 128)
            return attention_block_gqa<4>(q, k_ctx, v_ctx, k_blk, v_blk, out, tokens, heads, kv_heads, head_dim, pos0,
                                          ctx_lo, window, ring, causal, params);
        return attention_block_gqa<8>(q, k_ctx, v_ctx, k_blk, v_blk, out, tokens, heads, kv_heads, head_dim, pos0,
                                      ctx_lo, window, ring, causal, params);
    }
    if (head_dim <= 64)
        return attention_block_split<2>(q, k_ctx, v_ctx, k_blk, v_blk, out, tokens, heads, kv_heads, head_dim, pos0,
                                        ctx_lo, window, ring, causal);
    if (head_dim <= 128)
        return attention_block_split<4>(q, k_ctx, v_ctx, k_blk, v_blk, out, tokens, heads, kv_heads, head_dim, pos0,
                                        ctx_lo, window, ring, causal);
    return attention_block_split<8>(q, k_ctx, v_ctx, k_blk, v_blk, out, tokens, heads, kv_heads, head_dim, pos0,
                                    ctx_lo, window, ring, causal);
}

// velox_portable_attention_block's GQA path for `sequences` blocks in one launch: q, k_blk, v_blk
// and out hold their rows one block after another; params: device [pos0, ctx_lo, k_ctx, v_ctx] of each.
VELOX_API int velox_portable_attention_block_sessions(const float* q, const float* k_blk, const float* v_blk, float* out,
                                                      int tokens, int heads, int kv_heads, int head_dim, int window,
                                                      int ring, int causal, int sequences, const long long* params) {
    if (params == nullptr || sequences < 1 || tokens < 1 || tokens > 16 || tokens * sequences > 65535 ||
        head_dim > 256 || head_dim % 32 != 0 || heads % kv_heads != 0 || heads / kv_heads < 2)
        return VELOX_ERR_UNSUPPORTED;
#define VELOX_BLOCK_SESSIONS(PER)                                                                                  \
    return attention_block_gqa<PER>(q, nullptr, nullptr, k_blk, v_blk, out, tokens, heads, kv_heads, head_dim, 0, 0, \
                                    window, ring, causal, params, sequences)
    if (head_dim <= 64) VELOX_BLOCK_SESSIONS(2);
    if (head_dim <= 128) VELOX_BLOCK_SESSIONS(4);
    VELOX_BLOCK_SESSIONS(8);
#undef VELOX_BLOCK_SESSIONS
}

namespace {
// DSpine's adjacent message: one thread per (row, rank) element.
__global__ void prev_gate_kernel(const float* __restrict__ packed, const float* __restrict__ bias,
                                 float* __restrict__ out, long long rows, int rank, int block) {
    const long long n = rows * rank;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long r = i / rank;
        const int j = static_cast<int>(i % rank);
        if (r % block == 0) {
            out[i] = 0.0f;
            continue;
        }
        const float* cur = packed + r * 3 * rank;
        const float* prev = cur - 3 * rank;
        const float g = 1.0f / (1.0f + expf(-(cur[j] + prev[rank + j] + bias[j])));
        out[i] = g * prev[2 * rank + j];
    }
}

// DSpine's residual write: one block per row; the row's RMS before the update, then the update.
__global__ void rms_residual_add_kernel(float* __restrict__ x, const float* __restrict__ delta,
                                        float* __restrict__ rms, int cols, int block) {
    __shared__ float scratch[VELOX_WARP];
    const long long r = blockIdx.x;
    float* xr = x + r * cols;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) ss += xr[c] * xr[c];
    const float scale = sqrtf(velox_block_sum(ss, scratch) / static_cast<float>(cols));
    if (threadIdx.x == 0) rms[r] = scale;
    if (r % block == 0) return;
    const float* dr = delta + r * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) xr[c] += scale * dr[c];
}
}  // namespace

VELOX_API int velox_portable_prev_gate(const float* packed, const float* bias, float* out, long long rows, int rank,
                                       int block) {
    if (block <= 0) return VELOX_ERR_UNSUPPORTED;
    prev_gate_kernel<<<velox_grid_1d(rows * rank, 256), 256>>>(packed, bias, out, rows, rank, block);
    return velox_launch_status();
}

VELOX_API int velox_portable_rms_residual_add(float* x, const float* delta, float* rms, int rows, int cols, int block) {
    if (block <= 0 || rows <= 0) return VELOX_ERR_UNSUPPORTED;
    rms_residual_add_kernel<<<rows, 256>>>(x, delta, rms, cols, block);
    return velox_launch_status();
}

// block: rows per independent block (several sequences' draft blocks).
VELOX_API int velox_portable_dyn_conv(const float* x, const float* base, const float* delta, float* out, int rows,
                                      int channels, int group, int side, int accumulate, int block) {
    const long long n = static_cast<long long>(rows) * channels;
    if (n == 0) return 0;
    if (block <= 0) return VELOX_ERR_UNSUPPORTED;
    dyn_conv_kernel<<<velox_grid_1d(n, 256), 256>>>(x, base, delta, out, rows, channels, group, side, accumulate,
                                                    block);
    return velox_launch_status();
}

namespace {
// Copies whose offsets a graph step staged on the device (params: [src_offset, dst_offset]).
__global__ void copy_param_kernel(const float* __restrict__ src, float* __restrict__ dst, long long len,
                                  const long long* __restrict__ params) {
    src += params[0];
    dst += params[1];
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < len;
         i += static_cast<long long>(gridDim.x) * blockDim.x)
        dst[i] = src[i];
}

__global__ void copy2d_param_kernel(const float* __restrict__ src, long long src_stride, float* __restrict__ dst,
                                    long long dst_stride, long long rows, long long cols,
                                    const long long* __restrict__ params) {
    src += params[0];
    dst += params[1];
    const long long n = rows * cols;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long r = i / cols, c = i % cols;
        dst[r * dst_stride + c] = src[r * src_stride + c];
    }
}
}  // namespace

// One range of velox_portable_copy_segs (C layout of the Rust `CopySeg`).
struct VeloxCopySeg {
    const float4* src;
    float4* dst;
    long long quads;
};

namespace {
constexpr int kCopySegs = 16;
struct CopySegs {
    VeloxCopySeg seg[kCopySegs];
    int n;
};

// The ranges end to end, 16 bytes per thread and step.
__global__ void copy_segs_kernel(const __grid_constant__ CopySegs p, long long total) {
    int s = 0;
    long long base = 0;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        while (i - base >= p.seg[s].quads) base += p.seg[s++].quads;
        p.seg[s].dst[i - base] = p.seg[s].src[i - base];
    }
}
}  // namespace

// Up to 16 disjoint copies of 16-byte aligned ranges in one launch.
VELOX_API int velox_portable_copy_segs(const VeloxCopySeg* segs, int n) {
    if (n < 0 || n > kCopySegs) return VELOX_ERR_UNSUPPORTED;
    CopySegs p = {};
    long long total = 0;
    for (int i = 0; i < n; ++i) p.seg[i] = segs[i], total += segs[i].quads;
    p.n = n;
    if (total == 0) return 0;
    copy_segs_kernel<<<velox_grid_1d(total, 256), 256>>>(p, total);
    return velox_launch_status();
}

VELOX_API int velox_portable_copy_param(const float* src, float* dst, long long len, const long long* params) {
    if (len <= 0) return 0;
    copy_param_kernel<<<velox_grid_1d(len, 256), 256>>>(src, dst, len, params);
    return velox_launch_status();
}

VELOX_API int velox_portable_copy2d_param(const float* src, long long src_stride, float* dst, long long dst_stride,
                                          long long rows, long long cols, const long long* params) {
    if (rows == 0 || cols == 0) return 0;
    copy2d_param_kernel<<<velox_grid_1d(rows * cols, 256), 256>>>(src, src_stride, dst, dst_stride, rows, cols,
                                                                    params);
    return velox_launch_status();
}

namespace {
// y[r][j][g][:] = x[r][g][j][:] over heads of dim values: one thread per output value.
__global__ void transpose_heads_kernel(const float* __restrict__ x, float* __restrict__ y, long long rows, int a, int b,
                                       int dim) {
    const long long row = static_cast<long long>(a) * b * dim, n = rows * row;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long r = i / row;
        const int c = static_cast<int>(i % row), h = c / dim, e = c % dim;
        const int j = h / a, g = h % a;
        y[i] = x[r * row + (static_cast<long long>(g) * b + j) * dim + e];
    }
}
}  // namespace

namespace {
// Patches of a 3x3, stride 2, pad 1 convolution over NHWC images (velox_core::Im2colShape): one
// thread per output value, zero outside the image.
__global__ void im2col_3x3s2_kernel(const float* __restrict__ x, float* __restrict__ y, int images, int h, int w,
                                    int c) {
    const int ho = (h + 1) / 2, wo = (w + 1) / 2, k = 9 * c;
    const long long n = static_cast<long long>(images) * ho * wo * k;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long row = i / k;
        const int col = static_cast<int>(i % k), tap = col / c, ci = col % c;
        const int ox = static_cast<int>(row % wo), oy = static_cast<int>((row / wo) % ho);
        const long long img = row / (static_cast<long long>(wo) * ho);
        const int iy = 2 * oy + tap / 3 - 1, ix = 2 * ox + tap % 3 - 1;
        y[i] = (iy >= 0 && iy < h && ix >= 0 && ix < w) ? x[((img * h + iy) * w + ix) * c + ci] : 0.0f;
    }
}
}  // namespace

namespace {
// Direct convolution (velox_core::Conv2dShape): one thread per output value. No intermediate
// patch matrix, so a large feature map costs no extra device memory.
__global__ void conv2d_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
                              float* __restrict__ y, long long n, int h, int wid, int cin, int cout, int kh, int kw,
                              int sh, int sw, int ph, int pw, int gin, int gout, int ho, int wo) {
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long pixel = i / cout;
        const int co = static_cast<int>(i % cout), ox = static_cast<int>(pixel % wo),
                  oy = static_cast<int>((pixel / wo) % ho);
        const long long img = pixel / (static_cast<long long>(wo) * ho);
        float acc = bias ? bias[co] : 0.0f;
        for (int ky = 0; ky < kh; ++ky) {
            const int iy = oy * sh + ky - ph;
            if (iy < 0 || iy >= h) continue;
            for (int kx = 0; kx < kw; ++kx) {
                const int ix = ox * sw + kx - pw;
                if (ix < 0 || ix >= wid) continue;
                const float* src = x + ((img * h + iy) * wid + ix) * cin + co / gout * gin;
                const float* tap = w + (static_cast<long long>(co * kh + ky) * kw + kx) * gin;
                for (int c = 0; c < gin; ++c) acc += src[c] * tap[c];
            }
        }
        y[i] = acc;
    }
}

// The same convolution for channel counts in fours: each thread computes a tile of 4 output
// pixels x 4 output channels, so every loaded input and weight value is used four times.
__global__ void conv2d_tiled_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                    const float* __restrict__ bias, float* __restrict__ y, long long pixels, int h,
                                    int wid, int cin, int cout, int kh, int kw, int sh, int sw, int ph, int pw, int gin,
                                    int gout, int ho, int wo) {
    const long long columns = (cout + 3) / 4, n = (pixels + 3) / 4 * columns;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long first = i / columns * 4;
        const int co0 = static_cast<int>(i % columns) * 4;
        // Channels past the last repeat it; their sums are not stored. All four share one group.
        const int group = co0 / gout * gin;
        long long img[4];
        int ox[4], oy[4], co[4];
        for (int p = 0; p < 4; ++p) {
            const long long pixel = min(first + p, pixels - 1);
            ox[p] = static_cast<int>(pixel % wo);
            oy[p] = static_cast<int>((pixel / wo) % ho);
            img[p] = pixel / (static_cast<long long>(wo) * ho);
            co[p] = min(co0 + p, cout - 1);
        }
        float acc[4][4] = {};
        for (int ky = 0; ky < kh; ++ky) {
            for (int kx = 0; kx < kw; ++kx) {
                const float4* src[4];
                for (int p = 0; p < 4; ++p) {
                    const int iy = oy[p] * sh + ky - ph, ix = ox[p] * sw + kx - pw;
                    src[p] = iy < 0 || iy >= h || ix < 0 || ix >= wid
                                 ? nullptr
                                 : reinterpret_cast<const float4*>(x + ((img[p] * h + iy) * wid + ix) * cin + group);
                }
                const float4* tap[4];
                for (int q = 0; q < 4; ++q)
                    tap[q] = reinterpret_cast<const float4*>(w + (static_cast<long long>(co[q] * kh + ky) * kw + kx) * gin);
                for (int c = 0; c < gin / 4; ++c) {
                    float4 a[4], b[4];
                    for (int p = 0; p < 4; ++p) a[p] = src[p] ? src[p][c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (int q = 0; q < 4; ++q) b[q] = tap[q][c];
                    for (int p = 0; p < 4; ++p)
                        for (int q = 0; q < 4; ++q)
                            acc[p][q] += a[p].x * b[q].x + a[p].y * b[q].y + a[p].z * b[q].z + a[p].w * b[q].w;
                }
            }
        }
        for (int p = 0; p < 4 && first + p < pixels; ++p)
            for (int q = 0; q < 4 && co0 + q < cout; ++q)
                y[(first + p) * cout + co0 + q] = acc[p][q] + (bias ? bias[co0 + q] : 0.0f);
    }
}

__global__ void cast_f16_kernel(const float* __restrict__ x, __half* __restrict__ y, long long n) {
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x)
        y[i] = __float2half_rn(x[i]);
}

// Eight binary16 values from one 16-byte load, as two float4.
__device__ __forceinline__ void load_eight(const __half* p, float4& low, float4& high) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
    const float2 a = __half22float2(h[0]), b = __half22float2(h[1]), c = __half22float2(h[2]), d = __half22float2(h[3]);
    low = make_float4(a.x, a.y, b.x, b.y);
    high = make_float4(c.x, c.y, d.x, d.y);
}

// conv2d_tiled_kernel over binary16 inputs and weights, eight channels a step, FP32 sums.
__global__ void conv2d_f16_kernel(const __half* __restrict__ x, const __half* __restrict__ w,
                                  const float* __restrict__ bias, float* __restrict__ y, long long pixels, int h,
                                  int wid, int cin, int cout, int kh, int kw, int sh, int sw, int ph, int pw, int gin,
                                  int gout, int ho, int wo) {
    const long long columns = (cout + 3) / 4, n = (pixels + 3) / 4 * columns;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long first = i / columns * 4;
        const int co0 = static_cast<int>(i % columns) * 4;
        const int group = co0 / gout * gin;
        long long img[4];
        int ox[4], oy[4], co[4];
        for (int p = 0; p < 4; ++p) {
            const long long pixel = min(first + p, pixels - 1);
            ox[p] = static_cast<int>(pixel % wo);
            oy[p] = static_cast<int>((pixel / wo) % ho);
            img[p] = pixel / (static_cast<long long>(wo) * ho);
            co[p] = min(co0 + p, cout - 1);
        }
        float acc[4][4] = {};
        for (int ky = 0; ky < kh; ++ky) {
            for (int kx = 0; kx < kw; ++kx) {
                const __half* src[4];
                for (int p = 0; p < 4; ++p) {
                    const int iy = oy[p] * sh + ky - ph, ix = ox[p] * sw + kx - pw;
                    src[p] = iy < 0 || iy >= h || ix < 0 || ix >= wid
                                 ? nullptr
                                 : x + ((img[p] * h + iy) * wid + ix) * cin + group;
                }
                const __half* tap[4];
                for (int q = 0; q < 4; ++q) tap[q] = w + (static_cast<long long>(co[q] * kh + ky) * kw + kx) * gin;
                for (int c = 0; c < gin; c += 8) {
                    float4 a[4][2], b[4][2];
                    for (int p = 0; p < 4; ++p) {
                        a[p][0] = a[p][1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (src[p]) load_eight(src[p] + c, a[p][0], a[p][1]);
                    }
                    for (int q = 0; q < 4; ++q) load_eight(tap[q] + c, b[q][0], b[q][1]);
                    for (int p = 0; p < 4; ++p)
                        for (int q = 0; q < 4; ++q)
                            for (int k = 0; k < 2; ++k)
                                acc[p][q] += a[p][k].x * b[q][k].x + a[p][k].y * b[q][k].y + a[p][k].z * b[q][k].z +
                                             a[p][k].w * b[q][k].w;
                }
            }
        }
        for (int p = 0; p < 4 && first + p < pixels; ++p)
            for (int q = 0; q < 4 && co0 + q < cout; ++q)
                y[(first + p) * cout + co0 + q] = acc[p][q] + (bias ? bias[co0 + q] : 0.0f);
    }
}

__global__ void max_pool2d_kernel(const float* __restrict__ x, float* __restrict__ y, long long n, int h, int w,
                                  int c, int kh, int kw, int sh, int sw, int ph, int pw, int ho, int wo) {
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long pixel = i / c;
        const int ch = static_cast<int>(i % c), ox = static_cast<int>(pixel % wo),
                  oy = static_cast<int>((pixel / wo) % ho);
        const long long img = pixel / (static_cast<long long>(wo) * ho);
        float best = -INFINITY;
        for (int ky = 0; ky < kh; ++ky)
            for (int kx = 0; kx < kw; ++kx) {
                const int iy = oy * sh + ky - ph, ix = ox * sw + kx - pw;
                if (iy >= 0 && iy < h && ix >= 0 && ix < w) best = fmaxf(best, x[((img * h + iy) * w + ix) * c + ch]);
            }
        y[i] = best;
    }
}

__global__ void upsample_bilinear_kernel(const float* __restrict__ x, float* __restrict__ y, long long n, int h,
                                         int w, int c, int scale) {
    const int ho = h * scale, wo = w * scale;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long pixel = i / c;
        const int ch = static_cast<int>(i % c), ox = static_cast<int>(pixel % wo),
                  oy = static_cast<int>((pixel / wo) % ho);
        const long long img = pixel / (static_cast<long long>(wo) * ho);
        const float py = fmaxf((oy + 0.5f) / scale - 0.5f, 0.0f), px = fmaxf((ox + 0.5f) / scale - 0.5f, 0.0f);
        const int y0 = min(static_cast<int>(py), h - 1), x0 = min(static_cast<int>(px), w - 1);
        const int y1 = min(y0 + 1, h - 1), x1 = min(x0 + 1, w - 1);
        const float fy = py - y0, fx = px - x0;
        const float* base = x + img * h * w * c + ch;
        const float top = base[(static_cast<long long>(y0) * w + x0) * c] * (1.0f - fx) +
                          base[(static_cast<long long>(y0) * w + x1) * c] * fx;
        const float bottom = base[(static_cast<long long>(y1) * w + x0) * c] * (1.0f - fx) +
                             base[(static_cast<long long>(y1) * w + x1) * c] * fx;
        y[i] = top * (1.0f - fy) + bottom * fy;
    }
}

__global__ void deform_sample_kernel(const float* __restrict__ x, const float* __restrict__ offsets,
                                     float* __restrict__ y, long long n, int h, int w, int c, int groups) {
    const int per = c / groups, columns = c * 9;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long pixel = i / columns;
        const int column = static_cast<int>(i % columns), ci = column / 9, k = column % 9, g = ci / per;
        const float* o = offsets + pixel * 27 * groups;
        const float py = static_cast<float>(pixel / w) + (k / 3) - 1 + o[(g * 9 + k) * 2];
        const float px = static_cast<float>(pixel % w) + (k % 3) - 1 + o[(g * 9 + k) * 2 + 1];
        const float y0 = floorf(py), x0 = floorf(px), fy = py - y0, fx = px - x0;
        float v[4];
        for (int t = 0; t < 4; ++t) {
            const float yy = y0 + (t >> 1), xx = x0 + (t & 1);
            v[t] = (yy >= 0.0f && yy < h && xx >= 0.0f && xx < w)
                       ? x[(static_cast<long long>(yy) * w + static_cast<int>(xx)) * c + ci]
                       : 0.0f;
        }
        const float top = v[0] * (1.0f - fx) + v[1] * fx, bottom = v[2] * (1.0f - fx) + v[3] * fx;
        const float mask = 1.0f / (1.0f + expf(-o[18 * groups + g * 9 + k]));
        y[i] = (top * (1.0f - fy) + bottom * fy) * mask;
    }
}

__global__ void activate_kernel(const float* __restrict__ x, float* __restrict__ y, long long n, int f) {
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const float v = x[i];
        if (f == 0)
            y[i] = fmaxf(v, 0.0f);
        else if (f == 1)
            y[i] = v * fminf(fmaxf(v + 3.0f, 0.0f), 6.0f) / 6.0f;
        else
            y[i] = 1.0f / (1.0f + expf(-v));
    }
}
}  // namespace

namespace {
// Row r of k / v ([rows, row] f32) to pool row dst[r] (velox_core::Backend::kv_scatter).
__global__ void kv_scatter_kernel(const float* __restrict__ k, const float* __restrict__ v, float* __restrict__ kp,
                                  float* __restrict__ vp, const uint32_t* __restrict__ dst, int rows, int row) {
    const long long n = static_cast<long long>(rows) * row;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int r = static_cast<int>(i / row), j = static_cast<int>(i % row);
        const long long o = static_cast<long long>(dst[r]) * row + j;
        kp[o] = k[i];
        vp[o] = v[i];
    }
}

constexpr int kRaWarps = 4, kRaMaxGroup = 8, kRaMaxPer = 8;  // head_dim <= 256, heads / kv_heads <= 8

// Decode attention over pool ranges (velox_core::attention_ranges_host): block (row, kv head), the
// group's query heads together so each K / V row is read once. Warps split the keys with an
// online softmax (lane holds head_dim / 32 dims), then combine through shared memory.
__global__ void __launch_bounds__(kRaWarps * 32)
attention_ranges_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                        float* __restrict__ out, const uint32_t* __restrict__ ranges, int heads, int kv_heads, int d,
                        float scale) {
    const int r = blockIdx.x, kh = blockIdx.y, g = heads / kv_heads;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, per = d / 32;
    const long long start = ranges[2 * r], len = ranges[2 * r + 1];
    __shared__ float sm_m[kRaWarps][kRaMaxGroup], sm_l[kRaWarps][kRaMaxGroup];
    __shared__ float sm_acc[kRaWarps][kRaMaxGroup][kRaMaxPer * 32];
    float qv[kRaMaxGroup][kRaMaxPer], acc[kRaMaxGroup][kRaMaxPer], m[kRaMaxGroup], l[kRaMaxGroup];
#pragma unroll
    for (int hg = 0; hg < kRaMaxGroup; ++hg) {
        m[hg] = -INFINITY, l[hg] = 0.0f;
#pragma unroll
        for (int e = 0; e < kRaMaxPer; ++e) {
            acc[hg][e] = 0.0f;
            qv[hg][e] = (hg < g && e < per)
                            ? q[(static_cast<long long>(r) * heads + kh * g + hg) * d + lane + 32 * e] * scale
                            : 0.0f;
        }
    }
    for (long long j = warp; j < len; j += kRaWarps) {
        const long long base = ((start + j) * kv_heads + kh) * d;
        float kk[kRaMaxPer], vv[kRaMaxPer];
#pragma unroll
        for (int e = 0; e < kRaMaxPer; ++e) {
            kk[e] = e < per ? k[base + lane + 32 * e] : 0.0f;
            vv[e] = e < per ? v[base + lane + 32 * e] : 0.0f;
        }
#pragma unroll
        for (int hg = 0; hg < kRaMaxGroup; ++hg) {
            if (hg >= g) break;
            float sc = 0.0f;
#pragma unroll
            for (int e = 0; e < kRaMaxPer; ++e) sc += qv[hg][e] * kk[e];
            sc = velox_warp_sum(sc);
            const float mn = fmaxf(m[hg], sc), c = __expf(m[hg] - mn), p = __expf(sc - mn);
            l[hg] = l[hg] * c + p;
#pragma unroll
            for (int e = 0; e < kRaMaxPer; ++e) acc[hg][e] = acc[hg][e] * c + p * vv[e];
            m[hg] = mn;
        }
    }
    for (int hg = 0; hg < g; ++hg) {
        if (lane == 0) sm_m[warp][hg] = m[hg], sm_l[warp][hg] = l[hg];
        for (int e = 0; e < per; ++e) sm_acc[warp][hg][lane + 32 * e] = acc[hg][e];
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < g * d; idx += blockDim.x) {
        const int hg = idx / d, c = idx % d;
        float mx = -INFINITY;
        for (int w = 0; w < kRaWarps; ++w) mx = fmaxf(mx, sm_m[w][hg]);
        float lsum = 0.0f, a = 0.0f;
        for (int w = 0; w < kRaWarps; ++w) {
            const float f = sm_m[w][hg] == -INFINITY ? 0.0f : __expf(sm_m[w][hg] - mx);
            lsum += sm_l[w][hg] * f;
            a += sm_acc[w][hg][c] * f;
        }
        out[(static_cast<long long>(r) * heads + kh * g + hg) * d + c] = a / lsum;
    }
}

// Row r: [half] cos, then [half] sin of pos[r] * theta^(-2i / head_dim), in double
// (velox_core::rope_cos_sin_host; rope_positions_kernel's angles).
__global__ void rope_cos_sin_kernel(const uint32_t* __restrict__ pos, int head_dim, float theta,
                                    float* __restrict__ table) {
    const int half = head_dim / 2, r = blockIdx.x;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const double freq = pow(static_cast<double>(theta), -2.0 * i / head_dim);
        double s, c;
        sincos(static_cast<double>(pos[r]) * freq, &s, &c);
        table[static_cast<size_t>(r) * head_dim + i] = static_cast<float>(c);
        table[static_cast<size_t>(r) * head_dim + half + i] = static_cast<float>(s);
    }
}

// One block per (row, head of q | k | v): q / k heads RMS-normed (rms_norm_groups_kernel's
// arithmetic) and rotated with the row's table entry (rope_positions_kernel's), q into q_out, k
// into pool row dst[r]; v heads copied there (velox_core::Backend::qk_norm_rope_kv).
__global__ void qk_norm_rope_kv_kernel(const float* __restrict__ qkv, const float* __restrict__ qn,
                                       const float* __restrict__ kn, const float* __restrict__ table,
                                       float* __restrict__ q_out, float* __restrict__ kp, float* __restrict__ vp,
                                       const uint32_t* __restrict__ dst, int heads, int kv_heads, int d, float eps) {
    extern __shared__ float y[];  // d normed values
    __shared__ float scratch[VELOX_WARP];
    const int r = blockIdx.x, g = blockIdx.y;
    const size_t row = static_cast<size_t>(heads + 2 * kv_heads) * d;
    const float* x = qkv + r * row + static_cast<size_t>(g) * d;
    const size_t prow = static_cast<size_t>(dst[r]) * kv_heads * d;
    if (g >= heads + kv_heads) {
        float* out = vp + prow + static_cast<size_t>(g - heads - kv_heads) * d;
        for (int c = threadIdx.x; c < d; c += blockDim.x) out[c] = x[c];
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
    float* out = is_q ? q_out + (static_cast<size_t>(r) * heads + g) * d
                      : kp + prow + static_cast<size_t>(g - heads) * d;
    const float* cs = table + static_cast<size_t>(r) * d;
    const int half = d / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float a = y[i], b = y[i + half], c = cs[i], s = cs[half + i];
        out[i] = a * c - b * s;
        out[i + half] = a * s + b * c;
    }
}
}  // namespace

VELOX_API int velox_portable_rope_cos_sin(const uint32_t* pos, int rows, int head_dim, float theta, float* table) {
    if (rows == 0) return 0;
    if (head_dim <= 0 || head_dim % 2 != 0) return VELOX_ERR_UNSUPPORTED;
    rope_cos_sin_kernel<<<rows, 64>>>(pos, head_dim, theta, table);
    return velox_launch_status();
}

VELOX_API int velox_portable_qk_norm_rope_kv(const float* qkv, const float* qn, const float* kn, const float* table,
                                             float* q_out, float* kp, float* vp, const uint32_t* dst, int rows,
                                             int heads, int kv_heads, int d, float eps) {
    if (rows == 0) return 0;
    if (d <= 0 || d % 2 != 0 || d > 1024 || rows > 65535 * 32) return VELOX_ERR_UNSUPPORTED;
    const int threads = d >= 256 ? 256 : (d + VELOX_WARP - 1) / VELOX_WARP * VELOX_WARP;
    qk_norm_rope_kv_kernel<<<dim3(rows, heads + 2 * kv_heads), threads, d * sizeof(float)>>>(
        qkv, qn, kn, table, q_out, kp, vp, dst, heads, kv_heads, d, eps);
    return velox_launch_status();
}

VELOX_API int velox_portable_kv_scatter(const float* k, const float* v, float* kp, float* vp, const uint32_t* dst,
                                        int rows, int row) {
    const long long n = static_cast<long long>(rows) * row;
    if (n == 0) return 0;
    kv_scatter_kernel<<<velox_grid_1d(n, 256), 256>>>(k, v, kp, vp, dst, rows, row);
    return velox_launch_status();
}

VELOX_API int velox_portable_attention_ranges(const float* q, const float* k, const float* v, float* out,
                                              const uint32_t* ranges, int rows, int heads, int kv_heads, int d) {
    if (rows == 0) return 0;
    if (d % 32 != 0 || d > kRaMaxPer * 32 || kv_heads <= 0 || heads % kv_heads != 0 ||
        heads / kv_heads > kRaMaxGroup)
        return VELOX_ERR_UNSUPPORTED;
    attention_ranges_kernel<<<dim3(rows, kv_heads), kRaWarps * 32>>>(q, k, v, out, ranges, heads, kv_heads, d,
                                                                    rsqrtf(static_cast<float>(d)));
    return velox_launch_status();
}

VELOX_API int velox_portable_im2col_3x3s2(const float* x, float* y, int images, int h, int w, int c) {
    const long long n = static_cast<long long>(images) * ((h + 1) / 2) * ((w + 1) / 2) * 9 * c;
    if (n == 0) return 0;
    im2col_3x3s2_kernel<<<velox_grid_1d(n, 256), 256>>>(x, y, images, h, w, c);
    return velox_launch_status();
}

VELOX_API int velox_portable_conv2d(const float* x, const float* w, const float* bias, float* y, int images, int h,
                                    int wid, int cin, int cout, int kh, int kw, int sh, int sw, int ph, int pw,
                                    int groups, int ho, int wo) {
    const long long n = static_cast<long long>(images) * ho * wo * cout;
    if (n == 0) return 0;
    const int gin = cin / groups, gout = cout / groups;
    if (cin % 4 == 0 && gin % 4 == 0 && (groups == 1 || gout % 4 == 0)) {
        const long long pixels = static_cast<long long>(images) * ho * wo, tiles = (pixels + 3) / 4 * ((cout + 3) / 4);
        conv2d_tiled_kernel<<<velox_grid_1d(tiles, 256), 256>>>(x, w, bias, y, pixels, h, wid, cin, cout, kh, kw, sh,
                                                                sw, ph, pw, gin, gout, ho, wo);
    } else {
        conv2d_kernel<<<velox_grid_1d(n, 256), 256>>>(x, w, bias, y, n, h, wid, cin, cout, kh, kw, sh, sw, ph, pw,
                                                      gin, gout, ho, wo);
    }
    return velox_launch_status();
}

// `scratch` holds the input's images * h * wid * cin values in binary16.
VELOX_API int velox_portable_conv2d_f16(const float* x, const void* w, const float* bias, float* y, void* scratch,
                                        int images, int h, int wid, int cin, int cout, int kh, int kw, int sh, int sw,
                                        int ph, int pw, int groups, int ho, int wo) {
    const long long in = static_cast<long long>(images) * h * wid * cin;
    const long long pixels = static_cast<long long>(images) * ho * wo, tiles = (pixels + 3) / 4 * ((cout + 3) / 4);
    if (tiles == 0) return 0;
    __half* half = static_cast<__half*>(scratch);
    cast_f16_kernel<<<velox_grid_1d(in, 256), 256>>>(x, half, in);
    conv2d_f16_kernel<<<velox_grid_1d(tiles, 256), 256>>>(half, static_cast<const __half*>(w), bias, y, pixels, h, wid,
                                                          cin, cout, kh, kw, sh, sw, ph, pw, cin / groups,
                                                          cout / groups, ho, wo);
    return velox_launch_status();
}

VELOX_API int velox_portable_max_pool2d(const float* x, float* y, int images, int h, int w, int c, int kh, int kw,
                                        int sh, int sw, int ph, int pw, int ho, int wo) {
    const long long n = static_cast<long long>(images) * ho * wo * c;
    max_pool2d_kernel<<<velox_grid_1d(n, 256), 256>>>(x, y, n, h, w, c, kh, kw, sh, sw, ph, pw, ho, wo);
    return velox_launch_status();
}

VELOX_API int velox_portable_upsample_bilinear(const float* x, float* y, int images, int h, int w, int c,
                                               int scale) {
    const long long n = static_cast<long long>(images) * h * scale * w * scale * c;
    upsample_bilinear_kernel<<<velox_grid_1d(n, 256), 256>>>(x, y, n, h, w, c, scale);
    return velox_launch_status();
}

VELOX_API int velox_portable_deform_sample(const float* x, const float* offsets, float* y, int h, int w, int c,
                                           int groups) {
    const long long n = static_cast<long long>(h) * w * c * 9;
    deform_sample_kernel<<<velox_grid_1d(n, 256), 256>>>(x, offsets, y, n, h, w, c, groups);
    return velox_launch_status();
}

VELOX_API int velox_portable_activate(const float* x, float* y, long long n, int f) {
    if (n == 0) return 0;
    activate_kernel<<<velox_grid_1d(n, 256), 256>>>(x, y, n, f);
    return velox_launch_status();
}

VELOX_API int velox_portable_transpose_heads(const float* x, float* y, long long rows, int a, int b, int dim) {
    const long long n = rows * a * b * dim;
    if (n == 0) return 0;
    transpose_heads_kernel<<<velox_grid_1d(n, 256), 256>>>(x, y, rows, a, b, dim);
    return velox_launch_status();
}

VELOX_API int velox_portable_copy2d(const float* src, long long src_stride, float* dst, long long dst_stride,
                                    long long rows, long long cols) {
    if (rows == 0 || cols == 0) return 0;
    return static_cast<int>(cudaMemcpy2DAsync(dst, dst_stride * sizeof(float), src, src_stride * sizeof(float),
                                              cols * sizeof(float), rows, cudaMemcpyDeviceToDevice, 0));
}

namespace {
__global__ void concat_cols_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out,
                                   long long rows, int a_cols, int b_cols) {
    const int w = a_cols + b_cols;
    const long long n = rows * w;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long r = i / w;
        const int c = static_cast<int>(i % w);
        out[i] = c < a_cols ? a[r * a_cols + c] : b[r * b_cols + (c - a_cols)];
    }
}
}  // namespace

VELOX_API int velox_portable_concat_cols(const float* a, const float* b, float* out, long long rows, int a_cols,
                                         int b_cols) {
    const long long n = rows * (a_cols + b_cols);
    if (n == 0) return 0;
    concat_cols_kernel<<<velox_grid_1d(n, 256), 256>>>(a, b, out, rows, a_cols, b_cols);
    return velox_launch_status();
}

namespace {
struct SplitOuts {
    float* ptr[4];
    int off[4];
    int cols[4];
    int n;
};

// Rows over blockIdx.y, columns over x (V4: four per thread when every piece is float4-aligned).
// The output is picked by unrolled compares, so the parameter arrays stay in the constant bank:
// the previous one-thread-per-element form divided a 64-bit index per element and indexed the
// arrays in a runtime loop (a 72-byte local copy), and took 7.0 us where this takes 1.2 us
// (RTX 5090, 16 rows x 16384 columns into four pieces, in a CUDA graph). Copies only: the outputs
// are bit-identical.
template <bool V4>
__global__ void split_cols_kernel(const float* __restrict__ src, long long rows, int src_cols, SplitOuts o) {
    constexpr int kStep = V4 ? 4 : 1;
    for (long long r = blockIdx.y; r < rows; r += gridDim.y) {
        const float* s = src + r * src_cols;
        for (int c = (blockIdx.x * blockDim.x + threadIdx.x) * kStep; c < src_cols;
             c += gridDim.x * blockDim.x * kStep) {
            float* dst = nullptr;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (j < o.n && dst == nullptr && c >= o.off[j] && c < o.off[j] + o.cols[j])
                    dst = o.ptr[j] + r * o.cols[j] + (c - o.off[j]);
            if (dst == nullptr) continue;
            if (V4) *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(s + c);
            else *dst = s[c];
        }
    }
}

__global__ void swiglu_kernel(const float* __restrict__ src, long long rows, int src_cols, int gate, int up, int width,
                              float* __restrict__ out) {
    const long long n = rows * width;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long r = i / width;
        const int c = static_cast<int>(i % width);
        const float g = src[r * src_cols + gate + c];
        out[i] = g / (1.0f + expf(-g)) * src[r * src_cols + up + c];
    }
}
}  // namespace

VELOX_API int velox_portable_split_cols(const float* src, long long rows, int src_cols, float* const* ptrs,
                                        const int* offs, const int* cols, int n) {
    if (n <= 0 || n > 4) return VELOX_ERR_UNSUPPORTED;
    SplitOuts o{};
    bool v4 = src_cols % 4 == 0 && reinterpret_cast<uintptr_t>(src) % 16 == 0;
    for (int j = 0; j < n; ++j) {
        o.ptr[j] = ptrs[j], o.off[j] = offs[j], o.cols[j] = cols[j];
        v4 = v4 && offs[j] % 4 == 0 && cols[j] % 4 == 0 && reinterpret_cast<uintptr_t>(ptrs[j]) % 16 == 0;
    }
    o.n = n;
    if (rows <= 0 || src_cols <= 0) return 0;
    const int per_row = v4 ? src_cols / 4 : src_cols;
    const dim3 grid((per_row + 255) / 256, static_cast<unsigned>(rows < 65535 ? rows : 65535));
    if (v4) split_cols_kernel<true><<<grid, 256>>>(src, rows, src_cols, o);
    else split_cols_kernel<false><<<grid, 256>>>(src, rows, src_cols, o);
    return velox_launch_status();
}

VELOX_API int velox_portable_swiglu(const float* src, long long rows, int src_cols, int gate, int up, int width,
                                    float* out) {
    const long long n = rows * width;
    if (n == 0) return 0;
    swiglu_kernel<<<velox_grid_1d(n, 256), 256>>>(src, rows, src_cols, gate, up, width, out);
    return velox_launch_status();
}
