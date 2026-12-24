// Kernels of the FlexGlue matcher (velox_core::flexglue::FlexOp), the pieces between its linear
// layers. Feature maps are [h * w, channels] f32 rows.
#include <math.h>

#include "velox_common.cuh"

namespace {

__global__ void fg_unfold_kernel(const float* __restrict__ x, float* __restrict__ out, int h, int w, int c, int kernel,
                                 int stride, int pad, int ow, long long len) {
    const int row = kernel * kernel * c;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < len;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int o = static_cast<int>(i / row), r = static_cast<int>(i % row);
        const int cell = r / c, ch = r % c;
        const int y = (o / ow) * stride - pad + cell / kernel, xx = (o % ow) * stride - pad + cell % kernel;
        out[i] = y >= 0 && y < h && xx >= 0 && xx < w ? x[(static_cast<long long>(y) * w + xx) * c + ch] : 0.0f;
    }
}

__global__ void fg_dwconv7_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                  const float* __restrict__ bias, float* __restrict__ out, int h, int w, int dim) {
    const long long len = static_cast<long long>(h) * w * dim;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < len;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int o = static_cast<int>(i / dim), d = static_cast<int>(i % dim), y = o / w, xx = o % w;
        float acc = bias[d];
        for (int ky = 0; ky < 7; ky++) {
            const int sy = y + ky - 3;
            if (sy < 0 || sy >= h) continue;
            const int lo = xx < 3 ? 3 - xx : 0, hi = w - xx < 4 ? w - xx + 3 : 7;
            for (int kx = lo; kx < hi; kx++)
                acc += x[(static_cast<long long>(sy) * w + xx + kx - 3) * dim + d] * weight[(ky * 7 + kx) * dim + d];
        }
        out[i] = acc;
    }
}

__global__ void fg_scale_add_kernel(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ gamma,
                                    long long len, int dim) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < len;
         i += static_cast<long long>(gridDim.x) * blockDim.x)
        x[i] += gamma[i % dim] * y[i];
}

__global__ void fg_relu_kernel(float* x, long long len) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < len;
         i += static_cast<long long>(gridDim.x) * blockDim.x)
        x[i] = fmaxf(x[i], 0.0f);
}

// The two cells around `u` (cell units, centers at integers) on an axis of `n`, clamped, and the
// weight of the second.
__device__ __forceinline__ void fg_axis(float u, int n, int* i0, int* i1, float* f) {
    u = fminf(fmaxf(u, 0.0f), static_cast<float>(n - 1));
    const int i = static_cast<int>(u);
    *i0 = i;
    *i1 = i + 1 < n ? i + 1 : n - 1;
    *f = u - static_cast<float>(i);
}

__device__ __forceinline__ float fg_bilinear(const float* m, int w, int dim, int d, int y0, int y1, float fy, int x0,
                                             int x1, float fx) {
    const float a = m[(static_cast<long long>(y0) * w + x0) * dim + d], b = m[(static_cast<long long>(y0) * w + x1) * dim + d];
    const float c = m[(static_cast<long long>(y1) * w + x0) * dim + d], e = m[(static_cast<long long>(y1) * w + x1) * dim + d];
    return (a * (1.0f - fx) + b * fx) * (1.0f - fy) + (c * (1.0f - fx) + e * fx) * fy;
}

__global__ void fg_upsample_add_kernel(float* __restrict__ x, const float* __restrict__ y, int h, int w, int ch, int cw,
                                       int dim) {
    const long long len = static_cast<long long>(h) * w * dim;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < len;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int o = static_cast<int>(i / dim), d = static_cast<int>(i % dim);
        int y0, y1, x0, x1;
        float fy, fx;
        fg_axis((o / w + 0.5f) * ch / h - 0.5f, ch, &y0, &y1, &fy);
        fg_axis((o % w + 0.5f) * cw / w - 0.5f, cw, &x0, &x1, &fx);
        x[i] += fg_bilinear(y, cw, dim, d, y0, y1, fy, x0, x1, fx);
    }
}

__global__ void fg_sample_kernel(const float* __restrict__ x, const float* __restrict__ points, int stride,
                                 float* __restrict__ out, int n, int h, int w, int dim) {
    const long long len = static_cast<long long>(n) * dim;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < len;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int r = static_cast<int>(i / dim), d = static_cast<int>(i % dim);
        int y0, y1, x0, x1;
        float fy, fx;
        fg_axis(((points[static_cast<long long>(r) * stride] + 1.0f) * w - 1.0f) * 0.5f, w, &x0, &x1, &fx);
        fg_axis(((points[static_cast<long long>(r) * stride + 1] + 1.0f) * h - 1.0f) * 0.5f, h, &y0, &y1, &fy);
        out[i] = fg_bilinear(x, w, dim, d, y0, y1, fy, x0, x1, fx);
    }
}

__global__ void fg_rotary_kernel(float* __restrict__ x, const float* __restrict__ cs, long long pairs, int heads,
                                 int half) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < pairs;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long row = i / (heads * half);
        const float* e = cs + (row * half + i % half) * 2;
        const float a = x[2 * i], b = x[2 * i + 1];
        x[2 * i] = a * e[0] - b * e[1];
        x[2 * i + 1] = b * e[0] + a * e[1];
    }
}

__global__ void fg_normalize_kernel(float* __restrict__ x, int dim) {
    __shared__ float scratch[VELOX_WARP];
    float* row = x + static_cast<long long>(blockIdx.x) * dim;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) ss += row[d] * row[d];
    ss = velox_block_sum(ss, scratch);
    const float inv = 1.0f / fmaxf(sqrtf(ss), 1e-12f);
    for (int d = threadIdx.x; d < dim; d += blockDim.x) row[d] *= inv;
}

__global__ void fg_readout_kernel(const float* __restrict__ logits, float temperature, float* __restrict__ out, int h,
                                  int w) {
    __shared__ float scratch[VELOX_WARP];
    __shared__ int best;
    const int cells = h * w, r = blockIdx.x;
    const float* row = logits + static_cast<long long>(r) * cells;
    float top = -INFINITY;
    int at = 0;
    for (int i = threadIdx.x; i < cells; i += blockDim.x)
        if (row[i] > top) top = row[i], at = i;
    float m = velox_warp_max(top);
    if (threadIdx.x % 32 == 0) scratch[threadIdx.x / 32] = m;
    __syncthreads();
    m = velox_warp_max(threadIdx.x % 32 < blockDim.x / 32 ? scratch[threadIdx.x % 32] : -INFINITY);
    __syncthreads();
    if (threadIdx.x == 0) best = cells;
    __syncthreads();
    if (top == m) atomicMin(&best, at);
    // tau solves sum((y - tau)+^2) = 1: Newton from below on a convex decreasing function.
    const float half_t = 0.5f * temperature;
    float tau = -1.0f;
    for (int it = 0; it < 24; it++) {
        float s1 = 0.0f, s2 = 0.0f;
        for (int i = threadIdx.x; i < cells; i += blockDim.x) {
            const float g = (row[i] - m) * half_t - tau;
            if (g > 0.0f) s1 += g, s2 += g * g;
        }
        s1 = velox_block_sum(s1, scratch);
        s2 = velox_block_sum(s2, scratch);
        const float step = (s2 - 1.0f) / (2.0f * s1);
        tau += step;
        if (fabsf(step) < 1e-6f) break;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int by = best / w, bx = best % w;
        float sum = 0.0f, mass = 0.0f, px = 0.0f, py = 0.0f;
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                const int y = min(max(by + dy, 0), h - 1), x = min(max(bx + dx, 0), w - 1);
                const float g = fmaxf((row[y * w + x] - m) * half_t - tau, 0.0f), p = g * g;
                sum += p;
                px += p * ((x + 0.5f) / w * 2.0f - 1.0f);
                py += p * ((y + 0.5f) / h * 2.0f - 1.0f);
                if (y == by + dy && x == bx + dx) mass += p;
            }
        out[r * 3] = px / sum;
        out[r * 3 + 1] = py / sum;
        out[r * 3 + 2] = mass;
    }
}

__global__ void fg_density_kernel(const float* __restrict__ p, float* __restrict__ out, int n, float rate) {
    __shared__ float scratch[VELOX_WARP];
    const float* a = p + 4ll * blockIdx.x;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float x = p[4ll * i] - a[0], y = p[4ll * i + 1] - a[1], z = p[4ll * i + 2] - a[2], w = p[4ll * i + 3] - a[3];
        s += expf(-rate * (x * x + y * y + z * z + w * w));
    }
    s = velox_block_sum(s, scratch);
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}

__global__ void fg_finish_kernel(float* __restrict__ m, const float* __restrict__ offsets, const float* __restrict__ gate,
                                 int n, int bins, int h, int w) {
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < n; r += gridDim.x * blockDim.x) {
        for (int a = 0; a < 2; a++) {
            const float* l = offsets + (static_cast<long long>(r) * 2 + a) * (bins + 2);
            float top = l[0];
            for (int b = 1; b <= bins; b++) top = fmaxf(top, l[b]);
            float s = 0.0f, e = 0.0f;
            for (int b = 0; b <= bins; b++) {
                const float p = expf(l[b] - top);
                s += p;
                e += p * b;
            }
            m[r * 3 + a] += (e / s / bins - 0.5f) * 2.0f * 2.0f / (a == 0 ? w : h);
        }
        m[r * 3 + 2] /= 1.0f + expf(-gate[r]);
    }
}

}  // namespace

VELOX_API int velox_flexglue_unfold(const float* x, float* out, int h, int w, int c, int kernel, int stride, int pad) {
    const int oh = (h + 2 * pad - kernel) / stride + 1, ow = (w + 2 * pad - kernel) / stride + 1;
    const long long len = static_cast<long long>(oh) * ow * kernel * kernel * c;
    fg_unfold_kernel<<<velox_grid_1d(len, 256), 256>>>(x, out, h, w, c, kernel, stride, pad, ow, len);
    return velox_launch_status();
}

VELOX_API int velox_flexglue_dwconv7(const float* x, const float* weight, const float* bias, float* out, int h, int w,
                                     int dim) {
    fg_dwconv7_kernel<<<velox_grid_1d(static_cast<long long>(h) * w * dim, 256), 256>>>(x, weight, bias, out, h, w, dim);
    return velox_launch_status();
}

VELOX_API int velox_flexglue_scale_add(float* x, const float* y, const float* gamma, int rows, int dim) {
    const long long len = static_cast<long long>(rows) * dim;
    fg_scale_add_kernel<<<velox_grid_1d(len, 256), 256>>>(x, y, gamma, len, dim);
    return velox_launch_status();
}

VELOX_API int velox_flexglue_upsample_add(float* x, const float* y, int h, int w, int ch, int cw, int dim) {
    fg_upsample_add_kernel<<<velox_grid_1d(static_cast<long long>(h) * w * dim, 256), 256>>>(x, y, h, w, ch, cw, dim);
    return velox_launch_status();
}

VELOX_API int velox_flexglue_rotary(float* x, const float* cs, int rows, int heads, int head_dim) {
    const long long pairs = static_cast<long long>(rows) * heads * head_dim / 2;
    fg_rotary_kernel<<<velox_grid_1d(pairs, 256), 256>>>(x, cs, pairs, heads, head_dim / 2);
    return velox_launch_status();
}

VELOX_API int velox_flexglue_normalize(float* x, int rows, int dim) {
    fg_normalize_kernel<<<rows, 64>>>(x, dim);
    return velox_launch_status();
}

VELOX_API int velox_flexglue_relu(float* x, long long len) {
    fg_relu_kernel<<<velox_grid_1d(len, 256), 256>>>(x, len);
    return velox_launch_status();
}

VELOX_API int velox_flexglue_readout(const float* logits, float temperature, float* out, int n, int h, int w) {
    fg_readout_kernel<<<n, 256>>>(logits, temperature, out, h, w);
    return velox_launch_status();
}

VELOX_API int velox_flexglue_sample(const float* x, const float* points, int stride, float* out, int n, int h, int w,
                                    int dim) {
    fg_sample_kernel<<<velox_grid_1d(static_cast<long long>(n) * dim, 256), 256>>>(x, points, stride, out, n, h, w, dim);
    return velox_launch_status();
}

VELOX_API int velox_flexglue_density(const float* points, float* out, int n, float deviation) {
    fg_density_kernel<<<n, 256>>>(points, out, n, 0.5f / (deviation * deviation));
    return velox_launch_status();
}

VELOX_API int velox_flexglue_finish(float* m, const float* offsets, const float* gate, int n, int bins, int h, int w) {
    fg_finish_kernel<<<velox_grid_1d(n, 256), 256>>>(m, offsets, gate, n, bins, h, w);
    return velox_launch_status();
}
