// The small kernels between a GDN layer's projections at verify widths, as the portable ones compute
// them, launched early (velox_early.cuh): the output projection after them then reads its weights
// while they run.
#include <stdint.h>

#include "velox_early.cuh"

namespace {

constexpr int kConvWidth = 4, kConvTokens = 16, kAhead = 8;

// conv1d_silu_small_kernel of portable_model.cu at width 4: one thread per channel.
__global__ void __launch_bounds__(128)
    conv_early_kernel(const float* x, const float* __restrict__ w, const float* state_in, float* state, float* out,
                      int tokens, int channels, const long long* pp) {
    early_go();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const bool live = c < channels;
    float wt[kConvWidth], win[kConvWidth - 1];
#pragma unroll
    for (int j = 0; j < kConvWidth; ++j) wt[j] = live ? w[static_cast<size_t>(j) * channels + c] : 0.0f;
    if (pp != nullptr) {  // staged by a graph step: [state_in, state_out]
        state_in = reinterpret_cast<const float*>(pp[0]);
        state = reinterpret_cast<float*>(pp[1]);
    }
    // A state this pass does not advance in place was written before the graph started: no wait.
    const bool ahead = state_in != state;
    if (!ahead) early_wait();
#pragma unroll
    for (int j = 0; j < kConvWidth - 1; ++j)
        win[j] = live ? early_ld(state_in + static_cast<size_t>(j) * channels + c) : 0.0f;
    early_wait();
    if (!live) return;
    for (int t0 = 0; t0 < tokens; t0 += kAhead) {
        float xs[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i) xs[i] = t0 + i < tokens ? early_ld(x + static_cast<size_t>(t0 + i) * channels + c) : 0.0f;
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const int t = t0 + i;
            if (t >= tokens) break;
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < kConvWidth - 1; ++j) acc += wt[j] * win[j];
            acc += wt[kConvWidth - 1] * xs[i];
            out[static_cast<size_t>(t) * channels + c] = acc / (1.0f + expf(-acc));
            win[0] = win[1], win[1] = win[2], win[2] = xs[i];
        }
    }
    if (state == nullptr) return;
#pragma unroll
    for (int j = 0; j < kConvWidth - 1; ++j) state[static_cast<size_t>(j) * channels + c] = win[j];
}

// rms_norm_sigmoid_gated_reg_kernel<4> of portable.cu: a warp per row of 128.
__global__ void __launch_bounds__(256)
    norm_gate_early_kernel(const float* x, const float* __restrict__ weight, float* gate, int rows, float eps,
                           float offset) {
    constexpr int kDim = 128, PER = kDim / VELOX_WARP;
    early_go();
    const int row = blockIdx.x * (blockDim.x / VELOX_WARP) + threadIdx.x / VELOX_WARP;
    const int lane = threadIdx.x % VELOX_WARP;
    float xv[PER], gv[PER], wv[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) wv[j] = weight[lane + j * VELOX_WARP];
    early_wait();
    if (row >= rows) return;
    const float* xr = x + static_cast<size_t>(row) * kDim;
    float* gr = gate + static_cast<size_t>(row) * kDim;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        xv[j] = early_ld(xr + lane + j * VELOX_WARP);
        gv[j] = early_ld(gr + lane + j * VELOX_WARP);
    }
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) ss += xv[j] * xv[j];
    ss = velox_warp_sum(ss);
    const float inv = rsqrtf(ss / kDim + eps);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const float y = xv[j] * inv * (offset + wv[j]);
        gr[lane + j * VELOX_WARP] = y / (1.0f + expf(-gv[j]));
    }
}

}  // namespace

// velox_portable_conv1d_silu for 1..16 tokens of width 4; VELOX_ERR_UNSUPPORTED otherwise, nothing
// launched.
VELOX_API int velox_5090_conv1d_early(const float* x, const float* w, const float* state_in, float* state, float* out,
                                      int tokens, int channels, int width, const long long* pp) {
    if (tokens < 1 || tokens > kConvTokens || width != kConvWidth) return VELOX_ERR_UNSUPPORTED;
    return launch_early(tokens, conv_early_kernel, dim3((channels + 127) / 128), 128, 1, x, w, state_in, state, out, tokens,
                        channels, pp);
}

// velox_portable_rms_norm_sigmoid_gated over rows of 128 while a graph is recorded;
// VELOX_ERR_UNSUPPORTED otherwise, nothing launched.
VELOX_API int velox_5090_norm_gate_early(const float* x, const float* weight, float* gate, int rows, int dim, float eps,
                                         int offset) {
    if (dim != 128 || rows < 1 || !early_start_on()) return VELOX_ERR_UNSUPPORTED;
    return launch_early((rows + 31) / 32, norm_gate_early_kernel, dim3((rows + 7) / 8), 256, 1, x, weight, gate, rows, eps,
                        offset ? 1.0f : 0.0f);
}
