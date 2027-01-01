// Shared device helpers for portable kernels (this crate) and tuned kernels (velox-variant on each
// hardware branch). Variant build scripts get this directory as an include path.
//
// Keep portable code inside the CUDA subset that hipify translates (no inline PTX, no
// architecture-specific intrinsics) so the future HIP backend can reuse it. Lane math uses
// VELOX_WARP; RDNA GPUs run wave32, so 32 holds there too.
#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

#define VELOX_API extern "C"
#define VELOX_WARP 32

// Launcher return codes: 0 success, >0 a cudaError_t, <0 a velox code.
#define VELOX_ERR_UNSUPPORTED (-1)

__device__ __forceinline__ float velox_warp_sum(float v) {
#pragma unroll
    for (int o = VELOX_WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float velox_warp_max(float v) {
#pragma unroll
    for (int o = VELOX_WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Block-wide sum for blockDim.x a multiple of VELOX_WARP and at most 1024. Every thread gets the
// result. `scratch` must hold VELOX_WARP floats.
__device__ __forceinline__ float velox_block_sum(float v, float* scratch) {
    const int lane = threadIdx.x % VELOX_WARP;
    const int warp = threadIdx.x / VELOX_WARP;
    v = velox_warp_sum(v);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    const int warps = blockDim.x / VELOX_WARP;
    v = lane < warps ? scratch[lane] : 0.0f;
    v = velox_warp_sum(v);
    __syncthreads();
    return v;
}

static inline int velox_launch_status() { return static_cast<int>(cudaGetLastError()); }

static inline unsigned velox_grid_1d(long long n, int block) {
    long long g = (n + block - 1) / block;
    return static_cast<unsigned>(g < 65535LL * 32 ? g : 65535LL * 32);
}

// SMs of the current device, to size a launch for it. Results must not depend on it. VELOX_SM_COUNT: split as a card
// with so many would (tests).
static inline int velox_device_sms() {
    static const int n = [] {
        const char* pretend = std::getenv("VELOX_SM_COUNT");
        if (pretend != nullptr && std::atoi(pretend) > 0) return std::atoi(pretend);
        int dev = 0, sms = 0;
        return cudaGetDevice(&dev) == cudaSuccess &&
                       cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0
                   ? sms
                   : 128;
    }();
    return n;
}

#include <mutex>
#include <unordered_map>

// A bump allocation of `bytes` from the scratch arena velox_cuda_scratch_reserve set aside at
// startup, or null (no arena, or exhausted). Defined in shim.cu.
VELOX_API void* velox_cuda_scratch_take(size_t bytes);

// The FP32 word at `word` (the tensor divisor of an NVFP4 matrix, after its scale plane) of a
// weight buffer, read from the device the first time only: a read per call would synchronize.
// Forgotten when the buffer it lies in is freed (velox_cuda_forget_words), since another matrix may
// come to the same address. Kernels must not cache weight contents by address themselves. Returns 0
// or a cudaError_t. Defined in shim.cu.
VELOX_API int velox_cuda_weight_word(const void* word, float* out);
// The calling thread's scratch bank (velox_cuda_set_scratch_bank), 0 by default. Defined in shim.cu.
VELOX_API int velox_cuda_scratch_bank();

// Logs a driver call that may allocate when it takes VELOX_SLOW_ALLOC_MS (default 500) or more, like
// timed_alloc in lib.rs.
struct VeloxSlow {
    const char* what;
    size_t bytes;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    VeloxSlow(const char* w, size_t n) : what(w), bytes(n) {}
    ~VeloxSlow() {
        static const double min = [] {
            const char* v = std::getenv("VELOX_SLOW_ALLOC_MS");
            return v ? std::atof(v) : 500.0;
        }();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ms >= min) std::fprintf(stderr, "[slow alloc] %s %.1f MiB took %.0f ms\n", what, bytes / 1048576.0, ms);
    }
};

// The calling thread's scratch buffers, by scratch object (every kernel family's static VeloxScratch has
// its own) and bank (below 16).
struct VeloxScratchBuffer {
    void* ptr = nullptr;
    size_t cap = 0;
};
using VeloxScratchBuffers = std::unordered_map<unsigned long long, VeloxScratchBuffer>;
// Defined in shim.cu, where velox_cuda_scratch_hand_over moves them to another thread.
VeloxScratchBuffers& velox_scratch_buffers();
// Counts a growth of the calling thread's scratch (velox_cuda_scratch_growth).
void velox_scratch_grew(bool from_driver);

// Grow-only device scratch for one kernel family, one buffer per calling thread: each engine
// thread queues on its own (per-thread default) stream, so two engines in one process (`serve
// --asr-gguf`: the chat model and Qwen3-ASR) running the same kernel family at once must not share
// it; within a thread engine work is serialized, except graphs recorded under different scratch
// banks (velox_cuda_set_scratch_bank), which may run at once on side streams
// (velox_cuda_graph_launch_deferred): each bank has buffers of its own. Old buffers are never freed: a recorded CUDA
// graph may still reference them, and geometric growth bounds the total. Growth draws on the
// startup arena first: a cudaMalloc once the device is nearly full (the attention pool allocated)
// took up to 11 s under WSL, mid-request.
struct VeloxScratch {
    void* get(size_t bytes) {
        VeloxScratchBuffer& m = velox_scratch_buffers()[reinterpret_cast<unsigned long long>(this) * 16ull +
                                                        static_cast<unsigned long long>(velox_cuda_scratch_bank() & 15)];
        if (bytes > m.cap) {
            size_t n = m.cap * 2 > bytes ? m.cap * 2 : bytes;
            if (n < (1u << 20)) n = 1u << 20;
            void* p = velox_cuda_scratch_take(n);
            VeloxSlow slow("kernel scratch", p ? 0 : n);
            const bool from_driver = p == nullptr;
            if (from_driver && cudaMalloc(&p, n) != cudaSuccess) return nullptr;
            velox_scratch_grew(from_driver);
            m.ptr = p;
            m.cap = n;
        }
        return m.ptr;
    }
};

// f32 -> bf16 bits, round to nearest even (NaN stays NaN): the bf16 twins producers write for
// linears that round their activations to bf16 (Backend::linear_bf16). Integer ops only, so it is
// the same on every toolchain.
__device__ __forceinline__ unsigned short velox_bf16_bits(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<unsigned short>((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<unsigned short>(u >> 16);
}

// The windows of a batched recurrence launch, one per sequence (C layout of the Rust `Sessions`):
// window i is rows row0[i] .. row0[i] + tokens[i], from state[i] (a graph step stages the states).
constexpr int kVeloxSessions = 8;
struct VeloxSessions {
    const float* state[kVeloxSessions];
    int row0[kVeloxSessions], tokens[kVeloxSessions];
    int n;
};
