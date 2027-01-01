// Staging: experts in system RAM at prefill widths, for the shared kernels and every variant's own.
//
// Kernels read a weight in small pieces, which PCIe serves slowly (and TMA hardly at all). So the experts a chunk
// selected that have no slot are first copied whole into a device buffer of one record per expert, which the kernels
// read as their `records`. Two buffers alternate by layer: while layer l computes, a side stream fills layer l + 1's.
// A copy kernel, not the copy engine: under WSL2 a kernel's 16-byte loads of mapped memory reach 26.7 GB/s with 16
// blocks, cudaMemcpyAsync 13-17 GB/s.
//
// tags[e] names the layer whose record buf[e] holds (0: none). In stream, before each layer's kernels, a pass copies
// what the copy ahead missed. Records never change, so a matching tag means buf[e] is exact: only where bytes are
// read from changes, never a result.
//
// VELOX_MOE_STAGE=0 turns staging off, VELOX_MOE_STAGE_AHEAD=0 the copies ahead.
#include <stdlib.h>

#include <mutex>
#include <unordered_map>

#include "velox_moe_stage.cuh"

namespace {

constexpr int kSeenLayers = 128;  // layers whose selections are remembered
constexpr int kAllRows = 2048;    // a chunk of this many rows selects nearly every expert: copy them all ahead

// Copies the experts without a slot that `counts` selects (null: all of them) and that buf does not hold yet.
__global__ void stage_kernel(const uint8_t* __restrict__ records, const float* __restrict__ map,
                             const int* __restrict__ counts, int experts, long long record_bytes,
                             uint8_t* __restrict__ buf, unsigned* tags, unsigned tag) {
    for (int e = blockIdx.x; e < experts; e += gridDim.x) {
        if (static_cast<int>(__float_as_uint(map[e])) >= 0 || tags[e] == tag || (counts != nullptr && counts[e] == 0))
            continue;  // uniform per block
        const int4* src = reinterpret_cast<const int4*>(records + e * record_bytes);
        int4* dst = reinterpret_cast<int4*>(buf + e * record_bytes);
        for (long long i = threadIdx.x; i < record_bytes / 16; i += blockDim.x) dst[i] = src[i];
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            tags[e] = tag;
        }
        __syncthreads();
    }
}

struct Layer {
    unsigned tag;  // 1 + first-seen order of the layer's map
    const uint8_t* records;
    const float* next;  // the map of the layer that ran after this one
    int rows;           // of the chunk whose selections are in `seen`; 0: none
};

struct Stage {
    std::mutex mu;
    bool reserved = false, failed = false;
    bool in_slots = false, active = true;  // in slots: whether the cache lends them now
    bool whole = false;
    int experts = 0;
    long long record_bytes = 0;
    uint8_t* buf[2] = {};
    unsigned* tags[2] = {};
    int* seen = nullptr;  // [kSeenLayers, experts]: selections of the layer's last chunk
    cudaStream_t side = nullptr;
    cudaEvent_t go = nullptr, ready[2] = {};
    bool pending[2] = {};
    std::unordered_map<const float*, Layer> layers;
    const float* last = nullptr;
};

Stage& stage() {
    static Stage s;
    return s;
}

bool enabled(const char* name) {
    const char* v = getenv(name);
    return v == nullptr || v[0] != '0';
}

}  // namespace

bool velox_host_mapped(const void* p) {
    cudaPointerAttributes a;
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return a.type == cudaMemoryTypeHost && a.devicePointer == p;
}

VELOX_API int velox_moe_stage_reserve(const uint8_t* records, long long record_bytes, int experts, uint8_t* slots) {
    static const bool on = enabled("VELOX_MOE_STAGE");
    if (!on || experts <= 0 || record_bytes % 16 != 0 || reinterpret_cast<uintptr_t>(records) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(slots) % 16 != 0 || !velox_host_mapped(records))
        return 0;
    Stage& s = stage();
    std::lock_guard<std::mutex> lock(s.mu);
    const size_t n = static_cast<size_t>(experts), bytes = n * record_bytes;
    if (s.reserved) {
        if (experts > s.experts || record_bytes != s.record_bytes) return 0;
        return slots != nullptr && slots == s.buf[0] && s.in_slots && experts == s.experts ? 2 : 1;
    }
    if (s.failed) return 0;
    uint8_t* own = nullptr;
    unsigned* words = nullptr;
    int low = 0, high = 0;
    cudaDeviceGetStreamPriorityRange(&low, &high);
    const size_t count = n * (2 + kSeenLayers);
    if ((slots == nullptr && cudaMalloc(&own, 2 * bytes) != cudaSuccess) ||
        cudaMalloc(&words, sizeof(int) * count) != cudaSuccess || cudaMemset(words, 0, sizeof(int) * count) != cudaSuccess ||
        cudaStreamCreateWithPriority(&s.side, cudaStreamNonBlocking, high) != cudaSuccess ||
        cudaEventCreateWithFlags(&s.go, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&s.ready[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&s.ready[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        if (own != nullptr) cudaFree(own);
        if (words != nullptr) cudaFree(words);
        s.failed = true;
        fprintf(stderr, "moe prefill staging: could not reserve 2 x %.1f MiB; experts are read from system RAM\n",
                bytes / 1048576.0);
        return 0;
    }
    s.buf[0] = slots != nullptr ? slots : own, s.buf[1] = s.buf[0] + bytes;
    s.tags[0] = words, s.tags[1] = words + n, s.seen = reinterpret_cast<int*>(words + 2 * n);
    s.in_slots = slots != nullptr, s.experts = experts, s.record_bytes = record_bytes, s.reserved = true;
    fprintf(stderr, "moe prefill staging: 2 x %d records (%.1f MiB %s) for experts in system RAM\n", experts,
            2.0 * bytes / 1048576.0, s.in_slots ? "lent by the expert slots" : "device");
    return s.in_slots ? 2 : 1;
}

VELOX_API int velox_moe_stage_lend(int lend) {
    Stage& s = stage();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.reserved || !s.in_slots || s.active == (lend != 0)) return 0;
    for (int b = 0; b < 2; ++b) {
        // A copy in flight lands before the slots change hands.
        if (s.pending[b]) {
            if (cudaError_t e = cudaStreamWaitEvent(cudaStreamPerThread, s.ready[b], 0)) return static_cast<int>(e);
            s.pending[b] = false;
        }
        if (cudaError_t e = cudaMemsetAsync(s.tags[b], 0, sizeof(unsigned) * s.experts, cudaStreamPerThread))
            return static_cast<int>(e);
    }
    s.active = lend != 0;
    return 0;
}

VELOX_API void velox_moe_stage_whole(int whole) {
    Stage& s = stage();
    std::lock_guard<std::mutex> lock(s.mu);
    s.whole = whole != 0;
}

VELOX_API int velox_moe_stage_serves(const void* records) {
    if (!velox_host_mapped(records)) return 0;
    Stage& s = stage();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.reserved ? 1 : 0;
}

VELOX_API const uint8_t* velox_moe_stage_layer(const uint8_t* records, const float* map, const int* counts, int experts,
                                               long long record_bytes, int rows) {
    static const bool ahead = enabled("VELOX_MOE_STAGE_AHEAD");
    Stage& s = stage();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.reserved || !(s.active || s.whole) || experts > s.experts || record_bytes != s.record_bytes) return nullptr;
    auto it = s.layers.find(map);
    if (it == s.layers.end())
        it = s.layers.emplace(map, Layer{static_cast<unsigned>(s.layers.size() + 1), records, nullptr, 0}).first;
    if (s.last != nullptr && s.last != map) s.layers[s.last].next = map;
    s.last = map;
    Layer& L = it->second;  // no insertion below
    const int b = static_cast<int>(L.tag % 2);
    cudaStreamCaptureStatus c = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(cudaStreamPerThread, &c);
    const bool capturing = c != cudaStreamCaptureStatusNone;
    // Nothing to copy. A recorded graph keeps the pass: it may replay once experts have left.
    if (s.whole && !capturing) return s.buf[b];
    if (s.pending[b] && !capturing) {
        cudaStreamWaitEvent(cudaStreamPerThread, s.ready[b], 0);
        s.pending[b] = false;
    }
    stage_kernel<<<64, 512>>>(records, map, counts, experts, record_bytes, s.buf[b], s.tags[b], L.tag);
    if (capturing) return velox_launch_status() == 0 ? s.buf[b] : nullptr;
    auto seen = [&](const Layer& l) { return s.seen + (l.tag - 1) * static_cast<size_t>(s.experts); };
    if (ahead && L.next != nullptr) {
        const Layer& N = s.layers[L.next];
        const int nb = static_cast<int>(N.tag % 2);
        // A long chunk: all of the next layer's, also from the last layer to the first, since the prompt likely goes
        // on. A shorter one: what that layer selected last time, unless a much longer chunk did that.
        // System One's prompts are mostly short: for them copying all of a layer's would only cost the bus.
        const bool all = rows >= kAllRows && !velox_on_shared_kernels(), guess = !all && N.tag > L.tag && N.rows > 0 && N.rows <= 2 * rows;
        if (nb != b && !s.pending[nb] && (all || guess)) {
            // After what is queued so far (the previous layer read buffer nb), beside this layer's kernels.
            cudaEventRecord(s.go, cudaStreamPerThread);
            cudaStreamWaitEvent(s.side, s.go, 0);
            stage_kernel<<<16, 512, 0, s.side>>>(N.records, L.next, all ? nullptr : seen(N), experts, record_bytes,
                                                 s.buf[nb], s.tags[nb], N.tag);
            cudaEventRecord(s.ready[nb], s.side);
            s.pending[nb] = true;
        }
    }
    if (L.tag <= kSeenLayers) {
        cudaMemcpyAsync(seen(L), counts, sizeof(int) * experts, cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        L.rows = rows;
    }
    return velox_launch_status() == 0 ? s.buf[b] : nullptr;
}
