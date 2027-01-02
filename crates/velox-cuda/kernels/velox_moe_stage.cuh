// Staged copies of experts in system RAM (moe_stage.cu), for any kernel that runs routed experts at prefill widths.
#pragma once
#include <stdint.h>

#include "velox_common.cuh"

// Whether this thread runs on the shared kernels (velox_cuda_shared_kernels, portable_kv.cu).
bool velox_on_shared_kernels();
// Whether `p` is pinned system memory mapped at its own address.
bool velox_host_mapped(const void* p);

// Reserves two buffers of `experts` records for the experts of `records` (pinned, mapped system RAM): the first
// 2 x `experts` slots at `slots`, lent by the expert cache, or with null device memory of their own. 2 when they
// lie in slots, 1 when they do not, 0 when `records` is not served. Once per process; later calls only answer.
VELOX_API int velox_moe_stage_reserve(const uint8_t* records, long long record_bytes, int experts, uint8_t* slots);
// The cache lends the slots (1; no map names them any more) or takes them back (0). Stream-ordered.
VELOX_API int velox_moe_stage_lend(int lend);
// 1: every expert has a slot, until the next call with 0. Nothing is copied then.
VELOX_API void velox_moe_stage_whole(int whole);
// The host's copy of `map` after a write queued to it (slot per expert, negative: none). A hint: the copies ahead are
// planned from it, and the pass in stream copies what it got wrong.
VELOX_API void velox_moe_stage_map(const float* map, const int* slots, int experts);
// Whether `records` is system RAM the reservation serves.
VELOX_API int velox_moe_stage_serves(const void* records);
// What to read as `records` for this chunk: a device buffer with every expert it selected (`counts` per expert, on
// the device, already queued) that has no slot in `map`. Starts copying the next layer's beside this one's work.
// Null: not available now; read `records` itself or decline.
VELOX_API const uint8_t* velox_moe_stage_layer(const uint8_t* records, const float* map, const int* counts, int experts,
                                               long long record_bytes, int rows);
