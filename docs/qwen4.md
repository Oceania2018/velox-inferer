# Qwen4-35B-A3B

velox serves `Qwen4MoeForCausalLM` (Qwen4-35B-A3B) from NInfer's converted artifact
(`qwen4_35b_a3b.ninfer`, ninfer v3) on the Qwen3.5 stack (`velox_models::qwen3_5`, model code in
`qwen4.rs`). It carries the parts Qwen4 adds to that stack:

- **Layers.** 40 layers: 30 Gated DeltaNet and 10 QSA sparse attention. The indexer picks up to
  2,048 KV rows per query from a bf16 index cache, and attention reads only those rows. Each
  attention layer has one index cache: a block's pooled key overwrites the raw key on the block's
  last row, since raw keys are read only to pool the open block.
- **Hyper-connections.** 4 residual streams.
- **PLE.** Per-layer embeddings, an NF4 lookup.
- **MoE.** 256 experts, top-8, NVFP4, hidden 2048, expert width 512, one shared expert.
- **Drafter.** DFlash2 with 7 drafts per block, plus a vision tower.

## Serving

```
velox serve --artifact /models/qwen4_35b_a3b.ninfer --model-id qwen4-35b-a3b \
  --max-context 131072 --max-concurrency 2 --kv-format nvfp4 --dflash-drafts 7 \
  --host-context-mib 8192 --draft-tau 0.3
```

Set `VELOX_WARM_LONG=1 VELOX_GRAPH_REUSE=1` in the environment. They record the decode graphs at
startup, which costs about 9 s of startup. Without them the first CUA step records them on the
request: cold step 1 takes 4.3 s, against 2.0 s with them.

`serve` defaults `CUDA_MODULE_LOADING=EAGER` (an explicit value wins). Under WSL, lazy loading a
kernel's module mid-request on a nearly full device stalled one step for 16 s.

### Prefill chunk and the elastic workspace

The prefill workspace holds every wide buffer at the chunk's rows (`--prefill-chunk`), but decode
and verify use a few rows of them. With experts in system RAM, those buffers keep only their
first `VELOX_ELASTIC_HEAD_ROWS` rows (512) of their own. A wider step maps the rows it needs, in
steps of 512, to physical chunks lent by the expert slots' tail, and after 3 decode steps they go
back to the slots. Only mappings change, so requests allocate nothing from the driver.
`VELOX_ELASTIC_WS=0` keeps whole buffers.

A large chunk then costs the slots only while a long prompt prefills. On an RTX 5060 Ti 16 GB
(1 lane at 48K, in-process Qwen3-ASR, ~28.6K-token prompts):

| Chunk | Elastic | Expert slots | Prefill | Decode |
|---|---|---|---|---|
| 4096 | no | 2,787 | 5,094 tok/s | 79.9 tok/s |
| 8192 | no | 1,606 | 5,916 tok/s | 66.4 tok/s |
| 4096 | yes | 3,202 | 5,186 tok/s | 85.9 tok/s |
| 8192 | yes | 3,004 | 5,866 tok/s | 84.2 tok/s |

`--kv-format`:

- **`nvfp4`** (recommended). It halves the attention pool, so 2 lanes at 128K take 2.11 GiB
  instead of 3.98 GiB. Sparse attention over NVFP4 has dedicated kernels: prefill on tensor cores,
  with the query and softmax weights each carried as two f16 parts so the cache values are read
  exactly, and verify/decode in f32.
- **`fp8`**. The same format NInfer uses.

### n-gram table in two tiers

The PLE n-gram table is 11.7 GB (NF4, 128 shards of 4 KiB pages). By default only a page cache of
it is in pinned system RAM:

- `--ple-cache-mib <n>` (2048): the cache. 0, or at least the table, keeps the whole table in RAM.
  Below 1024 it is raised to 1024 (a 4096-token chunk reads up to 65,536 pages).
- `--ple-profile <file>`: the resident pages, most recently used first. Written every 5 minutes;
  at start the cache is filled from it (2 GiB in 3.6 s on the laptop's NVMe). Without one the
  cache fills as requests run. Keep it on a writable volume.
- `VELOX_PLE_READERS` (64): reader threads for missing pages. `VELOX_PLE_CACHE_MIB` overrides
  `--ple-cache-mib`.

The device reads rows through a page map (a u32 slot per table page). Before each lookup is queued
its pages are made resident: the n-gram context is read back from the device first, so no earlier
lookup still reads the cache when a slot is reused. A prompt's pages are read in the background
while the vision tower runs, and a long prompt's next chunk while the current one runs; that
prefetch never evicts a page needed since the latest lookup was prepared. Verify windows cannot be
read ahead: their drafts are known only just before.

The log has one line a minute, `[ple-cache] ... % resident, ... read from disk in ... ms;
... prefetched`. RTX 5090 Laptop 24 GB, against the whole table (2026-12-18): 9.5 GB less system
RAM; computer-use replay prefill -1.6%, decode -2..-3%; general prompts decode -3..-5%, with
60-75% of their pages resident. The table's files should be on an NVMe drive (random 4 KiB reads).

`tool_choice: "required"` (or a named function) forces the `<tool_call>` tag. Without it the model
writes preambles and text-only answers.

## Performance (RTX 5090 32 GB, WSL)

Cold replay of a 95-step CUA session (work-order copy). A fresh server for each run, through
llm-inference-daemon:

| | wall | step p50 / p90 | aggregate decode |
|---|---|---|---|
| NInfer (22fefbb3, fp8 KV) | 68.8 s | 656 / 849 ms | 364 tok/s |
| velox, fp8 KV | 53.5 s | 508 / 748 ms | 377 tok/s |
| velox, nvfp4 KV | 53.4 s | 514 / 723 ms | 371 tok/s |

The two KV formats take the same time per decode round (6.27 ms). nvfp4's slightly lower decode
rate is acceptance: its outputs differ, and it accepts 2.33 tokens per round against 2.37 for
fp8. A steady 19K-token prefill takes 0.86 s (22.3K tok/s).

What moved it:

- **Prefill MoE.** It runs W4A4: activations are quantized to NVFP4 for the FP4 tensor cores.
  Steady 19K prefill went from 1.27 to 0.86 s.
- **Decode round.** Small element-wise ops are fused: shared-expert gate+add, GDN gated norm, one
  norm+RoPE per attention layer (q, k, index q), and the drafter's norm/RoPE/ring copy. A layer's
  projections of one input share a launch. The MoE block is 5 kernels per layer: routing is fused
  into the route kernel, and the shared down projection runs inside the routed down kernel. A
  verify round launches 919 kernels, down from 1,395.
- **Graphs.** Power-of-two KV buckets: one recording per 16-32K of context.
- **`--draft-tau 0.3`.** Verifies only the drafts the drafter is confident of. It is off by default:
  on Qwen3.8-27B with DSpine it cost one CUA session 37% of its decode rate.
- **`--dspine2-tau 0.5`** (default). With DSpine2, lanes that verify together each verify only
  the leading drafts whose confidences multiply to at least 0.5; a lone lane verifies all 7 (its
  verify costs the same for 1 or 8 rows). RTX 5090 Laptop, 2 clients: general prompts 154 -> 173
  tok/s, CUA decode unchanged. `0` turns it off.

## Accuracy

Replays score each step against the recorded session: valid tool call, same tool, and click
within 20 px. The regression set is 12 sessions, 1,030 steps (all recorded by Qwen3.8-27B):

| | valid | same tool | click ≤ 20 px | median distance |
|---|---|---|---|---|
| fp8 KV | 1,017 | 910 | 403 | 4.1 px |
| nvfp4 KV | 1,021 | 917 | 405 | 4.1 px |

Paired per-step flips are within noise (z +0.8 same tool, +0.3 clicks).

A 4-session set is too small. A numerically tiny change (1e-7) flips about 30 steps each way
there and moves the click count by about 10, so compare configurations on 12 or more sessions.

## Switches (for A/B)

Each restores the earlier path:

- `VELOX_NO_MOE_PREFILL_A4`: bf16 prefill MoE activations.
- `VELOX_QSA_NVFP4=0`: the generic sparse attention over NVFP4.
- `VELOX_NO_STREAM_GROUP`, `VELOX_NO_MOE_SHARED`, `VELOX_NO_MOE_ROUTE_FUSE`: the separate
  projection launches, shared down and routing.

These are RTX 5090 variant switches.
