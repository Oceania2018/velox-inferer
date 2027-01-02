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

`VELOX_WARM_LONG` and `VELOX_GRAPH_REUSE` are on by default (`0` turns one off). They record the decode graphs at
startup, which costs 20 to 35 s with four lanes. Without them the first CUA step records them on the
request: cold step 1 takes 4.3 s, against 2.0 s with them. `VELOX_WARM_LONG` also makes the driver allocate
96 MiB for the graphs requests still record (`velox_cuda_graph_ahead`): under WSL, a graph that needs new device
memory stalled requests for 1-77 s, one that does not takes up to 3 ms. `VELOX_GRAPH_DEBUG=1` logs each graph's time
and memory.

`serve` defaults `CUDA_MODULE_LOADING=EAGER` (an explicit value wins). Under WSL, lazy loading a
kernel's module mid-request on a nearly full device stalled one step for 16 s.

### Prefill chunk and the elastic workspace

The prefill workspace holds every wide buffer at the chunk's rows (`--prefill-chunk`), but decode
and verify use a few rows of them. With experts in system RAM, those buffers keep only their
first `VELOX_ELASTIC_HEAD_ROWS` rows (512) of their own. A wider step maps the rows it needs, in
steps of 512, to physical chunks lent by the expert slots' tail. Before the tail goes, its
experts move over the coldest residents (device copies), so the coldest leave the device, not
whichever lived at the end. The rows go back to the slots after 256 decode steps in a row
(`VELOX_ELASTIC_RELEASE_STEPS`): mapping costs 40–55 ms each way on WSL, so the next prompt
reuses them, and only a long reply returns them. Only mappings change, so requests allocate
nothing from the driver. `VELOX_ELASTIC_WS=0` keeps whole buffers.

Until #316 the rows went back after 3 decode steps, so each request mapped and unmapped them once.
On the RTX 5090 Laptop (fixed expert slots), a 1K-token prompt with a 32-token reply then decoded
in 112–126 ms instead of 57–99 ms.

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
  `auto` gives it the system RAM that the model files on the command line (side models are parked in
  RAM while idle), `--host-context-mib` and 6 GiB leave free at start, at least 2048.
  Below 1024 it is raised to 1024 (a 4096-token chunk reads up to 65,536 pages).
  Larger is faster, so give it the RAM the machine can spare; the whole table is fastest, as no round
  then waits for the disk. RTX 5090 32 GB, chat model only, 4 requests at a time, warm cache: 643 tok/s
  with 2048, 670 with 4096, 662 with 8192 (it had filled 58% of it), 749 with the whole table. With every
  side model loaded, 2048 and 8192 measured the same.
- `--expert-ram auto|half|all`: with `half` the second half of every layer's experts stays on the device
  for good and has no copy in system RAM (9.06 GB less). `auto` does that when the expert slots hold at
  least 90% of the experts. The other half can still leave the device for side models and wide steps.
- `--ple-profile <file>`: the resident pages, most recently used first. Written every 5 minutes;
  at start the cache is filled from it (2 GiB in 3.6 s on the laptop's NVMe). Without one the
  cache fills as requests run. Keep it on a writable volume.
- `VELOX_PLE_READERS` (64): reader threads for missing pages. `VELOX_PLE_CACHE_MIB` overrides
  `--ple-cache-mib`.
- `VELOX_PLE_PAGE_CACHE=1` (off; Linux): missing pages are read through the system's page cache, and a thread reads the
  whole table into it after the first lookup. RAM nothing else uses then works as a second cache, which the system
  shrinks when it needs the memory; unlike `--ple-cache-mib` it is not pinned. It needs about 12 GB free to hold the
  whole table, and a file system that supports `RWF_NOWAIT` (ext4 and xfs do, a container's overlay does not: the table
  belongs on a volume). Without it, reads bypass the page cache (`O_DIRECT`).

The device reads rows through a page map (a u32 slot per table page). Before each lookup is queued
its pages are made resident: the n-gram context is read back from the device first, so no earlier
lookup still reads the cache when a slot is reused. A prompt's pages are read in the background
while the vision tower runs, and a long prompt's next chunk while the current one runs; that
prefetch never evicts a page needed since the latest lookup was prepared. Verify windows cannot be
read ahead: their drafts are known only just before. Their missing pages are read while the device runs layer 0, as the
lookup belongs to layer 1 (`VELOX_PLE_BESIDE=0`: before the step). That hides about 0.1 ms of a round.

The log has one line a minute, `[ple-cache] ... % resident, ... read from disk in ... ms (waited ... ms, ... by the
readers); ... prefetched`. Pages not read by the readers came from the page cache. RTX 5090 Laptop 24 GB, against the whole table (2026-12-18): 9.5 GB less system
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
  on Qwen3.8-27B with DSpine it cost one CUA session 37% of its decode rate. DFlash2 applies it to a
  lane verifying alone. DSpine2 applies it to lanes alone or verifying together:
  - Alone, with the experts on the device, each verify row brings its own experts, so rows are not
    free. RTX 5090 32 GB at 0.3: CUA replay 41.4 -> 39.7 s (decode 499 -> 530 tok/s), general
    prompts flat to +17%.
  - Together, the cut keeps 3 or 7 drafts, so a pair of lanes verifies in one of a few recorded
    shapes. RTX 5090 Laptop, 2 clients at 0.3: general prompts 154 -> 173 tok/s, CUA replay 86.2 ->
    84.4 tok/s.

  The DSpine2 numbers above are from the weights of 2026-12-18. For the weights of 2026-12-25, the only ones
  velox reads now, use `--draft-tau 0.6`: RTX 5090 32 GB, one request at a time, CUA replay 499 tok/s (472 at
  0.3, 480 at 0.75) and general prompts 371 (324, 329). DFlash2 at 0.3 on the same requests: 417 and 371.
  On 20 other general prompts (0.3.6, 2026-12-31) DSpine2 was slower: 383 against 410 tok/s one at a time, 597
  against 679 in total with 4 at once. It keeps more per round (2.82 against 2.70 tokens) but a round takes longer
  (7.5 against 6.8 ms). [Data](../bench/2026-12-31-rtx5090-32g-draft-models).

- **Batched rounds with DFlash2.** The windows of a round share one length: 3, 5 or 7 drafts, the one
  with the most tokens expected per unit of time. A lane's own drafts past the point where the chance
  of being kept falls under 10% are not verified: they route to no expert.
  `VELOX_BATCH_COST=row,live,keep` sets what a row costs relative to a round's fixed part, what one
  through the experts adds, and that chance (default `0.015625,0.015625,0.1`; `0,0,0` verifies
  every draft). The next round's drafts are queued before the host commits this one.

With DSpine2, `VELOX_WARM_LONG` records every verify window length (1 to 8 rows: copies from the
context stop at 7 drafts too), the drafter's step and two lanes verifying together, at the warm-up
depths. Other KV buckets, lanes and pairs of lanes then take those graphs over
(`VELOX_GRAPH_REUSE`: a step of another session that has been idle for 256 graph runs is updated
in place). Before, each new shape instantiated a graph on a request, 0.5-16 s under WSL. RTX 5090
32 GB, one 95-step CUA replay: wall 50 -> 41 s; JSONL 464 -> 730 tok/s; two CUA replays at once
259 -> 62 s each (decode 45 -> 280 tok/s), with no graph instantiated on a request. A fused pair is verified in its sessions' id order, so
lanes (1, 2) and (2, 1) share one graph; this helps DFlash2 too: two CUA replays at once 75 -> 58 s.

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

- `VELOX_MOE_BESIDE=0`: the shared expert before the routed ones instead of beside them.
- `VELOX_HC_ACT=f16|fp8` (`rtx-5090-32g`): rounded activations for the hyper-connections of a verify
  window. Off by default (`exact`): it changes answers and its effect on accuracy is not measured.

`velox bench-verify --dump <file> --live-before N` puts a pass of which N rows of each window are read
before every round. The file must be the same for every N: what a pass skips must not reach the next.
