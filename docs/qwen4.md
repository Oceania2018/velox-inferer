# Qwen4-35B-A3B

velox serves `Qwen4MoeForCausalLM` (Qwen4-35B-A3B) from NInfer's converted artifact
(`qwen4_35b_a3b.ninfer`, ninfer v3) on the Qwen3.5 stack (`velox_models::qwen3_5`, model code in
`qwen4.rs`). It carries the parts Qwen4 adds to that stack:

- **Layers.** 40 layers: 30 Gated DeltaNet and 10 QSA sparse attention. The indexer picks up to
  2,048 KV rows per query from a bf16 index cache, and attention reads only those rows.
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

`--kv-format`:

- **`nvfp4`** (recommended). It halves the attention pool, so 2 lanes at 128K take 2.81 GiB
  instead of 5.31 GiB. Sparse attention over NVFP4 has dedicated kernels: prefill on tensor cores,
  with the query and softmax weights each carried as two f16 parts so the cache values are read
  exactly, and verify/decode in f32.
- **`fp8`**. The same format NInfer uses.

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
