# velox-inferer

[![Documentation](https://img.shields.io/badge/docs-oceania2018.github.io%2Fvelox--inferer-blue)](https://oceania2018.github.io/velox-inferer/)

A vendor-neutral Rust inference framework for consumer GPUs. Ops are defined once by the
`Backend` contract and verified against a CPU oracle; each GPU vendor plugs in a backend, and each
supported card gets its own hardware branch for tuned kernels.

| Backend | Vendors | Status |
|---|---|---|
| CPU | any | working; the numerical oracle |
| CUDA | NVIDIA | working |
| HIP | AMD | reserved: device profiles and planning work, no executing backend yet ([docs/adding-amd.md](docs/adding-amd.md)) |

- **main** owns architecture and everything shareable: the `Backend` op contract, device profile
  catalog, VRAM planner, CPU reference backend (the numerical oracle), portable GPU kernels,
  weight formats (`.vi`, `.ninfer` import), OpenAI-compatible server, conformance suite and the
  replay performance gate.
- **hardware branches** own implementation for their cards and change only
  `crates/velox-variant/`. They merge main without conflicts. See
  [docs/branching.md](docs/branching.md).

| Branch | Cards |
|---|---|
| `main` | any GPU with a backend, portable kernels |
| `rtx-5090-32g` | RTX 5090 (32 GB desktop) |
| `rtx-pro-6000` | RTX PRO 6000 Blackwell (96 GB) |
| `rtx-5090-24g` | RTX 5090 Laptop GPU (24 GB) |
| `rtx-5060-ti` | RTX 5060 Ti 16 GB |
| `rtx-4090` | RTX 4090 (24 GB) |

## Status

Serves Qwen4-35B-A3B (the default on the RTX 5090) and Qwen3.8-27B through an OpenAI-compatible
API, with vision and speculative decoding (DFlash2 by default, DSpine as an option). Prefixes are
reused from a context store in system RAM (optional NVMe tier), and attention caches are paged so
lanes share identical prefixes. Small models can run in the same process ([Side
models](#side-models)). Every op is checked against the CPU oracle (`velox selftest`). See
[docs/qwen4.md](docs/qwen4.md) for the Qwen4 settings.

## Side models

`velox serve` can load small models next to the chat model, in the same process and on the same
port, so they share one CUDA context and one memory budget. None is loaded unless its flag is
given.

| Model | Flag | API | Build its file | Device memory |
|---|---|---|---|---|
| FG-CLIP 2 (image-text) | `--clip-artifact <.vi>` | System One image `prefilter` | `import-fgclip2` | 0.19 GB |
| WeMM-Embedding (text, image; audio with `--wemm-audio true`) | `--wemm-artifact <.vi>` | `POST /v1/embeddings`, System One `prefilter` | `import-wemm` | 0.83 GB |
| Qwen3-VL-Reranker | `--rerank-artifact <.vi>` | `POST /v1/systemone` (rank and image questions) | `import-qwen3-vl-reranker` | |
| Qwen3-Reranker (text) | `--text-rerank-artifact <.vi>` | `POST /v1/systemone` (text score questions) | `import-qwen3-reranker` | 0.53 GB |
| FlexGlue (image matching) | `--flexglue-artifact <.vi>` | `POST /v1/image-match` | `import-flexglue` | |
| SAM 3.1 (point segmentation) | `--sam3-artifact <.vi\|auto>` | `POST /segment_measure` | `import-sam3` | 0.3 GB, plus 0.43 GB during a request |
| Qwen3-ASR ([docs](docs/qwen3_asr.md)) | `--asr-gguf`, `--asr-mmproj`, `--asr-tokenizer` | `POST /v1/chat/completions` (`input_audio`, model `qwen3-asr-1.7b`) | GGUF, used as is | |
| Qwen3-TTS ([docs](docs/qwen3_tts.md)) | `--tts-model-dir <dir>` | `POST /v1/audio/speech` | checkpoint directory, used as is | |
| OpenOCR v2 ([docs](docs/openocr.md)) | `--ocr-model-dir <dir>` | `POST /ocr/recognize/json` | `det` and `rec_ctc` directories | 80 MB, plus up to 0.35 GB per page |

The memory figures are the weights as loaded on an RTX 5090, except where a request's working
memory is listed too; an empty cell has not been listed here. System One is described in
[docs/systemone.md](docs/systemone.md).

After `VELOX_SIDE_PARK_IDLE_S` seconds without a request (default 900; 0: never), a parked side
model's weights move to system RAM and the chat model borrows the room, until its next request.

### SAM 3.1

An image and one foreground point give the outline of the object there:

```bash
velox serve --artifact <chat model .vi> --sam3-artifact auto
# or on its own, without a chat model
velox serve-sam3 --artifact auto --port 8021
```

`auto` downloads the NVFP4 file from
[haiping/SAM3.1-velox](https://huggingface.co/haiping/SAM3.1-velox) on first use, with `curl`,
into `VELOX_CACHE_DIR` (default: `~/.cache/velox`). In a container, point it at a mounted volume.
A local `.vi` path works too. The weights are under Meta's SAM License.

```
POST /segment_measure
{"image": "<data URL>", "point": [0.5, 0.5]}
-> {"contour": [[x, y], ...], "iou": 0.97, "ious": [...], "area": 0.21, "partial": false, ...}
```

`point` and `contour` are fractions of the image's width and height. `GET /health` reports
`"sam3_point": true` when the model is loaded. A request takes about 95 ms on an RTX 5090 with the
`rtx-5090-32g` branch; `main`'s portable kernels are several times slower.

## Performance

Measured on an RTX 5090 32 GB with the `rtx-5090-32g` branch. Other cards have their own kernels
and have not been measured with 0.4.0 here.

### Qwen4-35B-A3B (0.4.0 with #580, 2027-01-02)

NVFP4 weights with DFlash2 (7 drafts, `--draft-tau 0.3`), 4 lanes, NVFP4 KV, 4096-token prefill
chunks (the default for this model).

One server start per n-gram setting on an otherwise idle machine, timed at the client, with the chat model alone and every
expert on the device. Side models take some of that room, so expect less with them loaded. TTFT
and request latency are medians.

| Cold prompt | TTFT | Prefill (tok/s) |
|---:|---:|---:|
| 6K tokens | 189 ms | 31,900 |
| 24K tokens | 641 ms | 37,500 |

| Workload | Requests at once | Latency | Throughput (tok/s) |
|---|---:|---:|---:|
| General prompts, up to 512 output tokens | 1 | 0.84 s | 508 |
| General prompts, up to 512 output tokens | 4 | 1.64 s | 844 |
| The same, the rest of the n-gram table in free RAM | 1 | 0.81 s | 514 |
| The same, the rest of the n-gram table in free RAM | 4 | 1.51 s | 914 |
| The same, whole n-gram table in RAM (with #553) | 1 | 0.82 s | 513 |
| The same, whole n-gram table in RAM (with #553) | 4 | 1.38 s | 1,000 |

The n-gram table is on disk behind a 2 GiB cache in system RAM by default. `--ple-cache-mib 0` keeps all
of it (11.7 GB) in RAM, and `VELOX_PLE_PAGE_CACHE=1` uses what RAM is free for the rest ([docs/qwen4.md](docs/qwen4.md)).

| Computer-use steps, requests at once | Latency | 24 steps take |
|---:|---:|---:|
| 1 | 198 ms | 6.6 s |
| 2 | 330 ms | 5.2 s |
| 4 | 526 ms | 4.9 s |

Throughput is all requests' output tokens per second of wall time. The computer-use steps are
recorded ones of about 17K prompt tokens with a screenshot, 92% of them reused from the prefix
cache, and a short tool call as the answer. Four at once finish the 24 steps hardly sooner than two.

### Qwen3.8-27B (2026-10-21)

NVFP4 weights with DFlash2. These figures predate 0.3.5 and have not been
rerun. The host has 63.4 GB RAM (WSL capped at 48 GB),
with a 16 GiB context store in system RAM and the NVMe tier off. Measured with
computer-autoplay's response speed test run by several clients at once. Every request gets a
fresh prompt, so nothing is prefix-cached. Latency and decode are medians per request;
throughput is all requests' output tokens per second of wall time.

| Requests at once | Input / output tokens | Latency | Decode (tok/s) | Throughput (tok/s) |
|---:|---:|---:|---:|---:|
| 1 | 1K / 128 | 0.43 s | 569 | 284 |
| 2 | 1K / 128 | 0.86 s | 300 | 284 |
| 4 | 1K / 128 | 1.57 s | 161 | 318 |
| 6 | 1K / 128 | 2.25 s | 112 | 333 |
| 1 | 8K / 128 | 1.40 s | 566 | 91 |
| 2 | 8K / 128 | 2.69 s | 231 | 94 |
| 4 | 8K / 128 | 5.19 s | 64 | 96 |
| 6 | 8K / 128 | 7.62 s | 40 | 97 |

All 6 lanes run without errors. At 6 requests, VRAM peaks at 31.9 of 32.6 GB, which leaves
little headroom. A cold 8K prompt prefills at about 7,000 tok/s. The test prompt asks the model to count, which
the drafter predicts almost perfectly, so these decode rates are an upper bound. Real agent steps
decode at about 270–300 tok/s. For the full matrix, method and notes, see
[bench/2026-10-21-rtx5090-32g](bench/2026-10-21-rtx5090-32g/README.md); all runs are listed in
[bench/](bench/README.md).

### Qwen3.8-27B with the DSpine drafter (2026-11-08)

`--drafter dspine` ([tencent/Qwen3.8-27B-DSpine-b16](docs/weights.md#dspine-drafter-import),
NVFP4, 15 drafts every round, 4096-row window) compared with the DFlash2 drafter (7 drafts) on a
real agent session: the Aiden replay (95 tool-call steps, ~20k prompt tokens, temperature 0). Same
RTX 5090 32 GB, same target model, production flags (4 lanes, NVFP4 KV). The speed test above
has not been rerun with DSpine yet.

| Aiden replay | DFlash2 | DSpine | Change |
|---|---:|---:|---:|
| Drafter VRAM | 1.19 GB | 1.06 GB | −11% |
| Tokens accepted per round, 1 replay | 4.86 | 8.02 | +65% |
| Decode tok/s, 1 replay | 321 | 430 | +34% |
| Total throughput (tok/s), 4 replays at once | 208 | 233 | +12% |
| Wall time, 4 replays at once | 195 s | 171 s | −12% |
| Decode per request (tok/s), 4 replays at once | 102 | 86 | −16% |
| End-to-end latency p50 / p90, 4 replays at once | 1,327 / 2,643 ms | 1,511 / 2,767 ms | +14% / +5% |

DSpine is faster for a single request and finishes a concurrent batch sooner. When 4 requests
decode at once, each one waits on larger batched verify rounds, so per-request latency is worse.
Tool-call quality matches DFlash2 (all tool calls valid, the same share of click points within
20 px), and prefill speed is unchanged. Method and all variants:
[docs/performance.md](docs/performance.md#dspine-drafter-2026-11-08).

## Build

Requirements: Rust 1.80+. Without a GPU feature everything builds and runs on the CPU backend.
For NVIDIA GPUs, enable the `cuda` feature and install the CUDA toolkit (12.8+ for `sm_120`;
13.1 validated).

```bash
cargo build --release --features cuda      # or: scripts/dev.sh cargo build --release --features cuda
velox devices                              # which profile and branch fit this machine
velox selftest                             # conformance vs CPU oracle on the GPU
velox plan --model qwen3-32b --weight-bits 4.5 --kv-bits 8
velox bench --layers 4
velox inspect --artifact model.ninfer
velox serve --artifact model.vi --port 8010
```

`scripts/dev.sh` runs any command in the `velox-dev` container (CUDA 13.1 + Rust,
`docker/dev.Dockerfile`) with the GPU attached.

## Documentation

User documentation: <https://oceania2018.github.io/velox-inferer/> (source in [website/](website/README.md)).

For contributors:

- [Architecture](docs/architecture.md): crates, the three layers of hardware specificity, roadmap
- [Hardware branches](docs/branching.md): the branch rule and the main-first feature workflow
- [Weight files](docs/weights.md): `.vi` and `.ninfer`
- [System One](docs/systemone.md), [ASR](docs/qwen3_asr.md), [TTS](docs/qwen3_tts.md), [OCR](docs/openocr.md)
- [Performance gate](docs/performance.md): benchmarks and session replay
- [Benchmark results](bench/README.md): dated runs
- [Adding AMD](docs/adding-amd.md)
