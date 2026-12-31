# `velox serve` flags

Every flag takes a value: `--port 8010` or `--port=8010`. Use `velox help` to see the flags of your
build. Unknown flags are ignored, so check the spelling.

## Model files

| Flag | Default | Meaning |
|---|---|---|
| `--artifact <file>` | required | The chat model |
| `--ple-artifact <file>` | none | Qwen4's n-gram table, when it is a separate file |
| `--vision-artifact <file>` | from `--artifact` | The vision tower |
| `--draft-artifact <file>` | from `--artifact` | The draft model |
| `--chat-template <file>` | from `--artifact` | A Jinja chat template |
| `--model-id <name>` | from the file | The name clients use |

## Server

| Flag | Default | Meaning |
|---|---|---|
| `--host <address>` | `0.0.0.0` | Address to listen on. The default is every interface |
| `--port <n>` | 8010 | |
| `--max-concurrency <n>` | 6 | Requests that generate at once (lanes) |
| `--max-context <n>` | 32768 | Longest prompt plus answer, in tokens |
| `--default-max-tokens <n>` | 4096 | Answer length when the request sets none |
| `--max-vision-tokens <n>` | 1280 | Larger images are scaled down. One token is 32 × 32 pixels |

## Answers

| Flag | Default | Meaning |
|---|---|---|
| `--enable-thinking true\|false` | `false` | Whether the model thinks when the request does not say |
| `--force-tool-call on\|off` | `off` | A request that offers tools is always answered with a call |
| `--stream-content on\|off` | `on` | Send text while it is generated |

## Speculative decoding

| Flag | Default | Meaning |
|---|---|---|
| `--dflash-drafts <n>` | 7 | Tokens drafted per step. 0 uses the model's own MTP layer instead |
| `--dflash-short <n>` | 7 | Drafts a request starts with |
| `--draft-tau <p>` | 0 (off) | Check only drafts that are likely enough. [Values per draft model](../guide/models#draft-models) |
| `--drafter dflash2\|dspine` | `dflash2` | Kind of draft model |
| `--draft-window <n>` | the trained size | Tokens of context the draft model sees |
| `--mtp-drafts <n>` | 7 | Most drafts per step with MTP. 0 turns it off |

## GPU memory

| Flag | Default | Meaning |
|---|---|---|
| `--kv-format <format>` | `nvfp4` | Attention memory: `nvfp4`, `fp8`, `bf16` or `f32`, smallest first |
| `--kv-capacity <n>\|auto` | `auto` | Tokens of attention memory that the lanes share |
| `--kv-resident <n>` | off | Qwen4: keep only the last `n` tokens' attention memory on the GPU |
| `--prefill-chunk <n>` | 4096, 2048 or 512 | Prompt tokens per step. By default 4096 for mixture-of-experts models on cards of 32 GB and more, 2048 on smaller cards, and 512 for dense models |
| `--vram-headroom-mib <n>` | 1024 | GPU memory to leave free |
| `--vram-budget-mib <n>` | none | GPU memory in use in total, all programs counted. Replaces the headroom |

## Experts

For mixture-of-experts models whose experts do not all fit on the GPU.

| Flag | Default | Meaning |
|---|---|---|
| `--expert-slots <n>\|auto` | `auto` | Experts to keep on the GPU |
| `--kv-contexts <n>` | 2 | Full-length requests to leave room for when the slots are automatic |
| `--expert-profile <file>` | none | Remembers the busiest experts across restarts |
| `--expert-ram auto\|half\|all` | `auto` | `half` keeps half of the experts on the GPU only, which saves about 9 GB of RAM |

## System RAM and disk

| Flag | Default | Meaning |
|---|---|---|
| `--host-context-mib <n>` | 24576 | RAM for reusing earlier prompts |
| `--disk-context-mib <n>` | 4096 | Disk space for common system prompts. 0 turns it off |
| `--disk-context-dir <dir>` | `~/.cache/velox/disk-context` | Where they are kept |
| `--ple-cache-mib <n>\|auto` | 2048 | RAM for Qwen4's n-gram table. 0 keeps all of it (11.7 GB) |
| `--ple-profile <file>` | none | Remembers the busiest parts of that table |

## Side models

`none` as a value means "do not load".

| Flag | Default | Meaning |
|---|---|---|
| `--wemm-artifact <file>` | none | WeMM-Embedding |
| `--wemm-model-id <name>` | from the file | Its name, in lower case |
| `--wemm-max-image-tokens <n>` | 1024 | Most tokens per image |
| `--wemm-audio true` | off | Load its audio tower |
| `--clip-artifact <file>` | none | FG-CLIP 2 |
| `--text-rerank-artifact <file>` | none | Qwen3-Reranker |
| `--rerank-artifact <file>` | none | Qwen3-VL-Reranker |
| `--flexglue-artifact <file>` | none | FlexGlue |
| `--sam3-artifact <file>\|auto` | none | SAM 3.1. `auto` downloads it |
| `--ocr-model-dir <dir>` | none | OpenOCR v2 |
| `--ocr-model-id <name>` | `openocr-v2` | Its name |
| `--asr-gguf`, `--asr-mmproj`, `--asr-tokenizer` | none | Qwen3-ASR. All three are needed |
| `--asr-model-id <name>` | `qwen3-asr-1.7b` | Its name |
| `--asr-max-batch <n>` | 32 | Recordings handled at once |
| `--asr-kv-rows <n>` | 8192 | Its attention memory. Lower it to save GPU memory |
| `--tts-model-dir <dir>` | none | Qwen3-TTS |
| `--tts-tokenizer <file>` | `tokenizer.json` in that directory | |
| `--tts-model-id <name>` | `qwen3-tts-0.6b` | Its name |

## Hardware

| Flag | Default | Meaning |
|---|---|---|
| `--backend auto\|cuda\|cpu` | `auto` | |
| `--device <n>` | 0 | Which GPU |
| `--profile <id>` | detected | Treat the card as another [profile](../guide/hardware) |
