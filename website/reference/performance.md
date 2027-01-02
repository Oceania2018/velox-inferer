# Performance

How fast velox answers on real cards, timed on single machines. [By card](#by-card) compares them.

::: info What was loaded
Only results with the chat model and its [draft model](../guide/models#draft-models) loaded, and nothing else, are listed
here. [Side models](../guide/side-models) such as speech, OCR, embedding and reranking take GPU memory and make the chat
model slower, so expect lower speeds with them. Cards that were only measured with side models loaded are left out until
they are measured this way.
:::

## Qwen4-35B-A3B

### RTX 5090 32 GB

Version 0.4.0 with [#580](https://github.com/Oceania2018/velox-inferer/pull/580), 2 January 2027. An otherwise idle
machine (WSL 2), DFlash2 with `--draft-tau 0.3`, 4 lanes, all experts on the GPU. One server start per n-gram setting, timed
at the client. The n-gram table was in one of three places:

- **2 GiB cache**: the default. The rest is read from disk.
- **Free RAM**: the same cache, with `VELOX_PLE_PAGE_CACHE=1`. System RAM that nothing else uses holds the rest.
- **All in RAM**: `--ple-cache-mib 0`, which sets 11.7 GB aside. Measured earlier the same day, with
  [#553](https://github.com/Oceania2018/velox-inferer/pull/553).

**Time to first token** for a prompt that is not cached (median of 6):

| n-gram table | Prompt | Time | Prompt speed |
|---|---:|---:|---:|
| 2 GiB cache | 6K tokens | 189 ms | 31,900 tok/s |
| 2 GiB cache | 24K tokens | 641 ms | 37,500 tok/s |
| Free RAM | 6K tokens | 178 ms | 33,900 tok/s |
| Free RAM | 24K tokens | 628 ms | 38,300 tok/s |

**General prompts**, up to 512 tokens of output:

| n-gram table | Requests at once | Time per request | Total speed |
|---|---:|---:|---:|
| 2 GiB cache | 1 | 0.84 s | 508 tok/s |
| 2 GiB cache | 4 | 1.64 s | 844 tok/s |
| Free RAM | 1 | 0.81 s | 514 tok/s |
| Free RAM | 4 | 1.51 s | 914 tok/s |
| All in RAM | 1 | 0.82 s | 513 tok/s |
| All in RAM | 4 | 1.38 s | 1,000 tok/s |

**Agent steps** with a screenshot, about 17K prompt tokens of which 92% are reused, answered with a
short tool call (median of three rounds, 2 GiB cache; about the same with free RAM):

| Requests at once | Time per step | 24 steps |
|---:|---:|---:|
| 1 | 198 ms | 6.6 s |
| 2 | 330 ms | 5.2 s |
| 4 | 526 ms | 4.9 s |

"Total speed" adds up the output of all requests. The agent steps are sampled, so the answers, and with them the times,
vary between runs: an earlier run wrote about 13% fewer tokens and took 181 ms per step.

### RTX 5090 Laptop 24 GB

The laptop card, not the desktop RTX 5090 above: it has 82 of the desktop card's 170 GPU cores (SMs) and 24 GB of memory.
Time to first token for a prompt that is not cached, timed at the client on 2 January 2027:

| Prompt | Time | Prompt speed |
|---:|---:|---:|
| 6K tokens | 0.44 s | 13,000 tok/s |
| 24K tokens | 1.70 s | 14,700 tok/s |

Writing speed was about 245 tok/s: four short prompts, up to 256 tokens of output each, on a warm server that had seen
them before.

- Version 0.4.0. One request at a time, in chunks of 4,096 tokens, 2 lanes, DFlash2 with `--draft-tau 0.3`.
- 80% of the experts were on the GPU, the rest in system RAM. The n-gram table was all in RAM (`--ple-cache-mib 0`).
- PCIe 5.0 x8, WSL 2, power limit 175 W, the laptop's performance mode. Expect less at a lower limit.
- Each time is the average of two server starts, and each start gave the median of 12 prompts, three minutes after the
  server was ready. The slowest prompts took 0.63 s (6K tokens) and 1.84 s (24K).

### RTX 4090 24 GB

Time to first token for a prompt that is not cached (median of 20), timed at the client on 2 January 2027:

| n-gram table | Prompt | Time | Prompt speed |
|---|---:|---:|---:|
| 4 GiB cache (`--ple-cache-mib 4096`) | 6K tokens | 0.73 s | 7,800 tok/s |
| 4 GiB cache (`--ple-cache-mib 4096`) | 24K tokens | 2.46 s | 9,500 tok/s |
| All in RAM (`--ple-cache-mib 0`) | 6K tokens | 0.69 s | 8,500 tok/s |
| All in RAM (`--ple-cache-mib 0`) | 24K tokens | 2.41 s | 9,800 tok/s |

Writing speed was about 235 tok/s with either setting: four short prompts, up to 256 tokens of output each, on a warm
server that had seen them before.

- Version 0.4.0 with [#574](https://github.com/Oceania2018/velox-inferer/pull/574), which copies experts from system RAM
  ahead of their use on this card. One request at a time, in chunks of 4,096 tokens.
- 73% of the experts were on the GPU, the rest in system RAM: 7,500 slots, set by hand (`--expert-slots 7500`). The
  automatic number ran out of GPU memory at start on this machine.
- Another GPU service stayed on the card and held 1.3 GB of its memory.
- PCIe 4.0 x16, Linux, power limit 450 W.

### RTX 5060 Ti 16 GB

The smallest card velox is tuned for: 36 GPU cores (SMs) against 170 on the RTX 5090 32 GB. Time to first token for a
prompt that is not cached, timed at the client on 2 January 2027:

| Prompt | Time | Prompt speed |
|---:|---:|---:|
| 6K tokens | 1.08 s | 5,300 tok/s |
| 24K tokens | 3.18 s | 7,300 tok/s |

Writing speed was about 125 tok/s: four short prompts, up to 256 tokens of output each, on a warm server that had seen
them before.

- Version 0.4.0 with the prompt kernels of the RTX 5090 Laptop ([#561](https://github.com/Oceania2018/velox-inferer/pull/561)). Without them, 24K tokens took 3.55 s
  (6,800 tok/s); 6K tokens and writing were as fast.
- One request at a time, 256 MiB of GPU memory kept free (`--vram-headroom-mib 256`). 48% of the experts
  were on the GPU, the rest in system RAM. 2 GiB n-gram cache.
- PCIe 5.0 x8, WSL 2, power limit 180 W.
- Each time is the average of two server starts, and each start gave the median of 12 prompts. The slowest 24K-token
  prompt took 3.5 s. In other runs that day, a few took about 8 seconds.

## By card

Qwen4-35B-A3B, one request at a time, prompts that are not cached:

| Card | 6K-token prompt | 24K-token prompt | Experts on the GPU |
|---|---:|---:|---:|
| [RTX 5090 32 GB](#rtx-5090-32-gb) | 31,900 tok/s | 37,500 tok/s | All |
| [RTX 5090 Laptop 24 GB](#rtx-5090-laptop-24-gb) | 13,000 tok/s | 14,700 tok/s | 80% |
| [RTX 4090 24 GB](#rtx-4090-24-gb) | 7,800 tok/s | 9,500 tok/s | 73% |
| [RTX 5060 Ti 16 GB](#rtx-5060-ti-16-gb) | 5,300 tok/s | 7,300 tok/s | 48% |

The builds and settings differ a little, as each section says. Writing speed is not compared here, because the cards were
tested with different prompts. The RTX 4090 row is the one with a 4 GiB n-gram cache. The RTX PRO 6000 has not been
measured with only the chat model and its draft model loaded.

## System One

Time to answer one true/false question judged by the chat model, for text that is not cached. RTX 5060 Ti 16 GB,
2 January 2027; the other cards have not been measured this way without side models:

| Text length, about | Time |
|---:|---:|
| 1K tokens | 0.70 s |
| 2.3K tokens | 0.75 s |
| 4K tokens | 1.31 s |
| 4K tokens, six questions | 1.58 s |
| 8K tokens | 2.76 s |

Each time is the median of 28 requests over two server starts, timed on the machine itself. Version 0.4.0 with
[#561](https://github.com/Oceania2018/velox-inferer/pull/561) and
[#568](https://github.com/Oceania2018/velox-inferer/pull/568), and the settings of
[RTX 5060 Ti 16 GB](#rtx-5060-ti-16-gb).

**Same answers on every card tested.** With 0.3.8, 128 answers came out identical on all seven machines, with no
difference in any probability. System One uses kernels that all builds share to get this, which is slower than chat on
the same prompt.

The same answer is not always the right one: how a question is worded matters. See
[System One](../api/systemone).

## Qwen3.8-27B

RTX 5090 32 GB, October 2026, with DFlash2. Not measured again since. Prompts of 1K tokens, 128 tokens of output,
nothing cached:

| Requests at once | Time per request | Total speed |
|---:|---:|---:|
| 1 | 0.43 s | 284 tok/s |
| 2 | 0.86 s | 284 tok/s |
| 4 | 1.57 s | 318 tok/s |
| 6 | 2.25 s | 333 tok/s |

This test asks the model to count, which is very easy to draft. Treat the numbers as an upper limit.

## Measure your own

Your prompts matter more than any table. Every chat response has `timings` with its prompt and
decoding speed, and [`/metrics`](../guide/operations#metrics) has histograms over all requests.

When you compare two settings:

- Send a few requests first, so that the server is warm.
- Use different prompts, or the cache hides the prompt time.
- Test with as many requests at once as you expect in use.

Raw results and methods are in
[`bench/`](https://github.com/Oceania2018/velox-inferer/tree/main/bench).
