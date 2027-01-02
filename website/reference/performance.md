# Performance

How fast velox answers on real cards, timed on single machines. The detailed tables are for the
RTX 5090 32 GB; [By card](#by-card) compares it with smaller cards.

## Qwen4-35B-A3B

### RTX 5090 32 GB

Version 0.4.0 with [#553](https://github.com/Oceania2018/velox-inferer/pull/553), 2 January 2027. An otherwise idle
machine (WSL 2), DFlash2 with `--draft-tau 0.3`, 4 lanes, no side models, all experts on the GPU, `VELOX_WARM_LONG=1` and
`VELOX_GRAPH_REUSE=1`. One server start per n-gram setting, timed at the client.

**Time to first token** for a prompt that is not cached (median of 6, 2 GiB n-gram cache):

| Prompt | Time | Prompt speed |
|---:|---:|---:|
| 6K tokens | 188 ms | 32,100 tok/s |
| 24K tokens | 633 ms | 38,000 tok/s |

**General prompts**, up to 512 tokens of output:

| n-gram table | Requests at once | Time per request | Total speed |
|---|---:|---:|---:|
| 2 GiB cache (default) | 1 | 0.81 s | 514 tok/s |
| 2 GiB cache (default) | 4 | 1.67 s | 821 tok/s |
| All in RAM (`--ple-cache-mib 0`) | 1 | 0.82 s | 513 tok/s |
| All in RAM (`--ple-cache-mib 0`) | 4 | 1.38 s | 1,000 tok/s |

**Agent steps** with a screenshot, about 17K prompt tokens of which 92% are reused, answered with a
short tool call (median of three rounds, 2 GiB n-gram cache):

| Requests at once | Time per step | 24 steps |
|---:|---:|---:|
| 1 | 181 ms | 6.0 s |
| 2 | 310 ms | 4.9 s |
| 4 | 542 ms | 4.8 s |

"Total speed" adds up the output of all requests. Side models take GPU memory and make the chat
model slower.

### RTX 5090 Laptop 24 GB

The laptop card, not the desktop RTX 5090 above: it has 82 of the desktop card's 170 GPU cores (SMs), 24 GB of memory and a
power limit of 175 W. Time to first token for a prompt that is not cached (median of 20), timed at the client on
2 January 2027:

| Prompt | Time | Prompt speed |
|---:|---:|---:|
| 6K tokens | 0.52 s | 11,400 tok/s |
| 24K tokens | 1.71 s | 13,400 tok/s |

- Version 0.3.8 with [#534](https://github.com/Oceania2018/velox-inferer/pull/534), which copies experts from system RAM
  faster. One request at a time.
- 71% of the experts were on the GPU, the rest in system RAM. An embedding model and an OCR model were loaded too. The
  n-gram table was all in RAM (`--ple-cache-mib 0`).
- The server was warm. Two of the first requests after a start took 3.5 and 7 seconds.
- A laptop's performance mode sets the power limit. At 150 W, prompts ran about 5 to 8% slower.

### RTX 4090 24 GB

Time to first token for a prompt that is not cached (median of 20), timed at the client on 2 January 2027:

| Prompt | Time | Prompt speed |
|---:|---:|---:|
| 6K tokens | 1.20 s | 5,000 tok/s |
| 24K tokens | 3.49 s | 6,500 tok/s |

Writing speed was about 160 tok/s: four short prompts, up to 256 tokens of output each, on a warm server that had seen
them before.

- Version 0.4.0 with [#574](https://github.com/Oceania2018/velox-inferer/pull/574), which copies experts from system RAM
  ahead of their use on this card. Without it, prompts ran at about 4,100 tok/s (6K tokens) and 4,900 to 5,000 tok/s
  (24K); writing was as fast.
- One request at a time, in chunks of 4,096 tokens, the default. 4,500 expert slots: 44% of the experts were on the GPU,
  the rest in system RAM. 2 GiB n-gram cache.
- Speech, OCR, embedding and reranking models were loaded too, and another GPU service ran on the card.
- PCIe 4.0 x16, Linux, power limit 450 W. Copying experts over PCIe sets the limit here, not the GPU cores.
- The older test under [By card](#by-card) gave 0.84 s for 6K tokens. The two tests differ, so do not compare them.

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
- One request at a time, chat model only, 256 MiB of GPU memory kept free (`--vram-headroom-mib 256`). 48% of the experts
  were on the GPU, the rest in system RAM. 2 GiB n-gram cache.
- PCIe 5.0 x8, WSL 2, power limit 180 W.
- Each time is the average of two server starts, and each start gave the median of 12 prompts. The slowest 24K-token
  prompt took 3.5 s. In other runs that day, a few took about 8 seconds.

### Draft models compared

DFlash2, the default, and [DSpine2](../guide/models#draft-models) on the same 20 general prompts, up to
512 tokens of output each. RTX 5090 32 GB, version 0.3.6, 31 December 2026, with side models loaded, so
the speeds are lower than in the tables above.

| Writing speed, one request at a time | DFlash2 | DSpine2 | DSpine2 against DFlash2 |
|---|---:|---:|---:|
| Chinese prose | 241 tok/s | 237 tok/s | −2% |
| English essays | 324 tok/s | 287 tok/s | −11% |
| Code | 522 tok/s | 469 tok/s | −10% |
| Maths | 688 tok/s | 632 tok/s | −8% |
| Text to JSON and tables | 670 tok/s | 655 tok/s | −2% |
| **All 20 prompts** | **410 tok/s** | **383 tok/s** | **−7%** |
| **4 requests at once, total speed** | **679 tok/s** | **597 tok/s** | **−12%** |

Agent steps are different: on 28 December 2026, with an earlier version, DSpine2 wrote 499 tok/s against
417 in a recorded computer-use session. That was not measured again here.

## By card

Qwen4-35B-A3B, version 0.3.8, 1 January 2027. One request at a time, on servers that also had
side models loaded, so these are not the best a card can do. Compare them with each other, not with
the tables above.

| Card | Machines | First token, 6K-token prompt | Writing speed |
|---|---:|---:|---:|
| RTX 5090 32 GB | 3 | 0.17 s | 499 tok/s |
| RTX 5090 Laptop 24 GB | 1 | 0.65 s | 208 tok/s |
| RTX 4090 24 GB | 2 | 0.84 s | 179 tok/s |
| RTX 5060 Ti 16 GB | 1 | 1.04 s | 126 tok/s |

Three of these cards were measured again with later builds and other settings: see
[RTX 5090 Laptop 24 GB](#rtx-5090-laptop-24-gb), [RTX 4090 24 GB](#rtx-4090-24-gb) and
[RTX 5060 Ti 16 GB](#rtx-5060-ti-16-gb).

Writing speed is the average over eight general prompts with up to 384 tokens of output each, on a server that is
warm and has seen the prompts before. Expect less at other times:

- Prompts it had not seen were 4 to 14% slower.
- In the first minutes after a start, the RTX 5090 32 GB wrote 380 to 410 tok/s.
- Under steady load the laptop fell to about 125 tok/s for a few minutes, and one RTX 5090 32 GB to about 350.

The 24 GB and 16 GB cards keep part of the model in system RAM. The two RTX 4090 machines also run other GPU
services, so the model had less memory than it could. The RTX PRO 6000 has not been measured with this version.

## System One

Time to answer one true/false question judged by the chat model, for text that is not cached. Version 0.3.8,
1 January 2027, on the same servers as [By card](#by-card) ([what changed](../changes#_0-3-8)):

| Text length | RTX 5090 32 GB | RTX 5090 Laptop 24 GB | RTX 4090 24 GB | RTX 5060 Ti 16 GB |
|---:|---:|---:|---:|---:|
| 500 tokens | 63 ms | 134 ms | 235 ms | 254 ms |
| 1K tokens | 88 ms | 202 ms | 240 ms | 382 ms |
| 2K tokens | 153 ms | 363 ms | 320 ms | 672 ms |
| 4K tokens | 276 ms | 686 ms | 485 ms | 1,178 ms |
| 4K tokens, six questions | 324 ms | 792 ms | 746 ms | 1,471 ms |

Each number is the average of two runs on every machine, and a run is the median of 11 requests. They were timed over
the network, less the time of an empty request. Timed on the machine itself, a 4K-token text took 264 ms on an
RTX 5090 32 GB and 441 ms on an RTX 4090.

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
