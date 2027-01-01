# Performance

How fast velox answers on real cards, timed on single machines. The detailed tables are for the
RTX 5090 32 GB; [By card](#by-card) compares it with smaller cards.

## Qwen4-35B-A3B

RTX 5090 32 GB, version 0.3.5, 30 December 2026. An otherwise idle machine, DFlash2 with `--draft-tau 0.3`, 4 lanes, no side models, all
experts on the GPU. One run, timed at the client.

**Time to first token** for a prompt that is not cached (median):

| Prompt | Time | Prompt speed |
|---:|---:|---:|
| 6K tokens | 194 ms | 31,000 tok/s |
| 24K tokens | 639 ms | 37,600 tok/s |

**General prompts**, up to 512 tokens of output:

| n-gram table | Requests at once | Time per request | Total speed |
|---|---:|---:|---:|
| 2 GiB cache (default) | 1 | 0.83 s | 442 tok/s |
| 2 GiB cache (default) | 4 | 1.64 s | 824 tok/s |
| All in RAM (`--ple-cache-mib 0`) | 1 | 0.76 s | 460 tok/s |
| All in RAM (`--ple-cache-mib 0`) | 4 | 1.35 s | 1,005 tok/s |

**Agent steps** with a screenshot, about 17K prompt tokens of which 92% are reused, answered with a
short tool call:

| Requests at once | Time per step | 24 steps |
|---:|---:|---:|
| 1 | 206 ms | 6.4 s |
| 2 | 326 ms | 5.0 s |
| 4 | 580 ms | 5.8 s |

"Total speed" adds up the output of all requests. Side models take GPU memory and make the chat
model slower.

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

Qwen4-35B-A3B, version 0.3.6, 31 December 2026. One request at a time, on servers that also had
side models loaded, so these are not the best a card can do. Compare them with each other, not with
the tables above.

| Card | First token, 6K-token prompt | Writing speed |
|---|---:|---:|
| RTX 5090 32 GB | 0.17 s | 510 tok/s |
| RTX 5090 Laptop 24 GB | 0.68 s | 190 tok/s |
| RTX 4090 24 GB | 0.89 s | 169 tok/s |
| RTX 5060 Ti 16 GB | 0.92 s | 107 tok/s |

Writing speed is the average over eight general prompts with up to 384 tokens of output each. The
24 GB and 16 GB cards keep part of the model in system RAM. The RTX 4090 numbers are the average of
two machines that also run other GPU services, so it had less memory for the model than it could.
The RTX PRO 6000 has not been measured with this version.

## System One

Time to answer one true/false question judged by the chat model, for text that is not cached. Median of 11
requests, without network time.

**Version 0.3.8**, 1 January 2027, with long texts read in larger steps ([what changed](../changes#_0-3-8)):

| Text length | RTX 5090 32 GB | RTX 4090 24 GB |
|---:|---:|---:|
| 500 tokens | 68 ms | 213 ms |
| 1K tokens | 100 ms | 240 ms |
| 2K tokens | 180 ms | 307 ms |
| 4K tokens | 341 ms | 534 ms |

The RTX 5090 ran the chat model alone, with all of it on the GPU; its numbers are the average of two runs. The
RTX 4090 ran its usual settings, with side models and with part of the chat model in system RAM. Six questions
on the same 4K-token text took 384 ms on the RTX 5090 and 823 ms on the RTX 4090.

**Version 0.3.6**, 31 December 2026, for cards not measured since. Same servers as [By card](#by-card):

| Text length | RTX 5090 Laptop 24 GB | RTX 5060 Ti 16 GB |
|---:|---:|---:|
| 500 tokens | 203 ms | 350 ms |
| 1K tokens | 295 ms | 498 ms |
| 2K tokens | 525 ms | 1,049 ms |
| 4K tokens | 1,161 ms | 2,297 ms |

**Same answers on every card tested.** With 0.3.8, 128 answers came out identical on an RTX 5090 and an
RTX 4090, with no difference in any probability. With 0.3.6, a set of 98 did on all four of these cards. System One
uses kernels that all builds share to get this, which is slower than chat on the same prompt.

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
