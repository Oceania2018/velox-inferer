# Performance

All numbers on this page were measured on an RTX 5090 32 GB with the `rtx-5090-32g` branch, on an
otherwise idle machine. Other cards are not listed because they have not been measured with these
versions.

## Qwen4-35B-A3B

Version 0.3.5, 30 December 2026. DFlash2 with `--draft-tau 0.3`, 4 lanes, no side models, all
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

## Qwen3.8-27B

October 2026, with DFlash2. Not measured again since. Prompts of 1K tokens, 128 tokens of output,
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
