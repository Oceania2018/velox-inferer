# Memory and tuning

The defaults work. Change these settings when the server does not fit, when you need longer
prompts, or when several people use it at once.

## Starting points by card

For Qwen4-35B-A3B. Add these to the [quick start command](./getting-started#_3-start-the-server) in
place of its values:

| Card | `--max-concurrency` | `--max-context` | Also set |
|---|---:|---:|---|
| RTX PRO 6000 96 GB | 4 to 8 | 131072 | |
| RTX 5090 32 GB | 4 | 65536 | |
| RTX 5090 Laptop, RTX 4090 24 GB | 2 | 65536 | |
| RTX 5060 Ti 16 GB | 1 | 49152 | `--kv-contexts 1` |

These are starting points, not limits. Other programs on the GPU, and
[side models](./side-models), leave less room.

## Requests at once

`--max-concurrency` is the number of **lanes**: requests that generate at the same time. More
requests wait in a queue.

More lanes raise total throughput but make each request slower. On a 16 GB card, a second lane made
both worse, because the lanes compete for the experts on the GPU.

## Context length

`--max-context` is the longest prompt plus answer of one request, in tokens. A longer request gets
a 400 with the code `context_length_exceeded`. If the client does not send `max_tokens`, velox
counts 4,096 for the answer (`--default-max-tokens`).

The lanes share one pool of attention memory. `--kv-format nvfp4`, the default, is the most
compact format. In a replay of 1,030 agent steps its accuracy matched `fp8`.

## Experts: GPU or system RAM

Qwen4-35B-A3B is a mixture-of-experts model. Its experts are the largest part of the weights, about
17 GB.

- When they fit on the GPU with 8 GiB to spare, all of them go there. This is the case on 32 GB
  cards.
- Otherwise they stay in system RAM, and the ones used most are copied to the GPU. velox fills the
  free GPU memory with them (`--expert-slots auto`).

`--expert-profile <file>` remembers which experts were busy, so the server is fast sooner after a
restart. Keep the file on a persistent volume.

If the experts are in system RAM and requests are slow, free GPU memory for them: fewer lanes,
`--kv-contexts 1`, or fewer side models.

## System RAM

| Used for | Size | Setting |
|---|---:|---|
| Reusing earlier prompts | 24 GiB by default, 8 GiB in the quick start | `--host-context-mib` |
| Cache of the n-gram table | 2 GiB by default, 11.7 GB for all of it | `--ple-cache-mib` |
| Experts, when they do not all fit on the GPU | up to about 18 GB | |
| Idle side models | their size on the GPU | `VELOX_SIDE_PARK_IDLE_S` |

velox pins this memory, so it cannot be swapped out. Add several GiB for the operating system. As an estimate, plan
for 32 GB of RAM with a 32 GB card and 48 GB or more with a smaller one. On Windows, WSL 2 gets only part of
the RAM unless you raise `memory` in
[`.wslconfig`](https://learn.microsoft.com/windows/wsl/wsl-config).

### The n-gram table

Qwen4's n-gram table is read from disk as needed, behind a cache in RAM. If you have RAM to spare,
this is the easiest speed-up: `--ple-cache-mib 0` keeps the whole table in RAM. On an RTX 5090 with
4 requests at once, it raised throughput from 821 to 1,000 tokens per second. `auto` uses the RAM
that is left over.

`--ple-profile <file>` fills the cache at start with the pages used most.

## Reusing prompts

When a request starts with the same tokens as an earlier one, velox resumes from there and skips
that part of the prompt. This happens automatically. To benefit from it:

- Put what never changes first: the system prompt, then the tools, then documents.
- Put what changes, such as the date or a request id, at the end.

`usage.prompt_tokens_details.cached_tokens` in each response shows how much was reused.

Two stores hold the prompts:

- System RAM: `--host-context-mib`, 24 GiB by default.
- Disk: `--disk-context-mib`, 4 GiB by default. It keeps common system prompts across restarts, in
  `--disk-context-dir`. Mount that directory in a container, or set the size to `0`. It has not
  been validated with Qwen4, so the quick start turns it off.

::: warning Prompts on disk
The disk store keeps data derived from your system prompts. Treat the directory as confidential.
:::

## Free GPU memory

velox takes the GPU memory it can use at start. To leave room for other programs, set one of these:

- `--vram-headroom-mib` (default 1024): how much stays free.
- `--vram-budget-mib`: how much of the card may be in use in total, counting every program. With
  experts in system RAM, also set `--expert-slots` to a number.

## Startup or first-request speed

The server prepares its decoding steps at start (`VELOX_WARM_LONG` and `VELOX_GRAPH_REUSE`, on by default). Startup takes
longer, 20 to 35 seconds with four lanes, and the first long request is faster: 2.0 instead of 4.3 seconds under WSL.
Under WSL this also prevents pauses of up to a minute that requests otherwise hit now and then.
