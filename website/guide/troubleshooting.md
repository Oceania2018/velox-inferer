# Troubleshooting

Start with the log (`docker logs velox`). A server that fails to start prints a line beginning with
`error:`.

## The server does not start

**It says the build is for another architecture.**
You built the wrong branch. Run `velox devices` and build the branch it names. See
[Supported hardware](./hardware).

**It falls back to the CPU, or finds no GPU.**
Check that a container can see the GPU:

```bash
docker run --rm --gpus all --entrypoint nvidia-smi velox:rtx-5090-32g
```

If that fails, the driver or the NVIDIA Container Toolkit is not set up. If you built from source,
check that you used `--features cuda`.

**It runs out of GPU memory.**
Close other programs that use the GPU. Then lower `--max-concurrency` or `--max-context`, or
load fewer side models. See [Memory and tuning](./tuning).

**The process is killed without an error, or pinned memory cannot be allocated.**
The machine, or WSL, has too little RAM. Lower `--host-context-mib`, or give WSL more memory. See
[System RAM](./tuning#system-ram).

**It cannot open a weight file.**
Check the path inside the container, and that every `.part-000N` file is next to its main file.
`velox inspect --artifact <file>` checks a file.

**A setting seems to have no effect.**
velox ignores flags it does not know, so a typing error is not reported. Compare the spelling with
the [flag reference](../reference/serve).

## Requests fail

| Status and code | Cause | Fix |
|---|---|---|
| 400 `context_length_exceeded` | The prompt plus `max_tokens` is over `--max-context` | Shorten the prompt, lower `max_tokens`, or raise `--max-context` |
| 400, "remote image URLs are not fetched" | `image_url` is an `http` link | Send the image as a [data URL](../api/chat#images) |
| 404 `model_not_found` | `model` differs from the served name | Use an `id` from `GET /v1/models` |
| 404 `not_found` | No such route, or its side model is not loaded | See [Side models](./side-models) |
| 501 | The file's architecture is not supported | Use a [supported model](./models) |
| 503 on `/health`, or the process exits with code 70 | The GPU stopped responding | Restart the process, and the machine if it happens again |

## It is slow

**The first request is slow.** Check that `VELOX_WARM_LONG` and `VELOX_GRAPH_REUSE` are not set to `0`.

**Every request is slow on a 16 or 24 GB card.** Many experts are probably read from system RAM.
Look for `expert slots (auto)` in the log: it shows the share that is on the GPU.
[Free memory for them](./tuning#experts-gpu-or-system-ram).

**Requests with the same long prompt do not get faster.** Check `cached_tokens` in the response.
If it stays at 0, something near the start of the prompt changes each time, often a date or an id.

**Decoding is slow with a cold n-gram cache.** Put the weights on an NVMe drive, set
`--ple-profile`, and give `--ple-cache-mib` more RAM.

**Everything is slow.** Check that you built your card's branch and not `main`: the
`velox_info` line of `GET /metrics` shows it as `branch`.

## Answers look wrong

**The answer stops early.** Look at `finish_reason`. `length` means `max_tokens` was reached.

**Small details in a screenshot are missed.** Large images are scaled down to 1,280 tokens, about
1.3 megapixels. Raise `--max-vision-tokens`, or crop the image to the part that matters.

**The same request gives different answers.** Sampling is on by default. Send `"temperature": 0`,
or a fixed `seed`. Small differences can remain between different cards.

## Report a problem

Open an [issue](https://github.com/Oceania2018/velox-inferer/issues) with the output of
`GET /version`, your card, the full start command and the log. Remove prompts and other private
data first.
