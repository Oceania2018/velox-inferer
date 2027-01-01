# DFlash2 and DSpine2 on general prompts, RTX 5090 32 GB (2026-12-31)

Qwen4-35B-A3B NVFP4, velox 0.3.6 (`69fd5f1`, `rtx-5090-32g`), WSL2. 4 lanes, NVFP4 KV, 64K context, side models
loaded, no other requests. DFlash2 v2 with `--draft-tau 0.3`, DSpine2 v2 (upstream weights of 2026-12-25) with
`--draft-tau 0.6`; everything else the same. `--expert-slots auto` put 92.0% of the experts on the GPU with DFlash2
and 95.1% with DSpine2.

`python bench.py http://127.0.0.1:8010 <label> <out.json>` sends 20 prompts (5 kinds, 4 each, up to 512 tokens,
temperature 0, no thinking) one at a time, then twice with 4 at once. `*.jsonl` has one line per request, without the
generated text. Speeds are output tokens over decode time; total speed is all output tokens over wall time.

One server start per draft model. Two earlier starts each gave 395 / 398 tok/s (DFlash2) and 374 / 376 (DSpine2) one
at a time. Their runs with 4 at once are not used: the client lost 2 s per connection.
