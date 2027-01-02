# Environment variables

You rarely need these. Flags cover normal use, and velox has more variables for its developers that
can change without notice.

| Variable | Default | Meaning |
|---|---|---|
| `VELOX_WARM_LONG` | on | Prepares decoding at start, so the first long request is faster and, on Windows (WSL), requests do not pause now and then. Startup takes longer: 20 to 35 seconds with four lanes. `0` turns it off |
| `VELOX_GRAPH_REUSE` | on | Reuses that work for later requests. `0` turns it off |
| `VELOX_PLE_PAGE_CACHE` | off | `1`: Qwen4 also keeps its n-gram table in system RAM that is free, up to 12 GB, which the system takes back when needed. Writes faster when `--ple-cache-mib` does not hold the whole table. Linux only |
| `VELOX_CACHE_DIR` | `~/.cache/velox` | Where `--sam3-artifact auto` downloads to |
| `VELOX_SIDE_PARK_IDLE_S` | 900 | Seconds without a request before a side model leaves the GPU. 0: never |
| `VELOX_QWEN4_EXPERTS` | automatic | `device` or `host` decides where Qwen4's experts go: the GPU or system RAM |
| `VELOX_PROFILE` | detected | Same as `--profile` |
| `VELOX_DEBUG_PREFIX` | off | `1` logs more about each request, including prompt reuse and timings |

## System One

| Variable | Default | Meaning |
|---|---|---|
| `VELOX_SYSTEMONE_JUDGE` | `rerank` | `chat` or `rerank`: who judges when a question [does not set `judge`](../api/systemone#choose-the-judge). `rerank` has an effect only with a side model that can judge |
| `VELOX_TEXT_JUDGE` | chat model | `rerank`: use the text reranker for text `score` questions that do not set `judge` |
| `VELOX_RERANK_FALLBACK` | chat model | `error`: refuse a question that asks for a reranker when none is loaded |
| `VELOX_SCORE_KERNELS` | shared | `tuned` is faster, but answers can then differ between cards |
