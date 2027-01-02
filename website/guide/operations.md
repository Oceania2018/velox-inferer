# Operations

## Security

velox has **no authentication, no TLS and no rate limits**. It also listens on all interfaces
unless you pass `--host 127.0.0.1`. Anyone who can reach the port can use the models and see the
server's version, settings and metrics.

- Keep the port on the local machine or a private network. With Docker, publish it as
  `-p 127.0.0.1:8010:8010`.
- To serve other users, put a reverse proxy in front that terminates TLS and checks credentials.
- Forward only the `/v1/…` routes you need. Do not expose `/metrics`, `/version` or `/changes`
  publicly.
- Requests can be up to 256 MiB. Set a lower limit in the proxy.
- velox does not fetch remote image URLs, so a request cannot make it call other hosts.

## Health

```bash
curl http://127.0.0.1:8010/health
```

| Status | Meaning | What to do |
|---|---|---|
| 200 `{"status": "ok"}` | The server is up | |
| 503 `{"status": "device_lost", …}` | The GPU stopped responding | The process exits with code 70 so that it can be restarted. Use a restart policy, as [below](#docker-compose) |
| No answer | Still loading, or stopped | Check the log |

The server opens its port only after the models have loaded, so `/health` also works as a readiness
check. Allow several minutes for the first start.

## Metrics

`GET /metrics` returns Prometheus text. The most useful series:

| Metric | Meaning |
|---|---|
| `velox_lanes_busy`, `velox_max_concurrency` | Requests running, and the most that can |
| `velox_queue_depth` | Requests waiting for a lane |
| `velox_time_to_first_token_seconds` | Histogram, from receiving the request to its first token |
| `velox_request_duration_seconds` | Histogram, whole requests |
| `velox_request_queue_seconds` | Histogram, time spent waiting |
| `velox_requests_total`, `velox_request_errors_total` | Requests and failures |
| `velox_kernel_scratch_allocations_total` | Times a request waited for GPU working memory. Expect 0 |
| `velox_requests_cancelled_total` | Chat requests stopped because the client disconnected |
| `velox_prompt_tokens_total`, `velox_prompt_tokens_cached_total` | Prompt tokens, and how many were reused |
| `velox_device_memory_used_bytes`, `velox_device_memory_total_bytes` | GPU memory |

```yaml
# prometheus.yml
scrape_configs:
  - job_name: velox
    static_configs:
      - targets: ["127.0.0.1:8010"]
```

A `velox_queue_depth` that stays above zero means requests arrive faster than they finish.

## Loaded models

`GET /v1/models/status` shows each model in the process and where its weights are:

| Field | Meaning |
|---|---|
| `state`, `since_ms` | `device` (on the GPU) or `system_ram` (unloaded), and since when |
| `device_bytes`, `host_bytes` | Weights on the GPU, and those only in system RAM |
| `running`, `last_used_ms` | Requests at work, and when the last one was. For the chat model, see `lanes` |
| `events` | `loaded`, `unloaded` and `reloaded`, with memory in use `before` and `after` |

Events are kept for 24 hours, in memory only. `before` and `after` cover the whole GPU and the whole
machine. `after` is `null` until it is measured, usually within a second. GPU memory may not drop after
an unload, because the chat model borrows what a side model frees.

## Version

```bash
curl http://127.0.0.1:8010/version    # or: velox version
```

The answer has the version, the commit, the branch and the latest changes. `GET /changes` returns
the full change log of the build. Include the version when you report a problem.

## Update

1. Read [Changes](../changes) from your version to the new one, in particular "Before you update".
2. Tag the image you run now, so that you can go back:
   `docker tag velox:rtx-5090-32g velox:previous`
3. Build again with the same command as in the [quick start](./getting-started#_1-build-the-image).
4. Replace the container: `docker rm -f velox`, then run the start command again.

A branch moves as work is merged. To build the same version every time, put a commit of that
branch or a tag such as `v0.3.8-rtx-5090-32g` after the `#` instead of the branch name.

Before switching a machine that people depend on, compare the new build with the old one on your
own requests.

## Docker Compose

```yaml
services:
  velox:
    image: velox:rtx-5090-32g
    restart: unless-stopped
    init: true
    ports: ["127.0.0.1:8010:8010"]
    environment:
      VELOX_WARM_LONG: "1"
      VELOX_GRAPH_REUSE: "1"
    volumes:
      - ./models:/models:ro
      - velox-state:/state
    command:
      - serve
      - --artifact=/models/qwen4_35b_a3b_text_nvfp4_v1.vi
      - --ple-artifact=/models/qwen4_35b_a3b_ngram_nf4_v1.vi
      - --vision-artifact=/models/qwen4_35b_a3b_vision_nvfp4_v1.vi
      - --draft-artifact=/models/qwen4_35b_a3b_dflash2_dari_nvfp4_v2.vi
      - --model-id=qwen4-35b-a3b
      - --max-context=65536
      - --max-concurrency=4
      - --draft-tau=0.3
      - --host-context-mib=8192
      - --disk-context-mib=0
      - --ple-profile=/state/ple_profile.bin
      - --expert-profile=/state/expert_profile.bin
    healthcheck:
      test: ["CMD", "curl", "-fsS", "http://127.0.0.1:8010/health"]
      interval: 30s
      timeout: 10s
      retries: 5
      start_period: 300s
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

volumes:
  velox-state:
```
