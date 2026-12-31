# Quick start

This guide starts a Qwen4-35B-A3B server in Docker and sends it a first request.

## What you need

- An NVIDIA GPU from the [supported list](./hardware). The steps below use an RTX 5090 32 GB.
- A recent NVIDIA driver, and Docker with the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
  On Windows, use Docker Desktop with WSL 2.
- About 34 GB of free disk space for the weights, on an NVMe drive, plus room for the image.
- System RAM: see [how much RAM you need](./tuning#system-ram).

## 1. Build the image

There is no prebuilt image. Docker can build one straight from GitHub. The part after `#` is the
branch tuned for your card:

```bash
docker build -f docker/serve.Dockerfile -t velox:rtx-5090-32g \
  --build-arg BUILDKIT_CONTEXT_KEEP_GIT_DIR=1 --build-arg VELOX_GIT_REF=rtx-5090-32g \
  "https://github.com/Oceania2018/velox-inferer.git#rtx-5090-32g"
```

The two build arguments record the commit and branch in the image, so `/version` can show them. For
another card, use its branch in all three places:

| Your card | Branch |
|---|---|
| RTX 5090 (desktop, 32 GB) | `rtx-5090-32g` |
| RTX PRO 6000 Blackwell (96 GB) | `rtx-pro-6000` |
| RTX 5090 Laptop GPU (24 GB) | `rtx-5090-24g` |
| RTX 5060 Ti (16 GB) | `rtx-5060-ti` |
| RTX 4090 (24 GB) | `rtx-4090` |

## 2. Download the weights

The model is published as separate files in
[haiping/Qwen4-velox](https://huggingface.co/haiping/Qwen4-velox). With the
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) 1.0 or later:

```bash
hf download haiping/Qwen4-velox --local-dir ./models \
  --include "qwen4_35b_a3b_text_nvfp4_v1.vi" \
  --include "qwen4_35b_a3b_ngram_nf4_v1.vi*" \
  --include "qwen4_35b_a3b_vision_nvfp4_v1.vi" \
  --include "qwen4_35b_a3b_dflash2_dari_nvfp4_v2.vi"
```

| File | Size | What it is |
|---|---:|---|
| `…_text_nvfp4_v1.vi` | 21.8 GB | The language model |
| `…_ngram_nf4_v1.vi` and 5 parts | 11.7 GB | Its n-gram table. Keep all six files in one directory |
| `…_vision_nvfp4_v1.vi` | 0.26 GB | The vision tower, for image input |
| `…_dflash2_dari_nvfp4_v2.vi` | 0.22 GB | The draft model, for speculative decoding |

## 3. Start the server

```bash
docker run -d --name velox --gpus all -p 127.0.0.1:8010:8010 \
  -v "$PWD/models:/models:ro" -v velox-state:/state \
  -e VELOX_WARM_LONG=1 -e VELOX_GRAPH_REUSE=1 \
  velox:rtx-5090-32g serve \
  --artifact /models/qwen4_35b_a3b_text_nvfp4_v1.vi \
  --ple-artifact /models/qwen4_35b_a3b_ngram_nf4_v1.vi \
  --vision-artifact /models/qwen4_35b_a3b_vision_nvfp4_v1.vi \
  --draft-artifact /models/qwen4_35b_a3b_dflash2_dari_nvfp4_v2.vi \
  --model-id qwen4-35b-a3b --port 8010 \
  --max-context 65536 --max-concurrency 4 \
  --draft-tau 0.3 --host-context-mib 8192 --disk-context-mib 0 \
  --ple-profile /state/ple_profile.bin --expert-profile /state/expert_profile.bin
```

For another card, change the image tag and use its
[recommended settings](./tuning#starting-points-by-card).

::: warning No authentication
velox has no API keys and no TLS. The command above publishes the port on `127.0.0.1` only. Before
you open it to a network, read [Security](./operations#security).
:::

Loading takes a while. Follow it with `docker logs -f velox` until you see a line starting with
`listening on http://0.0.0.0:8010`.

## 4. Send a request

::: code-group

```bash [curl]
curl http://127.0.0.1:8010/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Say hello in one short sentence."}]
  }'
```

```python [Python]
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8010/v1", api_key="unused")

reply = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Say hello in one short sentence."}],
)
print(reply.choices[0].message.content)
```

```js [Node.js]
import OpenAI from 'openai'

const client = new OpenAI({ baseURL: 'http://127.0.0.1:8010/v1', apiKey: 'unused' })

const reply = await client.chat.completions.create({
  model: 'qwen4-35b-a3b',
  messages: [{ role: 'user', content: 'Say hello in one short sentence.' }],
})
console.log(reply.choices[0].message.content)
```

:::

`api_key` can be any text: the OpenAI clients require one, and velox ignores it.

## Next steps

- [Chat completions](../api/chat): streaming, tools, images and thinking
- [Side models](./side-models): add embeddings, OCR or speech to this server
- [Memory and tuning](./tuning): context length, concurrency and smaller cards
- [Troubleshooting](./troubleshooting): when something does not start
