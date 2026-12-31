# API overview

A velox server has one base URL, `http://127.0.0.1:8010` in these examples. Requests and responses
are JSON.

| Endpoint | Purpose | Needs |
|---|---|---|
| [`POST /v1/chat/completions`](./chat) | Chat, tools, image input | The chat model |
| [`POST /v1/systemone`](./systemone) | Multiple-choice, true/false and rating questions | The chat model |
| [`POST /v1/embeddings`](./embeddings) | Text and image embeddings | `--wemm-artifact` |
| [`POST /v1/audio/speech`](./speech#text-to-speech) | Text to speech | `--tts-model-dir` |
| [`POST /v1/image-match`](./vision#match-two-photos) | Matching points between photos | `--flexglue-artifact` |
| [`POST /segment_measure`](./vision#outline-an-object) | Outline of an object | `--sam3-artifact` |
| [`POST /ocr/recognize/json`](./vision#read-text-ocr) | Text in an image | `--ocr-model-dir` |
| [`/v1/slots`](./slots) | Reserve a lane for a session | The chat model |
| `GET /v1/models` | The models served here | |
| `GET /health`, `/metrics`, `/version`, `/changes` | [Operations](../guide/operations) | |

An endpoint whose model is not loaded answers 404.

## Authentication

There is none. OpenAI clients require an API key, so give them any text. See
[Security](../guide/operations#security) before you open the port to a network.

## Models

```bash
curl http://127.0.0.1:8010/v1/models
```

```json
{
  "object": "list",
  "data": [
    {"id": "qwen4-35b-a3b", "object": "model", "created": 1798748519, "owned_by": "velox-inferer"},
    {"id": "wemm-embedding-omni-0.9b", "object": "model", "created": 1798748519, "owned_by": "velox-inferer"}
  ]
}
```

The chat model's id is set with `--model-id`. Some side models are listed too. `model` is optional
in a chat request: without it the chat model answers. A name that is not served gets a 404.

## Errors

Most endpoints answer errors in OpenAI's format:

```json
{
  "error": {
    "message": "model 'gpt-x' is not served here",
    "type": "invalid_request_error",
    "code": "model_not_found",
    "param": null
  }
}
```

Two differ: System One answers `{"error": "<message>"}`, and OCR answers `{"detail": "<message>"}`.

| Status | Meaning |
|---|---|
| 400 | The request is not valid. Do not retry it unchanged |
| 404 | Unknown route or model |
| 405 | Wrong HTTP method |
| 500 | The server failed |
| 501 | This server's model cannot do that |

[Troubleshooting](../guide/troubleshooting#requests-fail) lists common causes.

When all lanes are busy, a request waits. There is no "too many requests" error, so set a timeout in
your client.

## Limits

- A request body can be up to 256 MiB.
- Images must be sent in the request, as base64. velox does not fetch remote URLs.
- PNG, JPEG, BMP, TIFF and WebP are read, and AVIF in the Docker image.
