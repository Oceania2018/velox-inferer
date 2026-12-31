# Embeddings

`POST /v1/embeddings` turns text and images into vectors in one shared space, so you can search
images with text. It needs [WeMM-Embedding](../guide/side-models#add-embeddings).

```bash
curl http://127.0.0.1:8010/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model": "wemm-embedding-omni-0.9b", "input": ["a dripping tap", "a broken window"]}'
```

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.0312, -0.0127, "…"]},
    {"object": "embedding", "index": 1, "embedding": [0.0085, 0.0441, "…"]}
  ],
  "model": "wemm-embedding-omni-0.9b",
  "usage": {"prompt_tokens": 16, "total_tokens": 16}
}
```

Vectors have length 1, so their dot product is the cosine similarity.

## Parameters

| Field | Default | Notes |
|---|---|---|
| `input` | required | A text, an image, or an array of up to 256 of them |
| `model` | the embedding model | |
| `dimensions` | 768 | Up to 1024. Shorter vectors are renormalized |
| `encoding_format` | `float` | `base64` gives little-endian 32-bit floats |
| `instruction` | none | The task, placed before every item. Up to 4,000 bytes |
| `max_image_tokens` | 64 | 64 up to the server's limit, 1,024. More tokens show more detail and take longer |
| `truncate` | `false` | `true` cuts a text that is too long instead of refusing it |

Use the same `model`, `dimensions` and `max_image_tokens` for everything in one
index.

## Images

```json
{
  "model": "wemm-embedding-omni-0.9b",
  "input": [
    "a dripping tap",
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,…"}}
  ]
}
```

A request can hold up to 64 images of up to 20 MiB each. Remote URLs are not fetched.

## Instructions

An instruction can improve search. Give it for the queries, and embed the documents without one:

```json
{
  "input": "tap keeps dripping",
  "instruction": "Given a repair request, find past requests with the same problem"
}
```
