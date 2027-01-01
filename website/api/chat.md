# Chat completions

`POST /v1/chat/completions` follows OpenAI's API.

```bash
curl http://127.0.0.1:8010/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Say hello in one short sentence."}
    ],
    "max_tokens": 64
  }'
```

```json
{
  "id": "chatcmpl-velox-652",
  "object": "chat.completion",
  "created": 1798749821,
  "model": "qwen4-35b-a3b",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "Hello! How can I help you today?"},
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 30,
    "completion_tokens": 9,
    "total_tokens": 39,
    "prompt_tokens_details": {"cached_tokens": 0}
  },
  "timings": {"prompt_ms": 368.0, "predicted_ms": 340.3, "total_ms": 709.2}
}
```

`timings` is an addition to OpenAI's format, shortened here. It has token counts and speeds as well.

## Parameters

| Field | Default | Notes |
|---|---|---|
| `messages` | required | |
| `model` | the chat model | |
| `max_tokens`, `max_completion_tokens` | 4096 | The prompt plus this must fit in `--max-context` |
| `stream` | `false` | See [Streaming](#streaming) |
| `stream_options.include_usage` | `false` | Sends a last chunk with `usage` |
| `temperature` | 0.7, or 1.0 when thinking | 0 always takes the most likely token |
| `top_p` | 0.8, or 0.95 when thinking | |
| `top_k` | 20 | At most 20 |
| `presence_penalty` | 1.5, or 0 when thinking | Applies to generated tokens only |
| `seed` | from the clock | |
| `tools`, `tool_choice` | | See [Tools](#tools) |
| `chat_template_kwargs.enable_thinking` | `false` | See [Thinking](#thinking) |
| `slot_token` | | See [Reserved slots](./slots) |

The sampling defaults are Qwen's recommendations and differ from OpenAI's. Note the presence penalty
of 1.5: set it to 0 for text that must repeat words, such as code or JSON.

::: warning Ignored fields
`stop`, `n`, `logprobs`, `response_format` and `frequency_penalty` are **ignored without an error**.
For structured output, define a [tool](#tools) and set `tool_choice` to `required`. Validate the
arguments before you use them.
:::

## Streaming

With `"stream": true` the answer arrives as server-sent events and ends with `data: [DONE]`:

```python
stream = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Write a haiku about rain."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

Two kinds of answer are not streamed bit by bit, even with `stream` on. They arrive when they are
complete: answers with thinking on, and tool calls that are [forced](#tools).

If you disconnect, the server stops the answer within about a quarter of a second and the lane is free for
the next request. Keep the connection open until you have the whole answer: closing only your sending side
counts as disconnecting.

## Tools

```bash
curl http://127.0.0.1:8010/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }],
    "tool_choice": "required",
    "temperature": 0
  }'
```

```json
{
  "role": "assistant",
  "content": null,
  "tool_calls": [{
    "index": 0,
    "id": "call_0",
    "type": "function",
    "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
  }]
}
```

`finish_reason` is then `tool_calls`. Run the function, add the assistant message and a `tool`
message with the result, and send the conversation again.

| `tool_choice` | Effect |
|---|---|
| `auto` (default) | The model decides |
| `required` | The answer is always a tool call |
| `{"type": "function", …}` | The same as `required`. The model may still pick another tool, so offer only the one you want |

`"tool_preamble": true` is a velox addition. The model first writes a short text for the user, then
always calls a tool. A number sets the most tokens for that text; `true` means 64.

## Images

Send an image as a base64 data URL. This needs a [vision tower](../guide/models#files-that-belong-together).

```python
import base64

with open("photo.jpg", "rb") as f:
    data = base64.b64encode(f.read()).decode()

reply = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
            {"type": "text", "text": "What is in this photo?"},
        ],
    }],
)
```

One token covers 32 × 32 pixels. An image over 1,280 tokens, about 1.3 megapixels, is scaled down:
1920 × 1080 becomes 1504 × 832. Change the limit with `--max-vision-tokens`.

## Thinking

The model answers directly by default. To let it reason first:

```python
reply = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Is 3,599 prime?"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": True}},
)
print(reply.choices[0].message.reasoning_content)
print(reply.choices[0].message.content)
```

The reasoning is in `reasoning_content`, and counts toward `max_tokens`. `--enable-thinking true`
turns thinking on for every request that does not say otherwise.
