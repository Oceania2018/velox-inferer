# Speech

## Speech to text

Speech recognition uses the chat endpoint with an audio part. It needs
[Qwen3-ASR](../guide/side-models#speech-recognition).

```python
import base64

with open("call.wav", "rb") as f:
    data = base64.b64encode(f.read()).decode()

reply = client.chat.completions.create(
    model="qwen3-asr-1.7b",
    messages=[{
        "role": "user",
        "content": [{"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}],
    }],
)
print(reply.choices[0].message.content)
# language English<asr_text>The kitchen tap has been dripping since Monday.
```

The transcript follows `<asr_text>`; the text before it names the language. To get the transcript:

```python
text = reply.choices[0].message.content.split("<asr_text>", 1)[-1]
```

The audio must be a 16-bit PCM WAV file. Any sample rate works, and stereo is mixed to mono.
Convert other formats first, for example with `ffmpeg -i in.mp3 -c:a pcm_s16le out.wav`.

| Goal | How |
|---|---|
| Help with names and terms | Put them in a `system` message |
| Set the language | End `messages` with an assistant message: `language English<asr_text>` |
| Limit the languages | `"languages": ["English", "Spanish"]` |
| Put urgent requests first | `"priority"`: 0 is the most urgent and the default |

Streaming is not supported here: the transcript arrives when it is complete.

## Text to speech

`POST /v1/audio/speech` follows OpenAI's API. It needs
[Qwen3-TTS](../guide/side-models#speech-synthesis).

```bash
curl http://127.0.0.1:8010/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3-tts-0.6b", "input": "Your appointment is on Monday.", "voice": "ryan", "language": "english"}' \
  -o speech.wav
```

| Field | Default | Notes |
|---|---|---|
| `input` | required | Up to 2,000 characters |
| `voice` | `vivian` | An unknown name gets a 400 that lists the voices |
| `language` | `auto` | An unknown name gets a 400 that lists the languages |
| `response_format` | `wav` | `wav`, or `pcm`: 16-bit, 24 kHz, mono. MP3 is not supported |
| `temperature` | 0.9 | |
| `seed` | from the clock | The same seed gives the same audio |

OpenAI clients ask for MP3 by default, so set `response_format` to `wav` when you use one.

### Streaming

| Field | Response |
|---|---|
| `"stream_format": "audio"` or `"stream": true` | Audio bytes while they are made |
| `"stream_format": "sse"` | Events `speech.audio.delta` with base64 PCM in `audio`, then `speech.audio.done` |

On an RTX 5090 the first audio arrives after about 0.1 seconds. Requests are handled one at a time.
