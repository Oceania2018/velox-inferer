# Qwen3-TTS (12 Hz, CustomVoice)

velox runs Qwen3-TTS-12Hz-0.6B-CustomVoice (and the 1.7B, same code) straight from the Hugging
Face checkpoint directory: `config.json`, `model.safetensors`, `speech_tokenizer/{config.json,
model.safetensors}`, plus a Qwen2 BPE `tokenizer.json` (the Qwen3-ASR one has the same vocabulary
and merges). Code: `crates/velox-models/src/qwen3_tts/`; CLI `velox tts`; in-process service
`velox serve --tts-model-dir`.

## Pipeline

1. **Text.** `text_projection(text_embedding(id))`: the 152 K x 2048 BF16 table (622 MB) stays in
   host memory and only the prompt's rows are uploaded; fc1 2048→2048 + bias, SiLU, fc2 2048→1024.
2. **Talker** (Qwen3 dense, 28 layers, hidden 1024, 16 q / 8 kv heads x 128, q/k RMS norm, rope
   1e6; its interleaved MRoPE reduces to plain RoPE for text positions). Each step emits code
   group 0 of one 80 ms frame from `codec_head` (3072 classes).
3. **Code predictor** (5 layers, same widths), run afresh per frame: prefill
   `[talker post-norm hidden, codec_embedding(code0)]`, then one row per code; `lm_head[g-1]`
   emits group g and `codec_embedding[g-1]` (predictor's) embeds it for the next step.
4. **Next talker input** = `codec_embedding(code0) + Σ predictor embeddings of codes 1..15`
   + the next trailing text row, or `tts_pad` once the text is used up.
5. **Codec decoder** (speech tokenizer, 24 kHz, 1920 samples per frame): RVQ codebooks
   (`embedding_sum / max(cluster_usage, 1e-5)`), output projections, causal conv k3,
   8-layer transformer (512 wide, sliding window 72, layer scales folded into o / down), two x2
   transposed-conv + ConvNeXt stages, then conv k7 and four SnakeBeta / transposed conv / 3
   dilated residual unit blocks (rates 8, 5, 4, 3), SnakeBeta, conv k7 → 1, clamp. Decoded in
   chunks of 300 frames with 25 frames of left context, as the reference does (streamed chunks:
   see [Streaming](#streaming)).

Everything is time-major. A causal conv is an im2col (`copy2d` per tap) and one `linear`; a
depthwise conv is a block-diagonal matrix; a transposed conv of stride s and kernel 2s is two
`linear`s (taps 0..s on row t, taps s..2s on row t-1). The decoder conv stack runs in tiles of 64
rows (50 Hz) with 32 rows of left context (its receptive field is ~20), so tiling is exact. One
new op: `snake_beta` (`x + inv_beta · sin²(alpha · x)`, alpha and inv_beta mapped at load).

## Prompt

`<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`; `te(id)` is the projected
text row, `ce(id)` the talker's codec embedding.

| rows | text part | + codec part |
|---|---|---|
| 0-2 | te(`<|im_start|>`), te(`assistant`), te(`\n`) | — |
| 3.. | te(tts_pad) | ce(think), ce(think_bos), ce(language), ce(think_eos), ce(speaker) |
| next | te(tts_bos) | ce(codec_pad) |

With `language` auto the think tags become nothink, think_bos, think_eos (one row fewer); dialect
speakers (eric, dylan) asked for Chinese or auto use their dialect's id as the language. Then:

- **non-streaming** (the default, as `generate_custom_voice`): te(text[i]) + ce(codec_pad) for
  every text token, te(tts_eos) + ce(codec_pad), te(tts_pad) + ce(codec_bos); every frame adds
  te(tts_pad).
- **streaming** (`Sampling::streaming`): te(text[0]) + ce(codec_bos); frame j adds te(text[j+1]),
  then te(tts_eos), then te(tts_pad). Greedy decoding can loop on this layout (the reference
  does too: English hit 600 frames without EOS).

## Sampling

Talker, as the checkpoint's generation config: repetition penalty 1.05 over the code-0 ids
generated so far (not the prompt), codec ids 2048-3071 suppressed except EOS 2150, EOS masked for
the first two frames, then top-k 50 at temperature 0.9. Code predictor: top-k 50 at 0.9 and no
other processor. Generation stops when code 0 is EOS (that frame is dropped).

Sampling runs on the device, so a frame never waits for the host: `repetition_penalty_ids`
(penalty once per distinct id in a device id list) and `sample_to` (Gumbel-max over the top k:
`argmax_i v_i / t − ln(−ln u_i)`, `u = counter_uniform(seed, counter, i)` from splitmix64, the
talker at counter `f·16`, predictor group g at `f·16 + g`) write each code straight into the code
buffer the next embedding reads. The host fetches code 0 asynchronously only to stop at EOS,
after queueing the frame's predictor. A seed therefore gives the same audio on every backend.
Sessions and workspaces (`TtsState`) are kept between requests.

Sampling is the model's: the official package also garbles the start of a long paragraph now and
then (4 of 12 seeds on the 58-token paragraph had a wrong first word, one dropped the first
sentence; velox: 1 of 12).

## Verification

`velox tts --dump <dir>` writes the prompt rows, the first talker logits, the frame-0 predictor
logits, codes and waveform; the reference dumps come from the unmodified `qwen-tts` 0.1.1 package
on CPU in FP32 (hooks only). With `--precision exact` (BF16 weights as stored, F32 codec, F32 KV),
greedy, on the RTX 5090:

| case | prompt rows | talker logits rel | predictor logits rel | codes | waveform rel |
|---|---|---|---|---|---|
| zh (vivian) | 23, 1.6e-8 | ≤ 5.6e-7 | ≤ 2.5e-6, argmax 15/15 | 70/70 frames identical | 5.7e-6 |
| en (ryan) | 24, 1.8e-8 | ≤ 1.1e-6 | ≤ 1.7e-6, argmax 15/15 | 61/61 frames identical | 5.2e-6 |

The codec alone on the reference codes: F32 rel 5.7e-6, BF16 rel 1.6e-2 (correlation 0.99998).

## Precision and memory

`--precision` (`--tts-precision` in serve) picks the weight formats: `q8` (the default: Q8G32
everywhere, codec included), `q8-bf16-codec`, `nvfp4`, `bf16`, `exact`, or
`<lm>:<heads>:<codec>` from f32, bf16, nvfp4, q4, q5, q6, q8 (lm = talker and predictor
matrices; heads = output heads, text projection, codec embeddings). `--kv-format`
(`--tts-kv-format`) picks the KV cache format (f32, bf16, fp8, nvfp4; default nvfp4).

Measured on the RTX 5090 (generic main build, 0.6B): device weights, talker logits error at the
first step against the FP32 reference, and Qwen3-ASR transcripts of the output (greedy zh / en
golden sentences, plus four sampled sentences zh / en / poem).

| weights | device weights | talker step-0 logits rel | ASR CER greedy zh / en | sampled sentences |
|---|---|---|---|---|
| exact (BF16 + F32 codec) | 1190 + 515 MB | 5.6e-7 | 0 / 0 | — |
| bf16 | 1190 + 274 MB | — | 0 / 0 | 4/4 intelligible |
| q8-bf16-codec (Q8G32 matrices, heads Q8) | 632 + 257 MB | 9.2e-3 | 0 / 0 | 9/9 as below |
| **q8** (Q8G32 everywhere, FP16 scale per 32) | 632 + 145 MB | 9.2e-3 | 0 / 0 | 9/9, transcripts identical to q8-bf16-codec |
| nvfp4 (weight-only) | 444 + 274 MB | 1.5e-1 | 0 / 0 | English sentence garbled; a poem ran to 27 s |

The Q8 codec alone, on the reference codes: waveform 35.6 dB from the exact one (BF16 codec
42.8 dB), and the nine sampled sentences (three seeds of a zh, an en and a poem sentence)
transcribe identically with either codec.

NVFP4 weights are not reliable for this 0.6B model: the predictor's residual-code logits move by
up to 90%. Q8 matches BF16 in every check and is the default. KV formats (with q8 weights): f32,
bf16, fp8 and nvfp4 all give CER 0 on the greedy sentences; nvfp4 (the default) stores a
talker row in 28 x 8 x 2 x 80 bytes = 36 KB against 229 KB for f32, so a 20 s utterance's
cache is ~10 MB.

Speed (single request, sampled, q8, 5090 generic build, warm): 3.6-4.0 ms per 80 ms frame
(talker step + 15 predictor steps), vocoder ~1.2 ms per frame: 5.9 s of English in 0.38 s, a
22.3 s paragraph in 1.4 s, ~15x real time. Two things got it there from 16-21 ms:

- Fused layer passes, as the ASR batch pass: one GEMV for `q | k | v` and one for `gate | up`,
  `qk_norm_rope_kv` (q/k norms, rotary from one `rope_cos_sin` table per pass, K / V into the
  cache), `swiglu`, and the residual add fused with the next norm: ~9 kernels per layer instead
  of 16 (10.6-15.5 ms per frame alone, still launch-bound).
- Each frame step (frame f's predictor and the talker step that samples code 0 of frame f + 1,
  ~650 kernels) is recorded once as a static CUDA graph and replayed: sampled ids are written to
  fixed slots of a small buffer and moved with copies, whose offsets are per-call values, as are
  `sample_to`'s seed and counter and `repetition_penalty_ids`' count. The key carries the KV
  bucket, an allocation count of the buffers it replays on, and the sampling settings (top k,
  temperatures and penalty are baked in). Frame 0 (EOS still masked) and traced runs stay eager.
  Replayed audio is identical to eager (same seed: equal samples).

## Streaming

With a callback (`velox tts --stream 1`, or a streamed request in serve) audio is decoded and
handed out while frames are still generated: after 4 frames (320 ms), 8 more, then every 16.
Each chunk is decoded by `Codec::decode_tail` with up to 300 frames of left context that only the
codec transformer runs over; the convolutional decoder (most of the cost) runs on the new frames
plus its own tile context. The transformer's 8 layers of 72-frame windows reach back ~570 frames:
at 25 frames of context the streamed audio was 17 dB from one decode of all the codes (clicks at
chunk seams), at 100 41 dB, at 300 it equals it (121 dB) for the same decode time (~620 ms per
23.6 s streamed vs ~350 ms in one piece). First audio: 90-130 ms warm.

## Serving

`velox serve ... --tts-model-dir <dir> [--tts-precision q8] [--tts-kv-format nvfp4]` (both the
defaults) loads the
model on its own engine thread before the chat engine (so `--vram-budget-mib` counts it) and
answers OpenAI `POST /v1/audio/speech`:

```json
{"model": "qwen3-tts-0.6b", "input": "你好。", "voice": "vivian", "language": "chinese",
 "response_format": "wav", "seed": 1, "temperature": 0.9}
```

`voice` is a CustomVoice speaker (default vivian), `language` a config language or auto (default),
`response_format` wav (default) or pcm (16-bit 24 kHz mono), `temperature` ≤ 0 is greedy.
Requests are synthesized one at a time. Input is capped at 2,000 characters.

Streaming, as OpenAI: `"stream_format": "audio"` (or `"stream": true`) returns the audio as a
chunked body while it is generated (`wav`: a header with maximal sizes, then 16-bit PCM; `pcm`:
PCM only); `"stream_format": "sse"` returns `text/event-stream` with
`{"type":"speech.audio.delta","audio":"<base64 PCM>"}` events and a final
`{"type":"speech.audio.done"}` (or an `error` event). A client that disconnects cancels the
synthesis.
