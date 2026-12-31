# Side models

`velox serve` can load small models next to the chat model. They share its process, port and GPU
memory. None is loaded unless you pass its flag.

| Model | What it adds | Flag | Weights |
|---|---|---|---|
| WeMM-Embedding | [Text and image embeddings](../api/embeddings) | `--wemm-artifact` | [haiping/embedding](https://huggingface.co/haiping/embedding) |
| OpenOCR v2 | [Text in images](../api/vision#read-text-ocr) | `--ocr-model-dir` | [Yesianrohn/OpenOCRv2](https://huggingface.co/Yesianrohn/OpenOCRv2) |
| SAM 3.1 | [Outline of an object](../api/vision#outline-an-object) | `--sam3-artifact` | `auto` downloads it |
| FlexGlue | [Matching points between photos](../api/vision#match-two-photos) | `--flexglue-artifact` | [haiping/FlexGlue-velox](https://huggingface.co/haiping/FlexGlue-velox) |
| Qwen3-ASR | [Speech to text](../api/speech#speech-to-text) | `--asr-gguf`, `--asr-mmproj`, `--asr-tokenizer` | [see below](#speech-recognition) |
| Qwen3-TTS | [Text to speech](../api/speech#text-to-speech) | `--tts-model-dir` | [see below](#speech-synthesis) |
| FG-CLIP 2 | Ranks images before [System One](../api/systemone) judges them | `--clip-artifact` | [haiping/FG-CLIP2-Base-velox](https://huggingface.co/haiping/FG-CLIP2-Base-velox) |
| Qwen3-Reranker | Fast judge for text questions in System One | `--text-rerank-artifact` | [haiping/Qwen3-Reranker](https://huggingface.co/haiping/Qwen3-Reranker) |
| Qwen3-VL-Reranker | Fast judge for image questions in System One | `--rerank-artifact` | Convert with `velox import-qwen3-vl-reranker` |

## GPU memory

Weights on an RTX 5090, where measured:

| Model | Memory |
|---|---:|
| WeMM-Embedding | 0.61 GB, or 0.83 GB with audio |
| Qwen3-Reranker | 0.53 GB |
| SAM 3.1 | 0.3 GB, plus 0.43 GB during a request |
| FG-CLIP 2 | 0.19 GB |
| OpenOCR v2 | 0.08 GB, plus up to 0.35 GB per page |

After 15 minutes without a request, most side models move to system RAM and the chat model uses the
room. The next request brings the model back. Change the time with `VELOX_SIDE_PARK_IDLE_S`, in
seconds; `0` keeps them on the GPU.

## Add embeddings

```bash
hf download haiping/embedding wemm-embedding-omni-0.9b-fp8lang.vi --local-dir ./models
```

Then add to the `serve` command:

```bash
--wemm-artifact /models/wemm-embedding-omni-0.9b-fp8lang.vi \
--wemm-model-id wemm-embedding-omni-0.9b
```

If you also use [System One](../api/systemone#choose-the-judge), set `VELOX_SYSTEMONE_JUDGE=chat`.
Otherwise the embedding model answers some of its questions.

Audio input needs `--wemm-audio true`. It is off because audio embeddings match poorly.

## Add OCR

```bash
hf download Yesianrohn/OpenOCRv2 --include "det/*" --include "rec_ctc/*" \
  --local-dir ./models/openocr-v2
```

```bash
--ocr-model-dir /models/openocr-v2
```

## Add segmentation

```bash
--sam3-artifact auto
```

`auto` downloads the file on first start into `VELOX_CACHE_DIR` (default `~/.cache/velox`). In a
container, set that variable to a mounted directory such as `/state`, or every new container
downloads it again.

## Speech recognition

The two GGUF files are used as they are:

```bash
hf download ggml-org/Qwen3-ASR-1.7B-GGUF --local-dir ./models/asr \
  --include "Qwen3-ASR-1.7B-Q8_0.gguf" --include "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf"
hf download haiping/Qwen3-ASR-1.7B-velox qwen3-asr-tokenizer.json --local-dir ./models/asr
```

```bash
--asr-gguf /models/asr/Qwen3-ASR-1.7B-Q8_0.gguf \
--asr-mmproj /models/asr/mmproj-Qwen3-ASR-1.7B-Q8_0.gguf \
--asr-tokenizer /models/asr/qwen3-asr-tokenizer.json
```

## Speech synthesis

The checkpoint is used as it is, with the tokenizer from the speech recognition step:

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --local-dir ./models/Qwen3-TTS-12Hz-0.6B-CustomVoice
```

```bash
--tts-model-dir /models/Qwen3-TTS-12Hz-0.6B-CustomVoice \
--tts-tokenizer /models/asr/qwen3-asr-tokenizer.json
```

## Run a small model on its own

Three of them can run without a chat model:

```bash
velox serve-wemm --artifact <file.vi> --port 8020
velox serve-asr  --gguf <file> --mmproj <file> --tokenizer <file> --port 8080
velox serve-sam3 --artifact auto --port 8021
```

On the same GPU, a separate process needs more memory than loading the model beside the chat model.
