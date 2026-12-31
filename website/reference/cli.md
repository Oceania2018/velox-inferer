# Command line

```
velox <command> [--option value]…
```

`velox help` prints every command and option. These are the ones most people need.

## Servers

| Command | Starts |
|---|---|
| `velox serve` | A chat model, with optional side models. [All flags](./serve) |
| `velox serve-wemm` | WeMM-Embedding only, on port 8020 |
| `velox serve-asr` | Qwen3-ASR only, on port 8080 |
| `velox serve-sam3` | SAM 3.1 only, on port 8021 |

## Your machine

| Command | Shows |
|---|---|
| `velox devices` | Your GPUs, their profiles and the branch tuned for each |
| `velox profiles` | Every card velox knows |
| `velox variant` | Which card this build is tuned for |
| `velox version` | Version, commit and latest changes |
| `velox selftest` | Whether the GPU's results match the CPU reference |
| `velox plan` | An estimate of the GPU memory a model needs |

## Try a model without a server

```bash
velox generate --artifact model.vi --prompt "The capital of France is" --max-tokens 16
velox tts --model-dir <dir> --text "Hello." --out hello.wav
```

## Weight files

| Command | Does |
|---|---|
| `velox inspect --artifact <file>` | Checks a file and lists its contents |
| `velox convert --input <file> --output <file>` | Converts between `.ninfer` and `.vi` without loss |
| `velox compose` | Combines parts of two files |
| `velox extract` | Copies parts of a file into a new one |

Importers read a published checkpoint and write a `.vi` file:

| Command | Imports |
|---|---|
| `import-hf`, `import-gguf`, `import-qwen4-gguf` | [Chat models](../guide/models#convert-a-checkpoint) |
| `import-dflash`, `import-dspine`, `import-dspine2` | Draft models |
| `import-wemm` | WeMM-Embedding |
| `import-fgclip2` | FG-CLIP 2 |
| `import-qwen3-reranker`, `import-qwen3-vl-reranker` | Rerankers |
| `import-flexglue` | FlexGlue |
| `import-sam3` | SAM 3.1 |

## Measure speed

| Command | Measures |
|---|---|
| `velox bench` | A synthetic model, without weights |
| `velox replay` | A recorded agent session against a running server |
| `velox replay-compare` | Two replay reports, to find slowdowns |

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | The command failed. The reason follows `error:` |
| 2 | The command line could not be read |
| 70 | The GPU stopped responding while serving |
