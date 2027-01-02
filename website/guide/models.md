# Models and weights

velox reads its own `.vi` files, and `.ninfer` files. It does not load Hugging Face or GGUF
checkpoints directly: download a converted file, or [convert one](#convert-a-checkpoint).

## Chat models

| Model | Weights | Notes |
|---|---|---|
| Qwen4-35B-A3B | [haiping/Qwen4-velox](https://huggingface.co/haiping/Qwen4-velox) | Recommended. A mixture-of-experts model, so its experts can stay in system RAM on smaller cards |
| Qwen3.8-27B | [haiping/Qwen3.8-27B-velox](https://huggingface.co/haiping/Qwen3.8-27B-velox) | A dense model: all of its weights must fit on the GPU |

A server runs one chat model. To switch, restart it with other files.

### Files that belong together

Qwen4-35B-A3B comes in four files, each with its own flag:

| Flag | Holds | If you leave it out |
|---|---|---|
| `--artifact` | The language model | Required |
| `--ple-artifact` | The n-gram table | Required, unless the main file contains it |
| `--vision-artifact` | The vision tower | No image input, unless the main file contains it |
| `--draft-artifact` | The draft model | Slower decoding, unless the main file contains one |

A large file may be split into `name.vi`, `name.vi.part-0001` and so on. Keep the parts in the same
directory and pass only `name.vi`.

## Draft models

Speculative decoding uses a small draft model to propose tokens. The chat model checks them, and
wrong ones are dropped.

| Draft model | Use with | Settings |
|---|---|---|
| DFlash2 (default) | Qwen4-35B-A3B | `--draft-tau 0.3` |
| DSpine2 | Qwen4-35B-A3B | `--draft-artifact …_dspine2_b8_nvfp4_v2.vi --draft-tau 0.6` |
| DSpine | Qwen3.8-27B | `--drafter dspine --dflash-drafts 15 --dflash-short 15 --draft-window 4096`, without `--draft-tau` |

DFlash2 is the safe choice. On an RTX 5090 32 GB, DSpine2 was about 20% faster in a computer-use
session, but 7% slower on general prompts and 12% slower with four of them at once
([numbers](https://github.com/Oceania2018/velox-inferer/tree/main/bench/2026-12-31-rtx5090-32g-draft-models), with side models loaded). It has not been measured widely on other
cards.

`--draft-tau` makes the chat model check only the drafts that are likely to be right. It is off by
default.

## Convert a checkpoint

| Source | Command |
|---|---|
| Qwen3.5 / 3.6 Hugging Face checkpoint (BF16, FP8, NVFP4), text only | `velox import-hf --hf-dir <dir> --output model.vi` |
| Qwen3.5 / 3.8 GGUF, plus a velox file of the same model for the rest | `velox import-gguf --gguf <file> --donor <file> --output model.vi` |
| Qwen4-35B-A3B GGUF, plus the checkpoint's config and tokenizer | `velox import-qwen4-gguf --gguf <first file> --hf-dir <dir> --output model.vi` |
| `.ninfer` file | `velox convert --input model.ninfer --output model.vi` |

Converting never overwrites an existing file. Afterwards, check the result:

```bash
velox inspect --artifact model.vi
```

[Weight files](https://github.com/Oceania2018/velox-inferer/blob/main/docs/weights.md) describes
the format and what each import keeps. For importing draft and side models, see
[Command line](../reference/cli#weight-files).

## Licences

Weights keep the licence of the model they come from. Check each repository's page before you use
it, in particular SAM 3.1 (Meta's SAM License) and FlexGlue (its backbone is under the DINOv3
License).
