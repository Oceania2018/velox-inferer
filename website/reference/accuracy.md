# Accuracy

How well Qwen4-35B-A3B answers when velox serves it with the default weights: NVFP4 experts, most other
matrices in FP8, and the n-gram table in NF4.

RTX 5090 32 GB, version 0.3.6, 31 December 2026, with `--kv-format nvfp4`, a 64K context and the DFlash2
draft model. The scores come from one answer per question.

## Reasoning

| Test | Questions | velox | 95% margin | Unquantized (BF16) | NVIDIA NVFP4 |
|---|---:|---:|---:|---:|---:|
| GPQA Diamond | 198 (all) | 86.4% | ±4.8 | 86.5% | 86.7% |
| MMMU-Pro | 200 of 1,730, random | 75.5% | ±6.0 | 73.7% | 73.4% |
| IFBench, strict | 300 (all) | 46.3% | ±5.6 | 51.9%* | 52.6%* |
| IFBench, loose | 300 (all) | 56.3% | ±5.6 | 51.9%* | 52.6%* |

\* NVIDIA gives one IFBench score and does not say whether it is strict or loose, so both rows show it. Loose
scoring also accepts an answer after small clean-ups, such as removing its first or last line.

The last two columns are the scores NVIDIA publishes for
[its own quantized model](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4). They were measured with other
software and prompts, so compare them loosely. On GPQA Diamond and MMMU-Pro the velox scores are
within the margin of both: these tests show no large loss from quantization, and cannot show a small one. IFBench
is less clear, because the scoring may differ.

We asked the last 100 IFBench questions a second time. They scored 24 strict and 30 loose, against 30 and 38 the
first time. The table uses the first run.

Sampling follows NVIDIA's: temperature 1.0, top-p 0.95, top-k 20, `xhigh` reasoning effort. An answer could use up to 60,000
tokens here, against 131,072 in NVIDIA's runs. Answers cut off at that limit count as wrong: 6 in
GPQA Diamond, 2 in MMMU-Pro and 10 in IFBench.

## Writing code

The 175 newest problems of LiveCodeBench v6, from contests held between January and April 2025. An answer counts
only if it passes every test of the official checker.

| Difficulty | Problems | Solved | Score |
|---|---:|---:|---:|
| Easy | 43 | 40 | 93.0% |
| Medium | 52 | 43 | 82.7% |
| Hard | 80 | 33 | 41.2% |
| All | 175 | 116 | 66.3% ±7.0 |

Sampling is the same as above. In 38 of the 175 problems the model was still reasoning when it reached 60,000 tokens and
had written no code. These count as wrong, so a longer context could score higher; that was not tested.

## Computer use

The model gets one screenshot and one instruction, and answers with a point to click. A click inside the
target counts as correct. Thinking is off and the temperature is 0.

| Test | Samples | All | Text targets | Icon targets |
|---|---:|---:|---:|---:|
| ScreenSpot-v2 | 1,272 | 95.8% | 98.1% | 92.8% |
| ScreenSpot-Pro | 1,581 | 50.0% | 64.1% | 27.3% |

ScreenSpot-Pro uses large screenshots of professional software. By default velox scales an image down to
1,280 vision tokens, about 1.3 megapixels, which makes its small icons hard to see. A higher
[`--max-vision-tokens`](./serve) was not tested. For small targets, crop the image to the part that matters.

These tests cover single clicks, not whole tasks. The prompt is
[ours](https://github.com/Oceania2018/velox-inferer/blob/main/bench/2026-11-01-rtx5090-32g-public/harness/screenspot_eval.py),
so the scores are not comparable with public leaderboards.
