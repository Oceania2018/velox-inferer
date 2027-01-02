---
layout: home
title: velox-inferer
titleTemplate: Fast model inference on one GPU
hero:
  name: velox-inferer
  text: Fast model inference on one GPU
  tagline: Serve Qwen chat, vision, speech and embedding models from a single process, behind an OpenAI-compatible API.
  image:
    src: /logo.svg
    alt: velox-inferer logo
  actions:
    - theme: brand
      text: Quick start
      link: /guide/getting-started
    - theme: alt
      text: API overview
      link: /api/overview
    - theme: alt
      text: GitHub
      link: https://github.com/Oceania2018/velox-inferer
features:
  - title: OpenAI-compatible
    details: Point an existing OpenAI client at your server. Streaming, tool calls and image input work.
    link: /api/chat
  - title: Tuned for your card
    details: Separate builds for the RTX 5090, 5090 Laptop, 4090, 5060 Ti and PRO 6000, each with its own kernels.
    link: /guide/hardware
  - title: Larger than your VRAM
    details: On 16 and 24 GB cards the mixture-of-experts weights stay in system RAM and the busiest ones move to the GPU.
    link: /guide/tuning
  - title: Speculative decoding
    details: A small draft model proposes tokens and the chat model checks several of them in one step.
    link: /guide/models
  - title: Decisions with probabilities
    details: Ask multiple-choice, true/false and rating questions and read the model's probability for each answer.
    link: /api/systemone
  - title: One process, many models
    details: Add embeddings, OCR, speech recognition, speech synthesis or segmentation on the same port.
    link: /guide/side-models
---

## Speed at a glance

Qwen4-35B-A3B on one RTX 5090 32 GB, with only the chat model and its draft model loaded:

| Test | Result |
|---|---:|
| First token for a new 6K-token prompt | 189 ms |
| Output speed, one request | 508 tok/s |
| Output speed, four requests together | 844 tok/s |
| Agent step with a screenshot, 92% of the prompt reused | 198 ms |

How these were measured, and other cards: [Performance](/reference/performance).

## Accuracy at a glance

The same model and card, on public tests:

| Test | What it measures | velox | Unquantized model |
|---|---|---:|---:|
| GPQA Diamond | Graduate-level science questions | 86.4% | 86.5% |
| MMMU-Pro, 200 questions | Questions about images | 75.5% | 73.7% |
| IFBench, strict | Following precise instructions | 46.3% | 51.9%* |
| LiveCodeBench v6, newest 175 | Writing code for contest problems | 66.3% | – |
| ScreenSpot-v2 | Computer use: clicking the right spot | 95.8% | – |
| ScreenSpot-Pro | Computer use: small targets in professional apps | 50.0% | – |

The unquantized scores are [NVIDIA's](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local). Differences of a few
points are within the margin of error. \* NVIDIA does not say whether its IFBench score is strict or loose; the
loose velox score is 56.3%. Margins, settings and limits: [Accuracy](/reference/accuracy).
