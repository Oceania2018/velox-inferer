---
layout: home
title: velox-inferer
titleTemplate: Fast LLM inference on one GPU
hero:
  name: velox-inferer
  text: Fast LLM inference on one GPU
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
