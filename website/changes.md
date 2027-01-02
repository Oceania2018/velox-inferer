---
outline: 2
---

# Changes

What changed in each version, for people who run velox or call its API. Newest first.

To see your version, open `/version` on your server or run `velox version`. `0.3.6+69fd5f1` means
version 0.3.6, built from commit `69fd5f1`.

| Version | Date | On GitHub |
|---|---|---|
| [0.4.0](#_0-4-0) | 2027-01-02 | No tag |
| [0.3.8](#_0-3-8) | 2027-01-01 | [Release](https://github.com/Oceania2018/velox-inferer/releases/tag/v0.3.8) |
| [0.3.7](#_0-3-7) | 2027-01-01 | No tag |
| [0.3.6](#_0-3-6) | 2026-12-31 | [Release](https://github.com/Oceania2018/velox-inferer/releases/tag/v0.3.6) |
| [0.3.5](#_0-3-5) | 2026-12-30 | No tag |
| [0.3.4](#_0-3-4) | 2026-12-30 | [Tag](https://github.com/Oceania2018/velox-inferer/tree/v0.3.4) |
| [0.3.3](#_0-3-3) | 2026-12-28 | No tag |
| [0.3.2](#_0-3-2) | 2026-12-25 | No tag |
| [0.3.1](#_0-3-1) | 2026-12-24 | No tag |
| [0.3.0](#_0-3-0) | 2026-12-23 | No tag |
| [0.2.2](#_0-2-2) | 2026-12-20 | [Tag](https://github.com/Oceania2018/velox-inferer/tree/v0.2.2) |
| [0.2.1](#_0-2-1) | 2026-12-14 | [Release](https://github.com/Oceania2018/velox-inferer/releases/tag/v0.2.1) |
| [0.2.0](#_0-2-0) | 2026-12-06 | [Tag](https://github.com/Oceania2018/velox-inferer/tree/v0.2.0) |

A tagged version also has tags for the card branches, such as `v0.3.6-rtx-5090-32g`. Versions 0.2.0
and 0.2.1 have one for the RTX 5090 only. Use such a tag in place of the branch name to
[build that version](./guide/operations#update).

Speeds are from an RTX 5090 32 GB unless another card is named.

## 0.4.0

**Changed**
- One request at a time writes faster with `--draft`: 647 instead of 576 tokens per second with only the chat model
  loaded, and 461 instead of 419 with the smaller models loaded too. Four requests at once run at the same speed as
  before. Part of the gain is for the RTX 5090 32 GB only.
- New: with `VELOX_PLE_PAGE_CACHE=1`, Qwen4 uses free system RAM for its n-gram table. On an RTX 5090 32 GB, four requests
  at once wrote 914 instead of 844 tokens per second. It is off by default.

**Fixed**
- On Windows (WSL), requests no longer stop for up to a minute now and then, which happened mostly with several chats
  at once. It sets aside about 100 MB more GPU memory at start.
- `VELOX_WARM_LONG` and `VELOX_GRAPH_REUSE` are now on unless you set them to `0`. If you did not set them before, the
  server takes 20 to 35 seconds longer to start with four lanes.

**Before you update**
- Chat answers can differ from 0.3.8 in places where two words are almost equally likely. Our accuracy tests came out
  the same. System One answers do not change.

[All changes since 0.3.8](https://github.com/Oceania2018/velox-inferer/compare/v0.3.8...main)

## 0.3.8

**Changed**
- `--prefill-chunk` is now 4096 by default for mixture-of-experts models on every card. Before,
  cards under 32 GB used 2048. If you pass the option yourself, nothing changes.
- System One reads long texts faster. One question on a 4K-token text takes 441 instead of 888 ms on an RTX 4090, and
  264 instead of 442 ms on an RTX 5090. Texts of 1K tokens and less take about as long as before.

**Fixed**
- On Windows (WSL), the first requests of each kind after a start no longer pause for up to a few seconds.
- When a client disconnects, its chat request stops and frees the lane. Before, the server wrote the whole answer
  for nobody, which could hold a lane for many minutes. `velox_requests_cancelled_total` counts these requests.
- A short chat you send again with `temperature` 0 gets the same answer. Before, the second answer could differ. Chats
  under 512 tokens take 10 to 25 ms longer to the first token. Longer chats can still differ when sent again, and so
  can any chat while other requests run.

**Before you update**
- System One probabilities change once, so check any thresholds you use. In our test of 1,037 yes/no answers, 5% turned;
  the share of right ones stayed the same within the margin of error.
- Update all your servers together: with this change they agree with each other, but not with servers without it.
  Builds made from a branch before the release also call themselves 0.3.8. Compare the commit in `/version` with the
  tag, and build again if it is older.
- Keep `--prefill-chunk` at 4096 or more. With less, System One answers to longer texts can differ from your other servers;
  the server says so when it starts.

[Release notes on GitHub](https://github.com/Oceania2018/velox-inferer/releases/tag/v0.3.8) ·
[All changes from 0.3.7 to 0.3.8](https://github.com/Oceania2018/velox-inferer/compare/a1d4994...v0.3.8)

## 0.3.7

**Fixed**
- A steady stream of System One requests no longer keeps a chat request waiting. Before, chat could
  wait until the stream stopped. While both are busy, each now gets at least half of the time, so
  System One requests take longer when chat runs beside them.
- Tool calls: an integer the model writes as `[8]` arrives as `8` when your schema asks for an
  integer, and a call that misses only its closing tag is no longer returned as text.
- System One: a question you ask again with other questions beside it, or alone, is computed again. Before,
  it could return the answer from the earlier request.
- Long prompts on Windows (WSL): a prompt of more than one chunk no longer waits up to half a minute for
  its first token now and then.

**Changed**
- System One is faster again: 108 instead of 124 ms for one question with 1,000 prompt tokens. Answers do
  not change.

[All changes since 0.3.6](https://github.com/Oceania2018/velox-inferer/compare/v0.3.6...a1d4994)

## 0.3.6

**System One gives the same answers on every card.** Before, one question could get 0.32 on one
card and 0.95 on another. This covers questions judged by the chat model. Chat and the small models
can still differ between cards.

**Changed**
- SAM 3.1 moves to system RAM when it is not used, like the other side models.

**Before you update**
- System One is slower: 131 instead of 72 ms for one question with 1,000 prompt tokens.
  `VELOX_SCORE_KERNELS=tuned` brings the speed back, and the differences between cards.
- Probabilities can change, so check any thresholds you use.
- Builds made from a branch before the release also call themselves 0.3.6. Early ones are slower
  when some experts are in system RAM, and can differ slightly between cards. Compare the commit in
  `/version` with the tag, and build again if it is older.

[Release notes on GitHub](https://github.com/Oceania2018/velox-inferer/releases/tag/v0.3.6) ·
[All changes from 0.3.5 to 0.3.6](https://github.com/Oceania2018/velox-inferer/compare/b1e2142...v0.3.6)

## 0.3.5

**Fixed**
- Qwen4 could use the wrong experts for prompts longer than a few dozen tokens. See the warning
  under [0.3.4](#_0-3-4).
- A System One answer could depend on the request before it. One option went from 0.99 to 0.04 when
  the same questions were asked in another order.

**Faster**
- Four chat requests at once: 824 instead of 557 tokens per second. One request: 442 instead
  of 411.

**New**
- `--expert-ram`: when at least 90% of the experts fit on the GPU, half of them no longer need a
  copy in system RAM. This saves about 8.4 GiB and is automatic.

**Before you update**
- With side models loaded on a 32 GB card, prompts take a little longer than in 0.3.4, which
  skipped work it should have done.
- `VELOX_BATCH_ROW_COST` is replaced by `VELOX_BATCH_COST`.

[All changes from 0.3.4 to 0.3.5](https://github.com/Oceania2018/velox-inferer/compare/v0.3.4...b1e2142)

## 0.3.4

::: danger Wrong answers with side models
On a 32 GB card with side models and automatic expert slots, this version can give plausible but
wrong answers. The log then has a line with `expert slots (auto)` and `given back`. Update to 0.3.5
or later. If you cannot, set `--expert-slots 9000`.
:::

**Faster**
- Long Qwen4 prompts: a new 24K-token prompt takes 704 instead of 1,346 ms with every side model
  loaded.
- Up to four requests are checked in one pass on the RTX 5090 32 GB: 567 instead of 424 tokens per
  second.
- Moving experts between RAM and the GPU no longer holds up decoding: 425 instead of 366 tokens per
  second for one request.

**New**
- `--ple-cache-mib auto` gives the n-gram table the RAM that is left over.

**Before you update**
- `--prefill-chunk` is now 4096 by default for mixture-of-experts models on cards of 32 GB and more.
  This takes about 0.9 GB more GPU memory. Pass `2048` for the old value.
- WeMM-Embedding no longer loads its audio part, and audio input gets a 400. `--wemm-audio true`
  brings it back.
- DSpine2 needs the new weights, `qwen4_35b_a3b_dspine2_b8_nvfp4_v2.vi`. The old file is refused.
  Use `--draft-tau 0.6` with it.
- Chat answers at temperature 0 can differ slightly from 0.3.3.

[All changes from 0.3.3 to 0.3.4](https://github.com/Oceania2018/velox-inferer/compare/ab51dec...v0.3.4)

## 0.3.3

**New**
- [OCR](./api/vision#read-text-ocr) with OpenOCR v2: `--ocr-model-dir`.
- [Object outlines](./api/vision#outline-an-object) with SAM 3.1: `--sam3-artifact`.
- AVIF images, in the Docker image.

**Faster**
- Images are resized on the GPU. The first token for a 1080p screenshot comes after 155 instead of
  193 ms.
- On cards under 32 GB, experts are copied only when they are needed: 101 instead of 92 tokens per
  second on an RTX 5060 Ti.

**Before you update**
- `--dspine2-tau` and `--dspine2-solo-tau` are gone. DSpine2 uses `--draft-tau`.
- The names of embedding models are now lower case. Requests with the old spelling still work.

[All changes from 0.3.2 to 0.3.3](https://github.com/Oceania2018/velox-inferer/compare/e19153d...ab51dec)

## 0.3.2

**New**
- [Matching points between photos](./api/vision#match-two-photos) with FlexGlue, experimental:
  `--flexglue-artifact`.
- Side models that are not used lend their GPU memory to the chat model.

**Faster**
- Several image questions in one System One request: 7 questions about 8 images take about 430
  instead of 876 ms.
- The first requests after a restart, when `VELOX_KV_RESIDENT_TOKENS` is set.

**Changed**
- Speech recognition uses 0.29 GiB less GPU memory on cards up to 40 GiB. It is slightly slower:
  55 instead of 52 ms for one recording.
- Side models now start on the GPU and leave it when they are not used. Before, most of them started
  in system RAM.

**Fixed**
- On the RTX 5090, RTX 5060 Ti and RTX PRO 6000 branches, the same request could give different
  answers.

[All changes from 0.3.1 to 0.3.2](https://github.com/Oceania2018/velox-inferer/compare/372e95a...e19153d)

## 0.3.1

**New**
- FG-CLIP 2 and Qwen3-Reranker are back for System One: `--clip-artifact` and
  `--text-rerank-artifact`.
- `velox serve-wemm` runs WeMM-Embedding without a chat model.
- `--kv-resident` also works with Qwen3.8-27B.

**Before you update**
- `/v1/embeddings` is answered by WeMM-Embedding only. The model name `fg-clip2` gets a 404.
- The score of a text `prefilter` is a probability when Qwen3-Reranker is loaded, and a cosine
  otherwise. Check your `min_score`.
- With `VELOX_WEMM_VISION_FP8=1`, image vectors change slightly. Rebuild a stored index.

[All changes from 0.3.0 to 0.3.1](https://github.com/Oceania2018/velox-inferer/compare/f097f37...372e95a)

## 0.3.0

**New**
- [WeMM-Embedding](./api/embeddings) puts text, images and audio in one vector space:
  `--wemm-artifact`.
- Text `score` questions in System One can be judged by a small model, and cut first with a
  `prefilter` on the request.
- Speech recognition accepts `logit_bias`.

**Faster**
- Many `score` questions about the same text: 691 instead of 877 ms for 29 questions on an
  RTX 5060 Ti.
- Decoding short answers on the RTX 5090 Laptop, with experts in system RAM.

**Before you update**
- System One no longer accepts questions of type `rank`. Ask one `score` question per candidate.
- `--clip-artifact`, `--embed-artifact` and `--text-rerank-artifact` are removed. The first and last
  came back in 0.3.1. `--embed-artifact` did not: use `--wemm-artifact`.
- With WeMM-Embedding loaded, it judges some System One questions that do not set `judge`. See
  [Choose the judge](./api/systemone#choose-the-judge).
- Rebuild your embeddings, and set `min_score` again: the new model's values are different.

[All changes from 0.2.2 to 0.3.0](https://github.com/Oceania2018/velox-inferer/compare/v0.2.2...f097f37)

## 0.2.2

**New**
- DSpine2, a second draft model for Qwen4.
- `--kv-resident` keeps the attention memory of older tokens in system RAM, for long contexts on
  small cards.

**Faster**
- Two Qwen4 requests at once with DSpine2: 156 instead of 131 tokens per second on an RTX 5090
  Laptop.
- System One requests that share a system prompt: 250 instead of 633 ms on an RTX 5060 Ti.

**Less memory**
- Qwen4's n-gram table is read from disk through a 2 GiB cache. This saves 9.5 GB of RAM and
  makes decoding 2 to 5% slower. `--ple-cache-mib 0` keeps the whole table in RAM.
- Qwen4's attention memory is 25% smaller.
- More experts fit on 16 and 24 GB cards.

**Fixed**
- Under WSL, a request could wait up to 96 seconds for the driver to allocate memory. Most of the
  fix needs `VELOX_WARM_LONG=1`.

[All changes from 0.2.1 to 0.2.2](https://github.com/Oceania2018/velox-inferer/compare/v0.2.1...v0.2.2)

## 0.2.1

**New**
- [Text to speech](./api/speech#text-to-speech) with Qwen3-TTS: `--tts-model-dir`.
- Rerankers for System One.
- Side models leave the GPU when they are not used: `VELOX_SIDE_PARK_IDLE_S`.
- `--vision-artifact` and `--ple-artifact` load parts of a model from their own files.
- Speech recognition can be limited to a list of `languages`.

**Faster**
- A new 32K-token Qwen4 prompt takes 923 instead of 1,550 ms.
- System One on Qwen4 with many candidates: 487 instead of 2,578 ms.

**Fixed**
- System One on Qwen4 gave wrong answers while another request was being answered.
- `choice` questions with `each_image` favoured the first options.

[Release notes on GitHub](https://github.com/Oceania2018/velox-inferer/releases/tag/v0.2.1) ·
[All changes from 0.2.0 to 0.2.1](https://github.com/Oceania2018/velox-inferer/compare/v0.2.0...v0.2.1)

## 0.2.0

The first numbered version.

- Qwen4-35B-A3B, next to Qwen3.8-27B.
- `tool_choice` with `required` or a function name always gives a tool call.
- `--draft-tau` checks only the drafts that are likely to be right.
- It also has what was built before versions were numbered: System One, speech recognition,
  [reserved slots](./api/slots), the DSpine draft model for Qwen3.8-27B, and `/version`.

[The code of 0.2.0](https://github.com/Oceania2018/velox-inferer/tree/v0.2.0)
