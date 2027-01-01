# System One (`POST /v1/systemone`)

ninfer's decision endpoint (Ollama's System One spec plus ninfer's `rank` extension), served by
`velox serve` with the same contract, so llm-inference-daemon and its callers can use either
engine. ninfer's implementation is the reference: `src/serve/systemone.cpp` (requests, prompts,
answers), `systemone_http.cpp` (HTTP) and `ProgramImpl::score_branches` (rank).

**`rank` is no longer accepted (2026-12-21)**: `"type": "rank"` is a 400. Ask one `score` question
per candidate instead; a text request's score questions can be judged by the text reranker
(`"judge": "rerank"`, see "Text score questions on the text reranker") and cut first by a
request-level `prefilter`. The rank sections below describe the code that served it and the
measurements taken then.

## The side models (2026-12-24)

Beside the chat model, any of these can be loaded:

- FG-CLIP 2 (`--clip-artifact`) orders images. The FG-CLIP sections below describe it as it runs.
- WeMM-Embedding (`--wemm-artifact`) orders texts, and images when FG-CLIP 2 is not loaded: it then
  ranks by cosine (an image at `max_num_patches / 4` tokens, at least 64), and
  `prefilter.min_score` is a cosine floor. It also answers `"judge": "rerank"` (see "WeMM as the
  rerank judge"; image questions only without FG-CLIP 2). A `retrieve` image question on its route
  is calibrated from its anchors with `VELOX_WEMM_ANCHOR_SLOPE` (default 80; see "The anchored
  route with WeMM").

- The text reranker (Qwen3-Reranker, `--text-rerank-artifact`) judges text `score` questions that
  ask for `"judge": "rerank"`, before WeMM does (see "Text score questions on the text reranker").

The text prefilter runs on the text reranker, else on WeMM; with neither, every candidate is judged and
`"judge": "rerank"` on a text question is answered by the chat model. WeMM in a process of its own
(`velox serve-wemm`) serves `/v1/embeddings` only: System One does not call it. Qwen3-Embedding is gone; where the text below says the embedding model, WeMM
embeds. The thresholds and measurements for texts were taken with the old models and have not been
refitted.

## The anchored route with WeMM

`"pipeline": {"anchor": true}` on an `each_image` `noul` question takes the coarse model + chat
model route described below whatever its `judge` says: stage 0 reads the description, WeMM orders
the images, and the chat model judges its top 2 (`retrieve`; the rest is calibrated from the better
of the two) or its top 16 (`exclude`, `reason`). `retrieve_top`, `reason_top` and
`reasoning_top_k` (the length of `pipeline.top`, default 8) apply as below. Without the field every
judge behaves as before.

It trades accuracy for judgments. Measured on COCO, 256 images, against the chat model judging the
top 16 by WeMM (60 held-out `retrieve` descriptions, many with look-alike images):

| the chat model judges | judgments | matches found | wrong among the reported | same set |
|---|---|---|---|---|
| top 16 (`"judge": "chat"`, `top_k` 16) | 16 | all (reference) | - | 60/60 |
| top 8 (`top_k` 8) | 8 | 94% | 0% | 56/60 |
| top 4 (`top_k` 4) | 4 | 76% | 0% | 46/60 |
| anchored (`anchor`, slope 80) | 2 | 74% | 20% | 37/60 |

Judging fewer images with `"judge": "chat"` is the more accurate way to spend less; use `anchor`
when the chat model's time matters more than that. WeMM's cosine separates look-alikes too weakly
for the calibration to stand in for the chat model.

## WeMM as the rerank judge

With WeMM loaded and no reranker, a question that asks for `"judge": "rerank"`, itself or by
leaving `judge` unsaid under `VELOX_SYSTEMONE_JUDGE=rerank` (also the default when unset), is
answered by WeMM alone: no stage 0, no chat model, no lane. It covers a `score` question of a
request without images (query = the state, document = the instructions) and an `each_image`
`noul` question (every image, or what a request's own `prefilter` keeps, against the description:
an explicit `prefilter.query`, else the instructions). Their answers say `"judge": "rerank"`; `"judge": "chat"`
stays on the chat model, as do the other question kinds.

The probability is `sigmoid(scale * (cosine - midpoint))`, set by
`VELOX_WEMM_TEXT_CALIBRATION` and `VELOX_WEMM_IMAGE_CALIBRATION` (`"scale,midpoint"`).
`VELOX_WEMM_TEXT_INSTRUCTION` is the instruction the state is embedded under.

An image is judged at 64 tokens unless the question sends `prefilter.max_num_patches` (4 patches a
token, so 1024 = 256 tokens; at least 64 tokens, at most `--wemm-max-image-tokens`). A prefilter
needs `top_k`: set it to the number of images to set only the budget. With an explicit
`prefilter.query` the prefilter's comparison is reused; without one the prefilter ranks by the state
and the kept images are embedded again for the instructions.
The image calibration was fitted at 64 tokens. `/v1/embeddings` likewise reads an image at
`max_image_tokens`, default 64, at most `--wemm-max-image-tokens`, and returns the first 768
values of the 1024, renormalized (`dimensions` asks for another length; System One ranks on all
1024). Held out from the fit (492 labelled work-order pairs, probability at 0.5; the chat model on the
same `score` questions in brackets):

| description | accuracy | AUC |
|---|---|---|
| all | 0.74 (0.85) | 0.69 (0.90) |
| retrieve (200) | 0.82 (0.83) | 0.78 (0.88) |
| exclude (147) | 0.62 (0.86) | 0.63 (0.96) |
| reason (145) | 0.76 (0.86) | 0.68 (0.91) |

One cosine reads topic, not logic: a description that excludes or needs reasoning is judged much
worse than by the chat model (no `reason` pair that matched reached 0.5), so ask `"judge": "chat"`
for those. The image calibration scores 0.99 on 4,000 held-out COCO caption pairs whose negative
is a random image, an easy test that says little about look-alike images.

## Contract

```
{ "model"?: "...", "state": "<text>" | {...} | [...], "images": ["<base64>" | "data:image/<type>;base64,<base64>", ...],
  "system": "...", "keep_alive": ..., "layers"?: 52..64, "questions": { "<name>": {"type": ..., "instructions": ..., ...} } }
```

`model` is optional (llama.cpp's form): without it the loaded model answers; another name is a
404. Images are base64 strings or base64 image data URLs, as llama.cpp sends them; a data URL keeps
its declared type, a bare string is typed from its first bytes. Remote URLs are a 400.

| type | criteria | assistant prefill | scored tokens | answer |
|---|---|---|---|---|
| `choice` | object, 2-26 options | `Answer:` | `" A"` .. `" Z"` | `choice`, `probabilities`, `confidence` (1 - H/ln N) |
| `noul` | optional `{true, false}` descriptions | `Answer:` | `" true" " True" " false" " False"` | `noul` = P(first two) |
| `score` | array, 2-10 levels | `Answer: (` | `"0"` .. `"9"` | expected `score`, `legend`, `probabilities`, `confidence` |
| ~~`rank`~~ (400 since 2026-12-21) | object, 1-512 candidates; `threshold` (0.5), `limit`, `scale` (2-10 levels) | `[` | after each branch `"<id>] "` (two-letter ids AA, BA, CA, .., the first letter cycling fastest so neighbours never share it): the level digits | `similarities` (expected level / (L - 1), most similar first), `ranking`, `legend`, `threshold` |

Candidate probabilities are renormalized among the scored tokens. Every question is one scoring
request: system, user (images first, then the state and question), and the assistant prefill,
rendered as a continuation of that final assistant message with thinking off
(`ChatTemplate::render_continuation`, the template's `continue_final_message`). Deploy with
ninfer's `qwen3_8.jinja` (`--chat-template`): the artifact's embedded template drops the empty
think block in this case and the model ends the turn instead of answering. A request's questions
go to the engine together (`ChatEngine::score`), which feeds their shared prefix (system, state,
images) once; see below. Response: `{"model", "answers": {name: {"type", ...}}, "usage": {"input_tokens",
"cached_input_tokens", "output_tokens", "layers"}}` (`output_tokens`: 1 per question, the candidate count for
`rank`; `layers`: decoder layers the answers were read after, see Early exit). Errors are `{"error": "<message>"}`. An empty body answers 400, which is how the daemon's
probe tells a build with the endpoint from one without (404).

## Repeatable answers

The same request gets the same probabilities whatever the server did before. An answer is read off one next-token
distribution, and the state behind it depends on the width of the pass that computed it (other kernels round
differently). So a question never resumes from state another request left: its prompt is fed from the start, and
only the questions of one request share state. `VELOX_SCORE_REUSE=1` brings the old reuse back, for comparing.
`scripts/check_systemone.py` checks a running server.

Every card gives the same answers too. The tuned kernels of the hardware branches round differently, so scoring
does not run on them: its prompts, images and windows run on the kernels every build shares
(`Backend::on_shared_kernels`), in chunks of the same size whatever the card holds. Chat keeps the tuned ones.
`VELOX_SCORE_KERNELS=tuned` puts scoring back on the card's own: faster, no longer the same across cards.
`scripts/systemone_reference.json` holds the answers every card must give; the check compares them bit for bit.
Nodes must agree on what changes the arithmetic: the weights, `--kv-format`, and a `--prefill-chunk` of at least
4,096 (the shared chunk, and the default of a mixture-of-experts model). A server with less says so at start.

Equal answers are not better ones. When a question leaves the model undecided, any change moves it: with exact
arithmetic, one more space at the end of the instructions took an answer from 0.67 to 0.95. Word a question so that
it is about something the text states. "Which order is the talk about now, at its last turns?" got 36 of 42 invented
calls right and left 5 between 0.3 and 0.7; "What does the LAST caller line bring up? If it names a problem that no
listed order covers, answer no_order, even when an order was discussed before it." got 41, and left none.

The same question in another request (with other companion questions) is another computation and can answer
differently. The small models (`judge: rerank`, the prefilter) still run on each card's own kernels.

## each_image prompt layout (extension)

`"each_image": true` asks a choice, noul or score question of every image on its own, one prompt
per image. Where the image sits in that prompt (`"each_image_layout"`, choice and score only):

- `image_first` (the choice default): the image, then the whole text, as a plain question with
  that one image (no shared prefix).
- `legacy` (the score default): state, question and options or scale, then the image, then the
  answer format (state, question and scale are a prefix every image's prompt shares).
- `question_first`: the state and the question, the image, then the options or scale and the
  answer format.

noul questions always put the image just before the answer format (their text up to it is
short). Measured on production 2026-12-05 (Qwen3.8-27B, judge chat, 256 px, 30 COCO images each,
reference = the same question asked plainly with the single image at 512 px):

| layout | choice ("Which animal is in this image?", 11 options) | score ("How appetizing does the food look?", 4 levels) |
|---|---|---|
| legacy | 23/30 | 27/30, mean abs(d score) 0.21 |
| question_first | 27/30 | 25/30, 0.28 |
| image_first | 29/30 | 25/30, 0.32 |

With the options before the image, choice answers leaned on the option order (a polar bear read
as "dog", the first option, 0.77; reordering the options flipped it). Per 16 images, uncached
prompt tokens: legacy 1,437 (choice, one request, 144 ms), image_first 2,816 (no shared prefix).

## Prefilter (extension)

`"prefilter": {...}` on a question ranks its items with a small model first and lets the chat model
judge only the best. Lossy by design, so callers opt in; the coarse model runs on the engine
worker between chat forward calls, before the request takes a lane.

- `each_image` questions (`--clip-artifact`, FG-CLIP 2): `{query?, top_k, min_score?,
  max_num_patches?}`. Images below the cut answer `{"skipped": "prefilter"}`; every image's answer
  has `coarse: {score, rank}` (score: sigmoid of the image-text logit).
- `rank` questions (`--embed-artifact`, Qwen3-Embedding): `{query?, top_k (1..512), min_score?,
  instruction?}`. With a prefilter a rank question may have up to 4096 candidates (512 without);
  the chat model still grades at most `top_k`. On a server without the embedding model more than
  512 candidates is a 400. The query (default: the state) is embedded as `Instruct: {instruction}
Query:
  {query}`, every candidate text as it is, each cut to 512 tokens; candidates are ordered by cosine
  and the `top_k` best whose cosine is at least `min_score` (in [-1, 1]) are listed in the prompt
  (with fresh ids) and graded. The answer keeps the usual fields over the graded candidates and
  adds:
  - `similarities`: the skipped candidates as `null` (not graded), after the graded ones;
    they are never in `ranking`;
  - `coarse`: every candidate, `{"score": cosine, "rank": r}` (0 = most similar);
  - `prefilter`: `{"judged", "candidates", "query_tokens", "query_truncated"}`.

  A question that keeps no candidate is not scored (`similarities` all `null`, empty `ranking`).
  `usage.output_tokens` counts graded candidates. `instruction` defaults to a generic "Given a
  description, retrieve past records about the same subject with the same kind of issue"; a
  short task statement for the domain ranks better than the question's full instructions (work
  orders: "Given a new maintenance work order, retrieve past work orders about the same item or
  system with the same kind of fault or symptom").

Without the model the question is judged whole and its answer says `"prefilter": "unavailable"`.

## Text score questions on the text reranker (extension)

A `score` question of a request without images may ask for the text reranker
(`--text-rerank-artifact`, Qwen3-Reranker) with `"judge": "rerank"` (with
`VELOX_TEXT_JUDGE=rerank`, also when it leaves `judge` unsaid; on a server without the text
reranker an explicit `"rerank"` is a 400). Every such question of a request is one pair of a
single reranker call: Instruct = `VELOX_TEXT_RERANK_INSTRUCTION` (default the generic retrieval
task), Query = the state, Document = the question's instructions. The reranker's P(yes) becomes
the answer: `score` = P x (L - 1), `probabilities` split between the two levels around it,
`confidence` = 1 - H(P) / ln 2, `"judge": "rerank"`. `usage` counts the reranker's prompt tokens
and one output token per pair. Other questions of the request go to the chat model as usual.

### Request-level `prefilter`

`"prefilter": {query?, top_k (1..64), min_score?, instruction?}` at the top of a request without
images ranks its text score questions with the text reranker (`--text-rerank-artifact`): the
query (default: the state), each question's instructions as the document, by P(yes). Without the
text reranker WeMM ranks them by cosine. The `top_k` best (score at least `min_score`: a
probability from the reranker, a cosine in [-1, 1] from WeMM) are judged (by the reranker or the
chat model); the others answer
`{"type": "score", "skipped": "prefilter"}`. Every ranked question's answer has
`coarse: {score, rank}`, and the response has `prefilter: {judged, candidates, score}` with
`score` `"probability"` (and the reranker's `model` and `tokens`) or `"cosine"` (and
`query_tokens`, `query_truncated`), or `"unavailable"` with neither model: every question is judged. A
request with images, or a `prefilter` on a single non-each_image question, is a 400.

## Reranker (extension)

With `--rerank-artifact` (Qwen3-VL-Reranker-2B, `velox import-qwen3-vl-reranker`) the server
judges two kinds of question in stages, the reranker ordering and the chat model deciding:
`rank` questions of a request without images (one pair per candidate: Instruct = the question's
`instructions`, Query = the state, Document = the candidate text) and `each_image` `noul`
questions (one pair per image: Instruct = `instructions`, Query = the state, Document = the
image). A pair's score is the reranker's P(yes) for "does the Document meet the Query and the
Instruct" (sigmoid of the yes - no logit after the official prompt, `velox_frontend::rerank`).
`choice`, `score` and plain `noul` questions, and rank questions over images, stay on the chat
model.

### Pipeline (`velox_serve::pipeline`)

Callers read the top K, so the top K must not be wrong; no stage compares a reranker score with a
threshold. The chat model understands an each_image description once, and the route follows:

0. **Understand** (each_image, unless `reasoning_top_k` is 0 or `understand` is false): a choice
   question to the chat model, one scoring pass (`retrieve` / `exclude` / `reason`, no
   generation; 36-96 ms on the RTX 5090). For `exclude` a bounded generation (24 tokens, greedy,
   thinking off; 112-134 ms) splits the description into `base` (what the photo must show, may
   be empty) and `excluded`. The description is the explicit `prefilter.query`, else the
   instructions. Results are cached by text across requests (1024, least recently used out). A
   request waits at most `VELOX_PIPELINE_UNDERSTAND_MS` (800) for it; past that the description
   counts as `reason` (the chat model verifies, always correct) and the late result still fills
   the cache. A failure also counts as `reason`.
1. **Prefilter**: below; the retrieval text is the description, an exclusion's `base`, or with
   no base `excluded`, read inverted (the images least like it; no `min_score`).
2. **Rerank**: the reranker scores every item kept; its score only orders them.
3. **Route**:
   - `retrieve` (and rank questions by default): the reranker alone. The top K are the
     reranker's top K, marked unverified: `noul` / similarity `null`, `"verified": false`.
   - `exclude`, `reason` (and rank questions with `reasoning_top_k` > 0): the chat model judges
     the ORIGINAL description (it reads negations and counts) on exactly the reranker's top K
     (`verify` x K, 1 by default) in one scoring pass. The top K are those it judges relevant
     (noul P >= 0.5; rank similarity >= the question's `threshold`), by its value with the
     reranker's order breaking ties; when some fail, fewer are returned, never backfilled or
     padded with unverified ones. Only retrieval uses `base` / `excluded`; the chat model's prompt
     is the original. A stage 0 timeout counts as `reason` and so also verifies only the top K.

Without stage 0 (`understand: false`, K > 0) the chat model verifies. On production (Qwen3.8-27B,
the 150 Flickr queries) the chat model's verification of ordinary descriptions lowered gold top-1
from 0.887 (reranker alone) to 0.767 and took 353 ms instead of 128 ms, while on negations and
counts it raised precision@8 from 0.56 to 0.95: hence the routing.

The 11.5 s stage 0 seen once in production was not the prompt: it prefilled in 97 ms, then one
2-token decode round took 11,463 ms beside another lane (the decode stalls the production log
shows elsewhere too, e.g. 4 tokens in 19.5 s). Classifying by a scoring pass avoids decode, the
exclusion split is short, and the timeout bounds what remains.

Per question, `"pipeline": {"reasoning_top_k": 0..256, "verify": <factor 1..16>, "understand":
bool}` (`k` is accepted for `reasoning_top_k`; `"verify": false` means `reasoning_top_k` 0).
K defaults to `VELOX_PIPELINE_K` (8) for each_image and 0 for rank; 0 never runs the chat model
(nor stage 0). `VELOX_PIPELINE_VERIFY` (1) and `VELOX_PIPELINE_UNDERSTAND` (on) are the other
defaults. An unverified top list is K long, or for K = 0 the question's `limit` / 8.

Answers keep the chat model's format with these additions:

- rank: verified candidates carry the chat model's similarity (most similar first), all others
  `null` (reranker order, then prefilter-skipped); `ranking` lists verified candidates at least
  `threshold`, at most K, or unverified the reranker's top K as `{"key", "rerank", "verified":
  false}`; `rerank` maps every reranked candidate to its score;
- each_image: a verified image answers the chat model's `{"type": "noul", "noul": p}` plus
  `"verified": true`, any other reranked image `{"type": "noul", "noul": null, "verified":
  false}`; both carry `rerank` (for an exclusion read inverted: 1 - the score for `excluded`);
  skipped images answer `{"skipped": "prefilter"}`; every image has `coarse` when a prefilter ran;
- both: `pipeline: {"candidates", "reranked", "verified", "k", "relevant"? (when verified),
  "stage0"?: {"class", "source": model | cache | timeout, "ms", "base"?, "excluded"?,
  "retrieval"?: base | least like excluded | description}}`, and for each_image `top`: the image
  indexes of the top K.

`usage` counts the reranker's prompt tokens and pairs and the chat model's verification as
usual (stage 0 is not counted).

The each_image limit (512 prompts per request) counts what the chat model can be asked: a
chat-judged question one prompt per image its prefilter keeps (every image without one), a
reranker-judged question its `reasoning_top_k`. The reranker's own pass is not capped (it runs in
passes of `VELOX_RERANK_ROWS` rows), so 5 questions x 256 images with the sampled cutoff pass.

`"judge"` on a question picks the judge: `"chat"` keeps the chat model (it behaves exactly as
without the reranker: no automatic prefilter, no stages), `"rerank"` (or `"reranker"`) asks for the
reranker (400 for a question it does not judge; on a server without one see "Without a reranker"
below). Without the field
the server's default applies: `VELOX_SYSTEMONE_JUDGE=chat|rerank`, unset = `rerank` when a
reranker is loaded. Deploying with `VELOX_SYSTEMONE_JUDGE=chat` keeps existing traffic on the
chat model while callers opt in per question with `"judge": "rerank"`. The reranker runs on the
engine worker between chat forward calls, before the request takes a lane; stage 0 and the
verification take one as any chat request does.

### Without a reranker: FG-CLIP and the chat model

On a server without `--rerank-artifact` (or with `VELOX_PIPELINE_IMAGES=clip27`), an each_image
`noul` question that asks for the reranker (`"judge": "rerank"`, or no `judge` under
`VELOX_SYSTEMONE_JUDGE=rerank`) takes this route when FG-CLIP 2 is loaded (without it, the chat
model judges every image as before). Rank questions asking for the reranker go to the chat model
(with the embedding prefilter when they have one), as without a reranker, unless the text reranker
is loaded (see "Text route" below).

1. Stage 0 as above (scoring-pass classification, bounded exclusion split, cache, timeout =
   `reason`). `reasoning_top_k` 0 skips it (and the chat model).
2. FG-CLIP ranks every image for the retrieval text (the description, an exclusion's base, or the
   images least like what it excludes), whatever the number of images.
3. `retrieve`: the chat model judges FG-CLIP's top `VELOX_PIPELINE_ANCHOR_TOP` (2) images with the
   original description in one scoring pass; the one with the higher P (better coarse rank on a
   tie, no averaging) is the anchor `a`. Every other image `i` gets the calibrated score
   `Q_i = sigmoid(logit(clamp(P_a, 1e-4, 1 - 1e-4)) + s * (z_i - z_a))`, `z` FG-CLIP's raw logit
   (`cos * exp(logit_scale) + logit_bias`, f32, before the sigmoid) and `s` =
   `VELOX_PIPELINE_ANCHOR_SLOPE` (1.2). Judged images answer the chat model's `{"type": "noul",
   "noul": P, "verified": true}`, the others `{"type": "noul", "noul": Q, "verified": false,
   "calibrated": true}` (Q to 4 decimals), all with their `coarse`. `pipeline.top` lists the images
   whose score is at least 0.5, by score (coarse rank breaks ties), at most K (`reasoning_top_k`,
   default 8), never padded: a description nothing matches gets an empty top. `pipeline.anchor` =
   `{"rank", "p", "slope"}`, `judged_ranks` the two ranks. Offline, on 40 COCO descriptions against
   the chat model on all 256 images (leave-one-out slope ~1.2): precision@8 0.91 / recall@8 0.88,
   against 0.88 / 0.68 for FG-CLIP's top 8 with a 0.1 display cutoff. `reasoning_top_k` 0 still
   skips stage 0 and the chat model: FG-CLIP's top K unverified, `noul` null.
4. `exclude`, `reason` (and `understand: false`): the chat model judges the ORIGINAL description on
   FG-CLIP's top `VELOX_PIPELINE_REASON_TOP` (16) images in one scoring pass. `pipeline.top` lists
   the ones it judges relevant (P >= 0.5) by P (coarse rank breaks ties), at most K, never padded.

The slope is an operator setting. How many images the chat model judges is the server's (2 and 16)
unless the question sets `pipeline.retrieve_top` / `pipeline.reason_top` (see the table below); a
request's prefilter `top_k`, `min_score` and `probe`, and `pipeline.verify`, are ignored on this route
(its prefilter `query` and `max_num_patches` are used). The sampled cutoff needs
the reranker and is not used. Answers carry `pipeline: {"mode": "clip27", "candidates",
"verified", "k", "relevant"?, "judged_ranks"?, "anchor"? (retrieve), "stage0"?, "top"}` (`judged_ranks`: the coarse
ranks of the images the chat model judged) and the prefilter's `coarse` / `prefilter` fields
as usual. The each_image limit counts 16 prompts per `exclude` / `reason` question and 2 per `retrieve`
question (none with `reasoning_top_k` 0).

### Per-question knobs (`"pipeline"` of a question)

Absent fields keep the server's defaults, so existing callers behave as before. The values used are
echoed in the answer's `pipeline`. Out of range is a 400 that names the range, and the request's cap
of 512 chat-model prompts still applies (a 400 naming it, never a silent clamp). choice and score
each_image questions keep using `prefilter.top_k`.

| field | FG-CLIP route (each_image noul) | text route (rank, `"judge": "rerank"`) |
|---|---|---|
| `retrieve_top` | FG-CLIP's top images the chat model scores as anchors when stage 0 says `retrieve`; 0..16, default `VELOX_PIPELINE_ANCHOR_TOP` (2); 0: no chat model, FG-CLIP's top K (`limit` / 8) answer unverified with only their FG-CLIP `coarse` scores (uncalibrated) | the reranker's top candidates the chat model grades when stage 0 says `retrieve`; 0..64, default `VELOX_TEXT_RETRIEVE_TOP` (32); 0: the reranker's probability, unverified |
| `reason_top` | FG-CLIP's top images the chat model judges for `exclude` / `reason`; 0..64, default `VELOX_PIPELINE_REASON_TOP` (16); 0: no chat model, so exclusions and conditions go unchecked (FG-CLIP's top K, unverified) | not used (`VELOX_TEXT_EXCLUDE_TOP` / `VELOX_TEXT_REASON_TOP`, 32) |
| `reasoning_top_k` | 0: no stage 0, no chat model; other values set the top list's length | 0: no stage 0, no chat model (the reranker alone for every class); other values change nothing |
| `understand` | false: no stage 0 (counts as `reason`) | false: no stage 0 (counts as `reason`) |

### Text route: the text reranker and the chat model

With `--text-rerank-artifact` (Qwen3-Reranker-0.6B, `velox import-qwen3-reranker`) and without
`--rerank-artifact`, a `rank` question of a request without images takes this route when it asks
for `"judge": "rerank"`. Rank questions **without** `"judge"`, and `"judge": "chat"` ones, stay
on the chat model exactly as before (their explicit `prefilter` with the embedding model
included), whatever `VELOX_SYSTEMONE_JUDGE` says, unless the operator opts the former in with
`VELOX_TEXT_JUDGE=rerank` (production sets `VELOX_SYSTEMONE_JUDGE=rerank` and has rank traffic
without `"judge"`; a test pins that their answers are byte-for-byte the chat model's).

1. **No embedding model.** The text reranker scores every candidate, up to
   `VELOX_TEXT_MAX_CANDIDATES` (1024; more is a 400). A request's own `prefilter` is ignored on
   this route (`pipeline.prefilter_ignored: true`): the embedding model only serves
   `/v1/embeddings` and the chat path. Instruct = the short generic task `DEFAULT_RANK_INSTRUCTION` ("Given a description, retrieve past
   records about the same subject with the same kind of issue"; `VELOX_TEXT_RERANK_INSTRUCTION=question`
   uses the question's own instructions, any other value that text), Query = the state, Document =
   the candidate.
2. **Stage 0**, started with the request and read after the reranker (they run side by side): one
   scoring pass of the chat model on the state (`VELOX_TEXT_STAGE0_TEXT=both`: state and
   instructions), a choice between `retrieve` (a reported problem or topic: an item and what is
   wrong with it, however detailed), `exclude` (a problem with something ruled out) and `reason`
   (a condition the record must meet beyond its item and problem: a cause, an outcome, what was
   found or replaced, a relation, a count, a date or an amount). The prompt holds class
   definitions only, no example requests. It answers `retrieve` only when P(retrieve) >=
   `VELOX_TEXT_STAGE0_RETRIEVE_MIN` (0.8), else the likelier of `exclude` / `reason` (both go to the
   chat model): a reasoning request answered by the reranker alone loses accuracy, the reverse
   costs one grading pass. Nothing is generated. Cached by text apart from the images', bounded by
   `VELOX_PIPELINE_UNDERSTAND_MS` (800 from the request's start; past it `reason`).
   `reasoning_top_k` 0 or `understand: false` skip it (`understand: false` counts as `reason`).
3. **Route**:
   - `reasoning_top_k` 0: the reranker alone; the chat model is not asked. Similarity = the
     reranker's probability, unverified.
   - The chat model grades the reranker's top N for `retrieve`: the question's
     `"pipeline": {"retrieve_top": N}` (0..64; 0: the reranker alone; outside that range a 400), else
     the server's `VELOX_TEXT_RETRIEVE_TOP` (32 since rerank19; 48 in rerank18, 24 before). It applies
     only when stage 0 says `retrieve`; the answer echoes it as `pipeline.retrieve_top`.
     `reasoning_top_k` 0 still means the reranker alone for every class (and skips stage 0); other
     `reasoning_top_k` values change nothing on this route. It also grades `VELOX_TEXT_EXCLUDE_TOP` (32) for `exclude` and
     `VELOX_TEXT_REASON_TOP` (32) for `reason`, with the original question, one yes / no
     question per candidate (`VELOX_TEXT_JUDGE_FORM=each`,
     the default): the rank question's system and state, "Question: " and its instructions (a
     prefix the 32 share, fed once), then "Candidate record: <text>" and "Does this record match
     the request, as the task above defines it?"; the similarity is P(true). They run in the
     request's one scoring batch, like each_image prompts. `VELOX_TEXT_JUDGE_FORM=rank` grades them
     with the rank question instead (one prompt, the rating scale's expected level). The judged
     are the anchors and keep the chat model's value; every other candidate scores
     `sigmoid(a * z + b)`, `z` its reranker logit (yes - no), `a` = `VELOX_TEXT_ANCHOR_SLOPE`
     (default 0.45 for `each`, 0.40 for `rank`) and `b` fitted per request on the anchors (minimum
     cross-entropy of `sigmoid(a * z_j + b)` against their values; bisection).

   `ranking` lists the candidates scoring at least the threshold, highest first (the reranker's
   order breaks ties), at most `limit`, never padded. The threshold is the question's own
   `threshold` when it sets one, else `VELOX_TEXT_THRESHOLD` (0.3; the chat path keeps 0.5), and
   the answer's `threshold` reports the one used. Entries are `{"key", "similarity",
   "verified"}`, plus `"calibrated": true` for a calibrated one. The 32, the slope and the cap are
   operator settings; `verify` and other `reasoning_top_k` values change nothing here.

Answers keep the rank format plus `rerank` (every candidate's probability) and `pipeline: {"mode":
"text27", "candidates", "reranked", "verified", "judged": [keys the chat model graded],
"relevant", "retrieve_top", "judge_form"?: each | rank, "calibrated"? (count), "fit"?: {"slope", "offset"}, "stage0"?: {"class", "source",
"ms" (from the request's start), "wait_ms" (waited after the reranker)}, "rerank_ms",
"prefilter_ignored"?}`; `timings_ms.text_rerank`. `usage` counts the reranker's tokens and pairs
and the chat model's grading.

**rerank15 options** (simulated from read-only production probes on the 332 sure blind-labelled
work-order pairs, real orders excluded; decision >= 0.3; `image-relevance/pipeline_eval/
route_v3_sim.py`; latency = reranker p50 181 ms + the measured grading time of N, HTTP; luna 0.837
overall, retrieve 0.970, exclude 0.825, reason 0.639 at 458 / 427 / 433 ms):

| option | all | retrieve | exclude | reason | est. ms retrieve / exclude |
|---|---|---|---|---|---|
| rerank14 (retrieve: reranker alone; exclude 32) | 0.780 | 0.867 | 0.693 | 0.759 | 181 / 344 |
| retrieve 24 (default), exclude 32 | 0.792 | 0.896 | 0.693 | 0.759 | 304 / 344 |
| retrieve 24, exclude 48 | 0.798 | 0.896 | 0.711 | 0.759 | 304 / 423 |
| retrieve 24, exclude 64 | 0.798 | 0.896 | 0.711 | 0.759 | 304 / 475 |
| retrieve 24, exclude 48, reranked by the wanted part | 0.807 | 0.896 | 0.728 | 0.771 | 304 / 517 |
| retrieve 24, exclude 64, reranked by the wanted part | 0.810 | 0.896 | 0.737 | 0.771 | 304 / 568 |

Grading N candidates (one request, HTTP): 16 83 ms, 24 124, 32 164, 48 243, 64 294. Retrieve 32
equals 24. Exclusions stay at 32 by default: 48 adds ~80 ms and passes luna's 427 ms as measured on
production (rerank14's exclusions took 394 ms end to end). "Wanted part": stage 0 also generating the
request without what it rules out (at most 16 tokens) for the reranker to rank by; p50 93 ms but p90
4.2 s (the decode stalls beside other lanes), so it is not used. The exclusion gap is the chat model's
own verdict, not the depth: of 52 labelled relevant exclusion pairs 35 were graded and 18 of those
got P(true) < 0.3 (luna gives 29 of the 52 >= 0.3); lower cuts lower every class's accuracy.

**Reranker instruction.** Until rerank16 the reranker read the question's own instructions (the long
work-order rubric) as its Instruct. Against the official PyTorch Qwen3-Reranker (BF16, model-card
template, the short task as Instruct) velox's route scores differed by mean |d| 0.18 / 0.24 / 0.09 on
the old / fresh / tuning label sets. On the 60 worst pairs (mean |d| 0.86) velox given the reference's
own inputs matched it (FP8 artifact mean |d| 0.033, max 0.28; BF16 artifact 0.013 / 0.10): the
instruction accounted for ~0.81 of the 0.86, FP8 ~0.02 (FP8 scores also move up to 0.09 with what
else shares the pass, BF16 0.01), the eval's state tags < 0.01. Reranker alone at 0.3 (reference scores
with the short task vs velox with the rubric): fresh 0.610 -> 0.772 (retrieve 0.728 -> 0.874, exclude
0.597 -> 0.584, reason 0.459 -> 0.824), old 0.687 -> 0.720, tuning 0.831 -> 0.831. The short task is
the default since rerank17 (also a shorter shared prefix: 500 pairs 161 -> 116 ms standalone). The
anchor slope, top N and stage-0 margin were fitted on the old scores; the route is re-evaluated with
the new ones.

**rerank17 re-evaluation** (live, 5 paired state tags, sure blind-labelled pairs; mean over tags,
SD 0.006-0.024; `image-relevance/pipeline_eval/route17_eval.py`). Live reranker-only scores vs the
PyTorch BF16 reference: mean |d| 0.0095 over 3,600 pairs (p90 0.02; 84 over 0.1, max 0.45, the FP8
tail). Route accuracy, rerank17 vs rerank16 (luna): fresh all 0.825 vs 0.827 (0.846), retrieve 0.845 vs
0.835, exclude 0.792 vs 0.826, reason 0.832 vs 0.816; old all 0.817 vs 0.816 (0.837), retrieve 0.920 vs
0.945, exclude 0.753 vs 0.716, reason 0.737 vs 0.745; tuning 0.912 vs 0.920 (0.972). Refit search
(tuned on old + tuning, confirmed on fresh; adopted only if fresh overall gains >= 0.01 in >= 4 of 5
tags with no class mean down > 0.02): retrieve top N 24 -> 48 passed (fresh overall +0.008..+0.016
per tag, retrieve 0.845 -> 0.874; old 0.822 -> 0.844) and is the default since rerank18; 32 did not
pass. Slope (0.3-1.0), the cut (0.25-0.4), exclude top N 48 and the stage-0 margin (0.6-0.9) did not
beat it. The question's own instructions for exclusions only (the reranker before rerank17) raised
fresh exclude 0.797 -> 0.826 but lowered old exclude 0.767 -> 0.716 and old overall in 5 of 5 tags, so
it was not adopted: the two label sets disagree on exclusions. Grading 48 instead of 24 adds ~120 ms
(measured standalone: 243 vs 124 ms).

**Wording** (`VELOX_TEXT_JUDGE_WORDING`): `f` (default since rerank16) adds generic rules
to the shared prefix, before the candidates: judge each record on its own; a match needs the same item
or system AND the same kind of problem (the same item with a different kind of problem does not
match); apply the request's conditions and exclusions literally, judging by what was actually found.
The per-candidate part and the latency do not change. On the 332 sure blind-labelled pairs (dev /
held-out split by description, `image-relevance/pipeline_eval/wording_probe.py`), accuracy all /
retrieve / exclude / reason: `a` 0.780 / 0.889 / 0.667 / 0.759, `f` 0.828 / 0.948 / 0.746 / 0.747
(held-out 0.778 -> 0.816), luna 0.837 / 0.970 / 0.825 / 0.639; `a` (`VELOX_TEXT_JUDGE_WORDING=a`) is
the question alone. `f` was not the dev half's pick, so it was confirmed on a fresh set of 20
descriptions never used for tuning (`eval_luna.FRESH`, 254 sure blind-labelled pairs,
`fresh_wording.py`; rule fixed beforehand: beat `a` overall, lose at most 0.03 on any class):
all / retrieve / exclude / reason `a` 0.815 / 0.816 / 0.831 / 0.797, `f` 0.846 / 0.825 / 0.870 /
0.851, luna 0.846 / 0.942 / 0.857 / 0.703 (B 0.827, D 0.807 overall). Grading 32 candidates p50: `a`
165 ms, `f` 170 ms. The slope (0.45) was fitted on `a`'s P(true) and is kept.

**Grading speed.** On production a 32-candidate each-form grading took: preparing 32 prompts 9 ms;
the shared prefix (~217 tokens) 31 ms in a pass of its own; the 32 windows (~51-67 tokens each,
padded to the longest of a pass) 120-145 ms. With a 2048-row prefill chunk the windows rode the
prefix's pass only when the longest was at most ~57 tokens; otherwise the prefix took a pass and the
windows two. Now the longest windows that fit ride the prefix's pass and the rest take one more
(`VELOX_SCORE_RIDE=0` turns all riding off): a pass fewer, the same scores. Shorter per-candidate
layouts (the question moved into the prefix: 185 -> 132 ms) and early exit at 52 layers (185 -> 165
ms) both lowered agreement with luna or recall (0.852 -> 0.817-0.834; recall 0.79 -> 0.71), so
neither is used.

**Judge form** (production rerank13, read-only: the reranker's top 32 of the 500 work orders for each
of the 50 labelled descriptions, both forms sent as the server builds them;
`image-relevance/pipeline_eval/judge_form_probe.py`), against luna's per-record answers (p >= 0.3
relevant; a judged value >= 0.3 relevant): agreement on the 32, rank form 0.691, each form 0.861;
precision 0.474 / 0.661, recall 0.843 / 0.772. Grading 32 takes p50 94 ms (rank, one prompt with 32
short branches) and 190 ms (each, 32 prompts after a shared prefix), HTTP round trip. Slope for the
each form, leave-one-out on the same 50 (cross-entropy of the calibrated ranks 33-128 against
their own P(true)): 0.45 (range 0.45-0.50); calibrated vs P(true) agreement at 0.3 0.898.

**Calibration (rank form)** (offline: velox FP8 reranker scores, the chat model's similarities over every
candidate; 48 sets: 30 BEIR scifact / nfcorpus / C-MTEB DuRetrieval queries over 256 passages, 18
work-order sets). Slope by leave-one-out on the 32-anchor form, cross-entropy of the calibrated
candidates: 0.40 (range 0.35-0.40). Over the 14,244 calibrated candidates: offset rule
cross-entropy 0.322, agreement with the chat model at 0.5 0.930; nearest anchor 0.869 / 0.715;
everything unjudged irrelevant 1.595 / 0.932 (unjudged candidates are rarely relevant, so
agreement alone hides little; the offset rule keeps the scores usable).

**Offline simulation** (same data; P@8 / R@8 of the top list against the chat model over every
candidate, relevant = similarity >= 0.5):

| sets | reranker alone (P >= 0.5) | text route | every question graded (32 anchors) |
|---|---|---|---|
| stage 0 `retrieve` (40) | 0.794 / 0.492 | 0.794 / 0.492 | 1.000 / 0.950 |
| stage 0 `exclude` (6) | 0.417 / 0.417 | 1.000 / 0.917 | 1.000 / 0.917 |
| stage 0 `reason` (2) | 0.625 / 0.196 | 1.000 / 0.866 | 1.000 / 0.866 |
| synthetic work orders (14) | 0.641 / 0.562 | 0.945 / 0.821 | 1.000 / 0.955 |
| work-order rank sets (3) | 0.958 / 0.958 | 0.958 / 0.958 | 1.000 / 1.000 |

Against the human labels (qrels; nDCG@10 of the full order / P@8 / R@8, 10 queries each): all 30,
the chat model over every candidate 0.643 / 0.383 / 0.684, reranker alone 0.689 / 0.570 / 0.486,
text route 0.689 / 0.542 / 0.486, every question graded 0.666 / 0.418 / 0.692. The reranker's
probability is low on these passages (nfcorpus R@8 0.06 at P >= 0.5): retrieve answers follow the
threshold, so a caller wanting more lowers `threshold`. Stage 0 sent 3 of 4 synthetic reasoning
descriptions to `retrieve` (production, see below), the route's main loss.

**Stage 0** (production, the classification prompt as a chat choice question, HTTP round trip:
p50 35 ms, max 64 ms; it overlaps the reranker pass). 50 labelled work-order descriptions (20
retrieve, 16 exclude, 14 reason; `image-relevance/pipeline_eval/stage0_text_tune.py`), split
stratified into dev and held-out halves; the prompt and margin were chosen on dev (rule: no
exclude / reason on dev sent to retrieve, then the largest margin rerouting at most 2% of 61 real
work-order requests to the chat model). Confusion (rows truth retrieve / exclude / reason, columns
decided):

| | before (rerank13, argmax) | after (definitions, retrieve >= 0.8) |
|---|---|---|
| dev (25) | 10 0 0 / 0 8 0 / 5 2 0 | 10 0 0 / 0 8 0 / 0 0 7 |
| held-out (25) | 10 0 0 / 0 8 0 / 5 1 1 | 9 1 0 / 0 8 0 / 0 1 6 |
| all 50 | 20 0 0 / 0 16 0 / 10 3 1 | 19 1 0 / 0 16 0 / 0 1 13 |
| real requests sent to the chat model | 0 / 61 | 1 / 61 |

Reasoning requests sent to the reranker alone: 10 of 14 before, 0 after; at margin 0.6 (also
perfect on dev) 2 held-out reasoning requests would still go to retrieve. Off-domain search
queries (BEIR / C-MTEB) go to the chat model more often (1 -> 17 of 30): claims and conditions read
as `reason`; that costs a grading pass, not accuracy.

**Model.** `velox_models::qwen3_vl_rerank` without the vision tower (plain RoPE): the importer
writes the `qwen3_vl_rerank` component with `rerank.template: "text"` (the model card's prompt,
`<Instruct>: ..\n<Query>: ..\n<Document>: ..` and an empty think block,
`velox_frontend::rerank::Template::Text`) and `rerank/score` = `lm_head[yes] - lm_head[no]` (tied
embedding). Pairs of one question share the system / instruction / query prefix, which runs once
per pass. The token embedding (0.31 GB) stays in system RAM; activations map over the chat
model's workspace. Default artifact: FP8 rows except the MLP down projections (BF16): 0.53 GB of
weights on the device. Against the model card's script (PyTorch, 122 pairs, float32): token ids
identical; velox BF16 max |d| 0.016 (mean 0.0008; the script in BF16 is itself 0.045 / 0.0018
away), FP8 max 0.33 (mean 0.012), all-FP8 (`--fp8-down`, 0.44 GB) max 0.54 (mean 0.020). Ranking
within noise of BF16 on 20 queries x 256 passages per dataset (nDCG@10 scifact / nfcorpus /
DuRetrieval: PyTorch BF16 0.687 / 0.360 / 0.949, velox BF16 0.688 / 0.356 / 0.946, FP8 0.677 /
0.369 / 0.951, all-FP8 0.679 / 0.376 / 0.949); FP8 kept for the closer scores (the calibration
reads the logit).

**Speed** (RTX 5090, standalone, FP8, 4096-row passes, the work-order question: ~260 tokens per
pair with its full instructions): 32 pairs 13.2 ms, 50 17.8 ms, 256 81.7 ms, 500 161.3 ms
(tokenizing 2-25 ms on top); with a short instruction (~120 tokens) 9.6 / 13.2 / 59.2 / 116 ms;
about 0.32 ms per pair, so the 1024 cap is ~330 ms of reranker.

**Prefilters.** An explicit `prefilter` runs as before and the reranker judges what it keeps. A
reranker-judged question without one gets an automatic prefilter when it has many items: a rank
question with more than `VELOX_RERANK_AUTO_TEXT` (64) candidates keeps the 64 best by the
embedding model (query: the state, the default instruction), an each_image question over more
than `VELOX_RERANK_AUTO_IMAGES` (32) images the sampled cutoff:

- FG-CLIP 2 ranks every image (query: the retrieval text, then the state); the ranked list is
  cut into `VELOX_RERANK_PROBE_SEGMENTS` (10) equal segments;
- the reranker scores each segment's first image, in the same call as the first segment's images
  (no pass of its own);
- segments are kept from the top while their head scores at least `VELOX_RERANK_PROBE_MIN`
  (0.3); one low head alone does not cut, the cut falls before the first of two consecutive low
  heads; the first segment is always kept, at most `VELOX_RERANK_PROBE_MAX_KEEP` (64) images;
- the reranker then scores the kept images it has not scored yet (a second call when there are
  any); the probe scores are reused.

A request asks for it with `"prefilter": {"query"?, "probe": {"segments"?, "min"?, "max_keep"?}}`
(each_image; exclusive with `top_k`, which keeps the fixed cut); the answer's `prefilter.probe`
reports `segments`, `segment_len`, the `heads`' scores and `kept_segments`, and `judged` counts the
kept images. An exclusion retrieved by what it excludes (no base) does not probe: it keeps the
`VELOX_RERANK_AUTO_IMAGES_KEEP` (16) images least like it. The cut reads the reranker's scores of
a few heads, coarse decisions, never an item's answer. On production the FP8 reranker scored the
correct Flickr image p10 0.47 / p50 0.71 / p90 0.83; a fixed FG-CLIP floor does not work (scores
are so peaked that over 60 Flickr queries a 0.3 floor passed a median of one image), and a fixed
top 16 misses relevant images when many match. The answer then carries the usual
prefilter fields (`coarse`, `prefilter`, skipped items), or `"prefilter": "unavailable"` without
the coarse model (every item judged). Up to the threshold every item is judged (no recall loss).
The thresholds come from the
crossover of "reranker on all N" and "coarse stage + reranker on the top K" end to end (RTX 5090,
production flags, FP8 reranker, medians of 10):

| text N | all | embed + 32 | embed + 64 | | images N | all | FG-CLIP + 16 | FG-CLIP + 32 |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 32 | 26.6 | | | | 16 | 48.6 | | |
| 48 | 37.0 | 35.8 | | | 32 | 82.8 | 61.8 | |
| 64 | 43.6 | 38.1 | | | 48 | 115.5 | 69.7 | 100.2 |
| 96 | 55.3 | 42.1 | 59.3 | | 64 | 169.5 | 75.4 | 107.3 |
| 128 | 72.4 | 47.9 | 64.0 | | 96 | 242.5 | 88.8 | 119.5 |
| 256 | 138.8 | 70.3 | 83.9 | | 256 | 620.8 | 151.0 | 183.7 |

The coarse stage costs ~8-10 ms (text) and ~35 ms (images) up front, a pair ~0.55 ms (text, ~250
tokens with a shared ~190-token prefix) and ~2.4 ms (a 256x256 image); "all" stops being faster at
N ~ 1.5 x K. The defaults keep K large for recall where the coarse path is no slower than scoring
everything (text 64: at most ~4 ms slower between 65 and ~110 candidates). Images keep 16 (the
prefilter recall above).

**Instruct / Query for images.** On eval_systemone's 150 Flickr queries ("question" layout: a
generic state, the description inside the question; FG-CLIP top 16 judged), FP8 reranker vs the
27B: Instruct = instructions, Query = state (the default, `VELOX_RERANK_IMAGE_QUERY=state`): gold
top-1 0.900, gold P >= 0.5 0.867, negatives with P >= 0.5 per query 0.39; a generic instruction
with the instructions as the query (`instructions`): 0.893 / 0.873 / 0.43; the description alone
as the query (`prefilter`, when the prefilter query is the description): 0.920 / 0.893 / 0.45.
The 27B: 0.813 / 0.833 / 0.87.

**Model.** `velox_models::qwen3_vl_rerank`: the Qwen3 decoder of `qwen3_embed` (28 layers, 2048,
interleaved MRoPE) and the Qwen3.5 vision tower with DeepStack (merger rows replace the image
tokens; three more mergers' rows are added after decoder layers 0..2). Pairs run packed, at most
`VELOX_RERANK_ROWS` (4096) rows per pass; the pairs of one question share their prompt's start
(system, instruction, query: ~190 tokens for the work-order rank question), which runs once per
pass (`Backend::attention_prefix_seqs`), and each distinct image of a request is encoded once.
Activations map over the chat model's workspace; the token embedding stays in system RAM. The
artifact's matrices are FP8 rows except the decoder's MLP down projections (BF16; see
`hf::qwen3_vl_rerank`): 2.81 GB, 2.47 GB on the device, 0.62 GB of system RAM.

**Accuracy** (`velox rerank-check`, against the official script in float32, 63 text and 65 image
pairs): token ids identical; BF16 artifact max |d score| 0.0078 (mean 0.0024; the script in BF16
is itself 0.020 away from float32); FP8 artifact max 0.10 (mean 0.022). Evaluations against the
27B's answers (the PyTorch BF16 run in brackets): images, description as the query, top-1 /
gold P >= 0.5 / negatives per query: BF16 0.920 / 0.900 / 0.41, FP8 0.920 / 0.893 / 0.45
[0.933 / 0.873 / 0.43; velox BF16 on the same pixels as PIL decodes them: 0.927 / 0.880 / 0.42,
so the JPEG decoder accounts for most of the difference]; text agreement at 0.5 with the 27B's similarities on the three rank sets
(question instructions): BF16 0.94 / 0.94 / 0.952, FP8 0.94 / 0.86 / 0.938 [0.94 / 0.94 / 0.95].

**Memory** (RTX 5090, production flags, `--vram-budget-mib 30720`): loading the FP8 reranker
takes 2.31 GiB of device memory (weights 2.47 GB) and 0.62 GB of system RAM; its warm-up (a full
4096-row pass and the largest image) left 449 MB more in use beyond the chat workspace it maps
over. Under the fixed budget that memory comes out of the attention pool: 18 sets (one full
context) instead of production's 43. `VELOX_RERANK_ROWS` (pass rows) trades pass count for
workspace.

## Engine path

`ChatEngine::score` takes a request's questions: each a chat request, its candidate texts (one
token each) and its branches (1-5 tokens). The engine renders and tokenizes them, then:

1. **Exact repeats** of a request (the same questions in the same order: rendered prompts, image bytes,
   candidates and branches) are answered from the last 256 answers without decoding the images or
   touching the GPU. Other companions are another computation, so another request. The questions are
   tokenized together (`Frontend::encode_shared`): their shared text once, cut at the start of
   the last whole pre-token inside it (the tokenizer's own normalizer and pre-tokenizer; BPE does
   not merge across pre-tokens and the pattern has no lookbehind), then each rest, checked
   against the first question encoded whole (50 questions over a 9.6K-token state: ~630 ms of
   tokenizing became ~30 ms). The first rule, before a newline that follows a letter or digit,
   found no cut in a state whose lines end in punctuation (`.` takes the newlines after it), and
   such requests tokenized every question whole: 255-335 ms for 50 questions over 5.3K tokens,
   17-21 ms now.
2. **Plans jobs** (`score_plan`), each admitted like a chat request (prefix reuse and the context
   store work as usual):
   - questions without branches that share the start of their prompts are one job: the shared
     prefix (system, state, images) is prefilled once, then each question's rest (text, ending in
     its assistant prefill) is a *window* scored from that state, however many there are (each
     rest must fit one scoring pass; otherwise every question is prefilled whole, the first one
     keeping a checkpoint at the shared prefix for the others);
   - a single question without branches is prefilled whole, and its candidates are read off the
     prompt's last row (`Qwen35Text::last_logprobs`): no extra pass;
   - a `rank` question prefills its prompt but the last token, and every window is that token
     followed by one branch.
3. **Schedules them ahead of chat prefills** (they finish right after their prompt, while a chat
   prompt is followed by its decode), without the draft model, without context-store roots or
   prompt ends (an exact repeat comes from step 1, and their storage would be pinned again on
   the engine thread before the next request), and on lanes whose last request was a scoring one
   when nothing is reused, so chat lanes keep their device state.

`Qwen35Text::score_windows` feeds the windows of a job longest first, each pass padded to its own
longest window (tokens after a window's last one do not change its row), as many per forward pass
as its rows hold, so the weights are read once per pass. A pass holds `--score-pass-rows` rows
(default 0 = `--score-branch-rows` x 6 = 600: 100 rank windows, as ninfer; at most the prefill
chunk); multi-question requests want more (qwen-llm-inferencer sets 2048, ~170 MB). Each op takes
all windows of a pass in one call, and the pass runs eagerly (about 15 launches per layer):

- `conv1d_silu_windows` / `gated_delta_net_windows`: every window starts from the session's
  recurrent state, which they only read (scratch outputs, no state written). Windows longer than
  16 tokens (question rests) take the prefill's chunked GDN kernels, each window on a copy of the
  state (groups of 8, ~25 MB); shorter ones (rank branches) the per-row recurrence;
- attention rotates every window at the positions after the prompt, stores window `i`'s keys and
  values at cache rows `pos + i * len` (past the prompt; left as after a rejected verify), decodes
  the cache rows to f32 (`kv_load`, as long prefill chunks do) and runs `attention_windows`: each
  row sees the prompt and its own window. The rtx-5090 variant runs the flash prefill schedule over
  f16 operands for it (`AttnPrecision::F16`; the prefill kernel's E4M3 scores move the candidate
  distributions a window is read for); the portable kernel is exact f32;
- one set of GDN rows serves every layer (nothing is replayed), about `rows * 2 * gdn_qkv` floats
  (49 MB for 600 rows on Qwen3.8-27B);
- each window's last row goes through the final norm and the head (16 rows at a time) and
  `log_softmax_gather` reads the candidates' log-probabilities over the public vocabulary.

`hf::tests::score_windows_match_each_window_fed_alone` checks the batched pass against each window
fed alone on the CPU oracle (an f32 and a bf16 cache, windows longer than the old 6-token limit),
and that the session state is untouched; `velox selftest` covers the three window ops.

## Verification

- `velox selftest` covers `log_softmax_gather`, `conv1d_silu_windows`, `gated_delta_net_windows`
  and `attention_windows` against the oracle (on their own seeds, so the cases after them keep
  their data).
- `velox bench-attn --window 5 --pos0 1440 --tokens 500` times `attention_windows`;
  `velox bench-gdn --windows 50 --tokens 43,231` times the recurrent window ops against a prefill of
  the same rows.
- Parity with ninfer: compare the prompt token counts (`usage.input_tokens`) first; a difference
  means the template or tokenization diverged. Probabilities differ by engine numerics, and
  velox's own prefill varies between runs (GEMM reduction order, prefixes restored from bf16
  context-store states): two runs of the same build moved a rank similarity by up to 0.11 and an
  expected score by 0.2. Compare precision choices over many requests, not one.

Measured 2026-10-26 on the RTX 5090 32 GB (rtx-5090-32g + main, production flags, Qwen3.8-27B
NVFP4, NVFP4 KV) against ninfer `master-13879011`, synthetic requests. Alone:

| Request | velox | ninfer |
|---|---:|---:|
| prompt tokens (4 requests) | 2289 / 139 / 289 / 1540 | identical |
| `rank` 100 candidates (pass 74 ms) | 222-236 ms | 260 ms |
| `rank` 10 candidates | 82 ms | 100-117 ms |
| 3 questions with an image | 269 ms | 854 ms |
| 2 text questions | 77 ms | 168 ms |
| exact repeat of a request | 2-4 ms | 15-25 ms |

Beside a chat replay (session `mvg18csx-6nesw9` through the daemon), a unique System One request
every 2 s alternating rank (100, 30, 60 candidates) and 3 questions with an image; velox pooled
over two runs, p50 / p90 / mean in ms:

| Request | velox | ninfer |
|---|---:|---:|
| 3 questions with an image | 290 / 548 / 344 | 971 / 1067 / 950 |
| `rank` 100 | 261 / 515 / 310 | 327 / 540 / 374 |
| `rank` 60 | 387 / 468 / 333 | 317 / 633 / 337 |
| `rank` 30 | 142 / 338 / 195 | 284 / 704 / 323 |
| chat replay TTFT / decode, velox vs ninfer | -6.9 to -8.2% / -0.9 to +1.1% | |

`rank` 60 is bimodal on velox: about 170 ms, or about 400 ms when it arrives during a chat prefill
chunk (up to 2048 tokens, ~300 ms at 18k context), which runs to its end. Capping chat chunks at
1024 tokens while System One traffic is active cut that wait but cost chat prefill 12% at these
context lengths (each chunk decodes the whole cache to f32 in every attention layer), so it was
not kept. Pure chat (A/B/A/B against the same build without this path): PASS, 137/137 outputs
identical, worst change TTFT +0.4% (baseline runs differ by 1.6%).

Open: a scoring request still waits for the chat prefill chunk in flight; the rtx-5090 variant's
`attention_windows` is the only tuned window kernel (others use the exact portable one).

### Multi-question requests (2026-11-11)

Measured on the RTX 5090 32 GB (rtx-5090-32g + this path, production flags, `--score-pass-rows
2048`), 50 questions per request, synthetic maintenance tickets of ~300 tokens, p50 of 3, beside
production chat traffic. Before: rtx-5090-32g at d9e5498.

| Request | before | after |
|---|---:|---:|
| `choice` x 50, a ticket in each question (14.2K prompt tokens) | 2213 ms | 940 ms |
| `choice` x 50 over a 9.6K-token state of tickets | 42161 ms | 1042 ms |
| `noul` / `score` x 50, a ticket in each question | | 885 / 1015 ms |
| `noul` / `score` x 50 over the state | | 926 / 1102 ms |
| `choice` x 10, a ticket in each question | 743 ms | 239 ms |
| `rank` 50 candidates (the same tickets, 9.9K tokens) | 853 ms | 850 ms |
| one `choice` question | 61 ms | 62 ms |

Before, a request whose rests did not fit one 600-row pass prefilled every question whole, one
after another, and the checkpoint meant for the shared prefix was dropped whenever the prompt had
a deeper one (scoring prompts place no anchors), so each question re-prefilled the state from 0;
`gated_delta_net_windows` stepped through every token of a window (231-token windows, one layer:
20.7 ms, now 2.2 ms). Answers: the same questions batched against each sent alone, on the same
build, move by as much as changing one digit of the state does (choice max |dp| 0.23 vs 0.24,
noul 0.18 vs 0.23, score 0.07 vs 0.10); an exact repeat of a question is answered from step 1,
so such comparisons need distinct prompts.

Question last (PR #21, reverted 2026-11-12): moving `Question:` after the options and the answer
format shortened the windows (50 `choice` over a 5.3K-token state: score 270 -> 83 ms, request
0.95 -> 0.53 s) and kept the ticket set at 99.5-100%, but it broke fact lookups in a long state:
50 "What color is box N?" questions, each fact in a numbered log line, scored 50/50 (mean
confidence 0.85) question first and 22-24/50 (0.53) question last; with filler without numbers,
44/50 (0.70). Single and batched answers were identical, so the prompt order, not the window path,
caused it, and repeating the answer format after the question did not help (24/50). The question
stays before its criteria (ninfer's order); measure a lookup-heavy set before reordering again.

## Qwen4-35B-A3B (2026-12-06)

Qwen4 scores every window with its own forward (hyper-connection streams, PLE, QSA). Windows are
scored one at a time:
- Text windows of up to 16 tokens replay the recorded verify step, which leaves the lane state
  untouched.
- Longer windows and image windows run as a prompt chunk, and the state is restored from a
  checkpoint afterwards.

The prompt's last chunk does not ride with the windows (`rides_score` is false). Early exit is off:
`layers` must be the full 40, and `VELOX_SYSTEMONE_LAYERS` is ignored.

Before #90, windows ran the Qwen3.5 forward on Qwen4 weights. Several questions asked together
disagreed with the same questions asked alone (4-8 of 15 top answers), rank top-1 was wrong, and
the ride left that wrong state in the lane. A single question was unaffected: it is read off the
prompt's last row.

Cost: rank with 50 candidates takes about 330 ms on the RTX 5090, against about 170 ms on
Qwen3.8-27B, which batches its windows.

## Early exit (2026-11-30)

System One reads a few candidate log-probabilities, so it does not need every decoder layer. A
scoring request may run only the first N layers: the final norm and the head read the residual
stream after layer N - 1, and the prompt's prefill and windows skip layers N.. entirely. Chat
always runs every layer.

- Server default: `VELOX_SYSTEMONE_LAYERS=N` (unset, 0 or the model's depth: every layer, exactly
  as before). The startup log says `System One scores after N of 64 decoder layers`.
- Per request: top-level `"layers": N`, every question of the request. Accepted range 52..=depth
  (`MIN_SYSTEMONE_LAYERS`); anything else is a 400. `usage.layers` reports the depth used.
- Lanes: `Lane::full_upto` is how far the lane's state ran every layer, `part_depth` how many layers
  the state past it ran. A chat prompt, or a scoring prompt deeper than `part_depth`, resumes at
  most at `full_upto`; a shallower one may reuse it all (the first N layers of a deeper state are
  the same). Early-exit KV chunks are not published to other lanes, the score cache keys include
  the depth, an early-exit prompt is not batched with decode windows (it is fed alone between
  rounds), and early-exit chunks run eagerly (recorded graphs run every layer).

Quality, Qwen3.8-27B IQ2_S+NVFP4 hybrid v1 on the RTX 5090 Laptop 24 GB, against the same request at
64 layers (no labels: drift from the full model). Rank: the two `bench`-style work-order bodies
(50 candidates each, 1.5K / 2.7K tokens). choice / noul / score: a 150-line numbered fact log (20
lookups with known answers, 12 true/false, 1 count), a work-order thread and a support call.

| layers | rank AUC (64-layer sim >= 0.5) | rank F1@0.5 | choice same as 64 | noul mean / max \|dP\| | score max \|d\| level | p50 vs 64 |
|---|---|---|---|---|---|---|
| 60 | 1.000 / 1.000 | 0.97 / 0.97 | 26/27 | 0.03 / 0.12 | 0.16 | -7% |
| 56 | 0.998 / 0.997 | 0.97 / 0.95 | 26/27 | 0.03 / 0.12 | 0.22 | -12% |
| 52 | 0.998 / 0.997 | 0.97 / 0.95 | 27/27 | 0.04 / 0.11 | 0.30 | -19% |
| 48 | 0.66 / 0.68 | 0 / 0 | 22/27 | 0.22 / 0.55 | 1.12 | -26% |

48 layers and below turn the answers around (every rank similarity drops 0.3-0.45, so nothing
clears 0.5), hence the floor of 52; 52 sits one 4-layer step from that cliff, 56 is the suggested
default. Fact lookups: 64 layers 19/20, 56 20/20, 52 19/20, 48 18/20. Time scales with the layers
run: rank 1.5K tokens 859 -> 752 (56) -> 697 ms (52), 2.7K 1445 -> 1258 -> 1168 ms, 33 questions
over 5.2K tokens 2769 -> 2415 -> 2252 ms.

Checks on the same build: with `VELOX_SYSTEMONE_LAYERS` unset every chat output and System One
answer is byte-identical to the base build; with 56, chat right after System One on the same state
equals the same chat on a fresh server, a chat decoding while System One requests arrive equals it
alone, and request B after request A on one state (A 52 -> B 64, 52 -> 56, 64 -> 52, 56 -> 52) is
bit-identical to B on a fresh server (the shallower B reuses the deeper prefix). The cliff was
measured on one quantization only: sweep `VELOX_SYSTEMONE_LAYERS` on another model or artifact
before setting a default there.
