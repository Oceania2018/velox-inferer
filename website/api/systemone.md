# System One decisions

`POST /v1/systemone` asks the model questions with fixed answers and returns the probability of
each one. The model writes no text, so an answer is fast and always has the expected form.

Use it to route messages, filter content, check a condition or rate something. For anything that
needs an explanation, use [chat](./chat).

## Example

```bash
curl http://127.0.0.1:8010/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "state": "Customer: the kitchen tap has been dripping since Monday.",
    "questions": {
      "trade": {
        "type": "choice",
        "instructions": "Which trade should handle this?",
        "criteria": {
          "plumbing": "Water and drains",
          "electrical": "Power and lighting",
          "other": "Anything else"
        }
      },
      "urgent": {
        "type": "noul",
        "instructions": "Is this an emergency?"
      },
      "severity": {
        "type": "score",
        "instructions": "How severe is the problem?",
        "criteria": ["Cosmetic", "Minor", "Major", "Critical"]
      }
    }
  }'
```

The answer, with the numbers rounded:

```json
{
  "model": "qwen4-35b-a3b",
  "answers": {
    "trade": {
      "type": "choice",
      "choice": "plumbing",
      "probabilities": {"plumbing": 0.99997, "electrical": 0.00002, "other": 0.00001},
      "confidence": 0.9996
    },
    "urgent": {"type": "noul", "noul": 0.012},
    "severity": {
      "type": "score",
      "score": 1.11,
      "legend": {"0": "Cosmetic", "1": "Minor", "2": "Major", "3": "Critical"},
      "probabilities": {"0": 0.008, "1": 0.874, "2": 0.117, "3": 0.0005},
      "confidence": 0.70
    }
  },
  "usage": {"input_tokens": 183, "cached_input_tokens": 0, "output_tokens": 3, "layers": 40}
}
```

## Request

| Field | Notes |
|---|---|
| `state` | Required. What the questions are about: text, an object or an array |
| `questions` | Required. 1 to 64 questions, each under a name you choose |
| `images` | Base64 images or data URLs that the questions can see |
| `system` | Replaces the default system prompt |
| `model` | Optional |

Put questions about the same `state` in one request. The state is then read only once.

## Question types

Every question has a `type` and `instructions`.

| `type` | `criteria` | Answer |
|---|---|---|
| `choice` | An object with 2 to 26 options. Each value describes the option, or is `null` | `choice`: the most likely option |
| `noul` | Optional: `{"true": "…", "false": "…"}`, what each means | `noul`: the probability of true, from 0 to 1 |
| `score` | An array of 2 to 10 levels, lowest first | `score`: the average level, weighted by probability |

`confidence` is 1 when the model is certain and 0 when all answers are equally likely.

## Ask about many images

With `"each_image": true`, a question is asked of every image separately:

```json
{
  "state": "Photos from a property inspection",
  "images": ["data:image/jpeg;base64,…", "data:image/jpeg;base64,…"],
  "questions": {
    "damage": {
      "type": "noul",
      "instructions": "The photo shows water damage.",
      "each_image": true,
      "judge": "chat"
    }
  }
}
```

The answers are in the order of the images:

```json
{"damage": {"type": "noul", "each_image": true, "images": [
  {"type": "noul", "noul": 0.98},
  {"type": "noul", "noul": 0.03}
]}}
```

A request can ask at most 512 of these: images × questions.

## Filter first with a small model

If you have many items and only a few matter, a [side model](../guide/side-models) can rank them so
that the chat model judges only the best. This is faster but can miss a match.

**Images.** Add `prefilter` to an `each_image` question. It needs FG-CLIP 2 or WeMM-Embedding.

```json
"prefilter": {"query": "water damage on a ceiling", "top_k": 8}
```

**Texts.** Ask one `score` question per text, and add `prefilter` to the request itself. It needs
Qwen3-Reranker or WeMM-Embedding.

```json
{
  "state": "Leaking tap in the kitchen",
  "prefilter": {"top_k": 8},
  "questions": {
    "doc_1": {"type": "score", "instructions": "…", "criteria": ["Unrelated", "Related", "Same problem"]},
    "doc_2": {"type": "score", "instructions": "…", "criteria": ["Unrelated", "Related", "Same problem"]}
  }
}
```

Items that were cut answer `{"skipped": "prefilter"}`. If the side model is not loaded, everything
is judged and the answer says `"prefilter": "unavailable"`.

### Choose the judge

Two kinds of question can be judged by a small model instead of the chat model: `score` questions in
a request without images, and `noul` questions with `each_image`. The small model is faster, but
weaker on descriptions with "not", "without" or counting.

- `"judge": "chat"` always uses the chat model.
- `"judge": "rerank"` asks for the small model.

::: warning Loading a side model can change the default
Without `judge`, a loaded side model may answer these questions. With WeMM-Embedding and no
reranker, for example, it judges both kinds. Set `"judge": "chat"` on the question, or start the
server with `VELOX_SYSTEMONE_JUDGE=chat`, to keep them on the chat model.
:::

## Write good questions

- Ask about something the text states. "What does the last customer message ask for?" works better
  than "What is this about now?"
- Say what to do in unclear cases, for example with an `other` option that has a description.
- Test the wording on examples where you know the answer. When the model is undecided, a small
  change can move the probability a lot.
- Choose your threshold from those examples. A probability of 0.8 does not mean the model is right
  8 times out of 10.

## Repeatability

The same request gives the same probabilities, whatever the server did before. The questions of one
request can influence each other slightly, so keep a set of questions together if you compare
results. Side models can differ between cards.

## Errors

Errors are `{"error": "<message>"}`. The older question type `rank` is no longer accepted and gets
a 400: ask one `score` question per candidate instead.

More detail, including measurements and advanced options, is in the
[developer notes](https://github.com/Oceania2018/velox-inferer/blob/main/docs/systemone.md).
