# Supported hardware

velox runs a model on **one GPU**. Each supported card has its own branch of the repository, with
kernels tuned for it. Build the branch that matches your card.

| Card | VRAM | Branch | Profile id |
|---|---:|---|---|
| GeForce RTX 5090 | 32 GB | `rtx-5090-32g` | `rtx-5090` |
| RTX PRO 6000 Blackwell | 96 GB | `rtx-pro-6000` | `rtx-pro-6000` |
| GeForce RTX 5090 Laptop GPU | 24 GB | `rtx-5090-24g` | `rtx-5090-laptop` |
| GeForce RTX 5060 Ti | 16 GB | `rtx-5060-ti` | `rtx-5060-ti-16g` |
| GeForce RTX 4090 | 24 GB | `rtx-4090` | `rtx-4090` |

[Performance](../reference/performance#by-card) compares the cards measured so far.

If you already have a `velox` binary, it can tell you which branch fits:

```bash
velox devices
```

A branch refuses to run on a card of another architecture and names the right branch. For example,
the RTX 5090 build does not run on an RTX 4090.

## Other GPUs

| Hardware | Status |
|---|---|
| Other NVIDIA RTX 40 and RTX 50 cards | The `main` branch has portable kernels for both generations. They are correct but not tuned, so expect them to be much slower. Not tested card by card. |
| AMD | Not supported yet. Card profiles exist, but there is no backend that runs on them. |
| CPU | Works, but only as a reference for checking results. It is too slow to serve a model. |

## Do cards give the same answers?

- **System One** questions judged by the chat model use kernels that every build shares, so the
  same weights and settings are designed to give the same probabilities on every card.
  [Checked](../reference/performance#system-one) on an RTX 5090, 5090 Laptop,
  4090 and 5060 Ti.
- **Chat** uses each card's own kernels. Rounding differs, so two different cards can word an
  answer differently even at temperature 0.
