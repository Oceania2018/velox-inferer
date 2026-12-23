#!/usr/bin/env python3
"""Reference token ids and embeddings for `velox wemm-check`, from the checkpoint's own
Transformers code on the CPU.

The checkpoint ships remote code, so run it in a container without network that sees only the
model directory and a scratch directory:

    docker run --rm --network none -e HF_HOME=/out/hf \
      -v <model dir>:/model:ro -v <scratch>:/out -v <repo>/scripts:/scripts:ro \
      wemm-eval:latest python -I /scripts/wemm_reference.py --model /model --out /out

The FP8 checkpoint's FP8Linear runs on CUDA only, so each one is replaced by an ordinary linear
holding `weight * weight_scale`. Activations therefore stay in the compute type (the GPU path
also rounds them to FP8). The embedding is the checkpoint's `bf16_prefix` pooling: the last
token's final-norm hidden state, cast to BF16, then L2-normalized.

Writes `<out>/ref.json` and the synthetic test images and audio clips under `<out>/images/` and
`<out>/audio/`. `--only audio` writes just the audio entries, to `<out>/ref_audio.json`.
"""
import argparse
import json
import math
import random
import wave
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch import nn
from transformers import AutoModel, AutoProcessor

TEXTS = [
    ("", "A red bicycle leaning against a brick wall."),
    ("", "How do I reset a forgotten router password?"),
    ("Given a web search query, retrieve relevant passages that answer the query",
     "what causes condensation inside double glazed windows"),
    ("Represent this document for retrieval.",
     "The pump seal failed after 4,000 hours of operation. Replacing the gasket and re-torquing "
     "the flange bolts to 35 Nm resolved the leak."),
    ("", "def add(a, b):\n    return a + b\n"),
    ("", "Prices rose 3.7% in Q4 2025, from $1,204.50 to $1,249.07."),
    ("", "x"),
    ("Represent the ticket.", "Title\n\n\nPump leaks at the seal.\n\nSteps:\n1. Stop.\n\n"),
    ("  Find similar notes. \n", "  padded text with a literal <image> marker  \n\n"),
    ("Find a matching product photo.", "stainless steel water bottle, 750 ml, matte black"),
    ("", "今天天气很好，我们去公园散步。Le temps est magnifique."),
    ("", " ".join(f"Paragraph {i}: the quick brown fox jumps over the lazy dog near the river."
                  for i in range(40))),
]

# (name, width, height, instruction, text)
IMAGES = [
    ("shapes_448", 448, 448, "", ""),
    ("wide_800x450", 800, 450, "", ""),
    ("small_100x80", 100, 80, "", ""),
    ("tall_333x777", 333, 777, "", ""),
    ("caption_512x384", 512, 384, "", "coloured shapes on a plain background"),
    ("query_640x480", 640, 480, "Retrieve images relevant to the query.", "a blue circle"),
]


# (name, seconds, instruction, text). 16 kHz mono, so no resampler is involved: under one second
# (padded), one group, several 5 s groups, and two 30 s chunks.
AUDIO = [
    ("beep_0s4", 0.4, "", ""),
    ("chirp_3s2", 3.2, "", "a rising tone with noise"),
    ("chirp_12s7", 12.7, "Retrieve the matching recording.", ""),
    ("long_33s5", 33.5, "", ""),
]


def tone(path: Path, seconds: float, seed: int) -> None:
    rng = random.Random(seed)
    base, sweep = rng.uniform(150, 600), rng.uniform(50, 400)
    frames, phase = bytearray(), 0.0
    for i in range(int(seconds * 16000)):
        t = i / 16000
        phase += 2 * math.pi * (base + sweep * (t % 4)) / 16000
        level = 0.3 + 0.25 * math.sin(2 * math.pi * 1.7 * t)
        value = level * math.sin(phase) + 0.05 * rng.uniform(-1, 1)
        frames += int(value * 32767).to_bytes(2, "little", signed=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(bytes(frames))


def draw(path: Path, width: int, height: int, seed: int) -> None:
    rng = random.Random(seed)
    image = Image.new("RGB", (width, height), tuple(rng.randrange(180, 256) for _ in range(3)))
    pen = ImageDraw.Draw(image)
    colours = [(220, 30, 30), (30, 90, 220), (30, 160, 60), (240, 180, 20), (20, 20, 20)]
    for i in range(12):
        x0, y0 = rng.randrange(width), rng.randrange(height)
        x1, y1 = x0 + rng.randrange(8, max(9, width // 2)), y0 + rng.randrange(8, max(9, height // 2))
        shape = (pen.ellipse, pen.rectangle)[i % 2]
        shape([x0, y0, x1, y1], fill=colours[rng.randrange(len(colours))])
    pen.text((8, 8), "VELOX 2026", fill=(0, 0, 0))
    image.save(path)


def dequantize(model: nn.Module) -> int:
    targets = [name for name, m in model.named_modules() if type(m).__name__ == "FP8Linear"]
    for name in targets:
        fp8 = model.get_submodule(name)
        weight = fp8.weight.detach().float() * fp8.weight_scale.float()
        linear = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
        linear.weight = nn.Parameter(weight, requires_grad=False)
        model.set_submodule(name, linear)
    return len(targets)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--only", choices=["all", "audio"], default="all")
    args = parser.parse_args()
    (args.out / "audio").mkdir(parents=True, exist_ok=True)
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)

    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    print(f"dequantized {dequantize(model)} FP8 projections", flush=True)
    model = model.to(getattr(torch, args.dtype)).eval()
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)

    def run(sample):
        inputs = processor.prepare(sample, media_root=args.out / "images")
        with torch.inference_mode():
            forward = {k: v for k, v in inputs.items() if v is not None}
            if "pixel_values" in forward:
                forward["pixel_values"] = forward["pixel_values"].to(getattr(torch, args.dtype))
            embedding = model(**forward).embeddings[0].float()
        entry = {"ids": inputs["input_ids"][0].tolist(), "feat": embedding.tolist()}
        if inputs.get("image_grid_thw") is not None:
            entry["grid_thw"] = inputs["image_grid_thw"].tolist()
            entry["positions"] = inputs["position_ids"].reshape(3, -1).tolist()
        return entry

    texts, images, audio = [], [], []
    for instruction, text in TEXTS if args.only == "all" else []:
        entry = run({"instruction": instruction, "text": text, "media": []})
        texts.append({"instruction": instruction, "text": text, **entry})
        print(f"text  {len(entry['ids']):>5} tokens  {text[:48]!r}", flush=True)
    for seed, (name, width, height, instruction, text) in enumerate(IMAGES if args.only == "all" else []):
        path = args.out / "images" / f"{name}.png"
        draw(path, width, height, seed)
        entry = run({"instruction": instruction, "text": text,
                     "media": [{"type": "image", "path": str(path)}]})
        images.append({"file": f"images/{name}.png", "instruction": instruction, "text": text, **entry})
        print(f"image {len(entry['ids']):>5} tokens  {name}", flush=True)
    for seed, (name, seconds, instruction, text) in enumerate(AUDIO):
        path = args.out / "audio" / f"{name}.wav"
        tone(path, seconds, seed)
        entry = run({"instruction": instruction, "text": text,
                     "media": [{"type": "audio", "path": str(path)}]})
        audio.append({"file": f"audio/{name}.wav", "instruction": instruction, "text": text, **entry})
        print(f"audio {len(entry['ids']):>5} tokens  {name}", flush=True)
    # An image and a recording in one input: the audio run carries no time stamps then.
    image, clip = args.out / "images" / "mixed.png", args.out / "audio" / "mixed.wav"
    draw(image, 448, 336, 11)
    tone(clip, 6.5, 11)
    entry = run({"instruction": "", "text": "a shape and a tone",
                 "media": [{"type": "image", "path": str(image)}, {"type": "audio", "path": str(clip)}]})
    audio.append({"file": "audio/mixed.wav", "image": "images/mixed.png", "instruction": "",
                  "text": "a shape and a tone", **entry})
    print(f"audio {len(entry['ids']):>5} tokens  mixed", flush=True)
    report = "ref.json" if args.only == "all" else "ref_audio.json"
    (args.out / report).write_text(
        json.dumps({"dtype": args.dtype, "texts": texts, "images": images, "audio": audio}),
        encoding="utf-8")


if __name__ == "__main__":
    main()
