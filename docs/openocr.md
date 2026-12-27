# OpenOCR v2

`velox serve --ocr-model-dir <dir> [--ocr-model-id pp-ocr-v6]` reads text in images beside the chat
model, on its own engine thread in the same process. `<dir>` holds the `det` and `rec_ctc`
directories of [Yesianrohn/OpenOCRv2](https://huggingface.co/Yesianrohn/OpenOCRv2) (Apache-2.0).

## API

`POST /ocr/recognize/json`, the JSON API of the PP-OCRv6 service it can replace:

    {"image": "<base64, optionally a data: URL>", "use_angle_cls": true}
    -> {"results": [[{"box": [[x,y],[x,y],[x,y],[x,y]], "text": "...", "confidence": 0.98}]],
        "processing_time": 0.19, "image_count": 1}

The service's `multipart/form-data` uploads work too: `POST /ocr/recognize/upload` (one `file`;
answers `{"filename", "texts", "details", "processing_time"}`) and `POST /ocr/recognize` (any
number of `images`; answers like the JSON API, one list of regions an image).

- A piece of a line that is also reported inside the whole line is left out.
- PNG, JPEG, BMP, TIFF, WebP and AVIF (AVIF needs a build with the `velox-cli/avif` feature, as the
  service image is). Images over 4 MP are shrunk; boxes are in original pixels.
- `use_angle_cls` (default true) also reads doubtful lines upside down.
- `lang`, `use_gpu`, `det_db_thresh`, `det_db_box_thresh`, `rec_batch_num` and `model_tier` are
  accepted and ignored.
- Errors are `{"detail": "..."}`: 400 for a bad image, 422 for a bad request, 500 otherwise.
- One page is read at a time; other requests queue.

## Memory

The dense convolutions run in FP16 (`conv2d_f16`), the recognizer's linear layers in BF16, the
rest in FP32 (BF16 linear layers in the detector move its polygons). About 80 MB of weights and
up to 0.35 GB of activations per page. With
`--ocr-model-dir` the chat engine leaves 512 MiB for pages unallocated, on top of
`--vram-headroom-mib` or inside `--vram-budget-mib`: its attention pool or expert slots are that much
smaller. With `--kv-capacity` set the pool has that size regardless, so leave the room yourself.

## Checks

`velox openocr-det-check` and `velox openocr-check` compare both networks with reference outputs;
`velox openocr-run` times the pipeline over a folder of RGB pages.
