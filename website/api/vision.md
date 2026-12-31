# Vision tools

These endpoints each need a [side model](../guide/side-models). To ask questions about an image,
use [chat](./chat#images) instead.

## Read text (OCR)

`POST /ocr/recognize/json` finds the text in an image. Needs `--ocr-model-dir`.

```bash
curl http://127.0.0.1:8010/ocr/recognize/json \
  -H "Content-Type: application/json" \
  -d "{\"image\": \"$(base64 -w0 page.png)\"}"
```

```json
{
  "results": [[
    {"box": [[9, 15], [133, 15], [133, 35], [9, 35]], "text": "VELOX 123", "confidence": 0.991}
  ]],
  "processing_time": 0.035,
  "image_count": 1
}
```

`box` holds the corners in pixels of the original image. `"use_angle_cls": false` skips the check
for upside-down lines.

You can also upload files as `multipart/form-data`:

- `POST /ocr/recognize/upload` with one `file`
- `POST /ocr/recognize` with any number of `images`

Pages are read one at a time. Images over 4 megapixels are scaled down first.

## Outline an object

`POST /segment_measure` returns the outline of the object at a point. Needs `--sam3-artifact`.

```json
{"image": "data:image/jpeg;base64,…", "point": [0.5, 0.55]}
```

```json
{
  "contour": [[0.4953, 0.201], [0.5674, 0.2161], [0.6426, 0.2814]],
  "iou": 0.987,
  "area": 0.2422,
  "partial": false
}
```

Both examples are shortened. `point` and `contour` are fractions of the width and height, from the
top left. `iou` is the model's estimate of how good the outline is, from 0 to 1. `area` is the
object's share of the image.

A request takes about 95 ms on an RTX 5090.

## Match two photos

`POST /v1/image-match` finds the same points in pairs of photos. Needs `--flexglue-artifact`.

```json
{
  "images": ["data:image/jpeg;base64,…", "data:image/jpeg;base64,…"],
  "pairs": [[0, 1]],
  "max_points": 500
}
```

```json
{
  "object": "list",
  "model": "flexglue",
  "images": [{"width": 1024, "height": 768}, {"width": 1024, "height": 768}],
  "data": [{"pair": [0, 1], "points": [[412.5, 230.1, 398.2, 241.7]]}]
}
```

`pairs` holds positions in `images`. Each point is `[x0, y0, x1, y1]`: a position in the first
photo and the same one in the second, in pixels.

The points are candidates, and some are wrong. To decide whether two photos show the same place,
check how many agree on one geometry, for example with OpenCV's `findFundamentalMat` and RANSAC.

A request can hold up to 64 images, 256 pairs, and 1,500 points per pair.
