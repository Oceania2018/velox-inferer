//! OpenOCR v2 beside the chat model, behind the JSON API of the PP-OCRv6 service it replaces
//! (`POST /ocr/recognize/json`, and the uploads `/ocr/recognize/upload` and `/ocr/recognize`):
//! the same request fields, response shapes, size cap, reading order and `{"detail": ...}` errors.
//!
//! Request threads parse and decode the image; one engine thread owns the model and reads one
//! page at a time.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Mutex;
use std::time::Instant;

use serde_json::{json, Value};
use velox_core::{Backend, Error, Result};
use velox_models::openocr::image::Rgb;
use velox_models::openocr::pipeline::{cap_pixels, Line, OpenOcr};
use velox_serve::residency;
use velox_serve::systemone::{multipart_boundary, multipart_files};

use crate::select::Selected;

/// Larger images are shrunk to this before reading; boxes are reported in original pixels.
const MAX_PIXELS: usize = 4_000_000;
/// Larger ones are refused from their header, undecoded.
const MAX_DECODE_PIXELS: u64 = 178_956_970;

struct Job {
    image: Rgb,
    turn: bool,
    reply: Sender<std::result::Result<Vec<Line>, String>>,
}

/// Device memory reading pages adds to the process (RTX 5090: 450 MiB over 30 pages, 323 MiB of
/// it buffers at the detector's largest canvas): the chat engine leaves it unallocated (`EngineConfig::side_request_bytes`).
pub(crate) const REQUEST_BYTES: usize = 512 << 20;

pub(crate) struct OcrService {
    tx: Mutex<Sender<Job>>,
    model_id: String,
    engine: std::thread::JoinHandle<()>,
}

impl OcrService {
    /// Loads `dir` (the repository's `det` and `rec_ctc`) on a new engine thread and returns
    /// once it is warmed up.
    pub(crate) fn start(sel: Selected, dir: PathBuf, model_id: String) -> Result<Self> {
        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<()>>();
        let id = model_id.clone();
        let engine = std::thread::Builder::new()
            .name("ocr-engine".into())
            .spawn(move || {
                let r = match sel {
                    Selected::Cpu(b) => engine(&b, &id, &dir, rx, &ready_tx),
                    #[cfg(feature = "cuda")]
                    Selected::Cuda(b) => engine(&b, &id, &dir, rx, &ready_tx),
                };
                if let Err(e) = r {
                    eprintln!("[ocr] engine stopped: {e}");
                    let _ = ready_tx.send(Err(e));
                }
            })
            .map_err(|e| Error::Backend(format!("ocr engine thread: {e}")))?;
        ready_rx
            .recv()
            .map_err(|_| Error::Backend("ocr engine exited during load".into()))??;
        Ok(OcrService { tx: Mutex::new(tx), model_id, engine })
    }

    fn recognize(&self, body: &[u8]) -> std::result::Result<Value, (u16, String)> {
        let started = Instant::now();
        let request: Value = serde_json::from_slice(body).map_err(|e| (422, format!("invalid JSON: {e}")))?;
        let encoded = request["image"].as_str().ok_or((422, "field 'image' must be a base64 string".to_string()))?;
        let turn = request["use_angle_cls"].as_bool().unwrap_or(true);
        let (image, scale) = decode(encoded).map_err(|m| (400, m))?;
        let regions = self.read(image, scale, turn)?;
        Ok(json!({"results": [regions], "processing_time": started.elapsed().as_secs_f64(), "image_count": 1}))
    }

    /// One decoded page's regions, read on the engine thread.
    fn read(&self, image: Rgb, scale: f64, turn: bool) -> std::result::Result<Vec<Value>, (u16, String)> {
        let started = Instant::now();
        let (width, height) = (image.width, image.height);
        let stopped = || (500, "OCR failed: the engine stopped".to_string());
        let _running = residency::running(&self.model_id);
        let (reply, result) = mpsc::channel();
        let sent = self.tx.lock().map_err(|_| stopped())?.send(Job { image, turn, reply });
        sent.map_err(|_| stopped())?;
        let lines = result.recv().map_err(|_| stopped())?.map_err(|e| (500, format!("OCR failed: {e}")))?;

        let regions = results(lines, scale);
        let millis = started.elapsed().as_secs_f64() * 1e3;
        eprintln!("[ocr] {width}x{height}: {} regions in {millis:.0} ms", regions.len());
        Ok(regions)
    }

    fn recognize_form(&self, content_type: &str, body: &[u8], single: bool) -> std::result::Result<Value, (u16, String)> {
        let started = Instant::now();
        let form = Form::parse(content_type, body, single).map_err(|m| (422, m))?;
        let mut pages = Vec::with_capacity(form.files.len());
        for (name, bytes) in &form.files {
            let (image, scale) = decode_bytes(bytes).map_err(|m| (400, format!("Failed to read image ({name}): {m}")))?;
            pages.push(self.read(image, scale, form.turn)?);
        }
        let seconds = started.elapsed().as_secs_f64();
        if !single {
            return Ok(json!({"results": pages, "processing_time": seconds, "image_count": form.files.len()}));
        }
        let details = pages.pop().unwrap_or_default();
        let texts: Vec<Value> = details.iter().map(|r| r["text"].clone()).collect();
        Ok(json!({"filename": form.files[0].0, "texts": texts, "details": details, "processing_time": seconds}))
    }
}

/// An upload's image files, as `(filename, bytes)`, and its `use_angle_cls` field.
struct Form<'a> {
    files: Vec<(String, &'a [u8])>,
    turn: bool,
}

impl<'a> Form<'a> {
    fn parse(content_type: &str, body: &'a [u8], single: bool) -> std::result::Result<Self, String> {
        let boundary = multipart_boundary(content_type).ok_or("expected a multipart/form-data body")?;
        let field = if single { "file" } else { "images" };
        let mut form = Form { files: Vec::new(), turn: true };
        for part in multipart_files(body, &boundary).map_err(|_| "malformed multipart body")? {
            if part.name == field {
                let name = part.filename.filter(|n| !n.is_empty()).ok_or(format!("field '{field}' must be a file"))?;
                form.files.push((name, part.data));
            } else if part.name == "use_angle_cls" {
                let value = String::from_utf8_lossy(part.data).trim().to_ascii_lowercase();
                form.turn = !matches!(value.as_str(), "false" | "0" | "off" | "no");
            }
        }
        if form.files.is_empty() || (single && form.files.len() > 1) {
            let count = if single { "one" } else { "at least one" };
            return Err(format!("expected {count} '{field}' file"));
        }
        Ok(form)
    }
}

/// The request's image, capped at [`MAX_PIXELS`], and the factor it was scaled by.
fn decode(encoded: &str) -> std::result::Result<(Rgb, f64), String> {
    let bytes = velox_frontend::image::decode_base64(encoded).map_err(|e| format!("Invalid base64 image: {e}"))?;
    if bytes.is_empty() {
        return Err("Empty image payload".into());
    }
    decode_bytes(&bytes)
}

/// An encoded image file, capped like [`decode`].
fn decode_bytes(bytes: &[u8]) -> std::result::Result<(Rgb, f64), String> {
    let failed = |e: Error| format!("Failed to decode image: {e}");
    let (w, h) = velox_frontend::image::image_dimensions(bytes).map_err(failed)?;
    if u64::from(w) * u64::from(h) > MAX_DECODE_PIXELS {
        return Err(format!("Failed to decode image: {w}x{h} exceeds {MAX_DECODE_PIXELS} pixels"));
    }
    let (data, width, height) = velox_frontend::image::decode_bytes(bytes).map_err(failed)?;
    Ok(cap_pixels(Rgb { width, height, data }, MAX_PIXELS))
}

/// The response's regions: the readable lines in PaddleOCR's reading order, their corners in
/// whole original pixels.
fn results(mut lines: Vec<Line>, scale: f64) -> Vec<Value> {
    lines.retain(|l| !l.text.is_empty());
    reading_order(&mut lines, |l| l.region.quad[0]);
    lines
        .iter()
        .map(|l| {
            let corners = l.region.quad.map(|p| p.map(|v| (f64::from(v).round() / scale).round()));
            json!({"box": corners, "text": l.text, "confidence": l.score})
        })
        .collect()
}

/// PaddleOCR's `sorted_boxes`: by top-left corner `(y, x)`, then neighbours less than 10 pixels
/// apart in height are ordered left to right.
fn reading_order<T>(items: &mut [T], corner: impl Fn(&T) -> [f32; 2]) {
    items.sort_by(|a, b| {
        let (a, b) = (corner(a), corner(b));
        a[1].total_cmp(&b[1]).then(a[0].total_cmp(&b[0]))
    });
    for i in 1..items.len() {
        for j in (0..i).rev() {
            let (above, below) = (corner(&items[j]), corner(&items[j + 1]));
            if (below[1] - above[1]).abs() < 10.0 && below[0] < above[0] {
                items.swap(j, j + 1);
            } else {
                break;
            }
        }
    }
}

fn engine<B: Backend>(
    b: &B,
    model_id: &str,
    dir: &std::path::Path,
    rx: Receiver<Job>,
    ready: &Sender<Result<()>>,
) -> Result<()> {
    let before = b.device_in_use();
    let change = residency::load(before);
    let model = OpenOcr::load(b, dir)?;
    let after = b.device_in_use();
    // Its weights are not counted as they load: what the card's use grew by.
    let bytes = after.unwrap_or(0).saturating_sub(before.unwrap_or(0)) as u64;
    residency::loaded(model_id, "ocr", bytes, 0, change, after);
    // A blank page compiles and sizes the detector's path before the first request.
    let blank = Rgb { width: 1600, height: 1200, data: vec![255; 1600 * 1200 * 3] };
    model.read(b, &blank, true)?;
    // The warm-up's buffers go back to the device, so that the chat engine, sizing its memory
    // next, counts the weights once and a page's buffers once (REQUEST_BYTES).
    b.release_unused_memory()?;
    let _ = ready.send(Ok(()));
    for job in rx {
        // A bug met on one page must not end the thread, which would end the process.
        let read = catch_unwind(AssertUnwindSafe(|| model.read(b, &job.image, job.turn)));
        let result = match read {
            Ok(r) => r.map_err(|e| e.to_string()),
            Err(_) => Err("internal error".into()),
        };
        let failed = result.is_err();
        let _ = job.reply.send(result);
        if failed {
            // A device that no longer synchronizes is lost.
            b.synchronize()?;
        }
    }
    Ok(())
}

impl velox_serve::SideService for OcrService {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn chat(&self, _request: &Value) -> std::result::Result<Value, velox_serve::ApiError> {
        Err(velox_serve::ApiError::invalid(format!("{} reads images at /ocr/recognize/json", self.model_id)))
    }

    fn ocr(&self, request: &[u8]) -> Option<(u16, Value)> {
        Some(match self.recognize(request) {
            Ok(body) => (200, body),
            Err((status, detail)) => (status, json!({"detail": detail})),
        })
    }

    fn ocr_form(&self, content_type: &str, body: &[u8], single: bool) -> Option<(u16, Value)> {
        Some(match self.recognize_form(content_type, body, single) {
            Ok(body) => (200, body),
            Err((status, detail)) => (status, json!({"detail": detail})),
        })
    }

    fn lost(&self) -> Option<String> {
        self.engine.is_finished().then(|| "the OCR engine stopped".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::{reading_order, Form};

    fn body(parts: &[(&str, &str)]) -> Vec<u8> {
        let mut out = String::new();
        for (disposition, value) in parts {
            out += &format!("--x\r\nContent-Disposition: form-data; {disposition}\r\n\r\n{value}\r\n");
        }
        (out + "--x--\r\n").into_bytes()
    }

    #[test]
    fn reads_an_uploads_files_and_angle_flag() {
        let kind = "multipart/form-data; boundary=x";
        let sent = body(&[
            ("name=\"images\"; filename=\"a.png\"", "A"),
            ("name=\"use_angle_cls\"", "False"),
            ("name=\"images\"; filename=\"b.png\"", "B"),
        ]);
        let form = Form::parse(kind, &sent, false).unwrap();
        assert_eq!(form.files, [("a.png".to_string(), &b"A"[..]), ("b.png".to_string(), &b"B"[..])]);
        assert!(!form.turn);
        assert!(Form::parse(kind, &sent, true).is_err(), "no 'file' field");
        assert!(Form::parse("application/json", &sent, false).is_err());
    }

    #[test]
    fn orders_a_row_left_to_right_despite_small_height_differences() {
        let mut boxes = [[50.0, 10.0], [0.0, 40.0], [10.0, 15.0], [30.0, 12.0]];
        reading_order(&mut boxes, |b| *b);
        assert_eq!(boxes, [[10.0, 15.0], [30.0, 12.0], [50.0, 10.0], [0.0, 40.0]]);
    }
}
