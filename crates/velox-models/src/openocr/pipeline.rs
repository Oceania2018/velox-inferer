//! A page from RGB pixels to text: letterbox, detect, crop each region and recognize the crops in
//! batches of one shape.

use std::collections::BTreeMap;
use std::path::Path;

use velox_core::{Backend, Error, Result};

use super::det::OpenOcrDet;
use super::geometry::{self, distance, Region};
use super::image::{Filter, Rgb};
use super::rec_ctc::OpenOcrRecCtc;

/// The detector canvas's side; the image's longer side is scaled to it.
pub const DET_SIDE: usize = 1600;
const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const STD: [f32; 3] = [58.395, 57.12, 57.375];
/// Recognizer input sizes `(width, height)` by aspect ratio 1..=4; wider crops are `32r x 32`.
const LADDER: [(usize, usize); 4] = [(64, 64), (96, 48), (112, 40), (128, 32)];
const MAX_RATIO: usize = 20;
const BATCH: usize = 8;
/// With turning on, a line read below this score is also read upside down.
const UPRIGHT_SCORE: f32 = 0.8;
/// A line this much inside a larger one, whose text already has its text, is a repeat of it.
const REPEAT_SHARE: f32 = 0.7;

/// A recognized region.
#[derive(Clone, Debug)]
pub struct Line {
    pub region: Region,
    pub text: String,
    pub score: f32,
}

pub struct OpenOcr<B: Backend> {
    det: OpenOcrDet<B>,
    rec: OpenOcrRecCtc<B>,
}

impl<B: Backend> OpenOcr<B> {
    /// Loads the repository's `det` and `rec_ctc` directories under `dir`.
    pub fn load(b: &B, dir: &Path) -> Result<Self> {
        Ok(OpenOcr {
            det: OpenOcrDet::load(b, &dir.join("det"))?,
            rec: OpenOcrRecCtc::load(b, &dir.join("rec_ctc"))?,
        })
    }

    /// Every region of `image` in top-left order with its text (empty when nothing readable),
    /// without the pieces that only repeat part of a larger line.
    /// With `turn`, doubtful lines are also read upside down and the surer reading is kept.
    pub fn read(&self, b: &B, image: &Rgb, turn: bool) -> Result<Vec<Line>> {
        let regions = self.detect(b, image)?;
        let mut crops: Vec<Rgb> = in_parallel(&regions, |r| model_input(image, r));
        let mut texts = self.recognize(b, &crops)?;
        if turn {
            let doubtful: Vec<usize> = (0..texts.len()).filter(|&i| texts[i].1 < UPRIGHT_SCORE).collect();
            for &i in &doubtful {
                crops[i] = crops[i].rotate_left().rotate_left();
            }
            let turned: Vec<Rgb> = doubtful.iter().map(|&i| crops[i].clone()).collect();
            for (&i, other) in doubtful.iter().zip(self.recognize(b, &turned)?) {
                if !other.0.is_empty() && other.1 > texts[i].1 {
                    texts[i] = other;
                }
            }
        }
        Ok(without_repeats(
            regions
                .into_iter()
                .zip(texts)
                .map(|(region, (text, score))| Line { region, text, score })
                .collect(),
        ))
    }

    /// Each crop's text and score; crops of one size run together.
    fn recognize(&self, b: &B, crops: &[Rgb]) -> Result<Vec<(String, f32)>> {
        let mut shapes: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for (i, crop) in crops.iter().enumerate() {
            shapes.entry((crop.height, crop.width)).or_default().push(i);
        }
        let mut texts = vec![(String::new(), 0.0f32); crops.len()];
        for ((height, width), members) in shapes {
            for batch in members.chunks(BATCH) {
                let pixels: Vec<f32> = batch
                    .iter()
                    .flat_map(|&i| crops[i].data.iter().map(|&v| (f32::from(v) / 255.0 - 0.5) / 0.5))
                    .collect();
                let columns = self.rec.forward(b, &pixels, batch.len(), height, width)?;
                for (&i, steps) in batch.iter().zip(&columns) {
                    texts[i] = self.rec.decode(steps);
                }
            }
        }
        Ok(texts)
    }

    pub fn detect(&self, b: &B, image: &Rgb) -> Result<Vec<Region>> {
        if image.width == 0
            || image.height == 0
            || image.data.len() != image.width * image.height * 3
        {
            return Err(Error::Shape(format!(
                "openocr: {}x{} image",
                image.width, image.height
            )));
        }
        let ratio = DET_SIDE as f64 / image.width.max(image.height) as f64;
        let side = |v: usize| ((v as f64 * ratio).round_ties_even() as usize).clamp(1, DET_SIDE);
        let (width, height) = (side(image.width), side(image.height));
        let resized = image.resize(width, height, Filter::Bilinear);
        // The image at the top-left of a zero canvas, only as large as the next multiple of the
        // detector's stride: the reference pads to a square, which is all zeros beyond this.
        let (canvas_height, canvas_width) =
            (height.next_multiple_of(32), width.next_multiple_of(32));
        let mut canvas = vec![0f32; canvas_height * canvas_width * 3];
        for (row, out) in resized
            .data
            .chunks_exact(width * 3)
            .zip(canvas.chunks_exact_mut(canvas_width * 3))
        {
            for (i, (&v, o)) in row.iter().zip(out.iter_mut()).enumerate() {
                *o = (f32::from(v) - MEAN[i % 3]) / STD[i % 3];
            }
        }
        let maps = self.det.forward(b, &canvas, canvas_height, canvas_width)?;
        let scale = [
            width as f32 / image.width as f32,
            height as f32 / image.height as f32,
        ];
        Ok(geometry::regions(
            &maps,
            self.det.basis(),
            (height, width),
            scale,
            (image.width, image.height),
        ))
    }
}

/// `lines` without the fragments the detector reports inside a longer line. Suppression by
/// overlap keeps them (a fragment's IoU with its line is small); a fragment goes only if a larger
/// line covers it and reads the same text (see [`repeats`]).
fn without_repeats(lines: Vec<Line>) -> Vec<Line> {
    let area = |l: &Line| geometry::polygon_area(&l.region.quad).abs();
    let letters = |l: &Line| -> Vec<char> {
        l.text
            .chars()
            .filter(|c| !c.is_whitespace())
            .flat_map(char::to_lowercase)
            .collect()
    };
    let texts: Vec<Vec<char>> = lines.iter().map(letters).collect();
    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by(|&a, &b| area(&lines[b]).total_cmp(&area(&lines[a])));
    let mut kept: Vec<usize> = Vec::with_capacity(lines.len());
    for i in order {
        let repeat = kept.iter().any(|&k| {
            geometry::covered_share(&lines[i].region.quad, &lines[k].region.quad) >= REPEAT_SHARE
                && repeats((&texts[i], lines[i].score), (&texts[k], lines[k].score))
        });
        if !repeat {
            kept.push(i);
        }
    }
    kept.sort_unstable();
    let mut keep = kept.into_iter().peekable();
    lines
        .into_iter()
        .enumerate()
        .filter_map(|(i, line)| keep.next_if_eq(&i).map(|_| line))
        .collect()
}

/// Whether dropping `piece` (its text and score) beside `line` loses no reading: `line` has the
/// same text, or nearly (one character in five) and was read at least as surely. A number must
/// match exactly, or a good `2.1` would give way to a `21` in the line.
fn repeats(piece: (&[char], f32), line: (&[char], f32)) -> bool {
    let errors = errors_within(piece.0, line.0);
    let exact = errors == 0;
    let close = errors <= piece.0.len() / 5 && piece.1 <= line.1;
    exact || (close && !piece.0.iter().any(|c| c.is_numeric()))
}

/// The fewest character edits between `piece` and any stretch of `text`.
fn errors_within(piece: &[char], text: &[char]) -> usize {
    // Edit distance of `piece` against the best-matching stretch of `text` (Sellers).
    let mut column: Vec<usize> = (0..=piece.len()).collect();
    let mut best = piece.len();
    for &c in text {
        let mut diagonal = column[0];
        for i in 1..=piece.len() {
            let substituted = diagonal + usize::from(piece[i - 1] != c);
            diagonal = column[i];
            column[i] = substituted.min(column[i] + 1).min(column[i - 1] + 1);
        }
        best = best.min(column[piece.len()]);
    }
    best
}

/// `image` shrunk (Lanczos) to at most `max_pixels`, and the factor it was scaled by.
pub fn cap_pixels(image: Rgb, max_pixels: usize) -> (Rgb, f64) {
    let pixels = image.width * image.height;
    if pixels <= max_pixels {
        return (image, 1.0);
    }
    let scale = (max_pixels as f64 / pixels as f64).sqrt();
    let side = |v: usize| ((v as f64 * scale) as usize).max(1);
    (image.resize(side(image.width), side(image.height), Filter::Lanczos), scale)
}

/// A region's crop, turned upright if tall, resized to its aspect ratio's input size.
fn model_input(image: &Rgb, region: &Region) -> Rgb {
    let q = region.quad;
    let width = distance(q[0], q[1]).max(distance(q[2], q[3])) as usize;
    let height = distance(q[0], q[3]).max(distance(q[1], q[2])) as usize;
    let mut crop = image.crop_quad(&q, width, height).unwrap_or_else(|| Rgb {
        width: 4,
        height: 4,
        data: vec![255; 48],
    });
    if crop.height as f64 / crop.width as f64 >= 1.5 {
        crop = crop.rotate_left();
    }
    let ratio =
        ((crop.width as f64 / crop.height as f64).round_ties_even() as usize).clamp(1, MAX_RATIO);
    let (w, h) = LADDER.get(ratio - 1).copied().unwrap_or((32 * ratio, 32));
    crop.resize(w, h, Filter::Bicubic)
}

/// `f` over `items` on the host's cores, keeping order.
fn in_parallel<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(8);
    let chunk = items.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = items
            .chunks(chunk)
            .map(|part| scope.spawn(|| part.iter().map(&f).collect::<Vec<R>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| {
                h.join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(left: f32, right: f32, text: &str) -> Line {
        let quad = [[left, 0.0], [right, 0.0], [right, 20.0], [left, 20.0]];
        Line {
            region: Region { quad, score: 0.9 },
            text: text.to_string(),
            score: 0.9,
        }
    }

    #[test]
    fn drops_only_the_pieces_a_larger_line_already_reads() {
        let lines = vec![
            line(0.0, 80.0, "Ouration DuraBase"),
            line(0.0, 300.0, "Duration DuraBase Spine Fin"),
            line(100.0, 160.0, "Spine"),
            line(200.0, 260.0, "23MF"),
            line(400.0, 460.0, "Spine"),
            line(210.0, 250.0, "Sp.ne 2.1"),
        ];
        let left: Vec<String> = without_repeats(lines).into_iter().map(|l| l.text).collect();
        assert_eq!(left, ["Duration DuraBase Spine Fin", "23MF", "Spine", "Sp.ne 2.1"]);
    }

    #[test]
    fn keeps_a_surer_reading_and_an_exact_number() {
        let text = |s: &str| -> Vec<char> { s.chars().collect() };
        let line = text("tla21duratuff");
        assert!(repeats((&text("tla21"), 0.99), (&line, 0.5)));
        assert!(!repeats((&text("tla2.1"), 0.4), (&line, 0.9)));
        assert!(repeats((&text("durstuff"), 0.5), (&line, 0.9)));
        assert!(!repeats((&text("durstuff"), 0.95), (&line, 0.9)));
    }
}
