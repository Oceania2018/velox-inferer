//! The reference pipeline's image operations on RGB8, on the host: Pillow's antialiased resize
//! and OpenCV's cubic perspective crop.

/// An interleaved RGB8 image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// Pillow's resampling filters.
#[derive(Clone, Copy, Debug)]
pub enum Filter {
    Bilinear,
    Bicubic,
    Lanczos,
}

impl Filter {
    fn support(self) -> f64 {
        match self {
            Filter::Bilinear => 1.0,
            Filter::Bicubic => 2.0,
            Filter::Lanczos => 3.0,
        }
    }

    fn weight(self, x: f64) -> f64 {
        let x = x.abs();
        match self {
            Filter::Bilinear => (1.0 - x).max(0.0),
            Filter::Lanczos => {
                let sinc = |v: f64| if v == 0.0 { 1.0 } else { v.sin() / v };
                let v = x * std::f64::consts::PI;
                if x < 3.0 {
                    sinc(v) * sinc(v / 3.0)
                } else {
                    0.0
                }
            }
            Filter::Bicubic => {
                const A: f64 = -0.5;
                if x < 1.0 {
                    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * A
                } else {
                    0.0
                }
            }
        }
    }
}

const PRECISION: u32 = 22;

/// Per output position: the first input position and fixed-point weights. The filter widens
/// when downscaling.
fn taps(input: usize, output: usize, filter: Filter) -> Vec<(usize, Vec<i64>)> {
    let scale = input as f64 / output as f64;
    let stretch = scale.max(1.0);
    let support = filter.support() * stretch;
    (0..output)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let first = ((center - support + 0.5) as i64).max(0) as usize;
            let end = ((center + support + 0.5) as i64).min(input as i64) as usize;
            let raw: Vec<f64> = (first..end)
                .map(|j| filter.weight((j as f64 - center + 0.5) / stretch))
                .collect();
            let total: f64 = raw.iter().sum();
            let fixed = raw
                .iter()
                .map(|w| {
                    let w = if total != 0.0 { w / total } else { *w };
                    (w * f64::from(1u32 << PRECISION)).round() as i64
                })
                .collect();
            (first, fixed)
        })
        .collect()
}

fn clip(sum: i64) -> u8 {
    (sum >> PRECISION).clamp(0, 255) as u8
}

impl Rgb {
    /// Pillow's `resize`: a horizontal pass, then a vertical one.
    pub fn resize(&self, width: usize, height: usize, filter: Filter) -> Rgb {
        let half = 1i64 << (PRECISION - 1);
        let wide = if width == self.width {
            self.clone()
        } else {
            let columns = taps(self.width, width, filter);
            let mut data = vec![0u8; width * self.height * 3];
            for (row, out) in self
                .data
                .chunks_exact(self.width * 3)
                .zip(data.chunks_exact_mut(width * 3))
            {
                for ((first, weights), pixel) in columns.iter().zip(out.chunks_exact_mut(3)) {
                    let mut sum = [half; 3];
                    for (source, &w) in row[first * 3..].chunks_exact(3).zip(weights) {
                        for c in 0..3 {
                            sum[c] += i64::from(source[c]) * w;
                        }
                    }
                    for c in 0..3 {
                        pixel[c] = clip(sum[c]);
                    }
                }
            }
            Rgb {
                width,
                height: self.height,
                data,
            }
        };
        if height == wide.height {
            return wide;
        }
        let rows = taps(wide.height, height, filter);
        let stride = width * 3;
        let mut data = vec![0u8; stride * height];
        let mut sum = vec![0i64; stride];
        for ((first, weights), out) in rows.iter().zip(data.chunks_exact_mut(stride)) {
            sum.fill(half);
            for (row, &w) in wide.data[first * stride..]
                .chunks_exact(stride)
                .zip(weights)
            {
                for (s, &v) in sum.iter_mut().zip(row) {
                    *s += i64::from(v) * w;
                }
            }
            for (o, &s) in out.iter_mut().zip(&sum) {
                *o = clip(s);
            }
        }
        Rgb {
            width,
            height,
            data,
        }
    }

    /// OpenCV's `warpPerspective` with `INTER_CUBIC` and `BORDER_REPLICATE`: the quadrilateral
    /// `quad` (top-left, top-right, bottom-right, bottom-left) as a `width x height` image.
    /// `None` when the quadrilateral has no perspective mapping.
    pub fn crop_quad(&self, quad: &[[f32; 2]; 4], width: usize, height: usize) -> Option<Rgb> {
        let m = homography(
            [
                [0.0, 0.0],
                [width as f64, 0.0],
                [width as f64, height as f64],
                [0.0, height as f64],
            ],
            quad.map(|p| [f64::from(p[0]), f64::from(p[1])]),
        )?;
        // OpenCV samples at 1/32 pixel with its cubic (a = -0.75).
        let kernel: Vec<[f32; 4]> = (0..32)
            .map(|i| {
                const A: f32 = -0.75;
                let x = i as f32 / 32.0;
                let c0 = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
                let c1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
                let c2 = ((A + 2.0) * (1.0 - x) - (A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
                [c0, c1, c2, 1.0 - c0 - c1 - c2]
            })
            .collect();
        let mut data = vec![0u8; width * height * 3];
        for (i, pixel) in data.chunks_exact_mut(3).enumerate() {
            let (x, y) = ((i % width) as f64, (i / width) as f64);
            let w = m[6] * x + m[7] * y + 1.0;
            let w = if w != 0.0 { 32.0 / w } else { 0.0 };
            let fx = ((m[0] * x + m[1] * y + m[2]) * w)
                .clamp(-1e9, 1e9)
                .round_ties_even() as i64;
            let fy = ((m[3] * x + m[4] * y + m[5]) * w)
                .clamp(-1e9, 1e9)
                .round_ties_even() as i64;
            let (sx, sy) = (fx >> 5, fy >> 5);
            let (kx, ky) = (kernel[(fx & 31) as usize], kernel[(fy & 31) as usize]);
            let mut sum = [0f32; 3];
            for (j, wy) in ky.iter().enumerate() {
                let row = (sy + j as i64 - 1).clamp(0, self.height as i64 - 1) as usize;
                for (k, wx) in kx.iter().enumerate() {
                    let column = (sx + k as i64 - 1).clamp(0, self.width as i64 - 1) as usize;
                    let source = &self.data[(row * self.width + column) * 3..][..3];
                    for c in 0..3 {
                        sum[c] += f32::from(source[c]) * wy * wx;
                    }
                }
            }
            for c in 0..3 {
                pixel[c] = sum[c].round().clamp(0.0, 255.0) as u8;
            }
        }
        Some(Rgb {
            width,
            height,
            data,
        })
    }

    /// NumPy's `rot90`: a quarter turn counter-clockwise.
    pub fn rotate_left(&self) -> Rgb {
        let (width, height) = (self.height, self.width);
        let mut data = vec![0u8; self.data.len()];
        for (i, pixel) in data.chunks_exact_mut(3).enumerate() {
            let (x, y) = (i % width, i / width);
            let source = (x * self.width + (self.width - 1 - y)) * 3;
            pixel.copy_from_slice(&self.data[source..source + 3]);
        }
        Rgb {
            width,
            height,
            data,
        }
    }
}

/// `[h00 h01 h02 h10 h11 h12 h20 h21]` (with `h22 = 1`) taking each `from` point to its `to`
/// point, by Gaussian elimination.
fn homography(from: [[f64; 2]; 4], to: [[f64; 2]; 4]) -> Option<[f64; 8]> {
    let mut a = [[0f64; 9]; 8];
    for (i, ([x, y], [u, v])) in from.into_iter().zip(to).enumerate() {
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -x * u, -y * u, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -x * v, -y * v, v];
    }
    for col in 0..8 {
        let pivot = (col..8).max_by(|&p, &q| a[p][col].abs().total_cmp(&a[q][col].abs()))?;
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        let lead = a[col];
        for (r, row) in a.iter_mut().enumerate() {
            if r != col {
                let factor = row[col] / lead[col];
                for (v, l) in row.iter_mut().zip(lead).skip(col) {
                    *v -= factor * l;
                }
            }
        }
    }
    Some(std::array::from_fn(|i| a[i][8] / a[i][i]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(width: usize, height: usize) -> Rgb {
        Rgb {
            width,
            height,
            data: (0..width * height * 3).map(|i| (i % 251) as u8).collect(),
        }
    }

    #[test]
    fn same_size_resize_and_axis_aligned_crop_copy_pixels() {
        let image = ramp(7, 5);
        assert_eq!(image.resize(7, 5, Filter::Bicubic), image);
        let quad = [[0.0, 0.0], [7.0, 0.0], [7.0, 5.0], [0.0, 5.0]];
        assert_eq!(image.crop_quad(&quad, 7, 5), Some(image.clone()));
    }

    #[test]
    fn four_left_turns_restore_the_image() {
        let image = ramp(3, 2);
        let once = image.rotate_left();
        assert_eq!((once.width, once.height), (2, 3));
        assert_eq!(once.data[..3], image.data[6..9]);
        assert_eq!(once.rotate_left().rotate_left().rotate_left(), image);
    }
}
