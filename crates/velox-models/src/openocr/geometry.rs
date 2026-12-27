//! From the detector's head maps to text quadrilaterals, as the reference pipeline does it.

use super::det::{DetOutput, COEFFICIENTS, STRIDE};

const SCORE_THRESHOLD: f32 = 0.2;
const NMS_THRESHOLD: f32 = 0.5;
const MAX_CANDIDATES: usize = 2000;
const MIN_BOX_SIDE: f32 = 4.0;
/// Points of a decoded polygon.
const POINTS: usize = COEFFICIENTS;

pub type Point = [f32; 2];

/// One detected text region in original image pixels.
#[derive(Clone, Copy, Debug)]
pub struct Region {
    /// Top-left, top-right, bottom-right, bottom-left.
    pub quad: [Point; 4],
    pub score: f32,
}

struct Candidate {
    polygon: [Point; POINTS],
    low: Point,
    high: Point,
    score: f32,
}

impl Candidate {
    fn area(&self) -> f32 {
        (self.high[0] - self.low[0]).max(0.0) * (self.high[1] - self.low[1]).max(0.0)
    }

    fn iou(&self, other: &Candidate) -> f32 {
        let w = (self.high[0].min(other.high[0]) - self.low[0].max(other.low[0])).max(0.0);
        let h = (self.high[1].min(other.high[1]) - self.low[1].max(other.low[1])).max(0.0);
        let union = self.area() + other.area() - w * h;
        if union > 0.0 {
            w * h / union
        } else {
            0.0
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Scores, decodes and suppresses the head's cells. `content` is the letterboxed image's
/// `(height, width)` on the canvas, `scale` its `[x, y]` scale from the original, `image` the
/// original's `(width, height)`. Regions come back ordered by their top-left corner.
pub fn regions(
    out: &DetOutput,
    basis: &[f32],
    content: (usize, usize),
    scale: [f32; 2],
    image: (usize, usize),
) -> Vec<Region> {
    let (rows, columns) = (
        content.0.div_ceil(STRIDE).min(out.h),
        content.1.div_ceil(STRIDE).min(out.w),
    );
    let mut cells: Vec<(f32, usize)> = (0..rows)
        .flat_map(|y| (0..columns).map(move |x| y * out.w + x))
        .map(|i| (sigmoid(out.dense[i]) * sigmoid(out.sparse[i]), i))
        .filter(|&(score, _)| score > SCORE_THRESHOLD)
        .collect();
    cells.sort_by(|a, b| b.0.total_cmp(&a.0));
    cells.truncate(MAX_CANDIDATES);

    let mut kept: Vec<Candidate> = Vec::new();
    for (score, i) in cells {
        let coefficients = &out.coefficients[i * COEFFICIENTS..][..COEFFICIENTS];
        let location = [(i % out.w) as f32, (i / out.w) as f32];
        let mut candidate = Candidate {
            polygon: [[0.0; 2]; POINTS],
            low: [f32::INFINITY; 2],
            high: [f32::NEG_INFINITY; 2],
            score,
        };
        for (p, point) in candidate.polygon.iter_mut().enumerate() {
            for axis in 0..2 {
                let offset: f32 = coefficients
                    .iter()
                    .enumerate()
                    .map(|(k, &c)| c * basis[k * 2 * POINTS + 2 * p + axis])
                    .sum();
                point[axis] = (offset + location[axis]) * STRIDE as f32;
                candidate.low[axis] = candidate.low[axis].min(point[axis]);
                candidate.high[axis] = candidate.high[axis].max(point[axis]);
            }
        }
        // Greedy suppression in score order.
        if kept.iter().all(|k| k.iou(&candidate) <= NMS_THRESHOLD) {
            kept.push(candidate);
        }
    }

    let limit = [content.1 as f32 - 1.0, content.0 as f32 - 1.0];
    let bounds = [image.0 as f32 - 1.0, image.1 as f32 - 1.0];
    let mut found: Vec<Region> = kept
        .iter()
        .filter(|c| (0..2).all(|a| c.high[a] - c.low[a] >= MIN_BOX_SIDE))
        .filter_map(|c| {
            let points: Vec<Point> = c
                .polygon
                .iter()
                .map(|p| {
                    std::array::from_fn(|a| {
                        (p[a].clamp(0.0, limit[a]) / scale[a]).clamp(0.0, bounds[a])
                    })
                })
                .collect();
            quad(&points, bounds).map(|quad| Region {
                quad,
                score: c.score,
            })
        })
        .collect();
    found.sort_by(|a, b| {
        a.quad[0][1]
            .total_cmp(&b.quad[0][1])
            .then(a.quad[0][0].total_cmp(&b.quad[0][0]))
    });
    found
}

pub fn distance(a: Point, b: Point) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// The share of the convex quad `small` that lies inside the convex quad `large`, 0 to 1.
pub fn covered_share(small: &[Point; 4], large: &[Point; 4]) -> f32 {
    let area = polygon_area(small).abs();
    if area <= 0.0 {
        return 0.0;
    }
    // Sutherland-Hodgman: clip `small` by each edge of `large`, whichever way `large` winds.
    let winding = polygon_area(large).signum();
    let mut inside = small.to_vec();
    for e in 0..4 {
        let (a, b) = (large[e], large[(e + 1) % 4]);
        let mut clipped = Vec::with_capacity(inside.len() + 1);
        for i in 0..inside.len() {
            let (p, q) = (inside[i], inside[(i + 1) % inside.len()]);
            let (dp, dq) = (cross(a, b, p) * winding, cross(a, b, q) * winding);
            if dp >= 0.0 {
                clipped.push(p);
            }
            if (dp >= 0.0) != (dq >= 0.0) {
                let t = dp / (dp - dq);
                clipped.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
            }
        }
        inside = clipped;
        if inside.is_empty() {
            return 0.0;
        }
    }
    (polygon_area(&inside).abs() / area).min(1.0)
}

/// Signed area (shoelace).
pub fn polygon_area(points: &[Point]) -> f32 {
    (0..points.len())
        .map(|i| {
            let (p, q) = (points[i], points[(i + 1) % points.len()]);
            p[0] * q[1] - q[0] * p[1]
        })
        .sum::<f32>()
        / 2.0
}

/// The minimum-area rectangle of `points` as TL, TR, BR, BL; `None` if it is under 2 pixels.
fn quad(points: &[Point], bounds: Point) -> Option<[Point; 4]> {
    let mut corners = min_area_rect(&convex_hull(points))?;
    if distance(corners[0], corners[1]).min(distance(corners[1], corners[2])) < 2.0 {
        return None;
    }
    corners.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let (mut left, mut right) = ([corners[0], corners[1]], [corners[2], corners[3]]);
    left.sort_by(|a, b| a[1].total_cmp(&b[1]));
    right.sort_by(|a, b| a[1].total_cmp(&b[1]));
    let quad = [left[0], right[0], right[1], left[1]]
        .map(|p| [p[0].clamp(0.0, bounds[0]), p[1].clamp(0.0, bounds[1])]);
    let width = distance(quad[0], quad[1]).max(distance(quad[2], quad[3]));
    let height = distance(quad[0], quad[3]).max(distance(quad[1], quad[2]));
    let twice_area: f32 = (0..4)
        .map(|i| cross([0.0, 0.0], quad[i], quad[(i + 1) % 4]))
        .sum();
    (width.min(height) >= 2.0 && twice_area.abs() >= 2.0).then_some(quad)
}

fn cross(o: Point, a: Point, b: Point) -> f32 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// Andrew's monotone chain, without collinear points.
fn convex_hull(points: &[Point]) -> Vec<Point> {
    let mut sorted = points.to_vec();
    sorted.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    sorted.dedup();
    if sorted.len() < 3 {
        return sorted;
    }
    let mut hull: Vec<Point> = Vec::with_capacity(sorted.len() * 2);
    for pass in 0..2 {
        let start = hull.len();
        for i in 0..sorted.len() {
            let p = sorted[if pass == 0 { i } else { sorted.len() - 1 - i }];
            while hull.len() >= start + 2
                && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
            {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
    }
    hull
}

/// The smallest rectangle around a convex polygon has a side along one of its edges.
fn min_area_rect(hull: &[Point]) -> Option<[Point; 4]> {
    if hull.len() < 3 {
        return None;
    }
    let mut best: Option<(f32, [Point; 4])> = None;
    for i in 0..hull.len() {
        let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
        let length = distance(a, b);
        if length <= 0.0 {
            continue;
        }
        let u = [(b[0] - a[0]) / length, (b[1] - a[1]) / length];
        let v = [-u[1], u[0]];
        let (mut u0, mut u1, mut v0, mut v1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for p in hull {
            let (pu, pv) = (p[0] * u[0] + p[1] * u[1], p[0] * v[0] + p[1] * v[1]);
            (u0, u1, v0, v1) = (u0.min(pu), u1.max(pu), v0.min(pv), v1.max(pv));
        }
        let area = (u1 - u0) * (v1 - v0);
        if best.is_none_or(|(smallest, _)| area < smallest) {
            let at = |pu: f32, pv: f32| [pu * u[0] + pv * v[0], pu * u[1] + pv * v[1]];
            best = Some((area, [at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)]));
        }
    }
    best.map(|(_, corners)| corners)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measures_how_much_of_a_quad_another_covers() {
        let large = [[0.0, 0.0], [100.0, 0.0], [100.0, 20.0], [0.0, 20.0]];
        let half = [[90.0, 0.0], [110.0, 0.0], [110.0, 20.0], [90.0, 20.0]];
        let apart = [[0.0, 30.0], [10.0, 30.0], [10.0, 40.0], [0.0, 40.0]];
        assert!((covered_share(&half, &large) - 0.5).abs() < 1e-3);
        assert!((covered_share(&large, &large) - 1.0).abs() < 1e-3);
        assert_eq!(covered_share(&apart, &large), 0.0);
        let reversed = [large[0], large[3], large[2], large[1]];
        assert!((covered_share(&half, &reversed) - 0.5).abs() < 1e-3);
    }

    #[test]
    fn orders_a_rotated_rectangle_from_its_top_left() {
        let points = [
            [10.0, 20.0],
            [50.0, 30.0],
            [48.0, 38.0],
            [8.0, 28.0],
            [30.0, 29.0],
        ];
        let q = quad(&points, [100.0, 100.0]).unwrap();
        for (got, want) in q
            .iter()
            .zip([[10.0, 20.0], [50.0, 30.0], [48.0, 38.0], [8.0, 28.0]])
        {
            assert!(distance(*got, want) < 0.5, "{q:?}");
        }
        assert!(quad(&[[0.0, 0.0], [10.0, 0.0], [5.0, 0.0]], [100.0, 100.0]).is_none());
    }
}
