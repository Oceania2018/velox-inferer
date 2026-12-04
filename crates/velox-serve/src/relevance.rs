//! `POST /v1/image-relevance`: which of up to a few hundred images match a description.
//!
//! The coarse stage is the engine's FG-CLIP 2 (`ChatEngine::relevance_coarse`: one logit per
//! image); its top `coarse_top_k` go to the fine stage, one System One `noul` question with
//! `each_image` over them (the description and question once, a scoring window per image), whose
//! `P(true)` decides relevance. Same request and response as the PyTorch service it replaces
//! (qwen-llm-inferencer's image-relevance/server.py), so its clients and evaluation work as is.
//!
//! Request: `multipart/form-data` with `query` (text; repeat it for several descriptions, up to
//! `VELOX_IR_MAX_QUERIES`), `image` parts (binary, repeated; results index them in order) and
//! optional `coarse_top_k` (default 32), `coarse_min_score` (sigmoid
//! floor for the fine stage), `fine` (default true), `threshold` (default 0.5) and
//! `max_num_patches` (16x16 patches per image, default 1024).
//!
//! One `query`: the PyTorch service's response. Several: the images are encoded once, each
//! description gets its own coarse ranking and fine stage (run side by side), and the response is
//! `{"queries": [<per description: query, results, relevant_indices, ...>], "timings_ms": ...}`.

use serde_json::{json, Value};

use crate::systemone::{multipart_boundary, multipart_parts};
use crate::ApiError;

/// Most images one request takes (`VELOX_IR_MAX_IMAGES`, default 264).
pub fn max_images() -> usize {
    env_usize("VELOX_IR_MAX_IMAGES", 264)
}

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Most descriptions one request takes (`VELOX_IR_MAX_QUERIES`, default 8).
pub fn max_queries() -> usize {
    env_usize("VELOX_IR_MAX_QUERIES", 8).max(1)
}

const MAX_IMAGE_BYTES: usize = 8 << 20;

pub struct Request<'a> {
    /// The descriptions, in request order (at least one).
    pub queries: Vec<String>,
    pub images: Vec<&'a [u8]>,
    pub coarse_top_k: usize,
    pub coarse_min_score: Option<f32>,
    pub fine: bool,
    pub threshold: f32,
    pub max_num_patches: usize,
}

fn bad(message: impl Into<String>) -> ApiError {
    ApiError::invalid(message)
}

/// Parses the multipart body.
pub fn parse<'a>(content_type: &str, body: &'a [u8]) -> Result<Request<'a>, ApiError> {
    let boundary = multipart_boundary(content_type)
        .ok_or_else(|| bad("send multipart/form-data with query and image parts"))?;
    let mut r = Request {
        queries: Vec::new(),
        images: Vec::new(),
        coarse_top_k: 32,
        coarse_min_score: None,
        fine: true,
        threshold: 0.5,
        max_num_patches: 1024,
    };
    let text = |name: &str, data: &[u8]| -> Result<String, ApiError> {
        String::from_utf8(data.to_vec()).map_err(|_| bad(format!("{name} is not UTF-8")))
    };
    let num = |name: &str, data: &[u8]| -> Result<f64, ApiError> {
        text(name, data)?
            .trim()
            .parse::<f64>()
            .map_err(|_| bad(format!("{name} must be a number")))
    };
    for (name, data) in multipart_parts(body, &boundary)? {
        match name.as_str() {
            "query" | "queries" => r.queries.push(text("query", data)?),
            "image" | "images" => {
                if data.len() > MAX_IMAGE_BYTES {
                    return Err(ApiError {
                        status: 413,
                        ..bad(format!("image[{}]: exceeds {MAX_IMAGE_BYTES} bytes", r.images.len()))
                    });
                }
                r.images.push(data)
            }
            "coarse_top_k" => {
                let k = num(&name, data)?;
                if !(0.0..=256.0).contains(&k) || k.fract() != 0.0 {
                    return Err(bad("coarse_top_k must be an integer in [0, 256]"));
                }
                r.coarse_top_k = k as usize;
            }
            "coarse_min_score" => {
                let s = text(&name, data)?;
                if !s.trim().is_empty() {
                    r.coarse_min_score = Some(num(&name, data)? as f32);
                }
            }
            "fine" => {
                r.fine = match text(&name, data)?.trim().to_ascii_lowercase().as_str() {
                    "true" | "1" | "yes" | "on" => true,
                    "false" | "0" | "no" | "off" => false,
                    _ => return Err(bad("fine must be true or false")),
                }
            }
            "threshold" => {
                let t = num(&name, data)?;
                if !(0.0..=1.0).contains(&t) {
                    return Err(bad("threshold must be in [0, 1]"));
                }
                r.threshold = t as f32;
            }
            "max_num_patches" => {
                let n = num(&name, data)?;
                if !(64.0..=4096.0).contains(&n) || n.fract() != 0.0 {
                    return Err(bad("max_num_patches must be an integer in [64, 4096]"));
                }
                r.max_num_patches = n as usize;
            }
            // Accepted for compatibility: velox always judges in one each_image request.
            "fine_mode" => {}
            _ => {}
        }
    }
    if r.queries.is_empty() {
        return Err(bad("send at least one query part"));
    }
    if r.queries.len() > max_queries() {
        return Err(bad(format!("at most {} queries, got {}", max_queries(), r.queries.len())));
    }
    for (i, q) in r.queries.iter().enumerate() {
        if q.trim().is_empty() || q.chars().count() > 2000 {
            let which = if r.queries.len() > 1 { format!("query[{i}]") } else { "query".into() };
            return Err(bad(format!("{which} must have 1 to 2000 characters")));
        }
    }
    if r.images.is_empty() {
        return Err(bad("send at least one image part"));
    }
    if r.images.len() > max_images() {
        return Err(ApiError {
            status: 413,
            ..bad(format!("at most {} images, got {}", max_images(), r.images.len()))
        });
    }
    Ok(r)
}

/// The System One question the fine stage asks of every candidate (`VELOX_IR_FINE_*` override).
pub fn fine_request(query: &str, model: &str) -> Value {
    let env = |k: &str, d: &str| {
        std::env::var(k)
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| d.to_string())
    };
    json!({
        "model": model,
        "state": format!("The user's description:\n{query}"),
        "questions": {"relevant": {
            "type": "noul",
            "instructions": env("VELOX_IR_FINE_INSTRUCTIONS",
                "Is this image relevant to the user's description above? Judge only by what is visible in the image."),
            "criteria": {
                "true": env("VELOX_IR_FINE_CRITERIA_TRUE", "the image shows what the description is about"),
                "false": env("VELOX_IR_FINE_CRITERIA_FALSE",
                    "the image shows something else, or only shares a minor detail with the description"),
            },
            "each_image": true,
        }},
    })
}

/// Indexes of the images to judge: the top `k` by logit, above the sigmoid floor.
pub fn candidates(logits: &[f32], k: usize, min_score: Option<f32>) -> (Vec<usize>, Vec<usize>) {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    let picked = order
        .iter()
        .copied()
        .take(k)
        .filter(|&i| min_score.is_none_or(|m| sigmoid(logits[i]) >= m))
        .collect();
    (order, picked)
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn round4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

/// The response body: every image with its coarse logit, score and rank, and the fine stage's
/// `relevance` (P(true)) for the judged ones; judged images first by relevance, then the rest by
/// coarse rank.
pub fn results(
    logits: &[f32],
    order: &[usize],
    judged: &[(usize, f32)],
    threshold: f32,
) -> (Vec<Value>, Vec<usize>) {
    let mut rank = vec![0usize; logits.len()];
    for (r, &i) in order.iter().enumerate() {
        rank[i] = r;
    }
    let mut p = vec![None; logits.len()];
    for &(i, v) in judged {
        p[i] = Some(v);
    }
    let mut items: Vec<(Option<f32>, usize)> = (0..logits.len()).map(|i| (p[i], i)).collect();
    items.sort_by(|a, b| match (a.0, b.0) {
        (Some(x), Some(y)) => y.total_cmp(&x).then(rank[a.1].cmp(&rank[b.1])),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => rank[a.1].cmp(&rank[b.1]),
    });
    let mut relevant = Vec::new();
    let list = items
        .into_iter()
        .map(|(p, i)| {
            let rel = p.map(|v| v >= threshold);
            if rel == Some(true) {
                relevant.push(i);
            }
            json!({
                "index": i,
                "coarse_logit": round4(f64::from(logits[i])),
                "coarse_score": round4(f64::from(sigmoid(logits[i]))),
                "coarse_rank": rank[i],
                "relevance": p.map(|v| round4(f64::from(v))),
                "relevant": rel,
            })
        })
        .collect();
    (list, relevant)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(parts: &[(&str, &str)]) -> Vec<u8> {
        let mut b = Vec::new();
        for (name, v) in parts {
            b.extend(format!("--xx\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{v}\r\n").bytes());
        }
        b.extend(b"--xx--\r\n");
        b
    }

    #[test]
    fn repeated_query_parts_are_several_descriptions() {
        let ct = "multipart/form-data; boundary=xx";
        let b = body(&[("query", "a cat"), ("image", "x"), ("query", "a dog")]);
        let r = parse(ct, &b).unwrap();
        assert_eq!(r.queries, vec!["a cat", "a dog"]);
        assert_eq!(r.images.len(), 1);
        assert!(parse(ct, &body(&[("image", "x")])).is_err());
        assert!(parse(ct, &body(&[("query", "a"), ("query", " "), ("image", "x")])).is_err());
        let many: Vec<(&str, &str)> = std::iter::repeat_n(("query", "q"), max_queries() + 1)
            .chain([("image", "x")])
            .collect();
        assert!(parse(ct, &body(&many)).is_err());
    }

    #[test]
    fn candidates_take_the_top_logits_above_the_floor() {
        let logits = [0.0, 3.0, -2.0, 1.0];
        let (order, picked) = candidates(&logits, 2, None);
        assert_eq!(order, vec![1, 3, 0, 2]);
        assert_eq!(picked, vec![1, 3]);
        assert_eq!(candidates(&logits, 3, Some(0.6)).1, vec![1, 3]);
    }

    #[test]
    fn results_put_judged_images_first_by_relevance() {
        let logits = [0.0, 3.0, -2.0, 1.0];
        let (order, _) = candidates(&logits, 2, None);
        let (list, relevant) = results(&logits, &order, &[(1, 0.2), (3, 0.9)], 0.5);
        let idx: Vec<u64> = list.iter().map(|v| v["index"].as_u64().unwrap()).collect();
        assert_eq!(idx, vec![3, 1, 0, 2]);
        assert_eq!(relevant, vec![3]);
        assert_eq!(list[2]["relevance"], Value::Null);
        assert_eq!(list[0]["coarse_rank"], 1);
    }

    #[test]
    fn parse_reads_fields_and_binary_images() {
        let mut body = Vec::new();
        for (name, data) in [
            ("query", &b"a red car"[..]),
            ("coarse_top_k", b"8"),
            ("image", b"\x89PNG\r\n--x"),
            ("image", b"\xff\xd8"),
            ("max_num_patches", b"256"),
        ] {
            body.extend_from_slice(format!("--bb\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes());
            body.extend_from_slice(data);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(b"--bb--\r\n");
        let r = parse("multipart/form-data; boundary=bb", &body).unwrap();
        assert_eq!(r.queries, vec!["a red car"]);
        assert_eq!((r.coarse_top_k, r.max_num_patches, r.images.len()), (8, 256, 2));
        assert_eq!(r.images[1], b"\xff\xd8");
        assert!(parse("application/json", &body).is_err());
    }
}
