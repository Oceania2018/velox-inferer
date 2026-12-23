//! `velox rerank-check`: Qwen3-VL-Reranker on the selected backend against a PyTorch reference,
//! the two System One evaluations it replaces the chat model in, and timings.
//!
//! - `--ref <dir>`: `ref.json` (`{text: [{instruction, query, document, ids, score}], image:
//!   [{instruction, query, image, ids, grid, score}]}`, the official script in BF16, one pair per
//!   forward; `--ref-json` picks another file of the directory, e.g. the float32 run) and the
//!   images it names under `img/`. Every pair is scored in one batched call
//!   (shared prefixes, several passes) and alone; ids must match and `|score - ref|` stay within
//!   `--max-delta` (0.01).
//! - `--eval-images <rr_ref_images.jsonl> --images-dir <dir>`: per Flickr query the FG-CLIP
//!   top-16 (`coarse_rank < 16`) judged as (description, image) pairs under `--instruction`:
//!   gold top-1, gold P >= 0.5, negatives with P >= 0.5 per query, against the 27B's `p27`.
//!   `--layout instructions|state`: the pairs the server builds from eval_systemone's
//!   "question" layout instead (see `velox_serve::image_query`; this check builds them itself).
//! - `--eval-text <rr_ref_text.json>`: each rank set's candidates against its state, under the
//!   question's instructions and under a short task statement: agreement at 0.5 with the 27B's
//!   similarities, AUC, top-10 overlap.
//! - `--bench <ref dir>` with `--eval-text`: medians of `--reps` (10) after a warm-up: 16 (query,
//!   256x256 image) pairs, 32 rank pairs, every pair of the largest rank set.

use std::collections::HashMap;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use serde_json::Value;
use velox_core::{Backend, Error, Result};
use velox_frontend::image::decode_bytes;
use velox_frontend::image::{preprocess, ImagePatches};
use velox_frontend::rerank::{RerankDoc, RerankTokenizer};
use velox_models::qwen3_vl_rerank::{Qwen3VlRerank, RerankImage, RerankPair};
use velox_weights::Artifact;

use crate::args::Args;
use crate::select::Selected;
use crate::weights::required;

/// The short task statement the work-order rank sets are also scored under.
const TEXT_SHORT: &str = "Given a new maintenance work order, retrieve past work orders about the same item or \
                          system with the same kind of fault or symptom.";
/// The image evaluation's instruction.
const IMG_INSTR: &str = "Given a description of a photo, retrieve images that show what the description is about.";

pub fn run(a: &Args) -> Result<ExitCode> {
    match crate::select::backend(a)? {
        Selected::Cpu(b) => check(&b, a),
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) if a.get("profile-ops").is_some() => {
            let p = crate::profile::Profiled::new(b);
            let r = check(&p, a);
            eprintln!("{}", p.report());
            r
        }
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => check(&b, a),
    }
}

fn read_json(path: &Path) -> Result<Value> {
    let raw = std::fs::read(path).map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
    serde_json::from_slice(&raw).map_err(|e| Error::Config(format!("{}: {e}", path.display())))
}

fn ids_of(v: &Value) -> Vec<u32> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_u64)
        .map(|x| x as u32)
        .collect()
}

/// A pair as the check builds it: its document and (for an image) the preprocessed patches.
struct Item {
    instruction: String,
    query: String,
    text: Option<String>,
    image: Option<ImagePatches>,
}

struct Ctx<'a, B: Backend> {
    b: &'a B,
    model: &'a Qwen3VlRerank<B>,
    tok: &'a RerankTokenizer,
}

impl<B: Backend> Ctx<'_, B> {
    fn load_image(&self, path: &Path) -> Result<ImagePatches> {
        let bytes = std::fs::read(path).map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
        let (rgb, w, h) = decode_bytes(&bytes)?;
        let c = &self.model.cfg;
        preprocess(&rgb, w, h, c.min_pixels, c.max_pixels)
    }

    /// Token ids of every item.
    fn encode(&self, items: &[Item]) -> Result<Vec<Vec<u32>>> {
        let pairs: Vec<(&str, &str, RerankDoc<'_>)> = items
            .iter()
            .map(|it| {
                let doc = match &it.image {
                    Some(p) => RerankDoc::Image(p.merged_tokens()),
                    None => RerankDoc::Text(it.text.as_deref().unwrap_or_default()),
                };
                (it.instruction.as_str(), it.query.as_str(), doc)
            })
            .collect();
        Ok(self
            .tok
            .encode(&pairs, self.model.max_tokens())?
            .into_iter()
            .map(|(ids, _)| ids)
            .collect())
    }

    /// Scores of `items` (token ids `ids`) in one call.
    fn score(&self, items: &[Item], ids: &[Vec<u32>]) -> Result<Vec<f32>> {
        let pairs: Vec<RerankPair<'_>> = items
            .iter()
            .zip(ids)
            .map(|(it, ids)| RerankPair {
                ids: ids.clone(),
                images: it
                    .image
                    .iter()
                    .map(|p| RerankImage { data: &p.data, gh: p.grid_h, gw: p.grid_w })
                    .collect(),
            })
            .collect();
        self.model.score(self.b, &pairs, &[])
    }
}

fn check<B: Backend>(b: &B, a: &Args) -> Result<ExitCode> {
    let art = Artifact::open(Path::new(required(a, "artifact")?)).map_err(|e| Error::Config(e.to_string()))?;
    let t0 = Instant::now();
    let model = Qwen3VlRerank::load(b, &art)?;
    let tok = RerankTokenizer::from_artifact(&art)?;
    model.reserve(b, &[])?;
    b.synchronize()?;
    println!(
        "loaded in {:.1}s: {:.1} MB of weights on the device, {:.1} MB in system RAM; {} rows per pass",
        t0.elapsed().as_secs_f64(),
        model.bytes as f64 / 1e6,
        model.host_bytes as f64 / 1e6,
        model.text.max_tokens()
    );
    let cx = Ctx { b, model: &model, tok: &tok };
    let mut ok = true;
    if let Some(dir) = a.get("ref") {
        ok &= reference(&cx, a, Path::new(dir))?;
    }
    if let Some(path) = a.get("eval-images") {
        eval_images(&cx, a, Path::new(path))?;
    }
    if let Some(path) = a.get("eval-text") {
        eval_text(&cx, Path::new(path))?;
    }
    if let Some(dir) = a.get("bench") {
        bench(&cx, a, Path::new(dir))?;
    }
    println!("{}", if ok { "rerank-check ok" } else { "rerank-check FAILED" });
    Ok(if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

fn reference<B: Backend>(cx: &Ctx<'_, B>, a: &Args, dir: &Path) -> Result<bool> {
    // The fp32 reference (`ref_fp32.json`) is the one to gate on: the BF16 run is itself up to
    // 0.02 away from it.
    let r = read_json(&dir.join(a.get("ref-json").unwrap_or("ref.json")))?;
    let max_delta: f64 = a.parse("max-delta", 0.01)?;
    let mut items = Vec::new();
    let mut want = Vec::new();
    let mut want_ids = Vec::new();
    let mut kind = Vec::new();
    for t in r["text"].as_array().into_iter().flatten() {
        items.push(Item {
            instruction: t["instruction"].as_str().unwrap_or_default().into(),
            query: t["query"].as_str().unwrap_or_default().into(),
            text: Some(t["document"].as_str().unwrap_or_default().into()),
            image: None,
        });
        want.push(t["score"].as_f64().unwrap_or(f64::NAN));
        want_ids.push(ids_of(&t["ids"]));
        kind.push("text");
    }
    for t in r["image"].as_array().into_iter().flatten() {
        let file = dir.join("img").join(t["image"].as_str().unwrap_or_default());
        let patches = cx.load_image(&file)?;
        let grid = ids_of(&t["grid"]);
        if grid.len() == 3 && (grid[1] as usize, grid[2] as usize) != (patches.grid_h, patches.grid_w) {
            println!(
                "grid DIFFERS for {}: {}x{} vs reference {}x{}",
                file.display(),
                patches.grid_h,
                patches.grid_w,
                grid[1],
                grid[2]
            );
        }
        items.push(Item {
            instruction: t["instruction"].as_str().unwrap_or_default().into(),
            query: t["query"].as_str().unwrap_or_default().into(),
            text: None,
            image: Some(patches),
        });
        want.push(t["score"].as_f64().unwrap_or(f64::NAN));
        want_ids.push(ids_of(&t["ids"]));
        kind.push("image");
    }
    let ids = cx.encode(&items)?;
    let t = Instant::now();
    let batched = cx.score(&items, &ids)?;
    let batch_ms = t.elapsed().as_secs_f64() * 1e3;
    // --batched-only: skip scoring every pair alone (large reference sets).
    let alone = if a.get("batched-only").is_some() {
        batched.clone()
    } else {
        let mut alone = Vec::with_capacity(items.len());
        for (it, id) in items.iter().zip(&ids) {
            alone.extend(cx.score(std::slice::from_ref(it), std::slice::from_ref(id))?);
        }
        alone
    };
    let mut ok = true;
    for k in ["text", "image"] {
        let idx: Vec<usize> = (0..items.len()).filter(|&i| kind[i] == k).collect();
        if idx.is_empty() {
            continue;
        }
        let same_ids = idx.iter().filter(|&&i| ids[i] == want_ids[i]).count();
        let d: Vec<f64> = idx.iter().map(|&i| (f64::from(batched[i]) - want[i]).abs()).collect();
        let d1: Vec<f64> = idx.iter().map(|&i| (f64::from(alone[i]) - want[i]).abs()).collect();
        let dba: f64 = idx
            .iter()
            .map(|&i| (f64::from(batched[i]) - f64::from(alone[i])).abs())
            .fold(0.0, f64::max);
        let max = d.iter().copied().fold(0.0, f64::max).max(d1.iter().copied().fold(0.0, f64::max));
        let mean = d.iter().sum::<f64>() / d.len() as f64;
        let over = d.iter().filter(|&&x| x > max_delta).count();
        println!(
            "{k}: {} pairs, ids match {same_ids}/{}; |score - ref| max {max:.4} mean {mean:.4} ({over} over {max_delta}); \
             batched vs alone max {dba:.4}",
            idx.len(),
            idx.len()
        );
        for &i in &idx {
            if ids[i] != want_ids[i] {
                let first = ids[i].iter().zip(&want_ids[i]).position(|(x, y)| x != y);
                println!("  ids differ at pair {i}: {} vs {} tokens, first difference at {first:?}", ids[i].len(), want_ids[i].len());
            }
            if (f64::from(batched[i]) - want[i]).abs() > max_delta {
                println!("  pair {i}: {:.4} vs reference {:.4}", batched[i], want[i]);
            }
        }
        ok &= same_ids == idx.len() && max <= max_delta;
    }
    println!("reference: {} pairs in one call {batch_ms:.1} ms (first call, unwarmed)", items.len());
    if let Some(out) = a.get("out") {
        let v = serde_json::json!({"batched": batched, "alone": alone, "ref": want});
        std::fs::write(out, v.to_string()).map_err(|e| Error::Config(format!("{out}: {e}")))?;
    }
    Ok(ok)
}

fn eval_images<B: Backend>(cx: &Ctx<'_, B>, a: &Args, path: &Path) -> Result<()> {
    let dir = Path::new(required(a, "images-dir")?);
    let instruction = a.get("instruction").unwrap_or(IMG_INSTR);
    let raw = std::fs::read_to_string(path).map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
    let (mut top1, mut gold_ok, mut negs, mut n) = ([0usize; 2], [0usize; 2], [0usize; 2], 0usize);
    let mut times = Vec::new();
    for line in raw.lines().filter(|l| !l.trim().is_empty()) {
        let q: Value = serde_json::from_str(line).map_err(|e| Error::Config(e.to_string()))?;
        // Flickr ids pass u32.
        let pool: Vec<u64> = q["pool"].as_array().into_iter().flatten().filter_map(Value::as_u64).collect();
        let coarse: Vec<u64> = q["coarse_rank"].as_array().into_iter().flatten().filter_map(Value::as_u64).collect();
        let gold = q["gold"].as_u64().unwrap_or(0);
        let g = pool.iter().position(|&p| p == gold).unwrap_or(usize::MAX);
        let judged: Vec<usize> = (0..pool.len()).filter(|&i| coarse[i] < 16).collect();
        let text = q["text"].as_str().unwrap_or_default();
        // --layout: the pair as the server builds it for eval_systemone's "question" layout
        // (`instructions`: a generic instruction, the question as the query; `state`: the
        // question as the instruction, the state as the query), or the description under
        // --instruction (default, the PyTorch evaluation's).
        let question =
            format!("Is this image relevant to this description: \"{text}\"? Judge only by what is visible in the image.");
        let state = "An image search: decide whether each image matches a user's description.";
        let (instr, query) = match a.get("layout") {
            Some("instructions") => (velox_serve::IMAGE_INSTRUCTION.to_string(), question),
            Some("state") => (question, state.to_string()),
            _ => (instruction.to_string(), text.to_string()),
        };
        let mut items = Vec::with_capacity(judged.len());
        for &i in &judged {
            items.push(Item {
                instruction: instr.clone(),
                query: query.clone(),
                text: None,
                image: Some(cx.load_image(&dir.join(format!("{}.jpg", pool[i])))?),
            });
        }
        let ids = cx.encode(&items)?;
        let t = Instant::now();
        let sc = cx.score(&items, &ids)?;
        times.push(t.elapsed().as_secs_f64() * 1e3);
        let p27: Vec<Option<f64>> = q["p27"].as_array().into_iter().flatten().map(Value::as_f64).collect();
        for (k, p) in [
            judged.iter().map(|&i| (i, p27[i].unwrap_or(0.0))).collect::<HashMap<usize, f64>>(),
            judged.iter().zip(&sc).map(|(&i, &s)| (i, f64::from(s))).collect(),
        ]
        .into_iter()
        .enumerate()
        {
            // Best by P, ties to the better coarse rank; unjudged images after.
            let best = judged
                .iter()
                .copied()
                .max_by(|&x, &y| p[&x].total_cmp(&p[&y]).then(coarse[y].cmp(&coarse[x])))
                .unwrap_or(usize::MAX);
            top1[k] += usize::from(best == g);
            gold_ok[k] += usize::from(p.get(&g).is_some_and(|&x| x >= 0.5));
            negs[k] += judged.iter().filter(|&&i| i != g && p[&i] >= 0.5).count();
        }
        n += 1;
    }
    times.sort_by(f64::total_cmp);
    for (k, name) in ["27b", "reranker"].iter().enumerate() {
        println!(
            "images {name}: top-1 {:.3}  gold P>=0.5 {:.3}  negatives P>=0.5 per query {:.2}  ({n} queries)",
            top1[k] as f64 / n as f64,
            gold_ok[k] as f64 / n as f64,
            negs[k] as f64 / n as f64
        );
    }
    if !times.is_empty() {
        println!(
            "images: 16 pairs per query p50 {:.1} ms p90 {:.1} ms (preprocessing excluded)",
            times[times.len() / 2],
            times[times.len() * 9 / 10]
        );
    }
    Ok(())
}

/// AUC of `pos` over `neg` (ties count half).
fn auc(pos: &[f64], neg: &[f64]) -> f64 {
    if pos.is_empty() || neg.is_empty() {
        return f64::NAN;
    }
    let mut s = 0.0;
    for p in pos {
        for q in neg {
            s += if p > q { 1.0 } else if p == q { 0.5 } else { 0.0 };
        }
    }
    s / (pos.len() * neg.len()) as f64
}

fn eval_text<B: Backend>(cx: &Ctx<'_, B>, path: &Path) -> Result<()> {
    let r = read_json(path)?;
    for (name, set) in r.as_object().into_iter().flatten() {
        let docs = set["docs"].as_object().cloned().unwrap_or_default();
        let keys: Vec<&String> = docs.keys().collect();
        let sim27: Vec<Option<f64>> = keys.iter().map(|k| set["sim27"][k.as_str()].as_f64()).collect();
        let rel: Vec<bool> = sim27.iter().map(|s| s.is_some_and(|x| x >= 0.5)).collect();
        let state = set["state"].as_str().unwrap_or_default();
        let instructions = set["instructions"].as_str().unwrap_or_default();
        for (label, instr) in [("full instructions", instructions), ("short task", TEXT_SHORT)] {
            let items: Vec<Item> = keys
                .iter()
                .map(|k| Item {
                    instruction: instr.into(),
                    query: state.into(),
                    text: Some(docs[k.as_str()].as_str().unwrap_or_default().into()),
                    image: None,
                })
                .collect();
            let ids = cx.encode(&items)?;
            let sc: Vec<f64> = cx.score(&items, &ids)?.into_iter().map(f64::from).collect();
            let agree = sc.iter().zip(&rel).filter(|(s, &g)| (**s >= 0.5) == g).count();
            let pos: Vec<f64> = sc.iter().zip(&rel).filter(|(_, &g)| g).map(|(s, _)| *s).collect();
            let neg: Vec<f64> = sc.iter().zip(&rel).filter(|(_, &g)| !g).map(|(s, _)| *s).collect();
            let top = |v: &[f64]| {
                let mut o: Vec<usize> = (0..v.len()).collect();
                o.sort_by(|&x, &y| v[y].total_cmp(&v[x]));
                o.truncate(10);
                o
            };
            let s27: Vec<f64> = sim27.iter().map(|s| s.unwrap_or(0.0)).collect();
            let (ta, tb) = (top(&sc), top(&s27));
            let overlap = ta.iter().filter(|i| tb.contains(i)).count();
            println!(
                "text {name} ({label}): {} candidates, 27B relevant {}; agree@0.5 {:.3}  AUC vs 27B {:.3}  top-10 overlap {:.1}",
                sc.len(),
                pos.len(),
                agree as f64 / sc.len() as f64,
                auc(&pos, &neg),
                overlap as f64 / 10.0
            );
        }
    }
    Ok(())
}

/// Median and p90 of `reps` timed runs of `f` after one warm-up.
fn timed(reps: usize, f: &mut dyn FnMut() -> Result<()>) -> Result<(f64, f64)> {
    f()?;
    let mut ts = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        f()?;
        ts.push(t.elapsed().as_secs_f64() * 1e3);
    }
    ts.sort_by(f64::total_cmp);
    Ok((ts[ts.len() / 2], ts[(ts.len() * 9 / 10).min(ts.len() - 1)]))
}

fn bench<B: Backend>(cx: &Ctx<'_, B>, a: &Args, dir: &Path) -> Result<()> {
    let reps: usize = a.parse("reps", 10)?;
    let r = read_json(&dir.join("ref.json"))?;
    // 16 (description, 256x256 image) pairs: one query, the reference's square images.
    let imgs: Vec<&Value> = r["image"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|t| ids_of(&t["grid"]) == [1, 16, 16])
        .take(16)
        .collect();
    if let Some(first) = imgs.first() {
        let query = first["query"].as_str().unwrap_or_default();
        let mut items = Vec::new();
        for t in &imgs {
            items.push(Item {
                instruction: IMG_INSTR.into(),
                query: query.into(),
                text: None,
                image: Some(cx.load_image(&dir.join("img").join(t["image"].as_str().unwrap_or_default()))?),
            });
        }
        let ids = cx.encode(&items)?;
        let (p50, p90) = timed(reps, &mut || cx.score(&items, &ids).map(|_| ()))?;
        let tokens: usize = ids.iter().map(Vec::len).sum();
        println!("bench: {} image pairs ({tokens} tokens): median {p50:.1} ms, p90 {p90:.1} ms", items.len());
    }
    let Some(path) = a.get("eval-text") else {
        return Ok(());
    };
    let t = read_json(Path::new(path))?;
    let mut largest: Option<&Value> = None;
    for (_, set) in t.as_object().into_iter().flatten() {
        if largest.is_none_or(|l| l["docs"].as_object().map_or(0, |d| d.len()) < set["docs"].as_object().map_or(0, |d| d.len())) {
            largest = Some(set);
        }
    }
    let Some(set) = largest else { return Ok(()) };
    let docs: Vec<String> = set["docs"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(_, v)| v.as_str().unwrap_or_default().to_string())
        .collect();
    for (label, instr) in [("full instructions", set["instructions"].as_str().unwrap_or_default()), ("short task", TEXT_SHORT)] {
        let mut sizes = vec![32, 50, 256, docs.len()];
        sizes.retain(|&n| n <= docs.len());
        sizes.dedup();
        for n in sizes {
            let items: Vec<Item> = docs[..n.min(docs.len())]
                .iter()
                .map(|d| Item {
                    instruction: instr.into(),
                    query: set["state"].as_str().unwrap_or_default().into(),
                    text: Some(d.clone()),
                    image: None,
                })
                .collect();
            let t = Instant::now();
            let ids = cx.encode(&items)?;
            let tok_ms = t.elapsed().as_secs_f64() * 1e3;
            let tokens: usize = ids.iter().map(Vec::len).sum();
            let (p50, p90) = timed(reps, &mut || cx.score(&items, &ids).map(|_| ()))?;
            println!(
                "bench: {} text pairs, {label} ({tokens} tokens, mean {:.0}; tokenized in {tok_ms:.1} ms): median {p50:.1} ms, p90 {p90:.1} ms",
                items.len(),
                tokens as f64 / items.len() as f64
            );
        }
    }
    Ok(())
}
