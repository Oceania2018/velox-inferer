//! `velox embed-check`: Qwen3-Embedding on the selected backend against a PyTorch reference
//! (token ids and embeddings), a retrieval sanity check on BEIR-style pools, and timings.
//!
//! - `--ref <ref.json>`: `{texts: [{text, ids, feat}]}` as `make_embed_ref.py` writes it
//!   (transformers, `feat` the unit embedding at the reference precision);
//! - `--pools <pools.json>`: `{docs: {id: text}, queries: [{qid, text, docs: [256 ids], rel:
//!   {id: grade}}]}`; every query ranks its own pool by cosine (Recall@K, MRR@10, nDCG@10);
//! - `--bench N`: N pool documents (cut to `--bench-tokens`) and one query, timed;
//! - `--rank-body <body.json>`: a System One rank request's coarse stage as the server runs it
//!   (`prefilter`: the state under `--instruction`, every candidate, 512 tokens each), timed;
//!   `--out <file>` gets `{key: cosine}`.

use std::collections::HashMap;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use serde_json::Value;
use velox_core::{Backend, Error, Result};
use velox_frontend::embed::{query_text, EmbedTokenizer};
use velox_models::qwen3_embed::{dot, Qwen3Embed};
use velox_weights::Artifact;

use crate::args::Args;
use crate::select::Selected;
use crate::weights::required;

/// The instruction the reference evaluation used for BEIR queries.
const GENERIC: &str = "Given a web search query, retrieve relevant passages that answer the query";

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

fn read_json(path: &str) -> Result<Value> {
    let raw = std::fs::read(path).map_err(|e| Error::Config(format!("{path}: {e}")))?;
    serde_json::from_slice(&raw).map_err(|e| Error::Config(format!("{path}: {e}")))
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    d / (na * nb)
}

fn check<B: Backend>(b: &B, a: &Args) -> Result<ExitCode> {
    let art = Artifact::open(Path::new(required(a, "artifact")?)).map_err(|e| Error::Config(e.to_string()))?;
    let t0 = Instant::now();
    let model = Qwen3Embed::load(b, &art)?;
    let tok = EmbedTokenizer::from_artifact(&art)?;
    model.reserve(b, &[])?;
    b.synchronize()?;
    println!(
        "loaded in {:.1}s: {:.1} MB of weights on the device, {:.1} MB in system RAM; {} rows per pass",
        t0.elapsed().as_secs_f64(),
        model.bytes as f64 / 1e6,
        model.host_bytes as f64 / 1e6,
        model.max_tokens()
    );
    let max_len: usize = a.parse("max-tokens", 512)?;
    let mut ok = true;
    if let Some(path) = a.get("ref") {
        let min_cos: f64 = a.parse("min-cos", 0.99)?;
        let r = read_json(path)?;
        let texts: Vec<&Value> = r["texts"].as_array().into_iter().flatten().collect();
        let mut ids = Vec::new();
        for t in &texts {
            let text = t["text"].as_str().unwrap_or_default();
            let len = t["max_len"].as_u64().map_or(max_len, |v| v as usize);
            ids.push(tok.encode(text, len)?.0);
        }
        let refs: Vec<&[u32]> = ids.iter().map(Vec::as_slice).collect();
        let feats = model.encode(b, &refs)?;
        let mut worst = 1.0f64;
        for ((t, got_ids), feat) in texts.iter().zip(&ids).zip(&feats) {
            let want: Vec<u32> = t["ids"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_u64)
                .map(|x| x as u32)
                .collect();
            let want_feat: Vec<f32> = t["feat"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_f64)
                .map(|x| x as f32)
                .collect();
            let c = cos(feat, &want_feat);
            worst = worst.min(c);
            let same = *got_ids == want;
            ok &= same && c >= min_cos;
            let text = t["text"].as_str().unwrap_or_default();
            let shown: String = text.chars().take(48).collect();
            println!(
                "ids {} ({:>4} tokens)  cos {c:.5}  {shown:?}",
                if same { "match " } else { "DIFFER" },
                got_ids.len()
            );
        }
        println!("reference: {} texts, worst cos {worst:.5} (min {min_cos})", texts.len());
    }
    if let Some(path) = a.get("pools") {
        ok &= pools(b, a, &model, &tok, path, max_len)?;
    }
    if let Some(n) = a.get("bench").and_then(|v| v.parse::<usize>().ok()) {
        bench(b, a, &model, &tok, n)?;
    }
    if let Some(path) = a.get("rank-body") {
        rank_body(b, a, &model, &tok, path)?;
    }
    println!("{}", if ok { "embed-check ok" } else { "embed-check FAILED" });
    Ok(if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

/// Embeds every pool document and query, ranks each query's pool by cosine and prints the
/// retrieval metrics of `metrics.py` (the PyTorch trial's).
fn pools<B: Backend>(
    b: &B,
    a: &Args,
    model: &Qwen3Embed<B>,
    tok: &EmbedTokenizer,
    path: &str,
    max_len: usize,
) -> Result<bool> {
    let p = read_json(path)?;
    let docs = p["docs"]
        .as_object()
        .ok_or_else(|| Error::Config(format!("{path}: no docs")))?;
    let queries = p["queries"]
        .as_array()
        .ok_or_else(|| Error::Config(format!("{path}: no queries")))?;
    let instruction = a.get("instruction").unwrap_or(GENERIC);
    let t0 = Instant::now();
    let ids: Vec<&String> = docs.keys().collect();
    let texts: Vec<&str> = docs.values().map(|v| v.as_str().unwrap_or_default()).collect();
    let enc = tok.encode_many(&texts, max_len)?;
    let tokens: usize = enc.iter().map(|e| e.0.len()).sum();
    let refs: Vec<&[u32]> = enc.iter().map(|e| e.0.as_slice()).collect();
    let t1 = Instant::now();
    let d = model.encode(b, &refs)?;
    let doc_ms = t1.elapsed().as_secs_f64() * 1e3;
    let pos: HashMap<&str, usize> = ids.iter().enumerate().map(|(i, k)| (k.as_str(), i)).collect();
    let qtexts: Vec<String> = queries
        .iter()
        .map(|q| query_text(instruction, q["text"].as_str().unwrap_or_default()))
        .collect();
    let qrefs: Vec<&str> = qtexts.iter().map(String::as_str).collect();
    let qenc = tok.encode_many(&qrefs, 128)?;
    let qids: Vec<&[u32]> = qenc.iter().map(|e| e.0.as_slice()).collect();
    let qv = model.encode(b, &qids)?;
    println!(
        "pools: {} docs ({tokens} tokens) in {doc_ms:.0} ms on the device, {} queries; {:.1}s in all",
        texts.len(),
        queries.len(),
        t0.elapsed().as_secs_f64()
    );
    let mut m: HashMap<&str, f64> = HashMap::new();
    for (q, v) in queries.iter().zip(&qv) {
        let pool: Vec<&str> = q["docs"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        let rel: HashMap<&str, f64> = q["rel"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, g)| (k.as_str(), g.as_f64().unwrap_or(1.0)))
            .collect();
        let mut scored: Vec<(f32, &str)> = pool
            .iter()
            .map(|id| (pos.get(id).map_or(f32::NEG_INFINITY, |&i| dot(&d[i], v)), *id))
            .collect();
        scored.sort_by(|x, y| y.0.total_cmp(&x.0));
        let flags: Vec<f64> = scored.iter().map(|(_, id)| f64::from(u8::from(rel.contains_key(id)))).collect();
        let n = rel.len() as f64;
        for (name, k) in [("R@8", 8usize), ("R@16", 16), ("R@32", 32)] {
            *m.entry(name).or_default() += flags.iter().take(k).sum::<f64>() / n.min(k as f64);
        }
        for (name, k) in [("Rf@48", 48), ("Rf@64", 64), ("Rf@96", 96)] {
            *m.entry(name).or_default() += flags.iter().take(k).sum::<f64>() / n;
        }
        let first = flags.iter().take(10).position(|&f| f > 0.0);
        *m.entry("MRR@10").or_default() += first.map_or(0.0, |i| 1.0 / (i as f64 + 1.0));
        let dcg: f64 = scored
            .iter()
            .take(10)
            .enumerate()
            .filter_map(|(i, (_, id))| rel.get(id).map(|g| g / (i as f64 + 2.0).log2()))
            .sum();
        let mut ideal: Vec<f64> = rel.values().copied().collect();
        ideal.sort_by(|x, y| y.total_cmp(x));
        let idcg: f64 = ideal.iter().take(10).enumerate().map(|(i, g)| g / (i as f64 + 2.0).log2()).sum();
        *m.entry("nDCG@10").or_default() += dcg / idcg;
    }
    let nq = queries.len() as f64;
    let order = ["R@8", "R@16", "R@32", "Rf@48", "Rf@64", "Rf@96", "MRR@10", "nDCG@10"];
    println!(
        "{}",
        order
            .iter()
            .map(|k| format!("{k} {:.4}", m.get(k).copied().unwrap_or(0.0) / nq))
            .collect::<Vec<_>>()
            .join("  ")
    );
    // --min-recall32: fail below this Recall@32 (the trial's FP8 PyTorch run: 0.955 on SciFact).
    let r32 = m.get("R@32").copied().unwrap_or(0.0) / nq;
    Ok(r32 >= a.parse("min-recall32", 0.0)?)
}

/// `n` pool documents (each cut to `--bench-tokens`, default 300, as the trial) and one query.
fn bench<B: Backend>(b: &B, a: &Args, model: &Qwen3Embed<B>, tok: &EmbedTokenizer, n: usize) -> Result<()> {
    let path = required(a, "bench-pools")?;
    let p = read_json(path)?;
    let docs: Vec<&str> = p["docs"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(_, v)| v.as_str().unwrap_or_default())
        .take(n)
        .collect();
    let len: usize = a.parse("bench-tokens", 300)?;
    let t = Instant::now();
    let enc = tok.encode_many(&docs, len)?;
    let tok_ms = t.elapsed().as_secs_f64() * 1e3;
    let tokens: usize = enc.iter().map(|e| e.0.len()).sum();
    let refs: Vec<&[u32]> = enc.iter().map(|e| e.0.as_slice()).collect();
    let q = p["queries"][0]["text"].as_str().unwrap_or("what is this about");
    let qids = tok.encode(&query_text(GENERIC, q), 128)?.0;
    let reps: usize = a.parse("reps", 7)?;
    let time = |f: &dyn Fn() -> Result<()>| -> Result<(f64, f64)> {
        f()?;
        let mut ts = Vec::new();
        for _ in 0..reps {
            let t = Instant::now();
            f()?;
            ts.push(t.elapsed().as_secs_f64() * 1e3);
        }
        ts.sort_by(f64::total_cmp);
        Ok((ts[0], ts[ts.len() / 2]))
    };
    let (dmin, dmed) = time(&|| model.encode(b, &refs).map(|_| ()))?;
    let (qmin, qmed) = time(&|| model.encode(b, &[&qids]).map(|_| ()))?;
    println!(
        "bench: {} docs ({tokens} tokens, mean {:.1}; tokenized in {tok_ms:.1} ms): min {dmin:.1} ms, median {dmed:.1} ms ({:.0} tokens/s); \
         1 query ({} tokens): min {qmin:.2} ms, median {qmed:.2} ms ({reps} runs)",
        docs.len(),
        tokens as f64 / docs.len().max(1) as f64,
        tokens as f64 / (dmed / 1e3),
        qids.len()
    );
    Ok(())
}

/// The rank prefilter's coarse stage on a `/v1/systemone` body with a rank question `similar`.
fn rank_body<B: Backend>(b: &B, a: &Args, model: &Qwen3Embed<B>, tok: &EmbedTokenizer, path: &str) -> Result<()> {
    let body = read_json(path)?;
    let q = &body["questions"]["similar"];
    let state = body["state"].as_str().unwrap_or_default();
    let instruction = a
        .get("instruction")
        .unwrap_or(velox_serve::systemone::DEFAULT_RANK_INSTRUCTION);
    let mut texts = vec![query_text(instruction, state)];
    let mut keys = Vec::new();
    for (k, v) in q["criteria"].as_object().into_iter().flatten() {
        keys.push(k.clone());
        texts.push(v.as_str().unwrap_or_default().to_string());
    }
    let len = velox_serve::systemone::RANK_PREFILTER_TOKENS;
    let run = || -> Result<(Vec<Vec<f32>>, usize)> {
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let enc = tok.encode_many(&refs, len)?;
        let n = enc.iter().map(|e| e.0.len()).sum();
        let ids: Vec<&[u32]> = enc.iter().map(|e| e.0.as_slice()).collect();
        Ok((model.encode(b, &ids)?, n))
    };
    run()?;
    let mut ts = Vec::new();
    let mut out = (Vec::new(), 0);
    for _ in 0..a.parse("reps", 7)? {
        let t = Instant::now();
        out = run()?;
        ts.push(t.elapsed().as_secs_f64() * 1e3);
    }
    ts.sort_by(f64::total_cmp);
    let (v, tokens) = out;
    let cos: serde_json::Map<String, Value> = keys
        .iter()
        .zip(&v[1..])
        .map(|(k, c)| (k.clone(), Value::from(f64::from(dot(c, &v[0])))))
        .collect();
    println!(
        "rank body: {} candidates + query, {tokens} tokens: tokenize + embed min {:.2} ms, median {:.2} ms",
        keys.len(),
        ts[0],
        ts[ts.len() / 2]
    );
    if let Some(o) = a.get("out") {
        std::fs::write(o, Value::Object(cos).to_string()).map_err(|e| Error::Config(format!("{o}: {e}")))?;
    }
    Ok(())
}
