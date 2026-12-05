//! System One's staged judging of reranker-judged questions (`rank`, each_image `noul`; see
//! docs/systemone.md):
//!
//! 0. **understand** (each_image only, switchable): one short chat-model generation classifies
//!    the description as `retrieve`, `exclude` (with its positive form: "no people" -> "people")
//!    or `reason` (counts, comparisons, conditions);
//! 1. **prefilter**: the coarse model keeps the best items (automatic above a size, or the
//!    request's own `prefilter`); for an exclusion the images least like the positive form;
//! 2. **rerank**: the reranker scores every item kept; its score only orders them;
//! 3. **verify**: the chat model judges the reranker's top `ceil(verify * K)` (all it kept, at most
//!    [`reason_cap`], for `reason`; the bottom ones of the positive form for `exclude`). The top K
//!    are the verified items the chat model judges relevant, by its value (the reranker's order
//!    breaks ties); fewer than K pass: fewer are returned, never unverified ones.
//!
//! Nothing compares a reranker score with a threshold. This module holds the parts without an
//! engine: settings, the stage 0 prompt and its parsing, which items go to the chat model, and
//! the answers built from its verdicts.

use serde_json::{json, Map, Value};

use crate::systemone::{Kind, Question};

/// K when neither the question's `limit` (rank) nor `pipeline.k` gives one (`VELOX_PIPELINE_K`).
pub fn default_k() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_parse("VELOX_PIPELINE_K").filter(|&n: &usize| n >= 1).unwrap_or(8))
}

/// The verification factor (`VELOX_PIPELINE_VERIFY`: a number >= 1, or `false` / `0`: none).
pub fn default_verify() -> Option<f64> {
    static V: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("VELOX_PIPELINE_VERIFY").as_deref() {
        Ok("false" | "0") => None,
        Ok(v) => Some(v.parse::<f64>().ok().filter(|x| *x >= 1.0).unwrap_or(1.5)),
        Err(_) => Some(1.5),
    })
}

/// Whether stage 0 runs by default (`VELOX_PIPELINE_UNDERSTAND`, default on; `0` / `false` off).
pub fn default_understand() -> bool {
    static U: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *U.get_or_init(|| !matches!(std::env::var("VELOX_PIPELINE_UNDERSTAND").as_deref(), Ok("0" | "false")))
}

/// Items the chat model verifies at most for a `reason` description (`VELOX_PIPELINE_REASON_CAP`,
/// default 32): relevance order is weak evidence for counts and conditions, so it checks all the
/// reranker kept, up to this.
pub fn reason_cap() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_parse("VELOX_PIPELINE_REASON_CAP").filter(|&n: &usize| n >= 1).unwrap_or(32))
}

fn env_parse<T: std::str::FromStr>(key: &str) -> Option<T> {
    std::env::var(key).ok().and_then(|v| v.parse().ok())
}

/// A question's resolved settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub k: usize,
    /// `None`: no verification (the reranker's answers as they are).
    pub verify: Option<f64>,
    pub understand: bool,
}

impl Settings {
    /// `pipeline` over the defaults; a rank question's `limit` is its K unless `pipeline.k`
    /// says otherwise. Stage 0 applies to each_image questions only.
    pub fn of(q: &Question) -> Self {
        let p = &q.pipeline;
        Settings {
            k: p.k.or(q.limit).unwrap_or_else(default_k),
            verify: p.verify.unwrap_or_else(default_verify),
            understand: q.kind == Kind::Noul && p.understand.unwrap_or_else(default_understand),
        }
    }
}

/// Stage 0's reading of a description.
#[derive(Clone, Debug, PartialEq)]
pub enum Class {
    /// It names what the image should show: the pipeline as it is.
    Retrieve,
    /// It asks for images without something; the positive form names that something.
    Exclude(String),
    /// It needs counting, comparing or checking a condition.
    Reason,
}

impl Class {
    pub fn name(&self) -> &'static str {
        match self {
            Class::Retrieve => "retrieve",
            Class::Exclude(_) => "exclude",
            Class::Reason => "reason",
        }
    }
}

/// The chat request that classifies `description` (greedy, a few tokens, thinking off).
pub fn stage0_request(description: &str) -> Value {
    let user = format!(
        "An image search looks for photos matching this description:\n\"{description}\"\n\n\
         Classify the description. Reply with exactly one line:\n\
         RETRIEVE - it names what the photo should show (objects, people, scenes, attributes, actions)\n\
         EXCLUDE: <what must be absent, as a positive description> - it asks for photos WITHOUT \
         something (e.g. \"no people\" -> EXCLUDE: people; \"not a cat\" -> EXCLUDE: a cat)\n\
         REASON - it needs counting, comparing or checking a condition (e.g. \"two dogs\", \
         \"more cats than dogs\", \"a clock showing 3 o'clock\")"
    );
    json!({
        "messages": [
            {"role": "system", "content": "You classify image search descriptions. Follow the reply format exactly."},
            {"role": "user", "content": user},
        ],
        "max_tokens": 40,
        "temperature": 0.0,
        "presence_penalty": 0.0,
        "chat_template_kwargs": {"enable_thinking": false},
    })
}

/// The class in stage 0's reply; anything unreadable is `retrieve` (the pipeline as without
/// stage 0), as is an exclusion without a positive form.
pub fn parse_stage0(reply: &str) -> Class {
    let line = reply.trim().lines().next().unwrap_or_default().trim();
    let line = line.trim_start_matches(['*', '-', ' ', '`']);
    let upper = line.to_ascii_uppercase();
    if upper.starts_with("EXCLUDE") {
        let positive = line
            .split_once(':')
            .map(|(_, p)| p.trim().trim_matches(['"', '\'', '`', '.', ' ']).to_string())
            .unwrap_or_default();
        if positive.is_empty() {
            return Class::Retrieve;
        }
        return Class::Exclude(positive);
    }
    if upper.starts_with("REASON") {
        return Class::Reason;
    }
    Class::Retrieve
}

/// The question text that asks for `positive` where the description was the whole instructions.
pub fn positive_question(positive: &str) -> String {
    format!("Does the image show {positive}?")
}

/// Indexes of `scores` from the highest (ties: the lower index first).
pub fn order(scores: &[f32]) -> Vec<usize> {
    let mut o: Vec<usize> = (0..scores.len()).collect();
    o.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    o
}

/// How many of `reranked` items the chat model verifies.
pub fn verify_count(s: &Settings, class: &Class, reranked: usize) -> usize {
    let n = match (class, s.verify) {
        (_, None) => 0,
        (Class::Reason, Some(_)) => reason_cap().max(s.k),
        (_, Some(f)) => (f * s.k as f64).ceil() as usize,
    };
    n.min(reranked)
}

/// A reranker-judged question between stage 2 and its answer.
#[derive(Clone, Debug)]
pub struct Plan {
    pub kind: Kind,
    pub k: usize,
    /// rank: the reranked candidates' keys; each_image: the reranked images' indexes.
    pub keys: Vec<String>,
    pub images: Vec<usize>,
    /// The reranker's score per reranked item, oriented so higher matches the question better
    /// (`1 - score` of the positive form for an exclusion).
    pub scores: Vec<f32>,
    /// Indexes into `keys` / `images` the chat model verifies.
    pub verified: Vec<usize>,
    /// An exclusion: the chat model judged the positive form, so its P is inverted.
    pub inverted: bool,
    pub threshold: f64,
    /// Items of the question before any stage (rank candidates; images).
    pub candidates: usize,
    pub stage0: Option<Value>,
}

impl Plan {
    /// The items stage 3 verifies: the top of `scores` (an exclusion's `scores` are already
    /// inverted, so its top is the bottom of the positive form).
    pub fn new(kind: Kind, s: &Settings, class: &Class, scores: Vec<f32>) -> Plan {
        let n = verify_count(s, class, scores.len());
        let verified = order(&scores).into_iter().take(n).collect();
        Plan {
            kind,
            k: s.k,
            keys: Vec::new(),
            images: Vec::new(),
            scores,
            verified,
            inverted: matches!(class, Class::Exclude(_)),
            threshold: 0.5,
            candidates: 0,
            stage0: None,
        }
    }

    fn summary(&self, relevant: usize) -> Value {
        let mut p = json!({"candidates": self.candidates, "reranked": self.scores.len(),
                           "verified": self.verified.len(), "relevant": relevant, "k": self.k});
        if let Some(s) = &self.stage0 {
            p["stage0"] = s.clone();
        }
        p
    }
}

fn round4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

/// A rank question's answer from the chat model's answer over the verified candidates
/// (`graded`): their similarities, `ranking` = the verified ones at least `threshold`, by
/// similarity (the reranker's order breaks ties), at most K; the unverified reranked
/// candidates as `null` after them; `rerank`: every reranked candidate's score; `pipeline`.
pub fn finish_rank(plan: &Plan, graded: &Value) -> Value {
    let sims = &graded["similarities"];
    let mut verified: Vec<(usize, f64)> =
        plan.verified.iter().map(|&i| (i, sims[&plan.keys[i]].as_f64().unwrap_or(0.0))).collect();
    verified.sort_by(|a, b| b.1.total_cmp(&a.1).then(plan.scores[b.0].total_cmp(&plan.scores[a.0])));
    let mut similarities = Map::new();
    let mut ranking = Vec::new();
    for &(i, sim) in &verified {
        similarities.insert(plan.keys[i].clone(), sim.into());
        if sim >= plan.threshold && ranking.len() < plan.k {
            ranking.push(json!({"key": plan.keys[i], "similarity": sim}));
        }
    }
    let relevant = verified.iter().filter(|v| v.1 >= plan.threshold).count();
    let mut rerank = Map::new();
    for i in order(&plan.scores) {
        if !similarities.contains_key(&plan.keys[i]) {
            similarities.insert(plan.keys[i].clone(), Value::Null);
        }
        rerank.insert(plan.keys[i].clone(), round4(f64::from(plan.scores[i])).into());
    }
    let mut a = graded.clone();
    a["ranking"] = ranking.into();
    a["similarities"] = similarities.into();
    a["rerank"] = rerank.into();
    a["pipeline"] = plan.summary(relevant);
    a
}

/// An each_image question's answer (`entry`, the chat model's verdicts already at their images):
/// verified images keep their `noul` (inverted for an exclusion: P of matching the original
/// description), unverified reranked images get `noul: null`; every reranked image gets its
/// `rerank` score; `pipeline.top` lists the top K: verified images with `noul >= 0.5`, by `noul`
/// (the reranker's order breaks ties).
pub fn finish_images(plan: &Plan, entry: &mut Value) {
    let mut top: Vec<(usize, f64)> = Vec::new();
    let Some(list) = entry["images"].as_array_mut() else { return };
    for (j, &img) in plan.images.iter().enumerate() {
        let Some(slot) = list.get_mut(img) else { continue };
        if plan.verified.contains(&j) {
            if let Some(p) = slot["noul"].as_f64() {
                let p = if plan.inverted { 1.0 - p } else { p };
                slot["noul"] = p.into();
                if p >= 0.5 {
                    top.push((j, p));
                }
            }
        } else {
            *slot = json!({"type": "noul", "noul": Value::Null});
        }
        slot["rerank"] = round4(f64::from(plan.scores[j])).into();
    }
    top.sort_by(|a, b| b.1.total_cmp(&a.1).then(plan.scores[b.0].total_cmp(&plan.scores[a.0])));
    let relevant = top.len();
    let mut summary = plan.summary(relevant);
    summary["top"] = top.iter().take(plan.k).map(|&(j, _)| plan.images[j]).collect::<Vec<_>>().into();
    entry["pipeline"] = summary;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage0_replies_parse_leniently() {
        assert_eq!(parse_stage0("RETRIEVE"), Class::Retrieve);
        assert_eq!(parse_stage0("EXCLUDE: people"), Class::Exclude("people".into()));
        assert_eq!(parse_stage0("Exclude: \"letters B, N, M\".\n"), Class::Exclude("letters B, N, M".into()));
        assert_eq!(parse_stage0("**REASON** - two dogs"), Class::Reason);
        // No positive form, or anything else: the plain pipeline.
        assert_eq!(parse_stage0("EXCLUDE"), Class::Retrieve);
        assert_eq!(parse_stage0("I think this is about cats"), Class::Retrieve);
        let r = stage0_request("no people");
        assert!(r["messages"][1]["content"].as_str().unwrap().contains("\"no people\""));
        assert_eq!(r["chat_template_kwargs"]["enable_thinking"], false);
    }

    fn settings(k: usize, verify: Option<f64>) -> Settings {
        Settings { k, verify, understand: false }
    }

    #[test]
    fn verification_takes_the_reranker_top() {
        let s = settings(2, Some(1.5));
        let p = Plan::new(Kind::Noul, &s, &Class::Retrieve, vec![0.1, 0.9, 0.5, 0.7, 0.2]);
        // ceil(1.5 * 2) = 3: the three best by the reranker.
        assert_eq!(p.verified, vec![1, 3, 2]);
        assert_eq!(verify_count(&settings(8, Some(1.5)), &Class::Retrieve, 5), 5);
        assert_eq!(verify_count(&settings(8, None), &Class::Retrieve, 5), 0);
        assert_eq!(verify_count(&settings(2, Some(1.5)), &Class::Reason, 100), reason_cap());
        assert!(Plan::new(Kind::Noul, &s, &Class::Exclude("x".into()), vec![0.5]).inverted);
    }

    #[test]
    fn rank_top_k_holds_only_verified_relevant_candidates() {
        let s = settings(2, Some(1.5));
        let mut p = Plan::new(Kind::Rank, &s, &Class::Retrieve, vec![0.9, 0.8, 0.7, 0.6]);
        p.keys = ["a", "b", "c", "d"].map(String::from).to_vec();
        p.candidates = 10;
        // The chat model over a, b, c: b irrelevant, c and a relevant (equal: the reranker's
        // order puts a first).
        let graded = json!({"type": "rank", "similarities": {"a": 0.75, "b": 0.25, "c": 0.75},
                            "ranking": [], "legend": {}, "threshold": 0.5});
        let a = finish_rank(&p, &graded);
        assert_eq!(a["ranking"], json!([{"key": "a", "similarity": 0.75}, {"key": "c", "similarity": 0.75}]));
        let keys: Vec<&String> = a["similarities"].as_object().unwrap().keys().collect();
        assert_eq!(keys, ["a", "c", "b", "d"]);
        assert!(a["similarities"]["d"].is_null());
        assert_eq!(a["rerank"]["d"], 0.6);
        assert_eq!(a["pipeline"], json!({"candidates": 10, "reranked": 4, "verified": 3, "relevant": 2, "k": 2}));
    }

    #[test]
    fn image_top_k_and_exclusions() {
        let s = settings(1, Some(2.0));
        let mut p = Plan::new(Kind::Noul, &s, &Class::Retrieve, vec![0.9, 0.3, 0.6]);
        p.images = vec![4, 0, 2];
        let mut entry = json!({"images": [{"type": "noul", "noul": 0.9}, Value::Null,
                                          {"type": "noul", "noul": 0.2}, Value::Null,
                                          {"type": "noul", "noul": 0.8}]});
        finish_images(&p, &mut entry);
        // Verified: images 4 and 2 (the reranker's two best); 0 was reranked but not verified.
        assert_eq!(entry["images"][0], json!({"type": "noul", "noul": null, "rerank": 0.3}));
        assert_eq!(entry["pipeline"]["top"], json!([4]));
        assert_eq!(entry["pipeline"]["relevant"], 1);
        // An exclusion: the chat model's P is of the positive form.
        let mut p = Plan::new(Kind::Noul, &s, &Class::Exclude("people".into()), vec![0.9, 0.3]);
        p.images = vec![0, 1];
        let mut entry = json!({"images": [{"type": "noul", "noul": 0.1}, {"type": "noul", "noul": 0.95}]});
        finish_images(&p, &mut entry);
        assert_eq!(entry["images"][0]["noul"], 0.9);
        assert_eq!(entry["pipeline"]["top"], json!([0]));
    }
}
