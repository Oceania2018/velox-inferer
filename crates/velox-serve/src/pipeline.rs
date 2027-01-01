//! System One's routed judging of reranker-judged questions (`rank`, each_image `noul`; see
//! docs/systemone.md). The chat model understands an each_image description once and the route
//! follows from it:
//!
//! 0. **understand** (each_image, unless `reasoning_top_k` is 0 or `understand` is false): a
//!    scoring pass of the chat model (choice-style logits, no generation) classifies the
//!    description as `retrieve`, `exclude` or `reason`; for `exclude` a short bounded generation
//!    names what the photo must show (`base`, may be empty) and what it must not (`excluded`).
//!    Cached per description text across requests; bounded by a timeout, after which the
//!    description counts as `reason` (the chat model then verifies, which is always correct).
//! 1. **prefilter**: the coarse model keeps the best items (automatic above a size, or the
//!    request's own `prefilter`) for the retrieval text: the description, or for an exclusion its
//!    `base`, or (no base) the images least like `excluded`;
//! 2. **rerank**: the reranker scores every item kept; its score only orders them;
//! 3. **verify** (`exclude`, `reason`; rank questions that ask for it): the chat model judges the
//!    ORIGINAL description (it understands negation and counts) on the reranker's top K (`verify`
//!    times K; 1 by default); the top K are the verified items it judges relevant, by its value
//!    (the reranker's order breaks ties), fewer when some fail, never padded with unverified
//!    ones. `retrieve` stops after the reranker: its top K are the reranker's, marked unverified.
//!
//! Nothing compares a reranker score with a threshold. This module holds the parts without the
//! server: settings, stage 0 (prompts, parsing, the cache), which items the chat model verifies,
//! and the answers.
//!
//! **The text route** ([`TextPlan`]): a rank question asking for `"judge": "rerank"` (or any rank
//! question with `VELOX_TEXT_JUDGE=rerank`) on a server with the text reranker
//! (`--text-rerank-artifact`, Qwen3-Reranker) and without the VL reranker. The embedding model is
//! never used: the text reranker scores every candidate (at most [`text_max_candidates`]; a
//! request's `prefilter` is ignored and the answer says so) with the original question, while
//! stage 0 classifies the state with one scoring pass ([`classify_text`]; no generation, cached and
//! bounded like the images'). `retrieve`: the reranker alone (its probability, unverified).
//! `exclude` / `reason`: the chat model grades the reranker's top [`text_reason_top`] with the
//! original question and every other candidate is calibrated from them ([`finish_text`]). Rank
//! questions without `"judge"` stay on the chat model unless the operator opts them in.

use std::collections::{HashMap, VecDeque};

use serde_json::{json, Map, Value};

use crate::systemone::{self, Kind, Question};
use crate::{ApiError, ChatEngine, Delta, ScoreQuery};

/// Each_image K when the question gives no `reasoning_top_k` (`VELOX_PIPELINE_K`, default 8);
/// also the length of an unverified top list.
pub fn default_k() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_parse("VELOX_PIPELINE_K").unwrap_or(8))
}

/// The verification batch as a factor of K (`VELOX_PIPELINE_VERIFY`, >= 1, default 1: the chat
/// model verifies exactly the reranker's top K, and the top K are those it judges relevant).
pub fn default_verify() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_parse::<f64>("VELOX_PIPELINE_VERIFY").filter(|x| *x >= 1.0).unwrap_or(1.0))
}

/// The sampled cutoff (see `systemone::Probe`): how many segments to keep from the reranker's
/// scores of their heads. The first is always kept; a later one is kept while its head scores at
/// least `min`, and also when its head is below but the next head is not (one low head alone does
/// not cut); the cut falls before the first of two consecutive low heads (the last head counts as
/// followed by a low one).
pub fn probe_cut(heads: &[f32], min: f32) -> usize {
    let mut kept = heads.len().min(1);
    for s in 1..heads.len() {
        let low = heads[s] < min;
        let next_low = heads.get(s + 1).is_none_or(|&h| h < min);
        if low && next_low {
            break;
        }
        kept = s + 1;
    }
    kept
}

/// Whether stage 0 runs by default (`VELOX_PIPELINE_UNDERSTAND`, default on; `0` / `false` off).
pub fn default_understand() -> bool {
    static U: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *U.get_or_init(|| !matches!(std::env::var("VELOX_PIPELINE_UNDERSTAND").as_deref(), Ok("0" | "false")))
}

/// How long a request waits for stage 0 (`VELOX_PIPELINE_UNDERSTAND_MS`, default 800): past it
/// the description counts as `reason` and the result, when it comes, still fills the cache.
pub fn understand_timeout() -> std::time::Duration {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_millis(*N.get_or_init(|| env_parse("VELOX_PIPELINE_UNDERSTAND_MS").unwrap_or(800)))
}

fn env_parse<T: std::str::FromStr>(key: &str) -> Option<T> {
    std::env::var(key).ok().and_then(|v| v.parse().ok())
}

/// Images the chat model judges for an each_image question in the FG-CLIP + chat model mode
/// (`VELOX_PIPELINE_REASON_TOP`, default 16): an operator setting, never a request's.
pub fn reason_top() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_parse("VELOX_PIPELINE_REASON_TOP").filter(|n: &usize| (1..=256).contains(n)).unwrap_or(16))
}

/// Images the chat model judges for a `retrieve` question on the FG-CLIP + chat model route
/// (`VELOX_PIPELINE_ANCHOR_TOP`, default 2; operators only): FG-CLIP's best, the anchor of the
/// calibration (see [`ClipPlan::anchor_slope`]).
pub fn anchor_top() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_parse("VELOX_PIPELINE_ANCHOR_TOP").filter(|n: &usize| (1..=16).contains(n)).unwrap_or(2))
}

/// How far a FG-CLIP logit step moves the calibrated score (`VELOX_PIPELINE_ANCHOR_SLOPE`,
/// default 1.2; operators only): fitted leave-one-out on 40 COCO descriptions against the chat
/// model on all 256 images.
pub fn anchor_slope() -> f64 {
    static S: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *S.get_or_init(|| env_parse::<f64>("VELOX_PIPELINE_ANCHOR_SLOPE").filter(|x| x.is_finite() && *x > 0.0).unwrap_or(1.2))
}

/// [`anchor_slope`] for the multimodal embedding model's cosines
/// (`VELOX_WEMM_ANCHOR_SLOPE`, default [`DEFAULT_MULTIMODAL_ANCHOR_SLOPE`]; operators only).
pub fn multimodal_anchor_slope() -> f64 {
    static S: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        env_parse::<f64>("VELOX_WEMM_ANCHOR_SLOPE")
            .filter(|x| x.is_finite() && *x > 0.0)
            .unwrap_or(DEFAULT_MULTIMODAL_ANCHOR_SLOPE)
    })
}

/// Fitted on 52 COCO descriptions over 256 images against the chat model's verdicts (WeMM at 64
/// image tokens, the chat model on the top 32); see docs/systemone.md for the held-out numbers.
pub const DEFAULT_MULTIMODAL_ANCHOR_SLOPE: f64 = 80.0;

/// A calibrated score: the anchor's P moved along FG-CLIP's logit by `slope * (z - z_anchor)`,
/// `sigmoid(logit(clamp(p_anchor)) + slope * (z - z_anchor))`.
pub fn calibrate(p_anchor: f64, z_anchor: f32, z: f32, slope: f64) -> f64 {
    let p = p_anchor.clamp(1e-4, 1.0 - 1e-4);
    let x = (p / (1.0 - p)).ln() + slope * f64::from(z - z_anchor);
    1.0 / (1.0 + (-x).exp())
}

/// Whether each_image questions take the FG-CLIP + chat model route even with a reranker loaded
/// (`VELOX_PIPELINE_IMAGES=clip27`; default: only without a reranker).
pub fn force_clip27() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("VELOX_PIPELINE_IMAGES").is_ok_and(|v| v == "clip27"))
}

/// An each_image question on the FG-CLIP + chat model route (no reranker): the images its
/// prefilter kept (FG-CLIP's top [`reason_top`] for the retrieval text), FG-CLIP's whole order,
/// and whether the chat model judges the kept ones (`exclude`, `reason`) or not (`retrieve`).
#[derive(Clone, Debug)]
pub struct ClipPlan {
    pub list: usize,
    pub verifying: bool,
    pub kept: Vec<usize>,
    /// Image indexes by coarse rank (0 first).
    pub order: Vec<usize>,
    pub candidates: usize,
    pub stage0: Option<Value>,
    /// `retrieve`: the calibration's slope; the chat model judged FG-CLIP's top
    /// [`anchor_top`], the judged image with the higher P (better coarse rank on a tie) is the
    /// anchor, and every other image gets [`calibrate`] from its raw FG-CLIP logit (`z`).
    pub anchor_slope: Option<f64>,
    /// FG-CLIP's raw logit per image (before the sigmoid).
    pub z: Vec<f32>,
    /// The anchors (`retrieve`) and the judged images (`exclude` / `reason`) in use: the question's
    /// `pipeline.retrieve_top` / `reason_top`, else [`anchor_top`] / [`reason_top`]; echoed.
    pub retrieve_top: usize,
    pub reason_top: usize,
}

impl ClipPlan {
    /// The coarse ranks (0 = FG-CLIP's first) of the images the chat model judges, ascending.
    pub fn judged_ranks(&self) -> Vec<usize> {
        if !self.verifying {
            return Vec::new();
        }
        let rank: HashMap<usize, usize> = self.order.iter().enumerate().map(|(r, &i)| (i, r)).collect();
        let mut r: Vec<usize> = self.kept.iter().filter_map(|i| rank.get(i).copied()).collect();
        r.sort_unstable();
        r
    }
}

/// A FG-CLIP + chat model answer (`entry`: the chat model's verdicts at their images when it
/// judged): judged images keep its `noul` and say `"verified": true`; unjudged (K = 0) the kept
/// images answer `{"type": "noul", "noul": null, "verified": false}`. `pipeline.top`: judged, the
/// images with `noul >= 0.5` by `noul` (coarse rank breaks ties), never padded; unjudged,
/// FG-CLIP's top K. A `retrieve` question's answer is anchored (see [`finish_anchored`]). Every
/// image's `coarse` comes from the prefilter as usual.
pub fn finish_clip(plan: &ClipPlan, entry: &mut Value) {
    if plan.verifying && plan.anchor_slope.is_some() && finish_anchored(plan, entry) {
        return;
    }
    let rank: HashMap<usize, usize> = plan.order.iter().enumerate().map(|(r, &i)| (i, r)).collect();
    let mut top: Vec<(usize, f64)> = Vec::new();
    let Some(list) = entry["images"].as_array_mut() else { return };
    for &img in &plan.kept {
        let Some(slot) = list.get_mut(img) else { continue };
        match slot["noul"].as_f64().filter(|_| plan.verifying) {
            Some(p) => {
                slot["verified"] = true.into();
                if p >= 0.5 {
                    top.push((img, p));
                }
            }
            None => *slot = json!({"type": "noul", "noul": Value::Null, "verified": false}),
        }
    }
    let (top, relevant): (Vec<usize>, Option<usize>) = if plan.verifying {
        let r = |i: &usize| rank.get(i).copied().unwrap_or(usize::MAX);
        top.sort_by(|a, b| b.1.total_cmp(&a.1).then(r(&a.0).cmp(&r(&b.0))));
        let n = top.len();
        (top.into_iter().take(plan.list).map(|(i, _)| i).collect(), Some(n))
    } else {
        (plan.order.iter().copied().take(plan.list).collect(), None)
    };
    let mut p = json!({"mode": "clip27", "candidates": plan.candidates,
                       "retrieve_top": plan.retrieve_top, "reason_top": plan.reason_top,
                       "verified": if plan.verifying { plan.kept.len() } else { 0 }, "k": plan.list, "top": top});
    if let Some(r) = relevant {
        p["relevant"] = r.into();
        p["judged_ranks"] = plan.judged_ranks().into();
    }
    if let Some(s) = &plan.stage0 {
        p["stage0"] = s.clone();
    }
    entry["pipeline"] = p;
}

/// A question's resolved settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// K of the chat model's stage; 0: it never runs (nor stage 0).
    pub k: usize,
    /// Length of the top list (`k`, or for an unverified answer the question's `limit` / the
    /// default K).
    pub list: usize,
    pub verify: f64,
    pub understand: bool,
}

impl Settings {
    /// `pipeline` over the defaults: each_image questions verify K = 8 by default, rank questions
    /// only when they ask (`reasoning_top_k` > 0).
    pub fn of(q: &Question) -> Self {
        let p = &q.pipeline;
        let image = q.kind == Kind::Noul;
        let k = p.reasoning_top_k.unwrap_or(if image { default_k() } else { 0 });
        Settings {
            k,
            list: if k > 0 { k } else { q.limit.unwrap_or_else(default_k).max(1) },
            verify: p.verify.unwrap_or_else(default_verify),
            understand: image && k > 0 && p.understand.unwrap_or_else(default_understand),
        }
    }
}

/// Stage 0's reading of a description.
#[derive(Clone, Debug, PartialEq)]
pub enum Class {
    /// It names what the image should show: the reranker alone.
    Retrieve,
    /// It asks for images without `excluded`, showing `base` (empty: anything).
    Exclude { base: String, excluded: String },
    /// It needs counting, comparing or checking a condition.
    Reason,
}

impl Class {
    pub fn name(&self) -> &'static str {
        match self {
            Class::Retrieve => "retrieve",
            Class::Exclude { .. } => "exclude",
            Class::Reason => "reason",
        }
    }

    /// Whether the chat model verifies this class's candidates.
    pub fn verifies(&self) -> bool {
        !matches!(self, Class::Retrieve)
    }
}

/// The choice question that classifies `description` (one scoring pass).
pub fn classify_question(description: &str) -> Result<Question, ApiError> {
    let body = json!({
        "state": format!("An image search description: \"{description}\""),
        "system": "You classify image search descriptions.",
        "questions": {"kind": {
            "type": "choice",
            "instructions": "What does the description ask for?",
            "criteria": {
                "retrieve": "photos showing what it names: objects, animals, people, a scene, attributes or an action \
                             (\"a cat\", \"a dog on a sofa\", \"a red bus\")",
                "exclude": "photos WITHOUT something, said outright or implied (\"no people\", \"not a cat\", \
                            \"a street without cars\", \"an empty street\", \"a room with nobody in it\")",
                "reason": "photos to check by counting, comparing or testing a condition (\"two dogs\", \
                           \"more cats than dogs\", \"a clock showing 3 o'clock\", \"exactly one elephant\")",
            },
        }},
    });
    let mut r = systemone::parse(&body)?;
    Ok(r.questions.remove(0))
}

/// The bounded generation that splits an exclusion into what the photo shows and what it must not.
pub fn exclude_request(description: &str) -> Value {
    let user = format!(
        "The image search description \"{description}\" asks for photos without something.\n\
         Reply in exactly two lines:\nSHOW: <what the photo must show, or none>\n\
         WITHOUT: <what must not be in the photo>"
    );
    json!({
        "messages": [
            {"role": "system", "content": "You rewrite image search descriptions. Follow the reply format exactly."},
            {"role": "user", "content": user},
        ],
        "max_tokens": 24,
        "temperature": 0.0,
        "presence_penalty": 0.0,
        "chat_template_kwargs": {"enable_thinking": false},
    })
}

/// The question the reranker and the coarse model retrieve by when the description was the whole
/// instructions and an exclusion replaces it by `text`.
pub fn retrieval_question(text: &str) -> String {
    format!("Does the image show {text}?")
}

/// `(base, excluded)` from the generation's reply; `None` without an `excluded` part.
pub fn parse_exclude(reply: &str) -> Option<(String, String)> {
    let mut base = String::new();
    let mut excluded = String::new();
    for line in reply.lines() {
        let line = line.trim().trim_start_matches(['*', '-', ' ']);
        let clean = |s: &str| s.trim().trim_matches(['"', '\'', '`', '.', '*', ' ']).to_string();
        let upper = line.to_ascii_uppercase();
        if upper.starts_with("SHOW") {
            base = line.split_once(':').map(|(_, v)| clean(v)).unwrap_or_default();
        } else if upper.starts_with("WITHOUT") {
            excluded = line.split_once(':').map(|(_, v)| clean(v)).unwrap_or_default();
        }
    }
    if matches!(base.to_ascii_lowercase().as_str(), "none" | "nothing" | "anything" | "n/a" | "-") {
        base.clear();
    }
    (!excluded.is_empty()).then_some((base, excluded))
}

/// Stage 0 on the engine: the scoring pass, and for `exclude` the generation. An exclusion
/// without a readable `excluded` part, or any failure, is `reason`.
pub fn classify(engine: &dyn ChatEngine, description: &str) -> Class {
    let run = || -> Result<Class, ApiError> {
        let q = classify_question(description)?;
        let query = ScoreQuery {
            request: &q.request,
            candidates: &q.candidates,
            branches: &q.branches,
            slot_token: None,
            layers: None,
            attachments: &[],
        };
        let out = engine.score(std::slice::from_ref(&query))?;
        let a = systemone::answer(&q, &out.first().map(|o| o.logprobs.clone()).unwrap_or_default())?;
        Ok(match a["choice"].as_str() {
            Some("retrieve") => Class::Retrieve,
            Some("exclude") => {
                let mut text = String::new();
                let mut emit = |d| {
                    if let Delta::Content(c) = d {
                        text.push_str(&c);
                    }
                };
                // Short, and its result is cached for later requests: always finished.
                engine.generate(&exclude_request(description), &mut emit, &|| false)?;
                match parse_exclude(&text) {
                    Some((base, excluded)) => Class::Exclude { base, excluded },
                    None => Class::Reason,
                }
            }
            _ => Class::Reason,
        })
    };
    run().unwrap_or_else(|e| {
        eprintln!("[systemone] stage 0 failed ({}); verifying with the chat model", e.message);
        Class::Reason
    })
}

/// Stage 0 results by description text, across requests (least recently used out).
pub struct Stage0Cache {
    map: HashMap<String, Class>,
    order: VecDeque<String>,
    cap: usize,
}

impl Stage0Cache {
    pub fn new(cap: usize) -> Self {
        Stage0Cache { map: HashMap::new(), order: VecDeque::new(), cap: cap.max(1) }
    }

    pub fn get(&mut self, text: &str) -> Option<Class> {
        let c = self.map.get(text)?.clone();
        if let Some(i) = self.order.iter().position(|t| t == text) {
            let t = self.order.remove(i).expect("present");
            self.order.push_back(t);
        }
        Some(c)
    }

    pub fn insert(&mut self, text: String, class: Class) {
        if self.map.insert(text.clone(), class).is_none() {
            self.order.push_back(text);
            while self.order.len() > self.cap {
                if let Some(old) = self.order.pop_front() {
                    self.map.remove(&old);
                }
            }
        }
    }
}

/// Indexes of `scores` from the highest (ties: the lower index first).
pub fn order(scores: &[f32]) -> Vec<usize> {
    let mut o: Vec<usize> = (0..scores.len()).collect();
    o.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    o
}

/// A reranker-judged question between stage 2 and its answer.
#[derive(Clone, Debug)]
pub struct Plan {
    pub kind: Kind,
    /// Length of the top list.
    pub list: usize,
    /// rank: the reranked candidates' keys; each_image: the reranked images' indexes.
    pub keys: Vec<String>,
    pub images: Vec<usize>,
    /// The reranker's score per reranked item, oriented so higher is the better candidate
    /// (`1 - score` of `excluded` for an exclusion without a base).
    pub scores: Vec<f32>,
    /// Whether the chat model verifies (else the answer is the reranker's order, unverified).
    pub verifying: bool,
    /// Indexes into `keys` / `images` the chat model verifies.
    pub verified: Vec<usize>,
    pub threshold: f64,
    /// Items of the question before any stage (rank candidates; images).
    pub candidates: usize,
    pub stage0: Option<Value>,
}

impl Plan {
    /// The chat model verifies the reranker's top `ceil(verify * K)` when `verifying`.
    pub fn new(kind: Kind, s: &Settings, verifying: bool, scores: Vec<f32>) -> Plan {
        let n = if verifying { ((s.verify * s.k as f64).ceil() as usize).min(scores.len()) } else { 0 };
        let verified = order(&scores).into_iter().take(n).collect();
        Plan {
            kind,
            list: s.list,
            keys: Vec::new(),
            images: Vec::new(),
            scores,
            verifying: verifying && n > 0,
            verified,
            threshold: 0.5,
            candidates: 0,
            stage0: None,
        }
    }

    fn summary(&self, relevant: Option<usize>) -> Value {
        let mut p = json!({"candidates": self.candidates, "reranked": self.scores.len(),
                           "verified": self.verified.len(), "k": self.list});
        if let Some(r) = relevant {
            p["relevant"] = r.into();
        }
        if let Some(s) = &self.stage0 {
            p["stage0"] = s.clone();
        }
        p
    }
}

fn round4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

/// A rank question's answer. Verifying (`graded`: the chat model's answer over the verified
/// candidates): their similarities, `ranking` = the verified ones at least `threshold`, by
/// similarity (the reranker's order breaks ties), at most K. Not verifying (`graded`: the
/// question's empty answer, for its legend and threshold): every similarity `null`, `ranking` =
/// the reranker's top K as `{"key", "rerank", "verified": false}`. Both: unverified candidates
/// `null` in `similarities` (reranker order), `rerank` for every reranked candidate, `pipeline`.
pub fn finish_rank(plan: &Plan, graded: &Value) -> Value {
    let sims = &graded["similarities"];
    let mut similarities = Map::new();
    let mut ranking = Vec::new();
    let mut relevant = None;
    if plan.verifying {
        let mut verified: Vec<(usize, f64)> =
            plan.verified.iter().map(|&i| (i, sims[&plan.keys[i]].as_f64().unwrap_or(0.0))).collect();
        verified.sort_by(|a, b| b.1.total_cmp(&a.1).then(plan.scores[b.0].total_cmp(&plan.scores[a.0])));
        for &(i, sim) in &verified {
            similarities.insert(plan.keys[i].clone(), sim.into());
            if sim >= plan.threshold && ranking.len() < plan.list {
                ranking.push(json!({"key": plan.keys[i], "similarity": sim}));
            }
        }
        relevant = Some(verified.iter().filter(|v| v.1 >= plan.threshold).count());
    } else {
        for i in order(&plan.scores).into_iter().take(plan.list) {
            ranking.push(json!({"key": plan.keys[i], "rerank": round4(f64::from(plan.scores[i])), "verified": false}));
        }
    }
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
/// verified images keep the chat model's `noul` and say `"verified": true`; other reranked images
/// answer `{"type": "noul", "noul": null, "verified": false}`; every reranked image has its
/// `rerank` score. `pipeline.top` is the top K: verifying, the verified images with `noul >= 0.5`
/// by `noul` (the reranker's order breaks ties); otherwise the reranker's top K.
pub fn finish_images(plan: &Plan, entry: &mut Value) {
    let mut top: Vec<(usize, f64)> = Vec::new();
    let Some(list) = entry["images"].as_array_mut() else { return };
    for (j, &img) in plan.images.iter().enumerate() {
        let Some(slot) = list.get_mut(img) else { continue };
        if plan.verified.contains(&j) && slot["noul"].is_number() {
            let p = slot["noul"].as_f64().unwrap_or(0.0);
            slot["verified"] = true.into();
            if p >= 0.5 {
                top.push((j, p));
            }
        } else {
            *slot = json!({"type": "noul", "noul": Value::Null, "verified": false});
        }
        slot["rerank"] = round4(f64::from(plan.scores[j])).into();
    }
    let (top, relevant): (Vec<usize>, Option<usize>) = if plan.verifying {
        top.sort_by(|a, b| b.1.total_cmp(&a.1).then(plan.scores[b.0].total_cmp(&plan.scores[a.0])));
        let n = top.len();
        (top.iter().take(plan.list).map(|&(j, _)| plan.images[j]).collect(), Some(n))
    } else {
        (order(&plan.scores).into_iter().take(plan.list).map(|j| plan.images[j]).collect(), None)
    };
    let mut summary = plan.summary(relevant);
    summary["top"] = top.into();
    entry["pipeline"] = summary;
}

/// A `retrieve` answer: the judged images keep the chat model's P (`"verified": true`); the
/// anchor is the one with the higher P (better coarse rank on a tie); every other image answers
/// `{"type": "noul", "noul": Q, "verified": false, "calibrated": true}` with Q = [`calibrate`] of
/// its FG-CLIP logit (4 decimals). `pipeline.top` lists the images whose score is at least 0.5,
/// by score (coarse rank breaks ties), at most K, never padded; `pipeline.anchor` = `{"rank",
/// "p", "slope"}`. `false` when the chat model judged nothing (the plain answer then).
pub fn finish_anchored(plan: &ClipPlan, entry: &mut Value) -> bool {
    let slope = plan.anchor_slope.unwrap_or_else(anchor_slope);
    let rank: HashMap<usize, usize> = plan.order.iter().enumerate().map(|(r, &i)| (i, r)).collect();
    let r = |i: &usize| rank.get(i).copied().unwrap_or(usize::MAX);
    let Some(list) = entry["images"].as_array_mut() else { return false };
    let judged: Vec<(usize, f64)> = plan
        .kept
        .iter()
        .filter_map(|&i| list.get(i).and_then(|s| s["noul"].as_f64()).map(|p| (i, p)))
        .collect();
    let Some(&(a, pa)) = judged.iter().max_by(|x, y| x.1.total_cmp(&y.1).then(r(&y.0).cmp(&r(&x.0)))) else {
        return false;
    };
    let za = plan.z.get(a).copied().unwrap_or(0.0);
    let mut scores: Vec<(usize, f64)> = Vec::with_capacity(list.len());
    for (i, slot) in list.iter_mut().enumerate() {
        if let Some(&(_, p)) = judged.iter().find(|(j, _)| *j == i) {
            slot["verified"] = true.into();
            scores.push((i, p));
            continue;
        }
        let Some(&z) = plan.z.get(i) else { continue };
        let q = calibrate(pa, za, z, slope);
        *slot = json!({"type": "noul", "noul": round4(q), "verified": false, "calibrated": true});
        scores.push((i, q));
    }
    let mut top: Vec<(usize, f64)> = scores.into_iter().filter(|s| s.1 >= 0.5).collect();
    let relevant = top.len();
    top.sort_by(|x, y| y.1.total_cmp(&x.1).then(r(&x.0).cmp(&r(&y.0))));
    let mut p = json!({"mode": "clip27", "candidates": plan.candidates, "verified": judged.len(), "k": plan.list,
                       "retrieve_top": plan.retrieve_top, "reason_top": plan.reason_top,
                       "relevant": relevant, "judged_ranks": plan.judged_ranks(),
                       "anchor": {"rank": r(&a), "p": pa, "slope": slope},
                       "top": top.into_iter().take(plan.list).map(|t| t.0).collect::<Vec<_>>()});
    if let Some(s) = &plan.stage0 {
        p["stage0"] = s.clone();
    }
    entry["pipeline"] = p;
    true
}

// ---- The text route (rank questions on the text reranker; see docs/systemone.md) ----

/// Whether rank questions WITHOUT `"judge"` take the text route when the text reranker is loaded
/// (`VELOX_TEXT_JUDGE=rerank`; default off: only questions asking for `"judge": "rerank"` do, and
/// the others stay on the chat model whatever `VELOX_SYSTEMONE_JUDGE` says).
pub fn text_judge_default() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| matches!(std::env::var("VELOX_TEXT_JUDGE").as_deref(), Ok("rerank" | "reranker")))
}

/// The slope `a` of an exclude / reason question's calibration, `sigmoid(a * z + b)` with `b`
/// fitted per request on the judged candidates (`VELOX_TEXT_ANCHOR_SLOPE`; operators only). The
/// default follows the judge form ([`text_judge_each`]), each fitted leave-one-out by
/// cross-entropy of the calibrated candidates against the chat model (docs/systemone.md): `each`
/// 0.45 (its P(true) on the reranker's ranks 33-128 of 50 work-order descriptions), `rank` 0.40
/// (its similarities over every candidate of 48 sets).
pub fn text_anchor_slope() -> f64 {
    static S: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let default = if text_judge_each() { DEFAULT_TEXT_ANCHOR_SLOPE_EACH } else { DEFAULT_TEXT_ANCHOR_SLOPE_RANK };
        env_parse::<f64>("VELOX_TEXT_ANCHOR_SLOPE").filter(|x| x.is_finite() && *x > 0.0).unwrap_or(default)
    })
}

/// See [`text_anchor_slope`].
pub const DEFAULT_TEXT_ANCHOR_SLOPE_EACH: f64 = 0.45;
pub const DEFAULT_TEXT_ANCHOR_SLOPE_RANK: f64 = 0.40;

/// Candidates the chat model grades for a `retrieve` question on the text route when the question
/// sets no `pipeline.retrieve_top`: the text reranker's best (`VELOX_TEXT_RETRIEVE_TOP`, default 32,
/// at most 512; 0: the reranker alone; operators only). Under the short-task reranker scores 48
/// passed the refit on the label sets (fresh 0.827 -> 0.839) and 32 gave part of it (0.831) for
/// ~80 ms less; 32 is the default (user decision, docs/systemone.md).
pub fn text_retrieve_top() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        env_parse("VELOX_TEXT_RETRIEVE_TOP").filter(|n: &usize| *n <= systemone::MAX_RANK_CANDIDATES).unwrap_or(32)
    })
}

/// The veto floor of a `retrieve` question on the text route (`VELOX_TEXT_RETRIEVE_FLOOR`, in (0, 1];
/// unset: off). When set, the chat model grades only the candidates of the reranker's top
/// `retrieve_top` whose reranker probability is at least the floor, and every other candidate keeps
/// its reranker probability (no calibration): the chat model can turn the reranker's yes into a no,
/// never its no into a yes. On the label sets the 27B's retrieve false positives were mostly
/// candidates the reranker had put below 0.3 (fresh 0.825 -> 0.883 at 0.3, dev unchanged; 12-06).
pub fn text_retrieve_floor() -> Option<f64> {
    static F: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *F.get_or_init(|| env_parse::<f64>("VELOX_TEXT_RETRIEVE_FLOOR").filter(|x| *x > 0.0 && *x <= 1.0))
}

/// Candidates the chat model grades for an `exclude` question on the text route
/// (`VELOX_TEXT_EXCLUDE_TOP`, default [`text_reason_top`], at most 512; operators only). 0: the
/// reranker alone, its probability unverified (as `retrieve_top` 0): with a reranker fine-tuned on
/// exclusions the 27B's verdicts and the calibration of the rest undid its gains (live, fresh +
/// fresh2 exclude 0.73 with the 27B vs 0.92 offline for the reranker alone; 12-06).
pub fn text_exclude_top() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| exclude_top_from(env_parse("VELOX_TEXT_EXCLUDE_TOP")))
}

fn exclude_top_from(v: Option<usize>) -> usize {
    v.filter(|n| *n <= systemone::MAX_RANK_CANDIDATES).unwrap_or_else(text_reason_top)
}

/// Candidates the chat model grades for a `reason` question on the text route: the text
/// reranker's best (`VELOX_TEXT_REASON_TOP`, default 32, at most 512; operators only). 0: the
/// reranker alone, its probability unverified (as `VELOX_TEXT_EXCLUDE_TOP` 0), for a chat model
/// that judges reasons worse than the reranker ranks them.
pub fn text_reason_top() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        env_parse("VELOX_TEXT_REASON_TOP")
            .filter(|n: &usize| *n <= systemone::MAX_RANK_CANDIDATES)
            .unwrap_or(32)
    })
}

/// Candidates a text-route question may list (`VELOX_TEXT_MAX_CANDIDATES`, default 1024, at most
/// [`systemone::MAX_PREFILTER_CANDIDATES`]); more is a 400.
pub fn text_max_candidates() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        env_parse("VELOX_TEXT_MAX_CANDIDATES")
            .filter(|n: &usize| (1..=systemone::MAX_PREFILTER_CANDIDATES).contains(n))
            .unwrap_or(1024)
    })
}

/// The ranking threshold of a text-route question that sets none (`VELOX_TEXT_THRESHOLD`, default
/// 0.3, in [0, 1]); a question's own `threshold` wins. The chat path keeps 0.5.
pub fn text_threshold() -> f64 {
    static T: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *T.get_or_init(|| env_parse::<f64>("VELOX_TEXT_THRESHOLD").filter(|x| (0.0..=1.0).contains(x)).unwrap_or(0.3))
}

/// The text stage 0 reads of a rank question (`VELOX_TEXT_STAGE0_TEXT`): `state` (default) the
/// state alone, `both` the state and the instructions.
pub fn text_description(q: &Question) -> String {
    static MODE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let mode = MODE.get_or_init(|| std::env::var("VELOX_TEXT_STAGE0_TEXT").unwrap_or_default());
    let text = if mode == "both" { format!("{}\n{}", q.state, q.instructions) } else { q.state.clone() };
    text.chars().take(2000).collect()
}

/// Whether the chat model may grade a text-route question (unless `reasoning_top_k` is 0).
pub fn text_verifies(q: &Question) -> bool {
    q.pipeline.reasoning_top_k != Some(0)
}

/// Whether text stage 0 runs for a text-route question (it may grade, and `understand` is not
/// false; default [`default_understand`]). Without stage 0 the question counts as `reason`.
pub fn text_understands(q: &Question) -> bool {
    text_verifies(q) && q.pipeline.understand.unwrap_or_else(default_understand)
}

/// The text reranker's instruction (`VELOX_TEXT_RERANK_INSTRUCTION`): unset, the short generic
/// task [`systemone::DEFAULT_RANK_INSTRUCTION`]; `question`, the question's own instructions (the
/// behaviour before rerank17); any other text, that text. The query is always the state. A long
/// rubric as the Instruct moved Qwen3-Reranker's scores far from what the short task gives (mean
/// |d| 0.18-0.24 on the labelled pairs) and cost accuracy: the reranker alone at 0.3 on the fresh
/// blind-labelled set 0.610 with the question's instructions, 0.772 with the short task
/// (docs/systemone.md).
pub fn text_rerank_instruction() -> Option<&'static str> {
    static I: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    I.get_or_init(|| rerank_instruction_from(std::env::var("VELOX_TEXT_RERANK_INSTRUCTION").ok().as_deref()))
        .as_deref()
}

/// [`text_rerank_instruction`] for a `VELOX_TEXT_RERANK_INSTRUCTION` value (`None`: the
/// question's instructions).
pub fn rerank_instruction_from(env: Option<&str>) -> Option<String> {
    match env.map(str::trim) {
        None | Some("") => Some(systemone::DEFAULT_RANK_INSTRUCTION.to_string()),
        Some(v) if v.eq_ignore_ascii_case("question") => None,
        Some(v) => Some(v.to_string()),
    }
}

/// The stage 0 cache holds image and text descriptions apart (their prompts differ).
pub fn text_cache_key(description: &str) -> String {
    format!("{TEXT_KEY}{description}")
}

/// The prefix of [`text_cache_key`].
pub const TEXT_KEY: &str = "text\u{0}";

/// The choice question that classifies a text search request (one scoring pass; nothing is
/// generated on the text route). Class definitions only, no example requests: tuned on 25 of 50
/// labelled work-order descriptions (docs/systemone.md).
pub fn classify_text_question(description: &str) -> Result<Question, ApiError> {
    let body = json!({
        "state": format!("A search request over text records (work orders, notes, documents):
\"{description}\""),
        "system": "You classify search requests.",
        "questions": {"kind": {
            "type": "choice",
            "instructions": "Is the request a report of a problem (retrieve), a problem with something ruled out                              (exclude), or a condition a matching record must meet beyond its item and problem (reason)?",
            "criteria": {
                "retrieve": "a reported problem or a topic: an item or system and what is wrong with it, however                              detailed (where, the symptom, a part or cause the reporter suspects)",
                "exclude": "a problem or topic with something ruled out (without or other than a part, cause, place                             or kind of problem)",
                "reason": "a condition on the record beyond its item and problem: what caused it, what it led to,                            what was found, replaced or done, a relation between two things, a count, a date or an amount",
            },
        }},
    });
    let mut r = systemone::parse(&body)?;
    Ok(r.questions.remove(0))
}

/// The probability of `retrieve` text stage 0 needs before it answers `retrieve`
/// (`VELOX_TEXT_STAGE0_RETRIEVE_MIN`, default 0.8): below it the question goes to the chat model
/// (`exclude` or `reason`, whichever is likelier), since sending a reasoning request to the
/// reranker alone costs accuracy and the reverse only one grading pass.
pub fn text_stage0_retrieve_min() -> f64 {
    static M: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *M.get_or_init(|| env_parse::<f64>("VELOX_TEXT_STAGE0_RETRIEVE_MIN").filter(|x| (0.0..=1.0).contains(x)).unwrap_or(0.8))
}

/// Text stage 0's class from its choice answer's probabilities (see [`text_stage0_retrieve_min`]).
pub fn text_class(probabilities: &Value, retrieve_min: f64) -> Class {
    let p = |k: &str| probabilities[k].as_f64().unwrap_or(0.0);
    if p("retrieve") >= retrieve_min {
        Class::Retrieve
    } else if p("exclude") >= p("reason") {
        Class::Exclude { base: String::new(), excluded: String::new() }
    } else {
        Class::Reason
    }
}

/// Text stage 0 on the engine: the scoring pass only (an exclusion carries no base / excluded
/// parts), then [`text_class`]. Any failure is `reason`.
pub fn classify_text(engine: &dyn ChatEngine, description: &str) -> Class {
    let run = || -> Result<Class, ApiError> {
        let q = classify_text_question(description)?;
        let query = ScoreQuery {
            request: &q.request,
            candidates: &q.candidates,
            branches: &q.branches,
            slot_token: None,
            layers: None,
            attachments: &[],
        };
        let out = engine.score(std::slice::from_ref(&query))?;
        let a = systemone::answer(&q, &out.first().map(|o| o.logprobs.clone()).unwrap_or_default())?;
        Ok(text_class(&a["probabilities"], text_stage0_retrieve_min()))
    };
    run().unwrap_or_else(|e| {
        eprintln!("[systemone] text stage 0 failed ({}); grading with the chat model", e.message);
        Class::Reason
    })
}

/// How the chat model grades a text-route question's judged candidates (`VELOX_TEXT_JUDGE_FORM`):
/// `each` (default) one yes / no question per candidate ([`each_questions`]), `rank` the rank
/// question restricted to them (one prompt, the rating scale).
pub fn text_judge_each() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("VELOX_TEXT_JUDGE_FORM").as_deref() != Ok("rank"))
}

/// The question every candidate gets in the `each` form.
pub const EACH_QUESTION: &str = "Does this record match the request, as the task above defines it?";

/// Wording `f` of the `each` form: rules added to the shared prefix, before the candidates (the
/// per-candidate part does not change, nor the latency). Generic: a match needs the same item or
/// system and the same kind of problem; conditions and exclusions apply literally.
pub const EACH_RULES_F: &str = "Judge each candidate record below on its own against the request and the task \
    above. A record matches only when it is about the same item or system AND the same kind of problem as the \
    request; the same item with a different kind of problem does not match. Apply every condition and exclusion \
    the request states literally, judging the record by what was actually found when it names the cause.";

/// The `each` form's wording (`VELOX_TEXT_JUDGE_WORDING`): `f` (default) [`EACH_RULES_F`] before
/// the candidates, `a` the question alone (the wording before rerank16). On a fresh set of 20
/// descriptions never used for tuning (254 sure blind-labelled pairs) `f` beat `a` overall 0.815 ->
/// 0.846 and on every class (docs/systemone.md).
pub fn text_judge_rules() -> Option<&'static str> {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    (!*W.get_or_init(|| std::env::var("VELOX_TEXT_JUDGE_WORDING").is_ok_and(|v| v.eq_ignore_ascii_case("a"))))
        .then_some(EACH_RULES_F)
}

/// Wording `r2` of the `each` form for a stage-0 `reason` question, in place of [`EACH_RULES_F`]: a
/// reason description names a property a record must have (a kind of cause, a part, a kind of fix,
/// a circumstance), which the same-item, same-problem test of `f` contradicts. On the labelled sets
/// (reason pairs, chosen on dev, held-out read once) the 27B's AUC went 0.67 -> 0.89 and the
/// pipeline's reason accuracy 0.79 -> 0.83 at threshold 0.3 (qwen-llm-inferencer
/// image-relevance/pipeline_eval/reason_wording.py).
pub const EACH_RULES_REASON: &str = "Judge each candidate record below on its own. This request does not ask     for records similar to one problem: it names a property a record must have, such as a kind of cause, a part,     a kind of fix or a circumstance. Here that property replaces the same-item, same-problem test of the task     above: the item or system does not need to match. A record matches when what was reported together with what     the technician found shows that property, including what those facts clearly imply about cause and location     even if the record does not use the request's words. A record that is only on a related topic, or about a     similar item, does not match. If the record does not show the property, or the property cannot be known from     one record, it does not match.";

/// Whether a stage-0 `reason` question's `each` form uses [`EACH_RULES_REASON`]
/// (`VELOX_TEXT_REASON_WORDING=r2`; unset: the wording of every class, [`text_judge_rules`]).
pub fn text_reason_wording() -> bool {
    static R: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *R.get_or_init(|| std::env::var("VELOX_TEXT_REASON_WORDING").is_ok_and(|v| v.eq_ignore_ascii_case("r2")))
}

/// The `each` form's rules for a question of stage-0 class `class` (see [`text_reason_wording`]).
pub fn each_rules(class: &Class, reason_wording: bool) -> Option<&'static str> {
    if reason_wording && matches!(class, Class::Reason) { Some(EACH_RULES_REASON) } else { text_judge_rules() }
}

/// The name of the `each` form's question `k` of rank question `name` (never a request's: it holds
/// a control character).
pub fn each_name(name: &str, k: usize) -> String {
    format!("{name}\u{1}{k}")
}

/// The `each` form: one noul question per text of `texts` (the judged candidates, in order), named
/// [`each_name`]. Every prompt is the rank question's system and state, then "Question:" with its
/// instructions (a prefix all of them share, fed once), then "Candidate record: <text>" and
/// [`EACH_QUESTION`]; the similarity is P(true). The rules come from [`each_rules`].
pub fn each_questions(name: &str, src: &systemone::RankSource, texts: &[&str], class: &Class)
    -> Result<Vec<Question>, ApiError> {
    each_questions_with(name, src, texts, each_rules(class, text_reason_wording()))
}

/// [`each_questions`] with `rules` (see [`text_judge_rules`]) between the instructions and the
/// candidate, part of the prefix every candidate shares.
pub fn each_questions_with(
    name: &str,
    src: &systemone::RankSource,
    texts: &[&str],
    rules: Option<&str>,
) -> Result<Vec<Question>, ApiError> {
    let head = match rules {
        Some(r) => format!("{}\n\n{r}", src.instructions),
        None => src.instructions.clone(),
    };
    let mut out = Vec::with_capacity(texts.len());
    // At most 64 questions per parsed request.
    for (c, chunk) in texts.chunks(32).enumerate() {
        let mut qs = Map::new();
        for (j, t) in chunk.iter().enumerate() {
            let instructions = format!("{head}\n\nCandidate record: {}\n\n{EACH_QUESTION}", t.replace('\n', " "));
            qs.insert(format!("j{:04}", c * 32 + j), json!({"type": "noul", "judge": "chat", "instructions": instructions}));
        }
        let body = json!({"state": src.state, "system": src.system, "questions": qs});
        for mut q in systemone::parse(&body)?.questions {
            let k: usize = q.name[1..].parse().map_err(|_| ApiError::internal("each form: question name"))?;
            q.name = each_name(name, k);
            out.push(q);
        }
    }
    Ok(out)
}

/// The logit of a reranker probability (clamped away from 0 and 1).
pub fn logit(p: f32) -> f32 {
    let p = f64::from(p).clamp(1e-7, 1.0 - 1e-7);
    (p / (1.0 - p)).ln() as f32
}

/// The offset `b` minimising the cross-entropy of `sigmoid(a * z_i + b)` against `y_i` (the
/// judged candidates' similarities): its gradient `sum(sigmoid(a z_i + b) - y_i)` grows with `b`,
/// so bisection on [-60, 60] finds it (an end when every `y` is 0 or 1).
pub fn fit_offset(z: &[f32], y: &[f64], a: f64) -> f64 {
    let (mut lo, mut hi) = (-60.0f64, 60.0f64);
    for _ in 0..80 {
        let b = (lo + hi) / 2.0;
        let g: f64 = z
            .iter()
            .zip(y)
            .map(|(&zi, &yi)| 1.0 / (1.0 + (-(a * f64::from(zi) + b)).exp()) - yi.clamp(0.0, 1.0))
            .sum();
        if g > 0.0 {
            hi = b;
        } else {
            lo = b;
        }
    }
    (lo + hi) / 2.0
}

/// A rank question on the text route between the text reranker and its answer.
#[derive(Clone, Debug)]
pub struct TextPlan {
    /// The candidates' keys, and the text reranker's probability and logit per key.
    pub keys: Vec<String>,
    pub scores: Vec<f32>,
    pub z: Vec<f32>,
    /// Whether the chat model grades (`exclude` / `reason`); else the answer is the reranker's.
    pub verifying: bool,
    /// Indexes into `keys` the chat model grades: the reranker's top [`text_reason_top`].
    pub judged: Vec<usize>,
    /// The calibration's slope (see [`finish_text`]).
    pub slope: f64,
    pub threshold: f64,
    /// The ranking's length at most (`None`: every candidate at least `threshold`).
    pub limit: Option<usize>,
    pub candidates: usize,
    pub stage0: Option<Value>,
    pub rerank_ms: f64,
    /// The request's `prefilter`, not used on this route.
    pub prefilter_ignored: bool,
    /// The judged candidates were graded one question each ([`each_questions`]).
    pub each: bool,
    /// Candidates graded when stage 0 says `retrieve` (the question's `pipeline.retrieve_top`, else
    /// [`text_retrieve_top`]); echoed in the answer.
    pub retrieve_top: usize,
    /// `retrieve` under [`text_retrieve_floor`]: the floor; the unjudged keep the reranker's probability.
    pub veto_floor: Option<f64>,
    /// The judged were graded with [`EACH_RULES_REASON`] (stage-0 `reason`, [`text_reason_wording`]).
    pub reason_wording: bool,
}

impl TextPlan {
    /// The plan over the reranker's `scores` (per key): when `verifying`, the chat model grades
    /// the reranker's top `retrieve_top` (`retrieve`; 0: the reranker alone), [`text_exclude_top`]
    /// (`exclude`) or [`text_reason_top`] (`reason`).
    pub fn new(keys: Vec<String>, scores: Vec<f32>, class: &Class, verifying: bool, retrieve_top: usize) -> TextPlan {
        TextPlan::with_floor(keys, scores, class, verifying, retrieve_top, text_retrieve_floor())
    }

    /// [`TextPlan::new`] with an explicit `retrieve` veto floor (see [`text_retrieve_floor`]).
    pub fn with_floor(keys: Vec<String>, scores: Vec<f32>, class: &Class, verifying: bool, retrieve_top: usize,
                      floor: Option<f64>) -> TextPlan {
        let veto_floor = if verifying && matches!(class, Class::Retrieve) { floor } else { None };
        let n = match class {
            _ if !verifying => 0,
            Class::Retrieve => retrieve_top,
            Class::Exclude { .. } => text_exclude_top(),
            Class::Reason => text_reason_top(),
        };
        let judged: Vec<usize> = order(&scores)
            .into_iter()
            .take(n)
            .filter(|&i| veto_floor.is_none_or(|f| f64::from(scores[i]) >= f))
            .collect();
        TextPlan {
            z: scores.iter().map(|&p| logit(p)).collect(),
            keys,
            scores,
            verifying: !judged.is_empty(),
            judged,
            slope: text_anchor_slope(),
            threshold: 0.5,
            limit: None,
            candidates: 0,
            stage0: None,
            rerank_ms: 0.0,
            prefilter_ignored: false,
            each: false,
            retrieve_top,
            veto_floor,
            reason_wording: false,
        }
    }
}

/// A text-route rank answer. `graded`: the chat model's answer over the judged candidates
/// (verifying), or the question's empty answer (for its legend and threshold).
///
/// - `exclude` / `reason`: the judged candidates (the anchors) keep the chat model's similarity;
///   every other candidate scores `sigmoid(a * z + b)`, `z` its reranker logit, `a` the slope and
///   `b` fitted on the anchors ([`fit_offset`]), 4 decimals.
/// - `retrieve` (and `reasoning_top_k` 0): the reranker's probability, unverified.
///
/// `ranking` lists the candidates scoring at least the threshold, highest first (the reranker's
/// order breaks ties), at most `limit`, never padded: `{"key", "similarity", "verified"}` plus
/// `"calibrated": true` for a calibrated one. `rerank` maps every candidate to the reranker's
/// probability; `pipeline` says how it was judged.
pub fn finish_text(plan: &TextPlan, graded: &Value) -> Value {
    let sims = &graded["similarities"];
    let mut rank = vec![0; plan.keys.len()];
    for (pos, i) in order(&plan.scores).into_iter().enumerate() {
        rank[i] = pos;
    }
    // (index, score, judged, calibrated)
    let mut scored: Vec<(usize, f64, bool, bool)> = Vec::with_capacity(plan.keys.len());
    let mut offset = None;
    if plan.verifying && plan.veto_floor.is_some() {
        // veto: the judged keep the chat model's similarity, the rest the reranker's probability
        for &i in &plan.judged {
            scored.push((i, sims[&plan.keys[i]].as_f64().unwrap_or(0.0), true, false));
        }
        for i in 0..plan.keys.len() {
            if !plan.judged.contains(&i) {
                scored.push((i, round4(f64::from(plan.scores[i])), false, false));
            }
        }
    } else if plan.verifying {
        let y: Vec<f64> = plan.judged.iter().map(|&i| sims[&plan.keys[i]].as_f64().unwrap_or(0.0)).collect();
        let zj: Vec<f32> = plan.judged.iter().map(|&i| plan.z[i]).collect();
        let b = fit_offset(&zj, &y, plan.slope);
        offset = Some(b);
        for (k, &i) in plan.judged.iter().enumerate() {
            scored.push((i, y[k], true, false));
        }
        for i in 0..plan.keys.len() {
            if !plan.judged.contains(&i) {
                let q = 1.0 / (1.0 + (-(plan.slope * f64::from(plan.z[i]) + b)).exp());
                scored.push((i, round4(q), false, true));
            }
        }
    } else {
        scored.extend((0..plan.keys.len()).map(|i| (i, round4(f64::from(plan.scores[i])), false, false)));
    }
    scored.sort_by(|x, y| y.1.total_cmp(&x.1).then(rank[x.0].cmp(&rank[y.0])));
    let mut similarities = Map::new();
    let mut ranking = Vec::new();
    // sorted on the unrounded scores (the 27B's order among near-certain matches is kept); every
    // similarity is reported and compared with the threshold at 4 decimals, like the reranker's
    for s in &mut scored {
        s.1 = round4(s.1);
    }
    for &(i, s, judged, calibrated) in &scored {
        similarities.insert(plan.keys[i].clone(), s.into());
        if s >= plan.threshold && plan.limit.is_none_or(|l| ranking.len() < l) {
            let mut e = json!({"key": plan.keys[i], "similarity": s, "verified": judged});
            if calibrated {
                e["calibrated"] = true.into();
            }
            ranking.push(e);
        }
    }
    let relevant = scored.iter().filter(|s| s.1 >= plan.threshold).count();
    let mut rerank = Map::new();
    for i in order(&plan.scores) {
        rerank.insert(plan.keys[i].clone(), round4(f64::from(plan.scores[i])).into());
    }
    let mut p = json!({"mode": "text27", "candidates": plan.candidates, "reranked": plan.keys.len(),
                       "verified": plan.verifying,
                       "judged": plan.judged.iter().map(|&i| plan.keys[i].clone()).collect::<Vec<_>>(),
                       "relevant": relevant, "retrieve_top": plan.retrieve_top,
                       "rerank_ms": (plan.rerank_ms * 10.0).round() / 10.0});
    if let Some(b) = offset {
        p["judge_form"] = (if plan.each { "each" } else { "rank" }).into();
        p["calibrated"] = (plan.keys.len() - plan.judged.len()).into();
        p["fit"] = json!({"slope": plan.slope, "offset": round4(b)});
    }
    if let Some(s) = &plan.stage0 {
        p["stage0"] = s.clone();
    }
    if plan.prefilter_ignored {
        p["prefilter_ignored"] = true.into();
    }
    if let Some(f) = plan.veto_floor {
        p["veto_floor"] = f.into();
    }
    if plan.reason_wording {
        p["judge_wording"] = "r2".into();
    }
    let mut a = graded.clone();
    a["ranking"] = ranking.into();
    a["similarities"] = similarities.into();
    a["rerank"] = rerank.into();
    a["threshold"] = plan.threshold.into();
    a["pipeline"] = p;
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclusions_split_into_base_and_excluded() {
        assert_eq!(parse_exclude("SHOW: a street\nWITHOUT: cars"), Some(("a street".into(), "cars".into())));
        assert_eq!(parse_exclude("show: none\nwithout: \"people\"."), Some((String::new(), "people".into())));
        assert_eq!(parse_exclude("**SHOW:** a kitchen\n**WITHOUT:** people"), Some(("a kitchen".into(), "people".into())));
        assert_eq!(parse_exclude("SHOW: a street"), None);
        assert_eq!(parse_exclude("I cannot tell"), None);
        let q = classify_question("no people").unwrap();
        assert_eq!(q.keys, ["retrieve", "exclude", "reason"]);
        assert!(q.request.to_string().contains("no people"));
        assert_eq!(exclude_request("x")["max_tokens"], 24);
    }

    #[test]
    fn clip_answers_judged_and_unjudged() {
        let plan = ClipPlan { list: 2, verifying: true, kept: vec![3, 1, 0], order: vec![3, 1, 0, 2], candidates: 4, stage0: None, anchor_slope: None, z: Vec::new(), retrieve_top: 2, reason_top: 16 };
        let mut entry = json!({"images": [{"type": "noul", "noul": 0.9}, {"type": "noul", "noul": 0.2},
                                          Value::Null, {"type": "noul", "noul": 0.9}]});
        finish_clip(&plan, &mut entry);
        // Equal P: FG-CLIP's rank (3 before 0); image 1 failed.
        assert_eq!(entry["pipeline"]["top"], json!([3, 0]));
        assert_eq!(entry["pipeline"]["relevant"], 2);
        // Images 3, 1, 0 are coarse ranks 0, 1, 2.
        assert_eq!(entry["pipeline"]["judged_ranks"], json!([0, 1, 2]));
        assert_eq!(entry["images"][1]["verified"], true);
        let plan = ClipPlan { verifying: false, ..plan };
        let mut entry = json!({"images": [Value::Null, Value::Null, Value::Null, Value::Null]});
        finish_clip(&plan, &mut entry);
        assert_eq!(entry["pipeline"]["top"], json!([3, 1]));
        assert_eq!(entry["images"][0], json!({"type": "noul", "noul": null, "verified": false}));
        assert!(entry["images"][2].is_null());
        assert!(entry["pipeline"].get("judged_ranks").is_none());
    }

    #[test]
    fn the_probe_cuts_at_two_low_heads() {
        // Kept while heads pass; one low head alone does not cut.
        assert_eq!(probe_cut(&[0.9, 0.6, 0.2, 0.5, 0.1, 0.1, 0.8], 0.3), 4);
        assert_eq!(probe_cut(&[0.9, 0.2, 0.1, 0.9], 0.3), 1);
        // The first segment always; a low last head counts as followed by a low one.
        assert_eq!(probe_cut(&[0.1, 0.1], 0.3), 1);
        assert_eq!(probe_cut(&[0.9, 0.9, 0.2], 0.3), 2);
        assert_eq!(probe_cut(&[0.9, 0.9, 0.9], 0.3), 3);
        assert_eq!(probe_cut(&[], 0.3), 0);
    }

    #[test]
    fn the_cache_keeps_the_most_recent() {
        let mut c = Stage0Cache::new(2);
        c.insert("a".into(), Class::Retrieve);
        c.insert("b".into(), Class::Reason);
        assert_eq!(c.get("a"), Some(Class::Retrieve));
        c.insert("c".into(), Class::Retrieve);
        // "b" was the least recently used.
        assert_eq!(c.get("b"), None);
        assert!(c.get("a").is_some() && c.get("c").is_some());
    }

    fn settings(k: usize) -> Settings {
        Settings { k, list: k.max(1), verify: 1.5, understand: false }
    }

    #[test]
    fn verification_takes_the_reranker_top() {
        let p = Plan::new(Kind::Noul, &settings(2), true, vec![0.1, 0.9, 0.5, 0.7, 0.2]);
        // ceil(1.5 * 2) = 3: the three best by the reranker.
        assert_eq!(p.verified, vec![1, 3, 2]);
        assert!(p.verifying);
        let p = Plan::new(Kind::Noul, &settings(2), false, vec![0.1, 0.9]);
        assert!(p.verified.is_empty() && !p.verifying);
    }

    #[test]
    fn rank_top_k_holds_only_verified_relevant_candidates() {
        let mut p = Plan::new(Kind::Rank, &settings(2), true, vec![0.9, 0.8, 0.7, 0.6]);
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
        // Unverified: the reranker's top K, every similarity null.
        let mut p = Plan::new(Kind::Rank, &Settings { k: 0, list: 2, verify: 1.5, understand: false }, false, vec![0.2, 0.9, 0.5]);
        p.keys = ["a", "b", "c"].map(String::from).to_vec();
        let a = finish_rank(&p, &json!({"type": "rank", "similarities": {}, "ranking": [], "legend": {}, "threshold": 0.5}));
        assert_eq!(a["ranking"], json!([{"key": "b", "rerank": 0.9, "verified": false},
                                        {"key": "c", "rerank": 0.5, "verified": false}]));
        assert!(a["similarities"].as_object().unwrap().values().all(Value::is_null));
        assert!(a["pipeline"].get("relevant").is_none());
    }

    #[test]
    fn image_top_k_verified_and_unverified() {
        let mut p = Plan::new(Kind::Noul, &Settings { k: 1, list: 1, verify: 2.0, understand: false }, true, vec![0.9, 0.3, 0.6]);
        p.images = vec![4, 0, 2];
        let mut entry = json!({"images": [{"type": "noul", "noul": 0.9}, Value::Null,
                                          {"type": "noul", "noul": 0.2}, Value::Null,
                                          {"type": "noul", "noul": 0.8}]});
        finish_images(&p, &mut entry);
        // Verified: images 4 and 2 (the reranker's two best); 0 was reranked but not verified.
        assert_eq!(entry["images"][0], json!({"type": "noul", "noul": null, "verified": false, "rerank": 0.3}));
        assert_eq!(entry["images"][4]["verified"], true);
        assert_eq!(entry["pipeline"]["top"], json!([4]));
        assert_eq!(entry["pipeline"]["relevant"], 1);
        // Retrieve: the reranker's order, nothing verified.
        let mut p = Plan::new(Kind::Noul, &Settings { k: 2, list: 2, verify: 1.5, understand: false }, false, vec![0.2, 0.8, 0.5]);
        p.images = vec![0, 1, 2];
        let mut entry = json!({"images": [Value::Null, Value::Null, Value::Null]});
        finish_images(&p, &mut entry);
        assert_eq!(entry["pipeline"]["top"], json!([1, 2]));
        assert!(entry["images"].as_array().unwrap().iter().all(|a| a["noul"].is_null() && a["verified"] == false));
    }

    #[test]
    fn text_stage0_question_and_logit() {
        let q = classify_text_question("leaks not from the toilet").unwrap();
        assert_eq!(q.keys, ["retrieve", "exclude", "reason"]);
        assert!(q.request.to_string().contains("leaks not from the toilet"));
        assert_ne!(text_cache_key("a cat"), "a cat");
        assert!((logit(0.5)).abs() < 1e-6);
        assert!((logit(0.880797) - 2.0).abs() < 1e-3);
        assert!(logit(1.0).is_finite() && logit(0.0).is_finite());
    }

    #[test]
    fn text_stage0_answers_retrieve_only_above_the_margin() {
        let p = |r: f64, e: f64, x: f64| json!({"retrieve": r, "exclude": e, "reason": x});
        assert_eq!(text_class(&p(0.85, 0.05, 0.1), 0.8), Class::Retrieve);
        // Likeliest but under the margin: the chat model grades (the likelier of the other two).
        assert_eq!(text_class(&p(0.7, 0.05, 0.25), 0.8), Class::Reason);
        assert_eq!(text_class(&p(0.7, 0.2, 0.1), 0.8).name(), "exclude");
        assert_eq!(text_class(&p(0.7, 0.2, 0.1), 0.5), Class::Retrieve);
        assert!(text_class(&json!({}), 0.8).verifies());
        // No example requests in the prompt: only the class definitions.
        let q = classify_text_question("x").unwrap();
        assert!(!q.request.to_string().contains("toilet"));
    }

    #[test]
    fn each_form_asks_one_question_per_candidate_after_a_shared_prefix() {
        let src = systemone::RankSource {
            state: "New request: the pump leaks".into(),
            instructions: "Rate each past record.".into(),
            system: "sys".into(),
            candidates: Vec::new(),
            images: Vec::new(),
        };
        // Wording a (the plain question).
        let qs = each_questions_with("r", &src, &["pump seal\nleaking", "valve stuck"], None).unwrap();
        assert_eq!(qs.len(), 2);
        assert_eq!(qs[1].name, each_name("r", 1));
        let user = |q: &Question| q.request["messages"][1]["content"].as_str().unwrap().to_string();
        let (a, b) = (user(&qs[0]), user(&qs[1]));
        let prefix = "New request: the pump leaks\n\nQuestion: Rate each past record.\n\nCandidate record: ";
        assert!(a.starts_with(prefix) && b.starts_with(prefix), "{a}");
        assert!(a.contains("Candidate record: pump seal leaking\n\n") && a.contains(EACH_QUESTION));
        assert_eq!(qs[0].request["messages"][0]["content"], "sys");
        assert_eq!(qs[0].kind, Kind::Noul);
        // Wording f: the rules sit in the shared prefix, the per-candidate part is the same.
        let f = each_questions_with("r", &src, &["pump seal\nleaking", "valve stuck"], Some(EACH_RULES_F)).unwrap();
        let (fa, fb) = (user(&f[0]), user(&f[1]));
        let fprefix = format!("New request: the pump leaks\n\nQuestion: Rate each past record.\n\n{EACH_RULES_F}\n\nCandidate record: ");
        assert!(fa.starts_with(&fprefix) && fb.starts_with(&fprefix), "{fa}");
        assert_eq!(fa.split("Candidate record: ").nth(1), a.split("Candidate record: ").nth(1));
        // The default is wording f.
        assert_eq!(text_judge_rules(), Some(EACH_RULES_F));
        // More than one parse's worth.
        let many: Vec<&str> = vec!["x"; 70];
        let qs = each_questions("r", &src, &many, &Class::Retrieve).unwrap();
        assert_eq!(qs.len(), 70);
        assert_eq!(qs[69].name, each_name("r", 69));
    }

    #[test]
    fn text_exclude_top_zero_means_the_reranker_alone() {
        assert_eq!(exclude_top_from(Some(0)), 0);
        assert_eq!(exclude_top_from(Some(16)), 16);
        assert_eq!(exclude_top_from(Some(100_000)), text_reason_top());
        assert_eq!(exclude_top_from(None), text_reason_top());
        // Nothing judged: the answer is the reranker's probability, nothing calibrated.
        let ex = Class::Exclude { base: String::new(), excluded: "x".into() };
        let mut p = TextPlan::with_floor(vec!["a".into(), "b".into()], vec![0.9, 0.2], &ex, true, 32, None);
        p.judged.clear();
        p.verifying = false;
        let a = finish_text(&p, &json!({"similarities": {}}));
        assert_eq!(a["similarities"]["a"].as_f64(), Some(0.9f32 as f64).map(|x| (x * 1e4).round() / 1e4));
        assert_eq!(a["pipeline"]["verified"], false);
    }

    #[test]
    fn text_reason_wording_only_changes_reason_questions() {
        let ex = Class::Exclude { base: String::new(), excluded: "x".into() };
        // Off (the default): every class gets the shared wording.
        assert_eq!(each_rules(&Class::Reason, false), text_judge_rules());
        // On: only reason switches.
        assert_eq!(each_rules(&Class::Reason, true), Some(EACH_RULES_REASON));
        assert_eq!(each_rules(&Class::Retrieve, true), text_judge_rules());
        assert_eq!(each_rules(&ex, true), text_judge_rules());
        assert!(!text_reason_wording());
        // Echoed in the answer.
        let mut p = TextPlan::with_floor(vec!["a".into(), "b".into()], vec![0.9, 0.2], &Class::Reason, true, 32, None);
        p.each = true;
        p.reason_wording = true;
        let g = json!({"similarities": {"a": 0.8, "b": 0.1}});
        assert_eq!(finish_text(&p, &g)["pipeline"]["judge_wording"], "r2");
        p.reason_wording = false;
        assert!(finish_text(&p, &g)["pipeline"].get("judge_wording").is_none());
    }

    #[test]
    fn the_text_reranker_reads_the_short_task_by_default() {
        assert_eq!(rerank_instruction_from(None).as_deref(), Some(systemone::DEFAULT_RANK_INSTRUCTION));
        assert_eq!(rerank_instruction_from(Some(" ")).as_deref(), Some(systemone::DEFAULT_RANK_INSTRUCTION));
        assert_eq!(rerank_instruction_from(Some("question")), None);
        assert_eq!(rerank_instruction_from(Some("Find it")).as_deref(), Some("Find it"));
        assert_eq!(text_rerank_instruction(), Some(systemone::DEFAULT_RANK_INSTRUCTION));
    }

    #[test]
    fn the_offset_minimises_the_cross_entropy() {
        // y = sigmoid(0.4 z + 1.5) exactly: the fit recovers 1.5.
        let z = [3.0f32, 1.0, -0.5, -2.0, 4.0];
        let y: Vec<f64> = z.iter().map(|&x| 1.0 / (1.0 + (-(0.4 * f64::from(x) + 1.5)).exp())).collect();
        assert!((fit_offset(&z, &y, 0.4) - 1.5).abs() < 1e-6);
        // All judged irrelevant: as low as it goes.
        assert!(fit_offset(&z, &[0.0; 5], 0.4) < -50.0);
    }

    fn text_plan(class: &Class, verifying: bool) -> TextPlan {
        let keys = ["a", "b", "c", "d", "e"].map(String::from).to_vec();
        // Reranker order: b, d, a, e, c.
        let mut p = TextPlan::new(keys, vec![0.6, 0.95, 0.05, 0.9, 0.3], class, verifying, text_retrieve_top());
        p.candidates = 5;
        p
    }

    #[test]
    fn text_plans_grade_only_exclusions_and_reasoning() {
        // text_retrieve_top (32) of 5: all; a question's retrieve_top of 2: the reranker's best two.
        let p = text_plan(&Class::Retrieve, true);
        assert_eq!(p.judged, vec![1, 3, 0, 4, 2]);
        assert!(p.verifying);
        assert_eq!(text_retrieve_top(), 32);
        let keys = ["a", "b", "c", "d", "e"].map(String::from).to_vec();
        let p = TextPlan::new(keys.clone(), vec![0.6, 0.95, 0.05, 0.9, 0.3], &Class::Retrieve, true, 2);
        assert_eq!(p.judged, vec![1, 3]);
        // 0: the reranker alone; exclusions and reasoning keep the server's numbers.
        let p = TextPlan::new(keys.clone(), vec![0.6, 0.95, 0.05, 0.9, 0.3], &Class::Retrieve, true, 0);
        assert!(p.judged.is_empty() && !p.verifying);
        let p = TextPlan::new(keys, vec![0.6, 0.95, 0.05, 0.9, 0.3], &Class::Reason, true, 0);
        assert_eq!(p.judged.len(), 5);
        // text_reason_top (32) of 5: all, in the reranker's order.
        let p = text_plan(&Class::Reason, true);
        assert_eq!(p.judged, vec![1, 3, 0, 4, 2]);
        assert!(p.verifying);
        let p = text_plan(&Class::Exclude { base: String::new(), excluded: String::new() }, false);
        assert!(p.judged.is_empty() && !p.verifying);
    }

    #[test]
    fn text_retrieve_veto_floor_only_lets_the_chat_model_say_no() {
        let keys = ["a", "b", "c", "d", "e"].map(String::from).to_vec();
        // Reranker: a 0.6, b 0.95, c 0.05, d 0.9, e 0.3; floor 0.3 judges b, d, a, e (not c).
        let mut p = TextPlan::with_floor(keys.clone(), vec![0.6, 0.95, 0.05, 0.9, 0.3], &Class::Retrieve, true, 32, Some(0.3));
        assert_eq!(p.judged, vec![1, 3, 0, 4]);
        assert_eq!(p.veto_floor, Some(0.3));
        p.threshold = 0.3;
        let graded = json!({"similarities": {"a": 0.8, "b": 0.1, "d": 0.9, "e": 0.2}});
        let a = finish_text(&p, &graded);
        let sim = &a["similarities"];
        assert_eq!(sim["b"].as_f64(), Some(0.1));      // the reranker's yes vetoed
        assert_eq!(sim["c"].as_f64(), Some(0.05));     // the reranker's no stays, uncalibrated
        let ranked: Vec<&str> = a["ranking"].as_array().unwrap().iter().map(|e| e["key"].as_str().unwrap()).collect();
        assert_eq!(ranked, vec!["d", "a"]);
        assert_eq!(a["pipeline"]["veto_floor"].as_f64(), Some(0.3));
        // other classes ignore the floor
        let p = TextPlan::with_floor(keys, vec![0.6, 0.95, 0.05, 0.9, 0.3], &Class::Reason, true, 32, Some(0.3));
        assert_eq!(p.judged.len(), 5);
        assert_eq!(p.veto_floor, None);
    }

    #[test]
    fn text_judged_similarities_are_reported_at_four_decimals_in_the_27b_order() {
        let keys: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        let mut p = TextPlan::with_floor(keys, vec![0.99, 0.98, 0.5], &Class::Retrieve, true, 32, Some(0.3));
        p.threshold = 0.3;
        // b is the 27B's surer match though the reranker put a first; both round to 1
        let graded = json!({"similarities": {"a": 0.99999, "b": 0.9999998, "c": 0.123456789}});
        let a = finish_text(&p, &graded);
        assert_eq!(a["similarities"]["b"].as_f64(), Some(1.0));
        assert_eq!(a["similarities"]["c"].as_f64(), Some(0.1235));
        let ranked: Vec<&str> = a["ranking"].as_array().unwrap().iter().map(|e| e["key"].as_str().unwrap()).collect();
        assert_eq!(ranked, vec!["b", "a"]);
        assert_eq!(a["ranking"][0]["similarity"].as_f64(), Some(1.0));
    }

    #[test]
    fn text_answers_retrieve_reason_and_calibrated() {
        let empty = json!({"type": "rank", "similarities": {}, "ranking": [], "legend": {}, "threshold": 0.5});
        // reasoning_top_k 0: the reranker's probabilities, unverified, >= 0.5, at most the limit.
        let mut p = text_plan(&Class::Retrieve, false);
        p.limit = Some(2);
        p.stage0 = Some(json!({"class": "retrieve"}));
        let a = finish_text(&p, &empty);
        assert_eq!(a["ranking"], json!([{"key": "b", "similarity": 0.95, "verified": false},
                                        {"key": "d", "similarity": 0.9, "verified": false}]));
        assert_eq!(a["similarities"]["c"], 0.05);
        assert_eq!(a["pipeline"]["relevant"], 3);
        assert_eq!(a["pipeline"]["verified"], false);
        assert!(a["pipeline"].get("fit").is_none());
        // reason, every candidate judged: the chat model's similarities; ties by the reranker.
        let mut p = text_plan(&Class::Reason, true);
        p.limit = Some(3);
        let graded = json!({"type": "rank", "similarities": {"a": 0.75, "b": 0.25, "c": 1.0, "d": 0.75, "e": 0.5},
                            "ranking": [], "legend": {}, "threshold": 0.5});
        let a = finish_text(&p, &graded);
        assert_eq!(a["ranking"], json!([{"key": "c", "similarity": 1.0, "verified": true},
                                        {"key": "d", "similarity": 0.75, "verified": true},
                                        {"key": "a", "similarity": 0.75, "verified": true}]));
        assert_eq!(a["pipeline"]["relevant"], 4);
        assert_eq!(a["pipeline"]["calibrated"], 0);
        // Two judged anchors, three calibrated by sigmoid(a z + b).
        let mut p = text_plan(&Class::Reason, true);
        p.judged = vec![1, 3];
        let graded = json!({"type": "rank", "similarities": {"b": 1.0, "d": 0.5}, "ranking": [], "legend": {},
                            "threshold": 0.5});
        let a = finish_text(&p, &graded);
        let b = fit_offset(&[logit(0.95), logit(0.9)], &[1.0, 0.5], p.slope);
        let qa = round4(1.0 / (1.0 + (-(p.slope * f64::from(logit(0.6)) + b)).exp()));
        assert_eq!(a["similarities"]["a"], qa, "{a}");
        assert_eq!(a["pipeline"]["calibrated"], 3);
        assert_eq!(a["pipeline"]["fit"]["offset"], round4(b));
        let (sa, se, sc) = (a["similarities"]["a"].as_f64().unwrap(), a["similarities"]["e"].as_f64().unwrap(),
                            a["similarities"]["c"].as_f64().unwrap());
        assert!(sa > se && se > sc);
        assert_eq!(a["ranking"][0], json!({"key": "b", "similarity": 1.0, "verified": true}));
        let calibrated: Vec<&Value> = a["ranking"].as_array().unwrap().iter().filter(|r| r["calibrated"] == true).collect();
        assert!(calibrated.iter().all(|r| r["verified"] == false && r["similarity"].as_f64().unwrap() >= 0.5));
    }
}
