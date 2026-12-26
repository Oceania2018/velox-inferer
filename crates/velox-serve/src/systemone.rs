//! Ollama-compatible System One decision endpoint (`POST /v1/systemone`), as ninfer serves it
//! (`src/serve/systemone.cpp`): every question becomes one scoring request whose answer comes
//! from candidate-token log-probabilities at a fixed position; nothing is decoded. Questions are
//! the spec's `choice`, `noul` and `score`; ninfer's `rank` extension is not accepted (a 400: ask
//! one `score` question per candidate, which the text reranker can judge, see
//! [`Question::text_scorable`], and a request-level `prefilter` can cut). As in the spec (docs.ollama.com/api/systemone),
//! `images` are base64 strings shared by every question, answers carry their `type`, and errors
//! are `{"error": "<message>"}`. Extensions: `rank`, `system`, `usage.cached_input_tokens`,
//! `each_image` (a question asked of every image on its own) and `prefilter` (see [`Prefilter`]:
//! a coarse ranking of an each_image question's images, or of a rank question's candidates).
//! llama.cpp's form is accepted too: `images` as base64 data URLs, and `model` left out.
//!
//! Prompts, labels and answer formulas follow ninfer, except rank candidate ids, which are
//! letters here (see `rank_id`).

use serde_json::{json, Map, Value};

use crate::ApiError;

/// Questions per request.
const MAX_QUESTIONS: usize = 64;
/// Choice options: single-token labels A..Z.
const MAX_CHOICE_OPTIONS: usize = 26;
/// Score levels and rank scale levels: single-token labels 0..9.
const MAX_SCORE_LEVELS: usize = 10;
/// Rank candidates. A rank branch is `"<id>] "` with a two-letter id (`rank_id`), well within
/// [`MAX_BRANCH_TOKENS`].
pub const MAX_RANK_CANDIDATES: usize = 512;
/// Rank candidates of a question with a `prefilter`, at most: the embedding model ranks them all,
/// the chat model still grades at most `top_k` (<= [`MAX_RANK_CANDIDATES`]).
pub const MAX_PREFILTER_CANDIDATES: usize = 4096;
/// Tokens of one rank branch, at most.
pub const MAX_BRANCH_TOKENS: usize = 5;
/// Prompts a request's `each_image` questions expand to (questions x images), at most.
pub const MAX_EACH_IMAGE_PROMPTS: usize = 512;

const DEFAULT_SYSTEM: &str =
    "You answer decision questions about the given state. Follow the answer format exactly.";

/// `prefilter` (extension): a cheap coarse ranking first, then only the best are judged by the
/// chat model. Lossy by design (a relevant item ranked below `top_k` is not judged), so callers
/// opt in.
///
/// - On an `each_image` question the images are ranked by the server's image-text model against
///   `query` (the images encoded once for every question), and only the `top_k` best (whose
///   sigmoid score is at least `min_score`) are judged; the rest answer
///   `{"skipped": "prefilter"}`. Every image's answer carries its `coarse` score and rank. Without
///   an image-text model every image is judged and the answer says `"prefilter": "unavailable"`.
/// - On a `rank` question the candidates are ranked by the server's text embedding model: the
///   cosine of each candidate's embedding with the query's (`Instruct: {instruction}\nQuery:
///   {query}`), every text cut to [`RANK_PREFILTER_TOKENS`]. Only the `top_k` most similar (whose
///   cosine is at least `min_score`) are listed in the prompt and graded; the others are in
///   `similarities` as `null` (not graded) after the graded ones, never in `ranking`, and the
///   answer's `coarse` maps every candidate to `{"score": cosine, "rank": r}` (0 = most similar).
///   Without an embedding model every candidate is graded and the answer says
///   `"prefilter": "unavailable"`.
#[derive(Clone, Debug, PartialEq)]
pub struct Prefilter {
    /// Text the images / candidates are ranked against (default: the state).
    pub query: String,
    pub top_k: usize,
    /// each_image: the floor of the sigmoid score; rank: of the cosine.
    pub min_score: Option<f32>,
    /// each_image: 16x16 patches per image for the ranking (default 256).
    pub max_patches: usize,
    /// rank: the task the query embedding is instructed with (default
    /// [`DEFAULT_RANK_INSTRUCTION`]). A short task statement ranks better than the question's
    /// full instructions.
    pub instruction: String,
    /// each_image with the reranker: the sampled cutoff instead of a fixed `top_k` (which is then
    /// `max_keep`); see [`Probe`].
    pub probe: Option<Probe>,
}

/// The sampled cutoff of an each_image prefilter (extension; reranker-judged questions): the
/// image-text model ranks every image, the ranked list is cut into `segments` equal segments,
/// the reranker scores each segment's first image, and the segments are kept from the top until
/// two consecutive heads score below `min` (the first segment always; at most `max_keep` images).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Probe {
    pub segments: usize,
    pub min: f32,
    pub max_keep: usize,
}

/// The instruction of a rank prefilter's query embedding when the request gives none.
pub const DEFAULT_RANK_INSTRUCTION: &str =
    "Given a description, retrieve past records about the same subject with the same kind of issue";

/// Tokens of each text (query or candidate) a rank prefilter embeds, at most.
pub const RANK_PREFILTER_TOKENS: usize = 512;

/// What a rank question's prompt is rebuilt from when a prefilter keeps only some candidates
/// ([`restrict_rank`]).
#[derive(Clone, Debug, PartialEq)]
pub struct RankSource {
    pub state: String,
    pub instructions: String,
    pub system: String,
    /// (key, text), sorted by key: the scoring order.
    pub candidates: Vec<(String, String)>,
    /// The request's images, which come first in the user turn.
    pub images: Vec<Value>,
}

/// Who judges a question (`"judge"`: `"chat"` or `"rerank"` / `"reranker"`, extension). Without
/// the field: the server's default (`VELOX_SYSTEMONE_JUDGE`; unset, the reranker when the server
/// has one) for a question the reranker judges ([`Question::rerankable`]), else the chat model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Judge {
    /// The chat model, always (A/B against the reranker).
    Chat,
    /// The reranker (`--rerank-artifact`); a 400 on a server without one or for a question it
    /// does not judge.
    Reranker,
}

/// Where an each_image prompt puts its image (`"each_image_layout"`, extension; choice and score
/// questions). Defaults, measured on production against the plain single-image question at 512 px
/// (30 COCO images each): choice [`EachImageLayout::ImageFirst`] (29/30; question_first 27,
/// legacy 23), score [`EachImageLayout::Legacy`] (27/30, mean |d score| 0.21; question_first 25 /
/// 0.28, image_first 25 / 0.32). `noul` questions always use [`EachImageLayout::Legacy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EachImageLayout {
    /// The state and the question, then the image, then the options or scale and the answer
    /// format: the state and question stay a prefix every image shares.
    QuestionFirst,
    /// The image, then the whole text: the plain single-image prompt (no shared prefix; the
    /// choice default).
    ImageFirst,
    /// Everything but the answer format (state, question, options or scale), then the image,
    /// then the answer format (the score default). Choice answers lean on the option order this
    /// way (a polar bear read as "dog", the first option, 0.77).
    Legacy,
}

/// `"pipeline"` on a reranker-judged question (extension; see `crate::pipeline`): every field
/// optional, the server's defaults otherwise.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PipelineOpts {
    /// K of the chat model's verification (`reasoning_top_k`; `k` is accepted too): the top K the
    /// caller reads. 0: the chat model never runs (nor stage 0); `"verify": false` means 0 too.
    pub reasoning_top_k: Option<usize>,
    /// Candidates the chat model verifies, as a factor of K.
    pub verify: Option<f64>,
    /// Whether the description is classified first (stage 0).
    pub understand: Option<bool>,
    /// Candidates the chat model grades when stage 0 says `retrieve`. Text route (see
    /// `crate::pipeline::TextPlan`): 0..=[`MAX_RETRIEVE_TOP`], 0 the reranker alone, `None` the
    /// server's `VELOX_TEXT_RETRIEVE_TOP`. FG-CLIP route (each_image noul): FG-CLIP's top images
    /// the chat model anchors on, 0..=[`MAX_IMAGE_RETRIEVE_TOP`], 0 FG-CLIP alone, `None` the
    /// server's `VELOX_PIPELINE_ANCHOR_TOP`.
    pub retrieve_top: Option<usize>,
    /// FG-CLIP route only: FG-CLIP's top images the chat model judges for `exclude` / `reason`
    /// (0..=[`MAX_REASON_TOP`]; 0: FG-CLIP alone, exclusions unchecked); `None`: the server's
    /// `VELOX_PIPELINE_REASON_TOP`. The text route ignores it.
    pub reason_top: Option<usize>,
    /// each_image noul: take the coarse model + chat model route (see
    /// `crate::pipeline::ClipPlan`) whatever the question's judge says and whether or not a
    /// reranker is loaded.
    pub anchor: Option<bool>,
}

/// The largest `pipeline.retrieve_top` a request may ask for (text route).
pub const MAX_RETRIEVE_TOP: usize = 64;
/// The largest `pipeline.retrieve_top` of an each_image question.
pub const MAX_IMAGE_RETRIEVE_TOP: usize = 16;
/// The largest `pipeline.reason_top`.
pub const MAX_REASON_TOP: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Choice,
    Noul,
    Score,
    Rank,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Choice => "choice",
            Kind::Noul => "noul",
            Kind::Score => "score",
            Kind::Rank => "rank",
        }
    }
}

/// One question as a scoring request.
#[derive(Clone, Debug)]
pub struct Question {
    pub name: String,
    pub kind: Kind,
    /// choice: option keys in request order. rank: candidate keys in scoring order (sorted, so
    /// the result does not depend on the order the caller listed them).
    pub keys: Vec<String>,
    /// score, rank: level descriptions, lowest first.
    pub legend: Vec<String>,
    /// rank: minimum similarity listed in the ranking.
    pub threshold: f64,
    /// rank: whether the request set `threshold` (else it is the default 0.5; the text route
    /// then uses its own default).
    pub threshold_given: bool,
    /// rank: maximum ranking length.
    pub limit: Option<usize>,
    /// The chat request to score: system, user (images, then the text), and the assistant prefill
    /// the scored token follows; thinking off.
    pub request: Value,
    /// Texts whose (single) token is scored after the prompt, or after each branch.
    pub candidates: Vec<String>,
    /// rank: one continuation per candidate, appended to the prompt on its own.
    pub branches: Vec<String>,
    /// `each_image` (extension): the question is asked once per image and this prompt is the
    /// one for `images[i]` (the question's text, then that image, then the answer format), so
    /// every image is judged on its own. Its answer goes to `images[i]` of the question's.
    pub image: Option<usize>,
    /// `each_image` and `rank` questions: rank the images / candidates first and judge the best
    /// (see [`Prefilter`]).
    pub prefilter: Option<Prefilter>,
    /// rank: the inputs of the prompt, to rebuild it over fewer candidates.
    pub rank: Option<RankSource>,
    /// The `judge` field (`None`: the server's default, see [`Judge`]).
    pub judge: Option<Judge>,
    /// The question's `instructions` as given (rendered), and the request's state: what a
    /// reranker reads.
    pub instructions: String,
    pub state: String,
    /// `"pipeline"` (see [`PipelineOpts`]).
    pub pipeline: PipelineOpts,
    /// Whether the request has no images (a text-only question).
    pub text_only: bool,
    /// The text the request ranks images against (an each_image `prefilter.query` given
    /// explicitly): the description stage 0 reads; `None`: the instructions.
    pub description: Option<String>,
}

impl Question {
    /// Whether a reranker can judge this question: a `rank` question of a request without images
    /// (one score per candidate text), or an `each_image` `noul` question (one score per image).
    pub fn rerankable(&self) -> bool {
        match self.kind {
            Kind::Rank => self.rank.as_ref().is_some_and(|r| r.images.is_empty()),
            Kind::Noul => self.image.is_some(),
            _ => false,
        }
    }

    /// Whether the text reranker can judge this question: a `score` question of a request without
    /// images. Its instructions are the document, the state the query, and the reranker's P(yes)
    /// becomes the expected level ([`score_from_p`]).
    pub fn text_scorable(&self) -> bool {
        self.kind == Kind::Score && self.text_only && self.image.is_none()
    }
}

#[derive(Debug)]
pub struct Request {
    /// `None`: the loaded model.
    pub model: Option<String>,
    pub questions: Vec<Question>,
    /// Decoder layers to score after (extension; the engine checks the range). `None`: the server's
    /// default (`VELOX_SYSTEMONE_LAYERS`, else every layer).
    pub layers: Option<usize>,
    /// The request's images as `image_url` parts, in order (what `prefilter` ranks).
    pub images: Vec<Value>,
    /// The request-level `prefilter` (extension, requests without images): the text embedding
    /// model ranks the request's text `score` questions (their instructions) against `query`, and
    /// only the `top_k` most similar are judged; the others answer `{"skipped": "prefilter"}`.
    pub prefilter: Option<Prefilter>,
}

fn bad_request(message: impl Into<String>) -> ApiError {
    ApiError::invalid(message)
}

fn with_code(message: impl Into<String>, code: &'static str) -> ApiError {
    ApiError {
        code,
        ..ApiError::invalid(message)
    }
}

fn require_text(value: &Value, param: &str) -> Result<String, ApiError> {
    match value.as_str() {
        Some(s) if !s.is_empty() => Ok(s.to_string()),
        _ => Err(bad_request(format!("{param} must be a nonempty string"))),
    }
}

fn optional_text(object: &Value, key: &str, param: &str) -> Result<Option<String>, ApiError> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => require_text(v, param).map(Some),
    }
}

fn is_empty_container(v: &Value) -> bool {
    match v {
        Value::Object(o) => o.is_empty(),
        Value::Array(a) => a.is_empty(),
        _ => false,
    }
}

fn pretty(v: &Value) -> String {
    serde_json::to_string_pretty(v).expect("a JSON value serializes")
}

/// Spec: "a nonempty string or JSON value"; a JSON value is shown to the model as indented JSON.
fn render_instructions(value: &Value, param: &str) -> Result<String, ApiError> {
    if value.is_string() {
        return require_text(value, param);
    }
    if value.is_null() || is_empty_container(value) {
        return Err(bad_request(format!(
            "{param} must be a nonempty string or JSON value"
        )));
    }
    Ok(pretty(value))
}

/// Media type from the leading base64 characters (the image is decoded with the rest of the
/// request's media).
fn sniff_image_type(base64: &str) -> &'static str {
    const KNOWN: [(&str, &str); 5] = [
        ("iVBORw0KGgo", "image/png"),
        ("/9j/", "image/jpeg"),
        ("UklGR", "image/webp"),
        ("R0lGOD", "image/gif"),
        ("Qk", "image/bmp"),
    ];
    KNOWN
        .iter()
        .find(|(prefix, _)| base64.starts_with(prefix))
        .map_or("application/octet-stream", |(_, t)| t)
}

/// Base64 payload and media type of a `data:<type>;base64,<payload>` URL (llama.cpp's form);
/// `None` when the URL is not base64 image data.
fn split_data_url(url: &str) -> Option<(&str, &str)> {
    let (meta, payload) = url.strip_prefix("data:")?.split_once(',')?;
    let media_type = meta.strip_suffix(";base64")?;
    if !(media_type.is_empty() || media_type.starts_with("image/")) || payload.is_empty() {
        return None;
    }
    Some((media_type, payload))
}

/// Images shared by every question, in request order: base64 strings (the spec) or base64 data
/// URLs (llama.cpp's form). Remote URLs are not fetched. Returned as OpenAI `image_url` parts
/// with data URLs.
pub(crate) fn parse_images(body: &Value) -> Result<Vec<Value>, ApiError> {
    let images = match body.get("images") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(a)) => a,
        Some(_) => {
            return Err(bad_request(
                "images must be an array of base64-encoded images",
            ))
        }
    };
    images
        .iter()
        .enumerate()
        .map(|(i, image)| {
            let param = format!("images[{i}]");
            let data = require_text(image, &param)?;
            // Binary images sent alongside the request (see `attachment_ref`).
            if data.starts_with(ATTACHMENT_SCHEME) {
                return Ok(json!({"type": "image_url", "image_url": {"url": data}}));
            }
            if data.starts_with("http://") || data.starts_with("https://") {
                return Err(bad_request(format!(
                    "{param} must be base64-encoded image data or a base64 data URL; remote URLs are not supported"
                )));
            }
            let (declared, payload) = if data.starts_with("data:") {
                split_data_url(&data).ok_or_else(|| {
                    bad_request(format!(
                        "{param} must be a base64 image data URL (data:image/<type>;base64,<data>)"
                    ))
                })?
            } else {
                ("", data.as_str())
            };
            let media_type = if declared.is_empty() {
                sniff_image_type(payload)
            } else {
                declared
            };
            let url = format!("data:{media_type};base64,{payload}");
            Ok(json!({"type": "image_url", "image_url": {"url": url}}))
        })
        .collect()
}

fn render_state(body: &Value) -> Result<String, ApiError> {
    let state = body
        .get("state")
        .ok_or_else(|| bad_request("missing required field: state"))?;
    if state.is_string() {
        return require_text(state, "state");
    }
    if (state.is_object() || state.is_array()) && !is_empty_container(state) {
        return Ok(pretty(state));
    }
    Err(bad_request(
        "state must be a nonempty string, object or array",
    ))
}

/// Scoring request: thinking off, and the final assistant prefill ends exactly where the scored
/// token belongs.
fn scoring_request(system: &str, user: String, assistant_prefill: &str) -> Value {
    json!({
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant_prefill},
        ],
        "chat_template_kwargs": {"enable_thinking": false},
    })
}

fn option_line(label: &str, key: &str, description: &Value) -> String {
    let mut line = format!("{label}. {key}");
    if let Some(d) = description.as_str().filter(|d| !d.is_empty()) {
        line.push_str(": ");
        line.push_str(d);
    }
    line
}

/// Builds a question's prompt and candidates: (item, param, state, instructions, system, out).
type BuildFn = fn(&Value, &str, &str, &str, &str, &mut Question) -> Result<(), ApiError>;

fn criteria(item: &Value) -> Option<&Value> {
    item.get("criteria").filter(|c| !c.is_null())
}

fn parse_choice(
    item: &Value,
    param: &str,
    state: &str,
    instructions: &str,
    system: &str,
    q: &mut Question,
) -> Result<(), ApiError> {
    let Some(Value::Object(options)) = item.get("criteria") else {
        return Err(bad_request(format!(
            "{param}.criteria must be an object of options"
        )));
    };
    if options.len() < 2 || options.len() > MAX_CHOICE_OPTIONS {
        return Err(with_code(
            format!("{param}.criteria must have 2 to {MAX_CHOICE_OPTIONS} options for this model"),
            "too_many_options",
        ));
    }
    let mut user = format!("{state}\n\nQuestion: {instructions}\n\nOptions:");
    for (i, (key, description)) in options.iter().enumerate() {
        if !description.is_null() && !description.is_string() {
            return Err(bad_request(format!(
                "{param}.criteria values must be strings or null"
            )));
        }
        let label = char::from(b'A' + i as u8).to_string();
        user.push('\n');
        user.push_str(&option_line(&label, key, description));
        q.candidates.push(format!(" {label}"));
        q.keys.push(key.clone());
    }
    user.push_str("\n\nAnswer with the letter of the single best option.");
    q.request = scoring_request(system, user, "Answer:");
    Ok(())
}

fn parse_noul(
    item: &Value,
    param: &str,
    state: &str,
    instructions: &str,
    system: &str,
    q: &mut Question,
) -> Result<(), ApiError> {
    let mut user = format!("{state}\n\nQuestion: {instructions}");
    if let Some(c) = criteria(item) {
        let Value::Object(map) = c else {
            return Err(bad_request(format!("{param}.criteria must be an object")));
        };
        if map.keys().any(|k| k != "true" && k != "false") {
            return Err(bad_request(format!(
                "{param}.criteria accepts only true and false"
            )));
        }
        if let Some(text) = optional_text(c, "true", &format!("{param}.criteria.true"))? {
            user.push_str(&format!("\ntrue means: {text}"));
        }
        if let Some(text) = optional_text(c, "false", &format!("{param}.criteria.false"))? {
            user.push_str(&format!("\nfalse means: {text}"));
        }
    }
    user.push_str("\n\nAnswer true or false.");
    q.request = scoring_request(system, user, "Answer:");
    q.candidates = [" true", " True", " false", " False"]
        .map(String::from)
        .to_vec();
    Ok(())
}

fn parse_score(
    item: &Value,
    param: &str,
    state: &str,
    instructions: &str,
    system: &str,
    q: &mut Question,
) -> Result<(), ApiError> {
    let Some(Value::Array(levels)) = item.get("criteria") else {
        return Err(bad_request(format!(
            "{param}.criteria must be an array of level descriptions"
        )));
    };
    if levels.len() < 2 || levels.len() > MAX_SCORE_LEVELS {
        return Err(bad_request(format!(
            "{param}.criteria must have 2 to 10 levels"
        )));
    }
    let mut scale = String::from("Scale (lowest first):");
    for (level, d) in levels.iter().enumerate() {
        let description = require_text(d, &format!("{param}.criteria[{level}]"))?;
        scale.push_str(&format!("\n{level}: {description}"));
        q.legend.push(description);
        q.candidates.push(level.to_string());
    }
    // Qwen encodes " 7" as two tokens, so the prefill ends at "(" and the bare digit is scored.
    let format = "Answer with the number of the level that fits best, in parentheses.";
    // Text questions put the state, the scale and the answer format in one user turn and the
    // question in the next. A request's score questions usually share all of the first turn (one
    // instruction graded over many inputs): the engine feeds the questions' common prefix once
    // (`score_plan`), so each question costs only its own text, and the turn boundary is a
    // checkpoint (`checkpoint_positions`), so the next request with the same state and scale
    // resumes after it instead of feeding them again. Image questions keep the single turn with
    // the question first: the each_image layouts split that text around the scale and the format.
    q.request = if q.text_only {
        json!({
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": format!("{state}\n\n{scale}\n\n{format}")},
                {"role": "user", "content": format!("Question: {instructions}")},
                {"role": "assistant", "content": "Answer: ("},
            ],
            "chat_template_kwargs": {"enable_thinking": false},
        })
    } else {
        let user = format!("{state}\n\nQuestion: {instructions}\n\n{scale}\n\n{format}");
        scoring_request(system, user, "Answer: (")
    };
    Ok(())
}

/// The id of the `n`th rank candidate: two letters, the first cycling fastest (AA, BA, .., ZA,
/// AB, BB, ..; 512 candidates end at RT; 676 fit).
///
/// The model scores a candidate after only its id, so it has to find that id's line in the list.
/// Numeric ids made that lookup unreliable: neighbours share leading digits ("12", "13"), and the
/// rating was often read off the line above or below, so the same candidate's similarity changed
/// with the order of the list (up to 0.8 on 100 candidates). With neighbours that never share a
/// first letter, about half of those order effects disappear. The branch stays as short as a
/// numeric one, so scoring costs the same.
fn rank_id(n: usize) -> String {
    let letter = |i: usize| char::from(b'A' + i as u8);
    format!("{}{}", letter(n % 26), letter(n / 26))
}

/// (Re)builds a rank question's prompt, keys and branches from its [`RankSource`], over the
/// candidates at `keep` (indexes into the source's, ascending) or all of them. Ids follow the
/// listed candidates, so a restricted prompt is the prompt of a request with only those.
fn render_rank(q: &mut Question, keep: Option<&[usize]>) {
    let src = q.rank.as_ref().expect("a rank question");
    let all: Vec<usize>;
    let keep = match keep {
        Some(k) => k,
        None => {
            all = (0..src.candidates.len()).collect();
            &all
        }
    };
    let mut user = format!("{}\n\nCandidates:", src.state);
    let (mut keys, mut branches) = (Vec::new(), Vec::new());
    for (id, &i) in keep.iter().enumerate() {
        let (key, text) = &src.candidates[i];
        let id = rank_id(id);
        // Newlines inside a candidate would read as the start of the next candidate.
        user.push_str(&format!("\n[{id}] {}", text.replace('\n', " ")));
        keys.push(key.clone());
        branches.push(format!("{id}] "));
    }
    user.push_str(&format!("\n\n{}\n", src.instructions));
    for (level, description) in q.legend.iter().enumerate().rev() {
        user.push_str(&format!("\n{level}: {description}"));
    }
    user.push_str(
        "\n\nI will name one candidate by its id. Reply with the id in brackets followed by its \
         rating.",
    );
    let mut request = scoring_request(&src.system, user, "[");
    // Images come before the text in the user turn, as in an ordinary vision prompt.
    if !src.images.is_empty() {
        let turn = &mut request["messages"][1];
        let text = turn["content"].take();
        let mut parts = src.images.clone();
        parts.push(json!({"type": "text", "text": text}));
        turn["content"] = Value::Array(parts);
    }
    q.request = request;
    q.keys = keys;
    q.branches = branches;
    q.candidates = (0..q.legend.len()).map(|l| l.to_string()).collect();
}

/// Keeps only the candidates at `keep` (indexes into the question's sorted candidates, any order)
/// of a rank question: its prompt lists just those, with ids from the start.
pub fn restrict_rank(q: &mut Question, keep: &[usize]) {
    let mut keep = keep.to_vec();
    keep.sort_unstable();
    keep.dedup();
    render_rank(q, Some(&keep));
}

/// The boundary of a `multipart/form-data` content type, if it is one.
pub fn multipart_boundary(content_type: &str) -> Option<String> {
    let mut parts = content_type.split(';');
    if !parts
        .next()?
        .trim()
        .eq_ignore_ascii_case("multipart/form-data")
    {
        return None;
    }
    parts.find_map(|p| {
        let (k, v) = p.split_once('=')?;
        k.trim()
            .eq_ignore_ascii_case("boundary")
            .then(|| v.trim().trim_matches('"').to_string())
            .filter(|b| !b.is_empty())
    })
}

/// URL scheme of an image sent as bytes next to the request: `velox-bytes:<hash>:<len>` (see
/// [`attachment_ref`]); the engine reads it from the query's attachments.
pub const ATTACHMENT_SCHEME: &str = "velox-bytes:";

/// The reference a request's `images` carry for binary image `data` (passed to the engine as an
/// attachment): content-addressed, so equal bytes give equal references and caches keyed by the
/// URL stay exact.
pub fn attachment_ref(data: &[u8]) -> String {
    let hash = data.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    format!("{ATTACHMENT_SCHEME}{hash:016x}:{}", data.len())
}

/// A `multipart/form-data` System One request as the JSON body it stands for, and its images:
/// the `request` part is that body (without images) and every `image` part, in order, one of its
/// `images`, as an [`attachment_ref`] to the returned bytes (no base64).
pub fn from_multipart<'a>(body: &'a [u8], boundary: &str) -> Result<(Value, Vec<&'a [u8]>), ApiError> {
    let mut request: Option<Value> = None;
    let mut images = Vec::new();
    let mut bytes = Vec::new();
    for (name, data) in multipart_parts(body, boundary)? {
        match name.as_str() {
            "request" => {
                request = Some(serde_json::from_slice(data).map_err(|e| {
                    bad_request(format!("the request part is not JSON: {e}"))
                })?)
            }
            "image" | "images" => {
                images.push(Value::String(attachment_ref(data)));
                bytes.push(data);
            }
            _ => {}
        }
    }
    let mut v = request.ok_or_else(|| bad_request("multipart body has no request part"))?;
    if !v.is_object() {
        return Err(bad_request("the request part must be a JSON object"));
    }
    if !images.is_empty() {
        if v.get("images").is_some_and(|i| !i.is_null()) {
            return Err(bad_request(
                "send images either as image parts or in the request's images, not both",
            ));
        }
        v["images"] = Value::Array(images);
    }
    Ok((v, bytes))
}

/// `(name, content)` of each part of a `multipart/form-data` body.
pub fn multipart_parts<'a>(body: &'a [u8], boundary: &str) -> Result<Vec<(String, &'a [u8])>, ApiError> {
    let parts = multipart_files(body, boundary)?;
    Ok(parts.into_iter().map(|p| (p.name, p.data)).collect())
}

/// One part of a `multipart/form-data` body.
pub struct Part<'a> {
    pub name: String,
    /// Set for a file field.
    pub filename: Option<String>,
    pub data: &'a [u8],
}

/// Every part of a `multipart/form-data` body.
pub fn multipart_files<'a>(body: &'a [u8], boundary: &str) -> Result<Vec<Part<'a>>, ApiError> {
    let bad = || bad_request("malformed multipart body");
    let delim = format!("--{boundary}").into_bytes();
    let find = |hay: &[u8], needle: &[u8], from: usize| -> Option<usize> {
        hay.get(from..)?
            .windows(needle.len())
            .position(|w| w == needle)
            .map(|i| i + from)
    };
    let mut at = find(body, &delim, 0).ok_or_else(bad)? + delim.len();
    let mut out = Vec::new();
    loop {
        // After a delimiter: "--" ends the body, else CRLF then the part's headers.
        if body.get(at..at + 2) == Some(b"--") {
            return Ok(out);
        }
        at += if body.get(at..at + 2) == Some(b"\r\n") { 2 } else { 0 };
        let head_end = find(body, b"\r\n\r\n", at).ok_or_else(bad)?;
        let head = String::from_utf8_lossy(&body[at..head_end]);
        let disposition = head.lines().find(|l| l.to_ascii_lowercase().starts_with("content-disposition"));
        let param = |key: &str| {
            disposition?.split(';').find_map(|p| {
                let (k, v) = p.split_once('=')?;
                (k.trim() == key).then(|| v.trim().trim_matches('"').to_string())
            })
        };
        let (name, filename) = (param("name").unwrap_or_default(), param("filename"));
        let start = head_end + 4;
        let mut close = delim.clone();
        close.splice(0..0, *b"\r\n");
        let end = find(body, &close, start).ok_or_else(bad)?;
        out.push(Part { name, filename, data: &body[start..end] });
        at = end + close.len();
    }
}

/// Standard base64 (padding optional, whitespace ignored); `None` when malformed.
pub fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    };
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0u32);
    for &c in s.as_bytes() {
        if c.is_ascii_whitespace() {
            continue;
        }
        if c == b'=' {
            break;
        }
        acc = (acc << 6) | val(c)?;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

/// Standard base64 with padding.
pub fn base64_encode(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        s.push(T[(n >> 18) as usize & 63] as char);
        s.push(T[(n >> 12) as usize & 63] as char);
        s.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        s.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    s
}

/// Parses a `/v1/systemone` body into one scoring request per question, in request order.
pub fn parse(body: &Value) -> Result<Request, ApiError> {
    if !body.is_object() {
        return Err(bad_request("request body must be a JSON object"));
    }
    // Optional, as in llama.cpp: without it the request goes to the loaded model.
    let model = optional_text(body, "model", "model")?;
    let images = parse_images(body)?;
    // Accepted for compatibility; the model stays loaded for the life of the server.
    if let Some(k) = body.get("keep_alive") {
        if !k.is_null() && !k.is_string() && !k.is_number() {
            return Err(bad_request(
                "keep_alive must be a duration string or a number of seconds",
            ));
        }
    }
    let layers = match body.get("layers") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .filter(|&n| n > 0)
                .ok_or_else(|| bad_request("layers must be a positive integer"))? as usize,
        ),
    };
    let state = render_state(body)?;
    let system = optional_text(body, "system", "system")?.unwrap_or_else(|| DEFAULT_SYSTEM.into());
    let questions = match body.get("questions") {
        Some(Value::Object(q)) if !q.is_empty() && q.len() <= MAX_QUESTIONS => q,
        _ => {
            return Err(bad_request(
                "questions must be an object of 1 to 64 named questions",
            ))
        }
    };
    let mut out = Vec::with_capacity(questions.len());
    let mut expanded = 0usize;
    for (name, item) in questions {
        let param = format!("questions.{name}");
        if !item.is_object() {
            return Err(bad_request(format!("{param} must be an object")));
        }
        let kind = require_text(
            item.get("type")
                .ok_or_else(|| bad_request(format!("{param}.type is required")))?,
            &format!("{param}.type"),
        )?;
        let instructions = render_instructions(
            item.get("instructions")
                .ok_or_else(|| bad_request(format!("{param}.instructions is required")))?,
            &format!("{param}.instructions"),
        )?;
        let mut q = Question {
            name: name.clone(),
            kind: Kind::Choice,
            keys: Vec::new(),
            legend: Vec::new(),
            threshold: 0.5,
            threshold_given: false,
            limit: None,
            request: Value::Null,
            candidates: Vec::new(),
            branches: Vec::new(),
            image: None,
            prefilter: None,
            rank: None,
            judge: match item.get("judge") {
                None | Some(Value::Null) => None,
                Some(v) => match v.as_str() {
                    Some("chat") => Some(Judge::Chat),
                    Some("rerank" | "reranker") => Some(Judge::Reranker),
                    _ => return Err(bad_request(format!("{param}.judge must be \"chat\" or \"rerank\""))),
                },
            },
            instructions: instructions.clone(),
            state: state.clone(),
            pipeline: parse_pipeline(item.get("pipeline"), &param)?,
            text_only: images.is_empty(),
            description: item
                .pointer("/prefilter/query")
                .and_then(Value::as_str)
                .map(String::from),
        };
        let (kind, build): (Kind, BuildFn) = match kind.as_str() {
            "choice" => (Kind::Choice, parse_choice),
            "noul" => (Kind::Noul, parse_noul),
            "score" => (Kind::Score, parse_score),
            "rank" => {
                return Err(bad_request(format!(
                    "{param}.type rank is not supported; ask one score question per candidate"
                )))
            }
            _ => {
                return Err(bad_request(format!(
                    "{param}.type must be choice, noul or score"
                )))
            }
        };
        let each_image = match item.get("each_image") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => {
                return Err(bad_request(format!(
                    "{param}.each_image must be a boolean"
                )))
            }
        };
        if each_image && kind == Kind::Rank {
            return Err(bad_request(format!(
                "{param}.each_image applies to choice, noul and score questions"
            )));
        }
        if each_image && images.is_empty() {
            return Err(bad_request(format!("{param}.each_image needs images")));
        }
        let layout = match item.get("each_image_layout") {
            None | Some(Value::Null) => None,
            Some(v) => match (v.as_str(), kind) {
                (_, Kind::Noul | Kind::Rank) => {
                    return Err(bad_request(format!(
                        "{param}.each_image_layout applies to each_image choice and score questions"
                    )))
                }
                (Some("question_first"), _) => Some(EachImageLayout::QuestionFirst),
                (Some("image_first"), _) => Some(EachImageLayout::ImageFirst),
                (Some("legacy"), _) => Some(EachImageLayout::Legacy),
                _ => {
                    return Err(bad_request(format!(
                        "{param}.each_image_layout must be question_first, image_first or legacy"
                    )))
                }
            },
        };
        if each_image && q.pipeline.retrieve_top.is_some_and(|n| n > MAX_IMAGE_RETRIEVE_TOP) {
            return Err(bad_request(format!(
                "{param}.pipeline.retrieve_top must be an integer in [0, {MAX_IMAGE_RETRIEVE_TOP}] for each_image questions"
            )));
        }
        if q.pipeline.anchor == Some(true) && !(each_image && kind == Kind::Noul) {
            return Err(bad_request(format!("{param}.pipeline.anchor needs an each_image noul question")));
        }
        if layout.is_some() && !each_image {
            return Err(bad_request(format!("{param}.each_image_layout needs each_image")));
        }
        q.prefilter = parse_prefilter(item, &param, &state, each_image, kind)?;
        q.kind = kind;
        build(item, &param, &state, &instructions, &system, &mut q)?;
        if q.judge == Some(Judge::Reranker) {
            if let Some(src) = q.rank.as_mut() {
                src.images = images.clone();
            }
            q.image = each_image.then_some(0);
            if !q.rerankable() && !q.text_scorable() {
                return Err(bad_request(format!(
                    "{param}.judge \"rerank\" applies to score questions without images and each_image noul questions"
                )));
            }
            q.image = None;
            if let Some(src) = q.rank.as_mut() {
                src.images.clear();
            }
        }
        if each_image {
            // A prefiltered question judges at most top_k images. Only questions that ask for the
            // chat model count here: a reranker may judge the others, and the server, which
            // knows, counts what the chat model can be asked of them (`Server::check_each_image`).
            if q.judge == Some(Judge::Chat) {
                expanded += q.prefilter.as_ref().map_or(images.len(), |p| p.top_k.min(images.len()));
            }
            if expanded > MAX_EACH_IMAGE_PROMPTS {
                return Err(bad_request(format!(
                    "each_image questions times images must be at most {MAX_EACH_IMAGE_PROMPTS}"
                )));
            }
            // One prompt per image (see [`EachImageLayout`]): noul and (by default) score the text
            // up to the answer format, then the image, then the format (a shared prefix the engine
            // feeds once); choice by default the image, then the whole text.
            let text = q.request["messages"][1]["content"]
                .as_str()
                .unwrap_or_default()
                .to_string();
            let layout = match kind {
                Kind::Choice => layout.unwrap_or(EachImageLayout::ImageFirst),
                Kind::Score => layout.unwrap_or(EachImageLayout::Legacy),
                _ => EachImageLayout::Legacy,
            };
            let question = format!("{state}\n\nQuestion: {instructions}");
            let (head, tail) = match layout {
                EachImageLayout::QuestionFirst if text.starts_with(&question) && text.len() > question.len() => {
                    (question.as_str(), text[question.len()..].trim_start_matches('\n'))
                }
                EachImageLayout::ImageFirst => ("", text.as_str()),
                _ => text.rsplit_once("\n\n").unwrap_or((&text, "")),
            };
            for (i, image) in images.iter().enumerate() {
                let mut one = q.clone();
                let mut parts = Vec::with_capacity(3);
                if !head.is_empty() {
                    parts.push(json!({"type": "text", "text": format!("{head}\n\n")}));
                }
                parts.push(image.clone());
                if !tail.is_empty() {
                    let sep = if head.is_empty() { "" } else { "\n" };
                    parts.push(json!({"type": "text", "text": format!("{sep}{tail}")}));
                }
                one.request["messages"][1]["content"] = Value::Array(parts);
                one.image = Some(i);
                out.push(one);
            }
            continue;
        }
        // Images come before the text in the user turn, as in an ordinary vision prompt.
        if let Some(src) = q.rank.as_mut() {
            // Rebuilt with the images, so a prefilter's restricted prompt keeps them.
            src.images = images.clone();
            if !images.is_empty() {
                render_rank(&mut q, None);
            }
        } else if !images.is_empty() {
            let user = &mut q.request["messages"][1];
            let text = user["content"].take();
            let mut parts = images.clone();
            parts.push(json!({"type": "text", "text": text}));
            user["content"] = Value::Array(parts);
        }
        out.push(q);
    }
    let prefilter = match body.get("prefilter") {
        None | Some(Value::Null) => None,
        Some(_) if !images.is_empty() => {
            return Err(bad_request(
                "prefilter applies to requests without images (each_image questions take their own)",
            ))
        }
        Some(_) => parse_prefilter(body, "request", &state, false, Kind::Score)?,
    };
    Ok(Request {
        model,
        questions: out,
        layers,
        images,
        prefilter,
    })
}

fn parse_pipeline(v: Option<&Value>, param: &str) -> Result<PipelineOpts, ApiError> {
    let p = match v {
        None | Some(Value::Null) => return Ok(PipelineOpts::default()),
        Some(p @ Value::Object(_)) => p,
        Some(_) => return Err(bad_request(format!("{param}.pipeline must be an object"))),
    };
    let mut o = PipelineOpts::default();
    for key in ["k", "reasoning_top_k"] {
        match p.get(key) {
            None | Some(Value::Null) => {}
            Some(k) => {
                o.reasoning_top_k = Some(
                    k.as_u64()
                        .filter(|n| *n <= MAX_RANK_CANDIDATES as u64)
                        .ok_or_else(|| bad_request(format!("{param}.pipeline.{key} must be an integer in [0, 256]")))?
                        as usize,
                )
            }
        }
    }
    match p.get("verify") {
        None | Some(Value::Null) => {}
        Some(Value::Bool(false)) => o.reasoning_top_k = Some(0),
        Some(f) => {
            o.verify = Some(f.as_f64().filter(|x| (1.0..=16.0).contains(x)).ok_or_else(|| {
                bad_request(format!("{param}.pipeline.verify must be false or a number in [1, 16]"))
            })?)
        }
    }
    match p.get("understand") {
        None | Some(Value::Null) => {}
        Some(Value::Bool(b)) => o.understand = Some(*b),
        Some(_) => return Err(bad_request(format!("{param}.pipeline.understand must be a boolean"))),
    }
    match p.get("anchor") {
        None | Some(Value::Null) => {}
        Some(Value::Bool(b)) => o.anchor = Some(*b),
        Some(_) => return Err(bad_request(format!("{param}.pipeline.anchor must be a boolean"))),
    }
    match p.get("retrieve_top") {
        None | Some(Value::Null) => {}
        Some(n) => {
            o.retrieve_top = Some(
                n.as_u64()
                    .filter(|n| *n <= MAX_RETRIEVE_TOP as u64)
                    .ok_or_else(|| {
                        bad_request(format!("{param}.pipeline.retrieve_top must be an integer in [0, {MAX_RETRIEVE_TOP}]"))
                    })? as usize,
            )
        }
    }
    match p.get("reason_top") {
        None | Some(Value::Null) => {}
        Some(n) => {
            o.reason_top = Some(
                n.as_u64()
                    .filter(|n| *n <= MAX_REASON_TOP as u64)
                    .ok_or_else(|| {
                        bad_request(format!("{param}.pipeline.reason_top must be an integer in [0, {MAX_REASON_TOP}]"))
                    })? as usize,
            )
        }
    }
    Ok(o)
}

/// Replaces `from` with `to` in what a question retrieves by: the instructions, the state, the
/// description and the prefilter's query, which the coarse model and the reranker read. The chat
/// model's prompt (`request`) is left as it is: it judges the original. Returns whether `from`
/// was found anywhere. Stage 0 retrieves an exclusion ("a street without cars") by its base ("a
/// street") this way.
pub fn replace_description(q: &mut Question, from: &str, to: &str) -> bool {
    if from.is_empty() {
        return false;
    }
    let mut found = false;
    let mut sub = |t: &mut String| {
        if t.contains(from) {
            *t = t.replace(from, to);
            found = true;
        }
    };
    sub(&mut q.instructions);
    sub(&mut q.state);
    if let Some(d) = q.description.as_mut() {
        sub(d);
    }
    if let Some(p) = q.prefilter.as_mut() {
        sub(&mut p.query);
    }
    found
}

fn parse_prefilter(
    item: &Value,
    param: &str,
    state: &str,
    each_image: bool,
    kind: Kind,
) -> Result<Option<Prefilter>, ApiError> {
    let p = match item.get("prefilter") {
        None | Some(Value::Null) => return Ok(None),
        Some(p) => p,
    };
    let request_level = param == "request";
    let param = if request_level { "prefilter".to_string() } else { format!("{param}.prefilter") };
    // The text form: a rank question's (no longer accepted) or the request-level one over its
    // score questions.
    let rank = kind == Kind::Rank || request_level;
    if !each_image && !rank {
        return Err(bad_request(format!("{param} applies to each_image questions and to the request")));
    }
    if !p.is_object() {
        return Err(bad_request(format!("{param} must be an object")));
    }
    // Options of the other form are mistakes, not hints to ignore.
    let foreign = if rank { "max_num_patches" } else { "instruction" };
    if p.get(foreign).is_some_and(|v| !v.is_null()) {
        let applies = if rank { "each_image" } else { "rank" };
        return Err(bad_request(format!("{param}.{foreign} applies to {applies} questions")));
    }
    let query = match p.get("query") {
        None | Some(Value::Null) => state.to_string(),
        Some(v) => require_text(v, &format!("{param}.query"))?,
    };
    if query.trim().is_empty() || query.chars().count() > 2000 {
        return Err(bad_request(format!("{param}.query must have 1 to 2000 characters")));
    }
    let int = |key: &str, lo: u64, hi: u64| -> Result<Option<usize>, ApiError> {
        match p.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v
                .as_u64()
                .filter(|n| (lo..=hi).contains(n))
                .map(|n| Some(n as usize))
                .ok_or_else(|| bad_request(format!("{param}.{key} must be an integer in [{lo}, {hi}]"))),
        }
    };
    let most = match kind {
        _ if request_level => MAX_QUESTIONS,
        Kind::Rank => MAX_RANK_CANDIDATES,
        _ => MAX_EACH_IMAGE_PROMPTS,
    };
    let probe = match p.get("probe") {
        None | Some(Value::Null) => None,
        Some(_) if rank => return Err(bad_request(format!("{param}.probe applies to each_image questions"))),
        Some(v) => Some(parse_probe(v, &format!("{param}.probe"))?),
    };
    let top_k = match (int("top_k", 1, most as u64)?, probe) {
        (Some(_), Some(_)) => {
            return Err(bad_request(format!("{param}: top_k and probe exclude each other")));
        }
        (Some(k), None) => k,
        (None, Some(pr)) => pr.max_keep,
        (None, None) => return Err(bad_request(format!("{param}.top_k is required"))),
    };
    let max_patches = int("max_num_patches", 64, 4096)?.unwrap_or(256);
    // A sigmoid score in [0, 1] for images; a cosine in [-1, 1] for rank candidates.
    let floor = if rank { -1.0 } else { 0.0 };
    let min_score = match p.get("min_score") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_f64()
                .filter(|s| (floor..=1.0).contains(s))
                .ok_or_else(|| bad_request(format!("{param}.min_score must be a number in [{floor}, 1]")))? as f32,
        ),
    };
    let instruction = match p.get("instruction") {
        None | Some(Value::Null) => DEFAULT_RANK_INSTRUCTION.to_string(),
        Some(v) => require_text(v, &format!("{param}.instruction"))?,
    };
    if instruction.chars().count() > 1000 {
        return Err(bad_request(format!("{param}.instruction must have at most 1000 characters")));
    }
    Ok(Some(Prefilter {
        query,
        top_k,
        min_score,
        max_patches,
        instruction,
        probe,
    }))
}

/// The defaults of the sampled cutoff (`VELOX_RERANK_PROBE_SEGMENTS` 10, `_MIN` 0.3, `_MAX_KEEP` 64).
pub fn default_probe() -> Probe {
    fn env<T: std::str::FromStr>(k: &str) -> Option<T> {
        std::env::var(k).ok().and_then(|v| v.parse().ok())
    }
    static P: std::sync::OnceLock<Probe> = std::sync::OnceLock::new();
    *P.get_or_init(|| Probe {
        segments: env("VELOX_RERANK_PROBE_SEGMENTS").filter(|n| (2..=64).contains(n)).unwrap_or(10),
        min: env("VELOX_RERANK_PROBE_MIN").filter(|x: &f32| (0.0..=1.0).contains(x)).unwrap_or(0.3),
        max_keep: env("VELOX_RERANK_PROBE_MAX_KEEP").filter(|n| (1..=MAX_EACH_IMAGE_PROMPTS).contains(n)).unwrap_or(64),
    })
}

/// `prefilter.probe`: `{"segments": 2..64, "min": 0..1, "max_keep": 1..256}`, each optional.
fn parse_probe(v: &Value, param: &str) -> Result<Probe, ApiError> {
    if !v.is_object() {
        return Err(bad_request(format!("{param} must be an object")));
    }
    let mut pr = default_probe();
    if let Some(x) = v.get("segments").filter(|x| !x.is_null()) {
        pr.segments = x
            .as_u64()
            .filter(|n| (2..=64).contains(n))
            .ok_or_else(|| bad_request(format!("{param}.segments must be an integer in [2, 64]")))? as usize;
    }
    if let Some(x) = v.get("min").filter(|x| !x.is_null()) {
        pr.min = x
            .as_f64()
            .filter(|m| (0.0..=1.0).contains(m))
            .ok_or_else(|| bad_request(format!("{param}.min must be a number in [0, 1]")))? as f32;
    }
    if let Some(x) = v.get("max_keep").filter(|x| !x.is_null()) {
        pr.max_keep = x
            .as_u64()
            .filter(|n| (1..=MAX_EACH_IMAGE_PROMPTS as u64).contains(n))
            .ok_or_else(|| bad_request(format!("{param}.max_keep must be an integer in [1, 256]")))? as usize;
    }
    Ok(pr)
}

/// The encoded bytes of an image part of [`Request::images`]: a base64 data URL, or a reference
/// to one of `attachments` (binary images sent next to the request) whose [`attachment_ref`]s are
/// `refs` (hashed once by the caller: hashing every attachment per lookup is quadratic).
pub fn image_bytes<'a>(part: &Value, attachments: &[&'a [u8]], refs: &[String]) -> Option<std::borrow::Cow<'a, [u8]>> {
    let url = part["image_url"]["url"].as_str()?;
    if url.starts_with(ATTACHMENT_SCHEME) {
        return refs
            .iter()
            .position(|r| r == url)
            .map(|i| std::borrow::Cow::Borrowed(attachments[i]));
    }
    let (_, payload) = split_data_url(url)?;
    base64_decode(payload).map(std::borrow::Cow::Owned)
}

/// Indexes of the images a prefilter keeps: the top `k` by logit whose sigmoid is at least
/// `min_score`; and every index in rank order.
pub fn candidates(logits: &[f32], k: usize, min_score: Option<f32>) -> (Vec<usize>, Vec<usize>) {
    top_k_above(logits, k, |x| min_score.is_none_or(|m| sigmoid(x) >= m))
}

/// Every index by descending score (ties to the lower index), and the first `k` of them whose
/// score passes `keep`.
pub fn top_k_above(scores: &[f32], k: usize, keep: impl Fn(f32) -> bool) -> (Vec<usize>, Vec<usize>) {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let picked = order.iter().copied().take(k).filter(|&i| keep(scores[i])).collect();
    (order, picked)
}

/// A prefiltered rank question's answer: `graded` is the answer over the candidates it kept
/// (`None` when it kept none); the skipped ones are added to `similarities` as `null` after the
/// graded ones (in coarse order), `coarse` maps every candidate to its cosine and rank, and
/// `prefilter` is `info`. `source` is the question's full candidate list
/// ([`RankSource::candidates`]), `order` its indexes by descending cosine.
pub fn rank_with_skipped(
    graded: Option<Value>,
    q: &Question,
    source: &[(String, String)],
    cosines: &[f32],
    order: &[usize],
    info: Value,
) -> Value {
    let mut a = graded.unwrap_or_else(|| {
        let legend: Map<String, Value> = q
            .legend
            .iter()
            .enumerate()
            .map(|(l, d)| (l.to_string(), d.clone().into()))
            .collect();
        json!({"type": "rank", "ranking": [], "similarities": {}, "legend": legend, "threshold": q.threshold})
    });
    if let Some(sim) = a["similarities"].as_object_mut() {
        for &i in order {
            let key = &source[i].0;
            if !sim.contains_key(key) {
                sim.insert(key.clone(), Value::Null);
            }
        }
    }
    let round4 = |x: f32| (f64::from(x) * 1e4).round() / 1e4;
    let coarse: Map<String, Value> = order
        .iter()
        .enumerate()
        .map(|(r, &i)| (source[i].0.clone(), json!({"score": round4(cosines[i]), "rank": r})))
        .collect();
    a["coarse"] = coarse.into();
    a["prefilter"] = info;
    a
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Probabilities of `logprobs` renormalized among themselves (all zero when none is finite).
fn normalized(logprobs: &[f32]) -> Vec<f64> {
    let peak = logprobs
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);
    if !peak.is_finite() {
        return vec![0.0; logprobs.len()];
    }
    let e: Vec<f64> = logprobs
        .iter()
        .map(|&v| (f64::from(v) - peak).exp())
        .collect();
    let sum: f64 = e.iter().sum();
    e.into_iter().map(|v| v / sum).collect()
}

/// Spec: 1 - H(p)/ln(N); 0 for uniform probabilities, near 1 when one candidate dominates.
fn confidence(p: &[f64]) -> f64 {
    let entropy: f64 = p.iter().filter(|&&v| v > 0.0).map(|&v| -v * v.ln()).sum();
    1.0 - entropy / (p.len() as f64).ln()
}

/// The answer object for `q` from its candidates' log-probabilities (branch-major for rank).
pub fn answer(q: &Question, logprobs: &[f32]) -> Result<Value, ApiError> {
    let mut a = Map::new();
    a.insert("type".into(), q.kind.name().into());
    let want = match q.kind {
        Kind::Rank => q.keys.len() * q.legend.len(),
        _ => q.candidates.len(),
    };
    if logprobs.len() != want {
        return Err(ApiError {
            status: 500,
            kind: "server_error",
            code: "internal_error",
            message: format!(
                "scoring returned {} values for {want} candidates",
                logprobs.len()
            ),
        });
    }
    let legend = |q: &Question| -> Map<String, Value> {
        q.legend
            .iter()
            .enumerate()
            .map(|(l, d)| (l.to_string(), d.clone().into()))
            .collect()
    };
    match q.kind {
        Kind::Choice => {
            let p = normalized(logprobs);
            let mut best = 0;
            let mut probabilities = Map::new();
            for (i, &v) in p.iter().enumerate() {
                probabilities.insert(q.keys[i].clone(), v.into());
                // Ties keep the earlier option.
                if v > p[best] {
                    best = i;
                }
            }
            a.insert("choice".into(), q.keys[best].clone().into());
            a.insert("probabilities".into(), probabilities.into());
            a.insert("confidence".into(), confidence(&p).into());
        }
        Kind::Noul => {
            // The affirmative variants (" true", " True") against the negative ones.
            let p = normalized(logprobs);
            let half = p.len() / 2;
            a.insert("noul".into(), p[..half].iter().sum::<f64>().into());
        }
        Kind::Score => {
            let p = normalized(logprobs);
            let mut probabilities = Map::new();
            let mut score = 0.0;
            for (level, &v) in p.iter().enumerate() {
                score += level as f64 * v;
                probabilities.insert(level.to_string(), v.into());
            }
            a.insert("score".into(), score.into());
            a.insert("legend".into(), legend(q).into());
            a.insert("probabilities".into(), probabilities.into());
            a.insert("confidence".into(), confidence(&p).into());
        }
        Kind::Rank => {
            let levels = q.legend.len();
            // Similarity is the expected level over the rating distribution, scaled to [0, 1].
            let similarities: Vec<f64> = (0..q.keys.len())
                .map(|id| {
                    let p = normalized(&logprobs[id * levels..(id + 1) * levels]);
                    let expected: f64 = p.iter().enumerate().map(|(l, v)| l as f64 * v).sum();
                    expected / (levels - 1) as f64
                })
                .collect();
            return Ok(rank_answer(q, &similarities));
        }
    }
    Ok(Value::Object(a))
}

/// A rank question's answer from one similarity in [0, 1] per candidate (`q.keys` order):
/// `ranking` (most similar first, at least `threshold`, at most `limit`), `similarities`,
/// `legend`, `threshold`. The chat model's similarity is the expected rating level; a reranker's
/// is its score.
pub fn rank_answer(q: &Question, similarities: &[f64]) -> Value {
    let mut scored: Vec<(f64, usize)> = similarities.iter().copied().zip(0..).collect();
    // Most similar first; equal similarities keep the sorted key order.
    scored.sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut ranking = Vec::new();
    let mut sims = Map::new();
    for &(similarity, id) in &scored {
        sims.insert(q.keys[id].clone(), similarity.into());
        if similarity >= q.threshold && q.limit.is_none_or(|l| ranking.len() < l) {
            ranking.push(json!({"key": q.keys[id], "similarity": similarity}));
        }
    }
    let legend: Map<String, Value> = q
        .legend
        .iter()
        .enumerate()
        .map(|(l, d)| (l.to_string(), d.clone().into()))
        .collect();
    json!({"type": "rank", "ranking": ranking, "similarities": sims, "legend": legend, "threshold": q.threshold})
}

/// A `score` answer from the text reranker's P(yes) (see [`Question::text_scorable`]): the
/// expected level is `p * (L - 1)`, its probability split between the two levels around it, and
/// the confidence is the reranker's own (1 - H(p) / ln 2).
pub fn score_from_p(q: &Question, p: f64) -> Value {
    let top = q.legend.len().saturating_sub(1).max(1);
    let p = p.clamp(0.0, 1.0);
    let x = p * top as f64;
    let lo = (x.floor() as usize).min(top - 1);
    let frac = x - lo as f64;
    let mut probabilities = Map::new();
    for level in 0..q.legend.len() {
        let v = if level == lo { 1.0 - frac } else if level == lo + 1 { frac } else { 0.0 };
        probabilities.insert(level.to_string(), v.into());
    }
    let legend: Map<String, Value> =
        q.legend.iter().enumerate().map(|(l, d)| (l.to_string(), d.clone().into())).collect();
    let h: f64 = [p, 1.0 - p].iter().filter(|&&v| v > 0.0).map(|&v| -v * v.ln()).sum();
    json!({"type": "score", "score": x, "legend": legend, "probabilities": probabilities,
           "confidence": 1.0 - h / 2f64.ln(), "judge": "rerank"})
}

/// A `noul` answer from P(true) (a reranker's score).
pub fn noul_answer(p: f64) -> Value {
    json!({"type": "noul", "noul": p})
}

/// The candidate texts of a rank question's prompt (`q.keys` order).
pub fn rank_texts(q: &Question) -> Vec<&str> {
    let src = q.rank.as_ref().map(|r| r.candidates.as_slice()).unwrap_or_default();
    q.keys
        .iter()
        .map(|k| {
            src.binary_search_by(|(key, _)| key.as_str().cmp(k.as_str()))
                .map_or("", |i| src[i].1.as_str())
        })
        .collect()
}

/// Internal scoring positions a question consumes (`usage.output_tokens`).
pub fn output_tokens(q: &Question) -> u64 {
    match q.kind {
        Kind::Rank => q.keys.len() as u64,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score_body() -> Value {
        json!({
            "model": "qwen3.8-27b",
            "state": "New request: kitchen faucet leaking",
            "questions": {"similar": {
                "type": "score",
                "instructions": "Past work order: faucet drips",
                "criteria": ["unrelated", "partly", "same problem"],
            }},
        })
    }

    /// The error code a parse raises, or "" when it succeeds.
    fn rejection(body: &Value) -> String {
        match parse(body) {
            Ok(_) => String::new(),
            Err(e) => e.code.to_string(),
        }
    }

    /// The text of the question's user turns, joined as one prompt reads them (a text score
    /// question has two: state, scale and format, then the question).
    fn user_text(q: &Question) -> String {
        q.request["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["role"] == "user")
            .map(|m| match &m["content"] {
                Value::String(s) => s.clone(),
                Value::Array(parts) => parts.last().unwrap()["text"].as_str().unwrap().into(),
                _ => panic!("user content"),
            })
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    #[test]
    fn layers_is_an_optional_positive_integer() {
        let mut body = score_body();
        assert_eq!(parse(&body).unwrap().layers, None);
        body["layers"] = json!(56);
        assert_eq!(parse(&body).unwrap().layers, Some(56));
        body["layers"] = Value::Null;
        assert_eq!(parse(&body).unwrap().layers, None);
        for bad in [json!(0), json!(-4), json!(5.5), json!("56")] {
            body["layers"] = bad;
            assert!(parse(&body).is_err());
        }
    }

    #[test]
    fn rank_ids_are_two_letters_with_neighbours_apart() {
        assert_eq!((0..3).map(rank_id).collect::<Vec<_>>(), ["AA", "BA", "CA"]);
        assert_eq!(
            [rank_id(25), rank_id(26), rank_id(27)],
            ["ZA", "AB", "BB"]
        );
        assert_eq!(rank_id(MAX_RANK_CANDIDATES - 1), "RT");
        let ids: Vec<String> = (0..MAX_RANK_CANDIDATES).map(rank_id).collect();
        let distinct: std::collections::HashSet<&String> = ids.iter().collect();
        assert_eq!(distinct.len(), ids.len());
        // Neighbours never share their first letter.
        assert!(ids.windows(2).all(|w| w[0].as_bytes()[0] != w[1].as_bytes()[0]));
    }

    #[test]
    fn multipart_carries_the_request_and_binary_images_in_order() {
        assert_eq!(
            multipart_boundary("multipart/form-data; boundary=\"abc123\""),
            Some("abc123".into())
        );
        assert_eq!(multipart_boundary("application/json"), None);
        let png = b"\x89PNG\r\n\x1a\nrest--abc"; // binary, with a CRLF and a near-delimiter inside
        let jpg = b"\xff\xd8\xff\xe0jpeg";
        let mut body = Vec::new();
        for (name, ty, data) in [
            ("request", "application/json", &br#"{"state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}}"#[..]),
            ("image", "image/png", &png[..]),
            ("image", "image/jpeg", &jpg[..]),
        ] {
            body.extend_from_slice(format!(
                "--abc123\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"f\"\r\nContent-Type: {ty}\r\n\r\n"
            ).as_bytes());
            body.extend_from_slice(data);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(b"--abc123--\r\n");
        let (v, bytes) = from_multipart(&body, "abc123").unwrap();
        assert_eq!(v["state"], "s");
        assert_eq!(v["images"][0], attachment_ref(png));
        assert_eq!(v["images"][1], attachment_ref(jpg));
        assert_eq!(bytes, vec![&png[..], &jpg[..]]);
        assert_ne!(attachment_ref(png), attachment_ref(jpg));
        assert_eq!(base64_encode(b"hello world"), "aGVsbG8gd29ybGQ=");
        assert_eq!(base64_encode(b"\x00\x01\x02\xff"), "AAEC/w==");
        // And it parses as an ordinary request with those images.
        assert_eq!(parse(&v).unwrap().questions.len(), 1);
        // No request part.
        let only_image = b"--b\r\nContent-Disposition: form-data; name=\"image\"\r\n\r\nxx\r\n--b--\r\n";
        assert_eq!(from_multipart(only_image, "b").unwrap_err().status, 400);
    }

    #[test]
    fn prefilter_parses_and_counts_top_k_toward_the_prompt_limit() {
        let img = "data:image/png;base64,iVBORw0KGgo=";
        let images: Vec<&str> = vec![img; 200];
        let q = |pre: Value| json!({"type": "noul", "instructions": "Relevant?", "each_image": true, "prefilter": pre});
        // Two questions over 200 images fit only because each judges at most its top_k.
        let r = parse(&json!({"state": "a red bus", "images": images,
            "questions": {"a": q(json!({"top_k": 16})), "b": q(json!({"top_k": 8, "query": "a cat", "min_score": 0.1}))}}))
            .unwrap();
        let a = r.questions.iter().find(|x| x.name == "a").unwrap().prefilter.clone().unwrap();
        assert_eq!((a.query.as_str(), a.top_k, a.max_patches, a.min_score), ("a red bus", 16, 256, None));
        let b = r.questions.iter().find(|x| x.name == "b").unwrap().prefilter.clone().unwrap();
        assert_eq!((b.query.as_str(), b.min_score), ("a cat", Some(0.1)));
        assert_eq!(r.images.len(), 200);
        for bad in [json!({"top_k": 0}), json!({"top_k": 600}), json!({}), json!({"top_k": 4, "min_score": 2}), json!("x")] {
            assert!(parse(&json!({"state": "s", "images": [img], "questions": {"a": q(bad.clone())}})).is_err(), "{bad}");
        }
        let plain = json!({"type": "noul", "instructions": "x", "prefilter": {"top_k": 4}});
        assert!(parse(&json!({"state": "s", "images": [img], "questions": {"a": plain}})).is_err());
    }

    #[test]
    fn base64_round_trips_and_image_bytes_reads_both_forms() {
        for data in [&b""[..], b"a", b"ab", b"abc", b"\x00\xffhello world"] {
            assert_eq!(base64_decode(&base64_encode(data)).unwrap(), data);
        }
        assert!(base64_decode("ab$c").is_none());
        let png = b"\x89PNG fake";
        let part = json!({"image_url": {"url": format!("data:image/png;base64,{}", base64_encode(png))}});
        assert_eq!(image_bytes(&part, &[], &[]).unwrap().as_ref(), png);
        let att = json!({"image_url": {"url": attachment_ref(png)}});
        let both = [&b"other"[..], &png[..]];
        let refs: Vec<String> = both.iter().map(|a| attachment_ref(a)).collect();
        assert_eq!(image_bytes(&att, &both, &refs).unwrap().as_ref(), png);
        assert!(image_bytes(&att, &[], &[]).is_none());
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
    fn each_image_choice_and_score_put_the_image_before_their_options() {
        let body = |kind: &str, layout: Value| {
            let mut q = json!({"type": kind, "instructions": "Which animal?", "each_image": true,
                               "each_image_layout": layout});
            q["criteria"] = if kind == "choice" { json!({"A": "cat", "B": "bear"}) } else { json!(["no", "yes"]) };
            json!({"state": "Photos.", "images": ["iVBORw0KGgoAAAA=", "/9j/4AAQ"], "questions": {"q": q}})
        };
        let parts = |b: Value| -> Vec<Value> {
            let q = parse(&b).unwrap().questions.remove(0);
            q.request["messages"][1]["content"].as_array().unwrap().clone()
        };
        // question_first: state and question, the image, then the options / scale and the format.
        for (kind, list) in [("choice", "Options:"), ("score", "Scale (lowest first):")] {
            let p = parts(body(kind, "question_first".into()));
            assert_eq!(p[0]["text"], "Photos.\n\nQuestion: Which animal?\n\n", "{kind}");
            assert!(p[1]["image_url"].is_object());
            let tail = p[2]["text"].as_str().unwrap();
            assert!(tail.starts_with(&format!("\n{list}")) && tail.contains("Answer with"), "{tail}");
        }
        // Choice defaults to image_first: the image, then the whole text, as a plain single-image
        // question.
        for layout in [Value::Null, "image_first".into()] {
            let p = parts(body("choice", layout));
            assert_eq!(p.len(), 2);
            assert!(p[0]["image_url"].is_object());
            assert!(p[1]["text"].as_str().unwrap().starts_with("Photos.\n\nQuestion: Which animal?\n\nOptions:"));
        }
        // Score defaults to legacy: the scale before the image, the format after it.
        for (kind, layout) in [("choice", Value::from("legacy")), ("score", Value::Null)] {
            let p = parts(body(kind, layout));
            let head = p[0]["text"].as_str().unwrap();
            assert!(head.contains("Options:") || head.contains("Scale (lowest first):"), "{kind}: {head}");
            assert!(p[1]["image_url"].is_object());
            assert!(p[2]["text"].as_str().unwrap().starts_with("\nAnswer with"), "{kind}");
        }
        // noul keeps its layout and takes no layout field; the field needs each_image.
        let mut noul = body("choice", "image_first".into());
        noul["questions"]["q"]["type"] = "noul".into();
        noul["questions"]["q"].as_object_mut().unwrap().remove("criteria");
        assert!(parse(&noul).is_err());
        let mut plain = body("choice", "image_first".into());
        plain["questions"]["q"]["each_image"] = false.into();
        assert!(parse(&plain).is_err());
        assert!(parse(&body("choice", "middle".into())).is_err());
    }

    #[test]
    fn each_image_asks_once_per_image_with_the_question_first() {
        let body = json!({
            "state": "A red car",
            "images": ["iVBORw0KGgoAAAA=", "/9j/4AAQ", "UklGRgAA"],
            "questions": {
                "relevant": {"type": "noul", "instructions": "Does the image match?", "each_image": true},
                "plain": {"type": "noul", "instructions": "Any car?"}
            }
        });
        let qs = parse(&body).unwrap().questions;
        let each: Vec<&Question> = qs.iter().filter(|q| q.name == "relevant").collect();
        assert_eq!(each.len(), 3);
        let payloads = ["iVBORw0KGgoAAAA=", "/9j/4AAQ", "UklGRgAA"];
        for (i, q) in each.iter().enumerate() {
            assert_eq!(q.image, Some(i));
            let parts = q.request["messages"][1]["content"].as_array().unwrap();
            // The question's text (the same in every image's prompt), that one image, the format.
            assert_eq!(parts.len(), 3);
            let head = parts[0]["text"].as_str().unwrap();
            assert!(head.starts_with("A red car") && head.contains("Does the image match?"));
            assert!(!head.contains("Answer true or false."));
            assert!(parts[1]["image_url"]["url"]
                .as_str()
                .unwrap()
                .ends_with(payloads[i]));
            assert_eq!(parts[2]["text"], "\nAnswer true or false.");
            assert_eq!(
                parts[0]["text"],
                each[0].request["messages"][1]["content"][0]["text"]
            );
        }
        // A question without the flag keeps every image, before its text.
        let plain = qs.iter().find(|q| q.name == "plain").unwrap();
        assert_eq!(plain.image, None);
        let parts = plain.request["messages"][1]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 4);

        for (item, why) in [
            (
                json!({"type": "rank", "instructions": "x", "candidates": {"a": "b"}, "each_image": true}),
                "rank",
            ),
            (
                json!({"type": "noul", "instructions": "x", "each_image": "yes"}),
                "not a boolean",
            ),
        ] {
            let mut b = body.clone();
            b["questions"] = json!({ "q": item });
            assert_eq!(parse(&b).unwrap_err().status, 400, "{why}");
        }
        let mut no_images = body.clone();
        no_images["images"] = json!([]);
        assert_eq!(parse(&no_images).unwrap_err().status, 400);
    }

    #[test]
    fn images_are_base64_and_precede_the_text() {
        let mut body = score_body();
        body["images"] = json!(["iVBORw0KGgoAAAA=", "/9j/4AAQ"]);
        body["questions"]["done"] = json!({"type": "noul", "instructions": "Is the task done?"});
        for q in parse(&body).unwrap().questions {
            let parts = q.request["messages"][1]["content"]
                .as_array()
                .unwrap()
                .clone();
            assert_eq!(parts.len(), 3);
            assert_eq!(
                parts[0]["image_url"]["url"],
                "data:image/png;base64,iVBORw0KGgoAAAA="
            );
            assert_eq!(
                parts[1]["image_url"]["url"],
                "data:image/jpeg;base64,/9j/4AAQ"
            );
            assert_eq!(parts[2]["type"], "text");
        }
        // llama.cpp's form: base64 data URLs keep their declared type; an untyped one is sniffed.
        let mut data_urls = score_body();
        data_urls["images"] = json!([
            "data:image/png;base64,iVBORw0KGgoAAAA=",
            "data:image/jpeg;base64,/9j/4AAQ",
            "data:;base64,UklGRgAA"
        ]);
        let q = &parse(&data_urls).unwrap().questions[0];
        let urls: Vec<&Value> = q.request["messages"][1]["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|p| p.get("image_url").map(|u| &u["url"]))
            .collect();
        assert_eq!(
            urls,
            [
                "data:image/png;base64,iVBORw0KGgoAAAA=",
                "data:image/jpeg;base64,/9j/4AAQ",
                "data:image/webp;base64,UklGRgAA"
            ]
        );
        for source in [
            "https://x/a.png",
            "http://x/a.png",
            "data:image/png,iVBORw0KGgo=",
            "data:text/plain;base64,aGVsbG8=",
            "data:image/png;base64,",
            "",
        ] {
            let mut bad = score_body();
            bad["images"] = json!([source]);
            assert!(!rejection(&bad).is_empty(), "{source}");
        }
        let mut object_images = score_body();
        object_images["images"] = json!({"data": "aGVsbG8="});
        assert!(!rejection(&object_images).is_empty());
        let mut empty = score_body();
        empty["images"] = json!([]);
        assert_eq!(rejection(&empty), "");
    }

    #[test]
    fn instructions_and_keep_alive() {
        let mut json_instructions = score_body();
        json_instructions["questions"]["similar"]["instructions"] =
            json!({"goal": "rate similarity"});
        json_instructions["keep_alive"] = json!("5m");
        let q = &parse(&json_instructions).unwrap().questions[0];
        assert!(user_text(q).contains("{\n  \"goal\": \"rate similarity\"\n}"));
        let mut empty = score_body();
        empty["questions"]["similar"]["instructions"] = json!({});
        assert!(!rejection(&empty).is_empty());
        let mut bad_keep_alive = score_body();
        bad_keep_alive["keep_alive"] = json!([]);
        assert!(!rejection(&bad_keep_alive).is_empty());
        assert!(!rejection(&json!({"model": "m", "state": "s"})).is_empty());
        let mut unknown = score_body();
        unknown["questions"]["similar"]["type"] = json!("essay");
        assert!(!rejection(&unknown).is_empty());
        // The daemon's probe: an empty body is a 400.
        assert_eq!(parse(&json!({})).unwrap_err().status, 400);
    }

    #[test]
    fn choice_noul_and_score_prompts() {
        let body = json!({
            "model": "m",
            "state": {"screen": "login"},
            "system": "Decide.",
            "questions": {
                "pick": {"type": "choice", "instructions": "Which one?",
                         "criteria": {"a": null, "b": "second"}},
                "done": {"type": "noul", "instructions": "Done?",
                         "criteria": {"false": "not yet", "true": "finished"}},
                "level": {"type": "score", "instructions": "How bad?", "criteria": ["low", "high"]},
            },
        });
        let r = parse(&body).unwrap();
        let names: Vec<&str> = r.questions.iter().map(|q| q.name.as_str()).collect();
        assert_eq!(names, ["pick", "done", "level"]);
        let state = "{\n  \"screen\": \"login\"\n}";
        let (pick, done, level) = (&r.questions[0], &r.questions[1], &r.questions[2]);
        assert_eq!(
            user_text(pick),
            format!(
                "{state}\n\nQuestion: Which one?\n\nOptions:\nA. a\nB. b: second\n\n\
                 Answer with the letter of the single best option."
            )
        );
        assert_eq!(pick.candidates, [" A", " B"]);
        assert_eq!(pick.request["messages"][2]["content"], "Answer:");
        assert_eq!(pick.request["messages"][0]["content"], "Decide.");
        // true is described first whatever order the caller used.
        assert_eq!(
            user_text(done),
            format!(
                "{state}\n\nQuestion: Done?\ntrue means: finished\nfalse means: not yet\n\n\
                 Answer true or false."
            )
        );
        assert_eq!(done.candidates, [" true", " True", " false", " False"]);
        // A text score question: state, scale and format in one turn, the question in the next.
        assert_eq!(
            user_text(level),
            format!(
                "{state}\n\nScale (lowest first):\n0: low\n1: high\n\n\
                 Answer with the number of the level that fits best, in parentheses.\n\nQuestion: How bad?"
            )
        );
        assert_eq!(level.request["messages"][1]["role"], "user");
        assert_eq!(level.request["messages"][2]["role"], "user");
        assert_eq!(level.request["messages"][2]["content"], "Question: How bad?");
        assert_eq!(level.request["messages"][3]["content"], "Answer: (");
        assert_eq!(level.candidates, ["0", "1"]);
    }

    #[test]
    fn answers_follow_ninfers_formulas() {
        let body = json!({
            "model": "m", "state": "s",
            "questions": {
                "pick": {"type": "choice", "instructions": "?", "criteria": {"a": null, "b": null}},
                "done": {"type": "noul", "instructions": "?"},
                "level": {"type": "score", "instructions": "?", "criteria": ["l", "m", "h"]},
            },
        });
        let r = parse(&body).unwrap();
        let ln = |p: f64| p.ln() as f32;
        let pick = answer(&r.questions[0], &[ln(0.25), ln(0.75)]).unwrap();
        assert_eq!(pick["type"], "choice");
        assert_eq!(pick["choice"], "b");
        let c = pick["confidence"].as_f64().unwrap();
        let h = -(0.25f64 * 0.25f64.ln() + 0.75 * 0.75f64.ln());
        assert!((c - (1.0 - h / 2f64.ln())).abs() < 1e-6);
        // Candidates renormalize among themselves.
        let done = answer(
            &r.questions[1],
            &[ln(0.1), ln(0.1), ln(0.2), f32::NEG_INFINITY],
        )
        .unwrap();
        assert!((done["noul"].as_f64().unwrap() - 0.5).abs() < 1e-6);
        let level = answer(&r.questions[2], &[ln(0.2), ln(0.3), ln(0.5)]).unwrap();
        assert!((level["score"].as_f64().unwrap() - 1.3).abs() < 1e-6);
        assert_eq!(level["legend"]["2"], "h");
        assert!(answer(&r.questions[2], &[0.0]).is_err());
        assert_eq!(output_tokens(&r.questions[0]), 1);
    }

    #[test]
    fn top_k_above_applies_the_floor_after_the_cut() {
        let (order, picked) = top_k_above(&[0.2, 0.9, -0.1, 0.5], 3, |x| x >= 0.3);
        assert_eq!(order, vec![1, 3, 0, 2]);
        assert_eq!(picked, vec![1, 3]);
    }

    #[test]
    fn each_image_noul_is_rerankable_and_choice_is_not() {
        let body = |kind: &str, each: bool, judge: Value| {
            let mut q = json!({"type": kind, "instructions": "Is it a dog?", "each_image": each, "judge": judge});
            if kind == "choice" {
                q["criteria"] = json!({"a": "yes", "b": "no"});
            }
            json!({"state": "photos", "images": ["iVBORw0KGgo=", "iVBORw0KGgo="], "questions": {"dog": q}})
        };
        let r = parse(&body("noul", true, Value::Null)).unwrap();
        assert_eq!(r.questions.len(), 2);
        assert!(r.questions.iter().all(Question::rerankable));
        assert_eq!(r.questions[1].image, Some(1));
        assert!(parse(&body("noul", true, "reranker".into())).is_ok());
        // Plain noul and each_image choice stay on the chat model, and cannot ask for the reranker.
        assert!(!parse(&body("noul", false, Value::Null)).unwrap().questions[0].rerankable());
        assert!(parse(&body("noul", false, "reranker".into())).is_err());
        assert!(!parse(&body("choice", true, Value::Null)).unwrap().questions[0].rerankable());
        assert!(parse(&body("choice", true, "reranker".into())).is_err());
    }

    #[test]
    fn rank_is_rejected() {
        let body = json!({"state": "s", "questions": {"r": {"type": "rank", "instructions": "?", "criteria": {"a": "x"}}}});
        let e = parse(&body).unwrap_err();
        assert_eq!(e.status, 400);
        assert!(e.message.contains("rank is not supported"), "{}", e.message);
    }

    #[test]
    fn judge_rerank_applies_to_text_score_and_each_image_noul() {
        let mut body = score_body();
        let q = &parse(&body).unwrap().questions[0];
        assert!(q.text_scorable() && !q.rerankable());
        assert_eq!(q.judge, None);
        for (judge, want) in [("rerank", Some(Judge::Reranker)), ("reranker", Some(Judge::Reranker)), ("chat", Some(Judge::Chat))] {
            body["questions"]["similar"]["judge"] = judge.into();
            assert_eq!(parse(&body).unwrap().questions[0].judge, want, "{judge}");
        }
        body["questions"]["similar"]["judge"] = "27b".into();
        assert!(parse(&body).is_err());
        // Over images a score question is the chat model's.
        body["questions"]["similar"]["judge"] = "rerank".into();
        body["images"] = json!(["iVBORw0KGgo="]);
        assert!(parse(&body).is_err());
        body["questions"]["similar"]["judge"] = Value::Null;
        assert!(!parse(&body).unwrap().questions[0].text_scorable());
        // choice and noul cannot ask for it without each_image.
        let noul = json!({"state": "s", "questions": {"n": {"type": "noul", "instructions": "?", "judge": "rerank"}}});
        assert!(parse(&noul).is_err());
    }

    #[test]
    fn a_reranker_probability_becomes_the_expected_level() {
        let q = &parse(&score_body()).unwrap().questions[0];
        let a = score_from_p(q, 0.75);
        assert_eq!(a["type"], "score");
        assert_eq!(a["judge"], "rerank");
        assert!((a["score"].as_f64().unwrap() - 1.5).abs() < 1e-9);
        assert!((a["probabilities"]["1"].as_f64().unwrap() - 0.5).abs() < 1e-9);
        assert!((a["probabilities"]["2"].as_f64().unwrap() - 0.5).abs() < 1e-9);
        assert_eq!(a["probabilities"]["0"], 0.0);
        assert_eq!(a["legend"]["2"], "same problem");
        // The ends: all mass on one level; P = 0.5 has no confidence.
        assert_eq!(score_from_p(q, 1.0)["probabilities"]["2"], 1.0);
        assert_eq!(score_from_p(q, 0.0)["probabilities"]["0"], 1.0);
        assert!(score_from_p(q, 0.5)["confidence"].as_f64().unwrap().abs() < 1e-9);
    }

    #[test]
    fn the_request_prefilter_parses_for_text_requests_only() {
        let mut body = score_body();
        body["prefilter"] = json!({"top_k": 8});
        let p = parse(&body).unwrap().prefilter.unwrap();
        assert_eq!((p.top_k, p.query.as_str(), p.min_score), (8, "New request: kitchen faucet leaking", None));
        assert_eq!(p.instruction, DEFAULT_RANK_INSTRUCTION);
        body["prefilter"] = json!({"top_k": 2, "query": "leak", "min_score": -0.2, "instruction": "Find leaks"});
        let p = parse(&body).unwrap().prefilter.unwrap();
        assert_eq!((p.query.as_str(), p.instruction.as_str(), p.min_score), ("leak", "Find leaks", Some(-0.2)));
        for bad in [json!({"top_k": 0}), json!({"top_k": 65}), json!({}), json!({"top_k": 1, "probe": {}})] {
            body["prefilter"] = bad.clone();
            assert!(parse(&body).is_err(), "{bad}");
        }
        body["prefilter"] = json!({"top_k": 1});
        body["images"] = json!(["iVBORw0KGgo="]);
        assert!(parse(&body).is_err());
    }
}
