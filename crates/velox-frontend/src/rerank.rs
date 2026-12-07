//! Input side of Qwen3-VL-Reranker (`velox_models::qwen3_vl_rerank`): the official script's
//! prompt (`Qwen3VLReranker.format_mm_instruction` through the chat template, generation prompt
//! added), its tokenization with each image's pad expanded to the image's merged tokens, and its
//! truncation.
//!
//! ```text
//! <|im_start|>system
//! Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>
//! <|im_start|>user
//! <Instruct>: {instruction}<Query>:{query}
//! <Document>:{document}<|im_end|>
//! <|im_start|>assistant
//! ```
//!
//! An empty query or text document reads `NULL`; an image document is
//! `<|vision_start|><|image_pad|><|vision_end|>`.
//!
//! The text-only Qwen3-Reranker (`velox import-qwen3-reranker`, the component's `rerank.template`
//! `"text"`) reads the model card's prompt instead ([`Template::Text`]):
//!
//! ```text
//! <|im_start|>system
//! Judge whether the Document meets ... can only be "yes" or "no".<|im_end|>
//! <|im_start|>user
//! <Instruct>: {instruction}
//! <Query>: {query}
//! <Document>: {document}<|im_end|>
//! <|im_start|>assistant
//! <think>
//!
//! </think>
//!
//! ```

use velox_core::{Error, Result};
use velox_weights::Artifact;

/// The system prompt of the official script.
pub const SYSTEM: &str = "Judge whether the Document meets the requirements based on the Query and the Instruct \
                          provided. Note that the answer can only be \"yes\" or \"no\".";

/// The script's default instruction.
pub const DEFAULT_INSTRUCTION: &str = "Given a search query, retrieve relevant candidates that answer the query.";

/// The end of a Qwen3-VL-Reranker prompt, which truncation keeps.
const VL_TAIL: &str = "<|im_end|>\n<|im_start|>assistant\n";

/// The end of a Qwen3-Reranker prompt (the model card's suffix: an empty think block).
const TEXT_TAIL: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

/// Which reranker's prompt a tokenizer writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Template {
    /// Qwen3-VL-Reranker's official script (text or image documents).
    Vl,
    /// Qwen3-Reranker's model card (text documents only).
    Text,
}

impl Template {
    /// The component's `rerank.template` (`"text"`; anything else, or none, is [`Template::Vl`]).
    pub fn of(component: &serde_json::Value) -> Self {
        match component["rerank"]["template"].as_str() {
            Some("text") => Template::Text,
            _ => Template::Vl,
        }
    }

    fn tail(self) -> &'static str {
        match self {
            Template::Vl => VL_TAIL,
            Template::Text => TEXT_TAIL,
        }
    }
}

/// A document of a pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RerankDoc<'a> {
    Text(&'a str),
    /// An image of this many merged tokens (`grid_h * grid_w / 4`).
    Image(usize),
}

/// The prompt text of a pair (images as one `<|image_pad|>` each, expanded by
/// [`RerankTokenizer::encode`]).
pub fn prompt(instruction: &str, query: &str, doc: RerankDoc<'_>) -> String {
    prompt_with(Template::Vl, instruction, query, doc)
}

/// The prompt text of a pair in `template`'s form.
pub fn prompt_with(template: Template, instruction: &str, query: &str, doc: RerankDoc<'_>) -> String {
    let or_null = |t: &str| if t.is_empty() { "NULL".to_string() } else { t.to_string() };
    let document = match doc {
        RerankDoc::Text(t) => or_null(t),
        RerankDoc::Image(_) => "<|vision_start|><|image_pad|><|vision_end|>".to_string(),
    };
    match template {
        Template::Vl => format!(
            "<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n<Instruct>: {instruction}<Query>:{}\n<Document>:{document}{VL_TAIL}",
            or_null(query)
        ),
        Template::Text => format!(
            "<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n<Instruct>: {instruction}\n<Query>: {}\n<Document>: {document}{TEXT_TAIL}",
            or_null(query)
        ),
    }
}

pub struct RerankTokenizer {
    tokenizer: tokenizers::Tokenizer,
    image_pad: u32,
    /// Ids of the special tokens (kept by truncation).
    special: Vec<u32>,
    template: Template,
    /// Tokens of the template's end, which truncation never cuts.
    tail: usize,
}

impl RerankTokenizer {
    /// From the `qwen3_vl_rerank` component's `tokenizer.json` resource, in the component's
    /// template ([`Template::of`]).
    pub fn from_artifact(art: &Artifact) -> Result<Self> {
        let comp = &art.components()["qwen3_vl_rerank"];
        let id = comp["resources"]
            .get("tokenizer.json")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| Error::Config("qwen3_vl_rerank component has no tokenizer.json".into()))?;
        let bytes = art.read_object(id).map_err(|e| Error::Config(e.to_string()))?;
        Self::from_bytes_with(&bytes, Template::of(comp))
    }

    pub fn from_bytes(json: &[u8]) -> Result<Self> {
        Self::from_bytes_with(json, Template::Vl)
    }

    pub fn from_bytes_with(json: &[u8], template: Template) -> Result<Self> {
        let err = |e: &dyn std::fmt::Display| Error::Config(format!("reranker tokenizer: {e}"));
        let mut tokenizer = tokenizers::Tokenizer::from_bytes(json).map_err(|e| err(&e))?;
        tokenizer.with_truncation(None).map_err(|e| err(&e))?;
        tokenizer.with_padding(None);
        let image_pad = tokenizer
            .token_to_id("<|image_pad|>")
            .ok_or_else(|| Error::Config("reranker tokenizer has no <|image_pad|>".into()))?;
        let special = tokenizer
            .get_added_tokens_decoder()
            .into_iter()
            .filter(|(_, t)| t.special)
            .map(|(id, _)| id)
            .collect();
        let tail = tokenizer.encode(template.tail(), false).map_err(|e| err(&e))?.get_ids().len();
        Ok(RerankTokenizer { tokenizer, image_pad, special, template, tail })
    }

    pub fn image_pad(&self) -> u32 {
        self.image_pad
    }

    pub fn template(&self) -> Template {
        self.template
    }

    /// Token ids of each pair's prompt (see [`prompt`]), on several threads, and whether it was
    /// cut: an image's pad becomes as many pads as its merged tokens, then a prompt over
    /// `max_len` tokens keeps its special tokens, its first non-special ones within the budget
    /// and the template's end (the script's `truncate_tokens_optimized`).
    pub fn encode(&self, pairs: &[(&str, &str, RerankDoc<'_>)], max_len: usize) -> Result<Vec<(Vec<u32>, bool)>> {
        let texts: Vec<String> = pairs.iter().map(|(i, q, d)| prompt_with(self.template, i, q, *d)).collect();
        let encs = self
            .tokenizer
            .encode_batch(texts, false)
            .map_err(|e| Error::Config(format!("reranker tokenize: {e}")))?;
        Ok(encs
            .into_iter()
            .zip(pairs)
            .map(|(e, (_, _, doc))| {
                let mut ids = Vec::with_capacity(e.get_ids().len());
                for &id in e.get_ids() {
                    match doc {
                        RerankDoc::Image(n) if id == self.image_pad => ids.extend(std::iter::repeat_n(id, *n)),
                        _ => ids.push(id),
                    }
                }
                self.truncate(ids, max_len)
            })
            .collect())
    }

    /// The script's truncation (see [`Self::encode`]).
    fn truncate(&self, ids: Vec<u32>, max_len: usize) -> (Vec<u32>, bool) {
        if ids.len() <= max_len || ids.len() <= self.tail {
            return (ids, false);
        }
        let (body, tail) = ids.split_at(ids.len() - self.tail);
        let special = |t: &u32| self.special.contains(t);
        let keep = max_len.saturating_sub(body.iter().filter(|t| special(t)).count());
        let mut out = Vec::with_capacity(max_len + self.tail);
        let mut kept = 0;
        for &t in body {
            if special(&t) {
                out.push(t);
            } else if kept < keep {
                out.push(t);
                kept += 1;
            }
        }
        out.extend_from_slice(tail);
        (out, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_follows_the_script() {
        let p = prompt("Find it", "pump leaks", RerankDoc::Text("the pump drips"));
        assert!(p.starts_with("<|im_start|>system\nJudge whether the Document meets"));
        assert!(p.ends_with(
            "<|im_start|>user\n<Instruct>: Find it<Query>:pump leaks\n<Document>:the pump drips<|im_end|>\n<|im_start|>assistant\n"
        ));
        let p = prompt("Find it", "", RerankDoc::Text(""));
        assert!(p.contains("<Query>:NULL\n<Document>:NULL<|im_end|>"));
        let p = prompt("Find it", "a dog", RerankDoc::Image(64));
        assert!(p.contains("<Document>:<|vision_start|><|image_pad|><|vision_end|><|im_end|>"));
    }

    #[test]
    fn text_prompt_follows_the_model_card() {
        let p = prompt_with(Template::Text, "Find it", "pump leaks", RerankDoc::Text("the pump drips"));
        assert!(p.starts_with("<|im_start|>system\nJudge whether the Document meets"));
        assert!(p.ends_with(
            "<|im_start|>user\n<Instruct>: Find it\n<Query>: pump leaks\n<Document>: the pump drips<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
        ));
        assert_eq!(Template::of(&serde_json::json!({"rerank": {"template": "text"}})), Template::Text);
        assert_eq!(Template::of(&serde_json::json!({"rerank": {}})), Template::Vl);
    }
}
