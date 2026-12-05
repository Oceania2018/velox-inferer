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

use velox_core::{Error, Result};
use velox_weights::Artifact;

/// The system prompt of the official script.
pub const SYSTEM: &str = "Judge whether the Document meets the requirements based on the Query and the Instruct \
                          provided. Note that the answer can only be \"yes\" or \"no\".";

/// The script's default instruction.
pub const DEFAULT_INSTRUCTION: &str = "Given a search query, retrieve relevant candidates that answer the query.";

/// Tokens the script never truncates: the end of the prompt (`<|im_end|>\n<|im_start|>assistant\n`).
const TAIL: usize = 5;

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
    let or_null = |t: &str| if t.is_empty() { "NULL".to_string() } else { t.to_string() };
    let document = match doc {
        RerankDoc::Text(t) => or_null(t),
        RerankDoc::Image(_) => "<|vision_start|><|image_pad|><|vision_end|>".to_string(),
    };
    format!(
        "<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n<Instruct>: {instruction}<Query>:{}\n<Document>:{document}<|im_end|>\n<|im_start|>assistant\n",
        or_null(query)
    )
}

pub struct RerankTokenizer {
    tokenizer: tokenizers::Tokenizer,
    image_pad: u32,
    /// Ids of the special tokens (kept by truncation).
    special: Vec<u32>,
}

impl RerankTokenizer {
    /// From the `qwen3_vl_rerank` component's `tokenizer.json` resource.
    pub fn from_artifact(art: &Artifact) -> Result<Self> {
        let id = art.components()["qwen3_vl_rerank"]["resources"]
            .get("tokenizer.json")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| Error::Config("qwen3_vl_rerank component has no tokenizer.json".into()))?;
        let bytes = art.read_object(id).map_err(|e| Error::Config(e.to_string()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(json: &[u8]) -> Result<Self> {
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
        Ok(RerankTokenizer { tokenizer, image_pad, special })
    }

    pub fn image_pad(&self) -> u32 {
        self.image_pad
    }

    /// Token ids of each pair's prompt (see [`prompt`]), on several threads, and whether it was
    /// cut: an image's pad becomes as many pads as its merged tokens, then a prompt over
    /// `max_len` tokens keeps its special tokens, its first non-special ones within the budget
    /// and the 5-token end (the script's `truncate_tokens_optimized`).
    pub fn encode(&self, pairs: &[(&str, &str, RerankDoc<'_>)], max_len: usize) -> Result<Vec<(Vec<u32>, bool)>> {
        let texts: Vec<String> = pairs.iter().map(|(i, q, d)| prompt(i, q, *d)).collect();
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
        if ids.len() <= max_len || ids.len() <= TAIL {
            return (ids, false);
        }
        let (body, tail) = ids.split_at(ids.len() - TAIL);
        let special = |t: &u32| self.special.contains(t);
        let keep = max_len.saturating_sub(body.iter().filter(|t| special(t)).count());
        let mut out = Vec::with_capacity(max_len + TAIL);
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
}
