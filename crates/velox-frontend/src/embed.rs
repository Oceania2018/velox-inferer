//! Input side of Qwen3-Embedding (`velox_models::qwen3_embed`): its tokenizer, the end token the
//! model pools on, and the instruction format of queries.

use velox_core::{Error, Result};
use velox_weights::Artifact;

/// The end token every text ends with (the model's embedding is its hidden state).
pub const END_TOKEN: &str = "<|endoftext|>";

/// A query as Qwen3-Embedding is trained to read it: `Instruct: {task}\nQuery:{query}`.
/// Documents are embedded as they are, without an instruction.
pub fn query_text(instruction: &str, query: &str) -> String {
    format!("Instruct: {instruction}\nQuery:{query}")
}

pub struct EmbedTokenizer {
    tokenizer: tokenizers::Tokenizer,
    end: u32,
}

impl EmbedTokenizer {
    /// From the `qwen3_embed` component's `tokenizer.json` resource.
    pub fn from_artifact(art: &Artifact) -> Result<Self> {
        let id = art.components()["qwen3_embed"]["resources"]
            .get("tokenizer.json")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| Error::Config("qwen3_embed component has no tokenizer.json".into()))?;
        let bytes = art
            .read_object(id)
            .map_err(|e| Error::Config(e.to_string()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(json: &[u8]) -> Result<Self> {
        let mut tokenizer = tokenizers::Tokenizer::from_bytes(json)
            .map_err(|e| Error::Config(format!("qwen3 embedding tokenizer: {e}")))?;
        tokenizer
            .with_truncation(None)
            .map_err(|e| Error::Config(format!("qwen3 embedding tokenizer: {e}")))?;
        tokenizer.with_padding(None);
        let end = tokenizer
            .token_to_id(END_TOKEN)
            .ok_or_else(|| Error::Config(format!("qwen3 embedding tokenizer has no {END_TOKEN}")))?;
        Ok(EmbedTokenizer { tokenizer, end })
    }

    pub fn end_id(&self) -> u32 {
        self.end
    }

    /// At most `max_len` ids for `text`, the last being the end token, and whether the text was
    /// cut: `transformers`' `tokenizer(text, truncation=True, max_length=max_len)` (whose
    /// post-processor appends the end token).
    pub fn encode(&self, text: &str, max_len: usize) -> Result<(Vec<u32>, bool)> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| Error::Config(format!("qwen3 embedding tokenize: {e}")))?;
        Ok(self.finish(enc.get_ids().to_vec(), max_len))
    }

    /// [`Self::encode`] of several texts on several threads.
    pub fn encode_many(&self, texts: &[&str], max_len: usize) -> Result<Vec<(Vec<u32>, bool)>> {
        let encs = self
            .tokenizer
            .encode_batch(texts.to_vec(), false)
            .map_err(|e| Error::Config(format!("qwen3 embedding tokenize: {e}")))?;
        Ok(encs
            .into_iter()
            .map(|e| self.finish(e.get_ids().to_vec(), max_len))
            .collect())
    }

    /// Ids given by the caller (`/v1/embeddings` token input): cut and ended the same way.
    pub fn finish(&self, mut ids: Vec<u32>, max_len: usize) -> (Vec<u32>, bool) {
        if ids.last() == Some(&self.end) {
            ids.pop();
        }
        let cut = ids.len() + 1 > max_len;
        ids.truncate(max_len.saturating_sub(1));
        ids.push(self.end);
        (ids, cut)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queries_carry_the_instruction() {
        assert_eq!(query_text("Find it", "pump leaks"), "Instruct: Find it\nQuery:pump leaks");
    }
}
