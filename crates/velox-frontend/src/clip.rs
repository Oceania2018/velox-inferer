//! Input side of FG-CLIP 2 (`velox_models::fgclip2`): its Gemma tokenizer on the long-text path
//! and image decoding.

use velox_core::{Error, Result};
use velox_weights::Artifact;

/// FG-CLIP 2's tokenizer as its long-text path uses it: lower-cased text, `<eos>` appended,
/// truncated and right-padded with `<pad>` to exactly `len` ids (the model was trained on padded
/// sequences and reads the last position).
pub struct ClipTokenizer {
    tokenizer: tokenizers::Tokenizer,
    eos: u32,
    pad: u32,
}

impl ClipTokenizer {
    /// From the `fgclip2` component's `tokenizer.json` resource.
    pub fn from_artifact(art: &Artifact) -> Result<Self> {
        let id = art.components()["fgclip2"]["resources"]
            .get("tokenizer.json")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| Error::Config("fgclip2 component has no tokenizer.json".into()))?;
        let bytes = art
            .read_object(id)
            .map_err(|e| Error::Config(e.to_string()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(json: &[u8]) -> Result<Self> {
        let mut tokenizer = tokenizers::Tokenizer::from_bytes(json)
            .map_err(|e| Error::Config(format!("fgclip2 tokenizer: {e}")))?;
        // The file carries its own truncation and padding to 64 (the short-text path); the
        // long path's are applied in `encode`.
        tokenizer
            .with_truncation(None)
            .map_err(|e| Error::Config(format!("fgclip2 tokenizer: {e}")))?;
        tokenizer.with_padding(None);
        let id = |t: &str| {
            tokenizer
                .token_to_id(t)
                .ok_or_else(|| Error::Config(format!("fgclip2 tokenizer has no {t}")))
        };
        let (eos, pad) = (id("<eos>")?, id("<pad>")?);
        Ok(ClipTokenizer {
            tokenizer,
            eos,
            pad,
        })
    }

    /// `len` ids for `text`, and how many of them are the text's own (before padding; `len`
    /// when it was truncated) — the `transformers` call
    /// `tokenizer([text.lower()], padding="max_length", max_length=len, truncation=True)`.
    pub fn encode(&self, text: &str, len: usize) -> Result<(Vec<u32>, usize, bool)> {
        let enc = self
            .tokenizer
            .encode(text.to_lowercase(), false)
            .map_err(|e| Error::Config(format!("fgclip2 tokenize: {e}")))?;
        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        let truncated = ids.len() + 1 > len;
        ids.truncate(len.saturating_sub(1));
        ids.push(self.eos);
        let used = ids.len();
        ids.resize(len, self.pad);
        Ok((ids, used, truncated))
    }
}

/// Decodes an encoded image (JPEG or PNG) into RGB8: (pixels, width, height).
pub fn decode_image(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize)> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| Error::Config(format!("image decode: {e}")))?
        .to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    Ok((img.into_raw(), w, h))
}
