//! Input side of WeMM-Embedding (`velox_models::wemm`): its tokenizer and prompt, matching the
//! checkpoint's `processing_wemm_embedding.py` for text and still images.

use velox_core::{Error, Result};
use velox_weights::Artifact;

const IMAGE_PAD: &str = "<|image_pad|>";
const AUDIO_PAD: &str = "<|audio_pad|>";
/// Seconds one audio token stands for, and tokens per time stamp (5 s).
const SECONDS_PER_TOKEN: f64 = 0.2;
const STAMP_TOKENS: usize = 25;

/// One media item of an input, by the tokens it takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Media {
    /// An image of so many merged tokens.
    Image(usize),
    /// A recording: its tokens (150 per 30 s chunk) and its true length.
    Audio { tokens: usize, seconds: f64 },
}
/// Placeholders the processor cuts out of a user's text (it reads them as media markers).
const MARKERS: [&str; 5] = ["<video_audio>", "<multi_images>", "<video>", "<image>", "<audio>"];

/// The user's text as the processor passes it on. Beside images, or once it contained a media
/// marker (which is dropped), every piece is stripped.
fn clean_text(text: &str, has_media: bool) -> String {
    let mut pieces = vec![text];
    for marker in MARKERS {
        pieces = pieces.into_iter().flat_map(|p| p.split(marker)).collect();
    }
    if pieces.len() == 1 && !has_media {
        return text.to_string();
    }
    pieces.iter().map(|p| p.trim()).collect()
}

/// A recording's placeholder run. With `stamps` (every medium of the input is audio) each 5 s of
/// sound is preceded by its start time; the padding past the sound joins the last group.
fn audio_block(out: &mut String, tokens: usize, seconds: f64, stamps: bool) {
    out.push_str("<|audio_start|>");
    if !stamps {
        out.push_str(&AUDIO_PAD.repeat(tokens));
    } else {
        // The processor's arithmetic: tokens that hold sound, then groups of 5 s.
        let heard = ((seconds / SECONDS_PER_TOKEN - 1e-9).ceil() as usize).clamp(1, tokens.max(1));
        let seconds = seconds.min(tokens as f64 * SECONDS_PER_TOKEN);
        let groups = ((seconds / (STAMP_TOKENS as f64 * SECONDS_PER_TOKEN) - 1e-9).ceil() as usize).max(1);
        let ends: Vec<usize> = (1..=groups).map(|g| (g * STAMP_TOKENS).min(heard)).collect();
        let mut at = 0;
        for &end in &ends {
            if end <= at {
                continue;
            }
            let padding = if end == heard { tokens - heard } else { 0 };
            out.push_str(&format!("<{:.1} seconds>", at as f64 * SECONDS_PER_TOKEN));
            out.push_str(&AUDIO_PAD.repeat(end - at + padding));
            at = end;
        }
    }
    out.push_str("<|audio_end|>");
}

/// The rendered prompt, before tokenization: one user turn holding the instruction, the media in
/// order and the text. The tokenizer appends `<embedding>`.
pub fn prompt(instruction: &str, text: &str, media: &[Media]) -> String {
    let text = clean_text(text, !media.is_empty());
    let stamps = media.iter().all(|m| matches!(m, Media::Audio { .. }));
    let mut content = String::new();
    if !instruction.is_empty() {
        content.push_str(instruction);
        content.push('\n');
    }
    for &m in media {
        match m {
            Media::Image(tokens) => {
                content.push_str("<|vision_start|>");
                content.push_str(&IMAGE_PAD.repeat(tokens));
                content.push_str("<|vision_end|>");
            }
            Media::Audio { tokens, seconds } => audio_block(&mut content, tokens, seconds, stamps),
        }
    }
    content.push_str(&text);
    format!("<|im_start|>user\n{}<|im_end|>\n", content.trim())
}

/// The checkpoint's normalizer replaces `\n$` with nothing, which its Oniguruma reads as "every
/// newline at the end of a line", per stretch of text between added tokens: a run of newlines
/// collapses to one, and a run ending a stretch disappears. velox builds `tokenizers` on
/// fancy-regex, whose `$` is only the end of the text, so this does it beforehand.
fn onig_newlines(s: &str, added: &[String]) -> String {
    let mut out = String::with_capacity(s.len());
    for (i, c) in s.char_indices() {
        if c == '\n' {
            let rest = &s[i + 1..];
            if rest.is_empty() || rest.starts_with('\n') || added.iter().any(|t| rest.starts_with(t.as_str())) {
                continue;
            }
        }
        out.push(c);
    }
    out
}

pub struct WemmTokenizer {
    tokenizer: tokenizers::Tokenizer,
    added: Vec<String>,
}

impl WemmTokenizer {
    /// From the `wemm` component's `tokenizer.json` resource.
    pub fn from_artifact(art: &Artifact) -> Result<Self> {
        let id = art.components()["wemm"]["resources"]
            .get("tokenizer.json")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| Error::Config("wemm component has no tokenizer.json".into()))?;
        let bytes = art.read_object(id).map_err(|e| Error::Config(e.to_string()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(json: &[u8]) -> Result<Self> {
        let mut tokenizer = tokenizers::Tokenizer::from_bytes(json)
            .map_err(|e| Error::Config(format!("wemm tokenizer: {e}")))?;
        tokenizer
            .with_truncation(None)
            .map_err(|e| Error::Config(format!("wemm tokenizer: {e}")))?;
        tokenizer.with_padding(None);
        let added = tokenizer
            .get_added_tokens_decoder()
            .values()
            .map(|t| t.content.clone())
            .collect();
        Ok(WemmTokenizer { tokenizer, added })
    }

    /// The ids of [`prompt`], ending with `<embedding>`. Nothing is truncated.
    pub fn encode(&self, instruction: &str, text: &str, media: &[Media]) -> Result<Vec<u32>> {
        let rendered = onig_newlines(&prompt(instruction, text, media), &self.added);
        let enc = self
            .tokenizer
            .encode(rendered, true)
            .map_err(|e| Error::Config(format!("wemm tokenize: {e}")))?;
        Ok(enc.get_ids().to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_forms_match_the_processor() {
        assert_eq!(prompt("", "  txt  \n", &[]), "<|im_start|>user\ntxt<|im_end|>\n");
        assert_eq!(prompt("INS", "  txt  \n", &[]), "<|im_start|>user\nINS\n  txt<|im_end|>\n");
        assert_eq!(
            prompt("INS", " txt ", &[Media::Image(2)]),
            "<|im_start|>user\nINS\n<|vision_start|><|image_pad|><|image_pad|><|vision_end|>txt<|im_end|>\n"
        );
        assert_eq!(clean_text("a <image> b", false), "ab");
    }

    #[test]
    fn standalone_audio_is_stamped_every_five_seconds() {
        let pads = |n: usize| AUDIO_PAD.repeat(n);
        let wrap = |body: String| format!("<|im_start|>user\n<|audio_start|>{body}<|audio_end|><|im_end|>\n");
        assert_eq!(
            prompt("", "", &[Media::Audio { tokens: 150, seconds: 0.4 }]),
            wrap(format!("<0.0 seconds>{}", pads(150)))
        );
        assert_eq!(
            prompt("", "", &[Media::Audio { tokens: 150, seconds: 12.7 }]),
            wrap(format!("<0.0 seconds>{}<5.0 seconds>{}<10.0 seconds>{}", pads(25), pads(25), pads(100)))
        );
        // Beside another kind of medium: no stamps.
        let mixed = prompt("", "t", &[Media::Image(1), Media::Audio { tokens: 150, seconds: 6.5 }]);
        assert!(!mixed.contains("seconds") && mixed.matches(AUDIO_PAD).count() == 150);
    }

    #[test]
    fn newlines_collapse_like_oniguruma() {
        let added = ["<|im_end|>".to_string()];
        assert_eq!(onig_newlines("a\n\n\nb\n\n<|im_end|>\n", &added), "a\nb<|im_end|>");
        assert_eq!(onig_newlines("a\nb", &added), "a\nb");
    }
}
