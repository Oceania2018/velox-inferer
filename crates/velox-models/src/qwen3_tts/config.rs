//! Qwen3-TTS geometry and special ids, read from the checkpoint's `config.json` and
//! `speech_tokenizer/config.json` (docs/qwen3_tts.md#geometry).

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;
use velox_core::{Error, Result};

/// One Qwen3 dense stack (the talker or the code predictor).
#[derive(Clone, Debug, PartialEq)]
pub struct LmConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    /// Output classes (codec ids).
    pub vocab: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
}

/// The speech tokenizer's decoder (codes -> 24 kHz waveform).
#[derive(Clone, Debug, PartialEq)]
pub struct CodecConfig {
    pub quantizers: usize,
    pub codebook_size: usize,
    /// Width of one codebook vector (`codebook_dim / 2`).
    pub vq_dim: usize,
    /// Quantizer output width (`codebook_dim`).
    pub codebook_dim: usize,
    pub latent: usize,
    /// Transformer width, layers, heads, FFN, window.
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub window: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    /// ConvNeXt upsampling factors (each a transposed conv of kernel = stride).
    pub upsampling_ratios: Vec<usize>,
    /// Decoder block strides (each a transposed conv of kernel 2 * stride).
    pub upsample_rates: Vec<usize>,
    pub decoder_dim: usize,
    pub sample_rate: u32,
}

impl CodecConfig {
    /// Output samples per code frame.
    pub fn samples_per_frame(&self) -> usize {
        self.upsampling_ratios
            .iter()
            .chain(&self.upsample_rates)
            .product()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TtsConfig {
    pub talker: LmConfig,
    pub predictor: LmConfig,
    pub text_hidden: usize,
    pub text_vocab: usize,
    /// Code groups per frame (the talker's code 0 plus the predictor's codes).
    pub groups: usize,
    pub codec: CodecConfig,
    pub ids: SpecialIds,
    pub speakers: HashMap<String, u32>,
    /// Speakers that imply a dialect: their language when Chinese (or auto) is asked for.
    pub speaker_dialect: HashMap<String, String>,
    pub languages: HashMap<String, u32>,
}

/// Token and codec ids the prompt and the stop rule use.
#[derive(Clone, Debug, PartialEq)]
pub struct SpecialIds {
    pub im_start: u32,
    pub im_end: u32,
    pub assistant: u32,
    pub newline: u32,
    pub tts_bos: u32,
    pub tts_eos: u32,
    pub tts_pad: u32,
    pub codec_pad: u32,
    pub codec_bos: u32,
    pub codec_eos: u32,
    pub codec_think: u32,
    pub codec_nothink: u32,
    pub codec_think_bos: u32,
    pub codec_think_eos: u32,
}

fn read_json(p: &Path) -> Result<Value> {
    let bytes = std::fs::read(p).map_err(|e| Error::Config(format!("{}: {e}", p.display())))?;
    serde_json::from_slice(&bytes).map_err(|e| Error::Config(format!("{}: {e}", p.display())))
}

fn num(v: &Value, key: &str) -> Result<f64> {
    v[key]
        .as_f64()
        .ok_or_else(|| Error::Config(format!("config: no number {key}")))
}

fn int(v: &Value, key: &str) -> Result<usize> {
    Ok(num(v, key)? as usize)
}

fn id(v: &Value, key: &str) -> Result<u32> {
    Ok(num(v, key)? as u32)
}

fn ints(v: &Value, key: &str) -> Result<Vec<usize>> {
    v[key]
        .as_array()
        .ok_or_else(|| Error::Config(format!("config: no list {key}")))?
        .iter()
        .map(|x| {
            x.as_u64()
                .map(|n| n as usize)
                .ok_or_else(|| Error::Config(format!("config: {key}: not an integer")))
        })
        .collect()
}

fn lm(v: &Value) -> Result<LmConfig> {
    Ok(LmConfig {
        hidden: int(v, "hidden_size")?,
        layers: int(v, "num_hidden_layers")?,
        heads: int(v, "num_attention_heads")?,
        kv_heads: int(v, "num_key_value_heads")?,
        head_dim: int(v, "head_dim")?,
        ffn: int(v, "intermediate_size")?,
        vocab: int(v, "vocab_size")?,
        rope_theta: num(v, "rope_theta")? as f32,
        rms_eps: num(v, "rms_norm_eps")? as f32,
    })
}

impl TtsConfig {
    /// Reads `dir/config.json` and `dir/speech_tokenizer/config.json`.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let c = read_json(&dir.join("config.json"))?;
        let s = read_json(&dir.join("speech_tokenizer").join("config.json"))?;
        let t = &c["talker_config"];
        let p = &t["code_predictor_config"];
        let d = &s["decoder_config"];
        if t["rope_scaling"]["interleaved"].as_bool() == Some(false) {
            // Text-only positions give every MRoPE axis the same position, so the interleaved
            // sections reduce to plain RoPE; the blocked layout would too, but it is untested.
            return Err(Error::Unsupported("talker rope_scaling not interleaved".into()));
        }
        let map = |v: &Value| -> HashMap<String, u32> {
            v.as_object()
                .into_iter()
                .flatten()
                .filter_map(|(k, x)| x.as_u64().map(|n| (k.to_lowercase(), n as u32)))
                .collect()
        };
        let speaker_dialect = t["spk_is_dialect"]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(k, x)| x.as_str().map(|d| (k.to_lowercase(), d.to_lowercase())))
            .collect();
        let codebook_dim = int(d, "codebook_dim")?;
        Ok(TtsConfig {
            talker: lm(t)?,
            predictor: lm(p)?,
            text_hidden: int(t, "text_hidden_size")?,
            text_vocab: int(t, "text_vocab_size")?,
            groups: int(t, "num_code_groups")?,
            codec: CodecConfig {
                quantizers: int(d, "num_quantizers")?,
                codebook_size: int(d, "codebook_size")?,
                vq_dim: codebook_dim / 2,
                codebook_dim,
                latent: int(d, "latent_dim")?,
                hidden: int(d, "hidden_size")?,
                layers: int(d, "num_hidden_layers")?,
                heads: int(d, "num_attention_heads")?,
                head_dim: int(d, "head_dim")?,
                ffn: int(d, "intermediate_size")?,
                window: int(d, "sliding_window")?,
                rope_theta: num(d, "rope_theta")? as f32,
                rms_eps: num(d, "rms_norm_eps")? as f32,
                upsampling_ratios: ints(d, "upsampling_ratios")?,
                upsample_rates: ints(d, "upsample_rates")?,
                decoder_dim: int(d, "decoder_dim")?,
                sample_rate: num(&s, "output_sample_rate")? as u32,
            },
            ids: SpecialIds {
                im_start: id(&c, "im_start_token_id")?,
                im_end: id(&c, "im_end_token_id")?,
                assistant: id(&c, "assistant_token_id")?,
                // "\n" in the Qwen2 BPE (Ċ); not in the config.
                newline: 198,
                tts_bos: id(&c, "tts_bos_token_id")?,
                tts_eos: id(&c, "tts_eos_token_id")?,
                tts_pad: id(&c, "tts_pad_token_id")?,
                codec_pad: id(t, "codec_pad_id")?,
                codec_bos: id(t, "codec_bos_id")?,
                codec_eos: id(t, "codec_eos_token_id")?,
                codec_think: id(t, "codec_think_id")?,
                codec_nothink: id(t, "codec_nothink_id")?,
                codec_think_bos: id(t, "codec_think_bos_id")?,
                codec_think_eos: id(t, "codec_think_eos_id")?,
            },
            speakers: map(&t["spk_id"]),
            speaker_dialect,
            languages: map(&t["codec_language_id"]),
        })
    }
}
