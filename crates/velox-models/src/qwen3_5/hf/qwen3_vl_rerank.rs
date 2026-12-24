//! Qwen3-VL-Reranker (`Qwen/Qwen3-VL-Reranker-*`, HF `Qwen3VLForConditionalGeneration`, BF16
//! safetensors) as a standalone `.vi`, served next to the chat model (`velox serve
//! --rerank-artifact`) for System One relevance judging. See [`crate::qwen3_vl_rerank`].
//!
//! - `rerank/`: the text decoder in [`crate::qwen3_embed::Qwen3Embed`]'s layout
//!   (`model.language_model.*`; see `import_qwen3_embedding`), its token embedding BF16 (kept in
//!   system RAM);
//! - `rerank/score`: the scoring vector `lm_head[yes] - lm_head[no]` (FP32 values of the BF16
//!   difference the official script's `score_linear` holds; the head is tied to the token
//!   embedding);
//! - `vision/`: the vision tower, merger and DeepStack mergers (`model.visual.*`), the `vision`
//!   component targeting `qwen3_vl_rerank`.
//!
//! The `qwen3_vl_rerank` component holds the text config (`rope_scaling` with the interleaved
//! MRoPE sections), `rerank` (the yes / no and vision token ids, the image pixel bounds of the
//! official script and its token limit) and the tokenizer as the `tokenizer.json` resource.
//! Matrices are BF16 as stored, or FP8 rows (E4M3, one BF16 multiplier per row, `AllowA8`) per
//! [`RerankQuant`]. The decoder's MLP down projections stay BF16 under FP8 unless asked
//! (`fp8_down`): with FP8 activations there, scores moved twice as far from the float32
//! reference (mean |d| 0.040 vs 0.022 over 128 pairs) and text agreement with the 27B dropped
//! (0.94 -> 0.80 on one rank set).

use std::path::Path;

use serde_json::{json, Map, Value};
use velox_core::format::{bf16_to_f32, f32_to_bf16};
use velox_core::{Error, Result};

use super::qwen3_embed::{decoder, read_rows};
use super::{read_json, tensor_entry, vision_tower, write_artifact, Builder, ImportReport, Piece, SafeTensors};

/// The component the reranker's text side and settings travel in.
pub const COMPONENT: &str = "qwen3_vl_rerank";

/// `qwen_vl_utils` bounds the official script passes (`MIN_PIXELS` / `MAX_PIXELS`: 4 and 1280
/// merged tokens of 32x32 pixels), and its token limit.
const MIN_PIXELS: u64 = 4 * 32 * 32;
const MAX_PIXELS: u64 = 1280 * 32 * 32;
const MAX_LENGTH: u64 = 8192;

/// Which matrices are FP8 rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RerankQuant {
    /// Everything BF16 as stored.
    None,
    /// The text decoder's layers; the vision tower BF16.
    Text,
    /// The text decoder's layers and the vision tower's blocks and mergers (the patch
    /// embedding stays BF16).
    All,
}

impl RerankQuant {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "none" => Ok(RerankQuant::None),
            "text" => Ok(RerankQuant::Text),
            "all" => Ok(RerankQuant::All),
            other => Err(Error::Config(format!("--fp8 must be none, text or all, got '{other}'"))),
        }
    }
}

/// The id of `token` in a `tokenizer.json`'s vocabulary.
fn vocab_id(tok: &Value, token: &str) -> Result<u64> {
    tok["model"]["vocab"][token]
        .as_u64()
        .or_else(|| {
            tok["added_tokens"]
                .as_array()?
                .iter()
                .find(|t| t["content"].as_str() == Some(token))?["id"]
                .as_u64()
        })
        .ok_or_else(|| Error::Config(format!("tokenizer.json has no token {token:?}")))
}

/// Imports a Qwen3-VL-Reranker checkpoint directory (`config.json`, `model.safetensors`,
/// `tokenizer.json`, `preprocessor_config.json`). `name`: the artifact's name (default: the
/// directory's), which `serve` reports as the reranker's id.
pub fn import_qwen3_vl_reranker(
    dir: &Path,
    out: &Path,
    quant: RerankQuant,
    fp8_down: bool,
    name: Option<&str>,
    progress: &mut dyn FnMut(&str),
) -> Result<ImportReport> {
    let v = read_json(&dir.join("config.json"))?;
    if v["model_type"].as_str() != Some("qwen3_vl") {
        return Err(Error::Config(format!(
            "{}: model_type is not qwen3_vl (a Qwen3-VL-Reranker checkpoint)",
            dir.display()
        )));
    }
    let tc = &v["text_config"];
    let vc = &v["vision_config"];
    let h = tc["hidden_size"]
        .as_u64()
        .ok_or_else(|| Error::Config("text_config.hidden_size missing".into()))?;
    let tok_path = dir.join("tokenizer.json");
    let tok_bytes = std::fs::read(&tok_path).map_err(|e| Error::Config(format!("{}: {e}", tok_path.display())))?;
    let tok: Value =
        serde_json::from_slice(&tok_bytes).map_err(|e| Error::Config(format!("{}: {e}", tok_path.display())))?;
    let (yes, no) = (vocab_id(&tok, "yes")?, vocab_id(&tok, "no")?);
    let id_of = |key: &str| -> Result<u64> {
        v[key]
            .as_u64()
            .ok_or_else(|| Error::Config(format!("config.json: {key} missing")))
    };

    let st = SafeTensors::open_dir(dir)?;
    let mut b = Builder::new(&st);
    let fp8_text = quant != RerankQuant::None;
    decoder(&mut b, "model.language_model.", "rerank", tc, fp8_text, fp8_down, progress)?;
    // The score vector: lm_head rows of yes and no (tied to the token embedding unless the
    // checkpoint has its own head), their difference rounded to BF16 as the script's
    // score_linear holds it.
    let head = if b.has("lm_head.weight") { "lm_head.weight" } else { "model.language_model.embed_tokens.weight" };
    let (wy, k) = read_rows(&b, head, yes, 1)?;
    let (wn, _) = read_rows(&b, head, no, 1)?;
    if k != h {
        return Err(Error::Config(format!("{head}: {k} columns, hidden {h}")));
    }
    let score: Vec<u8> = wy
        .iter()
        .zip(&wn)
        .flat_map(|(a, c)| bf16_to_f32(f32_to_bf16(a - c)).to_le_bytes())
        .collect();
    let sid = b.push(
        "rerank/score".into(),
        tensor_entry(json!([h]), "fp32", "contiguous_le_v1"),
        vec![Piece::Data(score)],
    );
    b.bindings.insert("rerank/score".into(), json!({ "object": sid }));

    progress("vision");
    let mut vision = vision_tower(&mut b, dir, vc, quant == RerankQuant::All)?;
    vision["target"] = COMPONENT.into();

    let mut e = Map::new();
    e.insert("kind".into(), "resource".into());
    e.insert("encoding".into(), "raw_bytes_v1".into());
    let tok_id = b.push(format!("resource/{COMPONENT}/tokenizer.json"), e, vec![Piece::Data(tok_bytes)]);

    let name = name.map(String::from).unwrap_or_else(|| {
        dir.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string()
    });
    let rerank = json!({
        "yes_id": yes,
        "no_id": no,
        "image_token_id": id_of("image_token_id")?,
        "vision_start_token_id": id_of("vision_start_token_id")?,
        "vision_end_token_id": id_of("vision_end_token_id")?,
        "min_pixels": MIN_PIXELS,
        "max_pixels": MAX_PIXELS,
        "max_length": MAX_LENGTH,
    });
    let mut components = Map::new();
    components.insert(
        COMPONENT.into(),
        json!({ "config": tc, "rerank": rerank, "resources": { "tokenizer.json": tok_id } }),
    );
    components.insert("vision".into(), vision);
    let provenance = json!({
        "converter": "velox import-qwen3-vl-reranker",
        "hf": { "dir": name, "architectures": v.get("architectures") },
        "fp8": format!("{quant:?}").to_lowercase(),
        "fp8_down": fp8_text && fp8_down,
    });
    let w = write_artifact(&st, b, components, json!({ "name": name }), provenance, out, progress)?;
    Ok(ImportReport {
        formats: w.formats,
        objects: w.objects,
        bindings: w.bindings,
        uses: w.uses,
        payload_bytes: w.payload,
        mtp: false,
    })
}

/// Imports a text-only Qwen3-Reranker checkpoint directory (`Qwen/Qwen3-Reranker-*`, HF
/// `Qwen3ForCausalLM`: `config.json`, `model.safetensors`, `tokenizer.json`) as a standalone
/// `.vi` the same loader reads (`velox serve --text-rerank-artifact`): the `qwen3_vl_rerank`
/// component without `vision`, its config plain RoPE (no `rope_scaling`) and `rerank.template`
/// `"text"` (the model card's prompt, see `velox_frontend::rerank::Template`). The decoder is laid
/// out as the VL reranker's (`rerank/`); `rerank/score` is `lm_head[yes] - lm_head[no]` (the head
/// tied to the token embedding unless the checkpoint has its own). `fp8`: the decoder's matrices
/// as FP8 rows; `fp8_down`: the MLP down projections too.
pub fn import_qwen3_reranker(
    dir: &Path,
    out: &Path,
    fp8: bool,
    fp8_down: bool,
    name: Option<&str>,
    progress: &mut dyn FnMut(&str),
) -> Result<ImportReport> {
    let v = read_json(&dir.join("config.json"))?;
    if v["model_type"].as_str() != Some("qwen3") {
        return Err(Error::Config(format!(
            "{}: model_type is not qwen3 (a Qwen3-Reranker checkpoint)",
            dir.display()
        )));
    }
    if !v["rope_scaling"].is_null() {
        return Err(Error::Unsupported(format!("qwen3 reranker rope_scaling {}", v["rope_scaling"])));
    }
    let h = v["hidden_size"]
        .as_u64()
        .ok_or_else(|| Error::Config("config.json: hidden_size missing".into()))?;
    let tok_path = dir.join("tokenizer.json");
    let tok_bytes = std::fs::read(&tok_path).map_err(|e| Error::Config(format!("{}: {e}", tok_path.display())))?;
    let tok: Value =
        serde_json::from_slice(&tok_bytes).map_err(|e| Error::Config(format!("{}: {e}", tok_path.display())))?;
    let (yes, no) = (vocab_id(&tok, "yes")?, vocab_id(&tok, "no")?);

    let st = SafeTensors::open_dir(dir)?;
    let mut b = Builder::new(&st);
    decoder(&mut b, "model.", "rerank", &v, fp8, fp8_down, progress)?;
    let head = if b.has("lm_head.weight") { "lm_head.weight" } else { "model.embed_tokens.weight" };
    let (wy, k) = read_rows(&b, head, yes, 1)?;
    let (wn, _) = read_rows(&b, head, no, 1)?;
    if k != h {
        return Err(Error::Config(format!("{head}: {k} columns, hidden {h}")));
    }
    let score: Vec<u8> = wy
        .iter()
        .zip(&wn)
        .flat_map(|(a, c)| bf16_to_f32(f32_to_bf16(a - c)).to_le_bytes())
        .collect();
    let sid = b.push(
        "rerank/score".into(),
        tensor_entry(json!([h]), "fp32", "contiguous_le_v1"),
        vec![Piece::Data(score)],
    );
    b.bindings.insert("rerank/score".into(), json!({ "object": sid }));

    let mut e = Map::new();
    e.insert("kind".into(), "resource".into());
    e.insert("encoding".into(), "raw_bytes_v1".into());
    let tok_id = b.push(format!("resource/{COMPONENT}/tokenizer.json"), e, vec![Piece::Data(tok_bytes)]);
    let name = name.map(String::from).unwrap_or_else(|| {
        dir.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string()
    });
    // The vision token ids and pixel bounds are the VL reranker's settings; a text artifact
    // never uses them (no vision component), but the loader reads them.
    let rerank = json!({
        "template": "text",
        "yes_id": yes,
        "no_id": no,
        "image_token_id": vocab_id(&tok, "<|image_pad|>")?,
        "vision_start_token_id": vocab_id(&tok, "<|vision_start|>")?,
        "vision_end_token_id": vocab_id(&tok, "<|vision_end|>")?,
        "min_pixels": MIN_PIXELS,
        "max_pixels": MAX_PIXELS,
        "max_length": MAX_LENGTH,
    });
    let mut components = Map::new();
    components.insert(
        COMPONENT.into(),
        json!({ "config": v, "rerank": rerank, "resources": { "tokenizer.json": tok_id } }),
    );
    let provenance = json!({
        "converter": "velox import-qwen3-reranker",
        "hf": { "dir": name, "architectures": v.get("architectures") },
        "fp8": fp8,
        "fp8_down": fp8 && fp8_down,
    });
    let w = write_artifact(&st, b, components, json!({ "name": name }), provenance, out, progress)?;
    Ok(ImportReport {
        formats: w.formats,
        objects: w.objects,
        bindings: w.bindings,
        uses: w.uses,
        payload_bytes: w.payload,
        mtp: false,
    })
}
