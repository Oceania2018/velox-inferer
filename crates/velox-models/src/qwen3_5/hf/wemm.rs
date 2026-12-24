//! WeMM-Embedding-Omni (`tencent/WeMM-Embedding-Omni-*`, HF safetensors: a Qwen3.5 text stack and
//! vision tower plus a Whisper-style audio encoder) as a standalone `.vi` holding the `wemm` and
//! `vision` components. See [`crate::wemm`].
//!
//! Bindings:
//!
//! - `wemm/layers/{i}/`: the chat model's `text/layers/{i}/` layout (GDN or attention mixer and a
//!   SwiGLU FFN), mixer matrices and norms as stored (BF16);
//! - `wemm/token_embedding` (BF16; kept in system RAM by the engine) and `wemm/final_norm`. The
//!   output head is tied to the token embedding and never read, so there is none;
//! - `vision/`: the tower and merger, BF16;
//! - `wemm/audio/{name}`: the audio encoder's tensors under their HF names, in their HF shapes.
//!   [`crate::wemm_audio`] reads them.
//!
//! The FP8 checkpoint stores each FFN projection as E4M3 codes with one F32 scale per tensor.
//! [`WemmFfn::Fp8`] keeps the codes bit for bit as `fp8_e4m3fn_row_bf16`, every row's multiplier
//! being that scale rounded to BF16 (a relative error of at most 2^-9 on the whole tensor);
//! [`WemmFfn::Bf16`] stores `code * scale` rounded to BF16 (at most 2^-9 per element).

use std::path::Path;

use serde_json::{json, Map, Value};
use velox_core::format::{align256, bf16_to_f32, e4m3fn_to_f32, f32_to_bf16};
use velox_core::{Error, Result};

use super::{
    block_mixer, read_json, tensor_entry, vision_tower, write_artifact, Builder, ImportReport, LayerKind, Piece, Policy,
    RowSrc, SafeTensors, TextConfig, DENSE_ARCHITECTURE,
};
use crate::wemm::COMPONENT;

const TEXT: &str = "model.language_model.";
/// Image bounds of the checkpoint's processor (`EmbeddingInputProcessor.prepare`).
const MIN_PIXELS: u64 = 64 * 32 * 32;
const MAX_PIXELS: u64 = 8192 * 32 * 32;

/// How the FP8 checkpoint's FFN tensors are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WemmFfn {
    /// FP8 codes, BF16 activations.
    Fp8,
    /// FP8 codes, activations may round to FP8: about twice as fast on the GPU, but below cosine
    /// 0.999 against the reference on some inputs, and vectors depend on what is packed together.
    Fp8Act8,
    Bf16,
}

impl WemmFfn {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "fp8" => Ok(WemmFfn::Fp8),
            "fp8-a8" => Ok(WemmFfn::Fp8Act8),
            "bf16" => Ok(WemmFfn::Bf16),
            other => Err(Error::Config(format!("--ffn must be fp8, fp8-a8 or bf16, got '{other}'"))),
        }
    }
}

/// Which mixer matrices of the language layers to re-encode from BF16 to FP8 rows (`--lang`).
/// The checkpoint stores them in BF16, so this is lossy; the token embedding, convolutions,
/// norms and the GDN's a / b projections stay as they are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WemmLang {
    /// Full attention's q, gate, k, v and o.
    pub attention: bool,
    /// The GDN's qkv, z and output projections.
    pub gdn: bool,
}

impl WemmLang {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "bf16" => Ok(Self::default()),
            "fp8-attn" => Ok(Self { attention: true, gdn: false }),
            "fp8-gdn" => Ok(Self { attention: false, gdn: true }),
            "fp8" => Ok(Self { attention: true, gdn: true }),
            other => Err(Error::Config(format!("--lang must be bf16, fp8-attn, fp8-gdn or fp8, got '{other}'"))),
        }
    }
}

/// One FFN tensor with a tensorwise FP8 scale: its codes, shape and scale.
struct Scaled {
    codes: Vec<u8>,
    rows: u64,
    k: u64,
    scale: f32,
}

fn scaled(st: &SafeTensors, name: &str) -> Result<Scaled> {
    let (codes, dtype, shape) = st.read_raw(name)?;
    let (scale, _) = st.read_f32(&format!("{name}_scale"))?;
    match (dtype.as_str(), shape.as_slice(), scale.as_slice()) {
        ("F8_E4M3", &[rows, k], &[scale]) if scale.is_finite() && scale > 0.0 => {
            Ok(Scaled { codes, rows, k, scale })
        }
        _ => Err(Error::Config(format!(
            "{name}: expected an F8_E4M3 matrix with one positive F32 scale, got {dtype} {shape:?}"
        ))),
    }
}

/// The relative error rounding `scale` to BF16 puts on every value of its tensor.
fn scale_error(scale: f32) -> f64 {
    (f64::from(bf16_to_f32(f32_to_bf16(scale))) / f64::from(scale) - 1.0).abs()
}

/// FP8 FFN tensors `names` stacked into one matrix object, bound as consecutive `parts`. Returns
/// the largest [`scale_error`] (zero for [`WemmFfn::Bf16`], which applies the F32 scale).
fn ffn_matrix(b: &mut Builder<'_>, names: &[String], parts: &[String], ffn: WemmFfn) -> Result<f64> {
    let tensors = names.iter().map(|n| scaled(b.st, n)).collect::<Result<Vec<_>>>()?;
    let k = tensors[0].k;
    if tensors.iter().any(|t| t.k != k) {
        return Err(Error::Config(format!("{names:?}: column counts differ")));
    }
    let n: u64 = tensors.iter().map(|t| t.rows).sum();
    let (format, layout, payload) = match ffn {
        WemmFfn::Fp8 | WemmFfn::Fp8Act8 => {
            let codes_len = align256((n * k) as usize);
            let mut p = Vec::with_capacity(codes_len + 2 * n as usize);
            for t in &tensors {
                p.extend_from_slice(&t.codes);
            }
            p.resize(codes_len, 0);
            for t in &tensors {
                let s = f32_to_bf16(t.scale).to_le_bytes();
                (0..t.rows).for_each(|_| p.extend_from_slice(&s));
            }
            ("fp8_e4m3fn_row_bf16", "row_scale_v1", p)
        }
        WemmFfn::Bf16 => {
            let p = tensors
                .iter()
                .flat_map(|t| {
                    t.codes
                        .iter()
                        .flat_map(|&c| f32_to_bf16(e4m3fn_to_f32(c) * t.scale).to_le_bytes())
                })
                .collect();
            ("bf16", "contiguous_le_v1", p)
        }
    };
    let id = b.push(
        format!("hf/{}", names.join("+")),
        tensor_entry(json!([n, k]), format, layout),
        vec![Piece::Data(payload)],
    );
    let mut r0 = 0;
    for (t, part) in tensors.iter().zip(parts) {
        let policy = if ffn == WemmFfn::Fp8Act8 { Policy::A8 } else { Policy::A16 };
        b.bind(&id, (n, k), (part, r0, t.rows), &policy);
        r0 += t.rows;
    }
    Ok(match ffn {
        WemmFfn::Fp8 | WemmFfn::Fp8Act8 => tensors.iter().map(|t| scale_error(t.scale)).fold(0.0, f64::max),
        WemmFfn::Bf16 => 0.0,
    })
}

/// The audio encoder's tensors, byte for byte, bound as `wemm/audio/{HF name}`. Integer buffers
/// (position ids) are derivable and left out. Returns how many were carried.
fn audio(b: &mut Builder<'_>) -> Result<usize> {
    let mut names: Vec<String> = b.st.names().filter(|n| n.starts_with("model.audio.")).cloned().collect();
    names.sort();
    let mut carried = 0;
    for name in names {
        let t = b.get(&name)?;
        let format = match t.dtype.as_str() {
            "BF16" => "bf16",
            "F32" => "fp32",
            "I64" => continue,
            other => return Err(Error::Unsupported(format!("{name}: dtype {other}"))),
        };
        let piece = Piece::File { file: t.file, at: t.at, len: t.bytes };
        let id = b.push(
            format!("hf/{name}"),
            tensor_entry(json!(t.shape), format, "contiguous_le_v1"),
            vec![piece],
        );
        let binding = format!("{COMPONENT}/audio/{}", &name["model.audio.".len()..]);
        b.bindings.insert(binding, json!({ "object": id }));
        carried += 1;
    }
    Ok(carried)
}

/// Imports a WeMM-Embedding checkpoint directory (`config.json`, `model.safetensors`,
/// `tokenizer.json`, the preprocessor configs). `name`: the artifact's name (default: the
/// directory's).
pub fn import_wemm(
    dir: &Path,
    out: &Path,
    ffn: WemmFfn,
    lang: WemmLang,
    name: Option<&str>,
    progress: &mut dyn FnMut(&str),
) -> Result<ImportReport> {
    let v = read_json(&dir.join("config.json"))?;
    let token = |key: &str| {
        v[key]
            .as_u64()
            .ok_or_else(|| Error::Config(format!("config.json: {key} missing (a WeMM-Embedding checkpoint)")))
    };
    let mut tc = v["text_config"]
        .as_object()
        .cloned()
        .ok_or_else(|| Error::Config("config.json: text_config missing".into()))?;
    tc.insert("architectures".into(), json!([DENSE_ARCHITECTURE]));
    // The tie only concerns the output head, which the embedding model does not have.
    tc.remove("tie_word_embeddings");
    let tc = Value::Object(tc);
    let c = TextConfig::from_json(&tc)?;

    let st = SafeTensors::open_dir(dir)?;
    let mut b = Builder::new(&st);
    let emb = format!("{TEXT}embed_tokens.weight");
    if b.get(&emb)?.matrix() != (c.vocab as u64, c.hidden as u64) {
        return Err(Error::Config(format!("{emb}: shape {:?}", b.get(&emb)?.shape)));
    }
    let table = format!("{COMPONENT}/token_embedding");
    b.stacked(&emb, &[RowSrc::all(emb.clone())], &[(&table, 0, c.vocab as u64)])?;
    let mut worst = 0f64;
    for (i, &kind) in c.layers.iter().enumerate() {
        progress(&format!("layer {}/{}", i + 1, c.layers.len()));
        let src = format!("{TEXT}layers.{i}");
        let dst = format!("{COMPONENT}/layers/{i}");
        b.requantize_fp8 = match kind {
            LayerKind::Gdn => lang.gdn,
            LayerKind::FullAttention => lang.attention,
        };
        block_mixer(&mut b, &c, kind, &src, &dst)?;
        b.requantize_fp8 = false;
        let s = |n: &str| format!("{src}.mlp.{n}_proj.weight");
        let d = |n: &str| format!("{dst}/mlp/{n}");
        if b.get(&s("gate"))?.dtype == "F8_E4M3" {
            worst = worst.max(ffn_matrix(&mut b, &[s("gate"), s("up")], &[d("gate"), d("up")], ffn)?);
            worst = worst.max(ffn_matrix(&mut b, &[s("down")], &[d("down")], ffn)?);
        } else {
            // A BF16 checkpoint of the same model: as stored.
            b.linears(&format!("{src}.mlp.gate_up"), &[format!("{src}.mlp.gate_proj"), format!("{src}.mlp.up_proj")], &[&d("gate"), &d("up")])?;
            b.linear(&format!("{src}.mlp.down_proj"), &d("down"))?;
        }
    }
    b.vector(&format!("{COMPONENT}/final_norm"), &format!("{TEXT}norm.weight"), c.hidden)?;
    if ffn != WemmFfn::Bf16 {
        progress(&format!(
            "FFN FP8 codes kept; largest relative error of a bf16 tensor scale {worst:.2e}"
        ));
    }

    progress("vision");
    let mut vision = vision_tower(&mut b, dir, &v["vision_config"], false)?;
    vision["target"] = COMPONENT.into();
    progress("audio");
    let carried = audio(&mut b)?;
    progress(&format!("{carried} audio tensors carried"));

    let tok_path = dir.join("tokenizer.json");
    let tok = std::fs::read(&tok_path).map_err(|e| Error::Config(format!("{}: {e}", tok_path.display())))?;
    let mut e = Map::new();
    e.insert("kind".into(), "resource".into());
    e.insert("encoding".into(), "raw_bytes_v1".into());
    let tok_id = b.push(format!("resource/{COMPONENT}/tokenizer.json"), e, vec![Piece::Data(tok)]);

    let name = name
        .map(String::from)
        .unwrap_or_else(|| dir.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string());
    let wemm = json!({
        "embedding_token_id": token("embedding_token_id")?,
        "audio_token_id": token("audio_token_id")?,
        "image_token_id": token("image_token_id")?,
        "vision_start_token_id": token("vision_start_token_id")?,
        "vision_end_token_id": token("vision_end_token_id")?,
        "min_pixels": MIN_PIXELS,
        "max_pixels": MAX_PIXELS,
        "max_tokens": v["embedding_inference"]["max_tokens"].as_u64().unwrap_or(32768),
        "dimensions": v["mrl_dimensions"],
    });
    let mut components = Map::new();
    components.insert(
        COMPONENT.into(),
        json!({ "config": tc, "wemm": wemm, "audio_config": v["audio_config"],
                "resources": { "tokenizer.json": tok_id } }),
    );
    components.insert("vision".into(), vision);
    let provenance = json!({
        "converter": "velox import-wemm",
        "hf": { "dir": name, "architectures": v.get("architectures") },
        "ffn": format!("{ffn:?}").to_lowercase(),
        "requantized_fp8": { "attention": lang.attention, "gdn": lang.gdn },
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lang_selects_the_mixers_to_requantize() {
        let lang = |s: &str| WemmLang::parse(s).map(|l| (l.attention, l.gdn)).ok();
        assert_eq!(lang("bf16"), Some((false, false)));
        assert_eq!(lang("fp8-attn"), Some((true, false)));
        assert_eq!(lang("fp8-gdn"), Some((false, true)));
        assert_eq!(lang("fp8"), Some((true, true)));
        assert_eq!(lang("nvfp4"), None);
    }
}
