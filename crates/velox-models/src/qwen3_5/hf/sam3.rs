//! SAM 3.1's point ("interactive") path from Meta's native checkpoint
//! (`sam3.1_multiplex_fp16.safetensors`, FP16) as a standalone `.vi` holding only the `sam3`
//! component: the image encoder (a 32-layer ViT), the interactive FPN neck, the interactive
//! prompt encoder and mask decoder. The text detector, video tracker and memory are left out.
//! See [`crate::sam3`].
//!
//! Bindings:
//!
//! - `vit/patch` `[hidden, PATCH_K]` (BF16; the 14x14 RGB conv as `(c, y, x)` columns, zero padded
//!   to [`PATCH_K`]), `vit/pos` (FP32 `[576, hidden]`, the 24x24 table without the class row),
//!   `vit/ln_pre_{weight,bias}`;
//! - `vit/layers/{i}/`: `norm1_*`, `attention/{query,key,value}` (one stacked object) and biases,
//!   `attention/output`, `mlp/fc1`, `mlp/fc2` and biases, `norm2_*`. Matrices NVFP4 or BF16. Each
//!   query and key head's dims are reordered `[0, 2, .., 62, 1, 3, .., 63]`: SAM rotates adjacent
//!   pairs, velox's rotary rotates `(i, i + 32)`; the same order on q and k leaves q.k unchanged;
//! - `neck/{l}/`: `dconv0`, `dconv1` (2x2 stride-2 transposed convolutions as `[4 * out, in]`, rows
//!   `(dy, dx, out)`, bias repeated per `(dy, dx)`), `conv1x1`, `conv3x3` (`[out, 9 * in]`, columns
//!   `(ky, kx, in)`) and biases; BF16;
//! - `dec/...`: the mask decoder and prompt encoder, FP32 (small; most of it runs on the host).
//!
//! The component's config holds the geometry: `image` 1008, `patch` 14, `window` 24, `global`
//! layers, `hidden`, `heads`, `intermediate`, `layers`, `fpn` 256.

use std::path::Path;

use serde_json::{json, Map};
use velox_core::format::{bf16_to_f32, encode_nvfp4, f16_to_f32, f32_to_bf16};
use velox_core::{Error, Result};

use super::{tensor_entry, write_artifact, Builder, ImportReport, Piece, Policy, SafeTensors};

/// Patch-embedding columns: 3 * 14 * 14 = 588, padded to a multiple of 64.
pub const PATCH_K: usize = 640;

const TRUNK: &str = "detector.backbone.vision_backbone.trunk.";
const NECK: &str = "detector.backbone.vision_backbone.interactive_convs.";
const DEC: &str = "tracker.model.interactive_sam_mask_decoder.";
const PROMPT: &str = "tracker.model.interactive_sam_prompt_encoder.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sam3Quant {
    /// The ViT's matrices NVFP4 (one divisor per stacked object).
    Nvfp4,
    /// Everything BF16 (the neck and decoder are never quantized).
    Bf16,
}

impl Sam3Quant {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "nvfp4" => Ok(Sam3Quant::Nvfp4),
            "bf16" => Ok(Sam3Quant::Bf16),
            o => Err(Error::Config(format!(
                "--quant must be nvfp4 or bf16, got '{o}'"
            ))),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Enc {
    Nvfp4,
    Bf16,
    F32,
}

/// All values of tensor `name` (FP16, BF16 or FP32) as f32, with its shape.
fn read(b: &Builder<'_>, name: &str) -> Result<(Vec<f32>, Vec<u64>)> {
    let t = b.get(name)?;
    let mut raw = vec![0u8; t.bytes as usize];
    b.st.read_at(t.file, t.at, &mut raw)?;
    let v: Vec<f32> = match t.dtype.as_str() {
        "F16" => raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        "BF16" => raw
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        "F32" => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        o => return Err(Error::Unsupported(format!("{name}: dtype {o}"))),
    };
    Ok((v, t.shape.clone()))
}

fn read_n(b: &Builder<'_>, name: &str, len: usize) -> Result<Vec<f32>> {
    let (v, _) = read(b, name)?;
    if v.len() != len {
        return Err(Error::Config(format!(
            "{name}: {} values, expected {len}",
            v.len()
        )));
    }
    Ok(v)
}

/// `x` (`[n, k]`) as one matrix object `id`, bound as `parts` (binding, first row, rows).
fn matrix(
    b: &mut Builder<'_>,
    id: &str,
    x: &[f32],
    n: usize,
    k: usize,
    parts: &[(&str, u64, u64)],
    enc: Enc,
) -> Result<()> {
    if x.len() != n * k {
        return Err(Error::Config(format!(
            "{id}: {} values for [{n}, {k}]",
            x.len()
        )));
    }
    let enc = if enc == Enc::Nvfp4 && (n % 128 != 0 || k % 64 != 0) {
        Enc::Bf16
    } else {
        enc
    };
    let (format, layout, payload) = match enc {
        Enc::Nvfp4 => ("nvfp4", "block_scale_k16_m128x4_v1", encode_nvfp4(x, n, k)),
        Enc::Bf16 => (
            "bf16",
            "contiguous_le_v1",
            x.iter()
                .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
                .collect(),
        ),
        Enc::F32 => (
            "fp32",
            "contiguous_le_v1",
            x.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
    };
    let oid = b.push(
        format!("sam3/{id}"),
        tensor_entry(json!([n, k]), format, layout),
        vec![Piece::Data(payload)],
    );
    for &part in parts {
        b.bind(&oid, (n as u64, k as u64), part, &Policy::A16);
    }
    Ok(())
}

/// An FP32 vector bound to `binding`.
fn vector(b: &mut Builder<'_>, binding: &str, x: &[f32]) {
    let bytes = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let id = b.push(
        format!("sam3/{binding}"),
        tensor_entry(json!([x.len()]), "fp32", "contiguous_le_v1"),
        vec![Piece::Data(bytes)],
    );
    b.bindings.insert(binding.into(), json!({ "object": id }));
}

/// Tensor `name` copied to an FP32 vector `binding`.
fn copy_vec(b: &mut Builder<'_>, binding: &str, name: &str, len: usize) -> Result<()> {
    let v = read_n(b, name, len)?;
    vector(b, binding, &v);
    Ok(())
}

/// Within each head of `heads * 64` rows (or values): rows `[0, 2, .., 62, 1, 3, .., 63]`.
fn pairs_to_halves(x: &[f32], rows: usize, k: usize, head_dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    let half = head_dim / 2;
    for r in 0..rows {
        let (h, d) = (r / head_dim, r % head_dim);
        let src = h * head_dim + if d < half { 2 * d } else { 2 * (d - half) + 1 };
        out[r * k..(r + 1) * k].copy_from_slice(&x[src * k..(src + 1) * k]);
    }
    out
}

/// A 2x2 stride-2 transposed convolution `[in, out, 2, 2]` as `[4 * out, in]`, rows `(dy, dx,
/// out)`, and its bias repeated per `(dy, dx)`.
fn deconv(w: &[f32], bias: &[f32], cin: usize, cout: usize) -> (Vec<f32>, Vec<f32>) {
    let mut m = vec![0f32; 4 * cout * cin];
    for ci in 0..cin {
        for co in 0..cout {
            for s in 0..4 {
                m[(s * cout + co) * cin + ci] = w[(ci * cout + co) * 4 + s];
            }
        }
    }
    (m, (0..4).flat_map(|_| bias.iter().copied()).collect())
}

/// A 3x3 convolution `[out, in, 3, 3]` as `[out, 9 * in]`, columns `(ky, kx, in)`.
fn conv3x3(w: &[f32], cin: usize, cout: usize) -> Vec<f32> {
    let mut m = vec![0f32; cout * 9 * cin];
    for co in 0..cout {
        for ci in 0..cin {
            for t in 0..9 {
                m[co * 9 * cin + t * cin + ci] = w[(co * cin + ci) * 9 + t];
            }
        }
    }
    m
}

/// `keep_bf16`: ViT matrices kept in bf16 under `--quant nvfp4`, comma-separated layer indices
/// (`0,31`) and/or matrix kinds (`qkv`, `out`, `fc1`, `fc2`, or `global` for the global-attention
/// layers).
pub fn import_sam3(
    ckpt: &Path,
    out: &Path,
    quant: Sam3Quant,
    keep_bf16: &str,
    progress: &mut dyn FnMut(&str),
) -> Result<ImportReport> {
    let st = SafeTensors::open(vec![ckpt.to_path_buf()])?;
    let mut b = Builder::new(&st);
    let t = |s: &str| format!("{TRUNK}{s}");
    let (hidden, patch, image) = (1024usize, 14usize, 1008usize);
    let (_, shape) = read(&b, &t("blocks.0.mlp.fc1.weight"))?;
    let inter = shape[0] as usize;
    let layers = (0..)
        .take_while(|i| b.has(&t(&format!("blocks.{i}.norm1.weight"))))
        .count();
    let heads = 16usize;
    let hd = hidden / heads;
    let global: Vec<usize> = vec![7, 15, 23, 31];
    if layers != 32 || inter != 4736 {
        return Err(Error::Unsupported(format!(
            "sam3: {layers} layers, intermediate {inter}"
        )));
    }
    let enc = if quant == Sam3Quant::Nvfp4 {
        Enc::Nvfp4
    } else {
        Enc::Bf16
    };
    let keep: Vec<&str> = keep_bf16
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .collect();
    let enc_of = |i: usize, kind: &str| {
        let hit = keep
            .iter()
            .any(|k| *k == kind || k.parse() == Ok(i) || (*k == "global" && global.contains(&i)));
        if hit {
            Enc::Bf16
        } else {
            enc
        }
    };

    // Patch embedding: conv [hidden, 3, 14, 14] -> [hidden, PATCH_K].
    let (pw, _) = read(&b, &t("patch_embed.proj.weight"))?;
    let pk = 3 * patch * patch;
    let mut pm = vec![0f32; hidden * PATCH_K];
    for r in 0..hidden {
        pm[r * PATCH_K..r * PATCH_K + pk].copy_from_slice(&pw[r * pk..(r + 1) * pk]);
    }
    matrix(
        &mut b,
        "vit.patch",
        &pm,
        hidden,
        PATCH_K,
        &[("vit/patch", 0, hidden as u64)],
        Enc::Bf16,
    )?;
    let (pos, pshape) = read(&b, &t("pos_embed"))?;
    if pshape != [1, 577, hidden as u64] {
        return Err(Error::Unsupported(format!("sam3 pos_embed {pshape:?}")));
    }
    vector(&mut b, "vit/pos", &pos[hidden..]);
    copy_vec(&mut b, "vit/ln_pre_weight", &t("ln_pre.weight"), hidden)?;
    copy_vec(&mut b, "vit/ln_pre_bias", &t("ln_pre.bias"), hidden)?;

    for i in 0..layers {
        progress(&format!("vit layer {i}"));
        let s = |n: &str| t(&format!("blocks.{i}.{n}"));
        let d = |n: &str| format!("vit/layers/{i}/{n}");
        let h = hidden;
        let qkv = read_n(&b, &s("attn.qkv.weight"), 3 * h * h)?;
        let qkvb = read_n(&b, &s("attn.qkv.bias"), 3 * h)?;
        let mut w = pairs_to_halves(&qkv[..h * h], h, h, hd);
        w.extend(pairs_to_halves(&qkv[h * h..2 * h * h], h, h, hd));
        w.extend_from_slice(&qkv[2 * h * h..]);
        let (bq, bk, bv) = (
            d("attention/query"),
            d("attention/key"),
            d("attention/value"),
        );
        matrix(
            &mut b,
            &format!("vit.{i}.qkv"),
            &w,
            3 * h,
            h,
            &[
                (&bq, 0, h as u64),
                (&bk, h as u64, h as u64),
                (&bv, 2 * h as u64, h as u64),
            ],
            enc_of(i, "qkv"),
        )?;
        vector(
            &mut b,
            &d("attention/query_bias"),
            &pairs_to_halves(&qkvb[..h], h, 1, hd),
        );
        vector(
            &mut b,
            &d("attention/key_bias"),
            &pairs_to_halves(&qkvb[h..2 * h], h, 1, hd),
        );
        vector(&mut b, &d("attention/value_bias"), &qkvb[2 * h..]);
        let o = read_n(&b, &s("attn.proj.weight"), h * h)?;
        matrix(
            &mut b,
            &format!("vit.{i}.out"),
            &o,
            h,
            h,
            &[(&d("attention/output"), 0, h as u64)],
            enc_of(i, "out"),
        )?;
        copy_vec(&mut b, &d("attention/output_bias"), &s("attn.proj.bias"), h)?;
        let f1 = read_n(&b, &s("mlp.fc1.weight"), inter * h)?;
        matrix(
            &mut b,
            &format!("vit.{i}.fc1"),
            &f1,
            inter,
            h,
            &[(&d("mlp/fc1"), 0, inter as u64)],
            enc_of(i, "fc1"),
        )?;
        copy_vec(&mut b, &d("mlp/fc1_bias"), &s("mlp.fc1.bias"), inter)?;
        let f2 = read_n(&b, &s("mlp.fc2.weight"), h * inter)?;
        matrix(
            &mut b,
            &format!("vit.{i}.fc2"),
            &f2,
            h,
            inter,
            &[(&d("mlp/fc2"), 0, h as u64)],
            enc_of(i, "fc2"),
        )?;
        copy_vec(&mut b, &d("mlp/fc2_bias"), &s("mlp.fc2.bias"), h)?;
        for n in ["norm1", "norm2"] {
            copy_vec(
                &mut b,
                &d(&format!("{n}_weight")),
                &s(&format!("{n}.weight")),
                h,
            )?;
            copy_vec(
                &mut b,
                &d(&format!("{n}_bias")),
                &s(&format!("{n}.bias")),
                h,
            )?;
        }
    }

    progress("neck");
    let fpn = 256usize;
    for (l, deconvs) in [
        (0usize, &["dconv_2x2_0", "dconv_2x2_1"][..]),
        (1, &["dconv_2x2"][..]),
        (2, &[][..]),
    ] {
        let n = |s: &str| format!("{NECK}{l}.{s}");
        let mut cin = hidden;
        for (j, name) in deconvs.iter().enumerate() {
            let cout = cin / 2;
            let w = read_n(&b, &n(&format!("{name}.weight")), cin * cout * 4)?;
            let bias = read_n(&b, &n(&format!("{name}.bias")), cout)?;
            let (m, bb) = deconv(&w, &bias, cin, cout);
            let binding = format!("neck/{l}/dconv{j}");
            matrix(
                &mut b,
                &format!("neck.{l}.dconv{j}"),
                &m,
                4 * cout,
                cin,
                &[(&binding, 0, 4 * cout as u64)],
                Enc::Bf16,
            )?;
            vector(&mut b, &format!("{binding}_bias"), &bb);
            cin = cout;
        }
        let w1 = read_n(&b, &n("conv_1x1.weight"), fpn * cin)?;
        matrix(
            &mut b,
            &format!("neck.{l}.conv1x1"),
            &w1,
            fpn,
            cin,
            &[(&format!("neck/{l}/conv1x1"), 0, fpn as u64)],
            Enc::Bf16,
        )?;
        copy_vec(
            &mut b,
            &format!("neck/{l}/conv1x1_bias"),
            &n("conv_1x1.bias"),
            fpn,
        )?;
        let w3 = read_n(&b, &n("conv_3x3.weight"), fpn * fpn * 9)?;
        let m3 = conv3x3(&w3, fpn, fpn);
        matrix(
            &mut b,
            &format!("neck.{l}.conv3x3"),
            &m3,
            fpn,
            9 * fpn,
            &[(&format!("neck/{l}/conv3x3"), 0, fpn as u64)],
            Enc::Bf16,
        )?;
        copy_vec(
            &mut b,
            &format!("neck/{l}/conv3x3_bias"),
            &n("conv_3x3.bias"),
            fpn,
        )?;
    }

    progress("decoder");
    // Every decoder / prompt tensor as FP32 under dec/<its native name> (matrices [n, k]; convs
    // flattened as [out, in] or rewritten below).
    let names: Vec<String> = st
        .names()
        .filter(|k| k.starts_with(DEC) || k.starts_with(PROMPT))
        .cloned()
        .collect();
    for name in &names {
        let short = name
            .strip_prefix(DEC)
            .map(|s| format!("dec/{s}"))
            .unwrap_or_else(|| format!("prompt/{}", &name[PROMPT.len()..]));
        let (v, shape) = read(&b, name)?;
        let is_deconv = short.starts_with("dec/output_upscaling.0.weight")
            || short.starts_with("dec/output_upscaling.3.weight");
        if is_deconv {
            let (cin, cout) = (shape[0] as usize, shape[1] as usize);
            let bias_name = name.replace(".weight", ".bias");
            let bias = read_n(&b, &bias_name, cout)?;
            let (m, bb) = deconv(&v, &bias, cin, cout);
            matrix(
                &mut b,
                &short.replace('/', "."),
                &m,
                4 * cout,
                cin,
                &[(&short, 0, 4 * cout as u64)],
                Enc::F32,
            )?;
            vector(&mut b, &format!("{short}_bias4"), &bb);
        } else if shape.len() >= 2
            && (shape.len() == 2 || shape[2..].iter().all(|&d| d == 1))
            && !short.starts_with("prompt/")
        {
            let (n, k) = (shape[0] as usize, v.len() / shape[0] as usize);
            matrix(
                &mut b,
                &short.replace('/', "."),
                &v,
                n,
                k,
                &[(&short, 0, n as u64)],
                Enc::F32,
            )?;
        } else {
            vector(&mut b, &short, &v);
        }
    }
    copy_vec(
        &mut b,
        "dec/no_mem_embed",
        "tracker.model.interactivity_no_mem_embed",
        fpn,
    )?;

    let config = json!({
        "image": image, "patch": patch, "window": 24, "global": global, "hidden": hidden, "heads": heads,
        "intermediate": inter, "layers": layers, "fpn": fpn, "patch_k": PATCH_K,
        "decoder": { "heads": 8, "layers": 2, "mlp": 2048, "downsample": 2, "mask_tokens": 4 },
    });
    let mut components = Map::new();
    components.insert("sam3".into(), json!({ "config": config }));
    let provenance = json!({
        "converter": "velox import-sam3",
        "checkpoint": ckpt.file_name().and_then(|n| n.to_str()).unwrap_or(""),
        "quant": format!("{quant:?}").to_lowercase(),
        "keep_bf16": keep_bf16,
    });
    let w = write_artifact(
        &st,
        b,
        components,
        json!({ "name": "sam3.1-interactive" }),
        provenance,
        out,
        progress,
    )?;
    Ok(ImportReport {
        formats: w.formats,
        objects: w.objects,
        bindings: w.bindings,
        uses: w.uses,
        payload_bytes: w.payload,
        mtp: false,
    })
}
