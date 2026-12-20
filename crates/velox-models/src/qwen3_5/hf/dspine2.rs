//! A DSpine2 drafter checkpoint (`tencent/Qwen4-35B-A3B-DSpine2-b8`) as a standalone `.vi`
//! holding only the `dspine2` component, served next to its Qwen4 target
//! (`serve --draft-artifact <.vi>`). The drafter has no embedding or head of its own: it reads the
//! target's.
//!
//! Matrices are stored as the step consumes them (`dspine2/...`): projections that read the same
//! input stacked, gates and scales folded in (`mtp_slot0.gate`, `ctx_inject_gate`, the bridge's
//! read / steer scales), `slot_init.up` transposed per slot. NVFP4 where the shape allows unless
//! `quant` is false (the cluster routers and the GDN a / b projections always stay BF16). Small
//! tensors are fp32 vectors, with `1 + w` norms, `-exp(A_log)`, the layer-fusion softmax, the
//! rec-gate sigmoids and the bridge temperatures computed here. The bridge's token tables are fp32
//! ids (`core_ids`; `clusters` with -1 where `cluster_is_novel` is false).

use std::path::Path;

use serde_json::{json, Map};
use velox_core::{Error, Result};

use super::{read_json, write_artifact, Builder, ImportReport, SafeTensors};

pub const H: usize = 2048;
pub const LAYERS: usize = 5;
pub const HOPS: usize = 4;
/// Draft layers with a GDN reader, and whether it advances the state in-block.
pub const GDN_INBLOCK: [Option<bool>; LAYERS] = [None, None, Some(false), Some(true), Some(true)];

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn import_dspine2(
    dir: &Path,
    out: &Path,
    quant: bool,
    progress: &mut dyn FnMut(&str),
) -> Result<ImportReport> {
    let v = read_json(&dir.join("config.json"))?;
    let dc = &v["dspine2_config"];
    if dc.is_null() || v["hidden_size"].as_u64() != Some(H as u64) {
        return Err(Error::Config(format!(
            "{}: not a Qwen4 DSpine2 drafter (hidden {H})",
            dir.display()
        )));
    }
    let st = SafeTensors::open_dir(dir)?;
    let f = |name: &str| -> Result<Vec<f32>> { Ok(st.read_f32(name)?.0) };
    let shape = |name: &str| -> Result<Vec<u64>> {
        Ok(st
            .tensor(name)
            .ok_or_else(|| Error::Config(format!("dspine2 checkpoint has no {name}")))?
            .shape
            .clone())
    };
    let mut b = Builder::new(&st);
    let q = quant;
    let p = |s: &str| format!("dspine2/{s}");
    // A checkpoint matrix as is (shape from the checkpoint).
    let mat = |b: &mut Builder<'_>, binding: &str, src: &str, qq: bool| -> Result<()> {
        let s = shape(src)?;
        let (n, k) = (s[0] as usize, s[1..].iter().product::<u64>() as usize);
        b.matrix_f32(binding, n, k, &f(src)?, qq)
    };
    // Checkpoint matrices stacked by rows.
    let stack = |b: &mut Builder<'_>, binding: &str, srcs: &[String], qq: bool| -> Result<()> {
        let mut x = Vec::new();
        let mut n = 0;
        let mut k = 0;
        for s in srcs {
            let sh = shape(s)?;
            n += sh[0] as usize;
            k = sh[1] as usize;
            x.extend(f(s)?);
        }
        b.matrix_f32(binding, n, k, &x, qq)
    };
    // A matrix with row r scaled by `scale[r]`.
    let scaled =
        |b: &mut Builder<'_>, binding: &str, src: &str, scale: &[f32], qq: bool| -> Result<()> {
            let s = shape(src)?;
            let (n, k) = (s[0] as usize, s[1] as usize);
            let mut x = f(src)?;
            for (r, row) in x.chunks_mut(k).enumerate() {
                let c = scale[if scale.len() == 1 { 0 } else { r }];
                row.iter_mut().for_each(|v| *v *= c);
            }
            b.matrix_f32(binding, n, k, &x, qq)
        };
    let one_plus =
        |name: &str| -> Result<Vec<f32>> { Ok(f(name)?.iter().map(|v| 1.0 + v).collect()) };

    progress("entry");
    let mut aux_norm = Vec::new();
    for i in 0..5 {
        aux_norm.extend(f(&format!("aux_fusion.norms.{i}.weight"))?);
    }
    b.vector_f32(&p("aux_norm"), &aux_norm);
    mat(&mut b, &p("aux_down"), "aux_fusion.down.weight", q)?;
    mat(&mut b, &p("aux_up"), "aux_fusion.up.weight", q)?;
    b.vector_f32(&p("mtp_enorm"), &f("mtp_slot0.enorm.weight")?);
    b.vector_f32(&p("mtp_hnorm"), &f("mtp_slot0.hnorm.weight")?);
    scaled(
        &mut b,
        &p("mtp_eh"),
        "mtp_slot0.eh_proj.weight",
        &f("mtp_slot0.gate")?,
        q,
    )?;
    b.vector_f32(&p("slot_enorm"), &f("slot_init.enorm.weight")?);
    b.vector_f32(&p("slot_hnorm"), &f("slot_init.hnorm.weight")?);
    mat(&mut b, &p("slot_down"), "slot_init.down.weight", q)?;
    {
        // [6, 512, H] -> per slot [H, 512], stacked.
        let up = f("slot_init.up")?;
        let r = 512;
        let mut t = vec![0f32; 6 * H * r];
        for j in 0..6 {
            for i in 0..r {
                for d in 0..H {
                    t[(j * H + d) * r + i] = up[(j * r + i) * H + d];
                }
            }
        }
        b.matrix_f32(&p("slot_up"), 6 * H, r, &t, q)?;
    }
    b.vector_f32(&p("slot_embed"), &f("slot_init.slot_embed")?);
    mat(&mut b, &p("context_proj"), "context_proj.weight", q)?;
    b.vector_f32(&p("context_norm"), &f("context_norm.weight")?);
    {
        let w = f("layer_fusion_weights")?;
        let mut probs = Vec::with_capacity(30);
        for row in w.chunks(6) {
            let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = row.iter().map(|v| (v - m).exp()).collect();
            let s: f32 = e.iter().sum();
            probs.extend(e.iter().map(|v| v / s));
        }
        b.vector_f32(&p("fusion_probs"), &probs);
    }

    for li in 0..LAYERS {
        progress(&format!("layer {li}"));
        let l = |s: &str| format!("layers.{li}.{s}");
        let o = |s: &str| p(&format!("layers/{li}/{s}"));
        scaled(
            &mut b,
            &o("ctx_inject"),
            &l("ctx_inject_proj.weight"),
            &f(&l("ctx_inject_gate"))?,
            q,
        )?;
        b.vector_f32(&o("input_norm"), &f(&l("input_layernorm.weight"))?);
        b.vector_f32(&o("post_norm"), &f(&l("post_attention_layernorm.weight"))?);
        b.vector_f32(&o("attn_base"), &f(&l("attn_conv.base_kernel"))?);
        b.vector_f32(&o("mlp_base"), &f(&l("mlp_conv.base_kernel"))?);
        mat(
            &mut b,
            &o("attn_cp"),
            &l("attn_conv.kernel_projection.weight"),
            q,
        )?;
        mat(
            &mut b,
            &o("mlp_cp"),
            &l("mlp_conv.kernel_projection.weight"),
            q,
        )?;
        let r = |s: &str| l(&format!("qsa_reader.{s}"));
        mat(&mut b, &o("q"), &r("q_proj.weight"), q)?;
        stack(
            &mut b,
            &o("kv"),
            &[r("k_proj.weight"), r("v_proj.weight")],
            q,
        )?;
        mat(&mut b, &o("o"), &r("o_proj.weight"), q)?;
        b.vector_f32(&o("q_norm"), &one_plus(&r("q_norm.weight"))?);
        b.vector_f32(&o("k_norm"), &one_plus(&r("k_norm.weight"))?);
        b.vector_f32(&o("q_scale"), &one_plus(&r("q_scale"))?);
        b.vector_f32(&o("sink"), &f(&r("sink_logits"))?);
        mat(&mut b, &o("o_adapt_down"), &r("o_adapt_down.weight"), q)?;
        mat(&mut b, &o("o_adapt_up"), &r("o_adapt_up.weight"), q)?;
        stack(
            &mut b,
            &o("gate_up"),
            &[l("mlp.gate_proj.weight"), l("mlp.up_proj.weight")],
            q,
        )?;
        mat(&mut b, &o("down"), &l("mlp.down_proj.weight"), q)?;
        if let Some(inblock) = GDN_INBLOCK[li] {
            let g = |s: &str| l(&format!("gdn_reader.{s}"));
            let c = |s: &str| l(&format!("clsm_gate.{s}"));
            mat(&mut b, &o("gdn_q"), &g("q_proj.weight"), q)?;
            if inblock {
                stack(
                    &mut b,
                    &o("gdn_zkv"),
                    &[g("in_proj_z.weight"), g("kv_proj.weight")],
                    q,
                )?;
                stack(
                    &mut b,
                    &o("gdn_ab"),
                    &[g("in_proj_a.weight"), g("in_proj_b.weight")],
                    false,
                )?;
                // [k 2048 | v 4096 channels, 4 taps]
                let ckv = f(&g("conv_kv_weight"))?;
                b.vector_f32(&o("gdn_conv_k"), &ckv[..H * 4]);
                b.vector_f32(&o("gdn_conv_v"), &ckv[H * 4..]);
                b.vector_f32(&o("gdn_dt_bias"), &f(&g("dt_bias"))?);
                let a: Vec<f32> = f(&g("A_log"))?.iter().map(|v| -v.exp()).collect();
                b.vector_f32(&o("gdn_a_neg"), &a);
            } else {
                mat(&mut b, &o("gdn_zkv"), &g("in_proj_z.weight"), q)?;
            }
            b.vector_f32(&o("gdn_conv_q"), &f(&g("conv_q_weight"))?);
            b.vector_f32(&o("gdn_norm"), &f(&g("norm.weight"))?);
            mat(&mut b, &o("gdn_out"), &g("out_proj.weight"), q)?;
            b.vector_f32(&o("clsm_base"), &f(&c("base_scale"))?);
            mat(&mut b, &o("clsm_h_down"), &c("h_down.weight"), q)?;
            mat(&mut b, &o("clsm_s_down"), &c("s_down.weight"), false)?;
            b.vector_f32(&o("clsm_s_bias"), &f(&c("s_down.bias"))?);
            mat(&mut b, &o("clsm_up"), &c("gate_up.weight"), q)?;
        }
    }
    b.vector_f32(&p("final_norm"), &f("norm.weight")?);

    progress("bridge");
    let br = |s: &str| format!("bridge.{s}");
    let res = f(&br("read_res_scales"))?;
    let steer = f(&br("steer_scales"))?;
    let inv_t = f(&br("raw_inv_temp"))?;
    let wsc = f(&br("write_scales"))?;
    let gate_b = f(&br("gate_biases"))?;
    let rec_b = f(&br("rec_gate_biases"))?;
    let mut scalars = Vec::new();
    scalars.extend(inv_t.iter().map(|&t| 0.5 + 11.5 * sigmoid(t)));
    scalars.extend(wsc.iter().cloned());
    b.vector_f32(&p("bridge/scalars"), &scalars);
    for hop in 0..HOPS {
        let o = |s: &str| p(&format!("bridge/{hop}/{s}"));
        b.vector_f32(
            &o("read_norm"),
            &f(&br(&format!("read_norms.{hop}.weight")))?,
        );
        stack(
            &mut b,
            &o("read_gate_down"),
            &[
                br(&format!("read_gate.{hop}.weight")),
                br(&format!("read_down.{hop}.weight")),
            ],
            q,
        )?;
        scaled(
            &mut b,
            &o("read_up"),
            &br(&format!("read_up.{hop}.weight")),
            &[res[hop]],
            q,
        )?;
        mat(
            &mut b,
            &o("router"),
            &br(&format!("cluster_routers.{hop}.weight")),
            false,
        )?;
        b.vector_f32(&o("emb_norm"), &f(&br(&format!("emb_norms.{hop}.weight")))?);
        b.vector_f32(
            &o("state_norm"),
            &f(&br(&format!("state_norms.{hop}.weight")))?,
        );
        stack(
            &mut b,
            &o("hn"),
            &[
                br("pfx_q.weight"),
                br("gate_q.weight"),
                br(&format!("ctx_mods.{hop}.weight")),
            ],
            q,
        )?;
        stack(
            &mut b,
            &o("en"),
            &[
                br("pfx_k.weight"),
                br("pfx_v.weight"),
                br("adj_v.weight"),
                br("gate_e.weight"),
                br(&format!("steer_e_projs.{hop}.weight")),
            ],
            q,
        )?;
        b.vector_f32(&o("gate_bias"), &gate_b[hop * 512..(hop + 1) * 512]);
        let rb = hop.saturating_sub(1);
        let rec: Vec<f32> = rec_b[rb * 512..(rb + 1) * 512]
            .iter()
            .map(|&x| sigmoid(x))
            .collect();
        b.vector_f32(&o("rec_gate"), &rec);
        mat(
            &mut b,
            &o("write"),
            &br(&format!("write_projs.{hop}.weight")),
            q,
        )?;
        scaled(
            &mut b,
            &o("steer_out"),
            &br(&format!("steer_out_projs.{hop}.weight")),
            &[steer[hop]],
            q,
        )?;
    }
    {
        let (raw, dt, _) = st.read_raw(&br("core_ids"))?;
        if dt != "I64" {
            return Err(Error::Config(format!("bridge.core_ids: dtype {dt}")));
        }
        let ids: Vec<f32> = raw
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes")) as f32)
            .collect();
        b.vector_f32(&p("bridge/core_ids"), &ids);
        let (raw, dt, sh) = st.read_raw(&br("cluster_token_ids"))?;
        let (nov, ndt, _) = st.read_raw(&br("cluster_is_novel"))?;
        if dt != "I32" || ndt != "BOOL" || sh != [1024, 256] {
            return Err(Error::Config(
                "bridge cluster tables: dtype or shape".into(),
            ));
        }
        let table: Vec<f32> = raw
            .chunks_exact(4)
            .zip(&nov)
            .map(|(c, &n)| {
                let id = i32::from_le_bytes(c.try_into().expect("4 bytes"));
                if n != 0 && id >= 0 {
                    id as f32
                } else {
                    -1.0
                }
            })
            .collect();
        b.vector_f32(&p("bridge/clusters"), &table);
    }
    b.vector_f32(&p("bridge/innov_norm"), &f(&br("innov_norm.weight"))?);
    b.vector_f32(&p("bridge/spine_norm"), &f(&br("spine_norm.weight"))?);
    mat(&mut b, &p("bridge/innov_down"), &br("innov_down.weight"), q)?;
    mat(&mut b, &p("bridge/innov_up"), &br("innov_up.weight"), q)?;

    progress("tail");
    let t = |s: &str| format!("tail_corrector.{s}");
    b.vector_f32(&p("tail/h_norm"), &f(&t("h_norm.weight"))?);
    b.vector_f32(&p("tail/embed_norm"), &f(&t("embed_norm.weight"))?);
    b.vector_f32(&p("tail/lm_norm"), &f(&t("lm_norm.weight"))?);
    b.vector_f32(&p("tail/pfx_norm"), &f(&t("pfx_norm.weight"))?);
    stack(
        &mut b,
        &p("tail/gate_up"),
        &[t("gate_proj.weight"), t("up_proj.weight")],
        q,
    )?;
    mat(&mut b, &p("tail/down"), &t("down_proj.weight"), q)?;
    stack(
        &mut b,
        &p("tail/qkv"),
        &[t("pfx_q.weight"), t("pfx_k.weight"), t("pfx_v.weight")],
        q,
    )?;
    mat(&mut b, &p("tail/o"), &t("pfx_o.weight"), q)?;

    let name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_string();
    let mut components = Map::new();
    components.insert("dspine2".into(), json!({ "config": v }));
    let provenance = json!({
        "converter": "velox import-dspine2",
        "hf": { "dir": name, "architectures": v.get("architectures") },
        "nvfp4": quant,
    });
    let w = write_artifact(
        &st,
        b,
        components,
        json!({ "name": name }),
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
