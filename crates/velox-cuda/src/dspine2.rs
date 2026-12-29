//! [`Backend::dspine2`](velox_core::Backend::dspine2) on the portable kernels
//! (kernels/portable_dspine2.cu, and the prefix read in kernels/portable_kv.cu).

use velox_core::backend::WeightView;
use velox_core::dspine2::{Dsp2Op, Rows};
use velox_core::kv::hadamard_norm;
use velox_core::{Error, Result, WeightFormat};

use crate::portable::kv_format_code;
use crate::{status, CudaBuffer};

extern "C" {
    fn velox_dspine2_conv2(
        x: *const f32,
        xld: i32,
        k: *const f32,
        kld: i32,
        off0: i32,
        off1: i32,
        base: *const f32,
        b0: i32,
        b1: i32,
        out: *mut f32,
        rows: i32,
        dim: i32,
    ) -> i32;
    fn velox_dspine2_head_prep(
        x: *const f32,
        xld: i32,
        xoff: i32,
        hstride: i32,
        w: *const f32,
        scale: *const f32,
        out: *mut f32,
        rows: i32,
        heads: i32,
        hd: i32,
        rot: i32,
        theta: f32,
        eps: f32,
        meta: *const f32,
    ) -> i32;
    fn velox_dspine2_build_sel(
        sel: *const f32,
        sel_len: i32,
        meta: *const f32,
        out: *mut f32,
        len: i32,
        rows: i32,
        local: i32,
    ) -> i32;
    fn velox_dspine2_prefix(
        q: *const f32,
        k: *const u8,
        v: *const u8,
        sel: *const f32,
        sel_len: i32,
        out: *mut f32,
        lse: *mut f32,
        part: *mut f32,
        splits: i32,
        tokens: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        format: i32,
        norm: f32,
    ) -> i32;
    fn velox_dspine2_qsa_combine(
        q: *const f32,
        kn: *const f32,
        v: *const f32,
        vld: i32,
        graw: *const f32,
        gld: i32,
        goff: i32,
        gstride: i32,
        o_pre: *const f32,
        lse_pre: *const f32,
        sink: *const f32,
        ao: *mut f32,
        rows: i32,
        heads: i32,
        kv_heads: i32,
        hd: i32,
        scale: f32,
    ) -> i32;
    fn velox_dspine2_gdn_conv(
        cur: *const f32,
        cld: i32,
        coff: i32,
        bnd: *const f32,
        bld: i32,
        boff: i32,
        w: *const f32,
        meta: *const f32,
        out: *mut f32,
        rows: i32,
        channels: i32,
        group: i32,
        l2: i32,
    ) -> i32;
    fn velox_dspine2_gdn_read(
        state: *const f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        ab: *const f32,
        a_neg: *const f32,
        dt_bias: *const f32,
        out: *mut f32,
        rows: i32,
        vheads: i32,
        kheads: i32,
        scale: f32,
    ) -> i32;
    fn velox_dspine2_rms_rows(
        x: *const f32,
        xld: i32,
        xoff: i32,
        w: *const f32,
        out: *mut f32,
        old: i32,
        ooff: i32,
        rows: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
    fn velox_dspine2_gather_dot(
        table: *const u8,
        format: i32,
        k: i32,
        scale_off: i64,
        ids: *const f32,
        ild: i32,
        x: *const f32,
        xld: i32,
        out: *mut f32,
        old: i32,
        ooff: i32,
        rows: i32,
        n: i32,
        masked: f32,
    ) -> i32;
    fn velox_dspine2_cand_topk(
        logits: *const f32,
        rows: i32,
        vocab: i32,
        tv: *mut f32,
        ti: *mut f32,
        cand: *mut f32,
        k: i32,
    ) -> i32;
    fn velox_dspine2_context_rows(
        taps: *const f32,
        probs: *const f32,
        base: *const f32,
        w: *const f32,
        out: *const *mut f32,
        in_rows: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
    fn velox_dspine2_entry_rows(
        e: *const f32,
        delta: *const f32,
        embed: *const f32,
        tail: *const f32,
        tld: i32,
        add: *const f32,
        w: *const f32,
        h: *mut f32,
        out: *mut f32,
        slots: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
    fn velox_dspine2_head_gate(
        x: *const f32,
        w: *const f32,
        gate: *const f32,
        gld: i32,
        goff: i32,
        out: *mut f32,
        rows: i32,
        heads: i32,
        hd: i32,
        eps: f32,
    ) -> i32;
    fn velox_dspine2_argmax_id(
        scores: *const f32,
        cand: *const f32,
        n: i32,
        out: *mut f32,
        ooff: i32,
        poff: i32,
    ) -> i32;
    fn velox_dspine2_conv_residual(
        x: *const f32,
        add0: *const f32,
        add1: *const f32,
        k: *const f32,
        kld: i32,
        off0: i32,
        off1: i32,
        base: *const f32,
        b0: i32,
        b1: i32,
        h: *mut f32,
        hadd: *const f32,
        w: *const f32,
        out: *mut f32,
        w2: *const f32,
        out2: *mut f32,
        rows2: i32,
        rows: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
    fn velox_dspine2_soft_tokens(
        logits: *const f32,
        n: i32,
        beta: f32,
        table: *const f32,
        first: *const f32,
        w: *const f32,
        out: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
    fn velox_dspine2_spine(q: *const f32, kv: *const f32, u: *mut f32, rows: i32) -> i32;
    fn velox_dspine2_write_norm(
        h: *mut f32,
        delta: *const f32,
        scale: f32,
        w: *const f32,
        out: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
    fn velox_dspine2_tail_prep(
        emb: *const u8,
        efmt: i32,
        escale: i64,
        meta: *const f32,
        tok: i32,
        hn: *const f32,
        w_h: *const f32,
        w_embed: *const f32,
        out: *mut f32,
        dim: i32,
        eps: f32,
    ) -> i32;
}

fn i(v: usize) -> i32 {
    i32::try_from(v).expect("dspine2: size fits i32")
}

fn opt(b: Option<&CudaBuffer>) -> *const f32 {
    b.map_or(std::ptr::null(), |b| b.as_ptr())
}

/// Requires `buf` to hold `need` f32 slots.
fn need(buf: &CudaBuffer, need: usize, what: &str) -> Result<()> {
    if buf.len() < need {
        return Err(Error::Shape(format!(
            "dspine2 {what}: {} slots, needs {need}",
            buf.len()
        )));
    }
    Ok(())
}

fn rows_at<'a>(r: &Rows<'a, CudaBuffer>) -> (*const f32, i32, i32) {
    (r.buf.as_ptr(), i(r.ld), i(r.off))
}

/// (base, format code, k, scale offset in bytes) of a table's rows.
/// A vocabulary table's (payload, format code, width, scale offset) for the DSpine2 kernels:
/// code 0 f32, 1 bf16, 2 `fp8_e4m3fn_row_bf16` (its bf16 row multipliers at the offset, in bytes).
pub fn table(t: &WeightView<'_, CudaBuffer>) -> Result<(*const u8, i32, i32, i64)> {
    let (code, scale_off) = match t.format {
        WeightFormat::F32 => (0, 0),
        WeightFormat::Bf16 => (1, 0),
        WeightFormat::Fp8RowBf16 => (2, ((t.parent_rows * t.k + 255) & !255) as i64),
        f => {
            return Err(Error::Unsupported(format!(
                "dspine2: a {f:?} vocabulary table"
            )))
        }
    };
    Ok((t.buf.as_ptr().cast(), code, i(t.k), scale_off))
}

pub fn run(op: Dsp2Op<'_, CudaBuffer>) -> Result<()> {
    // SAFETY (every call below): extents are checked where the shapes are not implied by the
    // caller's own buffers (velox-models' dspine2 sizes its workspace from the same constants).
    let (code, what) = match op {
        Dsp2Op::TailWalk { .. } => {
            return Err(Error::Unsupported(
                "dspine2 tail_walk: no portable kernel".into(),
            ))
        }
        Dsp2Op::ContextRows {
            taps,
            probs,
            base,
            w,
            out,
            in_rows,
            dim,
            eps,
        } => {
            for b in out.iter() {
                need(b, dim, "context_rows out")?;
            }
            let out = out.each_mut().map(|b| b.as_mut_ptr());
            let code = unsafe {
                velox_dspine2_context_rows(
                    taps.as_ptr(),
                    probs.as_ptr(),
                    base.as_ptr(),
                    w.as_ptr(),
                    out.as_ptr(),
                    i(in_rows),
                    i(dim),
                    eps,
                )
            };
            (code, "context_rows")
        }
        Dsp2Op::EntryRows {
            e,
            delta,
            embed,
            tail,
            tail_ld,
            add,
            w,
            h,
            out,
            slots,
            cols,
            eps,
        } => {
            need(h, (slots + 1) * cols, "entry_rows h")?;
            need(out, (slots + 1) * cols, "entry_rows out")?;
            let code = unsafe {
                velox_dspine2_entry_rows(
                    e.as_ptr(),
                    delta.as_ptr(),
                    embed.as_ptr(),
                    tail.as_ptr(),
                    i(tail_ld),
                    add.as_ptr(),
                    w.as_ptr(),
                    h.as_mut_ptr(),
                    out.as_mut_ptr(),
                    i(slots),
                    i(cols),
                    eps,
                )
            };
            (code, "entry_rows")
        }
        Dsp2Op::HeadGate {
            x,
            w,
            gate,
            out,
            rows,
            heads,
            hd,
            eps,
        } => {
            need(out, rows * heads * hd, "head_gate out")?;
            let (gp, gld, goff) = rows_at(&gate);
            let code = unsafe {
                velox_dspine2_head_gate(
                    x.as_ptr(),
                    w.as_ptr(),
                    gp,
                    gld,
                    goff,
                    out.as_mut_ptr(),
                    i(rows),
                    i(heads),
                    i(hd),
                    eps,
                )
            };
            (code, "head_gate")
        }
        Dsp2Op::Conv2 {
            x,
            k,
            k_ld,
            off0,
            off1,
            base,
            b0,
            b1,
            out,
            rows,
            dim,
        } => {
            need(out, rows * dim, "conv2 out")?;
            let (xp, xld, xoff) = rows_at(&x);
            let code = unsafe {
                velox_dspine2_conv2(
                    xp.add(xoff as usize),
                    xld,
                    k.as_ptr(),
                    i(k_ld),
                    i(off0),
                    i(off1),
                    base.as_ptr(),
                    i(b0),
                    i(b1),
                    out.as_mut_ptr(),
                    i(rows),
                    i(dim),
                )
            };
            (code, "conv2")
        }
        Dsp2Op::HeadPrep {
            x,
            stride,
            w,
            scale,
            out,
            rows,
            heads,
            hd,
            rot,
            theta,
            eps,
            meta,
        } => {
            need(out, rows * heads * hd, "head_prep out")?;
            let (xp, xld, xoff) = rows_at(&x);
            let code = unsafe {
                velox_dspine2_head_prep(
                    xp,
                    xld,
                    xoff,
                    i(stride),
                    w.as_ptr(),
                    opt(scale),
                    out.as_mut_ptr(),
                    i(rows),
                    i(heads),
                    i(hd),
                    i(rot),
                    theta,
                    eps,
                    meta.as_ptr(),
                )
            };
            (code, "head_prep")
        }
        Dsp2Op::BuildSel {
            sel,
            sel_len,
            meta,
            out,
            len,
            rows,
            local,
        } => {
            need(out, rows * len, "build_sel out")?;
            need(sel, sel_len, "build_sel sel")?;
            let code = unsafe {
                velox_dspine2_build_sel(
                    sel.as_ptr(),
                    i(sel_len),
                    meta.as_ptr(),
                    out.as_mut_ptr(),
                    i(len),
                    i(rows),
                    i(local),
                )
            };
            (code, "build_sel")
        }
        Dsp2Op::Prefix {
            q,
            k,
            v,
            sel,
            sel_len,
            out,
            lse,
            part,
            splits,
            rows,
            heads,
            kv_heads,
            hd,
            kv,
        } => {
            need(out, rows * heads * hd, "prefix out")?;
            need(lse, rows * heads, "prefix lse")?;
            need(part, rows * heads * splits * (hd + 2), "prefix part")?;
            need(sel, sel_len, "prefix sel")?;
            let code = unsafe {
                velox_dspine2_prefix(
                    q.as_ptr(),
                    k.as_ptr().cast(),
                    v.as_ptr().cast(),
                    sel.as_ptr(),
                    i(sel_len),
                    out.as_mut_ptr(),
                    lse.as_mut_ptr(),
                    part.as_mut_ptr(),
                    i(splits),
                    i(rows),
                    i(heads),
                    i(kv_heads),
                    i(hd),
                    1.0 / (hd as f32).sqrt(),
                    kv_format_code(kv),
                    hadamard_norm(hd),
                )
            };
            (code, "prefix")
        }
        Dsp2Op::QsaCombine {
            q,
            kn,
            v,
            gate,
            gate_stride,
            o_pre,
            lse_pre,
            sink,
            ao,
            rows,
            heads,
            kv_heads,
            hd,
            scale,
        } => {
            need(ao, rows * heads * hd, "qsa_combine ao")?;
            let (vp, vld, voff) = rows_at(&v);
            let (gp, gld, goff) = rows_at(&gate);
            let code = unsafe {
                velox_dspine2_qsa_combine(
                    q.as_ptr(),
                    kn.as_ptr(),
                    vp.add(voff as usize),
                    vld,
                    gp,
                    gld,
                    goff,
                    i(gate_stride),
                    o_pre.as_ptr(),
                    lse_pre.as_ptr(),
                    sink.as_ptr(),
                    ao.as_mut_ptr(),
                    i(rows),
                    i(heads),
                    i(kv_heads),
                    i(hd),
                    scale,
                )
            };
            (code, "qsa_combine")
        }
        Dsp2Op::GdnConv {
            cur,
            bnd,
            w,
            meta,
            out,
            rows,
            channels,
            group,
            l2,
        } => {
            need(out, rows * channels, "gdn_conv out")?;
            need(w, channels * 4, "gdn_conv w")?;
            let (cp, cld, coff) = rows_at(&cur);
            let (bp, bld, boff) = rows_at(&bnd);
            let code = unsafe {
                velox_dspine2_gdn_conv(
                    cp,
                    cld,
                    coff,
                    bp,
                    bld,
                    boff,
                    w.as_ptr(),
                    meta.as_ptr(),
                    out.as_mut_ptr(),
                    i(rows),
                    i(channels),
                    i(group),
                    i32::from(l2),
                )
            };
            (code, "gdn_conv")
        }
        Dsp2Op::GdnRead {
            state,
            q,
            k,
            v,
            ab,
            a_neg,
            dt_bias,
            out,
            rows,
            vheads,
            kheads,
            scale,
        } => {
            need(state, vheads * 128 * 128, "gdn_read state")?;
            need(out, rows * vheads * 128, "gdn_read out")?;
            if ab.is_some() && (k.is_none() || v.is_none() || a_neg.is_none() || dt_bias.is_none())
            {
                return Err(Error::Shape(
                    "dspine2 gdn_read: an advance needs k, v, a_neg, dt_bias".into(),
                ));
            }
            let code = unsafe {
                velox_dspine2_gdn_read(
                    state.as_ptr(),
                    q.as_ptr(),
                    opt(k),
                    opt(v),
                    opt(ab),
                    opt(a_neg),
                    opt(dt_bias),
                    out.as_mut_ptr(),
                    i(rows),
                    i(vheads),
                    i(kheads),
                    scale,
                )
            };
            (code, "gdn_read")
        }
        Dsp2Op::RmsRows {
            x,
            w,
            out,
            out_ld,
            out_off,
            rows,
            dim,
            eps,
        } => {
            need(out, (rows - 1) * out_ld + out_off + dim, "rms_rows out")?;
            let (xp, xld, xoff) = rows_at(&x);
            let code = unsafe {
                velox_dspine2_rms_rows(
                    xp,
                    xld,
                    xoff,
                    w.as_ptr(),
                    out.as_mut_ptr(),
                    i(out_ld),
                    i(out_off),
                    i(rows),
                    i(dim),
                    eps,
                )
            };
            (code, "rms_rows")
        }
        Dsp2Op::GatherDot {
            table: t,
            ids,
            x,
            out,
            out_ld,
            out_off,
            rows,
            n,
            masked,
        } => {
            need(out, (rows - 1) * out_ld + out_off + n, "gather_dot out")?;
            let (tp, fmt, k, so) = table(&t)?;
            let (ip, ild, ioff) = rows_at(&ids);
            let (xp, xld, xoff) = rows_at(&x);
            let code = unsafe {
                velox_dspine2_gather_dot(
                    tp,
                    fmt,
                    k,
                    so,
                    ip.add(ioff as usize),
                    ild,
                    xp.add(xoff as usize),
                    xld,
                    out.as_mut_ptr(),
                    i(out_ld),
                    i(out_off),
                    i(rows),
                    i(n),
                    masked,
                )
            };
            (code, "gather_dot")
        }
        Dsp2Op::CandTopk {
            logits,
            rows,
            vocab,
            tv,
            ti,
            cand,
            k,
        } => {
            let tiles = vocab.div_ceil(1024);
            need(tv, rows * tiles * 8, "cand_topk tv")?;
            need(ti, rows * tiles * 8, "cand_topk ti")?;
            need(cand, rows * k, "cand_topk cand")?;
            let code = unsafe {
                velox_dspine2_cand_topk(
                    logits.as_ptr(),
                    i(rows),
                    i(vocab),
                    tv.as_mut_ptr(),
                    ti.as_mut_ptr(),
                    cand.as_mut_ptr(),
                    i(k),
                )
            };
            (code, "cand_topk")
        }
        Dsp2Op::ArgmaxId {
            scores,
            cand,
            cand_off,
            n,
            out,
            out_off,
            p_off,
        } => {
            need(out, out_off + 1, "argmax_id out")?;
            if let Some(p) = p_off {
                need(out, p + 1, "argmax_id p")?;
            }
            need(cand, cand_off + n, "argmax_id cand")?;
            let code = unsafe {
                velox_dspine2_argmax_id(
                    scores.as_ptr(),
                    cand.as_ptr().add(cand_off),
                    i(n),
                    out.as_mut_ptr(),
                    i(out_off),
                    p_off.map_or(-1, i),
                )
            };
            (code, "argmax_id")
        }
        Dsp2Op::ConvResidual {
            x,
            x_add,
            k,
            k_ld,
            off0,
            off1,
            base,
            b0,
            b1,
            h,
            add,
            w,
            out,
            second,
            rows,
            dim,
            eps,
        } => {
            need(h, rows * dim, "conv_residual h")?;
            need(out, rows * dim, "conv_residual out")?;
            let (w2, out2, rows2) = match second {
                Some((w2, out2, n)) => {
                    need(out2, n * dim, "conv_residual out2")?;
                    (w2.as_ptr(), out2.as_mut_ptr(), n)
                }
                None => (std::ptr::null(), std::ptr::null_mut(), 0),
            };
            let code = unsafe {
                velox_dspine2_conv_residual(
                    x.as_ptr(),
                    opt(x_add[0]),
                    opt(x_add[1]),
                    k.as_ptr(),
                    i(k_ld),
                    i(off0),
                    i(off1),
                    base.as_ptr(),
                    i(b0),
                    i(b1),
                    h.as_mut_ptr(),
                    opt(add),
                    w.as_ptr(),
                    out.as_mut_ptr(),
                    w2,
                    out2,
                    i(rows2),
                    i(rows),
                    i(dim),
                    eps,
                )
            };
            (code, "conv_residual")
        }
        Dsp2Op::SoftTokens {
            logits,
            n,
            beta,
            table,
            first,
            w,
            out,
            rows,
            dim,
            eps,
        } => {
            need(logits, (rows - 1) * n, "soft_tokens logits")?;
            need(table, n * dim / 2, "soft_tokens table")?;
            need(out, rows * dim, "soft_tokens out")?;
            let code = unsafe {
                velox_dspine2_soft_tokens(
                    logits.as_ptr(),
                    i(n),
                    beta,
                    table.as_ptr(),
                    first.as_ptr(),
                    w.as_ptr(),
                    out.as_mut_ptr(),
                    i(rows),
                    i(dim),
                    eps,
                )
            };
            (code, "soft_tokens")
        }
        Dsp2Op::Spine { q, kv, u, rows } => {
            need(q, rows * 512, "spine q")?;
            need(kv, rows * 1024, "spine kv")?;
            need(u, rows * 512, "spine u")?;
            let code = unsafe {
                velox_dspine2_spine(q.as_ptr(), kv.as_ptr(), u.as_mut_ptr(), i(rows))
            };
            (code, "spine")
        }
        Dsp2Op::WriteNorm {
            h,
            delta,
            scale,
            w,
            out,
            rows,
            cols,
            eps,
        } => {
            need(h, rows * cols, "write_norm h")?;
            need(out, rows * cols, "write_norm out")?;
            let code = unsafe {
                velox_dspine2_write_norm(
                    h.as_mut_ptr(),
                    delta.as_ptr(),
                    scale,
                    w.as_ptr(),
                    out.as_mut_ptr(),
                    i(rows),
                    i(cols),
                    eps,
                )
            };
            (code, "write_norm")
        }
        Dsp2Op::TailPrep {
            embed,
            meta,
            tok,
            hn,
            w_h,
            w_embed,
            out,
            dim,
            eps,
        } => {
            need(out, 2 * dim, "tail_prep out")?;
            need(meta, tok + 1, "tail_prep meta")?;
            need(hn.buf, hn.off + dim, "tail_prep hn")?;
            if embed.k != dim {
                return Err(Error::Shape("dspine2 tail_prep: table width".into()));
            }
            let (ep, ef, _, es) = table(&embed)?;
            let code = unsafe {
                velox_dspine2_tail_prep(
                    ep,
                    ef,
                    es,
                    meta.as_ptr(),
                    i(tok),
                    hn.buf.as_ptr().add(hn.off),
                    w_h.as_ptr(),
                    w_embed.as_ptr(),
                    out.as_mut_ptr(),
                    i(dim),
                    eps,
                )
            };
            (code, "tail_prep")
        }
    };
    status(code, &format!("dspine2 {what}"))
}

/// The op's name for `VELOX_GPU_TIMING`.
pub fn name(op: &Dsp2Op<'_, CudaBuffer>) -> &'static str {
    match op {
        Dsp2Op::TailWalk { .. } => "dspine2 tail_walk",
        Dsp2Op::Conv2 { .. } => "dspine2 conv2",
        Dsp2Op::HeadPrep { .. } => "dspine2 head_prep",
        Dsp2Op::BuildSel { .. } => "dspine2 build_sel",
        Dsp2Op::Prefix { .. } => "dspine2 prefix",
        Dsp2Op::QsaCombine { .. } => "dspine2 qsa_combine",
        Dsp2Op::GdnConv { .. } => "dspine2 gdn_conv",
        Dsp2Op::GdnRead { .. } => "dspine2 gdn_read",
        Dsp2Op::RmsRows { .. } => "dspine2 rms_rows",
        Dsp2Op::GatherDot { .. } => "dspine2 gather_dot",
        Dsp2Op::SoftTokens { .. } => "dspine2 soft_tokens",
        Dsp2Op::Spine { .. } => "dspine2 spine",
        Dsp2Op::CandTopk { .. } => "dspine2 cand_topk",
        Dsp2Op::ArgmaxId { .. } => "dspine2 argmax_id",
        Dsp2Op::TailPrep { .. } => "dspine2 tail_prep",
        Dsp2Op::ConvResidual { .. } => "dspine2 conv_residual",
        Dsp2Op::WriteNorm { .. } => "dspine2 write_norm",
        Dsp2Op::ContextRows { .. } => "dspine2 context_rows",
        Dsp2Op::EntryRows { .. } => "dspine2 entry_rows",
        Dsp2Op::HeadGate { .. } => "dspine2 head_gate",
    }
}
