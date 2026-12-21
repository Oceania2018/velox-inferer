//! [`Backend::dspine2`](velox_core::Backend::dspine2) on the portable kernels
//! (kernels/portable_dspine2.cu, and the prefix read in kernels/portable_kv.cu).

use velox_core::backend::WeightView;
use velox_core::dspine2::{Dsp2Op, Ew, Rows};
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
        stats: *mut f32,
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
    fn velox_dspine2_ew(
        mode: i32,
        x: *mut f32,
        y: *const f32,
        z: *const f32,
        bias: *const f32,
        out: *mut f32,
        alpha: f32,
        n: i64,
        cols: i32,
        off: i32,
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
    fn velox_dspine2_rms_write(
        h: *mut f32,
        delta: *const f32,
        scale: f32,
        add: *const f32,
        rows: i32,
        cols: i32,
    ) -> i32;
    fn velox_dspine2_slot_init(
        e: *const f32,
        embed: *const f32,
        tail: *const f32,
        tld: i32,
        h: *mut f32,
        slots: i32,
        cols: i32,
    ) -> i32;
    fn velox_dspine2_mix_rows(
        taps: *const f32,
        probs: *const f32,
        base: *const f32,
        out: *mut f32,
        out_rows: i32,
        in_rows: i32,
        cols: i32,
    ) -> i32;
    fn velox_dspine2_top2(
        logits: *const f32,
        rows: i32,
        clusters: i32,
        table: *const f32,
        cap: i32,
        out: *mut f32,
        old: i32,
        ooff: i32,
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
    fn velox_dspine2_softmax(x: *mut f32, rows: i32, cols: i32, beta: f32) -> i32;
    fn velox_dspine2_gather_axpy(
        table: *const u8,
        format: i32,
        k: i32,
        scale_off: i64,
        ids: *const f32,
        ild: i32,
        p: *const f32,
        pld: i32,
        out: *mut f32,
        rows: i32,
        n: i32,
        min_p: f32,
    ) -> i32;
    fn velox_dspine2_spine(
        hn: *const f32,
        en: *const f32,
        gate_bias: *const f32,
        rec_g: *const f32,
        u_prev: *const f32,
        u: *mut f32,
        u_mod: *mut f32,
        steer_in: *mut f32,
        rows: i32,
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
    fn velox_dspine2_tail_prep(
        emb: *const u8,
        efmt: i32,
        escale: i64,
        head: *const u8,
        hfmt: i32,
        hscale: i64,
        meta: *const f32,
        tok: i32,
        e_in: *const f32,
        u: *const f32,
        w_embed: *const f32,
        w_lm: *const f32,
        w_innov: *const f32,
        w_spine: *const f32,
        tcat: *mut f32,
        innov: *mut f32,
        dim: i32,
        spine: i32,
        eps: f32,
    ) -> i32;
    fn velox_dspine2_add_rms(
        acc: *mut f32,
        base: *const f32,
        bld: i32,
        boff: i32,
        x: *const f32,
        w: *const f32,
        out: *mut f32,
        old: i32,
        ooff: i32,
        rows: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
    fn velox_dspine2_tail_attn(
        q: *const f32,
        kb: *mut f32,
        vb: *mut f32,
        out: *mut f32,
        step: i32,
        heads: i32,
    ) -> i32;
    fn velox_dspine2_argmax_id(
        scores: *const f32,
        cand: *const f32,
        n: i32,
        out: *mut f32,
        ooff: i32,
        poff: i32,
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
            need(sel, rows * sel_len, "prefix sel")?;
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
            stats,
            rows,
            heads,
            kv_heads,
            hd,
            scale,
        } => {
            need(ao, rows * heads * hd, "qsa_combine ao")?;
            need(stats, rows * 2 * heads, "qsa_combine stats")?;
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
                    stats.as_mut_ptr(),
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
        Dsp2Op::Ew {
            op,
            x,
            y,
            z,
            bias,
            alpha,
            n,
            cols,
            off,
        } => {
            need(x, n, "ew x")?;
            let mode = match op {
                Ew::SiluAdd => 0,
                Ew::GateMix => 1,
                Ew::Axpy => 2,
                Ew::AddRow => 3,
            };
            if op == Ew::GateMix && (z.is_none() || bias.is_none()) {
                return Err(Error::Shape("dspine2 ew: missing operand".into()));
            }
            let code = unsafe {
                velox_dspine2_ew(
                    mode,
                    x.as_mut_ptr(),
                    y.as_ptr(),
                    opt(z),
                    opt(bias),
                    std::ptr::null_mut(),
                    alpha,
                    n as i64,
                    i(cols),
                    i(off),
                )
            };
            (code, "ew")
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
        Dsp2Op::RmsWrite {
            h,
            delta,
            scale,
            add,
            rows,
            cols,
        } => {
            need(h, rows * cols, "rms_write h")?;
            let code = unsafe {
                velox_dspine2_rms_write(
                    h.as_mut_ptr(),
                    delta.as_ptr(),
                    scale,
                    opt(add),
                    i(rows),
                    i(cols),
                )
            };
            (code, "rms_write")
        }
        Dsp2Op::SlotInit {
            e,
            embed,
            tail,
            tail_ld,
            h,
            slots,
            cols,
        } => {
            need(h, (slots + 1) * cols, "slot_init h")?;
            let code = unsafe {
                velox_dspine2_slot_init(
                    e.as_ptr(),
                    embed.as_ptr(),
                    tail.as_ptr(),
                    i(tail_ld),
                    h.as_mut_ptr(),
                    i(slots),
                    i(cols),
                )
            };
            (code, "slot_init")
        }
        Dsp2Op::MixRows {
            taps,
            probs,
            base,
            out,
            out_rows,
            in_rows,
            cols,
        } => {
            need(out, out_rows * cols, "mix_rows out")?;
            let code = unsafe {
                velox_dspine2_mix_rows(
                    taps.as_ptr(),
                    probs.as_ptr(),
                    base.as_ptr(),
                    out.as_mut_ptr(),
                    i(out_rows),
                    i(in_rows),
                    i(cols),
                )
            };
            (code, "mix_rows")
        }
        Dsp2Op::Top2 {
            logits,
            rows,
            clusters,
            table,
            cap,
            out,
            out_ld,
            out_off,
        } => {
            need(out, (rows - 1) * out_ld + out_off + 2 * cap, "top2 out")?;
            let code = unsafe {
                velox_dspine2_top2(
                    logits.as_ptr(),
                    i(rows),
                    i(clusters),
                    table.as_ptr(),
                    i(cap),
                    out.as_mut_ptr(),
                    i(out_ld),
                    i(out_off),
                )
            };
            (code, "top2")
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
        Dsp2Op::Softmax {
            x,
            rows,
            cols,
            beta,
        } => {
            need(x, rows * cols, "softmax x")?;
            let code = unsafe { velox_dspine2_softmax(x.as_mut_ptr(), i(rows), i(cols), beta) };
            (code, "softmax")
        }
        Dsp2Op::GatherAxpy {
            table: t,
            ids,
            p,
            out,
            rows,
            n,
            min_p,
        } => {
            let (tp, fmt, k, so) = table(&t)?;
            need(out, rows * k as usize, "gather_axpy out")?;
            let (ip, ild, ioff) = rows_at(&ids);
            let (pp, pld, poff) = rows_at(&p);
            let code = unsafe {
                velox_dspine2_gather_axpy(
                    tp,
                    fmt,
                    k,
                    so,
                    ip.add(ioff as usize),
                    ild,
                    pp.add(poff as usize),
                    pld,
                    out.as_mut_ptr(),
                    i(rows),
                    i(n),
                    min_p,
                )
            };
            (code, "gather_axpy")
        }
        Dsp2Op::Spine {
            hn,
            en,
            gate_bias,
            rec_g,
            u,
            u_mod,
            steer_in,
            rows,
        } => {
            need(u, rows * 512, "spine u")?;
            need(steer_in, rows * 1024, "spine steer_in")?;
            let up = u.as_mut_ptr();
            let code = unsafe {
                velox_dspine2_spine(
                    hn.as_ptr(),
                    en.as_ptr(),
                    gate_bias.as_ptr(),
                    opt(rec_g),
                    up,
                    up,
                    u_mod.as_mut_ptr(),
                    steer_in.as_mut_ptr(),
                    i(rows),
                )
            };
            (code, "spine")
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
        Dsp2Op::TailAttn {
            q,
            kb,
            vb,
            out,
            step,
            heads,
        } => {
            need(out, heads * 128, "tail_attn out")?;
            need(kb, (step + 1) * heads * 128, "tail_attn kb")?;
            need(vb, (step + 1) * heads * 128, "tail_attn vb")?;
            need(q, 3 * heads * 128, "tail_attn qkv")?;
            let code = unsafe {
                velox_dspine2_tail_attn(
                    q.as_ptr(),
                    kb.as_mut_ptr(),
                    vb.as_mut_ptr(),
                    out.as_mut_ptr(),
                    i(step),
                    i(heads),
                )
            };
            (code, "tail_attn")
        }
        Dsp2Op::TailPrep {
            embed,
            head,
            meta,
            tok,
            e_in,
            u,
            w_embed,
            w_lm,
            w_innov,
            w_spine,
            tcat,
            innov,
            dim,
            spine,
            eps,
        } => {
            need(tcat, 3 * dim, "tail_prep tcat")?;
            need(innov, dim + spine, "tail_prep innov")?;
            need(meta, tok + 1, "tail_prep meta")?;
            if embed.k != dim || head.k != dim {
                return Err(Error::Shape("dspine2 tail_prep: table width".into()));
            }
            let (ep, ef, _, es) = table(&embed)?;
            let (hp, hf, _, hs) = table(&head)?;
            let (xp, _, xoff) = rows_at(&e_in);
            let (up, _, uoff) = rows_at(&u);
            let code = unsafe {
                velox_dspine2_tail_prep(
                    ep,
                    ef,
                    es,
                    hp,
                    hf,
                    hs,
                    meta.as_ptr(),
                    i(tok),
                    xp.add(xoff as usize),
                    up.add(uoff as usize),
                    w_embed.as_ptr(),
                    w_lm.as_ptr(),
                    w_innov.as_ptr(),
                    w_spine.as_ptr(),
                    tcat.as_mut_ptr(),
                    innov.as_mut_ptr(),
                    i(dim),
                    i(spine),
                    eps,
                )
            };
            (code, "tail_prep")
        }
        Dsp2Op::AddRms {
            acc,
            base,
            x,
            w,
            out,
            out_ld,
            out_off,
            rows,
            dim,
            eps,
        } => {
            need(acc, rows * dim, "add_rms acc")?;
            need(x, rows * dim, "add_rms x")?;
            need(out, (rows - 1) * out_ld + out_off + dim, "add_rms out")?;
            let (bp, bld, boff) = base.as_ref().map_or((std::ptr::null(), 0, 0), rows_at);
            let code = unsafe {
                velox_dspine2_add_rms(
                    acc.as_mut_ptr(),
                    bp,
                    bld,
                    boff,
                    x.as_ptr(),
                    w.as_ptr(),
                    out.as_mut_ptr(),
                    i(out_ld),
                    i(out_off),
                    i(rows),
                    i(dim),
                    eps,
                )
            };
            (code, "add_rms")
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
        Dsp2Op::Ew { .. } => "dspine2 ew",
        Dsp2Op::RmsRows { .. } => "dspine2 rms_rows",
        Dsp2Op::RmsWrite { .. } => "dspine2 rms_write",
        Dsp2Op::SlotInit { .. } => "dspine2 slot_init",
        Dsp2Op::MixRows { .. } => "dspine2 mix_rows",
        Dsp2Op::Top2 { .. } => "dspine2 top2",
        Dsp2Op::GatherDot { ids, .. } if ids.ld == 0 => "dspine2 gather_dot shared",
        Dsp2Op::GatherDot { .. } => "dspine2 gather_dot rows",
        Dsp2Op::Softmax { .. } => "dspine2 softmax",
        Dsp2Op::GatherAxpy { ids, .. } if ids.ld == 0 => "dspine2 gather_axpy shared",
        Dsp2Op::GatherAxpy { .. } => "dspine2 gather_axpy rows",
        Dsp2Op::Spine { .. } => "dspine2 spine",
        Dsp2Op::CandTopk { .. } => "dspine2 cand_topk",
        Dsp2Op::TailAttn { .. } => "dspine2 tail_attn",
        Dsp2Op::ArgmaxId { .. } => "dspine2 argmax_id",
        Dsp2Op::TailPrep { .. } => "dspine2 tail_prep",
        Dsp2Op::AddRms { .. } => "dspine2 add_rms",
    }
}
