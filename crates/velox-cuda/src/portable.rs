//! Safe wrappers over the portable kernels. Variants call these as the fallback for shapes their
//! tuned kernels do not cover. Each wrapper re-validates, so it is safe to call directly.

use std::ffi::c_void;
use velox_core::backend::PoolShape;
use velox_core::backend::ResizePlan;
use velox_core::backend::ProbePoolShape;
use velox_core::backend::QkvRopeShape;
use velox_core::backend::{PrefixSeq, SeqsAttnShape};
use velox_core::backend::{
    Activation, AttnShape, BlockAttnShape, BlockWindow, Conv2dShape, ConvShape, Copy2dShape, DeformShape,
    DilatedConvShape, DynConvShape, ExpertBank, ExpertMatrix, FullAttnShape, GdnReplayLayer,
    GdnShape, GeluKind, HcCombineShape, HcPreShape, Im2colShape, KvGatherShape, KvStoreShape,
    MoeRouteShape, NormKind, NormRopePart, NormRopeShape, PleEmbedShape, PrevGateShape,
    QsaPoolShape, QsaSelectShape, RmsResidualShape, RopeLayout, RopePosShape, RopeShape,
    RowGateShape, StoreRowsShape, UpsampleShape, WeightView,
};
use velox_core::check::{self, to_i32};
use velox_core::kv::{hadamard_norm, KvFormat};
use velox_core::{Error, Result, StateFormat, WeightFormat};

use crate::{dtod, graph_mode, stage, status, CudaBuffer, GraphMode};

extern "C" {
    fn velox_portable_matmul(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    fn velox_portable_add_rms_norm(
        acc: *mut f32,
        x: *const f32,
        weight: *const f32,
        y: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
        offset: i32,
    ) -> i32;
    fn velox_portable_rms_norm(
        x: *const f32,
        weight: *const f32,
        y: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
        offset: i32,
    ) -> i32;
    fn velox_portable_rms_norm_gated(
        x: *const f32,
        weight: *const f32,
        gate: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
        offset: i32,
    ) -> i32;
    fn velox_portable_rope(
        x: *mut f32,
        tokens: i32,
        heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        pos0: i32,
        theta: f32,
        params: *const i64,
    ) -> i32;
    fn velox_portable_silu_mul(gate: *mut f32, up: *const f32, len: i64) -> i32;
    fn velox_portable_add(acc: *mut f32, x: *const f32, len: i64) -> i32;
    fn velox_portable_attention(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        pos0: i32,
        scale: f32,
        params: *const i64,
        kv_grid: i32,
    ) -> i32;
    fn velox_portable_linear(
        x: *const f32,
        w: *const u8,
        format: i32,
        n: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        m: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_portable_embed(
        ids: *const u32,
        count: i32,
        w: *const u8,
        format: i32,
        n: i64,
        k: i64,
        row_begin: i64,
        out: *mut f32,
    ) -> i32;
    fn velox_portable_embed_ahead(
        ids: *const u32,
        count: i32,
        w: *const u8,
        format: i32,
        n: i64,
        k: i64,
        row_begin: i64,
    ) -> i32;
    fn velox_portable_embed_take(
        ids: *const u32,
        count: i32,
        w: *const u8,
        format: i32,
        n: i64,
        k: i64,
        row_begin: i64,
        out: *mut f32,
    ) -> i32;
    fn velox_portable_sigmoid_mul(x: *mut f32, gate: *const f32, len: i64) -> i32;
    fn velox_portable_sigmoid_mul_twin(
        x: *mut f32,
        gate: *const f32,
        xb: *mut u16,
        len: i64,
    ) -> i32;
    fn velox_portable_add_rms_norm_twin(
        acc: *mut f32,
        x: *const f32,
        weight: *const f32,
        y: *mut f32,
        yb: *mut u16,
        rows: i32,
        dim: i32,
        eps: f32,
        offset: i32,
    ) -> i32;
    fn velox_portable_rms_norm_gated_twin(
        x: *const f32,
        weight: *const f32,
        gate: *mut f32,
        gb: *mut u16,
        rows: i32,
        dim: i32,
        eps: f32,
        offset: i32,
    ) -> i32;
    fn velox_portable_conv1d_silu(
        x: *const f32,
        w: *const f32,
        state_in: *const f32,
        state: *mut f32,
        out: *mut f32,
        tokens: i32,
        channels: i32,
        width: i32,
        pp: *const i64,
    ) -> i32;
    fn velox_portable_gated_delta_net(
        qkv: *const f32,
        ab: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        state_in: *const f32,
        state: *mut f32,
        out: *mut f32,
        tokens: i32,
        k_heads: i32,
        v_heads: i32,
        k_dim: i32,
        v_dim: i32,
        pp: *const i64,
    ) -> i32;
    fn velox_portable_conv1d_silu_windows(
        x: *const f32,
        w: *const f32,
        state_in: *const f32,
        out: *mut f32,
        tokens: i32,
        windows: i32,
        channels: i32,
        width: i32,
        pp: *const i64,
    ) -> i32;
    fn velox_portable_gated_delta_net_windows(
        qkv: *const f32,
        ab: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        state_in: *const f32,
        out: *mut f32,
        tokens: i32,
        windows: i32,
        k_heads: i32,
        v_heads: i32,
        k_dim: i32,
        v_dim: i32,
        pp: *const i64,
    ) -> i32;
    fn velox_portable_attention_windows(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        tokens: i32,
        window: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        pos0: i32,
        scale: f32,
    ) -> i32;
}

/// Format codes shared with the kernels (`VELOX_FMT_*` in portable_model.cu).
pub fn format_code(f: WeightFormat) -> i32 {
    match f {
        WeightFormat::F32 => 0,
        WeightFormat::Bf16 => 1,
        WeightFormat::Fp8RowBf16 => 2,
        WeightFormat::Nvfp4 => 3,
        WeightFormat::Q4G64 => 4,
        WeightFormat::Q5G64 => 5,
        WeightFormat::Q6G64 => 6,
        WeightFormat::Q8G32 => 7,
        WeightFormat::Iq3Xxs => 8,
        // VELOX_FMT_GGML_BASE + the type's position in GgmlType::ALL.
        WeightFormat::Ggml(t) => {
            16 + velox_core::ggml::GgmlType::ALL
                .iter()
                .position(|&u| u == t)
                .expect("listed type") as i32
        }
    }
}

pub fn matmul(
    x: &CudaBuffer,
    w: &CudaBuffer,
    y: &mut CudaBuffer,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    check::matmul(x.len(), w.len(), y.len(), m, n, k)?;
    let (m, n, k) = (to_i32("m", m)?, to_i32("n", n)?, to_i32("k", k)?);
    // SAFETY: buffer extents validated above.
    status(
        unsafe { velox_portable_matmul(x.as_ptr(), w.as_ptr(), y.as_mut_ptr(), m, n, k) },
        "portable matmul",
    )
}

pub fn linear(
    x: &CudaBuffer,
    w: &WeightView<'_, CudaBuffer>,
    y: &mut CudaBuffer,
    m: usize,
) -> Result<()> {
    check::linear(x.len(), w, w.buf.len(), y.len(), m)?;
    // SAFETY: input, weight payload and output extents validated above.
    status(
        unsafe {
            velox_portable_linear(
                x.as_ptr(),
                w.buf.as_ptr().cast(),
                format_code(w.format),
                w.parent_rows as i64,
                w.k as i64,
                w.row_begin as i64,
                to_i32("rows", w.rows)?,
                to_i32("m", m)?,
                y.as_mut_ptr(),
            )
        },
        "portable linear",
    )
}

pub fn embed(ids: &[u32], table: &WeightView<'_, CudaBuffer>, out: &mut CudaBuffer) -> Result<()> {
    check::embed(ids, table, table.buf.len(), out.len())?;
    if ids.is_empty() {
        return Ok(());
    }
    if graph_mode() == GraphMode::None {
        // SAFETY: as below; the rows read ahead are the same table's.
        let code = unsafe {
            velox_portable_embed_take(
                ids.as_ptr(),
                to_i32("ids", ids.len())?,
                table.buf.as_ptr().cast(),
                format_code(table.format),
                table.parent_rows as i64,
                table.k as i64,
                table.row_begin as i64,
                out.as_mut_ptr(),
            )
        };
        match status(code, "portable embed_take") {
            Err(velox_core::Error::Unsupported(_)) => {}
            r => return r,
        }
    }
    let id_bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
    let dev_ids = stage(&id_bytes)?;
    if graph_mode() == GraphMode::Replay {
        return Ok(());
    }
    // SAFETY: ids are in range (checked) and out holds ids.len() rows.
    status(
        unsafe {
            velox_portable_embed(
                dev_ids.cast(),
                to_i32("ids", ids.len())?,
                table.buf.as_ptr().cast(),
                format_code(table.format),
                table.parent_rows as i64,
                table.k as i64,
                table.row_begin as i64,
                out.as_mut_ptr(),
            )
        },
        "portable embed",
    )
}

/// See [`velox_core::backend::Backend::embed_ahead`].
pub fn embed_ahead(ids: &[u32], table: &WeightView<'_, CudaBuffer>) -> Result<()> {
    check::embed(ids, table, table.buf.len(), ids.len() * table.k)?;
    // A table on the device reads its rows as fast when they are needed.
    if ids.is_empty() || !table.buf.host || graph_mode() != GraphMode::None {
        return Ok(());
    }
    // SAFETY: ids are in range (checked) and copied before the call returns; the table outlives the
    // model's use of it.
    let code = unsafe {
        velox_portable_embed_ahead(
            ids.as_ptr(),
            to_i32("ids", ids.len())?,
            table.buf.as_ptr().cast(),
            format_code(table.format),
            table.parent_rows as i64,
            table.k as i64,
            table.row_begin as i64,
        )
    };
    match status(code, "portable embed_ahead") {
        Err(velox_core::Error::Unsupported(_)) => Ok(()),
        r => r,
    }
}

/// [`embed`] reading `count` ids at `ids[offset..]` on the device (no staging: the address is
/// part of a recording).
pub fn embed_from(
    ids: &CudaBuffer,
    offset: usize,
    count: usize,
    table: &WeightView<'_, CudaBuffer>,
    out: &mut CudaBuffer,
) -> Result<()> {
    check::embed_from(ids.len(), offset, count, table, table.buf.len(), out.len())?;
    if count == 0 {
        return Ok(());
    }
    // SAFETY: ids holds offset + count slots and out holds count rows (checked); the kernels
    // write zeros for an id past the table.
    status(
        unsafe {
            velox_portable_embed(
                ids.as_ptr().add(offset).cast(),
                to_i32("ids", count)?,
                table.buf.as_ptr().cast(),
                format_code(table.format),
                table.parent_rows as i64,
                table.k as i64,
                table.row_begin as i64,
                out.as_mut_ptr(),
            )
        },
        "portable embed_from",
    )
}

/// See [`velox_core::backend::Backend::argmax_to`].
pub fn argmax_to(
    x: &CudaBuffer,
    limit: usize,
    dst: &mut CudaBuffer,
    dst_offset: usize,
) -> Result<()> {
    if limit == 0 || limit > x.len() {
        return Err(velox_core::Error::Shape(format!(
            "argmax_to: limit {limit} outside the {} values",
            x.len()
        )));
    }
    if dst_offset >= dst.len() {
        return Err(velox_core::Error::Shape(format!(
            "argmax_to: slot {dst_offset} past the {} slots",
            dst.len()
        )));
    }
    // SAFETY: extents checked above.
    status(
        unsafe {
            velox_portable_argmax_to(
                x.as_ptr(),
                x.len() as i64,
                to_i32("limit", limit)?,
                dst.as_mut_ptr().add(dst_offset).cast(),
            )
        },
        "portable argmax_to",
    )
}

/// See [`velox_core::backend::Backend::argmax_rows_to`].
pub fn argmax_rows_to(
    x: &CudaBuffer,
    rows: usize,
    row_len: usize,
    limit: usize,
    dst: &mut CudaBuffer,
    dst_offset: usize,
) -> Result<()> {
    velox_core::check::argmax_rows_to(x.len(), rows, row_len, limit, dst.len(), dst_offset)?;
    // SAFETY: extents checked above.
    status(
        unsafe {
            velox_portable_argmax_rows_to(
                x.as_ptr(),
                to_i32("rows", rows)?,
                row_len as i64,
                to_i32("limit", limit)?,
                dst.as_mut_ptr().add(dst_offset).cast(),
            )
        },
        "portable argmax_rows_to",
    )
}

/// See [`velox_core::backend::Backend::sample_to`] (temperature > 0, k > 1: the caller routes the
/// rest to `argmax_to`).
#[allow(clippy::too_many_arguments)]
pub fn sample_to(
    x: &CudaBuffer,
    limit: usize,
    k: usize,
    temperature: f32,
    seed_counter: *const std::ffi::c_void,
    dst: &mut CudaBuffer,
    dst_offset: usize,
) -> Result<()> {
    velox_core::check::sample_to(x.len(), limit, k, dst.len(), dst_offset)?;
    // SAFETY: extents checked above; `seed_counter` is a staged device {u64 seed, u64 counter}.
    status(
        unsafe {
            velox_portable_sample_to(
                x.as_ptr(),
                to_i32("limit", limit)?,
                to_i32("k", k)?,
                1.0 / temperature,
                seed_counter,
                dst.as_mut_ptr().add(dst_offset).cast(),
            )
        },
        "portable sample_to",
    )
}

/// See [`velox_core::backend::Backend::repetition_penalty_ids`].
pub fn repetition_penalty_ids(
    x: &mut CudaBuffer,
    len: usize,
    ids: &CudaBuffer,
    offset: usize,
    count: usize,
    count_dev: *const std::ffi::c_void,
    penalty: f32,
) -> Result<()> {
    velox_core::check::repetition_penalty_ids(x.len(), len, ids.len(), offset, count)?;
    // SAFETY: extents checked above; `count_dev` is a staged device i32 equal to `count`.
    status(
        unsafe {
            velox_portable_repetition_penalty_ids(
                x.as_mut_ptr(),
                to_i32("len", len)?,
                ids.as_ptr().add(offset).cast(),
                count_dev,
                penalty,
            )
        },
        "portable repetition_penalty_ids",
    )
}

/// See [`velox_core::backend::Backend::fetch_u32_begin`].
pub fn fetch_u32_begin(src: &CudaBuffer, offset: usize, slot: usize) -> Result<()> {
    if offset >= src.len() {
        return Err(velox_core::Error::Shape(format!(
            "fetch_u32: slot {offset} past the {} slots",
            src.len()
        )));
    }
    // SAFETY: offset is in bounds (checked); the shim copies 4 bytes into its pinned ring.
    status(
        unsafe {
            velox_portable_fetch_u32_begin(src.as_ptr().add(offset).cast(), to_i32("slot", slot)?)
        },
        "portable fetch_u32",
    )
}

/// See [`velox_core::backend::Backend::fetch_u32`].
pub fn fetch_u32(slot: usize) -> Result<u32> {
    let mut v = 0u32;
    // SAFETY: out-pointer to a live local.
    status(
        unsafe { velox_portable_fetch_u32_wait(to_i32("slot", slot)?, &mut v) },
        "portable fetch_u32",
    )?;
    Ok(v)
}

#[allow(clippy::too_many_arguments)]
pub fn add_rms_norm(
    acc: &mut CudaBuffer,
    x: &CudaBuffer,
    weight: &CudaBuffer,
    y: &mut CudaBuffer,
    rows: usize,
    dim: usize,
    eps: f32,
    kind: NormKind,
) -> Result<()> {
    check::rms_norm(acc.len(), weight.len(), y.len(), rows, dim)?;
    check::elementwise("add_rms_norm", &[x.len()], rows * dim)?;
    let (rows, dim) = (to_i32("rows", rows)?, to_i32("dim", dim)?);
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_add_rms_norm(
                acc.as_mut_ptr(),
                x.as_ptr(),
                weight.as_ptr(),
                y.as_mut_ptr(),
                rows,
                dim,
                eps,
                i32::from(kind == NormKind::Offset),
            )
        },
        "portable add_rms_norm",
    )
}

pub fn rms_norm(
    x: &CudaBuffer,
    weight: &CudaBuffer,
    y: &mut CudaBuffer,
    rows: usize,
    dim: usize,
    eps: f32,
    kind: NormKind,
) -> Result<()> {
    check::rms_norm(x.len(), weight.len(), y.len(), rows, dim)?;
    let (rows, dim) = (to_i32("rows", rows)?, to_i32("dim", dim)?);
    let offset = i32::from(kind == NormKind::Offset);
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_rms_norm(
                x.as_ptr(),
                weight.as_ptr(),
                y.as_mut_ptr(),
                rows,
                dim,
                eps,
                offset,
            )
        },
        "portable rms_norm",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rms_norm_gated(
    x: &CudaBuffer,
    weight: &CudaBuffer,
    gate: &mut CudaBuffer,
    rows: usize,
    dim: usize,
    eps: f32,
    kind: NormKind,
) -> Result<()> {
    check::rms_norm(x.len(), weight.len(), gate.len(), rows, dim)?;
    let (rows, dim) = (to_i32("rows", rows)?, to_i32("dim", dim)?);
    let offset = i32::from(kind == NormKind::Offset);
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_rms_norm_gated(
                x.as_ptr(),
                weight.as_ptr(),
                gate.as_mut_ptr(),
                rows,
                dim,
                eps,
                offset,
            )
        },
        "portable rms_norm_gated",
    )
}

pub fn rope(x: &mut CudaBuffer, s: RopeShape) -> Result<()> {
    check::rope(x.len(), &s)?;
    let (t, h, d, r) = (
        to_i32("tokens", s.tokens)?,
        to_i32("heads", s.heads)?,
        to_i32("head_dim", s.head_dim)?,
        to_i32("rotary_dim", s.rotary_dim)?,
    );
    // The kernel forms positions as pos0 + t in i32.
    to_i32("pos0 + tokens", s.pos0 + s.tokens)?;
    let Some(params) = graph_params(&[s.pos0 as i64])? else {
        return Ok(());
    };
    // SAFETY: buffer extent validated above.
    status(
        unsafe { velox_portable_rope(x.as_mut_ptr(), t, h, d, r, s.pos0 as i32, s.theta, params) },
        "portable rope",
    )
}

pub fn silu_mul(gate: &mut CudaBuffer, up: &CudaBuffer, len: usize) -> Result<()> {
    check::elementwise("silu_mul", &[gate.len(), up.len()], len)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe { velox_portable_silu_mul(gate.as_mut_ptr(), up.as_ptr(), len as i64) },
        "portable silu_mul",
    )
}

pub fn sigmoid_mul(x: &mut CudaBuffer, gate: &CudaBuffer, len: usize) -> Result<()> {
    check::elementwise("sigmoid_mul", &[x.len(), gate.len()], len)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe { velox_portable_sigmoid_mul(x.as_mut_ptr(), gate.as_ptr(), len as i64) },
        "portable sigmoid_mul",
    )
}

/// A bf16 twin of `n` values packs two per f32 slot.
fn check_twin(what: &str, twin: &CudaBuffer, n: usize) -> Result<()> {
    check::elementwise(what, &[twin.len() * 2], n)
}

/// [`add_rms_norm`] that also writes `y` rounded to bf16 into `yb` (see `Backend::add_rms_norm_twin`).
#[allow(clippy::too_many_arguments)]
pub fn add_rms_norm_twin(
    acc: &mut CudaBuffer,
    x: &CudaBuffer,
    weight: &CudaBuffer,
    y: &mut CudaBuffer,
    yb: &mut CudaBuffer,
    rows: usize,
    dim: usize,
    eps: f32,
    kind: NormKind,
) -> Result<()> {
    check::rms_norm(acc.len(), weight.len(), y.len(), rows, dim)?;
    check::elementwise("add_rms_norm", &[x.len()], rows * dim)?;
    check_twin("add_rms_norm twin", yb, rows * dim)?;
    let (rows, dim) = (to_i32("rows", rows)?, to_i32("dim", dim)?);
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_add_rms_norm_twin(
                acc.as_mut_ptr(),
                x.as_ptr(),
                weight.as_ptr(),
                y.as_mut_ptr(),
                yb.as_mut_ptr().cast(),
                rows,
                dim,
                eps,
                i32::from(kind == NormKind::Offset),
            )
        },
        "portable add_rms_norm twin",
    )
}

/// [`rms_norm_gated`] that also writes the result rounded to bf16 into `gb`.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_gated_twin(
    x: &CudaBuffer,
    weight: &CudaBuffer,
    gate: &mut CudaBuffer,
    gb: &mut CudaBuffer,
    rows: usize,
    dim: usize,
    eps: f32,
    kind: NormKind,
) -> Result<()> {
    check::rms_norm(x.len(), weight.len(), gate.len(), rows, dim)?;
    check_twin("rms_norm_gated twin", gb, rows * dim)?;
    let (rows, dim) = (to_i32("rows", rows)?, to_i32("dim", dim)?);
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_rms_norm_gated_twin(
                x.as_ptr(),
                weight.as_ptr(),
                gate.as_mut_ptr(),
                gb.as_mut_ptr().cast(),
                rows,
                dim,
                eps,
                i32::from(kind == NormKind::Offset),
            )
        },
        "portable rms_norm_gated twin",
    )
}

/// [`sigmoid_mul`] that also writes the result rounded to bf16 into `xb`.
pub fn sigmoid_mul_twin(
    x: &mut CudaBuffer,
    gate: &CudaBuffer,
    xb: &mut CudaBuffer,
    len: usize,
) -> Result<()> {
    check::elementwise("sigmoid_mul", &[x.len(), gate.len()], len)?;
    check_twin("sigmoid_mul twin", xb, len)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_sigmoid_mul_twin(
                x.as_mut_ptr(),
                gate.as_ptr(),
                xb.as_mut_ptr().cast(),
                len as i64,
            )
        },
        "portable sigmoid_mul twin",
    )
}

pub fn add(acc: &mut CudaBuffer, x: &CudaBuffer, len: usize) -> Result<()> {
    check::elementwise("add", &[acc.len(), x.len()], len)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe { velox_portable_add(acc.as_mut_ptr(), x.as_ptr(), len as i64) },
        "portable add",
    )
}

/// Most ranges one [`copy_segs`] launch takes.
pub(crate) const COPY_SEGS: usize = 16;

/// One range of [`copy_segs`] (C layout `VeloxCopySeg`).
#[repr(C)]
pub(crate) struct CopySeg {
    src: *const f32,
    dst: *mut f32,
    /// 16-byte units.
    quads: i64,
}

impl CopySeg {
    pub(crate) fn new(src: *const f32, dst: *mut f32, len: usize) -> Self {
        CopySeg {
            src,
            dst,
            quads: (len / 4) as i64,
        }
    }
}

/// Copies up to [`COPY_SEGS`] ranges (16-byte aligned, disjoint; validated by the caller) in one
/// launch.
pub(crate) fn copy_segs(segs: &[CopySeg]) -> Result<()> {
    // SAFETY: the caller validated every range; the shim copies the table into the launch.
    status(
        unsafe { velox_portable_copy_segs(segs.as_ptr(), segs.len() as i32) },
        "portable copy ranges",
    )
}

pub fn copy(
    src: &CudaBuffer,
    src_offset: usize,
    dst: &mut CudaBuffer,
    dst_offset: usize,
    len: usize,
) -> Result<()> {
    check::copy(src.len(), src_offset, dst.len(), dst_offset, len)?;
    if len == 0 {
        return Ok(());
    }
    if graph_mode() != GraphMode::None {
        // A graph step copies at offsets it stages, so its recording does not depend on them.
        let Some(params) = graph_params(&[src_offset as i64, dst_offset as i64])? else {
            return Ok(());
        };
        // SAFETY: both ranges validated above; the kernel adds the staged offsets to the bases.
        return status(
            unsafe {
                velox_portable_copy_param(src.as_ptr(), dst.as_mut_ptr(), len as i64, params)
            },
            "portable copy",
        );
    }
    // SAFETY: both ranges validated above, so the offset pointers are in bounds.
    dtod(
        unsafe { dst.as_mut_ptr().add(dst_offset) },
        unsafe { src.as_ptr().add(src_offset) },
        len,
    )
}

pub fn attention(
    q: &CudaBuffer,
    k: &CudaBuffer,
    v: &CudaBuffer,
    out: &mut CudaBuffer,
    s: AttnShape,
) -> Result<()> {
    check::attention(q.len(), k.len(), v.len(), out.len(), &s)?;
    to_i32("kv_len", s.kv_len())?;
    // Graph steps stage the caches too: a recording serves any session.
    let Some(params) = graph_params(&[s.pos0 as i64, k.as_ptr() as i64, v.as_ptr() as i64])? else {
        return Ok(());
    };
    let kv_grid = to_i32("kv grid", kv_grid(s.kv_len()))?;
    // Decode and verify windows over f32 caches also take the GQA verify kernel of the KV path,
    // which reads each K/V tile once per block for every query row of the group.
    let verify =
        s.tokens <= 16 && matches!(s.head_dim, 32 | 64 | 128 | 256) && s.heads / s.kv_heads > 1;
    if s.kv != KvFormat::F32 || verify {
        // SAFETY: buffer extents validated above (caches sized for the format).
        return status(
            unsafe {
                velox_portable_attention_kv(
                    q.as_ptr(),
                    k.as_ptr().cast(),
                    v.as_ptr().cast(),
                    out.as_mut_ptr(),
                    to_i32("tokens", s.tokens)?,
                    to_i32("heads", s.heads)?,
                    to_i32("kv_heads", s.kv_heads)?,
                    to_i32("head_dim", s.head_dim)?,
                    s.pos0 as i32,
                    s.scale(),
                    kv_format_code(s.kv),
                    hadamard_norm(s.head_dim),
                    params,
                    kv_grid,
                )
            },
            "portable attention (KV path)",
        );
    }
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_attention(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                out.as_mut_ptr(),
                to_i32("tokens", s.tokens)?,
                to_i32("heads", s.heads)?,
                to_i32("kv_heads", s.kv_heads)?,
                to_i32("head_dim", s.head_dim)?,
                s.pos0 as i32,
                s.scale(),
                params,
                kv_grid,
            )
        },
        "portable attention",
    )
}

extern "C" {
    fn velox_portable_attention_kv(
        q: *const f32,
        k: *const u8,
        v: *const u8,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        pos0: i32,
        scale: f32,
        format: i32,
        norm: f32,
        params: *const i64,
        kv_grid: i32,
    ) -> i32;
    fn velox_portable_state_pack(src: *const f32, dst: *mut u8, n: i64, format: i32) -> i32;
    fn velox_portable_state_unpack(src: *const u8, dst: *mut f32, n: i64, format: i32) -> i32;
    fn velox_portable_kv_load(
        k_cache: *const u8,
        v_cache: *const u8,
        k: *mut f32,
        v: *mut f32,
        tokens: i32,
        kv_heads: i32,
        head_dim: i32,
        pos0: i64,
        format: i32,
        norm: f32,
        params: *const i64,
    ) -> i32;
    fn velox_portable_qk_norm_rope_kvq(
        qkv: *const f32,
        qn: *const f32,
        kn: *const f32,
        table: *const f32,
        q_out: *mut f32,
        kp: *mut u8,
        vp: *mut u8,
        dst: *const u32,
        rows: i32,
        heads: i32,
        kv_heads: i32,
        d: i32,
        eps: f32,
        format: i32,
        norm: f32,
    ) -> i32;
    fn velox_portable_attention_ranges_kvq(
        q: *const f32,
        k: *const u8,
        v: *const u8,
        out: *mut f32,
        ranges: *const u32,
        rows: i32,
        heads: i32,
        kv_heads: i32,
        d: i32,
        format: i32,
        norm: f32,
    ) -> i32;
    fn velox_portable_kv_store(
        k: *const f32,
        v: *const f32,
        k_cache: *mut u8,
        v_cache: *mut u8,
        tokens: i32,
        kv_heads: i32,
        head_dim: i32,
        pos0: i64,
        format: i32,
        norm: f32,
        params: *const i64,
    ) -> i32;
}

/// KV format codes shared with the kernels (`VELOX_KV_*` in portable_kv.cu).
pub fn kv_format_code(f: KvFormat) -> i32 {
    match f {
        KvFormat::F32 => 0,
        KvFormat::Bf16 => 1,
        KvFormat::Fp8 => 2,
        KvFormat::Nvfp4 => 3,
    }
}

pub fn kv_store(
    k: &CudaBuffer,
    v: &CudaBuffer,
    k_cache: &mut CudaBuffer,
    v_cache: &mut CudaBuffer,
    s: KvStoreShape,
) -> Result<()> {
    check::kv_store(k.len(), v.len(), k_cache.len(), v_cache.len(), &s)?;
    let Some(params) = graph_params(&[
        s.pos0 as i64,
        k_cache.as_ptr() as i64,
        v_cache.as_ptr() as i64,
    ])?
    else {
        return Ok(());
    };
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_kv_store(
                k.as_ptr(),
                v.as_ptr(),
                k_cache.as_mut_ptr().cast(),
                v_cache.as_mut_ptr().cast(),
                to_i32("tokens", s.tokens)?,
                to_i32("kv_heads", s.kv_heads)?,
                to_i32("head_dim", s.head_dim)?,
                s.pos0 as i64,
                kv_format_code(s.format),
                hadamard_norm(s.head_dim),
                params,
            )
        },
        "portable kv_store",
    )
}

/// `state_in`: the state to advance from when it is not `state` itself (which receives the result).
pub fn conv1d_silu(
    x: &CudaBuffer,
    weight: &CudaBuffer,
    state_in: Option<&CudaBuffer>,
    state: &mut CudaBuffer,
    out: &mut CudaBuffer,
    s: ConvShape,
) -> Result<()> {
    check::conv1d(x.len(), weight.len(), state.len(), out.len(), &s)?;
    if let Some(si) = state_in {
        check::conv1d(x.len(), weight.len(), si.len(), out.len(), &s)?;
    }
    let state_in = state_in.map_or(state.as_ptr(), CudaBuffer::as_ptr);
    // Graph steps stage the states: a recording serves any session.
    let Some(pp) = graph_params(&[state_in as i64, state.as_mut_ptr() as i64])? else {
        return Ok(());
    };
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_conv1d_silu(
                x.as_ptr().add(s.row0 * s.channels),
                weight.as_ptr(),
                state_in,
                state.as_mut_ptr(),
                out.as_mut_ptr().add(s.row0 * s.channels),
                to_i32("tokens", s.tokens)?,
                to_i32("channels", s.channels)?,
                to_i32("width", s.width)?,
                pp,
            )
        },
        "portable conv1d_silu",
    )
}

#[allow(clippy::too_many_arguments)]
/// `state_in`: the state to update from when it is not `state` itself (which receives the result).
pub fn gated_delta_net(
    qkv: &CudaBuffer,
    ab: &CudaBuffer,
    a_log: &CudaBuffer,
    dt_bias: &CudaBuffer,
    state_in: Option<&CudaBuffer>,
    state: &mut CudaBuffer,
    out: &mut CudaBuffer,
    s: GdnShape,
) -> Result<()> {
    check::gdn(
        qkv.len(),
        ab.len(),
        a_log.len(),
        dt_bias.len(),
        state.len(),
        out.len(),
        &s,
    )?;
    if let Some(si) = state_in {
        check::gdn(
            qkv.len(),
            ab.len(),
            a_log.len(),
            dt_bias.len(),
            si.len(),
            out.len(),
            &s,
        )?;
    }
    let state_in = state_in.map_or(state.as_ptr(), CudaBuffer::as_ptr);
    let Some(pp) = graph_params(&[state_in as i64, state.as_mut_ptr() as i64])? else {
        return Ok(());
    };
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_gated_delta_net(
                qkv.as_ptr().add(s.row0 * s.qkv_width()),
                ab.as_ptr().add(s.row0 * 2 * s.v_heads),
                a_log.as_ptr(),
                dt_bias.as_ptr(),
                state_in,
                state.as_mut_ptr(),
                out.as_mut_ptr().add(s.row0 * s.v_heads * s.v_dim),
                to_i32("tokens", s.tokens)?,
                to_i32("k_heads", s.k_heads)?,
                to_i32("v_heads", s.v_heads)?,
                to_i32("k_dim", s.k_dim)?,
                to_i32("v_dim", s.v_dim)?,
                pp,
            )
        },
        "portable gated_delta_net",
    )
}

/// [`gated_delta_net`] from `state_in` writing only `out` (no state): the per-row kernel with a null
/// state target, also through graph staging.
pub fn gated_delta_net_out(
    qkv: &CudaBuffer,
    ab: &CudaBuffer,
    a_log: &CudaBuffer,
    dt_bias: &CudaBuffer,
    state_in: &CudaBuffer,
    out: &mut CudaBuffer,
    s: GdnShape,
) -> Result<()> {
    check::gdn(
        qkv.len(),
        ab.len(),
        a_log.len(),
        dt_bias.len(),
        state_in.len(),
        out.len(),
        &s,
    )?;
    let Some(pp) = graph_params(&[state_in.as_ptr() as i64, 0])? else {
        return Ok(());
    };
    // SAFETY: buffer extents validated above; a null state is never written.
    status(
        unsafe {
            velox_portable_gated_delta_net(
                qkv.as_ptr().add(s.row0 * s.qkv_width()),
                ab.as_ptr().add(s.row0 * 2 * s.v_heads),
                a_log.as_ptr(),
                dt_bias.as_ptr(),
                state_in.as_ptr(),
                std::ptr::null_mut(),
                out.as_mut_ptr().add(s.row0 * s.v_heads * s.v_dim),
                to_i32("tokens", s.tokens)?,
                to_i32("k_heads", s.k_heads)?,
                to_i32("v_heads", s.v_heads)?,
                to_i32("k_dim", s.k_dim)?,
                to_i32("v_dim", s.v_dim)?,
                pp,
            )
        },
        "portable gated_delta_net_out",
    )
}

/// Most windows one batched recurrence launch takes (`VeloxSessions`).
pub const SESSION_WINDOWS: usize = 8;

/// The windows of a batched recurrence launch (C layout `VeloxSessions`). A graph step stages the
/// states instead ([`session_states`]).
#[repr(C)]
pub struct Sessions {
    state: [*const f32; SESSION_WINDOWS],
    row0: [i32; SESSION_WINDOWS],
    tokens: [i32; SESSION_WINDOWS],
    n: i32,
}

impl Sessions {
    /// Of 1..=[`SESSION_WINDOWS`] windows the caller validated.
    pub fn new(windows: &[velox_core::SessionWindow<'_, CudaBuffer>]) -> Result<Self> {
        let mut s = Sessions {
            state: [std::ptr::null(); SESSION_WINDOWS],
            row0: [0; SESSION_WINDOWS],
            tokens: [0; SESSION_WINDOWS],
            n: to_i32("windows", windows.len())?,
        };
        for (i, w) in windows.iter().enumerate() {
            s.state[i] = w.state.as_ptr();
            s.row0[i] = to_i32("row0", w.row0)?;
            s.tokens[i] = to_i32("tokens", w.tokens)?;
        }
        Ok(s)
    }
}

/// [`graph_params`] of a batched recurrence: the windows' states.
pub fn session_states(
    windows: &[velox_core::SessionWindow<'_, CudaBuffer>],
) -> Result<Option<*const i64>> {
    let states: Vec<i64> = windows.iter().map(|w| w.state.as_ptr() as i64).collect();
    graph_params(&states)
}

/// [`velox_core::Backend::conv1d_silu_sessions`].
pub fn conv1d_silu_sessions(
    x: &CudaBuffer,
    weight: &CudaBuffer,
    windows: &[velox_core::SessionWindow<'_, CudaBuffer>],
    out: &mut CudaBuffer,
    s: ConvShape,
) -> Result<()> {
    for w in windows {
        let one = ConvShape {
            row0: w.row0,
            tokens: w.tokens,
            ..s
        };
        check::conv1d_windows(x.len(), weight.len(), w.state.len(), out.len(), &one, 1)?;
    }
    for part in windows.chunks(SESSION_WINDOWS) {
        let Some(pp) = session_states(part)? else {
            continue;
        };
        let table = Sessions::new(part)?;
        // SAFETY: every window's extents validated above; the shim copies the table.
        status(
            unsafe {
                velox_portable_conv1d_silu_sessions(
                    x.as_ptr(),
                    weight.as_ptr(),
                    &table,
                    out.as_mut_ptr(),
                    to_i32("channels", s.channels)?,
                    to_i32("width", s.width)?,
                    pp,
                )
            },
            "portable conv1d_silu_sessions",
        )?;
    }
    Ok(())
}

/// [`velox_core::Backend::conv1d_silu_windows`].
pub fn conv1d_silu_windows(
    x: &CudaBuffer,
    weight: &CudaBuffer,
    state_in: &CudaBuffer,
    out: &mut CudaBuffer,
    s: ConvShape,
    windows: usize,
) -> Result<()> {
    check::conv1d_windows(
        x.len(),
        weight.len(),
        state_in.len(),
        out.len(),
        &s,
        windows,
    )?;
    let Some(pp) = graph_params(&[state_in.as_ptr() as i64, 0])? else {
        return Ok(());
    };
    // SAFETY: buffer extents validated above; no state is written.
    status(
        unsafe {
            velox_portable_conv1d_silu_windows(
                x.as_ptr().add(s.row0 * s.channels),
                weight.as_ptr(),
                state_in.as_ptr(),
                out.as_mut_ptr().add(s.row0 * s.channels),
                to_i32("tokens", s.tokens)?,
                to_i32("windows", windows)?,
                to_i32("channels", s.channels)?,
                to_i32("width", s.width)?,
                pp,
            )
        },
        "portable conv1d_silu_windows",
    )
}

/// [`velox_core::Backend::gated_delta_net_windows`].
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_net_windows(
    qkv: &CudaBuffer,
    ab: &CudaBuffer,
    a_log: &CudaBuffer,
    dt_bias: &CudaBuffer,
    state_in: &CudaBuffer,
    out: &mut CudaBuffer,
    s: GdnShape,
    windows: usize,
) -> Result<()> {
    check::gdn_windows(
        qkv.len(),
        ab.len(),
        a_log.len(),
        dt_bias.len(),
        state_in.len(),
        out.len(),
        &s,
        windows,
    )?;
    let Some(pp) = graph_params(&[state_in.as_ptr() as i64, 0])? else {
        return Ok(());
    };
    // SAFETY: buffer extents validated above; no state is written.
    status(
        unsafe {
            velox_portable_gated_delta_net_windows(
                qkv.as_ptr().add(s.row0 * s.qkv_width()),
                ab.as_ptr().add(s.row0 * 2 * s.v_heads),
                a_log.as_ptr(),
                dt_bias.as_ptr(),
                state_in.as_ptr(),
                out.as_mut_ptr().add(s.row0 * s.v_heads * s.v_dim),
                to_i32("tokens", s.tokens)?,
                to_i32("windows", windows)?,
                to_i32("k_heads", s.k_heads)?,
                to_i32("v_heads", s.v_heads)?,
                to_i32("k_dim", s.k_dim)?,
                to_i32("v_dim", s.v_dim)?,
                pp,
            )
        },
        "portable gated_delta_net_windows",
    )
}

/// [`velox_core::Backend::attention_windows`].
pub fn attention_windows(
    q: &CudaBuffer,
    k: &CudaBuffer,
    v: &CudaBuffer,
    out: &mut CudaBuffer,
    s: AttnShape,
    window: usize,
) -> Result<()> {
    check::attention_windows(q.len(), k.len(), v.len(), out.len(), &s, window)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_attention_windows(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                out.as_mut_ptr(),
                to_i32("tokens", s.tokens)?,
                to_i32("window", window)?,
                to_i32("heads", s.heads)?,
                to_i32("kv_heads", s.kv_heads)?,
                to_i32("head_dim", s.head_dim)?,
                to_i32("pos0", s.pos0)?,
                s.scale(),
            )
        },
        "portable attention_windows",
    )
}

/// Shapes validated by the caller (`check::gdn_replay_layer` per layer).
pub fn gdn_replay(
    layers: &mut [GdnReplayLayer<'_, CudaBuffer>],
    conv: ConvShape,
    gdn: GdnShape,
) -> Result<()> {
    // The window starts at row0 of the per-row inputs; the kernels read from row 0 of these.
    let (r, ch, abw) = (conv.row0, conv.channels, 2 * gdn.v_heads);
    // SAFETY: offsets inside the buffers (check::gdn_replay_layer covered row0 + tokens rows).
    let qkv: Vec<*const f32> = layers
        .iter()
        .map(|l| unsafe { l.qkv.as_ptr().add(r * ch) })
        .collect();
    let conv_out: Vec<*const f32> = layers
        .iter()
        .map(|l| unsafe { l.conv_out.as_ptr().add(r * ch) })
        .collect();
    let ab: Vec<*const f32> = layers
        .iter()
        .map(|l| unsafe { l.ab.as_ptr().add(r * abw) })
        .collect();
    let a_log: Vec<*const f32> = layers.iter().map(|l| l.a_log.as_ptr()).collect();
    let dt_bias: Vec<*const f32> = layers.iter().map(|l| l.dt_bias.as_ptr()).collect();
    let conv_state: Vec<*mut f32> = layers
        .iter_mut()
        .map(|l| l.conv_state.as_mut_ptr())
        .collect();
    let ssm: Vec<*mut f32> = layers.iter_mut().map(|l| l.ssm.as_mut_ptr()).collect();
    // SAFETY: one pointer per layer in every array; extents validated by the caller.
    status(
        unsafe {
            velox_portable_gdn_replay(
                qkv.as_ptr(),
                conv_out.as_ptr(),
                ab.as_ptr(),
                a_log.as_ptr(),
                dt_bias.as_ptr(),
                conv_state.as_ptr(),
                ssm.as_ptr(),
                to_i32("layers", layers.len())?,
                to_i32("tokens", gdn.tokens)?,
                to_i32("channels", conv.channels)?,
                to_i32("width", conv.width)?,
                to_i32("k_heads", gdn.k_heads)?,
                to_i32("v_heads", gdn.v_heads)?,
                to_i32("k_dim", gdn.k_dim)?,
                to_i32("v_dim", gdn.v_dim)?,
            )
        },
        "portable gdn_replay",
    )
}

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_gdn_replay(
        qkv: *const *const f32,
        conv_out: *const *const f32,
        ab: *const *const f32,
        a_log: *const *const f32,
        dt_bias: *const *const f32,
        conv_state: *const *mut f32,
        ssm: *const *mut f32,
        layers: i32,
        tokens: i32,
        channels: i32,
        width: i32,
        k_heads: i32,
        v_heads: i32,
        k_dim: i32,
        v_dim: i32,
    ) -> i32;
    fn velox_portable_attention_full(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        head_dim: i32,
    ) -> i32;
    fn velox_portable_lookup_u8(src: *const u8, lut: *const f32, dst: *mut f32, len: i64) -> i32;
    fn velox_portable_probe_pool(
        u: *const f32,
        x: *const f32,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        width: i32,
        seqs: i32,
    ) -> i32;
    fn velox_portable_attention_pool(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        head_dim: i32,
        seqs: i32,
    ) -> i32;
    fn velox_portable_layer_norm(
        x: *const f32,
        w: *const f32,
        b: *const f32,
        y: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
    fn velox_portable_add_bias(x: *mut f32, bias: *const f32, len: i64, dim: i32) -> i32;
    fn velox_portable_gelu(x: *mut f32, len: i64, erf_kind: i32) -> i32;
    fn velox_portable_snake_beta(
        x: *mut f32,
        alpha: *const f32,
        inv_beta: *const f32,
        len: i64,
        dim: i32,
    ) -> i32;
    fn velox_portable_rope_positions(
        x: *mut f32,
        pos: *const u32,
        tokens: i32,
        heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        theta: f32,
        axes: i32,
        layout: i32,
    ) -> i32;
    fn velox_portable_resize_patchify(
        src: *const u8,
        jobs: *const u32,
        count: i32,
        spans: *const u32,
        weights: *const f32,
        lut: *const f32,
        tmp: *mut u8,
        out: *mut f32,
        rows: u32,
        pixels: u32,
    ) -> i32;
    fn velox_portable_rope_table(
        pos: *const u32,
        tokens: i32,
        rotary_dim: i32,
        theta: f32,
        axes: i32,
        layout: i32,
        table: *mut f32,
    ) -> i32;
    fn velox_portable_add_bias_rope(
        x: *mut f32,
        bias: *const f32,
        table: *const f32,
        tokens: i32,
        heads: i32,
        head_dim: i32,
        rotary_dim: i32,
    ) -> i32;
    fn velox_portable_add_bias_gelu(
        x: *mut f32,
        bias: *const f32,
        len: i64,
        dim: i32,
        erf_kind: i32,
    ) -> i32;
    fn velox_portable_add_bias_add_layer_norm(
        acc: *mut f32,
        x: *mut f32,
        bias: *const f32,
        w: *const f32,
        b: *const f32,
        y: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
}

pub fn attention_full(
    q: &CudaBuffer,
    k: &CudaBuffer,
    v: &CudaBuffer,
    out: &mut CudaBuffer,
    s: FullAttnShape,
) -> Result<()> {
    check::attention_full(q.len(), k.len(), v.len(), out.len(), &s)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_attention_full(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                out.as_mut_ptr(),
                to_i32("tokens", s.tokens)?,
                to_i32("heads", s.heads)?,
                to_i32("head_dim", s.head_dim)?,
            )
        },
        "portable attention_full",
    )
}

/// [`attention_full`] over `seqs` equal-length sequences back to back: one launch per sequence
/// over its own rows.
pub fn attention_full_seqs(
    q: &CudaBuffer,
    k: &CudaBuffer,
    v: &CudaBuffer,
    out: &mut CudaBuffer,
    s: FullAttnShape,
    seqs: usize,
) -> Result<()> {
    check::attention_full_seqs(q.len(), k.len(), v.len(), out.len(), &s, seqs)?;
    let n = s.tokens / seqs;
    let stride = n * s.heads * s.head_dim;
    for i in 0..seqs {
        let off = i * stride;
        // SAFETY: buffer extents validated above; sequence i's rows lie inside them.
        status(
            unsafe {
                velox_portable_attention_full(
                    q.as_ptr().add(off),
                    k.as_ptr().add(off),
                    v.as_ptr().add(off),
                    out.as_mut_ptr().add(off),
                    to_i32("tokens", n)?,
                    to_i32("heads", s.heads)?,
                    to_i32("head_dim", s.head_dim)?,
                )
            },
            "portable attention_full",
        )?;
    }
    Ok(())
}

/// `dst[i] = lut[src byte i]` (see [`velox_core::Backend::lookup_u8`]).
pub fn lookup_u8(src: &CudaBuffer, lut: &CudaBuffer, dst: &mut CudaBuffer, len: usize) -> Result<()> {
    check::lookup_u8(src.len(), lut.len(), dst.len(), len)?;
    // SAFETY: extents validated above.
    status(
        unsafe {
            velox_portable_lookup_u8(
                src.as_ptr().cast::<u8>(),
                lut.as_ptr(),
                dst.as_mut_ptr(),
                len as i64,
            )
        },
        "portable lookup_u8",
    )
}

/// Fixed probes pooling whole rows of each of `seqs` sequences (see
/// [`velox_core::Backend::probe_pool`]).
pub fn probe_pool(
    u: &CudaBuffer,
    x: &CudaBuffer,
    out: &mut CudaBuffer,
    s: ProbePoolShape,
    seqs: usize,
) -> Result<()> {
    check::probe_pool(u.len(), x.len(), out.len(), &s, seqs)?;
    // SAFETY: extents validated above.
    status(
        unsafe {
            velox_portable_probe_pool(
                u.as_ptr(),
                x.as_ptr(),
                out.as_mut_ptr(),
                to_i32("tokens", s.tokens / seqs)?,
                to_i32("heads", s.heads)?,
                to_i32("width", s.width)?,
                to_i32("seqs", seqs)?,
            )
        },
        "portable probe_pool",
    )
}

/// One shared query per head pooled over each of `seqs` sequences (see
/// [`velox_core::Backend::attention_pool`]).
pub fn attention_pool(
    q: &CudaBuffer,
    k: &CudaBuffer,
    v: &CudaBuffer,
    out: &mut CudaBuffer,
    s: FullAttnShape,
    seqs: usize,
) -> Result<()> {
    check::attention_pool(q.len(), k.len(), v.len(), out.len(), &s, seqs)?;
    // SAFETY: extents validated above.
    status(
        unsafe {
            velox_portable_attention_pool(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                out.as_mut_ptr(),
                to_i32("tokens", s.tokens / seqs)?,
                to_i32("heads", s.heads)?,
                to_i32("head_dim", s.head_dim)?,
                to_i32("seqs", seqs)?,
            )
        },
        "portable attention_pool",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn layer_norm(
    x: &CudaBuffer,
    weight: &CudaBuffer,
    bias: &CudaBuffer,
    y: &mut CudaBuffer,
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    check::layer_norm(x.len(), weight.len(), bias.len(), y.len(), rows, dim)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_layer_norm(
                x.as_ptr(),
                weight.as_ptr(),
                bias.as_ptr(),
                y.as_mut_ptr(),
                to_i32("rows", rows)?,
                to_i32("dim", dim)?,
                eps,
            )
        },
        "portable layer_norm",
    )
}

pub fn add_bias(x: &mut CudaBuffer, bias: &CudaBuffer, rows: usize, dim: usize) -> Result<()> {
    check::add_bias(x.len(), bias.len(), rows, dim)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_add_bias(
                x.as_mut_ptr(),
                bias.as_ptr(),
                (rows * dim) as i64,
                to_i32("dim", dim)?,
            )
        },
        "portable add_bias",
    )
}

pub fn snake_beta(
    x: &mut CudaBuffer,
    alpha: &CudaBuffer,
    inv_beta: &CudaBuffer,
    rows: usize,
    dim: usize,
) -> Result<()> {
    check::snake_beta(x.len(), alpha.len(), inv_beta.len(), rows, dim)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_snake_beta(
                x.as_mut_ptr(),
                alpha.as_ptr(),
                inv_beta.as_ptr(),
                (rows * dim) as i64,
                to_i32("dim", dim)?,
            )
        },
        "portable snake_beta",
    )
}

pub fn gelu(x: &mut CudaBuffer, len: usize, kind: GeluKind) -> Result<()> {
    check::elementwise("gelu", &[x.len()], len)?;
    // SAFETY: buffer extent validated above.
    status(
        unsafe {
            velox_portable_gelu(x.as_mut_ptr(), len as i64, i32::from(kind == GeluKind::Erf))
        },
        "portable gelu",
    )
}

pub fn rope_positions(x: &mut CudaBuffer, positions: &[u32], s: RopePosShape) -> Result<()> {
    check::rope_positions(x.len(), positions, &s)?;
    let bytes: Vec<u8> = positions.iter().flat_map(|p| p.to_le_bytes()).collect();
    let pos = stage(&bytes)?;
    if graph_mode() == GraphMode::Replay {
        return Ok(());
    }
    // SAFETY: buffer extents validated above; pos holds axes * tokens u32 values.
    status(
        unsafe {
            velox_portable_rope_positions(
                x.as_mut_ptr(),
                pos.cast(),
                to_i32("tokens", s.tokens)?,
                to_i32("heads", s.heads)?,
                to_i32("head_dim", s.head_dim)?,
                to_i32("rotary_dim", s.rotary_dim)?,
                s.theta,
                to_i32("axes", s.axes)?,
                i32::from(s.layout == RopeLayout::Blocked),
            )
        },
        "portable rope_positions",
    )
}

/// The rotary table of [`rope_positions`] at these positions: `[tokens, rotary_dim]`, each row its
/// `rotary_dim / 2` cosines then sines.
pub fn resize_patchify(src: &CudaBuffer, plan: &ResizePlan, tmp: &mut CudaBuffer, out: &mut CudaBuffer) -> Result<()> {
    plan.check(src.len * 4, tmp.len * 4, out.len)?;
    if plan.images.is_empty() {
        return Ok(());
    }
    let word = |v: usize| u32::try_from(v).map_err(|_| Error::Shape("resize_patchify: past u32".into()));
    let (mut jobs, mut rows, mut pixels) = (Vec::with_capacity(plan.images.len() * 11), 0usize, 0usize);
    for i in &plan.images {
        for v in [i.src, i.width, i.height, i.out_width, i.out_height, i.x_spans, i.y_spans, i.tmp, i.patch, rows, pixels] {
            jobs.extend_from_slice(&word(v)?.to_le_bytes());
        }
        rows += i.height * i.out_width;
        pixels += i.out_height * i.out_width;
    }
    let spans: Vec<u8> = plan.spans.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let weights: Vec<u8> = plan.weights.iter().flat_map(|v| v.to_le_bytes()).collect();
    let lut: Vec<u8> = plan.lut.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (jobs, spans, weights, lut) = (stage(&jobs)?, stage(&spans)?, stage(&weights)?, stage(&lut)?);
    // SAFETY: `check` bounds every read and write of the plan by the buffers; the tables were just
    // staged.
    status(
        unsafe {
            velox_portable_resize_patchify(
                src.ptr.cast(),
                jobs.cast(),
                to_i32("images", plan.images.len())?,
                spans.cast(),
                weights.cast(),
                lut.cast(),
                tmp.ptr.cast(),
                out.ptr,
                word(rows)?,
                word(pixels)?,
            )
        },
        "portable resize_patchify",
    )
}

pub fn rope_table(positions: &[u32], s: RopePosShape) -> Result<CudaBuffer> {
    check::rope_positions(s.tokens * s.heads * s.head_dim, positions, &s)?;
    let mut table = CudaBuffer::new(s.tokens * s.rotary_dim)?;
    let bytes: Vec<u8> = positions.iter().flat_map(|p| p.to_le_bytes()).collect();
    let pos = stage(&bytes)?;
    // SAFETY: pos holds axes * tokens u32 values; table holds tokens * rotary_dim floats.
    status(
        unsafe {
            velox_portable_rope_table(
                pos.cast(),
                to_i32("tokens", s.tokens)?,
                to_i32("rotary_dim", s.rotary_dim)?,
                s.theta,
                to_i32("axes", s.axes)?,
                i32::from(s.layout == RopeLayout::Blocked),
                table.as_mut_ptr(),
            )
        },
        "portable rope_table",
    )?;
    Ok(table)
}

pub fn add_bias_rope(
    x: &mut CudaBuffer,
    bias: Option<&CudaBuffer>,
    table: &CudaBuffer,
    s: RopePosShape,
) -> Result<()> {
    check::add_bias_rope(x.len(), bias.map(CudaBuffer::len), table.len(), &s)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_add_bias_rope(
                x.as_mut_ptr(),
                bias.map_or(std::ptr::null(), CudaBuffer::as_ptr),
                table.as_ptr(),
                to_i32("tokens", s.tokens)?,
                to_i32("heads", s.heads)?,
                to_i32("head_dim", s.head_dim)?,
                to_i32("rotary_dim", s.rotary_dim)?,
            )
        },
        "portable add_bias_rope",
    )
}

pub fn add_bias_gelu(
    x: &mut CudaBuffer,
    bias: &CudaBuffer,
    rows: usize,
    dim: usize,
    kind: GeluKind,
) -> Result<()> {
    check::add_bias(x.len(), bias.len(), rows, dim)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_add_bias_gelu(
                x.as_mut_ptr(),
                bias.as_ptr(),
                (rows * dim) as i64,
                to_i32("dim", dim)?,
                i32::from(kind == GeluKind::Erf),
            )
        },
        "portable add_bias_gelu",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn add_bias_add_layer_norm(
    acc: &mut CudaBuffer,
    x: &mut CudaBuffer,
    bias: &CudaBuffer,
    weight: &CudaBuffer,
    norm_bias: &CudaBuffer,
    y: &mut CudaBuffer,
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    check::add_bias(x.len(), bias.len(), rows, dim)?;
    check::layer_norm(acc.len(), weight.len(), norm_bias.len(), y.len(), rows, dim)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_add_bias_add_layer_norm(
                acc.as_mut_ptr(),
                x.as_mut_ptr(),
                bias.as_ptr(),
                weight.as_ptr(),
                norm_bias.as_ptr(),
                y.as_mut_ptr(),
                to_i32("rows", rows)?,
                to_i32("dim", dim)?,
                eps,
            )
        },
        "portable add_bias_add_layer_norm",
    )
}

extern "C" {
    fn velox_portable_top_k(
        x: *const f32,
        rows: i32,
        row_len: i64,
        limit: i32,
        k: i32,
        host_idx: *mut i32,
        host_val: *mut f32,
    ) -> i32;
    fn velox_portable_top_k_queue(x: *const f32, rows: i32, row_len: i64, limit: i32, k: i32, slot: i32) -> i32;
    fn velox_portable_top_k_wait(slot: i32, rows: i32, k: i32, host_idx: *mut i32, host_val: *mut f32) -> i32;
}

/// [`velox_core::Backend::top_k_queue`].
pub fn top_k_queue(x: &CudaBuffer, rows: usize, row_len: usize, limit: usize, k: usize, slot: usize) -> Result<bool> {
    check::top_k(x.len(), rows, row_len, limit, k)?;
    // SAFETY: x holds rows * row_len values (checked).
    let code = unsafe {
        velox_portable_top_k_queue(
            x.as_ptr(),
            to_i32("rows", rows)?,
            row_len as i64,
            to_i32("limit", limit)?,
            to_i32("k", k.min(limit))?,
            to_i32("slot", slot)?,
        )
    };
    match status(code, "portable top_k queue") {
        Err(velox_core::Error::Unsupported(_)) => Ok(false),
        r => r.map(|()| true),
    }
}

/// [`velox_core::Backend::top_k_wait`].
pub fn top_k_wait(rows: usize, limit: usize, k: usize, slot: usize) -> Result<Option<Vec<Vec<(u32, f32)>>>> {
    let k = k.min(limit);
    let mut idx = vec![0i32; rows * k];
    let mut val = vec![0f32; rows * k];
    // SAFETY: the host arrays hold rows * k entries.
    let code = unsafe {
        velox_portable_top_k_wait(
            to_i32("slot", slot)?,
            to_i32("rows", rows)?,
            to_i32("k", k)?,
            idx.as_mut_ptr(),
            val.as_mut_ptr(),
        )
    };
    match status(code, "portable top_k wait") {
        Err(velox_core::Error::Unsupported(_)) => Ok(None),
        r => r.map(|()| Some(top_k_pairs(&idx, &val, rows, k))),
    }
}

fn top_k_pairs(idx: &[i32], val: &[f32], rows: usize, k: usize) -> Vec<Vec<(u32, f32)>> {
    (0..rows)
        .map(|r| {
            (r * k..(r + 1) * k)
                .filter(|&j| idx[j] >= 0)
                .map(|j| (idx[j] as u32, val[j]))
                .collect()
        })
        .collect()
}

pub fn top_k(
    x: &CudaBuffer,
    rows: usize,
    row_len: usize,
    limit: usize,
    k: usize,
) -> Result<Vec<Vec<(u32, f32)>>> {
    check::top_k(x.len(), rows, row_len, limit, k)?;
    let k = k.min(limit);
    if rows == 0 || k == 0 {
        return Ok(vec![Vec::new(); rows]);
    }
    let mut idx = vec![0i32; rows * k];
    let mut val = vec![0f32; rows * k];
    // SAFETY: x holds rows * row_len values (checked); the host arrays hold rows * k entries.
    let code = unsafe {
        velox_portable_top_k(
            x.as_ptr(),
            to_i32("rows", rows)?,
            row_len as i64,
            to_i32("limit", limit)?,
            to_i32("k", k)?,
            idx.as_mut_ptr(),
            val.as_mut_ptr(),
        )
    };
    if let Err(velox_core::Error::Unsupported(_)) = status(code, "portable top_k") {
        // Too many candidates for one merge block: select on the host.
        let mut host = vec![0f32; rows * row_len];
        // SAFETY: x holds rows * row_len values (checked).
        status(
            unsafe {
                crate::ffi::velox_cuda_dtoh(
                    host.as_mut_ptr().cast(),
                    x.as_ptr().cast(),
                    host.len() * 4,
                )
            },
            "download",
        )?;
        return Ok((0..rows)
            .map(|r| velox_core::backend::top_k_row(&host[r * row_len..r * row_len + limit], k))
            .collect());
    }
    status(code, "portable top_k")?;
    Ok(top_k_pairs(&idx, &val, rows, k))
}

extern "C" {
    fn velox_portable_log_softmax_gather(
        x: *const f32,
        rows: i32,
        row_len: i64,
        limit: i32,
        ids: *const u32,
        n: i32,
        out: *mut f32,
    ) -> i32;
}

pub fn log_softmax_gather(
    x: &CudaBuffer,
    rows: usize,
    row_len: usize,
    limit: usize,
    ids: &[u32],
) -> Result<Vec<f32>> {
    check::log_softmax_gather(x.len(), rows, row_len, limit, ids.len())?;
    let mut out = vec![0f32; rows * ids.len()];
    if rows == 0 {
        return Ok(out);
    }
    // SAFETY: x holds rows * row_len values (checked); out holds rows * ids.len() entries.
    status(
        unsafe {
            velox_portable_log_softmax_gather(
                x.as_ptr(),
                to_i32("rows", rows)?,
                row_len as i64,
                to_i32("limit", limit)?,
                ids.as_ptr(),
                to_i32("ids", ids.len())?,
                out.as_mut_ptr(),
            )
        },
        "portable log_softmax_gather",
    )?;
    Ok(out)
}

extern "C" {
    fn velox_portable_concat_cols(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        rows: i64,
        a_cols: i32,
        b_cols: i32,
    ) -> i32;
}

pub fn concat_cols(
    a: &CudaBuffer,
    b: &CudaBuffer,
    out: &mut CudaBuffer,
    rows: usize,
    a_cols: usize,
    b_cols: usize,
) -> Result<()> {
    check::concat_cols(a.len(), b.len(), out.len(), rows, a_cols, b_cols)?;
    // SAFETY: extents validated above.
    status(
        unsafe {
            velox_portable_concat_cols(
                a.as_ptr(),
                b.as_ptr(),
                out.as_mut_ptr(),
                rows as i64,
                to_i32("a_cols", a_cols)?,
                to_i32("b_cols", b_cols)?,
            )
        },
        "portable concat_cols",
    )
}

extern "C" {
    fn velox_portable_split_cols(
        src: *const f32,
        rows: i64,
        src_cols: i32,
        ptrs: *const *mut f32,
        offs: *const i32,
        cols: *const i32,
        n: i32,
    ) -> i32;
    fn velox_portable_swiglu(
        src: *const f32,
        rows: i64,
        src_cols: i32,
        gate: i32,
        up: i32,
        width: i32,
        out: *mut f32,
    ) -> i32;
}

pub fn split_cols(
    src: &CudaBuffer,
    rows: usize,
    src_cols: usize,
    outs: &mut [(&mut CudaBuffer, usize, usize)],
) -> Result<()> {
    let dims: Vec<(usize, usize, usize)> = outs.iter().map(|o| (o.0.len(), o.1, o.2)).collect();
    check::split_cols(src.len(), rows, src_cols, &dims)?;
    for group in outs.chunks_mut(4) {
        let ptrs: Vec<*mut f32> = group.iter_mut().map(|o| o.0.as_mut_ptr()).collect();
        let offs: Vec<i32> = group.iter().map(|o| o.1 as i32).collect();
        let cols: Vec<i32> = group.iter().map(|o| o.2 as i32).collect();
        // SAFETY: extents validated above; the kernel writes only inside each output.
        status(
            unsafe {
                velox_portable_split_cols(
                    src.as_ptr(),
                    rows as i64,
                    to_i32("src_cols", src_cols)?,
                    ptrs.as_ptr(),
                    offs.as_ptr(),
                    cols.as_ptr(),
                    group.len() as i32,
                )
            },
            "portable split_cols",
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn swiglu(
    src: &CudaBuffer,
    rows: usize,
    src_cols: usize,
    gate: usize,
    up: usize,
    width: usize,
    out: &mut CudaBuffer,
) -> Result<()> {
    check::swiglu(src.len(), rows, src_cols, gate, up, width, out.len())?;
    // SAFETY: extents validated above.
    status(
        unsafe {
            velox_portable_swiglu(
                src.as_ptr(),
                rows as i64,
                to_i32("src_cols", src_cols)?,
                gate as i32,
                up as i32,
                to_i32("width", width)?,
                out.as_mut_ptr(),
            )
        },
        "portable swiglu",
    )
}

extern "C" {
    fn velox_portable_attention_block(
        q: *const f32,
        k_ctx: *const f32,
        v_ctx: *const f32,
        k_blk: *const f32,
        v_blk: *const f32,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        pos0: i64,
        ctx_lo: i64,
        window: i32,
        ring: i32,
        causal: i32,
        params: *const i64,
    ) -> i32;
    fn velox_portable_attention_block_sessions(
        q: *const f32,
        k_blk: *const f32,
        v_blk: *const f32,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        window: i32,
        ring: i32,
        causal: i32,
        sequences: i32,
        params: *const i64,
    ) -> i32;
    fn velox_portable_prev_gate(
        packed: *const f32,
        bias: *const f32,
        out: *mut f32,
        rows: i64,
        rank: i32,
        block: i32,
    ) -> i32;
    fn velox_portable_rms_residual_add(
        x: *mut f32,
        delta: *const f32,
        rms: *mut f32,
        rows: i32,
        cols: i32,
        block: i32,
    ) -> i32;
    fn velox_portable_dyn_conv(
        x: *const f32,
        base: *const f32,
        delta: *const f32,
        out: *mut f32,
        rows: i32,
        channels: i32,
        group: i32,
        side: i32,
        accumulate: i32,
        block: i32,
    ) -> i32;
    fn velox_portable_rope_cos_sin(
        pos: *const u32,
        rows: i32,
        head_dim: i32,
        theta: f32,
        table: *mut f32,
    ) -> i32;
    fn velox_portable_qk_norm_rope_kv(
        qkv: *const f32,
        qn: *const f32,
        kn: *const f32,
        table: *const f32,
        q_out: *mut f32,
        kp: *mut f32,
        vp: *mut f32,
        dst: *const u32,
        rows: i32,
        heads: i32,
        kv_heads: i32,
        d: i32,
        eps: f32,
    ) -> i32;
    fn velox_portable_kv_scatter(
        k: *const f32,
        v: *const f32,
        kp: *mut f32,
        vp: *mut f32,
        dst: *const u32,
        rows: i32,
        row: i32,
    ) -> i32;
    fn velox_portable_attention_ranges(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        ranges: *const u32,
        rows: i32,
        heads: i32,
        kv_heads: i32,
        d: i32,
    ) -> i32;
    fn velox_portable_im2col_3x3s2(
        x: *const f32,
        y: *mut f32,
        images: i32,
        h: i32,
        w: i32,
        c: i32,
    ) -> i32;
    fn velox_portable_conv2d_f16(
        x: *const f32,
        w: *const c_void,
        bias: *const f32,
        y: *mut f32, scratch: *mut c_void,
        images: i32,
        h: i32,
        wid: i32,
        cin: i32,
        cout: i32,
        kh: i32,
        kw: i32,
        sh: i32,
        sw: i32,
        ph: i32,
        pw: i32,
        groups: i32,
        ho: i32,
        wo: i32,
    ) -> i32;
    fn velox_portable_conv2d(
        x: *const f32,
        w: *const f32,
        bias: *const f32,
        y: *mut f32,
        images: i32,
        h: i32,
        wid: i32,
        cin: i32,
        cout: i32,
        kh: i32,
        kw: i32,
        sh: i32,
        sw: i32,
        ph: i32,
        pw: i32,
        groups: i32,
        ho: i32,
        wo: i32,
    ) -> i32;
    fn velox_portable_max_pool2d(
        x: *const f32,
        y: *mut f32,
        images: i32,
        h: i32,
        w: i32,
        c: i32,
        kh: i32,
        kw: i32,
        sh: i32,
        sw: i32,
        ph: i32,
        pw: i32,
        ho: i32,
        wo: i32,
    ) -> i32;
    fn velox_portable_upsample_bilinear(
        x: *const f32,
        y: *mut f32,
        images: i32,
        h: i32,
        w: i32,
        c: i32,
        scale: i32,
    ) -> i32;
    fn velox_portable_deform_sample(
        x: *const f32,
        offsets: *const f32,
        y: *mut f32,
        h: i32,
        w: i32,
        c: i32,
        groups: i32,
    ) -> i32;
    fn velox_portable_activate(x: *const f32, y: *mut f32, n: i64, f: i32) -> i32;
    fn velox_portable_transpose_heads(
        x: *const f32,
        y: *mut f32,
        rows: i64,
        a: i32,
        b: i32,
        dim: i32,
    ) -> i32;
    fn velox_portable_copy2d(
        src: *const f32,
        src_stride: i64,
        dst: *mut f32,
        dst_stride: i64,
        rows: i64,
        cols: i64,
    ) -> i32;
    fn velox_portable_copy2d_param(
        src: *const f32,
        src_stride: i64,
        dst: *mut f32,
        dst_stride: i64,
        rows: i64,
        cols: i64,
        params: *const i64,
    ) -> i32;
    fn velox_portable_argmax_to(x: *const f32, row_len: i64, limit: i32, dst: *mut u32) -> i32;
    fn velox_portable_argmax_rows_to(
        x: *const f32,
        rows: i32,
        row_len: i64,
        limit: i32,
        dst: *mut u32,
    ) -> i32;
    fn velox_portable_sample_to(
        x: *const f32,
        limit: i32,
        k: i32,
        inv_t: f32,
        seed_counter: *const std::ffi::c_void,
        dst: *mut u32,
    ) -> i32;
    fn velox_portable_repetition_penalty_ids(
        x: *mut f32,
        len: i32,
        ids: *const u32,
        count: *const std::ffi::c_void,
        penalty: f32,
    ) -> i32;
    fn velox_portable_fetch_u32_begin(src: *const u32, slot: i32) -> i32;
    fn velox_portable_fetch_u32_wait(slot: i32, out: *mut u32) -> i32;
    fn velox_portable_conv1d_silu_sessions(
        x: *const f32,
        w: *const f32,
        windows: *const Sessions,
        out: *mut f32,
        channels: i32,
        width: i32,
        pp: *const i64,
    ) -> i32;
    fn velox_portable_copy_segs(segs: *const CopySeg, n: i32) -> i32;
    fn velox_portable_copy_param(
        src: *const f32,
        dst: *mut f32,
        len: i64,
        params: *const i64,
    ) -> i32;
}

#[allow(clippy::too_many_arguments)]
pub fn attention_block(
    q: &CudaBuffer,
    k_ctx: &CudaBuffer,
    v_ctx: &CudaBuffer,
    k_blk: &CudaBuffer,
    v_blk: &CudaBuffer,
    out: &mut CudaBuffer,
    s: BlockAttnShape,
) -> Result<()> {
    check::attention_block(
        q.len(),
        k_ctx.len(),
        v_ctx.len(),
        k_blk.len(),
        v_blk.len(),
        out.len(),
        &s,
    )?;
    // Graph steps stage the positions and the context rings: a recording serves any sequence.
    let Some(params) = graph_params(&[
        s.pos0 as i64,
        s.ctx_lo as i64,
        k_ctx.as_ptr() as i64,
        v_ctx.as_ptr() as i64,
    ])?
    else {
        return Ok(());
    };
    // SAFETY: extents validated above.
    status(
        unsafe {
            velox_portable_attention_block(
                q.as_ptr(),
                k_ctx.as_ptr(),
                v_ctx.as_ptr(),
                k_blk.as_ptr(),
                v_blk.as_ptr(),
                out.as_mut_ptr(),
                to_i32("tokens", s.tokens)?,
                to_i32("heads", s.heads)?,
                to_i32("kv_heads", s.kv_heads)?,
                to_i32("head_dim", s.head_dim)?,
                s.pos0 as i64,
                s.ctx_lo as i64,
                to_i32("window", s.window)?,
                to_i32("ring", s.ring)?,
                i32::from(s.causal),
                params,
            )
        },
        "portable attention_block",
    )
}

/// The shapes `velox_portable_attention_block_sessions` takes.
pub fn serves_attention_block_sessions(s: &BlockAttnShape) -> bool {
    (1..=16).contains(&s.tokens)
        && s.head_dim <= 256
        && s.head_dim.is_multiple_of(32)
        && s.kv_heads > 0
        && s.heads.is_multiple_of(s.kv_heads)
        && s.heads / s.kv_heads > 1
}

pub fn attention_block_sessions(
    q: &CudaBuffer,
    windows: &[BlockWindow<'_, CudaBuffer>],
    k_blk: &CudaBuffer,
    v_blk: &CudaBuffer,
    out: &mut CudaBuffer,
    s: BlockAttnShape,
) -> Result<()> {
    let n = windows.len();
    if n == 0 || n * s.tokens > 65535 || !serves_attention_block_sessions(&s) {
        return Err(Error::Unsupported(format!("attention_block_sessions: {n} blocks of {s:?}")));
    }
    let mut table = Vec::with_capacity(4 * n);
    for w in windows {
        // Each block's rows are an n-th of the shared buffers.
        check::attention_block(
            q.len() / n,
            w.k_ctx.len(),
            w.v_ctx.len(),
            k_blk.len() / n,
            v_blk.len() / n,
            out.len() / n,
            &BlockAttnShape { pos0: w.pos0, ctx_lo: w.ctx_lo, ..s },
        )?;
        table.extend([w.pos0 as i64, w.ctx_lo as i64, w.k_ctx.as_ptr() as i64, w.v_ctx.as_ptr() as i64]);
    }
    // Staged outside graphs too: the kernel reads every sequence's context from the table.
    let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
    let params = stage(&bytes)?.cast::<i64>();
    if graph_mode() == GraphMode::Replay {
        return Ok(());
    }
    // SAFETY: extents validated above; params holds four values per block.
    status(
        unsafe {
            velox_portable_attention_block_sessions(
                q.as_ptr(),
                k_blk.as_ptr(),
                v_blk.as_ptr(),
                out.as_mut_ptr(),
                to_i32("tokens", s.tokens)?,
                to_i32("heads", s.heads)?,
                to_i32("kv_heads", s.kv_heads)?,
                to_i32("head_dim", s.head_dim)?,
                to_i32("window", s.window)?,
                to_i32("ring", s.ring)?,
                i32::from(s.causal),
                to_i32("sequences", n)?,
                params,
            )
        },
        "portable attention_block_sessions",
    )
}

pub fn prev_gate(
    packed: &CudaBuffer,
    bias: &CudaBuffer,
    out: &mut CudaBuffer,
    s: PrevGateShape,
) -> Result<()> {
    check::prev_gate(packed.len(), bias.len(), out.len(), &s)?;
    // SAFETY: extents validated above.
    status(
        unsafe {
            velox_portable_prev_gate(
                packed.as_ptr(),
                bias.as_ptr(),
                out.as_mut_ptr(),
                s.rows as i64,
                to_i32("rank", s.rank)?,
                to_i32("block", s.block)?,
            )
        },
        "portable prev_gate",
    )
}

pub fn rms_residual_add(
    x: &mut CudaBuffer,
    delta: &CudaBuffer,
    rms: &mut CudaBuffer,
    s: RmsResidualShape,
) -> Result<()> {
    check::rms_residual(x.len(), delta.len(), rms.len(), &s)?;
    // SAFETY: extents validated above.
    status(
        unsafe {
            velox_portable_rms_residual_add(
                x.as_mut_ptr(),
                delta.as_ptr(),
                rms.as_mut_ptr(),
                to_i32("rows", s.rows)?,
                to_i32("cols", s.cols)?,
                to_i32("block", s.block)?,
            )
        },
        "portable rms_residual_add",
    )
}

pub fn dyn_conv(
    x: &CudaBuffer,
    base: &CudaBuffer,
    delta: &CudaBuffer,
    out: &mut CudaBuffer,
    s: DynConvShape,
) -> Result<()> {
    check::dyn_conv(x.len(), base.len(), delta.len(), out.len(), &s)?;
    // SAFETY: extents validated above.
    status(
        unsafe {
            velox_portable_dyn_conv(
                x.as_ptr(),
                base.as_ptr(),
                delta.as_ptr(),
                out.as_mut_ptr(),
                to_i32("rows", s.rows)?,
                to_i32("channels", s.channels)?,
                to_i32("group", s.group)?,
                s.side as i32,
                i32::from(s.accumulate),
                to_i32("block", s.block_rows())?,
            )
        },
        "portable dyn_conv",
    )
}

pub fn rope_cos_sin(
    positions: &[u32],
    head_dim: usize,
    theta: f32,
    table: &mut CudaBuffer,
) -> Result<()> {
    check::rope_cos_sin(table.len(), positions.len(), head_dim)?;
    let bytes: Vec<u8> = positions.iter().flat_map(|p| p.to_le_bytes()).collect();
    let pos = stage(&bytes)?;
    if graph_mode() == GraphMode::Replay {
        return Ok(());
    }
    // SAFETY: the table holds positions.len() * head_dim values (checked); pos holds the positions.
    status(
        unsafe {
            velox_portable_rope_cos_sin(
                pos.cast(),
                to_i32("rows", positions.len())?,
                to_i32("head_dim", head_dim)?,
                theta,
                table.as_mut_ptr(),
            )
        },
        "portable rope_cos_sin",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_kv(
    qkv: &CudaBuffer,
    qn: &CudaBuffer,
    kn: &CudaBuffer,
    table: &CudaBuffer,
    q_out: &mut CudaBuffer,
    kp: &mut CudaBuffer,
    vp: &mut CudaBuffer,
    dst: &[u32],
    s: QkvRopeShape,
) -> Result<()> {
    check::qk_norm_rope_kv(
        [
            qkv.len(),
            qn.len(),
            kn.len(),
            table.len(),
            q_out.len(),
            kp.len(),
            vp.len(),
        ],
        dst,
        &s,
    )?;
    let bytes: Vec<u8> = dst.iter().flat_map(|p| p.to_le_bytes()).collect();
    let d = stage(&bytes)?;
    if graph_mode() == GraphMode::Replay {
        return Ok(());
    }
    if s.kv != KvFormat::F32 {
        // SAFETY: extents (in the pool format) validated above; d holds rows u32 destinations.
        return status(
            unsafe {
                velox_portable_qk_norm_rope_kvq(
                    qkv.as_ptr(),
                    qn.as_ptr(),
                    kn.as_ptr(),
                    table.as_ptr(),
                    q_out.as_mut_ptr(),
                    kp.as_mut_ptr().cast(),
                    vp.as_mut_ptr().cast(),
                    d.cast(),
                    to_i32("rows", s.rows)?,
                    to_i32("heads", s.heads)?,
                    to_i32("kv_heads", s.kv_heads)?,
                    to_i32("head_dim", s.head_dim)?,
                    s.eps,
                    kv_format_code(s.kv),
                    hadamard_norm(s.head_dim),
                )
            },
            "portable qk_norm_rope_kvq",
        );
    }
    // SAFETY: extents validated above; d holds rows u32 destinations inside the pools.
    status(
        unsafe {
            velox_portable_qk_norm_rope_kv(
                qkv.as_ptr(),
                qn.as_ptr(),
                kn.as_ptr(),
                table.as_ptr(),
                q_out.as_mut_ptr(),
                kp.as_mut_ptr(),
                vp.as_mut_ptr(),
                d.cast(),
                to_i32("rows", s.rows)?,
                to_i32("heads", s.heads)?,
                to_i32("kv_heads", s.kv_heads)?,
                to_i32("head_dim", s.head_dim)?,
                s.eps,
            )
        },
        "portable qk_norm_rope_kv",
    )
}

pub fn kv_scatter(
    k: &CudaBuffer,
    v: &CudaBuffer,
    kp: &mut CudaBuffer,
    vp: &mut CudaBuffer,
    dst: &[u32],
    s: PoolShape,
) -> Result<()> {
    check::kv_scatter(k.len(), v.len(), kp.len(), vp.len(), dst, &s)?;
    let bytes: Vec<u8> = dst.iter().flat_map(|p| p.to_le_bytes()).collect();
    let d = stage(&bytes)?;
    if graph_mode() == GraphMode::Replay {
        return Ok(());
    }
    // SAFETY: extents validated above; d holds rows u32 destinations inside the pools.
    status(
        unsafe {
            velox_portable_kv_scatter(
                k.as_ptr(),
                v.as_ptr(),
                kp.as_mut_ptr(),
                vp.as_mut_ptr(),
                d.cast(),
                to_i32("rows", s.rows)?,
                to_i32("row", s.kv_heads * s.head_dim)?,
            )
        },
        "portable kv_scatter",
    )
}

pub fn attention_ranges(
    q: &CudaBuffer,
    kp: &CudaBuffer,
    vp: &CudaBuffer,
    out: &mut CudaBuffer,
    ranges: &[(u32, u32)],
    s: PoolShape,
) -> Result<()> {
    check::attention_ranges(q.len(), kp.len(), vp.len(), out.len(), ranges, &s)?;
    let bytes: Vec<u8> = ranges
        .iter()
        .flat_map(|&(a, b)| a.to_le_bytes().into_iter().chain(b.to_le_bytes()))
        .collect();
    let r = stage(&bytes)?;
    if graph_mode() == GraphMode::Replay {
        return Ok(());
    }
    if s.kv != KvFormat::F32 {
        // SAFETY: extents (in the pool format) and ranges validated above.
        return status(
            unsafe {
                velox_portable_attention_ranges_kvq(
                    q.as_ptr(),
                    kp.as_ptr().cast(),
                    vp.as_ptr().cast(),
                    out.as_mut_ptr(),
                    r.cast(),
                    to_i32("rows", s.rows)?,
                    to_i32("heads", s.heads)?,
                    to_i32("kv_heads", s.kv_heads)?,
                    to_i32("head_dim", s.head_dim)?,
                    kv_format_code(s.kv),
                    hadamard_norm(s.head_dim),
                )
            },
            "portable attention_ranges_kvq",
        );
    }
    // SAFETY: extents and ranges validated above; r holds rows (start, len) pairs.
    status(
        unsafe {
            velox_portable_attention_ranges(
                q.as_ptr(),
                kp.as_ptr(),
                vp.as_ptr(),
                out.as_mut_ptr(),
                r.cast(),
                to_i32("rows", s.rows)?,
                to_i32("heads", s.heads)?,
                to_i32("kv_heads", s.kv_heads)?,
                to_i32("head_dim", s.head_dim)?,
            )
        },
        "portable attention_ranges",
    )
}

extern "C" {
    fn velox_portable_attention_seqs_tile_rows() -> i32;
    fn velox_portable_attention_seqs(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        tiles: *const u32,
        n_tiles: i32,
        heads: i32,
        kv_heads: i32,
        d: i32,
    ) -> i32;
}

/// The kernel's query tiles of `rows` rows over `seqs`: `(first row, end row, sequence start,
/// prefix start, prefix end)` each, never crossing a sequence.
pub fn seqs_tiles(seqs: &[PrefixSeq], rows: u32) -> Vec<u32> {
    let mut t = Vec::new();
    for sq in seqs {
        let mut a = sq.start;
        while a < sq.end {
            let e = (a + rows).min(sq.end);
            t.extend([a, e, sq.start, sq.prefix_start, sq.prefix_start + sq.prefix_len]);
            a = e;
        }
    }
    t
}

/// `starts` (sequence boundaries) as sequences without a prefix.
fn plain_seqs(starts: &[u32]) -> Vec<PrefixSeq> {
    starts
        .windows(2)
        .map(|w| PrefixSeq { start: w[0], end: w[1], prefix_start: 0, prefix_len: 0 })
        .collect()
}

/// Runs the tiled kernel over `seqs`; `Ok(false)` when it has no kernel for the head size.
fn seqs_kernel(q: &CudaBuffer, k: &CudaBuffer, v: &CudaBuffer, out: &mut CudaBuffer, seqs: &[PrefixSeq], s: SeqsAttnShape) -> Result<bool> {
    // SAFETY: a constant.
    let rows = unsafe { velox_portable_attention_seqs_tile_rows() } as u32;
    let tiles = seqs_tiles(seqs, rows);
    let bytes: Vec<u8> = tiles.iter().flat_map(|x| x.to_le_bytes()).collect();
    let t = stage(&bytes)?;
    if graph_mode() == GraphMode::Replay {
        return Ok(true);
    }
    // SAFETY: extents and sequences validated by the caller; t holds the tiles, each inside one
    // sequence, prefixes inside the call's rows.
    let r = unsafe {
        velox_portable_attention_seqs(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            out.as_mut_ptr(),
            t.cast(),
            to_i32("tiles", tiles.len() / 5)?,
            to_i32("heads", s.heads)?,
            to_i32("kv_heads", s.kv_heads)?,
            to_i32("head_dim", s.head_dim)?,
        )
    };
    if r != -1 {
        status(r, "portable attention_seqs")?;
        return Ok(true);
    }
    Ok(false)
}

/// Causal attention of sequences packed back to back (see
/// [`velox_core::Backend::attention_causal_seqs`]): tiled FP32 kernel for head_dim 64 and 128,
/// [`attention_ranges`] over the call's own rows otherwise.
pub fn attention_causal_seqs(
    q: &CudaBuffer,
    k: &CudaBuffer,
    v: &CudaBuffer,
    out: &mut CudaBuffer,
    starts: &[u32],
    s: SeqsAttnShape,
) -> Result<()> {
    check::attention_causal_seqs(q.len(), k.len(), v.len(), out.len(), starts, &s)?;
    if seqs_kernel(q, k, v, out, &plain_seqs(starts), s)? {
        return Ok(());
    }
    let pool = PoolShape {
        rows: s.tokens,
        heads: s.heads,
        kv_heads: s.kv_heads,
        head_dim: s.head_dim,
        pool_rows: s.tokens,
        kv: KvFormat::F32,
    };
    attention_ranges(q, k, v, out, &velox_core::backend::causal_seqs_ranges(starts), pool)
}

/// Packed sequences continuing shared prefixes (see
/// [`velox_core::Backend::attention_prefix_seqs`]): the same tiled FP32 kernel, which first runs
/// a tile's prefix keys; head sizes without it take the host default.
pub fn attention_prefix_seqs(
    q: &CudaBuffer,
    k: &CudaBuffer,
    v: &CudaBuffer,
    out: &mut CudaBuffer,
    seqs: &[PrefixSeq],
    s: SeqsAttnShape,
) -> Result<bool> {
    check::attention_prefix_seqs(q.len(), k.len(), v.len(), out.len(), seqs, &s)?;
    seqs_kernel(q, k, v, out, seqs, s)
}

pub fn im2col_3x3s2(x: &CudaBuffer, y: &mut CudaBuffer, s: Im2colShape) -> Result<()> {
    check::im2col_3x3s2(x.len(), y.len(), &s)?;
    // SAFETY: both buffers hold the shape's values (checked).
    status(
        unsafe {
            velox_portable_im2col_3x3s2(
                x.as_ptr(),
                y.as_mut_ptr(),
                to_i32("images", s.images)?,
                to_i32("h", s.h)?,
                to_i32("w", s.w)?,
                to_i32("c", s.c)?,
            )
        },
        "portable im2col_3x3s2",
    )
}

pub fn conv2d(
    x: &CudaBuffer,
    w: &CudaBuffer,
    bias: Option<&CudaBuffer>,
    y: &mut CudaBuffer,
    s: Conv2dShape,
) -> Result<()> {
    check::conv2d(x.len(), w.len(), bias.map(|b| b.len()), y.len(), &s)?;
    let dim = |name, v| to_i32(name, v);
    // SAFETY: every buffer holds the shape's values (checked); a null bias means none.
    status(
        unsafe {
            velox_portable_conv2d(
                x.as_ptr(),
                w.as_ptr(),
                bias.map_or(std::ptr::null(), |b| b.as_ptr()),
                y.as_mut_ptr(),
                dim("images", s.images)?,
                dim("h", s.h)?,
                dim("w", s.w)?,
                dim("c_in", s.c_in)?,
                dim("c_out", s.c_out)?,
                dim("kh", s.kernel[0])?,
                dim("kw", s.kernel[1])?,
                dim("sh", s.stride[0])?,
                dim("sw", s.stride[1])?,
                dim("ph", s.pad[0])?,
                dim("pw", s.pad[1])?,
                dim("groups", s.groups)?,
                dim("out_h", s.out_h())?,
                dim("out_w", s.out_w())?,
            )
        },
        "portable conv2d",
    )
}

/// [`conv2d`] in FP16; the input is rounded into a scratch buffer first.
pub fn conv2d_f16(
    x: &CudaBuffer,
    w: &CudaBuffer,
    bias: Option<&CudaBuffer>,
    y: &mut CudaBuffer,
    s: Conv2dShape,
) -> Result<()> {
    check::conv2d_f16(x.len(), w.len(), bias.map(|b| b.len()), y.len(), &s)?;
    let dim = |name, v| to_i32(name, v);
    let mut scratch = CudaBuffer::new(s.in_len().div_ceil(2))?;
    // SAFETY: every buffer holds the shape's values (checked); a null bias means none.
    status(
        unsafe {
            velox_portable_conv2d_f16(
                x.as_ptr(),
                w.as_ptr().cast(),
                bias.map_or(std::ptr::null(), |b| b.as_ptr()),
                y.as_mut_ptr(),
                scratch.as_mut_ptr().cast(),
                dim("images", s.images)?,
                dim("h", s.h)?,
                dim("w", s.w)?,
                dim("c_in", s.c_in)?,
                dim("c_out", s.c_out)?,
                dim("kh", s.kernel[0])?,
                dim("kw", s.kernel[1])?,
                dim("sh", s.stride[0])?,
                dim("sw", s.stride[1])?,
                dim("ph", s.pad[0])?,
                dim("pw", s.pad[1])?,
                dim("groups", s.groups)?,
                dim("out_h", s.out_h())?,
                dim("out_w", s.out_w())?,
            )
        },
        "portable conv2d",
    )
}

pub fn max_pool2d(x: &CudaBuffer, y: &mut CudaBuffer, s: Conv2dShape) -> Result<()> {
    check::max_pool2d(x.len(), y.len(), &s)?;
    // SAFETY: both buffers hold the shape's values (checked).
    status(
        unsafe {
            velox_portable_max_pool2d(
                x.as_ptr(),
                y.as_mut_ptr(),
                to_i32("images", s.images)?,
                to_i32("h", s.h)?,
                to_i32("w", s.w)?,
                to_i32("c", s.c_in)?,
                to_i32("kh", s.kernel[0])?,
                to_i32("kw", s.kernel[1])?,
                to_i32("sh", s.stride[0])?,
                to_i32("sw", s.stride[1])?,
                to_i32("ph", s.pad[0])?,
                to_i32("pw", s.pad[1])?,
                to_i32("out_h", s.out_h())?,
                to_i32("out_w", s.out_w())?,
            )
        },
        "portable max_pool2d",
    )
}

pub fn upsample_bilinear(x: &CudaBuffer, y: &mut CudaBuffer, s: UpsampleShape) -> Result<()> {
    check::upsample_bilinear(x.len(), y.len(), &s)?;
    // SAFETY: both buffers hold the shape's values (checked).
    status(
        unsafe {
            velox_portable_upsample_bilinear(
                x.as_ptr(),
                y.as_mut_ptr(),
                to_i32("images", s.images)?,
                to_i32("h", s.h)?,
                to_i32("w", s.w)?,
                to_i32("c", s.c)?,
                to_i32("scale", s.scale)?,
            )
        },
        "portable upsample_bilinear",
    )
}

pub fn deform_sample(
    x: &CudaBuffer,
    offsets: &CudaBuffer,
    y: &mut CudaBuffer,
    s: DeformShape,
) -> Result<()> {
    check::deform_sample(x.len(), offsets.len(), y.len(), &s)?;
    // SAFETY: every buffer holds the shape's values (checked).
    status(
        unsafe {
            velox_portable_deform_sample(
                x.as_ptr(),
                offsets.as_ptr(),
                y.as_mut_ptr(),
                to_i32("h", s.h)?,
                to_i32("w", s.w)?,
                to_i32("c", s.c)?,
                to_i32("groups", s.groups)?,
            )
        },
        "portable deform_sample",
    )
}

pub fn activate(x: &CudaBuffer, y: &mut CudaBuffer, f: Activation, n: usize) -> Result<()> {
    check::activate(x.len(), y.len(), n)?;
    let f = match f {
        Activation::Relu => 0,
        Activation::Hardswish => 1,
        Activation::Sigmoid => 2,
    };
    // SAFETY: both buffers hold `n` values (checked).
    status(
        unsafe { velox_portable_activate(x.as_ptr(), y.as_mut_ptr(), n as i64, f) },
        "portable activate",
    )
}

pub fn transpose_heads(
    x: &CudaBuffer,
    y: &mut CudaBuffer,
    rows: usize,
    a: usize,
    b: usize,
    dim: usize,
) -> Result<()> {
    check::transpose_heads(x.len(), y.len(), rows, a, b, dim)?;
    // SAFETY: both buffers hold rows * a * b * dim values (checked).
    status(
        unsafe {
            velox_portable_transpose_heads(
                x.as_ptr(),
                y.as_mut_ptr(),
                rows as i64,
                to_i32("a", a)?,
                to_i32("b", b)?,
                to_i32("dim", dim)?,
            )
        },
        "portable transpose_heads",
    )
}

pub fn copy2d(src: &CudaBuffer, dst: &mut CudaBuffer, s: Copy2dShape) -> Result<()> {
    check::copy2d(src.len(), dst.len(), &s)?;
    if s.rows == 0 || s.cols == 0 {
        return Ok(());
    }
    if graph_mode() != GraphMode::None {
        let Some(params) = graph_params(&[s.src_offset as i64, s.dst_offset as i64])? else {
            return Ok(());
        };
        // SAFETY: both strided ranges validated above; the kernel adds the staged offsets.
        return status(
            unsafe {
                velox_portable_copy2d_param(
                    src.as_ptr(),
                    s.src_stride as i64,
                    dst.as_mut_ptr(),
                    s.dst_stride as i64,
                    s.rows as i64,
                    s.cols as i64,
                    params,
                )
            },
            "portable copy2d",
        );
    }
    // SAFETY: both strided ranges validated above, so the offset pointers are in bounds.
    status(
        unsafe {
            velox_portable_copy2d(
                src.as_ptr().add(s.src_offset),
                s.src_stride as i64,
                dst.as_mut_ptr().add(s.dst_offset),
                s.dst_stride as i64,
                s.rows as i64,
                s.cols as i64,
            )
        },
        "portable copy2d",
    )
}

/// Per-call values of an op inside a graph step: staged into the step's region, so a replay
/// refreshes them without re-recording. `Ok(None)` means the step is a replay and the caller
/// must return without launching; outside graphs the result is a null pointer (values are
/// passed by value).
pub fn graph_params(values: &[i64]) -> Result<Option<*const i64>> {
    match graph_mode() {
        GraphMode::None => Ok(Some(std::ptr::null())),
        mode => {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let p = stage(&bytes)?.cast::<i64>();
            Ok((mode == GraphMode::Capture).then_some(p))
        }
    }
}

/// Context length a graph step sizes attention grids for: its power-of-two bucket, so steps
/// within a bucket share a recording (the model's graph keys carry the same bucket).
pub fn kv_bucket(kv_len: usize) -> usize {
    velox_core::graph_kv_keys(kv_len)
}

/// The keys an attention grid covers: inside a static graph step, the KV bucket its key carries
/// (bits 24..40, see `Backend::graph`; several sequences of one step share the largest),
/// otherwise the bucket of `kv_len`.
pub fn kv_grid(kv_len: usize) -> usize {
    kv_bucket(kv_len).max(crate::static_kv_bucket().unwrap_or(0))
}

fn state_format_code(f: StateFormat) -> i32 {
    match f {
        StateFormat::F32 => 0,
        StateFormat::Bf16 => 1,
        StateFormat::Nvfp4 => 2,
    }
}

/// Packs an f32 recurrent state; see `Backend::state_pack`. `dst` may be mapped host memory.
pub fn state_pack(
    src: &CudaBuffer,
    dst: &mut CudaBuffer,
    n: usize,
    fmt: StateFormat,
) -> Result<()> {
    check::state_pack(src.len(), dst.len(), n, fmt)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_state_pack(
                src.as_ptr(),
                dst.as_mut_ptr().cast(),
                n as i64,
                state_format_code(fmt),
            )
        },
        "portable state_pack",
    )
}

/// Unpacks a recurrent state to f32; see `Backend::state_unpack`. `src` may be mapped host memory.
pub fn state_unpack(
    src: &CudaBuffer,
    dst: &mut CudaBuffer,
    n: usize,
    fmt: StateFormat,
) -> Result<()> {
    check::state_unpack(src.len(), dst.len(), n, fmt)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_state_unpack(
                src.as_ptr().cast(),
                dst.as_mut_ptr(),
                n as i64,
                state_format_code(fmt),
            )
        },
        "portable state_unpack",
    )
}

/// Decodes cache rows to the f32 rows they represent; see `Backend::kv_load`.
pub fn kv_load(
    k_cache: &CudaBuffer,
    v_cache: &CudaBuffer,
    k: &mut CudaBuffer,
    v: &mut CudaBuffer,
    s: KvStoreShape,
) -> Result<()> {
    check::kv_load(k_cache.len(), v_cache.len(), k.len(), v.len(), &s)?;
    // Inside a graph step the source rows are per-call values, as kv_store's destination: one
    // recording decodes whichever cache a replay names (DSpine's context rings of any sequence).
    let Some(params) = graph_params(&[
        s.pos0 as i64,
        k_cache.as_ptr() as i64,
        v_cache.as_ptr() as i64,
    ])?
    else {
        return Ok(());
    };
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_kv_load(
                k_cache.as_ptr().cast(),
                v_cache.as_ptr().cast(),
                k.as_mut_ptr(),
                v.as_mut_ptr(),
                to_i32("tokens", s.tokens)?,
                to_i32("kv_heads", s.kv_heads)?,
                to_i32("head_dim", s.head_dim)?,
                s.pos0 as i64,
                kv_format_code(s.format),
                hadamard_norm(s.head_dim),
                params,
            )
        },
        "portable kv_load",
    )
}

extern "C" {
    fn velox_portable_rms_norm_groups(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        rows: i32,
        groups: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
    fn velox_portable_silu(x: *mut f32, len: i64) -> i32;
    fn velox_portable_hc_mix(
        xn: *const f32,
        gate: *const f32,
        out: *mut f32,
        rows: i64,
        streams: i32,
        dim: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_hc_lo(
        r: *const f32,
        norm: *const f32,
        down: *const u8,
        dfmt: i32,
        dn: i64,
        drow0: i64,
        drows: i32,
        injw: *const u8,
        ifmt: i32,
        in_: i64,
        irow0: i64,
        irows: i32,
        xn: *mut f32,
        lo: *mut f32,
        inj: *mut f32,
        t: i32,
        streams: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_hc_mix_up(
        xn: *const f32,
        lo: *const f32,
        up: *const u8,
        fmt: i32,
        un: i64,
        urow0: i64,
        rank: i32,
        h: *mut f32,
        t: i32,
        streams: i32,
        dim: i32,
    ) -> i32;
    fn velox_portable_f32_to_bf16(src: *const f32, dst: *mut f32, n: i64) -> i32;
    fn velox_portable_bf16_to_f32(src: *const f32, dst: *mut f32, n: i64) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_hc_combine(
        res: *mut f32,
        y: *const f32,
        inj: *const f32,
        rows: i64,
        streams: i32,
        dim: i32,
        ld: i32,
        col: i32,
    ) -> i32;
    fn velox_portable_ple_gate(
        key: *const f32,
        q: *const f32,
        value: *const f32,
        out: *mut f32,
        rows: i32,
        streams: i32,
        dim: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_conv1d_dilated(
        x: *const f32,
        w: *const f32,
        state: *mut f32,
        out: *mut f32,
        tokens: i32,
        channels: i32,
        width: i32,
        dil: i32,
        params: *const i64,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_ple_mix(
        key_gv: *mut f32,
        r: *const f32,
        value: *const f32,
        norm_key: *const f32,
        norm_query: *const f32,
        norm_conv: *const f32,
        xn: *mut f32,
        rows: i32,
        streams: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_conv1d_dilated_add(
        x: *const f32,
        w: *const f32,
        state: *mut f32,
        r: *mut f32,
        gv: *const f32,
        tokens: i32,
        channels: i32,
        width: i32,
        dil: i32,
        params: *const i64,
    ) -> i32;
    fn velox_portable_sigmoid_scale_rows(
        x: *mut f32,
        gate: *const f32,
        rows: i64,
        dim: i32,
        goff: i64,
        gstride: i64,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_moe_route(
        logits: *const f32,
        ids: *mut f32,
        wts: *mut f32,
        counts: *mut f32,
        rows: i32,
        row_len: i32,
        experts: i32,
        k: i32,
    ) -> i32;
    fn velox_portable_moe_scratch(experts: i32, pairs: i32, width: i32, hidden: i32) -> i64;
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_moe_experts(
        x: *const f32,
        ids: *const f32,
        w: *const f32,
        records: *const u8,
        slots: *const u8,
        map: *const f32,
        record_bytes: i64,
        slot_bytes: i64,
        experts: i32,
        gate_fmt: i32,
        gate_off: i64,
        up_fmt: i32,
        up_off: i64,
        down_fmt: i32,
        down_off: i64,
        width: i32,
        hidden: i32,
        rows: i32,
        k: i32,
        y: *mut f32,
        scratch: *mut f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_qsa_pool(
        raw: *const c_void,
        w: *const f32,
        positions: *const f32,
        pooled: *mut c_void,
        block0: i32,
        blocks: i32,
        ratio: i32,
        dim: i32,
        rotary: i32,
        theta: f32,
        eps: f32,
        raw_off: i64,
        raw_stride: i64,
        pooled_off: i64,
        pooled_stride: i64,
        bf16: i32,
        pos_delta: i64,
        axes: i32,
        params: *const i64,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_kv_gather(
        k: *const c_void,
        v: *const c_void,
        k_far: *const c_void,
        v_far: *const c_void,
        sel: *const f32,
        k_out: *mut c_void,
        v_out: *mut c_void,
        sel_out: *mut f32,
        n: i64,
        row_slots: i32,
        split: i64,
        wide: i32,
        params: *const i64,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_store_rows_bf16(
        src: *const f32,
        dst: *mut c_void,
        rows: i32,
        dim: i32,
        row0: i64,
        stride: i64,
        offset: i64,
        params: *const i64,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_ple_embed(
        table: *const c_void,
        lut: *const f32,
        ctl: *const f32,
        ids: *const f32,
        ids_offset: i64,
        hist_in: *const f32,
        hist_out: *mut f32,
        out: *mut f32,
        tokens: i32,
        hpn: i32,
        row_dim: i32,
        eos: u32,
        rows: i64,
        shard_rows: i64,
        shard_stride: i64,
        rows_per_page: i32,
        row_bytes: i32,
        page_map_bytes: i64,
        cache_pages: i64,
        params: *const i64,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_ple_embed_ahead(
        table: *const c_void,
        lut: *const f32,
        ctl: *const f32,
        ids: *const f32,
        ids_offset: i64,
        hist_in: *const f32,
        hist_out: *mut f32,
        out: *mut f32,
        tokens: i32,
        hpn: i32,
        row_dim: i32,
        eos: u32,
        rows: i64,
        shard_rows: i64,
        shard_stride: i64,
        rows_per_page: i32,
        row_bytes: i32,
        page_map_bytes: i64,
        cache_pages: i64,
    ) -> i32;
    fn velox_portable_ple_join() -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_qsa_select_windows(
        q: *const f32,
        pooled: *const c_void,
        sel: *mut f32,
        scratch: *mut f32,
        tokens: i32,
        heads: i32,
        dim: i32,
        pos0: i32,
        ratio: i32,
        budget: i32,
        poff: i64,
        pstride: i64,
        bf16: i32,
        wlen: i32,
        wshift: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_qsa_select(
        q: *const f32,
        pooled: *const c_void,
        sel: *mut f32,
        scratch: *mut f32,
        tokens: i32,
        heads: i32,
        dim: i32,
        pos0: i32,
        ratio: i32,
        budget: i32,
        poff: i64,
        pstride: i64,
        bf16: i32,
        grid_blocks: i32,
        params: *const i64,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_portable_attention_sparse(
        q: *const f32,
        k: *const u8,
        v: *const u8,
        sel: *const f32,
        sel_len: i32,
        out: *mut f32,
        tokens: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        format: i32,
        norm: f32,
        params: *const i64,
        split: i32,
    ) -> i32;
}

#[allow(clippy::too_many_arguments)]
pub fn rms_norm_groups(
    x: &CudaBuffer,
    weight: &CudaBuffer,
    y: &mut CudaBuffer,
    rows: usize,
    groups: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    check::rms_norm_groups(x.len(), weight.len(), y.len(), rows, groups, dim)?;
    to_i32("rows * groups", rows * groups)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_rms_norm_groups(
                x.as_ptr(),
                weight.as_ptr(),
                y.as_mut_ptr(),
                to_i32("rows", rows)?,
                to_i32("groups", groups)?,
                to_i32("dim", dim)?,
                eps,
            )
        },
        "portable rms_norm_groups",
    )
}

pub fn silu(x: &mut CudaBuffer, len: usize) -> Result<()> {
    check::elementwise("silu", &[x.len()], len)?;
    // SAFETY: buffer extent validated above.
    status(
        unsafe { velox_portable_silu(x.as_mut_ptr(), len as i64) },
        "portable silu",
    )
}

pub fn hc_mix(
    xn: &CudaBuffer,
    gate: &CudaBuffer,
    out: &mut CudaBuffer,
    rows: usize,
    streams: usize,
    dim: usize,
) -> Result<()> {
    check::hc_mix(xn.len(), gate.len(), out.len(), rows, streams, dim)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_hc_mix(
                xn.as_ptr(),
                gate.as_ptr(),
                out.as_mut_ptr(),
                rows as i64,
                to_i32("streams", streams)?,
                to_i32("dim", dim)?,
            )
        },
        "portable hc_mix",
    )
}

/// Formats the fused hyper-connection kernels read: bf16 and FP8-row.
fn hc_format(f: WeightFormat) -> Option<i32> {
    matches!(f, WeightFormat::Bf16 | WeightFormat::Fp8RowBf16).then(|| format_code(f))
}

/// The fused [`velox_core::Backend::hc_lo`] kernel (rows <= 16, bf16 / FP8-row weights,
/// `dim % 16 == 0`, at most 8 streams). `Ok(false)`: the shape is outside the kernel, nothing ran.
pub fn hc_lo(
    r: &CudaBuffer,
    norm: &CudaBuffer,
    down: &WeightView<'_, CudaBuffer>,
    inject: Option<(&WeightView<'_, CudaBuffer>, &mut CudaBuffer)>,
    xn: &mut CudaBuffer,
    lo: &mut CudaBuffer,
    shape: HcPreShape,
) -> Result<bool> {
    check::hc_lo(
        r.len(),
        norm.len(),
        down,
        down.buf.len(),
        inject.as_ref().map(|(w, inj)| (*w, w.buf.len(), inj.len())),
        None,
        xn.len(),
        lo.len(),
        &shape,
    )?;
    let Some(dfmt) = hc_format(down.format) else {
        return Ok(false);
    };
    let (injw, ifmt, in_, irow0, irows, inj) = match inject {
        Some((w, inj)) => match hc_format(w.format) {
            Some(f) => (
                w.buf.as_ptr().cast::<u8>(),
                f,
                w.parent_rows as i64,
                w.row_begin as i64,
                to_i32("inject rows", w.rows)?,
                inj.as_mut_ptr(),
            ),
            None => return Ok(false),
        },
        None => (std::ptr::null(), 0, 0, 0, 0, std::ptr::null_mut()),
    };
    // SAFETY: buffer and weight extents validated above; the kernel reads rows < 16 of each.
    let code = unsafe {
        velox_portable_hc_lo(
            r.as_ptr(),
            norm.as_ptr(),
            down.buf.as_ptr().cast(),
            dfmt,
            down.parent_rows as i64,
            down.row_begin as i64,
            to_i32("down rows", down.rows)?,
            injw,
            ifmt,
            in_,
            irow0,
            irows,
            xn.as_mut_ptr(),
            lo.as_mut_ptr(),
            inj,
            to_i32("rows", shape.rows)?,
            to_i32("streams", shape.streams)?,
            to_i32("dim", shape.dim)?,
            shape.eps,
        )
    };
    if code == crate::VELOX_ERR_UNSUPPORTED {
        return Ok(false);
    }
    status(code, "portable hc_lo").map(|()| true)
}

/// The fused [`velox_core::Backend::hc_mix_up`] kernel (rows <= 16, bf16 / FP8-row `up` with
/// `k % 8 == 0` and `k <= 512`, `dim % 16 == 0`); it leaves `gate` untouched. `Ok(false)`: the
/// shape is outside the kernel, nothing ran.
pub fn hc_mix_up(
    xn: &CudaBuffer,
    lo: &CudaBuffer,
    up: &WeightView<'_, CudaBuffer>,
    gate: &CudaBuffer,
    h: &mut CudaBuffer,
    shape: HcPreShape,
) -> Result<bool> {
    check::hc_mix_up(
        xn.len(),
        lo.len(),
        up,
        up.buf.len(),
        gate.len(),
        h.len(),
        &shape,
    )?;
    let Some(fmt) = hc_format(up.format) else {
        return Ok(false);
    };
    // SAFETY: buffer and weight extents validated above.
    let code = unsafe {
        velox_portable_hc_mix_up(
            xn.as_ptr(),
            lo.as_ptr(),
            up.buf.as_ptr().cast(),
            fmt,
            up.parent_rows as i64,
            up.row_begin as i64,
            to_i32("rank", up.k)?,
            h.as_mut_ptr(),
            to_i32("rows", shape.rows)?,
            to_i32("streams", shape.streams)?,
            to_i32("dim", shape.dim)?,
        )
    };
    if code == crate::VELOX_ERR_UNSUPPORTED {
        return Ok(false);
    }
    status(code, "portable hc_mix_up").map(|()| true)
}

/// [`velox_core::Backend::f32_to_bf16`].
pub fn f32_to_bf16(src: &CudaBuffer, dst: &mut CudaBuffer, n: usize) -> Result<()> {
    check::bf16_packed("f32_to_bf16", src.len(), dst.len(), n)?;
    if n == 0 {
        return Ok(());
    }
    // SAFETY: buffer extents validated above.
    status(
        unsafe { velox_portable_f32_to_bf16(src.as_ptr(), dst.as_mut_ptr(), n as i64) },
        "portable f32_to_bf16",
    )
}

/// [`velox_core::Backend::bf16_to_f32`].
pub fn bf16_to_f32(src: &CudaBuffer, dst: &mut CudaBuffer, n: usize) -> Result<()> {
    check::bf16_packed("bf16_to_f32", dst.len(), src.len(), n)?;
    if n == 0 {
        return Ok(());
    }
    // SAFETY: buffer extents validated above.
    status(
        unsafe { velox_portable_bf16_to_f32(src.as_ptr(), dst.as_mut_ptr(), n as i64) },
        "portable bf16_to_f32",
    )
}

pub fn hc_combine(
    res: &mut CudaBuffer,
    y: &CudaBuffer,
    inject: &CudaBuffer,
    s: HcCombineShape,
) -> Result<()> {
    check::hc_combine(res.len(), y.len(), inject.len(), &s)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_hc_combine(
                res.as_mut_ptr(),
                y.as_ptr(),
                inject.as_ptr(),
                s.rows as i64,
                to_i32("streams", s.streams)?,
                to_i32("dim", s.dim)?,
                to_i32("inject_ld", s.inject_ld)?,
                to_i32("inject_col", s.inject_col)?,
            )
        },
        "portable hc_combine",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn ple_gate(
    key_n: &CudaBuffer,
    q_n: &CudaBuffer,
    value: &CudaBuffer,
    out: &mut CudaBuffer,
    rows: usize,
    streams: usize,
    dim: usize,
) -> Result<()> {
    check::ple_gate(
        key_n.len(),
        q_n.len(),
        value.len(),
        out.len(),
        rows,
        streams,
        dim,
    )?;
    to_i32("rows * streams", rows * streams)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_ple_gate(
                key_n.as_ptr(),
                q_n.as_ptr(),
                value.as_ptr(),
                out.as_mut_ptr(),
                to_i32("rows", rows)?,
                to_i32("streams", streams)?,
                to_i32("dim", dim)?,
            )
        },
        "portable ple_gate",
    )
}

pub fn conv1d_dilated_silu(
    x: &CudaBuffer,
    weight: &CudaBuffer,
    state: &mut CudaBuffer,
    out: &mut CudaBuffer,
    s: DilatedConvShape,
) -> Result<()> {
    check::conv1d_dilated(x.len(), weight.len(), state.len(), out.len(), &s)?;
    // Graph steps stage the state: a recording serves any session.
    let Some(params) = graph_params(&[state.as_ptr() as i64])? else {
        return Ok(());
    };
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_conv1d_dilated(
                x.as_ptr(),
                weight.as_ptr(),
                state.as_mut_ptr(),
                out.as_mut_ptr(),
                to_i32("tokens", s.tokens)?,
                to_i32("channels", s.channels)?,
                to_i32("width", s.width)?,
                to_i32("dilation", s.dilation)?,
                params,
            )
        },
        "portable conv1d_dilated_silu",
    )
}

/// [`velox_core::Backend::ple_mix`] in one kernel (dim up to 2048); larger rows compose the four
/// ops through `q_scratch`.
#[allow(clippy::too_many_arguments)]
pub fn ple_mix(
    key_gv: &mut CudaBuffer,
    r: &CudaBuffer,
    value: &CudaBuffer,
    norm_key: &CudaBuffer,
    norm_query: &CudaBuffer,
    norm_conv: &CudaBuffer,
    xn: &mut CudaBuffer,
    q_scratch: &mut CudaBuffer,
    rows: usize,
    streams: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    check::ple_mix(
        key_gv.len(),
        r.len(),
        value.len(),
        [norm_key.len(), norm_query.len(), norm_conv.len()],
        xn.len(),
        q_scratch.len(),
        rows,
        streams,
        dim,
    )?;
    to_i32("rows * streams", rows * streams)?;
    // SAFETY: buffer extents validated above.
    let e = unsafe {
        velox_portable_ple_mix(
            key_gv.as_mut_ptr(),
            r.as_ptr(),
            value.as_ptr(),
            norm_key.as_ptr(),
            norm_query.as_ptr(),
            norm_conv.as_ptr(),
            xn.as_mut_ptr(),
            to_i32("rows", rows)?,
            to_i32("streams", streams)?,
            to_i32("dim", dim)?,
            eps,
        )
    };
    if e != crate::VELOX_ERR_UNSUPPORTED {
        return status(e, "portable ple_mix");
    }
    rms_norm_groups(key_gv, norm_key, xn, rows, streams, dim, eps)?;
    rms_norm_groups(r, norm_query, q_scratch, rows, streams, dim, eps)?;
    ple_gate(xn, q_scratch, value, key_gv, rows, streams, dim)?;
    rms_norm_groups(key_gv, norm_conv, xn, rows, streams, dim, eps)
}

/// [`velox_core::Backend::conv1d_dilated_silu_add`]: the convolution adds straight into `r`.
pub fn conv1d_dilated_silu_add(
    x: &CudaBuffer,
    weight: &CudaBuffer,
    state: &mut CudaBuffer,
    r: &mut CudaBuffer,
    gv: &CudaBuffer,
    s: DilatedConvShape,
) -> Result<()> {
    check::conv1d_dilated(x.len(), weight.len(), state.len(), r.len(), &s)?;
    check::elementwise("conv1d_dilated_silu_add", &[gv.len()], s.tokens * s.channels)?;
    // Graph steps stage the state: a recording serves any session.
    let Some(params) = graph_params(&[state.as_ptr() as i64])? else {
        return Ok(());
    };
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_conv1d_dilated_add(
                x.as_ptr(),
                weight.as_ptr(),
                state.as_mut_ptr(),
                r.as_mut_ptr(),
                gv.as_ptr(),
                to_i32("tokens", s.tokens)?,
                to_i32("channels", s.channels)?,
                to_i32("width", s.width)?,
                to_i32("dilation", s.dilation)?,
                params,
            )
        },
        "portable conv1d_dilated_silu_add",
    )
}

pub fn sigmoid_scale_rows(x: &mut CudaBuffer, gate: &CudaBuffer, s: RowGateShape) -> Result<()> {
    check::row_gate(x.len(), gate.len(), &s)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_sigmoid_scale_rows(
                x.as_mut_ptr(),
                gate.as_ptr(),
                s.rows as i64,
                to_i32("dim", s.dim)?,
                s.gate_offset as i64,
                s.gate_stride as i64,
            )
        },
        "portable sigmoid_scale_rows",
    )
}

pub fn moe_route(
    logits: &CudaBuffer,
    ids: &mut CudaBuffer,
    weights: &mut CudaBuffer,
    counts: Option<&mut CudaBuffer>,
    s: MoeRouteShape,
) -> Result<()> {
    check::moe_route(
        logits.len(),
        ids.len(),
        weights.len(),
        counts.as_ref().map(|c| c.len()),
        &s,
    )?;
    let counts = counts.map_or(std::ptr::null_mut(), |c| c.as_mut_ptr());
    // SAFETY: buffer extents validated above; counts is null or holds `experts` slots.
    status(
        unsafe {
            velox_portable_moe_route(
                logits.as_ptr(),
                ids.as_mut_ptr(),
                weights.as_mut_ptr(),
                counts,
                to_i32("rows", s.rows)?,
                to_i32("row_len", s.row_len)?,
                to_i32("experts", s.experts)?,
                to_i32("k", s.k)?,
            )
        },
        "portable moe_route",
    )
}

/// f32 slots of scratch [`moe_experts`] needs.
pub fn moe_scratch_len(bank: &ExpertBank<'_, CudaBuffer>, rows: usize, k: usize) -> usize {
    // SAFETY: a pure size computation.
    let n = unsafe {
        velox_portable_moe_scratch(
            bank.experts as i32,
            (rows * k) as i32,
            bank.width() as i32,
            bank.hidden() as i32,
        )
    };
    n.max(1) as usize
}

#[allow(clippy::too_many_arguments)]
pub fn moe_experts(
    x: &CudaBuffer,
    ids: &CudaBuffer,
    weights: &CudaBuffer,
    bank: &ExpertBank<'_, CudaBuffer>,
    y: &mut CudaBuffer,
    scratch: &mut CudaBuffer,
    rows: usize,
    k: usize,
) -> Result<()> {
    let bufs = (bank.records.len(), bank.slots.len(), bank.map.len());
    check::moe_experts(
        x.len(),
        ids.len(),
        weights.len(),
        bank,
        bufs,
        y.len(),
        rows,
        k,
    )?;
    to_i32("rows * k", rows * k)?;
    let need = moe_scratch_len(bank, rows, k);
    if scratch.len() < need {
        return Err(Error::Shape(format!(
            "moe_experts scratch: buffer has {} elements, needs {need}",
            scratch.len()
        )));
    }
    let off = |m: &ExpertMatrix| m.offset as i64;
    // SAFETY: extents validated above; expert ids past the bank are skipped by the kernels.
    status(
        unsafe {
            velox_portable_moe_experts(
                x.as_ptr(),
                ids.as_ptr(),
                weights.as_ptr(),
                bank.records.as_ptr().cast(),
                bank.slots.as_ptr().cast(),
                bank.map.as_ptr(),
                bank.record_bytes as i64,
                bank.slot_bytes as i64,
                to_i32("experts", bank.experts)?,
                format_code(bank.gate.format),
                off(&bank.gate),
                format_code(bank.up.format),
                off(&bank.up),
                format_code(bank.down.format),
                off(&bank.down),
                to_i32("width", bank.width())?,
                to_i32("hidden", bank.hidden())?,
                rows as i32,
                k as i32,
                y.as_mut_ptr(),
                scratch.as_mut_ptr(),
            )
        },
        "portable moe_experts",
    )
}

pub fn qsa_pool(
    raw: Option<&CudaBuffer>,
    weight: &CudaBuffer,
    positions: Option<&CudaBuffer>,
    pooled: &mut CudaBuffer,
    s: QsaPoolShape,
) -> Result<()> {
    check::qsa_pool(
        raw.map_or(pooled.len(), CudaBuffer::len),
        weight.len(),
        positions.map(CudaBuffer::len),
        pooled.len(),
        &s,
    )?;
    if raw.is_none() {
        check::qsa_pool_in_place(&s)?;
    }
    // In place (`raw: None`) the kernel reads and writes the same cache: each thread reads its
    // column of the block's rows before writing that column of the block's last row.
    let raw_ptr = raw.map_or(pooled.as_ptr(), CudaBuffer::as_ptr);
    to_i32("pooled positions", (s.block0 + s.blocks) * s.ratio)?;
    let pos = positions.map_or(std::ptr::null(), CudaBuffer::as_ptr);
    // Graph steps stage the first block, the block count (0 included: one recording serves steps
    // that complete a block and steps that do not), the caches and the positions.
    let Some(params) = graph_params(&[
        s.block0 as i64,
        raw_ptr as i64,
        pooled.as_ptr() as i64,
        s.pos_delta,
        pos as i64,
        s.blocks as i64,
    ])?
    else {
        return Ok(());
    };
    // SAFETY: buffer extents (strided, in the cache's element type) validated above.
    status(
        unsafe {
            velox_portable_qsa_pool(
                raw_ptr.cast(),
                weight.as_ptr(),
                pos,
                pooled.as_mut_ptr().cast(),
                s.block0 as i32,
                to_i32("blocks", s.blocks)?,
                to_i32("ratio", s.ratio)?,
                to_i32("dim", s.dim)?,
                to_i32("rotary_dim", s.rotary_dim)?,
                s.theta,
                s.eps,
                s.raw_offset as i64,
                s.raw_stride as i64,
                s.pooled_offset as i64,
                s.pooled_stride as i64,
                i32::from(s.bf16),
                s.pos_delta,
                to_i32("axes", s.axes.max(1))?,
                params,
            )
        },
        "portable qsa_pool",
    )
}

pub fn store_rows_bf16(src: &CudaBuffer, dst: &mut CudaBuffer, s: StoreRowsShape) -> Result<()> {
    check::store_rows_bf16(src.len(), dst.len(), &s)?;
    to_i32("rows * dim", s.rows * s.dim)?;
    // Graph steps stage the first row and the cache: a recording serves any position and session.
    let Some(params) = graph_params(&[s.row0 as i64, dst.as_ptr() as i64])? else {
        return Ok(());
    };
    // SAFETY: both extents validated above.
    status(
        unsafe {
            velox_portable_store_rows_bf16(
                src.as_ptr(),
                dst.as_mut_ptr().cast(),
                s.rows as i32,
                s.dim as i32,
                s.row0 as i64,
                s.stride as i64,
                s.offset as i64,
                params,
            )
        },
        "portable store_rows_bf16",
    )
}

/// See `Backend::kv_gather`. Rows a multiple of 16 bytes move as 16-byte words, which needs every
/// base 16-byte aligned (allocations are; a misaligned one is refused rather than read slowly).
#[allow(clippy::too_many_arguments)]
pub fn kv_gather(
    k: &CudaBuffer,
    v: &CudaBuffer,
    k_far: &CudaBuffer,
    v_far: &CudaBuffer,
    sel: &CudaBuffer,
    k_out: &mut CudaBuffer,
    v_out: &mut CudaBuffer,
    sel_out: &mut CudaBuffer,
    s: KvGatherShape,
) -> Result<()> {
    check::kv_gather(
        k.len(),
        v.len(),
        k_far.len(),
        v_far.len(),
        sel.len(),
        k_out.len(),
        v_out.len(),
        sel_out.len(),
        &s,
    )?;
    to_i32("kv_gather rows", s.rows)?;
    let row_slots = to_i32("kv_gather row_slots", s.row_slots)?;
    let wide = s.row_slots.is_multiple_of(4);
    if wide {
        let bases = [
            k.as_ptr() as usize,
            v.as_ptr() as usize,
            k_far.as_ptr() as usize,
            v_far.as_ptr() as usize,
            k_out.as_ptr() as usize,
            v_out.as_ptr() as usize,
        ];
        if bases.iter().any(|p| !p.is_multiple_of(16)) {
            return Err(Error::Unsupported(
                "kv_gather: a buffer is not 16-byte aligned".into(),
            ));
        }
    }
    // Graph steps stage the caches, the far pair and the split: a recording serves any session
    // and position.
    let Some(params) = graph_params(&[
        k.as_ptr() as i64,
        v.as_ptr() as i64,
        k_far.as_ptr() as i64,
        v_far.as_ptr() as i64,
        s.split as i64,
    ])?
    else {
        return Ok(());
    };
    // SAFETY: extents validated above; selected rows lie below `rows` (the caller's contract, as
    // for attention_sparse), and rows below `split` within the far pair.
    status(
        unsafe {
            velox_portable_kv_gather(
                k.as_ptr().cast(),
                v.as_ptr().cast(),
                k_far.as_ptr().cast(),
                v_far.as_ptr().cast(),
                sel.as_ptr(),
                k_out.as_mut_ptr().cast(),
                v_out.as_mut_ptr().cast(),
                sel_out.as_mut_ptr(),
                s.out_rows() as i64,
                row_slots,
                s.split as i64,
                wide as i32,
                params,
            )
        },
        "portable kv_gather",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn ple_embed(
    table: &CudaBuffer,
    lut: &CudaBuffer,
    ctl: &CudaBuffer,
    ids: &CudaBuffer,
    ids_offset: usize,
    hist_in: &CudaBuffer,
    hist_out: &mut CudaBuffer,
    out: &mut CudaBuffer,
    s: PleEmbedShape,
) -> Result<()> {
    check::ple_embed(
        table.len(),
        lut.len(),
        ctl.len(),
        ids.len(),
        ids_offset,
        hist_in.len(),
        hist_out.len(),
        out.len(),
        &s,
    )?;
    to_i32("tokens * heads", s.tokens * s.heads())?;
    // Graph steps stage the id offset and the session's history.
    let Some(params) = graph_params(&[
        ids_offset as i64,
        hist_in.as_ptr() as i64,
        hist_out.as_ptr() as i64,
    ])?
    else {
        return Ok(());
    };
    // SAFETY: extents validated above; hashed rows past the shards are never read.
    status(
        unsafe {
            velox_portable_ple_embed(
                table.as_ptr().cast(),
                lut.as_ptr(),
                ctl.as_ptr(),
                ids.as_ptr(),
                ids_offset as i64,
                hist_in.as_ptr(),
                hist_out.as_mut_ptr(),
                out.as_mut_ptr(),
                s.tokens as i32,
                to_i32("heads_per_ngram", s.heads_per_ngram)?,
                to_i32("row_dim", s.row_dim)?,
                s.eos,
                (s.shards * s.shard_rows) as i64,
                s.shard_rows as i64,
                s.shard_stride as i64,
                to_i32("rows_per_page", s.rows_per_page)?,
                to_i32("row_bytes", s.row_bytes)?,
                s.page_map_bytes as i64,
                s.cache_pages as i64,
                params,
            )
        },
        "portable ple_embed",
    )
}

/// [`ple_embed`] on a side stream after the work queued so far: the lookup overlaps the work
/// queued after it until [`ple_join`]. Not inside graph capture (callers check graph mode).
#[allow(clippy::too_many_arguments)]
pub fn ple_embed_ahead(
    table: &CudaBuffer,
    lut: &CudaBuffer,
    ctl: &CudaBuffer,
    ids: &CudaBuffer,
    ids_offset: usize,
    hist_in: &CudaBuffer,
    hist_out: &mut CudaBuffer,
    out: &mut CudaBuffer,
    s: PleEmbedShape,
) -> Result<()> {
    check::ple_embed(
        table.len(),
        lut.len(),
        ctl.len(),
        ids.len(),
        ids_offset,
        hist_in.len(),
        hist_out.len(),
        out.len(),
        &s,
    )?;
    to_i32("tokens * heads", s.tokens * s.heads())?;
    // SAFETY: extents validated above; the buffers outlive the lookup: the model joins it
    // (ple_join) before the next chunk reuses them.
    status(
        unsafe {
            velox_portable_ple_embed_ahead(
                table.as_ptr().cast(),
                lut.as_ptr(),
                ctl.as_ptr(),
                ids.as_ptr(),
                ids_offset as i64,
                hist_in.as_ptr(),
                hist_out.as_mut_ptr(),
                out.as_mut_ptr(),
                s.tokens as i32,
                to_i32("heads_per_ngram", s.heads_per_ngram)?,
                to_i32("row_dim", s.row_dim)?,
                s.eos,
                (s.shards * s.shard_rows) as i64,
                s.shard_rows as i64,
                s.shard_stride as i64,
                to_i32("rows_per_page", s.rows_per_page)?,
                to_i32("row_bytes", s.row_bytes)?,
                s.page_map_bytes as i64,
                s.cache_pages as i64,
            )
        },
        "portable ple_embed_ahead",
    )
}

/// Makes the default stream wait for a pending [`ple_embed_ahead`] (nothing when none is).
pub fn ple_join() -> Result<()> {
    // SAFETY: no arguments; only stream / event state of this library.
    status(unsafe { velox_portable_ple_join() }, "portable ple_join")
}

pub fn qsa_select(
    q: &CudaBuffer,
    pooled: &CudaBuffer,
    sel: &mut CudaBuffer,
    scratch: &mut CudaBuffer,
    s: QsaSelectShape,
) -> Result<()> {
    check::qsa_select(q.len(), pooled.len(), sel.len(), scratch.len(), &s)?;
    to_i32("positions", s.pos0 + s.tokens)?;
    // Graph steps stage the position and the pooled cache; the score grid then covers the
    // step's KV bucket and the kernels take the block count from the staged position.
    let grid_blocks = match graph_mode() {
        GraphMode::None => s.complete_blocks(s.tokens - 1),
        _ => kv_grid(s.pos0 + s.tokens) / s.ratio,
    };
    let Some(params) = graph_params(&[s.pos0 as i64, pooled.as_ptr() as i64])? else {
        return Ok(());
    };
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_qsa_select(
                q.as_ptr(),
                pooled.as_ptr().cast(),
                sel.as_mut_ptr(),
                scratch.as_mut_ptr(),
                to_i32("tokens", s.tokens)?,
                to_i32("heads", s.heads)?,
                to_i32("dim", s.dim)?,
                s.pos0 as i32,
                to_i32("ratio", s.ratio)?,
                to_i32("budget", s.budget)?,
                s.pooled_offset as i64,
                s.pooled_stride as i64,
                i32::from(s.bf16),
                to_i32("grid blocks", grid_blocks)?,
                params,
            )
        },
        "portable qsa_select",
    )
}

/// See [`velox_core::Backend::qsa_select_windows`].
pub fn qsa_select_windows(
    q: &CudaBuffer,
    pooled: &CudaBuffer,
    sel: &mut CudaBuffer,
    scratch: &mut CudaBuffer,
    s: QsaSelectShape,
    wlen: usize,
    wshift: usize,
) -> Result<()> {
    if graph_mode() != GraphMode::None {
        return Err(Error::Unsupported("qsa_select_windows in a graph step".into()));
    }
    if wlen == 0 || s.tokens == 0 || s.tokens % wlen != 0 || wshift < wlen || wshift % s.ratio != 0 {
        return Err(Error::Shape(format!("qsa_select_windows: {} tokens, windows of {wlen}, shift {wshift}", s.tokens)));
    }
    let windows = s.tokens / wlen;
    let stride = (s.pos0 + wlen) / s.ratio;
    // The last window's last complete block, physical.
    let blocks = stride + (windows - 1) * (wshift / s.ratio);
    let per = if s.bf16 { 2 } else { 1 };
    let need = |what: &str, have: usize, n: usize| -> Result<()> {
        if have < n {
            return Err(Error::Shape(format!("qsa_select_windows {what}: {have} < {n}")));
        }
        Ok(())
    };
    need("q", q.len(), s.tokens * s.heads * s.dim)?;
    need("pooled", pooled.len() * per, s.pooled_offset + blocks * s.pooled_stride)?;
    need("sel", sel.len(), s.tokens * s.sel_len())?;
    need("scratch", scratch.len(), s.tokens * stride.max(1))?;
    to_i32("positions", s.pos0 + windows * wshift)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_qsa_select_windows(
                q.as_ptr(),
                pooled.as_ptr().cast(),
                sel.as_mut_ptr(),
                scratch.as_mut_ptr(),
                to_i32("tokens", s.tokens)?,
                to_i32("heads", s.heads)?,
                to_i32("dim", s.dim)?,
                s.pos0 as i32,
                to_i32("ratio", s.ratio)?,
                to_i32("budget", s.budget)?,
                s.pooled_offset as i64,
                s.pooled_stride as i64,
                i32::from(s.bf16),
                to_i32("wlen", wlen)?,
                to_i32("wshift", wshift)?,
            )
        },
        "portable qsa_select_windows",
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_sparse(
    q: &CudaBuffer,
    k: &CudaBuffer,
    v: &CudaBuffer,
    sel: &CudaBuffer,
    sel_len: usize,
    out: &mut CudaBuffer,
    s: AttnShape,
) -> Result<()> {
    attention_sparse_in(q, k, v, sel, sel_len, out, s, true)
}

/// [`attention_sparse`]; without `split`, the same bits for a row however many run with it.
#[allow(clippy::too_many_arguments)]
pub fn attention_sparse_in(
    q: &CudaBuffer,
    k: &CudaBuffer,
    v: &CudaBuffer,
    sel: &CudaBuffer,
    sel_len: usize,
    out: &mut CudaBuffer,
    s: AttnShape,
    split: bool,
) -> Result<()> {
    check::attention_sparse(q.len(), k.len(), v.len(), sel.len(), sel_len, out.len(), &s)?;
    to_i32("kv_len", s.kv_len())?;
    // Graph steps stage the caches: the selection carries every position, so a recording serves
    // any position and session.
    let Some(params) = graph_params(&[k.as_ptr() as i64, v.as_ptr() as i64])? else {
        return Ok(());
    };
    // SAFETY: buffer extents validated above; selected positions index rows below kv_len.
    status(
        unsafe {
            velox_portable_attention_sparse(
                q.as_ptr(),
                k.as_ptr().cast(),
                v.as_ptr().cast(),
                sel.as_ptr(),
                to_i32("sel_len", sel_len)?,
                out.as_mut_ptr(),
                to_i32("tokens", s.tokens)?,
                to_i32("heads", s.heads)?,
                to_i32("kv_heads", s.kv_heads)?,
                to_i32("head_dim", s.head_dim)?,
                s.scale(),
                kv_format_code(s.kv),
                hadamard_norm(s.head_dim),
                params,
                i32::from(split),
            )
        },
        "portable attention_sparse",
    )
}

extern "C" {
    fn velox_portable_rms_norm_sigmoid_gated(
        x: *const f32,
        weight: *const f32,
        gate: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
        offset: i32,
    ) -> i32;
    fn velox_portable_sigmoid_scale_rows_add(
        x: *mut f32,
        gate: *const f32,
        add: *const f32,
        rows: i64,
        dim: i32,
        goff: i64,
        gstride: i64,
    ) -> i32;
    fn velox_portable_norm_rope(
        n: i32,
        x: *const *const f32,
        x_ld: *const i64,
        x_col: *const i64,
        w: *const *const f32,
        offset: *const i32,
        y: *const *mut f32,
        y_off: *const i64,
        heads: *const i32,
        head_dim: *const i32,
        rope: *const i32,
        tokens: i32,
        rotary_dim: i32,
        pos0: i32,
        theta: f32,
        eps: f32,
        params: *const i64,
    ) -> i32;
}

/// `gate = rms_norm(x) * sigmoid(gate)` (see `Backend::rms_norm_sigmoid_gated`): bit-identical to
/// [`rms_norm`] then [`sigmoid_mul`].
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_sigmoid_gated(
    x: &CudaBuffer,
    weight: &CudaBuffer,
    gate: &mut CudaBuffer,
    rows: usize,
    dim: usize,
    eps: f32,
    kind: NormKind,
) -> Result<()> {
    check::rms_norm(x.len(), weight.len(), gate.len(), rows, dim)?;
    let (rows, dim) = (to_i32("rows", rows)?, to_i32("dim", dim)?);
    let offset = i32::from(kind == NormKind::Offset);
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_rms_norm_sigmoid_gated(
                x.as_ptr(),
                weight.as_ptr(),
                gate.as_mut_ptr(),
                rows,
                dim,
                eps,
                offset,
            )
        },
        "portable rms_norm_sigmoid_gated",
    )
}

/// `x = add + x * sigmoid(gate row)` (see `Backend::sigmoid_scale_rows_add`): bit-identical to
/// [`sigmoid_scale_rows`] then [`add`].
pub fn sigmoid_scale_rows_add(
    x: &mut CudaBuffer,
    gate: &CudaBuffer,
    add: &CudaBuffer,
    s: RowGateShape,
) -> Result<()> {
    check::row_gate(x.len(), gate.len(), &s)?;
    check::elementwise("sigmoid_scale_rows_add", &[add.len()], s.rows * s.dim)?;
    // SAFETY: buffer extents validated above.
    status(
        unsafe {
            velox_portable_sigmoid_scale_rows_add(
                x.as_mut_ptr(),
                gate.as_ptr(),
                add.as_ptr(),
                s.rows as i64,
                to_i32("dim", s.dim)?,
                s.gate_offset as i64,
                s.gate_stride as i64,
            )
        },
        "portable sigmoid_scale_rows_add",
    )
}

/// Widest normed head [`norm_rope`] fuses: `rms_norm` takes wider rows with another sum order.
const NORM_ROPE_MAX_DIM: usize = 1024;

/// See `Backend::norm_rope`: up to four parts per launch, bit-identical to `split_cols` /
/// [`rms_norm`] / [`rope`] / [`copy`]. `Error::Unsupported` (nothing launched) for a normed head
/// wider than [`NORM_ROPE_MAX_DIM`].
pub fn norm_rope(parts: &mut [NormRopePart<'_, '_, CudaBuffer>], s: NormRopeShape) -> Result<()> {
    for p in parts.iter() {
        check::norm_rope_part(p.x.len(), p.norm.map(|(w, _)| w.len()), p.y.len(), p, &s)?;
        if p.norm.is_some() && p.head_dim > NORM_ROPE_MAX_DIM {
            return Err(Error::Unsupported(format!(
                "norm_rope: {}-wide norm",
                p.head_dim
            )));
        }
    }
    let tokens = to_i32("tokens", s.tokens)?;
    // The kernel forms positions as pos0 + t in i32.
    to_i32("pos0 + tokens", s.pos0 + s.tokens)?;
    for chunk in parts.chunks_mut(4) {
        let n = chunk.len();
        let mut x = [std::ptr::null::<f32>(); 4];
        let mut w = [std::ptr::null::<f32>(); 4];
        let mut y = [std::ptr::null_mut::<f32>(); 4];
        let (mut x_ld, mut x_col, mut y_off) = ([0i64; 4], [0i64; 4], [0i64; 4]);
        let (mut offset, mut heads, mut head_dim, mut rope) =
            ([0i32; 4], [0i32; 4], [0i32; 4], [0i32; 4]);
        for (i, p) in chunk.iter_mut().enumerate() {
            x[i] = p.x.as_ptr();
            x_ld[i] = p.x_ld as i64;
            x_col[i] = p.x_col as i64;
            if let Some((wt, kind)) = p.norm {
                w[i] = wt.as_ptr();
                offset[i] = i32::from(kind == NormKind::Offset);
            }
            y[i] = p.y.as_mut_ptr();
            y_off[i] = p.y_offset as i64;
            heads[i] = to_i32("heads", p.heads)?;
            head_dim[i] = to_i32("head_dim", p.head_dim)?;
            rope[i] = i32::from(p.rope);
        }
        let staged: Vec<i64> = std::iter::once(s.pos0 as i64)
            .chain(y_off[..n].iter().copied())
            .collect();
        let Some(params) = graph_params(&staged)? else {
            continue;
        };
        // SAFETY: every part's ranges were validated above; the kernel adds the (staged) offsets.
        status(
            unsafe {
                velox_portable_norm_rope(
                    n as i32,
                    x.as_ptr(),
                    x_ld.as_ptr(),
                    x_col.as_ptr(),
                    w.as_ptr(),
                    offset.as_ptr(),
                    y.as_ptr(),
                    y_off.as_ptr(),
                    heads.as_ptr(),
                    head_dim.as_ptr(),
                    rope.as_ptr(),
                    tokens,
                    to_i32("rotary_dim", s.rotary_dim)?,
                    s.pos0 as i32,
                    s.theta,
                    s.eps,
                    params,
                )
            },
            "portable norm_rope",
        )?;
    }
    Ok(())
}
