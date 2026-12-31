//! The kernel set every build runs the same way ([`velox_core::Backend::on_shared_kernels`]): the portable
//! kernels, with the wide products on int8 tensor cores (`kernels/shared_int8.cu`), whose integer sums are
//! exact, so that every card gives the same bits.

use velox_core::check::{self, to_i32};
use velox_core::backend::{AttnShape, HcCombineIn, HcPreShape};
use velox_core::kv::{hadamard_norm, KvFormat};
use velox_core::{ActPolicy, ActQuant, Error, ExpertBank, Result, WeightFormat, WeightView};

use crate::{portable, status, CudaBuffer, CudaKernels};

extern "C" {
    fn velox_shared_linear(
        x: *const f32,
        w: *const u8,
        fp8: i32,
        n: i64,
        k: i64,
        row_begin: i64,
        rows: i32,
        m: i32,
        y: *mut f32,
    ) -> i32;
    fn velox_shared_attention(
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
    ) -> i32;
    fn velox_shared_hc_premix(
        r: *mut f32,
        norm: *const f32,
        down: *const u8,
        dn: i64,
        dbegin: i64,
        rank: i32,
        up: *const u8,
        un: i64,
        ubegin: i64,
        iw: *const u8,
        irows: i32,
        inj: *mut f32,
        y: *const f32,
        yinj: *const f32,
        ld: i32,
        col: i32,
        xn: *mut f32,
        lo: *mut f32,
        gate: *mut f32,
        h: *mut f32,
        rows: i32,
        streams: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
    fn velox_shared_moe_stage_place(records: *const u8, slots: *mut u8, record_bytes: i64, experts: i32) -> i32;
    fn velox_shared_moe_stage_lend(lend: i32) -> i32;
    fn velox_shared_moe_stage_free() -> i32;
    fn velox_shared_moe_stage_take() -> i32;
    fn velox_shared_moe_stage_leave() -> i32;
    fn velox_shared_moe_scratch(experts: i32, rows: i32, k: i32, width: i32, hidden: i32) -> i64;
    fn velox_shared_moe_experts(
        x: *const f32,
        ids: *const f32,
        w: *const f32,
        records: *const u8,
        slots: *const u8,
        map: *const f32,
        record_bytes: i64,
        slot_bytes: i64,
        experts: i32,
        gate_off: i64,
        up_off: i64,
        down_off: i64,
        width: i32,
        hidden: i32,
        rows: i32,
        k: i32,
        y: *mut f32,
        scratch: *mut f32,
    ) -> i32;
}

/// Fewest rows the int8 kernels take: below, the portable kernels read each weight once anyway.
const INT8_ROWS: usize = 17;

/// Longest quantized cache the shared attention decodes (32 MiB of f32 at 2 x 256 a row).
const ATTENTION_KEYS: usize = 8192;

/// Staging for experts in system RAM (`kernels/shared_int8.cu`, "staging"): the slots it wants at the head of
/// `bank`'s pool, 0 when it has no use for them. `VELOX_MOE_LEND=0`: none, as for the variants' own staging.
pub(crate) fn stage_place(bank: &ExpertBank<'_, CudaBuffer>) -> Result<usize> {
    let n = 2 * bank.experts;
    if std::env::var("VELOX_MOE_LEND").is_ok_and(|v| v == "0")
        || bank.slot_bytes != bank.record_bytes
        || bank.slot_count <= n
        || !int8_experts(bank, INT8_ROWS)
    {
        return Ok(0);
    }
    // SAFETY: the pool holds slot_count > n slots of record_bytes; the cache keeps experts out of the first n
    // while they are lent.
    let placed = unsafe {
        velox_shared_moe_stage_place(
            bank.records.as_ptr().cast(),
            bank.slots.as_ptr().cast_mut().cast(),
            bank.record_bytes as i64,
            to_i32("experts", bank.experts)?,
        )
    };
    Ok(if placed == 1 { n } else { 0 })
}

/// The cache lends the slots or takes them back.
pub(crate) fn stage_lend(lend: bool) -> Result<()> {
    // SAFETY: no pointers; stream-ordered.
    status(unsafe { velox_shared_moe_stage_lend(i32::from(lend)) }, "shared moe staging lend")
}

/// Whether the slots are lent and [`stage_take`] would make them the shared kernels'.
pub(crate) fn stage_free() -> bool {
    // SAFETY: no arguments.
    unsafe { velox_shared_moe_stage_free() != 0 }
}

pub(crate) fn stage_take() -> Result<()> {
    // SAFETY: no arguments; stream-ordered.
    status(unsafe { velox_shared_moe_stage_take() }, "shared moe staging take")
}

/// Gives the slots up; whether the shared kernels had them.
pub(crate) fn stage_leave() -> Result<bool> {
    // SAFETY: no arguments; stream-ordered.
    match unsafe { velox_shared_moe_stage_leave() } {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(Error::Backend("shared moe staging: waiting for its copies failed".into())),
    }
}

fn allows_a8(p: ActPolicy) -> bool {
    p != ActPolicy::A16Only
}

/// Whether `w` at `m` rows runs on int8 tensor cores. A rule of the operands alone, never of the card.
fn int8_linear(w: &WeightView<'_, CudaBuffer>, m: usize) -> bool {
    m >= INT8_ROWS
        && w.k % 256 == 0
        && matches!(w.format, WeightFormat::Fp8RowBf16 | WeightFormat::Nvfp4)
        && allows_a8(w.act)
}

fn int8_experts(bank: &ExpertBank<'_, CudaBuffer>, rows: usize) -> bool {
    rows >= INT8_ROWS
        && bank.width() % 256 == 0
        && bank.hidden() % 256 == 0
        && [&bank.gate, &bank.up, &bank.down].iter().all(|m| m.format == WeightFormat::Nvfp4)
        && allows_a8(bank.act)
        && allows_a8(bank.down_act)
}

pub struct SharedKernels;

impl CudaKernels for SharedKernels {
    fn linear_act(&self, w: &WeightView<'_, CudaBuffer>, m: usize) -> ActQuant {
        if int8_linear(w, m) {
            ActQuant::Int8G256
        } else {
            ActQuant::Exact
        }
    }

    fn linear(&self, x: &CudaBuffer, w: &WeightView<'_, CudaBuffer>, y: &mut CudaBuffer, m: usize) -> Result<()> {
        if !int8_linear(w, m) {
            return portable::linear(x, w, y, m);
        }
        check::linear(x.len(), w, w.buf.len(), y.len(), m)?;
        // SAFETY: extents validated above.
        let code = unsafe {
            velox_shared_linear(
                x.as_ptr(),
                w.buf.as_ptr().cast(),
                i32::from(w.format == WeightFormat::Fp8RowBf16),
                w.parent_rows as i64,
                w.k as i64,
                w.row_begin as i64,
                to_i32("rows", w.rows)?,
                to_i32("m", m)?,
                y.as_mut_ptr(),
            )
        };
        status(code, "shared linear")
    }

    fn attention(
        &self,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &mut CudaBuffer,
        s: AttnShape,
    ) -> Result<()> {
        // Past ATTENTION_KEYS a quantized cache would need too much room decoded.
        let room = s.kv == KvFormat::F32 || s.kv_len() <= ATTENTION_KEYS;
        if !room || s.tokens < INT8_ROWS || !matches!(s.head_dim, 128 | 256) || s.heads % s.kv_heads != 0 {
            return portable::attention(q, k, v, out, s);
        }
        check::attention(q.len(), k.len(), v.len(), out.len(), &s)?;
        to_i32("kv_len", s.kv_len())?;
        // SAFETY: extents validated above.
        let code = unsafe {
            velox_shared_attention(
                q.as_ptr(),
                k.as_ptr().cast(),
                v.as_ptr().cast(),
                out.as_mut_ptr(),
                to_i32("tokens", s.tokens)?,
                to_i32("heads", s.heads)?,
                to_i32("kv_heads", s.kv_heads)?,
                s.head_dim as i32,
                s.pos0 as i32,
                s.scale(),
                portable::kv_format_code(s.kv),
                hadamard_norm(s.head_dim),
            )
        };
        status(code, "shared attention")
    }

    fn hc_premix(
        &self,
        r: &mut CudaBuffer,
        norm: &CudaBuffer,
        down: &WeightView<'_, CudaBuffer>,
        up: &WeightView<'_, CudaBuffer>,
        inject: Option<(&WeightView<'_, CudaBuffer>, &mut CudaBuffer)>,
        combine: Option<HcCombineIn<'_, CudaBuffer>>,
        xn: &mut CudaBuffer,
        lo: &mut CudaBuffer,
        gate: &mut CudaBuffer,
        h: &mut CudaBuffer,
        shape: HcPreShape,
    ) -> Result<()> {
        let fp8 = |w: &WeightView<'_, CudaBuffer>| w.format == WeightFormat::Fp8RowBf16 && int8_linear(w, shape.rows);
        let fused = fp8(down)
            && fp8(up)
            && matches!(shape.dim, 1024 | 2048)
            && shape.streams.is_power_of_two()
            && inject.as_ref().map_or(true, |(w, _)| w.format == WeightFormat::Bf16 && w.k == shape.wide());
        if !fused {
            self.hc_lo(r, norm, down, inject, combine, xn, lo, shape)?;
            return self.hc_mix_up(xn, lo, up, gate, h, shape);
        }
        // SAFETY: extents validated by the caller (check::hc_lo, check::hc_mix_up).
        let (iw, irows, inj) = match inject {
            Some((w, inj)) => {
                let first = unsafe { w.buf.as_ptr().cast::<u8>().add(2 * w.row_begin * w.k) };
                (first, to_i32("inject rows", w.rows)?, inj.as_mut_ptr())
            }
            None => (std::ptr::null(), 0, std::ptr::null_mut()),
        };
        let (y, yinj, ld, col) = match combine {
            Some(c) => (c.y.as_ptr(), c.inject.as_ptr(), to_i32("inject ld", c.inject_ld)?, to_i32("inject col", c.inject_col)?),
            None => (std::ptr::null(), std::ptr::null(), 0, 0),
        };
        // SAFETY: as above.
        let code = unsafe {
            velox_shared_hc_premix(
                r.as_mut_ptr(),
                norm.as_ptr(),
                down.buf.as_ptr().cast(),
                down.parent_rows as i64,
                down.row_begin as i64,
                to_i32("rank", down.rows)?,
                up.buf.as_ptr().cast(),
                up.parent_rows as i64,
                up.row_begin as i64,
                iw,
                irows,
                inj,
                y,
                yinj,
                ld,
                col,
                xn.as_mut_ptr(),
                lo.as_mut_ptr(),
                gate.as_mut_ptr(),
                h.as_mut_ptr(),
                to_i32("rows", shape.rows)?,
                to_i32("streams", shape.streams)?,
                to_i32("dim", shape.dim)?,
                shape.eps,
            )
        };
        status(code, "shared hc_premix")
    }

    fn moe_scratch_len(&self, bank: &ExpertBank<'_, CudaBuffer>, rows: usize, k: usize) -> usize {
        let portable = portable::moe_scratch_len(bank, rows, k);
        if !int8_experts(bank, rows) {
            return portable;
        }
        // SAFETY: a pure size computation.
        let n = unsafe {
            velox_shared_moe_scratch(bank.experts as i32, rows as i32, k as i32, bank.width() as i32, bank.hidden() as i32)
        };
        portable.max(n as usize)
    }

    fn moe_experts_act(&self, bank: &ExpertBank<'_, CudaBuffer>, rows: usize) -> ActQuant {
        if int8_experts(bank, rows) {
            ActQuant::Int8G256
        } else {
            ActQuant::Exact
        }
    }

    fn moe_experts(
        &self,
        x: &CudaBuffer,
        ids: &CudaBuffer,
        weights: &CudaBuffer,
        bank: &ExpertBank<'_, CudaBuffer>,
        y: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        if !int8_experts(bank, rows) {
            return portable::moe_experts(x, ids, weights, bank, y, scratch, rows, k);
        }
        let bufs = (bank.records.len(), bank.slots.len(), bank.map.len());
        check::moe_experts(x.len(), ids.len(), weights.len(), bank, bufs, y.len(), rows, k)?;
        let need = self.moe_scratch_len(bank, rows, k);
        if scratch.len() < need {
            return Err(Error::Shape(format!(
                "moe_experts scratch: buffer has {} elements, needs {need}",
                scratch.len()
            )));
        }
        to_i32("rows * k", rows * k)?;
        // SAFETY: extents validated above; expert ids past the bank are skipped by the kernels.
        let code = unsafe {
            velox_shared_moe_experts(
                x.as_ptr(),
                ids.as_ptr(),
                weights.as_ptr(),
                bank.records.as_ptr().cast(),
                bank.slots.as_ptr().cast(),
                bank.map.as_ptr(),
                bank.record_bytes as i64,
                bank.slot_bytes as i64,
                to_i32("experts", bank.experts)?,
                bank.gate.offset as i64,
                bank.up.offset as i64,
                bank.down.offset as i64,
                to_i32("width", bank.width())?,
                to_i32("hidden", bank.hidden())?,
                rows as i32,
                k as i32,
                y.as_mut_ptr(),
                scratch.as_mut_ptr(),
            )
        };
        status(code, "shared moe_experts")
    }
}
