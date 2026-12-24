//! [`Backend::flexglue`](velox_core::Backend::flexglue) on the portable kernels
//! (kernels/portable_flexglue.cu).

use velox_core::flexglue::FlexOp;
use velox_core::{Error, Result};

use crate::{status, CudaBuffer};

extern "C" {
    fn velox_flexglue_unfold(x: *const f32, out: *mut f32, h: i32, w: i32, c: i32, kernel: i32, stride: i32, pad: i32) -> i32;
    fn velox_flexglue_dwconv7(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, h: i32, w: i32, dim: i32) -> i32;
    fn velox_flexglue_scale_add(x: *mut f32, y: *const f32, gamma: *const f32, rows: i32, dim: i32) -> i32;
    fn velox_flexglue_upsample_add(x: *mut f32, y: *const f32, h: i32, w: i32, ch: i32, cw: i32, dim: i32) -> i32;
    fn velox_flexglue_rotary(x: *mut f32, cos_sin: *const f32, rows: i32, heads: i32, head_dim: i32) -> i32;
    fn velox_flexglue_density(points: *const f32, out: *mut f32, n: i32, deviation: f32) -> i32;
    fn velox_flexglue_normalize(x: *mut f32, rows: i32, dim: i32) -> i32;
    fn velox_flexglue_relu(x: *mut f32, len: i64) -> i32;
    fn velox_flexglue_readout(logits: *const f32, temperature: f32, out: *mut f32, n: i32, h: i32, w: i32) -> i32;
    fn velox_flexglue_sample(x: *const f32, points: *const f32, stride: i32, out: *mut f32, n: i32, h: i32, w: i32, dim: i32) -> i32;
    fn velox_flexglue_finish(m: *mut f32, offsets: *const f32, gate: *const f32, n: i32, bins: i32, h: i32, w: i32) -> i32;
}

fn i(v: usize) -> Result<i32> {
    i32::try_from(v).map_err(|_| Error::Shape(format!("flexglue: size {v}")))
}

/// Requires each `(buffer, slots)` to fit and nothing to be empty.
fn need(what: &str, bufs: &[(&CudaBuffer, usize)]) -> Result<()> {
    for (n, (b, slots)) in bufs.iter().enumerate() {
        if *slots == 0 || b.len < *slots {
            return Err(Error::Shape(format!("{what}: buffer {n} has {} slots, needs {slots}", b.len)));
        }
    }
    Ok(())
}

pub(crate) fn run(op: FlexOp<'_, CudaBuffer>) -> Result<()> {
    let what = op.name();
    // SAFETY (every call below): `need` checked each buffer against the shape the kernel reads or
    // writes; the kernels keep no pointer past the stream's work.
    let code = match op {
        FlexOp::Unfold { x, out, h, w, c, kernel, stride, pad } => {
            if kernel == 0 || stride == 0 || h + 2 * pad < kernel || w + 2 * pad < kernel {
                return Err(Error::Shape(format!("{what}: {h}x{w}, kernel {kernel}, stride {stride}")));
            }
            let cells = ((h + 2 * pad - kernel) / stride + 1) * ((w + 2 * pad - kernel) / stride + 1);
            need(what, &[(x, h * w * c), (out, cells * kernel * kernel * c)])?;
            unsafe { velox_flexglue_unfold(x.as_ptr(), out.as_mut_ptr(), i(h)?, i(w)?, i(c)?, i(kernel)?, i(stride)?, i(pad)?) }
        }
        FlexOp::DwConv7 { x, weight, bias, out, h, w, dim } => {
            need(what, &[(x, h * w * dim), (weight, 49 * dim), (bias, dim), (out, h * w * dim)])?;
            unsafe { velox_flexglue_dwconv7(x.as_ptr(), weight.as_ptr(), bias.as_ptr(), out.as_mut_ptr(), i(h)?, i(w)?, i(dim)?) }
        }
        FlexOp::ScaleAdd { x, y, gamma, rows, dim } => {
            need(what, &[(x, rows * dim), (y, rows * dim), (gamma, dim)])?;
            unsafe { velox_flexglue_scale_add(x.as_mut_ptr(), y.as_ptr(), gamma.as_ptr(), i(rows)?, i(dim)?) }
        }
        FlexOp::UpsampleAdd { x, y, h, w, ch, cw, dim } => {
            need(what, &[(x, h * w * dim), (y, ch * cw * dim)])?;
            unsafe { velox_flexglue_upsample_add(x.as_mut_ptr(), y.as_ptr(), i(h)?, i(w)?, i(ch)?, i(cw)?, i(dim)?) }
        }
        FlexOp::Rotary { x, cos_sin, rows, heads, head_dim } => {
            need(what, &[(x, rows * heads * head_dim), (cos_sin, rows * head_dim)])?;
            unsafe { velox_flexglue_rotary(x.as_mut_ptr(), cos_sin.as_ptr(), i(rows)?, i(heads)?, i(head_dim)?) }
        }
        FlexOp::Normalize { x, rows, dim } => {
            need(what, &[(x, rows * dim)])?;
            unsafe { velox_flexglue_normalize(x.as_mut_ptr(), i(rows)?, i(dim)?) }
        }
        FlexOp::Relu { x, len } => {
            need(what, &[(x, len)])?;
            unsafe { velox_flexglue_relu(x.as_mut_ptr(), len as i64) }
        }
        FlexOp::Readout { logits, temperature, out, n, h, w } => {
            need(what, &[(logits, n * h * w), (out, n * 3)])?;
            unsafe { velox_flexglue_readout(logits.as_ptr(), temperature, out.as_mut_ptr(), i(n)?, i(h)?, i(w)?) }
        }
        FlexOp::Sample { x, points, stride, out, n, h, w, dim } => {
            need(what, &[(x, h * w * dim), (points, (n.max(1) - 1) * stride + 2), (out, n * dim)])?;
            unsafe { velox_flexglue_sample(x.as_ptr(), points.as_ptr(), i(stride)?, out.as_mut_ptr(), i(n)?, i(h)?, i(w)?, i(dim)?) }
        }
        FlexOp::Density { points, out, n, deviation } => {
            need(what, &[(points, n * 4), (out, n)])?;
            unsafe { velox_flexglue_density(points.as_ptr(), out.as_mut_ptr(), i(n)?, deviation) }
        }
        FlexOp::Finish { matches, offsets, gate, n, bins, h, w } => {
            need(what, &[(matches, n * 3), (offsets, n * 2 * (bins + 2)), (gate, n)])?;
            unsafe { velox_flexglue_finish(matches.as_mut_ptr(), offsets.as_ptr(), gate.as_ptr(), i(n)?, i(bins)?, i(h)?, i(w)?) }
        }
    };
    status(code, what)
}
