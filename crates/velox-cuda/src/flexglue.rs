//! [`Backend::flexglue`](velox_core::Backend::flexglue) on the portable kernels
//! (kernels/portable_flexglue.cu).

use velox_core::flexglue::{FlexOp, LayerNorm, MAX_NORM};
use velox_core::{Error, Result};

use crate::{status, CudaBuffer};

extern "C" {
    fn velox_flexglue_unfold(x: *const f32, out: *mut f32, h: i32, w: i32, c: i32, kernel: i32, stride: i32, pad: i32) -> i32;
    fn velox_flexglue_dwconv7_norm(x: *const f32, weight: *const f32, bias: *const f32, nw: *const f32, nb: *const f32, eps: f32, out: *mut f32, h: i32, w: i32, dim: i32) -> i32;
    fn velox_flexglue_residual(x: *mut f32, y: *const f32, bias: *const f32, gamma: *const f32, rows: i32, dim: i32) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn velox_flexglue_heads(x: *const f32, cols: i32, bias: *const f32, nw: *const f32, nb: *const f32, eps: f32, cos_sin: *const f32, shift: i32, out: *mut f32, rows: i32, heads: i32, head_dim: i32) -> i32;
    fn velox_flexglue_concat_norm(x: *const f32, y: *const f32, bias: *const f32, nw: *const f32, nb: *const f32, eps: f32, out: *mut f32, rows: i32, dim: i32) -> i32;
    fn velox_flexglue_norm_act(x: *const f32, bias: *const f32, nw: *const f32, nb: *const f32, eps: f32, gelu: i32, out: *mut f32, rows: i32, dim: i32) -> i32;
    fn velox_flexglue_upsample_add(x: *mut f32, y: *const f32, h: i32, w: i32, ch: i32, cw: i32, dim: i32) -> i32;
    fn velox_flexglue_density(points: *const f32, out: *mut f32, n: i32, deviation: f32) -> i32;
    fn velox_flexglue_normalize(x: *mut f32, rows: i32, dim: i32) -> i32;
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

/// Requires `norm` to cover rows of `dim`, and a kernel's shared memory to hold one.
fn normed(what: &str, norm: &LayerNorm<'_, CudaBuffer>, dim: usize) -> Result<()> {
    if dim > MAX_NORM {
        return Err(Error::Shape(format!("{what}: rows of {dim}, at most {MAX_NORM}")));
    }
    need(what, &[(norm.weight, dim), (norm.bias, dim)])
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
        FlexOp::DwConv7Norm { x, weight, bias, norm, out, h, w, dim } => {
            normed(what, &norm, dim)?;
            need(what, &[(x, h * w * dim), (weight, 49 * dim), (bias, dim), (out, h * w * dim)])?;
            let (nw, nb) = (norm.weight.as_ptr(), norm.bias.as_ptr());
            unsafe {
                velox_flexglue_dwconv7_norm(
                    x.as_ptr(), weight.as_ptr(), bias.as_ptr(), nw, nb, norm.eps, out.as_mut_ptr(), i(h)?, i(w)?, i(dim)?,
                )
            }
        }
        FlexOp::Residual { x, y, bias, gamma, rows, dim } => {
            need(what, &[(x, rows * dim), (y, rows * dim), (bias, dim), (gamma.unwrap_or(bias), dim)])?;
            let gamma = gamma.map_or(std::ptr::null(), |g| g.as_ptr());
            unsafe { velox_flexglue_residual(x.as_mut_ptr(), y.as_ptr(), bias.as_ptr(), gamma, i(rows)?, i(dim)?) }
        }
        FlexOp::UpsampleAdd { x, y, h, w, ch, cw, dim } => {
            need(what, &[(x, h * w * dim), (y, ch * cw * dim)])?;
            unsafe { velox_flexglue_upsample_add(x.as_mut_ptr(), y.as_ptr(), i(h)?, i(w)?, i(ch)?, i(cw)?, i(dim)?) }
        }
        FlexOp::Heads { x, cols, first, bias, norm, cos_sin, swap, out, rows, heads, head_dim } => {
            let dim = heads * head_dim;
            if head_dim % 32 != 0 || !(1..=32).contains(&heads) || first + dim > cols || (swap && rows % 2 != 0) {
                return Err(Error::Shape(format!("{what}: {heads} heads of {head_dim} at {first} of {cols}, {rows} rows")));
            }
            need(what, &[(x, rows * cols), (bias, dim), (out, rows * dim), (cos_sin.unwrap_or(out), rows * head_dim)])?;
            if let Some(n) = &norm {
                normed(what, n, head_dim)?;
            }
            let null = std::ptr::null();
            let (nw, nb, eps) = norm.map_or((null, null, 0.0), |n| (n.weight.as_ptr(), n.bias.as_ptr(), n.eps));
            unsafe {
                velox_flexglue_heads(
                    x.as_ptr().add(first), i(cols)?, bias.as_ptr(), nw, nb, eps, cos_sin.map_or(null, |c| c.as_ptr()),
                    i(if swap { rows / 2 } else { 0 })?, out.as_mut_ptr(), i(rows)?, i(heads)?, i(head_dim)?,
                )
            }
        }
        FlexOp::ConcatNorm { x, y, bias, norm, out, rows, dim } => {
            normed(what, &norm, dim)?;
            need(what, &[(x, rows * dim), (y, rows * dim), (bias, dim), (out, 2 * rows * dim)])?;
            let (nw, nb) = (norm.weight.as_ptr(), norm.bias.as_ptr());
            unsafe {
                velox_flexglue_concat_norm(
                    x.as_ptr(), y.as_ptr(), bias.as_ptr(), nw, nb, norm.eps, out.as_mut_ptr(), i(rows)?, i(dim)?,
                )
            }
        }
        FlexOp::NormAct { x, bias, norm, gelu, out, rows, dim } => {
            normed(what, &norm, dim)?;
            need(what, &[(x, rows * dim), (bias, dim), (out, rows * dim)])?;
            let (nw, nb) = (norm.weight.as_ptr(), norm.bias.as_ptr());
            unsafe {
                velox_flexglue_norm_act(
                    x.as_ptr(), bias.as_ptr(), nw, nb, norm.eps, i32::from(gelu), out.as_mut_ptr(), i(rows)?, i(dim)?,
                )
            }
        }
        FlexOp::Normalize { x, rows, dim } => {
            need(what, &[(x, rows * dim)])?;
            unsafe { velox_flexglue_normalize(x.as_mut_ptr(), i(rows)?, i(dim)?) }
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
