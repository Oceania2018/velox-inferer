//! The FlexGlue matcher's pieces that no other model needs (velox-models `flexglue.rs`): feature
//! maps are `[h * w, channels]` rows, so convolutions are [`FlexOp::Unfold`] followed by
//! [`crate::Backend::linear`]. Run by [`crate::Backend::flexglue`]; device backends only.

/// A layer norm's weight, bias and epsilon ([`crate::Backend::layer_norm`]).
pub struct LayerNorm<'a, Buf> {
    pub weight: &'a Buf,
    pub bias: &'a Buf,
    pub eps: f32,
}

/// Widest row the normalizing ops take.
pub const MAX_NORM: usize = 1024;

/// One op; every buffer is f32. The normalizing ones fuse what a composition of `add_bias`,
/// `layer_norm`, activations and copies would do in a pass each.
pub enum FlexOp<'a, Buf> {
    /// Convolution windows as rows: `out[oy * ow + ox] = x[(oy*stride - pad + ky) * w + ox*stride
    /// - pad + kx]` for `ky`, `kx` in `0..kernel` (row-major, zeros outside), each `c` values;
    /// `oh = (h + 2 pad - kernel) / stride + 1`, `ow` alike.
    Unfold { x: &'a Buf, out: &'a mut Buf, h: usize, w: usize, c: usize, kernel: usize, stride: usize, pad: usize },
    /// Depthwise 7x7 convolution with zero padding 3 (`weight` is `[49, dim]`), then `norm`.
    DwConv7Norm { x: &'a Buf, weight: &'a Buf, bias: &'a Buf, norm: LayerNorm<'a, Buf>, out: &'a mut Buf, h: usize, w: usize, dim: usize },
    /// `x[r, d] += gamma[d] * (y[r, d] + bias[d])`; no `gamma`: ones.
    Residual { x: &'a mut Buf, y: &'a Buf, bias: &'a Buf, gamma: Option<&'a Buf>, rows: usize, dim: usize },
    /// `x += ` the `[ch * cw, dim]` map `y` resized to `h x w` (bilinear, half-pixel centers).
    UpsampleAdd { x: &'a mut Buf, y: &'a Buf, h: usize, w: usize, ch: usize, cw: usize, dim: usize },
    /// Attention inputs from a projection: columns `first..first + heads * head_dim` of the
    /// `cols`-wide `x`, plus `bias`, then per head `norm`, then its pairs `(2i, 2i + 1)` rotated by
    /// the row's angles (`cos_sin`: `[rows, head_dim / 2, 2]`). `swap` exchanges the two halves of
    /// the output's rows.
    Heads {
        x: &'a Buf, cols: usize, first: usize, bias: &'a Buf, norm: Option<LayerNorm<'a, Buf>>, cos_sin: Option<&'a Buf>,
        swap: bool, out: &'a mut Buf, rows: usize, heads: usize, head_dim: usize,
    },
    /// `out[r] = [x[r], norm(y[r] + bias)]`, `dim` values each.
    ConcatNorm { x: &'a Buf, y: &'a Buf, bias: &'a Buf, norm: LayerNorm<'a, Buf>, out: &'a mut Buf, rows: usize, dim: usize },
    /// `out = act(norm(x + bias))`: `max(v, 0)`, or the erf GELU when `gelu`.
    NormAct { x: &'a Buf, bias: &'a Buf, norm: LayerNorm<'a, Buf>, gelu: bool, out: &'a mut Buf, rows: usize, dim: usize },
    /// Rows scaled to unit length.
    Normalize { x: &'a mut Buf, rows: usize, dim: usize },
    /// Per row of `logits` (`[n, h * w]`): `y = (temperature * logits - max) / 2`, the 1.5-entmax
    /// distribution `p = (y - tau)+^2`, and its 3x3 window around the maximum (clamped at the
    /// border): `out[r] = (x, y, mass)`, the window's mean cell center in `[-1, 1]` and its sum
    /// (a clamped cell counts once in the sum).
    Readout { logits: &'a Buf, temperature: f32, out: &'a mut Buf, n: usize, h: usize, w: usize },
    /// The `[h * w, dim]` map `x` read bilinearly at `points[r * stride ..][..2]` (`[-1, 1]`,
    /// half-pixel centers, border padding).
    Sample { x: &'a Buf, points: &'a Buf, stride: usize, out: &'a mut Buf, n: usize, h: usize, w: usize, dim: usize },
    /// `out[r] = sum over s of exp(-|points[r] - points[s]|^2 / (2 deviation^2))` for `n` points of
    /// four coordinates.
    Density { points: &'a Buf, out: &'a mut Buf, n: usize, deviation: f32 },
    /// Finishes `matches[r] = (x, y, mass)`: adds the offsets read from `offsets` (`[n, 2, bins + 2]`
    /// logits, the last bin unused; the softmax mean spans +-1 cell of the `h x w` map), and
    /// multiplies the mass by `sigmoid(gate[r])`.
    Finish { matches: &'a mut Buf, offsets: &'a Buf, gate: &'a Buf, n: usize, bins: usize, h: usize, w: usize },
}

impl<Buf> FlexOp<'_, Buf> {
    /// For timings and errors.
    pub fn name(&self) -> &'static str {
        match self {
            FlexOp::Unfold { .. } => "flexglue unfold",
            FlexOp::DwConv7Norm { .. } => "flexglue dwconv7_norm",
            FlexOp::Residual { .. } => "flexglue residual",
            FlexOp::UpsampleAdd { .. } => "flexglue upsample_add",
            FlexOp::Heads { .. } => "flexglue heads",
            FlexOp::ConcatNorm { .. } => "flexglue concat_norm",
            FlexOp::NormAct { .. } => "flexglue norm_act",
            FlexOp::Normalize { .. } => "flexglue normalize",
            FlexOp::Readout { .. } => "flexglue readout",
            FlexOp::Sample { .. } => "flexglue sample",
            FlexOp::Density { .. } => "flexglue density",
            FlexOp::Finish { .. } => "flexglue finish",
        }
    }
}
