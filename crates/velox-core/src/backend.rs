//! The device op contract every backend implements (CPU, CUDA, and later HIP).
//!
//! Layouts are row-major f32. Implementations must validate shapes with [`crate::check`] so that
//! every backend rejects the same malformed calls. Buffers may be longer than an op needs, which
//! lets a model reuse workspaces sized for its largest batch.

use std::fmt;

use crate::error::{Error, Result};
use crate::format::WeightFormat;
use crate::kv::KvFormat;
use crate::op::Op;
use crate::profile::DeviceProfile;
use crate::state::StateFormat;

/// [`Backend::alloc_host`] callable from any thread: pinning system RAM is slow (about 1 ms per
/// MiB), so a background thread can prepare it while the device works.
pub type HostAlloc<T> = std::sync::Arc<dyn Fn(usize) -> Result<T> + Send + Sync>;

/// A point in a backend's work queue ([`Backend::fence`]): once it is reached, all work queued
/// before it has run. Waiting on one waits for that work only, not for work queued after it.
pub trait QueuePoint: Send + Sync {
    /// Blocks until the point is reached.
    fn wait(&self) -> Result<()>;
}

/// A shared [`QueuePoint`]: one recording can guard several pieces of storage.
pub type Fence = std::sync::Arc<dyn QueuePoint>;

/// Pinned system RAM of this process ([`Backend::host_pinned`]), in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostPinned {
    /// Reserved ahead of use ([`Backend::reserve_host`]).
    pub reserved: usize,
    /// Of `reserved`, held by no buffer (returned or never handed out).
    pub reserved_free: usize,
    /// Pinned outside the reservation (when it had no room) and alive: unbounded, so worth
    /// watching. Includes storage pinned before the reservation was made (weights kept in RAM).
    pub outside: usize,
    /// Buffers behind `outside`.
    pub outside_buffers: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    Cpu,
    Cuda,
    /// AMD ROCm/HIP. Reserved: no implementation yet (docs/adding-amd.md).
    Hip,
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            BackendKind::Cpu => "cpu",
            BackendKind::Cuda => "cuda",
            BackendKind::Hip => "hip",
        })
    }
}

/// Causal grouped-query attention over a KV cache.
///
/// `q` is `[tokens, heads, head_dim]` for positions `pos0 .. pos0 + tokens`. `k` and `v` are
/// `[capacity, kv_heads]` caches of rows stored in format `kv` whose first `pos0 + tokens`
/// positions are valid. Query head `h` reads KV head `h / (heads / kv_heads)`. Token `t` attends to
/// keys `0 ..= pos0 + t`. The result is exact softmax attention over the rows the cache represents
/// (see [`crate::kv`]; for `F32` the stored values themselves).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnShape {
    pub tokens: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub pos0: usize,
    pub kv: KvFormat,
}

impl AttnShape {
    pub fn kv_len(&self) -> usize {
        self.pos0 + self.tokens
    }

    pub fn scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }
}

/// Stores `tokens` rows of K and V (`[tokens, kv_heads, head_dim]` f32, from row 0) into caches of
/// format `format` at positions `pos0 .. pos0 + tokens`, encoded as [`crate::kv::encode_row`]
/// specifies (bit-exact). Other cache rows are left untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvStoreShape {
    pub tokens: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub pos0: usize,
    pub format: KvFormat,
}

/// Rotary embedding (rotate-half / NeoX layout) applied in place to `[tokens, heads, head_dim]`,
/// over the first `rotary_dim` dims of each head (the rest pass through). With `R = rotary_dim`,
/// pair `(i, i + R/2)` of token `t` rotates by `(pos0 + t) * theta^(-2i/R)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeShape {
    pub tokens: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub pos0: usize,
    pub theta: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormKind {
    /// `y = x * rsqrt(mean(x²) + eps) * w`
    Plain,
    /// `y = x * rsqrt(mean(x²) + eps) * (1 + w)` (zero-centred weights)
    Offset,
}

/// Causal depthwise convolution over `tokens` rows of `channels`, kernel `width`, then SiLU:
/// with `u = [state; x]` (`state` holds the previous `width - 1` input rows, oldest first),
/// `out[t, c] = silu(Σ_j weight[j, c] · u[t + j, c])`; tap `width - 1` is the current token.
/// `state` is updated to the last `width - 1` rows of `u`. `weight` is `[width, channels]` f32.
/// Only rows `row0 .. row0 + tokens` of `x` and `out` are read and written, so a chunk can be
/// processed in segments (recurrent state snapshots inside one prefill chunk).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvShape {
    pub tokens: usize,
    pub channels: usize,
    pub width: usize,
    pub row0: usize,
}

/// A 2-D convolution over NHWC images. The weight is `[c_out, kh, kw, c_in / groups]` (f32), so
/// its innermost run lines up with a pixel's channels. `groups == c_in == c_out` is depthwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv2dShape {
    pub images: usize,
    pub h: usize,
    pub w: usize,
    pub c_in: usize,
    pub c_out: usize,
    /// `[height, width]`, as are `stride`, `pad` (zero padding before the first row / column) and
    /// `pad_end` (after the last).
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub pad: [usize; 2],
    pub pad_end: [usize; 2],
    pub groups: usize,
}

impl Conv2dShape {
    /// Output height; 0 when the kernel does not fit the padded input.
    pub fn out_h(&self) -> usize {
        (self.h + self.pad[0] + self.pad_end[0])
            .checked_sub(self.kernel[0])
            .map_or(0, |d| d / self.stride[0].max(1) + 1)
    }
    pub fn out_w(&self) -> usize {
        (self.w + self.pad[1] + self.pad_end[1])
            .checked_sub(self.kernel[1])
            .map_or(0, |d| d / self.stride[1].max(1) + 1)
    }
    pub fn in_len(&self) -> usize {
        self.images * self.h * self.w * self.c_in
    }
    pub fn out_len(&self) -> usize {
        self.images * self.out_h() * self.out_w() * self.c_out
    }
    pub fn weight_len(&self) -> usize {
        self.c_out * self.kernel[0] * self.kernel[1] * (self.c_in / self.groups.max(1))
    }
}

/// Host reference of [`Backend::conv2d`], accumulating in f64.
pub fn conv2d_host(x: &[f32], weight: &[f32], bias: Option<&[f32]>, s: Conv2dShape) -> Vec<f32> {
    let (ho, wo) = (s.out_h(), s.out_w());
    let (gin, gout) = (s.c_in / s.groups, s.c_out / s.groups);
    let [kh, kw] = s.kernel;
    let mut y = vec![0f32; s.out_len()];
    for (i, out) in y.iter_mut().enumerate() {
        let (pixel, co) = (i / s.c_out, i % s.c_out);
        let (ox, oy, image) = (pixel % wo, pixel / wo % ho, pixel / (wo * ho));
        let mut acc = bias.map_or(0.0, |b| f64::from(b[co]));
        for ky in 0..kh {
            let iy = (oy * s.stride[0] + ky) as isize - s.pad[0] as isize;
            if iy < 0 || iy >= s.h as isize {
                continue;
            }
            for kx in 0..kw {
                let ix = (ox * s.stride[1] + kx) as isize - s.pad[1] as isize;
                if ix < 0 || ix >= s.w as isize {
                    continue;
                }
                let src =
                    ((image * s.h + iy as usize) * s.w + ix as usize) * s.c_in + co / gout * gin;
                let tap = ((co * kh + ky) * kw + kx) * gin;
                for c in 0..gin {
                    acc += f64::from(x[src + c]) * f64::from(weight[tap + c]);
                }
            }
        }
        *out = acc as f32;
    }
    y
}

/// Host reference of [`Backend::conv2d_f16`]: [`conv2d_host`] over the binary16 roundings of the
/// input and of `weight`.
pub fn conv2d_f16_host(x: &[f32], weight: &[u16], bias: Option<&[f32]>, s: Conv2dShape) -> Vec<f32> {
    let half = |v: &f32| crate::format::f16_to_f32(crate::format::f32_to_f16(*v));
    let x: Vec<f32> = x.iter().map(half).collect();
    let weight: Vec<f32> = weight.iter().map(|&w| crate::format::f16_to_f32(w)).collect();
    conv2d_host(&x, &weight, bias, s)
}

/// Host reference of [`Backend::max_pool2d`]: the largest input value under each window of
/// `shape` (depthwise: `c_in == c_out == groups`). Positions outside the image do not count, which
/// equals zero padding for non-negative inputs.
pub fn max_pool2d_host(x: &[f32], s: Conv2dShape) -> Vec<f32> {
    let (ho, wo, c) = (s.out_h(), s.out_w(), s.c_in);
    let mut y = vec![0f32; s.out_len()];
    for (i, out) in y.iter_mut().enumerate() {
        let (pixel, ch) = (i / c, i % c);
        let (ox, oy, image) = (pixel % wo, pixel / wo % ho, pixel / (wo * ho));
        let mut best = f32::NEG_INFINITY;
        for ky in 0..s.kernel[0] {
            for kx in 0..s.kernel[1] {
                let iy = (oy * s.stride[0] + ky) as isize - s.pad[0] as isize;
                let ix = (ox * s.stride[1] + kx) as isize - s.pad[1] as isize;
                if iy >= 0 && iy < s.h as isize && ix >= 0 && ix < s.w as isize {
                    best = best.max(x[((image * s.h + iy as usize) * s.w + ix as usize) * c + ch]);
                }
            }
        }
        *out = best;
    }
    y
}

/// Bilinear upsampling of NHWC images by a whole factor, sampling at pixel centres
/// (`align_corners = false`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UpsampleShape {
    pub images: usize,
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub scale: usize,
}

/// The two source positions of output position `i` of `len` input positions, and the second's
/// weight.
fn upsample_tap(i: usize, scale: usize, len: usize) -> (usize, usize, f32) {
    let p = ((i as f32 + 0.5) / scale as f32 - 0.5).max(0.0);
    let lo = (p as usize).min(len - 1);
    (lo, (lo + 1).min(len - 1), p - lo as f32)
}

/// Host reference of [`Backend::upsample_bilinear`].
pub fn upsample_bilinear_host(x: &[f32], s: UpsampleShape) -> Vec<f32> {
    let (ho, wo) = (s.h * s.scale, s.w * s.scale);
    let mut y = vec![0f32; s.images * ho * wo * s.c];
    for (i, out) in y.iter_mut().enumerate() {
        let (pixel, c) = (i / s.c, i % s.c);
        let (ox, oy, image) = (pixel % wo, pixel / wo % ho, pixel / (wo * ho));
        let (y0, y1, fy) = upsample_tap(oy, s.scale, s.h);
        let (x0, x1, fx) = upsample_tap(ox, s.scale, s.w);
        let at = |yy: usize, xx: usize| x[((image * s.h + yy) * s.w + xx) * s.c + c];
        let top = at(y0, x0) * (1.0 - fx) + at(y0, x1) * fx;
        let bottom = at(y1, x0) * (1.0 - fx) + at(y1, x1) * fx;
        *out = top * (1.0 - fy) + bottom * fy;
    }
    y
}

/// The sampling half of a modulated deformable 3x3 convolution over one `h x w x c` map whose
/// channels split into `groups` sharing their offsets. `offsets` is `[h, w, 27 * groups]`: for each
/// group and tap a `(dy, dx)` pair, then one modulation logit per group and tap. The output is
/// `[h, w, 9 * c]` with channel `ci`, tap `k` in column `ci * 9 + k`, so the convolution itself is
/// a `linear` over it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeformShape {
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub groups: usize,
}

/// Host reference of [`Backend::deform_sample`].
pub fn deform_sample_host(x: &[f32], offsets: &[f32], s: DeformShape) -> Vec<f32> {
    let (per, stride) = (s.c / s.groups, 27 * s.groups);
    let mut y = vec![0f32; s.h * s.w * s.c * 9];
    for (i, out) in y.iter_mut().enumerate() {
        let (pixel, column) = (i / (s.c * 9), i % (s.c * 9));
        let (ci, k) = (column / 9, column % 9);
        let g = ci / per;
        let o = &offsets[pixel * stride..][..stride];
        let py = (pixel / s.w) as f32 + (k / 3) as f32 - 1.0 + o[(g * 9 + k) * 2];
        let px = (pixel % s.w) as f32 + (k % 3) as f32 - 1.0 + o[(g * 9 + k) * 2 + 1];
        let at = |yy: f32, xx: f32| {
            if yy >= 0.0 && yy < s.h as f32 && xx >= 0.0 && xx < s.w as f32 {
                x[(yy as usize * s.w + xx as usize) * s.c + ci]
            } else {
                0.0
            }
        };
        let (y0, x0) = (py.floor(), px.floor());
        let (fy, fx) = (py - y0, px - x0);
        let top = at(y0, x0) * (1.0 - fx) + at(y0, x0 + 1.0) * fx;
        let bottom = at(y0 + 1.0, x0) * (1.0 - fx) + at(y0 + 1.0, x0 + 1.0) * fx;
        let mask = Activation::Sigmoid.apply(o[18 * s.groups + g * 9 + k]);
        *out = (top * (1.0 - fy) + bottom * fy) * mask;
    }
    y
}

/// Elementwise functions of [`Backend::activate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Relu,
    /// `x * clamp(x + 3, 0, 6) / 6`
    Hardswish,
    Sigmoid,
}

impl Activation {
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Activation::Relu => x.max(0.0),
            Activation::Hardswish => x * (x + 3.0).clamp(0.0, 6.0) / 6.0,
            Activation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        }
    }
}

/// Gated DeltaNet over `tokens` steps.
///
/// `qkv` rows are `[q (k_heads·k_dim) | k (k_heads·k_dim) | v (v_heads·v_dim)]`; `ab` rows are
/// `[a (v_heads) | b (v_heads)]`. Value head `h` uses key head `h / (v_heads / k_heads)`.
/// `state` is `[v_heads, v_dim, k_dim]` f32, updated in place; `out` is `[tokens, v_heads, v_dim]`.
/// Per step: `g = -exp(a_log)·softplus(a + dt_bias)`, `β = sigmoid(b)`, q and k L2-normalised
/// (`x / sqrt(Σx² + 1e-6)`), `S = e^g·S`, `S += (β(v − S k)) ⊗ k`, `o = S q / sqrt(k_dim)`.
/// Only rows `row0 .. row0 + tokens` of `qkv`, `ab` and `out` are read and written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnShape {
    pub tokens: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub row0: usize,
}

/// One copy of [`Backend::copy_batch`]:
/// `dsts[dst][dst_offset ..][.. len] = src[src_offset ..][.. len]`.
pub struct CopySpec<'a, Buf> {
    pub src: &'a Buf,
    pub src_offset: usize,
    pub dst: usize,
    pub dst_offset: usize,
    pub len: usize,
}

/// One sequence's window in a batched recurrence ([`Backend::conv1d_silu_sessions`],
/// [`Backend::gated_delta_net_sessions`]): rows `row0 .. row0 + tokens` of the inputs and outputs,
/// from `state`, which is not written.
pub struct SessionWindow<'a, Buf> {
    pub state: &'a Buf,
    pub row0: usize,
    pub tokens: usize,
}

/// One Gated DeltaNet layer of [`Backend::gdn_replay`].
pub struct GdnReplayLayer<'a, Buf> {
    /// `[tokens, channels]` conv1d inputs of the window.
    pub qkv: &'a Buf,
    /// `[tokens, channels]` conv1d_silu outputs of the window (from the same starting state).
    pub conv_out: &'a Buf,
    /// `[tokens, 2 * v_heads]` gate inputs.
    pub ab: &'a Buf,
    pub a_log: &'a Buf,
    pub dt_bias: &'a Buf,
    /// `[width - 1, channels]` conv state, advanced in place.
    pub conv_state: &'a mut Buf,
    /// `[v_heads, v_dim, k_dim]` recurrent state, advanced in place.
    pub ssm: &'a mut Buf,
}

/// [`Backend::graph`] key flag: the recorded work is static (see there).
pub const GRAPH_STATIC: u64 = 1 << 63;

/// Static graph steps that attend over a KV cache are recorded per bucket of this many keys: the
/// backend sizes attention grids for the bucket and reads the actual length on the device.
pub const GRAPH_KV_BUCKET: usize = 1024;

/// Keys a static graph step's KV bucket covers for `kv` keys: the next power of two, at least
/// [`GRAPH_KV_BUCKET`]. Every new bucket records a new graph, and instantiating one under WSL/WDDM
/// spent 0.9-1.8 s at 22-27K keys (RTX 5090, Qwen4-35B-A3B verify) and 2.5-46 s at 124K keys (RTX
/// 5090 Laptop): with 2K-key buckets past 16K, a CUA session growing from 16K to 27K keys stalled
/// three times. Grids sized for the bucket overshoot the actual length by up to 2x, but kernels
/// stop at the actual length: verify at 20K keys under a 32K bucket measured the same as under a
/// 22.5K one (7.5 ms a round).
pub fn graph_kv_keys(kv: usize) -> usize {
    kv.max(1).next_power_of_two().max(GRAPH_KV_BUCKET)
}

/// The bucket index a static graph key carries in bits 24..40 for `kv` keys (see
/// [`graph_kv_keys`]); the backend reads it back as index x [`GRAPH_KV_BUCKET`] keys.
pub fn graph_kv_index(kv: usize) -> u64 {
    (graph_kv_keys(kv) / GRAPH_KV_BUCKET) as u64 & 0xffff
}

/// Non-causal attention of a query block over a sliding-window context (DFlash drafting).
///
/// `q` is `[tokens, heads, head_dim]` for positions `pos0 .. pos0 + tokens`. Context keys live in
/// ring caches `[ring, kv_heads, head_dim]`, position `p` at row `p % ring`, valid for
/// `ctx_lo <= p < pos0` (`pos0 - ctx_lo <= ring`). The block's own keys are `[tokens, kv_heads,
/// head_dim]`. Token `i` attends to context positions `p` with `pos0 + i - p < window` and to every
/// block row (`tokens <= window`), or with `causal` to block rows `0 ..= i` only. Query head `h`
/// reads KV head `h / (heads / kv_heads)`; scores are scaled by `1 / sqrt(head_dim)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockAttnShape {
    pub tokens: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub pos0: usize,
    pub ctx_lo: usize,
    pub window: usize,
    pub ring: usize,
    pub causal: bool,
}

/// One sequence's context in [`Backend::attention_block_sessions`]: `pos0`, `ctx_lo` and the ring
/// caches as [`BlockAttnShape`] describes them.
pub struct BlockWindow<'a, Buf> {
    pub k_ctx: &'a Buf,
    pub v_ctx: &'a Buf,
    pub pos0: usize,
    pub ctx_lo: usize,
}

/// DSpine's adjacent message ([`Backend::prev_gate`]) over `rows` rows in blocks of `block` rows
/// (one block per sequence's draft block). `packed` is `[rows, 3 rank]`, each row `(q | s | v)`;
/// `bias` is `[rank]`. Row `r` past its block's first gets `out[r] = sigmoid(q[r] + s[r - 1] +
/// bias) * v[r - 1]`; a block's first row (its anchor) gets zeros.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrevGateShape {
    pub rows: usize,
    pub rank: usize,
    pub block: usize,
}

/// DSpine's residual write ([`Backend::rms_residual_add`]) over `x` (`[rows, cols]`) in blocks of
/// `block` rows: `rms[r] = sqrt(mean_c x[r][c]^2)` of the row before the update, then `x[r] +=
/// rms[r] * delta[r]` for every row past its block's first (a block's anchor row is unchanged).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmsResidualShape {
    pub rows: usize,
    pub cols: usize,
    pub block: usize,
}

impl BlockAttnShape {
    /// First context position token `i` sees.
    pub fn ctx_start(&self, i: usize) -> usize {
        (self.pos0 + i + 1)
            .saturating_sub(self.window)
            .max(self.ctx_lo)
    }
}

/// Dynamic grouped convolution of DFlash2, side `side` (0: branch input, 1: branch output), over
/// `rows` consecutive positions: blocks of `block` rows (several sequences' draft blocks; 0: one
/// block of all rows), each convolved on its own. With `G = channels / group`, `base` is `[2 sides,
/// 2 taps, channels]` and `delta` is `[rows, 4 G]` (column `(2 side + tap) G + g`). For channel
/// `h` of group `g = h / group`:
///
/// `y[i][h] = (base[side][0][h] + delta[i][2 side G + g]) x[i][h]
///          + [i mod block > 0] (base[side][1][h] + delta[i][(2 side + 1) G + g]) x[i - 1][h]`
///
/// and `out = y`, or `out += y` with `accumulate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynConvShape {
    pub rows: usize,
    pub channels: usize,
    pub group: usize,
    pub side: usize,
    pub accumulate: bool,
    pub block: usize,
}

impl DynConvShape {
    /// Rows per independent block.
    pub fn block_rows(&self) -> usize {
        if self.block == 0 {
            self.rows.max(1)
        } else {
            self.block
        }
    }
}

/// A strided 2-D copy: `dst[dst_offset + r dst_stride + c] = src[src_offset + r src_stride + c]`
/// for `r < rows`, `c < cols`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copy2dShape {
    pub rows: usize,
    pub cols: usize,
    pub src_offset: usize,
    pub src_stride: usize,
    pub dst_offset: usize,
    pub dst_stride: usize,
}

/// Patches of a 3x3, stride 2, pad 1 convolution over `images` NHWC images `[h, w, c]`: row
/// `(i, oy, ox)` of `[images * ceil(h/2) * ceil(w/2), 9 * c]` holds column `(ky * 3 + kx) * c + ci`
/// = `x[i][2oy + ky - 1][2ox + kx - 1][ci]`, zero outside the image. A convolution is then
/// `linear` against weights in that column order, and its output is NHWC again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Im2colShape {
    pub images: usize,
    pub h: usize,
    pub w: usize,
    pub c: usize,
}

impl Im2colShape {
    pub fn out_h(&self) -> usize {
        self.h.div_ceil(2)
    }
    pub fn out_w(&self) -> usize {
        self.w.div_ceil(2)
    }
    pub fn in_len(&self) -> usize {
        self.images * self.h * self.w * self.c
    }
    pub fn out_len(&self) -> usize {
        self.images * self.out_h() * self.out_w() * 9 * self.c
    }
}

/// Host reference of [`Backend::im2col_3x3s2`].
pub fn im2col_3x3s2_host(x: &[f32], s: Im2colShape) -> Vec<f32> {
    let (ho, wo, c) = (s.out_h(), s.out_w(), s.c);
    let mut y = vec![0f32; s.out_len()];
    for i in 0..s.images {
        for oy in 0..ho {
            for ox in 0..wo {
                let row = &mut y[((i * ho + oy) * wo + ox) * 9 * c..][..9 * c];
                for ky in 0..3 {
                    let iy = (2 * oy + ky) as isize - 1;
                    if iy < 0 || iy >= s.h as isize {
                        continue;
                    }
                    for kx in 0..3 {
                        let ix = (2 * ox + kx) as isize - 1;
                        if ix < 0 || ix >= s.w as isize {
                            continue;
                        }
                        let src = ((i * s.h + iy as usize) * s.w + ix as usize) * c;
                        row[(ky * 3 + kx) * c..][..c].copy_from_slice(&x[src..src + c]);
                    }
                }
            }
        }
    }
    y
}

/// Rows of a shared KV pool (`[pool_rows, kv_heads]` rows of `kv` per cache, each
/// [`KvFormat::row_bytes`] as [`crate::kv`] lays them out) that several sequences live in, one
/// contiguous range each: decode steps of many sequences then attend and store with one call per
/// layer. See [`Backend::attention_ranges`] and [`Backend::kv_scatter`] (F32 only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolShape {
    /// Query / K / V rows of the call (one per sequence).
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub pool_rows: usize,
    pub kv: KvFormat,
}

impl PoolShape {
    /// f32 slots of one pool (K or V).
    pub fn pool_slots(&self) -> Option<usize> {
        self.kv
            .cache_slots(self.pool_rows, self.kv_heads, self.head_dim)
    }
}

/// Sequences packed back to back for [`Backend::attention_causal_seqs`]: `tokens` rows of q
/// (`[tokens, heads, head_dim]`) and of K / V (`[tokens, kv_heads, head_dim]`, F32).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeqsAttnShape {
    pub tokens: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

/// The `(start, length)` key range of every row of [`Backend::attention_causal_seqs`]: row `r` of
/// the sequence starting at `starts[s]` attends to rows `starts[s] ..= r`.
pub fn causal_seqs_ranges(starts: &[u32]) -> Vec<(u32, u32)> {
    let mut out = Vec::with_capacity(starts.last().copied().unwrap_or(0) as usize);
    for w in starts.windows(2) {
        for r in w[0]..w[1] {
            out.push((w[0], r - w[0] + 1));
        }
    }
    out
}

/// A sequence of [`Backend::attention_prefix_seqs`]: rows `start .. end` of the call attend to
/// rows `prefix_start .. prefix_start + prefix_len` (all of them: a prefix the sequence continues,
/// packed earlier in the same call), then causally to their own rows `start ..= r`. A sequence
/// without a prefix has `prefix_len` 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixSeq {
    pub start: u32,
    pub end: u32,
    pub prefix_start: u32,
    pub prefix_len: u32,
}

/// Host reference of [`Backend::attention_prefix_seqs`] (f64 accumulation, rounded to f32).
pub fn attention_prefix_seqs_host(q: &[f32], k: &[f32], v: &[f32], seqs: &[PrefixSeq], s: SeqsAttnShape) -> Vec<f32> {
    let (h, kvh, d) = (s.heads, s.kv_heads, s.head_dim);
    let group = h / kvh;
    let scale = 1.0 / (d as f64).sqrt();
    let mut out = vec![0f32; s.tokens * h * d];
    for sq in seqs {
        let prefix = sq.prefix_start as usize..(sq.prefix_start + sq.prefix_len) as usize;
        for r in sq.start as usize..sq.end as usize {
            let keys: Vec<usize> = prefix.clone().chain(sq.start as usize..=r).collect();
            for hh in 0..h {
                let kh = hh / group;
                let qv = &q[(r * h + hh) * d..][..d];
                let scores: Vec<f64> = keys
                    .iter()
                    .map(|&j| {
                        let kr = &k[(j * kvh + kh) * d..][..d];
                        qv.iter().zip(kr).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() * scale
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = scores.iter().map(|x| (x - max).exp()).collect();
                let sum: f64 = e.iter().sum();
                for c in 0..d {
                    let acc: f64 = keys
                        .iter()
                        .zip(&e)
                        .map(|(&j, w)| w * f64::from(v[(j * kvh + kh) * d + c]))
                        .sum();
                    out[(r * h + hh) * d + c] = (acc / sum) as f32;
                }
            }
        }
    }
    out
}

/// Host reference of [`Backend::attention_ranges`]: query row `r` (`[rows, heads, head_dim]`)
/// attends, causally complete, to pool rows `ranges[r].0 .. ranges[r].0 + ranges[r].1`; query head
/// `h` reads kv head `h / (heads / kv_heads)`. Scale `1 / sqrt(head_dim)`.
/// Shape of [`Backend::qk_norm_rope_kv`]: `rows` rows of a fused `q | k | v` projection
/// (`[rows, (heads + 2 * kv_heads) * head_dim]`), stored into pools of `pool_rows` rows of
/// `[kv_heads]` rows in format `kv` (encoded as [`crate::kv::encode_row`] specifies).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QkvRopeShape {
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub pool_rows: usize,
    /// Of the per-head RMS norms.
    pub eps: f32,
    pub kv: KvFormat,
}

impl QkvRopeShape {
    /// Values per fused row.
    pub fn row(&self) -> usize {
        (self.heads + 2 * self.kv_heads) * self.head_dim
    }

    /// f32 slots of one pool (K or V).
    pub fn pool_slots(&self) -> Option<usize> {
        self.kv
            .cache_slots(self.pool_rows, self.kv_heads, self.head_dim)
    }
}

/// The bytes of f32 slots (a packed KV buffer as the host sees it).
pub fn slots_bytes(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
}

/// f32 slots holding `bytes` (zero-padded to a slot).
pub fn bytes_slots(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks(4)
        .map(|c| {
            let mut w = [0u8; 4];
            w[..c.len()].copy_from_slice(c);
            f32::from_bits(u32::from_le_bytes(w))
        })
        .collect()
}

/// Host reference of [`Backend::rope_cos_sin`]: row `r` is `[head_dim / 2]` cos then sin of
/// `positions[r] * theta^(-2i / head_dim)`: the angles of [`Backend::rope_positions`] (one axis,
/// [`RopeLayout::Interleaved`], full rotary width), in f64 and rounded to f32.
pub fn rope_cos_sin_host(positions: &[u32], head_dim: usize, theta: f32) -> Vec<f32> {
    let half = head_dim / 2;
    let mut out = vec![0f32; positions.len() * head_dim];
    for (r, &p) in positions.iter().enumerate() {
        for i in 0..half {
            let freq = f64::from(theta).powf(-2.0 * i as f64 / head_dim as f64);
            let (s, c) = (f64::from(p) * freq).sin_cos();
            out[r * head_dim + i] = c as f32;
            out[r * head_dim + half + i] = s as f32;
        }
    }
    out
}

/// Host reference of [`Backend::qk_norm_rope_kv`]: per row, each q head and k head is RMS-normed
/// with its slice of `q_norm` / `k_norm` (`[heads * head_dim]` / `[kv_heads * head_dim]`, as
/// [`Backend::rms_norm_groups`] takes them; rounded to f32), then rotated with the row's `table`
/// entry (pairs `i`, `i + half`, as `rope_positions`); v passes through. Returns q
/// (`[rows, heads, head_dim]`), k and v (`[rows, kv_heads, head_dim]`).
pub fn qk_norm_rope_kv_host(
    qkv: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    table: &[f32],
    s: QkvRopeShape,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (h, kvh, d) = (s.heads, s.kv_heads, s.head_dim);
    let half = d / 2;
    let row = s.row();
    let (mut q, mut k, mut v) = (
        vec![0f32; s.rows * h * d],
        vec![0f32; s.rows * kvh * d],
        vec![0f32; s.rows * kvh * d],
    );
    let head = |x: &[f32], w: &[f32], cs: &[f32], out: &mut [f32]| {
        let ms = x.iter().map(|&a| f64::from(a) * f64::from(a)).sum::<f64>() / d as f64;
        let inv = 1.0 / (ms + f64::from(s.eps)).sqrt();
        let n: Vec<f32> = (0..d)
            .map(|c| (f64::from(x[c]) * inv * f64::from(w[c])) as f32)
            .collect();
        for i in 0..half {
            let (a, b) = (f64::from(n[i]), f64::from(n[i + half]));
            let (c, sn) = (f64::from(cs[i]), f64::from(cs[half + i]));
            out[i] = (a * c - b * sn) as f32;
            out[i + half] = (a * sn + b * c) as f32;
        }
    };
    for r in 0..s.rows {
        let x = &qkv[r * row..][..row];
        let cs = &table[r * d..][..d];
        for hh in 0..h {
            head(
                &x[hh * d..][..d],
                &q_norm[hh * d..][..d],
                cs,
                &mut q[(r * h + hh) * d..][..d],
            );
        }
        for kh in 0..kvh {
            head(
                &x[(h + kh) * d..][..d],
                &k_norm[kh * d..][..d],
                cs,
                &mut k[(r * kvh + kh) * d..][..d],
            );
        }
        v[r * kvh * d..][..kvh * d].copy_from_slice(&x[(h + kvh) * d..][..kvh * d]);
    }
    (q, k, v)
}

pub fn attention_ranges_host(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    ranges: &[(u32, u32)],
    s: PoolShape,
) -> Vec<f32> {
    let (h, kvh, d) = (s.heads, s.kv_heads, s.head_dim);
    // A quantized pool attends over the rows it represents.
    let (kd, vd);
    let (k, v) = if s.kv == KvFormat::F32 {
        (k, v)
    } else {
        kd = crate::kv::decode_cache(s.kv, &slots_bytes(k), s.pool_rows * kvh, d, false);
        vd = crate::kv::decode_cache(s.kv, &slots_bytes(v), s.pool_rows * kvh, d, true);
        (&kd[..], &vd[..])
    };
    let group = h / kvh;
    let scale = 1.0 / (d as f64).sqrt();
    let mut out = vec![0f32; s.rows * h * d];
    for (r, &(start, len)) in ranges.iter().enumerate() {
        let (start, len) = (start as usize, len as usize);
        for hh in 0..h {
            let kh = hh / group;
            let qv = &q[(r * h + hh) * d..][..d];
            let scores: Vec<f64> = (0..len)
                .map(|j| {
                    let kr = &k[((start + j) * kvh + kh) * d..][..d];
                    qv.iter()
                        .zip(kr)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = scores.iter().map(|x| (x - max).exp()).collect();
            let sum: f64 = e.iter().sum();
            for c in 0..d {
                let acc: f64 = (0..len)
                    .map(|j| e[j] * f64::from(v[((start + j) * kvh + kh) * d + c]))
                    .sum();
                out[(r * h + hh) * d + c] = (acc / sum) as f32;
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FullAttnShape {
    pub tokens: usize,
    pub heads: usize,
    pub head_dim: usize,
}

/// [`Backend::probe_pool`]: `tokens` rows of `width` values in all (equal sequences), pooled by
/// `heads` probe vectors of `width`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbePoolShape {
    pub tokens: usize,
    pub heads: usize,
    pub width: usize,
}

/// A stack of pre-norm transformer encoder layers over `seqs` equal-length sequences of
/// `tokens / seqs` rows (SigLIP / FG-CLIP towers): per layer
/// `x += out(attn(ln1(x)))`, then `x += fc2(gelu(fc1(ln2(x))))`, non-causal attention within each
/// sequence, no position rotation. See [`Backend::vit_layers`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VitShape {
    /// Rows of all sequences together.
    pub tokens: usize,
    pub seqs: usize,
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    /// Layer-norm epsilon.
    pub eps: f32,
    pub gelu: GeluKind,
    /// Rotary positions on q and k ([`Backend::vit_layers_rope`]); `false`: none
    /// ([`Backend::vit_layers`]).
    pub rope: bool,
}

/// The rotary positions of [`Backend::vit_layers_rope`]: `table` from [`Backend::rope_table`] of
/// `positions` for `shape` (whose tokens, heads and head_dim are the stack's).
pub struct VitRope<'a, Buf> {
    pub table: &'a Buf,
    pub positions: &'a [u32],
    pub shape: RopePosShape,
}

impl<Buf> Clone for VitRope<'_, Buf> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<Buf> Copy for VitRope<'_, Buf> {}

impl VitShape {
    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }
}

/// One layer's parameters for [`Backend::vit_layers`]: layer norms as (weight, bias), each
/// projection as a weight view (`[out, in]`) and an f32 bias. `q`, `k` and `v` are usually
/// adjacent rows of one parent, which a backend may run as one GEMM.
pub struct VitLayer<'a, Buf> {
    pub norm1: (&'a Buf, &'a Buf),
    pub q: WeightView<'a, Buf>,
    pub k: WeightView<'a, Buf>,
    pub v: WeightView<'a, Buf>,
    pub q_bias: &'a Buf,
    pub k_bias: &'a Buf,
    pub v_bias: &'a Buf,
    pub out: WeightView<'a, Buf>,
    pub out_bias: &'a Buf,
    pub norm2: (&'a Buf, &'a Buf),
    pub fc1: WeightView<'a, Buf>,
    pub fc1_bias: &'a Buf,
    pub fc2: WeightView<'a, Buf>,
    pub fc2_bias: &'a Buf,
}

/// Scratch [`vit_layers_composed`] needs: f32 lengths of `h`, `q`, `k`, `v`, `attn`, `o`
/// (`[tokens, hidden]` each) and `f` (`[tokens, intermediate]`).
pub fn vit_scratch_composed(s: VitShape) -> Vec<usize> {
    let hn = s.tokens * s.hidden;
    vec![hn, hn, hn, hn, hn, hn, s.tokens * s.intermediate]
}

/// [`Backend::vit_layers`] from the backend's other ops (the default, and the reference a fused
/// implementation is checked against).
pub fn vit_layers_composed<B: Backend + ?Sized>(
    b: &B,
    x: &mut B::Buffer,
    layers: &[VitLayer<'_, B::Buffer>],
    s: VitShape,
    scratch: &mut [B::Buffer],
) -> Result<()> {
    crate::check::vit_layers(b.len(x), s)?;
    composed_layers(b, x, layers, s, None, scratch)
}

/// [`Backend::vit_layers_rope`] from existing ops (the trait's default): [`vit_layers_composed`]
/// with q and k rotated after their biases ([`Backend::add_bias_rope`]).
pub fn vit_layers_rope_composed<B: Backend + ?Sized>(
    b: &B,
    x: &mut B::Buffer,
    layers: &[VitLayer<'_, B::Buffer>],
    s: VitShape,
    rope: VitRope<'_, B::Buffer>,
    scratch: &mut [B::Buffer],
) -> Result<()> {
    crate::check::vit_layers_rope(b.len(x), s, &rope.shape, rope.positions.len())?;
    composed_layers(b, x, layers, s, Some(rope), scratch)
}

fn composed_layers<B: Backend + ?Sized>(
    b: &B,
    x: &mut B::Buffer,
    layers: &[VitLayer<'_, B::Buffer>],
    s: VitShape,
    rope: Option<VitRope<'_, B::Buffer>>,
    scratch: &mut [B::Buffer],
) -> Result<()> {
    let [h, q, k, v, attn, o, f] = scratch else {
        return Err(crate::Error::Shape(format!(
            "vit_layers: {} scratch buffers, the composition needs 7",
            scratch.len()
        )));
    };
    let (n, hd) = (s.tokens, s.hidden);
    let attn_shape = FullAttnShape {
        tokens: n,
        heads: s.heads,
        head_dim: s.head_dim(),
    };
    for (i, l) in layers.iter().enumerate() {
        if i == 0 {
            b.layer_norm(x, l.norm1.0, l.norm1.1, h, n, hd, s.eps)?;
        }
        b.linear(h, &l.q, q, n)?;
        b.linear(h, &l.k, k, n)?;
        b.linear(h, &l.v, v, n)?;
        match rope {
            Some(r) => {
                b.add_bias_rope(q, Some(l.q_bias), r.positions, r.table, r.shape)?;
                b.add_bias_rope(k, Some(l.k_bias), r.positions, r.table, r.shape)?;
            }
            None => {
                b.add_bias(q, l.q_bias, n, hd)?;
                b.add_bias(k, l.k_bias, n, hd)?;
            }
        }
        b.add_bias(v, l.v_bias, n, hd)?;
        b.attention_full_seqs(q, k, v, attn, attn_shape, s.seqs)?;
        b.linear(attn, &l.out, o, n)?;
        b.add_bias_add_layer_norm(x, o, l.out_bias, l.norm2.0, l.norm2.1, h, n, hd, s.eps)?;
        b.linear(h, &l.fc1, f, n)?;
        b.add_bias_gelu(f, l.fc1_bias, n, s.intermediate, s.gelu)?;
        b.linear(f, &l.fc2, o, n)?;
        match layers.get(i + 1) {
            // The residual add with the next layer's first norm.
            Some(next) => b.add_bias_add_layer_norm(
                x,
                o,
                l.fc2_bias,
                next.norm1.0,
                next.norm1.1,
                h,
                n,
                hd,
                s.eps,
            )?,
            None => {
                b.add_bias(o, l.fc2_bias, n, hd)?;
                b.add(x, o, n * hd)?;
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeluKind {
    /// `0.5x(1 + tanh(sqrt(2/pi)(x + 0.044715x^3)))`
    Tanh,
    /// `0.5x(1 + erf(x / sqrt 2))`
    Erf,
}

/// Which position axis and frequency each rotary pair uses, for `R = rotary_dim` and
/// `P = R / 2` pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeLayout {
    /// Pair `i` uses axis `i % axes` and frequency `theta^(-2i/R)` (Qwen MRoPE).
    Interleaved,
    /// Pairs split into `axes` equal blocks; pair `i` uses axis `i / (P/axes)` and frequency
    /// `theta^(-2(i % (P/axes)) / (R/axes))` (Qwen vision 2D RoPE).
    Blocked,
}

/// The vision towers' patch geometry [`Backend::resize_patchify`] writes: 16x16 patches, 2x2 of
/// them a merge group, each still frame filling both temporal slots.
pub const RESIZE_PATCH: usize = 16;
pub const RESIZE_MERGE: usize = 2;
pub const RESIZE_TEMPORAL: usize = 2;
/// Values of one patch: `3 * temporal * patch * patch`.
pub const RESIZE_PATCH_FEATURES: usize = 3 * RESIZE_TEMPORAL * RESIZE_PATCH * RESIZE_PATCH;

/// One RGB8 image of a [`ResizePlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResizeImage {
    /// Byte offset of its pixels (`height * width * 3`, row by row) in the source buffer.
    pub src: usize,
    pub width: usize,
    pub height: usize,
    /// The resized size, both multiples of `RESIZE_PATCH * RESIZE_MERGE`.
    pub out_width: usize,
    pub out_height: usize,
    /// First of its `out_width` (`out_height`) entries in [`ResizePlan::spans`].
    pub x_spans: usize,
    pub y_spans: usize,
    /// Byte offset of its `height * out_width * 3` intermediate in the scratch buffer.
    pub tmp: usize,
    /// Its first patch row in the output.
    pub patch: usize,
}

/// What [`Backend::resize_patchify`] does: a separable resampling (horizontal pass first, each
/// rounded to uint8, ties to even), the values looked up in `lut`, cut into patches.
#[derive(Clone, Debug)]
pub struct ResizePlan {
    pub images: Vec<ResizeImage>,
    /// Per output index: `[first input index, taps, first weight]`.
    pub spans: Vec<[u32; 3]>,
    pub weights: Vec<f32>,
    /// The normalised value of each uint8.
    pub lut: [f32; 256],
}

impl ResizePlan {
    /// Checks every index the plan reads or writes against buffers of `src` / `tmp` bytes and
    /// `out` values.
    pub fn check(&self, src: usize, tmp: usize, out: usize) -> Result<()> {
        let bad = |what: &str| Err(Error::Shape(format!("resize_patchify: {what}")));
        for i in &self.images {
            let tile = RESIZE_PATCH * RESIZE_MERGE;
            if i.width == 0 || i.height == 0 || i.out_width % tile != 0 || i.out_height % tile != 0 {
                return bad("a size is zero or not a multiple of the merge group");
            }
            if i.src + i.width * i.height * 3 > src || i.tmp + i.height * i.out_width * 3 > tmp {
                return bad("an image does not fit its buffer");
            }
            let patches = (i.out_width / RESIZE_PATCH) * (i.out_height / RESIZE_PATCH);
            if (i.patch + patches) * RESIZE_PATCH_FEATURES > out {
                return bad("the patches do not fit the output");
            }
            for (first, len, input) in [(i.x_spans, i.out_width, i.width), (i.y_spans, i.out_height, i.height)] {
                let Some(spans) = self.spans.get(first..first + len) else { return bad("spans out of range") };
                for &[begin, taps, weight] in spans {
                    if (begin + taps) as usize > input || (weight + taps) as usize > self.weights.len() {
                        return bad("a span out of range");
                    }
                }
            }
        }
        Ok(())
    }
}

/// Rotate-half rotary over the first `rotary_dim` dims of each head of `[tokens, heads, head_dim]`,
/// pair `(i, i + R/2)` rotated by `positions[axis(i)][t] * freq(i)`; see [`RopeLayout`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopePosShape {
    pub tokens: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub theta: f32,
    pub axes: usize,
    pub layout: RopeLayout,
}

impl RopePosShape {
    /// (axis, inverse frequency) of rotary pair `i`.
    pub fn pair(&self, i: usize) -> (usize, f64) {
        let r = self.rotary_dim as f64;
        match self.layout {
            RopeLayout::Interleaved => (
                i % self.axes,
                f64::from(self.theta).powf(-2.0 * i as f64 / r),
            ),
            RopeLayout::Blocked => {
                let per = self.rotary_dim / 2 / self.axes;
                (
                    i / per,
                    f64::from(self.theta).powf(-2.0 * (i % per) as f64 / (r / self.axes as f64)),
                )
            }
        }
    }
}

impl GdnShape {
    pub fn qkv_width(&self) -> usize {
        2 * self.k_heads * self.k_dim + self.v_heads * self.v_dim
    }
}

/// Causal depthwise convolution with dilation, then SiLU, over `tokens` rows of `channels`:
/// with `u = [state; x]` (`state` holds the previous `(width - 1) * dilation` input rows, oldest
/// first), `out[t, c] = silu(Σ_j weight[j, c] · u[t + j·dilation, c])`; tap `width - 1` is the
/// current token. `state` is updated to the last `(width - 1) * dilation` rows of `u`. `weight`
/// is `[width, channels]` f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DilatedConvShape {
    pub tokens: usize,
    pub channels: usize,
    pub width: usize,
    pub dilation: usize,
}

impl DilatedConvShape {
    /// Rows of state: the inputs the next call still reads.
    pub fn state_rows(&self) -> usize {
        (self.width - 1) * self.dilation
    }
}

/// Hyper-connection write-back ([`Backend::hc_combine`]): `rows` rows of `streams` residual
/// streams of `dim`; the injection logits of row `r` are `inject[r * inject_ld + inject_col ..]
/// [.. streams]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HcCombineShape {
    pub rows: usize,
    pub streams: usize,
    pub dim: usize,
    pub inject_ld: usize,
    pub inject_col: usize,
}

/// Fused hyper-connection pre-mix ([`Backend::hc_lo`], [`Backend::hc_mix_up`]) over `rows` rows of
/// `streams` residual streams of `dim` (`[rows, streams * dim]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HcPreShape {
    pub rows: usize,
    pub streams: usize,
    pub dim: usize,
    /// RMS-norm epsilon of the per-stream norm.
    pub eps: f32,
}

impl HcPreShape {
    /// Width of a residual row, `streams * dim`.
    pub fn wide(&self) -> usize {
        self.streams * self.dim
    }
}

/// The previous block's hyper-connection write-back, folded into [`Backend::hc_lo`]: before
/// anything else `r[t][s][d] += y[t][d] · 2 sigmoid(inject[t·inject_ld + inject_col + s])`, as
/// [`Backend::hc_combine`] does. `inject` holds the previous mixer's logits; it is a separate
/// buffer from the `inj` the call writes.
pub struct HcCombineIn<'a, Buf> {
    pub y: &'a Buf,
    pub inject: &'a Buf,
    pub inject_ld: usize,
    pub inject_col: usize,
}

impl<Buf> Clone for HcCombineIn<'_, Buf> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Buf> Copy for HcCombineIn<'_, Buf> {}

impl<Buf> HcCombineIn<'_, Buf> {
    /// The [`HcCombineShape`] of this write-back over `s`'s rows.
    pub fn shape(&self, s: &HcPreShape) -> HcCombineShape {
        HcCombineShape {
            rows: s.rows,
            streams: s.streams,
            dim: s.dim,
            inject_ld: self.inject_ld,
            inject_col: self.inject_col,
        }
    }
}

/// `x[r][..dim] *= sigmoid(gate[gate_offset + r * gate_stride])` for `rows` rows of `x`
/// (`[rows, dim]`): one scalar gate per row, e.g. a column of a wider projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowGateShape {
    pub rows: usize,
    pub dim: usize,
    pub gate_offset: usize,
    pub gate_stride: usize,
}

/// A gated shared expert's down projection beside the routed experts
/// ([`Backend::moe_experts_shared`]): `mid` (`[shape.rows, down.k]`) is the shared expert's SwiGLU
/// product, `down` its projection to `shape.dim` (the hidden size) rows, and the gate of row `r` is
/// `gate[shape.gate_offset + r * shape.gate_stride]` as [`Backend::sigmoid_scale_rows`] reads it.
pub struct MoeSharedDown<'a, Buf> {
    pub mid: &'a Buf,
    pub down: WeightView<'a, Buf>,
    pub gate: &'a Buf,
    pub shape: RowGateShape,
}

/// One output of [`Backend::norm_rope`]: `tokens` rows of `heads * head_dim` values taken from
/// columns `x_col ..` of `x` (rows of `x_ld` values), RMS-normed per head with `norm` when given
/// ([`Backend::rms_norm`] over rows of `head_dim`), rotated when `rope` ([`Backend::rope`]), and
/// written contiguously into `y` from slot `y_offset` on.
pub struct NormRopePart<'x, 'y, Buf> {
    pub x: &'x Buf,
    pub x_ld: usize,
    pub x_col: usize,
    pub norm: Option<(&'x Buf, NormKind)>,
    pub y: &'y mut Buf,
    pub y_offset: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub rope: bool,
}

/// What every part of one [`Backend::norm_rope`] call shares: the rows, the norm's epsilon and
/// the rotation (as [`RopeShape`]: positions `pos0 ..`, the first `rotary_dim` values of a head).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormRopeShape {
    pub tokens: usize,
    pub rotary_dim: usize,
    pub pos0: usize,
    pub theta: f32,
    pub eps: f32,
}

impl NormRopeShape {
    /// The [`RopeShape`] of a part of `heads` heads of `head_dim`.
    pub fn rope(&self, heads: usize, head_dim: usize) -> RopeShape {
        RopeShape {
            tokens: self.tokens,
            heads,
            head_dim,
            rotary_dim: self.rotary_dim,
            pos0: self.pos0,
            theta: self.theta,
        }
    }
}

/// MoE routing ([`Backend::moe_route`]) of `rows` rows of router logits (`[rows, row_len]`; the
/// first `experts` columns are the experts', later columns belong to other heads of the same
/// projection): softmax over the experts, the `k` most probable (ties to the lower id), their
/// probabilities renormalised to sum to one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeRouteShape {
    pub rows: usize,
    pub row_len: usize,
    pub experts: usize,
    pub k: usize,
}

/// One projection of an expert record: a `[rows, k]` matrix in `format` whose encoded payload
/// starts `offset` bytes into the record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertMatrix {
    pub format: WeightFormat,
    pub offset: usize,
    pub rows: usize,
    pub k: usize,
}

/// The routed experts of one MoE layer, each a record of `record_bytes` holding its gate and up
/// (`[width, hidden]`) and down (`[hidden, width]`) projections.
///
/// `records` holds the first `held` experts (expert `e` at byte `e * record_bytes`; the others
/// always have a slot), usually in system RAM
/// the device reads directly ([`Backend::alloc_host`]). `slots` holds device-resident copies (slot
/// `i` at byte `i * slot_bytes`; several layers' banks may share one pool of slots), and `map`
/// (`[experts]`, i32 bits in f32 slots) names each expert's slot, or is negative when only
/// `records` has it (-1, or a reservation: [`Backend::fills_reserved_slots`]). A slot starts with
/// an exact copy of its record, so placement never changes results.
pub struct ExpertBank<'a, Buf> {
    pub records: &'a Buf,
    /// Experts in `records` (at most `experts`).
    pub held: usize,
    pub slots: &'a Buf,
    pub map: &'a Buf,
    pub experts: usize,
    /// Slots in `slots` (0: no device copies).
    pub slot_count: usize,
    /// Stride of `slots`: at least `record_bytes`, a multiple of 16.
    pub slot_bytes: usize,
    pub record_bytes: usize,
    pub gate: ExpertMatrix,
    pub up: ExpertMatrix,
    pub down: ExpertMatrix,
    /// Policy of gate and up's input (`x`).
    pub act: ActPolicy,
    /// Policy of down's input (the SwiGLU product): an `AllowA4` here carries its own divisor.
    pub down_act: ActPolicy,
}

impl<Buf> ExpertBank<'_, Buf> {
    /// Expert width (`gate.rows`).
    pub fn width(&self) -> usize {
        self.gate.rows
    }

    /// Model width (`gate.k`).
    pub fn hidden(&self) -> usize {
        self.gate.k
    }

    /// How down's input is rounded when [`Backend::moe_experts_act`] reports `act` (the rounding
    /// of `x`): NVFP4 takes down's own divisor; every other rounding applies to both inputs.
    pub fn down_quant(&self, act: ActQuant) -> ActQuant {
        match (act, self.down_act) {
            (ActQuant::Nvfp4 { .. }, ActPolicy::AllowA4 { divisor }) => ActQuant::Nvfp4 { divisor },
            _ => act,
        }
    }
}

/// Pooled index keys of the QSA indexer ([`Backend::qsa_pool`]) for blocks `block0 .. block0 +
/// blocks`: block `b` is the mean of raw keys `b·ratio .. (b + 1)·ratio`, plain-RMS-normalised
/// with `weight` (the effective per-dim gain, NInfer's `1 + w`), then rotated rotate-half over its
/// first `rotary_dim` dims (pair `(i, i + rotary_dim/2)` by `pos_axis(i) · theta^(-2i/rotary_dim)`),
/// into the pooled row of block `b`.
///
/// Cache addressing, in cache elements (f32, or bf16 with `bf16`: two per f32 slot, low half
/// first): raw key of position `p` at `raw_offset + p·raw_stride`, pooled row of block `b` at
/// `pooled_offset + b·pooled_stride`, each `dim` contiguous elements. The dense f32 caches are
/// `raw_offset = pooled_offset = 0`, `raw_stride = pooled_stride = dim`, `bf16 = false`.
///
/// Positions: without a positions buffer every axis of block `b` is at `b·ratio + pos_delta`
/// (`pos_delta` is `rope_delta` for text after images); with one (`[axes, blocks]` i32 bits in f32
/// slots, axis-major: entry `a·blocks + i` is axis `a` of block `block0 + i`'s first token), pair
/// `i` uses axis `i % axes` (interleaved MRoPE, as [`RopeLayout::Interleaved`]) and `pos_delta`
/// is ignored. Positions must be non-negative.
///
/// `blocks` may be 0 (a no-op). In a recorded graph step `block0`, `blocks`, `pos_delta` and the
/// buffers are staged per call, so a recording serves any of them (a replay may pool 0, 1 or more
/// blocks than the recording did); every other field is the step's shape.
///
/// `bf16` mirrors NInfer's indexer exactly up to the f32 rounding of its rotation: the f32 mean
/// (`acc += x · (1/ratio)` over the rows in order) is rounded to bf16, normalised in f32
/// (`(x · rsqrt(mean(x²) + eps)) · weight`), rotated with `(sin, cos)` of the f64 phase reduced
/// to `[-π, π]` then rounded to f32, and stored as bf16 (RNE). Without it the computation is the
/// f64 reference rounded to f32.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QsaPoolShape {
    pub block0: usize,
    pub blocks: usize,
    pub ratio: usize,
    pub dim: usize,
    pub rotary_dim: usize,
    pub theta: f32,
    pub eps: f32,
    pub raw_offset: usize,
    pub raw_stride: usize,
    pub pooled_offset: usize,
    pub pooled_stride: usize,
    pub bf16: bool,
    pub pos_delta: i64,
    /// Axes of an explicit positions buffer (ignored without one).
    pub axes: usize,
}

impl QsaPoolShape {
    /// Dense f32 caches (`raw [positions, dim]`, `pooled [blocks, dim]`) at 1-D positions
    /// `b·ratio`.
    pub fn dense(
        block0: usize,
        blocks: usize,
        ratio: usize,
        dim: usize,
        rotary_dim: usize,
        theta: f32,
        eps: f32,
    ) -> Self {
        QsaPoolShape {
            block0,
            blocks,
            ratio,
            dim,
            rotary_dim,
            theta,
            eps,
            raw_offset: 0,
            raw_stride: dim,
            pooled_offset: 0,
            pooled_stride: dim,
            bf16: false,
            pos_delta: 0,
            axes: 1,
        }
    }
}

/// QSA token selection ([`Backend::qsa_select`]) for `tokens` queries at positions `pos0 + t`,
/// each `[heads, dim]` (normalised and rotated). Query `t` sees `nc = (pos0 + t + 1) / ratio`
/// complete blocks; block `b < nc` scores `Σ_h relu(q[t,h] · pooled[b]) / sqrt(dim)`. Its
/// selection is the members of the `min(budget / ratio, nc)` best blocks (ties to the lower
/// block) and the tail `nc·ratio ..= pos0 + t`, as ascending positions padded with -1 to
/// [`Self::sel_len`] (i32 bits in f32 slots).
///
/// The pooled row of block `b` starts at element `pooled_offset + b·pooled_stride` of the cache
/// (bf16 elements with `bf16`, as [`QsaPoolShape`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaSelectShape {
    pub tokens: usize,
    pub heads: usize,
    pub dim: usize,
    pub pos0: usize,
    pub ratio: usize,
    pub budget: usize,
    pub pooled_offset: usize,
    pub pooled_stride: usize,
    pub bf16: bool,
}

/// Rows written as bf16 into a strided cache ([`Backend::store_rows_bf16`]): row `t <
/// rows` of a dense `[rows, dim]` f32 source goes to bf16 elements `offset + (row0 + t)·stride ..`
/// `+ dim` of the destination (RNE, two elements per f32 slot, low half first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreRowsShape {
    pub rows: usize,
    pub dim: usize,
    pub row0: usize,
    pub stride: usize,
    pub offset: usize,
}

/// Selected cache rows copied into a compact pair for [`Backend::attention_sparse`]
/// ([`Backend::kv_gather`]), when the older rows of a K/V cache pair live elsewhere (streamed KV:
/// in host memory, rows `0 .. split`).
///
/// The selection holds `tokens · sel_len` entries (i32 bits in f32 slots). Entry `i = t·sel_len +
/// j` naming row `p >= 0` copies that row (`row_slots` f32 slots, bit for bit) to row `i` of the
/// outputs: from the far pair when `p < split`, else from the cache pair (row `p` of each, both
/// numbered from 0), and sets `sel_out[i] = i`. A negative entry copies nothing and is passed on
/// unchanged. Selected rows lie below `rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvGatherShape {
    pub tokens: usize,
    pub sel_len: usize,
    pub row_slots: usize,
    /// Rows of the cache pair.
    pub rows: usize,
    /// Rows `0 .. split` are read from the far pair.
    pub split: usize,
}

impl KvGatherShape {
    /// Rows (and selection entries) of the outputs.
    pub fn out_rows(&self) -> usize {
        self.tokens * self.sel_len
    }
}

/// Qwen4 per-layer-embedding lookup ([`Backend::ple_embed`]): n-gram hashes of the token ids
/// (ngram 3) select one NF4 row per head of a sharded, row-paged table.
///
/// For token `t` with id `x`, previous id `p` and the one before `o` (from `hist_in` before the
/// first ids), `o' = eos` when `p == eos`, else `o`; `u2 = x·m0 ^ p·m1`, `u3 = u2 ^ o'·m2` (u64
/// wrapping). Head `h < heads_per_ngram` uses `u2`, the next `heads_per_ngram` heads `u3`; its
/// global row is `offset[h] + pmod(u as i64, vocab[h])` (the non-negative remainder of the signed
/// value, as NInfer). Row `r` lives in shard `r / shard_rows` (rows past `shards · shard_rows`
/// read as +0) at local row `l = r % shard_rows`, at byte `s·shard_stride + (l / rows_per_page)·
/// 4096 + (l % rows_per_page)·row_bytes` of the table: `row_dim / 2` code bytes (low nibble the
/// even element) then `row_dim / 16` E4M3 scale bytes (0..=126; larger read as 126). Element `i`
/// of a row in shard `s` is `lut[(s·127 + scale[i/16])·16 + code_i]`
/// ([`crate::format::nf4_lut`] per shard). Head `h` fills columns `h·row_dim ..` of the token's
/// `[2·heads_per_ngram·row_dim]` output row.
///
/// Paged (`page_map_bytes > 0`): `table` holds a page cache instead of the whole table. Its first
/// `page_map_bytes` are a u32 per table page (page `s·pages_per_shard() + l / rows_per_page`): the
/// cache slot holding that page, or [`PleEmbedShape::ABSENT`]. Slot `k` is the 4096 bytes at
/// `page_map_bytes + k·4096`; the row sits at the same offset inside it as inside its page. A row
/// whose page is absent reads as +0: callers make every page a lookup reads resident first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PleEmbedShape {
    pub tokens: usize,
    pub heads_per_ngram: usize,
    pub row_dim: usize,
    pub eos: u32,
    pub shards: usize,
    pub shard_rows: usize,
    /// Bytes between consecutive shards' first pages.
    pub shard_stride: usize,
    pub rows_per_page: usize,
    pub row_bytes: usize,
    /// Bytes of the page map at the start of a paged table; 0: the whole table, laid out by
    /// `shard_stride`.
    pub page_map_bytes: usize,
    /// Cache slots after the page map of a paged table.
    pub cache_pages: usize,
}

impl PleEmbedShape {
    /// Bytes of a 4K page of the `row_paged_g16_4k_v1` layout.
    pub const PAGE: usize = 4096;

    pub fn heads(&self) -> usize {
        2 * self.heads_per_ngram
    }

    /// Output columns per token.
    pub fn width(&self) -> usize {
        self.heads() * self.row_dim
    }

    /// `row_bytes` and `rows_per_page` of the `nf4_g16_e4m3fn` / `row_paged_g16_4k_v1` layout
    /// for `row_dim` values per row.
    pub fn nf4_geometry(row_dim: usize) -> (usize, usize) {
        let row_bytes = row_dim / 2 + row_dim / 16;
        (row_bytes, Self::PAGE / row_bytes.max(1))
    }

    /// Bytes one shard's pages take (`shard_rows` rows, whole pages).
    pub fn shard_page_bytes(&self) -> usize {
        self.pages_per_shard() * Self::PAGE
    }

    /// Pages of one shard.
    pub fn pages_per_shard(&self) -> usize {
        self.shard_rows.div_ceil(self.rows_per_page.max(1))
    }

    /// Pages of the whole table (entries of a paged table's map).
    pub fn table_pages(&self) -> usize {
        self.shards * self.pages_per_shard()
    }

    /// Map entry of a page no cache slot holds.
    pub const ABSENT: u32 = u32::MAX;

    /// Bytes of the page map of a paged table over these pages, rounded up to whole 4096-byte
    /// pages so the cache slots stay page-aligned.
    pub fn page_map_bytes_for(&self) -> usize {
        (self.table_pages() * 4).next_multiple_of(Self::PAGE)
    }
}

/// The hash controls [`Backend::ple_embed`] reads: `[m0, m1, m2, vocab[0..H], offset[0..H]]`, each
/// u64 stored as its low then high u32 (bits in f32 slots), `(3 + 2H)·2` slots.
pub fn ple_hash_ctl(multipliers: [u64; 3], vocab: &[u64], offsets: &[u64]) -> Vec<f32> {
    multipliers
        .iter()
        .chain(vocab)
        .chain(offsets)
        .flat_map(|&v| [f32::from_bits(v as u32), f32::from_bits((v >> 32) as u32)])
        .collect()
}

/// The u64 at index `i` of [`ple_hash_ctl`] slots.
pub fn ple_ctl_word(ctl: &[f32], i: usize) -> u64 {
    u64::from(ctl[2 * i].to_bits()) | u64::from(ctl[2 * i + 1].to_bits()) << 32
}

/// NInfer's PLE head index: the non-negative remainder of `u` read as a signed i64, modulo
/// `vocab` (0 when `vocab` is 0).
pub fn ple_head_index(u: u64, vocab: u64) -> u64 {
    if vocab == 0 {
        return 0;
    }
    let negative = u >> 63 != 0;
    let magnitude = if negative { u.wrapping_neg() } else { u };
    let index = magnitude % vocab;
    if negative && index != 0 {
        vocab - index
    } else {
        index
    }
}

impl QsaSelectShape {
    /// Dense f32 pooled cache `[blocks, dim]`.
    pub fn dense_cache(
        tokens: usize,
        heads: usize,
        dim: usize,
        pos0: usize,
        ratio: usize,
        budget: usize,
    ) -> Self {
        QsaSelectShape {
            tokens,
            heads,
            dim,
            pos0,
            ratio,
            budget,
            pooled_offset: 0,
            pooled_stride: dim,
            bf16: false,
        }
    }

    /// Entries per query: the budget plus the longest tail.
    pub fn sel_len(&self) -> usize {
        self.budget + self.ratio - 1
    }

    /// Complete blocks query `t` sees.
    pub fn complete_blocks(&self, t: usize) -> usize {
        (self.pos0 + t + 1) / self.ratio
    }

    /// Whether every query selects every position it sees (dense causal attention).
    pub fn dense(&self) -> bool {
        self.complete_blocks(self.tokens - 1) <= self.budget / self.ratio
    }
}

/// The lowest activation precision a weight's use permits (artifact `uses[].activation_policy`).
/// The model author decides this per projection; a kernel may round activations no further.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ActPolicy {
    /// Activations stay exact (f32 here, BF16 in the source model).
    #[default]
    A16Only,
    /// 8-bit activations are allowed: per-token E4M3 or per-256-value int8.
    AllowA8,
    /// NVFP4 activations are allowed with this static input divisor.
    AllowA4 { divisor: f32 },
}

impl ActPolicy {
    /// The stricter of two policies, for a view that serves several uses.
    pub fn meet(self, other: ActPolicy) -> ActPolicy {
        use ActPolicy::*;
        match (self, other) {
            (A16Only, _) | (_, A16Only) => A16Only,
            (AllowA4 { divisor: a }, AllowA4 { divisor: b }) if a == b => self,
            _ => AllowA8,
        }
    }
}

/// How a `linear` kernel rounds its input activations before the product. The CPU oracle applies
/// the same rounding ([`crate::quant::quantize_activations`]), so low-precision kernels are still
/// checked against an exact reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActQuant {
    Exact,
    /// Rounded to bf16 (RNE): the source model's own activation precision, so every policy
    /// (including `A16Only`) permits it.
    Bf16,
    /// Per row: `scale = amax / 448`, codes `e4m3(x * (1 / scale))` (RNE, saturating).
    Fp8Row,
    /// Per 16 elements: `s = e4m3(divisor * amax / 6)`, codes `e2m1(x * divisor / s)`.
    Nvfp4 {
        divisor: f32,
    },
    /// Rounded to bf16, then per row and 256-value group: `scale = amax / 127`, codes
    /// `rint(x * (127 / amax))` as int8 (the int8 tensor-core prefill paths). Needs `k % 256 == 0`;
    /// an 8-bit activation, so [`ActPolicy::AllowA8`] permits it.
    Int8G256,
    /// Per row and 32-value group: `scale = amax / 127`, codes `rint(x * (127 / amax))` as int8,
    /// no bf16 rounding first: llama.cpp's q8_1 activations, which its GGML block kernels (and the
    /// GGUF quantizations' published evaluations) use. Needs `k % 32 == 0`; [`ActPolicy::AllowA8`]
    /// permits it.
    Int8G32,
}

/// The operand precision of an attention kernel (`attention`, `attention_full`). Like
/// [`ActQuant`], the CPU oracle applies the same input rounding before its exact computation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnPrecision {
    Exact,
    /// Q and K rounded per row (one `head_dim` vector) as [`ActQuant::Fp8Row`] for the score
    /// product; V rounded to f16 and the softmax weights to f16 for the value product.
    Fp8QkF16Pv,
    /// Q, K, V and the softmax weights rounded to f16 for both products.
    F16,
    /// The score product as [`AttnPrecision::Fp8QkF16Pv`]; the value product in FP8: V rounded
    /// to E4M3 per channel (kv head x dim, `scale = amax / 448` over the `kv_len` rows) and the
    /// softmax weights to E4M3 (times 256, so weights down to ~2^-17 of the row maximum stay).
    /// The oracle emulates the V rounding only; the E4M3 weights set the looser tolerance, so
    /// kernels take it over long prefixes only (rows over a few keys move by percents).
    Fp8QkFp8Pv,
}

/// Rows `[row_begin, row_begin + rows)` of a stored weight matrix `[parent_rows, k]`, kept in its
/// encoded form. Views keep the parent geometry because plane offsets and NVFP4 scale swizzles
/// depend on it.
pub struct WeightView<'a, Buf> {
    pub buf: &'a Buf,
    pub format: WeightFormat,
    pub parent_rows: usize,
    pub k: usize,
    pub row_begin: usize,
    pub rows: usize,
    pub act: ActPolicy,
}

impl<Buf> Clone for WeightView<'_, Buf> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Buf> Copy for WeightView<'_, Buf> {}

/// One weight view of [`Backend::linears`], written to columns `col .. col + w.rows` of its
/// destination.
pub struct LinearPart<'w, Buf> {
    pub w: WeightView<'w, Buf>,
    pub col: usize,
}

impl<Buf> Clone for LinearPart<'_, Buf> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Buf> Copy for LinearPart<'_, Buf> {}

/// A destination of [`Backend::linears`]: `m` rows of `ld` values whose columns `parts` fill.
pub struct LinearDst<'y, 'p, 'w, Buf> {
    pub y: &'y mut Buf,
    pub ld: usize,
    pub parts: &'p [LinearPart<'w, Buf>],
}

impl<'a, Buf> WeightView<'a, Buf> {
    /// The whole parent matrix.
    pub fn full(buf: &'a Buf, format: WeightFormat, n: usize, k: usize) -> Self {
        WeightView {
            buf,
            format,
            parent_rows: n,
            k,
            row_begin: 0,
            rows: n,
            act: ActPolicy::A16Only,
        }
    }

    pub fn with_act(self, act: ActPolicy) -> Self {
        WeightView { act, ..self }
    }

    /// Rows `[begin, begin + rows)` of this view.
    pub fn rows(&self, begin: usize, rows: usize) -> Self {
        WeightView {
            row_begin: self.row_begin + begin,
            rows,
            ..*self
        }
    }
}

/// Rows of the widest step [`Backend::on_shared_kernels`] serves (its MoE scratch is sized for them). Part of what
/// every card must agree on: a prompt cut elsewhere rounds apart. The default workspace of a MoE model.
pub const SHARED_KERNEL_ROWS: usize = 4096;

pub trait Backend {
    type Buffer;
    /// Physical device memory that virtual buffers map (see [`Self::alloc_virtual`]).
    type Chunk;

    fn kind(&self) -> BackendKind;
    /// Human-readable description, e.g. "cuda:0 NVIDIA GeForce RTX 5090 [variant rtx-5090]".
    fn describe(&self) -> String;
    fn profile(&self) -> Option<&'static DeviceProfile>;
    /// Ops served by hardware-tuned code; everything else runs the portable implementation.
    fn native_ops(&self) -> Vec<Op>;

    /// Zero-initialised buffer of `len` f32 elements.
    fn alloc(&self, len: usize) -> Result<Self::Buffer>;
    fn upload(&self, data: &[f32]) -> Result<Self::Buffer>;
    fn download(&self, buf: &Self::Buffer, out: &mut [f32]) -> Result<()>;
    fn len(&self, buf: &Self::Buffer) -> usize;
    /// Uploads raw bytes (an encoded weight). The buffer holds `ceil(bytes / 4)` f32 slots; the
    /// tail of the last slot is zero.
    fn upload_bytes(&self, data: &[u8]) -> Result<Self::Buffer>;
    /// Waits for all queued work; timing and downloads rely on it.
    fn synchronize(&self) -> Result<()>;
    /// Records a [`Fence`] after the work queued so far, so a caller can later wait for that work
    /// alone instead of [`Self::synchronize`]-ing behind everything queued since. `None` when the
    /// backend has no such points: callers then synchronize.
    fn fence(&self) -> Result<Option<Fence>> {
        Ok(None)
    }
    /// Makes this backend's device current on the calling thread. Servers call it before using
    /// a backend from a thread other than the one that created it (CUDA devices are per-thread).
    fn bind_thread(&self) -> Result<()> {
        Ok(())
    }

    /// `y[m, rows] = x[m, k] · Wᵀ` with `W` the view's rows decoded from their stored format.
    fn linear(
        &self,
        x: &Self::Buffer,
        w: &WeightView<'_, Self::Buffer>,
        y: &mut Self::Buffer,
        m: usize,
    ) -> Result<()>;
    /// The activation rounding `linear` applies to this view at `m` rows: `Exact`, or a rounding
    /// that `w.act` permits.
    fn linear_act(&self, _w: &WeightView<'_, Self::Buffer>, _m: usize) -> ActQuant {
        ActQuant::Exact
    }
    /// Several projections of the same `m` rows of `x`, each part into a column range of its
    /// destination and rounded as `linear` rounds it (`linear_act`). Backends share work between
    /// parts (one activation quantization) and write column ranges in place; the default
    /// ([`linears_composed`]) runs `linear` per part, through `scratch` (`[m, w.rows]` of the
    /// widest part that is not a whole destination) for column ranges.
    ///
    /// `xb`: `x`'s bf16 twin (see [`Self::bf16_twins`]) when the caller has one; backends may
    /// read it for parts they round to bf16. `xq`: `x`'s int8 twin and its layout (see
    /// [`Self::int8_twin_layout`]); backends read it for parts of that layout.
    fn linears(
        &self,
        x: &Self::Buffer,
        xb: Option<&Self::Buffer>,
        xq: Option<(&Self::Buffer, u32)>,
        dsts: &mut [LinearDst<'_, '_, '_, Self::Buffer>],
        scratch: &mut Self::Buffer,
        m: usize,
    ) -> Result<()> {
        let _ = (xb, xq);
        linears_composed(self, x, dsts, scratch, m)
    }

    /// Whether the `_twin` producer ops are available: [`Self::add_rms_norm_twin`],
    /// [`Self::rms_norm_gated_twin`], [`Self::sigmoid_mul_twin`]. A twin is a buffer holding the
    /// same values rounded to bf16 (RNE) in the backend's layout (allocate it with `alloc(n)`), for
    /// linears that round their activations to bf16 anyway: [`Self::linear_bf16`],
    /// [`Self::linear_swiglu_twin`] and `linears` read it instead of converting `x` themselves.
    fn bf16_twins(&self) -> bool {
        false
    }
    /// [`Self::add_rms_norm`] that also writes `y`'s bf16 twin into `yb`.
    #[allow(clippy::too_many_arguments)]
    fn add_rms_norm_twin(
        &self,
        _acc: &mut Self::Buffer,
        _x: &Self::Buffer,
        _weight: &Self::Buffer,
        _y: &mut Self::Buffer,
        _yb: &mut Self::Buffer,
        _rows: usize,
        _dim: usize,
        _eps: f32,
        _kind: NormKind,
    ) -> Result<()> {
        Err(Error::Unsupported("add_rms_norm_twin".into()))
    }
    /// [`Self::rms_norm_gated`] that also writes the result's bf16 twin into `gb`.
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_gated_twin(
        &self,
        _x: &Self::Buffer,
        _weight: &Self::Buffer,
        _gate: &mut Self::Buffer,
        _gb: &mut Self::Buffer,
        _rows: usize,
        _dim: usize,
        _eps: f32,
        _kind: NormKind,
    ) -> Result<()> {
        Err(Error::Unsupported("rms_norm_gated_twin".into()))
    }
    /// [`Self::sigmoid_mul`] that also writes the result's bf16 twin into `xb`.
    fn sigmoid_mul_twin(
        &self,
        _x: &mut Self::Buffer,
        _gate: &Self::Buffer,
        _xb: &mut Self::Buffer,
        _len: usize,
    ) -> Result<()> {
        Err(Error::Unsupported("sigmoid_mul_twin".into()))
    }
    /// Whether [`Self::linear_bf16`] serves this view at `m` rows: `linear` rounds its activations
    /// to bf16 there (`linear_act` is `ActQuant::Bf16`) and can take them already rounded.
    fn takes_bf16(&self, _w: &WeightView<'_, Self::Buffer>, _m: usize) -> bool {
        false
    }
    /// `linear` from `x`'s bf16 twin `xb`: the same result as `linear` on `x`, for views
    /// [`Self::takes_bf16`] accepts.
    fn linear_bf16(
        &self,
        _xb: &Self::Buffer,
        _w: &WeightView<'_, Self::Buffer>,
        _y: &mut Self::Buffer,
        _m: usize,
    ) -> Result<()> {
        Err(Error::Unsupported("linear_bf16".into()))
    }
    /// Whether [`Self::linear_swiglu_twin`] serves these views at `m` rows (a fused
    /// `linear_swiglu` that rounds its input to bf16).
    fn swiglu_twin(
        &self,
        _gate: &WeightView<'_, Self::Buffer>,
        _up: &WeightView<'_, Self::Buffer>,
        _m: usize,
    ) -> bool {
        false
    }
    /// Fused `linear_swiglu` from `x`'s bf16 twin `xb`, also writing `out`'s bf16 twin into
    /// `outb`: the same `out` as `linear_swiglu` on `x`.
    #[allow(clippy::too_many_arguments)]
    fn linear_swiglu_twin(
        &self,
        _xb: &Self::Buffer,
        _gate: &WeightView<'_, Self::Buffer>,
        _up: &WeightView<'_, Self::Buffer>,
        _out: &mut Self::Buffer,
        _outb: &mut Self::Buffer,
        _m: usize,
    ) -> Result<()> {
        Err(Error::Unsupported("linear_swiglu_twin".into()))
    }
    /// Int8 twins: a producer's output also written as the backend's int8 activation blob
    /// (`ActQuant::Int8G256` rounding, in the backend's own layout) that its int8 linears read
    /// directly, so a norm's output reaches them without a quantization pass. This returns the
    /// layout code the int8 linear for `w` at `m` rows reads, when the producers below can write
    /// it and [`Self::linear_act`] is `Int8G256` there; `None` otherwise.
    fn int8_twin_layout(&self, _w: &WeightView<'_, Self::Buffer>, _m: usize) -> Option<u32> {
        None
    }
    /// f32 slots (`alloc`) an int8 twin of `[m, k]` in `layout` takes; 0 when unsupported.
    fn int8_twin_slots(&self, _m: usize, _k: usize, _layout: u32) -> usize {
        0
    }
    /// [`Self::add_rms_norm`] that also writes `y`'s int8 twin into `yq` in `layout`.
    #[allow(clippy::too_many_arguments)]
    fn add_rms_norm_q8(
        &self,
        _acc: &mut Self::Buffer,
        _x: &Self::Buffer,
        _weight: &Self::Buffer,
        _y: &mut Self::Buffer,
        _yq: &mut Self::Buffer,
        _layout: u32,
        _rows: usize,
        _dim: usize,
        _eps: f32,
        _kind: NormKind,
    ) -> Result<()> {
        Err(Error::Unsupported("add_rms_norm_q8".into()))
    }
    /// `linear` from `x`'s int8 twin `xq`, written in `layout` (which must be
    /// [`Self::int8_twin_layout`] of `w` at `m`).
    fn linear_q8(
        &self,
        _xq: &Self::Buffer,
        _layout: u32,
        _w: &WeightView<'_, Self::Buffer>,
        _y: &mut Self::Buffer,
        _m: usize,
    ) -> Result<()> {
        Err(Error::Unsupported("linear_q8".into()))
    }
    /// Fused [`Self::linear_swiglu`] from `x`'s int8 twin `xq` in `layout`.
    fn linear_swiglu_q8(
        &self,
        _xq: &Self::Buffer,
        _layout: u32,
        _gate: &WeightView<'_, Self::Buffer>,
        _up: &WeightView<'_, Self::Buffer>,
        _out: &mut Self::Buffer,
        _m: usize,
    ) -> Result<()> {
        Err(Error::Unsupported("linear_swiglu_q8".into()))
    }
    /// A SwiGLU FFN's projections: `out[r][i] = silu((x_r . gate_i)) * (x_r . up_i)` for `m` rows
    /// of `x`, where `gate` and `up` are views of the same width, format and K. Backends fuse it
    /// where they can; the default ([`linear_swiglu_composed`]) runs one GEMM into `scratch`
    /// (`[m, 2 * width]`) when the views are adjacent rows of one parent, else two, then
    /// `swiglu` / `silu_mul`.
    #[allow(clippy::too_many_arguments)]
    fn linear_swiglu(
        &self,
        x: &Self::Buffer,
        gate: &WeightView<'_, Self::Buffer>,
        up: &WeightView<'_, Self::Buffer>,
        out: &mut Self::Buffer,
        m: usize,
        scratch: &mut Self::Buffer,
    ) -> Result<()> {
        linear_swiglu_composed(self, x, gate, up, out, m, scratch)
    }
    /// Whether `linear_swiglu` at `m` rows runs fused (no `scratch`, no intermediate): callers
    /// then use it at widths their scratch was not sized for.
    fn fuses_swiglu(
        &self,
        _gate: &WeightView<'_, Self::Buffer>,
        _up: &WeightView<'_, Self::Buffer>,
        _m: usize,
    ) -> bool {
        false
    }
    /// The activation rounding `linear_swiglu` applies at `m` rows (that of the projection the
    /// default runs).
    fn linear_swiglu_act(
        &self,
        gate: &WeightView<'_, Self::Buffer>,
        up: &WeightView<'_, Self::Buffer>,
        m: usize,
    ) -> ActQuant {
        match swiglu_pair(gate, up) {
            Some((both, _, _)) => self.linear_act(&both, m),
            None => self.linear_act(gate, m),
        }
    }
    /// A whole SwiGLU FFN: `y = down(silu(x . gate^T) * (x . up^T))` for `m` rows, `mid`
    /// (`[m, gate.rows]`) holding the activations in between. The default runs
    /// [`Self::linear_swiglu`] into `mid` (with `scratch` as it takes it), then [`Self::linear`] of
    /// `down`. Backends may run the two GEMMs fused (the first writing its output already in the
    /// second's activation format, say); the result must equal the default's bit for bit, and
    /// `mid` is then left with unspecified contents.
    #[allow(clippy::too_many_arguments)]
    fn swiglu_down(
        &self,
        x: &Self::Buffer,
        gate: &WeightView<'_, Self::Buffer>,
        up: &WeightView<'_, Self::Buffer>,
        down: &WeightView<'_, Self::Buffer>,
        mid: &mut Self::Buffer,
        y: &mut Self::Buffer,
        m: usize,
        scratch: &mut Self::Buffer,
    ) -> Result<()> {
        self.linear_swiglu(x, gate, up, mid, m, scratch)?;
        self.linear(mid, down, y, m)
    }
    /// Embedding lookup: `out[t, :] = W[ids[t], :]` decoded, for a `[vocab, k]` table view.
    fn embed(
        &self,
        ids: &[u32],
        table: &WeightView<'_, Self::Buffer>,
        out: &mut Self::Buffer,
    ) -> Result<()>;
    /// The ids a later [`Self::embed`] of `table` will ask for, exactly: a table in host memory may
    /// read their rows now, beside the work already queued. A hint; the default does nothing.
    fn embed_ahead(&self, _ids: &[u32], _table: &WeightView<'_, Self::Buffer>) -> Result<()> {
        Ok(())
    }
    /// [`Self::embed`] with the ids on the device: `count` u32 ids (their bits in f32 slots) at
    /// `ids[offset..]`, as [`Self::argmax_to`] writes them, so a step can consume the previous
    /// step's choice without the host. Ids must be below the table's rows (a device kernel that
    /// cannot check them writes a zero row instead).
    fn embed_from(
        &self,
        ids: &Self::Buffer,
        offset: usize,
        count: usize,
        table: &WeightView<'_, Self::Buffer>,
        out: &mut Self::Buffer,
    ) -> Result<()> {
        crate::check::embed_from(
            self.len(ids),
            offset,
            count,
            table,
            self.len(table.buf),
            self.len(out),
        )?;
        let mut host = vec![0.0f32; self.len(ids)];
        self.synchronize()?;
        self.download(ids, &mut host)?;
        let ids: Vec<u32> = host[offset..offset + count]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        self.embed(&ids, table, out)
    }
    /// The index of the best of the first `limit` values of `x` (ranked as [`Self::top_k`]:
    /// value descending, index ascending, NaN last), written as a u32 (its bits) into
    /// `dst[dst_offset]` on the device.
    fn argmax_to(
        &self,
        x: &Self::Buffer,
        limit: usize,
        dst: &mut Self::Buffer,
        dst_offset: usize,
    ) -> Result<()> {
        let best = self
            .top_k(x, 1, self.len(x), limit, 1)?
            .pop()
            .and_then(|row| row.first().map(|c| c.0))
            .ok_or_else(|| Error::Shape("argmax_to: no value to select".into()))?;
        let one = self.upload(&[f32::from_bits(best)])?;
        self.copy(&one, 0, dst, dst_offset, 1)
    }
    /// [`Self::argmax_to`] of every row of `x` (`[rows, row_len]`, the first `limit` values of
    /// each): row `r`'s index into `dst[dst_offset + r]`, in one call (a batched decode step's
    /// greedy ids).
    fn argmax_rows_to(
        &self,
        x: &Self::Buffer,
        rows: usize,
        row_len: usize,
        limit: usize,
        dst: &mut Self::Buffer,
        dst_offset: usize,
    ) -> Result<()> {
        crate::check::argmax_rows_to(self.len(x), rows, row_len, limit, self.len(dst), dst_offset)?;
        let best: Vec<f32> = self
            .top_k(x, rows, row_len, limit, 1)?
            .iter()
            .map(|row| f32::from_bits(row.first().map_or(0, |c| c.0)))
            .collect();
        let tmp = self.upload(&best)?;
        self.copy(&tmp, 0, dst, dst_offset, rows)
    }
    /// Samples one of the top `k` of the first `limit` values of `x` (ranked as [`Self::top_k`])
    /// at `temperature` and writes its index as a u32 (its bits) into `dst[dst_offset]` on the
    /// device. Gumbel-max: candidate `i` scores [`crate::rng::gumbel_score`]`(x[i], 1 /
    /// temperature, `[`crate::rng::counter_uniform`]`(seed, counter, i))`; the best score wins,
    /// ties to the better-ranked candidate. Temperature ≤ 0 or `k` = 1 is [`Self::argmax_to`].
    /// `limit` ≤ 4096 and `k` ≤ min(`limit`, 256) on every backend. Under a static
    /// [`Self::graph`] key `seed` and `counter` are per-call values; `dst_offset` is not.
    #[allow(clippy::too_many_arguments)]
    fn sample_to(
        &self,
        x: &Self::Buffer,
        limit: usize,
        k: usize,
        temperature: f32,
        seed: u64,
        counter: u64,
        dst: &mut Self::Buffer,
        dst_offset: usize,
    ) -> Result<()> {
        crate::check::sample_to(self.len(x), limit, k, self.len(dst), dst_offset)?;
        if temperature <= 0.0 || k == 1 {
            return self.argmax_to(x, limit, dst, dst_offset);
        }
        let cands = self
            .top_k(x, 1, self.len(x), limit, k)?
            .pop()
            .unwrap_or_default();
        let inv_t = 1.0 / temperature;
        let mut best: Option<(u32, f32)> = None;
        for &(i, v) in &cands {
            let s =
                crate::rng::gumbel_score(v, inv_t, crate::rng::counter_uniform(seed, counter, i));
            if best.is_none_or(|(_, b)| s > b) {
                best = Some((i, s));
            }
        }
        let id = best.map_or(0, |b| b.0);
        let one = self.upload(&[f32::from_bits(id)])?;
        self.copy(&one, 0, dst, dst_offset, 1)
    }
    /// HF repetition penalty from ids on the device: for every distinct id among the `count` u32
    /// ids at `ids[offset..]` (as [`Self::sample_to`] writes them) that is below `len`, `x[id]`
    /// becomes `x[id] * penalty` when negative, else `x[id] / penalty`. Applied once per distinct
    /// id; `count` may be 0. Under a static [`Self::graph`] key `count` is a per-call value;
    /// `offset` is not.
    fn repetition_penalty_ids(
        &self,
        x: &mut Self::Buffer,
        len: usize,
        ids: &Self::Buffer,
        offset: usize,
        count: usize,
        penalty: f32,
    ) -> Result<()> {
        crate::check::repetition_penalty_ids(self.len(x), len, self.len(ids), offset, count)?;
        if count == 0 {
            return Ok(());
        }
        let mut xh = vec![0f32; self.len(x)];
        let mut ih = vec![0f32; self.len(ids)];
        self.synchronize()?;
        self.download(x, &mut xh)?;
        self.download(ids, &mut ih)?;
        let mut seen = vec![false; len];
        for v in &ih[offset..offset + count] {
            let id = v.to_bits() as usize;
            if id < len && !seen[id] {
                seen[id] = true;
                let s = &mut xh[id];
                *s = if *s < 0.0 { *s * penalty } else { *s / penalty };
            }
        }
        let up = self.upload(&xh[..len])?;
        self.copy(&up, 0, x, 0, len)
    }
    /// Queues a read of the u32 at `src[offset]` into host slot `slot` (0..8) behind the work
    /// queued so far. [`Self::fetch_u32`] with the same slot then waits for that read alone, so
    /// work queued after it (the next step) keeps the device busy meanwhile.
    fn fetch_u32_begin(&self, _src: &Self::Buffer, _offset: usize, _slot: usize) -> Result<()> {
        Ok(())
    }
    /// The value a [`Self::fetch_u32_begin`] with the same arguments queued (waiting for it).
    fn fetch_u32(&self, src: &Self::Buffer, offset: usize, _slot: usize) -> Result<u32> {
        let mut host = vec![0.0f32; self.len(src)];
        self.synchronize()?;
        self.download(src, &mut host)?;
        host.get(offset)
            .map(|v| v.to_bits())
            .ok_or_else(|| Error::Shape(format!("fetch_u32: slot {offset} past the buffer")))
    }
    /// RMS norm of `rows` rows of width `dim`; see [`NormKind`] for the weighting.
    #[allow(clippy::too_many_arguments)]
    fn rms_norm(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        y: &mut Self::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()>;
    /// Residual add then RMS norm: `acc[..rows * dim] += x`, then `y = rms_norm(acc)` (see
    /// [`Self::rms_norm`]). One pass where a backend fuses it.
    #[allow(clippy::too_many_arguments)]
    fn add_rms_norm(
        &self,
        acc: &mut Self::Buffer,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        y: &mut Self::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        self.add(acc, x, rows * dim)?;
        self.rms_norm(acc, weight, y, rows, dim, eps, kind)
    }
    /// Gated RMS norm: `gate[i] = silu(gate[i]) * rms_norm(x)[i]` over `rows * dim` elements (see
    /// [`Self::rms_norm`]). One pass where a backend fuses it.
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_gated(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        gate: &mut Self::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        let mut y = self.alloc(rows * dim)?;
        self.rms_norm(x, weight, &mut y, rows, dim, eps, kind)?;
        self.silu_mul(gate, &y, rows * dim)
    }
    /// Zeroed storage in system RAM that kernels read and write directly (pinned and mapped):
    /// no device memory, slower access. Backends without such memory return device storage.
    fn alloc_host(&self, len: usize) -> Result<Self::Buffer> {
        self.alloc(len)
    }
    /// Returns device memory that freed buffers left cached (a stream-ordered pool keeping freed
    /// blocks for reuse) to the driver, after this thread's pending frees: for memory freed on
    /// purpose, such as a parked model's. Backends without such a cache do nothing.
    fn release_unused_memory(&self) -> Result<()> {
        Ok(())
    }
    /// Runs `load` with this thread's buffers in the memory set aside for model weights that can
    /// leave the device while requests are served (a parked side model's), so that freeing them
    /// leaves no holes among request buffers. Backends without a buffer cache just run it.
    fn in_weight_memory<T>(&self, load: impl FnOnce() -> T) -> T {
        load()
    }
    /// Runs `run` with this thread's ops on the kernels every build of velox shares instead of the
    /// card's tuned ones: slower, but the results are the same bits on every card. At most
    /// [`SHARED_KERNEL_ROWS`] rows per MoE op. Backends with one set of kernels just run it.
    fn on_shared_kernels<T>(&self, run: impl FnOnce() -> T) -> T {
        run()
    }
    /// Whether this thread is inside [`Self::on_shared_kernels`] of a backend that has such kernels.
    fn runs_shared_kernels(&self) -> bool {
        false
    }
    /// Drops every recorded graph of this backend instance, so the next run of each step records
    /// again: for buffers a recorded step reads that have moved (a parked model back in device
    /// memory). Backends without graphs do nothing.
    fn forget_graphs(&self) -> Result<()> {
        Ok(())
    }
    /// Prepares `bytes` of [`Self::alloc_host`] storage ahead of use, so later allocations up to
    /// that much do not pin memory (slow: see [`HostAlloc`]). Returns the bytes it prepared;
    /// backends without pinned memory prepare nothing.
    fn reserve_host(&self, _bytes: usize) -> usize {
        0
    }
    /// Keeps `bytes` of device memory ready for kernel scratch that grows later, so its growth
    /// allocates nothing. Best effort; backends without growing scratch do nothing.
    fn reserve_scratch(&self, _bytes: usize) {}
    /// Gives up the kernel scratch the calling thread has grown, for the thread that continues its work
    /// to take ([`Self::take_over_scratch`]): kernel scratch is kept per thread. Waits for queued work.
    /// `None` when the backend has no such scratch.
    fn hand_over_scratch(&self) -> Result<Option<i32>> {
        Ok(None)
    }
    /// Takes the scratch [`Self::hand_over_scratch`] gave up. Call it before the thread's first kernel.
    fn take_over_scratch(&self, _token: i32) {}
    /// Times the calling thread's kernel scratch grew, and how many of those asked the driver for memory,
    /// which can take seconds once the device is nearly full. 0 for backends without such scratch.
    fn scratch_growth(&self) -> (u64, u64) {
        (0, 0)
    }
    /// Keeps `bytes` of device memory ready for [`Self::alloc`] buffers that live for part of a
    /// request, so they allocate nothing from the driver. Best effort; the default does nothing.
    fn reserve_buffers(&self, _bytes: usize) {}
    /// Whether [`Self::alloc_host`] buffers of `lens` f32 slots all fit what [`Self::reserve_host`]
    /// prepared, so allocating them pins nothing. True without a reservation: nothing to keep to.
    fn host_fits(&self, _lens: &[usize]) -> bool {
        true
    }
    /// f32 slots of one physical chunk of virtual memory; 0 when the backend has none (callers
    /// then allocate whole buffers).
    fn vm_chunk_len(&self) -> usize {
        0
    }
    /// A buffer of `len` f32 slots (rounded up to whole chunks) whose address range is reserved
    /// but backed by nothing: chunk `i` (slots `i * vm_chunk_len()` onward) must be mapped
    /// ([`Self::map_chunk`]) before an op touches it. The address never moves, so recorded
    /// graphs stay valid across remaps.
    fn alloc_virtual(&self, _len: usize) -> Result<Self::Buffer> {
        Err(crate::Error::Unsupported("virtual memory".into()))
    }
    /// One chunk of physical memory (contents undefined).
    fn alloc_chunk(&self) -> Result<Self::Chunk> {
        Err(crate::Error::Unsupported("virtual memory".into()))
    }
    /// Backs chunk `index` of the virtual buffer `buf` with `chunk`, which may back other
    /// buffers' chunks at the same time (they then share contents). The index must be unmapped.
    fn map_chunk(
        &self,
        _buf: &mut Self::Buffer,
        _index: usize,
        _chunk: &Self::Chunk,
    ) -> Result<()> {
        Err(crate::Error::Unsupported("virtual memory".into()))
    }
    /// Removes chunk `index`'s backing. Queued work touching it must have completed
    /// ([`Self::synchronize`]).
    fn unmap_chunk(&self, _buf: &mut Self::Buffer, _index: usize) -> Result<()> {
        Err(crate::Error::Unsupported("virtual memory".into()))
    }
    /// [`Self::alloc_host`] for another thread, when the backend has pinned memory (else `None`).
    fn host_alloc(&self) -> Option<HostAlloc<Self::Buffer>> {
        None
    }
    /// [`Self::upload_bytes`] into storage from [`Self::alloc_host`].
    fn upload_bytes_host(&self, data: &[u8]) -> Result<Self::Buffer> {
        self.upload_bytes(data)
    }
    /// The bytes of `buf` when the host can address them directly (storage from
    /// [`Self::alloc_host`] on a backend with such memory), else `None`. Callers synchronize
    /// with pending device work on `buf` first.
    fn host_bytes<'a>(&self, buf: &'a Self::Buffer) -> Option<&'a [u8]> {
        let _ = buf;
        None
    }
    /// The address kernels see `buf` at, on a backend whose buffers have one.
    fn device_address(&self, buf: &Self::Buffer) -> Option<u64> {
        let _ = buf;
        None
    }
    /// Mutable [`Self::host_bytes`].
    fn host_bytes_mut<'a>(&self, buf: &'a mut Self::Buffer) -> Option<&'a mut [u8]> {
        let _ = buf;
        None
    }
    /// `x[i] *= sigmoid(gate[i])` for the first `len` elements.
    fn sigmoid_mul(&self, x: &mut Self::Buffer, gate: &Self::Buffer, len: usize) -> Result<()>;
    /// Causal depthwise convolution + SiLU with a rolling state; see [`ConvShape`].
    fn conv1d_silu(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        state: &mut Self::Buffer,
        out: &mut Self::Buffer,
        shape: ConvShape,
    ) -> Result<()>;
    /// [`Self::conv1d_silu`] advancing from `state_in` into `state_out` (distinct buffers), leaving
    /// `state_in` as it was: speculative windows keep the state they may roll back to.
    fn conv1d_silu_from(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        state_in: &Self::Buffer,
        state_out: &mut Self::Buffer,
        out: &mut Self::Buffer,
        shape: ConvShape,
    ) -> Result<()> {
        self.copy(state_in, 0, state_out, 0, self.len(state_in))?;
        self.conv1d_silu(x, weight, state_out, out, shape)
    }
    /// [`Self::gated_delta_net`] updating from `state_in` into `state_out` (distinct buffers),
    /// leaving `state_in` as it was.
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_net_from(
        &self,
        qkv: &Self::Buffer,
        ab: &Self::Buffer,
        a_log: &Self::Buffer,
        dt_bias: &Self::Buffer,
        state_in: &Self::Buffer,
        state_out: &mut Self::Buffer,
        out: &mut Self::Buffer,
        shape: GdnShape,
    ) -> Result<()> {
        self.copy(state_in, 0, state_out, 0, self.len(state_in))?;
        self.gated_delta_net(qkv, ab, a_log, dt_bias, state_out, out, shape)
    }
    /// [`Self::gated_delta_net_from`] when only `out` is needed (a speculative window that commit
    /// replays from its recorded inputs): the state after the window is not kept. `scratch`
    /// (state-sized) is the default's working state; a backend may leave it untouched and skip
    /// writing a state at all.
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_net_out(
        &self,
        qkv: &Self::Buffer,
        ab: &Self::Buffer,
        a_log: &Self::Buffer,
        dt_bias: &Self::Buffer,
        state_in: &Self::Buffer,
        scratch: &mut Self::Buffer,
        out: &mut Self::Buffer,
        shape: GdnShape,
    ) -> Result<()> {
        self.gated_delta_net_from(qkv, ab, a_log, dt_bias, state_in, scratch, out, shape)
    }
    /// [`Self::conv1d_silu_from`] over a window of each of several sequences; no state after a
    /// window is kept (`scratch`, state-sized, is the default's). `shape`'s tokens and row0 are
    /// the windows'.
    fn conv1d_silu_sessions(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        windows: &[SessionWindow<'_, Self::Buffer>],
        scratch: &mut Self::Buffer,
        out: &mut Self::Buffer,
        shape: ConvShape,
    ) -> Result<()> {
        for w in windows {
            let s = ConvShape { row0: w.row0, tokens: w.tokens, ..shape };
            self.conv1d_silu_from(x, weight, w.state, scratch, out, s)?;
        }
        Ok(())
    }
    /// [`Self::gated_delta_net_out`] over a window of each of several sequences. `shape`'s tokens
    /// and row0 are the windows'.
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_net_sessions(
        &self,
        qkv: &Self::Buffer,
        ab: &Self::Buffer,
        a_log: &Self::Buffer,
        dt_bias: &Self::Buffer,
        windows: &[SessionWindow<'_, Self::Buffer>],
        scratch: &mut Self::Buffer,
        out: &mut Self::Buffer,
        shape: GdnShape,
    ) -> Result<()> {
        for w in windows {
            let s = GdnShape { row0: w.row0, tokens: w.tokens, ..shape };
            self.gated_delta_net_out(qkv, ab, a_log, dt_bias, w.state, scratch, out, s)?;
        }
        Ok(())
    }
    /// Scoring windows: [`Self::conv1d_silu_from`] over each of `windows` windows of
    /// `shape.tokens` rows (window `w` at rows `shape.row0 + w * shape.tokens` of `x` and `out`),
    /// every one from `state_in`, which is not written; no state after a window is kept.
    fn conv1d_silu_windows(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        state_in: &Self::Buffer,
        out: &mut Self::Buffer,
        shape: ConvShape,
        windows: usize,
    ) -> Result<()> {
        crate::check::conv1d_windows(
            self.len(x),
            self.len(weight),
            self.len(state_in),
            self.len(out),
            &shape,
            windows,
        )?;
        let mut scratch = self.alloc(self.len(state_in))?;
        for w in 0..windows {
            let s = ConvShape {
                row0: shape.row0 + w * shape.tokens,
                ..shape
            };
            self.conv1d_silu_from(x, weight, state_in, &mut scratch, out, s)?;
        }
        Ok(())
    }
    /// Scoring windows: [`Self::gated_delta_net_out`] over each of `windows` windows of
    /// `shape.tokens` rows (window `w` at rows `shape.row0 + w * shape.tokens` of `qkv`, `ab` and
    /// `out`), every one from `state_in`, which is not written.
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_net_windows(
        &self,
        qkv: &Self::Buffer,
        ab: &Self::Buffer,
        a_log: &Self::Buffer,
        dt_bias: &Self::Buffer,
        state_in: &Self::Buffer,
        out: &mut Self::Buffer,
        shape: GdnShape,
        windows: usize,
    ) -> Result<()> {
        crate::check::gdn_windows(
            self.len(qkv),
            self.len(ab),
            self.len(a_log),
            self.len(dt_bias),
            self.len(state_in),
            self.len(out),
            &shape,
            windows,
        )?;
        let mut scratch = self.alloc(self.len(state_in))?;
        for w in 0..windows {
            let s = GdnShape {
                row0: shape.row0 + w * shape.tokens,
                ..shape
            };
            self.gated_delta_net_out(qkv, ab, a_log, dt_bias, state_in, &mut scratch, out, s)?;
        }
        Ok(())
    }
    /// Scoring windows over a shared prefix, f32 keys and values (`shape.kv` is
    /// [`KvFormat::F32`]): `q` and `out` are `[shape.tokens, heads, head_dim]` in windows of
    /// `window` rows; `k` and `v` hold the prefix at rows `0 .. shape.pos0` and window `w`'s rows
    /// at `shape.pos0 + w * window ..`. Row `j` of window `w` (query row `w * window + j`, at
    /// position `pos0 + j`) attends to the prefix and to rows `0 ..= j` of its window, as
    /// [`Self::attention`] over the prefix followed by that window alone would. Rounds its
    /// operands as [`Self::attention_windows_precision`] reports for `shape`.
    fn attention_windows(
        &self,
        q: &Self::Buffer,
        k: &Self::Buffer,
        v: &Self::Buffer,
        out: &mut Self::Buffer,
        shape: AttnShape,
        window: usize,
    ) -> Result<()> {
        crate::check::attention_windows(
            self.len(q),
            self.len(k),
            self.len(v),
            self.len(out),
            &shape,
            window,
        )?;
        // Each window alone after a copy of the prefix.
        let (p, kv_row, q_row) = (
            shape.pos0,
            shape.kv_heads * shape.head_dim,
            shape.heads * shape.head_dim,
        );
        let mut kw = self.alloc((p + window) * kv_row)?;
        let mut vw = self.alloc((p + window) * kv_row)?;
        let mut qw = self.alloc(window * q_row)?;
        let mut ow = self.alloc(window * q_row)?;
        if p > 0 {
            self.copy(k, 0, &mut kw, 0, p * kv_row)?;
            self.copy(v, 0, &mut vw, 0, p * kv_row)?;
        }
        for w in 0..shape.tokens / window {
            let r = w * window;
            self.copy(k, (p + r) * kv_row, &mut kw, p * kv_row, window * kv_row)?;
            self.copy(v, (p + r) * kv_row, &mut vw, p * kv_row, window * kv_row)?;
            self.copy(q, r * q_row, &mut qw, 0, window * q_row)?;
            let s = AttnShape {
                tokens: window,
                ..shape
            };
            self.attention(&qw, &kw, &vw, &mut ow, s)?;
            self.copy(&ow, 0, out, r * q_row, window * q_row)?;
        }
        Ok(())
    }
    /// Advances several GDN layers over the first `gdn.tokens` rows of a window whose conv outputs
    /// are known (a speculative window replayed after a partial accept): each layer's conv state
    /// as [`Self::conv1d_silu`] and its recurrent state as [`Self::gated_delta_net`] would leave
    /// them; nothing else is written. `conv.tokens == gdn.tokens` and `conv.row0 == gdn.row0`: the
    /// window's rows start at `row0` of `qkv`, `conv_out` and `ab` (several windows can share
    /// those buffers).
    fn gdn_replay(
        &self,
        layers: &mut [GdnReplayLayer<'_, Self::Buffer>],
        conv: ConvShape,
        gdn: GdnShape,
    ) -> Result<()> {
        let (ch, w1) = (conv.channels, conv.width - 1);
        let mut rows = self.alloc(w1 * ch)?;
        let mut out = self.alloc((gdn.row0 + gdn.tokens) * gdn.v_heads * gdn.v_dim)?;
        for l in layers.iter_mut() {
            crate::check::gdn_replay_layer(
                self.len(l.qkv),
                self.len(l.conv_out),
                self.len(l.ab),
                self.len(l.a_log),
                self.len(l.dt_bias),
                self.len(l.conv_state),
                self.len(l.ssm),
                &conv,
                &gdn,
            )?;
            // New state row j is row tokens + j of [old state; inputs].
            for j in 0..w1 {
                let r = conv.tokens + j;
                if r < w1 {
                    self.copy(l.conv_state, r * ch, &mut rows, j * ch, ch)?;
                } else {
                    self.copy(l.qkv, (conv.row0 + r - w1) * ch, &mut rows, j * ch, ch)?;
                }
            }
            self.copy(&rows, 0, l.conv_state, 0, w1 * ch)?;
            self.gated_delta_net(l.conv_out, l.ab, l.a_log, l.dt_bias, l.ssm, &mut out, gdn)?;
        }
        Ok(())
    }
    /// Gated DeltaNet gating, L2 norm and recurrence over `tokens` steps; see [`GdnShape`].
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_net(
        &self,
        qkv: &Self::Buffer,
        ab: &Self::Buffer,
        a_log: &Self::Buffer,
        dt_bias: &Self::Buffer,
        state: &mut Self::Buffer,
        out: &mut Self::Buffer,
        shape: GdnShape,
    ) -> Result<()>;
    /// [`Self::conv1d_silu`] of `x` into `conv_out`, then [`Self::gated_delta_net`] over it (both
    /// states advanced as those two leave them; `conv` and `gdn` cover the same rows). `conv_out`
    /// is scratch here: a fused implementation may convolve the rows as the recurrence reads them
    /// and leave it holding anything. The default runs the two.
    #[allow(clippy::too_many_arguments)]
    fn conv1d_silu_gated_delta_net(
        &self,
        x: &Self::Buffer,
        conv_weight: &Self::Buffer,
        conv_state: &mut Self::Buffer,
        conv_out: &mut Self::Buffer,
        ab: &Self::Buffer,
        a_log: &Self::Buffer,
        dt_bias: &Self::Buffer,
        state: &mut Self::Buffer,
        out: &mut Self::Buffer,
        conv: ConvShape,
        gdn: GdnShape,
    ) -> Result<()> {
        self.conv1d_silu(x, conv_weight, conv_state, conv_out, conv)?;
        self.gated_delta_net(conv_out, ab, a_log, dt_bias, state, out, gdn)
    }

    /// `y[m, n] = x[m, k] · w[n, k]ᵀ` (weights stored as output rows, like PyTorch Linear).
    fn matmul(
        &self,
        x: &Self::Buffer,
        w: &Self::Buffer,
        y: &mut Self::Buffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()>;
    fn rope(&self, x: &mut Self::Buffer, shape: RopeShape) -> Result<()>;
    /// `gate[i] = silu(gate[i]) * up[i]` for the first `len` elements.
    fn silu_mul(&self, gate: &mut Self::Buffer, up: &Self::Buffer, len: usize) -> Result<()>;
    /// `acc[i] += x[i]` for the first `len` elements.
    fn add(&self, acc: &mut Self::Buffer, x: &Self::Buffer, len: usize) -> Result<()>;
    /// `dst[dst_offset ..][.. len] = src[src_offset ..][.. len]`.
    fn copy(
        &self,
        src: &Self::Buffer,
        src_offset: usize,
        dst: &mut Self::Buffer,
        dst_offset: usize,
        len: usize,
    ) -> Result<()>;
    /// `buf[dst_offset ..][.. len] = buf[src_offset ..][.. len]`, the ranges not overlapping, in
    /// stream order (outside graph capture). Moves expert slots inside one pool
    /// ([`crate::ExpertBank`]); `Unsupported` where the backend has no such copy.
    fn copy_within(
        &self,
        _buf: &mut Self::Buffer,
        _src_offset: usize,
        _dst_offset: usize,
        _len: usize,
    ) -> Result<()> {
        Err(crate::Error::Unsupported("copy_within".into()))
    }
    /// Fills window `slot` (below 4) ahead of its use: each of `srcs` whole into its `dsts`, beside
    /// the queued work where the backend can. The copies start after the work queued before the
    /// slot's last [`Self::window_done`]; work that reads the window follows
    /// [`Self::window_wait`]. Slots belong to the calling thread. Default: copies in stream order.
    fn window_fill(
        &self,
        _slot: usize,
        srcs: &[&Self::Buffer],
        dsts: &mut [Self::Buffer],
    ) -> Result<()> {
        for (src, dst) in srcs.iter().zip(dsts) {
            self.copy(src, 0, dst, 0, self.len(src))?;
        }
        Ok(())
    }
    /// Work queued from here on starts after the last [`Self::window_fill`] of `slot`.
    fn window_wait(&self, _slot: usize) -> Result<()> {
        Ok(())
    }
    /// The work queued so far is the last to read window `slot` as it is.
    fn window_done(&self, _slot: usize) -> Result<()> {
        Ok(())
    }
    /// Several independent copies into `dsts` (written ranges must not overlap each other or a
    /// source), in stream order with other work but in any order among themselves: one submission
    /// for many small copies, such as a checkpoint's per-layer buffers going to system RAM.
    fn copy_batch(
        &self,
        dsts: &mut [&mut Self::Buffer],
        ops: &[CopySpec<'_, Self::Buffer>],
    ) -> Result<()> {
        for op in ops {
            let dst = dsts.get_mut(op.dst).ok_or_else(|| {
                crate::Error::Shape(format!("copy_batch: no destination {}", op.dst))
            })?;
            self.copy(op.src, op.src_offset, dst, op.dst_offset, op.len)?;
        }
        Ok(())
    }
    /// [`Self::copy_batch`] whose offsets and lengths are the same at every replay of a recorded
    /// step: a recording may then hold one launch for all of them.
    fn copy_batch_fixed(
        &self,
        dsts: &mut [&mut Self::Buffer],
        ops: &[CopySpec<'_, Self::Buffer>],
    ) -> Result<()> {
        self.copy_batch(dsts, ops)
    }
    /// Values `offset .. offset + len` of `buf` as a buffer of their own that owns nothing: ops
    /// that take their rows from the start of a buffer then run on rows further in without a
    /// copy. `None` when the range is outside `buf` or the backend has no such buffers.
    ///
    /// # Safety
    /// The result must be dropped before `buf` is freed or remapped, and while both are in use
    /// an op must not write values through one that it reads or writes through the other.
    unsafe fn alias(&self, _buf: &Self::Buffer, _offset: usize, _len: usize) -> Option<Self::Buffer> {
        None
    }
    /// Writes `[tokens, heads, head_dim]` into `out`; see [`AttnShape`].
    fn attention(
        &self,
        q: &Self::Buffer,
        k: &Self::Buffer,
        v: &Self::Buffer,
        out: &mut Self::Buffer,
        shape: AttnShape,
    ) -> Result<()>;
    /// Encodes K/V rows into caches; see [`KvStoreShape`].
    fn kv_store(
        &self,
        k: &Self::Buffer,
        v: &Self::Buffer,
        k_cache: &mut Self::Buffer,
        v_cache: &mut Self::Buffer,
        shape: KvStoreShape,
    ) -> Result<()>;
    /// Decodes cache rows `pos0 .. pos0 + tokens` (see [`KvStoreShape`]) into the f32 rows they
    /// represent, `[tokens, kv_heads, head_dim]` each: lets f32 kernels (long prefill chunks) run
    /// over a quantized cache.
    fn kv_load(
        &self,
        k_cache: &Self::Buffer,
        v_cache: &Self::Buffer,
        k: &mut Self::Buffer,
        v: &mut Self::Buffer,
        shape: KvStoreShape,
    ) -> Result<()>;
    /// Whether [`Self::attention_cached`] at `shape` reads the cache directly and leaves `kf` /
    /// `vf` untouched: callers may then pass empty buffers (`alloc(0)`) instead of sizing f32 rows
    /// for every visible position.
    fn attention_cached_direct(&self, _shape: AttnShape) -> bool {
        false
    }
    /// Causal attention of a prefill chunk over a quantized cache (`shape.kv` not `F32`): the
    /// default decodes every visible row (`kv_load` of `0 .. pos0 + tokens` into `kf` / `vf`, each
    /// holding at least that many `kv_heads * head_dim` rows) and runs [`Self::attention`] over
    /// them as an f32 cache. Backends may instead turn the cache rows straight into the operands
    /// their attention kernel reads; the output must equal the default's bit for bit (`kf` / `vf`
    /// are then left with unspecified contents).
    #[allow(clippy::too_many_arguments)]
    fn attention_cached(
        &self,
        q: &Self::Buffer,
        k_cache: &Self::Buffer,
        v_cache: &Self::Buffer,
        kf: &mut Self::Buffer,
        vf: &mut Self::Buffer,
        out: &mut Self::Buffer,
        shape: AttnShape,
    ) -> Result<()> {
        let all = KvStoreShape {
            tokens: shape.pos0 + shape.tokens,
            kv_heads: shape.kv_heads,
            head_dim: shape.head_dim,
            pos0: 0,
            format: shape.kv,
        };
        self.kv_load(k_cache, v_cache, kf, vf, all)?;
        self.attention(
            q,
            kf,
            vf,
            out,
            AttnShape {
                kv: KvFormat::F32,
                ..shape
            },
        )
    }
    /// Encodes `n` values of the f32 recurrent state `src` into `dst` in `fmt`'s packed layout
    /// (see [`crate::StateFormat`]; bit-exact with `velox_core::state::pack`). `dst` may be
    /// storage from [`Self::alloc_host`]: a checkpoint is written straight to system RAM.
    fn state_pack(
        &self,
        src: &Self::Buffer,
        dst: &mut Self::Buffer,
        n: usize,
        fmt: StateFormat,
    ) -> Result<()>;
    /// Decodes a packed state of `n` values (`src`, possibly host storage) into the f32 values it
    /// represents (bit-exact with `velox_core::state::unpack`).
    fn state_unpack(
        &self,
        src: &Self::Buffer,
        dst: &mut Self::Buffer,
        n: usize,
        fmt: StateFormat,
    ) -> Result<()>;
    /// The operand precision `attention` uses for this shape. For a quantized cache the rounding
    /// applies to the rows the cache represents.
    fn attention_precision(&self, _shape: AttnShape) -> AttnPrecision {
        AttnPrecision::Exact
    }
    /// The operand precision `attention_sparse` uses for this shape, as
    /// [`Self::attention_precision`] reports it for `attention`.
    fn attention_sparse_precision(&self, _shape: &AttnShape) -> AttnPrecision {
        AttnPrecision::Exact
    }
    /// Whether `attention` of this shape may run inside a replayed graph step (its kernel reads
    /// the per-call position and caches from staged values). Batched speculative windows stay
    /// within the widths this allows.
    fn attention_replays(&self, _shape: AttnShape) -> bool {
        true
    }
    /// The operand precision `attention_windows` uses for this shape (its windows are read as
    /// distributions over a few candidates, so a backend may keep more precision than for
    /// `attention`).
    fn attention_windows_precision(&self, _shape: AttnShape) -> AttnPrecision {
        AttnPrecision::Exact
    }
    /// The operand precision `attention_full` uses for this shape.
    fn attention_full_precision(&self, _shape: FullAttnShape) -> AttnPrecision {
        AttnPrecision::Exact
    }
    /// Non-causal multi-head attention: every token attends to all `shape.tokens` keys.
    /// `q`, `k`, `v`, `out` are `[tokens, heads, head_dim]`.
    fn attention_full(
        &self,
        q: &Self::Buffer,
        k: &Self::Buffer,
        v: &Self::Buffer,
        out: &mut Self::Buffer,
        shape: FullAttnShape,
    ) -> Result<()>;
    /// [`Self::attention_full`] over `seqs` equal-length sequences stored back to back
    /// (`shape.tokens` rows in all): each attends only to its own rows, so several images go
    /// through the vision tower in one call. Backends that cannot address part of a buffer keep
    /// this default, which takes one sequence.
    fn attention_full_seqs(
        &self,
        q: &Self::Buffer,
        k: &Self::Buffer,
        v: &Self::Buffer,
        out: &mut Self::Buffer,
        shape: FullAttnShape,
        seqs: usize,
    ) -> Result<()> {
        if seqs == 1 {
            return self.attention_full(q, k, v, out, shape);
        }
        Err(crate::Error::Unsupported(format!(
            "attention_full over {seqs} sequences"
        )))
    }
    /// Attention pooling: one query vector `q` (`[heads, head_dim]`, shared by every sequence)
    /// attends to each of `seqs` equal-length sequences of `k` / `v` (`[shape.tokens, heads,
    /// head_dim]` all together); `out` is `[seqs, heads, head_dim]`. Softmax scale
    /// `1 / sqrt(head_dim)`. The SigLIP pooling head's attention.
    fn attention_pool(
        &self,
        _q: &Self::Buffer,
        _k: &Self::Buffer,
        _v: &Self::Buffer,
        _out: &mut Self::Buffer,
        _shape: FullAttnShape,
        _seqs: usize,
    ) -> Result<()> {
        Err(crate::Error::Unsupported("attention_pool".into()))
    }
    /// Pooling by fixed probe vectors over whole rows: for each of `seqs` equal-length sequences
    /// of `x` (`[shape.tokens, width]` all together) and each head `h`,
    /// `p = softmax_t(u[h] . x[t])` and `out[s][h] = sum_t p[t] x[t]`; `u` is `[heads, width]`
    /// (scores as given: fold any scale into it), `out` `[seqs, heads, width]`.
    ///
    /// Attention pooling with one fixed query, rewritten: `q . (Wk x + bk)` is `(Wk^T q) . x` plus
    /// a constant the softmax drops, and `sum_t p[t] (Wv x[t] + bv)` is `Wv (sum_t p[t] x[t]) + bv`,
    /// so the key and value projections of every row reduce to one per pooled vector.
    fn probe_pool(
        &self,
        _u: &Self::Buffer,
        _x: &Self::Buffer,
        _out: &mut Self::Buffer,
        _shape: ProbePoolShape,
        _seqs: usize,
    ) -> Result<()> {
        Err(crate::Error::Unsupported("probe_pool".into()))
    }
    /// `dst[i] = lut[src byte i]` for `len` bytes of `src` (a buffer written as bytes, e.g. by
    /// [`Self::upload_bytes`] or [`Self::write_at`] of byte-packed words); `lut` is 256 values.
    /// Image pixels travel as bytes and become normalized f32 on the device.
    fn lookup_u8(
        &self,
        _src: &Self::Buffer,
        _lut: &Self::Buffer,
        _dst: &mut Self::Buffer,
        _len: usize,
    ) -> Result<()> {
        Err(crate::Error::Unsupported("lookup_u8".into()))
    }
    /// f32 lengths of the scratch buffers [`Self::vit_layers`] needs for `shape` (callers may
    /// allocate them for the largest shape they run and reuse them for smaller ones).
    fn vit_scratch(&self, shape: VitShape) -> Vec<usize> {
        vit_scratch_composed(shape)
    }
    /// Runs `layers` (see [`VitShape`]) over `x` (`[shape.tokens, shape.hidden]`, the embeddings
    /// in, the last layer's output out) in place, with `scratch` as [`Self::vit_scratch`] sized
    /// it. The default composes the backend's other ops ([`vit_layers_composed`]); a backend may
    /// run the whole stack in its own fused kernels and formats.
    fn vit_layers(
        &self,
        x: &mut Self::Buffer,
        layers: &[VitLayer<'_, Self::Buffer>],
        shape: VitShape,
        scratch: &mut [Self::Buffer],
    ) -> Result<()> {
        vit_layers_composed(self, x, layers, shape, scratch)
    }
    /// [`Self::vit_layers`] for a tower with rotary positions (`shape.rope`, the Qwen3.5 vision
    /// tower's 2D RoPE): after their projections and biases, q and k rotate by `rope` before
    /// attention ([`Self::add_bias_rope`]'s rotation). Scratch from [`Self::vit_scratch`] of the
    /// same shape.
    fn vit_layers_rope(
        &self,
        x: &mut Self::Buffer,
        layers: &[VitLayer<'_, Self::Buffer>],
        shape: VitShape,
        rope: VitRope<'_, Self::Buffer>,
        scratch: &mut [Self::Buffer],
    ) -> Result<()> {
        vit_layers_rope_composed(self, x, layers, shape, rope, scratch)
    }
    /// `y = (x - mean) / sqrt(var + eps) * w + b` per row (population variance).
    #[allow(clippy::too_many_arguments)]
    fn layer_norm(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        bias: &Self::Buffer,
        y: &mut Self::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()>;
    /// `x[r, c] += bias[c]` for `rows` rows of width `dim`.
    fn add_bias(
        &self,
        x: &mut Self::Buffer,
        bias: &Self::Buffer,
        rows: usize,
        dim: usize,
    ) -> Result<()>;
    /// Resizes, normalises and patchifies the RGB8 images of `plan` from `src`'s bytes into
    /// `out`, `[patches, RESIZE_PATCH_FEATURES]` with each image's patches in merge-group order
    /// from its `patch` row on; `tmp` holds the intermediate images.
    fn resize_patchify(
        &self,
        src: &Self::Buffer,
        plan: &ResizePlan,
        tmp: &mut Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()> {
        let _ = (src, plan, tmp, out);
        Err(Error::Unsupported("resize_patchify".into()))
    }
    /// `x[i] = gelu(x[i])` for the first `len` elements.
    fn gelu(&self, x: &mut Self::Buffer, len: usize, kind: GeluKind) -> Result<()>;
    /// SnakeBeta activation (BigVGAN) per column of `rows` rows of width `dim`:
    /// `x[r, c] += inv_beta[c] * sin(x[r, c] * alpha[c])²`. The checkpoint's log-scale parameters
    /// are passed already mapped: `alpha = exp(a)`, `inv_beta = 1 / (exp(b) + 1e-9)`.
    fn snake_beta(
        &self,
        x: &mut Self::Buffer,
        alpha: &Self::Buffer,
        inv_beta: &Self::Buffer,
        rows: usize,
        dim: usize,
    ) -> Result<()>;
    /// Column blocks of `src` (`[rows, src_cols]`) into separate buffers: `out.0[r] =
    /// src[r][out.1 .. out.1 + out.2]` for each `(buffer, column offset, columns)`.
    fn split_cols(
        &self,
        src: &Self::Buffer,
        rows: usize,
        src_cols: usize,
        outs: &mut [(&mut Self::Buffer, usize, usize)],
    ) -> Result<()>;
    /// SwiGLU over a fused gate|up projection: `out[r][i] = silu(src[r][gate + i]) * src[r][up + i]`
    /// for `i < width`; `src` is `[rows, src_cols]`, `out` is `[rows, width]`.
    #[allow(clippy::too_many_arguments)]
    fn swiglu(
        &self,
        src: &Self::Buffer,
        rows: usize,
        src_cols: usize,
        gate: usize,
        up: usize,
        width: usize,
        out: &mut Self::Buffer,
    ) -> Result<()>;
    /// `out[r] = a[r] ++ b[r]` for `rows` rows: `a` is `[rows, a_cols]`, `b` is `[rows, b_cols]`,
    /// `out` is `[rows, a_cols + b_cols]`.
    fn concat_cols(
        &self,
        a: &Self::Buffer,
        b: &Self::Buffer,
        out: &mut Self::Buffer,
        rows: usize,
        a_cols: usize,
        b_cols: usize,
    ) -> Result<()>;
    /// The `k` largest of the first `limit` values of each row of `x` (`[rows, row_len]`), returned
    /// to the host in descending order, ties to the lower index, as `(index, value)`. NaN ranks
    /// below every number and is reported as -inf. Rows with fewer than `k` values return all of them.
    fn top_k(
        &self,
        x: &Self::Buffer,
        rows: usize,
        row_len: usize,
        limit: usize,
        k: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>>;
    /// Queues [`Backend::top_k`] without waiting for its result, so the caller can queue more work
    /// behind it; [`Backend::top_k_wait`] with the same shape reads it. A `slot` (0 or 1) holds the
    /// last selection queued on it. `false`: nothing was queued (the shape or the backend has no
    /// such path); call [`Backend::top_k`].
    fn top_k_queue(
        &self,
        x: &Self::Buffer,
        rows: usize,
        row_len: usize,
        limit: usize,
        k: usize,
        slot: usize,
    ) -> Result<bool> {
        let _ = (x, rows, row_len, limit, k, slot);
        Ok(false)
    }
    /// The result of the selection queued on `slot`, waiting for it but not for what was queued
    /// after it. `None`: it has no valid result (too many ties at the cut); call
    /// [`Backend::top_k`], which reads the same `x` again.
    #[allow(clippy::type_complexity)]
    fn top_k_wait(&self, rows: usize, limit: usize, k: usize, slot: usize) -> Result<Option<Vec<Vec<(u32, f32)>>>> {
        let _ = (rows, limit, k, slot);
        Ok(None)
    }
    /// Log-softmax over the first `limit` values of each row of `x` (`[rows, row_len]`), read at
    /// `ids` and returned to the host as `[rows, ids.len()]`: `x[r][id] - log(sum(exp(x[r][..limit])))`.
    /// NaN counts as -inf. An id at or past `limit`, and every id of a row without a finite value,
    /// reads -inf.
    fn log_softmax_gather(
        &self,
        x: &Self::Buffer,
        rows: usize,
        row_len: usize,
        limit: usize,
        ids: &[u32],
    ) -> Result<Vec<f32>>;
    /// Rotary embedding with explicit per-axis positions (`[axes, tokens]`, host); see
    /// [`RopePosShape`].
    fn rope_positions(
        &self,
        x: &mut Self::Buffer,
        positions: &[u32],
        shape: RopePosShape,
    ) -> Result<()>;
    /// What [`Self::add_bias_rope`] reuses across calls with the same positions and shape (a vision
    /// encode's layers): a backend's precomputed rotary table. Backends without one return an
    /// empty buffer and recompute from the positions.
    fn rope_table(&self, positions: &[u32], shape: RopePosShape) -> Result<Self::Buffer> {
        let _ = (positions, shape);
        self.alloc(0)
    }
    /// `x[r, c] += bias[c]` when `bias` is given (`x` is `[tokens, heads * head_dim]`), then
    /// [`Self::rope_positions`]; `table` comes from [`Self::rope_table`] for the same positions and
    /// shape. One pass where a backend fuses it.
    fn add_bias_rope(
        &self,
        x: &mut Self::Buffer,
        bias: Option<&Self::Buffer>,
        positions: &[u32],
        table: &Self::Buffer,
        shape: RopePosShape,
    ) -> Result<()> {
        let _ = table;
        if let Some(b) = bias {
            self.add_bias(x, b, shape.tokens, shape.heads * shape.head_dim)?;
        }
        self.rope_positions(x, positions, shape)
    }
    /// `x[r, c] = gelu(x[r, c] + bias[c])` for `rows` rows of width `dim`. One pass where a backend
    /// fuses it.
    fn add_bias_gelu(
        &self,
        x: &mut Self::Buffer,
        bias: &Self::Buffer,
        rows: usize,
        dim: usize,
        kind: GeluKind,
    ) -> Result<()> {
        self.add_bias(x, bias, rows, dim)?;
        self.gelu(x, rows * dim, kind)
    }
    /// A projection's bias, the residual add and the next layer norm: `x[r, c] += bias[c]`,
    /// `acc += x`, then `y = layer_norm(acc)` (see [`Self::layer_norm`]). One pass where a backend
    /// fuses it.
    #[allow(clippy::too_many_arguments)]
    fn add_bias_add_layer_norm(
        &self,
        acc: &mut Self::Buffer,
        x: &mut Self::Buffer,
        bias: &Self::Buffer,
        weight: &Self::Buffer,
        norm_bias: &Self::Buffer,
        y: &mut Self::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.add_bias(x, bias, rows, dim)?;
        self.add(acc, x, rows * dim)?;
        self.layer_norm(acc, weight, norm_bias, y, rows, dim, eps)
    }
    /// Runs `f`, which must only queue device work: no host readback and no synchronization. A
    /// backend may record the work once per `key` and replay it as one submission (CUDA graphs);
    /// work under one key must keep the same structure (the same ops in the same order) for
    /// replays to stay cheap. `f` runs exactly once either way, so its host-side effects happen
    /// once.
    ///
    /// With [`GRAPH_STATIC`] set in `key`, the caller promises more: every run under the key
    /// issues the same ops on the same buffers with the same shapes, differing only in the
    /// per-call values ops take from the host (token ids, positions, copy offsets). A backend
    /// may then skip recording and launch the recorded work with those values refreshed.
    ///
    /// Per-call values under a static key also include the KV caches of `kv_store`, `kv_load` and
    /// `attention` and the recurrent states of `conv1d_silu*` and `gated_delta_net*`: one
    /// recording serves any sequence (a batch of sequences is one step whatever sequences it holds).
    /// A static key carries a KV bucket in bits 24..40 (keys = bucket x [`GRAPH_KV_BUCKET`]); every
    /// attention call of the step covers at most that many keys, and grids are sized for it.
    fn graph(&self, _key: u64, f: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        f()
    }
    /// Inside [`Self::graph`]: ends the recording here and continues in a new one, launched after
    /// it. A long step split this way starts executing while the rest is still being submitted.
    /// A no-op elsewhere.
    fn graph_break(&self) -> Result<()> {
        Ok(())
    }
    /// Runs `f`, whose [`Self::graph`] steps are independent of one another: none reads or writes
    /// a buffer another writes, and each ran its ops under a scratch lane of its own
    /// ([`Self::scratch_lane`]). A backend may run their replays at once; their results are in
    /// stream order with later work when this returns, as if they had run one by one.
    fn graph_group(&self, f: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        f()
    }
    /// The most rows (16..=32) of several sequences' verify windows worth one Qwen4 forward pass:
    /// the width up to which the decode and verify kernels (expert streams, fused projections)
    /// beat a pass per 16 rows.
    fn fused_verify_rows(&self) -> usize {
        16
    }
    /// Runs `f(0)`, .., `f(n - 1)`, which are independent of one another: none reads or writes what
    /// another writes, and none uses the kernels' internal scratch ([`Self::scratch_lane`]).
    /// Inside a [`Self::graph`] recording a backend may record them as parallel branches, all
    /// after the work before and all before the work after.
    fn graph_branches(&self, n: usize, f: &mut dyn FnMut(usize) -> Result<()>) -> Result<()> {
        (0..n).try_for_each(f)
    }
    /// Sets the scratch lane (0..16, 0 by default) of the ops this thread issues from now on:
    /// kernels' internal scratch is per lane, so steps recorded under distinct lanes may run at
    /// once (see [`Self::graph_group`]). A step's recording keeps the lane it was recorded under;
    /// run a static step under the same lane every time. A no-op on backends without such scratch.
    fn scratch_lane(&self, _lane: usize) {}
    /// Caps the device memory recorded graphs hold: past `bytes`, the least recently run steps'
    /// graphs are released (they record again when next run). A no-op without graphs.
    fn set_graph_budget(&self, _bytes: usize) {}
    /// Recorded graphs: (steps held, device bytes they hold, steps released by the budget).
    fn graph_stats(&self) -> (usize, usize, usize) {
        (0, 0, 0)
    }
    /// This process's device allocations: (buffer bytes live, buffer bytes at their peak since
    /// start, physical chunk bytes live), when the backend counts them.
    fn device_allocs(&self) -> Option<(usize, usize, usize)> {
        None
    }
    /// This process's pinned system RAM ([`Self::alloc_host`]), when the backend has any.
    fn host_pinned(&self) -> Option<HostPinned> {
        None
    }
    /// (free, total) device memory in bytes, when the backend can tell: what can still be
    /// allocated.
    fn mem_info(&self) -> Option<(usize, usize)> {
        None
    }
    /// Device memory in use by every process as monitoring tools (nvidia-smi) report it, the
    /// figure budgets are set in; falls back to [`Self::mem_info`]'s total minus free.
    fn device_in_use(&self) -> Option<usize> {
        self.mem_info().map(|(free, total)| total - free)
    }
    /// Head transpose: each of `rows` rows holds `a * b` heads of `dim` values, and head
    /// `g * b + j` of `x` becomes head `j * a + g` of `y` (`y[r][j][g] = x[r][g][j]`). GGUF
    /// imports use it to put Gated DeltaNet outputs (value heads grouped by key head) into
    /// llama.cpp's tiled value-head order. `y` must not alias `x`.
    fn transpose_heads(
        &self,
        x: &Self::Buffer,
        y: &mut Self::Buffer,
        rows: usize,
        a: usize,
        b: usize,
        dim: usize,
    ) -> Result<()> {
        crate::check::transpose_heads(self.len(x), self.len(y), rows, a, b, dim)?;
        let row = a * b * dim;
        for g in 0..a {
            for j in 0..b {
                let shape = Copy2dShape {
                    rows,
                    cols: dim,
                    src_offset: (g * b + j) * dim,
                    src_stride: row,
                    dst_offset: (j * a + g) * dim,
                    dst_stride: row,
                };
                self.copy2d(x, y, shape)?;
            }
        }
        Ok(())
    }
    /// Stores row `r` of `k` and `v` (`[rows, kv_heads, head_dim]` f32) at row `dst[r]` of the F32
    /// pools; other pool rows are untouched. The default runs on the host (CPU backend).
    fn kv_scatter(
        &self,
        k: &Self::Buffer,
        v: &Self::Buffer,
        k_pool: &mut Self::Buffer,
        v_pool: &mut Self::Buffer,
        dst: &[u32],
        shape: PoolShape,
    ) -> Result<()> {
        crate::check::kv_scatter(
            self.len(k),
            self.len(v),
            self.len(k_pool),
            self.len(v_pool),
            dst,
            &shape,
        )?;
        let row = shape.kv_heads * shape.head_dim;
        for (r, &d) in dst.iter().enumerate() {
            self.copy(k, r * row, k_pool, d as usize * row, row)?;
            self.copy(v, r * row, v_pool, d as usize * row, row)?;
        }
        Ok(())
    }
    /// [`rope_cos_sin_host`] of `positions` into `table` (`[positions.len(), head_dim]`): one
    /// table per decode step serves every layer's [`Self::qk_norm_rope_kv`]. The default runs on
    /// the host.
    fn rope_cos_sin(
        &self,
        positions: &[u32],
        head_dim: usize,
        theta: f32,
        table: &mut Self::Buffer,
    ) -> Result<()> {
        crate::check::rope_cos_sin(self.len(table), positions.len(), head_dim)?;
        let t = rope_cos_sin_host(positions, head_dim, theta);
        let tmp = self.upload(&t)?;
        self.copy(&tmp, 0, table, 0, t.len())
    }
    /// A fused `q | k | v` projection's post-processing for pooled decode: per-head RMS norm and
    /// rotary embedding of q (into `q_out`, `[rows, heads, head_dim]`) and k, then k and v stored
    /// at pool row `dst[r]` (see [`qk_norm_rope_kv_host`]; `table` from [`Self::rope_cos_sin`]).
    /// Replaces a split, two `rms_norm_groups`, two `rope_positions` and `kv_scatter`. The default
    /// runs on the host.
    #[allow(clippy::too_many_arguments)]
    fn qk_norm_rope_kv(
        &self,
        qkv: &Self::Buffer,
        q_norm: &Self::Buffer,
        k_norm: &Self::Buffer,
        table: &Self::Buffer,
        q_out: &mut Self::Buffer,
        k_pool: &mut Self::Buffer,
        v_pool: &mut Self::Buffer,
        dst: &[u32],
        shape: QkvRopeShape,
    ) -> Result<()> {
        crate::check::qk_norm_rope_kv(
            [
                self.len(qkv),
                self.len(q_norm),
                self.len(k_norm),
                self.len(table),
                self.len(q_out),
                self.len(k_pool),
                self.len(v_pool),
            ],
            dst,
            &shape,
        )?;
        let fetch = |b: &Self::Buffer| -> Result<Vec<f32>> {
            let mut h = vec![0f32; self.len(b)];
            self.download(b, &mut h)?;
            Ok(h)
        };
        self.synchronize()?;
        let (x, qn, kn, t) = (fetch(qkv)?, fetch(q_norm)?, fetch(k_norm)?, fetch(table)?);
        let (q, k, v) = qk_norm_rope_kv_host(&x, &qn, &kn, &t, shape);
        let tmp = self.upload(&q)?;
        self.copy(&tmp, 0, q_out, 0, q.len())?;
        // Pool rows hold kv_heads encoded rows each (the values themselves for F32).
        let (k, v) = if shape.kv == KvFormat::F32 {
            (k, v)
        } else {
            let enc = |x: &[f32], is_v| {
                bytes_slots(&crate::kv::encode_cache(shape.kv, x, shape.head_dim, is_v))
            };
            (enc(&k, false), enc(&v, true))
        };
        let (kt, vt) = (self.upload(&k)?, self.upload(&v)?);
        let row = shape.kv_heads * shape.kv.row_slots(shape.head_dim);
        for (r, &d) in dst.iter().enumerate() {
            self.copy(&kt, r * row, k_pool, d as usize * row, row)?;
            self.copy(&vt, r * row, v_pool, d as usize * row, row)?;
        }
        Ok(())
    }
    /// Decode attention of many sequences over one F32 KV pool: query row `r` attends to pool rows
    /// `ranges[r].0 .. ranges[r].0 + ranges[r].1` (see [`attention_ranges_host`], the default, which
    /// runs on the host).
    #[allow(clippy::too_many_arguments)]
    fn attention_ranges(
        &self,
        q: &Self::Buffer,
        k_pool: &Self::Buffer,
        v_pool: &Self::Buffer,
        out: &mut Self::Buffer,
        ranges: &[(u32, u32)],
        shape: PoolShape,
    ) -> Result<()> {
        crate::check::attention_ranges(
            self.len(q),
            self.len(k_pool),
            self.len(v_pool),
            self.len(out),
            ranges,
            &shape,
        )?;
        let fetch = |b: &Self::Buffer| -> Result<Vec<f32>> {
            let mut h = vec![0f32; self.len(b)];
            self.download(b, &mut h)?;
            Ok(h)
        };
        self.synchronize()?;
        let (qh, kh, vh) = (fetch(q)?, fetch(k_pool)?, fetch(v_pool)?);
        let o = attention_ranges_host(&qh, &kh, &vh, ranges, shape);
        let tmp = self.upload(&o)?;
        self.copy(&tmp, 0, out, 0, o.len())
    }
    /// Causal self-attention of several sequences packed back to back, nothing cached (a prefill
    /// of many independent texts, e.g. an embedding model's batch): sequence `s` is rows
    /// `starts[s] .. starts[s + 1]` (`starts` ascending from 0 to `shape.tokens`), and its row `r`
    /// attends to the sequence's rows `starts[s] ..= r` of `k` / `v`. Softmax scale
    /// `1 / sqrt(head_dim)`. The default runs [`Self::attention_ranges`] with the call's own K / V
    /// rows as the pool ([`causal_seqs_ranges`]).
    fn attention_causal_seqs(
        &self,
        q: &Self::Buffer,
        k: &Self::Buffer,
        v: &Self::Buffer,
        out: &mut Self::Buffer,
        starts: &[u32],
        shape: SeqsAttnShape,
    ) -> Result<()> {
        crate::check::attention_causal_seqs(
            self.len(q),
            self.len(k),
            self.len(v),
            self.len(out),
            starts,
            &shape,
        )?;
        let pool = PoolShape {
            rows: shape.tokens,
            heads: shape.heads,
            kv_heads: shape.kv_heads,
            head_dim: shape.head_dim,
            pool_rows: shape.tokens,
            kv: KvFormat::F32,
        };
        self.attention_ranges(q, k, v, out, &causal_seqs_ranges(starts), pool)
    }
    /// [`Self::attention_causal_seqs`] where a sequence may continue a prefix packed earlier in
    /// the same call (see [`PrefixSeq`]): many texts that share their start (a reranker's
    /// (query, document) pairs) run that start once. `seqs` cover rows `0 .. shape.tokens` in
    /// order; a prefix ends at or before its sequence's start. The default runs on the host.
    fn attention_prefix_seqs(
        &self,
        q: &Self::Buffer,
        k: &Self::Buffer,
        v: &Self::Buffer,
        out: &mut Self::Buffer,
        seqs: &[PrefixSeq],
        shape: SeqsAttnShape,
    ) -> Result<()> {
        crate::check::attention_prefix_seqs(self.len(q), self.len(k), self.len(v), self.len(out), seqs, &shape)?;
        let fetch = |b: &Self::Buffer| -> Result<Vec<f32>> {
            let mut h = vec![0f32; self.len(b)];
            self.download(b, &mut h)?;
            Ok(h)
        };
        self.synchronize()?;
        let (qh, kh, vh) = (fetch(q)?, fetch(k)?, fetch(v)?);
        let o = attention_prefix_seqs_host(&qh, &kh, &vh, seqs, shape);
        let tmp = self.upload(&o)?;
        self.copy(&tmp, 0, out, 0, o.len())
    }
    /// Convolution patches; see [`Im2colShape`]. The default runs on the host through a download
    /// and an upload (the CPU backend's implementation); device backends override it.
    fn im2col_3x3s2(
        &self,
        x: &Self::Buffer,
        y: &mut Self::Buffer,
        shape: Im2colShape,
    ) -> Result<()> {
        crate::check::im2col_3x3s2(self.len(x), self.len(y), &shape)?;
        let mut host = vec![0f32; self.len(x)];
        self.synchronize()?;
        self.download(x, &mut host)?;
        let out = im2col_3x3s2_host(&host[..shape.in_len()], shape);
        let tmp = self.upload(&out)?;
        self.copy(&tmp, 0, y, 0, out.len())
    }
    /// [`Backend::conv2d`] in FP16: `weight` holds packed binary16 values (in the same order), the
    /// input is rounded to binary16, and sums and output stay FP32. Channels per group must be a
    /// multiple of 8 (and of 4 on the output side when grouped). The default runs on the host.
    fn conv2d_f16(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        bias: Option<&Self::Buffer>,
        y: &mut Self::Buffer,
        shape: Conv2dShape,
    ) -> Result<()> {
        crate::check::conv2d_f16(
            self.len(x),
            self.len(weight),
            bias.map(|b| self.len(b)),
            self.len(y),
            &shape,
        )?;
        self.synchronize()?;
        let mut input = vec![0f32; self.len(x)];
        self.download(x, &mut input)?;
        let mut packed = vec![0f32; self.len(weight)];
        self.download(weight, &mut packed)?;
        let halves: Vec<u16> = packed
            .iter()
            .flat_map(|v| [v.to_bits() as u16, (v.to_bits() >> 16) as u16])
            .collect();
        let bias = match bias {
            Some(b) => {
                let mut host = vec![0f32; self.len(b)];
                self.download(b, &mut host)?;
                Some(host)
            }
            None => None,
        };
        let out = conv2d_f16_host(&input, &halves, bias.as_deref(), shape);
        let tmp = self.upload(&out)?;
        self.copy(&tmp, 0, y, 0, out.len())
    }
    /// 2-D convolution; see [`Conv2dShape`]. The default runs on the host.
    fn conv2d(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        bias: Option<&Self::Buffer>,
        y: &mut Self::Buffer,
        shape: Conv2dShape,
    ) -> Result<()> {
        crate::check::conv2d(
            self.len(x),
            self.len(weight),
            bias.map(|b| self.len(b)),
            self.len(y),
            &shape,
        )?;
        let fetch = |b: &Self::Buffer| -> Result<Vec<f32>> {
            let mut h = vec![0f32; self.len(b)];
            self.download(b, &mut h)?;
            Ok(h)
        };
        self.synchronize()?;
        let (xh, wh, bh) = (fetch(x)?, fetch(weight)?, bias.map(fetch).transpose()?);
        let out = conv2d_host(&xh, &wh, bh.as_deref(), shape);
        let tmp = self.upload(&out)?;
        self.copy(&tmp, 0, y, 0, out.len())
    }
    /// Max pooling over the windows of `shape`; see [`max_pool2d_host`]. The default runs on the
    /// host.
    fn max_pool2d(&self, x: &Self::Buffer, y: &mut Self::Buffer, shape: Conv2dShape) -> Result<()> {
        crate::check::max_pool2d(self.len(x), self.len(y), &shape)?;
        let mut h = vec![0f32; self.len(x)];
        self.synchronize()?;
        self.download(x, &mut h)?;
        let tmp = self.upload(&max_pool2d_host(&h, shape))?;
        self.copy(&tmp, 0, y, 0, shape.out_len())
    }
    /// Bilinear upsampling; see [`UpsampleShape`]. The default runs on the host.
    fn upsample_bilinear(
        &self,
        x: &Self::Buffer,
        y: &mut Self::Buffer,
        shape: UpsampleShape,
    ) -> Result<()> {
        crate::check::upsample_bilinear(self.len(x), self.len(y), &shape)?;
        let mut h = vec![0f32; self.len(x)];
        self.synchronize()?;
        self.download(x, &mut h)?;
        let out = upsample_bilinear_host(&h, shape);
        let tmp = self.upload(&out)?;
        self.copy(&tmp, 0, y, 0, out.len())
    }
    /// Deformable sampling; see [`DeformShape`]. The default runs on the host.
    fn deform_sample(
        &self,
        x: &Self::Buffer,
        offsets: &Self::Buffer,
        y: &mut Self::Buffer,
        shape: DeformShape,
    ) -> Result<()> {
        crate::check::deform_sample(self.len(x), self.len(offsets), self.len(y), &shape)?;
        let mut xh = vec![0f32; self.len(x)];
        let mut oh = vec![0f32; self.len(offsets)];
        self.synchronize()?;
        self.download(x, &mut xh)?;
        self.download(offsets, &mut oh)?;
        let out = deform_sample_host(&xh, &oh, shape);
        let tmp = self.upload(&out)?;
        self.copy(&tmp, 0, y, 0, out.len())
    }
    /// `y[i] = f(x[i])` for the first `n` values. The default runs on the host.
    fn activate(
        &self,
        x: &Self::Buffer,
        y: &mut Self::Buffer,
        f: Activation,
        n: usize,
    ) -> Result<()> {
        crate::check::activate(self.len(x), self.len(y), n)?;
        let mut h = vec![0f32; self.len(x)];
        self.synchronize()?;
        self.download(x, &mut h)?;
        let out: Vec<f32> = h[..n].iter().map(|&v| f.apply(v)).collect();
        let tmp = self.upload(&out)?;
        self.copy(&tmp, 0, y, 0, n)
    }
    /// Strided 2-D copy between (or within non-overlapping parts of) buffers; see [`Copy2dShape`].
    fn copy2d(&self, src: &Self::Buffer, dst: &mut Self::Buffer, shape: Copy2dShape) -> Result<()>;
    /// Writes host values into `dst[offset ..][.. data.len()]` in stream order with queued work
    /// (work queued before reads the old values, work queued after the new ones); `data` may be
    /// reused as soon as this returns.
    fn write_at(&self, dst: &mut Self::Buffer, offset: usize, data: &[f32]) -> Result<()> {
        let src = self.upload(data)?;
        self.copy(&src, 0, dst, offset, data.len())?;
        // The copy reads `src`, which drops here: wait for it.
        self.synchronize()
    }
    /// Plain RMS norm of `groups` consecutive groups of `dim` per row, each with its own slice of
    /// `weight` (`[groups, dim]`): `y[r][g] = x[r][g] * rsqrt(mean(x[r][g]²) + eps) * weight[g]`
    /// for `x`, `y` of `[rows, groups * dim]`.
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_groups(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        y: &mut Self::Buffer,
        rows: usize,
        groups: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()>;
    /// `x[i] = silu(x[i])` for the first `len` elements.
    fn silu(&self, x: &mut Self::Buffer, len: usize) -> Result<()>;
    /// Hyper-connection mix: `out[r][d] = (1 / streams) Σ_s xn[r][s][d] · sigmoid(gate[r][s][d])`
    /// for `xn`, `gate` of `[rows, streams, dim]` and `out` of `[rows, dim]`.
    fn hc_mix(
        &self,
        xn: &Self::Buffer,
        gate: &Self::Buffer,
        out: &mut Self::Buffer,
        rows: usize,
        streams: usize,
        dim: usize,
    ) -> Result<()>;
    /// Hyper-connection write-back: `res[r][s][d] += y[r][d] · 2 sigmoid(inject[r·ld + col + s])`
    /// for `res` of `[rows, streams, dim]` and `y` of `[rows, dim]`; see [`HcCombineShape`].
    fn hc_combine(
        &self,
        res: &mut Self::Buffer,
        y: &Self::Buffer,
        inject: &Self::Buffer,
        shape: HcCombineShape,
    ) -> Result<()>;
    /// Hyper-connection pre-mix, first half: with `combine`, first the previous block's
    /// write-back into `r` ([`HcCombineIn`]); then `xn = rms_norm_groups(r, norm)` (`[rows, wide]`,
    /// one norm per stream), `lo = silu(linear(xn, down))` (`[rows, down.rows]`) and, with
    /// `inject`, `inj = linear(xn, inject)` (`[rows, inject.rows]`). The default runs those ops in
    /// sequence (activations rounded as `linear` rounds them); fused kernels keep activations
    /// exact.
    #[allow(clippy::too_many_arguments)]
    fn hc_lo(
        &self,
        r: &mut Self::Buffer,
        norm: &Self::Buffer,
        down: &WeightView<'_, Self::Buffer>,
        inject: Option<(&WeightView<'_, Self::Buffer>, &mut Self::Buffer)>,
        combine: Option<HcCombineIn<'_, Self::Buffer>>,
        xn: &mut Self::Buffer,
        lo: &mut Self::Buffer,
        shape: HcPreShape,
    ) -> Result<()> {
        crate::check::hc_lo(
            self.len(r),
            self.len(norm),
            down,
            self.len(down.buf),
            inject
                .as_ref()
                .map(|(w, inj)| (*w, self.len(w.buf), self.len(inj))),
            combine.map(|c| (self.len(c.y), self.len(c.inject), c.shape(&shape))),
            self.len(xn),
            self.len(lo),
            &shape,
        )?;
        let t = shape.rows;
        if let Some(c) = combine {
            self.hc_combine(r, c.y, c.inject, c.shape(&shape))?;
        }
        self.rms_norm_groups(r, norm, xn, t, shape.streams, shape.dim, shape.eps)?;
        self.linear(xn, down, lo, t)?;
        self.silu(lo, t * down.rows)?;
        if let Some((w, inj)) = inject {
            self.linear(xn, w, inj, t)?;
        }
        Ok(())
    }
    /// Hyper-connection pre-mix, second half: `gate = linear(lo, up)` (`[rows, wide]`), then
    /// `h = hc_mix(xn, gate)` (`[rows, dim]`). `gate` is scratch the default (the two ops in
    /// sequence) writes; fused kernels (exact activations) may leave it untouched.
    #[allow(clippy::too_many_arguments)]
    fn hc_mix_up(
        &self,
        xn: &Self::Buffer,
        lo: &Self::Buffer,
        up: &WeightView<'_, Self::Buffer>,
        gate: &mut Self::Buffer,
        h: &mut Self::Buffer,
        shape: HcPreShape,
    ) -> Result<()> {
        crate::check::hc_mix_up(
            self.len(xn),
            self.len(lo),
            up,
            self.len(up.buf),
            self.len(gate),
            self.len(h),
            &shape,
        )?;
        self.linear(lo, up, gate, shape.rows)?;
        self.hc_mix(xn, gate, h, shape.rows, shape.streams, shape.dim)
    }
    /// One whole hyper-connection pre-mix: [`Self::hc_lo`] then [`Self::hc_mix_up`] (`r` and, with
    /// `inject`, `inj` as hc_lo leaves them; `h` as hc_mix_up writes it). `xn`, `lo` and `gate` are
    /// scratch here: a fused implementation may leave them holding anything (prefill kernels skip
    /// the `[rows, wide]` normalised copy and recompute it from `r`). The default runs the two.
    #[allow(clippy::too_many_arguments)]
    fn hc_premix(
        &self,
        r: &mut Self::Buffer,
        norm: &Self::Buffer,
        down: &WeightView<'_, Self::Buffer>,
        up: &WeightView<'_, Self::Buffer>,
        inject: Option<(&WeightView<'_, Self::Buffer>, &mut Self::Buffer)>,
        combine: Option<HcCombineIn<'_, Self::Buffer>>,
        xn: &mut Self::Buffer,
        lo: &mut Self::Buffer,
        gate: &mut Self::Buffer,
        h: &mut Self::Buffer,
        shape: HcPreShape,
    ) -> Result<()> {
        self.hc_lo(r, norm, down, inject, combine, xn, lo, shape)?;
        self.hc_mix_up(xn, lo, up, gate, h, shape)
    }
    /// Whether [`Self::hc_premix_bf16r`] runs natively for `shape` (its default is the f32 ops
    /// plus conversions: correct but slower than [`Self::hc_premix`]). Models keep the residual in
    /// bf16 only where this holds.
    fn serves_hc_bf16r(&self, shape: &HcPreShape) -> bool {
        let _ = shape;
        false
    }
    /// `dst[i]` = `src[i]` rounded to bf16 (RNE) for `i < n`, packed two per slot: value `2j` in
    /// the low 16 bits of slot `j`, `2j + 1` in the high bits.
    fn f32_to_bf16(&self, src: &Self::Buffer, dst: &mut Self::Buffer, n: usize) -> Result<()> {
        let _ = (src, dst, n);
        Err(Error::Unsupported("f32_to_bf16".into()))
    }
    /// The `n` bf16 values packed in `src` ([`Self::f32_to_bf16`]'s layout) widened into `dst`.
    fn bf16_to_f32(&self, src: &Self::Buffer, dst: &mut Self::Buffer, n: usize) -> Result<()> {
        let _ = (src, dst, n);
        Err(Error::Unsupported("bf16_to_f32".into()))
    }
    /// [`Self::hc_premix`] with the residual kept in bf16: `rb` holds `[rows, wide]` bf16 values
    /// ([`Self::f32_to_bf16`]'s layout). The residual is read from the f32 `r` when `r_live`
    /// (`combine` must then be None), else from `rb` (`r` is then `[rows, wide]` f32 scratch).
    /// After the write-back (with `combine`) it is rounded to bf16 and stored to `rb`; the norm,
    /// projections and mix read those rounded values. `r` holds anything afterwards.
    #[allow(clippy::too_many_arguments)]
    fn hc_premix_bf16r(
        &self,
        rb: &mut Self::Buffer,
        r: &mut Self::Buffer,
        r_live: bool,
        norm: &Self::Buffer,
        down: &WeightView<'_, Self::Buffer>,
        up: &WeightView<'_, Self::Buffer>,
        inject: Option<(&WeightView<'_, Self::Buffer>, &mut Self::Buffer)>,
        combine: Option<HcCombineIn<'_, Self::Buffer>>,
        xn: &mut Self::Buffer,
        lo: &mut Self::Buffer,
        gate: &mut Self::Buffer,
        h: &mut Self::Buffer,
        shape: HcPreShape,
    ) -> Result<()> {
        let n = shape.rows * shape.streams * shape.dim;
        if r_live && combine.is_some() {
            return Err(Error::Shape(
                "hc_premix_bf16r: a write-back needs the residual in rb".into(),
            ));
        }
        if !r_live {
            self.bf16_to_f32(rb, r, n)?;
        }
        if let Some(c) = combine {
            self.hc_combine(r, c.y, c.inject, c.shape(&shape))?;
        }
        self.f32_to_bf16(r, rb, n)?;
        self.bf16_to_f32(rb, r, n)?;
        self.hc_premix(r, norm, down, up, inject, None, xn, lo, gate, h, shape)
    }
    /// PLE gate: with `g = (key_n[r][s] · q_n[r][s]) / sqrt(dim)`,
    /// `out[r][s] = value[r] · sigmoid(sign(g) sqrt(max(|g|, 1e-6)))` for `key_n`, `q_n`, `out` of
    /// `[rows, streams, dim]` and `value` of `[rows, dim]`.
    #[allow(clippy::too_many_arguments)]
    fn ple_gate(
        &self,
        key_n: &Self::Buffer,
        q_n: &Self::Buffer,
        value: &Self::Buffer,
        out: &mut Self::Buffer,
        rows: usize,
        streams: usize,
        dim: usize,
    ) -> Result<()>;
    /// Dilated causal depthwise convolution + SiLU with a rolling state; see
    /// [`DilatedConvShape`].
    fn conv1d_dilated_silu(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        state: &mut Self::Buffer,
        out: &mut Self::Buffer,
        shape: DilatedConvShape,
    ) -> Result<()>;
    /// The PLE block after its key / value projections: `key_gv` (`[rows, streams, dim]`) holds the
    /// key projection on entry and the gated values on return, `xn` gets their convolution input.
    /// [`Self::rms_norm_groups`] of the key (`norm_key`, into `xn`) and of `r` (`norm_query`, into
    /// `q_scratch`), [`Self::ple_gate`] with `value` (`[rows, dim]`) into `key_gv`, then
    /// [`Self::rms_norm_groups`] of the gated values (`norm_conv`) into `xn`. Fused kernels round as
    /// those four ops round.
    #[allow(clippy::too_many_arguments)]
    fn ple_mix(
        &self,
        key_gv: &mut Self::Buffer,
        r: &Self::Buffer,
        value: &Self::Buffer,
        norm_key: &Self::Buffer,
        norm_query: &Self::Buffer,
        norm_conv: &Self::Buffer,
        xn: &mut Self::Buffer,
        q_scratch: &mut Self::Buffer,
        rows: usize,
        streams: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.rms_norm_groups(key_gv, norm_key, xn, rows, streams, dim, eps)?;
        self.rms_norm_groups(r, norm_query, q_scratch, rows, streams, dim, eps)?;
        self.ple_gate(xn, q_scratch, value, key_gv, rows, streams, dim)?;
        self.rms_norm_groups(key_gv, norm_conv, xn, rows, streams, dim, eps)
    }
    /// [`Self::conv1d_dilated_silu`] of `x` into `conv` (scratch), then `r += gv` and `r += conv`
    /// ([`Self::add`] twice over `shape.tokens * shape.channels`): the PLE block's residual update.
    /// Fused kernels round as those ops round (and need not write `conv`).
    #[allow(clippy::too_many_arguments)]
    fn conv1d_dilated_silu_add(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        state: &mut Self::Buffer,
        r: &mut Self::Buffer,
        gv: &Self::Buffer,
        conv: &mut Self::Buffer,
        shape: DilatedConvShape,
    ) -> Result<()> {
        self.conv1d_dilated_silu(x, weight, state, conv, shape)?;
        let n = shape.tokens * shape.channels;
        self.add(r, gv, n)?;
        self.add(r, conv, n)
    }
    /// One sigmoid gate per row; see [`RowGateShape`].
    fn sigmoid_scale_rows(
        &self,
        x: &mut Self::Buffer,
        gate: &Self::Buffer,
        shape: RowGateShape,
    ) -> Result<()>;
    /// [`Self::sigmoid_scale_rows`] then `x += add` (`[rows, dim]`): the gated MoE shared expert
    /// plus the routed experts' sum. Fused kernels round as the two ops do (the product, then the
    /// sum).
    fn sigmoid_scale_rows_add(
        &self,
        x: &mut Self::Buffer,
        gate: &Self::Buffer,
        add: &Self::Buffer,
        shape: RowGateShape,
    ) -> Result<()> {
        crate::check::row_gate(self.len(x), self.len(gate), &shape)?;
        self.sigmoid_scale_rows(x, gate, shape)?;
        self.add(x, add, shape.rows * shape.dim)
    }
    /// Sigmoid-gated RMS norm: `gate[i] = rms_norm(x)[i] * sigmoid(gate[i])` over `rows * dim`
    /// elements ([`Self::rms_norm`] then [`Self::sigmoid_mul`], one pass where a backend fuses it;
    /// the norm is rounded to f32 before the gate, as the two ops round it).
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_sigmoid_gated(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        gate: &mut Self::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        crate::check::rms_norm(self.len(x), self.len(weight), self.len(gate), rows, dim)?;
        let n = rows * dim;
        let mut y = self.alloc(n)?;
        self.rms_norm(x, weight, &mut y, rows, dim, eps, kind)?;
        self.sigmoid_mul(&mut y, gate, n)?;
        self.copy(&y, 0, gate, 0, n)
    }
    /// [`Self::rms_norm_sigmoid_gated`] over `rows * dim` (`tokens` rows of `rows / tokens * dim`
    /// gated values each), then `y = linear(gate, w, tokens)`. `gate` is scratch after it: a fused
    /// implementation may feed the projection without storing the gated rows. The default runs the
    /// two.
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_sigmoid_gated_linear(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        gate: &mut Self::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
        w: &WeightView<'_, Self::Buffer>,
        y: &mut Self::Buffer,
        tokens: usize,
    ) -> Result<()> {
        self.rms_norm_sigmoid_gated(x, weight, gate, rows, dim, eps, kind)?;
        self.linear(gate, w, y, tokens)
    }
    /// [`Self::sigmoid_mul`] of `x` by `gate` over `tokens` rows of `w.k` values, then
    /// `y = linear(x, w, tokens)`. `x` is scratch after it: a fused implementation may feed the
    /// projection without storing the gated rows. The default runs the two.
    fn sigmoid_mul_linear(
        &self,
        x: &mut Self::Buffer,
        gate: &Self::Buffer,
        w: &WeightView<'_, Self::Buffer>,
        y: &mut Self::Buffer,
        tokens: usize,
    ) -> Result<()> {
        self.sigmoid_mul(x, gate, tokens * w.k)?;
        self.linear(x, w, y, tokens)
    }
    /// Per-head RMS norm and rotation of several column blocks of projections at once (e.g. the
    /// q, k and index-q of one attention layer); see [`NormRopePart`]. The default runs
    /// `split_cols` / `rms_norm` / `rope` / `copy` per part; fused kernels round as they do.
    fn norm_rope(
        &self,
        parts: &mut [NormRopePart<'_, '_, Self::Buffer>],
        shape: NormRopeShape,
    ) -> Result<()> {
        norm_rope_composed(self, parts, shape)
    }
    /// MoE routing on the device (see [`MoeRouteShape`]): `ids[r][j]` (u32 bits in f32 slots) and
    /// `weights[r][j]` for `j < k`, in descending probability. With `counts` (`[experts]`),
    /// `counts[e] += 1` for every selection of expert `e`.
    fn moe_route(
        &self,
        logits: &Self::Buffer,
        ids: &mut Self::Buffer,
        weights: &mut Self::Buffer,
        counts: Option<&mut Self::Buffer>,
        shape: MoeRouteShape,
    ) -> Result<()>;
    /// Slots at the head of `bank`'s pool the backend wants as its staging memory for experts in
    /// system RAM at prefill widths, instead of memory of its own (0: none). Asked once, before
    /// any MoE op runs; the pool starts lent ([`Self::moe_lend_slots`]).
    fn moe_lendable_slots(&self, _bank: &ExpertBank<'_, Self::Buffer>) -> Result<usize> {
        Ok(0)
    }
    /// Hands the slots of [`Self::moe_lendable_slots`] to the backend (`lend`: no map may name
    /// them any more) or takes them back for experts. Stream-ordered with the queued ops.
    fn moe_lend_slots(&self, _lend: bool) -> Result<()> {
        Ok(())
    }
    /// Whether a wide step on this thread's kernels stages experts in the lent slots. False: lending them
    /// would only push experts out.
    fn moe_uses_lent_slots(&self) -> bool {
        true
    }
    /// Says whether every expert of the pool's banks has a slot, until the next call. Returns
    /// whether the backend makes use of it: wide steps then need no staging, so the slots of
    /// [`Self::moe_lendable_slots`] can keep their experts.
    fn moe_bank_whole(&self, _whole: bool) -> Result<bool> {
        Ok(false)
    }
    /// The host's copy of a bank's map, after each write queued to it: entry e is expert e's slot, negative without one.
    /// A hint for copies planned on the host; results never depend on it.
    fn moe_map_written(&self, _map: &Self::Buffer, _slots: &[i32]) {}
    /// f32 slots of `scratch` [`Self::moe_experts`] needs for `rows` rows of `k` experts (at
    /// least 1).
    fn moe_scratch_len(
        &self,
        _bank: &ExpertBank<'_, Self::Buffer>,
        _rows: usize,
        _k: usize,
    ) -> usize {
        1
    }
    /// The routed experts' sum: `y[r] = Σ_j weights[r][j] · down_e(silu(gate_e · x[r]) ·
    /// (up_e · x[r]))` with `e = ids[r][j]` (as [`Self::moe_route`] writes them), for `x`, `y` of
    /// `[rows, hidden]`. Projections round their inputs as [`Self::moe_experts_act`] reports.
    #[allow(clippy::too_many_arguments)]
    fn moe_experts(
        &self,
        x: &Self::Buffer,
        ids: &Self::Buffer,
        weights: &Self::Buffer,
        bank: &ExpertBank<'_, Self::Buffer>,
        y: &mut Self::Buffer,
        scratch: &mut Self::Buffer,
        rows: usize,
        k: usize,
    ) -> Result<()>;
    /// How `moe_experts` rounds the inputs of every expert projection (`x` for gate and up, the
    /// SwiGLU product for down) at `rows` rows: `Exact`, or a rounding `bank.act` permits.
    fn moe_experts_act(&self, _bank: &ExpertBank<'_, Self::Buffer>, _rows: usize) -> ActQuant {
        ActQuant::Exact
    }
    /// Whether [`Self::moe_experts_shared`] serves these operands as one fused op. Callers that get
    /// `false` compose it (`moe_experts`, `linear`, `sigmoid_scale_rows_add`).
    fn serves_moe_experts_shared(
        &self,
        _bank: &ExpertBank<'_, Self::Buffer>,
        _shared: &MoeSharedDown<'_, Self::Buffer>,
        _rows: usize,
        _k: usize,
    ) -> bool {
        false
    }
    /// The routed experts' sum plus a gated shared expert's down projection, as one op:
    /// `y = moe_experts(x) + sigmoid(gate) · (mid · down^T)` (see [`MoeSharedDown`]), rounded as
    /// the composed ops round: `mid` as [`Self::linear_act`] reports for `down`, the gated product,
    /// then the sum. Only for operands [`Self::serves_moe_experts_shared`] accepts.
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_shared(
        &self,
        _x: &Self::Buffer,
        _ids: &Self::Buffer,
        _weights: &Self::Buffer,
        _bank: &ExpertBank<'_, Self::Buffer>,
        _shared: &MoeSharedDown<'_, Self::Buffer>,
        _y: &mut Self::Buffer,
        _scratch: &mut Self::Buffer,
        _rows: usize,
        _k: usize,
    ) -> Result<()> {
        Err(Error::Unsupported("moe_experts_shared".into()))
    }
    /// Whether [`Self::moe_route_experts_shared`] routes inside the fused experts' op (one launch
    /// fewer) for these operands. Callers may call it either way: it composes otherwise.
    fn serves_moe_route_experts_shared(
        &self,
        _bank: &ExpertBank<'_, Self::Buffer>,
        _shared: &MoeSharedDown<'_, Self::Buffer>,
        _route: MoeRouteShape,
    ) -> bool {
        false
    }
    /// Whether [`Self::moe_route_experts_shared`] of `rows` rows with `counts` fills reserved slots
    /// of banks like this one. A map value `v <= -2` reserves slot `-2 - v` for its expert: every op
    /// reads the expert from `records`, as for -1, but the first such call that misses it may copy
    /// it into the slot. `counts` then holds `[4 experts]` slots: the counters, per expert a flag, and per
    /// expert the address ([`Self::device_address`], u64 bits in two slots) of the map entry of
    /// the expert the slot holds now, or 0. After the copy the call sets the flag to 1.0 and that
    /// entry to -1; while the flag is set, later calls read the slot. A call that itself reads the
    /// expert it would replace leaves the reservation alone.
    fn fills_reserved_slots(&self, _bank: &ExpertBank<'_, Self::Buffer>, _rows: usize) -> bool {
        false
    }
    /// [`Self::moe_route`] (with `counts` when given) then [`Self::moe_experts_shared`]: `ids` and `weights`
    /// receive the routes as `moe_route` writes them, bit for bit. Only for operands
    /// [`Self::serves_moe_experts_shared`] accepts at `route.rows`, `route.k`.
    #[allow(clippy::too_many_arguments)]
    fn moe_route_experts_shared(
        &self,
        x: &Self::Buffer,
        logits: &Self::Buffer,
        ids: &mut Self::Buffer,
        weights: &mut Self::Buffer,
        bank: &ExpertBank<'_, Self::Buffer>,
        shared: &MoeSharedDown<'_, Self::Buffer>,
        y: &mut Self::Buffer,
        scratch: &mut Self::Buffer,
        route: MoeRouteShape,
        counts: Option<&mut Self::Buffer>,
    ) -> Result<()> {
        self.moe_route(logits, ids, weights, counts, route)?;
        self.moe_experts_shared(x, ids, weights, bank, shared, y, scratch, route.rows, route.k)
    }
    /// The part of [`Self::moe_route_experts_shared`] that does not read `shared.mid` (routing, the
    /// routed experts' gate and up), so a caller can compute the shared expert's product beside it
    /// ([`Self::graph_branches`]). Returns whether it ran; then
    /// [`Self::moe_route_experts_shared_finish`] with the same operands completes the op, and
    /// nothing may use `scratch` or `y` in between. `false`: nothing was done, call the whole op.
    ///
    /// `live` (`[rows]`): a row at 0 routes nothing (ids `u32::MAX`, weights 0, not counted) and
    /// its `y` is the shared expert's part alone: for rows whose output nobody reads, which would
    /// still cost the read of every expert only they chose.
    #[allow(clippy::too_many_arguments)]
    fn moe_route_experts_shared_begin(
        &self,
        _x: &Self::Buffer,
        _logits: &Self::Buffer,
        _ids: &mut Self::Buffer,
        _weights: &mut Self::Buffer,
        _bank: &ExpertBank<'_, Self::Buffer>,
        _shared: &MoeSharedDown<'_, Self::Buffer>,
        _y: &mut Self::Buffer,
        _scratch: &mut Self::Buffer,
        _route: MoeRouteShape,
        _counts: Option<&mut Self::Buffer>,
        _live: Option<&Self::Buffer>,
    ) -> Result<bool> {
        Ok(false)
    }
    /// The rest of [`Self::moe_route_experts_shared_begin`]: `y` as the whole op writes it.
    #[allow(clippy::too_many_arguments)]
    fn moe_route_experts_shared_finish(
        &self,
        _x: &Self::Buffer,
        _logits: &Self::Buffer,
        _ids: &mut Self::Buffer,
        _weights: &mut Self::Buffer,
        _bank: &ExpertBank<'_, Self::Buffer>,
        _shared: &MoeSharedDown<'_, Self::Buffer>,
        _y: &mut Self::Buffer,
        _scratch: &mut Self::Buffer,
        _route: MoeRouteShape,
    ) -> Result<()> {
        Err(Error::Unsupported("moe_route_experts_shared_finish".into()))
    }
    /// Whether a MoE layer at `rows` rows should form its output as [`Self::linear_row_gate`] of
    /// the shared expert's down projection into `y`, then [`Self::moe_experts_add`] onto it, instead
    /// of `moe_experts` and [`Self::sigmoid_scale_rows_add`]: true only where both are served
    /// natively (the defaults compose them in more passes). `gate` / `up` / `down` are the shared
    /// expert's views.
    #[allow(clippy::too_many_arguments)]
    fn serves_moe_add(
        &self,
        _bank: &ExpertBank<'_, Self::Buffer>,
        _gate: &WeightView<'_, Self::Buffer>,
        _up: &WeightView<'_, Self::Buffer>,
        _down: &WeightView<'_, Self::Buffer>,
        _rows: usize,
        _k: usize,
    ) -> bool {
        false
    }
    /// [`Self::linear`] then [`Self::sigmoid_scale_rows`] of `y`: `y = sigmoid(gate row) · (x ·
    /// w^T)`, the product rounded once more as the two ops round it.
    #[allow(clippy::too_many_arguments)]
    fn linear_row_gate(
        &self,
        x: &Self::Buffer,
        w: &WeightView<'_, Self::Buffer>,
        y: &mut Self::Buffer,
        m: usize,
        gate: &Self::Buffer,
        shape: RowGateShape,
    ) -> Result<()> {
        self.linear(x, w, y, m)?;
        self.sigmoid_scale_rows(y, gate, shape)
    }
    /// `y += moe_experts(x)` (`[rows, hidden]`): [`Self::moe_experts`] into `routed`, then
    /// [`Self::add`]. A fused implementation adds the routed sum into `y` directly; with a fixed
    /// summation order it must equal the default bit for bit (`routed` is then left unspecified).
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_add(
        &self,
        x: &Self::Buffer,
        ids: &Self::Buffer,
        weights: &Self::Buffer,
        bank: &ExpertBank<'_, Self::Buffer>,
        y: &mut Self::Buffer,
        routed: &mut Self::Buffer,
        scratch: &mut Self::Buffer,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        self.moe_experts(x, ids, weights, bank, routed, scratch, rows, k)?;
        self.add(y, routed, rows * bank.hidden())
    }
    /// Whether the bf16 GDN prefill path serves a chunk of `tokens` rows: the qkv and z
    /// projections stored as bf16 ([`Self::linears_bf16`]), the conv + recurrence reading that qkv
    /// and writing its output as bf16 ([`Self::conv1d_silu_gated_delta_net_bf16`]), and the gated
    /// norm + out projection reading both ([`Self::rms_norm_sigmoid_gated_linear_bf16`]). Every
    /// state and accumulation stays f32; only these activations round to bf16 (two per slot of
    /// their buffers), so the outputs differ from the f32 path. Default false.
    fn gdn_bf16(&self, tokens: usize) -> bool {
        let _ = tokens;
        false
    }
    /// [`Self::linears`] with the destinations whose bit is set in `bf16` (bit i: `dsts[i]`)
    /// written as bf16 (RNE of the f32 result, two per slot, `[m, ld]` packed). Only where
    /// [`Self::gdn_bf16`] holds; the default writes nothing.
    fn linears_bf16(
        &self,
        x: &Self::Buffer,
        dsts: &mut [LinearDst<'_, '_, '_, Self::Buffer>],
        bf16: u32,
        m: usize,
    ) -> Result<()> {
        let _ = (x, dsts, bf16, m);
        Err(Error::Unsupported("linears_bf16".into()))
    }
    /// [`Self::conv1d_silu_gated_delta_net`] over bf16 projections `x16` (`[rows, channels]`, two
    /// per slot) into bf16 outputs `out16` (`[rows, v_heads * v_dim]`, two per slot); the conv and
    /// recurrence states stay f32 (the conv state keeps the last raw rows, widened). Only where
    /// [`Self::gdn_bf16`] holds; the default writes nothing.
    #[allow(clippy::too_many_arguments)]
    fn conv1d_silu_gated_delta_net_bf16(
        &self,
        x16: &Self::Buffer,
        conv_weight: &Self::Buffer,
        conv_state: &mut Self::Buffer,
        ab: &Self::Buffer,
        a_log: &Self::Buffer,
        dt_bias: &Self::Buffer,
        state: &mut Self::Buffer,
        out16: &mut Self::Buffer,
        conv: ConvShape,
        gdn: GdnShape,
    ) -> Result<()> {
        let _ = (
            x16,
            conv_weight,
            conv_state,
            ab,
            a_log,
            dt_bias,
            state,
            out16,
            conv,
            gdn,
        );
        Err(Error::Unsupported(
            "conv1d_silu_gated_delta_net_bf16".into(),
        ))
    }
    /// [`Self::rms_norm_sigmoid_gated_linear`] with `x16` and `gate16` bf16 (two per slot);
    /// `gate16` is left as it was. Only where [`Self::gdn_bf16`] holds; the default writes nothing.
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_sigmoid_gated_linear_bf16(
        &self,
        x16: &Self::Buffer,
        weight: &Self::Buffer,
        gate16: &Self::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
        w: &WeightView<'_, Self::Buffer>,
        y: &mut Self::Buffer,
        tokens: usize,
    ) -> Result<()> {
        let _ = (x16, weight, gate16, rows, dim, eps, kind, w, y, tokens);
        Err(Error::Unsupported(
            "rms_norm_sigmoid_gated_linear_bf16".into(),
        ))
    }
    /// QSA pooled keys of completed blocks; see [`QsaPoolShape`] (cache addressing, positions).
    /// `weight` is `[dim]`; `positions`, when given, is `[axes, blocks]` (i32 bits). `raw: None`
    /// reads the raw rows from `pooled` itself, which then holds each pooled key on its block's
    /// last raw row ([`crate::check::qsa_pool_in_place`]): Qwen4's index cache keeps both in one
    /// buffer, as raw keys are only needed until their block is pooled.
    fn qsa_pool(
        &self,
        raw: Option<&Self::Buffer>,
        weight: &Self::Buffer,
        positions: Option<&Self::Buffer>,
        pooled: &mut Self::Buffer,
        shape: QsaPoolShape,
    ) -> Result<()>;
    /// Writes f32 rows into a strided bf16 cache (RNE); see [`StoreRowsShape`]. Used for the QSA
    /// raw index keys of a paged cache.
    fn store_rows_bf16(
        &self,
        src: &Self::Buffer,
        dst: &mut Self::Buffer,
        shape: StoreRowsShape,
    ) -> Result<()>;
    /// Qwen4 PLE n-gram lookup; see [`PleEmbedShape`]. `table` holds the shards' bytes (usually
    /// [`Self::alloc_host`] memory the device reads directly), `lut` is `[shards, 127, 16]` f32
    /// ([`crate::format::nf4_lut`] of each shard's divisor), `ctl` is [`ple_hash_ctl`]. `ids`
    /// holds `tokens` u32 ids (bits in f32 slots) from slot `ids_offset`; `hist_in` the two ids
    /// before them, oldest first (`eos`: none). `hist_out` (not `hist_in`) receives the last two
    /// ids of `hist_in ++ ids`. `out` is `[tokens, 2·heads_per_ngram·row_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn ple_embed(
        &self,
        table: &Self::Buffer,
        lut: &Self::Buffer,
        ctl: &Self::Buffer,
        ids: &Self::Buffer,
        ids_offset: usize,
        hist_in: &Self::Buffer,
        hist_out: &mut Self::Buffer,
        out: &mut Self::Buffer,
        shape: PleEmbedShape,
    ) -> Result<()>;
    /// [`Self::ple_embed`] that may run concurrently with the work queued after it, until
    /// [`Self::ple_join`]: until then the caller neither reads `out` / `hist_out` nor changes the
    /// inputs, and no other op touches them. The default runs it in order.
    #[allow(clippy::too_many_arguments)]
    fn ple_embed_ahead(
        &self,
        table: &Self::Buffer,
        lut: &Self::Buffer,
        ctl: &Self::Buffer,
        ids: &Self::Buffer,
        ids_offset: usize,
        hist_in: &Self::Buffer,
        hist_out: &mut Self::Buffer,
        out: &mut Self::Buffer,
        shape: PleEmbedShape,
    ) -> Result<()> {
        self.ple_embed(
            table, lut, ctl, ids, ids_offset, hist_in, hist_out, out, shape,
        )
    }
    /// Orders the work queued after this call after a pending [`Self::ple_embed_ahead`] (nothing
    /// when none is pending).
    fn ple_join(&self) -> Result<()> {
        Ok(())
    }
    /// QSA selection; see [`QsaSelectShape`]. `q` is `[tokens, heads, dim]`, `pooled` holds at
    /// least the complete blocks of the last query, `sel` is `[tokens, sel_len]` and `scratch`
    /// at least `tokens * complete_blocks(tokens - 1)` slots.
    fn qsa_select(
        &self,
        q: &Self::Buffer,
        pooled: &Self::Buffer,
        sel: &mut Self::Buffer,
        scratch: &mut Self::Buffer,
        shape: QsaSelectShape,
    ) -> Result<()>;
    /// [`Self::qsa_select`] of scoring windows: the `shape.tokens` queries are `tokens / wlen`
    /// windows of `wlen`, each at logical positions `pos0 ..` after the same prefix, as if it were
    /// the only one. Window `w`'s own rows sit `w * wshift` rows (a whole number of blocks, at
    /// least `wlen`) past their logical positions, its pooled blocks `w * wshift / ratio` blocks
    /// past theirs; positions before `pos0` are shared. The selected positions are physical.
    /// `scratch` holds at least `tokens * ((pos0 + wlen) / ratio)` slots. Eager only; backends
    /// without it say Unsupported and callers attend one window at a time.
    #[allow(clippy::too_many_arguments)]
    fn qsa_select_windows(
        &self,
        q: &Self::Buffer,
        pooled: &Self::Buffer,
        sel: &mut Self::Buffer,
        scratch: &mut Self::Buffer,
        shape: QsaSelectShape,
        wlen: usize,
        wshift: usize,
    ) -> Result<()> {
        let _ = (q, pooled, sel, scratch, shape, wlen, wshift);
        Err(Error::Unsupported("qsa_select_windows".into()))
    }
    /// [`Self::attention`] in which token `t` attends only to the cache positions listed in
    /// `sel[t·sel_len ..][.. sel_len]` (i32 bits; negative entries are skipped), each below
    /// `pos0 + t + 1`. Rounds its operands as [`Self::attention_sparse_precision`] reports for
    /// `shape`.
    #[allow(clippy::too_many_arguments)]
    fn attention_sparse(
        &self,
        q: &Self::Buffer,
        k: &Self::Buffer,
        v: &Self::Buffer,
        sel: &Self::Buffer,
        sel_len: usize,
        out: &mut Self::Buffer,
        shape: AttnShape,
    ) -> Result<()>;
    /// [`Self::attention_sparse`] for a prompt's consecutive rows, whose selections name rows of the whole cache. The
    /// shared kernels may sum the keys in another order than there, chosen by a row's position alone.
    #[allow(clippy::too_many_arguments)]
    fn attention_selected(
        &self,
        q: &Self::Buffer,
        k: &Self::Buffer,
        v: &Self::Buffer,
        sel: &Self::Buffer,
        sel_len: usize,
        out: &mut Self::Buffer,
        shape: AttnShape,
    ) -> Result<()> {
        self.attention_sparse(q, k, v, sel, sel_len, out, shape)
    }
    /// Copies the rows a QSA selection names into a compact K/V pair and rewrites the selection to
    /// index it; see [`KvGatherShape`]. `k_far` / `v_far` hold rows `0 .. split` (usually
    /// [`Self::alloc_host`] memory the device reads directly), `k` / `v` the rest at their cache
    /// rows. [`Self::attention_sparse`] over `k_out`, `v_out` and `sel_out` (with `pos0 + tokens =
    /// out_rows`) then equals it over the caches and `sel`. Backends without it say Unsupported.
    #[allow(clippy::too_many_arguments)]
    fn kv_gather(
        &self,
        k: &Self::Buffer,
        v: &Self::Buffer,
        k_far: &Self::Buffer,
        v_far: &Self::Buffer,
        sel: &Self::Buffer,
        k_out: &mut Self::Buffer,
        v_out: &mut Self::Buffer,
        sel_out: &mut Self::Buffer,
        shape: KvGatherShape,
    ) -> Result<()> {
        let _ = (k, v, k_far, v_far, sel, k_out, v_out, sel_out, shape);
        Err(Error::Unsupported("kv_gather".into()))
    }
    /// DFlash2 dynamic grouped convolution; see [`DynConvShape`]. `out` must not alias `x`.
    fn dyn_conv(
        &self,
        x: &Self::Buffer,
        base: &Self::Buffer,
        delta: &Self::Buffer,
        out: &mut Self::Buffer,
        shape: DynConvShape,
    ) -> Result<()>;
    /// Writes `[tokens, heads, head_dim]` into `out`; see [`BlockAttnShape`].
    #[allow(clippy::too_many_arguments)]
    fn attention_block(
        &self,
        q: &Self::Buffer,
        k_ctx: &Self::Buffer,
        v_ctx: &Self::Buffer,
        k_blk: &Self::Buffer,
        v_blk: &Self::Buffer,
        out: &mut Self::Buffer,
        shape: BlockAttnShape,
    ) -> Result<()>;
    /// Whether [`Self::attention_block_sessions`] serves blocks of this shape.
    fn serves_attention_block_sessions(&self, _shape: BlockAttnShape) -> bool {
        false
    }
    /// [`Self::attention_block`] of several sequences' blocks in one op: block `i` of `q`, `k_blk`,
    /// `v_blk` and `out` (each `shape.tokens` rows) attends over `windows[i]`, whose `pos0` and
    /// `ctx_lo` replace `shape`'s. Only where [`Self::serves_attention_block_sessions`].
    fn attention_block_sessions(
        &self,
        _q: &Self::Buffer,
        _windows: &[BlockWindow<'_, Self::Buffer>],
        _k_blk: &Self::Buffer,
        _v_blk: &Self::Buffer,
        _out: &mut Self::Buffer,
        _shape: BlockAttnShape,
    ) -> Result<()> {
        Err(Error::Unsupported("attention_block_sessions".into()))
    }
    /// One of the DSpine2 drafter's fused pieces; see [`crate::dspine2::Dsp2Op`]. Device backends
    /// only.
    fn dspine2(&self, op: crate::dspine2::Dsp2Op<'_, Self::Buffer>) -> Result<()> {
        let _ = op;
        Err(Error::Unsupported("dspine2".into()))
    }
    /// One of the FlexGlue matcher's pieces; see [`crate::flexglue::FlexOp`]. Device backends only.
    fn flexglue(&self, op: crate::flexglue::FlexOp<'_, Self::Buffer>) -> Result<()> {
        let _ = op;
        Err(Error::Unsupported("flexglue".into()))
    }
    /// DSpine's gated message from each row's predecessor; see [`PrevGateShape`].
    fn prev_gate(
        &self,
        packed: &Self::Buffer,
        bias: &Self::Buffer,
        out: &mut Self::Buffer,
        shape: PrevGateShape,
    ) -> Result<()>;
    /// DSpine's RMS-scaled residual write; see [`RmsResidualShape`].
    fn rms_residual_add(
        &self,
        x: &mut Self::Buffer,
        delta: &Self::Buffer,
        rms: &mut Self::Buffer,
        shape: RmsResidualShape,
    ) -> Result<()>;
}

/// Host reference for [`Backend::top_k`] on one row: the `k` largest of `row`, descending, ties to
/// the lower index, NaN below every number and reported as -inf.
/// The gate and up views as one view of adjacent rows of one parent, with the gate and up column
/// offsets of its output, when they are.
pub fn swiglu_pair<'a, Buf>(
    gate: &WeightView<'a, Buf>,
    up: &WeightView<'a, Buf>,
) -> Option<(WeightView<'a, Buf>, usize, usize)> {
    let w = gate.rows;
    let same = std::ptr::eq(gate.buf, up.buf)
        && gate.format == up.format
        && gate.parent_rows == up.parent_rows
        && gate.k == up.k
        && up.rows == w;
    let act = gate.act.meet(up.act);
    if same && up.row_begin == gate.row_begin + w {
        Some((
            WeightView {
                rows: 2 * w,
                act,
                ..*gate
            },
            0,
            w,
        ))
    } else if same && gate.row_begin == up.row_begin + w {
        Some((
            WeightView {
                rows: 2 * w,
                act,
                ..*up
            },
            w,
            0,
        ))
    } else {
        None
    }
}

/// Whether a part covers its whole destination (`linear` writes it directly).
pub fn linear_part_whole<Buf>(part: &LinearPart<'_, Buf>, ld: usize) -> bool {
    part.col == 0 && part.w.rows == ld
}

/// [`Backend::norm_rope`] from `copy` / `split_cols`, `rms_norm` and `rope`, part by part.
pub fn norm_rope_composed<B: Backend + ?Sized>(
    b: &B,
    parts: &mut [NormRopePart<'_, '_, B::Buffer>],
    shape: NormRopeShape,
) -> Result<()> {
    for p in parts.iter() {
        crate::check::norm_rope_part(
            b.len(p.x),
            p.norm.map(|(w, _)| b.len(w)),
            b.len(p.y),
            p,
            &shape,
        )?;
    }
    let t = shape.tokens;
    for p in parts.iter_mut() {
        let w = p.heads * p.head_dim;
        let n = t * w;
        let mut a = b.alloc(n)?;
        if p.x_col == 0 && p.x_ld == w {
            b.copy(p.x, 0, &mut a, 0, n)?;
        } else {
            b.split_cols(p.x, t, p.x_ld, &mut [(&mut a, p.x_col, w)])?;
        }
        if let Some((weight, kind)) = p.norm {
            let mut normed = b.alloc(n)?;
            b.rms_norm(
                &a,
                weight,
                &mut normed,
                t * p.heads,
                p.head_dim,
                shape.eps,
                kind,
            )?;
            a = normed;
        }
        if p.rope {
            b.rope(&mut a, shape.rope(p.heads, p.head_dim))?;
        }
        b.copy(&a, 0, p.y, p.y_offset, n)?;
    }
    Ok(())
}

/// [`Backend::linears`] from `linear` and `copy2d`.
pub fn linears_composed<B: Backend + ?Sized>(
    b: &B,
    x: &B::Buffer,
    dsts: &mut [LinearDst<'_, '_, '_, B::Buffer>],
    scratch: &mut B::Buffer,
    m: usize,
) -> Result<()> {
    for d in dsts.iter_mut() {
        for p in d.parts {
            if p.col + p.w.rows > d.ld {
                return Err(Error::Shape(format!(
                    "linears: columns {}..{} past the destination's {}",
                    p.col,
                    p.col + p.w.rows,
                    d.ld
                )));
            }
            if linear_part_whole(p, d.ld) {
                b.linear(x, &p.w, d.y, m)?;
                continue;
            }
            b.linear(x, &p.w, scratch, m)?;
            b.copy2d(
                scratch,
                d.y,
                Copy2dShape {
                    rows: m,
                    cols: p.w.rows,
                    src_offset: 0,
                    src_stride: p.w.rows,
                    dst_offset: p.col,
                    dst_stride: d.ld,
                },
            )?;
        }
    }
    Ok(())
}

/// [`Backend::linear_swiglu`] from `linear` and `swiglu` / `silu_mul`.
#[allow(clippy::too_many_arguments)]
pub fn linear_swiglu_composed<B: Backend + ?Sized>(
    b: &B,
    x: &B::Buffer,
    gate: &WeightView<'_, B::Buffer>,
    up: &WeightView<'_, B::Buffer>,
    out: &mut B::Buffer,
    m: usize,
    scratch: &mut B::Buffer,
) -> Result<()> {
    let w = gate.rows;
    if up.rows != w || up.k != gate.k {
        return Err(Error::Shape(format!(
            "linear_swiglu: gate [{w},{}] and up [{},{}] differ",
            gate.k, up.rows, up.k
        )));
    }
    match swiglu_pair(gate, up) {
        Some((both, g, u)) => {
            b.linear(x, &both, scratch, m)?;
            b.swiglu(scratch, m, 2 * w, g, u, w, out)
        }
        None => {
            b.linear(x, gate, out, m)?;
            b.linear(x, up, scratch, m)?;
            b.silu_mul(out, scratch, m * w)
        }
    }
}

pub fn top_k_row(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let key = |v: f32| if v.is_nan() { f32::NEG_INFINITY } else { v };
    let mut idx: Vec<u32> = (0..row.len() as u32).collect();
    let k = k.min(row.len());
    let better = |a: &u32, b: &u32| {
        key(row[*b as usize])
            .total_cmp(&key(row[*a as usize]))
            .then(a.cmp(b))
    };
    if k < idx.len() {
        idx.select_nth_unstable_by(k, better);
        idx.truncate(k);
    }
    idx.sort_unstable_by(better);
    idx.into_iter().map(|i| (i, key(row[i as usize]))).collect()
}

/// [`Backend::log_softmax_gather`] of one row (the values up to `limit`), accumulated in f64.
pub fn log_softmax_gather_row(row: &[f32], ids: &[u32]) -> Vec<f32> {
    let key = |v: f32| {
        if v.is_nan() {
            f64::NEG_INFINITY
        } else {
            v as f64
        }
    };
    let peak = row
        .iter()
        .map(|&v| key(v))
        .fold(f64::NEG_INFINITY, f64::max);
    if !peak.is_finite() {
        return vec![f32::NEG_INFINITY; ids.len()];
    }
    let log_z = peak + row.iter().map(|&v| (key(v) - peak).exp()).sum::<f64>().ln();
    ids.iter()
        .map(|&id| match row.get(id as usize) {
            Some(&v) => (key(v) - log_z) as f32,
            None => f32::NEG_INFINITY,
        })
        .collect()
}

#[cfg(test)]
mod ple_tests {
    use super::{ple_ctl_word, ple_hash_ctl, ple_head_index};

    #[test]
    fn ple_head_index_is_the_signed_positive_remainder() {
        assert_eq!(ple_head_index(17, 5), 2);
        // u = -3 as i64: pmod(-3, 5) = 2, where the unsigned (2^64 - 3) % 5 would be 3.
        assert_eq!(ple_head_index(3u64.wrapping_neg(), 5), 2);
        assert_eq!(ple_head_index(10u64.wrapping_neg(), 5), 0);
        assert_eq!(ple_head_index(1 << 63, 7), 7 - (1u64 << 63) % 7);
        assert_eq!(ple_head_index(u64::MAX, 1), 0);
        assert_eq!(ple_head_index(123, 0), 0);
    }

    #[test]
    fn ple_ctl_round_trips_u64_words() {
        let ctl = ple_hash_ctl([u64::MAX, 1 << 40, 3], &[5, 6], &[7, 1 << 33]);
        assert_eq!(ctl.len(), (3 + 2 * 2) * 2);
        let words: Vec<u64> = (0..7).map(|i| ple_ctl_word(&ctl, i)).collect();
        assert_eq!(words, [u64::MAX, 1 << 40, 3, 5, 6, 7, 1 << 33]);
    }
}

#[cfg(test)]
mod graph_kv_tests {
    use super::{graph_kv_index, graph_kv_keys, GRAPH_KV_BUCKET};

    #[test]
    fn buckets_cover_the_length_and_grow_coarser() {
        let mut last = 0;
        for kv in 1..=262_144usize {
            let keys = graph_kv_keys(kv);
            assert!(keys >= kv, "{kv} -> {keys}");
            assert_eq!(keys % GRAPH_KV_BUCKET, 0, "{kv} -> {keys}");
            assert!(keys >= last, "not monotone at {kv}");
            last = keys;
            assert!(keys.is_power_of_two(), "{kv} -> {keys}");
            assert!(keys < 2 * kv.max(GRAPH_KV_BUCKET / 2) + 1, "{kv} -> {keys}");
            assert_eq!(graph_kv_index(kv) as usize * GRAPH_KV_BUCKET, keys);
        }
        // Long prompts a few hundred keys apart share one recording.
        assert_eq!(graph_kv_keys(123_934), graph_kv_keys(124_839));
        let distinct = |lo: usize, hi: usize| {
            let mut v: Vec<usize> = (lo..hi).map(graph_kv_keys).collect();
            v.dedup();
            v.len()
        };
        assert_eq!(distinct(65_537, 131_073), 1);
        // A CUA session growing from 16K to 27K keys records once.
        assert_eq!(distinct(16_385, 27_000), 1);
    }
}
