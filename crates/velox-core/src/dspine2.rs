//! The DSpine2 drafter's fused pieces ([`crate::Backend::dspine2`]): the work between its
//! projections, which run through `linear`. Token ids and cache positions travel as i32 / u32
//! bits in f32 slots. Values the host changes between replays of a recorded step are read from a
//! device `meta` buffer: `meta[0]` the anchor's rotary position, `meta[1]` its cache position
//! (the context length), `meta[2]` valid boundary rows (0..=3), `meta[3]` 1 when the target
//! attended densely (bits of i32).

use crate::backend::WeightView;
use crate::kv::KvFormat;

/// Values [`Dsp2Op::TailWalk`]'s `scratch` holds: its intermediate vectors and a grid barrier
/// (whose first two slots must be zero before the first use).
pub const TAIL_WALK_SCRATCH: usize = 12 * 1024;

/// A strided row source: row `r` starts at `buf[r * ld + off]`.
pub struct Rows<'a, Buf> {
    pub buf: &'a Buf,
    pub ld: usize,
    pub off: usize,
}

pub enum Dsp2Op<'a, Buf> {
    /// DFlash2's two-tap convolution with per-row kernels (`group` 16):
    /// `out[s][d] = (base[b0 + d] + k[s][off0 + d/16]) x[s][d]
    ///             + (s > 0) (base[b1 + d] + k[s][off1 + d/16]) x[s-1][d]`.
    Conv2 {
        x: Rows<'a, Buf>,
        k: &'a Buf,
        k_ld: usize,
        off0: usize,
        off1: usize,
        base: &'a Buf,
        b0: usize,
        b1: usize,
        out: &'a mut Buf,
        rows: usize,
        dim: usize,
    },
    /// Per head of `hd`: RMS norm with `w`, NeoX rotary on dims `..rot` at position
    /// `meta[0] + row`, times `scale[head]` when given; `out` is `[rows, heads, hd]`. Head `h` of
    /// row `r` is read at `x[r * ld + off + h * stride ..]`.
    HeadPrep {
        x: Rows<'a, Buf>,
        stride: usize,
        w: &'a Buf,
        scale: Option<&'a Buf>,
        out: &'a mut Buf,
        rows: usize,
        heads: usize,
        hd: usize,
        rot: usize,
        theta: f32,
        eps: f32,
        meta: &'a Buf,
    },
    /// The positions the QSA reader attends to (`len` slots, -1 padded) for each of `rows` rows:
    /// dense `[0, a)`, else the selection's entries below `a - local`, then `[a - local, a)`.
    BuildSel {
        sel: &'a Buf,
        sel_len: usize,
        meta: &'a Buf,
        out: &'a mut Buf,
        len: usize,
        rows: usize,
        local: usize,
    },
    /// Attention of `q` (`[rows, heads, hd]`, unscaled) over the cache positions `sel`
    /// (`[sel_len]`, shared by every row): the normalized output and the log-sum-exp of the scaled scores
    /// (-1e30 when none is visible). `part` holds `rows * heads * splits * (hd + 2)` values.
    Prefix {
        q: &'a Buf,
        k: &'a Buf,
        v: &'a Buf,
        sel: &'a Buf,
        sel_len: usize,
        out: &'a mut Buf,
        lse: &'a mut Buf,
        part: &'a mut Buf,
        splits: usize,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        hd: usize,
        kv: KvFormat,
    },
    /// The QSA reader's output: in-block causal attention (`q`, `kn` `[rows, kv_heads, hd]`, `v`
    /// rows) merged with the prefix (`o_pre`, `lse_pre`) and the sink, times `sigmoid(gate)`
    /// (gate of head `h` at `gate[r * ld + off + h * gate_stride ..]`). Writes `ao`
    /// `[rows, heads * hd]`.
    QsaCombine {
        q: &'a Buf,
        kn: &'a Buf,
        v: Rows<'a, Buf>,
        gate: Rows<'a, Buf>,
        gate_stride: usize,
        o_pre: &'a Buf,
        lse_pre: &'a Buf,
        sink: &'a Buf,
        ao: &'a mut Buf,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        hd: usize,
        scale: f32,
    },
    /// Width-4 causal convolution over `[3 boundary rows; rows]` (the first `3 - meta[2]` boundary
    /// rows read as zero), SiLU, then L2 norm per `group` channels when `l2`. `w` is
    /// `[channels, 4]` (tap 3 the current row); `out` is `[rows, channels]`.
    GdnConv {
        cur: Rows<'a, Buf>,
        bnd: Rows<'a, Buf>,
        w: &'a Buf,
        meta: &'a Buf,
        out: &'a mut Buf,
        rows: usize,
        channels: usize,
        group: usize,
        l2: bool,
    },
    /// A read of a GDN state `[vheads, 128 (v), 128 (k)]`: per row `o = S q * scale`; with `ab`
    /// (`[rows, 2 vheads]`, a | b) the state is first advanced on a private copy by the gated
    /// delta rule with `k`, `v` (`g = a_neg softplus(a + dt_bias)`, `beta = sigmoid(b)`).
    GdnRead {
        state: &'a Buf,
        q: &'a Buf,
        k: Option<&'a Buf>,
        v: Option<&'a Buf>,
        ab: Option<&'a Buf>,
        a_neg: Option<&'a Buf>,
        dt_bias: Option<&'a Buf>,
        out: &'a mut Buf,
        rows: usize,
        vheads: usize,
        kheads: usize,
        scale: f32,
    },
    /// `out[r][ooff + c] = x[r][c] * rsqrt(mean(x[r]²) + eps) * w[c]` for `dim` columns.
    RmsRows {
        x: Rows<'a, Buf>,
        w: &'a Buf,
        out: &'a mut Buf,
        out_ld: usize,
        out_off: usize,
        rows: usize,
        dim: usize,
        eps: f32,
    },
    /// `out[r][off + i] = table[ids[r][i]] · x[r]`, `masked` where the id is negative.
    GatherDot {
        table: WeightView<'a, Buf>,
        ids: Rows<'a, Buf>,
        x: Rows<'a, Buf>,
        out: &'a mut Buf,
        out_ld: usize,
        out_off: usize,
        rows: usize,
        n: usize,
        masked: f32,
    },
    /// Per row the top 8 of each 1024-wide vocabulary tile, then the best `k` of those, as id
    /// bits in `cand` (`[rows, k]`); `tv`, `ti` hold `rows * tiles * 8` each.
    CandTopk {
        logits: &'a Buf,
        rows: usize,
        vocab: usize,
        tv: &'a mut Buf,
        ti: &'a mut Buf,
        cand: &'a mut Buf,
        k: usize,
    },
    /// `out[l] = rms(base + Σ_j probs[l][j] taps[j]) w`, a buffer per row.
    ContextRows {
        taps: &'a Buf,
        probs: &'a Buf,
        base: &'a Buf,
        w: &'a Buf,
        out: &'a mut [Buf; 5],
        in_rows: usize,
        dim: usize,
        eps: f32,
    },
    /// The block's first rows: `h[0] = e + delta + add`,
    /// `h[1 + j] = rms(e) (embed[j] + tail[j * tail_ld + j * cols ..]) + add` for `j < slots`, then
    /// `out = rms(h) w`.
    EntryRows {
        e: &'a Buf,
        delta: &'a Buf,
        embed: &'a Buf,
        tail: &'a Buf,
        tail_ld: usize,
        add: &'a Buf,
        w: &'a Buf,
        h: &'a mut Buf,
        out: &'a mut Buf,
        slots: usize,
        cols: usize,
        eps: f32,
    },
    /// Per head of `hd`: `out = rms(x) w sigmoid(gate)`; `x`, `out` `[rows, heads * hd]`.
    HeadGate {
        x: &'a Buf,
        w: &'a Buf,
        gate: Rows<'a, Buf>,
        out: &'a mut Buf,
        rows: usize,
        heads: usize,
        hd: usize,
        eps: f32,
    },
    /// `out[off] = cand[cand_off + argmax(scores[..n])]` (id bits); with `p_off`, also
    /// `out[p_off]` = the pick's softmax probability over `scores[..n]` (its confidence).
    ArgmaxId {
        scores: &'a Buf,
        cand: &'a Buf,
        cand_off: usize,
        n: usize,
        out: &'a mut Buf,
        out_off: usize,
        p_off: Option<usize>,
    },
    /// A sublayer's end in one pass. With `y = x + Σ x_add`: `h += conv2(y)` (the convolution of
    /// [`Dsp2Op::Conv2`]), plus the row `add` when given, then `out = rms(h) w` and, with `second`
    /// = `(w2, out2, n)`, `out2 = rms(h) w2` for the first `n` rows. All `[rows, dim]`.
    ConvResidual {
        x: &'a Buf,
        x_add: [Option<&'a Buf>; 2],
        k: &'a Buf,
        k_ld: usize,
        off0: usize,
        off1: usize,
        base: &'a Buf,
        b0: usize,
        b1: usize,
        h: &'a mut Buf,
        add: Option<&'a Buf>,
        w: &'a Buf,
        out: &'a mut Buf,
        second: Option<(&'a Buf, &'a mut Buf, usize)>,
        rows: usize,
        dim: usize,
        eps: f32,
    },
    /// The bridge's soft tokens: `out[0] = rms(first) w`, and for `r` in `1..rows`
    /// `out[r] = rms(e) w` with `e = Σ p_i table[i]` over the 16 largest of row `r - 1` of `logits`
    /// (`[rows - 1, n]`, ties to the lower index), `p = softmax(beta logits)` over those 16.
    /// `table` is a bf16 `[n, dim]` matrix, two values a slot.
    SoftTokens {
        logits: &'a Buf,
        n: usize,
        beta: f32,
        table: &'a Buf,
        first: &'a Buf,
        w: &'a Buf,
        out: &'a mut Buf,
        rows: usize,
        dim: usize,
        eps: f32,
    },
    /// The bridge's causal attention (8 heads of 64, ALiBi) of `q` (`[rows, 512]`) over the rows
    /// so far of `kv` (`[rows, 1024]`, k | v): `u` is `[rows, 512]`.
    Spine {
        q: &'a Buf,
        kv: &'a Buf,
        u: &'a mut Buf,
        rows: usize,
    },
    /// `h[r] += rms(h[r]) * scale * delta[r]`, then `out = rms(h) w`.
    WriteNorm {
        h: &'a mut Buf,
        delta: &'a Buf,
        scale: f32,
        w: &'a Buf,
        out: &'a mut Buf,
        rows: usize,
        cols: usize,
        eps: f32,
    },
    /// The tail step's input from its hidden row and token `meta[tok]` (id bits) in one pass:
    /// `out[..dim] = rms(hn) w_h`, `out[dim..2 dim] = rms(embed[t]) w_embed`.
    TailPrep {
        embed: WeightView<'a, Buf>,
        meta: &'a Buf,
        tok: usize,
        hn: Rows<'a, Buf>,
        w_h: &'a Buf,
        w_embed: &'a Buf,
        out: &'a mut Buf,
        dim: usize,
        eps: f32,
    },
    /// The whole tail walk in one op (a backend may run it as one launch; the portable backend
    /// answers `Unsupported` and the model runs the per-step ops). For step `st` in `0..steps`,
    /// with `t` the token in `meta[tok + st]` (id bits) and `x[st]` row `st` of `x`:
    ///
    /// - `act = swiglu(gate_up [rms(hn[st]) w_h, rms(embed[t]) w_embed])` (gate rows first);
    /// - `meta[tok + st + 1]` = the candidate (`cand[st]`, `n_cand` ids) whose head row scores
    ///   highest against `hn[st] + down act`, `meta[conf + st]` its probability over the
    ///   candidates (as [`Dsp2Op::GatherDot`] then [`Dsp2Op::ArgmaxId`]).
    ///
    /// `meta[tok - 1]` is a stop threshold: once the product of the confidences so far is below it,
    /// the op may leave the steps after that one undone (their `meta` slots untouched); 0 walks all.
    ///
    /// `scratch` holds [`TAIL_WALK_SCRATCH`] values the op may use.
    TailWalk {
        embed: WeightView<'a, Buf>,
        head: WeightView<'a, Buf>,
        meta: &'a mut Buf,
        tok: usize,
        conf: usize,
        hn: &'a Buf,
        cand: &'a Buf,
        n_cand: usize,
        w_h: &'a Buf,
        w_embed: &'a Buf,
        gate_up: WeightView<'a, Buf>,
        down: WeightView<'a, Buf>,
        scratch: &'a mut Buf,
        steps: usize,
        dim: usize,
        eps: f32,
    },
}
