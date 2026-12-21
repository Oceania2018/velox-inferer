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
pub const TAIL_WALK_SCRATCH: usize = 24 * 1024;

/// A strided row source: row `r` starts at `buf[r * ld + off]`.
pub struct Rows<'a, Buf> {
    pub buf: &'a Buf,
    pub ld: usize,
    pub off: usize,
}

/// Elementwise ops of [`Dsp2Op::Ew`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ew {
    /// `x = silu(x + y + bias[i % cols])`.
    SiluAdd,
    /// `x += y * (bias[i % cols] + 0.5 tanh(z))`.
    GateMix,
    /// `x[i] += alpha y[off + i]`.
    Axpy,
    /// `x[i] += y[off + i % cols]`: one row added to every row.
    AddRow,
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
    /// (`[rows, sel_len]`): the normalized output and the log-sum-exp of the scaled scores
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
    /// `[rows, heads * hd]` and `stats` `[rows, 2 * heads]`.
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
        stats: &'a mut Buf,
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
    Ew {
        op: Ew,
        x: &'a mut Buf,
        y: &'a Buf,
        z: Option<&'a Buf>,
        bias: Option<&'a Buf>,
        alpha: f32,
        n: usize,
        cols: usize,
        off: usize,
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
    /// `h[r] += rms(h[r]) * scale * delta[r] (+ add)`.
    RmsWrite {
        h: &'a mut Buf,
        delta: &'a Buf,
        scale: f32,
        add: Option<&'a Buf>,
        rows: usize,
        cols: usize,
    },
    /// `h[1 + j] = rms(e) * (embed[j] + tail[j * tail_ld + j * cols ..])` for `j < slots`.
    SlotInit {
        e: &'a Buf,
        embed: &'a Buf,
        tail: &'a Buf,
        tail_ld: usize,
        h: &'a mut Buf,
        slots: usize,
        cols: usize,
    },
    /// `out[l] = base + Σ_j probs[l][j] taps[j]`.
    MixRows {
        taps: &'a Buf,
        probs: &'a Buf,
        base: &'a Buf,
        out: &'a mut Buf,
        out_rows: usize,
        in_rows: usize,
        cols: usize,
    },
    /// Per row the two best of `clusters` logits; writes their `2 cap` token ids from `table`
    /// (f32 ids, negative: masked) as i32 bits to `out[r * out_ld + out_off ..]`.
    Top2 {
        logits: &'a Buf,
        rows: usize,
        clusters: usize,
        table: &'a Buf,
        cap: usize,
        out: &'a mut Buf,
        out_ld: usize,
        out_off: usize,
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
    /// `x[r] = softmax(beta x[r])` in place.
    Softmax {
        x: &'a mut Buf,
        rows: usize,
        cols: usize,
        beta: f32,
    },
    /// `out[r] += Σ_i p[r][i] table[ids[r][i]]` (negative ids skipped, and terms with `p <= min_p`).
    GatherAxpy {
        table: WeightView<'a, Buf>,
        ids: Rows<'a, Buf>,
        p: Rows<'a, Buf>,
        out: &'a mut Buf,
        rows: usize,
        n: usize,
        min_p: f32,
    },
    /// The bridge's causal message attention and gates over `rows` rows; see the kernel.
    Spine {
        hn: &'a Buf,
        en: &'a Buf,
        gate_bias: &'a Buf,
        rec_g: Option<&'a Buf>,
        u: &'a mut Buf,
        u_mod: &'a mut Buf,
        steer_in: &'a mut Buf,
        rows: usize,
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
    /// The tail corrector's attention of step `step` over steps `0..=step` (`kb`, `vb`:
    /// `[steps, heads * 128]`). `qkv` holds this step's q | k | v; its k and v are first stored
    /// as row `step` of `kb` / `vb`.
    TailAttn {
        q: &'a Buf,
        kb: &'a mut Buf,
        vb: &'a mut Buf,
        out: &'a mut Buf,
        step: usize,
        heads: usize,
    },
    /// The tail step's inputs from token `meta[tok]` (id bits) in one pass:
    /// `tcat[dim..2dim] = rms(embed[t]) w_embed`, `tcat[2dim..3dim] = rms(head[t]) w_lm`,
    /// `innov[..dim] = rms(embed[t] - e_in) w_innov`, `innov[dim..dim + spine] = rms(u) w_spine`.
    TailPrep {
        embed: WeightView<'a, Buf>,
        head: WeightView<'a, Buf>,
        meta: &'a Buf,
        tok: usize,
        e_in: Rows<'a, Buf>,
        u: Rows<'a, Buf>,
        w_embed: &'a Buf,
        w_lm: &'a Buf,
        w_innov: &'a Buf,
        w_spine: &'a Buf,
        tcat: &'a mut Buf,
        innov: &'a mut Buf,
        dim: usize,
        spine: usize,
        eps: f32,
    },
    /// `acc[r] = (base[r] or acc[r]) + x[r]`, then `out[r * out_ld + out_off..] = rms(acc[r]) w`
    /// (`acc`, `x`: `[rows, dim]`).
    AddRms {
        acc: &'a mut Buf,
        base: Option<Rows<'a, Buf>>,
        x: &'a Buf,
        w: &'a Buf,
        out: &'a mut Buf,
        out_ld: usize,
        out_off: usize,
        rows: usize,
        dim: usize,
        eps: f32,
    },
    /// The whole tail walk in one op (a backend may run it as one launch; the portable backend
    /// answers `Unsupported` and the model runs the per-step ops). For step `st` in `0..steps`,
    /// with `t` the token in `meta[tok + st]` (id bits) and `x[st]` row `st` of `x`:
    ///
    /// - `innov = [rms(embed[t] - e_in[st]) w_innov, rms(u[st]) w_spine]`,
    ///   `idu = innov_up silu(innov_down innov)`;
    /// - `thb = hn[st] + idu`, `act = swiglu(gate_up [rms(thb) w_h, rms(embed[t]) w_embed,
    ///   rms(head[t]) w_lm])` (gate rows first), `thb += down act`;
    /// - `qkv = qkv rms(thb) w_pfx`: its k / v become row `st` of `kb` / `vb`, and
    ///   `thb += o attn` with the attention of [`Dsp2Op::TailAttn`];
    /// - `meta[tok + st + 1]` = the candidate (`cand[st]`, `n_cand` ids) whose head row scores
    ///   highest against `thb`, `meta[conf + st]` its probability over the candidates (as
    ///   [`Dsp2Op::GatherDot`] then [`Dsp2Op::ArgmaxId`]).
    ///
    /// `scratch` holds [`TAIL_WALK_SCRATCH`] values the op may use.
    TailWalk {
        embed: WeightView<'a, Buf>,
        head: WeightView<'a, Buf>,
        meta: &'a mut Buf,
        tok: usize,
        conf: usize,
        e_in: &'a Buf,
        u: &'a Buf,
        hn: &'a Buf,
        cand: &'a Buf,
        n_cand: usize,
        w_embed: &'a Buf,
        w_lm: &'a Buf,
        w_innov: &'a Buf,
        w_spine: &'a Buf,
        w_h: &'a Buf,
        w_pfx: &'a Buf,
        innov_down: WeightView<'a, Buf>,
        innov_up: WeightView<'a, Buf>,
        gate_up: WeightView<'a, Buf>,
        down: WeightView<'a, Buf>,
        qkv: WeightView<'a, Buf>,
        o: WeightView<'a, Buf>,
        kb: &'a mut Buf,
        vb: &'a mut Buf,
        scratch: &'a mut Buf,
        steps: usize,
        dim: usize,
        spine: usize,
        heads: usize,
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
}
