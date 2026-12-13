//! The speech tokenizer's decoder: 16 code groups per 80 ms frame -> 24 kHz samples
//! (docs/qwen3_tts.md#codec). Everything is time-major (`[time, channels]` rows): convolutions
//! are im2col (`copy2d` per tap) times one matrix, transposed convolutions are one or two
//! matrices whose `[T, s * cout]` output already is `[T * s, cout]`, and the sliding-window
//! transformer is `attention_ranges` with one range per row.

use velox_core::backend::{Copy2dShape, GeluKind, NormKind, PoolShape, RopeShape};
use velox_core::{Backend, Error, KvFormat, Result};

use super::config::CodecConfig;
use super::weights::{CodecWeights, Conv, ConvT, Linear, Snake};

/// Frames per decode chunk and left-context frames, as the reference's `chunked_decode`.
pub const CHUNK_FRAMES: usize = 300;
pub const CHUNK_CONTEXT: usize = 25;

/// The convolutional decoder runs over the 50 Hz upsampled latents in tiles of this many rows,
/// each with [`TILE_CONTEXT`] rows of left context recomputed and dropped. Every layer is causal
/// and the stack's receptive field is ~20 rows at 50 Hz (conv 7 taps, the transposed convs' one
/// previous row, and 3 x (6 + 18 + 54) dilated taps per block at 8x, 40x, 160x, 480x the rate),
/// so a tile's kept output equals the untiled one; it bounds the 24 kHz activations instead
/// of growing with the utterance.
const TILE_ROWS: usize = 64;
const TILE_CONTEXT: usize = 32;

/// im2col scratch per pass, in f32 slots.
const COL_BUDGET: usize = 4 << 20;

/// A device buffer kept between calls and grown on demand.
struct Grow<B: Backend>(Option<(B::Buffer, usize)>);

impl<B: Backend> Default for Grow<B> {
    fn default() -> Self {
        Grow(None)
    }
}

impl<B: Backend> Grow<B> {
    fn get(&mut self, b: &B, len: usize) -> Result<&mut B::Buffer> {
        if self.0.as_ref().is_none_or(|(_, cap)| *cap < len) {
            let cap = len + len / 4;
            self.0 = None;
            self.0 = Some((b.alloc(cap)?, cap));
        }
        Ok(&mut self.0.as_mut().expect("allocated above").0)
    }

    fn take(&mut self, b: &B, len: usize) -> Result<B::Buffer> {
        self.get(b, len)?;
        Ok(self.0.take().expect("allocated above").0)
    }

    fn give(&mut self, buf: B::Buffer, b: &B) {
        let cap = b.len(&buf);
        if self.0.as_ref().is_none_or(|(_, have)| *have < cap) {
            self.0 = Some((buf, cap));
        }
    }
}

/// Scratch of one decode, reused by the next.
pub struct CodecWorkspace<B: Backend> {
    bufs: [Grow<B>; 8],
    col: Grow<B>,
    tmp: Grow<B>,
    zeros: Option<B::Buffer>,
}

impl<B: Backend> Default for CodecWorkspace<B> {
    fn default() -> Self {
        CodecWorkspace {
            bufs: Default::default(),
            col: Grow::default(),
            tmp: Grow::default(),
            zeros: None,
        }
    }
}

/// Intermediate results of one chunk, time-major, for verification.
#[derive(Default)]
pub struct CodecTrace {
    pub quantized: Vec<f32>,
    pub pre_conv: Vec<f32>,
    pub transformer: Vec<f32>,
    pub upsampled: Vec<f32>,
}

/// Zero rows wide enough for every causal pad: `(k - 1) * dil` rows of `cin`.
fn zeros_len(w: &CodecWeights<impl Backend>) -> usize {
    let conv = |c: &Conv<_>| (c.k - 1) * c.dil * c.cin;
    let mut n = conv(&w.pre_conv).max(conv(&w.conv_in)).max(conv(&w.conv_out));
    for (ct, nx) in &w.upsample {
        n = n.max(conv(&nx.dw)).max(ct.cin);
    }
    for blk in &w.blocks {
        n = n.max(blk.up.cin);
        for u in &blk.units {
            n = n.max(conv(&u.conv1));
        }
    }
    n
}

fn download<B: Backend>(b: &B, x: &B::Buffer, len: usize) -> Result<Vec<f32>> {
    let mut h = vec![0f32; b.len(x)];
    b.synchronize()?;
    b.download(x, &mut h)?;
    h.truncate(len);
    Ok(h)
}

pub struct Codec<'w, B: Backend> {
    pub w: &'w CodecWeights<B>,
    pub cfg: &'w CodecConfig,
}

impl<B: Backend> Codec<'_, B> {
    /// Waveform (24 kHz, clamped to [-1, 1]) of `codes` (`[frames, groups]`, row-major), decoded
    /// in chunks of [`CHUNK_FRAMES`] with [`CHUNK_CONTEXT`] frames of left context.
    pub fn decode(&self, b: &B, ws: &mut CodecWorkspace<B>, codes: &[u32]) -> Result<Vec<f32>> {
        let g = self.cfg.quantizers;
        if codes.is_empty() || codes.len() % g != 0 {
            return Err(Error::Shape(format!(
                "codec: {} codes for {g} groups",
                codes.len()
            )));
        }
        let frames = codes.len() / g;
        let spf = self.cfg.samples_per_frame();
        let mut wav = Vec::with_capacity(frames * spf);
        let mut start = 0;
        while start < frames {
            let end = (start + CHUNK_FRAMES).min(frames);
            let ctx = if start > CHUNK_CONTEXT {
                CHUNK_CONTEXT
            } else {
                start
            };
            let chunk = self.forward(b, ws, &codes[(start - ctx) * g..end * g], ctx, None)?;
            wav.extend_from_slice(&chunk);
            start = end;
        }
        for v in &mut wav {
            *v = v.clamp(-1.0, 1.0);
        }
        Ok(wav)
    }

    /// Waveform (clamped) of the frames of `codes` from `skip` on, the first `skip` frames
    /// being left context only: the transformer sees all of them, the convolutional decoder
    /// (most of the cost) only the kept frames and its own few rows of context. Streaming
    /// decodes each new chunk this way.
    pub fn decode_tail(
        &self,
        b: &B,
        ws: &mut CodecWorkspace<B>,
        codes: &[u32],
        skip: usize,
    ) -> Result<Vec<f32>> {
        let g = self.cfg.quantizers;
        if codes.is_empty() || codes.len() % g != 0 || skip >= codes.len() / g {
            return Err(Error::Shape(format!(
                "codec: {} codes for {g} groups, {skip} context frames",
                codes.len()
            )));
        }
        let mut wav = self.forward(b, ws, codes, skip, None)?;
        for v in &mut wav {
            *v = v.clamp(-1.0, 1.0);
        }
        Ok(wav)
    }

    /// One chunk (unclamped samples of the frames from `skip` on), filling `trace` when given.
    pub fn forward(
        &self,
        b: &B,
        ws: &mut CodecWorkspace<B>,
        codes: &[u32],
        skip: usize,
        mut trace: Option<&mut CodecTrace>,
    ) -> Result<Vec<f32>> {
        let (w, c) = (self.w, self.cfg);
        let g = c.quantizers;
        let n = codes.len() / g;
        if ws.zeros.is_none() {
            ws.zeros = Some(b.upload(&vec![0f32; zeros_len(w)])?);
        }
        let [e0, acc, h, x, hb, q, k, v] = &mut ws.bufs;

        // Quantizer: codebook rows, the semantic group projected on its own, the acoustic groups
        // summed then projected.
        let vq = c.vq_dim;
        let ids = |q: usize| -> Vec<u32> {
            (0..n)
                .map(|t| codes[t * g + q].min(c.codebook_size as u32 - 1))
                .collect()
        };
        let e0b = e0.get(b, n * vq)?;
        b.embed(&ids(0), &w.codebooks[0].view(), e0b)?;
        let accb = acc.get(b, n * vq)?;
        b.embed(&ids(1), &w.codebooks[1].view(), accb)?;
        {
            let tmp = ws.tmp.get(b, n * vq)?;
            for qi in 2..g {
                b.embed(&ids(qi), &w.codebooks[qi].view(), tmp)?;
                b.add(accb, tmp, n * vq)?;
            }
        }
        let cd = c.codebook_dim;
        let hbuf = h.get(b, n * cd)?;
        b.linear(e0b, &w.first_out.view(), hbuf, n)?;
        let tmp = ws.tmp.get(b, n * cd)?;
        b.linear(accb, &w.rest_out.view(), tmp, n)?;
        b.add(hbuf, tmp, n * cd)?;
        if let Some(t) = trace.as_deref_mut() {
            t.quantized = download(b, hbuf, n * cd)?;
        }

        // pre_conv -> [n, latent]
        let lat = c.latent;
        let pre = x.get(b, n * lat)?;
        conv(b, &mut ws.col, &mut ws.tmp, ws.zeros.as_ref().unwrap(), hbuf, n, &w.pre_conv, pre)?;
        if let Some(t) = trace.as_deref_mut() {
            t.pre_conv = download(b, pre, n * lat)?;
        }

        // Sliding-window transformer -> [n, latent] in `h`.
        let hd = c.hidden;
        let xs = hb.get(b, n * hd)?;
        w.input_proj.apply(b, pre, xs, n)?;
        let mut xt = hb.take(b, n * hd)?;
        let d = c.heads * c.head_dim;
        let rope = RopeShape {
            tokens: n,
            heads: c.heads,
            head_dim: c.head_dim,
            rotary_dim: c.head_dim,
            pos0: 0,
            theta: c.rope_theta,
        };
        let ranges: Vec<(u32, u32)> = (0..n)
            .map(|t| {
                let lo = (t + 1).saturating_sub(c.window);
                (lo as u32, (t + 1 - lo) as u32)
            })
            .collect();
        let pool = PoolShape {
            rows: n,
            heads: c.heads,
            kv_heads: c.heads,
            head_dim: c.head_dim,
            pool_rows: n,
            kv: KvFormat::F32,
        };
        let normed = h.get(b, n * hd.max(lat))?;
        for l in &w.layers {
            b.rms_norm(&xt, &l.attn_norm, normed, n, hd, c.rms_eps, NormKind::Plain)?;
            let (qb, kb, vb) = (q.get(b, n * d)?, k.get(b, n * d)?, v.get(b, n * d)?);
            b.linear(normed, &l.q(), qb, n)?;
            b.linear(normed, &l.k(), kb, n)?;
            b.linear(normed, &l.v(), vb, n)?;
            b.rope(qb, rope)?;
            b.rope(kb, rope)?;
            let attn = e0.get(b, n * d)?;
            b.attention_ranges(qb, kb, vb, attn, &ranges, pool)?;
            let o = acc.get(b, n * hd.max(d))?;
            b.linear(attn, &l.o.view(), o, n)?;
            b.add(&mut xt, o, n * hd)?;
            b.rms_norm(&xt, &l.ffn_norm, normed, n, hd, c.rms_eps, NormKind::Plain)?;
            let (gb, ub) = (q.get(b, n * l.ffn)?, k.get(b, n * l.ffn)?);
            b.linear(normed, &l.gate(), gb, n)?;
            b.linear(normed, &l.up(), ub, n)?;
            b.silu_mul(gb, ub, n * l.ffn)?;
            b.linear(gb, &l.down.view(), o, n)?;
            b.add(&mut xt, o, n * hd)?;
        }
        b.rms_norm(&xt, &w.norm, normed, n, hd, c.rms_eps, NormKind::Plain)?;
        hb.give(xt, b);
        let latb = x.get(b, n * lat)?;
        w.output_proj.apply(b, normed, latb, n)?;
        if let Some(t) = trace.as_deref_mut() {
            t.transformer = download(b, latb, n * lat)?;
        }

        // ConvNeXt upsampling -> [m, latent] in `x`.
        let mut m = n;
        for (ct, nx) in &w.upsample {
            let up = h.get(b, m * ct.s * lat)?;
            let xin = x.get(b, m * lat)?;
            conv_t(b, &mut ws.tmp, &mut ws.col, ws.zeros.as_ref().unwrap(), xin, m, ct, up)?;
            m *= ct.s;
            let dw = hb.get(b, m * lat)?;
            conv(b, &mut ws.col, &mut ws.tmp, ws.zeros.as_ref().unwrap(), up, m, &nx.dw, dw)?;
            let ln = q.get(b, m * lat)?;
            b.layer_norm(dw, &nx.norm.0, &nx.norm.1, ln, m, lat, 1e-6)?;
            let f = k.get(b, m * nx.pw1.w.rows)?;
            nx.pw1.apply(b, ln, f, m)?;
            b.gelu(f, m * nx.pw1.w.rows, GeluKind::Erf)?;
            nx.pw2.apply(b, f, dw, m)?;
            b.add(up, dw, m * lat)?;
            let xo = x.get(b, m * lat)?;
            b.copy(up, 0, xo, 0, m * lat)?;
        }
        if let Some(t) = trace.as_deref_mut() {
            t.upsampled = download(b, x.get(b, m * lat)?, m * lat)?;
        }

        // Convolutional decoder over tiles of the 50 Hz latents.
        let lat_all = download(b, x.get(b, m * lat)?, m * lat)?;
        let per_row: usize = c.upsample_rates.iter().product();
        let mut a = skip * (m / n);
        let mut wav = Vec::with_capacity((m - a) * per_row);
        while a < m {
            let e = (a + TILE_ROWS).min(m);
            let lo = a.saturating_sub(TILE_CONTEXT);
            let out = self.decoder_tile(b, ws, &lat_all[lo * lat..e * lat], e - lo)?;
            wav.extend_from_slice(&out[(a - lo) * per_row..]);
            a = e;
        }
        Ok(wav)
    }

    /// The convolutional decoder over `rows` latent rows (`[rows, latent]`, host): samples.
    fn decoder_tile(
        &self,
        b: &B,
        ws: &mut CodecWorkspace<B>,
        lat: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>> {
        let w = self.w;
        let zeros = ws.zeros.as_ref().unwrap();
        let [inp, x, y, hbuf, h2, h3, _, _] = &mut ws.bufs;
        // Largest activation of the tile: every block's output (`t * s` rows of `cout`).
        let mut cap = rows * w.conv_in.cout;
        let mut tt = rows;
        for blk in &w.blocks {
            tt *= blk.up.s;
            cap = cap.max(tt * blk.up.cout);
        }
        let src = inp.get(b, lat.len())?;
        b.write_at(src, 0, lat)?;
        let mut t = rows;
        let (mut cur, mut nxt) = (x.take(b, cap)?, y.take(b, cap)?);
        let (hb, h2b, h3b) = (hbuf.get(b, cap)?, h2.get(b, cap)?, h3.get(b, cap)?);
        conv(b, &mut ws.col, &mut ws.tmp, zeros, src, t, &w.conv_in, &mut cur)?;
        for blk in &w.blocks {
            snake(b, &mut cur, &blk.act, t)?;
            conv_t(b, &mut ws.tmp, &mut ws.col, zeros, &cur, t, &blk.up, &mut nxt)?;
            t *= blk.up.s;
            let cout = blk.up.cout;
            for u in &blk.units {
                b.copy(&nxt, 0, hb, 0, t * cout)?;
                snake(b, hb, &u.act1, t)?;
                conv(b, &mut ws.col, &mut ws.tmp, zeros, hb, t, &u.conv1, h2b)?;
                snake(b, h2b, &u.act2, t)?;
                linear(b, h2b, &u.conv2, h3b, t)?;
                b.add(&mut nxt, h3b, t * cout)?;
            }
            // The block output is the next block's input.
            std::mem::swap(&mut cur, &mut nxt);
        }
        snake(b, &mut cur, &w.act_out, t)?;
        conv(b, &mut ws.col, &mut ws.tmp, zeros, &cur, t, &w.conv_out, hb)?;
        let wav = download(b, hb, t)?;
        x.give(cur, b);
        y.give(nxt, b);
        Ok(wav)
    }
}

fn snake<B: Backend>(b: &B, x: &mut B::Buffer, s: &Snake<B>, rows: usize) -> Result<()> {
    b.snake_beta(x, &s.alpha, &s.inv_beta, rows, s.dim)
}

fn linear<B: Backend>(b: &B, x: &B::Buffer, l: &Linear<B>, y: &mut B::Buffer, m: usize) -> Result<()> {
    l.apply(b, x, y, m)
}

/// Causal convolution of `x` (`[t, cin]`) into `y` (`[t, cout]`): im2col tiles of at most
/// [`COL_BUDGET`] slots, rows before 0 read as zero.
#[allow(clippy::too_many_arguments)]
fn conv<B: Backend>(
    b: &B,
    col: &mut Grow<B>,
    tmp: &mut Grow<B>,
    zeros: &B::Buffer,
    x: &B::Buffer,
    t: usize,
    c: &Conv<B>,
    y: &mut B::Buffer,
) -> Result<()> {
    let width = c.k * c.cin;
    let tile = (COL_BUDGET / width).max(1).min(t);
    let mut t0 = 0;
    while t0 < t {
        let n = tile.min(t - t0);
        let colb = col.get(b, n * width)?;
        for j in 0..c.k {
            let shift = (c.k - 1 - j) * c.dil;
            let r0 = t0.max(shift).min(t0 + n);
            if r0 > t0 {
                b.copy2d(
                    zeros,
                    colb,
                    Copy2dShape {
                        rows: r0 - t0,
                        cols: c.cin,
                        src_offset: 0,
                        src_stride: c.cin,
                        dst_offset: j * c.cin,
                        dst_stride: width,
                    },
                )?;
            }
            if r0 < t0 + n {
                b.copy2d(
                    x,
                    colb,
                    Copy2dShape {
                        rows: t0 + n - r0,
                        cols: c.cin,
                        src_offset: (r0 - shift) * c.cin,
                        src_stride: c.cin,
                        dst_offset: (r0 - t0) * width + j * c.cin,
                        dst_stride: width,
                    },
                )?;
            }
        }
        if t0 == 0 && n == t {
            b.linear(colb, &c.w.view(), y, n)?;
        } else {
            let tb = tmp.get(b, n * c.cout)?;
            b.linear(colb, &c.w.view(), tb, n)?;
            b.copy(tb, 0, y, t0 * c.cout, n * c.cout)?;
        }
        t0 += n;
    }
    b.add_bias(y, &c.bias, t, c.cout)
}

/// Transposed convolution of `x` (`[t, cin]`) into `y` (`[t * s, cout]`).
#[allow(clippy::too_many_arguments)]
fn conv_t<B: Backend>(
    b: &B,
    tmp: &mut Grow<B>,
    shifted: &mut Grow<B>,
    zeros: &B::Buffer,
    x: &B::Buffer,
    t: usize,
    c: &ConvT<B>,
    y: &mut B::Buffer,
) -> Result<()> {
    b.linear(x, &c.cur.view(), y, t)?;
    if let Some(prev) = &c.prev {
        // Row t reads input row t - 1 (zero for t = 0).
        let xs = shifted.get(b, t * c.cin)?;
        b.copy(zeros, 0, xs, 0, c.cin)?;
        if t > 1 {
            b.copy(x, 0, xs, c.cin, (t - 1) * c.cin)?;
        }
        let tb = tmp.get(b, t * c.s * c.cout)?;
        b.linear(xs, &prev.view(), tb, t)?;
        b.add(y, tb, t * c.s * c.cout)?;
    }
    b.add_bias(y, &c.bias, t * c.s, c.cout)
}
