//! CPU reference backend.
//!
//! Straightforward loops with f64 accumulation. It is the oracle the conformance suite compares
//! every device backend against, so clarity wins over speed here: never optimise it in ways that
//! change its numerics.

use velox_core::backend::ProbePoolShape;
use velox_core::backend::{ResizePlan, RESIZE_MERGE, RESIZE_PATCH, RESIZE_PATCH_FEATURES, RESIZE_TEMPORAL};
use velox_core::backend::{
    log_softmax_gather_row, top_k_row, AttnShape, Backend, BackendKind, BlockAttnShape, ConvShape,
    Copy2dShape, DilatedConvShape, DynConvShape, ExpertBank, ExpertMatrix, FullAttnShape, GdnShape,
    GeluKind, HcCombineShape, KvGatherShape, KvStoreShape, MoeRouteShape, NormKind, PleEmbedShape, PrevGateShape,
    QsaPoolShape, QsaSelectShape, RmsResidualShape, RopePosShape, RopeShape, RowGateShape,
    StoreRowsShape, WeightView,
};
use velox_core::format::decode_rows;
use velox_core::format::{bf16_to_f32, f32_to_bf16};
use velox_core::kv::{decode_cache, decode_row, encode_row, KvFormat};
use velox_core::{check, ple_ctl_word, ple_head_index, DeviceProfile, Op, Result, StateFormat};

#[derive(Default, Clone, Copy)]
pub struct CpuBackend;

/// Raw bytes of an f32 buffer (encoded weights are stored padded into f32 slots).
fn as_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding or invalid bit patterns; u8 has alignment 1.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len() * 4) }
}

fn as_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: as for `as_bytes`; every byte pattern is a valid f32.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), v.len() * 4) }
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// Decoded rows of a weight view, `[rows, k]`.
fn decode_view(w: &WeightView<'_, Vec<f32>>) -> Result<Vec<f32>> {
    decode_rows(
        w.format,
        as_bytes(w.buf),
        w.parent_rows,
        w.k,
        w.row_begin,
        w.rows,
    )
}

impl Backend for CpuBackend {
    type Buffer = Vec<f32>;
    /// No virtual memory: callers allocate whole buffers.
    type Chunk = ();

    /// Every op reads the records it needs in place: no staging, whatever is lent.
    fn moe_bank_whole(&self, _whole: bool) -> Result<bool> {
        Ok(true)
    }

    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn describe(&self) -> String {
        "cpu (reference)".into()
    }

    fn profile(&self) -> Option<&'static DeviceProfile> {
        None
    }

    fn native_ops(&self) -> Vec<Op> {
        Op::ALL.to_vec()
    }

    fn alloc(&self, len: usize) -> Result<Vec<f32>> {
        Ok(vec![0.0; len])
    }

    fn upload(&self, data: &[f32]) -> Result<Vec<f32>> {
        Ok(data.to_vec())
    }

    fn host_bytes<'a>(&self, buf: &'a Vec<f32>) -> Option<&'a [u8]> {
        // SAFETY: f32 storage viewed as its bytes, same lifetime.
        Some(unsafe { std::slice::from_raw_parts(buf.as_ptr().cast(), buf.len() * 4) })
    }

    fn host_bytes_mut<'a>(&self, buf: &'a mut Vec<f32>) -> Option<&'a mut [u8]> {
        // SAFETY: as above; any bit pattern is a valid f32.
        Some(unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast(), buf.len() * 4) })
    }

    fn resize_patchify(&self, src: &Vec<f32>, plan: &ResizePlan, tmp: &mut Vec<f32>, out: &mut Vec<f32>) -> Result<()> {
        plan.check(src.len() * 4, tmp.len() * 4, out.len())?;
        // The source's bytes, as uploaded.
        let src: Vec<u8> = src.iter().flat_map(|v| v.to_le_bytes()).collect();
        for i in &plan.images {
            let tap = |span: [u32; 3], at: &dyn Fn(usize) -> u8| -> u8 {
                let [begin, taps, weight] = span.map(|v| v as usize);
                let mut acc = 0f32;
                for k in 0..taps {
                    acc += plan.weights[weight + k] * f32::from(at(begin + k));
                }
                acc.round_ties_even().clamp(0.0, 255.0) as u8
            };
            let mut rows = vec![0u8; i.height * i.out_width * 3];
            for y in 0..i.height {
                for x in 0..i.out_width {
                    for c in 0..3 {
                        let at = |j: usize| src[i.src + (y * i.width + j) * 3 + c];
                        rows[(y * i.out_width + x) * 3 + c] = tap(plan.spans[i.x_spans + x], &at);
                    }
                }
            }
            for y in 0..i.out_height {
                for x in 0..i.out_width {
                    let group = (y / RESIZE_PATCH / RESIZE_MERGE) * (i.out_width / RESIZE_PATCH / RESIZE_MERGE)
                        + x / RESIZE_PATCH / RESIZE_MERGE;
                    let within = (y / RESIZE_PATCH % RESIZE_MERGE) * RESIZE_MERGE + x / RESIZE_PATCH % RESIZE_MERGE;
                    let patch = i.patch + group * RESIZE_MERGE * RESIZE_MERGE + within;
                    for c in 0..3 {
                        let at = |j: usize| rows[(j * i.out_width + x) * 3 + c];
                        let v = plan.lut[usize::from(tap(plan.spans[i.y_spans + y], &at))];
                        for t in 0..RESIZE_TEMPORAL {
                            let slot = (c * RESIZE_TEMPORAL + t) * RESIZE_PATCH * RESIZE_PATCH
                                + (y % RESIZE_PATCH) * RESIZE_PATCH
                                + x % RESIZE_PATCH;
                            out[patch * RESIZE_PATCH_FEATURES + slot] = v;
                        }
                    }
                }
            }
        }
        // The intermediate is private to the call here; the buffer is only checked for size.
        let _ = tmp;
        Ok(())
    }

    fn upload_bytes(&self, data: &[u8]) -> Result<Vec<f32>> {
        let mut v = vec![0f32; data.len().div_ceil(4)];
        // SAFETY: v holds at least data.len() bytes; any bit pattern is a valid f32.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), v.as_mut_ptr().cast::<u8>(), data.len())
        };
        Ok(v)
    }

    fn download(&self, buf: &Vec<f32>, out: &mut [f32]) -> Result<()> {
        check::elementwise("download", &[buf.len()], out.len())?;
        out.copy_from_slice(&buf[..out.len()]);
        Ok(())
    }

    fn len(&self, buf: &Vec<f32>) -> usize {
        buf.len()
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }

    fn matmul(
        &self,
        x: &Vec<f32>,
        w: &Vec<f32>,
        y: &mut Vec<f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        check::matmul(x.len(), w.len(), y.len(), m, n, k)?;
        for i in 0..m {
            let xr = &x[i * k..(i + 1) * k];
            for j in 0..n {
                y[i * n + j] = dot(xr, &w[j * k..(j + 1) * k]) as f32;
            }
        }
        Ok(())
    }

    fn linear(
        &self,
        x: &Vec<f32>,
        w: &WeightView<'_, Vec<f32>>,
        y: &mut Vec<f32>,
        m: usize,
    ) -> Result<()> {
        check::linear(x.len(), w, w.buf.len(), y.len(), m)?;
        let wd = decode_view(w)?;
        let (k, n) = (w.k, w.rows);
        for i in 0..m {
            let xr = &x[i * k..(i + 1) * k];
            for j in 0..n {
                y[i * n + j] = dot(xr, &wd[j * k..(j + 1) * k]) as f32;
            }
        }
        Ok(())
    }

    fn embed(
        &self,
        ids: &[u32],
        table: &WeightView<'_, Vec<f32>>,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        check::embed(ids, table, table.buf.len(), out.len())?;
        let k = table.k;
        for (t, &id) in ids.iter().enumerate() {
            let row = decode_view(&table.rows(id as usize, 1))?;
            out[t * k..(t + 1) * k].copy_from_slice(&row);
        }
        Ok(())
    }

    fn rms_norm(
        &self,
        x: &Vec<f32>,
        weight: &Vec<f32>,
        y: &mut Vec<f32>,
        rows: usize,
        dim: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<()> {
        check::rms_norm(x.len(), weight.len(), y.len(), rows, dim)?;
        let offset = if kind == NormKind::Offset { 1.0 } else { 0.0 };
        for r in 0..rows {
            let xr = &x[r * dim..(r + 1) * dim];
            let ms = xr.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / dim as f64;
            let inv = 1.0 / (ms + f64::from(eps)).sqrt();
            for c in 0..dim {
                y[r * dim + c] = (f64::from(xr[c]) * inv * (offset + f64::from(weight[c]))) as f32;
            }
        }
        Ok(())
    }

    fn rope(&self, x: &mut Vec<f32>, s: RopeShape) -> Result<()> {
        check::rope(x.len(), &s)?;
        let half = s.rotary_dim / 2;
        for t in 0..s.tokens {
            let pos = (s.pos0 + t) as f64;
            for h in 0..s.heads {
                let base = (t * s.heads + h) * s.head_dim;
                for i in 0..half {
                    let freq = f64::from(s.theta).powf(-2.0 * i as f64 / s.rotary_dim as f64);
                    let (sin, cos) = (pos * freq).sin_cos();
                    let a = f64::from(x[base + i]);
                    let b = f64::from(x[base + i + half]);
                    x[base + i] = (a * cos - b * sin) as f32;
                    x[base + i + half] = (a * sin + b * cos) as f32;
                }
            }
        }
        Ok(())
    }

    fn silu_mul(&self, gate: &mut Vec<f32>, up: &Vec<f32>, len: usize) -> Result<()> {
        check::elementwise("silu_mul", &[gate.len(), up.len()], len)?;
        for (g, &u) in gate[..len].iter_mut().zip(&up[..len]) {
            *g = (silu(f64::from(*g)) * f64::from(u)) as f32;
        }
        Ok(())
    }

    fn sigmoid_mul(&self, x: &mut Vec<f32>, gate: &Vec<f32>, len: usize) -> Result<()> {
        check::elementwise("sigmoid_mul", &[x.len(), gate.len()], len)?;
        for (v, &g) in x[..len].iter_mut().zip(&gate[..len]) {
            *v = (f64::from(*v) * sigmoid(f64::from(g))) as f32;
        }
        Ok(())
    }

    fn add(&self, acc: &mut Vec<f32>, x: &Vec<f32>, len: usize) -> Result<()> {
        check::elementwise("add", &[acc.len(), x.len()], len)?;
        for (a, &b) in acc[..len].iter_mut().zip(&x[..len]) {
            *a += b;
        }
        Ok(())
    }

    fn copy(
        &self,
        src: &Vec<f32>,
        src_offset: usize,
        dst: &mut Vec<f32>,
        dst_offset: usize,
        len: usize,
    ) -> Result<()> {
        check::copy(src.len(), src_offset, dst.len(), dst_offset, len)?;
        dst[dst_offset..dst_offset + len].copy_from_slice(&src[src_offset..src_offset + len]);
        Ok(())
    }

    fn copy_within(
        &self,
        buf: &mut Vec<f32>,
        src_offset: usize,
        dst_offset: usize,
        len: usize,
    ) -> Result<()> {
        check::copy_within(buf.len(), src_offset, dst_offset, len)?;
        buf.copy_within(src_offset..src_offset + len, dst_offset);
        Ok(())
    }

    fn attention(
        &self,
        q: &Vec<f32>,
        k: &Vec<f32>,
        v: &Vec<f32>,
        out: &mut Vec<f32>,
        s: AttnShape,
    ) -> Result<()> {
        check::attention(q.len(), k.len(), v.len(), out.len(), &s)?;
        if s.kv != KvFormat::F32 {
            // The rows the cache represents, then the f32 reference over them.
            let rows = s.kv_len() * s.kv_heads;
            let kd = decode_cache(s.kv, as_bytes(k), rows, s.head_dim, false);
            let vd = decode_cache(s.kv, as_bytes(v), rows, s.head_dim, true);
            let f32_shape = AttnShape {
                kv: KvFormat::F32,
                ..s
            };
            return self.attention(q, &kd, &vd, out, f32_shape);
        }
        let d = s.head_dim;
        let group = s.heads / s.kv_heads;
        let scale = f64::from(s.scale());
        let mut scores = vec![0f64; s.kv_len()];
        for t in 0..s.tokens {
            let visible = s.pos0 + t + 1;
            for h in 0..s.heads {
                let kvh = h / group;
                let qv = &q[(t * s.heads + h) * d..][..d];
                for (j, sc) in scores[..visible].iter_mut().enumerate() {
                    *sc = dot(qv, &k[(j * s.kv_heads + kvh) * d..][..d]) * scale;
                }
                let max = scores[..visible]
                    .iter()
                    .cloned()
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut denom = 0.0;
                for sc in &mut scores[..visible] {
                    *sc = (*sc - max).exp();
                    denom += *sc;
                }
                let o = &mut out[(t * s.heads + h) * d..][..d];
                for (c, oc) in o.iter_mut().enumerate() {
                    let acc: f64 = (0..visible)
                        .map(|j| scores[j] * f64::from(v[(j * s.kv_heads + kvh) * d + c]))
                        .sum();
                    *oc = (acc / denom) as f32;
                }
            }
        }
        Ok(())
    }

    fn kv_store(
        &self,
        k: &Vec<f32>,
        v: &Vec<f32>,
        k_cache: &mut Vec<f32>,
        v_cache: &mut Vec<f32>,
        s: KvStoreShape,
    ) -> Result<()> {
        check::kv_store(k.len(), v.len(), k_cache.len(), v_cache.len(), &s)?;
        let (d, rb) = (s.head_dim, s.format.row_bytes(s.head_dim));
        for (src, cache, is_v) in [(k, k_cache, false), (v, v_cache, true)] {
            let bytes = as_bytes_mut(cache);
            for r in 0..s.tokens * s.kv_heads {
                let at = (s.pos0 * s.kv_heads + r) * rb;
                encode_row(
                    s.format,
                    &src[r * d..(r + 1) * d],
                    is_v,
                    &mut bytes[at..at + rb],
                );
            }
        }
        Ok(())
    }

    fn kv_load(
        &self,
        k_cache: &Vec<f32>,
        v_cache: &Vec<f32>,
        k: &mut Vec<f32>,
        v: &mut Vec<f32>,
        s: KvStoreShape,
    ) -> Result<()> {
        check::kv_load(k_cache.len(), v_cache.len(), k.len(), v.len(), &s)?;
        let (d, rb) = (s.head_dim, s.format.row_bytes(s.head_dim));
        for (cache, dst, is_v) in [(k_cache, k, false), (v_cache, v, true)] {
            let bytes = as_bytes(cache);
            for r in 0..s.tokens * s.kv_heads {
                let at = (s.pos0 * s.kv_heads + r) * rb;
                decode_row(
                    s.format,
                    &bytes[at..at + rb],
                    is_v,
                    &mut dst[r * d..(r + 1) * d],
                );
            }
        }
        Ok(())
    }

    fn state_pack(
        &self,
        src: &Vec<f32>,
        dst: &mut Vec<f32>,
        n: usize,
        fmt: StateFormat,
    ) -> Result<()> {
        check::state_pack(src.len(), dst.len(), n, fmt)?;
        velox_core::state::pack(fmt, &src[..n], as_bytes_mut(dst))
    }

    fn state_unpack(
        &self,
        src: &Vec<f32>,
        dst: &mut Vec<f32>,
        n: usize,
        fmt: StateFormat,
    ) -> Result<()> {
        check::state_unpack(src.len(), dst.len(), n, fmt)?;
        velox_core::state::unpack(fmt, as_bytes(src), &mut dst[..n])
    }

    fn copy2d(&self, src: &Vec<f32>, dst: &mut Vec<f32>, s: Copy2dShape) -> Result<()> {
        check::copy2d(src.len(), dst.len(), &s)?;
        for r in 0..s.rows {
            let (a, b) = (
                s.src_offset + r * s.src_stride,
                s.dst_offset + r * s.dst_stride,
            );
            dst[b..b + s.cols].copy_from_slice(&src[a..a + s.cols]);
        }
        Ok(())
    }

    fn dyn_conv(
        &self,
        x: &Vec<f32>,
        base: &Vec<f32>,
        delta: &Vec<f32>,
        out: &mut Vec<f32>,
        s: DynConvShape,
    ) -> Result<()> {
        check::dyn_conv(x.len(), base.len(), delta.len(), out.len(), &s)?;
        let (c, g_n) = (s.channels, s.channels / s.group);
        let (t0, t1) = (2 * s.side, 2 * s.side + 1);
        for i in 0..s.rows {
            let d = &delta[i * 4 * g_n..][..4 * g_n];
            for h in 0..c {
                let g = h / s.group;
                let mut y = (f64::from(base[t0 * c + h]) + f64::from(d[t0 * g_n + g]))
                    * f64::from(x[i * c + h]);
                if i % s.block_rows() > 0 {
                    y += (f64::from(base[t1 * c + h]) + f64::from(d[t1 * g_n + g]))
                        * f64::from(x[(i - 1) * c + h]);
                }
                let o = &mut out[i * c + h];
                *o = if s.accumulate {
                    (f64::from(*o) + y) as f32
                } else {
                    y as f32
                };
            }
        }
        Ok(())
    }

    fn attention_block(
        &self,
        q: &Vec<f32>,
        k_ctx: &Vec<f32>,
        v_ctx: &Vec<f32>,
        k_blk: &Vec<f32>,
        v_blk: &Vec<f32>,
        out: &mut Vec<f32>,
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
        let d = s.head_dim;
        let group = s.heads / s.kv_heads;
        let scale = 1.0 / (d as f64).sqrt();
        for t in 0..s.tokens {
            // Key rows: (buffer is context, row) for the visible context, then the block.
            let blk = if s.causal { t + 1 } else { s.tokens };
            let keys: Vec<(bool, usize)> = (s.ctx_start(t)..s.pos0)
                .map(|p| (true, p % s.ring))
                .chain((0..blk).map(|j| (false, j)))
                .collect();
            for h in 0..s.heads {
                let kvh = h / group;
                let qv = &q[(t * s.heads + h) * d..][..d];
                let row = |ctx: bool, r: usize, which: usize| -> &[f32] {
                    let buf = match (ctx, which) {
                        (true, 0) => k_ctx,
                        (true, _) => v_ctx,
                        (false, 0) => k_blk,
                        (false, _) => v_blk,
                    };
                    &buf[(r * s.kv_heads + kvh) * d..][..d]
                };
                let scores: Vec<f64> = keys
                    .iter()
                    .map(|&(c, r)| dot(qv, row(c, r, 0)) * scale)
                    .collect();
                let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = scores.iter().map(|sc| (sc - max).exp()).collect();
                let denom: f64 = e.iter().sum();
                let o = &mut out[(t * s.heads + h) * d..][..d];
                for (c, oc) in o.iter_mut().enumerate() {
                    let acc: f64 = keys
                        .iter()
                        .zip(&e)
                        .map(|(&(ctx, r), w)| w * f64::from(row(ctx, r, 1)[c]))
                        .sum();
                    *oc = (acc / denom) as f32;
                }
            }
        }
        Ok(())
    }

    fn conv1d_silu(
        &self,
        x: &Vec<f32>,
        weight: &Vec<f32>,
        state: &mut Vec<f32>,
        out: &mut Vec<f32>,
        s: ConvShape,
    ) -> Result<()> {
        check::conv1d(x.len(), weight.len(), state.len(), out.len(), &s)?;
        let (c, w) = (s.channels, s.width);
        // u = [state; x], rows of `c` channels.
        let mut u = state[..(w - 1) * c].to_vec();
        u.extend_from_slice(&x[s.row0 * c..][..s.tokens * c]);
        for t in 0..s.tokens {
            for ch in 0..c {
                let acc: f64 = (0..w)
                    .map(|j| f64::from(weight[j * c + ch]) * f64::from(u[(t + j) * c + ch]))
                    .sum();
                out[(s.row0 + t) * c + ch] = silu(acc) as f32;
            }
        }
        state[..(w - 1) * c].copy_from_slice(&u[s.tokens * c..]);
        Ok(())
    }

    fn gated_delta_net(
        &self,
        qkv: &Vec<f32>,
        ab: &Vec<f32>,
        a_log: &Vec<f32>,
        dt_bias: &Vec<f32>,
        state: &mut Vec<f32>,
        out: &mut Vec<f32>,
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
        let (dk, dv, w) = (s.k_dim, s.v_dim, s.qkv_width());
        let group = s.v_heads / s.k_heads;
        let l2 = |x: &[f32]| -> Vec<f64> {
            let inv =
                1.0 / (x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() + 1e-6).sqrt();
            x.iter().map(|&v| f64::from(v) * inv).collect()
        };
        for t in 0..s.tokens {
            let r = s.row0 + t;
            let row = &qkv[r * w..(r + 1) * w];
            for h in 0..s.v_heads {
                let kh = h / group;
                let q = l2(&row[kh * dk..(kh + 1) * dk]);
                let k = l2(&row[(s.k_heads + kh) * dk..(s.k_heads + kh + 1) * dk]);
                let v = &row[2 * s.k_heads * dk + h * dv..][..dv];
                let a = f64::from(ab[r * 2 * s.v_heads + h]);
                let b = f64::from(ab[r * 2 * s.v_heads + s.v_heads + h]);
                let g = -f64::from(a_log[h]).exp() * softplus(a + f64::from(dt_bias[h]));
                let (alpha, beta) = (g.exp(), sigmoid(b));
                let st = &mut state[h * dv * dk..(h + 1) * dv * dk];
                for i in 0..dv {
                    let srow = &mut st[i * dk..(i + 1) * dk];
                    let mut sk = 0.0;
                    for (sv, &kv) in srow.iter_mut().zip(&k) {
                        *sv = (f64::from(*sv) * alpha) as f32;
                        sk += f64::from(*sv) * kv;
                    }
                    let delta = beta * (f64::from(v[i]) - sk);
                    let mut o = 0.0;
                    for ((sv, &kv), &qv) in srow.iter_mut().zip(&k).zip(&q) {
                        *sv = (f64::from(*sv) + delta * kv) as f32;
                        o += f64::from(*sv) * qv;
                    }
                    out[(r * s.v_heads + h) * dv + i] = (o / (dk as f64).sqrt()) as f32;
                }
            }
        }
        Ok(())
    }

    fn attention_full(
        &self,
        q: &Vec<f32>,
        k: &Vec<f32>,
        v: &Vec<f32>,
        out: &mut Vec<f32>,
        s: FullAttnShape,
    ) -> Result<()> {
        self.attention_full_seqs(q, k, v, out, s, 1)
    }

    fn attention_full_seqs(
        &self,
        q: &Vec<f32>,
        k: &Vec<f32>,
        v: &Vec<f32>,
        out: &mut Vec<f32>,
        s: FullAttnShape,
        seqs: usize,
    ) -> Result<()> {
        check::attention_full_seqs(q.len(), k.len(), v.len(), out.len(), &s, seqs)?;
        let (n, h, d) = (s.tokens / seqs, s.heads, s.head_dim);
        let scale = 1.0 / (d as f64).sqrt();
        let mut scores = vec![0f64; n];
        for t in 0..s.tokens {
            // The sequence this row belongs to: keys and values come from its rows only.
            let j0 = t / n * n;
            for hh in 0..h {
                let qv = &q[(t * h + hh) * d..][..d];
                for (j, sc) in scores.iter_mut().enumerate() {
                    *sc = dot(qv, &k[((j0 + j) * h + hh) * d..][..d]) * scale;
                }
                let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let denom: f64 = scores
                    .iter_mut()
                    .map(|sc| {
                        *sc = (*sc - max).exp();
                        *sc
                    })
                    .sum();
                for c in 0..d {
                    let acc: f64 = (0..n)
                        .map(|j| scores[j] * f64::from(v[((j0 + j) * h + hh) * d + c]))
                        .sum();
                    out[(t * h + hh) * d + c] = (acc / denom) as f32;
                }
            }
        }
        Ok(())
    }

    fn lookup_u8(&self, src: &Vec<f32>, lut: &Vec<f32>, dst: &mut Vec<f32>, len: usize) -> Result<()> {
        check::lookup_u8(src.len(), lut.len(), dst.len(), len)?;
        for (d, &b) in dst.iter_mut().zip(&as_bytes(src)[..len]) {
            *d = lut[b as usize];
        }
        Ok(())
    }

    fn probe_pool(
        &self,
        u: &Vec<f32>,
        x: &Vec<f32>,
        out: &mut Vec<f32>,
        s: ProbePoolShape,
        seqs: usize,
    ) -> Result<()> {
        check::probe_pool(u.len(), x.len(), out.len(), &s, seqs)?;
        let (n, h, w) = (s.tokens / seqs, s.heads, s.width);
        let mut scores = vec![0f64; n];
        for i in 0..seqs {
            let rows = &x[i * n * w..][..n * w];
            for hh in 0..h {
                let uh = &u[hh * w..][..w];
                for (j, sc) in scores.iter_mut().enumerate() {
                    *sc = dot(uh, &rows[j * w..][..w]);
                }
                let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let denom: f64 = scores
                    .iter_mut()
                    .map(|sc| {
                        *sc = (*sc - max).exp();
                        *sc
                    })
                    .sum();
                for c in 0..w {
                    let acc: f64 = (0..n).map(|j| scores[j] * f64::from(rows[j * w + c])).sum();
                    out[(i * h + hh) * w + c] = (acc / denom) as f32;
                }
            }
        }
        Ok(())
    }

    fn attention_pool(
        &self,
        q: &Vec<f32>,
        k: &Vec<f32>,
        v: &Vec<f32>,
        out: &mut Vec<f32>,
        s: FullAttnShape,
        seqs: usize,
    ) -> Result<()> {
        check::attention_pool(q.len(), k.len(), v.len(), out.len(), &s, seqs)?;
        let (n, h, d) = (s.tokens / seqs, s.heads, s.head_dim);
        let scale = 1.0 / (d as f64).sqrt();
        let mut scores = vec![0f64; n];
        for i in 0..seqs {
            for hh in 0..h {
                let qv = &q[hh * d..][..d];
                for (j, sc) in scores.iter_mut().enumerate() {
                    *sc = dot(qv, &k[((i * n + j) * h + hh) * d..][..d]) * scale;
                }
                let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let denom: f64 = scores
                    .iter_mut()
                    .map(|sc| {
                        *sc = (*sc - max).exp();
                        *sc
                    })
                    .sum();
                for c in 0..d {
                    let acc: f64 = (0..n)
                        .map(|j| scores[j] * f64::from(v[((i * n + j) * h + hh) * d + c]))
                        .sum();
                    out[(i * h + hh) * d + c] = (acc / denom) as f32;
                }
            }
        }
        Ok(())
    }

    fn layer_norm(
        &self,
        x: &Vec<f32>,
        weight: &Vec<f32>,
        bias: &Vec<f32>,
        y: &mut Vec<f32>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        check::layer_norm(x.len(), weight.len(), bias.len(), y.len(), rows, dim)?;
        for r in 0..rows {
            let xr = &x[r * dim..(r + 1) * dim];
            let mean = xr.iter().map(|&v| f64::from(v)).sum::<f64>() / dim as f64;
            let var = xr
                .iter()
                .map(|&v| (f64::from(v) - mean).powi(2))
                .sum::<f64>()
                / dim as f64;
            let inv = 1.0 / (var + f64::from(eps)).sqrt();
            for c in 0..dim {
                y[r * dim + c] = ((f64::from(xr[c]) - mean) * inv * f64::from(weight[c])
                    + f64::from(bias[c])) as f32;
            }
        }
        Ok(())
    }

    fn add_bias(&self, x: &mut Vec<f32>, bias: &Vec<f32>, rows: usize, dim: usize) -> Result<()> {
        check::add_bias(x.len(), bias.len(), rows, dim)?;
        for r in 0..rows {
            for c in 0..dim {
                x[r * dim + c] += bias[c];
            }
        }
        Ok(())
    }

    fn snake_beta(
        &self,
        x: &mut Vec<f32>,
        alpha: &Vec<f32>,
        inv_beta: &Vec<f32>,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        check::snake_beta(x.len(), alpha.len(), inv_beta.len(), rows, dim)?;
        for r in 0..rows {
            for c in 0..dim {
                let v = f64::from(x[r * dim + c]);
                let s = (v * f64::from(alpha[c])).sin();
                x[r * dim + c] = (v + f64::from(inv_beta[c]) * s * s) as f32;
            }
        }
        Ok(())
    }

    fn gelu(&self, x: &mut Vec<f32>, len: usize, kind: GeluKind) -> Result<()> {
        check::elementwise("gelu", &[x.len()], len)?;
        for v in &mut x[..len] {
            let a = f64::from(*v);
            let g = match kind {
                GeluKind::Tanh => {
                    0.5 * a
                        * (1.0
                            + ((2.0 / std::f64::consts::PI).sqrt() * (a + 0.044715 * a * a * a))
                                .tanh())
                }
                GeluKind::Erf => 0.5 * a * (1.0 + erf(a / std::f64::consts::SQRT_2)),
            };
            *v = g as f32;
        }
        Ok(())
    }

    fn split_cols(
        &self,
        src: &Vec<f32>,
        rows: usize,
        src_cols: usize,
        outs: &mut [(&mut Vec<f32>, usize, usize)],
    ) -> Result<()> {
        let dims: Vec<(usize, usize, usize)> = outs.iter().map(|o| (o.0.len(), o.1, o.2)).collect();
        check::split_cols(src.len(), rows, src_cols, &dims)?;
        for (dst, off, cols) in outs.iter_mut() {
            for r in 0..rows {
                dst[r * *cols..(r + 1) * *cols]
                    .copy_from_slice(&src[r * src_cols + *off..r * src_cols + *off + *cols]);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn swiglu(
        &self,
        src: &Vec<f32>,
        rows: usize,
        src_cols: usize,
        gate: usize,
        up: usize,
        width: usize,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        check::swiglu(src.len(), rows, src_cols, gate, up, width, out.len())?;
        for r in 0..rows {
            for i in 0..width {
                let g = f64::from(src[r * src_cols + gate + i]);
                let u = f64::from(src[r * src_cols + up + i]);
                out[r * width + i] = (g / (1.0 + (-g).exp()) * u) as f32;
            }
        }
        Ok(())
    }

    fn concat_cols(
        &self,
        a: &Vec<f32>,
        b: &Vec<f32>,
        out: &mut Vec<f32>,
        rows: usize,
        a_cols: usize,
        b_cols: usize,
    ) -> Result<()> {
        check::concat_cols(a.len(), b.len(), out.len(), rows, a_cols, b_cols)?;
        let w = a_cols + b_cols;
        for r in 0..rows {
            out[r * w..r * w + a_cols].copy_from_slice(&a[r * a_cols..(r + 1) * a_cols]);
            out[r * w + a_cols..(r + 1) * w].copy_from_slice(&b[r * b_cols..(r + 1) * b_cols]);
        }
        Ok(())
    }

    fn top_k(
        &self,
        x: &Vec<f32>,
        rows: usize,
        row_len: usize,
        limit: usize,
        k: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        check::top_k(x.len(), rows, row_len, limit, k)?;
        Ok((0..rows)
            .map(|r| top_k_row(&x[r * row_len..r * row_len + limit], k))
            .collect())
    }

    fn log_softmax_gather(
        &self,
        x: &Vec<f32>,
        rows: usize,
        row_len: usize,
        limit: usize,
        ids: &[u32],
    ) -> Result<Vec<f32>> {
        check::log_softmax_gather(x.len(), rows, row_len, limit, ids.len())?;
        Ok((0..rows)
            .flat_map(|r| log_softmax_gather_row(&x[r * row_len..r * row_len + limit], ids))
            .collect())
    }

    fn rope_positions(&self, x: &mut Vec<f32>, positions: &[u32], s: RopePosShape) -> Result<()> {
        check::rope_positions(x.len(), positions, &s)?;
        let half = s.rotary_dim / 2;
        for t in 0..s.tokens {
            for h in 0..s.heads {
                let base = (t * s.heads + h) * s.head_dim;
                for i in 0..half {
                    let (axis, freq) = s.pair(i);
                    let (sin, cos) = (f64::from(positions[axis * s.tokens + t]) * freq).sin_cos();
                    let a = f64::from(x[base + i]);
                    let b = f64::from(x[base + i + half]);
                    x[base + i] = (a * cos - b * sin) as f32;
                    x[base + i + half] = (a * sin + b * cos) as f32;
                }
            }
        }
        Ok(())
    }

    fn rms_norm_groups(
        &self,
        x: &Vec<f32>,
        weight: &Vec<f32>,
        y: &mut Vec<f32>,
        rows: usize,
        groups: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        check::rms_norm_groups(x.len(), weight.len(), y.len(), rows, groups, dim)?;
        for r in 0..rows * groups {
            let w = &weight[(r % groups) * dim..][..dim];
            let xr = &x[r * dim..(r + 1) * dim];
            let inv = rms_inv(xr, eps);
            for c in 0..dim {
                y[r * dim + c] = (f64::from(xr[c]) * inv * f64::from(w[c])) as f32;
            }
        }
        Ok(())
    }

    fn silu(&self, x: &mut Vec<f32>, len: usize) -> Result<()> {
        check::elementwise("silu", &[x.len()], len)?;
        for v in &mut x[..len] {
            *v = silu(f64::from(*v)) as f32;
        }
        Ok(())
    }

    fn hc_mix(
        &self,
        xn: &Vec<f32>,
        gate: &Vec<f32>,
        out: &mut Vec<f32>,
        rows: usize,
        streams: usize,
        dim: usize,
    ) -> Result<()> {
        check::hc_mix(xn.len(), gate.len(), out.len(), rows, streams, dim)?;
        for r in 0..rows {
            for d in 0..dim {
                let acc: f64 = (0..streams)
                    .map(|s| {
                        let i = (r * streams + s) * dim + d;
                        f64::from(xn[i]) * sigmoid(f64::from(gate[i]))
                    })
                    .sum();
                out[r * dim + d] = (acc / streams as f64) as f32;
            }
        }
        Ok(())
    }

    fn hc_combine(
        &self,
        res: &mut Vec<f32>,
        y: &Vec<f32>,
        inject: &Vec<f32>,
        s: HcCombineShape,
    ) -> Result<()> {
        check::hc_combine(res.len(), y.len(), inject.len(), &s)?;
        for r in 0..s.rows {
            for st in 0..s.streams {
                let w = 2.0 * sigmoid(f64::from(inject[r * s.inject_ld + s.inject_col + st]));
                for d in 0..s.dim {
                    let i = (r * s.streams + st) * s.dim + d;
                    res[i] = (f64::from(res[i]) + f64::from(y[r * s.dim + d]) * w) as f32;
                }
            }
        }
        Ok(())
    }

    fn ple_gate(
        &self,
        key_n: &Vec<f32>,
        q_n: &Vec<f32>,
        value: &Vec<f32>,
        out: &mut Vec<f32>,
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
        for r in 0..rows {
            for s in 0..streams {
                let at = (r * streams + s) * dim;
                let g = dot(&key_n[at..at + dim], &q_n[at..at + dim]) / (dim as f64).sqrt();
                let gate = sigmoid(g.signum() * g.abs().max(1e-6).sqrt());
                for d in 0..dim {
                    out[at + d] = (f64::from(value[r * dim + d]) * gate) as f32;
                }
            }
        }
        Ok(())
    }

    fn conv1d_dilated_silu(
        &self,
        x: &Vec<f32>,
        weight: &Vec<f32>,
        state: &mut Vec<f32>,
        out: &mut Vec<f32>,
        s: DilatedConvShape,
    ) -> Result<()> {
        check::conv1d_dilated(x.len(), weight.len(), state.len(), out.len(), &s)?;
        let (c, hist) = (s.channels, s.state_rows());
        // u = [state; x], rows of `c` channels.
        let mut u = state[..hist * c].to_vec();
        u.extend_from_slice(&x[..s.tokens * c]);
        for t in 0..s.tokens {
            for ch in 0..c {
                let acc: f64 = (0..s.width)
                    .map(|j| {
                        f64::from(weight[j * c + ch]) * f64::from(u[(t + j * s.dilation) * c + ch])
                    })
                    .sum();
                out[t * c + ch] = silu(acc) as f32;
            }
        }
        state[..hist * c].copy_from_slice(&u[s.tokens * c..]);
        Ok(())
    }

    fn prev_gate(
        &self,
        packed: &Vec<f32>,
        bias: &Vec<f32>,
        out: &mut Vec<f32>,
        s: PrevGateShape,
    ) -> Result<()> {
        check::prev_gate(packed.len(), bias.len(), out.len(), &s)?;
        let r = s.rank;
        for row in 0..s.rows {
            let o = &mut out[row * r..(row + 1) * r];
            if row % s.block == 0 {
                o.fill(0.0);
                continue;
            }
            let (cur, prev) = (&packed[row * 3 * r..], &packed[(row - 1) * 3 * r..]);
            for (j, oj) in o.iter_mut().enumerate() {
                let g = sigmoid(f64::from(cur[j]) + f64::from(prev[r + j]) + f64::from(bias[j]));
                *oj = (g * f64::from(prev[2 * r + j])) as f32;
            }
        }
        Ok(())
    }

    fn rms_residual_add(
        &self,
        x: &mut Vec<f32>,
        delta: &Vec<f32>,
        rms: &mut Vec<f32>,
        s: RmsResidualShape,
    ) -> Result<()> {
        check::rms_residual(x.len(), delta.len(), rms.len(), &s)?;
        let c = s.cols;
        for row in 0..s.rows {
            let xr = &mut x[row * c..(row + 1) * c];
            let ms = xr.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / c as f64;
            let scale = ms.sqrt();
            rms[row] = scale as f32;
            if row % s.block == 0 {
                continue;
            }
            for (v, &d) in xr.iter_mut().zip(&delta[row * c..(row + 1) * c]) {
                *v = (f64::from(*v) + scale * f64::from(d)) as f32;
            }
        }
        Ok(())
    }

    fn sigmoid_scale_rows(&self, x: &mut Vec<f32>, gate: &Vec<f32>, s: RowGateShape) -> Result<()> {
        check::row_gate(x.len(), gate.len(), &s)?;
        for r in 0..s.rows {
            let g = sigmoid(f64::from(gate[s.gate_offset + r * s.gate_stride]));
            for v in &mut x[r * s.dim..(r + 1) * s.dim] {
                *v = (f64::from(*v) * g) as f32;
            }
        }
        Ok(())
    }

    fn moe_route(
        &self,
        logits: &Vec<f32>,
        ids: &mut Vec<f32>,
        weights: &mut Vec<f32>,
        mut counts: Option<&mut Vec<f32>>,
        s: MoeRouteShape,
    ) -> Result<()> {
        check::moe_route(
            logits.len(),
            ids.len(),
            weights.len(),
            counts.as_ref().map(|c| c.len()),
            &s,
        )?;
        for r in 0..s.rows {
            let row = &logits[r * s.row_len..][..s.experts];
            // Softmax is monotonic, so the k most probable are the k largest logits; the full
            // softmax denominator cancels in the renormalisation.
            let top = top_k_row(row, s.k);
            let max = f64::from(top[0].1);
            let p: Vec<f64> = top
                .iter()
                .map(|&(_, l)| (f64::from(l) - max).exp())
                .collect();
            let sum: f64 = p.iter().sum();
            for (j, (&(e, _), pj)) in top.iter().zip(&p).enumerate() {
                ids[r * s.k + j] = f32::from_bits(e);
                weights[r * s.k + j] = (pj / sum) as f32;
                if let Some(c) = counts.as_deref_mut() {
                    c[e as usize] += 1.0;
                }
            }
        }
        Ok(())
    }

    fn moe_experts(
        &self,
        x: &Vec<f32>,
        ids: &Vec<f32>,
        weights: &Vec<f32>,
        bank: &ExpertBank<'_, Vec<f32>>,
        y: &mut Vec<f32>,
        _scratch: &mut Vec<f32>,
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
        let (hidden, width) = (bank.hidden(), bank.width());
        let decode = |e: usize, m: &ExpertMatrix| -> Result<Vec<f32>> {
            let slot = bank.map[e].to_bits() as i32;
            let (src, at) = if slot >= 0 {
                (bank.slots, slot as usize * bank.slot_bytes)
            } else {
                (bank.records, e * bank.record_bytes)
            };
            let record = &as_bytes(src)[at..][..bank.record_bytes];
            decode_rows(m.format, &record[m.offset..], m.rows, m.k, 0, m.rows)
        };
        for r in 0..rows {
            let xr = &x[r * hidden..(r + 1) * hidden];
            let mut acc = vec![0f64; hidden];
            for j in 0..k {
                let e = ids[r * k + j].to_bits() as usize;
                if e >= bank.experts {
                    return Err(velox_core::Error::Shape(format!(
                        "moe_experts: expert {e} of {}",
                        bank.experts
                    )));
                }
                let (gate, up, down) = (
                    decode(e, &bank.gate)?,
                    decode(e, &bank.up)?,
                    decode(e, &bank.down)?,
                );
                let h: Vec<f32> = (0..width)
                    .map(|i| {
                        let g = dot(xr, &gate[i * hidden..(i + 1) * hidden]);
                        (silu(g) * dot(xr, &up[i * hidden..(i + 1) * hidden])) as f32
                    })
                    .collect();
                let w = f64::from(weights[r * k + j]);
                for (c, a) in acc.iter_mut().enumerate() {
                    *a += w * dot(&h, &down[c * width..(c + 1) * width]);
                }
            }
            for (c, a) in acc.into_iter().enumerate() {
                y[r * hidden + c] = a as f32;
            }
        }
        Ok(())
    }

    fn qsa_pool(
        &self,
        raw: Option<&Vec<f32>>,
        weight: &Vec<f32>,
        positions: Option<&Vec<f32>>,
        pooled: &mut Vec<f32>,
        s: QsaPoolShape,
    ) -> Result<()> {
        check::qsa_pool(
            raw.map_or(pooled.len(), Vec::len),
            weight.len(),
            positions.map(Vec::len),
            pooled.len(),
            &s,
        )?;
        // In place: blocks read only their own rows and write their own last row
        // (check::qsa_pool_in_place), so reading a copy taken up front gives the same result.
        let snapshot;
        let raw = match raw {
            Some(r) => r,
            None => {
                check::qsa_pool_in_place(&s)?;
                snapshot = pooled.clone();
                &snapshot
            }
        };
        let (d, half) = (s.dim, s.rotary_dim / 2);
        for (i, b) in (s.block0..s.block0 + s.blocks).enumerate() {
            // Position of pair j's axis.
            let pos = |j: usize| -> i64 {
                match positions {
                    Some(p) => i64::from(p[(j % s.axes) * s.blocks + i].to_bits() as i32),
                    None => (b * s.ratio) as i64 + s.pos_delta,
                }
            };
            if let Some(p) = positions {
                for a in 0..s.axes {
                    if (p[a * s.blocks + i].to_bits() as i32) < 0 {
                        return Err(velox_core::Error::Shape(format!(
                            "qsa_pool: block {b} has a negative position"
                        )));
                    }
                }
            }
            let row = |p: usize| s.raw_offset + p * s.raw_stride;
            let out = s.pooled_offset + b * s.pooled_stride;
            if s.bf16 {
                // NInfer's indexer: f32 mean, bf16, f32 norm, f32 rotation, bf16.
                let inv_ratio = 1.0f32 / s.ratio as f32;
                let mut x: Vec<f32> = (0..d)
                    .map(|c| {
                        let mut acc = 0.0f32;
                        for i in 0..s.ratio {
                            acc += cache_at(raw, row(b * s.ratio + i) + c, true) * inv_ratio;
                        }
                        bf16_to_f32(f32_to_bf16(acc))
                    })
                    .collect();
                let ss: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let variance = ss as f32 * (1.0 / d as f32);
                let inv = (1.0 / f64::from(variance + s.eps).sqrt()) as f32;
                for (c, v) in x.iter_mut().enumerate() {
                    *v = (*v * inv) * weight[c];
                }
                for j in 0..half {
                    let (sin, cos) = qsa_sincos(s.theta, j, half, pos(j));
                    let (a, c) = (x[j], x[j + half]);
                    x[j] = a * cos - c * sin;
                    x[j + half] = c * cos + a * sin;
                }
                for (c, v) in x.into_iter().enumerate() {
                    set_bf16(pooled, out + c, v);
                }
            } else {
                let mean: Vec<f64> = (0..d)
                    .map(|c| {
                        (0..s.ratio)
                            .map(|i| f64::from(cache_at(raw, row(b * s.ratio + i) + c, false)))
                            .sum::<f64>()
                            / s.ratio as f64
                    })
                    .collect();
                let ms = mean.iter().map(|v| v * v).sum::<f64>() / d as f64;
                let inv = 1.0 / (ms + f64::from(s.eps)).sqrt();
                let mut v: Vec<f64> = (0..d)
                    .map(|c| mean[c] * inv * f64::from(weight[c]))
                    .collect();
                for j in 0..half {
                    let freq = f64::from(s.theta).powf(-2.0 * j as f64 / s.rotary_dim as f64);
                    let (sin, cos) = (pos(j) as f64 * freq).sin_cos();
                    let (a, c) = (v[j], v[j + half]);
                    v[j] = a * cos - c * sin;
                    v[j + half] = a * sin + c * cos;
                }
                for (c, val) in v.into_iter().enumerate() {
                    pooled[out + c] = val as f32;
                }
            }
        }
        Ok(())
    }

    fn store_rows_bf16(&self, src: &Vec<f32>, dst: &mut Vec<f32>, s: StoreRowsShape) -> Result<()> {
        check::store_rows_bf16(src.len(), dst.len(), &s)?;
        for t in 0..s.rows {
            let at = s.offset + (s.row0 + t) * s.stride;
            for c in 0..s.dim {
                set_bf16(dst, at + c, src[t * s.dim + c]);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn kv_gather(
        &self,
        k: &Vec<f32>,
        v: &Vec<f32>,
        k_far: &Vec<f32>,
        v_far: &Vec<f32>,
        sel: &Vec<f32>,
        k_out: &mut Vec<f32>,
        v_out: &mut Vec<f32>,
        sel_out: &mut Vec<f32>,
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
        let w = s.row_slots;
        for i in 0..s.out_rows() {
            let p = sel[i].to_bits() as i32;
            if p < 0 {
                sel_out[i] = sel[i];
                continue;
            }
            let p = p as usize;
            if p >= s.rows {
                return Err(velox_core::Error::Shape(format!(
                    "kv_gather: entry {i} names row {p} of {}",
                    s.rows
                )));
            }
            let (ks, vs, r) = if p < s.split { (k_far, v_far, p) } else { (k, v, p) };
            k_out[i * w..][..w].copy_from_slice(&ks[r * w..][..w]);
            v_out[i * w..][..w].copy_from_slice(&vs[r * w..][..w]);
            sel_out[i] = f32::from_bits(i as u32);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_embed(
        &self,
        table: &Vec<f32>,
        lut: &Vec<f32>,
        ctl: &Vec<f32>,
        ids: &Vec<f32>,
        ids_offset: usize,
        hist_in: &Vec<f32>,
        hist_out: &mut Vec<f32>,
        out: &mut Vec<f32>,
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
        let bytes = as_bytes(table);
        let heads = s.heads();
        let m = [0, 1, 2].map(|i| ple_ctl_word(ctl, i));
        // hist ++ ids, as u64.
        let seq: Vec<u64> = hist_in[..2]
            .iter()
            .chain(&ids[ids_offset..ids_offset + s.tokens])
            .map(|v| u64::from(v.to_bits()))
            .collect();
        let eos = u64::from(s.eos);
        let rows = (s.shards * s.shard_rows) as u64;
        for t in 0..s.tokens {
            let (o, p, x) = (seq[t], seq[t + 1], seq[t + 2]);
            let o = if p == eos { eos } else { o };
            let u2 = x.wrapping_mul(m[0]) ^ p.wrapping_mul(m[1]);
            let u3 = u2 ^ o.wrapping_mul(m[2]);
            for h in 0..heads {
                let u = if h < s.heads_per_ngram { u2 } else { u3 };
                let vocab = ple_ctl_word(ctl, 3 + h);
                let offset = ple_ctl_word(ctl, 3 + heads + h);
                let r = offset.wrapping_add(ple_head_index(u, vocab));
                let dst = &mut out[t * s.width() + h * s.row_dim..][..s.row_dim];
                if r >= rows {
                    dst.fill(0.0);
                    continue;
                }
                let (shard, l) = (
                    (r / s.shard_rows as u64) as usize,
                    (r % s.shard_rows as u64) as usize,
                );
                let at = if s.page_map_bytes > 0 {
                    // Paged: the page's cache slot from the map at the start of the table.
                    let page = shard * s.pages_per_shard() + l / s.rows_per_page;
                    let slot = u32::from_le_bytes(
                        bytes[4 * page..4 * page + 4].try_into().expect("4 bytes"),
                    );
                    if slot == PleEmbedShape::ABSENT || slot as usize >= s.cache_pages {
                        dst.fill(0.0);
                        continue;
                    }
                    s.page_map_bytes
                        + slot as usize * PleEmbedShape::PAGE
                        + (l % s.rows_per_page) * s.row_bytes
                } else {
                    shard * s.shard_stride
                        + (l / s.rows_per_page) * PleEmbedShape::PAGE
                        + (l % s.rows_per_page) * s.row_bytes
                };
                let row = &bytes[at..at + s.row_bytes];
                for (i, v) in dst.iter_mut().enumerate() {
                    let code = (row[i / 2] >> (4 * (i % 2))) & 15;
                    let scale = row[s.row_dim / 2 + i / 16].min(126);
                    *v = lut[(shard * 127 + usize::from(scale)) * 16 + usize::from(code)];
                }
            }
        }
        hist_out[0] = f32::from_bits(seq[s.tokens] as u32);
        hist_out[1] = f32::from_bits(seq[s.tokens + 1] as u32);
        Ok(())
    }

    fn qsa_select(
        &self,
        q: &Vec<f32>,
        pooled: &Vec<f32>,
        sel: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
        s: QsaSelectShape,
    ) -> Result<()> {
        check::qsa_select(q.len(), pooled.len(), sel.len(), scratch.len(), &s)?;
        let (d, len) = (s.dim, s.sel_len());
        let top_blocks = s.budget / s.ratio;
        let nblocks = s.complete_blocks(s.tokens - 1);
        let rows: Vec<Vec<f32>> = (0..nblocks)
            .map(|b| {
                let at = s.pooled_offset + b * s.pooled_stride;
                (0..d).map(|c| cache_at(pooled, at + c, s.bf16)).collect()
            })
            .collect();
        for t in 0..s.tokens {
            let nc = s.complete_blocks(t);
            let mut scored: Vec<(f64, usize)> = (0..nc)
                .map(|b| {
                    let sum: f64 = (0..s.heads)
                        .map(|h| dot(&q[(t * s.heads + h) * d..][..d], &rows[b]).max(0.0))
                        .sum();
                    (sum / (d as f64).sqrt(), b)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut blocks: Vec<usize> = scored.iter().take(top_blocks).map(|&(_, b)| b).collect();
            blocks.sort_unstable();
            let mut positions: Vec<usize> = blocks
                .iter()
                .flat_map(|&b| b * s.ratio..(b + 1) * s.ratio)
                .collect();
            positions.extend(nc * s.ratio..=s.pos0 + t);
            let row = &mut sel[t * len..(t + 1) * len];
            for (i, slot) in row.iter_mut().enumerate() {
                *slot = f32::from_bits(positions.get(i).map_or(-1i32, |&p| p as i32) as u32);
            }
        }
        Ok(())
    }

    fn qsa_select_windows(
        &self,
        q: &Vec<f32>,
        pooled: &Vec<f32>,
        sel: &mut Vec<f32>,
        _scratch: &mut Vec<f32>,
        s: QsaSelectShape,
        wlen: usize,
        wshift: usize,
    ) -> Result<()> {
        if wlen == 0 || s.tokens % wlen != 0 || wshift < wlen || wshift % s.ratio != 0 {
            return Err(velox_core::Error::Shape("qsa_select_windows: bad windows".into()));
        }
        // Each query as `qsa_select` would select it alone after the prefix (token j of its window
        // at logical position pos0 + j), its window's blocks and rows read and written physical.
        let (d, len) = (s.dim, s.sel_len());
        let top_blocks = s.budget / s.ratio;
        let (b0, wb) = (s.pos0 / s.ratio, wshift / s.ratio);
        let row = |b: usize| -> Vec<f32> {
            let at = s.pooled_offset + b * s.pooled_stride;
            (0..d).map(|c| cache_at(pooled, at + c, s.bf16)).collect()
        };
        for r in 0..s.tokens {
            let (w, j) = (r / wlen, r % wlen);
            let phys_b = |b: usize| if b < b0 { b } else { b + w * wb };
            let phys = |p: usize| if p < s.pos0 { p } else { p + w * wshift };
            let nc = (s.pos0 + j + 1) / s.ratio;
            let mut scored: Vec<(f64, usize)> = (0..nc)
                .map(|b| {
                    let pr = row(phys_b(b));
                    let sum: f64 = (0..s.heads)
                        .map(|h| dot(&q[(r * s.heads + h) * d..][..d], &pr).max(0.0))
                        .sum();
                    (sum / (d as f64).sqrt(), b)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut blocks: Vec<usize> = scored.iter().take(top_blocks).map(|&(_, b)| b).collect();
            blocks.sort_unstable();
            let mut positions: Vec<usize> = blocks
                .iter()
                .flat_map(|&b| b * s.ratio..(b + 1) * s.ratio)
                .collect();
            positions.extend(nc * s.ratio..=s.pos0 + j);
            let out = &mut sel[r * len..(r + 1) * len];
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = f32::from_bits(positions.get(i).map_or(-1i32, |&p| phys(p) as i32) as u32);
            }
        }
        Ok(())
    }

    fn attention_sparse(
        &self,
        q: &Vec<f32>,
        k: &Vec<f32>,
        v: &Vec<f32>,
        sel: &Vec<f32>,
        sel_len: usize,
        out: &mut Vec<f32>,
        s: AttnShape,
    ) -> Result<()> {
        check::attention_sparse(q.len(), k.len(), v.len(), sel.len(), sel_len, out.len(), &s)?;
        if s.kv != KvFormat::F32 {
            let rows = s.kv_len() * s.kv_heads;
            let kd = decode_cache(s.kv, as_bytes(k), rows, s.head_dim, false);
            let vd = decode_cache(s.kv, as_bytes(v), rows, s.head_dim, true);
            let f32_shape = AttnShape {
                kv: KvFormat::F32,
                ..s
            };
            return self.attention_sparse(q, &kd, &vd, sel, sel_len, out, f32_shape);
        }
        let d = s.head_dim;
        let group = s.heads / s.kv_heads;
        let scale = f64::from(s.scale());
        for t in 0..s.tokens {
            let visible = s.pos0 + t + 1;
            let mut keys = Vec::with_capacity(sel_len);
            for &e in &sel[t * sel_len..(t + 1) * sel_len] {
                let p = e.to_bits() as i32;
                if p < 0 {
                    continue;
                }
                if p as usize >= visible {
                    return Err(velox_core::Error::Shape(format!(
                        "attention_sparse: token {t} selects position {p}, sees {visible}"
                    )));
                }
                keys.push(p as usize);
            }
            for h in 0..s.heads {
                let kvh = h / group;
                let qv = &q[(t * s.heads + h) * d..][..d];
                let scores: Vec<f64> = keys
                    .iter()
                    .map(|&j| dot(qv, &k[(j * s.kv_heads + kvh) * d..][..d]) * scale)
                    .collect();
                let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let p: Vec<f64> = scores.iter().map(|sc| (sc - max).exp()).collect();
                let denom: f64 = p.iter().sum();
                let o = &mut out[(t * s.heads + h) * d..][..d];
                for (c, oc) in o.iter_mut().enumerate() {
                    let acc: f64 = keys
                        .iter()
                        .zip(&p)
                        .map(|(&j, pj)| pj * f64::from(v[(j * s.kv_heads + kvh) * d + c]))
                        .sum();
                    *oc = (acc / denom) as f32;
                }
            }
        }
        Ok(())
    }
}

/// `1 / sqrt(mean(x²) + eps)` in f64.
/// Element `i` of a cache of f32 elements, or of bf16 elements (two per slot, low half first).
fn cache_at(buf: &[f32], i: usize, bf16: bool) -> f32 {
    if bf16 {
        let w = buf[i / 2].to_bits();
        bf16_to_f32((w >> (16 * (i % 2))) as u16)
    } else {
        buf[i]
    }
}

/// Stores `v` as bf16 (RNE) at element `i` of a bf16 cache.
fn set_bf16(buf: &mut [f32], i: usize, v: f32) {
    let w = buf[i / 2].to_bits();
    let sh = 16 * (i % 2);
    let w = (w & !(0xffff << sh)) | u32::from(f32_to_bf16(v)) << sh;
    buf[i / 2] = f32::from_bits(w);
}

/// NInfer's QSA indexer rotation coefficients of pair `j` (of `half`) at `pos`: the f64 phase
/// `pos · theta^(-j/half)` reduced to [-π, π] (ties-to-even multiple of 2π), rounded to f32, then
/// its sine and cosine rounded to f32 (f64 sin/cos of the phase past the i32 range).
pub fn qsa_sincos(theta: f32, j: usize, half: usize, pos: i64) -> (f32, f32) {
    // The f64 values of NInfer's literals (the nearest doubles to 1/2π and 2π).
    const INV_TWO_PI: f64 = std::f64::consts::FRAC_1_PI * 0.5;
    const TWO_PI: f64 = std::f64::consts::TAU;
    let freq = f64::from(theta).powf(-(j as f64) / half as f64);
    let phase = pos as f64 * freq;
    if phase <= 2_147_483_647.0 {
        let reduced = (phase - (phase * INV_TWO_PI).round_ties_even() * TWO_PI) as f32;
        let (s, c) = f64::from(reduced).sin_cos();
        (s as f32, c as f32)
    } else {
        let (s, c) = phase.sin_cos();
        (s as f32, c as f32)
    }
}

fn rms_inv(x: &[f32], eps: f32) -> f64 {
    let ms = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    1.0 / (ms + f64::from(eps)).sqrt()
}

/// f64 error function: Maclaurin series below 2.5, erfc continued fraction above (both ~1e-15).
fn erf(x: f64) -> f64 {
    // Series for |x| < 2.5, continued fraction for the tail; both accurate to ~1e-15.
    let ax = x.abs();
    let r = if ax < 2.5 {
        let (mut term, mut sum, x2) = (ax, ax, ax * ax);
        let mut n = 0.0;
        while term.abs() > 1e-17 * sum.abs() {
            n += 1.0;
            term *= -x2 / n;
            sum += term / (2.0 * n + 1.0);
        }
        2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
        // erfc continued fraction (Lentz), then erf = 1 - erfc.
        let mut f = ax;
        for k in (1..60).rev() {
            f = ax + (k as f64 / 2.0) / f;
        }
        1.0 - (-ax * ax).exp() / (std::f64::consts::PI.sqrt() * f)
    };
    if x < 0.0 {
        -r
    } else {
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use velox_core::WeightFormat;

    #[test]
    fn erf_reference_values() {
        for (x, want) in [
            (0.0, 0.0),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (-2.0, -0.995_322_265_018_952_7),
            (3.0, 0.999_977_909_503_001_4),
        ] {
            assert!((erf(x) - want).abs() < 1e-13, "erf({x}) = {}", erf(x));
        }
    }

    #[test]
    fn matmul_small() {
        let b = CpuBackend;
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // [2,3]
        let w = vec![1.0, 0.0, 0.0, 0.0, 1.0, 1.0]; // [2,3]
        let mut y = vec![0.0; 4];
        b.matmul(&x, &w, &mut y, 2, 2, 3).unwrap();
        assert_eq!(y, vec![1.0, 5.0, 4.0, 11.0]);
    }

    #[test]
    fn linear_bf16_matches_matmul() {
        let b = CpuBackend;
        // W = [[1, 2], [-0.5, 3]] as bf16 words.
        let words: [u16; 4] = [0x3f80, 0x4000, 0xbf00, 0x4040];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let wb = b.upload_bytes(&bytes).unwrap();
        let view = WeightView::full(&wb, WeightFormat::Bf16, 2, 2);
        let mut y = vec![0.0; 2];
        b.linear(&vec![1.0, 1.0], &view, &mut y, 1).unwrap();
        assert_eq!(y, vec![3.0, 2.5]);
        let mut e = vec![0.0; 2];
        b.embed(&[1], &view, &mut e).unwrap();
        assert_eq!(e, vec![-0.5, 3.0]);
    }

    #[test]
    fn single_key_attention_returns_value() {
        let b = CpuBackend;
        let s = AttnShape {
            tokens: 1,
            heads: 2,
            kv_heads: 1,
            head_dim: 2,
            pos0: 0,
            kv: KvFormat::F32,
        };
        let mut out = vec![0.0; 4];
        b.attention(
            &vec![1.0, 2.0, -3.0, 0.5],
            &vec![0.3, 0.7],
            &vec![4.0, -1.0],
            &mut out,
            s,
        )
        .unwrap();
        assert_eq!(out, vec![4.0, -1.0, 4.0, -1.0]);
    }

    #[test]
    fn quantized_cache_attention_matches_decoded_rows() {
        let b = CpuBackend;
        let mut rng = velox_core::rng::Rng::new(4);
        let (kv_heads, d, pos0, tokens) = (2, 64, 5, 3);
        let n = (pos0 + tokens) * kv_heads * d;
        let (k, v) = (rng.vec(n, 2.0), rng.vec(n, 1.0));
        let q = rng.vec(tokens * 4 * d, 2.0);
        for fmt in KvFormat::ALL {
            let slots = fmt.cache_slots(pos0 + tokens, kv_heads, d).unwrap();
            let (mut kc, mut vc) = (vec![0.0; slots], vec![0.0; slots]);
            // Two stores: a prefill chunk, then the verify window.
            for (p, t) in [(0, pos0), (pos0, tokens)] {
                let rows = p * kv_heads * d..(p + t) * kv_heads * d;
                let st = KvStoreShape {
                    tokens: t,
                    kv_heads,
                    head_dim: d,
                    pos0: p,
                    format: fmt,
                };
                b.kv_store(
                    &k[rows.clone()].to_vec(),
                    &v[rows].to_vec(),
                    &mut kc,
                    &mut vc,
                    st,
                )
                .unwrap();
            }
            let s = AttnShape {
                tokens,
                heads: 4,
                kv_heads,
                head_dim: d,
                pos0,
                kv: fmt,
            };
            let mut got = vec![0.0; q.len()];
            b.attention(&q, &kc, &vc, &mut got, s).unwrap();
            let rows = (pos0 + tokens) * kv_heads;
            let kd = decode_cache(fmt, as_bytes(&kc), rows, d, false);
            let vd = decode_cache(fmt, as_bytes(&vc), rows, d, true);
            let mut want = vec![0.0; q.len()];
            let f = AttnShape {
                kv: KvFormat::F32,
                ..s
            };
            b.attention(&q, &kd, &vd, &mut want, f).unwrap();
            assert_eq!(got, want, "{fmt}");
            // Quantization error stays small next to the f32 reference.
            let mut exact = vec![0.0; q.len()];
            b.attention(&q, &k, &v, &mut exact, f).unwrap();
            let err = got
                .iter()
                .zip(&exact)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(err < 0.5, "{fmt}: {err}");
        }
    }

    #[test]
    fn partial_rope_leaves_tail_untouched() {
        let b = CpuBackend;
        let mut x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        b.rope(
            &mut x,
            RopeShape {
                tokens: 1,
                heads: 1,
                head_dim: 6,
                rotary_dim: 4,
                pos0: 3,
                theta: 10_000.0,
            },
        )
        .unwrap();
        assert_eq!(&x[4..], &[5.0, 6.0]);
        assert_ne!(x[0], 1.0);
    }

    #[test]
    fn conv_state_carries_across_calls() {
        let b = CpuBackend;
        let s = ConvShape {
            tokens: 1,
            channels: 1,
            width: 3,
            row0: 0,
        };
        let w = vec![1.0, 1.0, 1.0];
        let mut state = vec![0.0; 2];
        let mut out = vec![0.0; 1];
        for x in [1.0f32, 2.0, 3.0] {
            b.conv1d_silu(&vec![x], &w, &mut state, &mut out, s)
                .unwrap();
        }
        // Last output sums 1 + 2 + 3 before SiLU.
        assert!((f64::from(out[0]) - silu(6.0)).abs() < 1e-6);
        assert_eq!(state, vec![2.0, 3.0]);
    }

    #[test]
    fn gdn_first_step_from_zero_state() {
        // With S = 0: S' = β v ⊗ k̂ and o = S' q̂ / sqrt(dk) = β v (k̂·q̂) / sqrt(dk).
        let b = CpuBackend;
        let s = GdnShape {
            tokens: 1,
            k_heads: 1,
            v_heads: 1,
            k_dim: 2,
            v_dim: 2,
            row0: 0,
        };
        let qkv = vec![1.0, 0.0, 1.0, 0.0, 2.0, -4.0];
        let ab = vec![0.0, 0.0]; // β = 0.5
        let mut state = vec![0.0; 4];
        let mut out = vec![0.0; 2];
        b.gated_delta_net(&qkv, &ab, &vec![0.0], &vec![0.0], &mut state, &mut out, s)
            .unwrap();
        let kq = 1.0 / (1.0 + 1e-6); // both normalised vectors are (1/sqrt(1+1e-6), 0)
        let want = [0.5 * 2.0 * kq / 2f64.sqrt(), 0.5 * -4.0 * kq / 2f64.sqrt()];
        assert!(
            (f64::from(out[0]) - want[0]).abs() < 1e-6
                && (f64::from(out[1]) - want[1]).abs() < 1e-6,
            "{out:?}"
        );
    }
}
