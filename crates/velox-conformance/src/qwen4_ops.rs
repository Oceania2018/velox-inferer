//! Qwen4-35B-A3B ops: QSA caches as strided bf16 rows of a paged buffer (`store_rows_bf16`,
//! `qsa_pool` with 1-D offset or MRoPE positions, `qsa_select`), the PLE n-gram NF4 lookup
//! (`ple_embed`), and the decode-step ops recorded in a graph and replayed at another position on
//! other caches; the fused hyper-connection pre-mix (`hc_lo`, `hc_mix_up`).

use velox_core::backend::{
    ple_hash_ctl, ActQuant, AttnShape, Backend, ConvShape, GdnShape, HcCombineIn, HcCombineShape,
    HcPreShape, KvGatherShape, PleEmbedShape, QsaPoolShape, QsaSelectShape, StoreRowsShape, WeightView,
    GRAPH_STATIC,
};
use velox_core::format::{bf16_to_f32, f32_to_bf16, nf4_lut};
use velox_core::quant::quantize_activations;
use velox_core::{graph_kv_index, KvFormat, Op, Result, WeightFormat};
use velox_cpu::CpuBackend;

use crate::{fetch, max_err, random_weight, Rng, Suite};

/// The Qwen4-35B-A3B op cases.
pub(crate) fn cases<B: Backend>(s: &mut Suite<'_, B>) -> Result<()> {
    // QSA selection over a bf16 pooled cache inside a paged buffer, and a strided f32 one.
    // The last is a prefill chunk past the budget (tiled scoring, ragged tiles).
    for (tokens, pos0, budget) in [
        (5, 0, 64),
        (1, 900, 256),
        (40, 230, 128),
        (3, 2100, 2048),
        (301, 3001, 2048),
    ] {
        s.qsa_select_cache(QsaSelectShape {
            pooled_offset: 24,
            pooled_stride: 200,
            bf16: true,
            ..QsaSelectShape::dense_cache(tokens, 4, 128, pos0, 4, budget)
        })?;
    }
    // A prefill chunk past the budget, on its own seed (the cases after it keep their inputs), then
    // with rows that repeat: every selection is then decided by ties.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0x95a7));
    let wide = |pos0| QsaSelectShape {
        pooled_offset: 3 * 1024,
        pooled_stride: 4 * 1024,
        bf16: true,
        ..QsaSelectShape::dense_cache(1100, 4, 128, pos0, 4, 2048)
    };
    s.qsa_select_cache(wide(4000))?;
    s.qsa_select_rows(wide(1500), 40)?;
    s.rng = rng;
    s.qsa_select_cache(QsaSelectShape {
        pooled_offset: 3,
        pooled_stride: 41,
        ..QsaSelectShape::dense_cache(7, 3, 40, 61, 3, 30)
    })?;
    // Qwen4-35B-A3B decode and speculative-verify widths over long contexts (the index cache's
    // pooled rows: offset 3 rows, stride 4 rows of 1024): selections of 512 of up to ~8K blocks,
    // rows on both sides of the budget (pos0 2044: 511..513 blocks), and repeated pooled rows
    // whose equal scores the selection breaks toward the lower block.
    for (tokens, pos0, distinct) in [
        (1, 20000, 0),
        (8, 20001, 0),
        (16, 30001, 0),
        (8, 2044, 0),
        (8, 600, 0),
        (7, 9000, 0),
        (8, 20001, 7),
        (16, 4100, 3),
    ] {
        s.qsa_select_rows(
            QsaSelectShape {
                pooled_offset: 3 * 1024,
                pooled_stride: 4 * 1024,
                bf16: true,
                ..QsaSelectShape::dense_cache(tokens, 4, 128, pos0, 4, 2048)
            },
            distinct,
        )?;
    }
    // Qwen4-35B-A3B: QSA caches as strided rows of a paged buffer, f32 and bf16, 1-D positions
    // (with a rope_delta) and 3-axis interleaved MRoPE positions of each block's first token.
    for bf16 in [false, true] {
        for (block0, blocks, layout, pos) in [
            (0, 1, (0, 128, 0, 128), PoolPos::Delta(0)),
            (5, 70, (16, 160, 8, 136), PoolPos::Delta(0)),
            (12, 40, (7, 131, 5, 129), PoolPos::Delta(-37)),
            (9, 33, (16, 160, 8, 136), PoolPos::Axes(3)),
            (2000, 3, (0, 256, 64, 256), PoolPos::Delta(1234)),
        ] {
            s.qsa_pool_cache(block0, blocks, 128, 64, bf16, layout, pos)?;
        }
        // In place, as Qwen4's index cache: raw rows of 144 bf16 (an NVFP4 K/V row's width), the
        // pooled key on each block's last row; offsets, MRoPE positions and a lone block.
        for (block0, blocks, raw, pos) in [
            (0, 1, (0, 128), PoolPos::Delta(0)),
            (5, 70, (0, 144), PoolPos::Delta(0)),
            (12, 40, (8, 136), PoolPos::Delta(-37)),
            (9, 33, (0, 144), PoolPos::Axes(3)),
            (2000, 3, (0, 272), PoolPos::Delta(1234)),
        ] {
            s.qsa_pool_in_place(block0, blocks, 128, 64, bf16, raw, pos)?;
        }
    }
    for (rows, dim, row0, stride, offset) in [
        (1, 128, 77, 136, 4),
        (37, 128, 5, 128, 0),
        (9, 40, 3, 45, 1),
    ] {
        s.store_rows_bf16(StoreRowsShape {
            rows,
            dim,
            row0,
            stride,
            offset,
        })?;
    }
    // PLE: the 128-wide table (72-byte rows, 8-byte aligned), a shard stride that only keeps
    // 4-byte alignment, a 160-wide table (90-byte rows, byte path), pinned host memory.
    s.ple_embed(1, 128, 3, 200, 16, false)?;
    s.ple_embed(37, 128, 3, 200, 4, true)?;
    s.ple_embed(9, 160, 2, 130, 3, true)?;
    s.ple_embed(300, 128, 4, 1000, 8, true)?;
    // Paged tables (the n-gram cache in system RAM): 72-byte rows, and 90-byte rows (byte path).
    s.ple_embed_paged(37, 128, 3, 200, 5)?;
    s.ple_embed_paged(300, 128, 4, 1000, 0)?;
    s.ple_embed_paged(9, 160, 2, 130, 2)?;
    s.qsa_graph_replay()?;
    // Streamed KV: selected rows gathered into a compact pair, rows below the split from a far
    // pair in pinned host memory (or on the device). Qwen4-35B-A3B NVFP4 rows (72 slots: 16-byte
    // words) at decode and verify widths, with the split below, inside and above the selection;
    // an odd row (4-byte words); then a graph step replayed on another session and split. On
    // their own seed, so the cases after them keep their data.
    let rng = std::mem::replace(&mut s.rng, velox_core::rng::Rng::new(0x6a7e));
    for (tokens, sel_len, row_slots, rows, split, host) in [
        (1, 2051, 72, 30000, 0, true),
        (1, 2051, 72, 30000, 21000, true),
        (8, 2051, 72, 30000, 30000, true),
        (16, 131, 72, 900, 450, true),
        (3, 67, 72, 500, 250, false),
        (5, 33, 13, 300, 120, true),
    ] {
        s.kv_gather(KvGatherShape {
            tokens,
            sel_len,
            row_slots,
            rows,
            split,
        }, host)?;
    }
    s.kv_gather_graph_replay()?;
    s.rng = rng;
    // Fused hyper-connection pre-mix: the Qwen4-35B-A3B shape (4 streams of 2048, rank 256, FP8
    // down / up, bf16 inject) at decode and verify widths; odd shapes and formats on views inside
    // larger parents (ragged row groups, 5 streams, no inject); a dim (48) and a width (20 rows)
    // outside the fused kernels (the unfused fallback).
    const F8: WeightFormat = WeightFormat::Fp8RowBf16;
    const B16: WeightFormat = WeightFormat::Bf16;
    for rows in [1, 8, 16] {
        let comb = Some((4, 0));
        s.hc_pre(
            rows,
            4,
            2048,
            256,
            (F8, 0),
            Some((B16, 4, 0)),
            (F8, 0),
            comb,
        )?;
    }
    s.hc_pre(
        3,
        2,
        128,
        24,
        (B16, 5),
        Some((F8, 3, 2)),
        (B16, 7),
        Some((5, 1)),
    )?;
    s.hc_pre(5, 3, 256, 40, (F8, 2), None, (F8, 1), None)?;
    s.hc_pre(
        2,
        5,
        384,
        136,
        (F8, 0),
        Some((B16, 11, 1)),
        (F8, 3),
        Some((7, 2)),
    )?;
    s.hc_pre(
        4,
        2,
        48,
        24,
        (B16, 0),
        Some((B16, 2, 0)),
        (B16, 0),
        Some((2, 0)),
    )?;
    s.hc_pre(
        20,
        4,
        256,
        64,
        (F8, 0),
        Some((B16, 4, 0)),
        (F8, 0),
        Some((4, 0)),
    )?;
    // attention_sparse at Qwen4-35B-A3B decode and verify widths: selections long enough to split
    // across CTAs and merge, every cache format, plus an odd head size.
    for kv in [
        KvFormat::F32,
        KvFormat::Bf16,
        KvFormat::Fp8,
        KvFormat::Nvfp4,
    ] {
        for (tokens, pos0, sel_len) in [(1, 3000, 2051), (3, 700, 300), (33, 100, 40)] {
            let sh = AttnShape {
                tokens,
                heads: 16,
                kv_heads: 2,
                head_dim: 256,
                pos0,
                kv,
            };
            s.attention_sparse(sh, sel_len)?;
        }
    }
    // The production FP8 cache at verify widths over long contexts, a selection of the full
    // budget plus a tail (ascending in the model; shuffled with -1 mixed in here).
    for (tokens, pos0) in [(8, 20000), (16, 12000), (5, 30000), (31, 3000)] {
        s.attention_sparse(
            AttnShape {
                tokens,
                heads: 16,
                kv_heads: 2,
                head_dim: 256,
                pos0,
                kv: KvFormat::Fp8,
            },
            2051,
        )?;
    }
    s.attention_sparse(
        AttnShape {
            tokens: 2,
            heads: 9,
            kv_heads: 3,
            head_dim: 40,
            pos0: 900,
            kv: KvFormat::Bf16,
        },
        515,
    )?;
    // A prefill chunk at the full budget, over the production FP8 cache: the width at which
    // variants may take a tensor-core kernel (and report it via attention_sparse_precision).
    s.attention_sparse(
        AttnShape {
            tokens: 64,
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
            pos0: 3000,
            kv: KvFormat::Fp8,
        },
        2051,
    )?;
    // The bf16 GDN prefill path (Qwen4's 16/32 heads; a smaller 2/4): a chunked call, ones shorter
    // than a chunk and than the conv window at row offsets, a ragged tail.
    let calls = [(40, 0), (2, 3), (1, 1), (13, 2), (77, 5)];
    s.gdn_bf16_conv(16, 32, 128, &calls)?;
    s.gdn_bf16_conv(2, 4, 64, &calls)?;
    Ok(())
}

/// How a pooled block's rotary positions are given.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PoolPos {
    /// `b·ratio + delta` on every axis.
    Delta(i64),
    /// An explicit `[axes, blocks]` positions buffer (interleaved MRoPE).
    Axes(usize),
}

/// Strided cache addressing of a QSA pool case: (raw offset, raw stride, pooled offset, pooled
/// stride), in elements.
pub(crate) type CacheLayout = (usize, usize, usize, usize);

/// f32 slots holding `elems` random bf16 values (two per slot).
fn bf16_slots(rng: &mut velox_core::rng::Rng, elems: usize, scale: f32) -> Vec<f32> {
    let v = rng.vec(elems.div_ceil(2) * 2, scale);
    v.chunks(2)
        .map(|p| {
            let w = u32::from(f32_to_bf16(p[0])) | u32::from(f32_to_bf16(p[1])) << 16;
            f32::from_bits(w)
        })
        .collect()
}

/// Every bf16 element of f32 slots, as f32.
fn unpack_bf16(slots: &[f32]) -> Vec<f32> {
    slots
        .iter()
        .flat_map(|s| {
            let w = s.to_bits();
            [bf16_to_f32(w as u16), bf16_to_f32((w >> 16) as u16)]
        })
        .collect()
}

/// The 16-bit halves of f32 slots as numbers: bit-exact comparison through `record`.
fn halves(slots: &[f32]) -> Vec<f32> {
    slots
        .iter()
        .flat_map(|s| {
            let w = s.to_bits();
            [(w & 0xffff) as f32, (w >> 16) as f32]
        })
        .collect()
}

/// Fraction of bf16 elements that differ between two bf16 caches.
fn bf16_mismatch(got: &[f32], want: &[f32]) -> f32 {
    let (g, w) = (halves(got), halves(want));
    let n = g.iter().zip(&w).filter(|(a, b)| a != b).count();
    n as f32 / g.len().max(1) as f32
}

/// u32 values as f32 slots holding their bits.
fn id_slots(ids: &[u32]) -> Vec<f32> {
    ids.iter().map(|&v| f32::from_bits(v)).collect()
}

/// Elements of a strided cache of `rows` rows (plus one element of slack).
/// `qsa_pool`'s explicit positions for `pos`: MRoPE coordinates of each block's first token (t
/// grows, h and w stay in a grid), or `None` for 1-D positions.
fn pool_positions(
    rng: &mut velox_core::rng::Rng,
    pos: PoolPos,
    block0: usize,
    blocks: usize,
) -> Option<Vec<f32>> {
    match pos {
        PoolPos::Delta(_) => None,
        PoolPos::Axes(a) => {
            let mut p = vec![0.0; a * blocks];
            for i in 0..blocks {
                for ax in 0..a {
                    let v = if ax == 0 {
                        (block0 + i) as u32 * 4 + 1000
                    } else {
                        (rng.next_u64() % 64) as u32
                    };
                    p[ax * blocks + i] = f32::from_bits(v);
                }
            }
            Some(p)
        }
    }
}

fn strided_elems(rows: usize, dim: usize, offset: usize, stride: usize) -> usize {
    offset + (rows - 1) * stride + dim + 1
}

/// A random PLE table in the `row_paged_g16_4k_v1` layout with its LUT and controls.
struct PleFixture {
    table: Vec<u8>,
    lut: Vec<f32>,
    ctl: Vec<f32>,
    shape: PleEmbedShape,
}

impl<B: Backend> Suite<'_, B> {
    /// `conv1d_silu_gated_delta_net_bf16` (bf16 projections in, bf16 output) against the f32 CPU
    /// conv + recurrence on the same bf16-rounded inputs, over consecutive calls whose segments
    /// start at row offsets and include ones shorter than a chunk and than the conv window (the
    /// rolling conv state then shifts). Skipped where the backend has no bf16 GDN path.
    fn gdn_bf16_conv(
        &mut self,
        k_heads: usize,
        v_heads: usize,
        v_dim: usize,
        calls: &[(usize, usize)],
    ) -> Result<()> {
        let (k_dim, width) = (128, 4);
        let shape = |tokens, row0| GdnShape {
            tokens,
            k_heads,
            v_heads,
            k_dim,
            v_dim,
            row0,
        };
        let ch = shape(1, 0).qkv_width();
        let w = self.rng.vec(width * ch, 0.5);
        let conv0 = self.rng.vec((width - 1) * ch, 1.0);
        let a_log = self.rng.vec(v_heads, 1.0);
        let dt_bias = self.rng.vec(v_heads, 1.0);
        let state_len = v_heads * v_dim * k_dim;
        let (wd, ad, dd) = (
            self.b.upload(&w)?,
            self.b.upload(&a_log)?,
            self.b.upload(&dt_bias)?,
        );
        let (mut cd, mut sd) = (self.b.upload(&conv0)?, self.b.alloc(state_len)?);
        let (mut cc, mut sc) = (conv0, vec![0.0; state_len]);
        for (i, &(tokens, row0)) in calls.iter().enumerate() {
            let rows = row0 + tokens;
            let gs = shape(tokens, row0);
            let cs = ConvShape {
                tokens,
                channels: ch,
                width,
                row0,
            };
            let x16 = bf16_slots(&mut self.rng, rows * ch, 1.0);
            let x = unpack_bf16(&x16);
            let ab = self.rng.vec(rows * 2 * v_heads, 2.0);
            let out_len = rows * v_heads * v_dim;
            let mut conv_out = vec![0.0; rows * ch];
            let mut want = vec![0.0; out_len];
            CpuBackend.conv1d_silu(&x, &w, &mut cc, &mut conv_out, cs)?;
            CpuBackend.gated_delta_net(&conv_out, &ab, &a_log, &dt_bias, &mut sc, &mut want, gs)?;
            let (xd, abd) = (self.b.upload(&x16)?, self.b.upload(&ab)?);
            let mut od = self.b.alloc(out_len.div_ceil(2))?;
            match self.b.conv1d_silu_gated_delta_net_bf16(
                &xd, &wd, &mut cd, &abd, &ad, &dd, &mut sd, &mut od, cs, gs,
            ) {
                Err(velox_core::Error::Unsupported(_)) => return Ok(()),
                r => r?,
            }
            let skip = row0 * v_heads * v_dim;
            want.drain(..skip);
            let mut got = unpack_bf16(&fetch(self.b, &od, out_len.div_ceil(2))?);
            got.truncate(out_len);
            got.drain(..skip);
            got.extend(fetch(self.b, &sd, state_len)?);
            got.extend(fetch(self.b, &cd, (width - 1) * ch)?);
            want.extend_from_slice(&sc);
            want.extend_from_slice(&cc);
            let name = format!(
                "conv1d_silu_gated_delta_net_bf16 heads {k_heads}/{v_heads} d {k_dim}/{v_dim} call {i} ({tokens} tokens at row {row0}) + states"
            );
            self.record(
                name,
                Some(Op::GatedDeltaNet),
                &got,
                &want,
                crate::GDN_CHUNK_TOL,
            );
        }
        Ok(())
    }

    /// `hc_lo` and `hc_mix_up` against the oracle (the unfused ops in f64). Weights are
    /// `(format, extra parent rows before the view)`; inject also has its row count. `hc_mix_up`
    /// takes the same random `xn` / `lo` on both sides, so each op is measured on its own.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hc_pre(
        &mut self,
        rows: usize,
        streams: usize,
        dim: usize,
        rank: usize,
        down: (WeightFormat, usize),
        inject: Option<(WeightFormat, usize, usize)>,
        up: (WeightFormat, usize),
        combine: Option<(usize, usize)>,
    ) -> Result<()> {
        let shape = HcPreShape {
            rows,
            streams,
            dim,
            eps: 1e-6,
        };
        let wide = shape.wide();
        let tag = format!(
            "t={rows} {streams}x{dim} rank={rank} down={} up={} inject={}",
            down.0.name(),
            up.0.name(),
            inject.map_or("none".into(), |(f, n, _)| format!("{}x{n}", f.name()))
        ) + if combine.is_some() { " +combine" } else { "" };
        // Residual rows of varied scale per stream, norm gains near the model's.
        let mut r = self.rng.vec(rows * wide, 2.0);
        for (i, v) in r.iter_mut().enumerate() {
            *v *= 1.0 + ((i / dim) % 5) as f32;
        }
        let norm = self.rng.vec(wide, 0.05);
        let dn = rank + down.1;
        let dbytes = random_weight(&mut self.rng, down.0, dn, wide);
        let ibytes = inject.map(|(f, n, extra)| random_weight(&mut self.rng, f, n + extra, wide));
        let un = wide + up.1;
        let ubytes = random_weight(&mut self.rng, up.0, un, rank);
        // The previous block's output and injection logits (ld x rows, read at col).
        let y = self.rng.vec(rows * dim, 1.0);
        let inj_prev = self.rng.vec(rows * combine.map_or(1, |c| c.0), 2.0);

        // hc_lo
        let (dc, ic) = (
            CpuBackend.upload_bytes(&dbytes)?,
            ibytes
                .as_ref()
                .map(|b| CpuBackend.upload_bytes(b))
                .transpose()?,
        );
        let dview_c = WeightView::full(&dc, down.0, dn, wide).rows(down.1, rank);
        let iview_c = inject
            .zip(ic.as_ref())
            .map(|((f, n, extra), b)| WeightView::full(b, f, n + extra, wide).rows(extra, n));
        let inj_n = inject.map_or(0, |i| i.1);
        let (mut xn_w, mut lo_w, mut inj_w) = (
            vec![0.0; rows * wide],
            vec![0.0; rows * rank],
            vec![0.0; rows * inj_n.max(1)],
        );
        let mut r_w = r.clone();
        let comb_c = combine.map(|(ld, col)| HcCombineIn {
            y: &y,
            inject: &inj_prev,
            inject_ld: ld,
            inject_col: col,
        });
        CpuBackend.hc_lo(
            &mut r_w,
            &norm,
            &dview_c,
            iview_c.as_ref().map(|v| (v, &mut inj_w)),
            comb_c,
            &mut xn_w,
            &mut lo_w,
            shape,
        )?;
        let (dd, id) = (
            self.b.upload_bytes(&dbytes)?,
            ibytes
                .as_ref()
                .map(|b| self.b.upload_bytes(b))
                .transpose()?,
        );
        let dview = WeightView::full(&dd, down.0, dn, wide).rows(down.1, rank);
        let iview = inject
            .zip(id.as_ref())
            .map(|((f, n, extra), b)| WeightView::full(b, f, n + extra, wide).rows(extra, n));
        let (mut rd, nd) = (self.b.upload(&r)?, self.b.upload(&norm)?);
        let (yd, ipd) = (self.b.upload(&y)?, self.b.upload(&inj_prev)?);
        let comb_d = combine.map(|(ld, col)| HcCombineIn {
            y: &yd,
            inject: &ipd,
            inject_ld: ld,
            inject_col: col,
        });
        let mut xnd = self.b.alloc(rows * wide)?;
        let mut lod = self.b.alloc(rows * rank)?;
        let mut injd = self.b.alloc(rows * inj_n.max(1))?;
        // A fused kernel keeps xn exact; otherwise the projections go through the backend's own
        // `linear`, which may round xn (linear_act). Either is correct: the oracle for a rounded
        // projection is the closer of the exact one and one with xn rounded the same way.
        let rounded = |act: ActQuant| -> Option<Vec<f32>> {
            (act != ActQuant::Exact).then(|| {
                let mut q = xn_w.clone();
                quantize_activations(&mut q, wide, act);
                q
            })
        };
        let lo_r = match rounded(self.b.linear_act(&dview, rows)) {
            Some(xq) => {
                let mut lo = vec![0.0; rows * rank];
                CpuBackend.linear(&xq, &dview_c, &mut lo, rows)?;
                CpuBackend.silu(&mut lo, rows * rank)?;
                Some(lo)
            }
            None => None,
        };
        let inj_r = match (iview.as_ref(), iview_c.as_ref()) {
            (Some(v), Some(vc)) => match rounded(self.b.linear_act(v, rows)) {
                Some(xq) => {
                    let mut inj = vec![0.0; rows * inj_n];
                    CpuBackend.linear(&xq, vc, &mut inj, rows)?;
                    Some(inj)
                }
                None => None,
            },
            _ => None,
        };
        self.b.hc_lo(
            &mut rd,
            &nd,
            &dview,
            iview.as_ref().map(|v| (v, &mut injd)),
            comb_d,
            &mut xnd,
            &mut lod,
            shape,
        )?;
        if combine.is_some() {
            let r_g = fetch(self.b, &rd, rows * wide)?;
            self.record(format!("hc_lo r {tag}"), Some(Op::HcLo), &r_g, &r_w, 1e-6);
        }
        let xn_g = fetch(self.b, &xnd, rows * wide)?;
        let lo_g = fetch(self.b, &lod, rows * rank)?;
        self.record(
            format!("hc_lo xn {tag}"),
            Some(Op::HcLo),
            &xn_g,
            &xn_w,
            1e-5,
        );
        let closer = |got: &[f32], exact: &[f32], round: Option<Vec<f32>>| -> Vec<f32> {
            match round {
                Some(r) if max_err(got, &r) < max_err(got, exact) => r,
                _ => exact.to_vec(),
            }
        };
        let lo_want = closer(&lo_g, &lo_w, lo_r);
        self.record(
            format!("hc_lo lo {tag}"),
            Some(Op::HcLo),
            &lo_g,
            &lo_want,
            2e-4,
        );
        if inj_n > 0 {
            let inj_g = fetch(self.b, &injd, rows * inj_n)?;
            let inj_want = closer(&inj_g, &inj_w[..rows * inj_n], inj_r);
            self.record(
                format!("hc_lo inj {tag}"),
                Some(Op::HcLo),
                &inj_g,
                &inj_want,
                2e-4,
            );
        }

        // hc_mix_up on fresh inputs of the model's scale (gates of order 1).
        let xn = self.rng.vec(rows * wide, 1.0);
        let lo = self.rng.vec(rows * rank, 0.05);
        let uc = CpuBackend.upload_bytes(&ubytes)?;
        let uview_c = WeightView::full(&uc, up.0, un, rank).rows(up.1, wide);
        let mut gate_w = vec![0.0; rows * wide];
        let mut h_w = vec![0.0; rows * dim];
        CpuBackend.hc_mix_up(&xn, &lo, &uview_c, &mut gate_w, &mut h_w, shape)?;
        let ud = self.b.upload_bytes(&ubytes)?;
        let uview = WeightView::full(&ud, up.0, un, rank).rows(up.1, wide);
        let (xd, ld) = (self.b.upload(&xn)?, self.b.upload(&lo)?);
        let mut gd = self.b.alloc(rows * wide)?;
        let mut hd = self.b.alloc(rows * dim)?;
        self.b
            .hc_mix_up(&xd, &ld, &uview, &mut gd, &mut hd, shape)?;
        let h_g = fetch(self.b, &hd, rows * dim)?;
        self.record(
            format!("hc_mix_up {tag}"),
            Some(Op::HcMixUp),
            &h_g,
            &h_w,
            1e-4,
        );
        Ok(())
    }

    /// The whole `hc_premix` (write-back, norm, down, SiLU, inject, up, mix) at Qwen4-35B-A3B's
    /// shape against the oracle: `r` exactly, the inject logits and `h` against the unfused ops in
    /// f32 with each projection's activations rounded as the backend declares (linear_act), or
    /// exact when it does not round. The oracle's `xn` and `lo` differ from any device's in the
    /// last f32 bits, so a rounded projection input sometimes lands one bf16 (or E4M3) step away;
    /// with random weights the gates are large enough that one such step moves `h` by about
    /// 1e-3 (the unfused path on the RTX 4090 included): `inj` gets 5e-4 and `h` 3e-3, while a
    /// wrong layout or scale is off by order one.
    pub(crate) fn hc_premix_case(&mut self, rows: usize) -> Result<()> {
        self.hc_premix_run(rows, None)
    }

    /// [`Self::hc_premix_case`] through `hc_premix_bf16r`: with `r_live` the residual is read
    /// from the f32 `r` (no write-back), else from its bf16 store with the write-back. The
    /// stored residual must be the oracle's rounded to bf16; the device's write-back differs from
    /// the oracle's in the last f32 bits, so a value sometimes rounds one bf16 step away
    /// (up to 2^-7 relative, under 8e-3 in this metric), while a wrong value is off by order one.
    pub(crate) fn hc_premix_bf16r_case(&mut self, rows: usize, r_live: bool) -> Result<()> {
        self.hc_premix_run(rows, Some(r_live))
    }

    fn hc_premix_run(&mut self, rows: usize, bf16r: Option<bool>) -> Result<()> {
        let bf16_round = |v: f32| bf16_to_f32(f32_to_bf16(v));
        let (streams, dim, rank) = (4, 2048, 256);
        let shape = HcPreShape {
            rows,
            streams,
            dim,
            eps: 1e-6,
        };
        if bf16r.is_some() && !self.b.serves_hc_bf16r(&shape) {
            // Models keep the residual in bf16 only where the backend serves it.
            return Ok(());
        }
        let wide = shape.wide();
        let with_combine = bf16r != Some(true);
        let tag = format!(
            "t={rows} {streams}x{dim} rank={rank} fp8 down/up, bf16 inject x4{}{}",
            if with_combine { " +combine" } else { "" },
            match bf16r {
                None => "",
                Some(true) => " bf16r from r",
                Some(false) => " bf16r from rb",
            }
        );
        let n = rows * wide;
        const F8: WeightFormat = WeightFormat::Fp8RowBf16;
        let mut r = self.rng.vec(rows * wide, 2.0);
        for (i, v) in r.iter_mut().enumerate() {
            *v *= 1.0 + ((i / dim) % 5) as f32;
        }
        if bf16r == Some(false) {
            // The residual arrives from its bf16 store.
            for v in r.iter_mut() {
                *v = bf16_round(*v);
            }
        }
        let norm = self.rng.vec(wide, 0.05);
        let dbytes = random_weight(&mut self.rng, F8, rank, wide);
        let ibytes = random_weight(&mut self.rng, WeightFormat::Bf16, 4, wide);
        let ubytes = random_weight(&mut self.rng, F8, wide, rank);
        let y = self.rng.vec(rows * dim, 1.0);
        let inj_prev = self.rng.vec(rows * 4, 2.0);

        // Device.
        let (dd, id, ud) = (
            self.b.upload_bytes(&dbytes)?,
            self.b.upload_bytes(&ibytes)?,
            self.b.upload_bytes(&ubytes)?,
        );
        let dview = WeightView::full(&dd, F8, rank, wide);
        let iview = WeightView::full(&id, WeightFormat::Bf16, 4, wide);
        let uview = WeightView::full(&ud, F8, wide, rank);
        let (act_d, act_i, act_u) = (
            self.b.linear_act(&dview, rows),
            self.b.linear_act(&iview, rows),
            self.b.linear_act(&uview, rows),
        );
        let (mut rd, nd) = (self.b.upload(&r)?, self.b.upload(&norm)?);
        let (yd, ipd) = (self.b.upload(&y)?, self.b.upload(&inj_prev)?);
        let mut xnd = self.b.alloc(rows * wide)?;
        let mut lod = self.b.alloc(rows * rank)?;
        let mut gd = self.b.alloc(rows * wide)?;
        let mut injd = self.b.alloc(rows * 4)?;
        let mut hd = self.b.alloc(rows * dim)?;
        let combine = with_combine.then_some(HcCombineIn {
            y: &yd,
            inject: &ipd,
            inject_ld: 4,
            inject_col: 0,
        });
        let r_g = match bf16r {
            None => {
                self.b.hc_premix(
                    &mut rd,
                    &nd,
                    &dview,
                    &uview,
                    Some((&iview, &mut injd)),
                    combine,
                    &mut xnd,
                    &mut lod,
                    &mut gd,
                    &mut hd,
                    shape,
                )?;
                fetch(self.b, &rd, n)?
            }
            Some(r_live) => {
                let mut rbd = self.b.alloc(n.div_ceil(2))?;
                if !r_live {
                    self.b.f32_to_bf16(&rd, &mut rbd, n)?;
                    // r is scratch from here: what it held must not leak in.
                    rd = self.b.upload(&vec![f32::NAN; n])?;
                }
                self.b.hc_premix_bf16r(
                    &mut rbd,
                    &mut rd,
                    r_live,
                    &nd,
                    &dview,
                    &uview,
                    Some((&iview, &mut injd)),
                    combine,
                    &mut xnd,
                    &mut lod,
                    &mut gd,
                    &mut hd,
                    shape,
                )?;
                let mut out = self.b.alloc(n)?;
                self.b.bf16_to_f32(&rbd, &mut out, n)?;
                fetch(self.b, &out, n)?
            }
        };
        let inj_g = fetch(self.b, &injd, rows * 4)?;
        let h_g = fetch(self.b, &hd, rows * dim)?;

        // Oracle: the unfused ops, each projection's input rounded as declared; or not at all, as
        // fused kernels keep activations exact (`Backend::hc_lo`). The nearer one counts.
        let (dc, ic, uc) = (
            CpuBackend.upload_bytes(&dbytes)?,
            CpuBackend.upload_bytes(&ibytes)?,
            CpuBackend.upload_bytes(&ubytes)?,
        );
        let dview_c = WeightView::full(&dc, F8, rank, wide);
        let iview_c = WeightView::full(&ic, WeightFormat::Bf16, 4, wide);
        let uview_c = WeightView::full(&uc, F8, wide, rank);
        let mut r_w = r;
        if with_combine {
            CpuBackend.hc_combine(
                &mut r_w,
                &y,
                &inj_prev,
                HcCombineShape {
                    rows,
                    streams,
                    dim,
                    inject_ld: 4,
                    inject_col: 0,
                },
            )?;
        }
        if bf16r.is_some() {
            for v in r_w.iter_mut() {
                *v = bf16_round(*v);
            }
        }
        let mut xn = vec![0.0; rows * wide];
        CpuBackend.rms_norm_groups(&r_w, &norm, &mut xn, rows, streams, dim, shape.eps)?;
        let rounded = |x: &[f32], k: usize, act: ActQuant| -> Vec<f32> {
            let mut q = x.to_vec();
            if act != ActQuant::Exact {
                quantize_activations(&mut q, k, act);
            }
            q
        };
        let oracle = |act_d, act_i, act_u| -> Result<(Vec<f32>, Vec<f32>)> {
            let mut lo = vec![0.0; rows * rank];
            CpuBackend.linear(&rounded(&xn, wide, act_d), &dview_c, &mut lo, rows)?;
            CpuBackend.silu(&mut lo, rows * rank)?;
            let mut inj = vec![0.0; rows * 4];
            CpuBackend.linear(&rounded(&xn, wide, act_i), &iview_c, &mut inj, rows)?;
            let mut gate = vec![0.0; rows * wide];
            CpuBackend.linear(&rounded(&lo, rank, act_u), &uview_c, &mut gate, rows)?;
            let mut h = vec![0.0; rows * dim];
            CpuBackend.hc_mix(&xn, &gate, &mut h, rows, streams, dim)?;
            Ok((inj, h))
        };
        let (mut inj_w, mut h_w) = oracle(act_d, act_i, act_u)?;
        if rows <= 32 {
            let exact = oracle(ActQuant::Exact, ActQuant::Exact, ActQuant::Exact)?;
            if crate::max_err(&h_g, &exact.1) < crate::max_err(&h_g, &h_w) {
                (inj_w, h_w) = exact;
            }
        }

        let r_tol = if bf16r.is_some() { 8e-3 } else { 1e-6 };
        self.record(
            format!("hc_premix r {tag}"),
            Some(Op::HcLo),
            &r_g,
            &r_w,
            r_tol,
        );
        self.record(
            format!("hc_premix inj {tag}"),
            Some(Op::HcLo),
            &inj_g,
            &inj_w,
            5e-4,
        );
        self.record(
            format!("hc_premix h {tag}"),
            Some(Op::HcMixUp),
            &h_g,
            &h_w,
            3e-3,
        );
        Ok(())
    }

    fn ple_fixture(
        &mut self,
        tokens: usize,
        row_dim: usize,
        shards: usize,
        shard_rows: usize,
        stride_pad: usize,
    ) -> Result<PleFixture> {
        let hpn = 8;
        let (row_bytes, rows_per_page) = PleEmbedShape::nf4_geometry(row_dim);
        let mut shape = PleEmbedShape {
            tokens,
            heads_per_ngram: hpn,
            row_dim,
            eos: 7,
            shards,
            shard_rows,
            shard_stride: 0,
            rows_per_page,
            row_bytes,
            page_map_bytes: 0,
            cache_pages: 0,
        };
        // Each shard's divisor sits right after its last page, then `stride_pad` bytes.
        shape.shard_stride = shape.shard_page_bytes() + stride_pad;
        let len = (shards - 1) * shape.shard_stride + shape.shard_page_bytes() + 4;
        let mut table: Vec<u8> = (0..len).map(|_| self.rng.next_u64() as u8).collect();
        let mut lut = Vec::with_capacity(shards * 127 * 16);
        for s in 0..shards {
            let base = s * shape.shard_stride;
            for l in 0..shard_rows {
                let at = base
                    + (l / rows_per_page) * PleEmbedShape::PAGE
                    + (l % rows_per_page) * row_bytes;
                for g in 0..row_dim / 16 {
                    let r = self.rng.next_u64();
                    // Mostly valid scale bytes; a few invalid ones (read as 126).
                    table[at + row_dim / 2 + g] = if r.is_multiple_of(97) {
                        0xff
                    } else {
                        (r % 127) as u8
                    };
                }
            }
            let divisor = 0.01 + 10.0 * self.rng.uniform().abs();
            let at = base + shape.shard_page_bytes();
            table[at..at + 4].copy_from_slice(&divisor.to_le_bytes());
            lut.extend(nf4_lut(divisor)?);
        }
        let rows = (shards * shard_rows) as u64;
        let heads = 2 * hpn;
        let m = [0, 1, 2].map(|_| self.rng.next_u64() | 1);
        let mut vocab = Vec::with_capacity(heads);
        let mut offsets = Vec::with_capacity(heads);
        let mut off = 0u64;
        for h in 0..heads {
            // Head 1 has a single row (every hash maps to it).
            let v = if h == 1 {
                1
            } else {
                1 + self.rng.next_u64() % (rows / heads as u64)
            };
            vocab.push(v);
            offsets.push(off);
            off += v;
        }
        // The last head overhangs the table: those rows read as +0.
        offsets[heads - 1] = rows - vocab[heads - 1] / 2;
        let ctl = ple_hash_ctl(m, &vocab, &offsets);
        Ok(PleFixture {
            table,
            lut,
            ctl,
            shape,
        })
    }

    /// `ple_embed` against the oracle, bit for bit: random table bytes and divisors, ids with EOS
    /// cuts, a history, the table in device or pinned host memory.
    pub(crate) fn ple_embed(
        &mut self,
        tokens: usize,
        row_dim: usize,
        shards: usize,
        shard_rows: usize,
        stride_pad: usize,
        host: bool,
    ) -> Result<()> {
        let f = self.ple_fixture(tokens, row_dim, shards, shard_rows, stride_pad)?;
        let s = f.shape;
        let eos = s.eos;
        let ids: Vec<u32> = (0..tokens + 3)
            .map(|i| {
                let r = self.rng.next_u64();
                if r.is_multiple_of(5) || i == 4 {
                    eos
                } else {
                    (r >> 8) as u32 % 50_000
                }
            })
            .collect();
        let ids = id_slots(&ids);
        let offset = 3;
        let hist = id_slots(&[self.rng.next_u64() as u32 % 1000, eos]);
        let width = tokens * s.width();
        let table_slots = velox_core::backend::bytes_slots(&f.table);
        let mut want = vec![0.0; width];
        let mut want_hist = vec![0.0; 2];
        CpuBackend.ple_embed(
            &table_slots,
            &f.lut,
            &f.ctl,
            &ids,
            offset,
            &hist,
            &mut want_hist,
            &mut want,
            s,
        )?;
        let td = if host {
            self.b.upload_bytes_host(&f.table)?
        } else {
            self.b.upload_bytes(&f.table)?
        };
        let (ld, cd, id, hd) = (
            self.b.upload(&f.lut)?,
            self.b.upload(&f.ctl)?,
            self.b.upload(&ids)?,
            self.b.upload(&hist)?,
        );
        let mut hod = self.b.alloc(2)?;
        let mut od = self.b.alloc(width)?;
        self.b
            .ple_embed(&td, &ld, &cd, &id, offset, &hd, &mut hod, &mut od, s)?;
        let got = fetch(self.b, &od, width)?;
        let got_hist = fetch(self.b, &hod, 2)?;
        let name = format!(
            "ple_embed t={tokens} row_dim={row_dim} shards={shards}x{shard_rows} pad={stride_pad}{}",
            if host { " host" } else { "" }
        );
        let zeros = want.iter().filter(|v| v.to_bits() == 0).count();
        // Bit-exact: compare the words (signed zero included) and the history ids.
        let bits = |v: &[f32]| halves(v);
        let (mut g, mut w) = (bits(&got), bits(&want));
        g.extend(bits(&got_hist));
        w.extend(bits(&want_hist));
        self.record(
            format!("{name} ({zeros} +0 values)"),
            Some(Op::PleEmbed),
            &g,
            &w,
            0.0,
        );
        Ok(())
    }

    /// `ple_embed` on a paged table (a page map and a cache of shuffled slots, in pinned host
    /// memory): with every page resident, bit for bit the flat table's oracle; with some pages
    /// absent, the CPU's paged lookup (their rows read as +0).
    pub(crate) fn ple_embed_paged(
        &mut self,
        tokens: usize,
        row_dim: usize,
        shards: usize,
        shard_rows: usize,
        spare_slots: usize,
    ) -> Result<()> {
        let f = self.ple_fixture(tokens, row_dim, shards, shard_rows, 8)?;
        let flat = f.shape;
        let eos = flat.eos;
        let ids: Vec<u32> = (0..tokens)
            .map(|_| {
                let r = self.rng.next_u64();
                if r.is_multiple_of(7) {
                    eos
                } else {
                    (r >> 8) as u32 % 50_000
                }
            })
            .collect();
        let ids = id_slots(&ids);
        let hist = id_slots(&[self.rng.next_u64() as u32 % 1000, 3]);
        let width = tokens * flat.width();
        let mut want = vec![0.0; width];
        let mut want_hist = vec![0.0; 2];
        CpuBackend.ple_embed(
            &velox_core::backend::bytes_slots(&f.table),
            &f.lut,
            &f.ctl,
            &ids,
            0,
            &hist,
            &mut want_hist,
            &mut want,
            flat,
        )?;
        // Every page in a shuffled slot (Fisher-Yates), the spare slots filled with noise.
        let pages = flat.table_pages();
        let cache_pages = pages + spare_slots;
        let mut slots: Vec<usize> = (0..cache_pages).collect();
        for i in (1..cache_pages).rev() {
            slots.swap(i, (self.rng.next_u64() % (i as u64 + 1)) as usize);
        }
        let paged = PleEmbedShape {
            page_map_bytes: flat.page_map_bytes_for(),
            cache_pages,
            ..flat
        };
        let mut bytes: Vec<u8> = (0..paged.page_map_bytes + cache_pages * PleEmbedShape::PAGE)
            .map(|_| self.rng.next_u64() as u8)
            .collect();
        let pps = flat.pages_per_shard();
        for p in 0..pages {
            let src = (p / pps) * flat.shard_stride + (p % pps) * PleEmbedShape::PAGE;
            let n = PleEmbedShape::PAGE.min(f.table.len() - src);
            let dst = paged.page_map_bytes + slots[p] * PleEmbedShape::PAGE;
            bytes[dst..dst + n].copy_from_slice(&f.table[src..src + n]);
            bytes[4 * p..4 * p + 4].copy_from_slice(&(slots[p] as u32).to_le_bytes());
        }
        let b = self.b;
        let run = |bytes: &[u8]| -> Result<_> {
            let td = b.upload_bytes_host(bytes)?;
            let (ld, cd, id, hd) = (
                b.upload(&f.lut)?,
                b.upload(&f.ctl)?,
                b.upload(&ids)?,
                b.upload(&hist)?,
            );
            let mut hod = b.alloc(2)?;
            let mut od = b.alloc(width)?;
            b.ple_embed(&td, &ld, &cd, &id, 0, &hd, &mut hod, &mut od, paged)?;
            let mut got = fetch(b, &od, width)?;
            got.extend(fetch(b, &hod, 2)?);
            Ok(halves(&got))
        };
        let got = run(&bytes)?;
        let mut w = halves(&want);
        w.extend(halves(&want_hist));
        let name = format!("ple_embed paged t={tokens} row_dim={row_dim} shards={shards}x{shard_rows}");
        self.record(format!("{name}, all resident"), Some(Op::PleEmbed), &got, &w, 0.0);
        // Every third page absent: the CPU's paged lookup is the oracle.
        for p in (0..pages).step_by(3) {
            bytes[4 * p..4 * p + 4].copy_from_slice(&PleEmbedShape::ABSENT.to_le_bytes());
        }
        let mut want = vec![0.0; width];
        let mut want_hist = vec![0.0; 2];
        CpuBackend.ple_embed(
            &velox_core::backend::bytes_slots(&bytes),
            &f.lut,
            &f.ctl,
            &ids,
            0,
            &hist,
            &mut want_hist,
            &mut want,
            paged,
        )?;
        let zeros = want.iter().filter(|v| v.to_bits() == 0).count();
        let got = run(&bytes)?;
        let mut w = halves(&want);
        w.extend(halves(&want_hist));
        self.record(
            format!("{name}, a third absent ({zeros} +0 values)"),
            Some(Op::PleEmbed),
            &got,
            &w,
            0.0,
        );
        Ok(())
    }

    /// `store_rows_bf16` into a strided cache, bit for bit.
    pub(crate) fn store_rows_bf16(&mut self, s: StoreRowsShape) -> Result<()> {
        let src = self.rng.vec(s.rows * s.dim, 3.0);
        let elems = strided_elems(s.row0 + s.rows, s.dim, s.offset, s.stride);
        let dst0 = bf16_slots(&mut self.rng, elems, 1.0);
        let mut want = dst0.clone();
        CpuBackend.store_rows_bf16(&src, &mut want, s)?;
        let sd = self.b.upload(&src)?;
        let mut dd = self.b.upload(&dst0)?;
        self.b.store_rows_bf16(&sd, &mut dd, s)?;
        let got = fetch(self.b, &dd, dst0.len())?;
        let name = format!(
            "store_rows_bf16 rows={} dim={} row0={} stride={} off={}",
            s.rows, s.dim, s.row0, s.stride, s.offset
        );
        self.record(
            name,
            Some(Op::StoreRowsBf16),
            &halves(&got),
            &halves(&want),
            0.0,
        );
        Ok(())
    }

    /// A selection of `s.out_rows()` entries over `s.rows` rows: random rows (repeats included),
    /// every seventh entry skipped (-1).
    fn gather_sel(&mut self, s: &KvGatherShape) -> Vec<u32> {
        (0..s.out_rows())
            .map(|i| {
                if i % 7 == 3 {
                    u32::MAX
                } else {
                    (self.rng.next_u64() % s.rows as u64) as u32
                }
            })
            .collect()
    }

    /// Far pair of `s.split` rows: host memory or device.
    fn gather_far(&self, rows: &[f32], host: bool) -> Result<B::Buffer> {
        let data = if rows.is_empty() { &[0.0][..] } else { rows };
        if host {
            let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
            self.b.upload_bytes_host(&bytes)
        } else {
            self.b.upload(data)
        }
    }

    /// `kv_gather`, bit for bit: the outputs (rows of skipped entries untouched) and the rewritten
    /// selection.
    pub(crate) fn kv_gather(&mut self, s: KvGatherShape, host: bool) -> Result<()> {
        let w = s.row_slots;
        let k = self.rng.vec(s.rows * w, 2.0);
        let v = self.rng.vec(s.rows * w, 2.0);
        let kf = self.rng.vec(s.split * w, 2.0);
        let vf = self.rng.vec(s.split * w, 2.0);
        let sel = id_slots(&self.gather_sel(&s));
        let n = s.out_rows();
        let out0 = self.rng.vec(n * w, 1.0);
        let sel0 = id_slots(&vec![7; n]);
        let (mut kw, mut vw, mut sw) = (out0.clone(), out0.clone(), sel0.clone());
        CpuBackend.kv_gather(&k, &v, &kf, &vf, &sel, &mut kw, &mut vw, &mut sw, s)?;
        let b = self.b;
        let (kd, vd, sd) = (b.upload(&k)?, b.upload(&v)?, b.upload(&sel)?);
        let (kfd, vfd) = (self.gather_far(&kf, host)?, self.gather_far(&vf, host)?);
        let (mut kod, mut vod, mut sod) = (b.upload(&out0)?, b.upload(&out0)?, b.upload(&sel0)?);
        b.kv_gather(&kd, &vd, &kfd, &vfd, &sd, &mut kod, &mut vod, &mut sod, s)?;
        let mut got = halves(&fetch(b, &kod, n * w)?);
        got.extend(halves(&fetch(b, &vod, n * w)?));
        got.extend(halves(&fetch(b, &sod, n)?));
        let mut want = halves(&kw);
        want.extend(halves(&vw));
        want.extend(halves(&sw));
        let name = format!(
            "kv_gather tokens={} sel_len={} row_slots={} rows={} split={}{}",
            s.tokens,
            s.sel_len,
            s.row_slots,
            s.rows,
            s.split,
            if host { " host" } else { "" }
        );
        self.record(name, Some(Op::KvGather), &got, &want, 0.0);
        Ok(())
    }

    /// `kv_gather` recorded in a graph step on one session's caches and split, then replayed on
    /// another's (its own caches, far pair and split staged).
    pub(crate) fn kv_gather_graph_replay(&mut self) -> Result<()> {
        let (tokens, sel_len, w, rows) = (2, 61, 72, 400);
        let b = self.b;
        struct Sess<Buf> {
            k: Vec<f32>,
            v: Vec<f32>,
            kf: Vec<f32>,
            vf: Vec<f32>,
            split: usize,
            bufs: [Buf; 4],
        }
        let mut sess = Vec::new();
        for split in [100usize, 333] {
            let (k, v) = (self.rng.vec(rows * w, 2.0), self.rng.vec(rows * w, 2.0));
            let (kf, vf) = (self.rng.vec(split * w, 2.0), self.rng.vec(split * w, 2.0));
            let bufs = [
                b.upload(&k)?,
                b.upload(&v)?,
                self.gather_far(&kf, true)?,
                self.gather_far(&vf, true)?,
            ];
            sess.push(Sess {
                k,
                v,
                kf,
                vf,
                split,
                bufs,
            });
        }
        let shape = |split| KvGatherShape {
            tokens,
            sel_len,
            row_slots: w,
            rows,
            split,
        };
        let n = tokens * sel_len;
        let mut sel_d = b.alloc(n)?;
        let (mut kod, mut vod, mut sod) = (b.alloc(n * w)?, b.alloc(n * w)?, b.alloc(n)?);
        let key = GRAPH_STATIC | 0x52 << 8 | graph_kv_index(512) << 24;
        let mut last = Vec::new();
        // Eager (session 0), recorded (session 0), replayed (session 1, new selection).
        for si in [0usize, 0, 1] {
            let sel = id_slots(&self.gather_sel(&shape(rows)));
            b.write_at(&mut sel_d, 0, &sel)?;
            let s = &sess[si];
            let [kd, vd, kfd, vfd] = &s.bufs;
            b.graph(key, &mut || {
                b.kv_gather(kd, vd, kfd, vfd, &sel_d, &mut kod, &mut vod, &mut sod, shape(s.split))
            })?;
            last = sel;
        }
        let s1 = &sess[1];
        let (mut kw, mut vw, mut sw) = (vec![0.0; n * w], vec![0.0; n * w], vec![0.0; n]);
        CpuBackend.kv_gather(
            &s1.k,
            &s1.v,
            &s1.kf,
            &s1.vf,
            &last,
            &mut kw,
            &mut vw,
            &mut sw,
            shape(s1.split),
        )?;
        let (kg, vg, sg) = (fetch(b, &kod, n * w)?, fetch(b, &vod, n * w)?, fetch(b, &sod, n)?);
        // Rows of skipped entries hold whatever earlier steps left: compare the written ones.
        let (mut got, mut want) = (halves(&sg), halves(&sw));
        for i in 0..n {
            if (sw[i].to_bits() as i32) >= 0 {
                got.extend(halves(&kg[i * w..][..w]));
                got.extend(halves(&vg[i * w..][..w]));
                want.extend(halves(&kw[i * w..][..w]));
                want.extend(halves(&vw[i * w..][..w]));
            }
        }
        self.record(
            "graph replay kv_gather (split 100 recorded, 333 replayed)".into(),
            Some(Op::KvGather),
            &got,
            &want,
            0.0,
        );
        Ok(())
    }

    /// `qsa_pool` on strided caches (f32 or bf16) with 1-D offset or MRoPE positions.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_pool_cache(
        &mut self,
        block0: usize,
        blocks: usize,
        dim: usize,
        rot: usize,
        bf16: bool,
        layout: CacheLayout,
        pos: PoolPos,
    ) -> Result<()> {
        let ratio = 4;
        let (raw_offset, raw_stride, pooled_offset, pooled_stride) = layout;
        let end = block0 + blocks;
        let (pos_delta, axes) = match pos {
            PoolPos::Delta(d) => (d, 1),
            PoolPos::Axes(a) => (0, a),
        };
        let s = QsaPoolShape {
            block0,
            blocks,
            ratio,
            dim,
            rotary_dim: rot,
            theta: 1e7,
            eps: 1e-6,
            raw_offset,
            raw_stride,
            pooled_offset,
            pooled_stride,
            bf16,
            pos_delta,
            axes,
        };
        let raw_elems = strided_elems(end * ratio, dim, raw_offset, raw_stride);
        let pooled_elems = strided_elems(end, dim, pooled_offset, pooled_stride);
        let (raw, pooled0) = if bf16 {
            (
                bf16_slots(&mut self.rng, raw_elems, 2.0),
                bf16_slots(&mut self.rng, pooled_elems, 1.0),
            )
        } else {
            (
                self.rng.vec(raw_elems, 2.0),
                self.rng.vec(pooled_elems, 1.0),
            )
        };
        let w = self.rng.vec(dim, 1.5);
        let positions = pool_positions(&mut self.rng, pos, block0, blocks);
        let mut want = pooled0.clone();
        CpuBackend.qsa_pool(Some(&raw), &w, positions.as_ref(), &mut want, s)?;
        let (rd, wd) = (self.b.upload(&raw)?, self.b.upload(&w)?);
        let pd_pos = positions.as_ref().map(|p| self.b.upload(p)).transpose()?;
        let mut pd = self.b.upload(&pooled0)?;
        self.b.qsa_pool(Some(&rd), &wd, pd_pos.as_ref(), &mut pd, s)?;
        let got = fetch(self.b, &pd, pooled0.len())?;
        let name = format!(
            "qsa_pool {} blocks {block0}+{blocks} dim={dim} rot={rot} layout={layout:?} {pos:?}",
            if bf16 { "bf16" } else { "f32" }
        );
        if bf16 {
            // One-ulp bf16 flips (rsqrtf, __sincosf, sum order) are allowed, but must be rare.
            let mism = bf16_mismatch(&got, &want);
            self.record(
                name.clone(),
                Some(Op::QsaPool),
                &unpack_bf16(&got),
                &unpack_bf16(&want),
                8e-3,
            );
            self.record(
                format!("{name}, bf16 words differing"),
                Some(Op::QsaPool),
                &[mism],
                &[0.0],
                0.02,
            );
        } else {
            self.record(name, Some(Op::QsaPool), &got, &want, 5e-5);
        }
        Ok(())
    }

    /// `qsa_pool` in place (`raw: None`): one cache of raw rows (ratio 4) whose pooled keys land on
    /// each block's last row, as Qwen4's index cache holds them. The reference pools a copy of the
    /// rows into the cache through separate buffers; the device must match it, change nothing
    /// outside the pooled rows, and the CPU's own in-place path must match it exactly.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_pool_in_place(
        &mut self,
        block0: usize,
        blocks: usize,
        dim: usize,
        rot: usize,
        bf16: bool,
        (raw_offset, raw_stride): (usize, usize),
        pos: PoolPos,
    ) -> Result<()> {
        let ratio = 4;
        let end = block0 + blocks;
        let (pos_delta, axes) = match pos {
            PoolPos::Delta(d) => (d, 1),
            PoolPos::Axes(a) => (0, a),
        };
        let s = QsaPoolShape {
            block0,
            blocks,
            ratio,
            dim,
            rotary_dim: rot,
            theta: 1e7,
            eps: 1e-6,
            raw_offset,
            raw_stride,
            pooled_offset: raw_offset + (ratio - 1) * raw_stride,
            pooled_stride: ratio * raw_stride,
            bf16,
            pos_delta,
            axes,
        };
        let elems = strided_elems(end * ratio, dim, raw_offset, raw_stride);
        let cache = if bf16 {
            bf16_slots(&mut self.rng, elems, 2.0)
        } else {
            self.rng.vec(elems, 2.0)
        };
        let w = self.rng.vec(dim, 1.5);
        let positions = pool_positions(&mut self.rng, pos, block0, blocks);
        let mut want = cache.clone();
        CpuBackend.qsa_pool(Some(&cache), &w, positions.as_ref(), &mut want, s)?;
        let mut cpu = cache.clone();
        CpuBackend.qsa_pool(None, &w, positions.as_ref(), &mut cpu, s)?;
        let wd = self.b.upload(&w)?;
        let pd_pos = positions.as_ref().map(|p| self.b.upload(p)).transpose()?;
        let mut cd = self.b.upload(&cache)?;
        self.b.qsa_pool(None, &wd, pd_pos.as_ref(), &mut cd, s)?;
        let got = fetch(self.b, &cd, cache.len())?;
        // Slots holding part of a pooled row; every other slot must come back bit for bit.
        let per = if bf16 { 2 } else { 1 };
        let mut pooled_slot = vec![false; cache.len()];
        for b in block0..end {
            let at = s.pooled_offset + b * s.pooled_stride;
            for e in at..at + dim {
                pooled_slot[e / per] = true;
            }
        }
        let changed = (0..cache.len())
            .filter(|&i| !pooled_slot[i] && got[i].to_bits() != cache[i].to_bits())
            .count();
        let cpu_diff = (0..cache.len())
            .filter(|&i| cpu[i].to_bits() != want[i].to_bits())
            .count();
        let name = format!(
            "qsa_pool in place {} blocks {block0}+{blocks} dim={dim} rot={rot} raw=({raw_offset},{raw_stride}) {pos:?}",
            if bf16 { "bf16" } else { "f32" }
        );
        self.record(
            format!("{name}, raw rows changed"),
            Some(Op::QsaPool),
            &[changed as f32],
            &[0.0],
            0.0,
        );
        self.record(
            format!("{name}, cpu in place vs copy"),
            Some(Op::QsaPool),
            &[cpu_diff as f32],
            &[0.0],
            0.0,
        );
        if bf16 {
            let mism = bf16_mismatch(&got, &want);
            self.record(
                name.clone(),
                Some(Op::QsaPool),
                &unpack_bf16(&got),
                &unpack_bf16(&want),
                8e-3,
            );
            self.record(
                format!("{name}, bf16 words differing"),
                Some(Op::QsaPool),
                &[mism],
                &[0.0],
                0.02,
            );
        } else {
            self.record(name, Some(Op::QsaPool), &got, &want, 5e-5);
        }
        Ok(())
    }

    /// `qsa_select` over a strided pooled cache (f32 or bf16).
    pub(crate) fn qsa_select_cache(&mut self, s: QsaSelectShape) -> Result<()> {
        self.qsa_select_rows(s, 0)
    }

    /// `qsa_select` over a strided pooled cache whose rows repeat with period `distinct` (0: all
    /// rows random): equal rows score equal, so the selection's ties to the lower block decide.
    pub(crate) fn qsa_select_rows(&mut self, s: QsaSelectShape, distinct: usize) -> Result<()> {
        let blocks = s.complete_blocks(s.tokens - 1).max(1);
        let q = self.rng.vec(s.tokens * s.heads * s.dim, 1.0);
        let elems = strided_elems(blocks, s.dim, s.pooled_offset, s.pooled_stride);
        let mut pooled = if s.bf16 {
            bf16_slots(&mut self.rng, elems, 1.0)
        } else {
            self.rng.vec(elems, 1.0)
        };
        if distinct > 0 {
            // Element e of the cache: an f32 slot, or a 16-bit half of one.
            let get = |p: &[f32], e: usize| -> u32 {
                if s.bf16 {
                    p[e / 2].to_bits() >> (16 * (e % 2)) & 0xffff
                } else {
                    p[e].to_bits()
                }
            };
            let set = |p: &mut [f32], e: usize, x: u32| {
                if s.bf16 {
                    let sh = 16 * (e % 2);
                    let w = p[e / 2].to_bits() & !(0xffff << sh) | x << sh;
                    p[e / 2] = f32::from_bits(w);
                } else {
                    p[e] = f32::from_bits(x);
                }
            };
            for b in distinct..blocks {
                let (src, dst) = (
                    s.pooled_offset + (b % distinct) * s.pooled_stride,
                    s.pooled_offset + b * s.pooled_stride,
                );
                for c in 0..s.dim {
                    let x = get(&pooled, src + c);
                    set(&mut pooled, dst + c, x);
                }
            }
        }
        let len = s.tokens * s.sel_len();
        let mut want = vec![0.0; len];
        let mut scratch = vec![0.0; s.tokens * blocks];
        CpuBackend.qsa_select(&q, &pooled, &mut want, &mut scratch, s)?;
        let (qd, pd) = (self.b.upload(&q)?, self.b.upload(&pooled)?);
        let mut sd = self.b.alloc(len)?;
        let mut scd = self.b.alloc(s.tokens * blocks)?;
        self.b.qsa_select(&qd, &pd, &mut sd, &mut scd, s)?;
        let as_num =
            |v: &[f32]| -> Vec<f32> { v.iter().map(|x| x.to_bits() as i32 as f32).collect() };
        let got = as_num(&fetch(self.b, &sd, len)?);
        let name = format!(
            "qsa_select {} t={} pos0={} budget={} pooled@{}+b*{}{}",
            if s.bf16 { "bf16" } else { "f32" },
            s.tokens,
            s.pos0,
            s.budget,
            s.pooled_offset,
            s.pooled_stride,
            if distinct > 0 {
                format!(" rows%{distinct}")
            } else {
                String::new()
            }
        );
        let want = as_num(&want);
        if s.tokens < 1024 || distinct > 0 {
            self.record(name, Some(Op::QsaSelect), &got, &want, 0.0);
            return Ok(());
        }
        // About 1.4M random scores: some sit within a kernel's rounding of the last selected one, so
        // a block may be swapped for its near equal. How far apart their exact scores are, relative.
        let mut worst = 0.0f64;
        let mut swapped = 0;
        for t in 0..s.tokens {
            let row = t * s.sel_len()..(t + 1) * s.sel_len();
            let (g, w) = (&got[row.clone()], &want[row]);
            if g == w {
                continue;
            }
            let n = s.complete_blocks(t).min(s.budget / s.ratio) * s.ratio;
            let blocks = |v: &[f32]| -> Option<Vec<usize>> {
                let b: Vec<usize> = v[..n].iter().step_by(s.ratio).map(|&p| p as usize / s.ratio).collect();
                let whole = (0..n).all(|i| v[i] == (b[i / s.ratio] * s.ratio + i % s.ratio) as f32);
                let ascending = b.windows(2).all(|x| x[0] < x[1]);
                (whole && ascending && b.iter().all(|&x| x < s.complete_blocks(t))).then_some(b)
            };
            let (Some(gb), Some(wb)) = (blocks(g), blocks(w)) else {
                worst = f64::INFINITY;
                break;
            };
            if g[n..] != w[n..] {
                worst = f64::INFINITY;
                break;
            }
            let score = |b: usize| -> f64 {
                let at = s.pooled_offset + b * s.pooled_stride;
                (0..s.heads)
                    .map(|h| {
                        let q = &q[(t * s.heads + h) * s.dim..][..s.dim];
                        let dot: f64 = (0..s.dim)
                            .map(|c| {
                                let x = if s.bf16 {
                                    let e = at + c;
                                    f32::from_bits(pooled[e / 2].to_bits() >> (16 * (e % 2)) << 16)
                                } else {
                                    pooled[at + c]
                                };
                                f64::from(q[c]) * f64::from(x)
                            })
                            .sum();
                        dot.max(0.0)
                    })
                    .sum()
            };
            let lost = wb.iter().filter(|b| !gb.contains(b)).map(|&b| score(b)).fold(0.0, f64::max);
            let kept = gb.iter().filter(|b| !wb.contains(b)).map(|&b| score(b)).fold(f64::MAX, f64::min);
            swapped += gb.iter().filter(|b| !wb.contains(b)).count();
            worst = worst.max((lost - kept) / lost.max(f64::MIN_POSITIVE));
        }
        let name = format!("{name}, {swapped} near ties swapped");
        self.record(name, Some(Op::QsaSelect), &[worst as f32], &[0.0], 2e-5);
        Ok(())
    }

    /// A decode step of the Qwen4 QSA + PLE path recorded in a static graph: run eagerly at one
    /// position, recorded at a second on other caches, replayed at a third on the first caches.
    /// Every op stages its position and caches, so the replay must match the oracle.
    pub(crate) fn qsa_graph_replay(&mut self) -> Result<()> {
        let (dim, ratio, qheads, budget) = (128, 4, 4, 16);
        let (heads, kv_heads, head_dim) = (4, 2, 64);
        let cap = 128; // positions
        let (raw_off, raw_stride, pooled_off, pooled_stride) = (4, 136, 8, 160);
        let raw_elems = strided_elems(cap, dim, raw_off, raw_stride);
        let pooled_elems = strided_elems(cap / ratio, dim, pooled_off, pooled_stride);
        let kv_len = cap * kv_heads * head_dim;
        let f = self.ple_fixture(1, 128, 2, 150, 16)?;
        let ple = f.shape;
        // Shared per-step inputs.
        let ik = self.rng.vec(dim, 2.0);
        let iq = self.rng.vec(qheads * dim, 1.0);
        let q = self.rng.vec(heads * head_dim, 1.0);
        let w = self.rng.vec(dim, 1.5);
        let ids = id_slots(&[11, ple.eos, 12345, 4, ple.eos, 77]);
        // Two sessions' caches (identical initial contents, distinct buffers).
        let raw0 = bf16_slots(&mut self.rng, raw_elems, 2.0);
        let pooled0 = bf16_slots(&mut self.rng, pooled_elems, 1.0);
        let k0 = self.rng.vec(kv_len, 1.0);
        let v0 = self.rng.vec(kv_len, 1.0);
        let hist0 = id_slots(&[ple.eos, 99]);
        let b = self.b;
        let table_slots = velox_core::backend::bytes_slots(&f.table);
        let (td, ld, cd) = (
            b.upload_bytes_host(&f.table)?,
            b.upload(&f.lut)?,
            b.upload(&f.ctl)?,
        );
        let (ikd, iqd, qd, wd, idd) = (
            b.upload(&ik)?,
            b.upload(&iq)?,
            b.upload(&q)?,
            b.upload(&w)?,
            b.upload(&ids)?,
        );
        struct Sess<Buf> {
            raw: Buf,
            pooled: Buf,
            k: Buf,
            v: Buf,
            hist_in: Buf,
            hist_out: Buf,
        }
        let mut sess = Vec::new();
        for _ in 0..2 {
            sess.push(Sess {
                raw: b.upload(&raw0)?,
                pooled: b.upload(&pooled0)?,
                k: b.upload(&k0)?,
                v: b.upload(&v0)?,
                hist_in: b.upload(&hist0)?,
                hist_out: b.alloc(2)?,
            });
        }
        let sel_shape = |pos0| QsaSelectShape {
            tokens: 1,
            heads: qheads,
            dim,
            pos0,
            ratio,
            budget,
            pooled_offset: pooled_off,
            pooled_stride,
            bf16: true,
        };
        let sel_len = sel_shape(0).sel_len();
        let mut sel = b.alloc(sel_len)?;
        let mut scratch = b.alloc(cap / ratio)?;
        let mut att = b.alloc(heads * head_dim)?;
        let mut pout = b.alloc(ple.width())?;
        // Blocks a one-token step at pos0 completes: 0 or 1.
        let pool_shape = |pos0: usize| QsaPoolShape {
            block0: pos0 / ratio,
            blocks: (pos0 + 1) / ratio - pos0 / ratio,
            ratio,
            dim,
            rotary_dim: 64,
            theta: 1e7,
            eps: 1e-6,
            raw_offset: raw_off,
            raw_stride,
            pooled_offset: pooled_off,
            pooled_stride,
            bf16: true,
            pos_delta: -5,
            axes: 1,
        };
        let store_shape = |pos0| StoreRowsShape {
            rows: 1,
            dim,
            row0: pos0,
            stride: raw_stride,
            offset: raw_off,
        };
        let attn = |pos0| AttnShape {
            tokens: 1,
            heads,
            kv_heads,
            head_dim,
            pos0,
            kv: KvFormat::F32,
        };
        // One KV bucket: eager, recorded completing no block, then replays that complete one,
        // none, and one again (on the first session's caches).
        let runs = [
            (97usize, 0usize, 0usize),
            (98, 1, 1),
            (103, 0, 2),
            (106, 0, 3),
            (111, 0, 4),
        ];
        let key = GRAPH_STATIC | 0x51 << 8 | graph_kv_index(112) << 24;
        for &(pos0, si, ids_off) in &runs {
            let s = &mut sess[si];
            b.graph(key, &mut || {
                b.store_rows_bf16(&ikd, &mut s.raw, store_shape(pos0))?;
                b.qsa_pool(Some(&s.raw), &wd, None, &mut s.pooled, pool_shape(pos0))?;
                b.qsa_select(&iqd, &s.pooled, &mut sel, &mut scratch, sel_shape(pos0))?;
                b.attention_sparse(&qd, &s.k, &s.v, &sel, sel_len, &mut att, attn(pos0))?;
                b.ple_embed(
                    &td,
                    &ld,
                    &cd,
                    &idd,
                    ids_off,
                    &s.hist_in,
                    &mut s.hist_out,
                    &mut pout,
                    ple,
                )
            })?;
        }
        // Oracle of session 0 after its steps.
        let cpu = CpuBackend;
        let (mut raw_w, mut pooled_w) = (raw0.clone(), pooled0.clone());
        for pos0 in [97, 103, 106, 111] {
            cpu.store_rows_bf16(&ik, &mut raw_w, store_shape(pos0))?;
            cpu.qsa_pool(Some(&raw_w), &w, None, &mut pooled_w, pool_shape(pos0))?;
        }
        let s0 = &sess[0];
        let raw_g = fetch(b, &s0.raw, raw0.len())?;
        let pooled_g = fetch(b, &s0.pooled, pooled0.len())?;
        let sel_g = fetch(b, &sel, sel_len)?;
        let att_g = fetch(b, &att, heads * head_dim)?;
        let pout_g = fetch(b, &pout, ple.width())?;
        let hist_g = fetch(b, &s0.hist_out, 2)?;
        // Selection and attention of the replay from the device's own pooled cache / selection.
        let mut sel_w = vec![0.0; sel_len];
        let mut scr = vec![0.0; cap / ratio];
        cpu.qsa_select(&iq, &pooled_g, &mut sel_w, &mut scr, sel_shape(111))?;
        let mut att_w = vec![0.0; heads * head_dim];
        cpu.attention_sparse(&q, &k0, &v0, &sel_g, sel_len, &mut att_w, attn(111))?;
        let mut pout_w = vec![0.0; ple.width()];
        let mut hist_w = vec![0.0; 2];
        cpu.ple_embed(
            &table_slots,
            &f.lut,
            &f.ctl,
            &ids,
            4,
            &hist0,
            &mut hist_w,
            &mut pout_w,
            ple,
        )?;
        let name = "graph replay (97 eager, 98 recorded, 103/106/111 replayed)";
        self.record(
            format!("{name}: store_rows_bf16"),
            Some(Op::StoreRowsBf16),
            &halves(&raw_g),
            &halves(&raw_w),
            0.0,
        );
        self.record(
            format!("{name}: qsa_pool bf16"),
            Some(Op::QsaPool),
            &unpack_bf16(&pooled_g),
            &unpack_bf16(&pooled_w),
            8e-3,
        );
        let as_num =
            |v: &[f32]| -> Vec<f32> { v.iter().map(|x| x.to_bits() as i32 as f32).collect() };
        self.record(
            format!("{name}: qsa_select bf16"),
            Some(Op::QsaSelect),
            &as_num(&sel_g),
            &as_num(&sel_w),
            0.0,
        );
        self.record(
            format!("{name}: attention_sparse"),
            Some(Op::AttentionSparse),
            &att_g,
            &att_w,
            2e-4,
        );
        let (mut g, mut wv) = (halves(&pout_g), halves(&pout_w));
        g.extend(halves(&hist_g));
        wv.extend(halves(&hist_w));
        self.record(
            format!("{name}: ple_embed"),
            Some(Op::PleEmbed),
            &g,
            &wv,
            0.0,
        );
        Ok(())
    }
}
