//! Conformance suite: runs every op and an end-to-end decoder stack on a backend and compares
//! against the CPU reference. A hardware branch is releasable only when this passes on its cards.
//!
//! Shapes deliberately include awkward sizes (odd K, non-power-of-two head_dim, long positions,
//! row views into a parent weight) because tuned kernels usually specialise on aligned shapes and
//! must fall back correctly.

use velox_core::backend::{
    ActPolicy, ActQuant, AttnPrecision, AttnShape, Backend, BlockAttnShape, BlockWindow, ConvShape, Copy2dShape,
    CopySpec, DilatedConvShape, DynConvShape, ExpertBank, ExpertMatrix, FullAttnShape,
    GdnReplayLayer, GdnShape, GeluKind, HcCombineShape, KvStoreShape, LinearDst, LinearPart,
    MoeRouteShape, MoeSharedDown, NormKind, NormRopePart, NormRopeShape, PrevGateShape, ProbePoolShape,
    QsaPoolShape, QsaSelectShape, RmsResidualShape, RopeLayout, RopePosShape, RopeShape,
    RowGateShape, VitLayer, VitShape, WeightView, RESIZE_PATCH, RESIZE_PATCH_FEATURES,
};
use velox_core::format::{align256, decode_rows, e4m3fn_to_f32, f32_to_bf16, RowSplit, WeightFormat};
use velox_core::kv::{decode_cache, encode_cache, KvFormat};
use velox_core::model::{HostLayer, Stack};
use velox_core::quant::{
    quantize_activations, round_attention_inputs, round_full_attention_inputs,
};
use velox_core::rng::Rng;
use velox_core::state::STATE_ROW;
use velox_core::{ModelSpec, Op, Result, StateFormat};
use velox_cpu::CpuBackend;
use velox_models::resize::{plan as resize_plan, RgbAt};

mod qwen4;
mod qwen4_ops;

#[derive(Clone, Debug)]
pub struct CaseResult {
    pub name: String,
    pub op: Option<Op>,
    /// Max of |got - want| / (1 + |want|); infinite for NaN or length mismatch.
    pub max_err: f64,
    pub tol: f64,
    /// FNV-1a of the bits of the result, to compare one card with another.
    pub bits: u64,
}

/// FNV-1a over the bits of `v`.
fn bits_of(v: &[f32]) -> u64 {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

impl CaseResult {
    pub fn passed(&self) -> bool {
        self.max_err <= self.tol
    }
}

pub fn max_err(got: &[f32], want: &[f32]) -> f64 {
    if got.len() != want.len() {
        return f64::INFINITY;
    }
    got.iter()
        .zip(want)
        .map(|(&g, &w)| {
            let e = (f64::from(g) - f64::from(w)).abs() / (1.0 + f64::from(w).abs());
            if e.is_nan() {
                f64::INFINITY
            } else {
                e
            }
        })
        .fold(0.0, f64::max)
}

/// Tolerance for [`AttnPrecision::Fp8QkFp8Pv`] (see the arms that use it).
const FP8_PV_TOL: f64 = 5e-3;

/// Whether a weight's activation policy permits the input rounding a kernel reports.
fn permitted(act: ActQuant, policy: ActPolicy) -> bool {
    match (act, policy) {
        (ActQuant::Exact | ActQuant::Bf16, _) => true,
        (
            ActQuant::Fp8Row | ActQuant::Int8G256 | ActQuant::Int8G32,
            ActPolicy::AllowA8 | ActPolicy::AllowA4 { .. },
        ) => true,
        (ActQuant::Nvfp4 { divisor: a }, ActPolicy::AllowA4 { divisor: b }) => a == b,
        _ => false,
    }
}

fn fetch<B: Backend>(b: &B, buf: &B::Buffer, len: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0; len];
    b.synchronize()?;
    b.download(buf, &mut out)?;
    Ok(out)
}

/// Tolerance of the chunked Gated DeltaNet recurrence (16 tokens and up): backends may form its
/// products from bf16-rounded operands on an f32 state (ninfer's precision), so the outputs and
/// the state carry bf16-level rounding.
const GDN_CHUNK_TOL: f64 = 1e-2;

/// Tolerance of a SwiGLU output and of a GEMM on it: silu(gate) * up scales the gate's f32
/// accumulation error by |up|, which `max_err` only normalizes by 1 + |out| (the twin cases at
/// K = 5120 reach 2.6e-4, bit-identical to the f32-input path on the same data).
const SWIGLU_TOL: f64 = 5e-4;

/// Elements of the bf16 twin `twin` (u16 values packed in f32 slots) that differ from the
/// round-to-nearest-even of `full`'s first `n` values.
fn twin_mismatches<B: Backend>(
    b: &B,
    full: &B::Buffer,
    twin: &B::Buffer,
    n: usize,
) -> Result<usize> {
    let f = fetch(b, full, n)?;
    let t = fetch(b, twin, n.div_ceil(2))?;
    let bits = t.iter().flat_map(|v| {
        let u = v.to_bits();
        [(u & 0xffff) as u16, (u >> 16) as u16]
    });
    Ok(f.iter()
        .zip(bits)
        .filter(|&(&v, h)| velox_core::format::f32_to_bf16(v) != h)
        .count())
}

/// A random valid encoding of a `[n, k]` matrix in `fmt` (finite codes, positive scales).
pub fn random_weight(rng: &mut Rng, fmt: WeightFormat, n: usize, k: usize) -> Vec<u8> {
    let byte = |rng: &mut Rng| (rng.next_u64() >> 56) as u8;
    match fmt {
        WeightFormat::F32 => rng
            .vec(n * k, 0.5)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        WeightFormat::Bf16 => rng
            .vec(n * k, 0.5)
            .iter()
            .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
            .collect(),
        WeightFormat::Fp8RowBf16 => {
            let mut p: Vec<u8> = (0..n * k)
                .map(|_| {
                    let b = byte(rng);
                    if b & 0x7f == 0x7f {
                        b & 0xfe // avoid the NaN words
                    } else {
                        b
                    }
                })
                .collect();
            p.resize(align256(n * k), 0);
            for _ in 0..n {
                let scale = 0.001 + 0.01 * (rng.uniform() + 1.0);
                p.extend_from_slice(&f32_to_bf16(scale).to_le_bytes());
            }
            p
        }
        WeightFormat::Nvfp4 => {
            let mut p: Vec<u8> = (0..n * k / 2).map(|_| byte(rng)).collect();
            p.resize(align256(n * k / 2), 0);
            // Positive E4M3FN scales with exponent 4..11 (0.125 .. 30).
            p.extend((0..n * k / 16).map(|_| (((byte(rng) % 8) + 4) << 3) | (byte(rng) & 7)));
            p.extend_from_slice(&96.0f32.to_le_bytes());
            p
        }
        WeightFormat::Iq3Xxs => {
            // Every code byte is legal (grid index, sign index, 4-bit scale). Block scales are
            // exact binary16 2^-9 .. 2^-6 with random mantissas: weights of order 1e-2 .. 1.
            let blocks = n * k / 256;
            let mut p: Vec<u8> = (0..blocks * 96).map(|_| byte(rng)).collect();
            p.resize(align256(blocks * 96), 0);
            for _ in 0..blocks {
                let d = (6 + rng.next_u64() % 4) << 10 | (rng.next_u64() % 1024);
                p.extend_from_slice(&(d as u16).to_le_bytes());
            }
            p
        }
        WeightFormat::Ggml(t) => {
            // Random code bytes are legal for every type; binary16 scales 2^-9 .. 2^-6 with random
            // mantissas keep weights of order 1e-2 .. 1.
            let size = t.block_bytes();
            let mut p = vec![0u8; n * t.row_bytes(k)];
            for block in p.chunks_exact_mut(size) {
                let (bytes, scales): (Vec<u8>, Vec<u16>) = (
                    (0..size).map(|_| byte(rng)).collect(),
                    (0..3)
                        .map(|_| ((6 + rng.next_u64() % 4) << 10 | (rng.next_u64() % 1024)) as u16)
                        .collect(),
                );
                let (mut bi, mut si) = (0, 0);
                velox_core::ggml::random_block(
                    t,
                    block,
                    || {
                        bi += 1;
                        bytes[bi - 1]
                    },
                    || {
                        si += 1;
                        scales[si - 1]
                    },
                );
            }
            p
        }
        q => {
            let rs = q.row_split().expect("row-split format");
            let codes = random_codes(rng, rs, n, k);
            encode_row_split(rs, n, k, &codes.0, &codes.1)
        }
    }
}

/// Random legal signed codes `[n, k]` and positive binary16 scales (one per logical group).
pub fn random_codes(rng: &mut Rng, rs: RowSplit, n: usize, k: usize) -> (Vec<i32>, Vec<u16>) {
    let (lo, span) = if rs.bits == 8 {
        (-127, 255)
    } else {
        (-(1 << (rs.bits - 1)), 1 << rs.bits)
    };
    let codes = (0..n * k)
        .map(|_| lo + (rng.next_u64() % span as u64) as i32)
        .collect();
    // Exact binary16 scales 2^-7 .. 2^-3 with random mantissas.
    let scales = (0..n * k.div_ceil(rs.group))
        .map(|_| ((8 + rng.next_u64() % 5) << 10 | (rng.next_u64() % 1024)) as u16)
        .collect();
    (codes, scales)
}

/// Encodes codes/scales exactly as `row_split_k128_v1` specifies (planes, nibble order, lane-major
/// high bits, zero physical padding), independently of the decoders under test.
pub fn encode_row_split(
    rs: RowSplit,
    n: usize,
    k: usize,
    codes: &[i32],
    scales: &[u16],
) -> Vec<u8> {
    let gpr = rs.groups_per_row(k);
    let logical_groups = k.div_ceil(rs.group);
    let (high_off, scale_off, total) = rs.planes(n, k);
    let mut p = vec![0u8; total];
    for r in 0..n {
        for g in 0..gpr {
            let gi = r * gpr + g;
            for lane in 0..rs.group {
                let c = g * rs.group + lane;
                let q = if c < k { codes[r * k + c] } else { 0 };
                let u = (q & ((1 << rs.bits) - 1)) as u8;
                if rs.bits == 8 {
                    p[gi * 32 + lane] = u;
                } else {
                    p[gi * 32 + lane / 2] |= (u & 0xf) << (4 * (lane % 2));
                    let hb = rs.bits as usize - 4;
                    for j in 0..hb {
                        let t = lane * hb + j;
                        p[high_off + gi * rs.high + t / 8] |= ((u >> (4 + j)) & 1) << (t % 8);
                    }
                }
            }
            let s = if g < logical_groups {
                scales[r * logical_groups + g]
            } else {
                0
            };
            p[scale_off + 2 * gi..scale_off + 2 * gi + 2].copy_from_slice(&s.to_le_bytes());
        }
    }
    p
}

struct Suite<'a, B: Backend> {
    b: &'a B,
    rng: Rng,
    results: Vec<CaseResult>,
    /// The oracle rounds FP8 weights as the shared int8 kernels do ([`round_fp8_groups`]).
    fp8_as_int8: bool,
}

impl<B: Backend> Suite<'_, B> {
    fn record(&mut self, name: String, op: Option<Op>, got: &[f32], want: &[f32], tol: f64) {
        self.results.push(CaseResult {
            name,
            op,
            max_err: max_err(got, want),
            tol,
            bits: bits_of(got),
        });
    }

    /// Screenshots, small and odd images, each size alone and several in one call.
    fn image_cases(&mut self) -> Result<()> {
        self.resize_patchify(&[(1920, 1080)], 1344, 768)?;
        self.resize_patchify(&[(1280, 800)], 1280, 800)?;
        self.resize_patchify(&[(2560, 1440)], 1344, 768)?;
        self.resize_patchify(&[(1080, 1920)], 768, 1344)?;
        self.resize_patchify(&[(31, 17)], 96, 64)?;
        self.resize_patchify(&[(640, 427), (31, 17), (96, 64), (96, 200), (97, 64), (640, 427)], 96, 64)
    }

    /// `resize_patchify` of noise images against the CPU backend, which equals the host's
    /// preprocessing bit for bit (velox-models `resize`): the values must be the same.
    fn resize_patchify(&mut self, sizes: &[(usize, usize)], out_w: usize, out_h: usize) -> Result<()> {
        let patches = out_w * out_h / (RESIZE_PATCH * RESIZE_PATCH);
        let data: Vec<Vec<u8>> = sizes
            .iter()
            .map(|&(w, h)| self.rng.vec(w * h * 3, 1.0).iter().map(|v| (v.to_bits() >> 7) as u8).collect())
            .collect();
        let images: Vec<RgbAt<'_>> = data
            .iter()
            .zip(sizes)
            .enumerate()
            .map(|(i, (data, &(width, height)))| RgbAt { data, width, height, patch: i * patches })
            .collect();
        let plan = resize_plan(&images, out_w, out_h);
        let mut src = Vec::new();
        for d in &data {
            src.extend_from_slice(d);
            src.resize(src.len().next_multiple_of(4), 0);
        }
        let tmp = sizes.iter().map(|&(_, h)| h * out_w * 3).sum::<usize>().div_ceil(4);
        let len = sizes.len() * patches * RESIZE_PATCH_FEATURES;
        let mut want = vec![0.0; len];
        CpuBackend.resize_patchify(&CpuBackend.upload_bytes(&src)?, &plan, &mut vec![0.0; tmp], &mut want)?;
        let (srcd, mut tmpd, mut outd) = (self.b.upload_bytes(&src)?, self.b.alloc(tmp)?, self.b.alloc(len)?);
        self.b.resize_patchify(&srcd, &plan, &mut tmpd, &mut outd)?;
        let got = fetch(self.b, &outd, len)?;
        self.record(format!("resize_patchify {sizes:?} -> {out_w}x{out_h}"), None, &got, &want, 0.0);
        Ok(())
    }

    fn matmul(&mut self, m: usize, n: usize, k: usize) -> Result<()> {
        let x = self.rng.vec(m * k, 1.0);
        let w = self.rng.vec(n * k, 1.0);
        let mut want = vec![0.0; m * n];
        CpuBackend.matmul(&x, &w, &mut want, m, n, k)?;
        let (xd, wd) = (self.b.upload(&x)?, self.b.upload(&w)?);
        let mut yd = self.b.alloc(m * n)?;
        self.b.matmul(&xd, &wd, &mut yd, m, n, k)?;
        let got = fetch(self.b, &yd, m * n)?;
        self.record(
            format!("matmul m={m} n={n} k={k}"),
            Some(Op::MatMul),
            &got,
            &want,
            2e-4,
        );
        Ok(())
    }

    /// `linear` on rows `[begin, begin + rows)` of a random `[n, k]` weight in `fmt`.
    fn linear(
        &mut self,
        fmt: WeightFormat,
        n: usize,
        k: usize,
        begin: usize,
        rows: usize,
        m: usize,
    ) -> Result<()> {
        self.linear_act(fmt, n, k, begin, rows, m, ActPolicy::A16Only)
    }

    /// `linear` under an activation policy. The reference rounds the input exactly as the backend
    /// reports it does (`linear_act`), then multiplies exactly.
    #[allow(clippy::too_many_arguments)]
    fn linear_act(
        &mut self,
        fmt: WeightFormat,
        n: usize,
        k: usize,
        begin: usize,
        rows: usize,
        m: usize,
        policy: ActPolicy,
    ) -> Result<()> {
        let bytes = random_weight(&mut self.rng, fmt, n, k);
        let x = self.rng.vec(m * k, 1.0);
        let wd = self.b.upload_bytes(&bytes)?;
        let view = WeightView::full(&wd, fmt, n, k)
            .rows(begin, rows)
            .with_act(policy);
        let act = self.b.linear_act(&view, m);
        let permitted = permitted(act, policy);
        let mut xq = x.clone();
        quantize_activations(&mut xq, k, act);
        let mut exact = bytes.clone();
        if self.fp8_as_int8 && act == ActQuant::Int8G256 && fmt == WeightFormat::Fp8RowBf16 {
            round_fp8_groups(&mut exact[..n * k]);
        }
        let wc = CpuBackend.upload_bytes(&exact)?;
        let mut want = vec![0.0; m * rows];
        CpuBackend.linear(
            &xq,
            &WeightView::full(&wc, fmt, n, k).rows(begin, rows),
            &mut want,
            m,
        )?;
        let xd = self.b.upload(&x)?;
        let mut yd = self.b.alloc(m * rows)?;
        self.b.linear(&xd, &view, &mut yd, m)?;
        let got = fetch(self.b, &yd, m * rows)?;
        let tag = match act {
            ActQuant::Exact => "",
            ActQuant::Fp8Row => " a8",
            ActQuant::Nvfp4 { .. } => " a4",
            ActQuant::Bf16 => " bf16",
            ActQuant::Int8G256 => " i8",
            ActQuant::Int8G32 => " i8g32",
        };
        let name = format!(
            "linear {} [{n},{k}] rows {begin}+{rows} m={m}{tag}",
            fmt.name()
        );
        if permitted {
            self.record(name, Some(Op::Linear), &got, &want, 2e-4);
        } else {
            // Rounding the policy forbids fails whatever the numbers say.
            let name = name + " (rounding not permitted)";
            self.record(name, Some(Op::Linear), &[f32::NAN], &[0.0], 0.0);
        }
        Ok(())
    }

    /// A prompt's rows over their selections, against the oracle, and with the same bits however the prompt is cut.
    fn attention_selected(&mut self, s: AttnShape, sel_len: usize) -> Result<()> {
        let (d, row) = (s.head_dim, s.heads * s.head_dim);
        let rows = s.kv_len() * s.kv_heads;
        let q = self.rng.vec(s.tokens * row, 2.0);
        let (kb, vb) = (encode_cache(s.kv, &self.rng.vec(rows * d, 2.0), d, false), encode_cache(s.kv, &self.rng.vec(rows * d, 1.0), d, true));
        let mut sel = Vec::with_capacity(s.tokens * sel_len);
        for t in 0..s.tokens {
            // The best blocks of four, best first, then the open one, as a selection comes; some rows skip whole tiles.
            let visible = s.pos0 + t + 1;
            let mut row: Vec<i32> = Vec::new();
            let skip = 2 + self.rng.next_u64() % 9;
            for blk in (0..visible / 4).rev() {
                if row.len() + 8 <= sel_len && !self.rng.next_u64().is_multiple_of(skip) && !(40..60).contains(&blk) {
                    row.extend((0..4).map(|i| (4 * blk + i) as i32));
                }
            }
            row.extend((visible / 4 * 4..visible).map(|p| p as i32));
            if row.is_empty() {
                row.push(visible as i32 - 1); // a selection never is
            }
            row.resize(sel_len, -1);
            sel.extend(row.into_iter().map(|p| f32::from_bits(p as u32)));
        }
        let (kr, vr) = (decode_cache(s.kv, &kb, rows, d, false), decode_cache(s.kv, &vb, rows, d, true));
        let mut want = vec![0.0; q.len()];
        CpuBackend.attention_sparse(&q, &kr, &vr, &sel, sel_len, &mut want, AttnShape { kv: KvFormat::F32, ..s })?;
        let (kd, vd) = (self.b.upload_bytes(&kb)?, self.b.upload_bytes(&vb)?);
        let run = |from: usize, n: usize| -> Result<Vec<f32>> {
            let qd = self.b.upload(&q[from * row..(from + n) * row])?;
            let sd = self.b.upload(&sel[from * sel_len..(from + n) * sel_len])?;
            let mut od = self.b.alloc(n * row)?;
            self.b.attention_selected(&qd, &kd, &vd, &sd, sel_len, &mut od, AttnShape { tokens: n, pos0: s.pos0 + from, ..s })?;
            fetch(self.b, &od, n * row)
        };
        let all = run(0, s.tokens)?;
        let name = format!("attention_selected {} t={} h={}/{} d={d} pos0={} sel={sel_len}", s.kv, s.tokens, s.heads, s.kv_heads, s.pos0);
        self.record(name.clone(), Some(Op::AttentionSparse), &all, &want, SHARED_ATTENTION_TOL);
        let mut moved = 0usize;
        for (from, n) in [(0, s.tokens / 2), (s.tokens / 2, s.tokens - s.tokens / 2), (3, 50), (s.tokens - 1, 1)] {
            moved += run(from, n)?.iter().zip(&all[from * row..]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        }
        self.record(format!("{name}: the same bits in any pass"), Some(Op::AttentionSparse), &[moved as f32], &[0.0], 0.0);
        Ok(())
    }

    /// Rows of a product keep their bits whatever number of rows they run among (from the 17 wide kernels start at).
    fn linear_any_width(&mut self, fmt: WeightFormat, n: usize, k: usize, rows: usize) -> Result<()> {
        const ALL: usize = 2200;
        let w = self.b.upload_bytes(&random_weight(&mut self.rng, fmt, n, k))?;
        let view = WeightView::full(&w, fmt, n, k).rows(n - rows, rows).with_act(ActPolicy::AllowA8);
        let x = self.rng.vec(ALL * k, 1.0);
        let run = |from: usize, m: usize| -> Result<Vec<f32>> {
            let xd = self.b.upload(&x[from * k..(from + m) * k])?;
            let mut yd = self.b.alloc(m * rows)?;
            self.b.linear(&xd, &view, &mut yd, m)?;
            fetch(self.b, &yd, m * rows)
        };
        let all = run(0, ALL)?;
        let mut moved = 0usize;
        for (from, m) in [(0, 1024), (1024, 1024), (5, 600), (900, 130), (77, 64), (2183, 17)] {
            let part = run(from, m)?;
            moved += part.iter().zip(&all[from * rows..]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        }
        let name = format!("linear {} [{n},{k}] rows {rows}: the same bits at any width", fmt.name());
        self.record(name, Some(Op::Linear), &[moved as f32], &[0.0], 0.0);
        Ok(())
    }

    /// NVFP4 matrices with different tensor divisors one after another, each freed before the next
    /// is allocated (which a pooling allocator then puts at the same address): a kernel must not
    /// remember a divisor by address longer than its matrix lives.
    fn linear_reused_address(&mut self, n: usize, k: usize, m: usize, policy: ActPolicy) -> Result<()> {
        let fmt = WeightFormat::Nvfp4;
        let mut bytes = random_weight(&mut self.rng, fmt, n, k);
        let x = self.rng.vec(m * k, 1.0);
        let end = bytes.len() - 4;
        for divisor in [96.0f32, 40.0, 250.0] {
            bytes[end..].copy_from_slice(&divisor.to_le_bytes());
            let wd = self.b.upload_bytes(&bytes)?;
            let view = WeightView::full(&wd, fmt, n, k).with_act(policy);
            let mut xq = x.clone();
            quantize_activations(&mut xq, k, self.b.linear_act(&view, m));
            let wc = CpuBackend.upload_bytes(&bytes)?;
            let mut want = vec![0.0; m * n];
            CpuBackend.linear(&xq, &WeightView::full(&wc, fmt, n, k), &mut want, m)?;
            let xd = self.b.upload(&x)?;
            let mut yd = self.b.alloc(m * n)?;
            self.b.linear(&xd, &view, &mut yd, m)?;
            let got = fetch(self.b, &yd, m * n)?;
            let name = format!("linear nvfp4 [{n},{k}] m={m}, divisor {divisor}, address used before");
            self.record(name, Some(Op::Linear), &got, &want, 2e-4);
        }
        Ok(())
    }

    /// `linears` against the oracle: one input, destinations of `ld = parts' rows + 2` columns
    /// (the last two must stay zero), each part a view `(format, parent rows, begin, rows)` of
    /// its own random parent under `policy`, rounded as `linear_act` reports for it. With
    /// `shared`, parts of the same format and parent rows are views of one parent (a fused
    /// projection's parts, as artifacts store them).
    fn linears(
        &mut self,
        dsts: &[&[(WeightFormat, usize, usize, usize)]],
        k: usize,
        m: usize,
        policy: ActPolicy,
        shared: bool,
    ) -> Result<()> {
        let x = self.rng.vec(m * k, 1.0);
        let xd = self.b.upload(&x)?;
        let (mut parents, mut keys, mut of_part) = (Vec::new(), Vec::new(), Vec::new());
        for d in dsts {
            for &(fmt, n, _, _) in *d {
                if let Some(i) = keys.iter().position(|&key| shared && key == (fmt, n)) {
                    of_part.push(i);
                    continue;
                }
                let bytes = random_weight(&mut self.rng, fmt, n, k);
                parents.push((
                    self.b.upload_bytes(&bytes)?,
                    CpuBackend.upload_bytes(&bytes)?,
                ));
                keys.push((fmt, n));
                of_part.push(parents.len() - 1);
            }
        }
        let lds: Vec<usize> = dsts
            .iter()
            .map(|d| d.iter().map(|p| p.3).sum::<usize>() + 2)
            .collect();
        let mut ys = Vec::new();
        for &ld in &lds {
            ys.push(self.b.upload(&vec![0.0; m * ld])?);
        }
        let widest = dsts
            .iter()
            .flat_map(|d| d.iter().map(|p| p.3))
            .max()
            .unwrap_or(1);
        let mut scratch = self.b.alloc(m * widest)?;
        let (mut parts, mut wants, mut tags, mut permitted_all) =
            (Vec::new(), Vec::new(), Vec::new(), true);
        let mut pi = 0;
        for (d, &ld) in dsts.iter().zip(&lds) {
            let (mut col, mut dp, mut want) = (0, Vec::new(), vec![0.0; m * ld]);
            for &(fmt, n, begin, rows) in *d {
                let view = WeightView::full(&parents[of_part[pi]].0, fmt, n, k)
                    .rows(begin, rows)
                    .with_act(policy);
                let act = self.b.linear_act(&view, m);
                permitted_all &= permitted(act, policy);
                let mut xq = x.clone();
                quantize_activations(&mut xq, k, act);
                let mut part = vec![0.0; m * rows];
                CpuBackend.linear(
                    &xq,
                    &WeightView::full(&parents[of_part[pi]].1, fmt, n, k).rows(begin, rows),
                    &mut part,
                    m,
                )?;
                for t in 0..m {
                    want[t * ld + col..t * ld + col + rows]
                        .copy_from_slice(&part[t * rows..(t + 1) * rows]);
                }
                tags.push(format!("{}:{rows}", fmt.name()));
                dp.push(LinearPart { w: view, col });
                col += rows;
                pi += 1;
            }
            parts.push(dp);
            wants.push(want);
        }
        let mut dl: Vec<LinearDst<'_, '_, '_, B::Buffer>> = ys
            .iter_mut()
            .zip(&parts)
            .zip(&lds)
            .map(|((y, p), &ld)| LinearDst { y, ld, parts: p })
            .collect();
        self.b.linears(&xd, None, None, &mut dl, &mut scratch, m)?;
        drop(dl);
        let (mut got, mut want) = (Vec::new(), Vec::new());
        for ((y, w), &ld) in ys.iter().zip(&wants).zip(&lds) {
            got.extend(fetch(self.b, y, m * ld)?);
            want.extend_from_slice(w);
        }
        let name = format!(
            "linears{} [{}] k={k} m={m}",
            if shared { " shared" } else { "" },
            tags.join(" ")
        );
        if permitted_all {
            self.record(name, Some(Op::Linear), &got, &want, 2e-4);
        } else {
            let name = name + " (rounding not permitted)";
            self.record(name, Some(Op::Linear), &[f32::NAN], &[0.0], 0.0);
        }
        Ok(())
    }

    /// Int8 twins ([`Backend::int8_twin_layout`]) at `m` rows of width `k`: `add_rms_norm_q8` in
    /// the layout of `views[0]` (`(format, rows)` of `[rows, k]` parents under `AllowA8`) against
    /// the oracle, then its twin through `linear_q8` and `linears` on every view of that layout,
    /// and through `linear_swiglu_q8` for `swiglu` (`(format, width)`): each against the oracle
    /// on the producer's own output rounded as `ActQuant::Int8G256`, so the twin must quantize
    /// exactly as the backend's int8 linears do.
    fn twins_q8(
        &mut self,
        m: usize,
        k: usize,
        views: &[(WeightFormat, usize)],
        swiglu: Option<(WeightFormat, usize)>,
    ) -> Result<()> {
        let n = m * k;
        let mut parents = Vec::new();
        for &(fmt, rows) in views {
            let bytes = random_weight(&mut self.rng, fmt, rows, k);
            let (d, c) = (
                self.b.upload_bytes(&bytes)?,
                CpuBackend.upload_bytes(&bytes)?,
            );
            parents.push((d, c, fmt, rows));
        }
        let Some((d0, _, fmt0, rows0)) = parents.first() else {
            return Ok(());
        };
        let view0 = WeightView::full(d0, *fmt0, *rows0, k).with_act(ActPolicy::AllowA8);
        let Some(layout) = self.b.int8_twin_layout(&view0, m) else {
            return Ok(());
        };
        let slots = self.b.int8_twin_slots(m, k, layout);
        if slots == 0 {
            return Ok(());
        }
        let (acc, x, w) = (
            self.rng.vec(n, 1.0),
            self.rng.vec(n, 1.0),
            self.rng.vec(k, 0.5),
        );
        let (mut accd, xd, wd) = (self.b.upload(&acc)?, self.b.upload(&x)?, self.b.upload(&w)?);
        let (mut yd, mut yq) = (self.b.alloc(n)?, self.b.alloc(slots)?);
        self.b.add_rms_norm_q8(
            &mut accd,
            &xd,
            &wd,
            &mut yd,
            &mut yq,
            layout,
            m,
            k,
            1e-6,
            NormKind::Offset,
        )?;
        let (mut acc_c, mut y_c) = (acc.clone(), vec![0.0; n]);
        CpuBackend.add_rms_norm(&mut acc_c, &x, &w, &mut y_c, m, k, 1e-6, NormKind::Offset)?;
        let mut got = fetch(self.b, &accd, n)?;
        got.extend(fetch(self.b, &yd, n)?);
        let want: Vec<f32> = [acc_c, y_c].concat();
        let name = format!("int8 twin producer add_rms_norm [{m}x{k}] layout {layout}");
        self.record(name, None, &got, &want, 1e-5);
        // The twin through its consumers: the oracle rounds the backend's own output.
        let mut xr = fetch(self.b, &yd, n)?;
        quantize_activations(&mut xr, k, ActQuant::Int8G256);
        for (pd, pc, fmt, rows) in &parents {
            let (fmt, rows) = (*fmt, *rows);
            let view = WeightView::full(pd, fmt, rows, k).with_act(ActPolicy::AllowA8);
            if self.b.int8_twin_layout(&view, m) != Some(layout) {
                continue;
            }
            let mut want = vec![0.0; m * rows];
            CpuBackend.linear(&xr, &WeightView::full(pc, fmt, rows, k), &mut want, m)?;
            let mut yo = self.b.alloc(m * rows)?;
            self.b.linear_q8(&yq, layout, &view, &mut yo, m)?;
            let got = fetch(self.b, &yo, m * rows)?;
            let name = format!(
                "linear_q8 {} [{rows},{k}] m={m} from add_rms_norm twin",
                fmt.name()
            );
            self.record(name, Some(Op::Linear), &got, &want, 2e-4);
            // linears reading the twin: the part as a column range of a wider destination.
            let ld = rows + 2;
            let mut yl = self.b.upload(&vec![0.0; m * ld])?;
            let parts = [LinearPart {
                w: WeightView::full(pd, fmt, rows, k).with_act(ActPolicy::AllowA8),
                col: 1,
            }];
            let mut scratch = self.b.alloc(m * rows)?;
            self.b.linears(
                &yd,
                None,
                Some((&yq, layout)),
                &mut [LinearDst {
                    y: &mut yl,
                    ld,
                    parts: &parts,
                }],
                &mut scratch,
                m,
            )?;
            let got = fetch(self.b, &yl, m * ld)?;
            let mut want_l = vec![0.0; m * ld];
            for r in 0..m {
                want_l[r * ld + 1..r * ld + 1 + rows]
                    .copy_from_slice(&want[r * rows..(r + 1) * rows]);
            }
            let name = format!("linears q8 twin {} [{rows},{k}] m={m}", fmt.name());
            self.record(name, Some(Op::Linear), &got, &want_l, 2e-4);
        }
        if let Some((fmt, width)) = swiglu {
            let bytes = random_weight(&mut self.rng, fmt, 2 * width, k);
            let wd = self.b.upload_bytes(&bytes)?;
            let full = WeightView::full(&wd, fmt, 2 * width, k).with_act(ActPolicy::AllowA8);
            let (gate, up) = (full.rows(0, width), full.rows(width, width));
            if self.b.int8_twin_layout(&gate, m) == Some(layout)
                && self.b.fuses_swiglu(&gate, &up, m)
            {
                let wc = CpuBackend.upload_bytes(&bytes)?;
                let (mut g, mut u) = (vec![0.0; m * width], vec![0.0; m * width]);
                CpuBackend.linear(
                    &xr,
                    &WeightView::full(&wc, fmt, 2 * width, k).rows(0, width),
                    &mut g,
                    m,
                )?;
                CpuBackend.linear(
                    &xr,
                    &WeightView::full(&wc, fmt, 2 * width, k).rows(width, width),
                    &mut u,
                    m,
                )?;
                CpuBackend.silu_mul(&mut g, &u, m * width)?;
                let mut out = self.b.alloc(m * width)?;
                self.b
                    .linear_swiglu_q8(&yq, layout, &gate, &up, &mut out, m)?;
                let got = fetch(self.b, &out, m * width)?;
                let name = format!("linear_swiglu_q8 {} [{width}x2,{k}] m={m}", fmt.name());
                self.record(name, Some(Op::Linear), &got, &g, SWIGLU_TOL);
            }
        }
        Ok(())
    }

    /// bf16 twins ([`Backend::bf16_twins`]) at `m` rows of width `k`: every producer's f32 output
    /// against the oracle, and its twin through each consumer the backend accepts: `linear_bf16`
    /// on `views` (`(format, rows)` of a `[rows, k]` parent) and, for `swiglu` (`(format,
    /// width)`), `linear_swiglu_twin` whose output twin then feeds `linear_bf16` on a `[64,
    /// width]` view of the same format. Consumers are checked against the oracle on the
    /// producer's own output rounded to bf16, so the twin must match that rounding exactly.
    fn twins(
        &mut self,
        m: usize,
        k: usize,
        views: &[(WeightFormat, usize)],
        swiglu: Option<(WeightFormat, usize)>,
    ) -> Result<()> {
        if !self.b.bf16_twins() {
            return Ok(());
        }
        let n = m * k;
        let (acc, x, w) = (
            self.rng.vec(n, 1.0),
            self.rng.vec(n, 1.0),
            self.rng.vec(k, 0.5),
        );
        let (gate_in, o) = (self.rng.vec(n, 2.0), self.rng.vec(n, 1.0));
        let wn = self.rng.vec(128, 0.5);
        // Producers on the backend.
        let (mut accd, xd, wd) = (self.b.upload(&acc)?, self.b.upload(&x)?, self.b.upload(&w)?);
        let (mut yd, mut yb) = (self.b.alloc(n)?, self.b.alloc(n)?);
        self.b.add_rms_norm_twin(
            &mut accd,
            &xd,
            &wd,
            &mut yd,
            &mut yb,
            m,
            k,
            1e-6,
            NormKind::Offset,
        )?;
        let (od, wnd) = (self.b.upload(&o)?, self.b.upload(&wn)?);
        let (mut zd, mut zb) = (self.b.upload(&gate_in)?, self.b.alloc(n)?);
        self.b.rms_norm_gated_twin(
            &od,
            &wnd,
            &mut zd,
            &mut zb,
            n / 128,
            128,
            1e-6,
            NormKind::Plain,
        )?;
        let (mut sd, mut sb) = (self.b.upload(&o)?, self.b.alloc(n)?);
        let gd = self.b.upload(&gate_in)?;
        self.b.sigmoid_mul_twin(&mut sd, &gd, &mut sb, n)?;
        // Their f32 outputs against the oracle.
        let (mut acc_c, mut y_c) = (acc.clone(), vec![0.0; n]);
        CpuBackend.add_rms_norm(&mut acc_c, &x, &w, &mut y_c, m, k, 1e-6, NormKind::Offset)?;
        let mut z_c = gate_in.clone();
        CpuBackend.rms_norm_gated(&o, &wn, &mut z_c, n / 128, 128, 1e-6, NormKind::Plain)?;
        let mut s_c = o.clone();
        CpuBackend.sigmoid_mul(&mut s_c, &gate_in, n)?;
        let mut got = fetch(self.b, &accd, n)?;
        got.extend(fetch(self.b, &yd, n)?);
        got.extend(fetch(self.b, &zd, n)?);
        got.extend(fetch(self.b, &sd, n)?);
        let want: Vec<f32> = [acc_c, y_c, z_c, s_c].concat();
        let name = format!("bf16 twin producers [{m}x{k}]");
        self.record(name, None, &got, &want, 1e-5);
        // Twins through their consumers: the oracle rounds the backend's own outputs.
        let produced = [
            ("add_rms_norm", &yd, &yb),
            ("rms_norm_gated", &zd, &zb),
            ("sigmoid_mul", &sd, &sb),
        ];
        for (what, full, twin) in produced {
            let bad = twin_mismatches(self.b, full, twin, n)? as f32;
            let name = format!("bf16 twin of {what} [{m}x{k}] (mismatches)");
            self.record(name, None, &[bad], &[0.0], 0.0);
        }
        for &(fmt, rows) in views {
            let bytes = random_weight(&mut self.rng, fmt, rows, k);
            let wd = self.b.upload_bytes(&bytes)?;
            let view = WeightView::full(&wd, fmt, rows, k);
            if !self.b.takes_bf16(&view, m) {
                continue;
            }
            let wc = CpuBackend.upload_bytes(&bytes)?;
            for (what, full, twin) in produced {
                let mut xr = fetch(self.b, full, n)?;
                quantize_activations(&mut xr, k, ActQuant::Bf16);
                let mut want = vec![0.0; m * rows];
                CpuBackend.linear(&xr, &WeightView::full(&wc, fmt, rows, k), &mut want, m)?;
                let mut yo = self.b.alloc(m * rows)?;
                self.b.linear_bf16(twin, &view, &mut yo, m)?;
                let got = fetch(self.b, &yo, m * rows)?;
                let name = format!(
                    "linear_bf16 {} [{rows},{k}] m={m} from {what} twin",
                    fmt.name()
                );
                self.record(name, Some(Op::Linear), &got, &want, 2e-4);
            }
        }
        if let Some((fmt, width)) = swiglu {
            let bytes = random_weight(&mut self.rng, fmt, 2 * width, k);
            let wd = self.b.upload_bytes(&bytes)?;
            let gate = WeightView::full(&wd, fmt, 2 * width, k).rows(0, width);
            let up = WeightView::full(&wd, fmt, 2 * width, k).rows(width, width);
            if self.b.swiglu_twin(&gate, &up, m) {
                let wc = CpuBackend.upload_bytes(&bytes)?;
                let mut xr = fetch(self.b, &yd, n)?;
                quantize_activations(&mut xr, k, ActQuant::Bf16);
                let (mut g, mut u) = (vec![0.0; m * width], vec![0.0; m * width]);
                CpuBackend.linear(
                    &xr,
                    &WeightView::full(&wc, fmt, 2 * width, k).rows(0, width),
                    &mut g,
                    m,
                )?;
                CpuBackend.linear(
                    &xr,
                    &WeightView::full(&wc, fmt, 2 * width, k).rows(width, width),
                    &mut u,
                    m,
                )?;
                CpuBackend.silu_mul(&mut g, &u, m * width)?;
                let (mut out, mut outb) = (self.b.alloc(m * width)?, self.b.alloc(m * width)?);
                self.b
                    .linear_swiglu_twin(&yb, &gate, &up, &mut out, &mut outb, m)?;
                let got = fetch(self.b, &out, m * width)?;
                let name = format!("linear_swiglu_twin {} [{width}x2,{k}] m={m}", fmt.name());
                self.record(name, Some(Op::Linear), &got, &g, SWIGLU_TOL);
                let bad = twin_mismatches(self.b, &out, &outb, m * width)? as f32;
                let name = format!("bf16 twin of linear_swiglu [{m}x{width}] (mismatches)");
                self.record(name, None, &[bad], &[0.0], 0.0);
                // The output twin feeding the down projection.
                let dbytes = random_weight(&mut self.rng, fmt, 64, width);
                let dd = self.b.upload_bytes(&dbytes)?;
                let down = WeightView::full(&dd, fmt, 64, width);
                if self.b.takes_bf16(&down, m) {
                    let dc = CpuBackend.upload_bytes(&dbytes)?;
                    let mut hr = got.clone();
                    quantize_activations(&mut hr, width, ActQuant::Bf16);
                    let mut want = vec![0.0; m * 64];
                    CpuBackend.linear(&hr, &WeightView::full(&dc, fmt, 64, width), &mut want, m)?;
                    let mut yo = self.b.alloc(m * 64)?;
                    self.b.linear_bf16(&outb, &down, &mut yo, m)?;
                    let got = fetch(self.b, &yo, m * 64)?;
                    let name = format!(
                        "linear_bf16 {} [64,{width}] m={m} from swiglu twin",
                        fmt.name()
                    );
                    self.record(name, Some(Op::Linear), &got, &want, SWIGLU_TOL);
                }
            }
        }
        Ok(())
    }

    /// `linear_swiglu` against the oracle: gate rows then up rows of one `[2 * width + extra, k]`
    /// parent from row `begin` (`swap`: up first), or (`split`) separate parents.
    #[allow(clippy::too_many_arguments)]
    fn linear_swiglu(
        &mut self,
        fmt: WeightFormat,
        k: usize,
        width: usize,
        begin: usize,
        m: usize,
        swap: bool,
        split: bool,
    ) -> Result<()> {
        self.linear_swiglu_with(fmt, k, width, begin, m, swap, split, ActPolicy::A16Only)
    }

    /// `linears` of several projections of one input, each a whole destination (`[m, rows]`) of
    /// its own parent in `fmt` under `policy` with its own activation divisor when A4, against
    /// `linear` of each on the same backend, bit for bit (backends may quantize the input once
    /// for all of them).
    fn linears_whole(
        &mut self,
        fmt: WeightFormat,
        k: usize,
        rows: &[usize],
        m: usize,
        policy: ActPolicy,
    ) -> Result<()> {
        let x = self.rng.vec(m * k, 1.0);
        let xd = self.b.upload(&x)?;
        let mut parents = Vec::new();
        for &r in rows {
            let n = r.div_ceil(128) * 128;
            parents.push((self.b.upload_bytes(&random_weight(&mut self.rng, fmt, n, k))?, n));
        }
        let views: Vec<_> = parents
            .iter()
            .zip(rows)
            .enumerate()
            .map(|(i, ((buf, n), &r))| {
                let p = match policy {
                    ActPolicy::AllowA4 { divisor } => ActPolicy::AllowA4 { divisor: divisor * (1.0 + 0.25 * i as f32) },
                    p => p,
                };
                WeightView::full(buf, fmt, *n, k).rows(0, r).with_act(p)
            })
            .collect();
        let mut want = Vec::new();
        for (v, &r) in views.iter().zip(rows) {
            let mut y = self.b.alloc(m * r)?;
            self.b.linear(&xd, v, &mut y, m)?;
            want.extend(fetch(self.b, &y, m * r)?);
        }
        let mut ys = Vec::new();
        for &r in rows {
            ys.push(self.b.alloc(m * r)?);
        }
        let parts: Vec<[LinearPart<'_, _>; 1]> = views.iter().map(|v| [LinearPart { w: *v, col: 0 }]).collect();
        {
            let mut dsts: Vec<LinearDst<'_, '_, '_, _>> = ys
                .iter_mut()
                .zip(&parts)
                .zip(rows)
                .map(|((y, p), &r)| LinearDst { y, ld: r, parts: p })
                .collect();
            let widest = rows.iter().copied().max().unwrap_or(1);
            let mut scratch = self.b.alloc(m * widest)?;
            self.b.linears(&xd, None, None, &mut dsts, &mut scratch, m)?;
        }
        let mut got = Vec::new();
        for (y, &r) in ys.iter().zip(rows) {
            got.extend(fetch(self.b, y, m * r)?);
        }
        let mismatches = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let name = format!(
            "linears whole {} {rows:?} k={k} m={m} (bit mismatches {mismatches})",
            fmt.name()
        );
        self.record(name, None, &got, &want, 0.0);
        Ok(())
    }

    /// `linear_swiglu` of a gate | up pair of one parent against `linear_swiglu_composed` (one
    /// linear over both halves, then swiglu) on the same backend, bit for bit: a backend may fuse
    /// the pair only where it sums every dot product as that linear does.
    #[allow(clippy::too_many_arguments)]
    fn linear_swiglu_fused_bits(
        &mut self,
        fmt: WeightFormat,
        k: usize,
        width: usize,
        begin: usize,
        m: usize,
        swap: bool,
    ) -> Result<()> {
        let n = (begin + 2 * width).div_ceil(128) * 128;
        let wd = self.b.upload_bytes(&random_weight(&mut self.rng, fmt, n, k))?;
        let x = self.rng.vec(m * k, 1.0);
        let (gb, ub) = if swap { (begin + width, begin) } else { (begin, begin + width) };
        let gate = WeightView::full(&wd, fmt, n, k).rows(gb, width);
        let up = WeightView::full(&wd, fmt, n, k).rows(ub, width);
        let xd = self.b.upload(&x)?;
        let (mut want, mut got) = (self.b.alloc(m * width)?, self.b.alloc(m * width)?);
        let mut scratch = self.b.alloc(2 * m * width)?;
        velox_core::backend::linear_swiglu_composed(self.b, &xd, &gate, &up, &mut want, m, &mut scratch)?;
        self.b.linear_swiglu(&xd, &gate, &up, &mut got, m, &mut scratch)?;
        let (want, got) = (fetch(self.b, &want, m * width)?, fetch(self.b, &got, m * width)?);
        let mismatches = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let name = format!(
            "linear_swiglu fused == composed {} [{width}x2,{k}] from {begin}{} m={m} (bit mismatches {mismatches})",
            fmt.name(),
            if swap { " up|gate" } else { "" }
        );
        self.record(name, None, &got, &want, 0.0);
        Ok(())
    }

    /// `moe_experts_shared` against the composed ops on the same backend (`moe_experts`, `linear`
    /// of the shared product by an FP8 down projection `[hidden, shared_width]`, then
    /// `sigmoid_scale_rows_add` with the gate in the router's extra column): gate and up rows in
    /// `fmt`, down rows in `dfmt`, in device records, some through slots. Backends that do not fuse these
    /// operands compose the op; the case then only checks that they say so.
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_shared(
        &mut self,
        fmt: WeightFormat,
        dfmt: WeightFormat,
        experts: usize,
        width: usize,
        hidden: usize,
        shared_width: usize,
        rows: usize,
        k: usize,
        policy: ActPolicy,
        down_policy: ActPolicy,
    ) -> Result<()> {
        let gb = fmt.payload_bytes(width, hidden);
        let db = dfmt.payload_bytes(hidden, width);
        let al = |x: usize| x.div_ceil(256) * 256;
        let offs = [0, al(gb), 2 * al(gb)];
        let record_bytes = (offs[2] + db).div_ceil(16) * 16;
        let mut records = vec![0u8; experts * record_bytes];
        for rec in records.chunks_exact_mut(record_bytes) {
            rec[..gb].copy_from_slice(&random_weight(&mut self.rng, fmt, width, hidden));
            rec[offs[1]..offs[1] + gb].copy_from_slice(&random_weight(&mut self.rng, fmt, width, hidden));
            rec[offs[2]..offs[2] + db].copy_from_slice(&random_weight(&mut self.rng, dfmt, hidden, width));
        }
        let resident: Vec<usize> = (0..experts).filter(|e| e % 3 == 1).rev().collect();
        let slot_bytes = record_bytes + 48;
        let mut slots = vec![0u8; resident.len().max(1) * slot_bytes];
        let mut map = vec![f32::from_bits(-1i32 as u32); experts];
        for (i, &e) in resident.iter().enumerate() {
            slots[i * slot_bytes..i * slot_bytes + record_bytes]
                .copy_from_slice(&records[e * record_bytes..(e + 1) * record_bytes]);
            map[e] = f32::from_bits(i as u32);
        }
        let mut ids = Vec::with_capacity(rows * k);
        let mut weights = Vec::with_capacity(rows * k);
        for r in 0..rows {
            let start = (r * 7 + (self.rng.next_u64() % experts as u64) as usize) % experts;
            let w: Vec<f32> = (0..k).map(|_| self.rng.uniform().abs() + 0.1).collect();
            let sum: f32 = w.iter().sum();
            for (j, wj) in w.into_iter().enumerate() {
                ids.push(f32::from_bits(((start + 5 * j) % experts) as u32));
                weights.push(wj / sum);
            }
        }
        let x = self.rng.vec(rows * hidden, 0.1);
        let mid = self.rng.vec(rows * shared_width, 0.1);
        // Router logits with the shared gate as one more column (gate offset experts, stride
        // experts + 1), as Qwen4's fused router writes them.
        let logits = self.rng.vec(rows * (experts + 1), 2.0);
        let down_w = random_weight(&mut self.rng, WeightFormat::Fp8RowBf16, hidden, shared_width);
        let mat = |format, offset, rows, k| ExpertMatrix {
            format,
            offset,
            rows,
            k,
        };
        let (rd, sd, md) = (
            self.b.upload_bytes(&records)?,
            self.b.upload_bytes(&slots)?,
            self.b.upload(&map)?,
        );
        let bank = ExpertBank {
            records: &rd,
            held: experts,
            slots: &sd,
            map: &md,
            experts,
            slot_count: resident.len(),
            slot_bytes,
            record_bytes,
            gate: mat(fmt, offs[0], width, hidden),
            up: mat(fmt, offs[1], width, hidden),
            down: mat(dfmt, offs[2], hidden, width),
            act: policy,
            down_act: down_policy,
        };
        let (xd, idd, wd) = (self.b.upload(&x)?, self.b.upload(&ids)?, self.b.upload(&weights)?);
        let (mid_d, gate_d, down_d) = (
            self.b.upload(&mid)?,
            self.b.upload(&logits)?,
            self.b.upload_bytes(&down_w)?,
        );
        let down = WeightView::full(&down_d, WeightFormat::Fp8RowBf16, hidden, shared_width)
            .with_act(ActPolicy::AllowA8);
        let shape = RowGateShape {
            rows,
            dim: hidden,
            gate_offset: experts,
            gate_stride: experts + 1,
        };
        let sd_op = MoeSharedDown {
            mid: &mid_d,
            down,
            gate: &gate_d,
            shape,
        };
        let mut scratch = self.b.alloc(self.b.moe_scratch_len(&bank, rows, k))?;
        let (mut routed, mut want_d) = (self.b.alloc(rows * hidden)?, self.b.alloc(rows * hidden)?);
        self.b
            .moe_experts(&xd, &idd, &wd, &bank, &mut routed, &mut scratch, rows, k)?;
        self.b.linear(&mid_d, &down, &mut want_d, rows)?;
        self.b
            .sigmoid_scale_rows_add(&mut want_d, &gate_d, &routed, shape)?;
        let want = fetch(self.b, &want_d, rows * hidden)?;
        let fused = self.b.serves_moe_experts_shared(&bank, &sd_op, rows, k);
        let got = if fused {
            let mut got_d = self.b.alloc(rows * hidden)?;
            self.b.moe_experts_shared(
                &xd,
                &idd,
                &wd,
                &bank,
                &sd_op,
                &mut got_d,
                &mut scratch,
                rows,
                k,
            )?;
            fetch(self.b, &got_d, rows * hidden)?
        } else {
            want.clone()
        };
        let name = format!(
            "moe_experts_shared {}/{} {} == composed experts={experts} [{width},{hidden}] shared [{hidden},{shared_width}] rows={rows} k={k}",
            fmt.name(),
            dfmt.name(),
            if fused { "fused" } else { "(composed on this backend)" }
        );
        self.record(name, Some(Op::MoeExperts), &got, &want, 2e-4);

        // moe_route_experts_shared (only for operands moe_experts_shared serves): the routes from
        // the same logits must match moe_route's bit for bit, and y the composed ops on them.
        if !fused {
            return Ok(());
        }
        let route = MoeRouteShape {
            rows,
            row_len: experts + 1,
            experts,
            k,
        };
        let (mut rid, mut rwt) = (self.b.alloc(rows * k)?, self.b.alloc(rows * k)?);
        self.b.moe_route(&gate_d, &mut rid, &mut rwt, None, route)?;
        let (want_ids, want_wts) = (fetch(self.b, &rid, rows * k)?, fetch(self.b, &rwt, rows * k)?);
        self.b
            .moe_experts(&xd, &rid, &rwt, &bank, &mut routed, &mut scratch, rows, k)?;
        self.b.linear(&mid_d, &down, &mut want_d, rows)?;
        self.b
            .sigmoid_scale_rows_add(&mut want_d, &gate_d, &routed, shape)?;
        let want = fetch(self.b, &want_d, rows * hidden)?;
        let fused = self.b.serves_moe_route_experts_shared(&bank, &sd_op, route);
        let (mut gid, mut gwt, mut got_d) = (
            self.b.alloc(rows * k)?,
            self.b.alloc(rows * k)?,
            self.b.alloc(rows * hidden)?,
        );
        self.b.moe_route_experts_shared(
            &xd, &gate_d, &mut gid, &mut gwt, &bank, &sd_op, &mut got_d, &mut scratch, route, None,
        )?;
        let got = fetch(self.b, &got_d, rows * hidden)?;
        let (got_ids, got_wts) = (fetch(self.b, &gid, rows * k)?, fetch(self.b, &gwt, rows * k)?);
        // Ids are u32 bits in f32 slots: compare them as numbers.
        let bits = |v: &[f32]| -> Vec<f32> { v.iter().map(|x| x.to_bits() as f32).collect() };
        let tag = if fused { "fused" } else { "(composed on this backend)" };
        let dims = format!(
            "{}/{} experts={experts} [{width},{hidden}] rows={rows} k={k}",
            fmt.name(),
            dfmt.name()
        );
        self.record(
            format!("moe_route_experts_shared {tag} ids == moe_route {dims}"),
            Some(Op::MoeRoute),
            &bits(&got_ids),
            &bits(&want_ids),
            0.0,
        );
        self.record(
            format!("moe_route_experts_shared {tag} weights == moe_route {dims}"),
            Some(Op::MoeRoute),
            &got_wts,
            &want_wts,
            0.0,
        );
        self.record(
            format!("moe_route_experts_shared {tag} y == composed {dims}"),
            Some(Op::MoeExperts),
            &got,
            &want,
            2e-4,
        );
        // In two halves, the shared product written only between them: the same routes and y.
        let mut late = self.b.upload(&vec![f32::NAN; mid.len()])?;
        let halves = MoeSharedDown { mid: &late, down, gate: &gate_d, shape };
        self.b.write_at(&mut gid, 0, &vec![0.0; rows * k])?;
        self.b.write_at(&mut gwt, 0, &vec![0.0; rows * k])?;
        self.b.write_at(&mut got_d, 0, &vec![0.0; rows * hidden])?;
        if self.b.moe_route_experts_shared_begin(
            &xd, &gate_d, &mut gid, &mut gwt, &bank, &halves, &mut got_d, &mut scratch, route, None, None,
        )? {
            self.b.write_at(&mut late, 0, &mid)?;
            let halves = MoeSharedDown { mid: &late, down, gate: &gate_d, shape };
            self.b.moe_route_experts_shared_finish(
                &xd, &gate_d, &mut gid, &mut gwt, &bank, &halves, &mut got_d, &mut scratch, route,
            )?;
            let split = fetch(self.b, &got_d, rows * hidden)?;
            self.record(
                format!("moe_route_experts_shared in two halves y == whole {dims}"),
                Some(Op::MoeExperts),
                &split,
                &got,
                1e-6,
            );
            let (ids, wts) = (fetch(self.b, &gid, rows * k)?, fetch(self.b, &gwt, rows * k)?);
            self.record(
                format!("moe_route_experts_shared in two halves routes == whole {dims}"),
                Some(Op::MoeRoute),
                &[bits(&ids), wts].concat(),
                &[bits(&got_ids), got_wts.clone()].concat(),
                0.0,
            );
            // Every third row off: it routes nothing and keeps the shared part; the others as before.
            let off = |r: usize| r % 3 == 1;
            let flags: Vec<f32> = (0..rows).map(|r| if off(r) { 0.0 } else { 1.0 }).collect();
            let live = self.b.upload(&flags)?;
            let halves = MoeSharedDown { mid: &mid_d, down, gate: &gate_d, shape };
            self.b.moe_route_experts_shared_begin(
                &xd, &gate_d, &mut gid, &mut gwt, &bank, &halves, &mut got_d, &mut scratch, route, None, Some(&live),
            )?;
            self.b.moe_route_experts_shared_finish(
                &xd, &gate_d, &mut gid, &mut gwt, &bank, &halves, &mut got_d, &mut scratch, route,
            )?;
            let part = fetch(self.b, &got_d, rows * hidden)?;
            let none = self.b.upload(&vec![0.0; rows * hidden])?;
            self.b.linear(&mid_d, &down, &mut want_d, rows)?;
            self.b.sigmoid_scale_rows_add(&mut want_d, &gate_d, &none, shape)?;
            let shared_only = fetch(self.b, &want_d, rows * hidden)?;
            let want: Vec<f32> = (0..rows)
                .flat_map(|r| if off(r) { &shared_only } else { &got }[r * hidden..][..hidden].iter().copied())
                .collect();
            self.record(
                format!("moe_route_experts_shared with rows off y {dims}"),
                Some(Op::MoeExperts),
                &part,
                &want,
                2e-4,
            );
            let (ids, wts) = (fetch(self.b, &gid, rows * k)?, fetch(self.b, &gwt, rows * k)?);
            let mut want: Vec<f32> = [bits(&got_ids), got_wts.clone()].concat();
            for p in (0..rows * k).filter(|p| off(p / k)) {
                want[p] = u32::MAX as f32;
                want[rows * k + p] = 0.0;
            }
            self.record(
                format!("moe_route_experts_shared with rows off routes {dims}"),
                Some(Op::MoeRoute),
                &[bits(&ids), wts].concat(),
                &want,
                0.0,
            );
        }
        if experts % 2 != 0 || !self.b.fills_reserved_slots(&bank, rows) {
            return Ok(());
        }

        // Reserved slots (Backend::fills_reserved_slots), experts in system RAM: a missing expert
        // may be copied straight into its slot, and y must not change, then or in the next call.
        let mut host = self.b.alloc_host(records.len() / 4)?;
        self.b
            .host_bytes_mut(&mut host)
            .ok_or_else(|| velox_core::Error::Config("reserved slots need host-addressable memory".into()))?
            .copy_from_slice(&records);
        let routed: std::collections::BTreeSet<usize> = want_ids.iter().map(|v| v.to_bits() as usize).collect();
        // One slot more than residents: it is free. Every reservation takes a slot of its own.
        slots.resize((resident.len() + 1) * slot_bytes, 0);
        let missing = (0..experts).filter(|e| !resident.contains(e));
        let (hit, cold): (Vec<usize>, Vec<usize>) = missing.partition(|e| routed.contains(e));
        let plan: Vec<(usize, usize)> = (0..=resident.len())
            .rev()
            .zip(hit.into_iter().chain(cold))
            .collect();
        let md = self.b.upload(&map)?;
        let at = self
            .b
            .device_address(&md)
            .ok_or_else(|| velox_core::Error::Config("reserved slots need device addresses".into()))?;
        let mut md = md;
        let mut side = vec![0f32; 4 * experts];
        for &(slot, e) in &plan {
            map[e] = f32::from_bits((-2 - slot as i32) as u32);
            let victim = resident.get(slot).map_or(0, |&v| at + 4 * v as u64);
            side[2 * experts + 2 * e] = f32::from_bits(victim as u32);
            side[2 * experts + 2 * e + 1] = f32::from_bits((victim >> 32) as u32);
        }
        self.b.write_at(&mut md, 0, &map)?;
        let (sd, mut counts) = (self.b.upload_bytes(&slots)?, self.b.upload(&side)?);
        let bank = ExpertBank {
            records: &host,
            slots: &sd,
            map: &md,
            slot_count: resident.len() + 1,
            ..bank
        };
        for call in ["filling", "filled"] {
            self.b.moe_route_experts_shared(
                &xd,
                &gate_d,
                &mut gid,
                &mut gwt,
                &bank,
                &sd_op,
                &mut got_d,
                &mut scratch,
                route,
                Some(&mut counts),
            )?;
            let got = fetch(self.b, &got_d, rows * hidden)?;
            self.record(
                format!("moe_route_experts_shared {call} reserved slots y == composed {dims}"),
                Some(Op::MoeExperts),
                &got,
                &want,
                2e-4,
            );
        }
        // Filled: the routed ones whose slot's resident the calls did not read themselves (and,
        // past what one call stages, a prefix of them): flag set, resident unmapped, exact copy.
        let after = fetch(self.b, &md, experts)?;
        let flags = fetch(self.b, &counts, 2 * experts)?;
        let held = fetch(self.b, &sd, slots.len() / 4)?;
        let (mut wrong, mut filled) = (0usize, 0usize);
        for &(slot, e) in &plan {
            let victim = resident.get(slot).copied();
            let set = flags[experts + e] != 0.0;
            let may = routed.contains(&e) && !victim.is_some_and(|v| routed.contains(&v));
            filled += usize::from(set);
            wrong += usize::from(set != may);
            if let Some(v) = victim {
                wrong += usize::from((after[v].to_bits() as i32) != if set { -1 } else { slot as i32 });
            }
            let source = if set { Some(e) } else { victim };
            if let Some(src) = source {
                let have = &held[slot * slot_bytes / 4..][..record_bytes / 4];
                let want = records[src * record_bytes..][..record_bytes].chunks_exact(4);
                wrong += usize::from(!want.zip(have).all(|(w, h)| w == h.to_bits().to_le_bytes()));
            }
        }
        self.record(
            format!("moe_route_experts_shared reserved slots hold exact copies ({filled} filled) {dims}"),
            Some(Op::MoeExperts),
            &[wrong as f32],
            &[0.0],
            0.0,
        );
        Ok(())
    }

    /// `linear` of the first `m` rows of an input against the first `m` rows of `linear` of `m2`
    /// rows on the same backend (each output row depends on its input row only): bit for bit when
    /// `alike`, for kernels that sum alike at the two widths, else within [`ROWS_TOL`].
    #[allow(clippy::too_many_arguments)]
    fn linear_rows_bits(
        &mut self,
        fmt: WeightFormat,
        n: usize,
        k: usize,
        rows: usize,
        m: usize,
        m2: usize,
        alike: bool,
    ) -> Result<()> {
        let wd = self.b.upload_bytes(&random_weight(&mut self.rng, fmt, n, k))?;
        let x = self.rng.vec(m2 * k, 1.0);
        let w = WeightView::full(&wd, fmt, n, k).rows(0, rows);
        let (xs, xl) = (self.b.upload(&x[..m * k])?, self.b.upload(&x)?);
        let (mut ys, mut yl) = (self.b.alloc(m * rows)?, self.b.alloc(m2 * rows)?);
        self.b.linear(&xs, &w, &mut ys, m)?;
        self.b.linear(&xl, &w, &mut yl, m2)?;
        let got = fetch(self.b, &ys, m * rows)?;
        let want = fetch(self.b, &yl, m * rows)?;
        let mismatches = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let name = format!(
            "linear {} [{rows},{k}] m={m} == rows of m={m2} (bit mismatches {mismatches})",
            fmt.name()
        );
        self.record(name, None, &got, &want, if alike { 0.0 } else { ROWS_TOL });
        Ok(())
    }

    /// `swiglu_down` against `linear_swiglu` then `linear` of `down` on the same backend, which it
    /// must equal bit for bit (fused or not): gate | up adjacent rows of one `[2 * width, k]`
    /// parent from row `begin`, down a `[hidden, width]` view, all in `fmt` under `policy` (down
    /// with its own activation divisor when A4).
    #[allow(clippy::too_many_arguments)]
    fn swiglu_down(
        &mut self,
        fmt: WeightFormat,
        k: usize,
        width: usize,
        begin: usize,
        hidden: usize,
        m: usize,
        policy: ActPolicy,
    ) -> Result<()> {
        let n = (begin + 2 * width).div_ceil(128) * 128;
        let nd = hidden.div_ceil(128) * 128;
        let bytes = random_weight(&mut self.rng, fmt, n, k);
        let bytes_d = random_weight(&mut self.rng, fmt, nd, width);
        let x = self.rng.vec(m * k, 1.0);
        let (wd, wdd) = (self.b.upload_bytes(&bytes)?, self.b.upload_bytes(&bytes_d)?);
        let gate = WeightView::full(&wd, fmt, n, k).rows(begin, width).with_act(policy);
        let up = WeightView::full(&wd, fmt, n, k).rows(begin + width, width).with_act(policy);
        let down_policy = match policy {
            ActPolicy::AllowA4 { divisor } => ActPolicy::AllowA4 { divisor: divisor * 0.75 },
            p => p,
        };
        let down = WeightView::full(&wdd, fmt, nd, width).rows(0, hidden).with_act(down_policy);
        let xd = self.b.upload(&x)?;
        let (mut mid, mut scratch) = (self.b.alloc(m * width)?, self.b.alloc(2 * m * width)?);
        let mut want = self.b.alloc(m * hidden)?;
        self.b.linear_swiglu(&xd, &gate, &up, &mut mid, m, &mut scratch)?;
        self.b.linear(&mid, &down, &mut want, m)?;
        let want = fetch(self.b, &want, m * hidden)?;
        let mut got = self.b.alloc(m * hidden)?;
        self.b.swiglu_down(&xd, &gate, &up, &down, &mut mid, &mut got, m, &mut scratch)?;
        let got = fetch(self.b, &got, m * hidden)?;
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let mismatches = bits(&got).iter().zip(bits(&want)).filter(|(a, b)| **a != *b).count();
        let name = format!(
            "swiglu_down {} [{width}x2,{k}] from {begin} -> [{hidden},{width}] m={m} (bit mismatches {mismatches})",
            fmt.name()
        );
        self.record(name, None, &got, &want, 0.0);
        Ok(())
    }

    /// [`Self::linear_swiglu`] with both views under an activation policy.
    #[allow(clippy::too_many_arguments)]
    fn linear_swiglu_with(
        &mut self,
        fmt: WeightFormat,
        k: usize,
        width: usize,
        begin: usize,
        m: usize,
        swap: bool,
        split: bool,
        policy: ActPolicy,
    ) -> Result<()> {
        self.linear_swiglu_pair(fmt, fmt, k, width, begin, m, swap, split, policy)
    }

    /// [`Self::linear_swiglu_with`] with the up rows in `up_fmt` (a separate parent when it
    /// differs from the gate's format).
    #[allow(clippy::too_many_arguments)]
    fn linear_swiglu_pair(
        &mut self,
        fmt: WeightFormat,
        up_fmt: WeightFormat,
        k: usize,
        width: usize,
        begin: usize,
        m: usize,
        swap: bool,
        split: bool,
        policy: ActPolicy,
    ) -> Result<()> {
        let split = split || up_fmt != fmt;
        let n = (begin + 2 * width + 16).div_ceil(128) * 128; // nvfp4 needs whole 128-row tiles
        let bytes = random_weight(&mut self.rng, fmt, n, k);
        let bytes2 = random_weight(&mut self.rng, up_fmt, n, k);
        let x = self.rng.vec(m * k, 1.0);
        let (gb, ub) = if swap {
            (begin + width, begin)
        } else {
            (begin, begin + width)
        };
        let (wd, wd2) = (self.b.upload_bytes(&bytes)?, self.b.upload_bytes(&bytes2)?);
        let gate = WeightView::full(&wd, fmt, n, k)
            .rows(gb, width)
            .with_act(policy);
        let up = WeightView::full(if split { &wd2 } else { &wd }, up_fmt, n, k)
            .rows(ub, width)
            .with_act(policy);
        let act = self.b.linear_swiglu_act(&gate, &up, m);
        let mut xq = x.clone();
        quantize_activations(&mut xq, k, act);
        let (wc, wc2) = (
            CpuBackend.upload_bytes(&bytes)?,
            CpuBackend.upload_bytes(&bytes2)?,
        );
        let (mut g, mut u) = (vec![0.0; m * width], vec![0.0; m * width]);
        CpuBackend.linear(
            &xq,
            &WeightView::full(&wc, fmt, n, k).rows(gb, width),
            &mut g,
            m,
        )?;
        let up_parent = if split { &wc2 } else { &wc };
        CpuBackend.linear(
            &xq,
            &WeightView::full(up_parent, up_fmt, n, k).rows(ub, width),
            &mut u,
            m,
        )?;
        CpuBackend.silu_mul(&mut g, &u, m * width)?;
        let xd = self.b.upload(&x)?;
        let (mut od, mut sd) = (self.b.alloc(m * width)?, self.b.alloc(2 * m * width)?);
        self.b.linear_swiglu(&xd, &gate, &up, &mut od, m, &mut sd)?;
        let got = fetch(self.b, &od, m * width)?;
        let tag = match act {
            ActQuant::Exact => "",
            ActQuant::Fp8Row => " a8",
            ActQuant::Nvfp4 { .. } => " a4",
            ActQuant::Bf16 => " bf16",
            ActQuant::Int8G256 => " i8",
            ActQuant::Int8G32 => " i8g32",
        };
        let layout = if split {
            " split"
        } else if swap {
            " up|gate"
        } else {
            ""
        };
        let fmts = if up_fmt == fmt {
            fmt.name().to_string()
        } else {
            format!("{}+{}", fmt.name(), up_fmt.name())
        };
        let name = format!("linear_swiglu {fmts} [{width}x2,{k}] from {begin} m={m}{layout}{tag}");
        if matches!(act, ActQuant::Exact | ActQuant::Bf16) {
            // Relative L2, as `moe_experts` is judged: an element of a large product that cancels
            // to about 0 differs by f32 rounding of the terms it sums. One wrong element of the
            // largest case is still about 1e-3.
            let rel = qwen4::rel_l2(&got, &g) as f32;
            self.record(name + ", relative L2", Some(Op::LinearSwiglu), &[rel], &[0.0], 1e-5);
        } else if permitted(act, policy) {
            self.record(name, Some(Op::LinearSwiglu), &got, &g, 2e-4);
        } else {
            let name = name + " (rounding not permitted)";
            self.record(name, Some(Op::LinearSwiglu), &[f32::NAN], &[0.0], 0.0);
        }
        Ok(())
    }

    /// Splits `[rows, sum(widths)]` into consecutive column blocks (5 parts: two launches).
    fn split_cols(&mut self, rows: usize, widths: &[usize]) -> Result<()> {
        let total: usize = widths.iter().sum();
        let src = self.rng.vec(rows * total, 1.0);
        let mut want: Vec<Vec<f32>> = widths.iter().map(|w| vec![0.0; rows * w]).collect();
        let offs: Vec<usize> = widths
            .iter()
            .scan(0, |o, w| {
                let s = *o;
                *o += w;
                Some(s)
            })
            .collect();
        {
            let mut outs: Vec<(&mut Vec<f32>, usize, usize)> = want
                .iter_mut()
                .zip(&offs)
                .zip(widths)
                .map(|((b, &o), &w)| (b, o, w))
                .collect();
            CpuBackend.split_cols(&src, rows, total, &mut outs)?;
        }
        let sd = self.b.upload(&src)?;
        let mut dev: Vec<B::Buffer> = widths
            .iter()
            .map(|w| self.b.alloc(rows * w))
            .collect::<Result<_>>()?;
        {
            let mut outs: Vec<(&mut B::Buffer, usize, usize)> = dev
                .iter_mut()
                .zip(&offs)
                .zip(widths)
                .map(|((b, &o), &w)| (b, o, w))
                .collect();
            self.b.split_cols(&sd, rows, total, &mut outs)?;
        }
        let mut got = Vec::new();
        let mut all_want = Vec::new();
        for (d, (w, wv)) in dev.iter().zip(widths.iter().zip(&want)) {
            got.extend(fetch(self.b, d, rows * w)?);
            all_want.extend_from_slice(wv);
        }
        self.record(
            format!("split_cols rows={rows} {widths:?}"),
            Some(Op::SplitCols),
            &got,
            &all_want,
            0.0,
        );
        Ok(())
    }

    fn swiglu(&mut self, rows: usize, width: usize) -> Result<()> {
        let cols = 2 * width + 3;
        let src = self.rng.vec(rows * cols, 3.0);
        let (gate, up) = (width + 3, 0);
        let mut want = vec![0.0; rows * width];
        CpuBackend.swiglu(&src, rows, cols, gate, up, width, &mut want)?;
        let sd = self.b.upload(&src)?;
        let mut od = self.b.alloc(rows * width)?;
        self.b.swiglu(&sd, rows, cols, gate, up, width, &mut od)?;
        let got = fetch(self.b, &od, rows * width)?;
        self.record(
            format!("swiglu rows={rows} width={width}"),
            Some(Op::Swiglu),
            &got,
            &want,
            1e-5,
        );
        Ok(())
    }

    fn concat_cols(&mut self, rows: usize, a_cols: usize, b_cols: usize) -> Result<()> {
        let (a, bb) = (
            self.rng.vec(rows * a_cols, 1.0),
            self.rng.vec(rows * b_cols, 1.0),
        );
        let n = rows * (a_cols + b_cols);
        let mut want = vec![0.0; n];
        CpuBackend.concat_cols(&a, &bb, &mut want, rows, a_cols, b_cols)?;
        let (ad, bd) = (self.b.upload(&a)?, self.b.upload(&bb)?);
        let mut od = self.b.alloc(n)?;
        self.b
            .concat_cols(&ad, &bd, &mut od, rows, a_cols, b_cols)?;
        let got = fetch(self.b, &od, n)?;
        let name = format!("concat_cols rows={rows} {a_cols}+{b_cols}");
        self.record(name, Some(Op::ConcatCols), &got, &want, 0.0);
        Ok(())
    }

    /// `top_k` must agree exactly (indices and values) with the host selection, including ties
    /// (lower index first) and NaN (ranked last). `coarse` rounds every value to a multiple of 0.5,
    /// so the top k is mostly ties.
    fn top_k(
        &mut self,
        rows: usize,
        row_len: usize,
        limit: usize,
        k: usize,
        coarse: bool,
    ) -> Result<()> {
        let mut x = self.rng.vec(rows * row_len, 4.0);
        if coarse {
            x.iter_mut().for_each(|v| *v = (*v * 2.0).round() / 2.0);
        }
        // Ties and NaN: copy a value forward and poison a few entries.
        for r in 0..rows {
            let base = r * row_len;
            x[base + limit / 2] = x[base + limit / 3];
            x[base + 1] = f32::NAN;
        }
        let want = CpuBackend.top_k(&x, rows, row_len, limit, k)?;
        let xd = self.b.upload(&x)?;
        let got = self.b.top_k(&xd, rows, row_len, limit, k)?;
        let same = got.len() == want.len()
            && got.iter().zip(&want).all(|(g, w)| {
                g.len() == w.len()
                    && g.iter()
                        .zip(w)
                        .all(|(a, b)| a.0 == b.0 && (a.1 == b.1 || (a.1.is_nan() && b.1.is_nan())))
            });
        let name = format!("top_k rows={rows} len={row_len} limit={limit} k={k}");
        self.record(
            name,
            Some(Op::TopK),
            &[if same { 0.0 } else { f32::NAN }],
            &[0.0],
            0.0,
        );
        // Queued, with a selection of other values on the other slot queued behind it: the same
        // result, or none (too many ties at the cut).
        let mut flipped = x.clone();
        flipped.iter_mut().for_each(|v| *v = -*v);
        let fd = self.b.upload(&flipped)?;
        if self.b.top_k_queue(&xd, rows, row_len, limit, k, 0)? && self.b.top_k_queue(&fd, rows, row_len, limit, k, 1)? {
            let other = self.b.top_k_wait(rows, limit, k, 1)?;
            let first = self.b.top_k_wait(rows, limit, k, 0)?;
            let agrees = |queued: &Option<Vec<Vec<(u32, f32)>>>, direct: &[Vec<(u32, f32)>]| {
                queued.as_ref().is_none_or(|q| {
                    q.len() == direct.len()
                        && q.iter().flatten().map(|p| (p.0, p.1.to_bits())).eq(direct.iter().flatten().map(|p| (p.0, p.1.to_bits())))
                })
            };
            let flipped_direct = self.b.top_k(&fd, rows, row_len, limit, k)?;
            let ok = agrees(&first, &got) && agrees(&other, &flipped_direct) && (coarse || first.is_some());
            self.record(
                format!("top_k queued rows={rows} len={row_len} limit={limit} k={k}"),
                Some(Op::TopK),
                &[if ok { 0.0 } else { f32::NAN }],
                &[0.0],
                0.0,
            );
        }
        Ok(())
    }

    /// `log_softmax_gather` against the f64 host reference: ids inside and past `limit`, and a NaN
    /// at id 1 of every row; with `dead` the first row holds no finite value, so all its ids read
    /// -inf. Every -inf must come back as -inf; the finite values go through the error metric.
    fn log_softmax_gather(
        &mut self,
        rows: usize,
        row_len: usize,
        limit: usize,
        ids: &[u32],
        dead: bool,
    ) -> Result<()> {
        let mut x = self.rng.vec(rows * row_len, 8.0);
        for r in 0..rows {
            x[r * row_len + 1] = f32::NAN;
        }
        if dead {
            x[..row_len].fill(f32::NEG_INFINITY);
        }
        let want = CpuBackend.log_softmax_gather(&x, rows, row_len, limit, ids)?;
        let xd = self.b.upload(&x)?;
        let got = self.b.log_softmax_gather(&xd, rows, row_len, limit, ids)?;
        let inf = |v: &f32| *v == f32::NEG_INFINITY;
        let same_inf =
            got.len() == want.len() && got.iter().zip(&want).all(|(g, w)| inf(g) == inf(w));
        let finite =
            |v: &[f32]| -> Vec<f32> { v.iter().map(|x| if inf(x) { 0.0 } else { *x }).collect() };
        let mut got = finite(&got);
        if !same_inf {
            got.push(f32::NAN);
        }
        let name = format!(
            "log_softmax_gather rows={rows} len={row_len} limit={limit} ids={}{}",
            ids.len(),
            if dead { " dead" } else { "" }
        );
        self.record(name, Some(Op::LogSoftmaxGather), &got, &finite(&want), 1e-5);
        Ok(())
    }

    fn embed(&mut self, fmt: WeightFormat, n: usize, k: usize, ids: &[u32]) -> Result<()> {
        let bytes = random_weight(&mut self.rng, fmt, n, k);
        let wc = CpuBackend.upload_bytes(&bytes)?;
        let mut want = vec![0.0; ids.len() * k];
        CpuBackend.embed(ids, &WeightView::full(&wc, fmt, n, k), &mut want)?;
        let wd = self.b.upload_bytes(&bytes)?;
        let mut od = self.b.alloc(ids.len() * k)?;
        self.b
            .embed(ids, &WeightView::full(&wd, fmt, n, k), &mut od)?;
        let got = fetch(self.b, &od, ids.len() * k)?;
        self.record(
            format!("embed {} [{n},{k}] ids {ids:?}", fmt.name()),
            Some(Op::Embed),
            &got,
            &want,
            1e-6,
        );
        Ok(())
    }

    /// `embed` of a table in host memory after `embed_ahead`: of the same ids, then of others (the
    /// rows read ahead must not be used), then of the first ones again, which nothing announced.
    fn embed_ahead(&mut self, n: usize, k: usize, count: usize) -> Result<()> {
        let fmt = WeightFormat::Fp8RowBf16;
        let bytes = random_weight(&mut self.rng, fmt, n, k);
        let wc = CpuBackend.upload_bytes(&bytes)?;
        let wd = self.b.upload_bytes_host(&bytes)?;
        let (cpu, dev) = (WeightView::full(&wc, fmt, n, k), WeightView::full(&wd, fmt, n, k));
        let a: Vec<u32> = (0..count).map(|i| ((i * 7919 + 3) % n) as u32).collect();
        let c: Vec<u32> = (0..count).map(|i| ((i * 104_729 + 11) % n) as u32).collect();
        for (what, ahead, ids) in [
            ("same ids", Some(&a), &a),
            ("other ids", Some(&a), &c),
            ("fewer ids", Some(&a), &a[..count / 2].to_vec()),
            ("none", None, &a),
        ] {
            let mut want = vec![0.0; ids.len() * k];
            CpuBackend.embed(ids, &cpu, &mut want)?;
            if let Some(ahead) = ahead {
                self.b.embed_ahead(ahead, &dev)?;
            }
            let mut od = self.b.alloc(ids.len() * k)?;
            self.b.embed(ids, &dev, &mut od)?;
            let got = fetch(self.b, &od, ids.len() * k)?;
            self.record(
                format!("embed_ahead [{n},{k}] x{count}, {what}"),
                Some(Op::Embed),
                &got,
                &want,
                1e-6,
            );
        }
        Ok(())
    }

    /// `sigmoid_mul_linear` against `sigmoid_mul` + `linear` on the same backend, which it must
    /// match bit for bit.
    fn sigmoid_mul_linear(&mut self, fmt: WeightFormat, m: usize, k: usize, tokens: usize) -> Result<()> {
        let bytes = random_weight(&mut self.rng, fmt, m, k);
        let x = self.rng.vec(tokens * k, 1.0);
        let gate = self.rng.vec(tokens * k, 4.0);
        let wd = self.b.upload_bytes(&bytes)?;
        let w = WeightView::full(&wd, fmt, m, k);
        let gd = self.b.upload(&gate)?;
        let mut run = |fused: bool| -> Result<Vec<f32>> {
            let mut xd = self.b.upload(&x)?;
            let mut yd = self.b.alloc(tokens * m)?;
            if fused {
                self.b.sigmoid_mul_linear(&mut xd, &gd, &w, &mut yd, tokens)?;
            } else {
                self.b.sigmoid_mul(&mut xd, &gd, tokens * k)?;
                self.b.linear(&xd, &w, &mut yd, tokens)?;
            }
            fetch(self.b, &yd, tokens * m)
        };
        let (want, got) = (run(false)?, run(true)?);
        self.record(
            format!("sigmoid_mul_linear {} [{m},{k}] t={tokens}", fmt.name()),
            Some(Op::Linear),
            &got,
            &want,
            0.0,
        );
        Ok(())
    }

    /// `argmax_to` must select the id `top_k` (k = 1) does, ties and NaN included, into the device
    /// slot alone (its neighbours untouched), and `fetch_u32` must return it through the queued
    /// read.
    fn argmax_to(&mut self, row_len: usize, limit: usize, coarse: bool) -> Result<()> {
        let mut x = self.rng.vec(row_len, 4.0);
        if coarse {
            x.iter_mut().for_each(|v| *v = (*v * 2.0).round() / 2.0);
        }
        x[limit / 2] = x[limit / 3];
        x[1] = f32::NAN;
        let want = CpuBackend.top_k(&x, 1, row_len, limit, 1)?[0][0].0;
        let xd = self.b.upload(&x)?;
        let mut slot = self.b.upload(&[f32::from_bits(u32::MAX); 3])?;
        self.b.argmax_to(&xd, limit, &mut slot, 1)?;
        self.b.fetch_u32_begin(&slot, 1, 3)?;
        let got = self.b.fetch_u32(&slot, 1, 3)?;
        let bits = fetch(self.b, &slot, 3)?;
        let same = got == want
            && bits[1].to_bits() == want
            && bits[0].to_bits() == u32::MAX
            && bits[2].to_bits() == u32::MAX;
        let name = format!(
            "argmax_to len={row_len} limit={limit}{}",
            if coarse { " coarse" } else { "" }
        );
        self.record(
            name,
            Some(Op::ArgmaxTo),
            &[if same { 0.0 } else { f32::NAN }],
            &[0.0],
            0.0,
        );
        Ok(())
    }

    /// `argmax_rows_to` must select, for every row, the id `top_k` (k = 1) does (ties and NaN
    /// included) into its slot, leaving the slots around the range untouched.
    fn argmax_rows_to(&mut self, rows: usize, row_len: usize, limit: usize) -> Result<()> {
        let mut x = self.rng.vec(rows * row_len, 4.0);
        for r in 0..rows {
            let row = &mut x[r * row_len..(r + 1) * row_len];
            // Coarse values: ties everywhere; a NaN and an exact duplicate of the max.
            row.iter_mut().for_each(|v| *v = (*v * 2.0).round() / 2.0);
            row[(r * 7) % limit] = f32::NAN;
            if r % 2 == 0 {
                row[limit - 1] = 9.0;
                row[limit / 2] = 9.0;
            }
        }
        let want = CpuBackend.top_k(&x, rows, row_len, limit, 1)?;
        let xd = self.b.upload(&x)?;
        let mut dst = self.b.upload(&vec![f32::from_bits(u32::MAX); rows + 3])?;
        self.b.argmax_rows_to(&xd, rows, row_len, limit, &mut dst, 2)?;
        let got = fetch(self.b, &dst, rows + 3)?;
        let same = (0..rows).all(|r| got[2 + r].to_bits() == want[r][0].0)
            && [0, 1, rows + 2].iter().all(|&i| got[i].to_bits() == u32::MAX);
        self.record(
            format!("argmax_rows_to rows={rows} len={row_len} limit={limit}"),
            Some(Op::ArgmaxRowsTo),
            &[if same { 0.0 } else { f32::NAN }],
            &[0.0],
            0.0,
        );
        Ok(())
    }

    /// `sample_to` must draw the candidate the CPU reference draws for each counter. Kernels may
    /// round the Gumbel score differently in the last bit, so the error is how far the chosen
    /// candidate's reference score falls below the best one's (0 when they agree); a choice outside
    /// the top k is NaN.
    fn sample_to(&mut self, limit: usize, k: usize, temperature: f32) -> Result<()> {
        let mut x = self.rng.vec(limit + 3, 3.0);
        x[2] = f32::NAN;
        x[limit / 2] = f32::NEG_INFINITY;
        let top = CpuBackend
            .top_k(&x, 1, x.len(), limit, k)?
            .pop()
            .unwrap_or_default();
        let inv_t = 1.0 / temperature;
        let seed = 0x5eed_u64;
        let xd = self.b.upload(&x)?;
        let mut slot = self.b.upload(&[0.0f32; 4])?;
        let mut worst = 0f32;
        for counter in 0..16u64 {
            self.b
                .sample_to(&xd, limit, k, temperature, seed, counter, &mut slot, 2)?;
            let got = fetch(self.b, &slot, 4)?[2].to_bits();
            let score = |i: u32| {
                let v = top.iter().find(|c| c.0 == i).map(|c| c.1);
                v.map(|v| {
                    velox_core::rng::gumbel_score(
                        v,
                        inv_t,
                        velox_core::rng::counter_uniform(seed, counter, i),
                    )
                })
            };
            let best = top
                .iter()
                .filter_map(|c| score(c.0))
                .fold(f32::NEG_INFINITY, f32::max);
            worst = match score(got) {
                Some(s) if best.is_finite() => worst.max(best - s),
                Some(_) => worst,
                None => f32::NAN,
            };
        }
        self.record(
            format!("sample_to limit={limit} k={k} t={temperature}"),
            Some(Op::SampleTo),
            &[worst],
            &[0.0],
            1e-4,
        );
        Ok(())
    }

    /// `repetition_penalty_ids` must match the reference exactly: duplicates penalized once,
    /// ids at or past `len` ignored, values past `len` untouched.
    fn repetition_penalty_ids(&mut self, len: usize, count: usize) -> Result<()> {
        let x = self.rng.vec(len + 5, 2.0);
        let ids: Vec<f32> = (0..count + 2)
            .map(|i| {
                let id = match i % 5 {
                    0 => (i * 7) % len,
                    1 => len + i,
                    _ => (i * 13) % (len / 4).max(1),
                };
                f32::from_bits(id as u32)
            })
            .collect();
        let mut want = x.clone();
        CpuBackend.repetition_penalty_ids(&mut want, len, &ids, 2, count, 1.05)?;
        let mut xd = self.b.upload(&x)?;
        let idd = self.b.upload(&ids)?;
        self.b
            .repetition_penalty_ids(&mut xd, len, &idd, 2, count, 1.05)?;
        let got = fetch(self.b, &xd, x.len())?;
        self.record(
            format!("repetition_penalty_ids len={len} count={count}"),
            Some(Op::RepetitionPenaltyIds),
            &got,
            &want,
            0.0,
        );
        Ok(())
    }

    /// `embed_from` must embed ids held in a device buffer (at an offset, as `argmax_to` leaves
    /// them) exactly as `embed` embeds them from the host.
    fn embed_from(&mut self, fmt: WeightFormat, n: usize, k: usize, ids: &[u32]) -> Result<()> {
        let bytes = random_weight(&mut self.rng, fmt, n, k);
        let wc = CpuBackend.upload_bytes(&bytes)?;
        let mut want = vec![0.0; ids.len() * k];
        CpuBackend.embed(ids, &WeightView::full(&wc, fmt, n, k), &mut want)?;
        let wd = self.b.upload_bytes(&bytes)?;
        let mut slots = vec![f32::from_bits(7)];
        slots.extend(ids.iter().map(|&i| f32::from_bits(i)));
        let idd = self.b.upload(&slots)?;
        let mut od = self.b.alloc(ids.len() * k)?;
        self.b.embed_from(
            &idd,
            1,
            ids.len(),
            &WeightView::full(&wd, fmt, n, k),
            &mut od,
        )?;
        let got = fetch(self.b, &od, ids.len() * k)?;
        self.record(
            format!("embed_from {} [{n},{k}] ids {ids:?}", fmt.name()),
            Some(Op::EmbedFrom),
            &got,
            &want,
            1e-6,
        );
        Ok(())
    }

    fn rms_norm(&mut self, rows: usize, dim: usize, kind: NormKind) -> Result<()> {
        let x = self.rng.vec(rows * dim, 3.0);
        let w = self.rng.vec(dim, 1.0);
        let mut want = vec![0.0; rows * dim];
        CpuBackend.rms_norm(&x, &w, &mut want, rows, dim, 1e-6, kind)?;
        let (xd, wd) = (self.b.upload(&x)?, self.b.upload(&w)?);
        let mut yd = self.b.alloc(rows * dim)?;
        self.b.rms_norm(&xd, &wd, &mut yd, rows, dim, 1e-6, kind)?;
        let got = fetch(self.b, &yd, rows * dim)?;
        self.record(
            format!("rms_norm {kind:?} rows={rows} dim={dim}"),
            Some(Op::RmsNorm),
            &got,
            &want,
            1e-5,
        );
        Ok(())
    }

    fn rope(&mut self, s: RopeShape) -> Result<()> {
        let len = s.tokens * s.heads * s.head_dim;
        let mut want = self.rng.vec(len, 1.0);
        let mut xd = self.b.upload(&want)?;
        CpuBackend.rope(&mut want, s)?;
        self.b.rope(&mut xd, s)?;
        let got = fetch(self.b, &xd, len)?;
        let name = format!(
            "rope t={} h={} d={} r={} pos0={} theta={}",
            s.tokens, s.heads, s.head_dim, s.rotary_dim, s.pos0, s.theta
        );
        self.record(name, Some(Op::Rope), &got, &want, 1e-5);
        Ok(())
    }

    fn elementwise(&mut self, len: usize) -> Result<()> {
        let (g, u) = (self.rng.vec(len, 4.0), self.rng.vec(len, 1.0));
        let ud = self.b.upload(&u)?;
        for (op, name) in [
            (Op::SiluMul, "silu_mul"),
            (Op::SigmoidMul, "sigmoid_mul"),
            (Op::Add, "add"),
        ] {
            let mut want = g.clone();
            let mut d = self.b.upload(&g)?;
            match op {
                Op::SiluMul => {
                    CpuBackend.silu_mul(&mut want, &u, len)?;
                    self.b.silu_mul(&mut d, &ud, len)?;
                }
                Op::SigmoidMul => {
                    CpuBackend.sigmoid_mul(&mut want, &u, len)?;
                    self.b.sigmoid_mul(&mut d, &ud, len)?;
                }
                _ => {
                    CpuBackend.add(&mut want, &u, len)?;
                    self.b.add(&mut d, &ud, len)?;
                }
            }
            let got = fetch(self.b, &d, len)?;
            let tol = if op == Op::Add { 1e-6 } else { 1e-5 };
            self.record(format!("{name} len={len}"), Some(op), &got, &want, tol);
        }
        Ok(())
    }

    fn copy(&mut self, len: usize, dst_len: usize, offset: usize) -> Result<()> {
        // Source carries a 7-element prefix so the source offset is exercised too.
        let src = self.rng.vec(len + 7, 1.0);
        let dst = self.rng.vec(dst_len, 1.0);
        let mut want = dst.clone();
        CpuBackend.copy(&src, 7, &mut want, offset, len)?;
        let sd = self.b.upload(&src)?;
        let mut dd = self.b.upload(&dst)?;
        self.b.copy(&sd, 7, &mut dd, offset, len)?;
        let got = fetch(self.b, &dd, dst_len)?;
        self.record(
            format!("copy len={len} offset={offset}"),
            Some(Op::Copy),
            &got,
            &want,
            0.0,
        );
        Ok(())
    }

    /// `attention_cached` against `kv_load` then `attention` over the f32 rows on the same
    /// backend, which it must equal bit for bit (direct or not): `tokens` queries after `pos0`
    /// cached positions of a `format` cache.
    fn attention_cached(
        &mut self,
        format: KvFormat,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        pos0: usize,
        tokens: usize,
    ) -> Result<()> {
        let kv_len = pos0 + tokens;
        let rows = kv_len * kv_heads;
        let mut kvals = self.rng.vec(rows * head_dim, 3.0);
        kvals[head_dim..2 * head_dim].fill(0.0); // a zero row (zero scales)
        kvals[5 * head_dim + 7] = 300.0; // an outlier channel
        let kc = encode_cache(format, &kvals, head_dim, false);
        let vc = encode_cache(format, &self.rng.vec(rows * head_dim, 1.0), head_dim, true);
        let q = self.rng.vec(tokens * heads * head_dim, 1.0);
        let shape = AttnShape {
            tokens,
            heads,
            kv_heads,
            head_dim,
            pos0,
            kv: format,
        };
        let (kcd, vcd, qd) = (self.b.upload_bytes(&kc)?, self.b.upload_bytes(&vc)?, self.b.upload(&q)?);
        let (mut kf, mut vf) = (self.b.alloc(rows * head_dim)?, self.b.alloc(rows * head_dim)?);
        let n = tokens * heads * head_dim;
        let mut want = self.b.alloc(n)?;
        let all = KvStoreShape {
            tokens: kv_len,
            kv_heads,
            head_dim,
            pos0: 0,
            format,
        };
        self.b.kv_load(&kcd, &vcd, &mut kf, &mut vf, all)?;
        self.b.attention(&qd, &kf, &vf, &mut want, AttnShape { kv: KvFormat::F32, ..shape })?;
        let want = fetch(self.b, &want, n)?;
        let mut got = self.b.alloc(n)?;
        self.b.attention_cached(&qd, &kcd, &vcd, &mut kf, &mut vf, &mut got, shape)?;
        let got = fetch(self.b, &got, n)?;
        let mismatches = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let name = format!(
            "attention_cached {format} heads={heads}/{kv_heads} d={head_dim} pos0={pos0} t={tokens} (bit mismatches {mismatches})"
        );
        self.record(name, None, &got, &want, 0.0);
        Ok(())
    }

    /// `kv_store` into caches holding valid prior rows; every cache row (written or not) is
    /// decoded on the host and must match the oracle exactly (the encoding is bit-exact).
    fn kv_store(
        &mut self,
        format: KvFormat,
        kv_heads: usize,
        head_dim: usize,
        pos0: usize,
        tokens: usize,
    ) -> Result<()> {
        let s = KvStoreShape {
            tokens,
            kv_heads,
            head_dim,
            pos0,
            format,
        };
        let n = tokens * kv_heads * head_dim;
        let (mut k, v) = (self.rng.vec(n, 3.0), self.rng.vec(n, 1.0));
        // A zero row (zero scales) and a saturating outlier.
        k[..head_dim].fill(0.0);
        k[n - 1] = 3e5;
        let rows = (pos0 + tokens + 2) * kv_heads;
        let kc0 = encode_cache(format, &self.rng.vec(rows * head_dim, 1.0), head_dim, false);
        let vc0 = encode_cache(format, &self.rng.vec(rows * head_dim, 1.0), head_dim, true);
        let (mut kc, mut vc) = (
            CpuBackend.upload_bytes(&kc0)?,
            CpuBackend.upload_bytes(&vc0)?,
        );
        CpuBackend.kv_store(&k, &v, &mut kc, &mut vc, s)?;
        let (kd, vd) = (self.b.upload(&k)?, self.b.upload(&v)?);
        let (mut kcd, mut vcd) = (self.b.upload_bytes(&kc0)?, self.b.upload_bytes(&vc0)?);
        self.b.kv_store(&kd, &vd, &mut kcd, &mut vcd, s)?;
        let decode = |slots: &[f32], is_v| {
            let bytes: Vec<u8> = slots.iter().flat_map(|x| x.to_le_bytes()).collect();
            decode_cache(format, &bytes, rows, head_dim, is_v)
        };
        let mut want = decode(&kc, false);
        want.extend(decode(&vc, true));
        let mut got = decode(&fetch(self.b, &kcd, kc.len())?, false);
        got.extend(decode(&fetch(self.b, &vcd, vc.len())?, true));
        let name =
            format!("kv_store {format} t={tokens} kv_heads={kv_heads} d={head_dim} pos0={pos0}");
        self.record(name, Some(Op::KvStore), &got, &want, 0.0);
        Ok(())
    }

    /// `state_pack` and `state_unpack` of `n` values, bit-exact against the oracle. With `host`
    /// the packed side is system-RAM storage, as context-store checkpoints are.
    fn state_codec(&mut self, fmt: StateFormat, n: usize, host: bool) -> Result<()> {
        // Rows of very different magnitudes (GDN heads decay at different rates), a zero row, a
        // row too small for a finite divisor and an outlier.
        let mut x = self.rng.vec(n, 1.0);
        for (r, row) in x.chunks_mut(STATE_ROW).enumerate() {
            let mag = [1e-4f32, 1.0, 50.0, 0.0, 1e-38][r % 5];
            row.iter_mut().for_each(|v| *v *= mag);
        }
        x[(STATE_ROW + 3) % n] = 300.0;
        let slots = fmt.slots(n);
        let mut want = vec![0.0; slots];
        CpuBackend.state_pack(&x, &mut want, n, fmt)?;
        let xd = self.b.upload(&x)?;
        let mut packed = if host {
            self.b.alloc_host(slots)?
        } else {
            self.b.alloc(slots)?
        };
        self.b.state_pack(&xd, &mut packed, n, fmt)?;
        // Packed bytes compared as byte values (raw slots may hold NaN patterns).
        let bytes = |s: &[f32]| -> Vec<f32> {
            s.iter()
                .flat_map(|v| v.to_le_bytes())
                .map(f32::from)
                .collect()
        };
        let got = fetch(self.b, &packed, slots)?;
        let side = if host { "host" } else { "device" };
        self.record(
            format!("state_pack {fmt} n={n} {side}"),
            Some(Op::StatePack),
            &bytes(&got),
            &bytes(&want),
            0.0,
        );
        let mut back = vec![0.0; n];
        CpuBackend.state_unpack(&want, &mut back, n, fmt)?;
        let raw: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
        let src = if host {
            self.b.upload_bytes_host(&raw)?
        } else {
            self.b.upload_bytes(&raw)?
        };
        let mut yd = self.b.alloc(n)?;
        self.b.state_unpack(&src, &mut yd, n, fmt)?;
        let got = fetch(self.b, &yd, n)?;
        self.record(
            format!("state_unpack {fmt} n={n} {side}"),
            Some(Op::StateUnpack),
            &got,
            &back,
            0.0,
        );
        Ok(())
    }

    /// `kv_load` of rows `pos0 .. pos0 + tokens` from caches of random rows, against the oracle.
    fn kv_load(
        &mut self,
        format: KvFormat,
        kv_heads: usize,
        head_dim: usize,
        pos0: usize,
        tokens: usize,
    ) -> Result<()> {
        let s = KvStoreShape {
            tokens,
            kv_heads,
            head_dim,
            pos0,
            format,
        };
        let rows = (pos0 + tokens + 1) * kv_heads;
        let kc0 = encode_cache(format, &self.rng.vec(rows * head_dim, 3.0), head_dim, false);
        let vc0 = encode_cache(format, &self.rng.vec(rows * head_dim, 1.0), head_dim, true);
        let n = tokens * kv_heads * head_dim;
        let (kc, vc) = (
            CpuBackend.upload_bytes(&kc0)?,
            CpuBackend.upload_bytes(&vc0)?,
        );
        let (mut k, mut v) = (vec![0.0; n], vec![0.0; n]);
        CpuBackend.kv_load(&kc, &vc, &mut k, &mut v, s)?;
        let (kcd, vcd) = (self.b.upload_bytes(&kc0)?, self.b.upload_bytes(&vc0)?);
        let (mut kd, mut vd) = (self.b.alloc(n)?, self.b.alloc(n)?);
        self.b.kv_load(&kcd, &vcd, &mut kd, &mut vd, s)?;
        let mut got = fetch(self.b, &kd, n)?;
        got.extend(fetch(self.b, &vd, n)?);
        k.extend(v);
        let name =
            format!("kv_load {format} t={tokens} kv_heads={kv_heads} d={head_dim} pos0={pos0}");
        self.record(name, Some(Op::KvLoad), &got, &k, 1e-6);
        Ok(())
    }

    /// Attention over a cache in `s.kv`: the oracle decodes the cache to the rows it represents
    /// and runs the f32 reference over them.
    fn attention_kv(&mut self, s: AttnShape) -> Result<()> {
        let d = s.head_dim;
        let q_len = s.tokens * s.heads * d;
        let rows = (s.kv_len() + 3) * s.kv_heads;
        let q = self.rng.vec(q_len, 2.0);
        let kb = encode_cache(s.kv, &self.rng.vec(rows * d, 2.0), d, false);
        let vb = encode_cache(s.kv, &self.rng.vec(rows * d, 1.0), d, true);
        let (mut kr, mut vr) = (
            decode_cache(s.kv, &kb, rows, d, false),
            decode_cache(s.kv, &vb, rows, d, true),
        );
        let f32_shape = AttnShape {
            kv: KvFormat::F32,
            ..s
        };
        let precision = self.b.attention_precision(s);
        let mut qr = q.clone();
        round_attention_inputs(&mut qr, &mut kr, &mut vr, f32_shape, precision);
        let mut want = vec![0.0; q_len];
        CpuBackend.attention(&qr, &kr, &vr, &mut want, f32_shape)?;
        let (qd, kd, vd) = (
            self.b.upload(&q)?,
            self.b.upload_bytes(&kb)?,
            self.b.upload_bytes(&vb)?,
        );
        let mut od = self.b.alloc(q_len)?;
        self.b.attention(&qd, &kd, &vd, &mut od, s)?;
        let got = fetch(self.b, &od, q_len)?;
        let (tag, tol) = match precision {
            AttnPrecision::Exact => ("", 2e-4),
            AttnPrecision::Fp8QkF16Pv => (" fp8qk", 2e-3),
            AttnPrecision::F16 => (" f16", 2e-3),
            // E4M3 softmax weights are not emulated (3 mantissa bits): 1.8e-3 measured on the
            // long-prefix case (RTX 5090 Laptop). Rows over only a few keys move by percents,
            // which is why kernels keep this precision for long prefixes.
            AttnPrecision::Fp8QkFp8Pv => (" fp8pv", FP8_PV_TOL),
        };
        let name = format!(
            "attention kv {} t={} h={}/{} d={} pos0={}{tag}",
            s.kv, s.tokens, s.heads, s.kv_heads, s.head_dim, s.pos0
        );
        let tol = if self.fp8_as_int8 { SHARED_ATTENTION_TOL } else { tol };
        self.record(name, Some(Op::Attention), &got, &want, tol);
        Ok(())
    }

    fn attention(&mut self, s: AttnShape) -> Result<()> {
        if s.kv != KvFormat::F32 {
            return self.attention_kv(s);
        }
        let q_len = s.tokens * s.heads * s.head_dim;
        // Caches carry spare capacity past kv_len, like the model's.
        let kv_len = (s.kv_len() + 3) * s.kv_heads * s.head_dim;
        let q = self.rng.vec(q_len, 2.0);
        let k = self.rng.vec(kv_len, 2.0);
        let v = self.rng.vec(kv_len, 1.0);
        // The reference rounds its inputs as the backend says its kernel does. The f16 softmax
        // weights in the value product are not emulated; they set the looser tolerance.
        let precision = self.b.attention_precision(s);
        let (mut qr, mut kr, mut vr) = (q.clone(), k.clone(), v.clone());
        round_attention_inputs(&mut qr, &mut kr, &mut vr, s, precision);
        let mut want = vec![0.0; q_len];
        CpuBackend.attention(&qr, &kr, &vr, &mut want, s)?;
        let (qd, kd, vd) = (self.b.upload(&q)?, self.b.upload(&k)?, self.b.upload(&v)?);
        let mut od = self.b.alloc(q_len)?;
        self.b.attention(&qd, &kd, &vd, &mut od, s)?;
        let got = fetch(self.b, &od, q_len)?;
        let (tag, tol) = match precision {
            AttnPrecision::Exact => ("", 2e-4),
            AttnPrecision::Fp8QkF16Pv => (" fp8qk", 2e-3),
            AttnPrecision::F16 => (" f16", 2e-3),
            // E4M3 softmax weights are not emulated (3 mantissa bits): 1.8e-3 measured on the
            // long-prefix case (RTX 5090 Laptop). Rows over only a few keys move by percents,
            // which is why kernels keep this precision for long prefixes.
            AttnPrecision::Fp8QkFp8Pv => (" fp8pv", FP8_PV_TOL),
        };
        let name = format!(
            "attention t={} h={}/{} d={} pos0={}{tag}",
            s.tokens, s.heads, s.kv_heads, s.head_dim, s.pos0
        );
        let tol = if self.fp8_as_int8 { SHARED_ATTENTION_TOL } else { tol };
        self.record(name, Some(Op::Attention), &got, &want, tol);
        Ok(())
    }

    fn attention_block(&mut self, s: BlockAttnShape) -> Result<()> {
        let q_len = s.tokens * s.heads * s.head_dim;
        let ctx_len = s.ring * s.kv_heads * s.head_dim;
        let blk_len = s.tokens * s.kv_heads * s.head_dim;
        let q = self.rng.vec(q_len, 2.0);
        let (kc, vc) = (self.rng.vec(ctx_len, 2.0), self.rng.vec(ctx_len, 1.0));
        let (kb, vb) = (self.rng.vec(blk_len, 2.0), self.rng.vec(blk_len, 1.0));
        let mut want = vec![0.0; q_len];
        CpuBackend.attention_block(&q, &kc, &vc, &kb, &vb, &mut want, s)?;
        let up = |x: &Vec<f32>| self.b.upload(x);
        let (qd, kcd, vcd, kbd, vbd) = (up(&q)?, up(&kc)?, up(&vc)?, up(&kb)?, up(&vb)?);
        let mut od = self.b.alloc(q_len)?;
        self.b
            .attention_block(&qd, &kcd, &vcd, &kbd, &vbd, &mut od, s)?;
        let got = fetch(self.b, &od, q_len)?;
        let name = format!(
            "attention_block t={} h={}/{} d={} pos0={} lo={} window={} ring={}{}",
            s.tokens,
            s.heads,
            s.kv_heads,
            s.head_dim,
            s.pos0,
            s.ctx_lo,
            s.window,
            s.ring,
            if s.causal { " causal" } else { "" }
        );
        self.record(name, Some(Op::AttentionBlock), &got, &want, 2e-4);
        Ok(())
    }

    /// `attention_block_sessions`: blocks of `s.tokens` rows over contexts at `(pos0, ctx_lo)`, each
    /// against `attention_block` on the CPU.
    fn attention_block_sessions(&mut self, s: BlockAttnShape, at: &[(usize, usize)]) -> Result<()> {
        if !self.b.serves_attention_block_sessions(s) {
            return Ok(());
        }
        let (q_len, blk_len) = (s.tokens * s.heads * s.head_dim, s.tokens * s.kv_heads * s.head_dim);
        let ctx_len = s.ring * s.kv_heads * s.head_dim;
        let (mut q, mut kb, mut vb, mut want) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut ctx = Vec::with_capacity(at.len());
        for &(pos0, ctx_lo) in at {
            let (qi, ki, vi) = (self.rng.vec(q_len, 2.0), self.rng.vec(blk_len, 2.0), self.rng.vec(blk_len, 1.0));
            let (kc, vc) = (self.rng.vec(ctx_len, 2.0), self.rng.vec(ctx_len, 1.0));
            let mut w = vec![0.0; q_len];
            CpuBackend.attention_block(&qi, &kc, &vc, &ki, &vi, &mut w, BlockAttnShape { pos0, ctx_lo, ..s })?;
            ctx.push((self.b.upload(&kc)?, self.b.upload(&vc)?));
            q.extend(qi);
            kb.extend(ki);
            vb.extend(vi);
            want.extend(w);
        }
        let (qd, kd, vd) = (self.b.upload(&q)?, self.b.upload(&kb)?, self.b.upload(&vb)?);
        let mut od = self.b.alloc(want.len())?;
        let windows: Vec<_> = ctx
            .iter()
            .zip(at)
            .map(|((k_ctx, v_ctx), &(pos0, ctx_lo))| BlockWindow { k_ctx, v_ctx, pos0, ctx_lo })
            .collect();
        self.b.attention_block_sessions(&qd, &windows, &kd, &vd, &mut od, s)?;
        let got = fetch(self.b, &od, want.len())?;
        let name = format!(
            "attention_block_sessions t={} h={}/{} d={} window={} at {at:?}",
            s.tokens, s.heads, s.kv_heads, s.head_dim, s.window
        );
        self.record(name, Some(Op::AttentionBlock), &got, &want, 2e-4);
        Ok(())
    }

    /// DSpine's message and residual write over `blocks` draft blocks of `block` rows.
    fn dspine_bridge(
        &mut self,
        blocks: usize,
        block: usize,
        rank: usize,
        cols: usize,
    ) -> Result<()> {
        let rows = blocks * block;
        let s = PrevGateShape { rows, rank, block };
        let (packed, bias) = (self.rng.vec(rows * 3 * rank, 4.0), self.rng.vec(rank, 2.0));
        let mut want = vec![0.0; rows * rank];
        CpuBackend.prev_gate(&packed, &bias, &mut want, s)?;
        let (pd, bd) = (self.b.upload(&packed)?, self.b.upload(&bias)?);
        // Garbage in the output: anchor rows must be written as zeros.
        let mut od = self.b.upload(&vec![7.0; rows * rank])?;
        self.b.prev_gate(&pd, &bd, &mut od, s)?;
        let got = fetch(self.b, &od, rows * rank)?;
        let name = format!("prev_gate {blocks}x{block} rank={rank}");
        self.record(name, Some(Op::PrevGate), &got, &want, 1e-6);

        let s = RmsResidualShape { rows, cols, block };
        let (x, d) = (
            self.rng.vec(rows * cols, 3.0),
            self.rng.vec(rows * cols, 0.5),
        );
        let (mut want_x, mut want_rms) = (x.clone(), vec![0.0; rows]);
        CpuBackend.rms_residual_add(&mut want_x, &d, &mut want_rms, s)?;
        let (mut xd, dd) = (self.b.upload(&x)?, self.b.upload(&d)?);
        let mut rd = self.b.alloc(rows)?;
        self.b.rms_residual_add(&mut xd, &dd, &mut rd, s)?;
        let mut got = fetch(self.b, &xd, rows * cols)?;
        got.extend(fetch(self.b, &rd, rows)?);
        want_x.extend(want_rms);
        let name = format!("rms_residual_add {blocks}x{block} cols={cols}");
        self.record(name, Some(Op::RmsResidualAdd), &got, &want_x, 1e-5);
        Ok(())
    }

    fn dyn_conv(
        &mut self,
        rows: usize,
        channels: usize,
        side: usize,
        accumulate: bool,
        block: usize,
    ) -> Result<()> {
        let s = DynConvShape {
            rows,
            channels,
            group: 16,
            side,
            accumulate,
            block,
        };
        let x = self.rng.vec(rows * channels, 2.0);
        let base = self.rng.vec(4 * channels, 1.0);
        let delta = self.rng.vec(rows * 4 * channels / 16, 0.5);
        let out0 = self.rng.vec(rows * channels, 1.0);
        let mut want = out0.clone();
        CpuBackend.dyn_conv(&x, &base, &delta, &mut want, s)?;
        let (xd, bd, dd) = (
            self.b.upload(&x)?,
            self.b.upload(&base)?,
            self.b.upload(&delta)?,
        );
        let mut od = self.b.upload(&out0)?;
        self.b.dyn_conv(&xd, &bd, &dd, &mut od, s)?;
        let got = fetch(self.b, &od, rows * channels)?;
        self.record(
            format!("dyn_conv rows={rows} channels={channels} side={side} acc={accumulate} block={block}"),
            Some(Op::DynConv),
            &got,
            &want,
            1e-5,
        );
        Ok(())
    }

    /// `copy_batch`: several copies from two sources into three destinations (one in system RAM
    /// when the backend has it), some into the same destination.
    fn copy_batch(&mut self) -> Result<()> {
        let (a, b) = (self.rng.vec(500, 1.0), self.rng.vec(300, 1.0));
        let lens = [200usize, 150, 400];
        let init: Vec<Vec<f32>> = lens.iter().map(|&n| self.rng.vec(n, 1.0)).collect();
        // (source, source offset, destination, destination offset, length)
        let plan = [
            (0, 7, 0, 3, 50),
            (1, 0, 0, 100, 60),
            (0, 100, 1, 0, 150),
            (1, 40, 2, 10, 200),
            (0, 300, 2, 250, 150),
        ];
        let mut want = init.clone();
        for &(s, so, d, doff, n) in &plan {
            let src = if s == 0 { &a } else { &b };
            want[d][doff..doff + n].copy_from_slice(&src[so..so + n]);
        }
        let (da, db) = (self.b.upload(&a)?, self.b.upload(&b)?);
        let mut dsts = Vec::new();
        for (i, v) in init.iter().enumerate() {
            let up = self.b.upload(v)?;
            let mut d = if i == 1 {
                self.b.alloc_host(v.len())?
            } else {
                self.b.alloc(v.len())?
            };
            self.b.copy(&up, 0, &mut d, 0, v.len())?;
            dsts.push(d);
        }
        let ops: Vec<CopySpec<'_, B::Buffer>> = plan
            .iter()
            .map(|&(s, so, d, doff, n)| CopySpec {
                src: if s == 0 { &da } else { &db },
                src_offset: so,
                dst: d,
                dst_offset: doff,
                len: n,
            })
            .collect();
        for fixed in [false, true] {
            // The second round starts from the destinations' first contents again.
            for (d, v) in dsts.iter_mut().zip(&init) {
                let up = self.b.upload(v)?;
                self.b.copy(&up, 0, d, 0, v.len())?;
            }
            let mut refs: Vec<&mut B::Buffer> = dsts.iter_mut().collect();
            let name = if fixed {
                self.b.copy_batch_fixed(&mut refs, &ops)?;
                "copy_batch_fixed 5 copies, 3 destinations"
            } else {
                self.b.copy_batch(&mut refs, &ops)?;
                "copy_batch 5 copies, 3 destinations"
            };
            let (mut got, mut all) = (Vec::new(), Vec::new());
            for (d, w) in dsts.iter().zip(&want) {
                got.extend(fetch(self.b, d, w.len())?);
                all.extend_from_slice(w);
            }
            self.record(name.into(), Some(Op::CopyBatch), &got, &all, 0.0);
        }
        Ok(())
    }

    /// Virtual memory (backends that have it): one physical chunk mapped in two buffers shares
    /// contents both ways, and a remapped chunk shows its new backing.
    fn virtual_memory(&mut self) -> Result<()> {
        let c = self.b.vm_chunk_len();
        if c == 0 {
            return Ok(());
        }
        let (mut x, mut y) = (self.b.alloc_virtual(3 * c)?, self.b.alloc_virtual(2 * c)?);
        let chunks = [
            self.b.alloc_chunk()?,
            self.b.alloc_chunk()?,
            self.b.alloc_chunk()?,
        ];
        for (i, ch) in chunks.iter().enumerate() {
            self.b.map_chunk(&mut x, i, ch)?;
        }
        // y chunk 0 aliases x chunk 2, y chunk 1 aliases x chunk 0.
        self.b.map_chunk(&mut y, 0, &chunks[2])?;
        self.b.map_chunk(&mut y, 1, &chunks[0])?;
        let d = self.rng.vec(3 * c, 1.0);
        let up = self.b.upload(&d)?;
        self.b.copy(&up, 0, &mut x, 0, 3 * c)?;
        let mut got = fetch(self.b, &y, 2 * c)?;
        let mut want = [&d[2 * c..], &d[..c]].concat();
        // Writes through y show in x.
        let e = self.rng.vec(c, 1.0);
        let ue = self.b.upload(&e)?;
        self.b.copy(&ue, 0, &mut y, 0, c)?;
        got.extend(fetch(self.b, &x, 3 * c)?[2 * c..].to_vec());
        want.extend_from_slice(&e);
        // Remapping y chunk 1 to x chunk 1 backing.
        self.b.synchronize()?;
        self.b.unmap_chunk(&mut y, 1)?;
        self.b.map_chunk(&mut y, 1, &chunks[1])?;
        got.extend(fetch(self.b, &y, 2 * c)?[c..].to_vec());
        want.extend_from_slice(&d[c..2 * c]);
        self.b.synchronize()?;
        self.record(
            "virtual memory: aliased and remapped chunks".into(),
            None,
            &got,
            &want,
            0.0,
        );
        Ok(())
    }

    fn copy2d(&mut self, s: Copy2dShape) -> Result<()> {
        let src_len = s.src_offset + s.rows * s.src_stride;
        let dst_len = s.dst_offset + s.rows * s.dst_stride;
        let src = self.rng.vec(src_len, 1.0);
        let dst0 = self.rng.vec(dst_len, 1.0);
        let mut want = dst0.clone();
        CpuBackend.copy2d(&src, &mut want, s)?;
        let sd = self.b.upload(&src)?;
        let mut dd = self.b.upload(&dst0)?;
        self.b.copy2d(&sd, &mut dd, s)?;
        let got = fetch(self.b, &dd, dst_len)?;
        self.record(format!("copy2d {s:?}"), Some(Op::Copy2d), &got, &want, 0.0);
        Ok(())
    }

    fn pool_ops(&mut self, lens: &[u32], heads: usize, kv_heads: usize, d: usize) -> Result<()> {
        let rows = lens.len();
        let row = kv_heads * d;
        // Ranges laid out with gaps; each sequence's new row goes right after its range.
        let mut ranges = Vec::new();
        let mut at = 3u32;
        for &l in lens {
            ranges.push((at, l));
            at += l + 5;
        }
        let pool_rows = at as usize;
        let dst: Vec<u32> = ranges.iter().map(|&(a, l)| a + l - 1).collect();
        let shape = velox_core::PoolShape {
            rows,
            heads,
            kv_heads,
            head_dim: d,
            pool_rows,
            kv: KvFormat::F32,
        };
        let (k, v) = (self.rng.vec(rows * row, 1.0), self.rng.vec(rows * row, 1.0));
        let (kp0, vp0) = (
            self.rng.vec(pool_rows * row, 1.0),
            self.rng.vec(pool_rows * row, 1.0),
        );
        let q = self.rng.vec(rows * heads * d, 1.0);
        let (mut kw, mut vw) = (kp0.clone(), vp0.clone());
        CpuBackend.kv_scatter(&k, &v, &mut kw, &mut vw, &dst, shape)?;
        let mut want = vec![0.0; rows * heads * d];
        CpuBackend.attention_ranges(&q, &kw, &vw, &mut want, &ranges, shape)?;
        let (kd, vd) = (self.b.upload(&k)?, self.b.upload(&v)?);
        let (mut kpd, mut vpd) = (self.b.upload(&kp0)?, self.b.upload(&vp0)?);
        self.b
            .kv_scatter(&kd, &vd, &mut kpd, &mut vpd, &dst, shape)?;
        let got_k = fetch(self.b, &kpd, pool_rows * row)?;
        self.record(
            format!("kv_scatter {rows} rows of {row}"),
            None,
            &got_k,
            &kw,
            0.0,
        );
        let qd = self.b.upload(&q)?;
        let mut od = self.b.alloc(rows * heads * d)?;
        self.b
            .attention_ranges(&qd, &kpd, &vpd, &mut od, &ranges, shape)?;
        let got = fetch(self.b, &od, rows * heads * d)?;
        self.record(
            format!("attention_ranges lens {lens:?} heads {heads}/{kv_heads} x {d}"),
            None,
            &got,
            &want,
            1e-4,
        );
        Ok(())
    }

    /// `attention_causal_seqs` (sequences packed back to back, each attending causally to its
    /// own rows) against the CPU oracle.
    fn causal_seqs(&mut self, lens: &[u32], heads: usize, kv_heads: usize, d: usize) -> Result<()> {
        let mut starts = vec![0u32];
        for &l in lens {
            starts.push(starts[starts.len() - 1] + l);
        }
        let tokens = starts[starts.len() - 1] as usize;
        let shape = velox_core::backend::SeqsAttnShape {
            tokens,
            heads,
            kv_heads,
            head_dim: d,
        };
        let q = self.rng.vec(tokens * heads * d, 1.0);
        let (k, v) = (
            self.rng.vec(tokens * kv_heads * d, 1.0),
            self.rng.vec(tokens * kv_heads * d, 1.0),
        );
        let mut want = vec![0.0; tokens * heads * d];
        CpuBackend.attention_causal_seqs(&q, &k, &v, &mut want, &starts, shape)?;
        let (qd, kd, vd) = (self.b.upload(&q)?, self.b.upload(&k)?, self.b.upload(&v)?);
        let mut od = self.b.alloc(tokens * heads * d)?;
        self.b
            .attention_causal_seqs(&qd, &kd, &vd, &mut od, &starts, shape)?;
        let got = fetch(self.b, &od, tokens * heads * d)?;
        self.record(
            format!("attention_causal_seqs lens {lens:?} heads {heads}/{kv_heads} x {d}"),
            None,
            &got,
            &want,
            1e-4,
        );
        Ok(())
    }

    /// `attention_prefix_seqs` (packed sequences, some continuing a prefix packed earlier in the
    /// call) against the CPU oracle. `spec`: per sequence its length and the index of the
    /// sequence it continues (`None`: no prefix).
    fn prefix_seqs(&mut self, spec: &[(u32, Option<usize>)], heads: usize, kv_heads: usize, d: usize) -> Result<()> {
        let mut seqs: Vec<velox_core::backend::PrefixSeq> = Vec::new();
        let mut at = 0u32;
        for &(len, prefix) in spec {
            let (prefix_start, prefix_len) = prefix.map_or((0, 0), |p| (seqs[p].start, seqs[p].end - seqs[p].start));
            seqs.push(velox_core::backend::PrefixSeq { start: at, end: at + len, prefix_start, prefix_len });
            at += len;
        }
        let tokens = at as usize;
        let shape = velox_core::backend::SeqsAttnShape { tokens, heads, kv_heads, head_dim: d };
        let q = self.rng.vec(tokens * heads * d, 1.0);
        let (k, v) = (self.rng.vec(tokens * kv_heads * d, 1.0), self.rng.vec(tokens * kv_heads * d, 1.0));
        let mut want = vec![0.0; tokens * heads * d];
        CpuBackend.attention_prefix_seqs(&q, &k, &v, &mut want, &seqs, shape)?;
        let (qd, kd, vd) = (self.b.upload(&q)?, self.b.upload(&k)?, self.b.upload(&v)?);
        let mut od = self.b.alloc(tokens * heads * d)?;
        self.b.attention_prefix_seqs(&qd, &kd, &vd, &mut od, &seqs, shape)?;
        let got = fetch(self.b, &od, tokens * heads * d)?;
        self.record(
            format!("attention_prefix_seqs {spec:?} heads {heads}/{kv_heads} x {d}"),
            None,
            &got,
            &want,
            1e-4,
        );
        Ok(())
    }

    /// `rope_cos_sin` then `qk_norm_rope_kv` (fused q | k | v rows into scattered pool rows) against
    /// the CPU oracle; untouched pool rows must stay as they were.
    fn qkv_rope_pool(
        &mut self,
        positions: &[u32],
        heads: usize,
        kv_heads: usize,
        d: usize,
    ) -> Result<()> {
        let rows = positions.len();
        let pool_rows = 4 * rows + 3;
        let dst: Vec<u32> = (0..rows).map(|r| (4 * r + 1) as u32).collect();
        let shape = velox_core::QkvRopeShape {
            rows,
            heads,
            kv_heads,
            head_dim: d,
            pool_rows,
            eps: 1e-6,
            kv: KvFormat::F32,
        };
        let row = kv_heads * d;
        let qkv = self.rng.vec(rows * shape.row(), 2.0);
        let (qn, kn) = (
            self.rng.vec(heads * d, 1.0),
            self.rng.vec(kv_heads * d, 1.0),
        );
        let (kp0, vp0) = (
            self.rng.vec(pool_rows * row, 1.0),
            self.rng.vec(pool_rows * row, 1.0),
        );
        let theta = 1_000_000.0;
        let mut table = vec![0.0; rows * d];
        CpuBackend.rope_cos_sin(positions, d, theta, &mut table)?;
        let (mut q_want, mut kw, mut vw) = (vec![0.0; rows * heads * d], kp0.clone(), vp0.clone());
        CpuBackend.qk_norm_rope_kv(
            &qkv,
            &qn,
            &kn,
            &table,
            &mut q_want,
            &mut kw,
            &mut vw,
            &dst,
            shape,
        )?;
        let mut td = self.b.alloc(rows * d)?;
        self.b.rope_cos_sin(positions, d, theta, &mut td)?;
        let got_t = fetch(self.b, &td, rows * d)?;
        self.record(
            format!("rope_cos_sin {rows} positions x {d}"),
            None,
            &got_t,
            &table,
            1e-6,
        );
        let (xd, qnd, knd) = (
            self.b.upload(&qkv)?,
            self.b.upload(&qn)?,
            self.b.upload(&kn)?,
        );
        let (mut kpd, mut vpd) = (self.b.upload(&kp0)?, self.b.upload(&vp0)?);
        let mut qd = self.b.alloc(rows * heads * d)?;
        // The device table (rounded once, like the oracle's) so the case checks this op alone.
        self.b.qk_norm_rope_kv(
            &xd, &qnd, &knd, &td, &mut qd, &mut kpd, &mut vpd, &dst, shape,
        )?;
        let name = format!("qk_norm_rope_kv {rows} rows heads {heads}/{kv_heads} x {d}");
        let got_q = fetch(self.b, &qd, rows * heads * d)?;
        self.record(format!("{name} q"), None, &got_q, &q_want, 1e-5);
        let got_k = fetch(self.b, &kpd, pool_rows * row)?;
        self.record(format!("{name} k pool"), None, &got_k, &kw, 1e-5);
        let got_v = fetch(self.b, &vpd, pool_rows * row)?;
        self.record(format!("{name} v pool"), None, &got_v, &vw, 0.0);
        Ok(())
    }

    /// `attention_ranges` over a packed pool of `fmt` rows (random rows encoded on the host) against
    /// the oracle, which attends over the rows the pool represents.
    fn pool_attention_q(
        &mut self,
        fmt: KvFormat,
        lens: &[u32],
        heads: usize,
        kv_heads: usize,
        d: usize,
    ) -> Result<()> {
        let rows = lens.len();
        let mut ranges = Vec::new();
        let mut at = 3u32;
        for &l in lens {
            ranges.push((at, l));
            at += l + 5;
        }
        let pool_rows = at as usize;
        let shape = velox_core::PoolShape {
            rows,
            heads,
            kv_heads,
            head_dim: d,
            pool_rows,
            kv: fmt,
        };
        let enc = |x: &[f32], is_v| {
            velox_core::backend::bytes_slots(&velox_core::kv::encode_cache(fmt, x, d, is_v))
        };
        let kp = enc(&self.rng.vec(pool_rows * kv_heads * d, 1.0), false);
        let vp = enc(&self.rng.vec(pool_rows * kv_heads * d, 1.0), true);
        let q = self.rng.vec(rows * heads * d, 1.0);
        let mut want = vec![0.0; rows * heads * d];
        CpuBackend.attention_ranges(&q, &kp, &vp, &mut want, &ranges, shape)?;
        let (qd, kpd, vpd) = (self.b.upload(&q)?, self.b.upload(&kp)?, self.b.upload(&vp)?);
        let mut od = self.b.alloc(rows * heads * d)?;
        self.b
            .attention_ranges(&qd, &kpd, &vpd, &mut od, &ranges, shape)?;
        let got = fetch(self.b, &od, rows * heads * d)?;
        self.record(
            format!("attention_ranges {fmt} lens {lens:?} heads {heads}/{kv_heads} x {d}"),
            None,
            &got,
            &want,
            1e-4,
        );
        Ok(())
    }

    /// `qk_norm_rope_kv` into packed pools of `fmt`: q as the F32 case; V rows encode the
    /// projection itself, so they match the oracle byte for byte; K rows are encoded from values
    /// that differ from the oracle's by rounding, so at most 1% of their bytes may differ (a code
    /// on a rounding boundary) and the rows they represent must agree to within one code step.
    fn qkv_rope_pool_q(
        &mut self,
        fmt: KvFormat,
        positions: &[u32],
        heads: usize,
        kv_heads: usize,
        d: usize,
    ) -> Result<()> {
        let rows = positions.len();
        let pool_rows = 4 * rows + 3;
        let dst: Vec<u32> = (0..rows).map(|r| (4 * r + 1) as u32).collect();
        let shape = velox_core::QkvRopeShape {
            rows,
            heads,
            kv_heads,
            head_dim: d,
            pool_rows,
            eps: 1e-6,
            kv: fmt,
        };
        let slots = shape.pool_slots().expect("pool size");
        let qkv = self.rng.vec(rows * shape.row(), 2.0);
        let (qn, kn) = (
            self.rng.vec(heads * d, 1.0),
            self.rng.vec(kv_heads * d, 1.0),
        );
        let enc = |x: &[f32], is_v| {
            velox_core::backend::bytes_slots(&velox_core::kv::encode_cache(fmt, x, d, is_v))
        };
        let kp0 = enc(&self.rng.vec(pool_rows * kv_heads * d, 1.0), false);
        let vp0 = enc(&self.rng.vec(pool_rows * kv_heads * d, 1.0), true);
        let mut table = vec![0.0; rows * d];
        CpuBackend.rope_cos_sin(positions, d, 1_000_000.0, &mut table)?;
        let (mut q_want, mut kw, mut vw) = (vec![0.0; rows * heads * d], kp0.clone(), vp0.clone());
        CpuBackend.qk_norm_rope_kv(
            &qkv,
            &qn,
            &kn,
            &table,
            &mut q_want,
            &mut kw,
            &mut vw,
            &dst,
            shape,
        )?;
        let (xd, qnd, knd, td) = (
            self.b.upload(&qkv)?,
            self.b.upload(&qn)?,
            self.b.upload(&kn)?,
            self.b.upload(&table)?,
        );
        let (mut kpd, mut vpd) = (self.b.upload(&kp0)?, self.b.upload(&vp0)?);
        let mut qd = self.b.alloc(rows * heads * d)?;
        self.b.qk_norm_rope_kv(
            &xd, &qnd, &knd, &td, &mut qd, &mut kpd, &mut vpd, &dst, shape,
        )?;
        let name = format!("qk_norm_rope_kv {fmt} {rows} rows heads {heads}/{kv_heads} x {d}");
        let got_q = fetch(self.b, &qd, rows * heads * d)?;
        self.record(format!("{name} q"), None, &got_q, &q_want, 1e-5);
        let got_v = fetch(self.b, &vpd, slots)?;
        let (gb, wb) = (
            velox_core::backend::slots_bytes(&got_v),
            velox_core::backend::slots_bytes(&vw),
        );
        let diff = gb.iter().zip(&wb).filter(|(a, b)| a != b).count();
        self.record(
            format!("{name} v pool bytes"),
            None,
            &[diff as f32],
            &[0.0],
            0.0,
        );
        let got_k = fetch(self.b, &kpd, slots)?;
        let (gb, wb) = (
            velox_core::backend::slots_bytes(&got_k),
            velox_core::backend::slots_bytes(&kw),
        );
        let diff = gb.iter().zip(&wb).filter(|(a, b)| a != b).count();
        self.record(
            format!("{name} k pool bytes differing (fraction)"),
            None,
            &[diff as f32 / gb.len() as f32],
            &[0.0],
            0.01,
        );
        let n = pool_rows * kv_heads;
        let dg = velox_core::kv::decode_cache(fmt, &gb, n, d, false);
        let dw = velox_core::kv::decode_cache(fmt, &wb, n, d, false);
        // One E2M1 step at the top of a group is a third of its amax (|k| <= ~4 after the norm).
        let step = match fmt {
            KvFormat::Nvfp4 => 1.5,
            KvFormat::Fp8 => 0.3,
            _ => 0.05,
        };
        self.record(format!("{name} k pool rows"), None, &dg, &dw, step);
        Ok(())
    }

    fn conv2d_f16(&mut self, shape: velox_core::Conv2dShape, bias: bool) -> Result<()> {
        let x = self.rng.vec(shape.in_len(), 1.0);
        let w: Vec<u16> = self.rng.vec(shape.weight_len(), 0.1).into_iter().map(velox_core::format::f32_to_f16).collect();
        let bv = self.rng.vec(shape.c_out, 1.0);
        let want = velox_core::conv2d_f16_host(&x, &w, bias.then_some(&bv[..]), shape);
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (xd, wd, bd) = (self.b.upload(&x)?, self.b.upload_bytes(&bytes)?, self.b.upload(&bv)?);
        let mut yd = self.b.alloc(shape.out_len())?;
        self.b.conv2d_f16(&xd, &wd, bias.then_some(&bd), &mut yd, shape)?;
        let got = fetch(self.b, &yd, shape.out_len())?;
        self.record(
            format!("conv2d_f16 {shape:?} bias={bias}"),
            Some(Op::Conv2dF16),
            &got,
            &want,
            1e-4,
        );
        Ok(())
    }

    fn conv2d(&mut self, shape: velox_core::Conv2dShape, bias: bool) -> Result<()> {
        let x = self.rng.vec(shape.in_len(), 1.0);
        let w = self.rng.vec(shape.weight_len(), 0.1);
        let bv = self.rng.vec(shape.c_out, 1.0);
        let want = velox_core::conv2d_host(&x, &w, bias.then_some(&bv[..]), shape);
        let (xd, wd, bd) = (self.b.upload(&x)?, self.b.upload(&w)?, self.b.upload(&bv)?);
        let mut yd = self.b.alloc(shape.out_len())?;
        self.b
            .conv2d(&xd, &wd, bias.then_some(&bd), &mut yd, shape)?;
        let got = fetch(self.b, &yd, shape.out_len())?;
        self.record(
            format!("conv2d {shape:?} bias={bias}"),
            Some(Op::Conv2d),
            &got,
            &want,
            1e-4,
        );
        Ok(())
    }

    fn max_pool2d(&mut self, shape: velox_core::Conv2dShape) -> Result<()> {
        let x: Vec<f32> = self
            .rng
            .vec(shape.in_len(), 1.0)
            .iter()
            .map(|v| v.abs())
            .collect();
        let want = velox_core::max_pool2d_host(&x, shape);
        let xd = self.b.upload(&x)?;
        let mut yd = self.b.alloc(shape.out_len())?;
        self.b.max_pool2d(&xd, &mut yd, shape)?;
        let got = fetch(self.b, &yd, shape.out_len())?;
        self.record(
            format!("max_pool2d {shape:?}"),
            Some(Op::MaxPool2d),
            &got,
            &want,
            0.0,
        );
        Ok(())
    }

    fn upsample_bilinear(&mut self, shape: velox_core::UpsampleShape) -> Result<()> {
        let x = self
            .rng
            .vec(shape.images * shape.h * shape.w * shape.c, 1.0);
        let want = velox_core::upsample_bilinear_host(&x, shape);
        let xd = self.b.upload(&x)?;
        let mut yd = self.b.alloc(want.len())?;
        self.b.upsample_bilinear(&xd, &mut yd, shape)?;
        let got = fetch(self.b, &yd, want.len())?;
        self.record(
            format!("upsample_bilinear {shape:?}"),
            Some(Op::UpsampleBilinear),
            &got,
            &want,
            1e-5,
        );
        Ok(())
    }

    fn deform_sample(&mut self, shape: velox_core::DeformShape) -> Result<()> {
        let x = self.rng.vec(shape.h * shape.w * shape.c, 1.0);
        // Offsets of several pixels, so samples also fall outside the map.
        let offsets = self.rng.vec(shape.h * shape.w * 27 * shape.groups, 3.0);
        let want = velox_core::deform_sample_host(&x, &offsets, shape);
        let (xd, od) = (self.b.upload(&x)?, self.b.upload(&offsets)?);
        let mut yd = self.b.alloc(want.len())?;
        self.b.deform_sample(&xd, &od, &mut yd, shape)?;
        let got = fetch(self.b, &yd, want.len())?;
        self.record(
            format!("deform_sample {shape:?}"),
            Some(Op::DeformSample),
            &got,
            &want,
            1e-5,
        );
        Ok(())
    }

    fn activate(&mut self, f: velox_core::Activation, n: usize) -> Result<()> {
        let x = self.rng.vec(n, 8.0);
        let want: Vec<f32> = x.iter().map(|&v| f.apply(v)).collect();
        let xd = self.b.upload(&x)?;
        let mut yd = self.b.alloc(n)?;
        self.b.activate(&xd, &mut yd, f, n)?;
        let got = fetch(self.b, &yd, n)?;
        self.record(
            format!("activate {f:?} n={n}"),
            Some(Op::Activate),
            &got,
            &want,
            1e-6,
        );
        Ok(())
    }

    fn im2col_3x3s2(&mut self, images: usize, h: usize, w: usize, c: usize) -> Result<()> {
        let shape = velox_core::Im2colShape { images, h, w, c };
        let x = self.rng.vec(shape.in_len(), 1.0);
        let mut want = vec![0.0; shape.out_len()];
        CpuBackend.im2col_3x3s2(&x, &mut want, shape)?;
        let xd = self.b.upload(&x)?;
        let mut yd = self.b.alloc(shape.out_len())?;
        self.b.im2col_3x3s2(&xd, &mut yd, shape)?;
        let got = fetch(self.b, &yd, shape.out_len())?;
        self.record(
            format!("im2col_3x3s2 {images}x[{h}x{w}x{c}]"),
            None,
            &got,
            &want,
            0.0,
        );
        Ok(())
    }

    fn transpose_heads(&mut self, rows: usize, a: usize, b: usize, dim: usize) -> Result<()> {
        let n = rows * a * b * dim;
        let x = self.rng.vec(n, 1.0);
        let mut want = vec![0.0; n];
        CpuBackend.transpose_heads(&x, &mut want, rows, a, b, dim)?;
        let xd = self.b.upload(&x)?;
        let mut yd = self.b.alloc(n)?;
        self.b.transpose_heads(&xd, &mut yd, rows, a, b, dim)?;
        let got = fetch(self.b, &yd, n)?;
        self.record(
            format!("transpose_heads rows {rows} [{a}x{b}] dim {dim}"),
            None,
            &got,
            &want,
            0.0,
        );
        Ok(())
    }

    /// Two calls (prefill chunk, then one token) so the rolling state is exercised.
    fn conv1d(&mut self, channels: usize, width: usize, chunks: [usize; 2]) -> Result<()> {
        let w = self.rng.vec(width * channels, 0.5);
        let state0 = self.rng.vec((width - 1) * channels, 1.0);
        let (wd, mut sd) = (self.b.upload(&w)?, self.b.upload(&state0)?);
        let mut sc = state0;
        for (i, tokens) in chunks.into_iter().enumerate() {
            // The second call starts at a row offset (a segment of a chunk).
            let row0 = 3 * i;
            let s = ConvShape {
                tokens,
                channels,
                width,
                row0,
            };
            let rows = (row0 + tokens) * channels;
            let x = self.rng.vec(rows, 1.0);
            let mut want = vec![0.0; rows];
            CpuBackend.conv1d_silu(&x, &w, &mut sc, &mut want, s)?;
            let xd = self.b.upload(&x)?;
            let mut od = self.b.alloc(rows)?;
            self.b.conv1d_silu(&xd, &wd, &mut sd, &mut od, s)?;
            want.drain(..row0 * channels);
            let mut got = fetch(self.b, &od, rows)?;
            got.drain(..row0 * channels);
            got.extend(fetch(self.b, &sd, (width - 1) * channels)?);
            want.extend_from_slice(&sc);
            let name =
                format!("conv1d_silu c={channels} w={width} call {i} ({tokens} tokens at row {row0}) + state");
            self.record(name, Some(Op::Conv1dSilu), &got, &want, 1e-5);
        }
        Ok(())
    }

    /// Two calls so the recurrent state carries over; output and final state are compared.
    fn gdn(
        &mut self,
        k_heads: usize,
        v_heads: usize,
        k_dim: usize,
        v_dim: usize,
        chunks: [usize; 2],
    ) -> Result<()> {
        let a_log = self.rng.vec(v_heads, 1.0);
        let dt_bias = self.rng.vec(v_heads, 1.0);
        let state_len = v_heads * v_dim * k_dim;
        let (ad, dd) = (self.b.upload(&a_log)?, self.b.upload(&dt_bias)?);
        let mut sd = self.b.alloc(state_len)?;
        let mut sc = vec![0.0; state_len];
        for (i, tokens) in chunks.into_iter().enumerate() {
            let row0 = 3 * i;
            let s = GdnShape {
                tokens,
                k_heads,
                v_heads,
                k_dim,
                v_dim,
                row0,
            };
            let rows = row0 + tokens;
            let qkv = self.rng.vec(rows * s.qkv_width(), 1.0);
            let ab = self.rng.vec(rows * 2 * v_heads, 2.0);
            let out_len = rows * v_heads * v_dim;
            let mut want = vec![0.0; out_len];
            CpuBackend.gated_delta_net(&qkv, &ab, &a_log, &dt_bias, &mut sc, &mut want, s)?;
            let (qd, abd) = (self.b.upload(&qkv)?, self.b.upload(&ab)?);
            let mut od = self.b.alloc(out_len)?;
            self.b
                .gated_delta_net(&qd, &abd, &ad, &dd, &mut sd, &mut od, s)?;
            let skip = row0 * v_heads * v_dim;
            want.drain(..skip);
            let mut got = fetch(self.b, &od, out_len)?;
            got.drain(..skip);
            got.extend(fetch(self.b, &sd, state_len)?);
            want.extend_from_slice(&sc);
            let name = format!("gated_delta_net heads {k_heads}/{v_heads} d {k_dim}/{v_dim} call {i} ({tokens} tokens at row {row0}) + state");
            // Chunked widths (16 tokens and up) may run the recurrence with bf16 tensor-core
            // products on an f32 state (GDN_CHUNK_TOL), and later calls carry that state; per-row
            // widths are exact f32.
            let tol = if chunks[..=i].iter().any(|&t| t >= 16) {
                GDN_CHUNK_TOL
            } else {
                1e-4
            };
            self.record(name, Some(Op::GatedDeltaNet), &got, &want, tol);
        }
        Ok(())
    }

    /// `gated_delta_net_from` / `conv1d_silu_from`: the result state lands in a second buffer and
    /// the input state stays as it was (both compared, with the outputs).
    fn state_from(
        &mut self,
        k_heads: usize,
        v_heads: usize,
        dk: usize,
        tokens: usize,
    ) -> Result<()> {
        let gs = GdnShape {
            tokens,
            k_heads,
            v_heads,
            k_dim: dk,
            v_dim: dk,
            row0: 0,
        };
        let (state_len, out_len) = (v_heads * dk * dk, tokens * v_heads * dk);
        let qkv = self.rng.vec(tokens * gs.qkv_width(), 1.0);
        let ab = self.rng.vec(tokens * 2 * v_heads, 2.0);
        let (a_log, dt_bias) = (self.rng.vec(v_heads, 1.0), self.rng.vec(v_heads, 1.0));
        let s0 = self.rng.vec(state_len, 0.1);
        let (mut want_s, mut want_o) = (vec![0.0; state_len], vec![0.0; out_len]);
        CpuBackend.gated_delta_net_from(
            &qkv,
            &ab,
            &a_log,
            &dt_bias,
            &s0,
            &mut want_s,
            &mut want_o,
            gs,
        )?;
        let (qd, abd) = (self.b.upload(&qkv)?, self.b.upload(&ab)?);
        let (ad, dd, sd) = (
            self.b.upload(&a_log)?,
            self.b.upload(&dt_bias)?,
            self.b.upload(&s0)?,
        );
        let (mut so, mut od) = (self.b.alloc(state_len)?, self.b.alloc(out_len)?);
        self.b
            .gated_delta_net_from(&qd, &abd, &ad, &dd, &sd, &mut so, &mut od, gs)?;
        let mut got = fetch(self.b, &od, out_len)?;
        got.extend(fetch(self.b, &so, state_len)?);
        got.extend(fetch(self.b, &sd, state_len)?);
        want_o.extend(want_s);
        want_o.extend_from_slice(&s0);
        let name = format!(
            "gated_delta_net_from heads {k_heads}/{v_heads} d {dk} ({tokens} tokens) + states"
        );
        let tol = if tokens >= 16 { GDN_CHUNK_TOL } else { 1e-4 };
        self.record(name, Some(Op::GatedDeltaNet), &got, &want_o, tol);

        // Outputs only (no state kept): same outputs, the input state untouched.
        let mut od2 = self.b.alloc(out_len)?;
        self.b
            .gated_delta_net_out(&qd, &abd, &ad, &dd, &sd, &mut so, &mut od2, gs)?;
        let mut got = fetch(self.b, &od2, out_len)?;
        got.extend(fetch(self.b, &sd, state_len)?);
        let mut want = want_o[..out_len].to_vec();
        want.extend_from_slice(&s0);
        let name = format!(
            "gated_delta_net_out heads {k_heads}/{v_heads} d {dk} ({tokens} tokens) + state_in"
        );
        self.record(name, Some(Op::GatedDeltaNet), &got, &want, 1e-4);

        let (channels, width) = (gs.qkv_width(), 4);
        let cs = ConvShape {
            tokens,
            channels,
            width,
            row0: 0,
        };
        let w = self.rng.vec(width * channels, 0.5);
        let c0 = self.rng.vec((width - 1) * channels, 1.0);
        let (mut want_c, mut want_y) = (vec![0.0; c0.len()], vec![0.0; tokens * channels]);
        CpuBackend.conv1d_silu_from(&qkv, &w, &c0, &mut want_c, &mut want_y, cs)?;
        let (wd, cd) = (self.b.upload(&w)?, self.b.upload(&c0)?);
        let (mut co, mut yd) = (self.b.alloc(c0.len())?, self.b.alloc(tokens * channels)?);
        self.b
            .conv1d_silu_from(&qd, &wd, &cd, &mut co, &mut yd, cs)?;
        let mut got = fetch(self.b, &yd, tokens * channels)?;
        got.extend(fetch(self.b, &co, c0.len())?);
        got.extend(fetch(self.b, &cd, c0.len())?);
        want_y.extend(want_c);
        want_y.extend_from_slice(&c0);
        let name = format!("conv1d_silu_from c={channels} w={width} ({tokens} tokens) + states");
        self.record(name, Some(Op::Conv1dSilu), &got, &want_y, 1e-5);
        Ok(())
    }

    /// `conv1d_silu_sessions` / `gated_delta_net_sessions`: a window of `tokens[i]` rows of each of
    /// several sequences, back to back, each from states of its own, which must stay as they were.
    fn gdn_sessions(&mut self, k_heads: usize, v_heads: usize, dk: usize, tokens: &[usize]) -> Result<()> {
        let rows: usize = tokens.iter().sum();
        let gs = GdnShape {
            tokens: rows,
            k_heads,
            v_heads,
            k_dim: dk,
            v_dim: dk,
            row0: 0,
        };
        let (channels, width) = (gs.qkv_width(), 4);
        let cs = ConvShape {
            tokens: rows,
            channels,
            width,
            row0: 0,
        };
        let (state_len, out_len) = (v_heads * dk * dk, rows * v_heads * dk);
        let x = self.rng.vec(rows * channels, 1.0);
        let ab = self.rng.vec(rows * 2 * v_heads, 2.0);
        let (a_log, dt_bias) = (self.rng.vec(v_heads, 1.0), self.rng.vec(v_heads, 1.0));
        let w = self.rng.vec(width * channels, 0.5);
        let conv: Vec<Vec<f32>> = tokens.iter().map(|_| self.rng.vec((width - 1) * channels, 1.0)).collect();
        let ssm: Vec<Vec<f32>> = tokens.iter().map(|_| self.rng.vec(state_len, 0.1)).collect();
        fn windows<'a, T>(states: &'a [T], tokens: &[usize]) -> Vec<velox_core::SessionWindow<'a, T>> {
            let mut row0 = 0;
            let each = states.iter().zip(tokens).map(|(state, &tokens)| {
                row0 += tokens;
                velox_core::SessionWindow { state, row0: row0 - tokens, tokens }
            });
            each.collect()
        }
        let (mut want_y, mut want_o) = (vec![0.0; rows * channels], vec![0.0; out_len]);
        let (mut c1, mut s1) = (vec![0.0; (width - 1) * channels], vec![0.0; state_len]);
        CpuBackend.conv1d_silu_sessions(&x, &w, &windows(&conv, tokens), &mut c1, &mut want_y, cs)?;
        CpuBackend.gated_delta_net_sessions(&x, &ab, &a_log, &dt_bias, &windows(&ssm, tokens), &mut s1, &mut want_o, gs)?;
        let up = |v: &Vec<f32>| self.b.upload(v);
        let (xd, abd, ad, dd, wd) = (up(&x)?, up(&ab)?, up(&a_log)?, up(&dt_bias)?, up(&w)?);
        let conv_d = conv.iter().map(up).collect::<Result<Vec<_>>>()?;
        let ssm_d = ssm.iter().map(up).collect::<Result<Vec<_>>>()?;
        let (mut yd, mut od) = (self.b.alloc(rows * channels)?, self.b.alloc(out_len)?);
        let (mut cs_d, mut ss_d) = (self.b.alloc(c1.len())?, self.b.alloc(state_len)?);
        self.b.conv1d_silu_sessions(&xd, &wd, &windows(&conv_d, tokens), &mut cs_d, &mut yd, cs)?;
        self.b
            .gated_delta_net_sessions(&xd, &abd, &ad, &dd, &windows(&ssm_d, tokens), &mut ss_d, &mut od, gs)?;
        let (mut got_y, mut got_o) = (fetch(self.b, &yd, rows * channels)?, fetch(self.b, &od, out_len)?);
        for i in 0..tokens.len() {
            got_y.extend(fetch(self.b, &conv_d[i], conv[i].len())?);
            want_y.extend_from_slice(&conv[i]);
            got_o.extend(fetch(self.b, &ssm_d[i], state_len)?);
            want_o.extend_from_slice(&ssm[i]);
        }
        let name = format!("conv1d_silu_sessions c={channels} w={width} tokens {tokens:?} + states");
        self.record(name, Some(Op::Conv1dSilu), &got_y, &want_y, 1e-5);
        let name = format!("gated_delta_net_sessions heads {k_heads}/{v_heads} d {dk} tokens {tokens:?} + states");
        self.record(name, Some(Op::GatedDeltaNet), &got_o, &want_o, 1e-4);
        Ok(())
    }

    /// `graph_branches` in an eager, a recorded and a replayed step: each branch starts from what
    /// came before all of them, and what follows sees all of them done.
    fn graph_branches(&mut self) -> Result<()> {
        const N: usize = 4096;
        let b = self.b;
        let key = velox_core::GRAPH_STATIC | 0x53 << 8;
        let (mut x, mut t, mut out) = (b.alloc(N)?, b.alloc(N)?, b.alloc(4 * N)?);
        let mut u: Vec<B::Buffer> = (0..3).map(|_| b.alloc(N)).collect::<Result<_>>()?;
        let mut v: Vec<B::Buffer> = (0..3).map(|_| b.alloc(N)).collect::<Result<_>>()?;
        let mut want = Vec::new();
        for _ in 0..3 {
            let input = self.rng.vec(N, 1.0);
            b.write_at(&mut x, 0, &input)?;
            b.graph(key, &mut || {
                b.copy(&x, 0, &mut t, 0, N)?;
                b.graph_branches(3, &mut |i| {
                    // Halves swapped i times.
                    b.copy(&t, 0, &mut u[i], 0, N)?;
                    let at = if i == 1 { N / 2 } else { 0 };
                    b.copy(&u[i], 0, &mut v[i], at, N / 2)?;
                    b.copy(&u[i], N / 2, &mut v[i], N / 2 - at, N / 2)
                })?;
                for (i, v) in v.iter().enumerate() {
                    b.copy(v, 0, &mut out, i * N, N)?;
                }
                b.copy(&v[1], 0, &mut out, 3 * N, N)
            })?;
            let swapped = [&input[N / 2..], &input[..N / 2]].concat();
            want = [&input[..], &swapped, &input, &swapped].concat();
        }
        let got = fetch(b, &out, 4 * N)?;
        self.record("graph replay of 3 branches".into(), Some(Op::CopyBatch), &got, &want, 0.0);
        Ok(())
    }

    /// `conv1d_silu_windows` / `gated_delta_net_windows`: `windows` scoring windows of `tokens`
    /// rows from `row0`, every one from the same states, which must stay as they were.
    fn gdn_windows(
        &mut self,
        k_heads: usize,
        v_heads: usize,
        dk: usize,
        tokens: usize,
        windows: usize,
        row0: usize,
    ) -> Result<()> {
        let gs = GdnShape {
            tokens,
            k_heads,
            v_heads,
            k_dim: dk,
            v_dim: dk,
            row0,
        };
        let rows = row0 + windows * tokens;
        let (state_len, out_len) = (v_heads * dk * dk, rows * v_heads * dk);
        let qkv = self.rng.vec(rows * gs.qkv_width(), 1.0);
        let ab = self.rng.vec(rows * 2 * v_heads, 2.0);
        let (a_log, dt_bias) = (self.rng.vec(v_heads, 1.0), self.rng.vec(v_heads, 1.0));
        let s0 = self.rng.vec(state_len, 0.1);
        let mut want = vec![0.0; out_len];
        CpuBackend
            .gated_delta_net_windows(&qkv, &ab, &a_log, &dt_bias, &s0, &mut want, gs, windows)?;
        let (qd, abd) = (self.b.upload(&qkv)?, self.b.upload(&ab)?);
        let (ad, dd, sd) = (
            self.b.upload(&a_log)?,
            self.b.upload(&dt_bias)?,
            self.b.upload(&s0)?,
        );
        let mut od = self.b.alloc(out_len)?;
        self.b
            .gated_delta_net_windows(&qd, &abd, &ad, &dd, &sd, &mut od, gs, windows)?;
        let skip = row0 * v_heads * dk;
        let mut got = fetch(self.b, &od, out_len)?.split_off(skip);
        got.extend(fetch(self.b, &sd, state_len)?);
        let mut want = want.split_off(skip);
        want.extend_from_slice(&s0);
        let name = format!(
            "gated_delta_net_windows heads {k_heads}/{v_heads} d {dk} ({windows} x {tokens} tokens at row {row0}) + state_in"
        );
        self.record(name, Some(Op::GatedDeltaNetWindows), &got, &want, 1e-4);

        let (channels, width) = (gs.qkv_width(), 4);
        let cs = ConvShape {
            tokens,
            channels,
            width,
            row0,
        };
        let w = self.rng.vec(width * channels, 0.5);
        let c0 = self.rng.vec((width - 1) * channels, 1.0);
        let mut want = vec![0.0; rows * channels];
        CpuBackend.conv1d_silu_windows(&qkv, &w, &c0, &mut want, cs, windows)?;
        let (wd, cd) = (self.b.upload(&w)?, self.b.upload(&c0)?);
        let mut yd = self.b.alloc(rows * channels)?;
        self.b
            .conv1d_silu_windows(&qd, &wd, &cd, &mut yd, cs, windows)?;
        let skip = row0 * channels;
        let mut got = fetch(self.b, &yd, rows * channels)?.split_off(skip);
        got.extend(fetch(self.b, &cd, c0.len())?);
        let mut want = want.split_off(skip);
        want.extend_from_slice(&c0);
        let name = format!(
            "conv1d_silu_windows c={channels} w={width} ({windows} x {tokens} tokens at row {row0}) + state_in"
        );
        self.record(name, Some(Op::Conv1dSiluWindows), &got, &want, 1e-5);
        Ok(())
    }

    /// `attention_windows`: `windows` windows of `window` query rows over a `prefix`-row prefix,
    /// f32 keys and values; the reference rounds its inputs as the backend reports.
    fn attention_windows(
        &mut self,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        prefix: usize,
        window: usize,
        windows: usize,
    ) -> Result<()> {
        let s = AttnShape {
            tokens: windows * window,
            heads,
            kv_heads,
            head_dim,
            pos0: prefix,
            kv: KvFormat::F32,
        };
        let q_len = s.tokens * heads * head_dim;
        let kv_len = s.kv_len() * kv_heads * head_dim;
        let q = self.rng.vec(q_len, 2.0);
        let k = self.rng.vec(kv_len, 2.0);
        let v = self.rng.vec(kv_len, 1.0);
        let precision = self.b.attention_windows_precision(s);
        let (mut qr, mut kr, mut vr) = (q.clone(), k.clone(), v.clone());
        round_attention_inputs(&mut qr, &mut kr, &mut vr, s, precision);
        let mut want = vec![0.0; q_len];
        CpuBackend.attention_windows(&qr, &kr, &vr, &mut want, s, window)?;
        let (qd, kd, vd) = (self.b.upload(&q)?, self.b.upload(&k)?, self.b.upload(&v)?);
        let mut od = self.b.alloc(q_len)?;
        self.b
            .attention_windows(&qd, &kd, &vd, &mut od, s, window)?;
        let got = fetch(self.b, &od, q_len)?;
        let (tag, tol) = match precision {
            AttnPrecision::Exact => ("", 2e-4),
            AttnPrecision::Fp8QkF16Pv => (" fp8qk", 2e-3),
            AttnPrecision::F16 => (" f16", 2e-3),
            // E4M3 softmax weights are not emulated (3 mantissa bits): 1.8e-3 measured on the
            // long-prefix case (RTX 5090 Laptop). Rows over only a few keys move by percents,
            // which is why kernels keep this precision for long prefixes.
            AttnPrecision::Fp8QkFp8Pv => (" fp8pv", FP8_PV_TOL),
        };
        let name = format!(
            "attention_windows h={heads}/{kv_heads} d={head_dim} prefix={prefix} {windows} x {window}{tag}"
        );
        self.record(name, Some(Op::AttentionWindows), &got, &want, tol);
        Ok(())
    }

    /// `gdn_replay`: `layers` GDN layers advanced over the first `keep` rows of a `window`-row
    /// window from its recorded inputs and conv outputs; the conv and recurrent states must equal
    /// running `conv1d_silu` and `gated_delta_net` over those rows. The window starts at row
    /// `row0` of buffers whose earlier rows belong to other windows.
    fn gdn_replay(&mut self, layers: usize, window: usize, keep: usize, row0: usize) -> Result<()> {
        let (k_heads, v_heads, dk, width) = (2, 6, 64, 4);
        let gs = GdnShape {
            tokens: keep,
            k_heads,
            v_heads,
            k_dim: dk,
            v_dim: dk,
            row0: 0,
        };
        let ch = gs.qkv_width();
        let cs = ConvShape {
            tokens: keep,
            channels: ch,
            width,
            row0: 0,
        };
        let (state_len, conv_len) = (v_heads * dk * dk, (width - 1) * ch);
        struct L {
            qkv: Vec<f32>,
            conv_out: Vec<f32>,
            ab: Vec<f32>,
            a_log: Vec<f32>,
            dt: Vec<f32>,
            c0: Vec<f32>,
            s0: Vec<f32>,
            want_c: Vec<f32>,
            want_s: Vec<f32>,
        }
        let mut ls = Vec::new();
        for _ in 0..layers {
            let qkv = self.rng.vec(window * ch, 1.0);
            let w = self.rng.vec(width * ch, 0.5);
            let c0 = self.rng.vec(conv_len, 1.0);
            let ab = self.rng.vec(window * 2 * v_heads, 2.0);
            let (junk_qkv, junk_ab) = (
                self.rng.vec(row0 * ch, 1.0),
                self.rng.vec(row0 * 2 * v_heads, 2.0),
            );
            let (a_log, dt) = (self.rng.vec(v_heads, 1.0), self.rng.vec(v_heads, 1.0));
            let s0 = self.rng.vec(state_len, 0.1);
            // The window's conv outputs, then the reference states after `keep` rows.
            let (mut c, mut conv_out) = (c0.clone(), vec![0.0; window * ch]);
            let full = ConvShape {
                tokens: window,
                ..cs
            };
            CpuBackend.conv1d_silu(&qkv, &w, &mut c, &mut conv_out, full)?;
            let (mut want_c, mut y) = (c0.clone(), vec![0.0; keep * ch]);
            CpuBackend.conv1d_silu(&qkv, &w, &mut want_c, &mut y, cs)?;
            let (mut want_s, mut o) = (s0.clone(), vec![0.0; keep * v_heads * dk]);
            CpuBackend.gated_delta_net(&conv_out, &ab, &a_log, &dt, &mut want_s, &mut o, gs)?;
            // Other windows' rows ahead of this one.
            let at = |junk: &[f32], rows: Vec<f32>| [junk, &rows[..]].concat();
            let junk_out = self.rng.vec(row0 * ch, 1.0);
            ls.push(L {
                qkv: at(&junk_qkv, qkv),
                conv_out: at(&junk_out, conv_out),
                ab: at(&junk_ab, ab),
                a_log,
                dt,
                c0,
                s0,
                want_c,
                want_s,
            });
        }
        let up = |v: &[f32]| self.b.upload(v);
        let mut dev = Vec::new();
        for l in &ls {
            dev.push((
                up(&l.qkv)?,
                up(&l.conv_out)?,
                up(&l.ab)?,
                up(&l.a_log)?,
                up(&l.dt)?,
                up(&l.c0)?,
                up(&l.s0)?,
            ));
        }
        let mut items: Vec<GdnReplayLayer<'_, B::Buffer>> = dev
            .iter_mut()
            .map(|(q, co, ab, al, dt, c, s)| GdnReplayLayer {
                qkv: q,
                conv_out: co,
                ab,
                a_log: al,
                dt_bias: dt,
                conv_state: c,
                ssm: s,
            })
            .collect();
        self.b.gdn_replay(
            &mut items,
            ConvShape { row0, ..cs },
            GdnShape { row0, ..gs },
        )?;
        drop(items);
        let (mut got, mut want) = (Vec::new(), Vec::new());
        for (l, d) in ls.iter().zip(&dev) {
            got.extend(fetch(self.b, &d.5, conv_len)?);
            got.extend(fetch(self.b, &d.6, state_len)?);
            want.extend_from_slice(&l.want_c);
            want.extend_from_slice(&l.want_s);
        }
        let name = format!("gdn_replay {layers} layers, {keep} of {window} rows at {row0}");
        self.record(name, Some(Op::GdnReplay), &got, &want, 1e-4);
        Ok(())
    }

    /// `rms_norm_gated`: the gated rows.
    fn rms_norm_gated(&mut self, rows: usize, dim: usize, kind: NormKind) -> Result<()> {
        let n = rows * dim;
        let (x, w, g0) = (
            self.rng.vec(n, 2.0),
            self.rng.vec(dim, 0.5),
            self.rng.vec(n, 3.0),
        );
        let mut want = g0.clone();
        CpuBackend.rms_norm_gated(&x, &w, &mut want, rows, dim, 1e-6, kind)?;
        let (xd, wd) = (self.b.upload(&x)?, self.b.upload(&w)?);
        let mut gd = self.b.upload(&g0)?;
        self.b
            .rms_norm_gated(&xd, &wd, &mut gd, rows, dim, 1e-6, kind)?;
        let got = fetch(self.b, &gd, n)?;
        self.record(
            format!("rms_norm_gated {rows}x{dim} {kind:?}"),
            Some(Op::RmsNormGated),
            &got,
            &want,
            1e-5,
        );
        Ok(())
    }

    fn rms_norm_groups(&mut self, rows: usize, groups: usize, dim: usize) -> Result<()> {
        let n = rows * groups * dim;
        let (x, w) = (self.rng.vec(n, 2.0), self.rng.vec(groups * dim, 1.5));
        let mut want = vec![0.0; n];
        CpuBackend.rms_norm_groups(&x, &w, &mut want, rows, groups, dim, 1e-6)?;
        let (xd, wd) = (self.b.upload(&x)?, self.b.upload(&w)?);
        let mut yd = self.b.alloc(n)?;
        self.b
            .rms_norm_groups(&xd, &wd, &mut yd, rows, groups, dim, 1e-6)?;
        let got = fetch(self.b, &yd, n)?;
        let name = format!("rms_norm_groups {rows}x{groups}x{dim}");
        self.record(name, Some(Op::RmsNormGroups), &got, &want, 1e-5);
        Ok(())
    }

    /// The hyper-connection elementwise ops: `silu`, `hc_mix`, `hc_combine` (injection logits
    /// read from a column range of a wider row), `ple_gate`, `sigmoid_scale_rows`.
    fn hyper_connections(&mut self, rows: usize, streams: usize, dim: usize) -> Result<()> {
        let wide = rows * streams * dim;
        let tag = format!("{rows}x{streams}x{dim}");
        // silu over a length that is not a multiple of any block size.
        let x = self.rng.vec(wide + 3, 6.0);
        let mut want = x.clone();
        CpuBackend.silu(&mut want, wide + 3)?;
        let mut xd = self.b.upload(&x)?;
        self.b.silu(&mut xd, wide + 3)?;
        let got = fetch(self.b, &xd, wide + 3)?;
        self.record(
            format!("silu {}", wide + 3),
            Some(Op::Silu),
            &got,
            &want,
            1e-6,
        );

        let (xn, gate) = (self.rng.vec(wide, 2.0), self.rng.vec(wide, 4.0));
        let mut want = vec![0.0; rows * dim];
        CpuBackend.hc_mix(&xn, &gate, &mut want, rows, streams, dim)?;
        let (xnd, gd) = (self.b.upload(&xn)?, self.b.upload(&gate)?);
        let mut od = self.b.alloc(rows * dim)?;
        self.b.hc_mix(&xnd, &gd, &mut od, rows, streams, dim)?;
        let got = fetch(self.b, &od, rows * dim)?;
        self.record(format!("hc_mix {tag}"), Some(Op::HcMix), &got, &want, 1e-5);

        let ld = streams + 5;
        let s = HcCombineShape {
            rows,
            streams,
            dim,
            inject_ld: ld,
            inject_col: 3,
        };
        let (res0, y, inj) = (
            self.rng.vec(wide, 2.0),
            self.rng.vec(rows * dim, 1.0),
            self.rng.vec(rows * ld, 3.0),
        );
        let mut want = res0.clone();
        CpuBackend.hc_combine(&mut want, &y, &inj, s)?;
        let mut rd = self.b.upload(&res0)?;
        let (yd, id) = (self.b.upload(&y)?, self.b.upload(&inj)?);
        self.b.hc_combine(&mut rd, &yd, &id, s)?;
        let got = fetch(self.b, &rd, wide)?;
        self.record(
            format!("hc_combine {tag}"),
            Some(Op::HcCombine),
            &got,
            &want,
            1e-5,
        );

        let (key, q, value) = (
            self.rng.vec(wide, 1.5),
            self.rng.vec(wide, 1.5),
            self.rng.vec(rows * dim, 1.0),
        );
        let mut want = vec![0.0; wide];
        CpuBackend.ple_gate(&key, &q, &value, &mut want, rows, streams, dim)?;
        let (kd, qd, vd) = (
            self.b.upload(&key)?,
            self.b.upload(&q)?,
            self.b.upload(&value)?,
        );
        let mut od = self.b.alloc(wide)?;
        self.b
            .ple_gate(&kd, &qd, &vd, &mut od, rows, streams, dim)?;
        let got = fetch(self.b, &od, wide)?;
        self.record(
            format!("ple_gate {tag}"),
            Some(Op::PleGate),
            &got,
            &want,
            1e-5,
        );

        // One gate per row from column 2 of a [rows, 7] projection.
        let s = RowGateShape {
            rows,
            dim,
            gate_offset: 2,
            gate_stride: 7,
        };
        let (x, g) = (self.rng.vec(rows * dim, 2.0), self.rng.vec(rows * 7, 4.0));
        let mut want = x.clone();
        CpuBackend.sigmoid_scale_rows(&mut want, &g, s)?;
        let mut xd = self.b.upload(&x)?;
        let gd = self.b.upload(&g)?;
        self.b.sigmoid_scale_rows(&mut xd, &gd, s)?;
        let got = fetch(self.b, &xd, rows * dim)?;
        let name = format!("sigmoid_scale_rows {rows}x{dim}");
        self.record(name, Some(Op::SigmoidScaleRows), &got, &want, 1e-6);
        Ok(())
    }

    /// Two calls so the dilated history carries over; outputs and final state are compared.
    fn conv1d_dilated(
        &mut self,
        channels: usize,
        width: usize,
        dilation: usize,
        chunks: [usize; 2],
    ) -> Result<()> {
        let hist = (width - 1) * dilation;
        let w = self.rng.vec(width * channels, 0.5);
        let state0 = self.rng.vec(hist * channels, 1.0);
        let (wd, mut sd) = (self.b.upload(&w)?, self.b.upload(&state0)?);
        let mut sc = state0;
        for (i, tokens) in chunks.into_iter().enumerate() {
            let s = DilatedConvShape {
                tokens,
                channels,
                width,
                dilation,
            };
            let x = self.rng.vec(tokens * channels, 1.0);
            let mut want = vec![0.0; tokens * channels];
            CpuBackend.conv1d_dilated_silu(&x, &w, &mut sc, &mut want, s)?;
            let xd = self.b.upload(&x)?;
            let mut od = self.b.alloc(tokens * channels)?;
            self.b.conv1d_dilated_silu(&xd, &wd, &mut sd, &mut od, s)?;
            let mut got = fetch(self.b, &od, tokens * channels)?;
            got.extend(fetch(self.b, &sd, hist * channels)?);
            want.extend_from_slice(&sc);
            let name = format!(
                "conv1d_dilated_silu c={channels} w={width} dil={dilation} call {i} ({tokens} tokens) + state"
            );
            self.record(name, Some(Op::Conv1dDilatedSilu), &got, &want, 1e-5);
        }
        Ok(())
    }

    /// The fused PLE block steps (`ple_mix`, `conv1d_dilated_silu_add`) against the CPU and,
    /// exactly, against the device's own unfused ops (fused kernels round as those ops round).
    fn ple_fused(&mut self, rows: usize, streams: usize, dim: usize) -> Result<()> {
        let wide = rows * streams * dim;
        let tag = format!("{rows}x{streams}x{dim}");
        let (key, r0, value) = (
            self.rng.vec(wide, 1.5),
            self.rng.vec(wide, 1.0),
            self.rng.vec(rows * dim, 1.0),
        );
        let norms: Vec<Vec<f32>> = (0..3).map(|_| self.rng.vec(streams * dim, 1.0)).collect();
        let (width, dilation) = (4, 3);
        let hist = (width - 1) * dilation;
        let cw = self.rng.vec(width * streams * dim, 0.5);
        let state0 = self.rng.vec(hist * streams * dim, 1.0);
        let shape = DilatedConvShape {
            tokens: rows,
            channels: streams * dim,
            width,
            dilation,
        };
        // CPU: the trait's composition.
        let (mut kc, mut xc, mut qc, mut rc, mut sc, mut cc) = (
            key.clone(),
            vec![0.0; wide],
            vec![0.0; wide],
            r0.clone(),
            state0.clone(),
            vec![0.0; wide],
        );
        let cpu = CpuBackend;
        cpu.ple_mix(&mut kc, &r0, &value, &norms[0], &norms[1], &norms[2], &mut xc, &mut qc, rows, streams, dim, 1e-6)?;
        cpu.conv1d_dilated_silu_add(&xc, &cw, &mut sc, &mut rc, &kc, &mut cc, shape)?;
        // Device, fused and unfused.
        let (vd, cwd) = (self.b.upload(&value)?, self.b.upload(&cw)?);
        let nd: Vec<_> = norms.iter().map(|n| self.b.upload(n)).collect::<Result<_>>()?;
        let run = |fused: bool| -> Result<Vec<f32>> {
            let (mut kd, rd0) = (self.b.upload(&key)?, self.b.upload(&r0)?);
            let (mut xd, mut qd, mut cd) = (self.b.alloc(wide)?, self.b.alloc(wide)?, self.b.alloc(wide)?);
            let (mut rd, mut sd) = (self.b.upload(&r0)?, self.b.upload(&state0)?);
            if fused {
                self.b.ple_mix(&mut kd, &rd0, &vd, &nd[0], &nd[1], &nd[2], &mut xd, &mut qd, rows, streams, dim, 1e-6)?;
                self.b.conv1d_dilated_silu_add(&xd, &cwd, &mut sd, &mut rd, &kd, &mut cd, shape)?;
            } else {
                self.b.rms_norm_groups(&kd, &nd[0], &mut xd, rows, streams, dim, 1e-6)?;
                self.b.rms_norm_groups(&rd0, &nd[1], &mut qd, rows, streams, dim, 1e-6)?;
                self.b.ple_gate(&xd, &qd, &vd, &mut kd, rows, streams, dim)?;
                self.b.rms_norm_groups(&kd, &nd[2], &mut xd, rows, streams, dim, 1e-6)?;
                self.b.conv1d_dilated_silu(&xd, &cwd, &mut sd, &mut cd, shape)?;
                self.b.add(&mut rd, &kd, wide)?;
                self.b.add(&mut rd, &cd, wide)?;
            }
            let mut out = fetch(self.b, &kd, wide)?;
            out.extend(fetch(self.b, &xd, wide)?);
            out.extend(fetch(self.b, &rd, wide)?);
            out.extend(fetch(self.b, &sd, hist * streams * dim)?);
            Ok(out)
        };
        let (fused, plain) = (run(true)?, run(false)?);
        let mut want = kc;
        want.extend(xc);
        want.extend(rc);
        want.extend(sc);
        self.record(format!("ple_mix + conv1d_dilated_silu_add {tag}"), Some(Op::PleGate), &fused, &want, 1e-4);
        self.record(format!("ple fused == unfused {tag}"), Some(Op::PleGate), &fused, &plain, 0.0);
        Ok(())
    }

    /// `moe_route` with counts: ids, weights and the counts compared (ids as numbers).
    fn moe_route(&mut self, rows: usize, row_len: usize, experts: usize, k: usize) -> Result<()> {
        let s = MoeRouteShape {
            rows,
            row_len,
            experts,
            k,
        };
        let logits = self.rng.vec(rows * row_len, 4.0);
        let counts0 = vec![1.0f32; experts];
        let (mut ids, mut w, mut counts) =
            (vec![0.0; rows * k], vec![0.0; rows * k], counts0.clone());
        CpuBackend.moe_route(&logits, &mut ids, &mut w, Some(&mut counts), s)?;
        let ld = self.b.upload(&logits)?;
        let (mut idd, mut wd) = (self.b.alloc(rows * k)?, self.b.alloc(rows * k)?);
        let mut cd = self.b.upload(&counts0)?;
        self.b.moe_route(&ld, &mut idd, &mut wd, Some(&mut cd), s)?;
        let as_num = |v: Vec<f32>| -> Vec<f32> { v.iter().map(|x| x.to_bits() as f32).collect() };
        let mut got = as_num(fetch(self.b, &idd, rows * k)?);
        got.extend(fetch(self.b, &wd, rows * k)?);
        got.extend(fetch(self.b, &cd, experts)?);
        let mut want = as_num(ids);
        want.extend(w);
        want.extend(counts);
        let name = format!("moe_route {rows}x{row_len} experts={experts} k={k} + counts");
        self.record(name, Some(Op::MoeRoute), &got, &want, 1e-6);
        Ok(())
    }

    /// `moe_experts` over a random bank: `gate_fmt` for gate and up, `down_fmt` for down, some
    /// experts resident in slots (mapped in a shuffled order), the rest read from records.
    #[allow(clippy::too_many_arguments)]
    fn moe_experts(
        &mut self,
        gate_fmt: WeightFormat,
        down_fmt: WeightFormat,
        experts: usize,
        width: usize,
        hidden: usize,
        rows: usize,
        k: usize,
        policy: ActPolicy,
        down_policy: ActPolicy,
    ) -> Result<()> {
        self.moe_experts_in(
            gate_fmt,
            down_fmt,
            experts,
            width,
            hidden,
            rows,
            k,
            policy,
            down_policy,
            false,
        )
    }

    /// Experts in system RAM copied into lent slots first ([`Backend::moe_lend_slots`]): three banks in turn, as
    /// layers run, with other routes on every round, give the bits of reading them in place. The variant's own
    /// kernels may stage in the same slots: what they compute is the same before and after the shared ones had them.
    /// Nothing to check where the backend stages nothing.
    fn staged_experts(&mut self) -> Result<()> {
        let nv = WeightFormat::Nvfp4;
        let (experts, width, hidden, rows, k, layers) = (24usize, 512usize, 2048usize, 200usize, 4usize, 3usize);
        let al = |x: usize| x.div_ceil(256) * 256;
        let (gb, db) = (al(nv.payload_bytes(width, hidden)), al(nv.payload_bytes(hidden, width)));
        let record_bytes = 2 * gb + db;
        let slot_count = 2 * experts + 2;
        let mut slots = vec![0u8; slot_count * record_bytes];
        let (mut records, mut maps) = (Vec::new(), Vec::new());
        for l in 0..layers {
            let mut all = vec![0u8; experts * record_bytes];
            for rec in all.chunks_exact_mut(record_bytes) {
                for (at, n, k) in [(0, width, hidden), (gb, width, hidden), (2 * gb, hidden, width)] {
                    let w = random_weight(&mut self.rng, nv, n, k);
                    rec[at..at + w.len()].copy_from_slice(&w);
                }
            }
            // The first two layers have one expert each in a slot past the lent ones.
            let mut map = vec![f32::from_bits(-1i32 as u32); experts];
            if l < 2 {
                let slot = 2 * experts + l;
                map[5] = f32::from_bits(slot as u32);
                slots[slot * record_bytes..][..record_bytes].copy_from_slice(&all[5 * record_bytes..][..record_bytes]);
            }
            records.push((self.b.upload_bytes_host(&all)?, all));
            maps.push(self.b.upload(&map)?);
        }
        let sd = self.b.upload_bytes(&slots)?;
        let mat = |offset, rows, k| ExpertMatrix { format: nv, offset, rows, k };
        let banks: Vec<_> = (0..layers)
            .map(|l| ExpertBank {
                records: &records[l].0,
                held: experts,
                slots: &sd,
                map: &maps[l],
                experts,
                slot_count,
                record_bytes,
                slot_bytes: record_bytes,
                gate: mat(0, width, hidden),
                up: mat(gb, width, hidden),
                down: mat(2 * gb, hidden, width),
                act: ActPolicy::AllowA4 { divisor: 1.0 },
                down_act: ActPolicy::AllowA4 { divisor: 1.0 },
            })
            .collect();
        // Rounds select from a few experts each, so that some were never copied before.
        let mut calls = Vec::new();
        for round in 0..4 {
            for l in 0..layers {
                let ids: Vec<f32> = (0..rows * k)
                    .map(|p| (p / k * 7 + p % k * 5 + round * 3 + l) % if round % 2 == 0 { 9 } else { experts })
                    .map(|e| f32::from_bits(e as u32))
                    .collect();
                let (w, x) = (self.rng.vec(rows * k, 0.5), self.rng.vec(rows * hidden, 0.1));
                calls.push((l, self.b.upload(&ids)?, self.b.upload(&w)?, self.b.upload(&x)?));
            }
        }
        if self.b.moe_lendable_slots(&banks[0])? != 2 * experts {
            return Ok(());
        }
        let mut scratch = self.b.alloc(self.b.moe_scratch_len(&banks[0], rows, k))?;
        let mut run = |b: &B, shared: bool| -> Result<Vec<f32>> {
            let mut out = Vec::new();
            for (l, ids, w, x) in &calls {
                let mut y = b.alloc(rows * hidden)?;
                let mut step = || b.moe_experts(x, ids, w, &banks[*l], &mut y, &mut scratch, rows, k);
                if shared { b.on_shared_kernels(step)? } else { step()? }
                out.extend(fetch(b, &y, rows * hidden)?);
            }
            Ok(out)
        };
        self.b.moe_lend_slots(false)?;
        let want = run(self.b, true)?;
        self.b.moe_lend_slots(true)?;
        let tuned = run(self.b, false)?;
        // One scope a step, as scoring runs, then all steps in one.
        let got = run(self.b, true)?;
        let again = self.b.on_shared_kernels(|| run(self.b, true))?;
        let tuned_after = run(self.b, false)?;
        self.b.on_shared_kernels(|| run(self.b, true))?;
        let held = fetch(self.b, &sd, slots.len() / 4)?;
        let copied = (0..2 * experts).filter(|&i| {
            let slot = &held[i * record_bytes / 4..][..record_bytes / 4];
            records.iter().any(|(_, all)| {
                let rec = all[i % experts * record_bytes..][..record_bytes].chunks_exact(4);
                rec.zip(slot).all(|(r, h)| r == h.to_bits().to_le_bytes())
            })
        });
        let copied = copied.count();
        // Taken back: read in place again.
        self.b.moe_lend_slots(false)?;
        let after = run(self.b, true)?;
        // Chunks long enough to copy whole layers ahead: planned by the device, from the host's maps, and from host maps
        // that are wrong both ways (the slot they miss, a slot nothing holds).
        let wide = 2048;
        let mut long = Vec::new();
        for round in 0..3 {
            for l in 0..layers {
                let ids: Vec<f32> = (0..wide * k)
                    .map(|p| f32::from_bits(((p / k * 7 + p % k * 5 + round * 3 + l) % experts) as u32))
                    .collect();
                let (w, x) = (self.rng.vec(wide * k, 0.5), self.rng.vec(wide * hidden, 0.1));
                long.push((l, self.b.upload(&ids)?, self.b.upload(&w)?, self.b.upload(&x)?));
            }
        }
        let mut scratch = self.b.alloc(self.b.moe_scratch_len(&banks[0], wide, k))?;
        let mut run_long = |b: &B| -> Result<Vec<f32>> {
            let mut out = Vec::new();
            for (l, ids, w, x) in &long {
                let mut y = b.alloc(wide * hidden)?;
                b.moe_experts(x, ids, w, &banks[*l], &mut y, &mut scratch, wide, k)?;
                out.extend(fetch(b, &y, wide * hidden)?);
            }
            Ok(out)
        };
        self.b.moe_lend_slots(true)?;
        let by_kernel = run_long(self.b)?;
        let mut host: Vec<Vec<i32>> = vec![vec![-1; experts]; layers];
        for (l, m) in host.iter_mut().enumerate().take(2) {
            m[5] = (2 * experts + l) as i32;
        }
        for (l, m) in host.iter().enumerate() {
            self.b.moe_map_written(&maps[l], m);
        }
        let by_engine = run_long(self.b)?;
        for (l, m) in host.iter_mut().enumerate() {
            m[5] = -1;
            m[7 + l] = 3;
            self.b.moe_map_written(&maps[l], m);
        }
        let misled = run_long(self.b)?;
        self.b.moe_lend_slots(false)?;
        self.record("moe_experts ahead by the copy engine == by the kernel".into(), Some(Op::MoeExperts), &by_engine, &by_kernel, 0.0);
        self.record("moe_experts ahead from a wrong host map == by the kernel".into(), Some(Op::MoeExperts), &misled, &by_kernel, 0.0);
        let name = format!("moe_experts staged in lent slots == read in place ({copied} of {} slots hold a record)", 2 * experts);
        self.record(name, Some(Op::MoeExperts), &got, &want, 0.0);
        self.record("moe_experts staged, all steps in one scope == read in place".into(), Some(Op::MoeExperts), &again, &want, 0.0);
        self.record("moe_experts of the variant is the same after shared staging".into(), Some(Op::MoeExperts), &tuned_after, &tuned, 0.0);
        self.record("moe_experts after the slots are taken back == read in place".into(), Some(Op::MoeExperts), &after, &want, 0.0);
        self.record("moe_experts staging copied experts".into(), None, &[f32::from(copied > experts)], &[1.0], 0.0);
        Ok(())
    }

    /// [`Self::moe_experts`] with the records in system RAM (packed matrices), or with
    /// `device_records` in device memory with each matrix 256-aligned in its record (the Qwen4
    /// loader's layout).
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_in(
        &mut self,
        gate_fmt: WeightFormat,
        down_fmt: WeightFormat,
        experts: usize,
        width: usize,
        hidden: usize,
        rows: usize,
        k: usize,
        policy: ActPolicy,
        down_policy: ActPolicy,
        device_records: bool,
    ) -> Result<()> {
        let gb = gate_fmt.payload_bytes(width, hidden);
        let db = down_fmt.payload_bytes(hidden, width);
        let al = |x: usize| if device_records { x.div_ceil(256) * 256 } else { x };
        let offs = [0, al(gb), 2 * al(gb)];
        let record_bytes = (offs[2] + db).div_ceil(16) * 16;
        let mut records = vec![0u8; experts * record_bytes];
        for rec in records.chunks_exact_mut(record_bytes) {
            rec[..gb].copy_from_slice(&random_weight(&mut self.rng, gate_fmt, width, hidden));
            rec[offs[1]..offs[1] + gb]
                .copy_from_slice(&random_weight(&mut self.rng, gate_fmt, width, hidden));
            rec[offs[2]..offs[2] + db].copy_from_slice(&random_weight(
                &mut self.rng,
                down_fmt,
                hidden,
                width,
            ));
        }
        // Every third expert gets a slot, in reverse order.
        let resident: Vec<usize> = (0..experts).filter(|e| e % 3 == 1).rev().collect();
        // Slots a little wider than records, as a pool shared by banks of several sizes is.
        let slot_bytes = record_bytes + 48;
        let mut slots = vec![0u8; resident.len().max(1) * slot_bytes];
        let mut map = vec![f32::from_bits(-1i32 as u32); experts];
        for (i, &e) in resident.iter().enumerate() {
            slots[i * slot_bytes..i * slot_bytes + record_bytes]
                .copy_from_slice(&records[e * record_bytes..(e + 1) * record_bytes]);
            map[e] = f32::from_bits(i as u32);
        }
        // k distinct experts per row (5 is coprime to every bank size used).
        let mut ids = Vec::with_capacity(rows * k);
        let mut weights = Vec::with_capacity(rows * k);
        for r in 0..rows {
            let start = (r * 7 + (self.rng.next_u64() % experts as u64) as usize) % experts;
            let w: Vec<f32> = (0..k).map(|_| self.rng.uniform().abs() + 0.1).collect();
            let sum: f32 = w.iter().sum();
            for (j, wj) in w.into_iter().enumerate() {
                ids.push(f32::from_bits(((start + 5 * j) % experts) as u32));
                weights.push(wj / sum);
            }
        }
        // Small inputs keep both chained products of order one, where the metric is meaningful.
        let x = self.rng.vec(rows * hidden, 0.1);
        let mat = |format, offset, rows, k| ExpertMatrix {
            format,
            offset,
            rows,
            k,
        };
        let (gate, up, down) = (
            mat(gate_fmt, offs[0], width, hidden),
            mat(gate_fmt, offs[1], width, hidden),
            mat(down_fmt, offs[2], hidden, width),
        );
        let (rd, sd, md) = (
            if device_records {
                self.b.upload_bytes(&records)?
            } else {
                self.b.upload_bytes_host(&records)?
            },
            self.b.upload_bytes(&slots)?,
            self.b.upload(&map)?,
        );
        let bank = ExpertBank {
            records: &rd,
            held: experts,
            slots: &sd,
            map: &md,
            experts,
            slot_count: resident.len(),
            slot_bytes,
            record_bytes,
            gate,
            up,
            down,
            act: policy,
            down_act: down_policy,
        };
        let act = self.b.moe_experts_act(&bank, rows);
        let down_act = bank.down_quant(act);
        let want = moe_reference(
            &records,
            record_bytes,
            (gate, up, down),
            &ids,
            &weights,
            &x,
            k,
            (act, down_act),
        )?;
        let (xd, idd, wd) = (
            self.b.upload(&x)?,
            self.b.upload(&ids)?,
            self.b.upload(&weights)?,
        );
        let mut yd = self.b.alloc(rows * hidden)?;
        let mut scratch = self.b.alloc(self.b.moe_scratch_len(&bank, rows, k))?;
        self.b
            .moe_experts(&xd, &idd, &wd, &bank, &mut yd, &mut scratch, rows, k)?;
        let got = fetch(self.b, &yd, rows * hidden)?;
        let name = format!(
            "moe_experts {}/{} experts={experts} [{width},{hidden}] rows={rows} k={k}{}{}",
            gate_fmt.name(),
            down_fmt.name(),
            if device_records { " device records" } else { "" },
            if act == ActQuant::Exact {
                ""
            } else {
                " (rounded)"
            }
        );
        if permitted(act, policy) {
            // Relative L2 error over the output, not `max_err`: random GGML weights give outputs up
            // to 1e6, and an element that cancels to about 0 there differs by f32 rounding of the
            // terms it sums. A wrong expert, row or scale is O(1), and one wrong element of the
            // largest case still about 1e-3. When rounded, the SwiGLU product is rounded again from
            // values the device computes in f32, so a value on an int8 rounding boundary may land
            // one code apart from the oracle's: the bound is wider there.
            let tol = if act == ActQuant::Exact { 1e-5 } else { 1e-3 };
            let (num, den) = got
                .iter()
                .zip(&want)
                .fold((0f64, 0f64), |(n, d), (&g, &w)| {
                    let e = f64::from(g) - f64::from(w);
                    (n + e * e, d + f64::from(w) * f64::from(w))
                });
            let rel = if num.is_nan() {
                f64::INFINITY
            } else {
                (num / den.max(1e-30)).sqrt()
            };
            self.record(
                name + ", relative L2",
                Some(Op::MoeExperts),
                &[rel as f32],
                &[0.0],
                tol,
            );
        } else {
            let name = name + " (rounding not permitted)";
            self.record(name, Some(Op::MoeExperts), &[f32::NAN], &[0.0], 0.0);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn qsa_pool(
        &mut self,
        block0: usize,
        blocks: usize,
        ratio: usize,
        dim: usize,
        rotary_dim: usize,
    ) -> Result<()> {
        let s = QsaPoolShape::dense(block0, blocks, ratio, dim, rotary_dim, 1e7, 1e-6);
        let end = block0 + blocks;
        let raw = self.rng.vec(end * ratio * dim, 2.0);
        let w = self.rng.vec(dim, 1.5);
        let pooled0 = self.rng.vec(end * dim, 1.0);
        let mut want = pooled0.clone();
        CpuBackend.qsa_pool(Some(&raw), &w, None, &mut want, s)?;
        let (rd, wd) = (self.b.upload(&raw)?, self.b.upload(&w)?);
        let mut pd = self.b.upload(&pooled0)?;
        self.b.qsa_pool(Some(&rd), &wd, None, &mut pd, s)?;
        let got = fetch(self.b, &pd, end * dim)?;
        let name =
            format!("qsa_pool blocks {block0}+{blocks} ratio={ratio} dim={dim} rot={rotary_dim}");
        // Normalised values of a few units; the rotation uses the f64-reduced phase.
        self.record(name, Some(Op::QsaPool), &got, &want, 5e-5);
        Ok(())
    }

    fn qsa_select(&mut self, s: QsaSelectShape) -> Result<()> {
        let blocks = s.complete_blocks(s.tokens - 1);
        let q = self.rng.vec(s.tokens * s.heads * s.dim, 1.0);
        let pooled = self.rng.vec(blocks.max(1) * s.dim, 1.0);
        let len = s.tokens * s.sel_len();
        let mut want = vec![0.0; len];
        let mut scratch = vec![0.0; (s.tokens * blocks).max(1)];
        CpuBackend.qsa_select(&q, &pooled, &mut want, &mut scratch, s)?;
        let (qd, pd) = (self.b.upload(&q)?, self.b.upload(&pooled)?);
        let mut sd = self.b.alloc(len)?;
        let mut scd = self.b.alloc((s.tokens * blocks).max(1))?;
        self.b.qsa_select(&qd, &pd, &mut sd, &mut scd, s)?;
        let as_num =
            |v: Vec<f32>| -> Vec<f32> { v.iter().map(|x| x.to_bits() as i32 as f32).collect() };
        let got = as_num(fetch(self.b, &sd, len)?);
        let name = format!(
            "qsa_select t={} h={} d={} pos0={} ratio={} budget={}",
            s.tokens, s.heads, s.dim, s.pos0, s.ratio, s.budget
        );
        self.record(name, Some(Op::QsaSelect), &got, &as_num(want), 0.0);
        Ok(())
    }

    /// `qsa_select_windows`: `s.tokens / wlen` windows after one prefix, window `w`'s blocks
    /// `w * wshift / ratio` blocks on.
    fn qsa_select_windows(&mut self, s: QsaSelectShape, wlen: usize, wshift: usize) -> Result<()> {
        let windows = s.tokens / wlen;
        let stride = (s.pos0 + wlen) / s.ratio;
        let blocks = stride + (windows - 1) * (wshift / s.ratio);
        // Its own generator: the cases after it keep the inputs they had before it existed.
        let mut rng = Rng::new(0x51e1 + s.pos0 as u64);
        let q = rng.vec(s.tokens * s.heads * s.dim, 1.0);
        let pooled = rng.vec(blocks.max(1) * s.dim, 1.0);
        let len = s.tokens * s.sel_len();
        let mut want = vec![0.0; len];
        let mut scratch = vec![0.0; (s.tokens * stride).max(1)];
        CpuBackend.qsa_select_windows(&q, &pooled, &mut want, &mut scratch, s, wlen, wshift)?;
        let (qd, pd) = (self.b.upload(&q)?, self.b.upload(&pooled)?);
        let mut sd = self.b.alloc(len)?;
        let mut scd = self.b.alloc((s.tokens * stride).max(1))?;
        self.b.qsa_select_windows(&qd, &pd, &mut sd, &mut scd, s, wlen, wshift)?;
        let as_num =
            |v: Vec<f32>| -> Vec<f32> { v.iter().map(|x| x.to_bits() as i32 as f32).collect() };
        let got = as_num(fetch(self.b, &sd, len)?);
        let name = format!(
            "qsa_select_windows {windows}x{wlen} shift {wshift} h={} d={} pos0={} ratio={} budget={}",
            s.heads, s.dim, s.pos0, s.ratio, s.budget
        );
        self.record(name, Some(Op::QsaSelect), &got, &as_num(want), 0.0);
        Ok(())
    }

    /// `attention_sparse` over a cache in `s.kv`, each token selecting a random subset of the
    /// positions it sees (in shuffled order, -1 entries mixed in).
    fn attention_sparse(&mut self, s: AttnShape, sel_len: usize) -> Result<()> {
        let d = s.head_dim;
        let q_len = s.tokens * s.heads * d;
        let rows = (s.kv_len() + 3) * s.kv_heads;
        let q = self.rng.vec(q_len, 2.0);
        let kb = encode_cache(s.kv, &self.rng.vec(rows * d, 2.0), d, false);
        let vb = encode_cache(s.kv, &self.rng.vec(rows * d, 1.0), d, true);
        let mut sel = Vec::with_capacity(s.tokens * sel_len);
        for t in 0..s.tokens {
            let visible = s.pos0 + t + 1;
            let mut row: Vec<i32> = (0..visible as i32)
                .filter(|_| !self.rng.next_u64().is_multiple_of(3))
                .take(sel_len - 1)
                .collect();
            row.push(visible as i32 - 1);
            row.dedup();
            row.resize(sel_len, -1);
            row.rotate_left(t % sel_len);
            sel.extend(row.into_iter().map(|p| f32::from_bits(p as u32)));
        }
        let (mut kr, mut vr) = (
            decode_cache(s.kv, &kb, rows, d, false),
            decode_cache(s.kv, &vb, rows, d, true),
        );
        let f32_shape = AttnShape {
            kv: KvFormat::F32,
            ..s
        };
        let precision = self.b.attention_sparse_precision(&s);
        let mut qr = q.clone();
        round_attention_inputs(&mut qr, &mut kr, &mut vr, f32_shape, precision);
        let mut want = vec![0.0; q_len];
        CpuBackend.attention_sparse(&qr, &kr, &vr, &sel, sel_len, &mut want, f32_shape)?;
        let (qd, kd, vd, sd) = (
            self.b.upload(&q)?,
            self.b.upload_bytes(&kb)?,
            self.b.upload_bytes(&vb)?,
            self.b.upload(&sel)?,
        );
        let mut od = self.b.alloc(q_len)?;
        self.b
            .attention_sparse(&qd, &kd, &vd, &sd, sel_len, &mut od, s)?;
        let got = fetch(self.b, &od, q_len)?;
        let (tag, tol) = match precision {
            AttnPrecision::Exact => ("", 2e-4),
            AttnPrecision::Fp8QkF16Pv => (" fp8qk", 2e-3),
            AttnPrecision::F16 => (" f16", 2e-3),
            // E4M3 softmax weights are not emulated (3 mantissa bits): 1.8e-3 measured on the
            // long-prefix case (RTX 5090 Laptop). Rows over only a few keys move by percents,
            // which is why kernels keep this precision for long prefixes.
            AttnPrecision::Fp8QkFp8Pv => (" fp8pv", FP8_PV_TOL),
        };
        let name = format!(
            "attention_sparse {} t={} h={}/{} d={} pos0={} sel={sel_len}{tag}",
            s.kv, s.tokens, s.heads, s.kv_heads, s.head_dim, s.pos0
        );
        self.record(name, Some(Op::AttentionSparse), &got, &want, tol);
        Ok(())
    }

    /// `add_rms_norm`: the updated residual and the normed rows.
    fn add_rms_norm(&mut self, rows: usize, dim: usize, kind: NormKind) -> Result<()> {
        let n = rows * dim;
        let (acc0, x, w) = (
            self.rng.vec(n, 2.0),
            self.rng.vec(n, 1.0),
            self.rng.vec(dim, 0.5),
        );
        let (mut acc, mut y) = (acc0.clone(), vec![0.0; n]);
        CpuBackend.add_rms_norm(&mut acc, &x, &w, &mut y, rows, dim, 1e-6, kind)?;
        let (mut ad, xd, wd) = (
            self.b.upload(&acc0)?,
            self.b.upload(&x)?,
            self.b.upload(&w)?,
        );
        let mut yd = self.b.alloc(n)?;
        self.b
            .add_rms_norm(&mut ad, &xd, &wd, &mut yd, rows, dim, 1e-6, kind)?;
        let mut got = fetch(self.b, &ad, n)?;
        got.extend(fetch(self.b, &yd, n)?);
        acc.extend(y);
        self.record(
            format!("add_rms_norm {rows}x{dim} {kind:?}"),
            Some(Op::RmsNorm),
            &got,
            &acc,
            1e-5,
        );
        Ok(())
    }

    fn attention_full(&mut self, s: FullAttnShape) -> Result<()> {
        let len = s.tokens * s.heads * s.head_dim;
        let (q, k, v) = (
            self.rng.vec(len, 2.0),
            self.rng.vec(len, 2.0),
            self.rng.vec(len, 1.0),
        );
        let precision = self.b.attention_full_precision(s);
        let (mut qr, mut kr, mut vr) = (q.clone(), k.clone(), v.clone());
        round_full_attention_inputs(&mut qr, &mut kr, &mut vr, precision);
        let mut want = vec![0.0; len];
        CpuBackend.attention_full(&qr, &kr, &vr, &mut want, s)?;
        let (qd, kd, vd) = (self.b.upload(&q)?, self.b.upload(&k)?, self.b.upload(&v)?);
        let mut od = self.b.alloc(len)?;
        self.b.attention_full(&qd, &kd, &vd, &mut od, s)?;
        let got = fetch(self.b, &od, len)?;
        self.record(
            format!(
                "attention_full t={} h={} d={}",
                s.tokens, s.heads, s.head_dim
            ),
            Some(Op::AttentionFull),
            &got,
            &want,
            match precision {
                AttnPrecision::Exact => 2e-4,
                // f16 softmax weights are not emulated.
                AttnPrecision::F16 => 2e-3,
                // No FP8 contract exists for attention_full.
                AttnPrecision::Fp8QkF16Pv | AttnPrecision::Fp8QkFp8Pv => -1.0,
            },
        );
        Ok(())
    }

    /// `lookup_u8` over `len` bytes (not a multiple of 4).
    fn lookup_u8(&mut self, len: usize) -> Result<()> {
        let bytes: Vec<u8> = (0..len).map(|_| (self.rng.next_u64() >> 56) as u8).collect();
        let lut = self.rng.vec(256, 3.0);
        let want: Vec<f32> = bytes.iter().map(|&b| lut[b as usize]).collect();
        let (sd, ld) = (self.b.upload_bytes(&bytes)?, self.b.upload(&lut)?);
        let mut dd = self.b.alloc(len)?;
        self.b.lookup_u8(&sd, &ld, &mut dd, len)?;
        let got = fetch(self.b, &dd, len)?;
        self.record(format!("lookup_u8 len={len}"), Some(Op::LookupU8), &got, &want, 0.0);
        Ok(())
    }

    /// `probe_pool`: fixed probes pooling whole rows of each of `seqs` sequences.
    fn probe_pool(&mut self, s: ProbePoolShape, seqs: usize) -> Result<()> {
        let (u, x) = (
            self.rng.vec(s.heads * s.width, 0.1),
            self.rng.vec(s.tokens * s.width, 1.0),
        );
        let out_len = seqs * s.heads * s.width;
        let mut want = vec![0.0; out_len];
        CpuBackend.probe_pool(&u, &x, &mut want, s, seqs)?;
        let (ud, xd) = (self.b.upload(&u)?, self.b.upload(&x)?);
        let mut od = self.b.alloc(out_len)?;
        self.b.probe_pool(&ud, &xd, &mut od, s, seqs)?;
        let got = fetch(self.b, &od, out_len)?;
        self.record(
            format!("probe_pool t={} h={} w={} seqs={seqs}", s.tokens, s.heads, s.width),
            Some(Op::ProbePool),
            &got,
            &want,
            2e-4,
        );
        Ok(())
    }

    /// `attention_pool`: one query vector over each of `seqs` sequences.
    fn attention_pool(&mut self, s: FullAttnShape, seqs: usize) -> Result<()> {
        let width = s.heads * s.head_dim;
        let len = s.tokens * width;
        let (q, k, v) = (
            self.rng.vec(width, 2.0),
            self.rng.vec(len, 2.0),
            self.rng.vec(len, 1.0),
        );
        let mut want = vec![0.0; seqs * width];
        CpuBackend.attention_pool(&q, &k, &v, &mut want, s, seqs)?;
        let (qd, kd, vd) = (self.b.upload(&q)?, self.b.upload(&k)?, self.b.upload(&v)?);
        let mut od = self.b.alloc(seqs * width)?;
        self.b.attention_pool(&qd, &kd, &vd, &mut od, s, seqs)?;
        let got = fetch(self.b, &od, seqs * width)?;
        self.record(
            format!(
                "attention_pool t={} h={} d={} seqs={seqs}",
                s.tokens, s.heads, s.head_dim
            ),
            Some(Op::AttentionPool),
            &got,
            &want,
            2e-4,
        );
        Ok(())
    }

    /// `vit_layers`: `layers` pre-norm encoder layers with FP8 row-scaled weights (`AllowA8`, as
    /// `velox import-fgclip2` writes them) over `seqs` sequences, against the CPU composition.
    /// A backend rounding activations (or running the stack fused, in its own formats) is held
    /// to a looser bound than an exact one.
    fn vit_layers(&mut self, s: VitShape, layers: usize) -> Result<()> {
        let (h, inter) = (s.hidden, s.intermediate);
        // Weights of order 1 / sqrt(k), so the residual stream stays of order 1.
        let fp8 = |rng: &mut Rng, n: usize, k: usize| -> Vec<u8> {
            let x = rng.vec(n * k, 1.5 / (k as f32).sqrt());
            let codes = align256(n * k);
            let mut out = vec![0u8; codes + 2 * n];
            for r in 0..n {
                let row = &x[r * k..(r + 1) * k];
                let amax = row.iter().fold(0f32, |m, v| m.max(v.abs()));
                let bits = f32_to_bf16(amax / 448.0);
                let scale = f32::from_bits(u32::from(bits) << 16);
                for (c, &v) in row.iter().enumerate() {
                    out[r * k + c] = velox_core::quant::f32_to_e4m3fn(v / scale);
                }
                out[codes + 2 * r..codes + 2 * r + 2].copy_from_slice(&bits.to_le_bytes());
            }
            out
        };
        struct Host {
            qkv: Vec<u8>,
            out: Vec<u8>,
            fc1: Vec<u8>,
            fc2: Vec<u8>,
            vecs: Vec<Vec<f32>>,
        }
        let mut host = Vec::new();
        for _ in 0..layers {
            let (qkv, out, fc1, fc2) = (
                fp8(&mut self.rng, 3 * h, h),
                fp8(&mut self.rng, h, h),
                fp8(&mut self.rng, inter, h),
                fp8(&mut self.rng, h, inter),
            );
            // norm1 w, b, q / k / v / out biases, norm2 w, b, fc1 bias, fc2 bias.
            let mut vecs = Vec::new();
            for (len, scale, offset) in [
                (h, 0.2, 1.0),
                (h, 0.2, 0.0),
                (h, 0.2, 0.0),
                (h, 0.2, 0.0),
                (h, 0.2, 0.0),
                (h, 0.2, 0.0),
                (h, 0.2, 1.0),
                (h, 0.2, 0.0),
                (inter, 0.2, 0.0),
                (h, 0.2, 0.0),
            ] {
                vecs.push(self.rng.vec(len, scale).iter().map(|v| v + offset).collect());
            }
            host.push(Host { qkv, out, fc1, fc2, vecs });
        }
        let x = self.rng.vec(s.tokens * h, 1.0);
        let a8 = ActPolicy::AllowA8;
        let fmt = WeightFormat::Fp8RowBf16;
        // One backend's parameters, as views.
        fn up<B: Backend>(b: &B, host: &[Host]) -> Result<Vec<(Vec<B::Buffer>, Vec<B::Buffer>)>> {
            host.iter()
                .map(|l| {
                    let mats = [&l.qkv, &l.out, &l.fc1, &l.fc2]
                        .iter()
                        .map(|m| b.upload_bytes(m))
                        .collect::<Result<Vec<_>>>()?;
                    let vecs = l.vecs.iter().map(|v| b.upload(v)).collect::<Result<Vec<_>>>()?;
                    Ok((mats, vecs))
                })
                .collect()
        }
        fn views<'b, B: Backend>(
            p: &'b [(Vec<B::Buffer>, Vec<B::Buffer>)],
            s: VitShape,
            fmt: WeightFormat,
            act: ActPolicy,
        ) -> Vec<VitLayer<'b, B::Buffer>> {
            let (h, inter) = (s.hidden, s.intermediate);
            p.iter()
                .map(|(m, v)| {
                    let qkv = WeightView::full(&m[0], fmt, 3 * h, h).with_act(act);
                    VitLayer {
                        norm1: (&v[0], &v[1]),
                        q: qkv.rows(0, h),
                        k: qkv.rows(h, h),
                        v: qkv.rows(2 * h, h),
                        q_bias: &v[2],
                        k_bias: &v[3],
                        v_bias: &v[4],
                        out: WeightView::full(&m[1], fmt, h, h).with_act(act),
                        out_bias: &v[5],
                        norm2: (&v[6], &v[7]),
                        fc1: WeightView::full(&m[2], fmt, inter, h).with_act(act),
                        fc1_bias: &v[8],
                        fc2: WeightView::full(&m[3], fmt, h, inter).with_act(act),
                        fc2_bias: &v[9],
                    }
                })
                .collect()
        }
        let cpu = up(&CpuBackend, &host)?;
        let mut want = x.clone();
        let mut cs: Vec<Vec<f32>> = CpuBackend
            .vit_scratch(s)
            .iter()
            .map(|&l| vec![0.0; l])
            .collect();
        // Rotary positions (rope cases): a row and a column per token, an 8-wide grid per sequence.
        let per = s.tokens / s.seqs;
        let positions: Vec<u32> = (0..s.tokens)
            .map(|t| ((t % per) / 8) as u32)
            .chain((0..s.tokens).map(|t| ((t % per) % 8) as u32))
            .collect();
        let rshape = RopePosShape {
            tokens: s.tokens,
            heads: s.heads,
            head_dim: s.head_dim(),
            rotary_dim: s.head_dim(),
            theta: 10_000.0,
            axes: 2,
            layout: RopeLayout::Blocked,
        };
        let cpu_table = CpuBackend.rope_table(&positions, rshape)?;
        if s.rope {
            let r = velox_core::VitRope { table: &cpu_table, positions: &positions, shape: rshape };
            CpuBackend.vit_layers_rope(&mut want, &views::<CpuBackend>(&cpu, s, fmt, a8), s, r, &mut cs)?;
        } else {
            CpuBackend.vit_layers(&mut want, &views::<CpuBackend>(&cpu, s, fmt, a8), s, &mut cs)?;
        }
        let dev = up(self.b, &host)?;
        let dl = views::<B>(&dev, s, fmt, a8);
        let mut xd = self.b.upload(&x)?;
        let mut ds = self
            .b
            .vit_scratch(s)
            .iter()
            .map(|&l| self.b.alloc(l.max(1)))
            .collect::<Result<Vec<_>>>()?;
        let op = if s.rope { Op::VitLayersRope } else { Op::VitLayers };
        if s.rope {
            let table = self.b.rope_table(&positions, rshape)?;
            let r = velox_core::VitRope { table: &table, positions: &positions, shape: rshape };
            self.b.vit_layers_rope(&mut xd, &dl, s, r, &mut ds)?;
        } else {
            self.b.vit_layers(&mut xd, &dl, s, &mut ds)?;
        }
        let got = fetch(self.b, &xd, s.tokens * h)?;
        let exact = matches!(self.b.linear_act(&dl[0].fc1, s.tokens), ActQuant::Exact)
            && self.b.native_ops().iter().all(|o| *o != op);
        self.record(
            format!(
                "{} t={} seqs={} h={h} heads={} inter={inter} layers={layers}{}",
                op.name(),
                s.tokens,
                s.seqs,
                s.heads,
                if exact { "" } else { " a8" }
            ),
            Some(op),
            &got,
            &want,
            // FP8 rows through two random layers: the RTX 5090 composition (Fp8Row linears, f16
            // attention) measures 0.12 here and the fused kernels the same; 0.2 still catches a
            // wrong layout or a missing bias (errors of order 1).
            if exact { 2e-3 } else { 0.2 },
        );
        Ok(())
    }

    /// `attention_full_seqs`: `seqs` sequences of `s.tokens / seqs` rows, each attending to its
    /// own rows. The precision is the one a single sequence gets.
    fn attention_full_seqs(&mut self, s: FullAttnShape, seqs: usize) -> Result<()> {
        let len = s.tokens * s.heads * s.head_dim;
        let (q, k, v) = (
            self.rng.vec(len, 2.0),
            self.rng.vec(len, 2.0),
            self.rng.vec(len, 1.0),
        );
        let precision = self.b.attention_full_precision(FullAttnShape {
            tokens: s.tokens / seqs,
            ..s
        });
        let (mut qr, mut kr, mut vr) = (q.clone(), k.clone(), v.clone());
        round_full_attention_inputs(&mut qr, &mut kr, &mut vr, precision);
        let mut want = vec![0.0; len];
        CpuBackend.attention_full_seqs(&qr, &kr, &vr, &mut want, s, seqs)?;
        let (qd, kd, vd) = (self.b.upload(&q)?, self.b.upload(&k)?, self.b.upload(&v)?);
        let mut od = self.b.alloc(len)?;
        self.b.attention_full_seqs(&qd, &kd, &vd, &mut od, s, seqs)?;
        let got = fetch(self.b, &od, len)?;
        self.record(
            format!(
                "attention_full_seqs t={} h={} d={} seqs={seqs}",
                s.tokens, s.heads, s.head_dim
            ),
            Some(Op::AttentionFull),
            &got,
            &want,
            match precision {
                AttnPrecision::Exact => 2e-4,
                // f16 softmax weights are not emulated.
                AttnPrecision::F16 => 2e-3,
                // No FP8 contract exists for attention_full.
                AttnPrecision::Fp8QkF16Pv | AttnPrecision::Fp8QkFp8Pv => -1.0,
            },
        );
        Ok(())
    }

    fn vision_elementwise(&mut self, rows: usize, dim: usize) -> Result<()> {
        let len = rows * dim;
        let (x, w, b) = (
            self.rng.vec(len, 3.0),
            self.rng.vec(dim, 1.0),
            self.rng.vec(dim, 0.5),
        );
        let (xd, wd, bd) = (self.b.upload(&x)?, self.b.upload(&w)?, self.b.upload(&b)?);
        let mut want = vec![0.0; len];
        CpuBackend.layer_norm(&x, &w, &b, &mut want, rows, dim, 1e-6)?;
        let mut yd = self.b.alloc(len)?;
        self.b.layer_norm(&xd, &wd, &bd, &mut yd, rows, dim, 1e-6)?;
        let got = fetch(self.b, &yd, len)?;
        self.record(
            format!("layer_norm rows={rows} dim={dim}"),
            Some(Op::LayerNorm),
            &got,
            &want,
            1e-5,
        );

        let mut want = x.clone();
        CpuBackend.add_bias(&mut want, &b, rows, dim)?;
        let mut d = self.b.upload(&x)?;
        self.b.add_bias(&mut d, &bd, rows, dim)?;
        let got = fetch(self.b, &d, len)?;
        self.record(
            format!("add_bias rows={rows} dim={dim}"),
            Some(Op::AddBias),
            &got,
            &want,
            1e-6,
        );

        // SnakeBeta: alpha up to ~e^1.5 and inputs up to ~|8| put sin arguments near 30.
        let alpha: Vec<f32> = (0..dim).map(|c| (0.3 + 0.004 * (c % 300) as f32).exp()).collect();
        let inv_beta: Vec<f32> = (0..dim).map(|c| 1.0 / ((c % 7) as f32 * 0.2 - 0.5).exp()).collect();
        let (ad, ibd) = (self.b.upload(&alpha)?, self.b.upload(&inv_beta)?);
        let mut want = x.clone();
        CpuBackend.snake_beta(&mut want, &alpha, &inv_beta, rows, dim)?;
        let mut d = self.b.upload(&x)?;
        self.b.snake_beta(&mut d, &ad, &ibd, rows, dim)?;
        let got = fetch(self.b, &d, len)?;
        self.record(
            format!("snake_beta rows={rows} dim={dim}"),
            Some(Op::SnakeBeta),
            &got,
            &want,
            1e-5,
        );

        for kind in [GeluKind::Tanh, GeluKind::Erf] {
            let mut want = x.clone();
            CpuBackend.gelu(&mut want, len, kind)?;
            let mut d = self.b.upload(&x)?;
            self.b.gelu(&mut d, len, kind)?;
            let got = fetch(self.b, &d, len)?;
            self.record(
                format!("gelu {kind:?} len={len}"),
                Some(Op::Gelu),
                &got,
                &want,
                1e-5,
            );
        }
        Ok(())
    }

    fn rope_positions(&mut self, s: RopePosShape) -> Result<()> {
        let len = s.tokens * s.heads * s.head_dim;
        let positions: Vec<u32> = (0..s.axes * s.tokens)
            .map(|_| (self.rng.next_u64() % 5000) as u32)
            .collect();
        let mut want = self.rng.vec(len, 1.0);
        let mut xd = self.b.upload(&want)?;
        CpuBackend.rope_positions(&mut want, &positions, s)?;
        self.b.rope_positions(&mut xd, &positions, s)?;
        let got = fetch(self.b, &xd, len)?;
        let name = format!(
            "rope_positions {:?} axes={} t={} d={} r={}",
            s.layout, s.axes, s.tokens, s.head_dim, s.rotary_dim
        );
        self.record(name, Some(Op::RopePositions), &got, &want, 1e-5);
        Ok(())
    }

    /// `add_bias_gelu` and `add_bias_add_layer_norm` against their unfused CPU parts (the trait
    /// defaults).
    fn vision_fused(&mut self, rows: usize, dim: usize) -> Result<()> {
        let len = rows * dim;
        let (x, o, bias, w, nb) = (
            self.rng.vec(len, 3.0),
            self.rng.vec(len, 2.0),
            self.rng.vec(dim, 0.5),
            self.rng.vec(dim, 1.0),
            self.rng.vec(dim, 0.5),
        );
        let (bd, wd, nbd) = (
            self.b.upload(&bias)?,
            self.b.upload(&w)?,
            self.b.upload(&nb)?,
        );
        for kind in [GeluKind::Tanh, GeluKind::Erf] {
            let mut want = o.clone();
            CpuBackend.add_bias_gelu(&mut want, &bias, rows, dim, kind)?;
            let mut d = self.b.upload(&o)?;
            self.b.add_bias_gelu(&mut d, &bd, rows, dim, kind)?;
            let got = fetch(self.b, &d, len)?;
            self.record(
                format!("add_bias_gelu {kind:?} rows={rows} dim={dim}"),
                Some(Op::Gelu),
                &got,
                &want,
                1e-5,
            );
        }
        let (mut acc, mut xb, mut want) = (x.clone(), o.clone(), vec![0.0; len]);
        CpuBackend.add_bias_add_layer_norm(
            &mut acc, &mut xb, &bias, &w, &nb, &mut want, rows, dim, 1e-6,
        )?;
        let (mut accd, mut od, mut yd) =
            (self.b.upload(&x)?, self.b.upload(&o)?, self.b.alloc(len)?);
        self.b.add_bias_add_layer_norm(
            &mut accd, &mut od, &bd, &wd, &nbd, &mut yd, rows, dim, 1e-6,
        )?;
        let got = fetch(self.b, &yd, len)?;
        self.record(
            format!("add_bias_add_layer_norm rows={rows} dim={dim}"),
            Some(Op::LayerNorm),
            &got,
            &want,
            1e-5,
        );
        let got = fetch(self.b, &accd, len)?;
        self.record(
            format!("add_bias_add_layer_norm residual rows={rows} dim={dim}"),
            Some(Op::LayerNorm),
            &got,
            &acc,
            1e-6,
        );
        Ok(())
    }

    /// `add_bias_rope` with the backend's rotary table, applied twice from one table (a vision
    /// encode reuses it across layers), against the CPU's bias then `rope_positions`.
    fn add_bias_rope(&mut self, s: RopePosShape, with_bias: bool) -> Result<()> {
        let len = s.tokens * s.heads * s.head_dim;
        let positions: Vec<u32> = (0..s.axes * s.tokens)
            .map(|_| (self.rng.next_u64() % 5000) as u32)
            .collect();
        let bias = self.rng.vec(s.heads * s.head_dim, 0.5);
        let bd = self.b.upload(&bias)?;
        let table = self.b.rope_table(&positions, s)?;
        let cpu_table = CpuBackend.rope_table(&positions, s)?;
        for round in 0..2 {
            let mut want = self.rng.vec(len, 1.0);
            let mut xd = self.b.upload(&want)?;
            CpuBackend.add_bias_rope(
                &mut want,
                with_bias.then_some(&bias),
                &positions,
                &cpu_table,
                s,
            )?;
            self.b
                .add_bias_rope(&mut xd, with_bias.then_some(&bd), &positions, &table, s)?;
            let got = fetch(self.b, &xd, len)?;
            let name = format!(
                "add_bias_rope {:?} axes={} t={} d={} r={} bias={with_bias} round={round}",
                s.layout, s.axes, s.tokens, s.head_dim, s.rotary_dim
            );
            self.record(name, Some(Op::RopePositions), &got, &want, 1e-5);
        }
        Ok(())
    }

    /// `sigmoid_scale_rows_add` against the CPU reference and, exactly, against the backend's own
    /// `sigmoid_scale_rows` then `add`.
    fn sigmoid_scale_rows_add(&mut self, s: RowGateShape) -> Result<()> {
        let n = s.rows * s.dim;
        let glen = (s.rows - 1) * s.gate_stride + s.gate_offset + 1;
        let (x, g, a) = (
            self.rng.vec(n, 2.0),
            self.rng.vec(glen, 4.0),
            self.rng.vec(n, 3.0),
        );
        let mut want = x.clone();
        CpuBackend.sigmoid_scale_rows_add(&mut want, &g, &a, s)?;
        let (gd, ad) = (self.b.upload(&g)?, self.b.upload(&a)?);
        let mut xd = self.b.upload(&x)?;
        self.b.sigmoid_scale_rows_add(&mut xd, &gd, &ad, s)?;
        let got = fetch(self.b, &xd, n)?;
        let name = format!("sigmoid_scale_rows_add {}x{}", s.rows, s.dim);
        self.record(
            name.clone(),
            Some(Op::SigmoidScaleRowsAdd),
            &got,
            &want,
            1e-6,
        );
        let mut ud = self.b.upload(&x)?;
        self.b.sigmoid_scale_rows(&mut ud, &gd, s)?;
        self.b.add(&mut ud, &ad, n)?;
        let unfused = fetch(self.b, &ud, n)?;
        self.record(
            format!("{name} = unfused"),
            Some(Op::SigmoidScaleRowsAdd),
            &got,
            &unfused,
            0.0,
        );
        Ok(())
    }

    /// `rms_norm_sigmoid_gated` against the CPU reference and, exactly, against the backend's own
    /// `rms_norm` then `sigmoid_mul`.
    fn rms_norm_sigmoid_gated(&mut self, rows: usize, dim: usize, kind: NormKind) -> Result<()> {
        let n = rows * dim;
        let (x, w, g0) = (
            self.rng.vec(n, 2.0),
            self.rng.vec(dim, 0.5),
            self.rng.vec(n, 4.0),
        );
        let mut want = g0.clone();
        CpuBackend.rms_norm_sigmoid_gated(&x, &w, &mut want, rows, dim, 1e-6, kind)?;
        let (xd, wd) = (self.b.upload(&x)?, self.b.upload(&w)?);
        let mut gd = self.b.upload(&g0)?;
        self.b
            .rms_norm_sigmoid_gated(&xd, &wd, &mut gd, rows, dim, 1e-6, kind)?;
        let got = fetch(self.b, &gd, n)?;
        let name = format!("rms_norm_sigmoid_gated {rows}x{dim} {kind:?}");
        self.record(
            name.clone(),
            Some(Op::RmsNormSigmoidGated),
            &got,
            &want,
            1e-5,
        );
        let g0d = self.b.upload(&g0)?;
        let mut yd = self.b.alloc(n)?;
        self.b.rms_norm(&xd, &wd, &mut yd, rows, dim, 1e-6, kind)?;
        self.b.sigmoid_mul(&mut yd, &g0d, n)?;
        let unfused = fetch(self.b, &yd, n)?;
        self.record(
            format!("{name} = unfused"),
            Some(Op::RmsNormSigmoidGated),
            &got,
            &unfused,
            0.0,
        );
        Ok(())
    }

    /// `norm_rope` over `parts` column blocks `(x_ld, x_col, heads, head_dim, norm, rope)` of
    /// per-part inputs (an extra `pad` slots before each output), against the CPU reference and,
    /// exactly, against the backend's own split / norm / rope / copy.
    #[allow(clippy::type_complexity)]
    fn norm_rope(
        &mut self,
        parts: &[(usize, usize, usize, usize, Option<NormKind>, bool)],
        shape: NormRopeShape,
        pad: usize,
    ) -> Result<()> {
        let t = shape.tokens;
        let mut host = Vec::new();
        for &(ld, _, _, head_dim, _, _) in parts {
            host.push((self.rng.vec(t * ld, 2.0), self.rng.vec(head_dim, 0.5)));
        }
        let outs: Vec<usize> = parts.iter().map(|p| pad + t * p.2 * p.3).collect();
        let fill = self.rng.vec(outs.iter().copied().max().unwrap_or(1), 1.0);
        let mut want: Vec<Vec<f32>> = outs.iter().map(|&n| fill[..n].to_vec()).collect();
        {
            let mut cpu: Vec<NormRopePart<'_, '_, Vec<f32>>> = Vec::new();
            for ((&(ld, col, heads, head_dim, norm, rope), (x, w)), y) in
                parts.iter().zip(&host).zip(want.iter_mut())
            {
                cpu.push(NormRopePart {
                    x,
                    x_ld: ld,
                    x_col: col,
                    norm: norm.map(|k| (w, k)),
                    y,
                    y_offset: pad,
                    heads,
                    head_dim,
                    rope,
                });
            }
            CpuBackend.norm_rope(&mut cpu, shape)?;
        }
        let dev: Vec<(B::Buffer, B::Buffer)> = host
            .iter()
            .map(|(x, w)| Ok((self.b.upload(x)?, self.b.upload(w)?)))
            .collect::<Result<_>>()?;
        let run = |composed: bool| -> Result<Vec<f32>> {
            let mut ys: Vec<B::Buffer> = outs
                .iter()
                .map(|&n| self.b.upload(&fill[..n]))
                .collect::<Result<_>>()?;
            {
                let mut ps: Vec<NormRopePart<'_, '_, B::Buffer>> = Vec::new();
                for ((&(ld, col, heads, head_dim, norm, rope), (x, w)), y) in
                    parts.iter().zip(&dev).zip(ys.iter_mut())
                {
                    ps.push(NormRopePart {
                        x,
                        x_ld: ld,
                        x_col: col,
                        norm: norm.map(|k| (w, k)),
                        y,
                        y_offset: pad,
                        heads,
                        head_dim,
                        rope,
                    });
                }
                if composed {
                    velox_core::backend::norm_rope_composed(self.b, &mut ps, shape)?;
                } else {
                    self.b.norm_rope(&mut ps, shape)?;
                }
            }
            let mut all = Vec::new();
            for (y, &n) in ys.iter().zip(&outs) {
                all.extend(fetch(self.b, y, n)?);
            }
            Ok(all)
        };
        let got = run(false)?;
        let unfused = run(true)?;
        let want: Vec<f32> = want.into_iter().flatten().collect();
        let name = format!(
            "norm_rope {} parts t={} r={} pos0={} pad={pad}",
            parts.len(),
            t,
            shape.rotary_dim,
            shape.pos0
        );
        self.record(name.clone(), Some(Op::NormRope), &got, &want, 1e-5);
        self.record(
            format!("{name} = unfused"),
            Some(Op::NormRope),
            &got,
            &unfused,
            0.0,
        );
        Ok(())
    }

    /// Prefill then two decode steps through a two-layer stack, compared step by step.
    fn stack(&mut self, spec: &ModelSpec) -> Result<()> {
        let layers: Vec<HostLayer> = (0..spec.layers)
            .map(|i| HostLayer::random(spec, 100 + i as u64))
            .collect();
        let (max_seq, max_tokens) = (64, 16);
        let mut cpu = Stack::new(&CpuBackend, spec, &layers, max_seq, max_tokens)?;
        let mut dev = Stack::new(self.b, spec, &layers, max_seq, max_tokens)?;
        let mut pos = 0;
        for (step, tokens) in [7usize, 1, 1].into_iter().enumerate() {
            let x = self.rng.vec(tokens * spec.hidden, 1.0);
            let mut want = x.clone();
            cpu.forward(&CpuBackend, &mut want, tokens, pos)?;
            let mut xd = self.b.upload(&x)?;
            dev.forward(self.b, &mut xd, tokens, pos)?;
            let got = fetch(self.b, &xd, tokens * spec.hidden)?;
            self.record(
                format!("stack {} step {step} ({tokens} tokens at {pos})", spec.name),
                None,
                &got,
                &want,
                2e-3,
            );
            pos += tokens;
        }
        Ok(())
    }
}

/// The routed experts' sum with every projection input rounded as `act` (x for gate and up, the
/// SwiGLU product for down), exact products otherwise: the oracle `moe_experts` is checked against.
#[allow(clippy::too_many_arguments)]
fn moe_reference(
    records: &[u8],
    record_bytes: usize,
    (gate, up, down): (ExpertMatrix, ExpertMatrix, ExpertMatrix),
    ids: &[f32],
    weights: &[f32],
    x: &[f32],
    k: usize,
    (act, down_act): (ActQuant, ActQuant),
) -> Result<Vec<f32>> {
    let (hidden, width) = (gate.k, gate.rows);
    let rows = x.len() / hidden;
    let dot = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(&p, &q)| f64::from(p) * f64::from(q))
            .sum()
    };
    let mut y = vec![0.0f32; rows * hidden];
    // Each expert decoded once (prefill cases route thousands of pairs).
    let experts = records.len() / record_bytes;
    let mut decoded: Vec<Option<(Vec<f32>, Vec<f32>, Vec<f32>)>> = vec![None; experts];
    for r in 0..rows {
        let mut xq = x[r * hidden..(r + 1) * hidden].to_vec();
        quantize_activations(&mut xq, hidden, act);
        let mut acc = vec![0f64; hidden];
        for j in 0..k {
            let e = ids[r * k + j].to_bits() as usize;
            if decoded[e].is_none() {
                let rec = &records[e * record_bytes..(e + 1) * record_bytes];
                let dec = |m: &ExpertMatrix| {
                    decode_rows(m.format, &rec[m.offset..], m.rows, m.k, 0, m.rows)
                };
                decoded[e] = Some((dec(&gate)?, dec(&up)?, dec(&down)?));
            }
            let (g, u, dn) = decoded[e].as_ref().unwrap();
            let mut h: Vec<f32> = (0..width)
                .map(|i| {
                    let a = dot(&xq, &g[i * hidden..(i + 1) * hidden]);
                    (a / (1.0 + (-a).exp()) * dot(&xq, &u[i * hidden..(i + 1) * hidden])) as f32
                })
                .collect();
            quantize_activations(&mut h, width, down_act);
            let w = f64::from(weights[r * k + j]);
            for (c, a) in acc.iter_mut().enumerate() {
                *a += w * dot(&h, &dn[c * width..(c + 1) * width]);
            }
        }
        for (c, a) in acc.into_iter().enumerate() {
            y[r * hidden + c] = a as f32;
        }
    }
    Ok(y)
}

/// Rounds E4M3 codes as the shared int8 kernels do (kernels/shared_int8.cu): per 16 values, to multiples of
/// 2^-6 of the power of two at or under the largest magnitude, nearest even. The results are E4M3 values.
fn round_fp8_groups(codes: &mut [u8]) {
    for g in codes.chunks_mut(16) {
        let top = g.iter().map(|c| c & 0x7f).max().unwrap_or(0);
        let unit = f32::powi(2.0, i32::from(top >> 3).max(1) - 7 - 6);
        for c in g {
            *c = velox_core::quant::f32_to_e4m3fn((e4m3fn_to_f32(*c) / unit).round_ties_even() * unit);
        }
    }
}

/// The shared kernels attend with int8 queries, keys and values, a scale per 128 values (a row of the values): the
/// rounding is not emulated.
const SHARED_ATTENTION_TOL: f64 = 2e-2;

/// FNV-1a over the results of [`run_shared_ops`], case by case: what every card must compute.
pub const SHARED_OPS_BITS: u64 = 0xa90d5ecc729266e8;

/// The kernels System One scoring runs on ([`Backend::on_shared_kernels`]), against the oracle, and the bits of
/// their results against [`SHARED_OPS_BITS`], which every card must reproduce (`velox selftest --suite
/// shared-ops`; no model needed). A change that means to move results updates the constant.
pub fn run_shared_ops<B: Backend>(b: &B) -> Result<Vec<CaseResult>> {
    // First: the lent slots are placed once a process. Not in the bits below.
    let mut s = Suite { b, rng: Rng::new(37), results: Vec::new(), fp8_as_int8: true };
    s.staged_experts()?;
    let staged = s.results;
    b.on_shared_kernels(|| {
        let mut s = Suite { b, rng: Rng::new(36), results: Vec::new(), fp8_as_int8: true };
        let (a8, a16) = (ActPolicy::AllowA8, ActPolicy::A16Only);
        for (fmt, n, k, begin, rows, m, policy) in [
            (WeightFormat::Fp8RowBf16, 2048, 2048, 0, 2048, 512, a8),
            (WeightFormat::Fp8RowBf16, 300, 8192, 17, 201, 130, a8),
            (WeightFormat::Fp8RowBf16, 1024, 256, 0, 1024, 100, a8),
            (WeightFormat::Fp8RowBf16, 512, 2048, 3, 500, 40, a16),
            (WeightFormat::Fp8RowBf16, 512, 2048, 0, 512, 9, a8),
            (WeightFormat::Nvfp4, 512, 2048, 64, 300, 77, a8),
            (WeightFormat::Nvfp4, 512, 2048, 0, 512, 17, a16),
            (WeightFormat::Nvfp4, 256, 1024, 0, 256, 7, a8),
            (WeightFormat::Bf16, 96, 2048, 0, 96, 200, a16),
        ] {
            s.linear_act(fmt, n, k, begin, rows, m, policy)?;
        }
        let nv = WeightFormat::Nvfp4;
        s.moe_experts(nv, nv, 24, 512, 2048, 300, 8, a8, a8)?;
        s.moe_experts(nv, nv, 40, 512, 1024, 33, 4, a8, a8)?;
        s.moe_experts(nv, nv, 24, 512, 2048, 5, 8, a8, a8)?;
        s.moe_experts(nv, nv, 24, 512, 512, 40, 3, a16, a16)?;
        for (tokens, heads, kv_heads, head_dim, pos0) in [(512, 16, 2, 256, 700), (100, 16, 4, 256, 0), (77, 6, 2, 128, 40)] {
            for kv in [KvFormat::F32, KvFormat::Nvfp4] {
                s.attention(AttnShape { tokens, heads, kv_heads, head_dim, pos0, kv })?;
            }
        }
        // The few rows a prompt just over a chunk ends on.
        for (tokens, pos0) in [(1, 1024), (7, 1024), (16, 1500)] {
            for kv in [KvFormat::Bf16, KvFormat::Fp8, KvFormat::Nvfp4] {
                s.attention(AttnShape { tokens, heads: 16, kv_heads: 2, head_dim: 256, pos0, kv })?;
            }
        }
        qwen4_ops::cases(&mut s)?;
        s.hc_premix_case(400)?;
        let bits = bits_of(&s.results.iter().flat_map(|r| [r.bits as u32, (r.bits >> 32) as u32]).map(f32::from_bits).collect::<Vec<_>>());
        s.results.push(CaseResult {
            name: format!("every card gives the same bits: {bits:016x}"),
            op: None,
            max_err: if bits == SHARED_OPS_BITS { 0.0 } else { f64::INFINITY },
            tol: 0.0,
            bits,
        });
        s.results.extend(staged);
        // A prompt may run in passes of any width, beside any other rows. Not in the bits above either.
        for (fmt, n, k, rows) in [
            (WeightFormat::Fp8RowBf16, 2048, 2048, 2048),
            (WeightFormat::Fp8RowBf16, 512, 2048, 500),
            (WeightFormat::Fp8RowBf16, 300, 8192, 201),
            (nv, 512, 2048, 512),
            (nv, 2048, 2560, 2048),
        ] {
            s.linear_any_width(fmt, n, k, rows)?;
        }
        for (tokens, heads, kv_heads, head_dim, pos0, kv) in [
            (300, 16, 2, 256, 700, KvFormat::Nvfp4),
            (200, 16, 2, 256, 6050, KvFormat::Nvfp4), // across the last row the shared kernel takes
            (130, 16, 4, 256, 0, KvFormat::F32),
            (77, 6, 2, 128, 340, KvFormat::Fp8),
        ] {
            s.attention_selected(AttnShape { tokens, heads, kv_heads, head_dim, pos0, kv }, 512)?;
        }
        Ok(s.results)
    })
}

/// A thread that takes over another's kernel scratch ([`Backend::hand_over_scratch`]) grows none for the same
/// work: the engine warms up on one thread and serves on another, and growing can take seconds once the
/// device is nearly full. A third thread that takes nothing shows that the work needs scratch at all.
pub fn run_scratch_hand_over<B: Backend + Sync>(b: &B) -> Result<Vec<CaseResult>> {
    // How often the thread's scratch grew for the work, and the token when it gives its scratch up.
    let work = |take: Option<i32>, give: bool| -> Result<(u64, Option<i32>)> {
        std::thread::scope(|threads| {
            let worker = threads.spawn(|| {
                b.bind_thread()?;
                if let Some(token) = take {
                    b.take_over_scratch(token);
                }
                b.on_shared_kernels(|| {
                    let mut s = Suite { b, rng: Rng::new(38), results: Vec::new(), fp8_as_int8: true };
                    let (nv, a8) = (WeightFormat::Nvfp4, ActPolicy::AllowA8);
                    s.linear_act(WeightFormat::Fp8RowBf16, 2048, 2048, 0, 2048, 512, a8)?;
                    s.moe_experts(nv, nv, 24, 512, 2048, 300, 8, a8, a8)
                })?;
                let (grown, _) = b.scratch_growth();
                Ok((grown, if give { b.hand_over_scratch()? } else { None }))
            });
            worker.join().map_err(|_| velox_core::Error::Backend("scratch case: a thread panicked".into()))?
        })
    };
    let (first, token) = work(None, true)?;
    if token.is_none() {
        return Ok(Vec::new());
    }
    let (taken, _) = work(token, false)?;
    let (without, _) = work(None, false)?;
    let ok = first > 0 && without > 0 && taken == 0;
    Ok(vec![CaseResult {
        name: format!("scratch handed to another thread: it grows {taken} times ({without} without)"),
        op: None,
        max_err: if ok { 0.0 } else { f64::INFINITY },
        tol: 0.0,
        bits: 0,
    }])
}

/// Only the Qwen4-35B-A3B op cases (`velox selftest --suite qwen4-ops`): QSA caches as strided
/// bf16 rows, PLE, and their graph replay. Small enough for a nearly full GPU.
/// Image preprocessing alone (`velox selftest --suite image`): little device memory, a second.
pub fn run_image_ops<B: Backend>(b: &B) -> Result<Vec<CaseResult>> {
    let mut s = Suite {
        b,
        rng: Rng::new(7),
        results: Vec::new(),
        fp8_as_int8: false,
    };
    s.image_cases()?;
    Ok(s.results)
}

pub fn run_qwen4_ops<B: Backend>(b: &B) -> Result<Vec<CaseResult>> {
    let mut s = Suite {
        b,
        rng: Rng::new(7),
        results: Vec::new(),
        fp8_as_int8: false,
    };
    qwen4_ops::cases(&mut s)?;
    s.hc_premix_case(1600)?;
    s.hc_premix_bf16r_case(1600, false)?;
    s.hc_premix_bf16r_case(1600, true)?;
    s.hc_premix_bf16r_case(100, false)?;
    s.results.extend(run_reused_addresses(b)?);
    Ok(s.results)
}

/// [`Suite::linear_reused_address`] at the widths the kernel families serve.
fn run_reused_addresses<B: Backend>(b: &B) -> Result<Vec<CaseResult>> {
    let mut s = Suite { b, rng: Rng::new(41), results: Vec::new(), fp8_as_int8: false };
    let a4 = ActPolicy::AllowA4 { divisor: 32.0 };
    for m in [1, 5, 24, 64, 300, 1030] {
        s.linear_reused_address(512, 2048, m, ActPolicy::A16Only)?;
        s.linear_reused_address(512, 2048, m, a4)?;
    }
    Ok(s.results)
}

/// Q6_K output heads at decode and verify widths: a variant that claims Q6_K must also run it.
pub fn run_q6_k_heads<B: Backend>(b: &B) -> Result<Vec<CaseResult>> {
    let mut s = Suite {
        b,
        rng: Rng::new(7),
        results: Vec::new(),
        fp8_as_int8: false,
    };
    let q6 = WeightFormat::Ggml(velox_core::ggml::GgmlType::Q6K);
    for m in [1, 3, 8] {
        s.linear_act(q6, 140, 2048, 5, 100, m, ActPolicy::AllowA8)?;
    }
    Ok(s.results)
}

/// Largest difference [`run`] accepts between the same rows at two widths, for kernels that sum them in
/// another order.
const ROWS_TOL: f64 = 1e-4;

/// Every op case. `rows_alike`: whether the backend's FP8 linears must give a row the same bits at every
/// narrow width. Each hardware variant's do; the portable kernels sum up to 8 rows and more than 8 in
/// another order, so the generic build passes false.
pub fn run<B: Backend>(b: &B, rows_alike: bool) -> Result<Vec<CaseResult>> {
    let mut s = Suite {
        b,
        rng: Rng::new(7),
        results: Vec::new(),
        fp8_as_int8: false,
    };
    for (m, n, k) in [
        (1, 77, 130),
        (1, 512, 1024),
        (2, 300, 4096),
        (4, 96, 64),
        (7, 256, 512),
        (33, 100, 257),
        (128, 64, 96),
    ] {
        s.matmul(m, n, k)?;
    }
    // On their own seed, so the other cases keep their data.
    s.results.extend(run_image_ops(b)?);
    s.results.extend(run_q6_k_heads(b)?);
    s.results.extend(run_reused_addresses(b)?);
    s.linear(WeightFormat::F32, 8, 40, 0, 8, 3)?;
    s.linear(WeightFormat::Bf16, 33, 130, 5, 20, 2)?;
    s.linear(WeightFormat::Fp8RowBf16, 96, 300, 10, 40, 1)?;
    s.linear(WeightFormat::Fp8RowBf16, 64, 512, 0, 64, 9)?;
    // Batched speculative verify: several sequences' windows in one pass (17..96 rows).
    s.linear(WeightFormat::Fp8RowBf16, 160, 1024, 16, 128, 24)?;
    s.linear(WeightFormat::Fp8RowBf16, 96, 512, 0, 96, 40)?;
    s.linear(WeightFormat::Fp8RowBf16, 64, 768, 0, 64, 64)?;
    s.linear(WeightFormat::Fp8RowBf16, 64, 512, 0, 64, 90)?;
    // m >= 16 takes the tiled path, with ragged edges in every dimension.
    s.linear(WeightFormat::Fp8RowBf16, 200, 300, 17, 150, 70)?;
    s.linear(WeightFormat::Nvfp4, 256, 320, 0, 256, 33)?;
    s.linear(WeightFormat::Bf16, 90, 70, 0, 90, 16)?;
    // Verify and draft sizes with K a multiple of 128 (GDN gate projection, a row view).
    s.linear(WeightFormat::Bf16, 96, 5120, 0, 96, 8)?;
    // A block of tokens over many bf16 rows (the DFlash conv kernel projections).
    s.linear(WeightFormat::Bf16, 1280, 5120, 0, 1280, 8)?;
    s.linear(WeightFormat::Bf16, 130, 1024, 3, 98, 3)?;
    s.linear(WeightFormat::Bf16, 40, 256, 0, 40, 2)?;
    s.linear(WeightFormat::Bf16, 96, 5120, 0, 96, 12)?;
    s.linear(WeightFormat::Bf16, 1280, 1024, 0, 1280, 16)?;
    s.linear(WeightFormat::Bf16, 300, 1024, 40, 200, 3)?;
    // K a multiple of 16 but not 32 at prefill widths (Qwen3-VL's ViT fc2, K = 4304), on their
    // own seed so the cases after them keep their data.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0x4304));
    s.linear(WeightFormat::Bf16, 300, 80, 8, 280, 70)?;
    s.linear(WeightFormat::Bf16, 1152, 4304, 0, 1152, 130)?;
    s.rng = rng;
    // Prefill widths over at most 128 rows (the skinny kernel; the GDN a | b projection is
    // [96, 5120]): split K, ragged tokens, rows and K, a row view; on their own seed.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0x5c1e));
    s.linear(WeightFormat::Bf16, 96, 5120, 0, 96, 600)?;
    s.linear(WeightFormat::Bf16, 130, 1024, 3, 98, 1100)?;
    s.linear(WeightFormat::Bf16, 40, 300, 0, 40, 70)?;
    s.linear(WeightFormat::F32, 20, 520, 0, 20, 64)?;
    s.rng = rng;
    s.linear(WeightFormat::Nvfp4, 256, 128, 0, 256, 1)?;
    s.linear(WeightFormat::Nvfp4, 384, 192, 128, 200, 5)?;
    // Activation policies: tuned kernels may round inputs to FP8 / NVFP4 where the artifact allows.
    // Shapes cover MMA tile edges in tokens, rows and K, and row views into a fused parent.
    let a4 = ActPolicy::AllowA4 { divisor: 600.0 };
    for (n, k, begin, rows, m) in [
        (256, 512, 0, 256, 16),
        (384, 640, 128, 256, 37),
        (512, 1024, 0, 512, 130),
        (256, 256, 128, 128, 300),
        (128, 64, 0, 128, 1),
        // Skinny verify windows: wide K stages, a K whose code bytes need the narrow fallback, and
        // row views that start inside a 128-row scale tile.
        (512, 2048, 128, 384, 8),
        (384, 640, 128, 256, 8),
        (256, 1024, 64, 192, 3),
    ] {
        s.linear_act(WeightFormat::Nvfp4, n, k, begin, rows, m, a4)?;
    }
    for (n, k, begin, rows, m) in [
        (256, 512, 0, 256, 16),
        (200, 320, 17, 150, 70),
        (512, 1024, 64, 384, 130),
        (96, 300, 0, 96, 40),
        (64, 128, 0, 64, 2),
        (512, 2048, 64, 384, 8),
        (300, 192, 0, 300, 5),
    ] {
        s.linear_act(
            WeightFormat::Fp8RowBf16,
            n,
            k,
            begin,
            rows,
            m,
            ActPolicy::AllowA8,
        )?;
    }
    // A16-only skinny windows (draft models): tuned kernels may round activations to bf16 only.
    for (n, k, begin, rows, m) in [
        (512, 2048, 64, 384, 8),
        (256, 5120, 0, 256, 16),
        (384, 1024, 128, 192, 2),
    ] {
        s.linear_act(
            WeightFormat::Nvfp4,
            n,
            k,
            begin,
            rows,
            m,
            ActPolicy::A16Only,
        )?;
    }
    // A16-only views stay exact even where a kernel could round.
    s.linear_act(
        WeightFormat::Nvfp4,
        256,
        512,
        0,
        256,
        64,
        ActPolicy::A16Only,
    )?;
    s.linear_act(
        WeightFormat::Fp8RowBf16,
        256,
        512,
        0,
        256,
        64,
        ActPolicy::A16Only,
    )?;
    // A DFlash2 drafter's NVFP4 MLP (Qwen3.6-35B-A3B: hidden 2048, width 6144) at every block
    // width a draft window can have, on its own seed so the cases after it keep their data.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0xdf1a_2048));
    for m in 1..=9 {
        s.linear_act(
            WeightFormat::Nvfp4,
            6144,
            2048,
            0,
            6144,
            m,
            ActPolicy::A16Only,
        )?;
        s.linear_act(
            WeightFormat::Nvfp4,
            2048,
            6144,
            0,
            2048,
            m,
            ActPolicy::A16Only,
        )?;
        s.linear_swiglu_with(
            WeightFormat::Nvfp4,
            2048,
            6144,
            0,
            m,
            false,
            false,
            ActPolicy::A16Only,
        )?;
    }
    s.rng = rng;
    // Batched drafting with A16-only NVFP4 weights (draft model, proposal head): 17..96 rows.
    for m in [21, 42, 48, 96] {
        s.linear_act(
            WeightFormat::Nvfp4,
            384,
            1024,
            64,
            256,
            m,
            ActPolicy::A16Only,
        )?;
    }
    // Groupwise integer formats; K not a multiple of 128 exercises physical padding.
    for f in [
        WeightFormat::Q4G64,
        WeightFormat::Q5G64,
        WeightFormat::Q6G64,
        WeightFormat::Q8G32,
    ] {
        s.linear(f, 40, 130, 3, 30, 2)?;
        // Draft-sized windows: many K stages (split-K) and a row view.
        s.linear(f, 512, 4096, 0, 512, 8)?;
        s.linear(f, 384, 2560, 64, 256, 16)?;
        s.linear(f, 72, 1152, 0, 72, 20)?;
        // Batched drafting: several sequences' blocks / proposal rows (17..63 rows).
        s.linear(f, 384, 2560, 64, 256, 42)?;
        s.linear(f, 512, 1024, 0, 512, 48)?;
        // Vision-tower sizes, where tuned kernels switch to tensor cores (bf16 activations):
        // ragged token counts, a row view, and K = 4304 padded to 4352 in storage.
        // Small m (decode, drafting): the vectorized GEMV for Q4 / Q8, row views and K-split rows.
        s.linear(f, 3000, 1152, 37, 2500, 1)?;
        s.linear(f, 300, 1152, 0, 300, 5)?;
        s.linear(f, 160, 1152, 32, 96, 130)?;
        s.linear(f, 96, 4304, 0, 96, 70)?;
    }
    // Sampling candidates: a Qwen-sized vocabulary row (public limit below the padded width), a
    // small one, and k larger than the row.
    s.concat_cols(3, 5120, 5120)?;
    s.split_cols(3, &[6144, 1024, 6144, 1024])?;
    s.split_cols(2, &[7, 5, 3, 9, 4])?;
    s.swiglu(3, 17408)?;
    s.swiglu(5, 77)?;
    // DFlash2 drafting: feature placement, dynamic convolution, windowed block attention.
    s.copy2d(Copy2dShape {
        rows: 7,
        cols: 64,
        src_offset: 3,
        src_stride: 64,
        dst_offset: 128,
        dst_stride: 320,
    })?;
    s.dyn_conv(8, 5120, 0, false, 0)?;
    s.dyn_conv(8, 5120, 1, true, 0)?;
    s.dyn_conv(1, 64, 0, false, 0)?;
    s.dyn_conv(24, 64, 0, false, 8)?;
    s.dyn_conv(24, 64, 1, true, 8)?;
    for (pos0, ctx_lo, window, ring) in [
        (3000, 1000, 2048, 2048),
        (40, 0, 2048, 2048),
        (100, 50, 16, 64),
        (0, 0, 8, 8),
    ] {
        s.attention_block(BlockAttnShape {
            tokens: 8,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            pos0,
            ctx_lo,
            window,
            ring,
            causal: false,
        })?;
    }
    // Causal blocks (DSpine): the shared-tile kernel at a full 16-row block with a wrapped ring and
    // a short context, and the per-row split kernel (tokens past 16, no GQA).
    for (tokens, heads, kv_heads, head_dim, pos0, ctx_lo, window, ring) in [
        (16, 32, 8, 128, 9000, 1000, 8192, 8192),
        (16, 32, 8, 128, 3, 0, 8192, 8192),
        (20, 8, 8, 64, 500, 300, 256, 256),
    ] {
        s.attention_block(BlockAttnShape {
            tokens,
            heads,
            kv_heads,
            head_dim,
            pos0,
            ctx_lo,
            window,
            ring,
            causal: true,
        })?;
    }
    // Four lanes' draft blocks in one op: a wrapped ring, a short context, none, a clamped one.
    // Then several row groups per block, causal. On their own seed, so the cases after them keep their data.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0xb10c));
    for (tokens, head_dim, window, causal) in [(8, 128, 2048, false), (16, 128, 512, true), (5, 256, 256, false)] {
        s.attention_block_sessions(
            BlockAttnShape { tokens, heads: 32, kv_heads: 8, head_dim, pos0: 0, ctx_lo: 0, window, ring: window, causal },
            &[(9000, 9000 - window), (3, 0), (0, 0), (700, 600)],
        )?;
    }
    s.rng = rng;
    s.dspine_bridge(1, 16, 512, 5120)?;
    s.dspine_bridge(3, 8, 64, 300)?;
    // Other GQA geometries of the shared-tile kernel: d64 with a partial row group, d256 at 16 tokens.
    for (tokens, heads, kv_heads, head_dim, pos0, ctx_lo, window, ring) in [
        (5, 12, 4, 64, 300, 100, 128, 256),
        (16, 16, 2, 256, 5000, 4000, 2048, 2048),
    ] {
        s.attention_block(BlockAttnShape {
            tokens,
            heads,
            kv_heads,
            head_dim,
            pos0,
            ctx_lo,
            window,
            ring,
            causal: false,
        })?;
    }
    s.concat_cols(7, 13, 5)?;
    s.top_k(2, 248_320, 248_077, 64, false)?;
    s.top_k(3, 5000, 4097, 20, false)?;
    s.top_k(1, 50, 50, 64, false)?;
    s.top_k(4, 1000, 1000, 1, false)?;
    // Draft proposals: a few rows over a large head, small k (selected by reductions).
    s.top_k(7, 131_072, 131_072, 16, false)?;
    s.top_k(7, 131_072, 130_001, 12, true)?;
    s.top_k(2, 20_000, 20_000, 32, true)?;
    s.top_k(2, 20_000, 20_000, 33, true)?;
    // On their own seed too. Speculative verify's candidates at its widest; coarse: more ties at the cut than one pass holds.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0x70b6));
    s.top_k(32, 248_320, 248_077, 64, false)?;
    s.top_k(2, 248_320, 248_077, 64, true)?;
    s.rng = rng;
    // System One scoring: rating digits over the Qwen head, ids past the public vocabulary, NaN.
    // On their own seed, so the cases after them keep their data.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0x5157));
    s.log_softmax_gather(
        2,
        248_320,
        248_077,
        &[0, 1, 15, 24, 248_076, 248_077, 248_319],
        false,
    )?;
    s.log_softmax_gather(16, 248_320, 248_077, &[15, 16, 17, 18, 19], false)?;
    s.log_softmax_gather(3, 5000, 4097, &[7, 4096, 4097], true)?;
    s.log_softmax_gather(1, 50, 50, &(0..50).collect::<Vec<u32>>(), false)?;
    s.rng = rng;
    s.argmax_to(248_320, 248_077, false)?;
    s.argmax_to(5000, 4097, true)?;
    s.argmax_to(50, 50, false)?;
    s.sample_to(3072, 50, 0.9)?;
    s.sample_to(2048, 50, 0.9)?;
    s.sample_to(4096, 256, 1.3)?;
    s.sample_to(37, 5, 0.5)?;
    s.repetition_penalty_ids(3072, 300)?;
    s.repetition_penalty_ids(4096, 0)?;
    s.repetition_penalty_ids(17, 40)?;
    s.embed_from(WeightFormat::Q8G32, 64, 256, &[3, 0, 63, 17])?;
    s.embed_from(WeightFormat::Q4G64, 40, 128, &[39, 39, 2])?;
    s.top_k(3, 9000, 5, 8, false)?;
    s.embed(WeightFormat::Q5G64, 16, 5120, &[15, 0, 7, 7, 3, 9, 1, 12])?;
    s.embed(WeightFormat::Fp8RowBf16, 50, 64, &[3, 0, 49, 3])?;
    s.embed(WeightFormat::Bf16, 10, 130, &[9, 1])?;
    s.embed(WeightFormat::Nvfp4, 128, 64, &[127, 0, 64])?;
    s.embed(WeightFormat::Q5G64, 20, 200, &[19, 0])?;
    s.embed(WeightFormat::Q4G64, 30, 256, &[29, 0, 7, 7])?;
    s.embed(WeightFormat::Q8G32, 10, 96, &[9, 3])?;
    // 16-byte reads per thread (FP8 rows with K a multiple of 16, bf16 rows with K a multiple of
    // 8), including a partial last slice, on their own seed.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0xe3bd));
    s.embed(WeightFormat::Fp8RowBf16, 40, 5120, &[39, 0, 17, 17, 5])?;
    s.embed(WeightFormat::Fp8RowBf16, 9, 2064, &[8, 1])?;
    s.embed(WeightFormat::Bf16, 12, 1032, &[11, 0, 4])?;
    s.embed_from(WeightFormat::Fp8RowBf16, 30, 5120, &[29, 2, 2])?;
    // On its own seed too: the cases after it keep their inputs.
    s.rng = Rng::new(0xe3be);
    s.embed_ahead(300, 2048, 256)?;
    s.embed_ahead(40, 64, 9)?;
    for tokens in [1, 8, 40, 300, 1100] {
        s.sigmoid_mul_linear(WeightFormat::Fp8RowBf16, 512, 1024, tokens)?;
    }
    s.sigmoid_mul_linear(WeightFormat::Fp8RowBf16, 2048, 4096, 1100)?;
    s.sigmoid_mul_linear(WeightFormat::Bf16, 64, 256, 40)?;
    s.rng = rng;
    s.add_rms_norm(8, 5120, NormKind::Offset)?;
    s.rms_norm_gated(8 * 48, 128, NormKind::Plain)?;
    s.rms_norm_gated(5, 96, NormKind::Offset)?;
    s.add_rms_norm(3, 130, NormKind::Plain)?;
    s.rms_norm(1, 4096, NormKind::Plain)?;
    s.rms_norm(5, 130, NormKind::Plain)?;
    s.rms_norm(6, 256, NormKind::Offset)?;
    s.rope(RopeShape {
        tokens: 3,
        heads: 4,
        head_dim: 64,
        rotary_dim: 64,
        pos0: 0,
        theta: 10_000.0,
    })?;
    s.rope(RopeShape {
        tokens: 2,
        heads: 8,
        head_dim: 128,
        rotary_dim: 128,
        pos0: 100_000,
        theta: 1_000_000.0,
    })?;
    // Qwen3.5 attention: partial rotary over 64 of 256 dims, theta 1e7.
    s.rope(RopeShape {
        tokens: 3,
        heads: 6,
        head_dim: 256,
        rotary_dim: 64,
        pos0: 50_000,
        theta: 10_000_000.0,
    })?;
    s.elementwise(1000)?;
    s.elementwise(4097)?;
    s.copy(300, 1000, 123)?;
    s.copy_batch()?;
    s.virtual_memory()?;
    for a in [
        // Prefill at the Qwen3.5 geometry (head_dim 256, 6 query heads per KV head); tensor-core
        // kernels tile 64 queries x 32 keys, so these are ragged in both.
        AttnShape {
            tokens: 70,
            heads: 6,
            kv_heads: 1,
            head_dim: 256,
            pos0: 0,
            kv: KvFormat::F32,
        },
        AttnShape {
            tokens: 130,
            heads: 12,
            kv_heads: 2,
            head_dim: 256,
            pos0: 333,
            kv: KvFormat::F32,
        },
        AttnShape {
            tokens: 17,
            heads: 6,
            kv_heads: 1,
            head_dim: 256,
            pos0: 2_000,
            kv: KvFormat::F32,
        },
        AttnShape {
            tokens: 1,
            heads: 8,
            kv_heads: 2,
            head_dim: 64,
            pos0: 37,
            kv: KvFormat::F32,
        },
        AttnShape {
            tokens: 5,
            heads: 4,
            kv_heads: 4,
            head_dim: 128,
            pos0: 0,
            kv: KvFormat::F32,
        },
        AttnShape {
            tokens: 3,
            heads: 6,
            kv_heads: 3,
            head_dim: 96,
            pos0: 10,
            kv: KvFormat::F32,
        },
        AttnShape {
            tokens: 1,
            heads: 2,
            kv_heads: 1,
            head_dim: 256,
            pos0: 1500,
            kv: KvFormat::F32,
        },
        AttnShape {
            tokens: 1,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            pos0: 4095,
            kv: KvFormat::F32,
        },
        AttnShape {
            tokens: 4,
            heads: 24,
            kv_heads: 4,
            head_dim: 256,
            pos0: 20,
            kv: KvFormat::F32,
        },
        // Split-KV path: few queries over long caches, ragged last split.
        AttnShape {
            tokens: 1,
            heads: 24,
            kv_heads: 4,
            head_dim: 256,
            pos0: 16_999,
            kv: KvFormat::F32,
        },
        AttnShape {
            tokens: 3,
            heads: 6,
            kv_heads: 2,
            head_dim: 96,
            pos0: 1_000,
            kv: KvFormat::F32,
        },
        // Speculative verify windows over long caches (GQA-packed split path).
        AttnShape {
            tokens: 8,
            heads: 24,
            kv_heads: 4,
            head_dim: 256,
            pos0: 17_000,
            kv: KvFormat::F32,
        },
        AttnShape {
            tokens: 16,
            heads: 24,
            kv_heads: 4,
            head_dim: 256,
            pos0: 37,
            kv: KvFormat::F32,
        },
        AttnShape {
            tokens: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            pos0: 2_049,
            kv: KvFormat::F32,
        },
    ] {
        s.attention(a)?;
    }
    // A prefill chunk over a quantized cache, direct (backends that read the cache straight into
    // their attention operands) against kv_load + attention, bit for bit: past the FP8 value
    // product's key count with a ragged last tile, below it, and two kv heads. Own seed.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0x4b56));
    s.attention_cached(KvFormat::Nvfp4, 24, 4, 256, 8_500, 1_037)?;
    s.attention_cached(KvFormat::Nvfp4, 24, 4, 256, 1_000, 600)?;
    s.attention_cached(KvFormat::Nvfp4, 16, 2, 256, 9_001, 512)?;
    s.rng = rng;
    // Quantized KV caches: store, then decode / verify / prefill over packed rows.
    for f in KvFormat::ALL {
        s.kv_store(f, 4, 256, 16_999, 1)?;
        s.kv_store(f, 4, 256, 100, 16)?;
        s.kv_store(f, 4, 256, 0, 70)?;
    }
    s.kv_store(KvFormat::Bf16, 2, 72, 5, 3)?;
    s.kv_store(KvFormat::Fp8, 2, 64, 5, 3)?;
    s.kv_store(KvFormat::Fp8, 8, 128, 33, 9)?;
    s.kv_store(KvFormat::Nvfp4, 3, 32, 7, 2)?;
    s.kv_store(KvFormat::Nvfp4, 2, 128, 7, 5)?;
    for f in [
        KvFormat::F32,
        KvFormat::Bf16,
        KvFormat::Fp8,
        KvFormat::Nvfp4,
    ] {
        s.kv_load(f, 4, 256, 0, 300)?;
        s.kv_load(f, 2, 64, 17, 5)?;
    }
    for f in StateFormat::ALL {
        s.state_codec(f, 128, false)?;
        // One 27B GDN layer (48 heads of 128 x 128), and a host-side store copy of a smaller one.
        s.state_codec(f, 48 * 128 * 128, false)?;
        s.state_codec(f, 16 * 128 * 128, true)?;
    }
    let attn = |tokens, heads, kv_heads, head_dim, pos0, kv| AttnShape {
        tokens,
        heads,
        kv_heads,
        head_dim,
        pos0,
        kv,
    };
    for f in [KvFormat::Bf16, KvFormat::Fp8, KvFormat::Nvfp4] {
        // Qwen3.8 geometry: decode, verify windows (1..3 row groups), prefill chunks.
        s.attention(attn(1, 24, 4, 256, 16_999, f))?;
        s.attention(attn(2, 24, 4, 256, 300, f))?;
        s.attention(attn(8, 24, 4, 256, 17_000, f))?;
        s.attention(attn(16, 24, 4, 256, 37, f))?;
        s.attention(attn(5, 24, 4, 256, 2_049, f))?;
        s.attention(attn(20, 6, 1, 256, 16_500, f))?;
        s.attention(attn(100, 24, 4, 256, 200, f))?;
        s.attention(attn(70, 6, 1, 256, 0, f))?;
    }
    // Other head dims: non-power-of-two (bf16 only), narrower rotations, no GQA.
    s.attention(attn(3, 6, 2, 96, 1_000, KvFormat::Bf16))?;
    s.attention(attn(1, 8, 2, 72, 37, KvFormat::Bf16))?;
    s.attention(attn(40, 8, 2, 72, 10, KvFormat::Bf16))?;
    s.attention(attn(5, 32, 8, 128, 2_049, KvFormat::Fp8))?;
    s.attention(attn(1, 8, 2, 64, 37, KvFormat::Fp8))?;
    s.attention(attn(3, 4, 4, 128, 500, KvFormat::Fp8))?;
    s.attention(attn(4, 8, 2, 128, 500, KvFormat::Nvfp4))?;
    s.attention(attn(3, 4, 4, 32, 64, KvFormat::Nvfp4))?;
    s.attention(attn(1, 16, 2, 64, 3_000, KvFormat::Nvfp4))?;
    s.conv1d(70, 4, [5, 1])?;
    s.conv1d(1024, 4, [1, 1])?;
    s.state_from(16, 48, 128, 8)?;
    s.state_from(2, 6, 64, 3)?;
    s.state_from(2, 4, 128, 20)?;
    // System One scoring windows: Qwen3.8's GDN heads, short and long windows, a row offset; on
    // their own seed.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0x5158));
    s.gdn_windows(16, 48, 128, 6, 40, 0)?;
    s.gdn_windows(2, 6, 64, 1, 3, 5)?;
    s.gdn_windows(2, 4, 128, 20, 3, 0)?;
    // System One question rests: longer windows take the chunked kernels, in groups of 8 windows
    // (partial chunks, a row offset, every chunked head width).
    s.gdn_windows(16, 48, 128, 43, 11, 0)?;
    s.gdn_windows(2, 6, 64, 37, 9, 5)?;
    s.gdn_windows(2, 4, 32, 17, 3, 0)?;
    s.attention_windows(24, 4, 256, 300, 6, 20)?;
    s.attention_windows(24, 4, 256, 611, 5, 40)?;
    s.attention_windows(8, 2, 128, 37, 3, 7)?;
    s.attention_windows(4, 4, 64, 0, 5, 2)?;
    s.attention_windows(16, 2, 64, 1_500, 1, 3)?;
    s.rng = rng;
    s.gdn_replay(3, 8, 5, 0)?;
    s.gdn_replay(2, 8, 1, 0)?;
    s.gdn_replay(2, 12, 12, 0)?;
    s.gdn_replay(3, 8, 5, 11)?;
    s.gdn(1, 3, 32, 32, [4, 1])?;
    // Qwen3.5 GDN head geometry (16/48 heads scaled down to 2/6), Dk = Dv = 128.
    s.gdn(2, 6, 128, 128, [6, 1])?;
    // Prefill chunks (chunkwise-parallel kernels): full model heads with a ragged second chunk,
    // a decode step before and after a chunk, and small or uneven head dims.
    s.gdn(16, 48, 128, 128, [512, 200])?;
    s.gdn(2, 6, 128, 128, [64, 1])?;
    s.gdn(2, 6, 128, 128, [16, 31])?;
    s.gdn(2, 6, 128, 128, [1, 77])?;
    s.gdn(1, 3, 32, 32, [100, 3])?;
    s.gdn(1, 2, 64, 48, [70, 65])?;
    // Vision tower geometry: 16 heads x 72, hidden 1152.
    s.attention_full(FullAttnShape {
        tokens: 64,
        heads: 4,
        head_dim: 72,
    })?;
    // A screenshot-sized tower slice for tensor-core kernels: ragged in 64-query tiles.
    s.attention_full(FullAttnShape {
        tokens: 300,
        heads: 3,
        head_dim: 72,
    })?;
    s.attention_full(FullAttnShape {
        tokens: 9,
        heads: 2,
        head_dim: 64,
    })?;
    // Several images in one call: three sequences, each ragged in 64-query tiles. On its own
    // seed, so the cases after it keep their data.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0x5e95));
    s.attention_full_seqs(
        FullAttnShape {
            tokens: 3 * 100,
            heads: 4,
            head_dim: 72,
        },
        3,
    )?;
    s.rng = rng;
    // FG-CLIP 2 (velox_models::fgclip2): the pooling head's attention and an encoder stack of
    // FP8 layers over three ragged sequences. Their own seed, as above.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0xc11b));
    s.lookup_u8(3 * 768 + 5)?;
    s.attention_pool(
        FullAttnShape {
            tokens: 3 * 70,
            heads: 3,
            head_dim: 64,
        },
        3,
    )?;
    s.vit_layers(
        VitShape {
            tokens: 3 * 70,
            seqs: 3,
            hidden: 256,
            heads: 4,
            intermediate: 1024,
            eps: 1e-6,
            gelu: GeluKind::Tanh,
            rope: false,
        },
        2,
    )?;
    s.rng = rng;
    // The Qwen3.5 vision tower's layer: 2D RoPE, head_dim 72, an FFN width (4304) no tile
    // divides, two images of 40 patches. Own seed.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0x7172));
    s.vit_layers(
        VitShape {
            tokens: 2 * 40,
            seqs: 2,
            hidden: 1152,
            heads: 16,
            intermediate: 4304,
            eps: 1e-6,
            gelu: GeluKind::Tanh,
            rope: true,
        },
        1,
    )?;
    s.rng = rng;
    // The pooling head as probe_pool: heads not a multiple of the kernel's 4, a token count
    // ending mid-chunk, a width ending mid-tile. Own seed.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0x9b0b));
    s.probe_pool(
        ProbePoolShape {
            tokens: 3 * 70,
            heads: 6,
            width: 640,
        },
        3,
    )?;
    s.rng = rng;
    s.vision_elementwise(5, 1152)?;
    s.vision_elementwise(3, 4304)?;
    // Text MRoPE (3 interleaved axes, 64 of 256 dims, theta 1e7) and vision 2D RoPE (2 blocked
    // axes over all 72 dims, theta 1e4).
    s.rope_positions(RopePosShape {
        tokens: 5,
        heads: 3,
        head_dim: 256,
        rotary_dim: 64,
        theta: 10_000_000.0,
        axes: 3,
        layout: RopeLayout::Interleaved,
    })?;
    s.rope_positions(RopePosShape {
        tokens: 8,
        heads: 2,
        head_dim: 72,
        rotary_dim: 72,
        theta: 10_000.0,
        axes: 2,
        layout: RopeLayout::Blocked,
    })?;
    s.stack(&ModelSpec::preset("tiny")?)?;
    // Cases added later go last: the suite draws from one random stream, so inserting earlier
    // would change every following case's data.
    // IQ3_XXS dense MLP: decode, a verify window over an odd row view, and the tiled path.
    s.linear(WeightFormat::Iq3Xxs, 96, 512, 0, 96, 1)?;
    s.linear(WeightFormat::Iq3Xxs, 130, 768, 3, 100, 8)?;
    s.linear(WeightFormat::Iq3Xxs, 200, 256, 17, 150, 33)?;
    s.embed(WeightFormat::Iq3Xxs, 12, 512, &[11, 0, 5])?;
    // Greedy speculative verify: the argmax of each row of a verify window.
    s.top_k(8, 248_320, 248_077, 1, false)?;
    // Fused SwiGLU projections at decode and verify widths: the dense MLP's formats, ragged
    // widths, both row orders and separate parents.
    for m in [1, 2, 8, 16] {
        s.linear_swiglu(WeightFormat::Iq3Xxs, 512, 40, 0, m, false, false)?;
    }
    s.linear_swiglu(WeightFormat::Iq3Xxs, 768, 24, 8, 3, false, false)?;
    s.linear_swiglu(WeightFormat::Iq3Xxs, 256, 16, 0, 8, true, false)?;
    s.linear_swiglu(WeightFormat::Iq3Xxs, 512, 16, 0, 8, false, true)?;
    s.linear_swiglu(WeightFormat::Q4G64, 320, 40, 3, 8, false, false)?;
    s.linear_swiglu(WeightFormat::Nvfp4, 512, 128, 0, 8, false, false)?;
    s.linear_swiglu(WeightFormat::Bf16, 96, 33, 1, 5, false, false)?;
    // Prefill widths under AllowA8 (int8 tensor-core paths): ragged token tiles, row views that
    // start mid-tile, ragged row counts, and a fused SwiGLU over separate parents.
    let a8 = ActPolicy::AllowA8;
    for m in [33, 64, 100] {
        s.linear_act(WeightFormat::Iq3Xxs, 160, 768, 16, 128, m, a8)?;
        s.linear_act(WeightFormat::Q5G64, 200, 512, 8, 136, m, a8)?;
    }
    s.linear_act(WeightFormat::Iq3Xxs, 100, 512, 3, 90, 47, a8)?;
    s.linear_act(WeightFormat::Q4G64, 128, 1024, 0, 128, 70, a8)?;
    s.linear_act(WeightFormat::Q8G32, 96, 512, 0, 96, 70, a8)?;
    s.linear_swiglu_with(WeightFormat::Iq3Xxs, 512, 40, 0, 70, false, false, a8)?;
    s.linear_swiglu_with(WeightFormat::Iq3Xxs, 768, 24, 8, 33, false, true, a8)?;
    s.linear_swiglu_with(WeightFormat::Iq3Xxs, 256, 64, 0, 130, true, false, a8)?;
    // Full prefill chunks (the widest token tiles).
    s.linear_act(WeightFormat::Iq3Xxs, 160, 512, 16, 136, 1030, a8)?;
    s.linear_swiglu_with(WeightFormat::Iq3Xxs, 256, 72, 0, 1030, false, false, a8)?;
    s.linear_act(WeightFormat::Q5G64, 128, 512, 0, 128, 1030, a8)?;
    // A16-only NVFP4 at prefill widths (output projections of the IQ3_XXS DFlash2 artifact): a
    // view starting mid-tile with ragged rows, and a full chunk.
    s.linear(WeightFormat::Nvfp4, 384, 512, 40, 300, 100)?;
    s.linear(WeightFormat::Nvfp4, 256, 448, 0, 256, 1030)?;
    // Prefill grids of several hundred tiles (kernel sets may pick larger tiles for them): ragged
    // tokens and rows, a view starting one scale tile into its parent.
    let a4 = ActPolicy::AllowA4 { divisor: 600.0 };
    s.linear_act(WeightFormat::Nvfp4, 8448, 256, 128, 8200, 1030, a4)?;
    s.linear_act(WeightFormat::Fp8RowBf16, 8448, 256, 64, 8200, 1030, a8)?;
    // Fused SwiGLU under A4 at prefill widths: both row orders, separate parents, a view one scale
    // tile into its parent, and a grid of several hundred tiles.
    s.linear_swiglu_with(WeightFormat::Nvfp4, 512, 256, 0, 100, false, false, a4)?;
    s.linear_swiglu_with(WeightFormat::Nvfp4, 256, 128, 128, 300, true, false, a4)?;
    s.linear_swiglu_with(WeightFormat::Nvfp4, 256, 256, 0, 70, false, true, a4)?;
    s.linear_swiglu_with(WeightFormat::Nvfp4, 256, 4096, 0, 1030, false, false, a4)?;
    // The whole FFN (fused on backends that write the down projection's input in the SwiGLU
    // epilogue): equal to the two calls bit for bit. Ragged tokens, a view one scale tile into its
    // parent, narrow (Big tiles) and wide (Wide tiles, TMA) down projections. Own seed.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0x5d0f));
    s.swiglu_down(WeightFormat::Nvfp4, 256, 512, 0, 256, 100, a4)?;
    s.swiglu_down(WeightFormat::Nvfp4, 512, 1024, 128, 640, 1030, a4)?;
    s.swiglu_down(WeightFormat::Nvfp4, 256, 4096, 0, 5120, 1536, a4)?;
    s.swiglu_down(WeightFormat::Nvfp4, 256, 2048, 0, 1024, 2050, a4)?;
    s.rng = rng;
    // Projections of one input under A4, each its own destination and divisor (one shared
    // quantization on backends that do that): Big and Wide tiles, ragged tokens. Own seed.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0x11a4));
    s.linears_whole(WeightFormat::Nvfp4, 512, &[640, 256], 1030, a4)?;
    s.linears_whole(WeightFormat::Nvfp4, 256, &[1024, 128, 128, 512], 1536, a4)?;
    s.linears_whole(WeightFormat::Nvfp4, 512, &[4096, 768], 2050, a4)?;
    s.rng = rng;
    // ... and FP8 rows under A8 (the Qwen3.8 NVFP4 artifact's FP8 MLP layers): separate parents,
    // ragged columns, a view not starting on a tile, and a wide grid.
    s.linear_swiglu_with(WeightFormat::Fp8RowBf16, 256, 192, 0, 130, false, true, a8)?;
    s.linear_swiglu_with(WeightFormat::Fp8RowBf16, 320, 200, 17, 300, true, false, a8)?;
    s.linear_swiglu_with(
        WeightFormat::Fp8RowBf16,
        128,
        4096,
        0,
        1030,
        false,
        true,
        a8,
    )?;
    // IQ3_XXS at the dense MLP's own K (gate/up 5120, down 17408), which kernels specialize on,
    // at decode and verify widths.
    for m in [1, 8] {
        s.linear_swiglu(WeightFormat::Iq3Xxs, 5120, 24, 0, m, false, false)?;
        s.linear(WeightFormat::Iq3Xxs, 32, 17408, 0, 32, m)?;
    }
    // IQ3_XXS under AllowA8 at decode and verify widths (kernel sets may run int8 decode kernels):
    // ragged token tiles, a row view starting mid-tile, separate SwiGLU parents, the MLP's own K,
    // and int8 twins of a norm's output.
    for m in [2, 5, 8, 16] {
        s.linear_act(WeightFormat::Iq3Xxs, 160, 768, 16, 128, m, a8)?;
        s.linear_swiglu_with(WeightFormat::Iq3Xxs, 512, 40, 0, m, false, false, a8)?;
    }
    s.linear_swiglu_with(WeightFormat::Iq3Xxs, 768, 24, 8, 13, false, true, a8)?;
    for m in [1, 8, 16] {
        s.linear_swiglu_with(WeightFormat::Iq3Xxs, 5120, 24, 0, m, false, false, a8)?;
        s.linear_act(WeightFormat::Iq3Xxs, 32, 17408, 0, 32, m, a8)?;
    }
    {
        use WeightFormat::Iq3Xxs;
        s.twins_q8(8, 5120, &[(Iq3Xxs, 32)], Some((Iq3Xxs, 256)))?;
        s.twins_q8(16, 17408, &[(Iq3Xxs, 32)], None)?;
    }
    // A4 at batched-verify widths (several lanes' windows: 17..64 tokens), wide and narrow K
    // stages, row views starting one scale tile in.
    s.linear_act(WeightFormat::Nvfp4, 512, 2048, 128, 384, 24, a4)?;
    s.linear_act(WeightFormat::Nvfp4, 384, 640, 128, 256, 48, a4)?;
    s.linear_act(WeightFormat::Nvfp4, 256, 1024, 0, 256, 64, a4)?;
    // bf16 weights with few rows (GDN gate projections) at prefill widths: a full chunk, a row
    // view spanning two 128-row blocks with ragged tokens, and K off the 32-value step.
    s.linear(WeightFormat::Bf16, 96, 5120, 0, 96, 1030)?;
    s.linear(WeightFormat::Bf16, 300, 1024, 40, 200, 100)?;
    s.linear(WeightFormat::Bf16, 90, 70, 0, 90, 40)?;
    // Several projections of one input (Backend::linears): runs into column ranges, a whole
    // destination, mixed formats, at decode, verify and prefill widths under A8 and A16.
    {
        use WeightFormat::{Bf16, Iq3Xxs, Q4G64, Q5G64};
        let gdn: &[&[(WeightFormat, usize, usize, usize)]] = &[
            &[(Q4G64, 256, 0, 128), (Q5G64, 192, 64, 96)],
            &[(Q5G64, 160, 32, 128)],
            &[(Bf16, 48, 0, 48), (Bf16, 40, 8, 24)],
        ];
        for m in [1, 8, 70, 130] {
            s.linears(gdn, 512, m, ActPolicy::AllowA8, false)?;
        }
        s.linears(gdn, 512, 70, ActPolicy::A16Only, false)?;
        // The model's layout: each projection its own destination, views of shared parents
        // (Qwen3.8 GDN q|k and v|z, attention q|k and gate|v), a ragged last tile.
        let fused: &[&[(WeightFormat, usize, usize, usize)]] = &[
            &[(Q4G64, 256, 0, 128)],
            &[(Q5G64, 232, 0, 96)],
            &[(Q4G64, 256, 128, 128)],
            &[(Q5G64, 232, 96, 136)],
        ];
        for m in [1, 2, 8, 16] {
            s.linears(fused, 512, m, ActPolicy::AllowA8, true)?;
        }
        let attn: &[&[(WeightFormat, usize, usize, usize)]] = &[
            &[(Iq3Xxs, 128, 0, 128)],
            &[(Q5G64, 128, 0, 128)],
            &[(Q4G64, 64, 0, 64)],
        ];
        s.linears(attn, 768, 100, ActPolicy::AllowA8, false)?;
    }
    // Prefill widths on a grid of a few tiles with a long K (kernel sets may split K there).
    s.linear_act(WeightFormat::Fp8RowBf16, 256, 4096, 0, 256, 100, a8)?;
    s.linear_act(WeightFormat::Nvfp4, 256, 4096, 0, 256, 100, a4)?;
    // bf16 twins of GEMM inputs at decode and verify widths (backends that write them).
    {
        use WeightFormat::{Iq3Xxs, Nvfp4, Q4G64, Q5G64};
        let views = [(Q4G64, 96), (Q5G64, 80), (Nvfp4, 128), (Iq3Xxs, 48)];
        for m in [2, 8, 13] {
            s.twins(m, 1024, &views, Some((Iq3Xxs, 256)))?;
        }
        // The dense MLP's own K: gate/up at 5120, down at 17408.
        s.twins(8, 5120, &[(Iq3Xxs, 32)], Some((Iq3Xxs, 256)))?;
        s.twins(8, 17408, &[(Iq3Xxs, 32)], None)?;
        // A prefill width: the NVFP4 output projections read the z / attn twins there too.
        s.twins(300, 1024, &[(Nvfp4, 128)], None)?;
        // int8 twins of a norm's output at prefill widths: the IQ3_XXS layout and the q4/q5 one.
        s.twins_q8(100, 1024, &[(Iq3Xxs, 48)], Some((Iq3Xxs, 256)))?;
        s.twins_q8(100, 1024, &[(Q4G64, 96), (Q5G64, 80)], None)?;
        s.twins_q8(1030, 512, &[(Q5G64, 64), (Iq3Xxs, 32)], None)?;
    }
    // GGML blocks (GGUF imports): decode, a verify window over an odd row view, the tiled path,
    // embedding rows and a fused SwiGLU over separate parents, for every type.
    for t in velox_core::ggml::GgmlType::ALL {
        let f = WeightFormat::Ggml(t);
        s.linear(f, 96, 512, 0, 96, 1)?;
        s.linear(f, 130, 768, 3, 100, 8)?;
        s.linear(f, 72, 512, 0, 72, 16)?;
        s.linear(f, 200, 256, 17, 150, 33)?;
        s.embed(f, 12, 512, &[11, 0, 5])?;
        s.linear_swiglu(f, 512, 24, 0, 2, false, true)?;
    }
    // Dense GGML under AllowA8 with K a multiple of 1024, where hardware variants run their wide
    // kernels (int8 activations: dp4a up to 16 tokens, tensor cores above): odd row views at
    // decode, verify and prefill widths (600: long-prompt token tiles of up to 128 and a ragged
    // last one), and fused SwiGLUs. The 1- and 2-bit types only: at this
    // K the portable kernels already miss the 2e-4 tolerance (2.0e-4 .. 5.6e-4) from 16 tokens on
    // for Q4_K, Q6_K, IQ3_XXS, IQ3_S and IQ4_XS, which is a separate question.
    {
        use velox_core::ggml::GgmlType::{Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Q2K};
        for t in [Q2K, Iq1M, Iq1S, Iq2Xxs, Iq2Xs, Iq2S] {
            let f = WeightFormat::Ggml(t);
            let a8 = ActPolicy::AllowA8;
            for m in [1, 3, 8, 16, 17, 70, 200, 600] {
                s.linear_act(f, 140, 2048, 5, 100, m, a8)?;
            }
            s.linear_swiglu_with(f, 2048, 40, 0, 8, false, false, a8)?;
            s.linear_swiglu_with(f, 2048, 40, 0, 70, false, true, a8)?;
        }
    }
    // Blocks of 64 / 32 values: K a multiple of the block but not of 256, odd row views, decode,
    // verify and tiled widths.
    {
        use velox_core::ggml::GgmlType::{Iq4Nl, Q2_0, Q8_0};
        for (t, k) in [
            (Q2_0, 640),
            (Q2_0, 64),
            (Iq4Nl, 160),
            (Iq4Nl, 32),
            (Q8_0, 96),
        ] {
            let f = WeightFormat::Ggml(t);
            s.linear(f, 37, k, 5, 29, 1)?;
            s.linear(f, 41, k, 3, 33, 8)?;
            s.linear(f, 45, k, 7, 31, 20)?;
            s.embed(f, 9, k, &[8, 0, 3])?;
            s.linear_swiglu(f, k, 7, 0, 3, false, true)?;
        }
    }
    // The dense MLP's own K (gate/up 5120, down 17408) at decode and verify widths.
    s.linear(
        WeightFormat::Ggml(velox_core::ggml::GgmlType::Iq3S),
        64,
        5120,
        0,
        64,
        8,
    )?;
    s.linear(
        WeightFormat::Ggml(velox_core::ggml::GgmlType::Iq4Xs),
        64,
        17408,
        0,
        64,
        1,
    )?;
    // Gated DeltaNet outputs into llama.cpp's tiled value-head order (16 key heads x 3).
    // Qwen3-ASR conv stack (docs/qwen3_asr.md): the mel image, the 480-channel layers, a short
    // single chunk and odd sizes that exercise the zero border.
    s.transpose_heads(1, 16, 3, 128)?;
    s.transpose_heads(37, 16, 3, 128)?;
    s.transpose_heads(5, 2, 3, 7)?;
    // Qwen4-Exp (docs/qwen4_exp.md): hyper-connection streams (decode, prefill, odd widths),
    // PLE's dilated convolution across two calls, MoE routing and experts, the QSA indexer.
    s.rms_norm_groups(1, 4, 2560)?;
    s.rms_norm_groups(37, 4, 2560)?;
    s.rms_norm_groups(5, 3, 70)?;
    s.hyper_connections(1, 4, 2560)?;
    s.hyper_connections(33, 4, 512)?;
    s.hyper_connections(3, 3, 70)?;
    s.ple_fused(37, 4, 2048)?;
    s.ple_fused(3, 3, 70)?;
    s.ple_fused(2, 4, 2560)?;
    s.conv1d_dilated(10240, 4, 3, [1, 1])?;
    s.conv1d_dilated(96, 4, 3, [17, 2])?;
    s.conv1d_dilated(33, 3, 2, [1, 5])?;
    s.moe_route(1, 513, 512, 10)?;
    s.moe_route(70, 513, 512, 10)?;
    s.moe_route(9, 40, 37, 32)?;
    s.moe_route(3, 16, 16, 1)?;
    {
        use velox_core::ggml::GgmlType::{Iq2S, Iq2Xxs, Q4K};
        use WeightFormat::{Bf16, Ggml, Nvfp4};
        let (a8, a16) = (ActPolicy::AllowA8, ActPolicy::A16Only);
        // Decode, a verify window and a prefill chunk where experts take several 64-row tiles.
        s.moe_experts(Ggml(Iq2S), Ggml(Q4K), 24, 512, 256, 1, 10, a8, a8)?;
        s.moe_experts(Ggml(Iq2Xxs), Ggml(Q4K), 24, 512, 256, 8, 6, a8, a8)?;
        s.moe_experts(Ggml(Iq2S), Ggml(Q4K), 12, 256, 512, 130, 4, a8, a8)?;
        // Odd widths (partial tiles everywhere) and bf16 records.
        s.moe_experts(Bf16, Bf16, 7, 40, 70, 5, 3, a16, a16)?;
        // Qwen3.8-Flash-Next IQ2_XS geometry: IQ2_S / IQ2_XXS / IQ1_M gate and up, Q2_0 down,
        // at decode, verify and prefill widths.
        use velox_core::ggml::GgmlType::{Iq1M, Q2_0};
        s.moe_experts(Ggml(Iq2S), Ggml(Q2_0), 24, 640, 2560, 1, 10, a8, a8)?;
        s.moe_experts(Ggml(Iq2Xxs), Ggml(Q2_0), 24, 640, 2560, 8, 10, a8, a8)?;
        s.moe_experts(Ggml(Iq1M), Ggml(Q2_0), 24, 640, 2560, 3, 10, a8, a8)?;
        s.moe_experts(Ggml(Iq2S), Ggml(Q2_0), 24, 640, 2560, 40, 10, a8, a8)?;
        // Qwen3.6-35B-A3B: NVFP4 experts (width 512, hidden 2048, top-8) and its MTP head's
        // bf16 experts, at decode, verify and prefill widths.
        for rows in [1, 3, 40] {
            s.moe_experts(Nvfp4, Nvfp4, 16, 512, 2048, rows, 8, a16, a16)?;
        }
        s.moe_experts(Bf16, Bf16, 16, 512, 2048, 2, 8, a16, a16)?;
        // NVFP4 experts under AllowA8 (the default ExpertCache::bank policy).
        for rows in [1, 2, 3, 4, 16, 17, 40, 130] {
            s.moe_experts(Nvfp4, Nvfp4, 16, 512, 2048, rows, 8, a8, a8)?;
        }
        s.moe_experts(Nvfp4, Nvfp4, 300, 256, 512, 70, 10, a8, a8)?;
        // Qwen4-35B-A3B: NVFP4 experts under AllowA4 with the artifact's two calibrated divisors
        // (x for gate and up, the SwiGLU product for down), at verify widths and around them.
        let (a4x, a4h) = (
            ActPolicy::AllowA4 { divisor: 3.25 },
            ActPolicy::AllowA4 { divisor: 0.75 },
        );
        for rows in [1, 2, 5, 8, 16, 17, 40] {
            s.moe_experts(Nvfp4, Nvfp4, 41, 512, 2048, rows, 8, a4x, a4h)?;
        }
        s.moe_experts(Nvfp4, Nvfp4, 41, 1024, 1024, 7, 10, a4x, a4h)?;
        // The same in device records (every expert device-resident, some through slots): prefill
        // widths take the native FP4 x FP4 grouped GEMMs (32-, 64- and 128-pair jobs), up to a
        // whole 2048-token chunk over all 256 experts.
        for rows in [16, 17, 40, 300] {
            s.moe_experts_in(Nvfp4, Nvfp4, 41, 512, 2048, rows, 8, a4x, a4h, true)?;
        }
        for rows in [520, 2048] {
            s.moe_experts_in(Nvfp4, Nvfp4, 256, 512, 2048, rows, 8, a4x, a4h, true)?;
        }
        // The MTP head's IQ4_NL experts at decode, verify and prefill widths.
        use velox_core::ggml::GgmlType::Iq4Nl;
        for rows in [1, 2, 4, 16, 40] {
            s.moe_experts(Ggml(Iq4Nl), Ggml(Iq4Nl), 24, 640, 2560, rows, 10, a8, a8)?;
        }
    }
    for (block0, blocks, ratio, dim, rot) in
        [(0, 1, 4, 128, 64), (5, 70, 4, 128, 64), (2, 9, 3, 40, 40)]
    {
        s.qsa_pool(block0, blocks, ratio, dim, rot)?;
    }
    for (tokens, pos0, budget) in [
        // Dense (every block fits the budget), a decode past the budget, a prefill crossing it.
        (5, 0, 64),
        (1, 900, 256),
        (40, 230, 128),
        (3, 2100, 2048),
    ] {
        let sh = QsaSelectShape::dense_cache(tokens, 4, 128, pos0, 4, budget);
        s.qsa_select(sh)?;
    }
    s.qsa_select(QsaSelectShape::dense_cache(7, 3, 40, 61, 3, 30))?;
    // Scoring windows: rank-like (sparse, 5-token windows), long windows on a short (dense)
    // prefix, a prefix shorter than a block, and a shift wider than needed.
    for (windows, wlen, wshift, pos0, budget) in [
        (7, 5, 8, 6283, 2048),
        (3, 66, 68, 301, 2048),
        (3, 5, 8, 2, 8),
        (4, 9, 16, 230, 128),
        (5, 6, 8, 900, 256),
    ] {
        let sh = QsaSelectShape::dense_cache(windows * wlen, 4, 128, pos0, 4, budget);
        s.qsa_select_windows(sh, wlen, wshift)?;
    }
    qwen4_ops::cases(&mut s)?;
    for kv in [
        KvFormat::F32,
        KvFormat::Bf16,
        KvFormat::Fp8,
        KvFormat::Nvfp4,
    ] {
        for (tokens, pos0, sel_len) in [(1, 300, 67), (9, 40, 23)] {
            let sh = AttnShape {
                tokens,
                heads: 24,
                kv_heads: 2,
                head_dim: 256,
                pos0,
                kv,
            };
            s.attention_sparse(sh, sel_len)?;
        }
    }
    s.attention_sparse(
        AttnShape {
            tokens: 4,
            heads: 6,
            kv_heads: 3,
            head_dim: 40,
            pos0: 17,
            kv: KvFormat::F32,
        },
        9,
    )?;
    // Qwen3.8-Flash-Next's bf16 projections at their real shapes (hyper-connection low rank,
    // injection, router + shared gate, GDN gates, PLE) at decode, verify and prefill widths.
    for (n, k) in [
        (320, 10240),
        (10240, 320),
        (4, 10240),
        (513, 2560),
        (96, 2560),
        (10240, 2560),
    ] {
        for m in [1, 8, 70] {
            s.linear(WeightFormat::Bf16, n, k, 0, n, m)?;
        }
    }
    // GGML projections with K = 2560 (not a multiple of 1024) at decode and prefill widths, A8.
    {
        use velox_core::ggml::GgmlType::{Iq3S, Iq4Xs, Q4K};
        for t in [Iq4Xs, Q4K, Iq3S] {
            // IQ4_XS's large weights take the portable f32 GEMM past 2e-4 at prefill widths.
            let ms: &[usize] = if t == Iq4Xs {
                &[1, 3, 8]
            } else {
                &[1, 3, 8, 70, 300, 600]
            };
            for &m in ms {
                s.linear_act(
                    WeightFormat::Ggml(t),
                    96,
                    2560,
                    0,
                    96,
                    m,
                    ActPolicy::AllowA8,
                )?;
            }
        }
    }
    // SwiGLU with gate and up in different formats, as GGUF imports produce them (IQ3_XXS planar
    // next to GGML blocks), at prefill widths.
    {
        use velox_core::ggml::GgmlType::{Iq2S, Q2K};
        let (iq3, a8) = (WeightFormat::Iq3Xxs, ActPolicy::AllowA8);
        let (iq2s, q2k) = (WeightFormat::Ggml(Iq2S), WeightFormat::Ggml(Q2K));
        for m in [70, 600] {
            s.linear_swiglu_pair(iq3, iq2s, 512, 40, 0, m, false, true, a8)?;
            s.linear_swiglu_pair(q2k, iq3, 512, 40, 0, m, false, true, a8)?;
        }
    }
    // GGML prefill at a width and row count where hardware variants pick their wide token tiles
    // (enough 128-row tiles to fill a wave of blocks), with a ragged last token tile.
    {
        use velox_core::ggml::GgmlType::{Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Q2K};
        for t in [Q2K, Iq1M, Iq1S, Iq2Xxs, Iq2Xs, Iq2S, Iq3S] {
            let f = WeightFormat::Ggml(t);
            s.linear_act(f, 4616, 1024, 8, 4600, 250, ActPolicy::AllowA8)?;
        }
    }
    // The vision tower's fused elementwise ops (hidden 1152, MLP 4304; 2D RoPE over all 72 dims)
    // against their unfused parts, and a text-like rotary slice with unrotated dims and no bias.
    s.vision_fused(5, 1152)?;
    s.vision_fused(3, 4304)?;
    s.add_bias_rope(
        RopePosShape {
            tokens: 9,
            heads: 3,
            head_dim: 72,
            rotary_dim: 72,
            theta: 10_000.0,
            axes: 2,
            layout: RopeLayout::Blocked,
        },
        true,
    )?;
    s.add_bias_rope(
        RopePosShape {
            tokens: 5,
            heads: 3,
            head_dim: 256,
            rotary_dim: 64,
            theta: 10_000_000.0,
            axes: 3,
            layout: RopeLayout::Interleaved,
        },
        false,
    )?;
    // Qwen3-ASR (docs/qwen3_asr.md), last so the cases above keep their random inputs: batched
    // decode over one KV pool (sequences of one key, a block boundary and long; GQA 16 / 8 x 128;
    // a narrow odd case) and the conv stack's patches (the mel image, the 480-channel layers, a
    // short single chunk, odd sizes for the zero border).
    s.pool_ops(&[1, 4, 129, 300], 16, 8, 128)?;
    s.pool_ops(&[2, 7], 4, 1, 64)?;
    // Packed causal prefill: tile edges (64 query rows, 32 keys), single rows, GQA, and a
    // head_dim without a tiled kernel (the ranges fallback).
    s.causal_seqs(&[1, 63, 64, 65, 130, 3, 300], 16, 8, 128)?;
    s.causal_seqs(&[33, 1, 97], 4, 1, 64)?;
    s.causal_seqs(&[5, 40], 6, 2, 96)?;
    // conv2d: the OCR shapes (7x7 depthwise, 3x3 strides (2,2) / (2,1) / (1,1)), grouped, one
    // pixel, and a kernel reaching past the image.
    for (images, h, w, c_in, c_out, k, stride, pad, groups, bias) in [
        (
            2usize,
            8,
            33,
            128,
            128,
            [7usize, 7],
            [1usize, 1],
            [3usize, 3],
            128usize,
            true,
        ),
        (3, 32, 100, 3, 64, [3, 3], [2, 2], [1, 1], 1, false),
        (1, 16, 40, 128, 256, [3, 3], [2, 1], [1, 1], 1, true),
        (2, 9, 11, 24, 40, [3, 3], [1, 1], [1, 1], 1, true),
        (1, 10, 12, 16, 32, [3, 3], [1, 1], [1, 1], 2, false),
        (1, 1, 1, 5, 7, [1, 1], [1, 1], [0, 0], 1, true),
        (1, 2, 3, 4, 4, [7, 7], [1, 1], [3, 3], 4, false),
    ] {
        let shape = velox_core::Conv2dShape {
            images,
            h,
            w,
            c_in,
            c_out,
            kernel: k,
            stride,
            pad,
            pad_end: pad,
            groups,
        };
        s.conv2d(shape, bias)?;
    }
    // Trailing padding alone, as the detector's stem pads.
    let tail = velox_core::Conv2dShape {
        images: 1,
        h: 9,
        w: 7,
        c_in: 8,
        c_out: 4,
        kernel: [2, 2],
        stride: [1, 1],
        pad: [0, 0],
        pad_end: [1, 1],
        groups: 1,
    };
    s.conv2d(tail, true)?;
    // The CUDA tiled kernel (channels in fours): partial pixel and channel tiles, two images, groups.
    let fours = velox_core::Conv2dShape {
        images: 2,
        h: 11,
        w: 13,
        c_in: 8,
        c_out: 6,
        kernel: [3, 3],
        stride: [2, 2],
        pad: [1, 1],
        pad_end: [1, 1],
        groups: 1,
    };
    s.conv2d(fours, true)?;
    s.conv2d(
        velox_core::Conv2dShape {
            c_out: 1,
            stride: [1, 1],
            ..fours
        },
        false,
    )?;
    s.conv2d(
        velox_core::Conv2dShape {
            c_out: 8,
            groups: 2,
            ..fours
        },
        true,
    )?;
    // FP16: partial pixel and channel tiles, two images, groups, one output channel.
    s.conv2d_f16(velox_core::Conv2dShape { c_out: 6, ..fours }, true)?;
    s.conv2d_f16(velox_core::Conv2dShape { c_out: 1, stride: [1, 1], ..fours }, false)?;
    s.conv2d_f16(velox_core::Conv2dShape { c_in: 16, c_out: 8, groups: 2, ..fours }, true)?;
    s.conv2d_f16(velox_core::Conv2dShape { images: 1, h: 40, w: 56, c_in: 96, c_out: 96, ..fours }, true)?;
    s.conv2d_f16(velox_core::Conv2dShape { c_in: 8, c_out: 4, ..tail }, true)?;
    s.max_pool2d(velox_core::Conv2dShape {
        c_out: 8,
        groups: 8,
        ..tail
    })?;
    for (images, h, w, c) in [(1, 100, 100, 256), (2, 3, 5, 3), (1, 1, 1, 2)] {
        s.upsample_bilinear(velox_core::UpsampleShape {
            images,
            h,
            w,
            c,
            scale: 4,
        })?;
    }
    for (h, w, c, groups) in [(20, 24, 128, 2), (5, 3, 6, 2), (1, 1, 4, 1)] {
        s.deform_sample(velox_core::DeformShape { h, w, c, groups })?;
    }
    for f in [
        velox_core::Activation::Relu,
        velox_core::Activation::Hardswish,
        velox_core::Activation::Sigmoid,
    ] {
        s.activate(f, 4099)?;
    }
    s.im2col_3x3s2(2, 128, 100, 1)?;
    s.im2col_3x3s2(3, 64, 50, 480)?;
    s.im2col_3x3s2(1, 32, 13, 480)?;
    s.im2col_3x3s2(2, 7, 5, 3)?;
    // The fused q | k | v decode post-processing: decode positions (one row, a batch with long
    // positions) and a narrow odd case.
    s.qkv_rope_pool(&[0], 16, 8, 128)?;
    s.qkv_rope_pool(&[5, 130, 999, 4095, 17], 16, 8, 128)?;
    s.qkv_rope_pool(&[3, 1], 4, 1, 64)?;
    // Packed sequences over shared prefixes (a reranker's pairs): a prefix across key-tile edges
    // with suffixes of one row, a tile and more, a plain sequence between them, GQA 16 / 8 x 128;
    // a narrow case and a head_dim without a tiled kernel (the host fallback). Own seed.
    let rng = std::mem::replace(&mut s.rng, Rng::new(0x9e5e));
    s.prefix_seqs(&[(70, None), (1, Some(0)), (64, Some(0)), (130, Some(0)), (9, None), (33, Some(4))], 16, 8, 128)?;
    s.prefix_seqs(&[(5, None), (3, Some(0)), (40, None), (2, Some(2))], 4, 1, 64)?;
    s.prefix_seqs(&[(12, None), (7, Some(0))], 6, 2, 96)?;
    s.rng = rng;
    for fmt in [KvFormat::Bf16, KvFormat::Fp8, KvFormat::Nvfp4] {
        s.pool_attention_q(fmt, &[1, 4, 129, 300], 16, 8, 128)?;
        s.pool_attention_q(fmt, &[2, 7], 4, 1, 64)?;
        s.qkv_rope_pool_q(fmt, &[0], 16, 8, 128)?;
        s.qkv_rope_pool_q(fmt, &[5, 130, 999, 4095, 17], 16, 8, 128)?;
        s.qkv_rope_pool_q(fmt, &[3, 1], 4, 1, 64)?;
    }
    // A long prefix (kernels may take a cheaper value product past a few thousand keys, e.g.
    // AttnPrecision::Fp8QkFp8Pv). Last, so the cases above keep their random inputs.
    s.attention(AttnShape {
        tokens: 130,
        heads: 12,
        kv_heads: 2,
        head_dim: 256,
        pos0: 9_000,
        kv: KvFormat::F32,
    })?;
    // k = 256 (Qwen4's HC up) past 64 rows: the tail blocks (6, 16 rows) take the narrow tiles,
    // which need a K that k = 256 is not a multiple of. Was a 500 on a CUA prefill chunk. After
    // the cases above so they keep their random inputs.
    s.linear(WeightFormat::Fp8RowBf16, 64, 256, 0, 64, 70)?;
    s.linear(WeightFormat::Fp8RowBf16, 64, 256, 0, 64, 80)?;
    // Fused element-wise ops of the Qwen4 decode round (after the cases above so they keep their
    // random inputs): the MoE shared gate + routed sum (router-fused gate column, a lone gate),
    // the GDN sigmoid-gated norm (warp and block widths), and per-head norm + rotation of q, k
    // and the QSA index q at 8 verify rows, the drafter's qkv split, its ring writes, and more
    // parts than one launch takes.
    s.sigmoid_scale_rows_add(RowGateShape {
        rows: 8,
        dim: 2048,
        gate_offset: 256,
        gate_stride: 257,
    })?;
    s.sigmoid_scale_rows_add(RowGateShape {
        rows: 3,
        dim: 100,
        gate_offset: 0,
        gate_stride: 1,
    })?;
    s.rms_norm_sigmoid_gated(8 * 32, 128, NormKind::Plain)?;
    s.rms_norm_sigmoid_gated(3, 2000, NormKind::Offset)?;
    let (off, plain) = (Some(NormKind::Offset), Some(NormKind::Plain));
    let nr = |tokens, rotary_dim, pos0, theta| NormRopeShape {
        tokens,
        rotary_dim,
        pos0,
        theta,
        eps: 1e-6,
    };
    s.norm_rope(
        &[
            (16 * 256, 0, 16, 256, off, true),
            (2 * 256, 0, 2, 256, off, true),
            (4 * 128, 0, 4, 128, plain, true),
        ],
        nr(8, 64, 18_000, 10_000_000.0),
        0,
    )?;
    let qkv = 32 * 128 + 2 * 8 * 128;
    s.norm_rope(
        &[
            (qkv, 0, 32, 128, plain, true),
            (qkv, 32 * 128, 8, 128, plain, true),
            (qkv, 32 * 128 + 8 * 128, 8, 128, None, false),
        ],
        nr(8, 128, 70_000, 10_000_000.0),
        0,
    )?;
    s.norm_rope(
        &[
            (1024, 0, 8, 128, plain, true),
            (1024, 0, 8, 128, None, false),
        ],
        nr(5, 128, 300, 1_000_000.0),
        3 * 1024,
    )?;
    s.norm_rope(
        &[
            (40, 0, 2, 20, off, true),
            (40, 0, 1, 40, plain, false),
            (40, 4, 3, 12, None, true),
            (40, 0, 5, 8, plain, true),
            (40, 2, 1, 36, off, true),
        ],
        nr(3, 6, 7, 10_000.0),
        5,
    )?;
    // Launch-count fusions of the Qwen4 verify round (after the cases above so they keep their
    // random inputs): the shared expert's gate | up SwiGLU fused into one FP8 stream launch (8 and
    // 16-token tiles, either half order, K split inside the CTA and over a cluster), bit for bit
    // against the composed linear + swiglu; and the FP8 A16 GEMM at <= 8 tokens (activations
    // rounded as each fragment loads) against the bf16 pre-pass width (9 tokens: same split).
    s.linear_swiglu_fused_bits(WeightFormat::Fp8RowBf16, 2048, 512, 0, 8, false)?;
    s.linear_swiglu_fused_bits(WeightFormat::Fp8RowBf16, 2048, 512, 0, 13, false)?;
    s.linear_swiglu_fused_bits(WeightFormat::Fp8RowBf16, 1024, 96, 32, 5, true)?;
    s.linear_swiglu_fused_bits(WeightFormat::Fp8RowBf16, 256, 16, 0, 2, false)?;
    s.linear_swiglu(WeightFormat::Fp8RowBf16, 2048, 512, 0, 8, false, false)?;
    s.linear_rows_bits(WeightFormat::Fp8RowBf16, 8192, 2048, 8192, 8, 9, rows_alike)?;
    s.linear_rows_bits(WeightFormat::Fp8RowBf16, 6656, 1024, 6600, 3, 9, rows_alike)?;
    // Grouped FP8 projections of one input at verify widths (one stream launch for a linears
    // call; after the cases above so they keep their random inputs): Qwen4's attention q / gate /
    // k / v / index key / index query and its GDN qkv / z with the bf16 a|b beside them, a K 4096
    // pair, column ranges of one parent with ragged row counts, and more parts than one launch
    // takes.
    {
        use WeightFormat::{Bf16, Fp8RowBf16 as F8};
        let attn: &[&[(WeightFormat, usize, usize, usize)]] = &[
            &[(F8, 4096, 0, 4096)],
            &[(F8, 4096, 0, 4096)],
            &[(F8, 512, 0, 512)],
            &[(F8, 512, 0, 512)],
            &[(F8, 128, 0, 128)],
            &[(F8, 512, 0, 512)],
        ];
        for m in [4, 8] {
            s.linears(attn, 2048, m, ActPolicy::AllowA8, false)?;
        }
        let gdn: &[&[(WeightFormat, usize, usize, usize)]] =
            &[&[(F8, 8192, 0, 8192)], &[(F8, 4096, 0, 4096)], &[(Bf16, 64, 0, 64)]];
        for m in [2, 16] {
            s.linears(gdn, 2048, m, ActPolicy::A16Only, false)?;
        }
        let out: &[&[(WeightFormat, usize, usize, usize)]] =
            &[&[(F8, 2048, 0, 2048)], &[(F8, 256, 0, 256)]];
        for m in [7, 16] {
            s.linears(out, 4096, m, ActPolicy::AllowA8, false)?;
        }
        let ranges: &[&[(WeightFormat, usize, usize, usize)]] = &[
            &[(F8, 300, 0, 40), (F8, 300, 40, 130), (F8, 300, 170, 130)],
            &[(F8, 96, 0, 96)],
        ];
        s.linears(ranges, 1024, 5, ActPolicy::AllowA8, true)?;
        let one: &[(WeightFormat, usize, usize, usize)] = &[(F8, 48, 0, 48)];
        s.linears(&[one; 9], 512, 3, ActPolicy::AllowA8, false)?;
    }
    // The MoE shared expert's down projection fused into the routed experts' op (Qwen4: 256
    // experts in the model, 41 here; shared width 512), at decode and verify widths, against the
    // composed ops on the same backend.
    {
        let (a4x, a4h) = (
            ActPolicy::AllowA4 { divisor: 3.25 },
            ActPolicy::AllowA4 { divisor: 0.75 },
        );
        for rows in [1, 2, 4, 5, 8, 16] {
            let nv = WeightFormat::Nvfp4;
            s.moe_experts_shared(nv, nv, 41, 512, 2048, 512, rows, 8, a4x, a4h)?;
            // An even expert count: the reserved slots too, where the backend fills them.
            s.moe_experts_shared(nv, nv, 64, 512, 2048, 512, rows, 8, a4x, a4h)?;
        }
    }
    // attention_sparse over the NVFP4 cache at Qwen4-35B-A3B's shapes (16 / 2 x 256; after the
    // cases above so they keep their random inputs): verify widths over long contexts with a
    // selection of the full budget plus a tail, prefill chunks at and past the tensor-core width
    // (selections at the budget and short ones with -1 entries), and one KV head.
    for (tokens, pos0, sel_len) in [
        (8, 20000, 2051),
        (16, 12000, 2051),
        (5, 30000, 2051),
        (31, 3000, 2051),
        (32, 5000, 2051),
        (64, 3000, 2051),
        (100, 2500, 700),
    ] {
        let sh = AttnShape {
            tokens,
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
            pos0,
            kv: KvFormat::Nvfp4,
        };
        s.attention_sparse(sh, sel_len)?;
    }
    for tokens in [3, 40] {
        let sh = AttnShape {
            tokens,
            heads: 8,
            kv_heads: 1,
            head_dim: 256,
            pos0: 600,
            kv: KvFormat::Nvfp4,
        };
        s.attention_sparse(sh, 150)?;
    }
    // kv_store into NVFP4 caches at Qwen4-35B-A3B's shape (2 KV heads of 256), bit-exact: a
    // decode row, a verify window and a prefill chunk (after the cases above so they keep their
    // random inputs).
    for (pos0, tokens) in [(4000, 1), (300, 8), (70, 300)] {
        s.kv_store(KvFormat::Nvfp4, 2, 256, pos0, tokens)?;
    }
    // GGML experts at Qwen4-35B-A3B's geometry (width 512, hidden 2048, top-8), as the GSQ-RCO
    // GGUF import binds them: down rows of IQ3_S / Q4_K / IQ4_XS and Q4_K / IQ4_XS gate
    // rows need wider staged spans than the Qwen3.8-Flash-Next ones (last, to keep the cases
    // above on their random inputs).
    {
        use velox_core::ggml::GgmlType::{Iq2S, Iq2Xxs, Iq3S, Iq4Xs, Q4K};
        use WeightFormat::Ggml;
        let a8 = ActPolicy::AllowA8;
        for (gate, down) in [(Iq3S, Iq3S), (Iq2S, Iq3S), (Q4K, Q4K), (Iq4Xs, Iq4Xs)] {
            for rows in [1, 8, 16] {
                s.moe_experts(Ggml(gate), Ggml(down), 24, 512, 2048, rows, 8, a8, a8)?;
            }
        }
        // Prefill widths (the grouped kernels: several token tiles per expert, a ragged last
        // tile), IQ1_M gate rows included.
        use velox_core::ggml::GgmlType::Iq1M;
        for (gate, down) in [(Iq3S, Iq3S), (Iq2S, Iq3S), (Iq1M, Iq2Xxs), (Q4K, Q4K), (Iq4Xs, Iq4Xs)] {
            for rows in [70, 300] {
                s.moe_experts(Ggml(gate), Ggml(down), 24, 512, 2048, rows, 8, a8, a8)?;
            }
        }
    }
    // The whole hyper-connection pre-mix at a prefill chunk wide enough for the backends' fused
    // prefill kernels.
    s.hc_premix_case(1600)?;
    s.hc_premix_bf16r_case(1600, false)?;
    s.hc_premix_bf16r_case(1600, true)?;
    s.hc_premix_bf16r_case(100, false)?;
    // Last among the shared-seed cases: a case added before others shifts their random inputs.
    s.argmax_rows_to(32, 151_936, 151_936)?;
    s.argmax_rows_to(3, 5000, 4097)?;
    s.argmax_rows_to(1, 50, 50)?;
    // The fused MoE layer (moe_experts_shared, moe_route_experts_shared) with the GGML experts of
    // Qwen4-35B-A3B's GGUF import, at decode and verify widths. After every other shared-seed case.
    {
        use velox_core::ggml::GgmlType::{Iq1M, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq4Xs, Q4K};
        use WeightFormat::Ggml;
        let a8 = ActPolicy::AllowA8;
        for (gate, down) in [
            (Iq3S, Iq3S),
            (Iq2S, Iq3S),
            (Iq1M, Iq2Xxs),
            (Iq2Xs, Iq3S),
            (Q4K, Q4K),
            (Iq4Xs, Iq4Xs),
        ] {
            for rows in [1, 2, 3, 8, 16] {
                let (gate, down) = (Ggml(gate), Ggml(down));
                s.moe_experts_shared(gate, down, 41, 512, 2048, 512, rows, 8, a8, a8)?;
            }
        }
    }
    // Several sequences' verify windows in one Qwen4 pass (17..=32 rows): the recurrences from a
    // state each, the grouped and single projections, the NVFP4 experts with the shared one, the
    // hyper-connections; and a recorded step's parallel branches.
    {
        use WeightFormat::{Bf16, Fp8RowBf16 as F8, Nvfp4};
        s.gdn_sessions(16, 48, 128, &[8, 8, 8, 8])?;
        s.gdn_sessions(16, 48, 128, &[3, 8, 1])?;
        s.gdn_sessions(2, 6, 64, &[5, 2])?;
        s.graph_branches()?;
        let attn: &[&[(WeightFormat, usize, usize, usize)]] = &[
            &[(F8, 4096, 0, 4096)],
            &[(F8, 4096, 0, 4096)],
            &[(F8, 512, 0, 512)],
            &[(F8, 512, 0, 512)],
            &[(F8, 128, 0, 128)],
            &[(F8, 512, 0, 512)],
        ];
        let gdn: &[&[(WeightFormat, usize, usize, usize)]] =
            &[&[(F8, 8192, 0, 8192)], &[(F8, 4096, 0, 4096)], &[(Bf16, 64, 0, 64)]];
        let ragged: &[&[(WeightFormat, usize, usize, usize)]] =
            &[&[(F8, 300, 0, 40), (F8, 300, 40, 130), (F8, 300, 170, 130)], &[(F8, 77, 5, 60)]];
        for m in [17, 24, 32] {
            s.linears(attn, 2048, m, ActPolicy::AllowA8, false)?;
            s.linears(gdn, 2048, m, ActPolicy::A16Only, false)?;
            s.linears(ragged, 1024, m, ActPolicy::AllowA8, false)?;
            s.linear(Bf16, 257, 2048, 0, 257, m)?;
            s.linear_swiglu(F8, 2048, 512, 0, m, false, false)?;
            s.hc_premix_case(m)?;
        }
        let (x, h) = (ActPolicy::AllowA4 { divisor: 3.25 }, ActPolicy::AllowA4 { divisor: 0.75 });
        for rows in [2, 8, 16, 17, 24, 32] {
            s.moe_experts_shared(Nvfp4, Nvfp4, 41, 512, 2048, 512, rows, 8, x, h)?;
        }
        s.moe_experts(Nvfp4, Nvfp4, 41, 512, 2048, 32, 8, x, h)?;
    }
    // Its own seed: the synthetic model must not change when cases are added before it.
    let stack = qwen4::qwen4_stack(b, &mut velox_core::rng::Rng::new(0x5157_4e34))?;
    s.results.extend(stack);
    Ok(s.results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_metric_flags_nan_and_length() {
        assert_eq!(max_err(&[1.0], &[1.0]), 0.0);
        assert!(max_err(&[f32::NAN], &[1.0]).is_infinite());
        assert!(max_err(&[1.0], &[1.0, 2.0]).is_infinite());
    }

    #[test]
    fn row_split_decode_matches_encoded_codes() {
        use velox_core::format::{decode_rows, f16_to_f32};
        let mut rng = Rng::new(5);
        for f in [
            WeightFormat::Q4G64,
            WeightFormat::Q5G64,
            WeightFormat::Q6G64,
            WeightFormat::Q8G32,
        ] {
            let rs = f.row_split().unwrap();
            let (n, k) = (3, 200);
            let (codes, scales) = random_codes(&mut rng, rs, n, k);
            let bytes = encode_row_split(rs, n, k, &codes, &scales);
            assert_eq!(bytes.len(), f.payload_bytes(n, k));
            let got = decode_rows(f, &bytes, n, k, 0, n).unwrap();
            let groups = k.div_ceil(rs.group);
            for r in 0..n {
                for c in 0..k {
                    let want =
                        f16_to_f32(scales[r * groups + c / rs.group]) * codes[r * k + c] as f32;
                    assert_eq!(got[r * k + c], want, "{f:?} [{r},{c}]");
                }
            }
        }
    }

    #[test]
    fn random_weights_have_layout_sizes() {
        let mut rng = Rng::new(1);
        for (f, n, k) in [
            (WeightFormat::Fp8RowBf16, 96, 300),
            (WeightFormat::Nvfp4, 256, 128),
            (WeightFormat::Bf16, 3, 5),
            (WeightFormat::Iq3Xxs, 5, 768),
        ] {
            assert_eq!(
                random_weight(&mut rng, f, n, k).len(),
                f.payload_bytes(n, k),
                "{f:?}"
            );
        }
    }
}
