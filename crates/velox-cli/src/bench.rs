//! Synthetic decoder-stack benchmark. Weights are random f32 at the chosen model's shapes, so it
//! measures kernels and scheduling, not model quality. Decode is reported as achieved weight
//! bandwidth because single-token decode is bandwidth-bound.

use std::time::Instant;

use velox_core::model::{HostLayer, Stack};
use velox_core::rng::Rng;
use velox_core::{Backend, ModelSpec, Result};

pub struct Config {
    pub model: ModelSpec,
    pub layers: usize,
    pub context: usize,
    pub prefill: usize,
    pub iters: usize,
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

pub fn run<B: Backend>(b: &B, c: &Config) -> Result<()> {
    let spec = &c.model;
    let host: Vec<HostLayer> = (0..c.layers)
        .map(|i| HostLayer::random(spec, i as u64))
        .collect();
    let weight_bytes: usize = host.iter().map(HostLayer::bytes).sum();
    let max_seq = c.context + c.prefill + 1;
    let mut stack = Stack::new(b, spec, &host, max_seq, c.prefill.max(1))?;
    drop(host);

    let mut rng = Rng::new(1);
    let mut x = b.upload(&rng.vec(c.prefill.max(1) * spec.hidden, 1.0))?;
    // Fill the cache up to `context` in prefill-sized chunks.
    let mut pos = 0;
    while pos < c.context {
        let t = c.prefill.min(c.context - pos);
        stack.forward(b, &mut x, t, pos)?;
        pos += t;
    }
    b.synchronize()?;

    let mut time = |tokens: usize| -> Result<f64> {
        for _ in 0..3 {
            stack.forward(b, &mut x, tokens, c.context)?;
        }
        b.synchronize()?;
        let mut samples = Vec::with_capacity(c.iters);
        for _ in 0..c.iters.max(1) {
            let t0 = Instant::now();
            stack.forward(b, &mut x, tokens, c.context)?;
            b.synchronize()?;
            samples.push(t0.elapsed().as_secs_f64());
        }
        Ok(median(samples))
    };

    let decode = time(1)?;
    let prefill = if c.prefill > 0 {
        Some(time(c.prefill)?)
    } else {
        None
    };

    println!("backend   {}", b.describe());
    println!(
        "model     {} shapes, {} of {} layers, f32 weights {:.2} GiB, context {}",
        spec.name,
        c.layers,
        spec.layers,
        weight_bytes as f64 / (1u64 << 30) as f64,
        c.context
    );
    let gbs = weight_bytes as f64 / decode / 1e9;
    let peak = b.profile().map(|p| {
        format!(
            " ({:.0}% of {} GB/s peak)",
            100.0 * gbs / f64::from(p.mem_bandwidth_gbs),
            p.mem_bandwidth_gbs
        )
    });
    println!(
        "decode    {:.3} ms/token for {} layers = {:.3} ms/layer, weights at {:.0} GB/s{}",
        decode * 1e3,
        c.layers,
        decode * 1e3 / c.layers as f64,
        gbs,
        peak.unwrap_or_default()
    );
    if let Some(p) = prefill {
        println!(
            "prefill   {} tokens in {:.3} ms = {:.0} tokens/s",
            c.prefill,
            p * 1e3,
            c.prefill as f64 / p
        );
    }
    Ok(())
}

/// `velox bench-linear`: one `linear` at a real model shape with random weights in a stored
/// format, timed per token count. Reports achieved weight bandwidth and tensor throughput.
pub struct LinearConfig {
    pub format: velox_core::WeightFormat,
    pub n: usize,
    pub k: usize,
    pub ms: Vec<usize>,
    pub act: velox_core::ActPolicy,
    pub iters: usize,
}

pub fn run_linear<B: Backend>(b: &B, c: &LinearConfig) -> Result<()> {
    let mut rng = velox_core::rng::Rng::new(11);
    let bytes = velox_conformance::random_weight(&mut rng, c.format, c.n, c.k);
    // Rotate through enough copies to exceed the L2 cache: a model never finds its weights there.
    let copies = (384_000_000 / bytes.len().max(1)).clamp(1, 64);
    let wds = (0..copies)
        .map(|_| b.upload_bytes(&bytes))
        .collect::<Result<Vec<_>>>()?;
    let views: Vec<_> = wds
        .iter()
        .map(|wd| velox_core::WeightView::full(wd, c.format, c.n, c.k).with_act(c.act))
        .collect();
    let view = &views[0];
    println!(
        "linear {} [{}, {}]  {:.1} MB  on {}",
        c.format.name(),
        c.n,
        c.k,
        bytes.len() as f64 / 1e6,
        b.describe()
    );
    for &m in &c.ms {
        let x = b.upload(&rng.vec(m * c.k, 1.0))?;
        let mut y = b.alloc(m * c.n)?;
        for v in &views {
            b.linear(&x, v, &mut y, m)?;
        }
        b.synchronize()?;
        // Back-to-back batches over all copies, so host launch and sync latency amortize.
        let rounds = c.iters.div_ceil(copies).max(5);
        let mut samples = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let t0 = Instant::now();
            for v in &views {
                b.linear(&x, v, &mut y, m)?;
            }
            b.synchronize()?;
            samples.push(t0.elapsed().as_secs_f64() / copies as f64);
        }
        let t = median(samples);
        // FNV-1a of the output bits: equal hashes across builds or kernel switches = bit-identical.
        let mut out = vec![0.0f32; m * c.n];
        b.download(&y, &mut out)?;
        let hash = out
            .iter()
            .fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3));
        println!(
            "  m={m:<5} {:>9.1} us  {:>7.0} GB/s weights  {:>7.1} TFLOPS  act {:?}  y {hash:016x}",
            t * 1e6,
            bytes.len() as f64 / t / 1e9,
            2.0 * (m * c.n * c.k) as f64 / t / 1e12,
            b.linear_act(view, m)
        );
        // The same projection as two whole destinations of one `linears` call (backends share
        // the activation quantization between them): each output's hash must equal `y`'s.
        let second = &views[1 % views.len()];
        let (mut y1, mut y2, mut scratch) = (b.alloc(m * c.n)?, b.alloc(m * c.n)?, b.alloc(1)?);
        let run = |y1: &mut B::Buffer, y2: &mut B::Buffer, scratch: &mut B::Buffer| -> Result<()> {
            let (p1, p2) = (
                [velox_core::LinearPart { w: view.clone(), col: 0 }],
                [velox_core::LinearPart { w: second.clone(), col: 0 }],
            );
            b.linears(
                &x,
                None,
                None,
                &mut [
                    velox_core::LinearDst { y: y1, ld: c.n, parts: &p1 },
                    velox_core::LinearDst { y: y2, ld: c.n, parts: &p2 },
                ],
                scratch,
                m,
            )
        };
        run(&mut y1, &mut y2, &mut scratch)?;
        b.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..rounds {
            run(&mut y1, &mut y2, &mut scratch)?;
        }
        b.synchronize()?;
        let pair = t0.elapsed().as_secs_f64() / rounds as f64;
        let hashes = [&y1, &y2]
            .iter()
            .map(|y| -> Result<u64> {
                b.download(y, &mut out)?;
                Ok(out
                    .iter()
                    .fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3)))
            })
            .collect::<Result<Vec<_>>>()?;
        println!(
            "           linears x2 {:>9.1} us (2 x linear {:>9.1} us)  y {:016x} {:016x}",
            pair * 1e6,
            2.0 * t * 1e6,
            hashes[0],
            hashes[1]
        );
    }
    Ok(())
}

/// `velox bench-moe`: `moe_experts` over one layer's bank of random experts in system RAM, half of
/// them copied into device slots, with each row's experts drawn so that a fraction `resident` of
/// them has a slot: separates the device-memory and the mapped system-RAM cost.
pub struct MoeConfig {
    pub gate: velox_core::WeightFormat,
    pub down: velox_core::WeightFormat,
    pub experts: usize,
    pub width: usize,
    pub hidden: usize,
    pub k: usize,
    pub rows: Vec<usize>,
    pub resident: Vec<f64>,
    pub iters: usize,
    /// Verify-window routing: each row picks k distinct experts from a pool of this many
    /// (0: every row independent).
    pub pool: usize,
    /// Both activations as NVFP4 (NVFP4 experts), as a model with static divisors runs them.
    pub a4: bool,
    /// Time `moe_route_experts_shared` (routing, selection counts and an FP8 [hidden, 512] shared
    /// expert's down in the op) on logits that select the same experts, instead of `moe_experts`.
    pub shared: bool,
}

pub fn run_moe<B: Backend>(b: &B, c: &MoeConfig) -> Result<()> {
    use velox_core::{ActPolicy, ExpertBank, ExpertMatrix};
    let mut rng = Rng::new(13);
    // TEMP: NVFP4 records place each matrix at a 256-byte offset (Qwen3.6-35B-A3B layout).
    let al = |n: usize| {
        if c.gate == velox_core::WeightFormat::Nvfp4 {
            n.div_ceil(256) * 256
        } else {
            n
        }
    };
    let gb = al(c.gate.payload_bytes(c.width, c.hidden));
    let db = c.down.payload_bytes(c.hidden, c.width);
    let record_bytes = (2 * gb + db).div_ceil(256) * 256;
    let one = {
        let mut r = vec![0u8; record_bytes];
        let gp = c.gate.payload_bytes(c.width, c.hidden);
        r[..gp].copy_from_slice(&velox_conformance::random_weight(
            &mut rng, c.gate, c.width, c.hidden,
        ));
        r[gb..gb + gp].copy_from_slice(&velox_conformance::random_weight(
            &mut rng, c.gate, c.width, c.hidden,
        ));
        r[2 * gb..2 * gb + db].copy_from_slice(&velox_conformance::random_weight(
            &mut rng, c.down, c.hidden, c.width,
        ));
        r
    };
    // Every expert holds the same values (only placement is timed); the first half has slots.
    let records = b.upload_bytes_host(&one.repeat(c.experts))?;
    let half = c.experts / 2;
    let slots = b.upload_bytes(&one.repeat(half))?;
    let map: Vec<f32> = (0..c.experts)
        .map(|e| f32::from_bits(if e < half { e as u32 } else { u32::MAX }))
        .collect();
    let map = b.upload(&map)?;
    let m = |format, offset, rows, k| ExpertMatrix {
        format,
        offset,
        rows,
        k,
    };
    let act = if c.a4 { ActPolicy::AllowA4 { divisor: 1.0 } } else { ActPolicy::AllowA8 };
    let bank = ExpertBank {
        records: &records,
        held: c.experts,
        slots: &slots,
        map: &map,
        experts: c.experts,
        slot_count: half,
        slot_bytes: record_bytes,
        record_bytes,
        gate: m(c.gate, 0, c.width, c.hidden),
        up: m(c.gate, gb, c.width, c.hidden),
        down: m(c.down, 2 * gb, c.hidden, c.width),
        act,
        down_act: act,
    };
    println!(
        "moe_experts {}/{} {} experts [{}, {}] k={}  {:.2} MB per expert  on {}",
        c.gate.name(),
        c.down.name(),
        c.experts,
        c.width,
        c.hidden,
        c.k,
        record_bytes as f64 / 1e6,
        b.describe()
    );
    for &rows in &c.rows {
        for &frac in &c.resident {
            let sets = 32;
            let on = (c.k as f64 * frac).round() as usize;
            let mut idsets = Vec::with_capacity(sets);
            let mut uniq_total = 0usize;
            for _ in 0..sets {
                let mut ids = Vec::with_capacity(rows * c.k);
                if c.pool >= c.k {
                    // A pool of experts, round(frac * pool) of them resident, rows choose from it.
                    let pon = (c.pool as f64 * frac).round() as usize;
                    let mut pool = Vec::with_capacity(c.pool);
                    while pool.len() < c.pool {
                        let e = if pool.len() < pon {
                            rng.next_u64() as usize % half
                        } else {
                            half + rng.next_u64() as usize % (c.experts - half)
                        };
                        if !pool.contains(&e) {
                            pool.push(e);
                        }
                    }
                    for _ in 0..rows {
                        let mut row: Vec<usize> = Vec::with_capacity(c.k);
                        while row.len() < c.k {
                            let e = pool[rng.next_u64() as usize % c.pool];
                            if !row.contains(&e) {
                                row.push(e);
                            }
                        }
                        ids.extend(row.iter().map(|&e| f32::from_bits(e as u32)));
                    }
                }
                let mut u: Vec<u32> = ids.iter().map(|v: &f32| v.to_bits()).collect();
                u.sort_unstable();
                u.dedup();
                uniq_total += if c.pool >= c.k { u.len() } else { 0 };
                for _ in 0..if c.pool >= c.k { 0 } else { rows } {
                    let (mut a, mut z) = (
                        rng.next_u64() as usize % half,
                        rng.next_u64() as usize % half,
                    );
                    for j in 0..c.k {
                        let e = if j < on {
                            a = (a + 7) % half;
                            a
                        } else {
                            z = (z + 7) % half;
                            half + z
                        };
                        ids.push(f32::from_bits(e as u32));
                    }
                }
                if c.pool < c.k {
                    let mut u: Vec<u32> = ids.iter().map(|v: &f32| v.to_bits()).collect();
                    u.sort_unstable();
                    u.dedup();
                    uniq_total += u.len();
                }
                idsets.push(b.upload(&ids)?);
            }
            let uniq = uniq_total as f64 / sets as f64;
            let w = b.upload(&vec![1.0 / c.k as f32; rows * c.k])?;
            let x = b.upload(&rng.vec(rows * c.hidden, 1.0))?;
            let mut y = b.alloc(rows * c.hidden)?;
            let mut scratch = b.alloc(b.moe_scratch_len(&bank, rows, c.k))?;
            if c.shared {
                let row_len = c.experts + 1;
                let mut logits = Vec::with_capacity(sets);
                for ids in &idsets {
                    let mut v = vec![0f32; rows * c.k];
                    b.download(ids, &mut v)?;
                    let mut l = rng.vec(rows * row_len, 1.0);
                    for (i, id) in v.iter().enumerate() {
                        l[i / c.k * row_len + id.to_bits() as usize] += 100.0;
                    }
                    logits.push(b.upload(&l)?);
                }
                let fp8 = velox_core::WeightFormat::Fp8RowBf16;
                let down = b.upload_bytes(&velox_conformance::random_weight(&mut rng, fp8, c.hidden, 512))?;
                let down = velox_core::WeightView::full(&down, fp8, c.hidden, 512).with_act(ActPolicy::AllowA8);
                let mid = b.upload(&rng.vec(rows * 512, 1.0))?;
                let (mut ids, mut wts) = (b.alloc(rows * c.k)?, b.alloc(rows * c.k)?);
                let mut counts = b.upload(&vec![0f32; c.experts])?;
                let route = velox_core::MoeRouteShape { rows, row_len, experts: c.experts, k: c.k };
                let mut run = || -> Result<f64> {
                    let t0 = Instant::now();
                    for l in &logits {
                        let sd = velox_core::backend::MoeSharedDown {
                            mid: &mid,
                            down,
                            gate: l,
                            shape: velox_core::RowGateShape {
                                rows,
                                dim: c.hidden,
                                gate_offset: c.experts,
                                gate_stride: row_len,
                            },
                        };
                        b.moe_route_experts_shared(
                            &x, l, &mut ids, &mut wts, &bank, &sd, &mut y, &mut scratch, route, Some(&mut counts),
                        )?;
                    }
                    b.synchronize()?;
                    Ok(t0.elapsed().as_secs_f64() / sets as f64 * 1e6)
                };
                run()?;
                let samples = (0..c.iters.div_ceil(sets).max(3)).map(|_| run()).collect::<Result<Vec<_>>>()?;
                println!(
                    "  rows={rows:<3} moe_route_experts_shared {:>8.1} us  {:>5.1} unique experts",
                    median(samples),
                    uniq
                );
                continue;
            }
            for ids in &idsets {
                b.moe_experts(&x, ids, &w, &bank, &mut y, &mut scratch, rows, c.k)?;
            }
            b.synchronize()?;
            let mut samples = Vec::new();
            for _ in 0..c.iters.div_ceil(sets).max(3) {
                let t0 = Instant::now();
                for ids in &idsets {
                    b.moe_experts(&x, ids, &w, &bank, &mut y, &mut scratch, rows, c.k)?;
                }
                b.synchronize()?;
                samples.push(t0.elapsed().as_secs_f64() / sets as f64);
            }
            let t = median(samples);
            let moved = (rows * c.k) as f64 * record_bytes as f64;
            let host = (rows * (c.k - on)) as f64 * record_bytes as f64;
            println!(
                "  rows={rows:<3} resident {:>3.0}%  {:>8.1} us  {:>6.1} GB/s all  {:>5.1} unique experts {:>6.1} GB/s unique  {:>5.1} GB/s system RAM part  act {:?}",
                100.0 * frac,
                t * 1e6,
                moved / t / 1e9,
                uniq,
                uniq * record_bytes as f64 / t / 1e9,
                host / t / 1e9,
                b.moe_experts_act(&bank, rows)
            );
        }
    }
    Ok(())
}

/// `velox bench-gdn`: one `gated_delta_net` call at a model head geometry with random inputs,
/// timed per token count (decode/verify sizes and prefill chunks).
pub struct GdnConfig {
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub tokens: Vec<usize>,
    pub iters: usize,
    /// Non-zero: time `gated_delta_net_windows` (System One scoring windows of `tokens` rows,
    /// this many, all from one state) and `conv1d_silu_windows` before it, instead.
    pub windows: usize,
}

pub fn run_gdn<B: Backend>(b: &B, c: &GdnConfig) -> Result<()> {
    if c.windows > 0 {
        return run_gdn_windows(b, c);
    }
    let mut rng = Rng::new(13);
    let a_log = b.upload(&rng.vec(c.v_heads, 1.0))?;
    let dt_bias = b.upload(&rng.vec(c.v_heads, 1.0))?;
    let mut state = b.upload(&rng.vec(c.v_heads * c.v_dim * c.k_dim, 0.1))?;
    println!(
        "gated_delta_net heads {}/{} d {}/{}  on {}",
        c.k_heads,
        c.v_heads,
        c.k_dim,
        c.v_dim,
        b.describe()
    );
    for &tokens in &c.tokens {
        let s = velox_core::GdnShape {
            tokens,
            k_heads: c.k_heads,
            v_heads: c.v_heads,
            k_dim: c.k_dim,
            v_dim: c.v_dim,
            row0: 0,
        };
        let qkv = b.upload(&rng.vec(tokens * s.qkv_width(), 1.0))?;
        let ab = b.upload(&rng.vec(tokens * 2 * c.v_heads, 2.0))?;
        let mut out = b.alloc(tokens * c.v_heads * c.v_dim)?;
        for _ in 0..3 {
            b.gated_delta_net(&qkv, &ab, &a_log, &dt_bias, &mut state, &mut out, s)?;
        }
        b.synchronize()?;
        let mut samples = Vec::with_capacity(c.iters);
        for _ in 0..c.iters {
            let t0 = Instant::now();
            b.gated_delta_net(&qkv, &ab, &a_log, &dt_bias, &mut state, &mut out, s)?;
            b.synchronize()?;
            samples.push(t0.elapsed().as_secs_f64());
        }
        let best = samples.iter().copied().fold(f64::INFINITY, f64::min);
        let t = median(samples);
        // FNV-1a of one call's output from a fixed state: equal across kernel variants = bit-identical.
        let mut fixed = b.upload(&Rng::new(29).vec(c.v_heads * c.v_dim * c.k_dim, 0.1))?;
        b.gated_delta_net(&qkv, &ab, &a_log, &dt_bias, &mut fixed, &mut out, s)?;
        let mut o = vec![0.0f32; tokens * c.v_heads * c.v_dim];
        b.download(&out, &mut o)?;
        let hash = o
            .iter()
            .fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3));
        println!(
            "  tokens={tokens:<5} {:>9.1} us (min {:>9.1})  {:>8.3} us/token  out {hash:016x}",
            t * 1e6,
            best * 1e6,
            t * 1e6 / tokens as f64
        );
        gdn_conv_check(b, c, &mut rng, &a_log, &dt_bias, tokens)?;
    }
    Ok(())
}

/// conv1d_silu then gated_delta_net against the one `conv1d_silu_gated_delta_net` call, on rows
/// 16 .. 16 + tokens of a longer buffer (row0 offsets, conv state from the earlier rows): outputs
/// and both states compared bit for bit, then both timed.
fn gdn_conv_check<B: Backend>(
    b: &B,
    c: &GdnConfig,
    rng: &mut Rng,
    a_log: &B::Buffer,
    dt_bias: &B::Buffer,
    tokens: usize,
) -> Result<()> {
    const ROW0: usize = 16;
    let rows = ROW0 + tokens;
    let gs = velox_core::GdnShape {
        tokens,
        k_heads: c.k_heads,
        v_heads: c.v_heads,
        k_dim: c.k_dim,
        v_dim: c.v_dim,
        row0: ROW0,
    };
    let ch = gs.qkv_width();
    let cs = velox_core::ConvShape {
        tokens,
        channels: ch,
        width: 4,
        row0: ROW0,
    };
    let x = b.upload(&rng.vec(rows * ch, 1.0))?;
    let ab = b.upload(&rng.vec(rows * 2 * c.v_heads, 2.0))?;
    let conv_w = b.upload(&rng.vec(ch * 4, 0.5))?;
    let (cs0, ss0) = (rng.vec(ch * 3, 0.5), rng.vec(c.v_heads * c.v_dim * c.k_dim, 0.1));
    let out_len = rows * c.v_heads * c.v_dim;
    let (mut ca, mut cb) = (b.upload(&cs0)?, b.upload(&cs0)?);
    let (mut sa, mut sb) = (b.upload(&ss0)?, b.upload(&ss0)?);
    let (mut xa, mut xb) = (b.alloc(rows * ch)?, b.alloc(rows * ch)?);
    let (mut oa, mut ob) = (b.alloc(out_len)?, b.alloc(out_len)?);
    b.conv1d_silu(&x, &conv_w, &mut ca, &mut xa, cs)?;
    b.gated_delta_net(&xa, &ab, a_log, dt_bias, &mut sa, &mut oa, gs)?;
    b.conv1d_silu_gated_delta_net(&x, &conv_w, &mut cb, &mut xb, &ab, a_log, dt_bias, &mut sb, &mut ob, cs, gs)?;
    let get = |x: &B::Buffer, n: usize| -> Result<Vec<f32>> {
        let mut v = vec![0.0; n];
        b.download(x, &mut v)?;
        Ok(v)
    };
    let same = |a: &[f32], o: &[f32]| a.iter().zip(o).filter(|(p, q)| p.to_bits() == q.to_bits()).count();
    let skip = ROW0 * c.v_heads * c.v_dim;
    let (o1, o2) = (get(&oa, out_len)?, get(&ob, out_len)?);
    let (s1, s2) = (get(&sa, ss0.len())?, get(&sb, ss0.len())?);
    let (c1, c2) = (get(&ca, cs0.len())?, get(&cb, cs0.len())?);
    println!(
        "    conv+gdn check: out {}/{} state {}/{} conv state {}/{} bit-identical",
        same(&o1[skip..], &o2[skip..]),
        out_len - skip,
        same(&s1, &s2),
        s1.len(),
        same(&c1, &c2),
        c1.len()
    );
    let (two, two_min) = time_op(b, c.iters, || {
        b.conv1d_silu(&x, &conv_w, &mut ca, &mut xa, cs)?;
        b.gated_delta_net(&xa, &ab, a_log, dt_bias, &mut sa, &mut oa, gs)
    })?;
    let (one, one_min) = time_op(b, c.iters, || {
        b.conv1d_silu_gated_delta_net(&x, &conv_w, &mut cb, &mut xb, &ab, a_log, dt_bias, &mut sb, &mut ob, cs, gs)
    })?;
    println!(
        "    conv + gdn {:>9.1} us (min {:>9.1}), fused {:>9.1} us (min {:>9.1})",
        two * 1e6,
        two_min * 1e6,
        one * 1e6,
        one_min * 1e6
    );
    Ok(())
}

/// Median and best seconds of `iters` synchronized runs of `f` (after 3 warm-ups).
fn time_op<B: Backend>(b: &B, iters: usize, mut f: impl FnMut() -> Result<()>) -> Result<(f64, f64)> {
    for _ in 0..3 {
        f()?;
    }
    b.synchronize()?;
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f()?;
        b.synchronize()?;
        samples.push(t0.elapsed().as_secs_f64());
    }
    let best = samples.iter().copied().fold(f64::INFINITY, f64::min);
    Ok((median(samples), best))
}

/// One layer's recurrent ops of a System One scoring pass: `windows` windows of each token count,
/// against the same rows prefilled as one sequence (what a prefill pass costs per row).
fn run_gdn_windows<B: Backend>(b: &B, c: &GdnConfig) -> Result<()> {
    let mut rng = Rng::new(13);
    let a_log = b.upload(&rng.vec(c.v_heads, 1.0))?;
    let dt_bias = b.upload(&rng.vec(c.v_heads, 1.0))?;
    let state_in = b.upload(&rng.vec(c.v_heads * c.v_dim * c.k_dim, 0.1))?;
    let mut state = b.upload(&rng.vec(c.v_heads * c.v_dim * c.k_dim, 0.1))?;
    println!(
        "gated_delta_net_windows x{} heads {}/{} d {}/{}  on {}",
        c.windows,
        c.k_heads,
        c.v_heads,
        c.k_dim,
        c.v_dim,
        b.describe()
    );
    for &tokens in &c.tokens {
        let s = velox_core::GdnShape {
            tokens,
            k_heads: c.k_heads,
            v_heads: c.v_heads,
            k_dim: c.k_dim,
            v_dim: c.v_dim,
            row0: 0,
        };
        let rows = tokens * c.windows;
        let channels = s.qkv_width();
        let qkv = b.upload(&rng.vec(rows * channels, 1.0))?;
        let ab = b.upload(&rng.vec(rows * 2 * c.v_heads, 2.0))?;
        let conv_w = b.upload(&rng.vec(channels * 4, 0.5))?;
        let conv_in = b.upload(&rng.vec(channels * 3, 0.5))?;
        let mut conv_out = b.alloc(rows * channels)?;
        let mut out = b.alloc(rows * c.v_heads * c.v_dim)?;
        let conv = velox_core::ConvShape {
            tokens,
            channels,
            width: 4,
            row0: 0,
        };
        let (cw, _) = time_op(b, c.iters, || {
            b.conv1d_silu_windows(&qkv, &conv_w, &conv_in, &mut conv_out, conv, c.windows)
        })?;
        let (gw, gw_min) = time_op(b, c.iters, || {
            b.gated_delta_net_windows(&qkv, &ab, &a_log, &dt_bias, &state_in, &mut out, s, c.windows)
        })?;
        let whole = velox_core::GdnShape { tokens: rows, ..s };
        let (gp, _) = time_op(b, c.iters, || {
            b.gated_delta_net(&qkv, &ab, &a_log, &dt_bias, &mut state, &mut out, whole)
        })?;
        println!(
            "  tokens={tokens:<4} rows={rows:<6} gdn windows {:>9.1} us (min {:>9.1})  conv windows {:>8.1} us  | \
             one {rows}-row prefill gdn {:>8.1} us",
            gw * 1e6,
            gw_min * 1e6,
            cw * 1e6,
            gp * 1e6
        );
    }
    Ok(())
}

pub struct AttnConfig {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub pos0: usize,
    pub tokens: Vec<usize>,
    pub formats: Vec<velox_core::KvFormat>,
    pub iters: usize,
    /// Non-zero: time `attention_windows` (scoring windows of this many rows over a `pos0`
    /// prefix, f32 keys and values) instead.
    pub window: usize,
}

/// Times `attention` over a random cache of `pos0 + tokens` positions in each KV format, and
/// reports the K/V bytes read per call as achieved bandwidth.
pub fn run_attn<B: Backend>(b: &B, c: &AttnConfig) -> Result<()> {
    use velox_core::kv::encode_cache;
    let mut rng = Rng::new(17);
    let d = c.head_dim;
    if c.window > 0 {
        println!(
            "attention_windows heads {}/{} d {} prefix {} window {}  on {}",
            c.heads,
            c.kv_heads,
            d,
            c.pos0,
            c.window,
            b.describe()
        );
        for &tokens in &c.tokens {
            let tokens = tokens.div_ceil(c.window) * c.window;
            let rows = (c.pos0 + tokens) * c.kv_heads * d;
            let (k, v) = (
                b.upload(&rng.vec(rows, 2.0))?,
                b.upload(&rng.vec(rows, 1.0))?,
            );
            let q = b.upload(&rng.vec(tokens * c.heads * d, 2.0))?;
            let mut out = b.alloc(tokens * c.heads * d)?;
            let s = velox_core::AttnShape {
                tokens,
                heads: c.heads,
                kv_heads: c.kv_heads,
                head_dim: d,
                pos0: c.pos0,
                kv: velox_core::KvFormat::F32,
            };
            for _ in 0..3 {
                b.attention_windows(&q, &k, &v, &mut out, s, c.window)?;
            }
            b.synchronize()?;
            let mut samples = Vec::with_capacity(c.iters);
            for _ in 0..c.iters {
                let t0 = Instant::now();
                b.attention_windows(&q, &k, &v, &mut out, s, c.window)?;
                b.synchronize()?;
                samples.push(t0.elapsed().as_secs_f64());
            }
            let best = samples.iter().copied().fold(f64::INFINITY, f64::min);
            let t = median(samples);
            // Query-key pairs: every row sees the prefix and its window's rows up to itself.
            let pairs =
                (tokens * c.pos0 + tokens / c.window * c.window * (c.window + 1) / 2) * c.heads;
            println!(
                "  {:>4} windows ({tokens} rows) {:>8.1} us (min {:>8.1})  {:>6.1} TFLOP/s",
                tokens / c.window,
                t * 1e6,
                best * 1e6,
                4.0 * (pairs * d) as f64 / t / 1e12
            );
        }
        return Ok(());
    }
    println!(
        "attention heads {}/{} d {} pos0 {}  on {}",
        c.heads,
        c.kv_heads,
        d,
        c.pos0,
        b.describe()
    );
    let max_t = c.tokens.iter().copied().max().unwrap_or(1);
    let rows = (c.pos0 + max_t) * c.kv_heads;
    let k = rng.vec(rows * d, 2.0);
    let v = rng.vec(rows * d, 1.0);
    for &fmt in &c.formats {
        let kc = b.upload_bytes(&encode_cache(fmt, &k, d, false))?;
        let vc = b.upload_bytes(&encode_cache(fmt, &v, d, true))?;
        for &tokens in &c.tokens {
            let s = velox_core::AttnShape {
                tokens,
                heads: c.heads,
                kv_heads: c.kv_heads,
                head_dim: d,
                pos0: c.pos0,
                kv: fmt,
            };
            let q = b.upload(&rng.vec(tokens * c.heads * d, 2.0))?;
            let mut out = b.alloc(tokens * c.heads * d)?;
            for _ in 0..3 {
                b.attention(&q, &kc, &vc, &mut out, s)?;
            }
            b.synchronize()?;
            let mut samples = Vec::with_capacity(c.iters);
            for _ in 0..c.iters {
                let t0 = Instant::now();
                b.attention(&q, &kc, &vc, &mut out, s)?;
                b.synchronize()?;
                samples.push(t0.elapsed().as_secs_f64());
            }
            let best = samples.iter().copied().fold(f64::INFINITY, f64::min);
            let t = median(samples);
            let bytes = 2.0 * (s.kv_len() * c.kv_heads * fmt.row_bytes(d)) as f64;
            println!(
                "  {:<5} tokens={tokens:<4} {:>8.1} us (min {:>8.1})  K+V {:>7.1} MB  {:>7.1} GB/s",
                fmt.name(),
                t * 1e6,
                best * 1e6,
                bytes / 1e6,
                bytes / t / 1e9
            );
        }
    }
    Ok(())
}

pub struct PoolAttnConfig {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub formats: Vec<velox_core::KvFormat>,
    pub iters: usize,
}

/// Times `attention_ranges` per format over: decode steps of `seqs` sequences at `ctx` positions,
/// and prefills of `seqs` sequences of `ctx` rows each (row j attends to rows 0..=j).
pub fn run_pool_attn<B: Backend>(b: &B, c: &PoolAttnConfig) -> Result<()> {
    let (h, kvh, d) = (c.heads, c.kv_heads, c.head_dim);
    println!(
        "attention_ranges heads {h}/{kvh} d {d}  on {}",
        b.describe()
    );
    // (label, sequences, positions per sequence, prefill?)
    let cases = [
        ("decode", 16, 300, false),
        ("decode", 16, 800, false),
        ("decode", 32, 300, false),
        ("prefill", 1, 400, true),
        ("prefill", 4, 200, true),
        ("prefill", 1, 1000, true),
    ];
    let mut rng = Rng::new(7);
    for (label, seqs, ctx, prefill) in cases {
        let pool_rows = seqs * ctx;
        let mut ranges = Vec::new();
        for s in 0..seqs {
            let base = (s * ctx) as u32;
            if prefill {
                ranges.extend((1..=ctx as u32).map(|l| (base, l)));
            } else {
                ranges.push((base, ctx as u32));
            }
        }
        let rows = ranges.len();
        let k = rng.vec(pool_rows * kvh * d, 2.0);
        let v = rng.vec(pool_rows * kvh * d, 1.0);
        let q = b.upload(&rng.vec(rows * h * d, 2.0))?;
        let mut out = b.alloc(rows * h * d)?;
        let mut line = format!("  {label:>7} {seqs:>2} x {ctx:>4} ({rows:>4} rows)");
        for &fmt in &c.formats {
            let (kp, vp) = if fmt == velox_core::KvFormat::F32 {
                (b.upload(&k)?, b.upload(&v)?)
            } else {
                (
                    b.upload_bytes(&velox_core::kv::encode_cache(fmt, &k, d, false))?,
                    b.upload_bytes(&velox_core::kv::encode_cache(fmt, &v, d, true))?,
                )
            };
            let s = velox_core::PoolShape {
                rows,
                heads: h,
                kv_heads: kvh,
                head_dim: d,
                pool_rows,
                kv: fmt,
            };
            for _ in 0..3 {
                b.attention_ranges(&q, &kp, &vp, &mut out, &ranges, s)?;
            }
            b.synchronize()?;
            let mut samples = Vec::with_capacity(c.iters);
            for _ in 0..c.iters {
                let t0 = Instant::now();
                b.attention_ranges(&q, &kp, &vp, &mut out, &ranges, s)?;
                b.synchronize()?;
                samples.push(t0.elapsed().as_secs_f64());
            }
            line += &format!("  {fmt}: {:>8.1} us", median(samples) * 1e6);
        }
        println!("{line}");
    }
    Ok(())
}

pub struct QsaBenchConfig {
    pub tokens: Vec<usize>,
    pub pos0: usize,
    pub qsa_heads: usize,
    pub dim: usize,
    pub budget: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub kv: velox_core::KvFormat,
    pub conv_width: usize,
    pub conv_dilation: usize,
    pub iters: usize,
}

/// `qsa_select` over a bf16 pooled cache and `attention_sparse` over its selection, at prefill
/// chunk and decode widths (Qwen4-35B-A3B's sparse attention layers).
pub fn run_qsa<B: Backend>(b: &B, c: &QsaBenchConfig) -> Result<()> {
    use velox_core::{AttnShape, QsaSelectShape};
    println!(
        "qsa_select h={} d={} budget={} + attention_sparse {}/{} d={} {} at pos0 {} on {}",
        c.qsa_heads,
        c.dim,
        c.budget,
        c.heads,
        c.kv_heads,
        c.head_dim,
        c.kv,
        c.pos0,
        b.describe()
    );
    let mut rng = Rng::new(7);
    let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
        for _ in 0..2 {
            f()?;
        }
        b.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..c.iters {
            f()?;
        }
        b.synchronize()?;
        Ok(t0.elapsed().as_secs_f64() * 1e3 / c.iters as f64)
    };
    for &t in &c.tokens {
        let s = QsaSelectShape {
            pooled_offset: 0,
            pooled_stride: c.dim,
            bf16: true,
            ..QsaSelectShape::dense_cache(t, c.qsa_heads, c.dim, c.pos0, 4, c.budget)
        };
        let blocks = s.complete_blocks(t - 1);
        let q = b.upload(&rng.vec(t * c.qsa_heads * c.dim, 1.0))?;
        let pooled = b.upload(&rng.vec(blocks.div_ceil(2) * c.dim + c.dim, 1.0))?;
        let mut sel = b.alloc(t * s.sel_len())?;
        let mut scratch = b.alloc(t * blocks.max(1))?;
        let ms_sel = time(&mut || b.qsa_select(&q, &pooled, &mut sel, &mut scratch, s))?;
        let a = AttnShape {
            tokens: t,
            heads: c.heads,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            pos0: c.pos0,
            kv: c.kv,
        };
        let rows = a.kv_len() * c.kv_heads;
        let kv = |rng: &mut Rng, is_v| -> Result<B::Buffer> {
            let x = rng.vec(rows * c.head_dim, 1.0);
            if c.kv == velox_core::KvFormat::F32 {
                b.upload(&x)
            } else {
                b.upload_bytes(&velox_core::kv::encode_cache(c.kv, &x, c.head_dim, is_v))
            }
        };
        let (k, v) = (kv(&mut rng, false)?, kv(&mut rng, true)?);
        let qa = b.upload(&rng.vec(t * c.heads * c.head_dim, 1.0))?;
        let mut out = b.alloc(t * c.heads * c.head_dim)?;
        let ms_att = time(&mut || b.attention_sparse(&qa, &k, &v, &sel, s.sel_len(), &mut out, a))?;
        // PLE gate (streams 4 x 2048) and its dilated convolution (8192 channels).
        let (st, hd, wide) = (4, 2048, 8192);
        let key = b.upload(&rng.vec(t * st * hd, 1.0))?;
        let qg = b.upload(&rng.vec(t * st * hd, 1.0))?;
        let val = b.upload(&rng.vec(t * hd, 1.0))?;
        let mut gv = b.alloc(t * st * hd)?;
        let ms_gate = time(&mut || b.ple_gate(&key, &qg, &val, &mut gv, t, st, hd))?;
        let ds = velox_core::DilatedConvShape {
            tokens: t,
            channels: wide,
            width: c.conv_width,
            dilation: c.conv_dilation,
        };
        let xc = b.upload(&rng.vec(t * wide, 1.0))?;
        let wc = b.upload(&rng.vec(c.conv_width * wide, 0.5))?;
        let mut state = b.upload(&rng.vec((c.conv_width - 1) * c.conv_dilation * wide, 1.0))?;
        let mut yc = b.alloc(t * wide)?;
        let ms_conv = time(&mut || b.conv1d_dilated_silu(&xc, &wc, &mut state, &mut yc, ds))?;
        println!(
            "  t={t:>5}  qsa_select {ms_sel:>8.3} ms  attention_sparse {ms_att:>8.3} ms               ple_gate {ms_gate:>7.3} ms  conv1d_dilated {ms_conv:>7.3} ms"
        );
    }
    Ok(())
}

/// Options of `velox bench-hc`.
pub struct HcBenchConfig {
    pub tokens: Vec<usize>,
    pub streams: usize,
    pub dim: usize,
    pub rank: usize,
    pub iters: usize,
}

/// A hyper-connection layer boundary at decode / verify widths: the unfused seven-op sequence
/// (hc_combine, rms_norm_groups, linear down, silu, linear up, hc_mix, linear inject) against the
/// fused `hc_lo` (with the write-back folded in) + `hc_mix_up`, FP8-row down / up and bf16
/// inject: launched eagerly, and recorded as one graph of 20 copies (per-copy GPU time, as a
/// recorded decode step pays it).
pub fn run_hc<B: Backend>(b: &B, c: &HcBenchConfig) -> Result<()> {
    use velox_core::{HcPreShape, WeightFormat, WeightView};
    let (st, d, rank) = (c.streams, c.dim, c.rank);
    let wide = st * d;
    println!(
        "hyper-connection boundary (combine + pre-mix) {st} x {d}, rank {rank}, fp8 down/up, bf16 inject x{st} on {}",
        b.describe()
    );
    let mut rng = Rng::new(11);
    let f8 = WeightFormat::Fp8RowBf16;
    let down_b = b.upload_bytes(&velox_conformance::random_weight(&mut rng, f8, rank, wide))?;
    let up_b = b.upload_bytes(&velox_conformance::random_weight(&mut rng, f8, wide, rank))?;
    let inj_b = b.upload_bytes(&velox_conformance::random_weight(
        &mut rng,
        WeightFormat::Bf16,
        st,
        wide,
    ))?;
    let down = WeightView::full(&down_b, f8, rank, wide);
    let up = WeightView::full(&up_b, f8, wide, rank);
    let inject = WeightView::full(&inj_b, WeightFormat::Bf16, st, wide);
    let norm = b.upload(&rng.vec(wide, 0.05))?;
    // Best of 7 rounds of `iters` (host jitter and clock ramps only ever add time).
    let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
        for _ in 0..5 {
            f()?;
        }
        let mut best = f64::INFINITY;
        for _ in 0..7 {
            b.synchronize()?;
            let t0 = Instant::now();
            for _ in 0..c.iters {
                f()?;
            }
            b.synchronize()?;
            best = best.min(t0.elapsed().as_secs_f64() * 1e6 / c.iters as f64);
        }
        Ok(best)
    };
    for &t in &c.tokens {
        let shape = HcPreShape {
            rows: t,
            streams: st,
            dim: d,
            eps: 1e-6,
        };
        // The previous block's output and injection logits (combine), small enough that the
        // residual stays of order 1 over every timed repetition.
        let mut r = b.upload(&rng.vec(t * wide, 1.0))?;
        let y = b.upload(&rng.vec(t * d, 1e-6))?;
        let inj_prev = b.upload(&rng.vec(t * st, 1.0))?;
        let mut xn = b.alloc(t * wide)?;
        let mut lo = b.alloc(t * rank)?;
        let mut gate = b.alloc(t * wide)?;
        let mut inj = b.alloc(t * st)?;
        let mut h = b.alloc(t * d)?;
        let cs = velox_core::HcCombineShape {
            rows: t,
            streams: st,
            dim: d,
            inject_ld: st,
            inject_col: 0,
        };
        let combine = Some(velox_core::HcCombineIn {
            y: &y,
            inject: &inj_prev,
            inject_ld: st,
            inject_col: 0,
        });
        let mut unfused_seq = |r: &mut B::Buffer| -> Result<()> {
            b.hc_combine(r, &y, &inj_prev, cs)?;
            b.rms_norm_groups(r, &norm, &mut xn, t, st, d, 1e-6)?;
            b.linear(&xn, &down, &mut lo, t)?;
            b.silu(&mut lo, t * rank)?;
            b.linear(&lo, &up, &mut gate, t)?;
            b.hc_mix(&xn, &gate, &mut h, t, st, d)?;
            b.linear(&xn, &inject, &mut inj, t)
        };
        if t > 64 {
            // Prefill widths: the fused hc_lo against the op sequence it replaces, on one input
            // with an order-1 write-back (FP8-row activations allowed, as the artifact's HC down).
            let a8 = velox_core::ActPolicy::AllowA8;
            let (down8, inj16) = (down.with_act(a8), inject.with_act(a8));
            let y1 = b.upload(&rng.vec(t * d, 1.0))?;
            let r0 = rng.vec(t * wide, 1.0);
            let (mut ra, mut rb) = (b.upload(&r0)?, b.upload(&r0)?);
            let (mut xa, mut xb) = (b.alloc(t * wide)?, b.alloc(t * wide)?);
            let (mut la, mut lb) = (b.alloc(t * rank)?, b.alloc(t * rank)?);
            let (mut ia, mut ib) = (b.alloc(t * st)?, b.alloc(t * st)?);
            b.hc_combine(&mut ra, &y1, &inj_prev, cs)?;
            b.rms_norm_groups(&ra, &norm, &mut xa, t, st, d, 1e-6)?;
            b.linear(&xa, &down8, &mut la, t)?;
            b.silu(&mut la, t * rank)?;
            b.linear(&xa, &inj16, &mut ia, t)?;
            let comb = Some(velox_core::HcCombineIn {
                y: &y1,
                inject: &inj_prev,
                inject_ld: st,
                inject_col: 0,
            });
            b.hc_lo(&mut rb, &norm, &down8, Some((&inj16, &mut ib)), comb, &mut xb, &mut lb, shape)?;
            let get = |x: &B::Buffer, n: usize| -> Result<Vec<f32>> {
                let mut v = vec![0.0; n];
                b.download(x, &mut v)?;
                Ok(v)
            };
            let cmp = |name: &str, a: Vec<f32>, c: Vec<f32>| {
                let same = a.iter().zip(&c).filter(|(p, q)| p.to_bits() == q.to_bits()).count();
                let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
                let err = a.iter().zip(&c).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
                println!(
                    "  t={t:>4} check {name:>3}: {same}/{} bit-identical, max |diff| {:.3e} of max {scale:.3e}",
                    a.len(),
                    err
                );
            };
            cmp("r", get(&ra, t * wide)?, get(&rb, t * wide)?);
            cmp("xn", get(&xa, t * wide)?, get(&xb, t * wide)?);
            cmp("lo", get(&la, t * rank)?, get(&lb, t * rank)?);
            cmp("inj", get(&ia, t * st)?, get(&ib, t * st)?);
            let up8 = up.with_act(a8);
            let (mut ga, mut ha, mut hb) = (b.alloc(t * wide)?, b.alloc(t * d)?, b.alloc(t * d)?);
            b.linear(&la, &up8, &mut ga, t)?;
            b.hc_mix(&xa, &ga, &mut ha, t, st, d)?;
            b.hc_mix_up(&xa, &la, &up8, &mut ga, &mut hb, shape)?;
            cmp("h", get(&ha, t * d)?, get(&hb, t * d)?);
            // The whole pre-mix in one call (xn, lo and gate scratch).
            let mut rc = b.upload(&r0)?;
            let (mut xc, mut lc, mut gc) = (b.alloc(t * wide)?, b.alloc(t * rank)?, b.alloc(t * wide)?);
            let (mut ic, mut hc) = (b.alloc(t * st)?, b.alloc(t * d)?);
            b.hc_premix(
                &mut rc,
                &norm,
                &down8,
                &up8,
                Some((&inj16, &mut ic)),
                comb,
                &mut xc,
                &mut lc,
                &mut gc,
                &mut hc,
                shape,
            )?;
            cmp("pr", get(&ra, t * wide)?, get(&rc, t * wide)?);
            cmp("pi", get(&ia, t * st)?, get(&ic, t * st)?);
            cmp("ph", get(&ha, t * d)?, get(&hc, t * d)?);
            // The bf16 residual store: hc_premix_bf16r against its definition (write-back in f32,
            // rounded, then hc_premix on the rounded rows), from rb with a write-back and from a
            // live f32 r without one.
            if b.serves_hc_bf16r(&shape) {
                let n = t * wide;
                let r0b = b.upload(&r0)?;
                let mut rb0 = b.alloc(n.div_ceil(2))?;
                b.f32_to_bf16(&r0b, &mut rb0, n)?;
                let mut rref = b.alloc(n)?;
                let mut rbr = b.alloc(n.div_ceil(2))?;
                let (mut x1, mut l1, mut g1) =
                    (b.alloc(t * wide)?, b.alloc(t * rank)?, b.alloc(t * wide)?);
                let (mut i1, mut h1) = (b.alloc(t * st)?, b.alloc(t * d)?);
                let (mut i2, mut h2) = (b.alloc(t * st)?, b.alloc(t * d)?);
                let mut scratch = b.alloc(n)?;
                for live in [false, true] {
                    // Reference.
                    if live {
                        b.copy(&r0b, 0, &mut rref, 0, n)?;
                    } else {
                        b.bf16_to_f32(&rb0, &mut rref, n)?;
                        b.hc_combine(&mut rref, &y1, &inj_prev, cs)?;
                    }
                    b.f32_to_bf16(&rref, &mut rbr, n)?;
                    b.bf16_to_f32(&rbr, &mut rref, n)?;
                    b.hc_premix(
                        &mut rref,
                        &norm,
                        &down8,
                        &up8,
                        Some((&inj16, &mut i1)),
                        None,
                        &mut x1,
                        &mut l1,
                        &mut g1,
                        &mut h1,
                        shape,
                    )?;
                    // Under test.
                    let mut rbt = b.alloc(n.div_ceil(2))?;
                    if live {
                        b.copy(&r0b, 0, &mut scratch, 0, n)?;
                    } else {
                        b.copy(&rb0, 0, &mut rbt, 0, n.div_ceil(2))?;
                    }
                    let comb = (!live).then_some(velox_core::HcCombineIn {
                        y: &y1,
                        inject: &inj_prev,
                        inject_ld: st,
                        inject_col: 0,
                    });
                    b.hc_premix_bf16r(
                        &mut rbt,
                        &mut scratch,
                        live,
                        &norm,
                        &down8,
                        &up8,
                        Some((&inj16, &mut i2)),
                        comb,
                        &mut xc,
                        &mut lc,
                        &mut gc,
                        &mut h2,
                        shape,
                    )?;
                    let mut rw = b.alloc(n)?;
                    b.bf16_to_f32(&rbt, &mut rw, n)?;
                    let tag = if live { "L" } else { "B" };
                    cmp(&format!("{tag}r"), get(&rref, n)?, get(&rw, n)?);
                    cmp(&format!("{tag}i"), get(&i1, t * st)?, get(&i2, t * st)?);
                    cmp(&format!("{tag}h"), get(&h1, t * d)?, get(&h2, t * d)?);
                    if !live {
                        let mut rbt2 = b.alloc(n.div_ceil(2))?;
                        let us = time(&mut || {
                            b.copy(&rb0, 0, &mut rbt2, 0, n.div_ceil(2))?;
                            b.hc_premix_bf16r(
                                &mut rbt2,
                                &mut scratch,
                                false,
                                &norm,
                                &down8,
                                &up8,
                                Some((&inj16, &mut i2)),
                                comb,
                                &mut xc,
                                &mut lc,
                                &mut gc,
                                &mut h2,
                                shape,
                            )
                        })?;
                        let cp = time(&mut || b.copy(&rb0, 0, &mut rbt2, 0, n.div_ceil(2)))?;
                        println!(
                            "  t={t:>4} a8: hc_premix_bf16r {:.1} us (+ copy {cp:.1})",
                            us - cp
                        );
                    }
                }
            }
            let premix = time(&mut || {
                b.hc_premix(
                    &mut rc,
                    &norm,
                    &down8,
                    &up8,
                    Some((&inj16, &mut ic)),
                    comb,
                    &mut xc,
                    &mut lc,
                    &mut gc,
                    &mut hc,
                    shape,
                )
            })?;
            println!("  t={t:>4} a8: hc_premix {premix:.1} us");
            let mut lo_a8 = |r: &mut B::Buffer| {
                b.hc_lo(r, &norm, &down8, Some((&inj16, &mut ib)), comb, &mut xb, &mut lb, shape)
            };
            let us = time(&mut || lo_a8(&mut rb))?;
            let mix = time(&mut || b.hc_mix_up(&xa, &la, &up8, &mut ga, &mut hb, shape))?;
            let old_mix = time(&mut || {
                b.linear(&la, &up8, &mut ga, t)?;
                b.hc_mix(&xa, &ga, &mut ha, t, st, d)
            })?;
            println!("  t={t:>4} a8: hc_lo {us:.1} us, hc_mix_up {mix:.1} us (linear + hc_mix {old_mix:.1} us)");
        }
        let unfused = time(&mut || unfused_seq(&mut r))?;
        // The same sequences recorded as one graph of `reps` copies: GPU time per sequence
        // (what a recorded decode step pays), without per-launch host overhead.
        let reps = 20;
        let key = |v: u64| velox_core::GRAPH_STATIC | (0x48 << 16) | (v << 8) | t as u64;
        let g_unfused = time(&mut || {
            b.graph(key(0), &mut || {
                for _ in 0..reps {
                    unfused_seq(&mut r)?;
                }
                Ok(())
            })
        })? / reps as f64;
        let mut lo_seq = |r: &mut B::Buffer, xn: &mut B::Buffer, lo: &mut B::Buffer| {
            b.hc_lo(
                r,
                &norm,
                &down,
                Some((&inject, &mut inj)),
                combine,
                xn,
                lo,
                shape,
            )
        };
        let lo_us = time(&mut || lo_seq(&mut r, &mut xn, &mut lo))?;
        let mix_us = time(&mut || b.hc_mix_up(&xn, &lo, &up, &mut gate, &mut h, shape))?;
        let fused = time(&mut || {
            lo_seq(&mut r, &mut xn, &mut lo)?;
            b.hc_mix_up(&xn, &lo, &up, &mut gate, &mut h, shape)
        })?;
        let graphed = |v: u64, f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
            Ok(time(&mut || {
                b.graph(key(v), &mut || {
                    for _ in 0..reps {
                        f()?;
                    }
                    Ok(())
                })
            })? / reps as f64)
        };
        let g_lo = graphed(1, &mut || lo_seq(&mut r, &mut xn, &mut lo))?;
        let g_mix = graphed(2, &mut || {
            b.hc_mix_up(&xn, &lo, &up, &mut gate, &mut h, shape)
        })?;
        let g_fused = graphed(3, &mut || {
            lo_seq(&mut r, &mut xn, &mut lo)?;
            b.hc_mix_up(&xn, &lo, &up, &mut gate, &mut h, shape)
        })?;
        if t <= 64 {
            // The one-call pre-mix as the model runs it (the artifact allows FP8 activations on both
            // projections; a backend may use them), and how far it is from the exact ops above.
            let a8 = velox_core::ActPolicy::AllowA8;
            let (down8, up8) = (down.with_act(a8), up.with_act(a8));
            let r0 = rng.vec(t * wide, 1.0);
            let (mut ra, mut rb) = (b.upload(&r0)?, b.upload(&r0)?);
            let (mut ia, mut ib) = (b.alloc(t * st)?, b.alloc(t * st)?);
            let mut hb = b.alloc(t * d)?;
            b.hc_lo(&mut ra, &norm, &down, Some((&inject, &mut ia)), combine, &mut xn, &mut lo, shape)?;
            b.hc_mix_up(&xn, &lo, &up, &mut gate, &mut h, shape)?;
            let mut premix = |r: &mut B::Buffer, i: &mut B::Buffer, h: &mut B::Buffer| {
                let inj = Some((&inject, i));
                b.hc_premix(r, &norm, &down8, &up8, inj, combine, &mut xn, &mut lo, &mut gate, h, shape)
            };
            premix(&mut rb, &mut ib, &mut hb)?;
            for (name, x, y, n) in [("r", &ra, &rb, t * wide), ("inj", &ia, &ib, t * st), ("h", &h, &hb, t * d)] {
                let (mut p, mut q) = (vec![0f32; n], vec![0f32; n]);
                b.download(x, &mut p)?;
                b.download(y, &mut q)?;
                let e: f64 = p.iter().zip(&q).map(|(a, c)| f64::from(a - c).powi(2)).sum();
                let s: f64 = p.iter().map(|a| f64::from(*a).powi(2)).sum();
                println!("  t={t:>3} hc_premix {name:>3}: relative rms difference {:.2e}", (e / s).sqrt());
            }
            let us = graphed(4, &mut || premix(&mut rb, &mut ib, &mut hb))?;
            println!("  t={t:>3} hc_premix graph {us:.1} us");
        }
        println!(
            "  t={t:>3}  eager:  unfused {unfused:>6.1} us  fused {fused:>6.1} us  (hc_lo {lo_us:>5.1}, hc_mix_up {mix_us:>5.1})"
        );
        println!(
            "         graph:  unfused {g_unfused:>6.1} us  fused {g_fused:>6.1} us  (hc_lo {g_lo:>5.1}, hc_mix_up {g_mix:>5.1})"
        );
    }
    Ok(())
}

/// Options of `velox bench-gated`.
pub struct GatedBenchConfig {
    pub tokens: Vec<usize>,
    pub heads: usize,
    pub out: usize,
    pub iters: usize,
}

/// The GDN tail at prefill widths: plain gated RMS norm (128-wide heads, sigmoid gate) then the
/// FP8-row out projection under FP8-row activations, as two ops against the one
/// `rms_norm_sigmoid_gated_linear` call: bit-identity of the projection, then time.
pub fn run_gated<B: Backend>(b: &B, c: &GatedBenchConfig) -> Result<()> {
    use velox_core::{ActPolicy, NormKind, WeightFormat, WeightView};
    const DIM: usize = 128;
    let k = c.heads * DIM;
    println!("GDN gated norm + out projection {k} -> {}, fp8 row on {}", c.out, b.describe());
    let mut rng = Rng::new(17);
    let f8 = WeightFormat::Fp8RowBf16;
    let w_b = b.upload_bytes(&velox_conformance::random_weight(&mut rng, f8, c.out, k))?;
    let w = WeightView::full(&w_b, f8, c.out, k).with_act(ActPolicy::AllowA8);
    let norm = b.upload(&rng.vec(DIM, 0.5))?;
    let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
        for _ in 0..5 {
            f()?;
        }
        let mut best = f64::INFINITY;
        for _ in 0..7 {
            b.synchronize()?;
            let t0 = Instant::now();
            for _ in 0..c.iters {
                f()?;
            }
            b.synchronize()?;
            best = best.min(t0.elapsed().as_secs_f64() * 1e6 / c.iters as f64);
        }
        Ok(best)
    };
    for &t in &c.tokens {
        let rows = t * c.heads;
        let x = b.upload(&rng.vec(rows * DIM, 1.0))?;
        let z0 = rng.vec(rows * DIM, 2.0);
        let (mut za, mut zb) = (b.upload(&z0)?, b.upload(&z0)?);
        let (mut ya, mut yb) = (b.alloc(t * c.out)?, b.alloc(t * c.out)?);
        b.rms_norm_sigmoid_gated(&x, &norm, &mut za, rows, DIM, 1e-6, NormKind::Plain)?;
        b.linear(&za, &w, &mut ya, t)?;
        b.rms_norm_sigmoid_gated_linear(&x, &norm, &mut zb, rows, DIM, 1e-6, NormKind::Plain, &w, &mut yb, t)?;
        let (mut a, mut o) = (vec![0.0f32; t * c.out], vec![0.0f32; t * c.out]);
        b.download(&ya, &mut a)?;
        b.download(&yb, &mut o)?;
        let same = a.iter().zip(&o).filter(|(p, q)| p.to_bits() == q.to_bits()).count();
        let err = a.iter().zip(&o).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
        println!("  t={t:>5} check y: {same}/{} bit-identical, max |diff| {err:.3e}", a.len());
        let two = time(&mut || {
            b.rms_norm_sigmoid_gated(&x, &norm, &mut za, rows, DIM, 1e-6, NormKind::Plain)?;
            b.linear(&za, &w, &mut ya, t)
        })?;
        let one = time(&mut || {
            b.rms_norm_sigmoid_gated_linear(&x, &norm, &mut zb, rows, DIM, 1e-6, NormKind::Plain, &w, &mut yb, t)
        })?;
        println!("  t={t:>5} two ops {two:.1} us, fused {one:.1} us");
    }
    Ok(())
}
