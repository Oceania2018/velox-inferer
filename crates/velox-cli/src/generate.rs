//! `velox generate`: greedy generation with a real artifact, from token ids or chat prompts.
//! `--prompts-file` runs one prompt per line with a single model load and prints JSON lines, which
//! is how outputs are compared with another engine.

use std::process::ExitCode;
use std::time::Instant;

use serde_json::json;
use velox_core::{Backend, Error, KvFormat, Result, StateFormat};
use velox_frontend::Frontend;
use velox_models::qwen3_5::{ExpertPolicy, Qwen35Text, TextConfig, TextWeights};
use velox_weights::Artifact;

use crate::args::Args;
use crate::select::Selected;

pub fn run(a: &Args) -> Result<ExitCode> {
    let sel = crate::select::backend(a)?;
    let profile = a.get("profile-ops").is_some();
    match sel {
        Selected::Cpu(b) => generate(&b, a, &mut |_| {}),
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) if profile => {
            let p = crate::profile::Profiled::new(b);
            generate(&p, a, &mut |phase| {
                eprintln!("[{phase}] {}", p.report());
                p.reset();
            })
        }
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => generate(&b, a, &mut |_| {}),
    }
}

enum Input {
    Prompt(String),
    Ids(Vec<u32>),
}

fn generate<B: Backend>(b: &B, a: &Args, on_phase: &mut dyn FnMut(&str)) -> Result<ExitCode> {
    if a.get("gguf").is_some() {
        return crate::qwen4::generate(b, a, on_phase);
    }
    let path = a
        .get("artifact")
        .ok_or_else(|| Error::Config("--artifact is required".into()))?;
    let max_tokens: usize = a.parse("max-tokens", 64)?;
    let chunk: usize = a.parse("chunk", 256)?;
    let capacity: usize = a.parse("capacity", 4096)?;
    let kv_format = KvFormat::parse(a.get("kv-format").unwrap_or("nvfp4"))?;
    let art = Artifact::open(path).map_err(|e| Error::Config(e.to_string()))?;
    let template = match a.get("chat-template") {
        Some(p) => {
            Some(std::fs::read_to_string(p).map_err(|e| Error::Config(format!("{p}: {e}")))?)
        }
        None => None,
    };
    let fe = Frontend::from_artifact(&art, template)?;
    let (inputs, jsonl) = match (a.get("prompt"), a.get("prompts-file"), a.get("ids")) {
        (Some(p), _, _) => {
            // --filler-tokens N prepends ~N tokens of filler text to measure long contexts.
            let filler: usize = a.parse("filler-tokens", 0)?;
            let pad = "The quick brown fox jumps over the lazy dog. ".repeat(filler / 10);
            (vec![Input::Prompt(format!("{pad}{p}"))], false)
        }
        (None, Some(f), _) => {
            let text =
                std::fs::read_to_string(f).map_err(|e| Error::Config(format!("{f}: {e}")))?;
            (
                text.lines()
                    .filter(|l| !l.trim().is_empty())
                    .map(|l| Input::Prompt(l.to_string()))
                    .collect(),
                true,
            )
        }
        (None, None, Some(list)) => {
            let ids = list
                .split(',')
                .map(|s| {
                    s.trim()
                        .parse()
                        .map_err(|_| Error::Config(format!("bad token id '{s}'")))
                })
                .collect::<Result<_>>()?;
            (vec![Input::Ids(ids)], false)
        }
        _ => {
            return Err(Error::Config(
                "--prompt, --prompts-file or --ids is required".into(),
            ))
        }
    };

    let cfg = TextConfig::from_json(&art.components()["text"]["config"])?;
    eprintln!("backend {}", b.describe());
    let t0 = Instant::now();
    // As `velox serve`: matrices in --host-weights stay in system RAM (default the token
    // embedding; `none` keeps everything on the device), and DFlash2 runs skip the MTP weights.
    let host: Vec<String> = match a.get("host-weights").unwrap_or("text/token_embedding") {
        "none" | "" => Vec::new(),
        list => list.split(',').map(|s| s.trim().to_string()).collect(),
    };
    let mtp = a.get("dflash").is_none();
    set_ple_tier(a)?;
    let w = TextWeights::load_opts(b, &art, &cfg, mtp, &host, |line| {
        eprint!("\rloading {line}   ")
    })?;
    eprintln!(
        "\nloaded {:.2} GB to the device and {:.2} GB to system RAM in {:.1}s",
        w.bytes as f64 / 1e9,
        w.host_bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    let mut model = Qwen35Text::new(b, cfg, w);
    let mut ws = model.workspace(b, chunk)?;
    // A DFlash2 drafter is loaded per prompt after this: keep its weights' room free too.
    let drafter_mib = if a.get("dflash").is_some() {
        component_bytes(&art, "dflash2/") >> 20
    } else {
        0
    };
    enable_experts(b, &mut model, a, 1536 + drafter_mib as usize)?;

    let report_experts = |model: &Qwen35Text<B>| {
        if let Some(r) = model.expert_report() {
            eprintln!(
                "experts   {:.1}% of selections from device slots so far, {} moves",
                100.0 * r.hit_rate(),
                r.moves
            );
        }
    };
    // --state-quant f32,bf16,...: formats compared by `state_quant` (f32 first: the noise floor).
    let state_formats = match a.get("state-quant") {
        Some(list) => {
            let mut v = vec![StateFormat::F32];
            for f in list.split(',') {
                let f = StateFormat::parse(f.trim())?;
                if !v.contains(&f) {
                    v.push(f);
                }
            }
            Some(v)
        }
        None => None,
    };
    let mut state_rows: Vec<StateQuantRow> = Vec::new();

    for (n, input) in inputs.into_iter().enumerate() {
        report_experts(&model);
        let (prompt, ids) = match input {
            Input::Prompt(p) => {
                let text = fe.template.render(
                    &json!([{"role": "user", "content": p}]),
                    None,
                    false,
                    true,
                )?;
                let ids = fe.encode(&text)?;
                (Some(p), ids)
            }
            Input::Ids(ids) => (None, ids),
        };
        let mut session = model.session_with(b, capacity, kv_format)?;
        if let Some(n) = a.get("mtp") {
            let draft_len: usize = n
                .parse()
                .map_err(|_| Error::Config("--mtp takes a draft count".into()))?;
            mtp_generate(
                b,
                &model,
                &mut session,
                &mut ws,
                &ids,
                max_tokens,
                draft_len,
                chunk,
                &fe,
                on_phase,
            )?;
            continue;
        }
        if let Some(n) = a.get("dflash") {
            let drafts: usize = n
                .parse()
                .map_err(|_| Error::Config("--dflash takes a draft count".into()))?;
            dflash_generate(
                b,
                &crate::drafter::DraftSource::from_args(a)?,
                &art,
                &model,
                &mut session,
                &mut ws,
                &ids,
                max_tokens,
                drafts,
                chunk,
                &fe,
                on_phase,
            )?;
            continue;
        }
        if let Some(formats) = &state_formats {
            let tail: usize = a.parse("split-tail", 256)?;
            state_rows.extend(state_quant(
                b,
                &model,
                &mut session,
                &mut ws,
                &ids,
                max_tokens,
                formats,
                tail,
                fe.public_vocab,
                &|t| fe.is_eos(t),
                n,
            )?);
            continue;
        }
        if a.get("spec-check").is_some() {
            spec_check(
                b,
                &model,
                &mut session,
                &mut ws,
                &ids,
                max_tokens,
                fe.public_vocab,
            )?;
            continue;
        }
        // Greedy on the device: each step selects its id into the workspace's slot and the next
        // step embeds from there, so one step is always queued behind the running one and the
        // device never waits for the host; the host fetches a step's id while the next runs.
        // Step k yields id k; steps past max_tokens - 1 are not queued (a step queued before an
        // EOS is wasted; the session is dropped anyway).
        let limit = fe.public_vocab;
        // VELOX_PROFILE_TAIL=N: the prompt but its last N tokens first (reported as the warmup
        // phase, which also warms every kernel), then those N alone: with --profile-ops, the op
        // breakdown of one chunk at the head's context (a chat turn resuming a cached prefix).
        let tail = std::env::var("VELOX_PROFILE_TAIL")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&t| t > 0 && t < ids.len());
        let ids = match tail {
            Some(t) => {
                let (head, rest) = ids.split_at(ids.len() - t);
                model.advance(b, &mut session, &mut ws, head, None, &[])?;
                b.synchronize()?;
                on_phase("warmup");
                rest.to_vec()
            }
            None => ids.clone(),
        };
        // VELOX_NCU_TAIL=1 (with VELOX_PROFILE_TAIL): only that chunk is captured, for
        // `ncu --profile-from-start off` (per-kernel device time without per-op synchronization).
        let ncu = tail.is_some() && std::env::var_os("VELOX_NCU_TAIL").is_some();
        #[cfg(feature = "cuda")]
        if ncu {
            velox_cuda::profiler(true)?;
        }
        let t1 = Instant::now();
        model.advance(b, &mut session, &mut ws, &ids, None, &[])?;
        if tail.is_some() {
            // The chunk alone: the first sampled token's decode step is its own phase below.
            b.synchronize()?;
            #[cfg(feature = "cuda")]
            if ncu {
                velox_cuda::profiler(false)?;
            }
            eprintln!("tail chunk {} tokens in {:.1} ms", ids.len(), t1.elapsed().as_secs_f64() * 1e3);
            on_phase("prefill");
        }
        let _ = ncu;
        model.argmax_into(b, &mut ws, limit, 0)?;
        if max_tokens >= 2 {
            model.advance_from(b, &mut session, &mut ws)?;
            model.argmax_into(b, &mut ws, limit, 1)?;
        }
        let mut next = model.next_id(b, &ws, 0)?;
        let prefill = t1.elapsed().as_secs_f64();
        on_phase(if tail.is_some() { "first-token" } else { "prefill" });
        let mut out = Vec::new();
        let t2 = Instant::now();
        let mut step = 0usize;
        loop {
            if fe.is_eos(next) {
                break;
            }
            out.push(next);
            if out.len() >= max_tokens {
                break;
            }
            step += 1; // its step is queued; queue the one after before fetching its id
            if step + 1 < max_tokens {
                model.advance_from(b, &mut session, &mut ws)?;
                model.argmax_into(b, &mut ws, limit, (step + 1) % 8)?;
            }
            next = model.next_id(b, &ws, step % 8)?;
        }
        let decode = t2.elapsed().as_secs_f64();
        on_phase("decode");
        let text = fe.decode(&out)?;
        if jsonl {
            let line = json!({"prompt": prompt, "prompt_tokens": ids.len(), "ids": out, "text": text,
                              "prefill_s": prefill, "decode_tps": out.len() as f64 / decode.max(1e-9)});
            println!("{line}");
        } else {
            println!(
                "prompt    {} tokens, prefill {:.2}s ({:.1} tok/s)",
                ids.len(),
                prefill,
                ids.len() as f64 / prefill
            );
            println!(
                "decode    {} tokens in {:.2}s ({:.2} tok/s)",
                out.len(),
                decode,
                out.len() as f64 / decode.max(1e-9)
            );
            println!("ids       {out:?}");
            println!("text      {text:?}");
        }
    }
    report_experts(&model);
    if let Some(formats) = &state_formats {
        state_quant_summary(formats, &state_rows);
    }
    Ok(ExitCode::SUCCESS)
}

/// One prompt's result for one format of `--state-quant`.
struct StateQuantRow {
    format: StateFormat,
    /// Relative L2 error of the stored recurrent state.
    state_err: f64,
    steps: usize,
    /// First step whose greedy token differs from the exact run's (a greedy run diverges there).
    first_mismatch: Option<usize>,
    mismatches: usize,
    /// Largest and summed |logit difference| of the exact run's token over the steps.
    max_dlogit: f32,
    sum_dlogit: f64,
    bytes: usize,
}

/// `--state-quant f1,f2,..`: the cost of keeping a checkpoint's recurrent state in a lossy format
/// (see `StateFormat`). Prefills all but the last `tail` prompt tokens, snapshots the state to
/// system RAM, then for each format stores it packed (as the context store does), restores it, feeds the rest of the
/// prompt and decodes `steps` tokens teacher-forced on the exact run's greedy tokens. `f32` runs
/// the exact state again: its differences are the run-to-run noise floor. Prints one JSON line
/// per format.
#[allow(clippy::too_many_arguments)]
fn state_quant<B: Backend>(
    b: &B,
    model: &Qwen35Text<B>,
    s: &mut velox_models::qwen3_5::Session<B>,
    ws: &mut velox_models::qwen3_5::Workspace<B>,
    ids: &[u32],
    steps: usize,
    formats: &[StateFormat],
    tail: usize,
    limit: usize,
    is_eos: &dyn Fn(u32) -> bool,
    prompt: usize,
) -> Result<Vec<StateQuantRow>> {
    const TOP: usize = 8;
    if ids.len() < 2 || steps == 0 {
        return Err(Error::Config(
            "--state-quant needs prompts of 2+ tokens and --max-tokens 1+".into(),
        ));
    }
    let split = ids.len().saturating_sub(tail).clamp(1, ids.len() - 1);
    model.advance(b, s, ws, &ids[..split], None, &[])?;
    let exact = s.checkpoint_in(b, true)?;
    // Candidates after the prompt and after each fed token: free-running when `force` is None,
    // else fed `force` (which then also bounds the steps).
    let run = |s: &mut velox_models::qwen3_5::Session<B>,
               ws: &mut velox_models::qwen3_5::Workspace<B>,
               cp: &velox_models::qwen3_5::Checkpoint<B>,
               force: Option<&[u32]>|
     -> Result<Vec<Vec<(u32, f32)>>> {
        s.restore(b, cp)?;
        model.advance(b, s, ws, &ids[split..], None, &[])?;
        let mut rows = vec![model.candidates(b, ws, TOP, limit)?];
        let n = force.map_or(steps, <[u32]>::len);
        for i in 1..n {
            let t = match force {
                Some(f) => f[i - 1],
                None => rows[i - 1][0].0,
            };
            if force.is_none() && is_eos(t) {
                break;
            }
            model.advance(b, s, ws, &[t], None, &[])?;
            rows.push(model.candidates(b, ws, TOP, limit)?);
        }
        Ok(rows)
    };
    let reference = run(s, ws, &exact, None)?;
    let tokens: Vec<u32> = reference.iter().map(|r| r[0].0).collect();
    let mut out = Vec::new();
    for &format in formats {
        // Stored as the context store would (packed in system RAM), restored by unpacking.
        let mut cp = s.blank_checkpoint_as(b, exact.pos, true, format)?;
        exact.copy_into(b, &mut cp)?;
        let mut decoded = s.blank_checkpoint_in(b, exact.pos, true)?;
        cp.copy_into(b, &mut decoded)?;
        let state_err = rel_err(b, &exact, &decoded)?;
        let rows = run(s, ws, &cp, Some(&tokens))?;
        let mut r = StateQuantRow {
            format,
            state_err,
            steps: rows.len(),
            first_mismatch: None,
            mismatches: 0,
            max_dlogit: 0.0,
            sum_dlogit: 0.0,
            bytes: cp.bytes(b),
        };
        for (i, (got, want)) in rows.iter().zip(&reference).enumerate() {
            if got[0].0 != want[0].0 {
                r.mismatches += 1;
                r.first_mismatch.get_or_insert(i);
            }
            // The exact token's logit; past the top candidates, bounded by the last one shown.
            let logit = got
                .iter()
                .find(|c| c.0 == want[0].0)
                .unwrap_or(&got[got.len() - 1])
                .1;
            let d = (logit - want[0].1).abs();
            r.max_dlogit = r.max_dlogit.max(d);
            r.sum_dlogit += f64::from(d);
        }
        // The exact run's margin at the divergence: near-ties diverge from any perturbation.
        let margin = r
            .first_mismatch
            .map(|i| reference[i][0].1 - reference[i][1].1);
        println!(
            "{}",
            json!({"prompt": prompt, "prompt_tokens": ids.len(), "split": split,
                   "format": format.name(), "state_rel_err": r.state_err,
                   "state_mb": r.bytes as f64 / 1e6, "steps": r.steps,
                   "first_mismatch": r.first_mismatch, "mismatches": r.mismatches,
                   "margin_at_mismatch": margin, "max_dlogit": r.max_dlogit,
                   "mean_dlogit": r.sum_dlogit / r.steps as f64})
        );
        out.push(r);
    }
    Ok(out)
}

/// Relative L2 difference of two checkpoints' states (`got` against `want`).
fn rel_err<B: Backend>(
    b: &B,
    want: &velox_models::qwen3_5::Checkpoint<B>,
    got: &velox_models::qwen3_5::Checkpoint<B>,
) -> Result<f64> {
    b.synchronize()?;
    let (mut err, mut norm) = (0f64, 0f64);
    for (w, g) in want.buffers().zip(got.buffers()) {
        let (mut x, mut y) = (vec![0f32; b.len(w)], vec![0f32; b.len(g)]);
        b.download(w, &mut x)?;
        b.download(g, &mut y)?;
        for (p, q) in x.iter().zip(&y) {
            err += f64::from(p - q).powi(2);
            norm += f64::from(*p).powi(2);
        }
    }
    Ok(if norm > 0.0 { (err / norm).sqrt() } else { 0.0 })
}

/// Per-format totals of `--state-quant` over every prompt (stderr, after the JSON lines).
fn state_quant_summary(formats: &[StateFormat], rows: &[StateQuantRow]) {
    eprintln!(
        "\nformat   state MB  rel err   diverged  first mismatch  mismatched steps  max |dlogit|  mean |dlogit|"
    );
    for &f in formats {
        let rs: Vec<&StateQuantRow> = rows.iter().filter(|r| r.format == f).collect();
        if rs.is_empty() {
            continue;
        }
        let mut firsts: Vec<usize> = rs.iter().filter_map(|r| r.first_mismatch).collect();
        firsts.sort_unstable();
        let steps: usize = rs.iter().map(|r| r.steps).sum();
        let first = match firsts.get(firsts.len() / 2) {
            Some(m) => format!("median {m}"),
            None => "-".to_string(),
        };
        eprintln!(
            "{:<8} {:>8.1}  {:>8.2e}  {:>3}/{:<4}  {:>14}  {:>7}/{:<8}  {:>12.3}  {:>13.4}",
            f.name(),
            rs[0].bytes as f64 / 1e6,
            rs.iter().map(|r| r.state_err).sum::<f64>() / rs.len() as f64,
            firsts.len(),
            rs.len(),
            first,
            rs.iter().map(|r| r.mismatches).sum::<usize>(),
            steps,
            rs.iter().map(|r| r.max_dlogit).fold(0f32, f32::max),
            rs.iter().map(|r| r.sum_dlogit).sum::<f64>() / steps.max(1) as f64
        );
    }
}

/// `--spec-check`: speculative verify/commit must reproduce sequential decoding. Decodes greedily
/// token by token, rewinds to the prefill checkpoint, then replays the same tokens through
/// `verify` windows of 4 with a deliberately wrong draft every third position (forcing
/// rollbacks), comparing each verified row's best candidate with the sequential step.
fn spec_check<B: Backend>(
    b: &B,
    model: &Qwen35Text<B>,
    s: &mut velox_models::qwen3_5::Session<B>,
    ws: &mut velox_models::qwen3_5::Workspace<B>,
    ids: &[u32],
    steps: usize,
    limit: usize,
) -> Result<()> {
    model.advance(b, s, ws, ids, None, &[])?;
    let cp = s.checkpoint(b)?;
    // Sequential reference: (token, logit) after each step.
    let mut want = Vec::new();
    let mut c = model.candidates(b, ws, 1, limit)?[0];
    for _ in 0..steps {
        want.push(c);
        model.advance(b, s, ws, &[c.0], None, &[])?;
        c = model.candidates(b, ws, 1, limit)?[0];
    }
    want.push(c);
    s.restore(b, &cp)?;
    // want[i] is the token generated at step i; the pending anchor starts as want[0].
    let (mut done, mut rounds, mut accepted_total, mut max_err, mut mismatches) =
        (0usize, 0, 0, 0f32, 0);
    while done < steps {
        let mut window = vec![want[done].0];
        for j in 1..4.min(steps - done) {
            let good = want[done + j].0;
            window.push(if (done + j) % 3 == 0 { good + 1 } else { good });
        }
        let rows = model.verify(b, s, ws, &window, 1, limit)?;
        // Row j predicts the token after window[j]; drafts are accepted while they match.
        let mut keep = 1;
        for j in 0..window.len() {
            let got = rows[j][0];
            let reference = want[done + j + 1];
            if got.0 != reference.0 {
                mismatches += 1;
            }
            max_err = max_err.max((got.1 - reference.1).abs() / (1.0 + reference.1.abs()));
            if j + 1 < window.len() && window[j + 1] == got.0 {
                keep += 1;
            } else {
                break;
            }
        }
        model.commit(b, s, ws, keep)?;
        done += keep;
        accepted_total += keep - 1;
        rounds += 1;
    }
    println!(
        "spec-check: {steps} steps in {rounds} rounds ({accepted_total} drafts accepted), \
         top-1 mismatches {mismatches}, max logit rel. err {max_err:.2e}"
    );
    Ok(())
}

/// `--mtp N`: greedy speculative decoding with N MTP drafts per round. Prints the text, the
/// acceptance statistics and the decode rate (the output should match plain greedy decoding).
#[allow(clippy::too_many_arguments)]
fn mtp_generate<B: Backend>(
    b: &B,
    model: &Qwen35Text<B>,
    s: &mut velox_models::qwen3_5::Session<B>,
    ws: &mut velox_models::qwen3_5::Workspace<B>,
    ids: &[u32],
    max_tokens: usize,
    draft_len: usize,
    chunk: usize,
    fe: &Frontend,
    on_phase: &mut dyn FnMut(&str),
) -> Result<()> {
    use velox_engine::spec::MtpDrafter;
    let limit = fe.public_vocab;
    let mut dr = MtpDrafter::new(b, model, s.capacity, chunk, draft_len)?;
    let row0 = s.pos;
    let t0 = Instant::now();
    model.advance_rows(b, s, ws, ids, None, &[], &mut [], &mut |ws, base, t| {
        dr.prefill_chunk(b, model, ws, row0 + base, t, 0, None)
    })?;
    let mut c = model.candidates(b, ws, 1, limit)?[0].0;
    let prefill = t0.elapsed().as_secs_f64();
    on_phase("prefill");
    let t1 = Instant::now();
    let mut out = vec![c];
    let mut drafts = dr.draft(b, model, s, ws, 0, &[], c, limit)?;
    let (mut rounds, mut accepted, mut proposed) = (0usize, 0usize, 0usize);
    while out.len() < max_tokens && !fe.is_eos(c) {
        let mut window = vec![c];
        window.extend(drafts.iter().copied().take(max_tokens - out.len()));
        let p = s.pos;
        let rows = model.verify(b, s, ws, &window, 1, limit)?;
        let mut keep = 1;
        while keep < window.len() && rows[keep - 1][0].0 == window[keep] {
            keep += 1;
        }
        let next = rows[keep - 1][0].0;
        model.commit(b, s, ws, keep)?;
        dr.record(keep - 1, window.len() - 1);
        rounds += 1;
        proposed += window.len() - 1;
        accepted += keep - 1;
        let mut stop = false;
        for &tok in window[1..keep].iter().chain(std::iter::once(&next)) {
            out.push(tok);
            if fe.is_eos(tok) || out.len() >= max_tokens {
                stop = true;
                break;
            }
        }
        if stop {
            break;
        }
        c = next;
        drafts = dr.draft(b, model, s, ws, p, &window[1..keep], c, limit)?;
    }
    let decode = t1.elapsed().as_secs_f64();
    on_phase("decode");
    if out.last().is_some_and(|&t| fe.is_eos(t)) {
        out.pop();
    }
    println!("prompt    {} tokens, prefill {prefill:.2}s", ids.len());
    println!(
        "decode    {} tokens in {decode:.2}s ({:.2} tok/s), {rounds} rounds, accepted {accepted}/{proposed} drafts ({:.0}%), {:.2} tokens/round",
        out.len(),
        out.len() as f64 / decode.max(1e-9),
        100.0 * accepted as f64 / proposed.max(1) as f64,
        out.len() as f64 / rounds.max(1) as f64
    );
    println!("ids       {out:?}");
    println!("text      {:?}", fe.decode(&out)?);
    Ok(())
}

/// `--dflash N`: greedy decoding with DFlash2 block drafts (N per block), verified on the
/// target; the output must equal plain greedy decoding.
#[allow(clippy::too_many_arguments)]
fn dflash_generate<B: Backend>(
    b: &B,
    draft: &crate::drafter::DraftSource,
    art: &Artifact,
    model: &Qwen35Text<B>,
    s: &mut velox_models::qwen3_5::Session<B>,
    ws: &mut velox_models::qwen3_5::Workspace<B>,
    ids: &[u32],
    max_tokens: usize,
    drafts_per_block: usize,
    chunk: usize,
    fe: &Frontend,
    on_phase: &mut dyn FnMut(&str),
) -> Result<()> {
    use velox_engine::spec::DFlashDrafter;
    use velox_models::qwen3_5::DFlashModel;
    let limit = fe.public_vocab;
    let dm: DFlashModel<B> = draft.load(b, art, model.cfg.hidden)?.ok_or_else(|| {
        Error::Config(format!(
            "artifact has no {} component",
            draft.kind.component()
        ))
    })?;
    model.enable_capture(b, ws, &dm.cfg.target_layers)?;
    let mut dr = DFlashDrafter::new(b, &dm, drafts_per_block)?;
    let mut dw = DFlashDrafter::workspace(b, &dm, model, chunk, drafts_per_block, 1)?;
    let row0 = s.pos;
    let t0 = Instant::now();
    model.advance_rows(b, s, ws, ids, None, &[], &mut [], &mut |ws, base, t| {
        dr.prefill_chunk(b, &dm, &mut dw, ws, row0 + base, t)
    })?;
    let mut c = model.candidates(b, ws, 1, limit)?[0].0;
    let prefill = t0.elapsed().as_secs_f64();
    on_phase("prefill");
    let t1 = Instant::now();
    let mut out = vec![c];
    let (mut rounds, mut accepted, mut proposed) = (0usize, 0usize, 0usize);
    let (mut row, mut kept) = (0usize, 0usize);
    let (mut draft_s, mut verify_s, mut commit_s) = (0.0, 0.0, 0.0);
    // VELOX_PROFILE_ROUNDS=a..b brackets those rounds for `ncu --profile-from-start off`.
    let profile_rounds = std::env::var("VELOX_PROFILE_ROUNDS").ok().and_then(|r| {
        let (a, b) = r.split_once("..")?;
        Some(a.parse::<usize>().ok()?..b.parse::<usize>().ok()?)
    });
    while out.len() < max_tokens && !fe.is_eos(c) {
        if let Some(r) = &profile_rounds {
            if rounds == r.start || rounds == r.end {
                b.synchronize()?;
                #[cfg(feature = "cuda")]
                velox_cuda::profiler(rounds == r.start)?;
            }
        }
        let td = Instant::now();
        let (drafts, _) = dr.draft(
            b,
            &dm,
            &mut dw,
            model,
            ws,
            row,
            kept,
            s.pos,
            c,
            limit,
            &velox_engine::Sampler::greedy(),
        )?;
        draft_s += td.elapsed().as_secs_f64();
        let mut window = vec![c];
        window.extend(drafts.iter().copied().take(max_tokens - out.len()));
        let p = s.pos;
        let tv = Instant::now();
        let rows = model.verify(b, s, ws, &window, 1, limit)?;
        verify_s += tv.elapsed().as_secs_f64();
        let mut keep = 1;
        while keep < window.len() && rows[keep - 1][0].0 == window[keep] {
            keep += 1;
        }
        let next = rows[keep - 1][0].0;
        // Commit is timed as submitted, not waited for (like the server): the next draft's
        // submission overlaps it, and its GPU time lands in the next round's drafting.
        let tc = Instant::now();
        model.commit(b, s, ws, keep)?;
        commit_s += tc.elapsed().as_secs_f64();
        rounds += 1;
        proposed += window.len() - 1;
        accepted += keep - 1;
        dr.observe(keep - 1);
        let mut stop = false;
        for &tok in window[1..keep].iter().chain(std::iter::once(&next)) {
            out.push(tok);
            if fe.is_eos(tok) || out.len() >= max_tokens {
                stop = true;
                break;
            }
        }
        if stop {
            break;
        }
        c = next;
        (row, kept) = (p, keep);
    }
    let decode = t1.elapsed().as_secs_f64();
    on_phase("decode");
    if out.last().is_some_and(|&t| fe.is_eos(t)) {
        out.pop();
    }
    println!("prompt    {} tokens, prefill {prefill:.2}s", ids.len());
    println!(
        "decode    {} tokens in {decode:.2}s ({:.2} tok/s), {rounds} rounds, accepted {accepted}/{proposed} drafts ({:.0}%), {:.2} tokens/round, drafting {:.2} ms, verify {:.2} ms, commit {:.2} ms per round",
        out.len(),
        out.len() as f64 / decode.max(1e-9),
        100.0 * accepted as f64 / proposed.max(1) as f64,
        out.len() as f64 / rounds.max(1) as f64,
        draft_s * 1e3 / rounds.max(1) as f64,
        verify_s * 1e3 / rounds.max(1) as f64,
        commit_s * 1e3 / rounds.max(1) as f64
    );
    println!("ids       {out:?}");
    println!("text      {:?}", fe.decode(&out)?);
    Ok(())
}

/// System RAM `--ple-cache-mib auto` leaves free beyond what it expects this process to use: working
/// buffers, checkpoints and the rest of the machine.
const PLE_AUTO_MARGIN_MIB: usize = 6144;

/// `--ple-cache-mib auto`: the system RAM left once everything else this process is told to hold
/// has its share: every model's files (experts live in RAM, side models are parked there while
/// idle) and the context store. At least the default.
fn auto_ple_cache_mib(available_mib: usize, models_mib: usize, context_mib: usize) -> usize {
    available_mib
        .saturating_sub(models_mib + context_mib + context_mib / 16 + PLE_AUTO_MARGIN_MIB)
        .max(velox_models::qwen3_5::DEFAULT_CACHE_MIB)
}

/// Free system RAM: the kernel's estimate, or what a container memory limit leaves if less.
fn available_mib() -> Option<usize> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: usize = info
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))?
        .trim()
        .strip_suffix("kB")?
        .trim()
        .parse()
        .ok()?;
    let cgroup = |f: &str| -> Option<usize> {
        std::fs::read_to_string(format!("/sys/fs/cgroup/{f}"))
            .ok()?
            .trim()
            .parse()
            .ok()
    };
    // `memory.max` reads "max" without a limit, which does not parse.
    let limit = cgroup("memory.max").map(|m| m.saturating_sub(cgroup("memory.current").unwrap_or(0)) >> 20);
    Some((kib >> 10).min(limit.unwrap_or(usize::MAX)))
}

/// MiB of the model files the options name (each path once; a directory's files too), without the
/// n-gram table's own file.
fn model_files_mib(a: &Args) -> usize {
    let paths: std::collections::BTreeSet<&str> = a
        .iter()
        .filter(|(k, _)| {
            *k != "ple-artifact"
                && ["artifact", "gguf", "mmproj", "model-dir"]
                    .iter()
                    .any(|end| k.ends_with(end))
        })
        .map(|(_, v)| v)
        .collect();
    let size = |p: &std::path::Path| std::fs::metadata(p).map_or(0, |m| m.len());
    let bytes: u64 = paths
        .into_iter()
        .map(std::path::Path::new)
        .map(|p| match std::fs::read_dir(p) {
            Ok(dir) => dir.flatten().map(|e| size(&e.path())).sum(),
            Err(_) => size(p),
        })
        .sum();
    (bytes >> 20) as usize
}

/// `--ple-cache-mib N|auto` (default 2048; 0: the whole table; auto: [`auto_ple_cache_mib`]) and
/// `--ple-profile <file>`: how a Qwen4 load holds its n-gram table (a page cache in system RAM
/// over the artifact's files).
pub(crate) fn set_ple_tier(a: &Args) -> Result<()> {
    let profile = a
        .get("ple-profile")
        .filter(|p| !p.is_empty() && *p != "none")
        .map(std::path::PathBuf::from);
    let cache_mib = match (a.get("ple-cache-mib"), available_mib()) {
        (Some("auto"), Some(free)) => {
            let models = model_files_mib(a);
            let context = a.parse("host-context-mib", 24576)?;
            let mib = auto_ple_cache_mib(free, models, context);
            eprintln!(
                "ple cache (auto): up to {mib} MiB of {free} MiB free system RAM (models {models} MiB, context store {context} MiB)"
            );
            mib
        }
        (Some("auto"), None) => velox_models::qwen3_5::DEFAULT_CACHE_MIB,
        _ => a.parse("ple-cache-mib", velox_models::qwen3_5::DEFAULT_CACHE_MIB)?,
    };
    velox_models::qwen3_5::set_ple_tier_options(velox_models::qwen3_5::PleTierOptions {
        cache_mib,
        profile,
    });
    Ok(())
}

/// `--expert-slots N|auto`: `None` for auto (absent, empty or "auto"): as many slots as the
/// memory left after `--vram-margin-mib` holds, which `serve` trims after warm-up so the attention
/// pool keeps `--kv-contexts` full contexts.
pub(crate) fn expert_slots_arg(a: &Args) -> Result<Option<usize>> {
    match a.get("expert-slots") {
        None | Some("") | Some("auto") => Ok(None),
        Some(_) => Ok(Some(a.parse("expert-slots", 0)?)),
    }
}

/// `--cache-lazy auto` reserves slots on cards with less memory than this: those under 32 GB. Bigger ones hold nearly every expert, so little moves.
const LAZY_BELOW: usize = CARD_32G;

/// Least device memory of a 32 GB card: those report a little less than 32 GiB.
pub(crate) const CARD_32G: usize = 30 << 30;

/// Readies a MoE model's routed experts: device slots for the most selected ones in the memory
/// left after `margin_mib` (`--vram-margin-mib`; room for what is still to be allocated), or
/// `--expert-slots`. A dense model is left as is.
pub(crate) fn enable_experts<B: Backend>(
    b: &B,
    model: &mut Qwen35Text<B>,
    a: &Args,
    margin_mib: usize,
) -> Result<()> {
    let slot = model.expert_slot_bytes();
    if slot == 0 {
        return Ok(());
    }
    if model.w.experts.iter().all(|r| r.on_device) {
        // Every expert already lives in device memory (Qwen4): no slots, no cache updates.
        model.enable_experts(b, 0, ExpertPolicy::default())?;
        eprintln!("experts: all {} sets on the device", model.w.experts.len());
        return Ok(());
    }
    b.synchronize()?;
    let free = b.mem_info().map_or(0, |(free, _)| free);
    let margin: usize = a.parse("vram-margin-mib", margin_mib)?;
    // More slots than routed experts would only waste memory.
    let total = match model.cfg.ffn {
        velox_models::qwen3_5::FfnConfig::Moe(m) => m.experts * model.w.experts.len(),
        _ => usize::MAX,
    };
    let slots = (free.saturating_sub(margin << 20) / slot)
        .min(expert_slots_arg(a)?.unwrap_or(usize::MAX))
        .min(total);
    let policy = ExpertPolicy {
        interval: a.parse("cache-interval", ExpertPolicy::default().interval)?,
        moves: a.parse("cache-moves", ExpertPolicy::default().moves)?,
        reads: a.parse("cache-score-reads", u8::from(ExpertPolicy::default().reads))? != 0,
        prompt: a.parse("cache-prompt", ExpertPolicy::default().prompt)?,
        decay: a.parse("cache-decay", ExpertPolicy::default().decay)?,
        gain: a.parse("cache-gain", ExpertPolicy::default().gain)?,
        decode_only: a.parse("cache-decode-only", u8::from(ExpertPolicy::default().decode_only))? != 0,
        asynchronous: a.parse("cache-async", u8::from(ExpertPolicy::default().asynchronous))? != 0,
        lazy: match a.get("cache-lazy") {
            None | Some("") | Some("auto") => b.mem_info().is_some_and(|(_, total)| total < LAZY_BELOW),
            Some(_) => a.parse("cache-lazy", 0u8)? != 0,
        },
    };
    model.enable_experts(b, slots, policy)?;
    let total = model.cfg.layers.len() * model.cfg_experts();
    eprintln!(
        "expert cache: {slots} slots of {:.2} MiB ({:.2} GB, {:.1}% of {total} experts)",
        slot as f64 / (1 << 20) as f64,
        (slots * slot) as f64 / 1e9,
        100.0 * slots as f64 / total.max(1) as f64,
    );
    // Nine slots for ten experts leave the other half room to lend memory (side models, wide steps).
    let half = match a.get("expert-ram") {
        None | Some("") | Some("auto") => slots * 10 >= total * 9,
        Some("half") => true,
        Some("all") => false,
        Some(v) => return Err(Error::Config(format!("--expert-ram {v}: auto, half or all"))),
    };
    if half {
        let freed = model.fix_half_the_experts(b)?;
        eprintln!(
            "experts: half stay on the device for good, {:.2} GB of system RAM freed",
            freed as f64 / 1e9
        );
    }
    if let Some(path) = a.get("expert-profile").filter(|p| !p.is_empty()) {
        let placed = model.expert_profile(b, path.into())?;
        eprintln!("expert profile {path}: {placed} experts placed from it");
    }
    Ok(())
}

/// Bytes of the objects bound under `prefix` (each object once).
fn component_bytes(art: &Artifact, prefix: &str) -> u64 {
    let mut ids = std::collections::BTreeSet::new();
    for (name, b) in art.directory["bindings"].as_object().into_iter().flatten() {
        if !name.starts_with(prefix) {
            continue;
        }
        if let Some(id) = b["object"].as_str() {
            ids.insert(id.to_string());
        }
        for p in b["parts"].as_array().into_iter().flatten() {
            if let Some(id) = p["object"].as_str() {
                ids.insert(id.to_string());
            }
        }
    }
    ids.iter()
        .filter_map(|id| art.object(id))
        .map(|o| o.bytes)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_ple_cache_takes_what_the_models_and_the_context_store_leave() {
        // The chat model alone, then with 14 GiB of side models: the cache shrinks, never below
        // the default.
        assert_eq!(auto_ple_cache_mib(45_000, 20_000, 8_192), 10_152);
        assert_eq!(auto_ple_cache_mib(45_000, 34_000, 8_192), 2_048);
        assert_eq!(auto_ple_cache_mib(1_000, 20_000, 8_192), 2_048);
    }

    #[test]
    fn model_files_count_each_path_once_and_not_the_ngram_table() {
        let dir = std::env::temp_dir().join(format!("velox-model-files-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("ocr")).unwrap();
        let file = |name: &str, mib: usize| {
            let p = dir.join(name);
            std::fs::write(&p, vec![0u8; mib << 20]).unwrap();
            p.to_str().unwrap().to_string()
        };
        let (main, ngram) = (file("main.vi", 3), file("ngram.vi", 4));
        file("ocr/a.bin", 1);
        file("ocr/b.bin", 1);
        let args = [
            "serve",
            "--artifact",
            main.as_str(),
            "--draft-artifact",
            main.as_str(),
            "--ple-artifact",
            ngram.as_str(),
            "--ocr-model-dir",
            dir.join("ocr").to_str().unwrap(),
            "--sam3-artifact",
            "auto",
        ]
        .map(String::from);
        let a = Args::from_args(args.into_iter()).unwrap();
        assert_eq!(model_files_mib(&a), 5);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
