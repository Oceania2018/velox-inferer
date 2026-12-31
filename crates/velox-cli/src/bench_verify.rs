//! `velox bench-verify`: wall time of speculative verify rounds for a batch of sequences
//! (`Qwen35Text::verify_batch` + `commit_batched`) against the same windows verified one sequence
//! at a time (`verify` + `commit`), on synthetic sessions at a fixed context length (timing does
//! not depend on the cache contents). `--prefill N` makes every batched round a mixed step that also
//! feeds N prompt tokens of one more sequence (the serving engine's round while a prompt prefills);
//! `--only batched` skips the one-at-a-time rounds, e.g. for a `VELOX_GPU_TIMING=1` op breakdown;
//! `--dump <file>` writes the batched rounds' top candidates instead of timing (graphs vs
//! `VELOX_NO_GRAPHS=1`); with `--text <file>` the sequences and their windows are that text, and
//! `<dump>.truth` receives the candidates after each window of a fresh session fed the same tokens as
//! one prompt. `--live-before N` puts a queued pass of which N rows of each window are read
//! (`Workspace::set_live`) before every dumped round and commits one row of it: the file must be
//! the same for every N >= 1 (needs a DFlash drafter, whose features the queued pass captures).

use std::process::ExitCode;
use std::time::Instant;

use velox_core::{Backend, Error, KvFormat, Result};
use velox_models::qwen3_5::{PrefillChunk, Qwen35Text, TextConfig, TextWeights, VERIFY_MAX};
use velox_weights::Artifact;

use crate::args::Args;
use crate::select::Selected;

pub fn run(a: &Args) -> Result<ExitCode> {
    match crate::select::backend(a)? {
        Selected::Cpu(b) => bench(&b, a),
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => bench(&b, a),
    }
}

fn bench<B: Backend>(b: &B, a: &Args) -> Result<ExitCode> {
    let path = a
        .get("artifact")
        .ok_or_else(|| Error::Config("--artifact is required".into()))?;
    let n: usize = a.parse("batch", 3)?;
    let m: usize = a.parse("window", 12)?;
    let context: usize = a.parse("context", 13000)?;
    let rounds: usize = a.parse("rounds", 40)?;
    let keep: usize = a.parse("keep", m / 2)?;
    let kv_format = KvFormat::parse(a.get("kv-format").unwrap_or("nvfp4"))?;
    let prefill: usize = a.parse("prefill", 0)?;
    let live_before: usize = a.parse("live-before", 0)?;
    let only_batched = a.get("only") == Some("batched");
    if m == 0 || m > VERIFY_MAX || keep == 0 || keep > m || n == 0 {
        return Err(Error::Config(format!(
            "--window 1..={VERIFY_MAX}, --keep 1..=window, --batch >= 1"
        )));
    }
    let mut art = Artifact::open(path).map_err(|e| Error::Config(e.to_string()))?;
    // As `velox serve`: Qwen4's n-gram table from its own pack.
    if let Some(p) = a.get("ple-artifact") {
        let pack = Artifact::open(p).map_err(|e| Error::Config(e.to_string()))?;
        art.overlay(&pack).map_err(|e| Error::Config(e.to_string()))?;
    }
    crate::generate::set_ple_tier(a)?;
    let cfg = TextConfig::from_json(&art.components()["text"]["config"])?;
    eprintln!("backend {}", b.describe());
    let host = vec!["text/token_embedding".to_string()];
    let w = TextWeights::load_opts(b, &art, &cfg, false, &host, |l| eprint!("\rloading {l}   "))?;
    eprintln!("\nloaded {:.2} GB", w.bytes as f64 / 1e9);
    let mut model = Qwen35Text::new(b, cfg, w);
    let mut ws = model.workspace(b, 2048)?;
    // Verify windows capture DFlash features when the artifact drafts with DFlash2.
    let draft = crate::drafter::DraftSource::from_args(a)?;
    if let Some(dm) = draft.load::<B>(b, &art, model.cfg.hidden)? {
        model.enable_capture(b, &mut ws, &dm.cfg.target_layers)?;
    }
    crate::generate::enable_experts(b, &mut model, a, 2048)?;
    let capacity = context + 37 * n + 2 * rounds * m + 64;
    let mut sessions = Vec::with_capacity(n);
    for _ in 0..n {
        let mut s = model.session_with(b, capacity, kv_format)?;
        s.pos = context;
        sessions.push(s);
    }
    let mut bw = model.batch_workspace(b, n.max(2), m)?;
    if prefill + n * m > ws.max_tokens() {
        return Err(Error::Config(format!(
            "--prefill {prefill} and {n} x {m} window rows exceed the {}-row workspace",
            ws.max_tokens()
        )));
    }
    // The prefilling sequence: the same chunk at the same position every round.
    let mut prefilling = model.session_with(b, context + prefill + 64, kv_format)?;
    let chunk: Vec<u32> = (0..prefill as u32).map(|i| 1000 + i % 5000).collect();
    let window: Vec<u32> = (1..=m as u32).collect();
    let limit = model.cfg.vocab;
    // --distinct true: every sequence its own tokens, so that the windows route to different experts, as
    // unrelated requests do (one shared window reads far fewer).
    let distinct = a.get("distinct") == Some("true");
    let own: Vec<Vec<u32>> = (0..n as u32)
        .map(|i| match distinct {
            true => (0..m as u32).map(|j| 1000 + (i * 64 + j).wrapping_mul(7919) % 50000).collect(),
            false => window.clone(),
        })
        .collect();

    let mut batch_round = |sessions: &mut Vec<_>, ws: &mut _, bw: &mut _| -> Result<()> {
        let mut refs: Vec<&mut _> = sessions.iter_mut().collect();
        let windows: Vec<&[u32]> = own.iter().map(|w| &w[..]).collect();
        if prefill > 0 {
            prefilling.pos = context;
            let chunk = PrefillChunk {
                session: &mut prefilling,
                ids: &chunk,
                positions: None,
                inserts: &[],
                snaps: &mut [],
                candidates: false,
            };
            model.mixed_step(b, chunk, &mut refs, ws, bw, &windows, 8, limit)?;
        } else {
            model.verify_batch(b, &mut refs, ws, bw, &windows, 8, limit)?;
        }
        for s in refs {
            model.commit_batched(b, s, bw, keep)?;
        }
        Ok(())
    };
    let solo_round = |sessions: &mut Vec<_>, ws: &mut _| -> Result<()> {
        for s in sessions.iter_mut() {
            model.verify(b, s, ws, &window, 8, limit)?;
            model.commit(b, s, ws, keep)?;
        }
        Ok(())
    };
    let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
        for _ in 0..3 {
            f()?;
        }
        b.synchronize()?;
        let t = Instant::now();
        for _ in 0..rounds {
            f()?;
        }
        b.synchronize()?;
        Ok(t.elapsed().as_secs_f64() * 1e3 / rounds as f64)
    };
    // --dump <file>: batched rounds only (a replayed step after the first one when graphs are
    // on), every row's top candidates written to <file>. Sequences sit at different positions that
    // advance every round, so a run with graphs and one with `VELOX_NO_GRAPHS=1` write the same
    // file unless a replay reads a recorded position instead of the staged one.
    if let Some(path) = a.get("dump") {
        if n < 2 {
            return Err(Error::Config("--dump needs --batch >= 2".into()));
        }
        let text = match a.get("text") {
            Some(p) => {
                let text = std::fs::read_to_string(p).map_err(|e| Error::Config(format!("{p}: {e}")))?;
                Some(velox_frontend::Frontend::from_artifact(&art, None)?.encode(&text)?)
            }
            None => None,
        };
        // Sequence i's tokens `from ..`, of the text.
        let of_text = |i: usize, from: usize, len: usize| -> Result<Option<Vec<u32>>> {
            let Some(t) = &text else { return Ok(None) };
            let from = 300 * i + from;
            t.get(from..from + len)
                .map(|t| Some(t.to_vec()))
                .ok_or_else(|| Error::Config(format!("--text needs {} tokens, has {}", from + len, t.len())))
        };
        let line = |out: &mut String, at: [usize; 3], row: &[(u32, f32)]| {
            out.push_str(&format!("{} {} {}", at[0], at[1], at[2]));
            for (id, v) in row {
                out.push_str(&format!(" {id}:{:08x}", v.to_bits()));
            }
            out.push('\n');
        };
        // Real prompts, so every row attention reads was written (a fresh cache holds whatever
        // its memory held).
        for (i, s) in sessions.iter_mut().enumerate() {
            s.pos = 0;
            let prompt: Vec<u32> = (0..(context + 37 * i) as u32)
                .map(|j| 1000 + j.wrapping_mul(7919) % 50000)
                .collect();
            let prompt = of_text(i, 0, prompt.len())?.unwrap_or(prompt);
            model.advance(b, s, &mut ws, &prompt, None, &[])?;
        }
        let windows: Vec<Vec<u32>> = (0..n)
            .map(|i| (0..m as u32).map(|j| 1000 + 97 * i as u32 + j).collect())
            .collect();
        let (mut out, mut truth, mut ends) = (String::new(), String::new(), Vec::new());
        for round in 0..rounds {
            if live_before > 0 {
                let wins: Vec<&[u32]> = windows.iter().map(|w| &w[..]).collect();
                let mut refs: Vec<&mut _> = sessions.iter_mut().collect();
                ws.set_live(vec![live_before; n]);
                if !model.verify_batch_queue(b, &mut refs, &mut ws, &wins, 8, limit)? {
                    return Err(Error::Config("--live-before: this batch has no queued pass".into()));
                }
                model.verify_batch_wait(b, &mut ws, &wins, 8, limit)?;
                for s in refs {
                    model.commit_batched(b, s, &bw, 1)?;
                }
            }
            let mut own = Vec::with_capacity(n);
            for (i, s) in sessions.iter().enumerate() {
                own.push(of_text(i, s.pos, m)?.unwrap_or_else(|| windows[i].clone()));
                ends.push((round, i, s.pos + m));
            }
            let wins: Vec<&[u32]> = own.iter().map(|w| &w[..]).collect();
            let mut refs: Vec<&mut _> = sessions.iter_mut().collect();
            let batched = model.verify_batch(b, &mut refs, &mut ws, &mut bw, &wins, 8, limit)?;
            for (i, rows) in batched.iter().enumerate() {
                for (j, row) in rows.iter().enumerate() {
                    line(&mut out, [round, i, j], row);
                }
            }
            for s in refs {
                model.commit_batched(b, s, &bw, keep)?;
            }
        }
        if text.is_some() {
            for (round, i, end) in ends {
                let mut s = model.session_with(b, capacity, kv_format)?;
                let ids = of_text(i, 0, end)?.expect("text given");
                model.advance(b, &mut s, &mut ws, &ids, None, &[])?;
                line(&mut truth, [round, i, m - 1], &model.candidates(b, &mut ws, 8, limit)?);
            }
            let path = format!("{path}.truth");
            std::fs::write(&path, truth).map_err(|e| Error::Config(format!("{path}: {e}")))?;
        }
        std::fs::write(path, out).map_err(|e| Error::Config(format!("{path}: {e}")))?;
        println!("dump: {n} sequences x {m}-token windows, {rounds} rounds -> {path}");
        return Ok(ExitCode::SUCCESS);
    }
    // --bracket batched|solo: brackets two warm rounds of that mode for `ncu --profile-from-start off`.
    if let Some(mode) = a.get("bracket") {
        let mut f: Box<dyn FnMut() -> Result<()>> = match mode {
            "solo" => Box::new(|| solo_round(&mut sessions, &mut ws)),
            _ => Box::new(|| batch_round(&mut sessions, &mut ws, &mut bw)),
        };
        for _ in 0..3 {
            f()?;
        }
        b.synchronize()?;
        #[cfg(feature = "cuda")]
        velox_cuda::profiler(true)?;
        for _ in 0..2 {
            f()?;
        }
        b.synchronize()?;
        #[cfg(feature = "cuda")]
        velox_cuda::profiler(false)?;
        return Ok(ExitCode::SUCCESS);
    }
    if only_batched {
        let batched = time(&mut || batch_round(&mut sessions, &mut ws, &mut bw))?;
        println!(
            "{n} sequences x {m}-token windows at {context} keys (keep {keep}), {prefill} prefill tokens: \n             batched {batched:.2} ms/round"
        );
        return Ok(ExitCode::SUCCESS);
    }
    let solo = time(&mut || solo_round(&mut sessions, &mut ws))?;
    let batched = if n > 1 {
        time(&mut || batch_round(&mut sessions, &mut ws, &mut bw))?
    } else {
        solo
    };
    println!(
        "{n} sequences x {m}-token windows at {context} keys (keep {keep}): batched {batched:.2} ms/round, \
         one at a time {solo:.2} ms/round ({:.2} ms per sequence), speedup {:.2}x",
        solo / n as f64,
        solo / batched
    );
    Ok(ExitCode::SUCCESS)
}
