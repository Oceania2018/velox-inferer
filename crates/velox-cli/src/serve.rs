//! `velox serve`: OpenAI-compatible API over a loaded weight file.

use std::net::TcpListener;
use std::process::ExitCode;
use std::time::Instant;

use velox_core::{Backend, Error, KvFormat, Result, StateFormat};
use velox_engine::{EngineConfig, QwenEngine};
use velox_frontend::Frontend;
use velox_models::qwen3_5::{
    DFlashModel, Qwen35Text, Qwen35Vision, TextConfig, TextWeights, DENSE_ARCHITECTURE,
    MOE_ARCHITECTURE, QWEN4_MOE_ARCHITECTURE,
};
use velox_serve::{residency, ChatEngine, Config, Server, UnimplementedEngine};
use velox_weights::Artifact;

use crate::args::Args;
use crate::select::Selected;

/// Most merged vision tokens per image (32 x 32 px each) before `serve` downscales it.
///
/// 1280 tokens = 1,310,720 px: 1920x1080 becomes 1504x832. At the old 1024 (≈1 Mpx, 1344x768) the
/// ~18 px toolbar icons of a 1080p screenshot shrank under half a token, and look-alike glyphs
/// merged: the planner named the tag icon and pressed the ⋮ beside it. Replaying 13 production
/// requests that had missed (2026-11-04, same artifact): 1024 hit 5/13, 1280 10/13, 2048
/// (unscaled 1920x1088) 10/13, with 40 ordinary clicks unchanged. 1280 costs ~170 more prefill
/// tokens per screenshot than 1024; 2048 costs ~1000.
pub(crate) const DEFAULT_MAX_VISION_TOKENS: u64 = 1280;

/// "; device in use X GiB" (every process, as nvidia-smi counts), when the backend can tell.
fn in_use<B: Backend>(b: &B) -> String {
    b.device_in_use().map_or(String::new(), |used| {
        format!(
            "; device in use {:.2} GiB",
            used as f64 / (1u64 << 30) as f64
        )
    })
}

fn build<B>(b: B, art: &Artifact, a: &Args) -> Result<Box<dyn ChatEngine>>
where
    B: Backend + Send + Sync + 'static,
    B::Buffer: Send + Sync + 'static,
    B::Chunk: Send + Sync + 'static,
{
    let template = match a.get("chat-template") {
        Some(p) => {
            Some(std::fs::read_to_string(p).map_err(|e| Error::Config(format!("{p}: {e}")))?)
        }
        None => None,
    };
    // --vision-artifact: a vision tower shipped as its own file (e.g. an NVFP4 requant, velox
    // vision-requant), loaded in place of the main artifact's. "none" or empty: use the main one.
    let vision_art = match a.get("vision-artifact").filter(|p| !is_none_path(p)) {
        Some(p) => {
            let va = Artifact::open(p).map_err(|e| Error::Config(format!("{p}: {e}")))?;
            if !va.components().contains_key("vision") {
                return Err(Error::Config(format!("{p}: no vision component")));
            }
            Some(va)
        }
        None => None,
    };
    let mut fe = Frontend::from_artifact(art, template)?;
    // Its image size limits come with the tower (preprocessor_config.json).
    if let Some(va) = &vision_art {
        fe.vision_pixels = velox_frontend::vision_pixels(va)?;
    }
    // --max-vision-tokens N (default DEFAULT_MAX_VISION_TOKENS): images with more merged tokens are
    // downscaled to fit (one token covers 32 x 32 pixels), which bounds the vision tower's device
    // workspace. This is the only pixel budget: llm-inference-daemon no longer resizes screenshots.
    let max_vision: u64 = a.parse("max-vision-tokens", DEFAULT_MAX_VISION_TOKENS)?;
    if let Some((lo, hi)) = fe.vision_pixels {
        fe.vision_pixels = Some((lo.min(max_vision * 1024), hi.min(max_vision * 1024)));
    }
    let cfg = TextConfig::from_json(&art.components()["text"]["config"])?;
    // --dflash-drafts N (default 7, ninfer --draft-tokens 7 as deployed): drafts per block. Above 7
    // the drafter switches to a longer block while recent rounds accept nearly everything; in
    // production that proposed more drafts without accepting more (4.03 vs ninfer 4.06 per round).
    let dflash_drafts: usize = a.parse("dflash-drafts", 7)?;
    let draft = crate::drafter::DraftSource::from_args(a)?;
    // A DSpine2 --draft-artifact drafts in place of DFlash2 and MTP.
    let dspine2 = draft.dspine2();
    let use_dflash = dflash_drafts > 0 && dspine2.is_none() && draft.available(art)?;
    let (t0, change) = (Instant::now(), residency::load(b.device_in_use()));
    // With DFlash2 the MTP predictor is never used: skip its weights.
    // Matrices kept in system RAM (ninfer NINFER_HOST_MAPPED_WEIGHTS): the token embedding is
    // only gathered a few rows per step. `--host-weights none` keeps everything on the device.
    let host: Vec<String> = match a.get("host-weights").unwrap_or("text/token_embedding") {
        "none" | "" => Vec::new(),
        list => list.split(',').map(|s| s.trim().to_string()).collect(),
    };
    crate::generate::set_ple_tier(a)?;
    // With DSpine2 the MTP layer is not loaded either.
    let w = TextWeights::load_opts(&b, art, &cfg, !use_dflash && dspine2.is_none(), &host, |line| {
        eprint!("\rloading {line}   ")
    })?;
    eprintln!(
        "\nloaded {:.2} GB to the device and {:.2} GB to system RAM in {:.1}s on {}{}",
        w.bytes as f64 / 1e9,
        w.host_bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64(),
        b.describe(),
        in_use(&b)
    );
    residency::loaded(&model_id(art, a), "chat", w.bytes, w.host_bytes, change, b.device_in_use());
    let engine_cfg = EngineConfig {
        capacity: a.parse("max-context", 32768)?,
        // MoE models with experts in system RAM read each one once per chunk. Qwen3.6-35B-A3B CUA
        // replay, 1024 -> 2048: prefill p50 1.40 -> 1.19 s, decode 128 -> 122 tok/s (fewer expert
        // slots), end to end 2.34 -> 2.08 s; 3072 and 4096 lose more slots than they save.
        // Qwen4-35B-A3B on the laptop 24g: 4096 (as NInfer runs it) prefills 16K at 13.1K vs 12.5K
        // tok/s, but its scratch leaves no room for a full 64K attention pool. On the 32 GB
        // desktop a cold 24K prompt takes 11 to 15% less than at 2048, for about 0.9 GB.
        chunk: a.parse(
            "prefill-chunk",
            default_chunk(
                matches!(cfg.ffn, velox_models::qwen3_5::FfnConfig::Moe(_)),
                b.mem_info().map(|(_, total)| total),
            ),
        )?,
        default_max_tokens: a.parse("default-max-tokens", 4096)?,
        enable_thinking: a.get("enable-thinking").is_some_and(|v| v == "true"),
        // --force-tool-call on|off (default off): requests that offer tools answer with a tool
        // call only, as ninfer's tool-call grammar does.
        force_tool_call: a.get("force-tool-call").is_some_and(|v| v == "on"),
        // --stream-content on|off (default on): streaming requests get their text as it is
        // generated rather than with the tool call at the end.
        stream_content: a.get("stream-content").is_none_or(|v| v != "off"),
        // --ctx-checkpoints N (ninfer's name): with the host store, superseded history points kept
        // per request chain (default 1, as ninfer is deployed; 0: unbounded); with
        // --ctx-checkpoint-store device, checkpoints per lane (default 8).
        max_checkpoints: a.parse("ctx-checkpoints", 8)?,
        chain_superseded: match a.parse("ctx-checkpoints", 1)? {
            0 => usize::MAX,
            n => n,
        },
        // --ctx-checkpoint-store host|device (default host: system RAM).
        host_checkpoints: a.get("ctx-checkpoint-store").is_none_or(|v| v != "device"),
        // --ctx-checkpoint-skip-media-tail on|off (default on).
        skip_media_tail: a
            .get("ctx-checkpoint-skip-media-tail")
            .is_none_or(|v| v != "off"),
        // --host-context-mib N (ninfer's name): system RAM for prefixes any request can resume,
        // pinned at startup (default 24 GiB, as the production ninfer).
        host_context_bytes: a.parse::<usize>("host-context-mib", 24576)? << 20,
        // --kv-paging on|off (default on): lanes' attention caches in virtual memory, backed as
        // they grow, with identical prefix chunks shared between lanes.
        kv_paging: a.get("kv-paging").is_none_or(|v| v != "off"),
        // --kv-capacity N|auto (ninfer's name; default auto): tokens of attention cache in the pool
        // the lanes share, created at startup; auto takes what device memory leaves after the
        // weights, workspaces, graph budget and --vram-headroom-mib.
        kv_capacity: match a.get("kv-capacity") {
            None | Some("auto") => None,
            Some(_) => Some(a.parse("kv-capacity", 0)?),
        },
        // --kv-resident N (env VELOX_KV_RESIDENT_TOKENS; default off): paged Qwen4 caches keep
        // the attention K/V of the last N rows on the device and move older rows to pinned host
        // memory; 0 or a window covering the capacity keeps everything on the device.
        kv_resident: match a
            .get("kv-resident")
            .map(str::to_string)
            .or_else(|| std::env::var("VELOX_KV_RESIDENT_TOKENS").ok())
        {
            None => None,
            Some(v) => match v.trim().parse::<usize>() {
                Ok(0) => None,
                Ok(n) => Some(n),
                Err(_) => {
                    return Err(Error::Config(format!("--kv-resident: not a token count: {v}")));
                }
            },
        },
        // --vram-headroom-mib N (default 1024, as ninfer): device memory left free at startup.
        vram_headroom: a.parse::<usize>("vram-headroom-mib", 1024)? << 20,
        side_request_bytes: a
            .get("ocr-model-dir")
            .filter(|p| !is_none_path(p))
            .map_or(0, |_| crate::serve_ocr::REQUEST_BYTES),
        // --vram-budget-mib N: device memory in use (every process, as nvidia-smi counts) once
        // started, graph budget included; the attention pool gets the rest. Overrides the headroom.
        vram_budget: match a.get("vram-budget-mib") {
            None => None,
            Some(_) => Some(a.parse::<usize>("vram-budget-mib", 0)? << 20),
        },
        // --graph-mib N (default 256): device memory recorded CUDA graphs may hold (a 6-way
        // stress run of production sessions recorded 129 graphs in 0.15 GB).
        graph_budget: a.parse::<usize>("graph-mib", 256)? << 20,
        // --kv-contexts N (default 2): with experts in system RAM and --expert-slots auto, the
        // attention pool keeps room for N full-length contexts; every other byte holds experts.
        expert_kv_contexts: if crate::generate::expert_slots_arg(a)?.is_none() {
            a.parse("kv-contexts", 2)?
        } else {
            0
        },
        // --ctx-lrfu-lambda F: LRFU decay per request of that store (0: LRU).
        lrfu_lambda: a.parse("ctx-lrfu-lambda", 0.1)?,
        // --ctx-pin-roots N (default 10; 0: off): the N most common roots (system prompts at
        // least three conversations used, referenced within the last 4096 requests) are evicted
        // from that store only after everything else, so an agent type that comes back every
        // 10-20 minutes resumes its system prompt from RAM instead of disk or a prefill.
        ctx_pin_roots: a.parse::<usize>("ctx-pin-roots", 10)?,
        // --host-state-dtype f32|bf16|nvfp4 (ninfer's name and default: bf16): storage of the
        // recurrent states the context store keeps; lanes always run on f32 state.
        host_state_format: StateFormat::parse(a.get("host-state-dtype").unwrap_or("bf16"))?,
        // --device-state-dtype f32|bf16|nvfp4 (default f32): storage of the device checkpoints
        // (lane heads and spares); bf16 halves them at the context store's rounding.
        device_state_format: StateFormat::parse(a.get("device-state-dtype").unwrap_or("f32"))?,
        // --disk-context-mib N (default 4096; 0: off), --disk-context-roots N (default 10) and
        // --disk-context-dir DIR: NVMe copies of at most N common roots (system prompts at least
        // three conversations used, the most used first; fewer when fewer are), kept across
        // restarts so a cold start resumes them instead of prefilling (CUA: 15.5 s -> 1.4 s on the
        // RTX 5060 Ti). Nothing else is written. Mount DIR on a volume to keep it across container
        // rebuilds.
        disk_context_bytes: a.parse::<u64>("disk-context-mib", 4096)? << 20,
        disk_context_roots: a.parse::<usize>("disk-context-roots", 10)?,
        disk_context_dir: match a.get("disk-context-dir") {
            Some(d) => d.into(),
            None => std::env::var_os("XDG_CACHE_HOME")
                .map(std::path::PathBuf::from)
                .or_else(|| {
                    std::env::var_os("HOME").map(|h| std::path::Path::new(&h).join(".cache"))
                })
                .unwrap_or_else(std::env::temp_dir)
                .join("velox/disk-context"),
        },
        // Records outlive the process, kept per model artifact, kernel variant and build (a restart
        // resumes system prompts and tasks from disk instead of prefilling them).
        disk_context_tag: Some(format!(
            "{}-{}",
            art.artifact_id
                .iter()
                .map(|x| format!("{x:02x}"))
                .collect::<String>(),
            velox_variant::INFO.id
        )),
        // --max-concurrency N: lanes decoding at once (default 6, as ninfer on this machine).
        lanes: a.parse("max-concurrency", 6)?,
        mtp_drafts: a.parse("mtp-drafts", 7)?,
        dflash_drafts,
        dspine2,
        // --dflash-short N (default 7): drafts of the short block requests start with; set to
        // --dflash-drafts to draft that many every round (no adaptation).
        dflash_short: a.parse("dflash-short", velox_engine::spec::ADAPT_LOW)?,
        // --draft-tau T (default 0, off): a lane verifies the drafts the drafter is sure of, the
        // leading ones whose pick probabilities multiply to at least T (DFlash lanes verifying
        // alone; DSpine2 lanes alone or together).
        // Qwen4-35B-A3B with DFlash2 gains from 0.3; Qwen3.8-27B with DSpine (15 drafts) lost 37%
        // decode on a CUA session at 0.3, so it stays opt-in.
        draft_tau: a.parse("draft-tau", 0.0f32)?,
        kv_format: KvFormat::parse(a.get("kv-format").unwrap_or("nvfp4"))?,
        // --score-branch-rows N (ninfer's name and default: 100; 0 rejects rank questions):
        // System One rank candidates scored per forward pass, at most 512.
        score_rows: match a.parse("score-branch-rows", 100)? {
            n if n <= velox_serve::systemone::MAX_RANK_CANDIDATES => n,
            n => {
                return Err(Error::Config(format!(
                    "--score-branch-rows {n}: at most {}",
                    velox_serve::systemone::MAX_RANK_CANDIDATES
                )))
            }
        },
        // --score-pass-rows N (default 0 = --score-branch-rows x 6): tokens of one scoring pass,
        // capped at the prefill chunk. Raise it for requests with many questions.
        score_pass_rows: a.parse("score-pass-rows", 0)?,
    };
    // --sam3-artifact <.vi|auto>; "none" or empty (the default): not loaded. Resolved before the
    // models load, so a failed download stops the start early.
    let sam3_path = a
        .get("sam3-artifact")
        .filter(|p| !p.is_empty() && *p != "none")
        .map(crate::fetch::sam3_artifact)
        .transpose()?;
    let vision = if (vision_art.is_some() || art.components().contains_key("vision"))
        && a.get("vision").is_none_or(|v| v != "false")
    {
        let (t1, change) = (Instant::now(), residency::load(b.device_in_use()));
        let v = Qwen35Vision::load(&b, vision_art.as_ref().unwrap_or(art), cfg.hidden)?;
        eprintln!(
            "vision tower loaded ({:.2} GB) in {:.1}s{}{}",
            v.bytes as f64 / 1e9,
            t1.elapsed().as_secs_f64(),
            if vision_art.is_some() { " from --vision-artifact" } else { "" },
            in_use(&b)
        );
        residency::loaded("vision tower", "chat_vision", v.bytes, 0, change, b.device_in_use());
        Some(v)
    } else {
        None
    };
    let dflash = if use_dflash {
        let (t2, change) = (Instant::now(), residency::load(b.device_in_use()));
        let d: Option<DFlashModel<_>> = draft.load(&b, art, cfg.hidden)?;
        if let Some(d) = &d {
            if dflash_drafts + 1 > d.cfg.max_block {
                return Err(Error::Config(format!(
                    "--dflash-drafts {dflash_drafts}: the {} drafter was trained on blocks of {}",
                    draft.kind.component(),
                    d.cfg.max_block
                )));
            }
            eprintln!(
                "{} drafter loaded ({:.2} GB, {} drafts per block, window {}) in {:.1}s{}",
                draft.kind.component(),
                d.bytes as f64 / 1e9,
                dflash_drafts,
                d.context_window(),
                t2.elapsed().as_secs_f64(),
                in_use(&b)
            );
            residency::loaded(draft.kind.component(), "chat_drafter", d.bytes, 0, change, b.device_in_use());
        }
        d
    } else {
        None
    };
    let mut model = Qwen35Text::new(&b, cfg, w);
    // The engine's sessions and workspaces are allocated after this: a larger default margin
    // (1.5 GiB at 1024-token prefill chunks peaks at 15.5 of 16 GB on the Qwen3.6-35B-A3B CUA
    // replay; 1 GiB left 0.4 GB), growing with the chunk (about 0.55 GiB per 1024 tokens).
    // With the elastic workspace (see `velox_engine::elastic_head_rows`) the wide buffers' rows
    // past the head borrow these slots instead, and the margin keeps the rest that grows with the
    // chunk (kernel and MoE scratch, about a quarter). The memory budget trims the slots if it
    // falls short.
    let chunk = engine_cfg.chunk.max(1024);
    let per_1024 = match velox_engine::elastic_head_rows() {
        h if h > 0 && h < chunk => 9.0 / 64.0,
        _ => 9.0 / 16.0,
    };
    let margin = 1536 + ((chunk - 1024) as f64 * per_1024) as usize;
    crate::generate::enable_experts(&b, &mut model, a, margin)?;
    // The models WeMM replaced. Older compose files still pass their paths, and a node that rebuilds
    // before its compose file is updated must still start: warn and go on without them.
    for (flag, model) in [
        ("embed-artifact", "Qwen3-Embedding"),
    ] {
        if a.get(flag).is_some_and(|p| !is_none_path(p)) {
            eprintln!(
                "warning: --{flag} ignored: {model} was removed; --wemm-artifact serves embeddings and System One prefilters"
            );
        }
    }
    // --clip-artifact: FG-CLIP 2 (velox import-fgclip2) for System One
    // prefilter and image embeddings.
    // "none" or empty: no image-text model (compose passes the flag unconditionally).
    let clip = match a.get("clip-artifact").filter(|p| !is_none_path(p)) {
        Some(p) => {
            let (t3, change) = (Instant::now(), residency::load(b.device_in_use()));
            let ca = Artifact::open(p).map_err(|e| Error::Config(format!("{p}: {e}")))?;
            let model = velox_models::fgclip2::FgClip2::load(&b, &ca)?;
            let tokenizer = velox_frontend::clip::ClipTokenizer::from_artifact(&ca)?;
            eprintln!(
                "fgclip2 loaded ({:.2} GB) in {:.1}s{}",
                model.bytes as f64 / 1e9,
                t3.elapsed().as_secs_f64(),
                in_use(&b)
            );
            residency::loaded("fgclip2", "image_ranking", model.bytes, 0, change, b.device_in_use());
            Some(velox_engine::Clip::new(model, tokenizer))
        }
        None => None,
    };
    // --wemm-artifact: WeMM-Embedding (velox import-wemm) for /v1/embeddings, text and images.
    // "none" or empty: not loaded.
    let wemm = match a.get("wemm-artifact").filter(|p| !is_none_path(p)) {
        Some(p) => Some(load_wemm(&b, p, a, "wemm-")?),
        None => None,
    };
    // --rerank-artifact: Qwen3-VL-Reranker (velox import-qwen3-vl-reranker) judging System One
    // rank and each_image noul questions. "none" or empty: no reranker.
    let rerank = match a.get("rerank-artifact").filter(|p| !is_none_path(p)) {
        Some(p) => {
            let (t5, change) = (Instant::now(), residency::load(b.device_in_use()));
            let ra = Artifact::open(p).map_err(|e| Error::Config(format!("{p}: {e}")))?;
            let model = velox_models::qwen3_vl_rerank::Qwen3VlRerank::load(&b, &ra)?;
            let tokenizer = velox_frontend::rerank::RerankTokenizer::from_artifact(&ra)?;
            let id = ra.name().map(String::from).unwrap_or_else(|| "reranker".into());
            eprintln!(
                "{id} loaded ({:.2} GB on the device, {:.2} GB in system RAM) in {:.1}s{}",
                model.bytes as f64 / 1e9,
                model.host_bytes as f64 / 1e9,
                t5.elapsed().as_secs_f64(),
                in_use(&b)
            );
            residency::loaded(&id, "reranker", model.bytes, model.host_bytes, change, b.device_in_use());
            Some(velox_engine::Reranker::new(model, tokenizer, id))
        }
        None => None,
    };
    // --text-rerank-artifact: Qwen3-Reranker (velox import-qwen3-reranker), the judge of System
    // One's text score questions that ask for "rerank". "none" or empty: none.
    let text_rerank = match a.get("text-rerank-artifact").filter(|p| !is_none_path(p)) {
        Some(p) => {
            let (t6, change) = (Instant::now(), residency::load(b.device_in_use()));
            let ra = Artifact::open(p).map_err(|e| Error::Config(format!("{p}: {e}")))?;
            let model = velox_models::qwen3_vl_rerank::Qwen3VlRerank::load(&b, &ra)?;
            if model.vision.is_some() {
                return Err(Error::Config(format!("{p}: --text-rerank-artifact takes a text reranker (import-qwen3-reranker)")));
            }
            let tokenizer = velox_frontend::rerank::RerankTokenizer::from_artifact(&ra)?;
            let id = ra.name().map(String::from).unwrap_or_else(|| "text-reranker".into());
            eprintln!(
                "{id} loaded ({:.2} GB on the device, {:.2} GB in system RAM) in {:.1}s{}",
                model.bytes as f64 / 1e9,
                model.host_bytes as f64 / 1e9,
                t6.elapsed().as_secs_f64(),
                in_use(&b)
            );
            residency::loaded(&id, "text_reranker", model.bytes, model.host_bytes, change, b.device_in_use());
            Some(velox_engine::Reranker::new(model, tokenizer, id))
        }
        None => None,
    };
    // --flexglue-artifact: FlexGlue (velox import-flexglue) for /v1/image-match. "none" or empty:
    // not loaded.
    let matcher = match a.get("flexglue-artifact").filter(|p| !is_none_path(p)) {
        Some(p) => {
            let (t, change) = (Instant::now(), residency::load(b.device_in_use()));
            let fa = Artifact::open(p).map_err(|e| Error::Config(format!("{p}: {e}")))?;
            let model = velox_models::flexglue::FlexGlue::load(&b, &fa)?;
            eprintln!(
                "flexglue loaded ({:.2} GB) in {:.1}s{}",
                model.bytes as f64 / 1e9,
                t.elapsed().as_secs_f64(),
                in_use(&b)
            );
            residency::loaded("flexglue", "image_matching", model.bytes, 0, change, b.device_in_use());
            Some(velox_engine::Matcher::new(model, "flexglue".into()))
        }
        None => None,
    };
    // SAM 3.1's point path (velox import-sam3) on POST /segment_measure.
    let sam3 = match sam3_path {
        Some(p) => {
            let (t7, change) = (Instant::now(), residency::load(b.device_in_use()));
            let sa = Artifact::open(&p)
                .map_err(|e| Error::Config(format!("{}: {e}", p.display())))?;
            let m = velox_models::sam3::Sam3::load(&b, &sa)?;
            // Warm-up: kernels load and its workspace is allocated before the first request.
            let s = m.cfg.image;
            m.run(&b, &vec![0f32; 3 * s * s], s as f32 / 2.0, s as f32 / 2.0, None)?;
            eprintln!(
                "sam3.1 loaded ({:.2} GB weights on the device, warmed) in {:.1}s{}",
                m.bytes as f64 / 1e9,
                t7.elapsed().as_secs_f64(),
                in_use(&b)
            );
            residency::loaded("sam3.1", "segmentation", m.bytes, 0, change, b.device_in_use());
            Some(m)
        }
        None => None,
    };
    let side = velox_engine::SideModels { clip, wemm, rerank, text_rerank, matcher, sam3 };
    Ok(Box::new(QwenEngine::with_side_models(
        b, model, vision, dflash, side, fe, engine_cfg,
    )?))
}

/// WeMM-Embedding from `path`, with `--{prefix}model-id` and `--{prefix}max-image-tokens`. Its audio tower is left
/// out unless `--{prefix}audio true`: audio embeddings match poorly.
pub(crate) fn load_wemm<B: Backend>(b: &B, path: &str, a: &Args, prefix: &str) -> Result<velox_engine::Multimodal<B>> {
    let (t, change) = (Instant::now(), residency::load(b.device_in_use()));
    let art = Artifact::open(path).map_err(|e| Error::Config(format!("{path}: {e}")))?;
    let audio = a.get(&format!("{prefix}audio")) == Some("true");
    let model = velox_models::wemm::Wemm::load(b, &art, audio)?;
    let tokenizer = velox_frontend::wemm::WemmTokenizer::from_artifact(&art)?;
    // Model ids are lowercase everywhere (Floxi routes them by name): the artifact's own name
    // (e.g. "WeMM-Embedding-Omni-0.9B") and a --model-id flag are both lowercased.
    let id = a
        .get(&format!("{prefix}model-id"))
        .map(String::from)
        .or_else(|| art.name().map(String::from))
        .unwrap_or_else(|| "multimodal-embedding".into())
        .to_ascii_lowercase();
    eprintln!(
        "{id} loaded ({:.2} GB of weights; the {:.2} GB token table is read from disk as used; {}) in {:.1}s{}",
        model.bytes as f64 / 1e9,
        model.table_bytes as f64 / 1e9,
        if model.audio.is_some() { "text, images and audio" } else { "text and images" },
        t.elapsed().as_secs_f64(),
        in_use(b)
    );
    residency::loaded(&id, "embedding", model.bytes, model.host_bytes, change, b.device_in_use());
    let cap = a.parse(&format!("{prefix}max-image-tokens"), 1024usize)?;
    Ok(velox_engine::Multimodal::new(model, tokenizer, id, cap)?)
}

/// The chat model's name: `--model-id`, else the artifact's.
fn model_id(art: &Artifact, a: &Args) -> String {
    a.get("model-id").map(String::from).or_else(|| art.name().map(String::from)).unwrap_or_else(|| "velox".into())
}

/// "none", empty, or a path whose file name is "none" (compose passes `/models/${VAR}`).
pub(crate) fn is_none_path(p: &str) -> bool {
    p.is_empty() || std::path::Path::new(p).file_name().is_some_and(|n| n == "none")
}

pub fn run(a: &Args) -> Result<ExitCode> {
    let path = a
        .get("artifact")
        .ok_or_else(|| Error::Config("--artifact <file.vi|file.ninfer> is required".into()))?;
    let mut art = Artifact::open(path).map_err(|e| Error::Config(e.to_string()))?;
    // --ple-artifact: a binding pack (velox extract; e.g. Qwen4's NF4 n-gram table, published as
    // its own file) overlaid on --artifact. "none" or empty: none.
    if let Some(p) = a.get("ple-artifact").filter(|p| !is_none_path(p)) {
        let pack = Artifact::open(p).map_err(|e| Error::Config(format!("{p}: {e}")))?;
        art.overlay(&pack)
            .map_err(|e| Error::Config(format!("{p}: {e}")))?;
    }
    let art = art;
    let architecture = art.components()["text"]["config"]
        .get("architectures")
        .and_then(|v| v.get(0))
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let model_id = model_id(&art, a);
    let host = a.get("host").unwrap_or("0.0.0.0");
    let port: u16 = a.parse("port", 8010)?;
    let profile = crate::select::profile(a)?.map_or("unknown", |p| p.id);

    // --asr-gguf / --asr-mmproj / --asr-tokenizer (and --asr-kv-rows, --asr-max-batch, ...: the
    // serve-asr flags with an asr- prefix): Qwen3-ASR on its own engine thread in this process,
    // answering /v1/chat/completions for --asr-model-id (default qwen3-asr-1.7b). One CUDA context
    // for both models instead of a second process. Loaded first, so the chat engine's
    // --vram-budget-mib (device memory in use, every process) already counts it.
    let mut side: Vec<std::sync::Arc<dyn velox_serve::SideService>> = Vec::new();
    if let Some(o) = crate::serve_asr::AsrOpts::from_args(a, "asr-")? {
        let t = Instant::now();
        let asr = crate::serve_asr::AsrService::start(crate::select::backend(a)?, o)?;
        eprintln!(
            "{} ready in {:.1}s (beside the chat model)",
            velox_serve::SideService::model_id(&asr),
            t.elapsed().as_secs_f64()
        );
        side.push(std::sync::Arc::new(asr));
    }
    // --tts-model-dir (and --tts-precision q8|nvfp4|bf16|exact, --tts-kv-format, --tts-tokenizer,
    // --tts-model-id): Qwen3-TTS beside the chat model, answering POST /v1/audio/speech. Also
    // loaded before the chat engine, for the same --vram-budget-mib accounting.
    if let Some(o) = crate::serve_tts::TtsOpts::from_args(a)? {
        let t = Instant::now();
        let tts = crate::serve_tts::TtsService::start(crate::select::backend(a)?, o)?;
        eprintln!(
            "{} ready in {:.1}s (beside the chat model)",
            velox_serve::SideService::model_id(&tts),
            t.elapsed().as_secs_f64()
        );
        side.push(std::sync::Arc::new(tts));
    }

    // --ocr-model-dir (and --ocr-model-id): OpenOCR v2 on its own engine thread, answering POST
    // /ocr/recognize/json. Also loaded before the chat engine.
    if let Some(dir) = a.get("ocr-model-dir").filter(|p| !is_none_path(p)) {
        let t = Instant::now();
        let id = a.get("ocr-model-id").unwrap_or("openocr-v2");
        let ocr = crate::serve_ocr::OcrService::start(crate::select::backend(a)?, dir.into(), id.into())?;
        eprintln!("{id} ready in {:.1}s (beside the chat model)", t.elapsed().as_secs_f64());
        side.push(std::sync::Arc::new(ocr));
    }

    let engine: Box<dyn ChatEngine> =
        if architecture == DENSE_ARCHITECTURE
            || architecture == MOE_ARCHITECTURE
            || architecture == QWEN4_MOE_ARCHITECTURE
        {
            match crate::select::backend(a)? {
                Selected::Cpu(b) => build(b, &art, a)?,
                #[cfg(feature = "cuda")]
                Selected::Cuda(b) => build(b, &art, a)?,
            }
        } else {
            eprintln!(
                "note: no velox execution path for {architecture}; chat requests will answer 501"
            );
            Box::new(UnimplementedEngine {
                architecture: architecture.clone(),
            })
        };
    // As many concurrent generations as engine lanes (more wait for one here).
    let cfg = Config {
        model_id: model_id.clone(),
        max_concurrency: a.parse("max-concurrency", 6u32)?,
        info: vec![
            ("variant".into(), velox_variant::INFO.id.into()),
            ("branch".into(), velox_variant::INFO.branch.into()),
            ("profile".into(), profile.into()),
            ("container".into(), art.container.to_string()),
            ("artifact".into(), file_name(&art.path)),
            (
                "ple_artifact".into(),
                a.get("ple-artifact")
                    .filter(|p| !is_none_path(p))
                    .map_or_else(String::new, |p| file_name(std::path::Path::new(p))),
            ),
            (
                "vision_artifact".into(),
                a.get("vision-artifact")
                    .filter(|p| !is_none_path(p))
                    .map_or_else(String::new, |p| file_name(std::path::Path::new(p))),
            ),
        ],
    };
    let listener = TcpListener::bind((host, port))
        .map_err(|e| Error::Config(format!("bind {host}:{port}: {e}")))?;
    // The weights in use by file name (the container version alone says nothing about them).
    let draft = [
        "ple-artifact",
        "vision-artifact",
        "draft-artifact",
        "clip-artifact",
        "rerank-artifact",
        "text-rerank-artifact",
        "wemm-artifact",
        "flexglue-artifact",
        "asr-gguf",
    ]
    .iter()
    .filter_map(|k| a.get(k))
    .filter(|p| !is_none_path(p))
    .map(|p| format!(" + {}", file_name(std::path::Path::new(p))))
    .collect::<String>();
    eprintln!(
        "listening on http://{host}:{port} | model {model_id} ({architecture}, {}{draft}, {}) | variant {} | profile {profile} | {}",
        file_name(&art.path),
        art.container,
        velox_variant::INFO.id,
        velox_serve::build_info::describe()
    );
    Server::with_side(cfg, engine, side)
        .serve(listener)
        .map_err(|e| Error::Backend(e.to_string()))?;
    Ok(ExitCode::SUCCESS)
}

/// The last component of `path` (the whole path when it has none).
/// `--prefill-chunk` when it is not given: a MoE model takes 4096 on cards of 32 GB and up (`total`
/// device bytes, which such a card reports a little below 32 GiB) and 2048 on smaller ones, whose
/// memory the larger scratch would take from the experts.
fn default_chunk(moe: bool, total: Option<usize>) -> usize {
    match moe {
        true if total.is_some_and(|t| t >= crate::generate::CARD_32G) => 4096,
        true => 2048,
        false => 512,
    }
}

pub(crate) fn file_name(path: &std::path::Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    )
}

#[cfg(test)]
mod tests {
    use super::default_chunk;

    #[test]
    fn default_chunk_follows_the_card() {
        let mib = |m: usize| Some(m << 20);
        // As the RTX 5090 desktop (32 GB), an RTX PRO 6000, a 24 GB and a 16 GB card report.
        assert_eq!(default_chunk(true, mib(32_606)), 4096);
        assert_eq!(default_chunk(true, mib(97_887)), 4096);
        assert_eq!(default_chunk(true, mib(24_463)), 2048);
        assert_eq!(default_chunk(true, mib(16_311)), 2048);
        assert_eq!(default_chunk(true, None), 2048);
        assert_eq!(default_chunk(false, mib(32_606)), 512);
    }
}
