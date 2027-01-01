//! `velox` command line.

mod args;
mod asr;
mod bench;
mod bench_verify;
mod clip;
mod vision_check;
mod vision_requant;
mod drafter;
mod fetch;
mod flexglue;
mod generate;
mod openocr;
mod serve_ocr;
mod profile;
mod prompt_debug;
mod qwen4;
mod rerank;
mod replay;
mod sam3;
mod select;
mod serve;
mod serve_asr;
mod serve_tts;
mod serve_wemm;
mod tts;
mod weights;
mod wemm;

use std::process::ExitCode;

use velox_core::plan::{self, ModelSpec, PlanRequest};
use velox_core::profile::CATALOG;
use velox_core::{Op, Result};

use args::Args;
use select::Selected;

const USAGE: &str = "\
velox - velox-inferer command line

USAGE: velox <command> [options]

COMMANDS:
  version                 Build identity (commit, ref, build time) and the latest changes, as JSON
  devices                 Detected GPUs, their profiles and the branch tuned for each
  profiles                Hardware catalog
  variant                 Variant compiled into this build and its native ops
  plan                    VRAM plan for a model on a profile
      --model <name>        tiny | llama-3.1-8b | qwen3-32b   (default llama-3.1-8b)
      --profile <id>        default: detected device or VELOX_PROFILE
      --weight-bits <f>     average stored bits per weight   (default 16)
      --kv-bits <n>         KV cache bits per element        (default 16)
      --sequences <n>       concurrent sequences             (default 1)
  selftest                Conformance suite against the CPU reference
                          [--suite qwen4-ops] (only the Qwen4 QSA cache / PLE op cases)
                          [--suite image] (only the image resizing cases: exact, takes a second)
  bench-qsa               qsa_select + attention_sparse at prefill/decode widths
      --tokens 1,2048 --pos0 12288 --budget 2048 --kv-format fp8
  bench-hc                hyper-connection pre-mix: unfused ops vs fused hc_lo + hc_mix_up
  bench-gated             GDN gated norm + out projection: two ops vs the fused call
      --tokens 1,8,16 --streams 4 --dim 2048 --rank 256 --iters 100 (best of 7 rounds)
  bench                   Synthetic decoder-stack benchmark
      --model <name>        shape preset (default llama-3.1-8b)
      --layers <n>          layers to instantiate (default 2)
      --context <n>         cached tokens before measuring (default 1024)
      --prefill <n>         prefill chunk to time (default 128)
      --iters <n>           timed iterations (default 20)
  bench-linear            Time one linear at a model shape with random stored weights
      --format <name>       nvfp4 | fp8 | bf16 | q4 | q8 | iq3 | ggml_<type> ... (default nvfp4)
      --n <rows> --k <cols> default 17408 x 5120 (Qwen3.8 MLP gate)
      --m <list>            token counts, comma separated (default 1,4,16,128,512)
      --act <a16|a8|a4>     activation policy (default a16); --divisor <f> for a4 (default 500)
      --iters <n>           timed iterations (default 20)
  bench-moe               Time moe_experts over a bank of random experts in system RAM, a share
                          of each row's experts in device slots (Qwen3.8-Flash-Next geometry)
      --gate <ggml_type> (ggml_iq2_s) --down <ggml_type> (ggml_q2_0) --experts 512 --width 640
      --hidden 2560 --k 10 --rows <list> (1,4,16,128) --resident <list> (0,0.5,1) --iters 64
      [--pool <n>] (rows pick from n experts) [--a4 true] (NVFP4 activations)
      [--shared true] (with routing and the shared expert's down, experts <= 512)
  bench-gdn               Time one gated_delta_net at a model head geometry with random inputs
      --k-heads <n> --v-heads <n> --k-dim <n> --v-dim <n>  default 16/48 heads, 128/128 (Qwen3.8)
      --tokens <list>       token counts, comma separated (default 1,8,64,512)
      --iters <n>           timed iterations (default 50)
      --windows <n>         time gated_delta_net_windows + conv1d_silu_windows (System One
                            scoring) over n windows of each token count instead
  bench-attn              Time causal attention over a KV cache in each storage format
      --heads <n> --kv-heads <n> --head-dim <n>  default 24/4, 256 (Qwen3.8)
      --pos0 <n> (16384) --tokens <list> (1,8,16) --kv-format <list> (f32,bf16,fp8,nvfp4) --iters <n> (50)
      --window <n>          time attention_windows (System One scoring windows, f32 K/V) instead
  bench-pool-attn         Time attention_ranges over a KV pool per storage format (decode / prefill)
      [--heads 16] [--kv-heads 8] [--head-dim 128] [--kv-format f32,bf16,fp8,nvfp4] [--iters 50]
  bench-verify            Time batched speculative verify rounds against one sequence at a time
      --artifact <path> --batch <n> (3) --window <n> (12) --context <n> (13000) --rounds <n> (40)
      [--keep <n>] [--kv-format nvfp4] [--prefill <n>] (mixed rounds) [--distinct true] [--only batched]
      [--dump <file> [--text <file>]]  the rounds' candidates, and with a text what a prompt gives
  inspect                 Validate and summarise a weight file (.vi or .ninfer)
      --artifact <path> [--component <id>] (prints its config) [--bindings <prefix>] [--uses true]
  convert                 Convert between .ninfer v3 and .vi v1 (lossless)
  compose                 A weight file plus another's bindings as `<name>@<suffix>` alternate
                          encodings -> .vi (Qwen3.5 `@prefill` MLP: used above 16 tokens)
      --base <path> --alt <path> --match <glob,...> --output <.vi> [--suffix prefill]
      [--replace <glob,...>]  matched bindings that replace the base's (no alternate)
      [--drop <glob,...>] [--drop-components <id,...>]  leave out (e.g. mtp/* and mtp); the
                          payload keeps only referenced objects
      [--take-components <id,...>]  add the alternate's components (e.g. dflash2 with
                          --match 'dflash2/*' --replace 'dflash2/*')
  extract                 Some bindings (and components) of a weight file, with their objects -> .vi
      --artifact <path> --match <glob,...> --output <.vi> [--components <id,...>]
                          (a vision tower: --match 'vision/*' --components vision; Qwen4's n-gram
                          table: --match 'text/layers/*/ple/table', for import-qwen4-gguf --ple-artifact)
  import-gguf             Qwen3.5/3.8 GGUF text weights + a donor artifact's config, tokenizer,
                          vision tower and DFlash2 drafter -> .vi (GGML blocks kept as stored)
      --gguf <path> --donor <.ninfer|.vi> --output <.vi>
  import-qwen4-gguf       Qwen4-35B-A3B llama.cpp GGUF (qwen4exp; the n-gram table as its second file)
                          + the checkpoint's config, tokenizer and chat template -> .vi for serve
                          (GGML blocks kept, Q5_K as bf16, the BF16 n-gram table as NF4)
      --gguf <first file> --hf-dir <dir> --output <.vi> [--threads 16]
      [--ple-artifact <.vi>]  the NF4 n-gram table from a pack (velox extract) instead of
                          encoding it from the GGUF's second file, which may then be absent
  import-hf               Qwen3.5/3.6 Hugging Face checkpoint (safetensors; BF16, compressed-tensors
                          FP8 / NVFP4) text stack, MTP head, tokenizer and chat template -> .vi
      --hf-dir <dir> --output <.vi>
  import-dflash           DFlash2 drafter checkpoint alone (HF DFlash2DraftModel) -> a .vi with only the
                          dflash2 component, sized for --target's text (compose --take-components
                          dflash2 --match 'dflash2/*' --replace 'dflash2/*' puts it in)
      --dir <dir> --target <.vi> --output <.vi> [--nvfp4 true] (MLP matrices as NVFP4)
  import-dspine          DSpine drafter checkpoint (HF DFlashDraftModel with a code bridge) -> a
                          standalone .vi with the dspine component (serve --draft-artifact)
      --dir <dir> --output <.vi> [--nvfp4 none|mlp|all] (NVFP4 matrices; default mlp)
  import-dspine2         DSpine2 drafter checkpoint (Qwen4 DSpine2) -> a standalone .vi with the
                          dspine2 component (serve --draft-artifact)
      --dir <dir> --output <.vi> [--nvfp4 true|false] (NVFP4 matrices; default true)
  import-sam3             SAM 3.1 native checkpoint (sam3.1_multiplex_fp16.safetensors) -> a .vi of its point
                          path (--checkpoint <file> --output <.vi> [--quant nvfp4|bf16]
                          [--keep-bf16 0,31,global,fc2,...: ViT layers / matrix kinds left in bf16])
  sam3-check              SAM 3.1 against a PyTorch reference dump (--artifact <.vi> --ref <dir> [--runs N])
  serve-sam3              SAM 3.1 point segmentation over HTTP (--artifact <.vi|auto> [--port 8021]): GET /health,
                          POST /segment_measure {image, point}
  import-fgclip2          FG-CLIP 2 checkpoint (HF Fgclip2Model, float32) -> a standalone .vi with the
                          fgclip2 component (serve --clip-artifact)
      --dir <dir> --output <.vi> [--fp8 none|vision|all] (FP8 encoder layers; default all)
  import-flexglue         FlexGlue release weights re-saved as float32 safetensors -> a standalone .vi with
                          the flexglue component (serve --flexglue-artifact)
      --dir <dir> --output <.vi> [--layers <n>] (matcher layers kept; default 6)
                          [--fp8 none|matcher|backbone|layers|all] (FP8 matrices; default matcher)
  flexglue-check          FlexGlue against dumped PyTorch tensors, and a timing
      --artifact <.vi> --ref <dir>
  clip-check              FG-CLIP 2 against a PyTorch reference, and a vision-tower timing
  vision-check            Qwen3.5 vision tower: per-op vs fused FP8 (VELOX_VISION_FP8) on --images <dir>
  vision-requant          Re-encode a model artifact's vision matrices from an mmproj BF16 GGUF
      --artifact <.vi> --mmproj <.gguf> --format nvfp4|bf16 --output <.vi> [--min-cos 0.98] [--vision-only true]
      --artifact <.vi> [--ref <dir with ref.json>] [--min-cos 0.995] [--bench N --bench-side 256]
  import-wemm             WeMM-Embedding checkpoint (HF) -> a standalone .vi with the wemm and vision
                          components (and the audio tower's tensors)
      --dir <dir> --output <.vi> [--ffn fp8|fp8-a8|bf16] [--name <id>]
      attention and GDN matrices become FP8 rows (lossy); --ffn: FP8 FFN codes with FP8 activations
      (fp8-a8, default) or BF16 ones (fp8), or decoded to bf16
  wemm-check              WeMM-Embedding against a reference (scripts/wemm_reference.py)
      --artifact <.vi> --ref <ref.json> [--min-cos 0.999] [--only text|image|audio] [--bench true] [--profile-ops true]
  import-qwen3-vl-reranker  Qwen3-VL-Reranker checkpoint (HF, BF16 safetensors) -> a standalone .vi with
                          the qwen3_vl_rerank and vision components (serve --rerank-artifact)
      --dir <dir> --output <.vi> [--fp8 none|text|all] (FP8-row matrices: none, the text decoder,
      or decoder and vision tower; default all; the decoder's MLP down projections stay BF16
      unless --fp8-down) [--name <id>]
  import-qwen3-reranker   Qwen3-Reranker checkpoint (HF Qwen3ForCausalLM, BF16) -> a standalone .vi with the
                          qwen3_vl_rerank component, text only (serve --text-rerank-artifact)
      --dir <dir> --output <.vi> [--fp8 all|none] (FP8-row decoder matrices; default all; the MLP
      down projections stay BF16 unless --fp8-down) [--name <id>]
  rerank-check            Qwen3-VL-Reranker against a PyTorch reference (scores and token ids), timings
      --artifact <.vi> [--ref <dir with ref.json and img/> --ref-json ref_fp32.json] [--max-delta 0.01] [--bench-pairs <ref dir>
      --reps 10] [--eval-images <rr_ref_images.jsonl> --images-dir <dir> --instruction <text>]
      [--eval-text <rr_ref_text.json>] [--out <scores.json>]
      --input <path> --output <path> [--to vi|ninfer] [--part-limit <bytes>]
  asr                     Qwen3-ASR on golden clips: stage timings and reference checks
      --gguf <Qwen3-ASR text .gguf> --mmproj <its mmproj .gguf> --golden <dir>
      [--repeat 2] [--enc-tol 2e-2] [--logit-tol 2e-2] [--profile-ops] (docs/qwen3_asr.md)
  tts                     Qwen3-TTS CustomVoice: text to a 24 kHz WAV
      --model-dir <dir> --text <text> [--speaker vivian] [--language auto] [--out tts.wav]
      [--precision q8|nvfp4|bf16|exact] [--kv-format f32|bf16|fp8|nvfp4] [--greedy 1] [--seed 1]
      [--streaming 1] [--tokenizer <tokenizer.json>]
      [--codes <u32 [frames,16]>] [--dump <dir>] [--repeat 1] (docs/qwen3_tts.md)
  serve-wemm              WeMM-Embedding on its own, without a chat model: POST /v1/embeddings
      --artifact <.vi> [--port 8020] [--model-id <id>] [--max-image-tokens 1024] [--audio true]
  serve-asr               Qwen3-ASR behind llama-server's /v1/chat/completions (input_audio)
      --gguf <text .gguf> --mmproj <mmproj .gguf> --tokenizer <tokenizer.json>
      [--host 0.0.0.0] [--port 8080] [--max-batch 32] [--max-tokens 512] [--kv-rows 8192] [--kv-format fp8|f32|bf16|nvfp4]
  generate                Greedy generation from token ids with a real artifact
      --artifact <path> (--prompt <text> | --ids <1,2,3>) [--chat-template <file>]
      [--max-tokens 64] [--chunk 256] [--capacity 4096] [--mtp N | --dflash N] (speculative)
      [--kv-format f32|bf16|fp8|nvfp4] (attention KV cache storage, default nvfp4)
      [--host-weights <list>|none] (matrices kept in system RAM, default text/token_embedding)
      --gguf <first shard> --hf-dir <dir> (prompt | --prompts-file) instead of --artifact:
                            Qwen4-Exp (Qwen3.8-Flash-Next) GGUFs; routed experts stay in system
                            RAM with a device cache; tokenizer and chat template from <dir>
      [--vram-margin-mib 768] (device memory left free after the expert slots)
      [--kv-resident <tokens>] (paged Qwen4 caches: attention K/V further behind moves to
                            pinned host memory; env VELOX_KV_RESIDENT_TOKENS; default: all on device)
      [--expert-ram auto|half|all] (half: the second half of every layer's experts stays on the
                            device for good, without a copy in system RAM; auto: half when the
                            slots hold at least 90% of the experts)
      [--expert-slots <n>|auto] (auto: serve gives slots every byte the attention pool's
                            --kv-contexts 2 full contexts leave after warm-up) [--cache-interval 8] [--cache-moves 512] [--cache-decay 0.7]
                            (decode cache updates: tokens between, evictions, score kept)
      [--cache-gain 1.25] (a candidate must beat the resident it evicts by this factor, + 1)
      [--cache-prompt 64] (a step of this many pending tokens may move any number; 0: off)
      [--cache-decode-only 0] (1: only decode/verify steps count; prefill reads experts
                            without a slot through the backend's staging)
      [--cache-async 1] (updates queue a counter snapshot and act on the previous one, so the
                            device never waits for one; 0: every update waits)
      [--cache-lazy auto] (1: decode updates reserve slots, and the step that next misses the
                            expert copies it there, once instead of twice, where the backend does
                            that; 0: off; auto: 1 on cards under 32 GB)
      [--expert-profile <file>] (routing profile: seeds the slots at start when it exists,
                            rewritten every 5 minutes of updates; keep it on a writable volume)
      [--expert-stats <file>] (JSON selections per layer and expert, after the run)
      [--expert-trace <file>] (JSON selections per cache update, for replaying cache policies)
      [--mtp <sidecar GGUF>] [--mtp-drafts 2] (MTP speculative greedy, drafts per verify)
      [--show-top N] (logprobs of the N best first tokens) [--assistant-prefix <text>]
      [--ple-threads 32] (parallel reads of the PLE n-gram table)
      [--state-quant bf16,nvfp4 [--split-tail 256]] (resume from a recurrent state stored in
      each format vs exact: storage error, greedy divergence, logit deltas)
  serve                  OpenAI-compatible API (/v1/chat/completions, /v1/models, /metrics, /health)
                         and ninfer's System One decisions (/v1/systemone)
      --artifact <path>     .vi or .ninfer weights
      --port <n>            default 8010   --host <addr> default 0.0.0.0
      --model-id <id>       default: artifact metadata name
      --chat-template <file> --max-context <n> (32768) --prefill-chunk <n> (512; MoE 2048, 4096 on 32 GB cards and up)
      --ctx-checkpoints <n> (8) --enable-thinking true|false (false)
      --force-tool-call on|off (off)  requests offering tools answer with a tool call only
                            (a request with \"tool_preamble\": <tokens>|true writes up to that
                            much text first, and still always calls)
      --stream-content on|off (on)    streaming requests get their text as it is generated
      --kv-format <fmt>     attention KV cache storage: f32 | bf16 | fp8 | nvfp4 (nvfp4)
      --host-state-dtype <fmt>  context-store recurrent states: f32 | bf16 | nvfp4 (bf16)
      --device-state-dtype <fmt>  device checkpoints (lane heads, spares): f32 | bf16 | nvfp4 (f32)
      --mtp-drafts <n>      most MTP drafts per round, adapted to acceptance (7; 0 disables)
      --dflash-drafts <n>   block-drafter drafts per block when it is there (7; 0: use MTP)
      --dflash-short <n>    short block requests start with (7); = --dflash-drafts: no adaptation
      --drafter dflash2|dspine  block drafter (dflash2); dspine needs a dspine component
      --draft-artifact <.vi>    the drafter's artifact (e.g. from import-dspine; default --artifact); one
                                with a dspine2 component (import-dspine2, Qwen4) drafts with DSpine2
      --ple-artifact <.vi>      binding pack (extract) overlaid on --artifact: Qwen4's n-gram table as its own file
      --ple-cache-mib <n>       Qwen4's n-gram table: this much of it (its most used pages) in system RAM, the
                                rest read from disk on demand (2048; 0: the whole table, 11.7 GB; auto: what the
                                models and the context store leave of system RAM)
      --ple-profile <file>      pages to load into that cache at start; rewritten every 5 minutes (writable volume)
      --vision-artifact <.vi>   vision tower from its own file (vision-requant), in place of the artifact's
      --asr-gguf <.gguf>        Qwen3-ASR beside the chat model, same process (with --asr-mmproj, --asr-tokenizer;
                                --asr-kv-rows, --asr-max-batch, --asr-model-id as serve-asr's flags)
                                (runs on the engine worker, between chat forward calls)
      --tts-model-dir <dir>     Qwen3-TTS CustomVoice beside the chat model: POST /v1/audio/speech
                                (--tts-precision q8, --tts-kv-format nvfp4, --tts-tokenizer, --tts-model-id)
      --clip-artifact <.vi>     FG-CLIP 2 (import-fgclip2): System One's image prefilter
      --wemm-artifact <.vi>     WeMM-Embedding (import-wemm): POST /v1/embeddings for text and images,
                                and System One's prefilters (images: when FG-CLIP 2 is not loaded); see also
                                serve-wemm
                                (--wemm-model-id; --wemm-max-image-tokens, default 1024; --wemm-audio true:
                                load the audio tower too)
      --flexglue-artifact <.vi> FlexGlue (import-flexglue): POST /v1/image-match
      --rerank-artifact <.vi>   Qwen3-VL-Reranker (import-qwen3-vl-reranker): System One judges rank
                                questions and each_image noul questions with it (\"judge\": \"chat\" |
                                \"rerank\" per question; default VELOX_SYSTEMONE_JUDGE=chat|rerank, unset:
                                rerank); runs on the engine worker (docs/systemone.md)
      --text-rerank-artifact <.vi>  Qwen3-Reranker (import-qwen3-reranker): judges System One text
                                score questions asking for \"judge\": \"rerank\" (VELOX_TEXT_JUDGE=rerank:
                                also those without \"judge\"); see docs/systemone.md
      --sam3-artifact <.vi|auto> SAM 3.1 point segmentation (import-sam3) on POST /segment_measure,
                                run on the engine worker between forward calls (default none;
                                auto: downloaded on first use into VELOX_CACHE_DIR)
      --draft-window <n>        drafter context rows (at most its trained window; fewer: less VRAM;
                                0: the trained window)
      --draft-vocab full|draft  DSpine proposal head: the target's full output head (full) or
                                its draft vocabulary head (draft: cheaper, fewer drafts accepted)
      --draft-kv <fmt>          drafter context rings: auto (nvfp4 for dspine, f32 for dflash2) |
                                f32 | bf16 | fp8 | nvfp4 (quantized: a fraction of the VRAM)
      --score-branch-rows <n>  System One rank candidates per forward pass (100; 0 rejects rank)
      --score-pass-rows <n>    System One tokens per scoring pass (0: score-branch-rows x 6; at
                               most the prefill chunk; more rows = fewer passes for many questions)
      --max-vision-tokens <n>  merged vision tokens per image (32x32 px each) before it is
                            downscaled (1280: 1920x1080 -> 1504x832)
      reserved slots (POST /v1/slots/reserve|release, GET /v1/slots) hold at most 3/4 of the
                            lanes, rounded down: none with --max-concurrency 1 (no flag)
  replay                Replay a recorded agent session against an OpenAI-compatible server
      --session <dir>       directory with session.json and screenshots/
      --endpoint <url>      e.g. http://127.0.0.1:8010 (default)
      --out <file>          JSON report (default target/replay/<label>.json)
      --label <name>        report label (default: endpoint host:port)
      --steps <n>           replay only the first n steps
  replay-compare          Gate a candidate report against a baseline
      --baseline <file> --candidate <file> [--tolerance <pct>] (default 3)

COMMON OPTIONS:
  --backend <auto|cpu|cuda>  default auto (cuda when built with it and a GPU is visible)
  --device <index>           CUDA device (default 0)
  --profile <id>             override profile detection
";

fn main() -> ExitCode {
    let args = match Args::from_args(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    // A server loads every kernel at CUDA init. With lazy loading (the default) the first launch
    // of a kernel loads its module mid-request; under WSL, on a device the attention pool has
    // nearly filled, that allocation stalled one Qwen4 CUA step for 16 s (a 42-token prefill
    // chunk was the first to pick the small MoE tile). Must precede CUDA init; an explicit
    // setting wins.
    if args.command.as_deref() == Some("serve")
        && std::env::var_os("CUDA_MODULE_LOADING").is_none()
    {
        std::env::set_var("CUDA_MODULE_LOADING", "EAGER");
    }
    match run(&args) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(a: &Args) -> Result<ExitCode> {
    match a.command.as_deref() {
        Some("version") => {
            // Same body as GET /version, for `docker exec` when the server is not up.
            println!(
                "{}",
                serde_json::to_string_pretty(&velox_serve::build_info::json())
                    .unwrap_or_default()
            );
            Ok(ExitCode::SUCCESS)
        }
        Some("devices") => devices(),
        Some("profiles") => profiles(),
        Some("variant") => variant(a),
        Some("plan") => plan_cmd(a),
        Some("selftest") => selftest(a),
        Some("bench") => bench_cmd(a),
        Some("bench-linear") => bench_linear(a),
        Some("bench-gdn") => bench_gdn(a),
        Some("bench-moe") => bench_moe(a),
        Some("bench-attn") => bench_attn(a),
        Some("bench-qsa") => bench_qsa(a),
        Some("bench-hc") => bench_hc(a),
        Some("bench-gated") => bench_gated(a),
        Some("bench-pool-attn") => bench_pool_attn(a),
        Some("bench-verify") => bench_verify::run(a),
        Some("inspect") => weights::inspect(a),
        Some("convert") => weights::convert(a),
        Some("compose") => weights::compose(a),
        Some("extract") => weights::extract(a),
        Some("import-gguf") => weights::import_gguf(a),
        Some("import-qwen4-gguf") => weights::import_qwen4_gguf(a),
        Some("import-hf") => weights::import_hf(a),
        Some("import-dflash") => weights::import_dflash(a),
        Some("import-dspine") => weights::import_dspine(a),
        Some("import-dspine2") => weights::import_dspine2(a),
        Some("import-sam3") => sam3::import(a),
        Some("sam3-check") => sam3::check(a),
        Some("serve-sam3") => sam3::serve(a),
        Some("vision-check") => vision_check::run(a),
        Some("vision-requant") => vision_requant::run(a),
        Some("import-fgclip2") => weights::import_fgclip2(a),
        Some("import-flexglue") => weights::import_flexglue(a),
        Some("flexglue-check") => flexglue::run(a),
        Some("openocr-check") => openocr::run(a),
        Some("openocr-run") => openocr::run_pages(a),
        Some("openocr-det-check") => openocr::run_det(a),
        Some("clip-check") => clip::run(a),
        Some("import-wemm") => weights::import_wemm(a),
        Some("wemm-check") => wemm::run(a),
        Some("import-qwen3-vl-reranker") => weights::import_qwen3_vl_reranker(a),
        Some("import-qwen3-reranker") => weights::import_qwen3_reranker(a),
        Some("rerank-check") => rerank::run(a),
        Some("generate") => generate::run(a),
        Some("asr") => asr::run(a),
        Some("tts") => tts::run(a),
        Some("serve-wemm") => serve_wemm::run(a),
        Some("serve-asr") => serve_asr::run(a),
        Some("serve") => serve::run(a),
        Some("prompt-debug") => prompt_debug::run(a),
        Some("replay") => replay::run(a),
        Some("replay-compare") => replay::compare(a),
        None | Some("help") | Some("--help") | Some("-h") => {
            print!("{USAGE}");
            Ok(ExitCode::SUCCESS)
        }
        Some(other) => Err(velox_core::Error::Config(format!(
            "unknown command '{other}'"
        ))),
    }
}

fn devices() -> Result<ExitCode> {
    let found = select::cuda_devices();
    if found.is_empty() {
        println!(
            "no CUDA devices visible{}",
            if cfg!(feature = "cuda") {
                ""
            } else {
                " (built without --features cuda)"
            }
        );
    }
    let v = &velox_variant::INFO;
    for (idx, name, arch, sms, mem, prof) in found {
        println!(
            "cuda:{idx}  {name}  {arch}  {sms} SMs  {:.1} GiB",
            mem as f64 / (1u64 << 30) as f64
        );
        match prof {
            Some(p) => {
                println!("        profile {}  tuned branch: {}", p.id, p.tuned_branch.unwrap_or("-"));
                if let Some(advice) = v.advice(p) {
                    println!("        note: {advice}");
                }
            }
            None => println!("        profile: unknown card, portable kernels only (pass --profile to plan for it)"),
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn profiles() -> Result<ExitCode> {
    println!(
        "{:<18} {:<8} {:<8} {:>5} {:>5} {:>7}  {:<12} name",
        "id", "arch", "form", "VRAM", "SMs", "GB/s", "branch"
    );
    for p in CATALOG {
        println!(
            "{:<18} {:<8} {:<8} {:>4}G {:>5} {:>7}  {:<12} {}",
            p.id,
            p.arch.to_string(),
            format!("{:?}", p.form_factor).to_lowercase(),
            p.vram_gib,
            p.sm_count,
            p.mem_bandwidth_gbs,
            p.tuned_branch.unwrap_or("(none)"),
            p.name
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn variant(a: &Args) -> Result<ExitCode> {
    let v = &velox_variant::INFO;
    println!("variant  {} (branch {})", v.id, v.branch);
    println!("         {}", v.description);
    let profiles = if v.is_generic() {
        "any".to_string()
    } else {
        v.profiles.join(", ")
    };
    println!("tunes    {profiles}");
    let archs: Vec<_> = v.archs.iter().map(|a| a.to_string()).collect();
    println!(
        "archs    {}",
        if archs.is_empty() {
            "any (portable)".into()
        } else {
            archs.join(", ")
        }
    );
    for id in v.unknown_profiles() {
        println!("warning: variant names profile '{id}' which is not in the catalog");
    }
    let sel = select::backend(a)?;
    let native = sel.with(|b| b.native_ops());
    println!("backend  {}", sel.with(|b| b.describe()));
    for op in Op::ALL {
        let state = if native.contains(op) {
            "native"
        } else {
            "portable fallback"
        };
        println!("  {:<10} {state}", op.name());
    }
    Ok(ExitCode::SUCCESS)
}

fn plan_cmd(a: &Args) -> Result<ExitCode> {
    let model = ModelSpec::preset(a.get("model").unwrap_or("llama-3.1-8b"))?;
    let profile = select::profile(a)?.ok_or_else(|| {
        velox_core::Error::Config(
            "no device detected; pass --profile <id> (see `velox profiles`)".into(),
        )
    })?;
    let req = PlanRequest {
        weight_bits: a.parse("weight-bits", 16.0)?,
        kv_bits: a.parse("kv-bits", 16)?,
        sequences: a.parse("sequences", 1)?,
    };
    let policy = velox_variant::plan_policy(profile);
    let p = plan::plan(profile, policy, &model, req)?;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    println!(
        "model     {} ({:.2}B params, {} bits/weight, KV {} bits)",
        model.name,
        model.params() as f64 / 1e9,
        req.weight_bits,
        req.kv_bits
    );
    println!(
        "profile   {} ({} GiB, variant {})",
        profile.id,
        profile.vram_gib,
        velox_variant::INFO.id
    );
    println!("reserved  {:>7.2} GiB", gib(p.reserved));
    println!("weights   {:>7.2} GiB", gib(p.weights));
    println!(
        "workspace {:>7.2} GiB  ({} tokens)",
        gib(p.workspace),
        policy.workspace_tokens
    );
    println!(
        "kv budget {:>7.2} GiB  ({} KiB/token)",
        p.kv_budget as f64 / (1u64 << 30) as f64,
        p.kv_bytes_per_token / 1024
    );
    println!(
        "kv tokens {:>7}       context/sequence {} (model max {})",
        p.max_kv_tokens, p.context_per_sequence, model.max_context
    );
    if let Some(advice) = velox_variant::INFO.advice(profile) {
        println!("note      {advice}");
    }
    if p.fits {
        println!("fits      yes");
        Ok(ExitCode::SUCCESS)
    } else {
        println!(
            "fits      NO: less than {} tokens of context per sequence",
            plan::MIN_CONTEXT
        );
        Ok(ExitCode::FAILURE)
    }
}

fn selftest(a: &Args) -> Result<ExitCode> {
    let sel = select::backend(a)?;
    println!("backend {}", sel.with(|b| b.describe()));
    let suite = a.get("suite").unwrap_or("all");
    let shared = suite == "shared-ops";
    let (qwen4_ops, image) = match suite {
        "all" | "shared-ops" => (false, false),
        "qwen4-ops" => (true, false),
        "image" => (false, true),
        other => {
            return Err(velox_core::Error::Config(format!(
                "unknown --suite {other} (all, qwen4-ops, shared-ops, image)"
            )))
        }
    };
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut results = match &sel {
        Selected::Cpu(b) if shared => velox_conformance::run_shared_ops(b)?,
        Selected::Cpu(b) if image => velox_conformance::run_image_ops(b)?,
        Selected::Cpu(b) if qwen4_ops => velox_conformance::run_qwen4_ops(b)?,
        Selected::Cpu(b) => velox_conformance::run(b, true)?,
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) if shared => velox_conformance::run_shared_ops(b)?,
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) if image => velox_conformance::run_image_ops(b)?,
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) if qwen4_ops => velox_conformance::run_qwen4_ops(b)?,
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => velox_conformance::run(b, velox_variant::INFO.id != "generic")?,
    };
    #[cfg(feature = "cuda")]
    if let Selected::Cuda(b) = &sel {
        if !qwen4_ops && !image {
            results.extend(velox_conformance::run_scratch_hand_over(b)?);
        }
    }
    let mut failed = 0;
    for r in &results {
        let mark = if r.passed() { "ok  " } else { "FAIL" };
        failed += usize::from(!r.passed());
        println!(
            "{mark} {:<48} err {:.2e} (tol {:.0e})",
            r.name, r.max_err, r.tol
        );
    }
    println!("{} passed, {failed} failed", results.len() - failed);
    Ok(if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn bench_linear(a: &Args) -> Result<ExitCode> {
    use velox_core::{ActPolicy, Error, WeightFormat};
    let format = match a.get("format").unwrap_or("nvfp4") {
        "nvfp4" => WeightFormat::Nvfp4,
        "fp8" => WeightFormat::Fp8RowBf16,
        "bf16" => WeightFormat::Bf16,
        "f32" => WeightFormat::F32,
        "q4" => WeightFormat::Q4G64,
        "q5" => WeightFormat::Q5G64,
        "q6" => WeightFormat::Q6G64,
        "q8" => WeightFormat::Q8G32,
        "iq3" => WeightFormat::Iq3Xxs,
        other => match velox_core::ggml::GgmlType::from_name(other) {
            Some(t) => WeightFormat::Ggml(t),
            None => return Err(Error::Config(format!("unknown --format {other}"))),
        },
    };
    let act = match a.get("act").unwrap_or("a16") {
        "a16" => ActPolicy::A16Only,
        "a8" => ActPolicy::AllowA8,
        "a4" => ActPolicy::AllowA4 {
            divisor: a.parse("divisor", 500.0)?,
        },
        other => return Err(Error::Config(format!("unknown --act {other}"))),
    };
    let ms = a
        .get("m")
        .unwrap_or("1,4,16,128,512")
        .split(',')
        .map(|s| s.trim().parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| Error::Config("--m takes comma-separated integers".into()))?;
    let cfg = bench::LinearConfig {
        format,
        n: a.parse("n", 17408)?,
        k: a.parse("k", 5120)?,
        ms,
        act,
        iters: a.parse("iters", 20)?,
    };
    let sel = select::backend(a)?;
    match &sel {
        Selected::Cpu(b) => bench::run_linear(b, &cfg)?,
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => bench::run_linear(b, &cfg)?,
    }
    Ok(ExitCode::SUCCESS)
}

fn bench_moe(a: &Args) -> Result<ExitCode> {
    use velox_core::{Error, WeightFormat};
    let fmt = |key: &str, default: &str| -> Result<WeightFormat> {
        let name = a.get(key).unwrap_or(default);
        if name == "nvfp4" {
            return Ok(WeightFormat::Nvfp4);
        }
        velox_core::ggml::GgmlType::from_name(name)
            .map(WeightFormat::Ggml)
            .ok_or_else(|| Error::Config(format!("unknown --{key} {name} (ggml_<type>)")))
    };
    let list = |key: &str, default: &str| -> Result<Vec<f64>> {
        a.get(key)
            .unwrap_or(default)
            .split(',')
            .map(|s| s.trim().parse::<f64>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| Error::Config(format!("--{key} takes comma-separated numbers")))
    };
    let cfg = bench::MoeConfig {
        gate: fmt("gate", "ggml_iq2_s")?,
        down: fmt("down", "ggml_q2_0")?,
        experts: a.parse("experts", 512)?,
        width: a.parse("width", 640)?,
        hidden: a.parse("hidden", 2560)?,
        k: a.parse("k", 10)?,
        rows: list("rows", "1,4,16,128")?
            .into_iter()
            .map(|v| v as usize)
            .collect(),
        resident: list("resident", "0,0.5,1")?,
        iters: a.parse("iters", 64)?,
        pool: a.parse("pool", 0)?,
        a4: a.parse("a4", false)?,
        shared: a.parse("shared", false)?,
    };
    let sel = select::backend(a)?;
    match &sel {
        Selected::Cpu(b) => bench::run_moe(b, &cfg)?,
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => bench::run_moe(b, &cfg)?,
    }
    Ok(ExitCode::SUCCESS)
}

fn bench_gdn(a: &Args) -> Result<ExitCode> {
    let tokens = a
        .get("tokens")
        .unwrap_or("1,8,64,512")
        .split(',')
        .map(|s| s.trim().parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| velox_core::Error::Config("--tokens takes comma-separated integers".into()))?;
    let cfg = bench::GdnConfig {
        k_heads: a.parse("k-heads", 16)?,
        v_heads: a.parse("v-heads", 48)?,
        k_dim: a.parse("k-dim", 128)?,
        v_dim: a.parse("v-dim", 128)?,
        tokens,
        iters: a.parse("iters", 50)?,
        windows: a.parse("windows", 0)?,
    };
    let sel = select::backend(a)?;
    match &sel {
        Selected::Cpu(b) => bench::run_gdn(b, &cfg)?,
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => bench::run_gdn(b, &cfg)?,
    }
    Ok(ExitCode::SUCCESS)
}

/// `attention_ranges` over a pool (Qwen3-ASR decoder shape by default) per KV format: decode
/// steps (one row per sequence) and prefills (a sequence's rows attend causally).
fn bench_pool_attn(a: &Args) -> Result<ExitCode> {
    let formats = a
        .get("kv-format")
        .unwrap_or("f32,bf16,fp8,nvfp4")
        .split(',')
        .map(|s| velox_core::KvFormat::parse(s.trim()))
        .collect::<Result<Vec<_>>>()?;
    let cfg = bench::PoolAttnConfig {
        heads: a.parse("heads", 16)?,
        kv_heads: a.parse("kv-heads", 8)?,
        head_dim: a.parse("head-dim", 128)?,
        formats,
        iters: a.parse("iters", 50)?,
    };
    let sel = select::backend(a)?;
    match &sel {
        Selected::Cpu(b) => bench::run_pool_attn(b, &cfg)?,
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => bench::run_pool_attn(b, &cfg)?,
    }
    Ok(ExitCode::SUCCESS)
}

fn bench_qsa(a: &Args) -> Result<ExitCode> {
    let tokens = a
        .get("tokens")
        .unwrap_or("1,2048")
        .split(',')
        .map(|s| s.trim().parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| velox_core::Error::Config("--tokens takes comma-separated integers".into()))?;
    let cfg = bench::QsaBenchConfig {
        tokens,
        pos0: a.parse("pos0", 12288)?,
        qsa_heads: a.parse("qsa-heads", 4)?,
        dim: a.parse("dim", 128)?,
        budget: a.parse("budget", 2048)?,
        heads: a.parse("heads", 16)?,
        kv_heads: a.parse("kv-heads", 2)?,
        head_dim: a.parse("head-dim", 256)?,
        kv: velox_core::KvFormat::parse(a.get("kv-format").unwrap_or("fp8"))?,
        conv_width: a.parse("conv-width", 4)?,
        conv_dilation: a.parse("conv-dilation", 4)?,
        iters: a.parse("iters", 10)?,
    };
    let sel = select::backend(a)?;
    match &sel {
        Selected::Cpu(b) => bench::run_qsa(b, &cfg)?,
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => bench::run_qsa(b, &cfg)?,
    }
    Ok(ExitCode::SUCCESS)
}

fn bench_hc(a: &Args) -> Result<ExitCode> {
    let tokens = a
        .get("tokens")
        .unwrap_or("1,8,16")
        .split(',')
        .map(|s| s.trim().parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| velox_core::Error::Config("--tokens takes comma-separated integers".into()))?;
    let cfg = bench::HcBenchConfig {
        tokens,
        streams: a.parse("streams", 4)?,
        dim: a.parse("dim", 2048)?,
        rank: a.parse("rank", 256)?,
        iters: a.parse("iters", 100)?,
    };
    let sel = select::backend(a)?;
    match &sel {
        Selected::Cpu(b) => bench::run_hc(b, &cfg)?,
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => bench::run_hc(b, &cfg)?,
    }
    Ok(ExitCode::SUCCESS)
}

fn bench_gated(a: &Args) -> Result<ExitCode> {
    let tokens = a
        .get("tokens")
        .unwrap_or("512,4096")
        .split(',')
        .map(|s| s.trim().parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| velox_core::Error::Config("--tokens takes comma-separated integers".into()))?;
    let cfg = bench::GatedBenchConfig {
        tokens,
        heads: a.parse("heads", 32)?,
        out: a.parse("out", 2048)?,
        iters: a.parse("iters", 50)?,
    };
    let sel = select::backend(a)?;
    match &sel {
        Selected::Cpu(b) => bench::run_gated(b, &cfg)?,
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => bench::run_gated(b, &cfg)?,
    }
    Ok(ExitCode::SUCCESS)
}

fn bench_attn(a: &Args) -> Result<ExitCode> {
    let list = |key: &str, default: &str| -> Vec<String> {
        a.get(key)
            .unwrap_or(default)
            .split(',')
            .map(|s| s.trim().to_string())
            .collect()
    };
    let tokens = list("tokens", "1,8,16")
        .iter()
        .map(|s| s.parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| velox_core::Error::Config("--tokens takes comma-separated integers".into()))?;
    let formats = list("kv-format", "f32,bf16,fp8,nvfp4")
        .iter()
        .map(|s| velox_core::KvFormat::parse(s))
        .collect::<Result<Vec<_>>>()?;
    let cfg = bench::AttnConfig {
        heads: a.parse("heads", 24)?,
        kv_heads: a.parse("kv-heads", 4)?,
        head_dim: a.parse("head-dim", 256)?,
        pos0: a.parse("pos0", 16384)?,
        tokens,
        formats,
        iters: a.parse("iters", 50)?,
        window: a.parse("window", 0)?,
    };
    let sel = select::backend(a)?;
    match &sel {
        Selected::Cpu(b) => bench::run_attn(b, &cfg)?,
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => bench::run_attn(b, &cfg)?,
    }
    Ok(ExitCode::SUCCESS)
}

fn bench_cmd(a: &Args) -> Result<ExitCode> {
    let cfg = bench::Config {
        model: ModelSpec::preset(a.get("model").unwrap_or("llama-3.1-8b"))?,
        layers: a.parse("layers", 2)?,
        context: a.parse("context", 1024)?,
        prefill: a.parse("prefill", 128)?,
        iters: a.parse("iters", 20)?,
    };
    let sel = select::backend(a)?;
    match &sel {
        Selected::Cpu(b) => bench::run(b, &cfg)?,
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => bench::run(b, &cfg)?,
    }
    Ok(ExitCode::SUCCESS)
}
