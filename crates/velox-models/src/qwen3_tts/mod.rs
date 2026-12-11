//! Qwen3-TTS 12 Hz (CustomVoice): a Qwen3 dense talker that emits code group 0 of each 80 ms
//! frame, a 5-layer code predictor that emits groups 1-15 of the frame, and the speech
//! tokenizer's convolutional decoder ([`codec`]). Loaded straight from the Hugging Face
//! checkpoint; the mathematics is specified in docs/qwen3_tts.md.

pub mod codec;
pub mod config;
pub mod weights;

use std::path::Path;
use std::time::{Duration, Instant};

use velox_core::backend::{AttnShape, KvStoreShape, NormKind, RopeShape};
use velox_core::format::bf16_to_f32;
use velox_core::{Backend, Error, KvFormat, Result};

pub use codec::{Codec, CodecTrace, CodecWorkspace};
pub use config::TtsConfig;
use config::LmConfig;
pub use weights::Precision;
use weights::{CodecWeights, LmStack, Mat, PredictorWeights, TalkerWeights};

pub struct Qwen3Tts<B: Backend> {
    pub cfg: TtsConfig,
    talker: TalkerWeights<B>,
    pred: PredictorWeights<B>,
    codec: CodecWeights<B>,
    pub precision: Precision,
    /// Device bytes of the language-model and codec weights.
    pub lm_bytes: u64,
    pub codec_bytes: u64,
    /// KV cache format of the talker and the code predictor (F32 by default; set before
    /// synthesizing).
    pub kv: KvFormat,
}

/// Who speaks and in which language.
#[derive(Clone, Debug)]
pub struct Voice {
    /// A CustomVoice speaker (`vivian`, `ryan`, ...).
    pub speaker: String,
    /// A language name from the config (`chinese`, `english`, ...) or `auto`.
    pub language: String,
}

/// Sampling of the talker (code group 0) and of the code predictor (groups 1-15). The defaults
/// are the checkpoint's `generation_config.json`.
#[derive(Clone, Debug)]
pub struct Sampling {
    pub greedy: bool,
    pub top_k: usize,
    pub temperature: f32,
    pub repetition_penalty: f32,
    pub sub_greedy: bool,
    pub sub_top_k: usize,
    pub sub_temperature: f32,
    pub seed: u64,
    pub max_frames: usize,
    /// Feed the text one row per frame instead of all of it in the prompt.
    pub streaming: bool,
    /// Left-context frames the codec transformer sees when a streamed chunk is decoded.
    pub stream_context: usize,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling {
            greedy: false,
            top_k: 50,
            temperature: 0.9,
            repetition_penalty: 1.05,
            sub_greedy: false,
            sub_top_k: 50,
            sub_temperature: 0.9,
            seed: 0,
            max_frames: 0,
            streaming: false,
            stream_context: STREAM_CONTEXT,
        }
    }
}

/// Raw logits of the first steps, for verification against the reference.
#[derive(Default)]
pub struct GenTrace {
    /// The talker's prefill input rows `[prompt, hidden]`.
    pub prefill_embeds: Vec<f32>,
    /// Talker logits (before any processor) of the prefill and the next steps.
    pub talker_logits: Vec<Vec<f32>>,
    /// Code-predictor logits of frame 0 (15 rows).
    pub predictor_logits: Vec<Vec<f32>>,
}

pub struct Synthesis {
    /// `[frames, groups]` codes, the end-of-speech frame excluded.
    pub codes: Vec<u32>,
    pub frames: usize,
    pub wav: Vec<f32>,
    pub sample_rate: u32,
    pub prefill: Duration,
    pub generate: Duration,
    pub vocode: Duration,
}

/// KV cache of one Qwen3 stack (F32 rows).
pub struct LmSession<B: Backend> {
    k_cache: Vec<B::Buffer>,
    v_cache: Vec<B::Buffer>,
    pos: usize,
    cap: usize,
    kv: KvFormat,
}

/// Activations of one stack's passes.
pub struct LmWorkspace<B: Backend> {
    rows: usize,
    pub x: B::Buffer,
    hb: B::Buffer,
    q: B::Buffer,
    qn: B::Buffer,
    k: B::Buffer,
    kn: B::Buffer,
    v: B::Buffer,
    attn: B::Buffer,
    o: B::Buffer,
    g: B::Buffer,
    u: B::Buffer,
    last: B::Buffer,
    pub normed: B::Buffer,
    pub logits: B::Buffer,
}

impl<B: Backend> LmWorkspace<B> {
    fn new(b: &B, c: &LmConfig, rows: usize, logits: usize) -> Result<Self> {
        let (h, qd, kvd) = (c.hidden, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        Ok(LmWorkspace {
            rows,
            x: b.alloc(rows * h)?,
            hb: b.alloc(rows * h)?,
            q: b.alloc(rows * qd)?,
            qn: b.alloc(rows * qd)?,
            k: b.alloc(rows * kvd)?,
            kn: b.alloc(rows * kvd)?,
            v: b.alloc(rows * kvd)?,
            attn: b.alloc(rows * qd)?,
            o: b.alloc(rows * h)?,
            g: b.alloc(rows * c.ffn)?,
            u: b.alloc(rows * c.ffn)?,
            last: b.alloc(h)?,
            normed: b.alloc(h)?,
            logits: b.alloc(logits)?,
        })
    }
}

/// Streaming: frames in the first audio chunk (320 ms), the second, and every later one.
pub const STREAM_FIRST: usize = 4;
pub const STREAM_SECOND: usize = 8;
pub const STREAM_CHUNK: usize = 16;
/// Frames of left context the codec transformer sees for each streamed chunk. Its 8 layers of
/// 72-frame windows reach back ~570 frames; 300 (one whole-decode chunk) makes the streamed
/// audio equal one decode of all the codes (121 dB vs 17 at 25 frames, 41 at 100), and costs
/// nothing measurable since only the transformer runs over the context.
pub const STREAM_CONTEXT: usize = codec::CHUNK_FRAMES;

/// A KV session and workspace of one stack, kept across requests and regrown when a request
/// needs more rows.
pub struct StackState<B: Backend> {
    inner: Option<(LmSession<B>, LmWorkspace<B>)>,
}

impl<B: Backend> Default for StackState<B> {
    fn default() -> Self {
        StackState { inner: None }
    }
}

impl<B: Backend> StackState<B> {
    /// The session (position reset to 0) and workspace for `cap` KV rows and passes of `rows`.
    fn get(
        &mut self,
        b: &B,
        c: &LmConfig,
        cap: usize,
        rows: usize,
        logits: usize,
        kv: KvFormat,
    ) -> Result<(&mut LmSession<B>, &mut LmWorkspace<B>)> {
        let fits = self
            .inner
            .as_ref()
            .is_some_and(|(s, w)| s.cap >= cap && s.kv == kv && w.rows >= rows);
        if !fits {
            let (old_cap, old_rows) = self.inner.as_ref().map_or((0, 0), |(s, w)| (s.cap, w.rows));
            // Free the old buffers first, and grow with headroom so a slightly longer request
            // does not reallocate.
            self.inner = None;
            let cap = cap.max(old_cap).next_multiple_of(256);
            let rows = rows.max(old_rows).next_multiple_of(16);
            self.inner = Some((
                session(b, c, cap, kv)?,
                LmWorkspace::new(b, c, rows, logits)?,
            ));
        }
        let (s, w) = self.inner.as_mut().expect("allocated above");
        s.pos = 0;
        Ok((s, w))
    }
}

/// Device buffers of [`Qwen3Tts::synthesize`], reused across requests.
pub struct TtsState<B: Backend> {
    talker: StackState<B>,
    predictor: StackState<B>,
    codec: CodecWorkspace<B>,
    hist: Option<B::Buffer>,
    codes: Option<B::Buffer>,
}

impl<B: Backend> Default for TtsState<B> {
    fn default() -> Self {
        TtsState {
            talker: StackState::default(),
            predictor: StackState::default(),
            codec: CodecWorkspace::default(),
            hist: None,
            codes: None,
        }
    }
}

fn session<B: Backend>(b: &B, c: &LmConfig, cap: usize, kv: KvFormat) -> Result<LmSession<B>> {
    kv.check_head_dim(c.head_dim)?;
    let slots = kv
        .cache_slots(cap, c.kv_heads, c.head_dim)
        .ok_or_else(|| Error::Shape(format!("tts KV cache of {cap} rows overflows")))?;
    let mut k_cache = Vec::with_capacity(c.layers);
    let mut v_cache = Vec::with_capacity(c.layers);
    for _ in 0..c.layers {
        k_cache.push(b.alloc(slots)?);
        v_cache.push(b.alloc(slots)?);
    }
    Ok(LmSession {
        k_cache,
        v_cache,
        pos: 0,
        cap,
        kv,
    })
}

/// One pass of `n` rows already in `ws.x` at the session's position; leaves the final-norm
/// output of the last row in `ws.normed`.
fn lm_pass<B: Backend>(
    b: &B,
    st: &LmStack<B>,
    c: &LmConfig,
    s: &mut LmSession<B>,
    ws: &mut LmWorkspace<B>,
    n: usize,
) -> Result<()> {
    if n == 0 || n > ws.rows || s.pos + n > s.cap {
        return Err(Error::Shape(format!(
            "tts pass of {n} rows at {} (workspace {}, capacity {})",
            s.pos, ws.rows, s.cap
        )));
    }
    let (h, hd, eps, pos0) = (c.hidden, c.head_dim, c.rms_eps, s.pos);
    let rope = |heads| RopeShape {
        tokens: n,
        heads,
        head_dim: hd,
        rotary_dim: hd,
        pos0,
        theta: c.rope_theta,
    };
    for (li, l) in st.layers.iter().enumerate() {
        b.rms_norm(&ws.x, &l.attn_norm, &mut ws.hb, n, h, eps, NormKind::Plain)?;
        b.linear(&ws.hb, &l.q(), &mut ws.q, n)?;
        b.linear(&ws.hb, &l.k(), &mut ws.k, n)?;
        b.linear(&ws.hb, &l.v(), &mut ws.v, n)?;
        b.rms_norm_groups(&ws.q, &l.q_norm, &mut ws.qn, n, c.heads, hd, eps)?;
        b.rms_norm_groups(&ws.k, &l.k_norm, &mut ws.kn, n, c.kv_heads, hd, eps)?;
        b.rope(&mut ws.qn, rope(c.heads))?;
        b.rope(&mut ws.kn, rope(c.kv_heads))?;
        b.kv_store(
            &ws.kn,
            &ws.v,
            &mut s.k_cache[li],
            &mut s.v_cache[li],
            KvStoreShape {
                tokens: n,
                kv_heads: c.kv_heads,
                head_dim: hd,
                pos0,
                format: s.kv,
            },
        )?;
        b.attention(
            &ws.qn,
            &s.k_cache[li],
            &s.v_cache[li],
            &mut ws.attn,
            AttnShape {
                tokens: n,
                heads: c.heads,
                kv_heads: c.kv_heads,
                head_dim: hd,
                pos0,
                kv: s.kv,
            },
        )?;
        b.linear(&ws.attn, &l.o.view(), &mut ws.o, n)?;
        b.add_rms_norm(&mut ws.x, &ws.o, &l.ffn_norm, &mut ws.hb, n, h, eps, NormKind::Plain)?;
        b.linear(&ws.hb, &l.gate(), &mut ws.g, n)?;
        b.linear(&ws.hb, &l.up(), &mut ws.u, n)?;
        b.silu_mul(&mut ws.g, &ws.u, n * l.ffn)?;
        b.linear(&ws.g, &l.down.view(), &mut ws.o, n)?;
        b.add(&mut ws.x, &ws.o, n * h)?;
    }
    s.pos += n;
    b.copy(&ws.x, (n - 1) * h, &mut ws.last, 0, h)?;
    b.rms_norm(&ws.last, &st.norm, &mut ws.normed, 1, h, eps, NormKind::Plain)
}

fn download<B: Backend>(b: &B, x: &B::Buffer, len: usize) -> Result<Vec<f32>> {
    let mut h = vec![0f32; b.len(x)];
    b.synchronize()?;
    b.download(x, &mut h)?;
    h.truncate(len);
    Ok(h)
}

/// Index of the largest value (ties to the lower index).
pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}

impl<B: Backend> Qwen3Tts<B> {
    /// Loads a checkpoint directory (`config.json`, `model.safetensors`,
    /// `speech_tokenizer/{config.json,model.safetensors}`).
    pub fn load(b: &B, dir: &Path, precision: Precision) -> Result<Self> {
        let cfg = TtsConfig::from_dir(dir)?;
        let (talker, pred, lm_bytes) = weights::load_lm(b, dir, &cfg, precision)?;
        let (codec, codec_bytes) = weights::load_codec(b, dir, &cfg.codec, precision.codec)?;
        Ok(Qwen3Tts {
            cfg,
            talker,
            pred,
            codec,
            precision,
            lm_bytes,
            codec_bytes,
            kv: KvFormat::F32,
        })
    }

    pub fn codec(&self) -> Codec<'_, B> {
        Codec {
            w: &self.codec,
            cfg: &self.cfg.codec,
        }
    }

    /// `text_projection(text_embedding(ids))` into `out` (`[ids.len(), hidden]`).
    fn project_text(&self, b: &B, ids: &[u32], out: &mut B::Buffer) -> Result<()> {
        let th = self.cfg.text_hidden;
        let mut rows = Vec::with_capacity(ids.len() * th);
        for &id in ids {
            let id = id as usize;
            if id >= self.cfg.text_vocab {
                return Err(Error::Shape(format!("text id {id} out of range")));
            }
            rows.extend(
                self.talker.text_embed[id * th..(id + 1) * th]
                    .iter()
                    .map(|&v| bf16_to_f32(v)),
            );
        }
        let n = ids.len();
        let x = b.upload(&rows)?;
        let mut h = b.alloc(n * th)?;
        self.talker.text_fc1.apply(b, &x, &mut h, n)?;
        b.silu(&mut h, n * th)?;
        self.talker.text_fc2.apply(b, &h, out, n)
    }

    /// Codec ids of the prompt's codec part: think / language tags, the speaker, pad, bos.
    fn codec_prefix(&self, voice: &Voice) -> Result<Vec<u32>> {
        let c = &self.cfg;
        let spk = voice.speaker.to_lowercase();
        let speaker = *c
            .speakers
            .get(&spk)
            .ok_or_else(|| Error::Config(format!("unknown speaker {spk}")))?;
        let lang = voice.language.to_lowercase();
        let mut language = if lang == "auto" {
            None
        } else {
            Some(
                *c.languages
                    .get(&lang)
                    .ok_or_else(|| Error::Config(format!("unknown language {lang}")))?,
            )
        };
        if lang == "chinese" || lang == "auto" {
            if let Some(d) = c.speaker_dialect.get(&spk) {
                language = Some(
                    *c.languages
                        .get(d)
                        .ok_or_else(|| Error::Config(format!("unknown dialect {d}")))?,
                );
            }
        }
        let i = &c.ids;
        let mut v = match language {
            None => vec![i.codec_nothink, i.codec_think_bos, i.codec_think_eos],
            Some(l) => vec![i.codec_think, i.codec_think_bos, l, i.codec_think_eos],
        };
        v.extend([speaker, i.codec_pad, i.codec_bos]);
        Ok(v)
    }

    fn codec_embed(&self) -> &Mat<B> {
        &self.talker.codec_embed
    }

    /// Synthesizes `text_ids` (the BPE ids of the text alone) as `voice`.
    ///
    /// `st` holds the device buffers across calls (they grow to the largest request). With
    /// `on_audio`, audio is vocoded and handed over while the frames are generated: the first
    /// [`STREAM_FIRST`] frames, then [`STREAM_SECOND`], then every [`STREAM_CHUNK`] (each chunk
    /// decoded with [`STREAM_CONTEXT`] frames of left context); returning false stops generation.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize(
        &self,
        b: &B,
        st: &mut TtsState<B>,
        text_ids: &[u32],
        voice: &Voice,
        sp: &Sampling,
        mut trace: Option<&mut GenTrace>,
        mut on_audio: Option<&mut dyn FnMut(&[f32]) -> bool>,
    ) -> Result<Synthesis> {
        if text_ids.is_empty() {
            return Err(Error::Config("empty text".into()));
        }
        let c = &self.cfg;
        let (t, pc) = (&c.talker, &c.predictor);
        let h = t.hidden;
        let ids = &c.ids;
        let t0 = Instant::now();

        // Text rows: role (3), the text, tts bos / eos / pad.
        let n_text = text_ids.len();
        let mut tids = vec![ids.im_start, ids.assistant, ids.newline];
        tids.extend_from_slice(text_ids);
        tids.extend([ids.tts_bos, ids.tts_eos, ids.tts_pad]);
        let mut proj = b.alloc(tids.len() * h)?;
        self.project_text(b, &tids, &mut proj)?;
        let row = |i: usize| i * h;
        let (bos_row, eos_row, pad_row) = (3 + n_text, 4 + n_text, 5 + n_text);

        // Prompt rows after the role: (text row, codec id) pairs summed (docs/qwen3_tts.md#prompt).
        // The codec prefix rides on tts_pad, its codec_pad on tts_bos; then either the whole text
        // over codec_pad, tts_eos, and codec_bos on tts_pad (non-streaming, the reference API's
        // default), or only the first text row on codec_bos with the rest fed one per frame.
        let prefix = self.codec_prefix(voice)?;
        let nc = prefix.len();
        let mut text_rows: Vec<usize> = vec![pad_row; nc - 2];
        text_rows.push(bos_row);
        let mut codec_ids: Vec<u32> = prefix[..nc - 1].to_vec();
        let trailing_rows: Vec<usize> = if sp.streaming {
            text_rows.push(3);
            codec_ids.push(ids.codec_bos);
            (4..3 + n_text).chain([eos_row]).collect()
        } else {
            text_rows.extend(3..3 + n_text);
            text_rows.extend([eos_row, pad_row]);
            codec_ids.extend(std::iter::repeat_n(ids.codec_pad, n_text + 1));
            codec_ids.push(ids.codec_bos);
            Vec::new()
        };
        let nr = codec_ids.len();
        let prompt = 3 + nr;
        let max_frames = if sp.max_frames > 0 {
            sp.max_frames
        } else {
            (30 + 15 * n_text).min(2048)
        };
        let (ts, tw) = st
            .talker
            .get(b, t, prompt + max_frames + 1, prompt, t.vocab, self.kv)?;
        b.copy(&proj, 0, &mut tw.x, 0, 3 * h)?;
        let mut cx = b.alloc(nr * h)?;
        b.embed(&codec_ids, &self.codec_embed().view(), &mut cx)?;
        let mut sx = b.alloc(nr * h)?;
        for (r, &src) in text_rows.iter().enumerate() {
            b.copy(&proj, row(src), &mut sx, row(r), h)?;
        }
        b.add(&mut sx, &cx, nr * h)?;
        b.copy(&sx, 0, &mut tw.x, row(3), nr * h)?;
        // Trailing text rows, fed one per frame; then tts_pad.
        let n_trail = trailing_rows.len();
        let mut trailing = b.alloc(n_trail.max(1) * h)?;
        for (r, &src) in trailing_rows.iter().enumerate() {
            b.copy(&proj, row(src), &mut trailing, row(r), h)?;
        }
        let mut pad = b.alloc(h)?;
        b.copy(&proj, row(pad_row), &mut pad, 0, h)?;
        if let Some(tr) = trace.as_deref_mut() {
            tr.prefill_embeds = download(b, &tw.x, prompt * h)?;
        }

        // Prefill.
        lm_pass(b, &self.talker.stack, t, ts, tw, prompt)?;
        let groups = c.groups;
        let vocab = t.vocab;
        // Device-side choices: code 0 of every frame (the repetition penalty's history), and all
        // codes `[frame, groups]`; ids as u32 bits in f32 slots (as sample_to writes them).
        let hist = &mut st.hist;
        let codes_dev = &mut st.codes;
        let need = |b: &B, buf: &mut Option<B::Buffer>, len: usize| -> Result<()> {
            if buf.as_ref().is_none_or(|x| b.len(x) < len) {
                *buf = Some(b.alloc(len)?);
            }
            Ok(())
        };
        need(b, hist, max_frames + 1)?;
        need(b, codes_dev, (max_frames + 1) * groups)?;
        let (hist, codes_dev) = (hist.as_mut().unwrap(), codes_dev.as_mut().unwrap());
        // Processors as additive biases: codec ids past the codebook are suppressed except EOS,
        // and EOS too for the first two frames (min_new_tokens 2).
        let suppress_lo = vocab.saturating_sub(1024);
        let mut bias = vec![0f32; vocab];
        for (i, v) in bias.iter_mut().enumerate().skip(suppress_lo) {
            if i as u32 != ids.codec_eos {
                *v = f32::NEG_INFINITY;
            }
        }
        let suppress = b.upload(&bias)?;
        bias[ids.codec_eos as usize] = f32::NEG_INFINITY;
        let suppress_eos = b.upload(&bias)?;
        let talker_temp = if sp.greedy { 0.0 } else { sp.temperature };
        let sub_temp = if sp.sub_greedy {
            0.0
        } else {
            sp.sub_temperature
        };
        let head = self.talker.codec_head.view();
        let talker_sample = |b: &B,
                             tw: &mut LmWorkspace<B>,
                             hist: &mut B::Buffer,
                             codes_dev: &mut B::Buffer,
                             f: usize,
                             tr: Option<&mut GenTrace>|
         -> Result<()> {
            b.linear(&tw.normed, &head, &mut tw.logits, 1)?;
            if let Some(tr) = tr {
                if tr.talker_logits.len() < 4 {
                    tr.talker_logits.push(download(b, &tw.logits, vocab)?);
                }
            }
            if sp.repetition_penalty != 1.0 {
                b.repetition_penalty_ids(&mut tw.logits, vocab, hist, 0, f, sp.repetition_penalty)?;
            }
            b.add(
                &mut tw.logits,
                if f < 2 { &suppress_eos } else { &suppress },
                vocab,
            )?;
            let counter = (f * groups) as u64;
            b.sample_to(
                &tw.logits,
                vocab,
                sp.top_k.min(vocab),
                talker_temp,
                sp.seed,
                counter,
                hist,
                f,
            )?;
            b.copy(hist, f, codes_dev, f * groups, 1)?;
            b.fetch_u32_begin(hist, f, f % 8)
        };
        talker_sample(b, tw, hist, codes_dev, 0, trace.as_deref_mut())?;
        let prefill = t0.elapsed();

        // Frames. Code 0 of frame f is sampled at the end of the talker step before it; the host
        // reads it back only to stop at EOS, after queueing the frame's code predictor (which is
        // wasted on the EOS frame), so the device never waits for the host.
        let t1 = Instant::now();
        let (ps, pw) = st.predictor.get(b, pc, groups + 1, 2, pc.vocab, self.kv)?;
        let mut acc = b.alloc(h)?;
        let mut e = b.alloc(h)?;
        let spf = c.codec.samples_per_frame();
        let mut wav: Vec<f32> = Vec::new();
        let mut emitted = 0;
        let mut vocode = Duration::ZERO;
        let mut frames = 0;
        let mut cancelled = false;
        let emit = |b: &B,
                    st_codec: &mut CodecWorkspace<B>,
                    codes_dev: &B::Buffer,
                    from: usize,
                    to: usize,
                    wav: &mut Vec<f32>|
         -> Result<Vec<f32>> {
            let ctx = from.saturating_sub(sp.stream_context);
            let all = download(b, codes_dev, to * groups)?;
            let codes: Vec<u32> = all[ctx * groups..].iter().map(|v| v.to_bits()).collect();
            let chunk = self.codec().decode_tail(b, st_codec, &codes, from - ctx)?;
            debug_assert_eq!(chunk.len(), (to - from) * spf);
            wav.extend_from_slice(&chunk);
            Ok(chunk)
        };
        for f in 0..max_frames {
            // Code predictor: [talker hidden, embed(code 0)], then one row per code.
            ps.pos = 0;
            b.copy(&tw.normed, 0, &mut pw.x, 0, h)?;
            b.embed_from(hist, f, 1, &self.codec_embed().view(), &mut acc)?;
            b.copy(&acc, 0, &mut pw.x, h, h)?;
            let mut n = 2;
            for gi in 0..groups - 1 {
                lm_pass(b, &self.pred.stack, pc, ps, pw, n)?;
                b.linear(&pw.normed, &self.pred.heads[gi].view(), &mut pw.logits, 1)?;
                if f == 0 {
                    if let Some(tr) = trace.as_deref_mut() {
                        tr.predictor_logits.push(download(b, &pw.logits, pc.vocab)?);
                    }
                }
                let slot = f * groups + gi + 1;
                b.sample_to(
                    &pw.logits,
                    pc.vocab,
                    sp.sub_top_k.min(pc.vocab),
                    sub_temp,
                    sp.seed,
                    slot as u64,
                    codes_dev,
                    slot,
                )?;
                b.embed_from(codes_dev, slot, 1, &self.pred.embeds[gi].view(), &mut e)?;
                b.add(&mut acc, &e, h)?;
                b.copy(&e, 0, &mut pw.x, 0, h)?;
                n = 1;
            }
            if b.fetch_u32(hist, f, f % 8)? == ids.codec_eos {
                break;
            }
            frames = f + 1;
            if frames < max_frames {
                // Talker step: the frame's summed embeddings plus the next text row (or tts_pad).
                if f < n_trail {
                    b.copy(&trailing, row(f), &mut tw.x, 0, h)?;
                } else {
                    b.copy(&pad, 0, &mut tw.x, 0, h)?;
                }
                b.add(&mut tw.x, &acc, h)?;
                lm_pass(b, &self.talker.stack, t, ts, tw, 1)?;
                talker_sample(b, tw, hist, codes_dev, f + 1, trace.as_deref_mut())?;
            }
            if let Some(cb) = on_audio.as_deref_mut() {
                let due = match emitted {
                    0 => STREAM_FIRST,
                    e if e < STREAM_FIRST + STREAM_SECOND => STREAM_SECOND,
                    _ => STREAM_CHUNK,
                };
                if frames - emitted >= due {
                    let tv = Instant::now();
                    let chunk = emit(b, &mut st.codec, codes_dev, emitted, frames, &mut wav)?;
                    vocode += tv.elapsed();
                    emitted = frames;
                    if !cb(&chunk) {
                        cancelled = true;
                        break;
                    }
                }
            }
        }
        let codes: Vec<u32> = download(b, codes_dev, frames * groups)?
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let generate = t1.elapsed().saturating_sub(vocode);

        let t2 = Instant::now();
        if frames > emitted && !cancelled {
            if let Some(cb) = on_audio.as_deref_mut() {
                let chunk = emit(b, &mut st.codec, codes_dev, emitted, frames, &mut wav)?;
                cb(&chunk);
            } else {
                wav = self.codec().decode(b, &mut st.codec, &codes)?;
            }
        }
        vocode += t2.elapsed();
        Ok(Synthesis {
            frames,
            codes,
            wav,
            sample_rate: c.codec.sample_rate,
            prefill,
            generate,
            vocode,
        })
    }
}
