//! Qwen3-ASR: Whisper-style log-mel, the AuT audio encoder and a Qwen3 dense decoder, loaded
//! straight from the llama.cpp GGUF pair. The mathematics is specified in docs/qwen3_asr.md.
//!
//! This is the single-request path that the oracle checks; batched serving builds on the same
//! pieces.

pub mod config;
pub mod mel;
pub mod weights;

use std::path::Path;

use velox_core::backend::{
    AttnShape, GeluKind, Im2colShape, KvStoreShape, NormKind, PoolShape, QkvRopeShape, RopeShape,
};
use velox_core::{Backend, Error, KvFormat, Result, WeightView, GRAPH_KV_BUCKET, GRAPH_STATIC};

use config::EncConfig;
pub use config::{
    is_stop, AsrConfig, ASR_TEXT, AUDIO_END, AUDIO_PAD, AUDIO_START, ENDOFTEXT, IM_END, IM_START,
};
use mel::MelFrontend;
use weights::{DecWeights, EncWeights, Files, LayerWindow, Linear, StreamedLayer};

pub struct Qwen3Asr<B: Backend> {
    pub cfg: AsrConfig,
    enc: EncWeights<B>,
    dec: DecWeights<B>,
    mel: MelFrontend,
    /// [`chunk_positions`] for [`POS_CHUNKS`] chunks, on the device.
    pos: B::Buffer,
    pos_rows: usize,
    /// The decoder workspace every request uses: static decode graphs replay on its buffers.
    dec_ws: std::sync::Mutex<DecWorkspace<B>>,
    /// The encoder's scratch, reused by every encode (see [`EncWorkspace`]).
    enc_ws: std::sync::Mutex<EncWorkspace<B>>,
    /// The streamed decoder layers' window ([`DecWeights::streamed`]); `None` without such layers,
    /// and while parked (they are then read from system RAM in place).
    dec_window: std::sync::Mutex<Option<LayerWindow<B>>>,
    pub bytes: u64,
    /// Pinned copies of the weight matrices ([`Self::park`]), kept across [`Self::unpark`].
    host_copies: Vec<Option<B::Buffer>>,
    parked: bool,
}

/// A device buffer that grows on demand and is otherwise kept: `cudaFree` synchronizes the
/// device and `cudaMalloc` + memset are not cheap either, so per-call scratch costs far more
/// than the kernels it serves on short clips.
struct Grow<B: Backend>(Option<(B::Buffer, usize)>);

impl<B: Backend> Default for Grow<B> {
    fn default() -> Self {
        Grow(None)
    }
}

impl<B: Backend> Grow<B> {
    /// The buffer, at least `len` long. Contents are whatever the last user left: every caller
    /// writes the range it reads.
    fn get(&mut self, b: &B, len: usize) -> Result<&mut B::Buffer> {
        if self.0.as_ref().is_none_or(|(_, cap)| *cap < len) {
            // A quarter of headroom, so a slowly growing clip length does not reallocate every time.
            let cap = len + len / 4;
            self.0 = None; // free the old one first: the new one may need its memory
            self.0 = Some((b.alloc(cap)?, cap));
        }
        Ok(&mut self.0.as_mut().expect("allocated above").0)
    }

    /// The buffer itself, at least `len` long, for a caller that keeps it past this call;
    /// [`Grow::give`] hands it back.
    fn take(&mut self, b: &B, len: usize) -> Result<(B::Buffer, usize)> {
        match self.0.take() {
            Some((buf, cap)) if cap >= len => Ok((buf, cap)),
            old => {
                drop(old);
                let cap = len + len / 4;
                Ok((b.alloc(cap)?, cap))
            }
        }
    }

    /// Keeps `buf` (of `cap` slots) for the next [`Grow::take`] unless a larger one is held.
    fn give(&mut self, buf: B::Buffer, cap: usize) {
        if self.0.as_ref().is_none_or(|(_, have)| *have < cap) {
            self.0 = Some((buf, cap));
        }
    }
}

/// Encoder scratch reused across encodes. Measured on an RTX 5060 Ti (Windows / WDDM) with 20
/// realtime call streams: admission (encode + prefill) took 195 ms per group of ~90 rows while
/// the GPU was busy about a third of the time; the rest was the ~16 allocations, frees and
/// uploads per encode. The returned embeddings are still allocated per call (the caller keeps them).
pub struct EncWorkspace<B: Backend> {
    img: Grow<B>,
    cols: Grow<B>,
    acts: [Grow<B>; 3],
    tr: Grow<B>,
    rows: Grow<B>,
    x: Grow<B>,
    pos: Grow<B>,
    hbuf: Grow<B>,
    q: Grow<B>,
    k: Grow<B>,
    v: Grow<B>,
    attn: Grow<B>,
    o: Grow<B>,
    f: Grow<B>,
    /// The returned embeddings: a server hands them back with [`Qwen3Asr::recycle_audio`] once
    /// prefilled. Allocating them per call was the last allocation on the request path, and the
    /// one that hurt: past ~1 MB (8 s of audio) a WDDM `cudaMalloc` took 127 ms on average and up
    /// to 0.5 s on a near-full RTX 5060 Ti, so a 16 s clip took 211 ms against 45 ms for 8 s.
    out: Grow<B>,
    /// Capacity of the embeddings last handed out (what [`Qwen3Asr::recycle_audio`] gives back).
    out_cap: usize,
    /// Where the layers' matrices pass through the device when they stay in system RAM.
    window: Option<LayerWindow<B>>,
}

fn poisoned() -> Error {
    Error::Backend("weight window poisoned".into())
}

/// `VELOX_ASR_DECODER_WINDOW_MIB` (default 0: off): device memory the decoder's matrices may take,
/// the embedding (also the output head) included. Layers past it stay in system RAM and are copied
/// in by every pass, so a decode step takes as long as PCIe needs for them.
fn decoder_budget() -> u64 {
    let v = std::env::var("VELOX_ASR_DECODER_WINDOW_MIB");
    v.ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
}

/// Cards with more device memory than this keep the encoder on the device by default.
const ENCODER_HOST_MAX_DEVICE_BYTES: usize = 40 << 30;

/// Whether the encoder layers' matrices (~0.3 GB) stay in system RAM and pass through a two-layer
/// device window ([`LayerWindow`]). An encode reads each of them once, so it costs one PCIe copy of
/// them per admitted group, most of it beside the kernels; the decoder reads its own every step and stays on the device.
///
/// `setting` is `VELOX_ASR_ENCODER_HOST` (1: system RAM, 0: device). Unset or empty, the card
/// decides: memory is only worth the copy where it is short.
fn encoder_on_host(setting: Option<&str>, device_bytes: Option<usize>) -> bool {
    match setting.map(str::trim) {
        Some(v) if !v.is_empty() => v != "0",
        _ => device_bytes.is_some_and(|n| n <= ENCODER_HOST_MAX_DEVICE_BYTES),
    }
}

impl<B: Backend> Default for EncWorkspace<B> {
    fn default() -> Self {
        EncWorkspace {
            img: Grow::default(),
            cols: Grow::default(),
            acts: Default::default(),
            tr: Grow::default(),
            rows: Grow::default(),
            x: Grow::default(),
            pos: Grow::default(),
            hbuf: Grow::default(),
            q: Grow::default(),
            k: Grow::default(),
            v: Grow::default(),
            attn: Grow::default(),
            o: Grow::default(),
            f: Grow::default(),
            out: Grow::default(),
            out_cap: 0,
            window: None,
        }
    }
}

/// Intermediate results of [`Qwen3Asr::encode_traced`], for verification.
pub struct EncodeTrace {
    pub mel: Vec<f32>,
    pub frames: usize,
    /// Encoder input: conv_out rows plus positions, `[tokens, d]`.
    pub conv: Vec<f32>,
    /// Each block's output, `[tokens, d]`.
    pub layers: Vec<Vec<f32>>,
}

/// Sinusoidal position table rows `0 .. rows` of width `d`.
fn sinusoids(rows: usize, d: usize) -> Vec<f32> {
    let half_d = d / 2;
    let inc = (10_000f64).ln() / (half_d as f64 - 1.0);
    let mut out = vec![0f32; rows * d];
    for t in 0..rows {
        for j in 0..half_d {
            let a = t as f64 * (-(j as f64) * inc).exp();
            out[t * d + j] = a.sin() as f32;
            out[t * d + half_d + j] = a.cos() as f32;
        }
    }
    out
}

/// Conv chunks per device pass: bounds the im2col scratch (conv2's patches are ~28 MB per chunk).
const CONV_GROUP: usize = 4;

/// Chunks the device position table covers; longer clips build theirs per call.
const POS_CHUNKS: usize = 120;

/// Encoder positions for `chunks` full chunks: the per-chunk table repeated, so any clip's
/// positions (a tail chunk included) are a prefix of it.
fn chunk_positions(chunks: usize, per_chunk: usize, d: usize) -> Vec<f32> {
    let table = sinusoids(per_chunk, d);
    (0..chunks).flat_map(|_| table.iter().copied()).collect()
}

impl<B: Backend> Qwen3Asr<B> {
    /// The weight matrices (encoder and decoder) that live on the device, in a fixed order.
    fn mats_mut(&mut self) -> Vec<&mut B::Buffer> {
        let mut v: Vec<&mut B::Buffer> = Vec::new();
        let (enc, dec) = (&mut self.enc, &mut self.dec);
        for (m, _) in enc.conv.iter_mut() {
            v.push(&mut m.buf);
        }
        v.push(&mut enc.conv_out.buf);
        let layers = if enc.layers_on_host { &mut [][..] } else { &mut enc.layers[..] };
        for l in layers {
            for lin in [&mut l.q, &mut l.k, &mut l.v, &mut l.out, &mut l.fc1, &mut l.fc2] {
                v.push(&mut lin.w.buf);
            }
        }
        v.push(&mut enc.proj1.w.buf);
        v.push(&mut enc.proj2.w.buf);
        v.push(&mut dec.embed.buf);
        for l in dec.layers[..dec.stream_from].iter_mut() {
            for m in [&mut l.qkv, &mut l.o, &mut l.gate_up, &mut l.down] {
                v.push(&mut m.buf);
            }
        }
        if let Some(o) = dec.output.as_mut() {
            v.push(&mut o.buf);
        }
        v
    }

    pub fn is_parked(&self) -> bool {
        self.parked
    }

    /// Moves the weight matrices to pinned system RAM the device can read and frees their device
    /// memory; returns the bytes freed. The first call copies them out, later ones reuse the
    /// copies [`Self::unpark`] kept. Recorded graphs read the old addresses: callers
    /// [`Backend::forget_graphs`] after this and after [`Self::unpark`].
    pub fn park(&mut self, b: &B) -> Result<u64> {
        if self.parked {
            return Ok(0);
        }
        b.synchronize()?;
        let mut freed = self.close_windows(b)?;
        let mut copies = std::mem::take(&mut self.host_copies);
        {
            let mats = self.mats_mut();
            copies.resize_with(mats.len(), || None);
            for (buf, copy) in mats.into_iter().zip(copies.iter_mut()) {
                if b.host_bytes(buf).is_some() {
                    continue;
                }
                let len = b.len(buf);
                let host = match copy.take() {
                    Some(h) => h,
                    None => {
                        let mut h = b.alloc_host(len)?;
                        if b.host_bytes(&h).is_none() {
                            return Err(velox_core::Error::Unsupported("park: no pinned system memory".into()));
                        }
                        b.copy(buf, 0, &mut h, 0, len)?;
                        h
                    }
                };
                let dev = std::mem::replace(buf, host);
                b.synchronize()?;
                drop(dev);
                freed += 4 * len as u64;
            }
        }
        self.host_copies = copies;
        self.parked = true;
        velox_core::parked::parked(freed);
        // Small matrices came from the allocator's pool, which would keep them: back to the driver.
        b.release_unused_memory()?;
        Ok(freed)
    }

    /// Device memory [`Self::unpark`] will take.
    pub fn parked_bytes(&mut self, b: &B) -> u64 {
        if !self.parked {
            return 0;
        }
        let mats: u64 = self.mats_mut().into_iter().map(|m| 4 * b.len(m) as u64).sum();
        mats + self.window_bytes(b)
    }

    /// Brings the parked weight matrices back to device memory; returns the bytes allocated. On
    /// failure (no device memory) the model stays parked, still usable.
    pub fn unpark(&mut self, b: &B) -> Result<u64> {
        b.in_weight_memory(|| self.unpark_inner(b))
    }

    fn unpark_inner(&mut self, b: &B) -> Result<u64> {
        if !self.parked {
            return Ok(0);
        }
        // All or nothing: allocate first, so a failure leaves every matrix where it was.
        let lens: Vec<usize> = self.mats_mut().into_iter().map(|m| b.len(m)).collect();
        let mut devs = Vec::with_capacity(lens.len());
        for &len in &lens {
            devs.push(b.alloc(len)?);
        }
        let mut bytes = self.open_windows(b)?;
        let mut copies = std::mem::take(&mut self.host_copies);
        copies.resize_with(lens.len(), || None);
        for ((buf, mut dev), copy) in self.mats_mut().into_iter().zip(devs).zip(copies.iter_mut()) {
            let len = b.len(buf);
            b.copy(buf, 0, &mut dev, 0, len)?;
            *copy = Some(std::mem::replace(buf, dev));
            bytes += 4 * len as u64;
        }
        b.synchronize()?;
        self.host_copies = copies;
        self.parked = false;
        velox_core::parked::unparked(bytes);
        Ok(bytes)
    }

    pub fn load(b: &B, text: &Path, mmproj: &Path) -> Result<Self> {
        b.in_weight_memory(|| Self::load_inner(b, text, mmproj))
    }

    fn load_inner(b: &B, text: &Path, mmproj: &Path) -> Result<Self> {
        let files = Files::open(text, mmproj)?;
        let cfg = AsrConfig::from_gguf(&files.text, &files.mmproj)?;
        let on_host = encoder_on_host(
            std::env::var("VELOX_ASR_ENCODER_HOST").ok().as_deref(),
            b.mem_info().map(|(_, total)| total),
        );
        let (enc, eb) = weights::load_encoder(b, &files, &cfg, on_host)?;
        let (dec, db) = weights::load_decoder(b, &files, &cfg, decoder_budget())?;
        if !dec.streamed().is_empty() {
            eprintln!(
                "asr decoder: {} of {} layers stay in system RAM and pass through a two-layer window",
                dec.streamed().len(),
                dec.layers.len()
            );
        }
        let per = EncConfig::chunk_tokens(cfg.enc.chunk_frames);
        let pos = b.upload(&chunk_positions(POS_CHUNKS, per, cfg.enc.d))?;
        let dec_ws = std::sync::Mutex::new(DecWorkspace::new(b, &cfg)?);
        let mut m = Qwen3Asr {
            dec_ws,
            enc_ws: std::sync::Mutex::new(EncWorkspace::default()),
            dec_window: std::sync::Mutex::new(None),
            pos,
            pos_rows: POS_CHUNKS * per,
            cfg,
            enc,
            dec,
            mel: MelFrontend::new(),
            bytes: eb + db,
            host_copies: Vec::new(),
            parked: false,
        };
        m.open_windows(b)?;
        Ok(m)
    }

    /// Allocates the weight windows of the layers in system RAM; returns their bytes.
    fn open_windows(&mut self, b: &B) -> Result<u64> {
        let enc = match self.enc.layers_on_host {
            true => Some(LayerWindow::new(b, &self.enc.layers, 0)?),
            false => None,
        };
        let dec = match self.dec.streamed() {
            [] => None,
            l => Some(LayerWindow::new(b, l, 2)?),
        };
        let bytes = enc.iter().chain(&dec).map(|w| w.bytes(b)).sum();
        self.enc_ws.get_mut().map_err(|_| poisoned())?.window = enc;
        *self.dec_window.get_mut().map_err(|_| poisoned())? = dec;
        Ok(bytes)
    }

    /// Frees the weight windows; returns their bytes. Passes then read the layers in place.
    fn close_windows(&mut self, b: &B) -> Result<u64> {
        let enc = self.enc_ws.get_mut().map_err(|_| poisoned())?.window.take();
        let dec = self.dec_window.get_mut().map_err(|_| poisoned())?.take();
        let mut bytes = 0;
        for w in enc.iter().chain(&dec) {
            w.settle(b)?;
            bytes += w.bytes(b);
        }
        b.synchronize()?;
        Ok(bytes)
    }

    /// Bytes [`Self::open_windows`] would take.
    fn window_bytes(&self, b: &B) -> u64 {
        let two = |m: Vec<&weights::Mat<B>>| 2 * m.iter().map(|m| 4 * b.len(&m.buf) as u64).sum::<u64>();
        let enc = self.enc.layers.first().filter(|_| self.enc.layers_on_host);
        enc.map_or(0, |l| two(l.mats())) + self.dec.streamed().first().map_or(0, |l| two(l.mats()))
    }

    fn linear(b: &B, x: &B::Buffer, l: &Linear<B>, y: &mut B::Buffer, m: usize) -> Result<()> {
        Self::linear_at(b, x, l, &l.w.view(), y, m)
    }

    /// [`Self::linear`] with `l`'s matrix read from `w`.
    fn linear_at(
        b: &B,
        x: &B::Buffer,
        l: &Linear<B>,
        w: &WeightView<'_, B::Buffer>,
        y: &mut B::Buffer,
        m: usize,
    ) -> Result<()> {
        b.linear(x, w, y, m)?;
        if let Some(bias) = &l.bias {
            b.add_bias(y, bias, m, l.w.rows)?;
        }
        Ok(())
    }

    /// Mel -> encoder input rows (conv stack, conv_out, per-chunk positions) of several clips,
    /// concatenated `[sum tokens, d]`, and each clip's token count. Every clip pads its tail chunk
    /// to the same width (docs: tail chunks), so clips batch when all have at least one full
    /// chunk; a shorter clip must come alone. Everything after the host-built mel image runs on the
    /// device, `CONV_GROUP` chunks per pass.
    fn conv_stack(
        &self,
        b: &B,
        clips: &[(&[f32], usize)],
        ws: &mut EncWorkspace<B>,
    ) -> Result<Vec<usize>> {
        let e = &self.cfg.enc;
        let chunk = e.chunk_frames;
        let pad_to = match clips {
            [(_, frames)] if *frames < chunk => *frames,
            _ if clips.iter().all(|c| c.1 >= chunk) => chunk,
            _ => {
                return Err(Error::Shape(
                    "a clip shorter than one chunk must be encoded alone".into(),
                ))
            }
        };
        // NHWC [chunks, mels, pad_to, 1] over all clips, and each chunk's valid rows.
        let mut img = Vec::new();
        let mut valid = Vec::new();
        for &(mel, frames) in clips {
            for c in 0..frames.div_ceil(chunk) {
                let (t0, len) = (c * chunk, (frames - c * chunk).min(chunk));
                let base = img.len();
                img.resize(base + e.mels * pad_to, 0.0);
                for m in 0..e.mels {
                    let src = &mel[m * frames + t0..][..len];
                    img[base + m * pad_to..][..len].copy_from_slice(src);
                }
                valid.push(EncConfig::chunk_tokens(len));
            }
        }
        let chunks = valid.len();
        let ch = e.conv_ch;
        let shapes = |g: usize| {
            let s1 = Im2colShape {
                images: g,
                h: e.mels,
                w: pad_to,
                c: 1,
            };
            let s2 = Im2colShape {
                images: g,
                h: s1.out_h(),
                w: s1.out_w(),
                c: ch,
            };
            let s3 = Im2colShape {
                images: g,
                h: s2.out_h(),
                w: s2.out_w(),
                c: ch,
            };
            [s1, s2, s3]
        };
        let group = CONV_GROUP.min(chunks);
        let full = shapes(group);
        let act = |s: &Im2colShape| s.images * s.out_h() * s.out_w() * ch;
        let cols_len = full.iter().map(Im2colShape::out_len).max().unwrap_or(0);
        let cols = ws.cols.get(b, cols_len)?;
        let [a0, a1, a2] = &mut ws.acts;
        let acts = [
            a0.get(b, act(&full[0]))?,
            a1.get(b, act(&full[1]))?,
            a2.get(b, act(&full[2]))?,
        ];
        let tr = ws.tr.get(b, act(&full[2]))?;
        let (fq, t) = (full[2].out_h(), full[2].out_w());
        debug_assert_eq!(fq, e.conv_freq());
        let feat = ch * fq;
        let tokens: usize = valid.iter().sum();
        let rows = ws.rows.get(b, tokens * feat)?;
        let mut at = 0;
        let image = e.mels * pad_to;
        // Each group's images go into the same scratch: write_at is stream-ordered (work queued
        // before it reads the old values) and does not allocate.
        let x0 = ws.img.get(b, group * image)?;
        for g0 in (0..chunks).step_by(group) {
            let gn = group.min(chunks - g0);
            let sh = shapes(gn);
            b.write_at(x0, 0, &img[g0 * image..(g0 + gn) * image])?;
            for (stage, s) in sh.iter().enumerate() {
                let src: &B::Buffer = if stage == 0 { x0 } else { acts[stage - 1] };
                b.im2col_3x3s2(src, cols, *s)?;
                let (wm, bias) = &self.enc.conv[stage];
                let m = s.images * s.out_h() * s.out_w();
                b.linear(cols, &wm.view(), acts[stage], m)?;
                b.add_bias_gelu(acts[stage], bias, m, ch, GeluKind::Erf)?;
            }
            // [gn, fq, t, ch] -> [gn, t, fq, ch]: each time step's features f * ch + c.
            b.transpose_heads(acts[2], tr, gn, fq, t, ch)?;
            for c in g0..g0 + gn {
                b.copy(tr, (c - g0) * t * feat, rows, at * feat, valid[c] * feat)?;
                at += valid[c];
            }
        }
        debug_assert_eq!(at, tokens);
        let out = ws.x.get(b, tokens * e.d)?;
        b.linear(rows, &self.enc.conv_out.view(), out, tokens)?;
        // Positions restart in every chunk: each clip's are a prefix of the repeated table.
        let counts: Vec<usize> = clips.iter().map(|c| e.tokens(c.1)).collect();
        if let [n] = counts[..] {
            if n <= self.pos_rows {
                b.add(out, &self.pos, n * e.d)?;
                return Ok(counts);
            }
        }
        let per = EncConfig::chunk_tokens(chunk);
        let pos: Vec<f32> = clips
            .iter()
            .zip(&counts)
            .flat_map(|(c, &n)| {
                chunk_positions(c.1.div_ceil(chunk), per, e.d)
                    .into_iter()
                    .take(n * e.d)
            })
            .collect();
        let pb = ws.pos.get(b, pos.len())?;
        b.write_at(pb, 0, &pos)?;
        b.add(out, pb, tokens * e.d)?;
        Ok(counts)
    }

    /// Audio embeddings `[tokens, hidden]` for 16 kHz mono PCM.
    pub fn encode(&self, b: &B, pcm: &[i16]) -> Result<(B::Buffer, usize)> {
        let (out, tokens, _) = self.encode_traced(b, pcm, false)?;
        Ok((out, tokens))
    }

    pub fn encode_traced(
        &self,
        b: &B,
        pcm: &[i16],
        trace: bool,
    ) -> Result<(B::Buffer, usize, Option<EncodeTrace>)> {
        let frames = MelFrontend::frames(pcm.len());
        if frames == 0 {
            return Err(Error::Shape("audio shorter than one mel frame".into()));
        }
        let mel = self.mel.compute(pcm);
        let (out, counts, tr) = self.encode_clips(b, &[(&mel, frames)], trace)?;
        let tr = tr.map(|t| EncodeTrace { mel, frames, ..t });
        Ok((out, counts[0], tr))
    }

    /// The host mel frontend (a server computes features on its request threads).
    pub fn mel(&self) -> &MelFrontend {
        &self.mel
    }

    /// Audio embeddings `[tokens, hidden]` from `[N_MELS, frames]` log-mel.
    pub fn encode_mel(&self, b: &B, mel: Vec<f32>, frames: usize) -> Result<(B::Buffer, usize)> {
        let (out, counts, _) = self.encode_clips(b, &[(&mel, frames)], false)?;
        Ok((out, counts[0]))
    }

    /// Hands back embeddings from [`Self::encode_many`] once nothing still reads them (after the
    /// prefill that consumed them), so the next encode reuses the buffer instead of allocating.
    pub fn recycle_audio(&self, audio: B::Buffer) {
        if let Ok(mut ws) = self.enc_ws.lock() {
            let cap = ws.out_cap;
            ws.out.give(audio, cap);
        }
    }

    /// Audio embeddings of several clips in one pass, `[sum tokens, hidden]` in clip order, and
    /// each clip's token count. Clips shorter than one second (one conv chunk) must come alone.
    /// Attention windows never cross clips, so the rows equal each clip encoded on its own.
    pub fn encode_many(&self, b: &B, clips: &[(&[f32], usize)]) -> Result<(B::Buffer, Vec<usize>)> {
        let (out, counts, _) = self.encode_clips(b, clips, false)?;
        Ok((out, counts))
    }

    fn encode_clips(
        &self,
        b: &B,
        clips: &[(&[f32], usize)],
        trace: bool,
    ) -> Result<(B::Buffer, Vec<usize>, Option<EncodeTrace>)> {
        let e = &self.cfg.enc;
        if clips.is_empty() {
            return Err(Error::Shape("no clips to encode".into()));
        }
        for &(mel, frames) in clips {
            if frames == 0 || mel.len() != e.mels * frames {
                return Err(Error::Shape(format!(
                    "mel of {} values for {frames} frames",
                    mel.len()
                )));
            }
        }
        let mut guard = self
            .enc_ws
            .lock()
            .map_err(|_| Error::Backend("encoder workspace poisoned".into()))?;
        let ws = &mut *guard;
        // The first two layers come in while the conv stack runs.
        if let Some(w) = ws.window.as_mut() {
            w.start(b, &self.enc.layers)?;
        }
        let counts = self.conv_stack(b, clips, ws)?;
        let n: usize = counts.iter().sum();
        let (d, hd) = (e.d, e.head_dim());
        let x = ws.x.get(b, n * d)?;
        let mut tr = if trace {
            let mut conv = vec![0f32; n * e.d];
            b.synchronize()?;
            b.download(x, &mut conv)?;
            Some(EncodeTrace {
                mel: Vec::new(),
                frames: 0,
                conv,
                layers: Vec::new(),
            })
        } else {
            None
        };
        // Attention windows: consecutive blocks inside each clip.
        let mut windows = Vec::new();
        let mut at = 0;
        for (&(_, frames), &cn) in clips.iter().zip(&counts) {
            let win = e.window_tokens(frames);
            let mut s = 0;
            while s < cn {
                let len = win.min(cn - s);
                windows.push((at + s, len));
                s += len;
            }
            at += cn;
        }
        let hbuf = ws.hbuf.get(b, n * d)?;
        let (q, k, v) = (
            ws.q.get(b, n * d)?,
            ws.k.get(b, n * d)?,
            ws.v.get(b, n * d)?,
        );
        let attn = ws.attn.get(b, n * d)?;
        let o = ws.o.get(b, n * d)?;
        let f = ws.f.get(b, n * e.ffn)?;
        // Every token attends to its whole window: one ranges call per layer instead of five
        // launches (three copies in, attention, one copy out) per window.
        let ranges: Vec<(u32, u32)> = windows
            .iter()
            .flat_map(|&(s, len)| std::iter::repeat_n((s as u32, len as u32), len))
            .collect();
        let shape = PoolShape {
            rows: n,
            heads: e.heads,
            kv_heads: e.heads,
            head_dim: hd,
            pool_rows: n,
            kv: KvFormat::F32,
        };
        for (i, l) in self.enc.layers.iter().enumerate() {
            let win = ws.window.as_ref().map(|w| w.layer(b, i)).transpose()?;
            let [wq, wk, wv, wo, w1, w2] = l.views(win);
            b.layer_norm(x, &l.ln1.0, &l.ln1.1, hbuf, n, d, e.ln_eps)?;
            Self::linear_at(b, hbuf, &l.q, &wq, q, n)?;
            Self::linear_at(b, hbuf, &l.k, &wk, k, n)?;
            Self::linear_at(b, hbuf, &l.v, &wv, v, n)?;
            b.attention_ranges(q, k, v, attn, &ranges, shape)?;
            Self::linear_at(b, attn, &l.out, &wo, o, n)?;
            b.add(x, o, n * d)?;
            b.layer_norm(x, &l.ln2.0, &l.ln2.1, hbuf, n, d, e.ln_eps)?;
            Self::linear_at(b, hbuf, &l.fc1, &w1, f, n)?;
            b.gelu(f, n * e.ffn, GeluKind::Erf)?;
            Self::linear_at(b, f, &l.fc2, &w2, o, n)?;
            if let Some(w) = ws.window.as_mut() {
                w.next(b, &self.enc.layers, i)?;
            }
            b.add(x, o, n * d)?;
            if let Some(t) = tr.as_mut() {
                let mut host = vec![0f32; n * d];
                b.synchronize()?;
                b.download(x, &mut host)?;
                t.layers.push(host);
            }
        }
        let (lw, lb) = &self.enc.ln_post;
        b.layer_norm(x, lw, lb, hbuf, n, d, e.ln_eps)?;
        Self::linear(b, hbuf, &self.enc.proj1, o, n)?;
        b.gelu(o, n * d, GeluKind::Erf)?;
        let (mut out, cap) = ws.out.take(b, n * self.cfg.dec.hidden)?;
        ws.out_cap = cap;
        Self::linear(b, o, &self.enc.proj2, &mut out, n)?;
        Ok((out, counts, tr))
    }

    /// Prompt ids for one clip of `audio_tokens` encoder rows (docs/qwen3_asr.md#prompt).
    /// `text` tokenizes plain text; `language` forces the output language.
    pub fn prompt(
        audio_tokens: usize,
        context: &[u32],
        language: Option<&[u32]>,
        text: impl Fn(&str) -> Vec<u32>,
    ) -> Vec<u32> {
        let mut p = vec![IM_START];
        p.extend(text("system\n"));
        p.extend_from_slice(context);
        p.push(IM_END);
        p.extend(text("\n"));
        p.push(IM_START);
        p.extend(text("user\n"));
        p.push(AUDIO_START);
        p.extend(std::iter::repeat_n(AUDIO_PAD, audio_tokens));
        p.push(AUDIO_END);
        p.push(IM_END);
        p.extend(text("\n"));
        p.push(IM_START);
        p.extend(text("assistant\n"));
        if let Some(lang) = language {
            p.extend_from_slice(lang);
            p.push(ASR_TEXT);
        }
        p
    }
}

/// Rows one decoder pass handles; longer prompts prefill in chunks of this many.
pub const PREFILL_ROWS: usize = 512;

const GRAPH_DECODE: u64 = 1 << 16;

/// A decoder session: its KV cache (F32, `cap` positions) and position.
pub struct Session<B: Backend> {
    k_cache: Vec<B::Buffer>,
    v_cache: Vec<B::Buffer>,
    pub pos: usize,
    cap: usize,
}

impl<B: Backend> Session<B> {
    /// Positions the cache holds.
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Starts over at position 0 (the cache is overwritten as it fills again).
    pub fn reset(&mut self) {
        self.pos = 0;
    }
}

/// Decoder activations, reused by every pass: freeing device memory synchronizes the device,
/// and a static graph replays on the same buffers.
pub struct DecWorkspace<B: Backend> {
    rows: usize,
    x: B::Buffer,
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
    /// Pooled passes (`batch_pass`): the fused `q | k | v` and `gate | up` projections, and the
    /// rotary cos / sin of each row's position (one table per pass, read by every layer).
    qkv: B::Buffer,
    gu: B::Buffer,
    rope: B::Buffer,
    last: B::Buffer,
    normed: B::Buffer,
    pub logits: B::Buffer,
    /// The latest greedy id (u32 bits), which the next decode step embeds from.
    next_id: B::Buffer,
    /// Each step's id copied out of `next_id` (8 slots), so a queued step cannot overwrite the one
    /// still being read back on backends whose fetch reads the buffer itself (the CPU oracle).
    id_history: B::Buffer,
}

impl<B: Backend> DecWorkspace<B> {
    pub fn new(b: &B, cfg: &AsrConfig) -> Result<Self> {
        let t = &cfg.dec;
        let n = PREFILL_ROWS;
        let (h, qd, kvd) = (t.hidden, t.heads * t.head_dim, t.kv_heads * t.head_dim);
        Ok(DecWorkspace {
            rows: n,
            x: b.alloc(n * h)?,
            hb: b.alloc(n * h)?,
            q: b.alloc(n * qd)?,
            qn: b.alloc(n * qd)?,
            k: b.alloc(n * kvd)?,
            kn: b.alloc(n * kvd)?,
            v: b.alloc(n * kvd)?,
            attn: b.alloc(n * qd)?,
            o: b.alloc(n * h)?,
            g: b.alloc(n * t.ffn)?,
            u: b.alloc(n * t.ffn)?,
            qkv: b.alloc(n * (qd + 2 * kvd))?,
            gu: b.alloc(n * 2 * t.ffn)?,
            rope: b.alloc(n * t.head_dim)?,
            last: b.alloc(h)?,
            normed: b.alloc(h)?,
            logits: b.alloc(t.vocab)?,
            next_id: b.alloc(1)?,
            id_history: b.alloc(8)?,
        })
    }
}

/// Where a pass's input ids come from.
enum Ids<'a> {
    Host(&'a [u32]),
    /// One id from the workspace's device slot.
    Slot,
}

impl<B: Backend> Qwen3Asr<B> {
    pub fn session(&self, b: &B, cap: usize) -> Result<Session<B>> {
        let t = &self.cfg.dec;
        let row = t.kv_heads * t.head_dim;
        let mut k_cache = Vec::with_capacity(t.layers);
        let mut v_cache = Vec::with_capacity(t.layers);
        for _ in 0..t.layers {
            k_cache.push(b.alloc(cap * row)?);
            v_cache.push(b.alloc(cap * row)?);
        }
        Ok(Session {
            k_cache,
            v_cache,
            pos: 0,
            cap,
        })
    }

    /// One decoder pass of `n` rows at the session's position, ending with the last row's logits
    /// in `ws.logits` and their greedy id in `ws.next_id`. `audio` rows replace the embeddings of
    /// `<|audio_pad|>` ids, the second value being the encoder row of the first pad in `ids`.
    fn pass(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut DecWorkspace<B>,
        ids: Ids<'_>,
        audio: Option<(&B::Buffer, usize)>,
    ) -> Result<()> {
        let t = &self.cfg.dec;
        let n = match ids {
            Ids::Host(v) => v.len(),
            Ids::Slot => 1,
        };
        if n == 0 || n > ws.rows || s.pos + n > s.cap {
            return Err(Error::Shape(format!(
                "decoder pass of {n} rows at {} (workspace {}, capacity {})",
                s.pos, ws.rows, s.cap
            )));
        }
        let (h, hd) = (t.hidden, t.head_dim);
        match ids {
            Ids::Host(v) => {
                b.embed(v, &self.dec.embed.view(), &mut ws.x)?;
                if let Some((audio, mut src)) = audio {
                    let mut i = 0;
                    while i < n {
                        if v[i] != AUDIO_PAD {
                            i += 1;
                            continue;
                        }
                        let start = i;
                        while i < n && v[i] == AUDIO_PAD {
                            i += 1;
                        }
                        let len = i - start;
                        b.copy(audio, src * h, &mut ws.x, start * h, len * h)?;
                        src += len;
                    }
                }
            }
            Ids::Slot => b.embed_from(&ws.next_id, 0, 1, &self.dec.embed.view(), &mut ws.x)?,
        }
        let eps = t.rms_eps;
        let pos0 = s.pos;
        let rope = |heads| RopeShape {
            tokens: n,
            heads,
            head_dim: hd,
            rotary_dim: hd,
            pos0,
            theta: t.rope_theta,
        };
        let mut window = self.dec_window.lock().map_err(|_| poisoned())?;
        let (from, streamed) = (self.dec.stream_from, self.dec.streamed());
        if let Some(w) = window.as_mut() {
            w.start(b, streamed)?;
        }
        for (li, l) in self.dec.layers.iter().enumerate() {
            let held = window.as_ref().filter(|_| li >= from);
            let m = l.views(held.map(|w| w.layer(b, li - from)).transpose()?);
            b.rms_norm(&ws.x, &l.attn_norm, &mut ws.hb, n, h, eps, NormKind::Plain)?;
            b.linear(&ws.hb, &m.q(), &mut ws.q, n)?;
            b.linear(&ws.hb, &m.k(), &mut ws.k, n)?;
            b.linear(&ws.hb, &m.v(), &mut ws.v, n)?;
            b.rms_norm_groups(&ws.q, &l.q_norm, &mut ws.qn, n, t.heads, hd, eps)?;
            b.rms_norm_groups(&ws.k, &l.k_norm, &mut ws.kn, n, t.kv_heads, hd, eps)?;
            b.rope(&mut ws.qn, rope(t.heads))?;
            b.rope(&mut ws.kn, rope(t.kv_heads))?;
            b.kv_store(
                &ws.kn,
                &ws.v,
                &mut s.k_cache[li],
                &mut s.v_cache[li],
                KvStoreShape {
                    tokens: n,
                    kv_heads: t.kv_heads,
                    head_dim: hd,
                    pos0,
                    format: KvFormat::F32,
                },
            )?;
            b.attention(
                &ws.qn,
                &s.k_cache[li],
                &s.v_cache[li],
                &mut ws.attn,
                AttnShape {
                    tokens: n,
                    heads: t.heads,
                    kv_heads: t.kv_heads,
                    head_dim: hd,
                    pos0,
                    kv: KvFormat::F32,
                },
            )?;
            b.linear(&ws.attn, &m.o, &mut ws.o, n)?;
            b.add_rms_norm(
                &mut ws.x,
                &ws.o,
                &l.ffn_norm,
                &mut ws.hb,
                n,
                h,
                eps,
                NormKind::Plain,
            )?;
            b.linear(&ws.hb, &m.gate(), &mut ws.g, n)?;
            b.linear(&ws.hb, &m.up(), &mut ws.u, n)?;
            b.silu_mul(&mut ws.g, &ws.u, n * t.ffn)?;
            b.linear(&ws.g, &m.down, &mut ws.o, n)?;
            if let Some(w) = window.as_mut().filter(|_| li >= from) {
                w.next(b, streamed, li - from)?;
            }
            b.add(&mut ws.x, &ws.o, n * h)?;
        }
        s.pos += n;
        b.copy(&ws.x, (n - 1) * h, &mut ws.last, 0, h)?;
        b.rms_norm(
            &ws.last,
            &self.dec.norm,
            &mut ws.normed,
            1,
            h,
            eps,
            NormKind::Plain,
        )?;
        b.linear(&ws.normed, &self.dec.lm_head().view(), &mut ws.logits, 1)?;
        b.argmax_to(&ws.logits, t.vocab, &mut ws.next_id, 0)
    }

    /// Prefills `ids` (chunks of [`PREFILL_ROWS`]); the greedy id is left in `ws.next_id`.
    pub fn prefill(
        &self,
        b: &B,
        s: &mut Session<B>,
        ws: &mut DecWorkspace<B>,
        ids: &[u32],
        audio: Option<&B::Buffer>,
    ) -> Result<()> {
        let mut src = 0;
        for part in ids.chunks(ws.rows) {
            self.pass(b, s, ws, Ids::Host(part), audio.map(|a| (a, src)))?;
            src += part.iter().filter(|&&id| id == AUDIO_PAD).count();
        }
        Ok(())
    }

    /// Records [`Self::step_batch_draft`] at every row count it can take (each twice: a graph's
    /// first run is eager). Only the count is part of the recording, not how many sequences share
    /// it, so one sequence with drafts stands for all.
    pub fn warm_steps(
        &self,
        b: &B,
        pool: &mut KvPool<B>,
        ws: &mut DecWorkspace<B>,
        bw: &mut BatchWorkspace<B>,
    ) -> Result<()> {
        let drafts = [0u32; VERIFY_ROWS];
        for rows in 1..=VERIFY_ROWS {
            let Some(mut seq) = pool.alloc(2 * VERIFY_ROWS) else {
                return Ok(());
            };
            let r = (0..2).try_for_each(|_| {
                self.step_batch_draft(b, pool, &mut [&mut seq], &[0], &[&drafts[1..rows]], ws, bw)
                    .map(|_| ())
            });
            pool.release(seq);
            r?;
        }
        Ok(())
    }

    /// [`Backend::graph`], unless the pass streams layers: a recording cannot wait for the copies
    /// beside it, so such a pass launches its kernels one by one.
    fn recorded(&self, b: &B, key: u64, f: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        match self.dec.streamed() {
            [] => b.graph(key, f),
            _ => f(),
        }
    }

    /// One greedy decode step from the id in `ws.next_id`, recorded as a static graph (one
    /// recording per KV bucket serves every session and position).
    pub fn step(&self, b: &B, s: &mut Session<B>, ws: &mut DecWorkspace<B>) -> Result<()> {
        let kv = s.pos + 1;
        let key =
            GRAPH_DECODE | GRAPH_STATIC | ((kv.div_ceil(GRAPH_KV_BUCKET) as u64) & 0xffff) << 24;
        self.recorded(b, key, &mut || self.pass(b, s, ws, Ids::Slot, None))
    }

    /// Greedy transcription: prompt prefill, then one token per step until `<|im_end|>` or
    /// `max_new` tokens. Returns the generated ids (the stop token excluded) and the prefill
    /// logits.
    pub fn generate(
        &self,
        b: &B,
        prompt: &[u32],
        audio: &B::Buffer,
        max_new: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let (out, first, _) = self.generate_timed(b, prompt, audio, max_new)?;
        Ok((out, first))
    }

    /// [`Self::generate`], also returning the prefill's wall time. Steps are pipelined: the next
    /// step is queued before the current id is read back, so the device never waits for the
    /// host (one step past `<|im_end|>` is computed and discarded).
    pub fn generate_timed(
        &self,
        b: &B,
        prompt: &[u32],
        audio: &B::Buffer,
        max_new: usize,
    ) -> Result<(Vec<u32>, Vec<f32>, std::time::Duration)> {
        let t0 = std::time::Instant::now();
        let mut s = self.session(b, prompt.len() + max_new + 2)?;
        let mut guard = self
            .dec_ws
            .lock()
            .map_err(|_| Error::Backend("decoder workspace poisoned".into()))?;
        let ws = &mut *guard;
        self.prefill(b, &mut s, ws, prompt, Some(audio))?;
        let mut first = vec![0f32; self.cfg.dec.vocab];
        b.synchronize()?;
        b.download(&ws.logits, &mut first)?;
        let prefill = t0.elapsed();
        let mut out = Vec::new();
        b.copy(&ws.next_id, 0, &mut ws.id_history, 0, 1)?;
        b.fetch_u32_begin(&ws.id_history, 0, 0)?;
        let mut slot = 0;
        loop {
            let pending = slot;
            let more = out.len() < max_new;
            if more {
                self.step(b, &mut s, ws)?;
                slot = (slot + 1) % 8;
                b.copy(&ws.next_id, 0, &mut ws.id_history, slot, 1)?;
                b.fetch_u32_begin(&ws.id_history, slot, slot)?;
            }
            let id = b.fetch_u32(&ws.id_history, pending, pending)?;
            if is_stop(id) || !more {
                break;
            }
            out.push(id);
        }
        b.synchronize()?;
        Ok((out, first, prefill))
    }
}

/// Sequences one batched decode step serves at most.
pub const MAX_BATCH: usize = 32;

/// Positions the prefill scratch session holds: a prompt is its encoder rows (13 per second of
/// audio) plus ~20 tokens, so 1024 covers ~77 s (the sidecar cuts segments at 60 s). F32 KV: 229 KB
/// per position.
pub const PREFILL_CAP: usize = 1024;

/// Rows one batched decode step may feed in all: a token per sequence plus the draft tokens it
/// verifies (see [`Qwen3Asr::step_batch_draft`]).
pub const VERIFY_ROWS: usize = 32;

const GRAPH_DECODE_BATCH: u64 = 2 << 16;

/// One KV pool for all serving sequences: per layer `[rows, kv_heads]` K and V rows in format
/// `kv` (see [`velox_core::kv`]), and first-fit ranges of rows handed to sequences.
pub struct KvPool<B: Backend> {
    k: Vec<B::Buffer>,
    v: Vec<B::Buffer>,
    rows: usize,
    kv: KvFormat,
    /// Free ranges `(start, len)`, sorted by start, coalesced.
    free: Vec<(usize, usize)>,
}

/// A sequence living in a [`KvPool`]: rows `base .. base + cap`, `pos` of them filled.
pub struct PoolSeq {
    base: usize,
    cap: usize,
    pub pos: usize,
}

impl PoolSeq {
    pub fn capacity(&self) -> usize {
        self.cap
    }
}

impl<B: Backend> KvPool<B> {
    pub fn new(b: &B, cfg: &AsrConfig, rows: usize, kv: KvFormat) -> Result<Self> {
        let t = &cfg.dec;
        kv.check_head_dim(t.head_dim)?;
        let slots = kv
            .cache_slots(rows, t.kv_heads, t.head_dim)
            .ok_or_else(|| Error::Shape(format!("KV pool of {rows} rows overflows")))?;
        let mut k = Vec::with_capacity(t.layers);
        let mut v = Vec::with_capacity(t.layers);
        for _ in 0..t.layers {
            k.push(b.alloc(slots)?);
            v.push(b.alloc(slots)?);
        }
        Ok(KvPool {
            k,
            v,
            rows,
            kv,
            free: vec![(0, rows)],
        })
    }

    pub fn format(&self) -> KvFormat {
        self.kv
    }

    /// Device bytes of K and V over all layers.
    pub fn bytes(&self, cfg: &AsrConfig) -> usize {
        let t = &cfg.dec;
        2 * t.layers * self.rows * t.kv_heads * self.kv.row_bytes(t.head_dim)
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Rows still free.
    pub fn free_rows(&self) -> usize {
        self.free.iter().map(|r| r.1).sum()
    }

    /// A range of `cap` rows, or `None` when no free range is that long.
    pub fn alloc(&mut self, cap: usize) -> Option<PoolSeq> {
        let i = self.free.iter().position(|r| r.1 >= cap)?;
        let (start, len) = self.free[i];
        if len == cap {
            self.free.remove(i);
        } else {
            self.free[i] = (start + cap, len - cap);
        }
        Some(PoolSeq {
            base: start,
            cap,
            pos: 0,
        })
    }

    pub fn release(&mut self, s: PoolSeq) {
        let i = self.free.partition_point(|r| r.0 < s.base);
        self.free.insert(i, (s.base, s.cap));
        // Coalesce with the neighbours.
        if i + 1 < self.free.len() && self.free[i].0 + self.free[i].1 == self.free[i + 1].0 {
            self.free[i].1 += self.free[i + 1].1;
            self.free.remove(i + 1);
        }
        if i > 0 && self.free[i - 1].0 + self.free[i - 1].1 == self.free[i].0 {
            self.free[i - 1].1 += self.free[i].1;
            self.free.remove(i);
        }
    }
}

/// Buffers of [`Qwen3Asr::step_batch`] beyond the decoder workspace's.
pub struct BatchWorkspace<B: Backend> {
    /// `[VERIFY_ROWS, hidden]` final-norm rows, `[VERIFY_ROWS, vocab]` logits, one logits row, ids.
    normed: B::Buffer,
    logits: B::Buffer,
    row: B::Buffer,
    ids: B::Buffer,
    /// The prefill session every admission reuses (its rows are then copied into the pool).
    prefill: Session<B>,
}

impl<B: Backend> BatchWorkspace<B> {
    pub fn new(b: &B, m: &Qwen3Asr<B>) -> Result<Self> {
        let t = &m.cfg.dec;
        let rows = VERIFY_ROWS.max(MAX_BATCH);
        Ok(BatchWorkspace {
            normed: b.alloc(rows * t.hidden)?,
            logits: b.alloc(rows * t.vocab)?,
            row: b.alloc(t.vocab)?,
            ids: b.alloc(rows)?,
            prefill: m.session(b, PREFILL_CAP)?,
        })
    }
}

impl<B: Backend> Qwen3Asr<B> {
    /// Prefills `prompt` (audio rows from `audio`) into the scratch session, copies its KV rows
    /// into `seq`'s range of the pool and returns the first greedy id.
    #[allow(clippy::too_many_arguments)]
    pub fn start_pooled(
        &self,
        b: &B,
        pool: &mut KvPool<B>,
        seq: &mut PoolSeq,
        ws: &mut DecWorkspace<B>,
        bw: &mut BatchWorkspace<B>,
        prompt: &[u32],
        audio: &B::Buffer,
    ) -> Result<u32> {
        let n = prompt.len();
        if n > PREFILL_CAP || n >= seq.cap {
            return Err(Error::Shape(format!(
                "prompt of {n} tokens (prefill cap {PREFILL_CAP}, sequence cap {})",
                seq.cap
            )));
        }
        let s = &mut bw.prefill;
        s.reset();
        self.prefill(b, s, ws, prompt, Some(audio))?;
        let t = &self.cfg.dec;
        let row = t.kv_heads * t.head_dim;
        for li in 0..t.layers {
            if pool.kv == KvFormat::F32 {
                b.copy(&s.k_cache[li], 0, &mut pool.k[li], seq.base * row, n * row)?;
                b.copy(&s.v_cache[li], 0, &mut pool.v[li], seq.base * row, n * row)?;
            } else {
                // The scratch session is F32: encode its rows into the pool's range.
                b.kv_store(
                    &s.k_cache[li],
                    &s.v_cache[li],
                    &mut pool.k[li],
                    &mut pool.v[li],
                    KvStoreShape {
                        tokens: n,
                        kv_heads: t.kv_heads,
                        head_dim: t.head_dim,
                        pos0: seq.base,
                        format: pool.kv,
                    },
                )?;
            }
        }
        seq.pos = n;
        b.fetch_u32_begin(&ws.next_id, 0, 0)?;
        b.fetch_u32(&ws.next_id, 0, 0)
    }

    /// One greedy decode step for every sequence in `seqs` at once: `ids[i]` is sequence `i`'s
    /// last token. Projections and the MLP run on all rows together (each weight is read once per
    /// step); the sequences store and attend in the pool with one call per layer. Returns each
    /// sequence's next id. Recorded as a static graph per (batch size, KV bucket): ids, positions
    /// and ranges are per-call values.
    pub fn step_batch(
        &self,
        b: &B,
        pool: &mut KvPool<B>,
        seqs: &mut [&mut PoolSeq],
        ids: &[u32],
        ws: &mut DecWorkspace<B>,
        bw: &mut BatchWorkspace<B>,
    ) -> Result<Vec<u32>> {
        let none = vec![&[][..]; seqs.len()];
        let next = self.step_batch_draft(b, pool, seqs, ids, &none, ws, bw)?;
        Ok(next.into_iter().map(|v| v[0]).collect())
    }

    /// [`Self::step_batch`] that also verifies drafts: sequence `i` feeds `drafts[i]` (tokens it
    /// expects to produce next, e.g. an earlier transcription of the same audio) after `ids[i]`,
    /// in the same pass. Every row predicts greedily, and a row's prediction counts only while
    /// every draft token fed before it was the prediction of the row before that, so the result
    /// is exactly what one-token steps produce: per sequence its next id, then one more id per
    /// draft token accepted, up to the first draft token the model would not have produced (or
    /// the end token). Positions advance over the verified rows only; KV written for rejected
    /// rows lies past `pos` and is overwritten by later steps.
    ///
    /// All rows together must fit [`VERIFY_ROWS`]. The step is one static graph per total row
    /// count, the same one a draft-free step of that many sequences records.
    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_draft(
        &self,
        b: &B,
        pool: &mut KvPool<B>,
        seqs: &mut [&mut PoolSeq],
        ids: &[u32],
        drafts: &[&[u32]],
        ws: &mut DecWorkspace<B>,
        bw: &mut BatchWorkspace<B>,
    ) -> Result<Vec<Vec<u32>>> {
        let none = vec![&[][..]; seqs.len()];
        self.step_batch_biased(b, pool, seqs, ids, drafts, &none, ws, bw)
    }

    /// [`Self::step_batch_draft`] with a logit bias per sequence: `biases[i]` lists (token, bias)
    /// pairs added to sequence `i`'s logits before its greedy pick, on every row it feeds. The
    /// device still picks every row; a biased row then reads its whole vocabulary row back
    /// (~0.6 MB) and picks again on the host, so a bias costs a readback per row and step. It is
    /// meant for the few requests that ask for one (`serve-asr`'s `logit_bias`), fed without
    /// drafts; unbiased sequences in the same step are untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_biased(
        &self,
        b: &B,
        pool: &mut KvPool<B>,
        seqs: &mut [&mut PoolSeq],
        ids: &[u32],
        drafts: &[&[u32]],
        biases: &[&[(u32, f32)]],
        ws: &mut DecWorkspace<B>,
        bw: &mut BatchWorkspace<B>,
    ) -> Result<Vec<Vec<u32>>> {
        let n = seqs.len();
        if biases.len() != n {
            return Err(Error::Shape(format!(
                "step_batch: {n} sequences, {} biases",
                biases.len()
            )));
        }
        let rows = n + drafts.iter().map(|d| d.len()).sum::<usize>();
        if n == 0
            || n != ids.len()
            || n != drafts.len()
            || n > MAX_BATCH
            || rows > VERIFY_ROWS
            || rows > ws.rows
        {
            return Err(Error::Shape(format!(
                "step_batch: {n} sequences, {} ids, {} drafts, {rows} rows (max {MAX_BATCH} sequences, {VERIFY_ROWS} rows)",
                ids.len(),
                drafts.len()
            )));
        }
        if let Some((s, d)) = seqs
            .iter()
            .zip(drafts)
            .find(|(s, d)| s.pos + 1 + d.len() > s.cap)
        {
            return Err(Error::Shape(format!(
                "sequence at {} with {} draft tokens past capacity {}",
                s.pos,
                d.len(),
                s.cap
            )));
        }
        let (mut row_ids, mut positions, mut dst, mut ranges) = (
            Vec::with_capacity(rows),
            Vec::with_capacity(rows),
            Vec::with_capacity(rows),
            Vec::with_capacity(rows),
        );
        for ((s, &id), d) in seqs.iter().zip(ids).zip(drafts) {
            for (j, &t) in std::iter::once(&id).chain(d.iter()).enumerate() {
                let p = s.pos + j;
                row_ids.push(t);
                positions.push(p as u32);
                dst.push((s.base + p) as u32);
                ranges.push((s.base as u32, (p + 1) as u32));
            }
        }
        let kv = ranges.iter().map(|r| r.1 as usize).max().unwrap_or(1);
        let key = GRAPH_DECODE_BATCH
            | GRAPH_STATIC
            | (rows as u64) << 8
            | ((kv.div_ceil(GRAPH_KV_BUCKET) as u64) & 0xffff) << 24;
        self.recorded(b, key, &mut || {
            self.batch_pass(
                b, pool, &row_ids, &positions, &dst, &ranges, None, None, ws, bw,
            )
        })?;
        let mut host = vec![0f32; rows];
        b.synchronize()?;
        b.download(&bw.ids, &mut host)?;
        // Biased sequences pick again from their logits rows (row r of the pass is logits row r:
        // every row gets logits here).
        if biases.iter().any(|bias| !bias.is_empty()) {
            let v = self.cfg.dec.vocab;
            let mut logits = vec![0f32; v];
            let mut r = 0;
            for (d, bias) in drafts.iter().zip(biases) {
                for row in r..r + 1 + d.len() {
                    if bias.is_empty() {
                        continue;
                    }
                    b.copy(&bw.logits, row * v, &mut bw.row, 0, v)?;
                    b.synchronize()?;
                    b.download(&bw.row, &mut logits)?;
                    host[row] = f32::from_bits(biased_argmax(&mut logits, bias));
                }
                r += 1 + d.len();
            }
        }
        let mut out = Vec::with_capacity(n);
        let mut r = 0;
        for (s, d) in seqs.iter_mut().zip(drafts) {
            let pred: Vec<u32> = host[r..r + 1 + d.len()]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            r += 1 + d.len();
            let k = accepted(d, &pred);
            s.pos += 1 + k;
            out.push(pred[..=k].to_vec());
        }
        Ok(out)
    }

    /// One decoder pass of `ids.len()` rows over the pool: row `r` is position `positions[r]` of a
    /// sequence, stored at pool row `dst[r]`, attending to `ranges[r]`. `audio` replaces the
    /// embeddings of rows `dst_row .. dst_row + len` by encoder rows `src_row ..`. Logits and
    /// greedy ids are computed for the rows in `last` (all rows when `None`), in that order.
    #[allow(clippy::too_many_arguments)]
    fn batch_pass(
        &self,
        b: &B,
        pool: &mut KvPool<B>,
        ids: &[u32],
        positions: &[u32],
        dst: &[u32],
        ranges: &[(u32, u32)],
        audio: Option<(&B::Buffer, &[(usize, usize, usize)])>,
        last: Option<&[usize]>,
        ws: &mut DecWorkspace<B>,
        bw: &mut BatchWorkspace<B>,
    ) -> Result<()> {
        let t = &self.cfg.dec;
        let n = ids.len();
        let (h, hd) = (t.hidden, t.head_dim);
        let eps = t.rms_eps;
        let shape = PoolShape {
            rows: n,
            heads: t.heads,
            kv_heads: t.kv_heads,
            head_dim: hd,
            pool_rows: pool.rows,
            kv: pool.kv,
        };
        let qkv_shape = QkvRopeShape {
            rows: n,
            heads: t.heads,
            kv_heads: t.kv_heads,
            head_dim: hd,
            pool_rows: pool.rows,
            eps,
            kv: pool.kv,
        };
        let (qkv_cols, gu_cols) = (qkv_shape.row(), 2 * t.ffn);
        b.embed(ids, &self.dec.embed.view(), &mut ws.x)?;
        if let Some((enc, copies)) = audio {
            for &(src, dst_row, len) in copies {
                b.copy(enc, src * h, &mut ws.x, dst_row * h, len * h)?;
            }
        }
        // Every layer rotates with the same positions: one cos / sin table per pass.
        b.rope_cos_sin(positions, hd, t.rope_theta, &mut ws.rope)?;
        let layers = &self.dec.layers;
        b.rms_norm(
            &ws.x,
            &layers[0].attn_norm,
            &mut ws.hb,
            n,
            h,
            eps,
            NormKind::Plain,
        )?;
        let mut window = self.dec_window.lock().map_err(|_| poisoned())?;
        let (from, streamed) = (self.dec.stream_from, self.dec.streamed());
        if let Some(w) = window.as_mut() {
            w.start(b, streamed)?;
        }
        for (li, l) in layers.iter().enumerate() {
            let held = window.as_ref().filter(|_| li >= from);
            let m = l.views(held.map(|w| w.layer(b, li - from)).transpose()?);
            // One GEMV for q | k | v, then one kernel: per-head norms, rotary, K / V into the pool.
            b.linear(&ws.hb, &m.qkv, &mut ws.qkv, n)?;
            debug_assert_eq!(l.qkv.rows, qkv_cols);
            b.qk_norm_rope_kv(
                &ws.qkv,
                &l.q_norm,
                &l.k_norm,
                &ws.rope,
                &mut ws.qn,
                &mut pool.k[li],
                &mut pool.v[li],
                dst,
                qkv_shape,
            )?;
            b.attention_ranges(
                &ws.qn,
                &pool.k[li],
                &pool.v[li],
                &mut ws.attn,
                ranges,
                shape,
            )?;
            b.linear(&ws.attn, &m.o, &mut ws.o, n)?;
            b.add_rms_norm(
                &mut ws.x,
                &ws.o,
                &l.ffn_norm,
                &mut ws.hb,
                n,
                h,
                eps,
                NormKind::Plain,
            )?;
            // One GEMV for gate | up, then SwiGLU over its halves.
            b.linear(&ws.hb, &m.gate_up, &mut ws.gu, n)?;
            b.swiglu(&ws.gu, n, gu_cols, 0, t.ffn, t.ffn, &mut ws.g)?;
            b.linear(&ws.g, &m.down, &mut ws.o, n)?;
            if let Some(w) = window.as_mut().filter(|_| li >= from) {
                w.next(b, streamed, li - from)?;
            }
            // The residual add fused with the next norm (the next layer's, or the final one when
            // every row needs logits).
            match (layers.get(li + 1), last) {
                (Some(next), _) => b.add_rms_norm(
                    &mut ws.x,
                    &ws.o,
                    &next.attn_norm,
                    &mut ws.hb,
                    n,
                    h,
                    eps,
                    NormKind::Plain,
                )?,
                (None, None) => b.add_rms_norm(
                    &mut ws.x,
                    &ws.o,
                    &self.dec.norm,
                    &mut bw.normed,
                    n,
                    h,
                    eps,
                    NormKind::Plain,
                )?,
                (None, Some(_)) => b.add(&mut ws.x, &ws.o, n * h)?,
            }
        }
        let heads = match last {
            None => n,
            Some(rows) => {
                // Gather the rows that need logits into hb, then norm them.
                for (i, &r) in rows.iter().enumerate() {
                    b.copy(&ws.x, r * h, &mut ws.hb, i * h, h)?;
                }
                let m = rows.len();
                b.rms_norm(
                    &ws.hb,
                    &self.dec.norm,
                    &mut bw.normed,
                    m,
                    h,
                    eps,
                    NormKind::Plain,
                )?;
                m
            }
        };
        b.linear(
            &bw.normed,
            &self.dec.lm_head().view(),
            &mut bw.logits,
            heads,
        )?;
        // Every row's greedy id in one kernel.
        b.argmax_rows_to(&bw.logits, heads, t.vocab, t.vocab, &mut bw.ids, 0)?;
        Ok(())
    }

    /// Prefills several requests in one pass straight into their pool ranges (prefill row `j` of a
    /// request attends to its rows `0 ..= j`, as a decode row does) and returns each one's first
    /// greedy id. `reqs[i]` is (sequence, prompt with pads expanded, encoder row of its first pad
    /// in `audio`); all prompts together must fit the workspace ([`PREFILL_ROWS`]).
    pub fn prefill_many(
        &self,
        b: &B,
        pool: &mut KvPool<B>,
        reqs: &mut [(&mut PoolSeq, &[u32], usize)],
        audio: &B::Buffer,
        ws: &mut DecWorkspace<B>,
        bw: &mut BatchWorkspace<B>,
    ) -> Result<Vec<u32>> {
        let rows: usize = reqs.iter().map(|r| r.1.len()).sum();
        if reqs.is_empty() || reqs.len() > MAX_BATCH || rows > ws.rows {
            return Err(Error::Shape(format!(
                "prefill_many: {} requests, {rows} rows (workspace {})",
                reqs.len(),
                ws.rows
            )));
        }
        let (mut ids, mut positions, mut dst, mut ranges) = (
            Vec::with_capacity(rows),
            Vec::with_capacity(rows),
            Vec::with_capacity(rows),
            Vec::with_capacity(rows),
        );
        let (mut copies, mut last) = (Vec::new(), Vec::new());
        for (seq, prompt, audio_row0) in reqs.iter() {
            if seq.pos + prompt.len() >= seq.cap {
                return Err(Error::Shape(format!(
                    "prompt of {} tokens in a sequence of {} rows",
                    prompt.len(),
                    seq.cap
                )));
            }
            let row0 = ids.len();
            if let Some(first) = prompt.iter().position(|&id| id == AUDIO_PAD) {
                let pads = prompt[first..]
                    .iter()
                    .take_while(|&&id| id == AUDIO_PAD)
                    .count();
                copies.push((*audio_row0, row0 + first, pads));
            }
            for (j, &id) in prompt.iter().enumerate() {
                let p = seq.pos + j;
                ids.push(id);
                positions.push(p as u32);
                dst.push((seq.base + p) as u32);
                ranges.push((seq.base as u32, (p + 1) as u32));
            }
            last.push(ids.len() - 1);
        }
        self.batch_pass(
            b,
            pool,
            &ids,
            &positions,
            &dst,
            &ranges,
            Some((audio, &copies)),
            Some(&last),
            ws,
            bw,
        )?;
        for (seq, prompt, _) in reqs.iter_mut() {
            seq.pos += prompt.len();
        }
        let mut host = vec![0f32; reqs.len()];
        b.synchronize()?;
        b.download(&bw.ids, &mut host)?;
        Ok(host.iter().map(|v| v.to_bits()).collect())
    }

    /// The logits a prefill left for the next token: request `i`'s row after
    /// [`Self::prefill_many`], or the only one after [`Self::start_pooled`] (`pooled`). Reads the
    /// whole vocabulary row back (~0.6 MB), so it is for the few requests that pick their first
    /// token themselves (`serve-asr`'s language allowlist), not for every step.
    pub fn prefill_logits(
        &self,
        b: &B,
        ws: &DecWorkspace<B>,
        bw: &mut BatchWorkspace<B>,
        pooled: bool,
        i: usize,
    ) -> Result<Vec<f32>> {
        let v = self.cfg.dec.vocab;
        let mut host = vec![0f32; v];
        b.synchronize()?;
        if pooled {
            b.download(&ws.logits, &mut host)?;
        } else {
            b.copy(&bw.logits, i * v, &mut bw.row, 0, v)?;
            b.synchronize()?;
            b.download(&bw.row, &mut host)?;
        }
        Ok(host)
    }

    /// The model's decoder workspace (static graphs replay on its buffers).
    pub fn decoder_workspace(&self) -> Result<std::sync::MutexGuard<'_, DecWorkspace<B>>> {
        self.dec_ws
            .lock()
            .map_err(|_| Error::Backend("decoder workspace poisoned".into()))
    }
}

/// Draft tokens a verify pass accepts: `pred[j]` is the greedy id after feeding the row before
/// draft token `j` (`pred[0]` after the sequence's last token), so draft token `j` holds while it
/// equals `pred[j]`; nothing is accepted past the end token.
fn accepted(draft: &[u32], pred: &[u32]) -> usize {
    draft
        .iter()
        .zip(pred)
        .take_while(|(d, p)| d == p && !is_stop(**p))
        .count()
}

/// The greedy pick after adding `bias` (token, bias) to `logits` in place; ids past the vocabulary
/// are ignored.
pub fn biased_argmax(logits: &mut [f32], bias: &[(u32, f32)]) -> u32 {
    for &(id, add) in bias {
        if let Some(v) = logits.get_mut(id as usize) {
            *v += add;
        }
    }
    argmax(logits)
}

/// Index of the largest value (lowest index on ties, NaN never chosen).
pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] || x[best].is_nan() {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoder_placement_follows_the_card_unless_set() {
        let gib = |n: usize| Some(n << 30);
        assert!(encoder_on_host(None, gib(24)));
        assert!(encoder_on_host(Some(""), gib(32)));
        assert!(!encoder_on_host(None, gib(48)));
        assert!(!encoder_on_host(None, gib(96)));
        assert!(!encoder_on_host(None, None));
        assert!(encoder_on_host(Some("1"), gib(96)));
        assert!(!encoder_on_host(Some("0"), gib(24)));
    }

    #[test]
    fn drafts_accepted_up_to_the_first_miss() {
        // pred[j] follows the row before draft[j]; pred has one more entry than draft.
        assert_eq!(accepted(&[5, 6, 7], &[5, 6, 7, 8]), 3);
        assert_eq!(accepted(&[5, 6, 7], &[5, 9, 7, 8]), 1);
        assert_eq!(accepted(&[5, 6, 7], &[4, 6, 7, 8]), 0);
        assert_eq!(accepted(&[], &[4]), 0);
        // The end token stops the sequence even when the draft has it too.
        assert_eq!(accepted(&[5, IM_END, 7], &[5, IM_END, 7, 8]), 1);
        assert_eq!(accepted(&[5, ENDOFTEXT, 7], &[5, ENDOFTEXT, 7, 8]), 1);
    }

    #[test]
    fn bias_flips_only_close_picks() {
        let mut logits = vec![0.0, 18.0, 15.5, 3.0];
        // +4 lifts token 2 past token 1.
        assert_eq!(biased_argmax(&mut logits.clone(), &[(2, 4.0)]), 2);
        // +2 is not enough, and a token far behind stays behind.
        assert_eq!(biased_argmax(&mut logits.clone(), &[(2, 2.0), (3, 4.0)]), 1);
        // A negative bias can push the greedy pick down; ids past the vocabulary are ignored.
        assert_eq!(biased_argmax(&mut logits, &[(1, -5.0), (99, 50.0)]), 2);
    }

    #[test]
    fn chunk_positions_restart_every_chunk() {
        let (per, d) = (13, 8);
        let p = chunk_positions(3, per, d);
        assert_eq!(p.len(), 3 * per * d);
        assert_eq!(&p[..per * d], &p[per * d..2 * per * d]);
        // Row 0 of each chunk is sin(0) = 0 and cos(0) = 1.
        assert_eq!(
            &p[per * d..per * d + d],
            &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        );
    }
}
