//! WeMM-Embedding-Omni (`Wemm`): the Qwen3.5 hybrid decoder (gated DeltaNet and full attention
//! layers) with Qwen3.5's vision tower, run as a multimodal encoder. An input's embedding is the
//! final-norm hidden state of its last token (`<embedding>`, which the tokenizer appends), cast to
//! BF16 and L2-normalized. Loaded from the `wemm` and `vision` components `velox import-wemm`
//! writes. Audio runs through [`crate::wemm_audio`].
//!
//! Many inputs run together, sorted by length and packed back to back into passes of at most
//! [`batch_rows`] rows (no padding). Attention is causal within each input; the GDN recurrence starts from a zero state at
//! each input's first row. Nothing is kept between passes, so one input must fit one pass. The token
//! embedding stays in the artifact file: a pass's rows are read into pinned memory and copied in one
//! transfer, and the OS page cache keeps what was read. There is no output head, and the activations
//! map over the chat model's workspace memory ([`Wemm::reserve`]).

use std::collections::BTreeMap;
use std::sync::Mutex;

use serde_json::Value;
use velox_core::backend::{
    Backend, ConvShape, CopySpec, Fence, GdnShape, NormKind, RopeLayout, RopePosShape, SeqsAttnShape, WeightView,
};
use velox_core::format::{bf16_to_f32, f32_to_bf16, WeightFormat};
use velox_core::{ActPolicy, Error, Result};
use velox_weights::{Artifact, ObjectKind, ObjectReader};

use crate::qwen3_5::{
    gdn_projections, load_layer, vision_alloc_over as alloc_over, DenseFfn, Ffn, Layer, Loader, Mixer,
    PatchSource, Qwen35Vision, TextConfig, WDesc,
};
use crate::qwen3_embed::unit;
use crate::wemm_audio::{WemmAudioTower, CHUNK_TOKENS, CHUNK_VALUES};

/// The component `velox import-wemm` writes.
pub const COMPONENT: &str = "wemm";

/// The `wemm` entry of the component.
#[derive(Clone, Debug, PartialEq)]
pub struct WemmConfig {
    pub image_token: u32,
    pub audio_token: u32,
    pub embedding_token: u32,
    pub min_pixels: u64,
    pub max_pixels: u64,
    /// The checkpoint's limit on one input's tokens.
    pub max_tokens: usize,
}

impl WemmConfig {
    pub fn from_json(v: &Value) -> Result<Self> {
        let f = |k: &str| {
            v.get(k)
                .and_then(Value::as_u64)
                .filter(|&x| x > 0)
                .ok_or_else(|| Error::Config(format!("wemm config: '{k}' must be a positive integer")))
        };
        Ok(WemmConfig {
            image_token: f("image_token_id")? as u32,
            // Artifacts imported before audio ran do not name it.
            audio_token: v.get("audio_token_id").and_then(Value::as_u64).unwrap_or(248076) as u32,
            embedding_token: f("embedding_token_id")? as u32,
            min_pixels: f("min_pixels")?,
            max_pixels: f("max_pixels")?,
            max_tokens: f("max_tokens")? as usize,
        })
    }
}

/// Rows (tokens) one pass carries at most (`VELOX_WEMM_ROWS`, default 4096): its activations
/// take ~170 KB per row.
pub fn batch_rows() -> usize {
    std::env::var("VELOX_WEMM_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 256)
        .unwrap_or(4096)
}

/// Inputs one pass carries at most.
pub const MAX_SEQS: usize = 512;
/// Embeddings [`Wemm::encode`] holds on the device before it downloads them (at least [`MAX_SEQS`]).
const DONE_ROWS: usize = 1024;

/// Patches one vision tower call carries at most (images of one grid run together).
const VISION_PATCHES: usize = 4096;

/// One image of an input, for the Qwen3.5 vision tower.
pub struct WemmImage<'a> {
    /// Its preprocessed patches (`[grid_h * grid_w, patch_features]` in merge-group order), or its
    /// decoded pixels to be preprocessed on the device (see [`crate::resize`]).
    pub pixels: PatchSource<'a>,
    pub grid_h: usize,
    pub grid_w: usize,
}

impl WemmImage<'_> {
    fn tokens(&self) -> usize {
        self.grid_h * self.grid_w / 4
    }
}

/// One input to embed: its token ids (ending with `<embedding>`) and, in order, the images its
/// runs of image tokens stand for.
pub struct WemmInput<'a> {
    pub ids: &'a [u32],
    pub images: &'a [WemmImage<'a>],
    /// The log-mel ([`crate::wemm_audio::log_mel`]) of each recording its runs of audio tokens
    /// stand for, in order.
    pub audio: &'a [&'a [f32]],
}

/// Where an input's images go and the rotary positions of its rows, as Qwen3-VL's
/// `get_rope_index`: text rows count alike on all three axes; an image's rows share one temporal
/// position and count rows and columns of its merged grid, and the text resumes after the larger.
pub fn layout(ids: &[u32], images: &[WemmImage<'_>], image_token: u32) -> Result<(Vec<[u32; 3]>, Vec<usize>)> {
    let mut positions = Vec::with_capacity(ids.len());
    let mut starts = Vec::with_capacity(images.len());
    let (mut at, mut next) = (0usize, 0u32);
    while at < ids.len() {
        if ids[at] != image_token {
            positions.push([next; 3]);
            next += 1;
            at += 1;
            continue;
        }
        let img = images
            .get(starts.len())
            .ok_or_else(|| Error::Shape("wemm: more image token runs than images".into()))?;
        let n = img.tokens();
        if ids.len() - at < n || ids[at..at + n].iter().any(|&t| t != image_token) {
            return Err(Error::Shape(format!("wemm: image {} needs {n} image tokens", starts.len())));
        }
        let (gh, gw) = (img.grid_h as u32 / 2, img.grid_w as u32 / 2);
        positions.extend((0..n as u32).map(|i| [next, next + i / gw, next + i % gw]));
        next += gh.max(gw);
        starts.push(at);
        at += n;
    }
    if starts.len() != images.len() {
        return Err(Error::Shape(format!(
            "wemm: {} images, {} image token runs",
            images.len(),
            starts.len()
        )));
    }
    Ok((positions, starts))
}

struct WemmWs<B: Backend> {
    rows: usize,
    x: B::Buffer,
    h: B::Buffer,
    y: B::Buffer,
    /// GDN: projections, convolution output, gate, a / b rows and recurrence output.
    qkv: B::Buffer,
    conv_out: B::Buffer,
    z: B::Buffer,
    ab: B::Buffer,
    o: B::Buffer,
    /// Attention: query, gate, key, value, normed query and key, output.
    q: B::Buffer,
    g: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    qn: B::Buffer,
    kn: B::Buffer,
    attn: B::Buffer,
    /// MLP: the SwiGLU product and linear_swiglu's scratch.
    mg: B::Buffer,
    gu: B::Buffer,
    /// Last rows of a pass's inputs, and them normed: `[MAX_SEQS, hidden]`.
    last: B::Buffer,
    normed: B::Buffer,
    /// The finished inputs' rows, `[DONE_ROWS, hidden]`, until downloaded. The workspace's own memory
    /// (not mapped over the chat model's, which the next pass's vision tower writes).
    done: B::Buffer,
    /// A pass's token embedding rows as gathered (BF16), and the pinned staging they come from
    /// (see `Qwen3Embed`; empty when the backend has no pinned memory).
    tok: B::Buffer,
    staging: Vec<B::Buffer>,
    copied: [Option<Option<Fence>>; 2],
    passes: usize,
    /// The zero recurrent state every input starts from.
    conv_zero: B::Buffer,
    ssm_zero: B::Buffer,
    /// Physical memory beyond the shared chunks; declared last so the buffers drop first.
    _own: Vec<B::Chunk>,
}

/// Weight buffers moved between device memory and pinned system RAM (see
/// [`crate::qwen3_embed::Qwen3Embed::park`]). The pinned copies are made at load and kept, so
/// parking only swaps buffers and never allocates.
struct Parking<B: Backend> {
    parked: Vec<usize>,
    copies: Vec<Option<B::Buffer>>,
}

impl<B: Backend> Parking<B> {
    fn new() -> Self {
        Parking { parked: Vec::new(), copies: Vec::new() }
    }

    /// Makes the pinned copies of `parents`. Does nothing on a backend without pinned memory
    /// ([`Self::park`] then reports it).
    fn prepare(&mut self, b: &B, parents: &[B::Buffer]) -> Result<()> {
        self.copies.resize_with(parents.len(), || None);
        for (i, parent) in parents.iter().enumerate() {
            if b.host_bytes(parent).is_some() {
                continue;
            }
            let len = b.len(parent);
            let mut h = b.alloc_host(len)?;
            if b.host_bytes(&h).is_none() {
                break;
            }
            b.copy(parent, 0, &mut h, 0, len)?;
            self.copies[i] = Some(h);
        }
        b.synchronize()
    }

    fn park(&mut self, b: &B, parents: &mut [B::Buffer]) -> Result<u64> {
        if !self.parked.is_empty() {
            return Ok(0);
        }
        self.copies.resize_with(parents.len(), || None);
        b.synchronize()?;
        let mut freed = 0u64;
        for (i, parent) in parents.iter_mut().enumerate() {
            if b.host_bytes(parent).is_some() {
                continue; // already in system RAM (the token embedding)
            }
            let len = b.len(parent);
            let host = match self.copies[i].take() {
                Some(h) => h,
                None => {
                    let mut h = b.alloc_host(len)?;
                    if b.host_bytes(&h).is_none() {
                        return Err(Error::Unsupported("park: no pinned system memory".into()));
                    }
                    b.copy(parent, 0, &mut h, 0, len)?;
                    h
                }
            };
            let dev = std::mem::replace(parent, host);
            // The copy has read it before it goes.
            b.synchronize()?;
            drop(dev);
            freed += 4 * len as u64;
            self.parked.push(i);
            velox_core::parked::parked(4 * len as u64);
        }
        Ok(freed)
    }

    fn unpark(&mut self, b: &B, parents: &mut [B::Buffer]) -> Result<u64> {
        let mut bytes = 0u64;
        // A matrix leaves the parked list only once it is back: on failure the rest stay parked.
        while let Some(&i) = self.parked.last() {
            let len = b.len(&parents[i]);
            let mut dev = b.alloc(len)?;
            b.copy(&parents[i], 0, &mut dev, 0, len)?;
            self.copies[i] = Some(std::mem::replace(&mut parents[i], dev));
            self.parked.pop();
            bytes += 4 * len as u64;
            velox_core::parked::unparked(4 * len as u64);
        }
        b.synchronize()?;
        Ok(bytes)
    }
}

/// Index of the audio tower's weights in [`Wemm::parking`]: they move on their own.
const AUDIO: usize = 4;

fn table_error(e: velox_weights::Error) -> Error {
    Error::Config(format!("{COMPONENT}/token_embedding: {e}"))
}

/// A reader of the token embedding, checked against the config.
fn token_table<B: Backend>(art: &Artifact, l: &Loader<'_, B>, cfg: &TextConfig) -> Result<ObjectReader> {
    let name = format!("{COMPONENT}/token_embedding");
    let (id, range) = l.binding(&name)?;
    let fits = match art.object(&id).map(|o| &o.kind) {
        Some(ObjectKind::Tensor { shape, format, layout }) => {
            shape[..] == [cfg.vocab as u64, cfg.hidden as u64]
                && WeightFormat::from_names(format, layout)? == WeightFormat::Bf16
        }
        _ => false,
    };
    if !fits || range.is_some() {
        return Err(Error::Config(format!("{name}: a whole BF16 [{}, {}] object is required", cfg.vocab, cfg.hidden)));
    }
    art.object_reader(&id).map_err(table_error)
}

pub struct Wemm<B: Backend> {
    pub cfg: TextConfig,
    pub wemm: WemmConfig,
    /// Rows a pass carries at most (default [`batch_rows`]; set before [`Self::reserve`]).
    pub rows: usize,
    pub vision: Qwen35Vision<B>,
    /// `None` for an artifact without audio tensors.
    pub audio: Option<WemmAudioTower<B>>,
    parents: Vec<B::Buffer>,
    params: Vec<B::Buffer>,
    /// The token embedding, BF16 `[vocab, hidden]`, left in the artifact file and read a row at a time.
    table: ObjectReader,
    layers: Vec<Layer>,
    final_norm: usize,
    /// Device bytes of the weights (decoder, vision and audio), pinned system RAM, and the token
    /// embedding's size in the file.
    pub bytes: u64,
    pub host_bytes: u64,
    pub table_bytes: u64,
    ws: Mutex<Option<WemmWs<B>>>,
    /// Decoder matrices and parameters, then the vision tower's, then the audio tower's. The small parameters park too:
    /// left on the device they sit between the matrices and keep the pool from releasing them.
    /// The audio tower's ([`AUDIO`]) stay there until a request carries audio.
    parking: [Parking<B>; 5],
}

impl<B: Backend> Wemm<B> {
    pub fn load(b: &B, art: &Artifact) -> Result<Self> {
        let comp = art
            .components()
            .get(COMPONENT)
            .ok_or_else(|| Error::Unsupported(format!("artifact has no {COMPONENT} component")))?;
        let cfg = TextConfig::from_json(&comp["config"])?;
        let wemm = WemmConfig::from_json(&comp["wemm"])?;
        if cfg.qwen4.is_some() || cfg.moe().is_some() || cfg.gdn_v_tiled || cfg.gdn_sigmoid_gate {
            return Err(Error::Unsupported("wemm: a dense Qwen3.5 decoder is required".into()));
        }
        let mut l = Loader::new(b, art);
        let table = token_table(art, &l, &cfg)?;
        let table_bytes = table.bytes();
        let layers = cfg
            .layers
            .iter()
            .enumerate()
            .map(|(i, &kind)| load_layer(&mut l, &cfg, &format!("{COMPONENT}/layers/{i}"), kind))
            .collect::<Result<Vec<_>>>()?;
        let final_norm = l.param(&format!("{COMPONENT}/final_norm"), cfg.hidden)?;
        let host_bytes = l.host_bytes;
        let (parents, params, bytes) = l.finish();
        // The fused FP8 stack rounds activations and misses WeMM's cosine 0.999 (worst 0.9929), so
        // the chat model's `VELOX_VISION_FP8` does not select it here. When asked for it runs every
        // batch: on this smaller tower it is faster down to one image (RTX 5090, one of 64 tokens
        // through the whole model: 9.3 vs 10.8 ms).
        let fused = std::env::var("VELOX_WEMM_VISION_FP8").is_ok_and(|v| v == "1").then_some(0);
        let mut vision = Qwen35Vision::load_with(b, art, cfg.hidden, fused)?;
        let mut audio = WemmAudioTower::load(b, art, cfg.hidden)?;
        let mut parking: [Parking<B>; 5] = std::array::from_fn(|_| Parking::new());
        let (vision_parents, vision_params) = vision.weights_mut();
        let mut none = Vec::new();
        let audio_weights = audio.as_mut().map_or(&mut none, |a| a.weights_mut());
        let weights = [&parents, &params, &*vision_parents, &*vision_params, &*audio_weights];
        // Pinned in slabs up front: hundreds of separate pinnings are slow.
        let pinned = weights.iter().flat_map(|w| w.iter()).filter(|w| b.host_bytes(w).is_none());
        b.reserve_host(pinned.map(|w| (4 * b.len(w)).next_multiple_of(4096)).sum());
        for (p, buffers) in parking.iter_mut().zip(weights) {
            p.prepare(b, buffers)?;
        }
        let bytes = bytes + vision.bytes + audio.as_ref().map_or(0, |a| a.bytes);
        // Audio is on demand: it waits in system RAM until [`Self::unpark`] is asked for it.
        // Without pinned copies (no pinned memory on this backend) it stays where it is.
        if let Some(a) = audio.as_mut() {
            if parking[AUDIO].copies.iter().any(Option::is_some) {
                parking[AUDIO].park(b, a.weights_mut())?;
                b.release_unused_memory()?;
            }
        }
        Ok(Wemm {
            cfg,
            wemm,
            rows: batch_rows(),
            vision,
            audio,
            parents,
            params,
            table,
            layers,
            final_norm,
            bytes,
            host_bytes,
            table_bytes,
            ws: Mutex::new(None),
            parking,
        })
    }

    /// Whether the decoder or the vision tower waits in system RAM.
    pub fn is_parked(&self) -> bool {
        self.parking[..AUDIO].iter().any(|p| !p.parked.is_empty())
    }

    /// Whether the audio tower waits in system RAM.
    pub fn is_audio_parked(&self) -> bool {
        !self.parking[AUDIO].parked.is_empty()
    }

    /// Moves the audio tower's weights alone back to system RAM; returns the bytes freed.
    pub fn park_audio(&mut self, b: &B) -> Result<u64> {
        let Some(a) = self.audio.as_mut() else { return Ok(0) };
        let freed = self.parking[AUDIO].park(b, a.weights_mut())?;
        b.release_unused_memory()?;
        Ok(freed)
    }

    /// Moves the weights to pinned system RAM and returns their device memory; returns the bytes
    /// freed. `drop_workspace` frees the activation buffers as well (call [`Self::reserve`] again
    /// before the next [`Self::encode`]); an owner that mapped them over another model's workspace
    /// keeps them.
    pub fn park(&mut self, b: &B, drop_workspace: bool) -> Result<u64> {
        b.synchronize()?;
        if drop_workspace {
            *self.ws.lock().map_err(|_| Error::Backend("wemm workspace poisoned".into()))? = None;
            self.vision.drop_workspace();
            if let Some(a) = &self.audio {
                a.drop_workspace();
            }
        }
        let (vision_parents, vision_params) = self.vision.weights_mut();
        let mut none = Vec::new();
        let audio = self.audio.as_mut().map_or(&mut none, |a| a.weights_mut());
        let buffers = [&mut self.parents, &mut self.params, vision_parents, vision_params, audio];
        let mut freed = 0u64;
        for (p, buffers) in self.parking.iter_mut().zip(buffers) {
            freed += p.park(b, buffers)?;
        }
        b.release_unused_memory()?;
        Ok(freed)
    }

    /// Brings parked weights back to device memory, the audio tower's only with `audio` (a call
    /// that carries a recording); returns the bytes allocated.
    pub fn unpark(&mut self, b: &B, audio: bool) -> Result<u64> {
        let (vision_parents, vision_params) = self.vision.weights_mut();
        let mut none = Vec::new();
        let tower = self.audio.as_mut().map_or(&mut none, |a| a.weights_mut());
        let buffers = [&mut self.parents, &mut self.params, vision_parents, vision_params, tower];
        let count = if audio { buffers.len() } else { AUDIO };
        let mut bytes = 0u64;
        for (p, buffers) in self.parking.iter_mut().zip(buffers).take(count) {
            bytes += p.unpark(b, buffers)?;
        }
        Ok(bytes)
    }

    fn view(&self, d: &WDesc) -> WeightView<'_, B::Buffer> {
        WeightView {
            buf: &self.parents[d.parent],
            format: d.format,
            parent_rows: d.n,
            k: d.k,
            row_begin: d.row_begin,
            rows: d.rows,
            act: d.act,
        }
    }

    /// Tokens one input may have at most (one pass's rows, and the checkpoint's limit).
    pub fn max_tokens(&self) -> usize {
        let rows = self.ws.lock().ok().and_then(|g| g.as_ref().map(|w| w.rows));
        rows.unwrap_or(self.rows).min(self.wemm.max_tokens)
    }

    /// Allocates the activation buffers (once), mapped over `shared` (the chat model's workspace
    /// chunks): passes run between its forward calls.
    pub fn reserve(&self, b: &B, shared: &[B::Chunk]) -> Result<()> {
        let mut guard = self.ws.lock().map_err(|_| Error::Backend("wemm workspace poisoned".into()))?;
        if guard.is_some() {
            return Ok(());
        }
        let c = &self.cfg;
        let (h, rows) = (c.hidden, self.rows);
        let (qd, kd, qkv, gv) = (c.q_dim(), c.kv_dim(), c.gdn_qkv(), c.gdn_v());
        let (conv_len, ssm_len) = ((c.conv_width - 1) * qkv, c.gdn_v_heads * c.gdn_v_dim * c.gdn_k_dim);
        let lens = [
            rows * h,
            rows * h,
            rows * h,
            rows * qkv,
            rows * qkv,
            rows * gv,
            rows * 2 * c.gdn_v_heads,
            rows * gv,
            rows * qd,
            rows * qd,
            rows * kd,
            rows * kd,
            rows * qd,
            rows * kd,
            rows * qd,
            rows * c.mlp_width(),
            rows * 2 * c.mlp_width(),
            MAX_SEQS * h,
            MAX_SEQS * h,
            (rows * h).div_ceil(2),
        ];
        let (bufs, own) = alloc_over(b, &lens, shared)?;
        let [x, hb, y, qkv, conv_out, z, ab, o, q, g, k, v, qn, kn, attn, mg, gu, last, normed, tok]: [B::Buffer; 20] =
            bufs.try_into().ok().expect("twenty buffers");
        // Pinned buffers the token rows are read into (none: they go through ordinary memory).
        let staging: Vec<B::Buffer> = (0..2)
            .map_while(|_| b.alloc_host((rows * h).div_ceil(2)).ok().filter(|s| b.host_bytes(s).is_some()))
            .collect();
        *guard = Some(WemmWs {
            rows,
            x,
            h: hb,
            y,
            qkv,
            conv_out,
            z,
            ab,
            o,
            q,
            g,
            k,
            v,
            qn,
            kn,
            attn,
            mg,
            gu,
            last,
            normed,
            done: b.alloc(DONE_ROWS * h)?,
            tok,
            staging,
            copied: [None, None],
            passes: 0,
            conv_zero: b.upload(&vec![0.0; conv_len])?,
            ssm_zero: b.upload(&vec![0.0; ssm_len])?,
            _own: own,
        });
        Ok(())
    }

    /// Unit embeddings of `inputs`, in order. `shared`: the chat model's workspace chunks the
    /// vision tower's activations map over (the decoder's are fixed by [`Self::reserve`]).
    pub fn encode(&self, b: &B, inputs: &[WemmInput<'_>], shared: &[B::Chunk]) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        self.reserve(b, &[])?;
        let max = self.max_tokens();
        let mut layouts = Vec::with_capacity(inputs.len());
        for (i, input) in inputs.iter().enumerate() {
            let n = input.ids.len();
            if n == 0 || n > max {
                return Err(Error::Shape(format!("wemm: input {i} has {n} tokens (1 to {max} per input)")));
            }
            if input.ids.last() != Some(&self.wemm.embedding_token) {
                return Err(Error::Shape(format!("wemm: input {i} does not end with <embedding>")));
            }
            if let Some(&id) = input.ids.iter().find(|&&id| id as usize >= c.vocab) {
                return Err(Error::Shape(format!("wemm: id {id} past the vocabulary")));
            }
            layouts.push(layout(input.ids, input.images, self.wemm.image_token)?);
            let pads = input.ids.iter().filter(|&&id| id == self.wemm.audio_token).count();
            let values: usize = input.audio.iter().map(|m| m.len()).sum();
            if values % CHUNK_VALUES != 0 || values / CHUNK_VALUES * CHUNK_TOKENS != pads {
                return Err(Error::Shape(format!("wemm: input {i} has {pads} audio tokens for {values} log-mel values")));
            }
        }
        // Inputs of one length next to each other: the GDN kernels run such a run in one call.
        let mut order: Vec<usize> = (0..inputs.len()).collect();
        order.sort_by_key(|&i| inputs[i].ids.len());
        let mut out = vec![Vec::new(); inputs.len()];
        // The inputs whose rows wait in `done`, in its order. A download waits for the device, so
        // passes are queued one after another and fetched together.
        let mut waiting: Vec<usize> = Vec::new();
        let mut start = 0;
        while start < order.len() {
            let (mut end, mut rows) = (start, 0usize);
            while end < order.len() && end - start < MAX_SEQS && rows + inputs[order[end]].ids.len() <= max {
                rows += inputs[order[end]].ids.len();
                end += 1;
            }
            let pass = &order[start..end];
            if waiting.len() + pass.len() > DONE_ROWS {
                self.collect(b, &mut waiting, &mut out)?;
            }
            self.pass(b, inputs, &layouts, pass, shared, waiting.len())?;
            waiting.extend_from_slice(pass);
            start = end;
        }
        self.collect(b, &mut waiting, &mut out)?;
        Ok(out)
    }

    /// The token embedding rows of `ids` into `ws.x`, read from the artifact file.
    fn embed_rows(&self, b: &B, ws: &mut WemmWs<B>, ids: &[u32]) -> Result<()> {
        let (row, n) = (2 * self.cfg.hidden, ids.len());
        if ws.staging.is_empty() {
            let mut bytes = vec![0u8; n * row];
            self.table.read_rows(ids, row, &mut bytes).map_err(table_error)?;
            let words: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect();
            b.write_at(&mut ws.tok, 0, &words)?;
        } else {
            let slot = ws.passes % ws.staging.len();
            ws.passes += 1;
            // The device may still be copying the pass before last out of this buffer.
            match ws.copied[slot].take() {
                Some(Some(f)) => f.wait()?,
                Some(None) => b.synchronize()?,
                None => {}
            }
            let dst = b.host_bytes_mut(&mut ws.staging[slot]).expect("pinned staging");
            self.table.read_rows(ids, row, dst).map_err(table_error)?;
            b.copy(&ws.staging[slot], 0, &mut ws.tok, 0, (n * row).div_ceil(4))?;
            ws.copied[slot] = Some(b.fence()?);
        }
        let view = WeightView {
            buf: &ws.tok,
            format: WeightFormat::Bf16,
            parent_rows: n,
            k: self.cfg.hidden,
            row_begin: 0,
            rows: n,
            act: ActPolicy::A16Only,
        };
        let rows: Vec<u32> = (0..n as u32).collect();
        b.embed(&rows, &view, &mut ws.x)
    }

    /// The vision features of `images` (each with the pass row it starts at): images of one grid
    /// run through the tower together. Returns each call's features and, per image, (pass row,
    /// call, first feature row, tokens).
    #[allow(clippy::type_complexity)]
    fn see(
        &self,
        b: &B,
        images: &[(usize, &WemmImage<'_>)],
        shared: &[B::Chunk],
    ) -> Result<(Vec<B::Buffer>, Vec<(usize, usize, usize, usize)>)> {
        let mut groups: BTreeMap<(usize, usize), Vec<(usize, &WemmImage<'_>)>> = BTreeMap::new();
        for &(row, img) in images {
            groups.entry((img.grid_h, img.grid_w)).or_default().push((row, img));
        }
        let (mut feats, mut spans) = (Vec::new(), Vec::with_capacity(images.len()));
        for ((gh, gw), group) in groups {
            for batch in group.chunks((VISION_PATCHES / (gh * gw).max(1)).max(1)) {
                let pixels: Vec<PatchSource<'_>> = batch.iter().map(|(_, i)| i.pixels).collect();
                for (j, &(row, img)) in batch.iter().enumerate() {
                    spans.push((row, feats.len(), j * img.tokens(), img.tokens()));
                }
                feats.push(self.vision.encode_parts(b, &pixels, gh, gw, batch.len(), shared)?.0);
            }
        }
        Ok((feats, spans))
    }

    /// Downloads and pools the rows waiting in `done`, the embeddings of `waiting`, and empties it.
    fn collect(&self, b: &B, waiting: &mut Vec<usize>, out: &mut [Vec<f32>]) -> Result<()> {
        if waiting.is_empty() {
            return Ok(());
        }
        let h = self.cfg.hidden;
        let guard = self.ws.lock().map_err(|_| Error::Backend("wemm workspace poisoned".into()))?;
        let ws = guard.as_ref().expect("reserved by encode");
        let mut host = vec![0f32; waiting.len() * h];
        b.download(&ws.done, &mut host)?;
        for (&i, row) in waiting.iter().zip(host.chunks_exact(h)) {
            out[i] = pool(row);
        }
        waiting.clear();
        Ok(())
    }

    /// One pass over `inputs[pass]` (fitting the workspace); its final rows go to `done` from row
    /// `at` on.
    fn pass(
        &self,
        b: &B,
        inputs: &[WemmInput<'_>],
        layouts: &[(Vec<[u32; 3]>, Vec<usize>)],
        pass: &[usize],
        shared: &[B::Chunk],
        at: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        let h = c.hidden;
        let mut images = Vec::new();
        let mut audio = Vec::new();
        let mut ids = Vec::new();
        let mut starts = Vec::with_capacity(pass.len() + 1);
        for &i in pass {
            starts.push(ids.len() as u32);
            for (img, &row) in inputs[i].images.iter().zip(&layouts[i].1) {
                images.push((ids.len() + row, img));
            }
            audio.extend_from_slice(inputs[i].audio);
            ids.extend_from_slice(inputs[i].ids);
        }
        // The vision tower first: its activations share memory with the decoder's.
        let (feats, spans) = self.see(b, &images, shared)?;
        let heard = match (&self.audio, audio.is_empty()) {
            (_, true) => None,
            (Some(tower), false) => Some(tower.encode(b, &audio, shared)?),
            (None, false) => return Err(Error::Unsupported("wemm: the artifact has no audio tower".into())),
        };
        let n = ids.len();
        starts.push(n as u32);
        // Axis-major [3, n].
        let positions: Vec<u32> = (0..3)
            .flat_map(|a| pass.iter().flat_map(move |&i| layouts[i].0.iter().map(move |t| t[a])))
            .collect();

        let mut guard = self.ws.lock().map_err(|_| Error::Backend("wemm workspace poisoned".into()))?;
        let ws = guard.as_mut().expect("reserved by encode");
        self.embed_rows(b, ws, &ids)?;
        if !spans.is_empty() {
            let ops: Vec<CopySpec<'_, B::Buffer>> = spans
                .iter()
                .map(|&(row, call, src, len)| CopySpec {
                    src: &feats[call],
                    src_offset: src * h,
                    dst: 0,
                    dst_offset: row * h,
                    len: len * h,
                })
                .collect();
            b.copy_batch(&mut [&mut ws.x], &ops)?;
        }
        if let Some(heard) = &heard {
            // The audio tokens of the pass, in order, run by run.
            let (mut ops, mut row, mut src) = (Vec::new(), 0, 0);
            while row < n {
                let run = ids[row..].iter().take_while(|&&id| id == self.wemm.audio_token).count();
                if run > 0 {
                    ops.push(CopySpec { src: heard, src_offset: src * h, dst: 0, dst_offset: row * h, len: run * h });
                    src += run;
                }
                row += run.max(1);
            }
            b.copy_batch(&mut [&mut ws.x], &ops)?;
        }
        for (li, l) in self.layers.iter().enumerate() {
            let norm = &self.params[l.input_norm];
            if li == 0 {
                b.rms_norm(&ws.x, norm, &mut ws.h, n, h, c.eps, NormKind::Offset)?;
            } else {
                b.add_rms_norm(&mut ws.x, &ws.y, norm, &mut ws.h, n, h, c.eps, NormKind::Offset)?;
            }
            match &l.mixer {
                Mixer::Gdn { .. } => self.gdn(b, ws, &l.mixer, &starts)?,
                Mixer::Attention { .. } => self.attention(b, ws, &l.mixer, &starts, &positions)?,
            }
            let norm = &self.params[l.post_norm];
            b.add_rms_norm(&mut ws.x, &ws.y, norm, &mut ws.h, n, h, c.eps, NormKind::Offset)?;
            let Ffn::Dense(ffn) = &l.ffn else {
                return Err(Error::Unsupported("wemm: MoE layer".into()));
            };
            self.mlp(b, ws, ffn, n)?;
        }
        b.add(&mut ws.x, &ws.y, n * h)?;

        // Each input's last row through the final norm.
        let ops: Vec<CopySpec<'_, B::Buffer>> = starts[1..]
            .iter()
            .enumerate()
            .map(|(i, &end)| CopySpec {
                src: &ws.x,
                src_offset: (end as usize - 1) * h,
                dst: 0,
                dst_offset: i * h,
                len: h,
            })
            .collect();
        b.copy_batch(&mut [&mut ws.last], &ops)?;
        let weight = &self.params[self.final_norm];
        b.rms_norm(&ws.last, weight, &mut ws.normed, pass.len(), h, c.eps, NormKind::Offset)?;
        b.copy(&ws.normed, 0, &mut ws.done, at * h, pass.len() * h)?;
        Ok(())
    }

    /// The GDN mixer over the pass's inputs, from `ws.h` into `ws.y`. The projections run once over
    /// all rows; the convolution and recurrence once per input, from a zero state.
    fn gdn(&self, b: &B, ws: &mut WemmWs<B>, mixer: &Mixer, starts: &[u32]) -> Result<()> {
        let c = &self.cfg;
        let Mixer::Gdn { qkv, z, ab, out, conv, a_log, dt_bias, norm, .. } = mixer else {
            return Err(Error::Config("wemm: gdn on an attention layer".into()));
        };
        let n = starts[starts.len() - 1] as usize;
        gdn_projections(
            b,
            |d| self.view(d),
            &ws.h,
            None,
            None,
            (qkv, &mut ws.qkv),
            (z, &mut ws.z),
            (ab, &mut ws.ab),
            &mut ws.conv_out,
            n,
            false,
        )?;
        let p = &self.params;
        // Runs of inputs of one length, each run one call: every input starts from the zero state.
        let mut first = 0;
        while first + 1 < starts.len() {
            let (row0, tokens) = (starts[first], starts[first + 1] - starts[first]);
            let mut windows = 1;
            while first + windows + 1 < starts.len()
                && starts[first + windows + 1] - starts[first + windows] == tokens
            {
                windows += 1;
            }
            first += windows;
            let (row0, tokens) = (row0 as usize, tokens as usize);
            let cs = ConvShape { tokens, channels: c.gdn_qkv(), width: c.conv_width, row0 };
            let gs = GdnShape {
                tokens,
                k_heads: c.gdn_k_heads,
                v_heads: c.gdn_v_heads,
                k_dim: c.gdn_k_dim,
                v_dim: c.gdn_v_dim,
                row0,
            };
            b.conv1d_silu_windows(&ws.qkv, &p[*conv], &ws.conv_zero, &mut ws.conv_out, cs, windows)?;
            b.gated_delta_net_windows(
                &ws.conv_out,
                &ws.ab,
                &p[*a_log],
                &p[*dt_bias],
                &ws.ssm_zero,
                &mut ws.o,
                gs,
                windows,
            )?;
        }
        // z = silu(z) * plain_rmsnorm(o)
        b.rms_norm_gated(&ws.o, &p[*norm], &mut ws.z, n * c.gdn_v_heads, c.gdn_v_dim, c.eps, NormKind::Plain)?;
        b.linear(&ws.z, &self.view(out), &mut ws.y, n)
    }

    /// The full-attention mixer, causal within each input, from `ws.h` into `ws.y`.
    fn attention(
        &self,
        b: &B,
        ws: &mut WemmWs<B>,
        mixer: &Mixer,
        starts: &[u32],
        positions: &[u32],
    ) -> Result<()> {
        let c = &self.cfg;
        let Mixer::Attention { query, gate, key, value, output, q_norm, k_norm, .. } = mixer else {
            return Err(Error::Config("wemm: attention on a GDN layer".into()));
        };
        let n = starts[starts.len() - 1] as usize;
        b.linear(&ws.h, &self.view(query), &mut ws.q, n)?;
        b.linear(&ws.h, &self.view(gate), &mut ws.g, n)?;
        b.linear(&ws.h, &self.view(key), &mut ws.k, n)?;
        b.linear(&ws.h, &self.view(value), &mut ws.v, n)?;
        let p = &self.params;
        let (hd, eps) = (c.head_dim, c.eps);
        b.rms_norm(&ws.q, &p[*q_norm], &mut ws.qn, n * c.heads, hd, eps, NormKind::Offset)?;
        b.rms_norm(&ws.k, &p[*k_norm], &mut ws.kn, n * c.kv_heads, hd, eps, NormKind::Offset)?;
        let rope = |heads| RopePosShape {
            tokens: n,
            heads,
            head_dim: hd,
            rotary_dim: c.rotary_dim,
            theta: c.rope_theta,
            axes: 3,
            layout: RopeLayout::Interleaved,
        };
        b.rope_positions(&mut ws.qn, positions, rope(c.heads))?;
        b.rope_positions(&mut ws.kn, positions, rope(c.kv_heads))?;
        let shape = SeqsAttnShape { tokens: n, heads: c.heads, kv_heads: c.kv_heads, head_dim: hd };
        b.attention_causal_seqs(&ws.qn, &ws.kn, &ws.v, &mut ws.attn, starts, shape)?;
        b.sigmoid_mul(&mut ws.attn, &ws.g, n * c.q_dim())?;
        b.linear(&ws.attn, &self.view(output), &mut ws.y, n)
    }

    /// `ws.y = down(silu(gate(ws.h)) * up(ws.h))`.
    fn mlp(&self, b: &B, ws: &mut WemmWs<B>, ffn: &DenseFfn, n: usize) -> Result<()> {
        let (gate, up) = (self.view(&ffn.gate), self.view(&ffn.up));
        b.linear_swiglu(&ws.h, &gate, &up, &mut ws.mg, n, &mut ws.gu)?;
        b.linear(&ws.mg, &self.view(&ffn.down), &mut ws.y, n)
    }
}

/// The checkpoint's `bf16_prefix` pooling: BF16, then unit length. A shorter (Matryoshka)
/// embedding is a prefix of this one, normalized again.
fn pool(hidden: &[f32]) -> Vec<f32> {
    let cast: Vec<f32> = hidden.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
    unit(&cast)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_rows_take_grid_positions_and_text_resumes_after() {
        // Grid 4 x 8 patches: 2 x 4 merged tokens.
        let img = WemmImage { pixels: PatchSource::Patches(&[]), grid_h: 4, grid_w: 8 };
        let ids = [1, 9, 9, 9, 9, 9, 9, 9, 9, 2];
        let (p, starts) = layout(&ids, &[img], 9).unwrap();
        assert_eq!(starts, vec![1]);
        assert_eq!(p[0], [0; 3]);
        assert_eq!(p[1], [1, 1, 1]);
        assert_eq!(p[8], [1, 2, 4]);
        assert_eq!(p[9], [5; 3]);
    }

    #[test]
    fn image_tokens_must_match_the_images() {
        assert!(layout(&[9, 9], &[], 9).is_err());
        let img = WemmImage { pixels: PatchSource::Patches(&[]), grid_h: 4, grid_w: 4 };
        assert!(layout(&[9, 9], &[img], 9).is_err());
    }
}
