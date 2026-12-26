//! FG-CLIP 2 (`Fgclip2Model`): a SigLIP 2 NaFlex vision tower with an attention-pooling head and
//! a text tower on its long-text path, scoring `cos(image, text) * exp(scale) + bias`. Loaded
//! from the `fgclip2` component `velox import-fgclip2` writes.
//!
//! Vision: patches (`[gh * gw, 3 * patch * patch]`, row-major patches, each `(y, x, channel)`)
//! -> linear + the position table resized to the grid (bilinear, antialiased, as
//! `F.interpolate(..., antialias=True)`) -> encoder layers ([`Backend::vit_layers`]) -> post
//! layer norm -> pooling head (a learned probe attends over the patches, then layer norm + MLP
//! with a residual). Images of one grid run together: no padding, so no attention mask.
//!
//! Text: ids padded to `longtext_len` -> token embedding (system RAM) + the long-text positions
//! (the first `keep_len` from `position_embedding_ori`, the rest from `_res`) -> encoder layers
//! over every position (no mask) -> final layer norm -> the last position -> `longtext_head`.

use std::collections::HashMap;
use std::sync::Mutex;

use serde_json::Value;
use velox_core::backend::{Backend, Copy2dShape, Fence, FullAttnShape, ProbePoolShape, GeluKind, VitLayer, VitShape, WeightView};
use velox_core::format::bf16_to_f32;
use velox_core::{Error, Result};
use velox_weights::Artifact;

use crate::parking::Parking;
use crate::qwen3_5::{vision_alloc_over as alloc_over, Loader, WDesc};

#[derive(Clone, Debug, PartialEq)]
pub struct ClipConfig {
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub vision_layers: usize,
    pub text_layers: usize,
    pub patch: usize,
    /// Side of the square position table.
    pub pos_side: usize,
    pub vision_eps: f32,
    pub text_eps: f32,
    pub vocab: usize,
    /// Text positions (ids are padded to this many).
    pub text_len: usize,
    /// Leading positions taken from `position_embedding_ori`.
    pub keep_len: usize,
}

impl ClipConfig {
    pub fn from_json(v: &Value) -> Result<Self> {
        let (vc, tc) = (&v["vision_config"], &v["text_config"]);
        let f = |c: &Value, k: &str| {
            c.get(k)
                .and_then(Value::as_u64)
                .filter(|&x| x > 0)
                .map(|x| x as usize)
                .ok_or_else(|| Error::Config(format!("fgclip2 config: '{k}' must be a positive integer")))
        };
        let eps = |c: &Value| c["layer_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
        let positions = f(vc, "num_patches")?;
        let pos_side = (positions as f64).sqrt().round() as usize;
        let cfg = ClipConfig {
            hidden: f(vc, "hidden_size")?,
            heads: f(vc, "num_attention_heads")?,
            intermediate: f(vc, "intermediate_size")?,
            vision_layers: f(vc, "num_hidden_layers")?,
            text_layers: f(tc, "num_hidden_layers")?,
            patch: f(vc, "patch_size")?,
            pos_side,
            vision_eps: eps(vc),
            text_eps: eps(tc),
            vocab: f(tc, "vocab_size")?,
            text_len: f(tc, "longtext_len")?,
            keep_len: f(tc, "keep_len")?,
        };
        let same_text = f(tc, "hidden_size")? == cfg.hidden
            && f(tc, "num_attention_heads")? == cfg.heads
            && f(tc, "intermediate_size")? == cfg.intermediate;
        if pos_side * pos_side != positions || cfg.hidden % cfg.heads != 0 || !same_text {
            return Err(Error::Unsupported(format!("fgclip2 geometry {cfg:?}")));
        }
        Ok(cfg)
    }

    /// Features per patch: 3 channels x patch x patch.
    pub fn patch_features(&self) -> usize {
        3 * self.patch * self.patch
    }
}

/// The target size `(height, width)` of an image for at most `max_patches` patches: SigLIP 2's
/// `get_image_size_for_max_num_patches` (the largest scale, by bisection to 1e-5, whose
/// patch-rounded size fits).
pub fn target_size(h: usize, w: usize, patch: usize, max_patches: usize) -> (usize, usize) {
    let scaled = |scale: f64, size: usize| {
        let s = (size as f64 * scale / patch as f64).ceil() * patch as f64;
        (s as usize).max(patch)
    };
    let (mut lo, mut hi) = (1e-5 / 10.0, 100.0f64);
    while hi - lo >= 1e-5 {
        let mid = (lo + hi) / 2.0;
        let (th, tw) = (scaled(mid, h), scaled(mid, w));
        if (th / patch) * (tw / patch) <= max_patches {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (scaled(lo, h), scaled(lo, w))
}

/// Per output index: (first input index, normalized weights) of PyTorch's antialiased bilinear
/// interpolation (`_upsample_bilinear2d_aa`, align_corners=False): a triangle filter widened by
/// the scale when shrinking.
fn aa_weights(input: usize, output: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = input as f64 / output as f64;
    let support = if scale >= 1.0 { scale } else { 1.0 };
    let inv = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    (0..output)
        .map(|i| {
            let center = scale * (i as f64 + 0.5);
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(input as i64) as usize;
            let mut w: Vec<f64> = (xmin..xmax)
                .map(|j| {
                    let x = ((j as f64 - center + 0.5) * inv).abs();
                    if x < 1.0 {
                        1.0 - x
                    } else {
                        0.0
                    }
                })
                .collect();
            let total: f64 = w.iter().sum();
            if total > 0.0 {
                w.iter_mut().for_each(|v| *v /= total);
            }
            (xmin, w.into_iter().map(|v| v as f32).collect())
        })
        .collect()
}

/// Resizes `[in_h, in_w, c]` (channels last) to `[out_h, out_w, c]` with [`aa_weights`],
/// horizontal pass first, in f32.
pub fn aa_resize(src: &[f32], in_h: usize, in_w: usize, c: usize, out_h: usize, out_w: usize) -> Vec<f32> {
    let wx = aa_weights(in_w, out_w);
    let mut tmp = vec![0f32; in_h * out_w * c];
    for y in 0..in_h {
        for (x, (x0, ws)) in wx.iter().enumerate() {
            let dst = &mut tmp[(y * out_w + x) * c..][..c];
            for (j, &wt) in ws.iter().enumerate() {
                let s = &src[(y * in_w + x0 + j) * c..][..c];
                dst.iter_mut().zip(s).for_each(|(d, &v)| *d += wt * v);
            }
        }
    }
    let wy = aa_weights(in_h, out_h);
    let mut out = vec![0f32; out_h * out_w * c];
    for (y, (y0, ws)) in wy.iter().enumerate() {
        for x in 0..out_w {
            let dst = &mut out[(y * out_w + x) * c..][..c];
            for (j, &wt) in ws.iter().enumerate() {
                let s = &tmp[((y0 + j) * out_w + x) * c..][..c];
                dst.iter_mut().zip(s).for_each(|(d, &v)| *d += wt * v);
            }
        }
    }
    out
}

/// An image as the vision tower takes it: uint8 pixels in patch order, normalized on the device.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipPatches {
    /// `[gh * gw, 3 * patch * patch]` pixel values.
    pub data: Vec<u8>,
    pub gh: usize,
    pub gw: usize,
}

/// Pixel value -> model input: `(v * (1/255) - 0.5) / 0.5`, as the processor computes it in f32.
pub fn pixel_table() -> Vec<f32> {
    (0..=255u32)
        .map(|v| (v as f32 * 0.003_921_568_627_450_98_f32 - 0.5) / 0.5)
        .collect()
}

/// SigLIP 2 preprocessing of an RGB8 image: resize to [`target_size`] (antialiased bilinear,
/// rounded back to uint8, as the fast processor does on uint8 input), rescale by 1/255, normalize
/// with mean 0.5 and std 0.5, and cut into patches.
pub fn preprocess(rgb: &[u8], w: usize, h: usize, patch: usize, max_patches: usize) -> Result<ClipPatches> {
    if w == 0 || h == 0 || rgb.len() != w * h * 3 || max_patches == 0 {
        return Err(Error::Shape(format!("image {w}x{h} with {} bytes", rgb.len())));
    }
    let (th, tw) = target_size(h, w, patch, max_patches);
    let resized;
    let img: &[u8] = if (th, tw) == (h, w) {
        rgb
    } else {
        let f: Vec<f32> = rgb.iter().map(|&v| f32::from(v)).collect();
        resized = aa_resize(&f, h, w, 3, th, tw)
            .into_iter()
            .map(|v| v.round_ties_even().clamp(0.0, 255.0) as u8)
            .collect::<Vec<u8>>();
        &resized
    };
    let (gh, gw) = (th / patch, tw / patch);
    let mut data = Vec::with_capacity(gh * gw * 3 * patch * patch);
    for py in 0..gh {
        for px in 0..gw {
            for y in 0..patch {
                let row = ((py * patch + y) * tw + px * patch) * 3;
                data.extend_from_slice(&img[row..row + patch * 3]);
            }
        }
    }
    Ok(ClipPatches { data, gh, gw })
}

struct ClipLayer {
    norm1: (usize, usize),
    q: WDesc,
    k: WDesc,
    v: WDesc,
    q_bias: usize,
    k_bias: usize,
    v_bias: usize,
    out: (WDesc, usize),
    norm2: (usize, usize),
    fc1: (WDesc, usize),
    fc2: (WDesc, usize),
}

/// Rows of patches one vision batch carries at most (`VELOX_CLIP_ROWS`, default 8192): its
/// activations live in the chat model's workspace between forward calls.
fn batch_rows() -> usize {
    std::env::var("VELOX_CLIP_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 256)
        .unwrap_or(8192)
}

/// Images one vision batch pools at most.
const MAX_SEQS: usize = 512;

struct ClipWs<B: Backend> {
    /// Rows the buffers hold.
    rows: usize,
    /// A batch's pixels, `[rows, patch_features]` bytes, and as model input (f32).
    pixels: B::Buffer,
    /// Pinned system memory the pixels are packed into and copied from (empty: the backend has
    /// none; they go through `write_at`). Two, alternating: the host packs the next batch into
    /// one while the device runs the batch copied from the other.
    staging: Vec<B::Buffer>,
    /// The encoded images of a call, `[images, hidden]`, downloaded once at its end (own
    /// memory, grown to the largest call).
    feats: Option<B::Buffer>,
    input: B::Buffer,
    x: B::Buffer,
    scratch: Vec<B::Buffer>,
    /// Post layer norm, the pooling head's keys and values: `[rows, hidden]`.
    hn: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    /// Pooling head, `[MAX_SEQS, hidden]` (`f`: `[MAX_SEQS, intermediate]`).
    pooled: B::Buffer,
    po: B::Buffer,
    pn: B::Buffer,
    pf: B::Buffer,
    p2: B::Buffer,
    /// Physical memory beyond the shared chunks; declared last so the buffers drop first.
    _own: Vec<B::Chunk>,
}

pub struct FgClip2<B: Backend> {
    pub cfg: ClipConfig,
    parents: Vec<B::Buffer>,
    parking: Parking<B>,
    params: Vec<B::Buffer>,
    patch: (WDesc, usize),
    /// `[pos_side * pos_side, hidden]`, resized on the host per grid.
    pos_table: Vec<f32>,
    vision: Vec<ClipLayer>,
    post_norm: (usize, usize),
    /// The probe's projected query, `[hidden]`.
    head_q: B::Buffer,
    /// The probe folded through the key projection, per head: `u[h] = Wk[h]^T q[h] / sqrt(d)`,
    /// `[heads, hidden]` (see [`Backend::probe_pool`]).
    head_u: B::Buffer,
    /// [`pixel_table`] on the device.
    pixel_lut: B::Buffer,
    head_k: (WDesc, usize),
    head_v: (WDesc, usize),
    head_out: (WDesc, usize),
    head_norm: (usize, usize),
    head_fc1: (WDesc, usize),
    head_fc2: (WDesc, usize),
    text: Vec<ClipLayer>,
    /// BF16 `[vocab, hidden]`, in system RAM.
    token_embedding: Vec<u8>,
    pos_ori: Vec<f32>,
    pos_res: Vec<f32>,
    final_norm: (usize, usize),
    longtext: (WDesc, usize),
    /// `exp(logit_scale)`.
    pub logit_scale: f32,
    pub logit_bias: f32,
    /// Device bytes of the weights.
    pub bytes: u64,
    ws: Mutex<Option<ClipWs<B>>>,
    /// Resized position embeddings per grid `(gh, gw)`: `[gh * gw * hidden]` on the device.
    pos: Mutex<HashMap<(usize, usize), B::Buffer>>,
}

impl<B: Backend> FgClip2<B> {
    /// Whether the weight matrices wait in system RAM.
    pub fn is_parked(&self) -> bool {
        !self.parking.is_empty()
    }

    /// Device memory [`Self::unpark`] will take.
    pub fn parked_bytes(&self) -> u64 {
        self.parking.bytes()
    }

    /// Moves the weight matrices to pinned system RAM; returns the device bytes freed. The model
    /// still runs, reading them over PCIe.
    pub fn park(&mut self, b: &B) -> Result<u64> {
        let freed = self.parking.park(b, &mut self.parents)?;
        b.release_unused_memory()?;
        Ok(freed)
    }

    /// Brings them back to device memory; returns the bytes allocated.
    pub fn unpark(&mut self, b: &B) -> Result<u64> {
        self.parking.unpark(b, &mut self.parents)
    }

    pub fn load(b: &B, art: &Artifact) -> Result<Self> {
        b.in_weight_memory(|| Self::load_inner(b, art))
    }

    fn load_inner(b: &B, art: &Artifact) -> Result<Self> {
        let comp = art
            .components()
            .get("fgclip2")
            .ok_or_else(|| Error::Unsupported("artifact has no fgclip2 component".into()))?;
        let cfg = ClipConfig::from_json(&comp["config"])?;
        let (h, inter) = (cfg.hidden, cfg.intermediate);
        let mut l = Loader::new(b, art);
        let lin = |l: &mut Loader<'_, B>, w: &str, rows: usize| -> Result<(WDesc, usize)> {
            let d = l.matrix(w)?;
            if d.rows != rows {
                return Err(Error::Config(format!("{w}: {} rows, expected {rows}", d.rows)));
            }
            Ok((d, l.param(&format!("{w}_bias"), rows)?))
        };
        let layers = |l: &mut Loader<'_, B>, tower: &str, n: usize| -> Result<Vec<ClipLayer>> {
            (0..n)
                .map(|i| {
                    let p = |s: &str| format!("{tower}/layers/{i}/{s}");
                    let norm = |l: &mut Loader<'_, B>, s: &str| -> Result<(usize, usize)> {
                        Ok((l.param(&p(&format!("{s}_weight")), h)?, l.param(&p(&format!("{s}_bias")), h)?))
                    };
                    let (q, k, v) = (l.matrix(&p("attention/query"))?, l.matrix(&p("attention/key"))?, l.matrix(&p("attention/value"))?);
                    Ok(ClipLayer {
                        norm1: norm(l, "norm1")?,
                        q,
                        k,
                        v,
                        q_bias: l.param(&p("attention/query_bias"), h)?,
                        k_bias: l.param(&p("attention/key_bias"), h)?,
                        v_bias: l.param(&p("attention/value_bias"), h)?,
                        out: lin(l, &p("attention/output"), h)?,
                        norm2: norm(l, "norm2")?,
                        fc1: lin(l, &p("mlp/fc1"), inter)?,
                        fc2: lin(l, &p("mlp/fc2"), h)?,
                    })
                })
                .collect()
        };
        let patch = lin(&mut l, "vision/patch_embedding", h)?;
        let pos_table = l.host_param("vision/position_embedding", cfg.pos_side * cfg.pos_side * h)?;
        let vision = layers(&mut l, "vision", cfg.vision_layers)?;
        let post_norm = (l.param("vision/post_norm_weight", h)?, l.param("vision/post_norm_bias", h)?);
        // The probe's query is the same for every image: q = probe . Wq^T + bq, once.
        let probe = l.host_param("vision/head/probe", h)?;
        let wq = l.host_param("vision/head/query", h * h)?;
        let bq = l.host_param("vision/head/query_bias", h)?;
        let q: Vec<f32> = (0..h)
            .map(|r| {
                let dot: f64 = wq[r * h..(r + 1) * h]
                    .iter()
                    .zip(&probe)
                    .map(|(&w, &x)| f64::from(w) * f64::from(x))
                    .sum();
                (dot + f64::from(bq[r])) as f32
            })
            .collect();
        let head_q = b.upload(&q)?;
        // Scores q[h] . (Wk x + bk)[h] / sqrt(d) = u[h] . x + const (dropped by the softmax).
        let wk = l.host_param("vision/head/key", h * h)?;
        let d = h / cfg.heads;
        let inv = 1.0 / (d as f64).sqrt();
        let mut u = vec![0f32; cfg.heads * h];
        for hh in 0..cfg.heads {
            for (c, uc) in u[hh * h..(hh + 1) * h].iter_mut().enumerate() {
                let dot: f64 = (hh * d..(hh + 1) * d)
                    .map(|r| f64::from(q[r]) * f64::from(wk[r * h + c]))
                    .sum();
                *uc = (dot * inv) as f32;
            }
        }
        let head_u = b.upload(&u)?;
        let pixel_lut = b.upload(&pixel_table())?;
        let head_k = lin(&mut l, "vision/head/key", h)?;
        let head_v = lin(&mut l, "vision/head/value", h)?;
        let head_out = lin(&mut l, "vision/head/output", h)?;
        let head_norm = (l.param("vision/head/norm_weight", h)?, l.param("vision/head/norm_bias", h)?);
        let head_fc1 = lin(&mut l, "vision/head/fc1", inter)?;
        let head_fc2 = lin(&mut l, "vision/head/fc2", h)?;

        // Text: the token embedding stays in system RAM (BF16 as stored); only the rows of a
        // request's ids are read.
        let (id, range) = l.binding("text/token_embedding")?;
        if range.is_some() {
            return Err(Error::Unsupported("text/token_embedding must be a whole object".into()));
        }
        let token_embedding = art.read_object(&id).map_err(|e| Error::Config(e.to_string()))?;
        if token_embedding.len() != cfg.vocab * h * 2 {
            return Err(Error::Config(format!(
                "text/token_embedding: {} bytes, expected BF16 [{}, {h}]",
                token_embedding.len(),
                cfg.vocab
            )));
        }
        let pos_ori = l.host_param("text/position_embedding_ori", cfg.text_len * h)?;
        let pos_res = l.host_param("text/position_embedding_res", cfg.text_len * h)?;
        let text = layers(&mut l, "text", cfg.text_layers)?;
        let final_norm = (l.param("text/final_norm_weight", h)?, l.param("text/final_norm_bias", h)?);
        let longtext = lin(&mut l, "text/longtext_head", h)?;
        let logit_scale = l.host_param("logit_scale", 1)?[0].exp();
        let logit_bias = l.host_param("logit_bias", 1)?[0];
        let (parents, params, bytes) = l.finish();
        Ok(FgClip2 {
            cfg,
            parents,
            parking: Parking::new(),
            params,
            patch,
            pos_table,
            vision,
            post_norm,
            head_q,
            head_u,
            pixel_lut,
            head_k,
            head_v,
            head_out,
            head_norm,
            head_fc1,
            head_fc2,
            text,
            token_embedding,
            pos_ori,
            pos_res,
            final_norm,
            longtext,
            logit_scale,
            logit_bias,
            bytes: bytes + 4 * h as u64,
            ws: Mutex::new(None),
            pos: Mutex::new(HashMap::new()),
        })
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

    /// The pooling head's attention over the batch's `count` images (`n` rows of `ws.hn`) into
    /// `ws.pooled`: probe pooling of the normed rows, then the value projection of each head's
    /// pooled row, keeping that head's block (exact rewrite; see [`Backend::probe_pool`]). Where
    /// the backend has no probe_pool (or this count would not fit `k`), the projections of
    /// every row and attention pooling.
    fn pool(&self, b: &B, ws: &mut ClipWs<B>, n: usize, count: usize) -> Result<()> {
        let c = &self.cfg;
        let (h, heads) = (c.hidden, c.heads);
        let d = h / heads;
        if count * heads <= ws.rows {
            let shape = ProbePoolShape { tokens: n, heads, width: h };
            match b.probe_pool(&self.head_u, &ws.hn, &mut ws.k, shape, count) {
                Ok(()) => {
                    // v[i * heads + g] = Wv z[i][g]; head g's block of it is pooled[i][g].
                    b.linear(&ws.k, &self.view(&self.head_v.0), &mut ws.v, count * heads)?;
                    for g in 0..heads {
                        b.copy2d(
                            &ws.v,
                            &mut ws.pooled,
                            Copy2dShape {
                                rows: count,
                                cols: d,
                                src_offset: g * h + g * d,
                                src_stride: heads * h,
                                dst_offset: g * d,
                                dst_stride: h,
                            },
                        )?;
                    }
                    // The weights sum to 1, so the value bias passes through as is.
                    return b.add_bias(&mut ws.pooled, &self.params[self.head_v.1], count, h);
                }
                Err(Error::Unsupported(_)) => {}
                Err(e) => return Err(e),
            }
        }
        self.linear_bias(b, &ws.hn, &self.head_k, &mut ws.k, n)?;
        self.linear_bias(b, &ws.hn, &self.head_v, &mut ws.v, n)?;
        let shape = FullAttnShape {
            tokens: n,
            heads,
            head_dim: d,
        };
        b.attention_pool(&self.head_q, &ws.k, &ws.v, &mut ws.pooled, shape, count)
    }

    fn linear_bias(&self, b: &B, x: &B::Buffer, w: &(WDesc, usize), y: &mut B::Buffer, m: usize) -> Result<()> {
        b.linear(x, &self.view(&w.0), y, m)?;
        b.add_bias(y, &self.params[w.1], m, w.0.rows)
    }

    fn vit_layers<'s>(&'s self, layers: &'s [ClipLayer]) -> Vec<VitLayer<'s, B::Buffer>> {
        let p = |i: usize| &self.params[i];
        layers
            .iter()
            .map(|l| VitLayer {
                norm1: (p(l.norm1.0), p(l.norm1.1)),
                q: self.view(&l.q),
                k: self.view(&l.k),
                v: self.view(&l.v),
                q_bias: p(l.q_bias),
                k_bias: p(l.k_bias),
                v_bias: p(l.v_bias),
                out: self.view(&l.out.0),
                out_bias: p(l.out.1),
                norm2: (p(l.norm2.0), p(l.norm2.1)),
                fc1: self.view(&l.fc1.0),
                fc1_bias: p(l.fc1.1),
                fc2: self.view(&l.fc2.0),
                fc2_bias: p(l.fc2.1),
            })
            .collect()
    }

    fn shape(&self, tokens: usize, seqs: usize, eps: f32) -> VitShape {
        VitShape {
            tokens,
            seqs,
            hidden: self.cfg.hidden,
            heads: self.cfg.heads,
            intermediate: self.cfg.intermediate,
            eps,
            gelu: GeluKind::Tanh,
            rope: false,
        }
    }

    /// Allocates the activation buffers (once; the first call sizes them), mapped over `shared`
    /// (the chat model's workspace chunks, see [`crate::qwen3_5::Workspace::scratch_chunks`]):
    /// encodes run between its forward calls, so up to that size they take no memory of their own.
    pub fn reserve(&self, b: &B, shared: &[B::Chunk]) -> Result<()> {
        let mut guard = self
            .ws
            .lock()
            .map_err(|_| Error::Backend("fgclip2 workspace poisoned".into()))?;
        if guard.is_some() {
            return Ok(());
        }
        let (h, inter) = (self.cfg.hidden, self.cfg.intermediate);
        let rows = batch_rows().max(self.cfg.text_len);
        let scratch_lens = b.vit_scratch(self.shape(rows, 1, self.cfg.vision_eps));
        let feat = self.cfg.patch_features();
        let mut lens = vec![(rows * feat).div_ceil(4), rows * feat];
        lens.extend([rows * h, rows * h, rows * h, rows * h]);
        lens.extend([MAX_SEQS * h, MAX_SEQS * h, MAX_SEQS * h, MAX_SEQS * inter, MAX_SEQS * h]);
        lens.extend(&scratch_lens);
        let (mut bufs, own) = alloc_over(b, &lens, shared)?;
        let scratch = bufs.split_off(11);
        let [pixels, input, x, hn, k, v, pooled, po, pn, pf, p2]: [B::Buffer; 11] =
            bufs.try_into().ok().expect("eleven buffers");
        let staging: Vec<B::Buffer> = (0..2)
            .map_while(|_| {
                b.alloc_host((rows * feat).div_ceil(4))
                    .ok()
                    .filter(|s| b.host_bytes(s).is_some())
            })
            .collect();
        *guard = Some(ClipWs {
            rows,
            pixels,
            staging,
            feats: None,
            input,
            x,
            scratch,
            hn,
            k,
            v,
            pooled,
            po,
            pn,
            pf,
            p2,
            _own: own,
        });
        Ok(())
    }

    /// The resized position embeddings of grid `(gh, gw)` on the device (cached per grid).
    fn grid_pos(&self, b: &B, gh: usize, gw: usize) -> Result<()> {
        let mut cache = self
            .pos
            .lock()
            .map_err(|_| Error::Backend("fgclip2 position cache poisoned".into()))?;
        if !cache.contains_key(&(gh, gw)) {
            let s = self.cfg.pos_side;
            let rows = if (gh, gw) == (s, s) {
                self.pos_table.clone()
            } else {
                aa_resize(&self.pos_table, s, s, self.cfg.hidden, gh, gw)
            };
            if cache.len() >= 64 {
                cache.clear();
            }
            cache.insert((gh, gw), b.upload(&rows)?);
        }
        Ok(())
    }

    /// Unit image embeddings, one per image, in order. Images of one grid run together in
    /// batches of at most [`batch_rows`] patches; call [`Self::reserve`] first (or the buffers
    /// get memory of their own).
    pub fn encode_images(&self, b: &B, images: &[&ClipPatches]) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let (h, inter, feat) = (c.hidden, c.intermediate, c.patch_features());
        for im in images {
            if im.gh == 0 || im.gw == 0 || im.data.len() != im.gh * im.gw * feat {
                return Err(Error::Shape(format!(
                    "fgclip2 image: grid {}x{}, {} features",
                    im.gh,
                    im.gw,
                    im.data.len()
                )));
            }
        }
        self.reserve(b, &[])?;
        let mut guard = self
            .ws
            .lock()
            .map_err(|_| Error::Backend("fgclip2 workspace poisoned".into()))?;
        let ws = guard.as_mut().expect("reserved above");
        // Group by grid, keeping each image's index.
        let mut groups: Vec<((usize, usize), Vec<usize>)> = Vec::new();
        for (i, im) in images.iter().enumerate() {
            match groups.iter_mut().find(|g| g.0 == (im.gh, im.gw)) {
                Some(g) => g.1.push(i),
                None => groups.push(((im.gh, im.gw), vec![i])),
            }
        }
        let vlayers = self.vit_layers(&self.vision);
        let need = images.len() * h;
        if ws.feats.as_ref().is_none_or(|f| b.len(f) < need) {
            ws.feats = None;
            ws.feats = Some(b.alloc(need)?);
        }
        // Per staging buffer: `None` unused this call, else the point after the device's copy out
        // of it (`Some(None)`: the backend has no fences, so synchronize instead).
        let mut copied: [Option<Option<Fence>>; 2] = [None, None];
        let mut batch = 0usize;
        // Image index of each row of `feats`, in the order the batches ran.
        let mut order: Vec<usize> = Vec::with_capacity(images.len());
        // VELOX_DEBUG_CLIP: per-stage times (synchronizing between stages, so slower overall).
        let dbg = std::env::var_os("VELOX_DEBUG_CLIP").is_some();
        let mut stages = [0f64; 5];
        let mut lap = |b: &B, i: usize, t: &mut std::time::Instant| -> Result<()> {
            if dbg {
                b.synchronize()?;
                stages[i] += t.elapsed().as_secs_f64() * 1e3;
                *t = std::time::Instant::now();
            }
            Ok(())
        };
        for ((gh, gw), idx) in groups {
            let len = gh * gw;
            if len > ws.rows {
                return Err(Error::Unsupported(format!(
                    "fgclip2: an image of {len} patches exceeds the batch of {} (VELOX_CLIP_ROWS)",
                    ws.rows
                )));
            }
            self.grid_pos(b, gh, gw)?;
            // The head's pooled rows ([count * heads, hidden]) live in `k` / `v` ([rows, hidden]).
            let per = (ws.rows / len).min(MAX_SEQS).min(ws.rows / c.heads).max(1);
            for chunk in idx.chunks(per) {
                let (count, n) = (chunk.len(), chunk.len() * len);
                let mut t = std::time::Instant::now();
                // The pixels as bytes, packed straight into pinned memory and copied from there
                // (or packed into words and written, without it).
                let words = (n * feat).div_ceil(4);
                // On several threads: one thread copies ~6 GB/s, a 16k-patch batch is 12 MB.
                let pack = |bytes: &mut [u8]| {
                    let each = len * feat;
                    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
                    let per = chunk.len().div_ceil(threads).max(1);
                    std::thread::scope(|sc| {
                        for (dst, ids) in bytes[..chunk.len() * each].chunks_mut(per * each).zip(chunk.chunks(per)) {
                            sc.spawn(move || {
                                for (d, &i) in dst.chunks_mut(each).zip(ids) {
                                    d.copy_from_slice(&images[i].data);
                                }
                            });
                        }
                    });
                };
                match ws.staging.len() {
                    0 => {
                        let mut w = vec![0f32; words];
                        // SAFETY: `w` holds at least n * feat bytes; any bit pattern is an f32.
                        pack(unsafe {
                            std::slice::from_raw_parts_mut(w.as_mut_ptr().cast::<u8>(), words * 4)
                        });
                        b.write_at(&mut ws.pixels, 0, &w)?;
                    }
                    stagings => {
                        let slot = batch % stagings;
                        // The device may still be copying the batch before last out of this one.
                        match copied[slot].take() {
                            Some(Some(f)) => f.wait()?,
                            Some(None) => b.synchronize()?,
                            None => {}
                        }
                        pack(b.host_bytes_mut(&mut ws.staging[slot]).expect("pinned staging"));
                        b.copy(&ws.staging[slot], 0, &mut ws.pixels, 0, words)?;
                        copied[slot] = Some(b.fence()?);
                    }
                }
                batch += 1;
                lap(b, 0, &mut t)?;
                b.lookup_u8(&ws.pixels, &self.pixel_lut, &mut ws.input, n * feat)?;
                self.linear_bias(b, &ws.input, &self.patch, &mut ws.x, n)?;
                {
                    let cache = self.pos.lock().map_err(|_| Error::Backend("fgclip2 position cache poisoned".into()))?;
                    // The grid's positions broadcast over the batch's images.
                    b.add_bias(&mut ws.x, &cache[&(gh, gw)], count, len * h)?;
                }
                lap(b, 1, &mut t)?;
                b.vit_layers(&mut ws.x, &vlayers, self.shape(n, count, c.vision_eps), &mut ws.scratch)?;
                lap(b, 2, &mut t)?;
                // Post layer norm, then the pooling head.
                let pn = &self.params;
                b.layer_norm(&ws.x, &pn[self.post_norm.0], &pn[self.post_norm.1], &mut ws.hn, n, h, c.vision_eps)?;
                self.pool(b, ws, n, count)?;
                self.linear_bias(b, &ws.pooled, &self.head_out, &mut ws.po, count)?;
                b.layer_norm(&ws.po, &pn[self.head_norm.0], &pn[self.head_norm.1], &mut ws.pn, count, h, c.vision_eps)?;
                b.linear(&ws.pn, &self.view(&self.head_fc1.0), &mut ws.pf, count)?;
                b.add_bias_gelu(&mut ws.pf, &pn[self.head_fc1.1], count, inter, GeluKind::Tanh)?;
                self.linear_bias(b, &ws.pf, &self.head_fc2, &mut ws.p2, count)?;
                b.add(&mut ws.p2, &ws.po, count * h)?;
                lap(b, 3, &mut t)?;
                // Kept on the device: no wait here, so the host packs the next batch meanwhile.
                let feats = ws.feats.as_mut().expect("allocated above");
                b.copy(&ws.p2, 0, feats, order.len() * h, count * h)?;
                order.extend_from_slice(chunk);
            }
        }
        let mut t = std::time::Instant::now();
        let mut host = vec![0f32; order.len() * h];
        b.download(ws.feats.as_ref().expect("allocated above"), &mut host)?;
        lap(b, 4, &mut t)?;
        let mut out = vec![Vec::new(); images.len()];
        for (j, &i) in order.iter().enumerate() {
            out[i] = unit(&host[j * h..(j + 1) * h]);
        }
        if dbg {
            eprintln!(
                "[clip] {} images: pack+upload {:.1} embed {:.1} layers {:.1} head {:.1} download {:.1} ms",
                images.len(),
                stages[0],
                stages[1],
                stages[2],
                stages[3],
                stages[4]
            );
        }
        Ok(out)
    }

    /// The unit text embedding of `ids` (exactly `cfg.text_len` of them; see
    /// `velox_frontend::clip::ClipTokenizer`).
    pub fn encode_text(&self, b: &B, ids: &[u32]) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (h, n) = (c.hidden, c.text_len);
        if ids.len() != n {
            return Err(Error::Shape(format!("fgclip2 text: {} ids, expected {n}", ids.len())));
        }
        let mut x = vec![0f32; n * h];
        for (t, &id) in ids.iter().enumerate() {
            let id = id as usize;
            if id >= c.vocab {
                return Err(Error::Shape(format!("fgclip2 text: id {id} past the vocabulary")));
            }
            let pos = if t < c.keep_len { &self.pos_ori } else { &self.pos_res };
            let emb = &self.token_embedding[id * h * 2..(id + 1) * h * 2];
            for (j, o) in x[t * h..(t + 1) * h].iter_mut().enumerate() {
                *o = bf16_to_f32(u16::from_le_bytes([emb[2 * j], emb[2 * j + 1]])) + pos[t * h + j];
            }
        }
        self.reserve(b, &[])?;
        let mut guard = self
            .ws
            .lock()
            .map_err(|_| Error::Backend("fgclip2 workspace poisoned".into()))?;
        let ws = guard.as_mut().expect("reserved above");
        b.write_at(&mut ws.x, 0, &x)?;
        let tlayers = self.vit_layers(&self.text);
        b.vit_layers(&mut ws.x, &tlayers, self.shape(n, 1, c.text_eps), &mut ws.scratch)?;
        let pn = &self.params;
        b.layer_norm(&ws.x, &pn[self.final_norm.0], &pn[self.final_norm.1], &mut ws.hn, n, h, c.text_eps)?;
        // The head over every position is cheap (one small GEMM); the last row is the embedding.
        self.linear_bias(b, &ws.hn, &self.longtext, &mut ws.k, n)?;
        // Only the request's rows (the buffer holds a whole image batch).
        let mut host = vec![0f32; n * h];
        b.download(&ws.k, &mut host)?;
        Ok(unit(&host[(n - 1) * h..n * h]))
    }

    /// The relevance logit of unit embeddings `image` and `text`: `cos * exp(scale) + bias`
    /// (its sigmoid is the model's probability).
    pub fn logit(&self, image: &[f32], text: &[f32]) -> f32 {
        let cos: f32 = image.iter().zip(text).map(|(a, b)| a * b).sum();
        cos * self.logit_scale + self.logit_bias
    }
}

fn unit(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt() as f32;
    v.iter().map(|x| if norm > 0.0 { x / norm } else { 0.0 }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_size_matches_siglip2() {
        // From the transformers processor (patch 16).
        assert_eq!(target_size(256, 256, 16, 256), (256, 256));
        assert_eq!(target_size(512, 512, 16, 256), (256, 256));
        assert_eq!(target_size(200, 320, 16, 256), (192, 320));
        assert_eq!(target_size(200, 320, 16, 1024), (400, 640));
        assert_eq!(target_size(360, 640, 16, 256), (192, 336));
        assert_eq!(target_size(360, 640, 16, 1024), (384, 672));
    }

    #[test]
    fn aa_weights_are_identity_at_the_same_size_and_average_when_halving() {
        for (i, (x0, w)) in aa_weights(5, 5).iter().enumerate() {
            // The window reaches the next pixel, at weight zero.
            assert_eq!(*x0, i);
            assert_eq!(w[0], 1.0);
            assert!(w[1..].iter().all(|&v| v == 0.0));
        }
        // Halving: a triangle of width 2 over input pixels 2i-1 .. 2i+2 (clipped at the edge).
        let w = aa_weights(4, 2);
        assert_eq!(w[0].0, 0);
        let s: f32 = w[1].1.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
    }
}
