//! FlexGlue (`cvg/FlexGlue`): dense image matching for before / after photos. Loaded from the
//! `flexglue` component `velox import-flexglue` writes.
//!
//! Each image is squashed to 512 x 512 (bilinear, no antialiasing, as the reference descriptor
//! does by default) and described by a ConvNeXt (DINOv3) and a neck: `[64 * 64, 256]` features.
//! A pair's features then go through self and cross attention layers, and the head reads, for
//! every cell of either image, the matching point in the other one with a confidence
//! ([`Grids`]). [`FlexGlue::matches`] gates those (confidence, cycle error) and draws a
//! spatially balanced subset, in pixels of the original images. The geometric check (how many
//! matches agree on one epipolar geometry) is the caller's.
//!
//! Feature maps are rows of channels, so convolutions are window rows
//! ([`FlexOp::Unfold`]) times a matrix.

use std::sync::Mutex;

use velox_core::backend::{Backend, Copy2dShape, FullAttnShape, GeluKind, WeightView};
use velox_core::flexglue::{FlexOp, LayerNorm};
use velox_core::rng::counter_uniform;
use velox_core::{Error, Result};
use velox_weights::Artifact;

use crate::parking::Parking;
use crate::qwen3_5::{vision_alloc_over as alloc_over, Loader, WDesc};

pub(crate) const DEPTHS: [usize; 4] = [3, 3, 27, 3];
pub(crate) const DIMS: [usize; 4] = [128, 256, 512, 1024];
/// Channels of a matcher token, and its attention heads.
pub(crate) const TOKEN: usize = 512;
pub(crate) const HEADS: usize = 8;
const HEAD_DIM: usize = TOKEN / HEADS;
/// Model input side in pixels, and cells of the feature grid per side.
const SIDE: usize = 512;
const GRID: usize = SIDE / 8;
const CELLS: usize = GRID * GRID;
/// Values of an image's features: `[CELLS, FEATURE]`.
const FEATURE: usize = 256;
const SEARCH: usize = 64;
const OFFSET_BINS: usize = 16;

/// Matches below this confidence, or farther than this many model-input pixels from where they
/// started after going there and back, are dropped.
const MIN_CONFIDENCE: f32 = 0.1;
const MAX_CYCLE_PX: f32 = 3.0;

/// PyTorch's bilinear resize (align_corners=False, no antialiasing) of an RGB8 image to the model
/// input, normalized with ImageNet's mean and deviation: `[SIDE * SIDE, 3]`.
pub fn preprocess(rgb: &[u8], w: usize, h: usize) -> Result<Vec<f32>> {
    if w == 0 || h == 0 || rgb.len() != w * h * 3 {
        return Err(Error::Shape(format!("image {w}x{h} with {} bytes", rgb.len())));
    }
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    let axis = |n: usize| -> Vec<(usize, usize, f32)> {
        (0..SIDE)
            .map(|i| {
                let u = ((i as f32 + 0.5) * (n as f32 / SIDE as f32) - 0.5).max(0.0);
                let a = (u as usize).min(n - 1);
                (a, (a + 1).min(n - 1), u - a as f32)
            })
            .collect()
    };
    let (xs, ys) = (axis(w), axis(h));
    let mut out = Vec::with_capacity(SIDE * SIDE * 3);
    for &(y0, y1, fy) in &ys {
        for &(x0, x1, fx) in &xs {
            for c in 0..3 {
                let at = |y: usize, x: usize| f32::from(rgb[(y * w + x) * 3 + c]);
                let top = at(y0, x0) * (1.0 - fx) + at(y0, x1) * fx;
                let low = at(y1, x0) * (1.0 - fx) + at(y1, x1) * fx;
                out.push(((top * (1.0 - fy) + low * fy) / 255.0 - MEAN[c]) / STD[c]);
            }
        }
    }
    Ok(out)
}

/// A linear layer: its matrix and bias.
struct Lin(WDesc, Option<usize>);
/// A layer norm's weight and bias.
#[derive(Clone, Copy)]
struct Norm(usize, usize);

struct Block {
    dwconv: (usize, usize),
    norm: Norm,
    fc1: Lin,
    fc2: Lin,
    gamma: usize,
}

struct Ffn {
    message_norm: Norm,
    fc1: Lin,
    norm: Norm,
    fc2: Lin,
}

struct Layer {
    /// The query, key and value projections as one matrix, and their biases.
    qkv: WDesc,
    qkv_bias: [usize; 3],
    q_norm: Norm,
    k_norm: Norm,
    out: Lin,
    ffn: Ffn,
    cross_qk: Lin,
    cross_norm: Norm,
    cross_v: Lin,
    cross_out: Lin,
    cross_ffn: Ffn,
}

/// `Linear, LayerNorm, ReLU, Linear`.
struct Mlp(Lin, Norm, Lin);

struct Ws<B: Backend> {
    /// Window rows of a convolution, or a pair's cell-by-cell logits.
    big: B::Buffer,
    /// MLP hidden rows.
    hidden: B::Buffer,
    /// Rows of the current map, and two temporaries of its size.
    x: B::Buffer,
    t: B::Buffer,
    u: B::Buffer,
    /// Backbone stages 0..3 while describing; attention inputs per image while matching.
    s: [B::Buffer; 4],
    /// Matching: `[2 * CELLS, TOKEN]` queries, keys, values.
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    /// The cells' rotary angles, `[2 * CELLS, HEAD_DIM / 2, 2]` (own memory: they persist).
    angles: B::Buffer,
    /// Physical memory beyond the shared chunks; declared last so the buffers drop first.
    _own: Vec<B::Chunk>,
}

pub struct FlexGlue<B: Backend> {
    parents: Vec<B::Buffer>,
    parking: Parking<B>,
    params: Vec<B::Buffer>,
    down: Vec<(Lin, Norm)>,
    stages: Vec<Vec<Block>>,
    stem: (Norm, Lin, Norm),
    fine: Lin,
    coarse: Vec<(Norm, Lin)>,
    mlp: (Norm, Lin, Lin),
    neck_out: (Lin, Norm),
    input_proj: Lin,
    /// `[HEAD_DIM / 2, 2]`: a cell's angles from its `(x, y)`.
    posenc: Vec<f32>,
    layers: Vec<Layer>,
    temperature: f32,
    search: Lin,
    matchability: Lin,
    offset: [Mlp; 3],
    /// Device bytes of the weights.
    pub bytes: u64,
    ws: Mutex<Option<Ws<B>>>,
}

/// An image's features on the host, `[CELLS, FEATURE]`.
pub type Features = Vec<f32>;

/// Per cell of image `i`, row-major: `(x, y, confidence)` of its match in the other image, in
/// `[-1, 1]` of that image.
pub struct Grids(pub [Vec<f32>; 2]);

fn load_lin<B: Backend>(l: &mut Loader<'_, B>, name: &str, bias: bool) -> Result<Lin> {
    let w = l.matrix(name)?;
    let b = if bias { Some(l.param(&format!("{name}_bias"), w.rows)?) } else { None };
    Ok(Lin(w, b))
}

fn load_norm<B: Backend>(l: &mut Loader<'_, B>, name: &str, dim: usize) -> Result<Norm> {
    Ok(Norm(l.param(&format!("{name}_weight"), dim)?, l.param(&format!("{name}_bias"), dim)?))
}

fn load_ffn<B: Backend>(l: &mut Loader<'_, B>, p: &str) -> Result<Ffn> {
    Ok(Ffn {
        message_norm: load_norm(l, &format!("{p}/message_norm"), TOKEN)?,
        fc1: load_lin(l, &format!("{p}/fc1"), true)?,
        norm: load_norm(l, &format!("{p}/ffn_norm"), 2 * TOKEN)?,
        fc2: load_lin(l, &format!("{p}/fc2"), true)?,
    })
}

impl<B: Backend> FlexGlue<B> {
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
            .get("flexglue")
            .ok_or_else(|| Error::Unsupported("artifact has no flexglue component (velox import-flexglue)".into()))?;
        let layers = comp["config"]["layers"].as_u64().unwrap_or(0) as usize;
        if layers == 0 {
            return Err(Error::Config("flexglue config: 'layers' must be a positive integer".into()));
        }
        let mut loader = Loader::new(b, art);
        let l = &mut loader;
        let mut down = Vec::new();
        let mut stages = Vec::new();
        for (s, (&depth, &dim)) in DEPTHS.iter().zip(&DIMS).enumerate() {
            let norm_dim = if s == 0 { dim } else { DIMS[s - 1] };
            down.push((
                load_lin(l, &format!("backbone/down{s}"), true)?,
                load_norm(l, &format!("backbone/down{s}_norm"), norm_dim)?,
            ));
            let mut blocks = Vec::new();
            for i in 0..depth {
                let p = format!("backbone/{s}/{i}");
                blocks.push(Block {
                    dwconv: (l.param(&format!("{p}/dwconv"), 49 * dim)?, l.param(&format!("{p}/dwconv_bias"), dim)?),
                    norm: load_norm(l, &format!("{p}/norm"), dim)?,
                    fc1: load_lin(l, &format!("{p}/fc1"), true)?,
                    fc2: load_lin(l, &format!("{p}/fc2"), true)?,
                    gamma: l.param(&format!("{p}/gamma"), dim)?,
                });
            }
            stages.push(blocks);
        }
        let stem = (
            load_norm(l, "neck/stem_norm1", DIMS[0])?,
            load_lin(l, "neck/stem", true)?,
            load_norm(l, "neck/stem_norm2", TOKEN / 4)?,
        );
        let fine = load_lin(l, "neck/fine", true)?;
        let coarse = (0..3)
            .map(|i| {
                Ok((
                    load_norm(l, &format!("neck/coarse{i}_norm"), DIMS[i + 1])?,
                    load_lin(l, &format!("neck/coarse{i}"), false)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let mlp = (load_norm(l, "neck/mlp_norm", TOKEN)?, load_lin(l, "neck/fc1", true)?, load_lin(l, "neck/fc2", true)?);
        let neck_out = (load_lin(l, "neck/down", true)?, load_norm(l, "neck/out_norm", FEATURE)?);
        let input_proj = load_lin(l, "input_proj", true)?;
        let posenc = l.host_param("posenc", HEAD_DIM)?;
        let layers = (0..layers)
            .map(|i| {
                let (s, c) = (format!("layers/{i}/self"), format!("layers/{i}/cross"));
                let [q, k, v] = ["query", "key", "value"].map(|n| load_lin(l, &format!("{s}/{n}"), true));
                let (q, k, v) = (q?, k?, v?);
                let follows = |a: &WDesc, b: &WDesc| b.parent == a.parent && b.row_begin == a.row_begin + a.rows;
                if !follows(&q.0, &k.0) || !follows(&k.0, &v.0) {
                    return Err(Error::Unsupported(format!("{s}: query, key and value must be consecutive rows of one matrix")));
                }
                Ok(Layer {
                    qkv_bias: [q.1, k.1, v.1].map(|b| b.expect("loaded with a bias")),
                    qkv: WDesc { rows: 3 * TOKEN, ..q.0 },
                    q_norm: load_norm(l, &format!("{s}/query_norm"), HEAD_DIM)?,
                    k_norm: load_norm(l, &format!("{s}/key_norm"), HEAD_DIM)?,
                    out: load_lin(l, &format!("{s}/output"), true)?,
                    ffn: load_ffn(l, &s)?,
                    cross_qk: load_lin(l, &format!("{c}/query"), true)?,
                    cross_norm: load_norm(l, &format!("{c}/query_norm"), HEAD_DIM)?,
                    cross_v: load_lin(l, &format!("{c}/value"), true)?,
                    cross_out: load_lin(l, &format!("{c}/output"), true)?,
                    cross_ffn: load_ffn(l, &c)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let temperature = l.host_param("head/temperature", 1)?[0];
        let search = load_lin(l, "head/search", true)?;
        let matchability = load_lin(l, "head/matchability", true)?;
        let mut mlp3 = |n: &str, dim: usize| -> Result<Mlp> {
            Ok(Mlp(
                load_lin(l, &format!("head/{n}_fc1"), true)?,
                load_norm(l, &format!("head/{n}_norm"), dim)?,
                load_lin(l, &format!("head/{n}_fc2"), true)?,
            ))
        };
        let offset = [mlp3("query", TOKEN / 2)?, mlp3("match", TOKEN / 2)?, mlp3("offset", TOKEN)?];
        let (parents, params, bytes) = loader.finish();
        Ok(FlexGlue {
            parents,
            parking: Parking::new(),
            params,
            down,
            stages,
            stem,
            fine,
            coarse,
            mlp,
            neck_out,
            input_proj,
            posenc,
            layers,
            temperature,
            search,
            matchability,
            offset,
            bytes,
            ws: Mutex::new(None),
        })
    }

    /// Allocates the activation buffers (once), mapped over `shared` (another model's workspace
    /// chunks: calls run between its forward calls) as far as they go.
    pub fn reserve(&self, b: &B, shared: &[B::Chunk]) -> Result<()> {
        let mut guard = self.ws.lock().map_err(|_| Error::Backend("flexglue workspace poisoned".into()))?;
        if guard.is_some() {
            return Ok(());
        }
        let first = 4 * CELLS; // rows of the stride-4 maps
        let pair = 2 * CELLS;
        let map = pair * TOKEN;
        let lens = [
            (first * 9 * DIMS[0]).max(CELLS * CELLS),
            first * 4 * DIMS[0],
            map,
            map,
            map,
            first * DIMS[0],
            CELLS * TOKEN,
            CELLS * TOKEN,
            CELLS * TOKEN,
            map,
            map,
            map,
        ];
        let (bufs, own) = alloc_over(b, &lens, shared)?;
        let [big, hidden, x, t, u, s0, s1, s2, s3, q, k, v]: [B::Buffer; 12] =
            bufs.try_into().ok().expect("twelve buffers");
        // Both images use the same 64 x 64 grid, so the same angles.
        let mut angles = Vec::with_capacity(pair * HEAD_DIM);
        for r in 0..pair {
            let at = |i: usize| (i as f32 + 0.5) / GRID as f32 * 2.0 - 1.0;
            let (px, py) = (at(r % CELLS % GRID), at(r % CELLS / GRID));
            for w in self.posenc.chunks_exact(2) {
                let a = w[0] * px + w[1] * py;
                angles.extend([a.cos(), a.sin()]);
            }
        }
        let angles = b.upload(&angles)?;
        *guard = Some(Ws { big, hidden, x, t, u, s: [s0, s1, s2, s3], q, k, v, angles, _own: own });
        Ok(())
    }

    /// `x` times a matrix, without the layer's bias.
    fn mul(&self, b: &B, x: &B::Buffer, d: &WDesc, y: &mut B::Buffer, m: usize) -> Result<()> {
        let view = WeightView {
            buf: &self.parents[d.parent],
            format: d.format,
            parent_rows: d.n,
            k: d.k,
            row_begin: d.row_begin,
            rows: d.rows,
            act: d.act,
        };
        b.linear(x, &view, y, m)
    }

    fn lin(&self, b: &B, x: &B::Buffer, w: &Lin, y: &mut B::Buffer, m: usize) -> Result<()> {
        self.mul(b, x, &w.0, y, m)?;
        match w.1 {
            Some(_) => b.add_bias(y, self.bias(w), m, w.0.rows),
            None => Ok(()),
        }
    }

    /// The bias of a layer that has one.
    fn bias(&self, w: &Lin) -> &B::Buffer {
        &self.params[w.1.expect("a layer with a bias")]
    }

    fn ln(&self, n: Norm, eps: f32) -> LayerNorm<'_, B::Buffer> {
        LayerNorm { weight: &self.params[n.0], bias: &self.params[n.1], eps }
    }

    fn norm(&self, b: &B, x: &B::Buffer, n: Norm, y: &mut B::Buffer, rows: usize, dim: usize, eps: f32) -> Result<()> {
        b.layer_norm(x, &self.params[n.0], &self.params[n.1], y, rows, dim, eps)
    }

    /// The features of a [`preprocess`]ed image.
    pub fn describe(&self, b: &B, input: &[f32]) -> Result<Features> {
        if input.len() != SIDE * SIDE * 3 {
            return Err(Error::Shape(format!("flexglue: input of {} values", input.len())));
        }
        self.reserve(b, &[])?;
        let mut guard = self.ws.lock().map_err(|_| Error::Backend("flexglue workspace poisoned".into()))?;
        let Ws { big, hidden, x, t, u, s, .. } = guard.as_mut().expect("reserved above");
        b.write_at(t, 0, input)?;
        let mut g = SIDE;
        for (st, blocks) in self.stages.iter().enumerate() {
            let dim = DIMS[st];
            let (conv, norm) = &self.down[st];
            if st == 0 {
                b.flexglue(FlexOp::Unfold { x: t, out: big, h: g, w: g, c: 3, kernel: 4, stride: 4, pad: 0 })?;
                g /= 4;
                self.lin(b, big, conv, t, g * g)?;
                self.norm(b, t, *norm, x, g * g, dim, 1e-6)?;
            } else {
                let prev = DIMS[st - 1];
                self.norm(b, x, *norm, t, g * g, prev, 1e-6)?;
                b.flexglue(FlexOp::Unfold { x: t, out: big, h: g, w: g, c: prev, kernel: 2, stride: 2, pad: 0 })?;
                g /= 2;
                self.lin(b, big, conv, x, g * g)?;
            }
            let rows = g * g;
            for k in blocks {
                let (w, bias) = (&self.params[k.dwconv.0], &self.params[k.dwconv.1]);
                b.flexglue(FlexOp::DwConv7Norm { x, weight: w, bias, norm: self.ln(k.norm, 1e-6), out: u, h: g, w: g, dim })?;
                self.mul(b, u, &k.fc1.0, hidden, rows)?;
                b.add_bias_gelu(hidden, self.bias(&k.fc1), rows, 4 * dim, GeluKind::Erf)?;
                self.mul(b, hidden, &k.fc2.0, t, rows)?;
                b.flexglue(FlexOp::Residual { x, y: t, bias: self.bias(&k.fc2), gamma: Some(&self.params[k.gamma]), rows, dim })?;
            }
            b.copy(x, 0, &mut s[st], 0, rows * dim)?;
        }

        let g = 2 * GRID;
        self.norm(b, &s[0], self.stem.0, t, g * g, DIMS[0], 1e-5)?;
        b.flexglue(FlexOp::Unfold { x: t, out: big, h: g, w: g, c: DIMS[0], kernel: 3, stride: 1, pad: 1 })?;
        self.mul(b, big, &self.stem.1 .0, u, g * g)?;
        b.flexglue(FlexOp::NormAct {
            x: u, bias: self.bias(&self.stem.1), norm: self.ln(self.stem.2, 1e-5), gelu: true, out: t, rows: g * g, dim: TOKEN / 4,
        })?;
        b.flexglue(FlexOp::Unfold { x: t, out: big, h: g, w: g, c: TOKEN / 4, kernel: 2, stride: 2, pad: 0 })?;
        self.lin(b, big, &self.fine, x, CELLS)?;
        for (i, (norm, proj)) in self.coarse.iter().enumerate() {
            let c = GRID >> i;
            self.norm(b, &s[i + 1], *norm, t, c * c, DIMS[i + 1], 1e-5)?;
            self.lin(b, t, proj, u, c * c)?;
            if i == 0 {
                b.add(x, u, CELLS * TOKEN)?;
            } else {
                b.flexglue(FlexOp::UpsampleAdd { x, y: u, h: GRID, w: GRID, ch: c, cw: c, dim: TOKEN })?;
            }
        }
        self.norm(b, x, self.mlp.0, t, CELLS, TOKEN, 1e-5)?;
        self.mul(b, t, &self.mlp.1 .0, u, CELLS)?;
        b.add_bias_gelu(u, self.bias(&self.mlp.1), CELLS, TOKEN, GeluKind::Erf)?;
        self.mul(b, u, &self.mlp.2 .0, t, CELLS)?;
        b.flexglue(FlexOp::Residual { x, y: t, bias: self.bias(&self.mlp.2), gamma: None, rows: CELLS, dim: TOKEN })?;
        self.lin(b, x, &self.neck_out.0, t, CELLS)?;
        self.norm(b, t, self.neck_out.1, u, CELLS, FEATURE, 1e-5)?;
        let mut out = vec![0f32; CELLS * FEATURE];
        b.download(u, &mut out)?;
        Ok(out)
    }

    /// `x += ffn([x, norm(message)])` over both images' rows, the message being `out` of the
    /// attention's result in `u`.
    #[allow(clippy::too_many_arguments)]
    fn ffn(
        &self,
        b: &B,
        out: &Lin,
        f: &Ffn,
        x: &mut B::Buffer,
        t: &mut B::Buffer,
        u: &B::Buffer,
        big: &mut B::Buffer,
        hidden: &mut B::Buffer,
    ) -> Result<()> {
        let rows = 2 * CELLS;
        self.mul(b, u, &out.0, t, rows)?;
        let norm = self.ln(f.message_norm, 1e-5);
        b.flexglue(FlexOp::ConcatNorm { x, y: t, bias: self.bias(out), norm, out: big, rows, dim: TOKEN })?;
        self.mul(b, big, &f.fc1.0, hidden, rows)?;
        let norm = self.ln(f.norm, 1e-5);
        b.flexglue(FlexOp::NormAct { x: hidden, bias: self.bias(&f.fc1), norm, gelu: true, out: big, rows, dim: 2 * TOKEN })?;
        self.mul(b, big, &f.fc2.0, t, rows)?;
        b.flexglue(FlexOp::Residual { x, y: t, bias: self.bias(&f.fc2), gamma: None, rows, dim: TOKEN })
    }

    /// Matches every cell of two images' [`Features`] in both directions.
    pub fn match_pair(&self, b: &B, features: [&Features; 2]) -> Result<Grids> {
        self.reserve(b, &[])?;
        let mut guard = self.ws.lock().map_err(|_| Error::Backend("flexglue workspace poisoned".into()))?;
        let Ws { big, hidden, x, t, u, s, q, k, v, angles, .. } = guard.as_mut().expect("reserved above");
        let (rows, half) = (2 * CELLS, CELLS * TOKEN);
        for (i, f) in features.iter().enumerate() {
            if f.len() != CELLS * FEATURE {
                return Err(Error::Shape(format!("flexglue: features of {} values", f.len())));
            }
            b.write_at(t, i * CELLS * FEATURE, f)?;
        }
        self.lin(b, t, &self.input_proj, x, rows)?;
        // Each image's cells are one sequence: self attention over its own rows, cross attention
        // over the other's, which the keys and values swapped halves make its own.
        let attn = FullAttnShape { tokens: rows, heads: HEADS, head_dim: HEAD_DIM };
        let heads = |x: &B::Buffer, cols, first, bias, norm: Option<Norm>, cos_sin, swap, out: &mut B::Buffer| {
            let norm = norm.map(|n| self.ln(n, 1e-5));
            b.flexglue(FlexOp::Heads { x, cols, first, bias, norm, cos_sin, swap, out, rows, heads: HEADS, head_dim: HEAD_DIM })
        };
        let angles = Some(&*angles);
        for l in &self.layers {
            self.mul(b, x, &l.qkv, big, rows)?;
            let bias = l.qkv_bias.map(|i| &self.params[i]);
            heads(big, 3 * TOKEN, 0, bias[0], Some(l.q_norm), angles, false, q)?;
            heads(big, 3 * TOKEN, TOKEN, bias[1], Some(l.k_norm), angles, false, k)?;
            heads(big, 3 * TOKEN, 2 * TOKEN, bias[2], None, None, false, v)?;
            b.attention_full_seqs(q, k, v, u, attn, 2)?;
            self.ffn(b, &l.out, &l.ffn, x, t, u, big, hidden)?;

            self.mul(b, x, &l.cross_qk.0, t, rows)?;
            let bias = self.bias(&l.cross_qk);
            heads(t, TOKEN, 0, bias, Some(l.cross_norm), None, false, q)?;
            heads(t, TOKEN, 0, bias, Some(l.cross_norm), None, true, k)?;
            self.mul(b, x, &l.cross_v.0, t, rows)?;
            heads(t, TOKEN, 0, self.bias(&l.cross_v), None, None, true, v)?;
            b.attention_full_seqs(q, k, v, u, attn, 2)?;
            self.ffn(b, &l.cross_out, &l.cross_ffn, x, t, u, big, hidden)?;
        }

        // The head: `s[i]` holds image i's cells, `s[2 + i]` their search vectors.
        self.lin(b, x, &self.search, t, rows)?;
        b.flexglue(FlexOp::Normalize { x: t, rows, dim: SEARCH })?;
        for i in 0..2 {
            b.copy(x, i * half, &mut s[i], 0, half)?;
            b.copy(t, i * CELLS * SEARCH, &mut s[2 + i], 0, CELLS * SEARCH)?;
        }
        let mut grids = Grids([vec![0f32; CELLS * 3], vec![0f32; CELLS * 3]]);
        for i in 0..2 {
            let j = 1 - i;
            b.matmul(&s[2 + i], &s[2 + j], big, CELLS, CELLS, SEARCH)?;
            // `v`: this direction's (x, y, mass) per cell.
            b.flexglue(FlexOp::Readout { logits: big, temperature: self.temperature, out: v, n: CELLS, h: GRID, w: GRID })?;
            b.flexglue(FlexOp::Sample { x: &s[j], points: v, stride: 3, out: x, n: CELLS, h: GRID, w: GRID, dim: TOKEN })?;
            // Offsets from the cell and what it matched: two encoders side by side, then a head.
            let mut mlp = |m: &Mlp, src: &B::Buffer, dst: &mut B::Buffer, tmp: &mut B::Buffer, dim: usize| {
                self.mul(b, src, &m.0 .0, tmp, CELLS)?;
                let (bias, norm) = (self.bias(&m.0), self.ln(m.1, 1e-5));
                b.flexglue(FlexOp::NormAct { x: tmp, bias, norm, gelu: false, out: u, rows: CELLS, dim })?;
                self.lin(b, u, &m.2, dst, CELLS)
            };
            let side = |dst_offset| Copy2dShape {
                rows: CELLS, cols: TOKEN / 2, src_offset: 0, src_stride: TOKEN / 2, dst_offset, dst_stride: TOKEN,
            };
            mlp(&self.offset[0], &s[i], t, k, TOKEN / 2)?;
            b.copy2d(t, q, side(0))?;
            mlp(&self.offset[1], x, t, k, TOKEN / 2)?;
            b.copy2d(t, q, side(TOKEN / 2))?;
            mlp(&self.offset[2], q, t, k, TOKEN)?;
            self.lin(b, &s[i], &self.matchability, k, CELLS)?;
            b.flexglue(FlexOp::Finish { matches: v, offsets: t, gate: k, n: CELLS, bins: OFFSET_BINS, h: GRID, w: GRID })?;
            b.download(v, &mut grids.0[i])?;
        }
        Ok(grids)
    }

    /// Up to `limit` matches `[x0, y0, x1, y1]` between two images, in their own pixels (`sizes`:
    /// width, height).
    pub fn matches(&self, b: &B, features: [&Features; 2], sizes: [(usize, usize); 2], limit: usize) -> Result<Vec<[f32; 4]>> {
        let grids = self.match_pair(b, features)?;
        sample_matches(&grids, sizes, limit, |points| {
            let mut guard = self.ws.lock().map_err(|_| Error::Backend("flexglue workspace poisoned".into()))?;
            let Ws { t, u, .. } = guard.as_mut().expect("match_pair reserved it");
            b.write_at(t, 0, points.as_flattened())?;
            b.flexglue(FlexOp::Density { points: t, out: u, n: points.len(), deviation: DENSITY_DEVIATION })?;
            let mut out = vec![0f32; points.len()];
            b.download(u, &mut out)?;
            Ok(out)
        })
    }
}

/// Bilinear read of a grid's `(x, y)` at `p` (`[-1, 1]`, half-pixel centers, clamped).
fn read_grid(g: &[f32], p: [f32; 2]) -> [f32; 2] {
    let axis = |v: f32| {
        let u = (((v + 1.0) * GRID as f32 - 1.0) * 0.5).clamp(0.0, (GRID - 1) as f32);
        let a = u as usize;
        (a, (a + 1).min(GRID - 1), u - a as f32)
    };
    let ((x0, x1, fx), (y0, y1, fy)) = (axis(p[0]), axis(p[1]));
    std::array::from_fn(|c| {
        let at = |y: usize, x: usize| g[(y * GRID + x) * 3 + c];
        (at(y0, x0) * (1.0 - fx) + at(y0, x1) * fx) * (1.0 - fy) + (at(y1, x0) * (1.0 - fx) + at(y1, x1) * fx) * fy
    })
}

/// Deviation of the Gaussian that measures how crowded a match's neighbourhood is, over its four
/// `[-1, 1]` coordinates.
const DENSITY_DEVIATION: f32 = 0.1;

/// Sampling weights that even out crowded regions: `1 / (density + 1)`, the densities counted in
/// samples of RoMa v2's pool of `4 * limit`; nearly isolated matches get almost none.
fn balance(density: &[f32], limit: usize) -> impl Iterator<Item = f64> + '_ {
    let pool = density.len().min(4 * limit) as f32;
    let (scale, least) = (pool / density.len() as f32, 5e-4 * pool);
    density.iter().map(move |d| {
        let d = d * scale;
        if d < least { 1e-7 } else { 1.0 / (f64::from(d) + 1.0) }
    })
}

/// Up to `limit` matches `[x0, y0, x1, y1]` in pixels of the original images (`sizes`: width,
/// height), drawn from both directions' cells that pass the confidence and cycle checks. The
/// same grids give the same matches. `density`: see [`FlexOp::Density`].
fn sample_matches(
    grids: &Grids,
    sizes: [(usize, usize); 2],
    limit: usize,
    density: impl FnOnce(&[[f32; 4]]) -> Result<Vec<f32>>,
) -> Result<Vec<[f32; 4]>> {
    let center = |i: usize| (i as f32 + 0.5) / GRID as f32 * 2.0 - 1.0;
    let mut points = Vec::new();
    for i in 0..2 {
        let (to, back) = (&grids.0[i], &grids.0[1 - i]);
        for (cell, m) in to.chunks_exact(3).enumerate() {
            let (from, p) = ([center(cell % GRID), center(cell / GRID)], [m[0], m[1]]);
            // (Negated comparisons would let NaN through.)
            if !(m[2] > MIN_CONFIDENCE && p[0].abs() < 1.0 && p[1].abs() < 1.0) {
                continue;
            }
            let r = read_grid(back, p);
            let px = (r[0] - from[0]).hypot(r[1] - from[1]) * SIDE as f32 / 2.0;
            if px < MAX_CYCLE_PX {
                points.push(if i == 0 { [from[0], from[1], p[0], p[1]] } else { [p[0], p[1], from[0], from[1]] });
            }
        }
    }
    if points.len() > limit {
        // Weighted sampling without replacement: the smallest exponential keys (rate = weight).
        let mut keys: Vec<(f64, usize)> = balance(&density(&points)?, limit)
            .enumerate()
            .map(|(i, w)| (-f64::from(counter_uniform(0, 0, i as u32)).ln() / w, i))
            .collect();
        keys.sort_by(|a, b| a.0.total_cmp(&b.0));
        points = keys[..limit].iter().map(|&(_, i)| points[i]).collect();
    }
    let [(w0, h0), (w1, h1)] = sizes;
    let size = [w0 as f32, h0 as f32, w1 as f32, h1 as f32];
    Ok(points.iter().map(|p| std::array::from_fn(|c| (p[c] + 1.0) * 0.5 * size[c])).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both images' grids mapping every cell to itself, with confidence `c`.
    fn identity(c: f32) -> Grids {
        let g: Vec<f32> = (0..CELLS)
            .flat_map(|i| {
                let at = |i: usize| (i as f32 + 0.5) / GRID as f32 * 2.0 - 1.0;
                [at(i % GRID), at(i / GRID), c]
            })
            .collect();
        Grids([g.clone(), g])
    }

    #[test]
    fn samples_consistent_matches_only() {
        let sizes = [(640, 480), (1000, 500)];
        let flat = |p: &[[f32; 4]]| Ok(vec![1.0; p.len()]);
        let m = sample_matches(&identity(0.9), sizes, 1500, flat).unwrap();
        assert_eq!(m.len(), 1500);
        for [x0, y0, x1, y1] in &m {
            assert!((x0 / 640.0 - x1 / 1000.0).abs() < 1e-5 && (y0 / 480.0 - y1 / 500.0).abs() < 1e-5);
        }
        assert_eq!(m, sample_matches(&identity(0.9), sizes, 1500, flat).unwrap());
        assert!(sample_matches(&identity(0.05), sizes, 1500, flat).unwrap().is_empty());
        // The way back lands ten cells away: no cycle, no match.
        let mut g = identity(0.9);
        for p in g.0[1].chunks_exact_mut(3) {
            p[0] += 20.0 / GRID as f32;
        }
        let left = sample_matches(&g, sizes, usize::MAX, flat).unwrap();
        assert!(left.is_empty(), "{} left", left.len());
    }

    #[test]
    fn crowded_matches_are_thinned() {
        let w: Vec<f64> = balance(&[100.0, 10.0, 0.0], 1500).collect();
        assert!(w[1] > 5.0 * w[0] && w[2] < 1e-6);
    }

    #[test]
    fn preprocess_normalizes_and_interpolates() {
        let x = preprocess(&[128u8; 2 * 3 * 3], 2, 3).unwrap();
        assert_eq!(x.len(), SIDE * SIDE * 3);
        assert!(x.iter().step_by(3).all(|v| (v - (128.0 / 255.0 - 0.485) / 0.229).abs() < 1e-5));
        assert!(preprocess(&[0; 5], 2, 1).is_err());
    }
}
