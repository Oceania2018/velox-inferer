//! Qwen3-ASR weights straight from the llama.cpp GGUF pair (text model + `mmproj` audio tower).
//! Matrices keep their GGML blocks; F16 tensors (the convolutions) are widened to F32.

use std::path::Path;

use velox_core::format::{bf16_to_f32, f16_to_f32};
use velox_core::ggml::GgmlType;
use velox_core::{ActPolicy, Backend, Error, Result, WeightFormat, WeightView};
use velox_weights::gguf::{Gguf, GgufTensor};

use super::config::AsrConfig;

fn werr(e: velox_weights::Error) -> Error {
    Error::Config(e.to_string())
}

/// A stored matrix `[rows, k]` and the activation rounding its use permits.
pub struct Mat<B: Backend> {
    pub buf: B::Buffer,
    pub format: WeightFormat,
    pub rows: usize,
    pub k: usize,
    pub act: ActPolicy,
}

impl<B: Backend> Mat<B> {
    pub fn view(&self) -> WeightView<'_, B::Buffer> {
        WeightView::full(&self.buf, self.format, self.rows, self.k).with_act(self.act)
    }
}

/// Q8_0 as `q8_g32_fp16` / `row_split_k128_v1`: the same codes and per-32 FP16 scales (Q8_0
/// quantizes with d = amax / 127, so codes stay in [-127, 127]), relaid into a code plane and a
/// scale plane, which the tuned int8 / tensor-core kernels read. Lossless. `k % 128 == 0`.
/// `VELOX_ASR_GGML` keeps the GGML blocks instead.
fn q8_0_to_q8g32(blocks: &[u8], rows: usize, k: usize) -> Option<Vec<u8>> {
    if std::env::var_os("VELOX_ASR_GGML").is_some() || k % 128 != 0 {
        return None;
    }
    let rs = WeightFormat::Q8G32.row_split()?;
    let gpr = rs.groups_per_row(k);
    debug_assert_eq!(gpr, k / 32);
    let (_, scale_off, total) = rs.planes(rows, k);
    let mut out = vec![0u8; total];
    for (g, b) in blocks.chunks_exact(34).enumerate() {
        out[scale_off + 2 * g..][..2].copy_from_slice(&b[..2]);
        out[g * 32..][..32].copy_from_slice(&b[2..]);
    }
    (blocks.len() == rows * gpr * 34).then_some(out)
}

/// Activation policy for GGML-quantized matrices: 8-bit activations (what llama.cpp's MMQ /
/// MMVQ kernels do with these weights) unless `VELOX_ASR_A16` is set. Float matrices stay exact.
fn ggml_act() -> ActPolicy {
    if std::env::var_os("VELOX_ASR_A16").is_some() {
        ActPolicy::A16Only
    } else {
        ActPolicy::AllowA8
    }
}

/// A matrix with its bias.
pub struct Linear<B: Backend> {
    pub w: Mat<B>,
    pub bias: Option<B::Buffer>,
}

pub struct EncLayer<B: Backend> {
    pub ln1: (B::Buffer, B::Buffer),
    pub ln2: (B::Buffer, B::Buffer),
    pub q: Linear<B>,
    pub k: Linear<B>,
    pub v: Linear<B>,
    pub out: Linear<B>,
    pub fc1: Linear<B>,
    pub fc2: Linear<B>,
}

impl<B: Backend> EncLayer<B> {
    /// The six projections, in the order of [`Self::views`] and of an encoder window's buffers.
    pub fn linears(&self) -> [&Linear<B>; 6] {
        [&self.q, &self.k, &self.v, &self.out, &self.fc1, &self.fc2]
    }

    /// Weight views of [`Self::linears`]: the layer's own matrices, or the copies of them in
    /// `window` ([`LayerWindow`]).
    pub fn views<'a>(&'a self, window: Option<&'a [B::Buffer]>) -> [WeightView<'a, B::Buffer>; 6] {
        let own = self.linears();
        let Some(win) = window else {
            return own.map(|l| l.w.view());
        };
        std::array::from_fn(|i| {
            let w = &own[i].w;
            WeightView::full(&win[i], w.format, w.rows, w.k).with_act(w.act)
        })
    }
}

/// A layer whose matrices may stay in system RAM and pass through a [`LayerWindow`].
pub trait StreamedLayer<B: Backend> {
    /// The matrices to copy, in the order the layer's `views` takes them back.
    fn mats(&self) -> Vec<&Mat<B>>;
}

impl<B: Backend> StreamedLayer<B> for EncLayer<B> {
    fn mats(&self) -> Vec<&Mat<B>> {
        self.linears().map(|l| &l.w).into()
    }
}

/// Two layers' matrices on the device, for layers that stay in system RAM: layer `i` is read from
/// slot `i % 2` while the other slot is filled with the next one, so the copies run beside the
/// kernels. A pass ends with the first two layers on their way in again, for the next one to
/// start on. Every method takes the same `layers`, the streamed ones only.
pub struct LayerWindow<B: Backend> {
    slots: [Vec<B::Buffer>; 2],
    /// The layer each slot holds (or is being filled with).
    held: [Option<usize>; 2],
    /// The backend's window slots `base` and `base + 1` ([`Backend::window_fill`]).
    base: usize,
}

impl<B: Backend> LayerWindow<B> {
    /// Buffers for two of `layers`, which all have the same shapes.
    pub fn new<L: StreamedLayer<B>>(b: &B, layers: &[L], base: usize) -> Result<Self> {
        let slot = || -> Result<Vec<B::Buffer>> {
            let first = layers.first().map(StreamedLayer::mats).unwrap_or_default();
            first.iter().map(|m| b.alloc(b.len(&m.buf))).collect()
        };
        Ok(LayerWindow { slots: [slot()?, slot()?], held: [None; 2], base })
    }

    /// Device bytes of the two slots.
    pub fn bytes(&self, b: &B) -> u64 {
        self.slots.iter().flatten().map(|m| 4 * b.len(m) as u64).sum()
    }

    /// Before a pass: starts bringing in the first two layers, unless they are there.
    pub fn start<L: StreamedLayer<B>>(&mut self, b: &B, layers: &[L]) -> Result<()> {
        self.fill(b, layers, 0)?;
        self.fill(b, layers, 1)
    }

    fn fill<L: StreamedLayer<B>>(&mut self, b: &B, layers: &[L], layer: usize) -> Result<()> {
        let (s, Some(l)) = (layer % 2, layers.get(layer)) else {
            return Ok(());
        };
        if self.held[s] == Some(layer) {
            return Ok(());
        }
        // Whatever is queued may still read the slot's last layer.
        b.window_done(self.base + s)?;
        self.held[s] = None;
        let from: Vec<&B::Buffer> = l.mats().into_iter().map(|m| &m.buf).collect();
        b.window_fill(self.base + s, &from, &mut self.slots[s])?;
        self.held[s] = Some(layer);
        Ok(())
    }

    /// `layer`'s matrices, for work queued from here on.
    pub fn layer(&self, b: &B, layer: usize) -> Result<&[B::Buffer]> {
        let s = layer % 2;
        if self.held[s] != Some(layer) {
            return Err(Error::Backend(format!("weight window: layer {layer} is not in place")));
        }
        b.window_wait(self.base + s)?;
        Ok(&self.slots[s])
    }

    /// After the last work on `layer` is queued: brings in the layer its slot serves next.
    pub fn next<L: StreamedLayer<B>>(&mut self, b: &B, layers: &[L], layer: usize) -> Result<()> {
        let after = if layer + 2 < layers.len() { layer + 2 } else { layer % 2 };
        self.fill(b, layers, after)
    }

    /// Before the slots are freed: work queued from here on (a synchronize) follows the fills.
    pub fn settle(&self, b: &B) -> Result<()> {
        b.window_wait(self.base)?;
        b.window_wait(self.base + 1)
    }
}

pub struct EncWeights<B: Backend> {
    /// Conv kernels `[480, 9 * cin]` (F32) in `im2col_3x3s2` column order `(ky * 3 + kx) * cin +
    /// ci`, and their biases.
    pub conv: [(Mat<B>, B::Buffer); 3],
    /// `[d, freq * ch]` (F32) with column `f * ch + c` (the checkpoint's is `c * freq + f`), so it
    /// reads NHWC conv output after a `[freq, time]` transpose.
    pub conv_out: Mat<B>,
    pub layers: Vec<EncLayer<B>>,
    /// The layers' matrices are in system RAM: every encode copies them to the device one layer
    /// at a time (see [`EncLayer::views`]).
    pub layers_on_host: bool,
    pub ln_post: (B::Buffer, B::Buffer),
    pub proj1: Linear<B>,
    pub proj2: Linear<B>,
}

pub struct DecLayer<B: Backend> {
    pub attn_norm: B::Buffer,
    pub ffn_norm: B::Buffer,
    /// `q | k | v` stacked by rows (`[(heads + 2 * kv_heads) * head_dim, hidden]`): one GEMV per
    /// decode step; [`Self::q`], [`Self::k`], [`Self::v`] are its row views.
    pub qkv: Mat<B>,
    /// Rows of q and of k in `qkv`.
    pub qd: usize,
    pub kvd: usize,
    pub o: Mat<B>,
    /// Per-head norm weights tiled over the heads (`[heads * head_dim]`, as `rms_norm_groups`
    /// takes them).
    pub q_norm: B::Buffer,
    pub k_norm: B::Buffer,
    /// `gate | up` stacked by rows (`[2 * ffn, hidden]`); [`Self::gate`], [`Self::up`] view it.
    pub gate_up: Mat<B>,
    pub ffn: usize,
    pub down: Mat<B>,
}

impl<B: Backend> StreamedLayer<B> for DecLayer<B> {
    fn mats(&self) -> Vec<&Mat<B>> {
        vec![&self.qkv, &self.o, &self.gate_up, &self.down]
    }
}

/// Where a pass reads a decoder layer's matrices ([`DecLayer::views`]).
pub struct DecViews<'a, B: Backend> {
    pub qkv: WeightView<'a, B::Buffer>,
    pub o: WeightView<'a, B::Buffer>,
    pub gate_up: WeightView<'a, B::Buffer>,
    pub down: WeightView<'a, B::Buffer>,
    qd: usize,
    kvd: usize,
    ffn: usize,
}

impl<'a, B: Backend> DecViews<'a, B> {
    pub fn q(&self) -> WeightView<'a, B::Buffer> {
        self.qkv.rows(0, self.qd)
    }
    pub fn k(&self) -> WeightView<'a, B::Buffer> {
        self.qkv.rows(self.qd, self.kvd)
    }
    pub fn v(&self) -> WeightView<'a, B::Buffer> {
        self.qkv.rows(self.qd + self.kvd, self.kvd)
    }
    pub fn gate(&self) -> WeightView<'a, B::Buffer> {
        self.gate_up.rows(0, self.ffn)
    }
    pub fn up(&self) -> WeightView<'a, B::Buffer> {
        self.gate_up.rows(self.ffn, self.ffn)
    }
}

impl<B: Backend> DecLayer<B> {
    /// The layer's own matrices, or the copies of them in `window` ([`LayerWindow`]).
    pub fn views<'a>(&'a self, window: Option<&'a [B::Buffer]>) -> DecViews<'a, B> {
        let at = |i: usize, m: &'a Mat<B>| match window {
            Some(w) => WeightView::full(&w[i], m.format, m.rows, m.k).with_act(m.act),
            None => m.view(),
        };
        DecViews {
            qkv: at(0, &self.qkv),
            o: at(1, &self.o),
            gate_up: at(2, &self.gate_up),
            down: at(3, &self.down),
            qd: self.qd,
            kvd: self.kvd,
            ffn: self.ffn,
        }
    }
}

pub struct DecWeights<B: Backend> {
    pub embed: Mat<B>,
    pub layers: Vec<DecLayer<B>>,
    pub norm: B::Buffer,
    /// The output projection; None when it is the token embedding (see [`Self::lm_head`]).
    pub output: Option<Mat<B>>,
    /// Layers from this one on keep their matrices in system RAM and pass through a
    /// [`LayerWindow`] in every pass (`layers.len()`: none do).
    pub stream_from: usize,
}

impl<B: Backend> DecWeights<B> {
    /// The layers whose matrices stay in system RAM.
    pub fn streamed(&self) -> &[DecLayer<B>] {
        &self.layers[self.stream_from..]
    }

    /// The output projection: its own matrix, or the token embedding when they are tied.
    pub fn lm_head(&self) -> &Mat<B> {
        self.output.as_ref().unwrap_or(&self.embed)
    }
}

pub struct Files {
    pub text: Gguf,
    pub mmproj: Gguf,
}

impl Files {
    pub fn open(text: &Path, mmproj: &Path) -> Result<Self> {
        Ok(Files {
            text: Gguf::open(text).map_err(werr)?,
            mmproj: Gguf::open(mmproj).map_err(werr)?,
        })
    }
}

/// `(k, n)`: the contiguous extent (all dims but the last) and the row count.
fn extents(t: &GgufTensor) -> (usize, usize) {
    match t.dims.split_last() {
        Some((&n, rest)) if !rest.is_empty() => (rest.iter().product::<u64>() as usize, n as usize),
        Some((&k, _)) => (k as usize, 1),
        None => (0, 0),
    }
}

struct Loader<'a, B: Backend> {
    b: &'a B,
    g: &'a Gguf,
    bytes: u64,
    /// Quantized matrices go to system RAM instead of device memory, and are not in `bytes`.
    host: bool,
}

impl<B: Backend> Loader<'_, B> {
    fn tensor(&self, name: &str) -> Result<&GgufTensor> {
        self.g
            .tensor(name)
            .ok_or_else(|| Error::Config(format!("{}: no tensor {name}", self.g.path.display())))
    }

    /// Whether tensors `a` and `b` hold the same type, shape and bytes (compared in pieces).
    fn same(&self, a: &GgufTensor, b: &GgufTensor) -> Result<bool> {
        if a.ggml_type != b.ggml_type || extents(a) != extents(b) {
            return Ok(false);
        }
        let (k, n) = extents(a);
        let len = match GgmlType::from_gguf_id(a.ggml_type) {
            Some(g) => n * g.row_bytes(k),
            None => return Ok(false),
        };
        const PIECE: usize = 8 << 20;
        let (mut x, mut y) = (vec![0u8; PIECE.min(len)], vec![0u8; PIECE.min(len)]);
        let mut at = 0;
        while at < len {
            let m = PIECE.min(len - at);
            self.g
                .read_at(a.offset + at as u64, &mut x[..m])
                .map_err(werr)?;
            self.g
                .read_at(b.offset + at as u64, &mut y[..m])
                .map_err(werr)?;
            if x[..m] != y[..m] {
                return Ok(false);
            }
            at += m;
        }
        Ok(true)
    }

    fn raw(&self, t: &GgufTensor, len: usize) -> Result<Vec<u8>> {
        let mut bytes = vec![0u8; len];
        self.g.read_at(t.offset, &mut bytes).map_err(werr)?;
        Ok(bytes)
    }

    /// Any float tensor as f32 values, flat.
    fn values(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        let (k, n) = extents(t);
        let count = k * n;
        Ok(match t.ggml_type {
            0 => self
                .raw(t, 4 * count)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            1 => self
                .raw(t, 2 * count)?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            30 => self
                .raw(t, 2 * count)?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            other => {
                return Err(Error::Unsupported(format!(
                    "{name}: ggml type {other} as values"
                )))
            }
        })
    }

    /// Bytes of a quantized tensor as stored (0 for a float one, which [`Self::blocks`] never
    /// takes).
    fn size(&self, name: &str) -> Result<u64> {
        let t = self.tensor(name)?;
        let (k, rows) = extents(t);
        Ok(match t.ggml_type {
            0 | 1 | 30 => 0,
            id => GgmlType::from_gguf_id(id).map_or(0, |g| (rows * g.row_bytes(k)) as u64),
        })
    }

    fn blocks(&mut self, data: &[u8]) -> Result<B::Buffer> {
        if self.host {
            return self.b.upload_bytes_host(data);
        }
        self.bytes += data.len() as u64;
        self.b.upload_bytes(data)
    }

    fn vector(&mut self, name: &str, len: usize) -> Result<B::Buffer> {
        let v = self.values(name)?;
        if v.len() != len {
            return Err(Error::Config(format!(
                "{name}: {} values, expected {len}",
                v.len()
            )));
        }
        self.bytes += 4 * len as u64;
        self.b.upload(&v)
    }

    /// A matrix `[rows, k]`; GGML-quantized tensors stay in their blocks, F16 / BF16 widen to F32.
    fn matrix(&mut self, name: &str, rows: usize, k: usize) -> Result<Mat<B>> {
        let t = self.tensor(name)?;
        let (tk, tn) = extents(t);
        if (tk, tn) != (k, rows) {
            return Err(Error::Config(format!(
                "{name}: [{tn}, {tk}], expected [{rows}, {k}]"
            )));
        }
        let (buf, format) = match t.ggml_type {
            0 | 1 | 30 => {
                let v = self.values(name)?;
                self.bytes += 4 * v.len() as u64;
                (self.b.upload(&v)?, WeightFormat::F32)
            }
            id => {
                let g = GgmlType::from_gguf_id(id).ok_or_else(|| {
                    Error::Unsupported(format!("{name}: ggml type {id} is not supported"))
                })?;
                let f = WeightFormat::Ggml(g);
                f.check_shape(rows, k)?;
                let bytes = self.raw(t, rows * g.row_bytes(k))?;
                let converted = (g == GgmlType::Q8_0)
                    .then(|| q8_0_to_q8g32(&bytes, rows, k))
                    .flatten();
                match converted {
                    Some(rs) => (self.blocks(&rs)?, WeightFormat::Q8G32),
                    None => (self.blocks(&bytes)?, f),
                }
            }
        };
        let act = match format {
            WeightFormat::Ggml(_) | WeightFormat::Q8G32 => ggml_act(),
            _ => ActPolicy::A16Only,
        };
        Ok(Mat {
            buf,
            format,
            rows,
            k,
            act,
        })
    }

    /// Several matrices of the same K and type stacked by rows into one (`[sum rows, k]`): GGML
    /// rows are independent, so the stacked blocks are those of one tensor (then relaid as
    /// `matrix` relays them); float tensors stack their values.
    fn stacked(&mut self, parts: &[(&str, usize)], k: usize) -> Result<Mat<B>> {
        let rows: usize = parts.iter().map(|p| p.1).sum();
        let mut types = Vec::new();
        for &(name, r) in parts {
            let t = self.tensor(name)?;
            if extents(t) != (k, r) {
                return Err(Error::Config(format!(
                    "{name}: {:?}, expected [{r}, {k}]",
                    t.dims
                )));
            }
            types.push(t.ggml_type);
        }
        if types.iter().any(|&t| t != types[0]) {
            return Err(Error::Config(format!(
                "{}: parts of different types {types:?}",
                parts[0].0
            )));
        }
        let (buf, format) = match types[0] {
            0 | 1 | 30 => {
                let mut v = Vec::with_capacity(rows * k);
                for &(name, _) in parts {
                    v.extend(self.values(name)?);
                }
                self.bytes += 4 * v.len() as u64;
                (self.b.upload(&v)?, WeightFormat::F32)
            }
            id => {
                let g = GgmlType::from_gguf_id(id).ok_or_else(|| {
                    Error::Unsupported(format!("{}: ggml type {id} is not supported", parts[0].0))
                })?;
                let f = WeightFormat::Ggml(g);
                f.check_shape(rows, k)?;
                let mut bytes = Vec::with_capacity(rows * g.row_bytes(k));
                for &(name, r) in parts {
                    let t = self.tensor(name)?;
                    bytes.extend_from_slice(&self.raw(t, r * g.row_bytes(k))?);
                }
                let converted = (g == GgmlType::Q8_0)
                    .then(|| q8_0_to_q8g32(&bytes, rows, k))
                    .flatten();
                match converted {
                    Some(rs) => (self.blocks(&rs)?, WeightFormat::Q8G32),
                    None => (self.blocks(&bytes)?, f),
                }
            }
        };
        let act = match format {
            WeightFormat::Ggml(_) | WeightFormat::Q8G32 => ggml_act(),
            _ => ActPolicy::A16Only,
        };
        Ok(Mat {
            buf,
            format,
            rows,
            k,
            act,
        })
    }

    /// A float matrix `[rows, k]` as F32 with its columns permuted: column `j` of the result is
    /// column `src(j)` of the tensor.
    fn permuted(
        &mut self,
        name: &str,
        rows: usize,
        k: usize,
        src: impl Fn(usize) -> usize,
    ) -> Result<Mat<B>> {
        let t = self.tensor(name)?;
        if extents(t) != (k, rows) {
            return Err(Error::Config(format!(
                "{name}: {:?}, expected [{rows}, {k}]",
                t.dims
            )));
        }
        let v = self.values(name)?;
        let map: Vec<usize> = (0..k).map(src).collect();
        let mut out = vec![0f32; rows * k];
        for r in 0..rows {
            let (row, dst) = (&v[r * k..][..k], &mut out[r * k..][..k]);
            for (j, d) in dst.iter_mut().enumerate() {
                *d = row[map[j]];
            }
        }
        self.bytes += 4 * out.len() as u64;
        Ok(Mat {
            buf: self.b.upload(&out)?,
            format: WeightFormat::F32,
            rows,
            k,
            act: ActPolicy::A16Only,
        })
    }

    fn linear(&mut self, w: &str, bias: Option<&str>, rows: usize, k: usize) -> Result<Linear<B>> {
        Ok(Linear {
            w: self.matrix(w, rows, k)?,
            bias: match bias {
                Some(b) => Some(self.vector(b, rows)?),
                None => None,
            },
        })
    }

    /// A `[dim]` norm weight repeated `heads` times.
    fn tiled(&mut self, name: &str, dim: usize, heads: usize) -> Result<B::Buffer> {
        let v = self.values(name)?;
        if v.len() != dim {
            return Err(Error::Config(format!(
                "{name}: {} values, expected {dim}",
                v.len()
            )));
        }
        let t: Vec<f32> = (0..heads).flat_map(|_| v.iter().copied()).collect();
        self.bytes += 4 * t.len() as u64;
        self.b.upload(&t)
    }
}

/// Loads the audio tower, its layers' quantized matrices in system RAM with `layers_on_host`;
/// returns the weights and their device bytes.
pub fn load_encoder<B: Backend>(
    b: &B,
    f: &Files,
    c: &AsrConfig,
    layers_on_host: bool,
) -> Result<(EncWeights<B>, u64)> {
    let mut l = Loader {
        b,
        g: &f.mmproj,
        bytes: 0,
        host: false,
    };
    let e = &c.enc;
    let conv = |l: &mut Loader<'_, B>, i: usize, cin: usize| -> Result<(Mat<B>, B::Buffer)> {
        // Checkpoint column ci * 9 + tap -> im2col column tap * cin + ci.
        let w = l.permuted(&format!("a.conv2d.{i}.weight"), e.conv_ch, cin * 9, |j| {
            (j % cin) * 9 + j / cin
        })?;
        Ok((w, l.vector(&format!("a.conv2d.{i}.bias"), e.conv_ch)?))
    };
    let conv = [
        conv(&mut l, 1, 1)?,
        conv(&mut l, 2, e.conv_ch)?,
        conv(&mut l, 3, e.conv_ch)?,
    ];
    let (ch, fq) = (e.conv_ch, e.conv_freq());
    // Checkpoint column c * fq + f -> f * ch + c.
    let conv_out = l.permuted("a.conv_out.weight", e.d, ch * fq, |j| {
        (j % ch) * fq + j / ch
    })?;
    let (d, ff) = (e.d, e.ffn);
    let mut layers = Vec::with_capacity(e.layers);
    l.host = layers_on_host;
    for n in 0..e.layers {
        let p = |s: &str| format!("a.blk.{n}.{s}");
        let lin = |l: &mut Loader<'_, B>, s: &str, rows: usize, k: usize| {
            l.linear(
                &p(&format!("{s}.weight")),
                Some(&p(&format!("{s}.bias"))),
                rows,
                k,
            )
        };
        layers.push(EncLayer {
            ln1: (l.vector(&p("ln1.weight"), d)?, l.vector(&p("ln1.bias"), d)?),
            ln2: (l.vector(&p("ln2.weight"), d)?, l.vector(&p("ln2.bias"), d)?),
            q: lin(&mut l, "attn_q", d, d)?,
            k: lin(&mut l, "attn_k", d, d)?,
            v: lin(&mut l, "attn_v", d, d)?,
            out: lin(&mut l, "attn_out", d, d)?,
            fc1: lin(&mut l, "ffn_up", ff, d)?,
            fc2: lin(&mut l, "ffn_down", d, ff)?,
        });
    }
    l.host = false;
    let ln_post = (
        l.vector("a.post_ln.weight", d)?,
        l.vector("a.post_ln.bias", d)?,
    );
    let proj1 = l.linear("mm.a.mlp.1.weight", Some("mm.a.mlp.1.bias"), d, d)?;
    let proj2 = l.linear(
        "mm.a.mlp.2.weight",
        Some("mm.a.mlp.2.bias"),
        c.dec.hidden,
        d,
    )?;
    let bytes = l.bytes;
    Ok((
        EncWeights {
            conv,
            conv_out,
            layers,
            layers_on_host,
            ln_post,
            proj1,
            proj2,
        },
        bytes,
    ))
}

/// Loads the text decoder; returns the weights and their device bytes.
/// The first layer to stream so that the decoder's matrices take at most `budget` device bytes:
/// `fixed` for the embedding and output head, whole layers of `layer` bytes, and a window of two.
/// Every pass reads every layer once, in order, so bytes past the window do most as layers that
/// never move. `layers` when they all fit.
fn stream_from(budget: u64, fixed: u64, layer: u64, layers: usize) -> usize {
    if budget == 0 || fixed + layers as u64 * layer <= budget {
        return layers;
    }
    (budget.saturating_sub(fixed + 2 * layer) / layer.max(1)) as usize
}

/// Loads the decoder with its matrices in at most `budget` bytes of device memory (0: all of them
/// there; see [`stream_from`]); returns the weights and their device bytes, window excluded.
pub fn load_decoder<B: Backend>(
    b: &B,
    f: &Files,
    c: &AsrConfig,
    budget: u64,
) -> Result<(DecWeights<B>, u64)> {
    let mut l = Loader {
        b,
        g: &f.text,
        bytes: 0,
        host: false,
    };
    let t = &c.dec;
    let (h, hd) = (t.hidden, t.head_dim);
    let (qd, kvd) = (t.heads * hd, t.kv_heads * hd);
    let embed = l.matrix("token_embd.weight", t.vocab, h)?;
    let tied = match f.text.tensor("output.weight") {
        Some(o) => l.same(o, l.tensor("token_embd.weight")?)?,
        None => true,
    };
    let fixed = l.bytes * if tied { 1 } else { 2 };
    let first = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
        .iter()
        .map(|s| l.size(&format!("blk.0.{s}.weight")))
        .sum::<Result<u64>>()?;
    let stream_from = stream_from(budget, fixed, first, t.layers);
    let mut layers = Vec::with_capacity(t.layers);
    for n in 0..t.layers {
        l.host = n >= stream_from;
        let p = |s: &str| format!("blk.{n}.{s}.weight");
        layers.push(DecLayer {
            attn_norm: l.vector(&p("attn_norm"), h)?,
            ffn_norm: l.vector(&p("ffn_norm"), h)?,
            qkv: l.stacked(
                &[(&p("attn_q"), qd), (&p("attn_k"), kvd), (&p("attn_v"), kvd)],
                h,
            )?,
            qd,
            kvd,
            o: l.matrix(&p("attn_output"), h, qd)?,
            q_norm: l.tiled(&p("attn_q_norm"), hd, t.heads)?,
            k_norm: l.tiled(&p("attn_k_norm"), hd, t.kv_heads)?,
            gate_up: l.stacked(&[(&p("ffn_gate"), t.ffn), (&p("ffn_up"), t.ffn)], h)?,
            ffn: t.ffn,
            down: l.matrix(&p("ffn_down"), h, t.ffn)?,
        });
    }
    l.host = false;
    let norm = l.vector("output_norm.weight", h)?;
    // Qwen3-ASR ties the output projection to the token embedding; converters still write
    // output.weight, byte for byte the same (Qwen3-ASR-1.7B Q8_0: 331 MB). One device copy
    // serves both: same matrix, so the same logits.
    let output = if tied { None } else { Some(l.matrix("output.weight", t.vocab, h)?) };
    let bytes = l.bytes;
    Ok((
        DecWeights {
            embed,
            layers,
            norm,
            output,
            stream_from,
        },
        bytes,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use velox_core::format::row_split_at;

    #[test]
    fn decoder_budget_keeps_whole_layers_and_a_window() {
        // Qwen3-ASR-1.7B Q8_0, in MB: 331 fixed, 28 layers of 53.
        assert_eq!(stream_from(0, 331, 53, 28), 28);
        assert_eq!(stream_from(4000, 331, 53, 28), 28);
        assert_eq!(stream_from(537, 331, 53, 28), 1);
        assert_eq!(stream_from(1024, 331, 53, 28), 11);
        // Below the least it can do: every layer streams.
        assert_eq!(stream_from(100, 331, 53, 28), 0);
        // One layer short of all: three layers share the window of two.
        assert_eq!(stream_from(1814, 331, 53, 28), 25);
    }

    #[test]
    fn q8_0_relayout_is_lossless() {
        let (rows, k) = (3, 256);
        let mut blocks = Vec::new();
        let mut want = Vec::new();
        for r in 0..rows {
            for j in 0..k / 32 {
                // Scale bits straight from a binary16 pattern (~0.016 and up).
                let h: u16 = 0x2400 + (r * 8 + j) as u16;
                blocks.extend_from_slice(&h.to_le_bytes());
                for i in 0..32 {
                    let q = ((r * 31 + j * 7 + i * 13) % 255) as i32 - 127;
                    blocks.push(q as i8 as u8);
                    want.push(f16_to_f32(h) * q as f32);
                }
            }
        }
        let out = q8_0_to_q8g32(&blocks, rows, k).expect("convertible");
        let rs = WeightFormat::Q8G32.row_split().unwrap();
        for r in 0..rows {
            for c in 0..k {
                assert_eq!(
                    row_split_at(rs, &out, rows, k, r, c),
                    want[r * k + c],
                    "[{r}, {c}]"
                );
            }
        }
    }
}
