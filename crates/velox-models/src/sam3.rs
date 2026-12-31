//! SAM 3.1's point path (`Sam3`): one image and one foreground point -> four mask candidates at
//! 288x288 (logits), their predicted IoU and an object score. Loaded from the `sam3` component
//! `velox import-sam3` writes (see `qwen3_5::hf::sam3` for the bindings).
//!
//! - ViT (32 layers, 1024 wide, 72x72 patches of 14 px over a 1008x1008 image): the tokens run in
//!   window-major order (nine 24x24 windows back to back), so a windowed layer is
//!   [`Backend::vit_layers_rope`] over 9 sequences and a global layer over one; consecutive layers
//!   of a kind run as one call. 2D axial rotary positions come from tables built here: local
//!   window coordinates, or for the global layers the grid coordinates scaled by 24/72 (fractional,
//!   which a `u32` position table cannot express).
//! - Neck (three levels, 288 / 144 / 72 px, 256 channels): 2x2 stride-2 transposed convolutions
//!   are a GEMM to `[pixels, 4 * out]` and a row gather into raster order; 3x3 convolutions are a
//!   row gather (im2col, a zero row past the table for the padding) and a GEMM, in chunks. Row
//!   gathers are [`Backend::embed_from`] over an f32 activation viewed as a table, with device id
//!   lists built at load.
//! - Mask decoder: the image side (5184 keys of 256) on the device; the eight prompt / output
//!   tokens and the attention between them and the image on the host (a few MFLOP, and the
//!   attention shapes, 8 queries over 5184 keys and back, have no device op).

use std::collections::HashMap;

use serde_json::Value;
use velox_core::backend::{
    Backend, GeluKind, RopeLayout, RopePosShape, VitLayer, VitRope, VitShape, WeightView,
};
use velox_core::format::WeightFormat;
use velox_core::{Error, Result};
use velox_weights::Artifact;

use crate::parking::Parking;
use crate::qwen3_5::{Loader, WDesc};

#[derive(Clone, Debug, PartialEq)]
pub struct Sam3Config {
    pub image: usize,
    pub patch: usize,
    pub window: usize,
    pub global: Vec<usize>,
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub fpn: usize,
    pub patch_k: usize,
}

impl Sam3Config {
    pub fn from_json(v: &Value) -> Result<Self> {
        let f = |k: &str| {
            v[k].as_u64()
                .filter(|&x| x > 0)
                .map(|x| x as usize)
                .ok_or_else(|| {
                    Error::Config(format!("sam3 config: '{k}' must be a positive integer"))
                })
        };
        let c = Sam3Config {
            image: f("image")?,
            patch: f("patch")?,
            window: f("window")?,
            global: v["global"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_u64)
                        .map(|x| x as usize)
                        .collect()
                })
                .unwrap_or_default(),
            hidden: f("hidden")?,
            heads: f("heads")?,
            intermediate: f("intermediate")?,
            layers: f("layers")?,
            fpn: f("fpn")?,
            patch_k: f("patch_k")?,
        };
        if c.image % c.patch != 0
            || c.grid() % c.window != 0
            || c.hidden % c.heads != 0
            || c.fpn != 256
        {
            return Err(Error::Unsupported(format!("sam3 geometry {c:?}")));
        }
        Ok(c)
    }
    /// Patches per side (72).
    pub fn grid(&self) -> usize {
        self.image / self.patch
    }
    pub fn tokens(&self) -> usize {
        self.grid() * self.grid()
    }
    fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }
}

/// What one call returns: the four candidates (single-mask token first, then the three
/// multimask ones), 288x288 logits each.
#[derive(Clone, Debug)]
pub struct Sam3Masks {
    pub side: usize,
    /// `[4][side * side]`, row-major.
    pub masks: Vec<Vec<f32>>,
    pub iou: [f32; 4],
    pub object_score: f32,
    /// Milliseconds: image encoder (ViT), neck, decoder.
    pub ms: [f64; 3],
}

/// Named intermediate results for checking against a reference (`velox sam3-check`).
pub type Dump = Vec<(String, Vec<f32>)>;

struct VitL {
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

struct Level {
    /// Transposed convolutions (0, 1 or 2) with their repeated biases.
    deconv: Vec<(WDesc, usize)>,
    conv1x1: (WDesc, usize),
    conv3x3: (WDesc, usize),
}

/// The decoder's device side.
struct DecDev {
    /// Per transformer layer: token->image k, v; image->token q, out; norm4 (weight, bias).
    t2i_k: Vec<(WDesc, usize)>,
    t2i_v: Vec<(WDesc, usize)>,
    i2t_q: Vec<(WDesc, usize)>,
    i2t_out: Vec<(WDesc, usize)>,
    norm4: Vec<(usize, usize)>,
    final_k: (WDesc, usize),
    final_v: (WDesc, usize),
    conv_s0: (WDesc, usize),
    conv_s1: (WDesc, usize),
    up0: (WDesc, usize),
    up_norm: (usize, usize),
    up1: (WDesc, usize),
}

struct Ws<B: Backend> {
    pixels: B::Buffer,
    x: B::Buffer,
    scratch: Vec<B::Buffer>,
    t1: B::Buffer,
    t2: B::Buffer,
    s0: B::Buffer,
    s1: B::Buffer,
    keys: B::Buffer,
}

pub struct Sam3<B: Backend> {
    pub cfg: Sam3Config,
    parents: Vec<B::Buffer>,
    parking: Parking<B>,
    params: Vec<B::Buffer>,
    patch: WDesc,
    /// The position table tiled over the grid, in window-major token order.
    pos: B::Buffer,
    ln_pre: (usize, usize),
    vit: Vec<VitL>,
    rope_window: B::Buffer,
    rope_global: B::Buffer,
    pos_window: Vec<u32>,
    pos_global: Vec<u32>,
    /// Raster pixel -> window-major token.
    unwindow: B::Buffer,
    /// 2x upsampling gathers: raster pixel of the doubled grid -> row of `[pixels * 4, c]`.
    shuffle: HashMap<usize, B::Buffer>,
    /// 3x3 im2col gathers per side: 9 rows per pixel, past-the-table ids for the padding.
    im2col: HashMap<usize, B::Buffer>,
    neck: Vec<Level>,
    dec: DecDev,
    /// Host weights of the decoder's token side (by binding).
    host: HashMap<String, Vec<f32>>,
    /// The image-wide positional encoding `[5184, 256]` and the no-memory embedding.
    img_pe: B::Buffer,
    no_mem: B::Buffer,
    /// Device bytes of the weights and constant tables.
    pub bytes: u64,
}

/// Rotary table of `positions` (x, y per token, fractional): per token `[cos(a_i), sin(a_i)]` for
/// pairs `i < 32`, `a_i = (i < 16 ? x : y) * 10000^(-2 (i % 16) / 32)` (velox's blocked 2D layout).
fn rope_table(xy: &[(f64, f64)], head_dim: usize) -> Vec<f32> {
    let half = head_dim / 2;
    let per = half / 2;
    let mut t = vec![0f32; xy.len() * head_dim];
    for (r, &(x, y)) in xy.iter().enumerate() {
        for i in 0..half {
            let p = if i < per { x } else { y };
            let freq = 10000f64.powf(-2.0 * (i % per) as f64 / half as f64);
            let (s, c) = (p * freq).sin_cos();
            t[r * head_dim + i] = c as f32;
            t[r * head_dim + half + i] = s as f32;
        }
    }
    t
}

impl<B: Backend> Sam3<B> {
    pub fn load(b: &B, art: &Artifact) -> Result<Self> {
        let comp = art
            .components()
            .get("sam3")
            .ok_or_else(|| Error::Unsupported("artifact has no sam3 component".into()))?;
        let cfg = Sam3Config::from_json(&comp["config"])?;
        let (h, inter, g, win) = (cfg.hidden, cfg.intermediate, cfg.grid(), cfg.window);
        let n = cfg.tokens();
        let mut l = Loader::new(b, art);
        let lin =
            |l: &mut Loader<'_, B>, w: &str, bias: &str, rows: usize| -> Result<(WDesc, usize)> {
                let d = l.matrix(w)?;
                if d.rows != rows {
                    return Err(Error::Config(format!(
                        "{w}: {} rows, expected {rows}",
                        d.rows
                    )));
                }
                Ok((d, l.param(bias, rows)?))
            };
        let patch = l.matrix("vit/patch")?;
        if patch.k != cfg.patch_k {
            return Err(Error::Config(format!(
                "vit/patch: k {} != {}",
                patch.k, cfg.patch_k
            )));
        }
        let pos_table = l.host_param("vit/pos", win * win * h)?;
        // Window-major tiling: the 24x24 table repeats per window, i.e. token t's row is t % 576.
        let mut pos_host = Vec::with_capacity(n * h);
        for _ in 0..(g / win) * (g / win) {
            pos_host.extend_from_slice(&pos_table);
        }
        let pos = b.upload(&pos_host)?;
        let ln_pre = (
            l.param("vit/ln_pre_weight", h)?,
            l.param("vit/ln_pre_bias", h)?,
        );
        let mut vit = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = |s: &str| format!("vit/layers/{i}/{s}");
            let norm = |l: &mut Loader<'_, B>, s: &str| -> Result<(usize, usize)> {
                Ok((
                    l.param(&p(&format!("{s}_weight")), h)?,
                    l.param(&p(&format!("{s}_bias")), h)?,
                ))
            };
            vit.push(VitL {
                norm1: norm(&mut l, "norm1")?,
                q: l.matrix(&p("attention/query"))?,
                k: l.matrix(&p("attention/key"))?,
                v: l.matrix(&p("attention/value"))?,
                q_bias: l.param(&p("attention/query_bias"), h)?,
                k_bias: l.param(&p("attention/key_bias"), h)?,
                v_bias: l.param(&p("attention/value_bias"), h)?,
                out: lin(
                    &mut l,
                    &p("attention/output"),
                    &p("attention/output_bias"),
                    h,
                )?,
                norm2: norm(&mut l, "norm2")?,
                fc1: lin(&mut l, &p("mlp/fc1"), &p("mlp/fc1_bias"), inter)?,
                fc2: lin(&mut l, &p("mlp/fc2"), &p("mlp/fc2_bias"), h)?,
            });
        }
        // Window-major order: token t = (wy, wx, ly, lx).
        let per_side = g / win;
        let mut local = Vec::with_capacity(n);
        let mut global = Vec::with_capacity(n);
        let mut raster_of = vec![0u32; n];
        for t in 0..n {
            let (w, r) = (t / (win * win), t % (win * win));
            let (wy, wx, ly, lx) = (w / per_side, w % per_side, r / win, r % win);
            let (y, x) = (wy * win + ly, wx * win + lx);
            local.push((lx as f64, ly as f64));
            let s = win as f64 / g as f64;
            global.push((x as f64 * s, y as f64 * s));
            raster_of[y * g + x] = t as u32;
        }
        let hd = cfg.head_dim();
        let rope_window = b.upload(&rope_table(&local, hd))?;
        let rope_global = b.upload(&rope_table(&global, hd))?;
        // Integer positions (axis-major) for backends that recompute from them; the tables above
        // are what a table-aware backend uses (exact for the windows, x / 3 for the global layers).
        let axis_major = |xy: &[(f64, f64)], scale: f64| -> Vec<u32> {
            let mut v: Vec<u32> = xy.iter().map(|p| (p.0 * scale).round() as u32).collect();
            v.extend(xy.iter().map(|p| (p.1 * scale).round() as u32));
            v
        };
        let pos_window = axis_major(&local, 1.0);
        let pos_global = axis_major(&global, 1.0);
        let as_f32 = |v: &[u32]| -> Vec<f32> { v.iter().map(|&u| f32::from_bits(u)).collect() };
        let unwindow = b.upload(&as_f32(&raster_of))?;
        let mut shuffle = HashMap::new();
        for side in [g, 2 * g] {
            let o = 2 * side;
            let mut v = Vec::with_capacity(o * o);
            for yy in 0..o {
                for xx in 0..o {
                    let p = (yy / 2) * side + xx / 2;
                    v.push((p * 4 + (yy % 2) * 2 + xx % 2) as u32);
                }
            }
            shuffle.insert(side, b.upload(&as_f32(&v))?);
        }
        let mut im2col = HashMap::new();
        for side in [g, 2 * g, 4 * g] {
            let mut v = Vec::with_capacity(side * side * 9);
            for y in 0..side as isize {
                for x in 0..side as isize {
                    for ky in -1..=1isize {
                        for kx in -1..=1isize {
                            let (iy, ix) = (y + ky, x + kx);
                            v.push(
                                if iy < 0 || ix < 0 || iy >= side as isize || ix >= side as isize {
                                    u32::MAX
                                } else {
                                    (iy as usize * side + ix as usize) as u32
                                },
                            );
                        }
                    }
                }
            }
            im2col.insert(side, b.upload(&as_f32(&v))?);
        }
        let fpn = cfg.fpn;
        let mut neck = Vec::new();
        for lv in 0..3 {
            let mut deconv = Vec::new();
            let mut cin = h;
            for j in 0..(2 - lv.min(2)) {
                let cout = cin / 2;
                let p = format!("neck/{lv}/dconv{j}");
                deconv.push(lin(&mut l, &p, &format!("{p}_bias"), 4 * cout)?);
                cin = cout;
            }
            let p = |s: &str| format!("neck/{lv}/{s}");
            neck.push(Level {
                deconv,
                conv1x1: lin(&mut l, &p("conv1x1"), &p("conv1x1_bias"), fpn)?,
                conv3x3: lin(&mut l, &p("conv3x3"), &p("conv3x3_bias"), fpn)?,
            });
        }
        let dn = |s: &str| format!("dec/{s}");
        let dlin = |l: &mut Loader<'_, B>, s: &str, rows: usize| -> Result<(WDesc, usize)> {
            let w = dn(&format!("{s}.weight"));
            let d = l.matrix(&w)?;
            if d.rows != rows {
                return Err(Error::Config(format!(
                    "{w}: {} rows, expected {rows}",
                    d.rows
                )));
            }
            Ok((d, l.param(&dn(&format!("{s}.bias")), rows)?))
        };
        let half = fpn / 2;
        let mut dec = DecDev {
            t2i_k: Vec::new(),
            t2i_v: Vec::new(),
            i2t_q: Vec::new(),
            i2t_out: Vec::new(),
            norm4: Vec::new(),
            final_k: dlin(&mut l, "transformer.final_attn_token_to_image.k_proj", half)?,
            final_v: dlin(&mut l, "transformer.final_attn_token_to_image.v_proj", half)?,
            conv_s0: dlin(&mut l, "conv_s0", fpn / 8)?,
            conv_s1: dlin(&mut l, "conv_s1", fpn / 4)?,
            up0: (
                l.matrix(&dn("output_upscaling.0.weight"))?,
                l.param(&dn("output_upscaling.0.weight_bias4"), fpn)?,
            ),
            up_norm: (
                l.param(&dn("output_upscaling.1.weight"), fpn / 4)?,
                l.param(&dn("output_upscaling.1.bias"), fpn / 4)?,
            ),
            up1: (
                l.matrix(&dn("output_upscaling.3.weight"))?,
                l.param(&dn("output_upscaling.3.weight_bias4"), fpn / 2)?,
            ),
        };
        for i in 0..2 {
            let p = |s: &str| format!("transformer.layers.{i}.{s}");
            dec.t2i_k
                .push(dlin(&mut l, &p("cross_attn_token_to_image.k_proj"), half)?);
            dec.t2i_v
                .push(dlin(&mut l, &p("cross_attn_token_to_image.v_proj"), half)?);
            dec.i2t_q
                .push(dlin(&mut l, &p("cross_attn_image_to_token.q_proj"), half)?);
            dec.i2t_out
                .push(dlin(&mut l, &p("cross_attn_image_to_token.out_proj"), fpn)?);
            dec.norm4.push((
                l.param(&dn(&p("norm4.weight")), fpn)?,
                l.param(&dn(&p("norm4.bias")), fpn)?,
            ));
        }
        // Host side: every dec/ and prompt/ binding, as f32.
        let mut host = HashMap::new();
        let names: Vec<String> = art.directory["bindings"]
            .as_object()
            .map(|m| {
                m.keys()
                    .filter(|k| k.starts_with("dec/") || k.starts_with("prompt/"))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        for name in names {
            let (id, _) = l.binding(&name)?;
            let len = match &art.object(&id).map(|o| o.kind.clone()) {
                Some(velox_weights::ObjectKind::Tensor { shape, .. }) => {
                    shape.iter().product::<u64>() as usize
                }
                _ => continue,
            };
            host.insert(name.clone(), l.host_param(&name, len)?);
        }
        let no_mem = b.upload(&host["dec/no_mem_embed"])?;
        // Image-wide positional encoding of the 72x72 grid (cell centres in 0-1).
        let gauss = &host["prompt/pe_layer.positional_encoding_gaussian_matrix"];
        let mut pe = Vec::with_capacity(n * fpn);
        for y in 0..g {
            for x in 0..g {
                pe.extend(pe_encode(
                    gauss,
                    (x as f32 + 0.5) / g as f32,
                    (y as f32 + 0.5) / g as f32,
                ));
            }
        }
        let img_pe = b.upload(&pe)?;
        let (parents, params, bytes) = l.finish();
        // Position, rotary, gather and positional-encoding tables.
        let gathers = n + 4 * n + 16 * n + 9 * (n + 4 * n + 16 * n);
        let tables = (n * h + 2 * n * hd + gathers + n * fpn) as u64 * 4;
        Ok(Sam3 {
            cfg,
            parents,
            parking: Parking::new(),
            params,
            patch,
            pos,
            ln_pre,
            vit,
            rope_window,
            rope_global,
            pos_window,
            pos_global,
            unwindow,
            shuffle,
            im2col,
            neck,
            dec,
            host,
            img_pe,
            no_mem,
            bytes: bytes + tables,
        })
    }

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

    fn linear_bias(
        &self,
        b: &B,
        x: &B::Buffer,
        w: &(WDesc, usize),
        y: &mut B::Buffer,
        m: usize,
    ) -> Result<()> {
        b.linear(x, &self.view(&w.0), y, m)?;
        b.add_bias(y, &self.params[w.1], m, w.0.rows)
    }

    fn vit_shape(&self, seqs: usize) -> VitShape {
        let c = &self.cfg;
        VitShape {
            tokens: c.tokens(),
            seqs,
            hidden: c.hidden,
            heads: c.heads,
            intermediate: c.intermediate,
            eps: 1e-6,
            gelu: GeluKind::Erf,
            rope: true,
        }
    }

    fn rope_shape(&self) -> RopePosShape {
        let c = &self.cfg;
        RopePosShape {
            tokens: c.tokens(),
            heads: c.heads,
            head_dim: c.head_dim(),
            rotary_dim: c.head_dim(),
            theta: 10000.0,
            axes: 2,
            layout: RopeLayout::Blocked,
        }
    }

    /// One run's activations (about 425 MB at 1008 px), freed when the run returns: on CUDA they
    /// come from and go back to the memory pool (`VELOX_POOL_KEEP_MIB`), where other requests
    /// reuse them.
    fn workspace(&self, b: &B) -> Result<Ws<B>> {
        let c = &self.cfg;
        let (n, h, g, fpn) = (c.tokens(), c.hidden, c.grid(), c.fpn);
        let scratch = b
            .vit_scratch(self.vit_shape(1))
            .iter()
            .map(|&len| b.alloc(len))
            .collect::<Result<Vec<_>>>()?;
        let big = 16 * n * fpn; // [288^2, 256]
        Ok(Ws {
            pixels: b.alloc(n * c.patch_k)?,
            x: b.alloc(n * h)?,
            scratch,
            t1: b.alloc(big.max(n * 2 * h))?,
            t2: b.alloc(big)?,
            s0: b.alloc(16 * g * g * fpn / 8)?,
            s1: b.alloc(4 * g * g * fpn / 4)?,
            keys: b.alloc(n * fpn)?,
        })
    }

    /// Rows `ids[offset..offset + count]` of `table` (`[rows, width]`, f32) into `out`; ids past
    /// the table give zero rows.
    #[allow(clippy::too_many_arguments)]
    fn gather(
        &self,
        b: &B,
        ids: &B::Buffer,
        offset: usize,
        count: usize,
        table: &B::Buffer,
        rows: usize,
        width: usize,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let view = WeightView {
            buf: table,
            format: WeightFormat::F32,
            parent_rows: rows,
            k: width,
            row_begin: 0,
            rows,
            act: Default::default(),
        };
        b.embed_from(ids, offset, count, &view, out)
    }

    /// A 3x3 convolution (padding 1) of `x` (`[side^2, 256]`, raster) into `y`, through `chunk`
    /// buffers `col` (im2col rows) and `acc` (GEMM output).
    #[allow(clippy::too_many_arguments)]
    fn conv3x3(
        &self,
        b: &B,
        w: &(WDesc, usize),
        side: usize,
        x: &B::Buffer,
        y: &mut B::Buffer,
        col: &mut B::Buffer,
        acc: &mut B::Buffer,
    ) -> Result<()> {
        let c = self.cfg.fpn;
        let px = side * side;
        let chunk = (b.len(col) / (9 * c)).min(b.len(acc) / c).min(px);
        let ids = &self.im2col[&side];
        let mut at = 0;
        while at < px {
            let m = chunk.min(px - at);
            self.gather(b, ids, at * 9, m * 9, x, px, c, col)?;
            self.linear_bias(b, col, w, acc, m)?;
            b.copy(acc, 0, y, at * c, m * c)?;
            at += m;
        }
        Ok(())
    }

    /// Masks for `pixels` (`[3, image, image]` f32, normalized to [-1, 1]) and a foreground point
    /// at (`px`, `py`) in model-input pixels (0..image). `dump` collects intermediate results.
    pub fn run(
        &self,
        b: &B,
        pixels: &[f32],
        px: f32,
        py: f32,
        mut dump: Option<&mut Dump>,
    ) -> Result<Sam3Masks> {
        let c = &self.cfg;
        let (n, h, g, win, s, fpn) = (c.tokens(), c.hidden, c.grid(), c.window, c.image, c.fpn);
        if pixels.len() != 3 * s * s {
            return Err(Error::Shape(format!(
                "sam3: {} pixel values, expected 3x{s}x{s}",
                pixels.len()
            )));
        }
        let mut ws = self.workspace(b)?;
        let ws = &mut ws;
        let t0 = std::time::Instant::now();
        let fetch = |b: &B,
                     name: &str,
                     buf: &B::Buffer,
                     len: usize,
                     dump: &mut Option<&mut Dump>|
         -> Result<()> {
            if let Some(d) = dump.as_deref_mut() {
                let mut v = vec![0f32; len];
                b.synchronize()?;
                b.download(buf, &mut v)?;
                d.push((name.to_string(), v));
            }
            Ok(())
        };

        // Patches in window-major order, (c, y, x) features, zero padded to patch_k.
        let (p, pk, per) = (c.patch, c.patch_k, g / win);
        let mut patches = vec![0f32; n * pk];
        for t in 0..n {
            let (w, r) = (t / (win * win), t % (win * win));
            let (gy, gx) = ((w / per) * win + r / win, (w % per) * win + r % win);
            let row = &mut patches[t * pk..];
            for ch in 0..3 {
                for yy in 0..p {
                    let src = (ch * s + gy * p + yy) * s + gx * p;
                    row[(ch * p + yy) * p..][..p].copy_from_slice(&pixels[src..src + p]);
                }
            }
        }
        b.write_at(&mut ws.pixels, 0, &patches)?;
        b.linear(&ws.pixels, &self.view(&self.patch), &mut ws.x, n)?;
        b.add(&mut ws.x, &self.pos, n * h)?;
        {
            let (tmp, _) = ws.scratch.split_at_mut(1);
            b.layer_norm(
                &ws.x,
                &self.params[self.ln_pre.0],
                &self.params[self.ln_pre.1],
                &mut tmp[0],
                n,
                h,
                1e-6,
            )?;
            b.copy(&tmp[0], 0, &mut ws.x, 0, n * h)?;
        }
        // Runs of windowed / global layers.
        let layers = self.vit_layers();
        let mut i = 0;
        while i < layers.len() {
            let is_global = c.global.contains(&i);
            let mut j = i + 1;
            while j < layers.len() && c.global.contains(&j) == is_global {
                j += 1;
            }
            let (table, positions, seqs) = if is_global {
                (&self.rope_global, &self.pos_global, 1)
            } else {
                (&self.rope_window, &self.pos_window, per * per)
            };
            let rope = VitRope {
                table,
                positions,
                shape: self.rope_shape(),
            };
            b.vit_layers_rope(
                &mut ws.x,
                &layers[i..j],
                self.vit_shape(seqs),
                rope,
                &mut ws.scratch,
            )?;
            i = j;
        }
        // Back to raster order: `r` (scratch 0) holds the encoder output for the neck.
        let (r, rest) = ws.scratch.split_at_mut(1);
        let r = &mut r[0];
        self.gather(b, &self.unwindow, 0, n, &ws.x, n, h, r)?;
        fetch(b, "vit_raster", r, n * h, &mut dump)?;
        b.synchronize()?;
        let t_vit = t0.elapsed().as_secs_f64() * 1e3;

        // Neck.
        let t1 = std::time::Instant::now();
        let (col, rest) = rest.split_at_mut(1);
        let (acc, _) = rest.split_at_mut(1);
        let (col, acc) = (&mut col[0], &mut acc[0]);
        for (lv, level) in self.neck.iter().enumerate() {
            let mut side = g;
            let mut width = h;
            // The source of this level's next op: the encoder output, then t1 / t2.
            let mut src_is_r = true;
            for (j, dc) in level.deconv.iter().enumerate() {
                let out = dc.0.rows; // 4 * cout
                if src_is_r {
                    self.linear_bias(b, r, dc, &mut ws.t1, side * side)?;
                } else {
                    self.linear_bias(b, &ws.t2, dc, &mut ws.t1, side * side)?;
                }
                if lv == 0 && j == 0 {
                    b.gelu(&mut ws.t1, side * side * out, GeluKind::Erf)?;
                }
                let cout = out / 4;
                self.gather(
                    b,
                    &self.shuffle[&side],
                    0,
                    4 * side * side,
                    &ws.t1,
                    4 * side * side,
                    cout,
                    &mut ws.t2,
                )?;
                side *= 2;
                width = cout;
                src_is_r = false;
            }
            let px = side * side;
            if src_is_r {
                self.linear_bias(b, r, &level.conv1x1, &mut ws.t1, px)?;
            } else {
                self.linear_bias(b, &ws.t2, &level.conv1x1, &mut ws.t1, px)?;
            }
            let _ = width;
            self.conv3x3(b, &level.conv3x3, side, &ws.t1, &mut ws.t2, col, acc)?;
            fetch(b, &format!("neck{lv}_hwc"), &ws.t2, px * fpn, &mut dump)?;
            match lv {
                0 => self.linear_bias(b, &ws.t2, &self.dec.conv_s0, &mut ws.s0, px)?,
                1 => self.linear_bias(b, &ws.t2, &self.dec.conv_s1, &mut ws.s1, px)?,
                _ => {
                    b.copy(&ws.t2, 0, &mut ws.keys, 0, px * fpn)?;
                    b.add_bias(&mut ws.keys, &self.no_mem, px, fpn)?;
                }
            }
        }
        fetch(b, "s0_hwc", &ws.s0, 16 * n * fpn / 8, &mut dump)?;
        fetch(b, "s1_hwc", &ws.s1, 4 * n * fpn / 4, &mut dump)?;
        b.synchronize()?;
        let t_neck = t1.elapsed().as_secs_f64() * 1e3;

        // Decoder.
        let t2 = std::time::Instant::now();
        let out = self.decode(b, ws, px / s as f32, py / s as f32, &mut dump)?;
        let t_dec = t2.elapsed().as_secs_f64() * 1e3;
        Ok(Sam3Masks {
            ms: [t_vit, t_neck, t_dec],
            ..out
        })
    }

    fn vit_layers(&self) -> Vec<VitLayer<'_, B::Buffer>> {
        let p = |i: usize| &self.params[i];
        self.vit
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

    fn hw(&self, name: &str) -> &[f32] {
        self.host
            .get(&format!("dec/{name}"))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// The mask decoder for a point at (`u`, `v`) in 0-1 of the model input (pixel centres
    /// included by the caller), over `ws.keys` (image embedding + no-memory) and `ws.s0` / `s1`.
    fn decode(
        &self,
        b: &B,
        ws: &mut Ws<B>,
        u: f32,
        v: f32,
        dump: &mut Option<&mut Dump>,
    ) -> Result<Sam3Masks> {
        let c = &self.cfg;
        let (n, g, fpn) = (c.tokens(), c.grid(), c.fpn);
        let half = fpn / 2;
        let hp = |k: &str| {
            self.host
                .get(&format!("prompt/{k}"))
                .map(Vec::as_slice)
                .unwrap_or(&[])
        };
        // Prompt: the point (label 1) and a padding point (label -1).
        let mut point = pe_encode(hp("pe_layer.positional_encoding_gaussian_matrix"), u, v);
        point
            .iter_mut()
            .zip(hp("point_embeddings.1.weight"))
            .for_each(|(a, &e)| *a += e);
        let mut tokens: Vec<f32> = Vec::with_capacity(8 * fpn);
        tokens.extend_from_slice(self.hw("obj_score_token.weight"));
        tokens.extend_from_slice(self.hw("iou_token.weight"));
        tokens.extend_from_slice(self.hw("mask_tokens.weight"));
        tokens.extend_from_slice(&point);
        tokens.extend_from_slice(hp("not_a_point_embed.weight"));
        let nt = tokens.len() / fpn;
        // Dense prompt: no mask -> no_mask_embed on every key.
        let nme = b.upload(hp("no_mask_embed.weight"))?;
        b.add_bias(&mut ws.keys, &nme, n, fpn)?;

        let (sc, rest) = ws.scratch.split_at_mut(1);
        let (kk, rest) = rest.split_at_mut(1);
        let (vv, rest) = rest.split_at_mut(1);
        let (qi, rest) = rest.split_at_mut(1);
        let (o, _) = rest.split_at_mut(1);
        let (sc, kk, vv, qi, o) = (&mut sc[0], &mut kk[0], &mut vv[0], &mut qi[0], &mut o[0]);
        let mut q = tokens.clone();
        let trace = std::env::var_os("VELOX_SAM3_TRACE").is_some();
        let tick = std::cell::Cell::new(std::time::Instant::now());
        let lap = |what: &str| {
            if trace {
                let _ = b.synchronize();
                eprintln!(
                    "  {what}: {:.2} ms",
                    tick.get().elapsed().as_secs_f64() * 1e3
                );
                tick.set(std::time::Instant::now());
            }
        };
        let down = |b: &B, buf: &B::Buffer, len: usize| -> Result<Vec<f32>> {
            let mut h = vec![0f32; len];
            b.download(buf, &mut h)?;
            Ok(h)
        };
        // token -> image: keys (+pe) and values of the image on the device, the rest here.
        let t2i = |b: &B,
                   q: &[f32],
                   keys: &B::Buffer,
                   kw: &(WDesc, usize),
                   vw: &(WDesc, usize),
                   pre: &str,
                   sc: &mut B::Buffer,
                   kk: &mut B::Buffer,
                   vv: &mut B::Buffer|
         -> Result<Vec<f32>> {
            b.copy(keys, 0, sc, 0, n * fpn)?;
            b.add(sc, &self.img_pe, n * fpn)?;
            self.linear_bias(b, sc, kw, kk, n)?;
            self.linear_bias(b, keys, vw, vv, n)?;
            b.synchronize()?;
            let (kh, vh) = (down(b, kk, n * half)?, down(b, vv, n * half)?);
            lap("t2i device+download");
            let qq: Vec<f32> = q.iter().zip(&tokens).map(|(a, t)| a + t).collect();
            let qh = host_linear(
                &qq,
                self.hw(&format!("{pre}q_proj.weight")),
                self.hw(&format!("{pre}q_proj.bias")),
                nt,
            );
            let a = host_attention(&qh, &kh, &vh, nt, n, 8);
            let r = host_linear(
                &a,
                self.hw(&format!("{pre}out_proj.weight")),
                self.hw(&format!("{pre}out_proj.bias")),
                nt,
            );
            lap("t2i host");
            Ok(r)
        };
        for i in 0..2 {
            let pre = |s: &str| format!("transformer.layers.{i}.{s}");
            // Self-attention of the tokens (the first layer without positional terms).
            let (qin, kin): (Vec<f32>, Vec<f32>) = if i == 0 {
                (q.clone(), q.clone())
            } else {
                let a: Vec<f32> = q.iter().zip(&tokens).map(|(a, t)| a + t).collect();
                (a.clone(), a)
            };
            let sa = |w: &str| self.hw(&pre(&format!("self_attn.{w}"))).to_vec();
            let qh = host_linear(&qin, &sa("q_proj.weight"), &sa("q_proj.bias"), nt);
            let kh = host_linear(&kin, &sa("k_proj.weight"), &sa("k_proj.bias"), nt);
            let vh = host_linear(&q, &sa("v_proj.weight"), &sa("v_proj.bias"), nt);
            let a = host_attention(&qh, &kh, &vh, nt, nt, 8);
            let a = host_linear(&a, &sa("out_proj.weight"), &sa("out_proj.bias"), nt);
            q = if i == 0 {
                a
            } else {
                q.iter().zip(&a).map(|(x, y)| x + y).collect()
            };
            host_ln(
                &mut q,
                self.hw(&pre("norm1.weight")),
                self.hw(&pre("norm1.bias")),
                1e-5,
            );
            let a = t2i(
                b,
                &q,
                &ws.keys,
                &self.dec.t2i_k[i],
                &self.dec.t2i_v[i],
                &pre("cross_attn_token_to_image."),
                sc,
                kk,
                vv,
            )?;
            q.iter_mut().zip(&a).for_each(|(x, y)| *x += y);
            host_ln(
                &mut q,
                self.hw(&pre("norm2.weight")),
                self.hw(&pre("norm2.bias")),
                1e-5,
            );
            let mut m = host_linear(
                &q,
                self.hw(&pre("mlp.lin1.weight")),
                self.hw(&pre("mlp.lin1.bias")),
                nt,
            );
            m.iter_mut().for_each(|x| *x = x.max(0.0));
            let m = host_linear(
                &m,
                self.hw(&pre("mlp.lin2.weight")),
                self.hw(&pre("mlp.lin2.bias")),
                nt,
            );
            q.iter_mut().zip(&m).for_each(|(x, y)| *x += y);
            host_ln(
                &mut q,
                self.hw(&pre("norm3.weight")),
                self.hw(&pre("norm3.bias")),
                1e-5,
            );
            lap("mlp host");
            // image -> token: queries from the image (+pe) on the device, attention here.
            b.copy(&ws.keys, 0, sc, 0, n * fpn)?;
            b.add(sc, &self.img_pe, n * fpn)?;
            self.linear_bias(b, sc, &self.dec.i2t_q[i], qi, n)?;
            b.synchronize()?;
            let qh = down(b, qi, n * half)?;
            let p2 = |w: &str| {
                self.hw(&pre(&format!("cross_attn_image_to_token.{w}")))
                    .to_vec()
            };
            let qt: Vec<f32> = q.iter().zip(&tokens).map(|(a, t)| a + t).collect();
            let kt = host_linear(&qt, &p2("k_proj.weight"), &p2("k_proj.bias"), nt);
            let vt = host_linear(&q, &p2("v_proj.weight"), &p2("v_proj.bias"), nt);
            lap("i2t device+download");
            let a = host_attention(&qh, &kt, &vt, n, nt, 8);
            lap("i2t host");
            b.write_at(kk, 0, &a)?;
            self.linear_bias(b, kk, &self.dec.i2t_out[i], o, n)?;
            b.add(&mut ws.keys, o, n * fpn)?;
            let (w4, b4) = self.dec.norm4[i];
            b.layer_norm(
                &ws.keys,
                &self.params[w4],
                &self.params[b4],
                sc,
                n,
                fpn,
                1e-5,
            )?;
            b.copy(sc, 0, &mut ws.keys, 0, n * fpn)?;
            lap("i2t out+norm");
        }
        let a = t2i(
            b,
            &q,
            &ws.keys,
            &self.dec.final_k,
            &self.dec.final_v,
            "transformer.final_attn_token_to_image.",
            sc,
            kk,
            vv,
        )?;
        q.iter_mut().zip(&a).for_each(|(x, y)| *x += y);
        host_ln(
            &mut q,
            self.hw("transformer.norm_final_attn.weight"),
            self.hw("transformer.norm_final_attn.bias"),
            1e-5,
        );
        if let Some(d) = dump.as_deref_mut() {
            d.push(("dec_q".into(), q.clone()));
            d.push(("dec_k".into(), down(b, &ws.keys, n * fpn)?));
        }

        // Upscaling: 72 -> 144 (+ s1, layer norm, gelu) -> 288 (+ s0, gelu).
        let (c1, c2) = (fpn / 4, fpn / 8);
        self.linear_bias(b, &ws.keys, &self.dec.up0, &mut ws.t1, n)?;
        self.gather(
            b,
            &self.shuffle[&g],
            0,
            4 * n,
            &ws.t1,
            4 * n,
            c1,
            &mut ws.t2,
        )?;
        b.add(&mut ws.t2, &ws.s1, 4 * n * c1)?;
        b.layer_norm(
            &ws.t2,
            &self.params[self.dec.up_norm.0],
            &self.params[self.dec.up_norm.1],
            &mut ws.t1,
            4 * n,
            c1,
            1e-6,
        )?;
        b.gelu(&mut ws.t1, 4 * n * c1, GeluKind::Erf)?;
        self.linear_bias(b, &ws.t1, &self.dec.up1, &mut ws.t2, 4 * n)?;
        self.gather(
            b,
            &self.shuffle[&(2 * g)],
            0,
            16 * n,
            &ws.t2,
            16 * n,
            c2,
            &mut ws.t1,
        )?;
        b.add(&mut ws.t1, &ws.s0, 16 * n * c2)?;
        b.gelu(&mut ws.t1, 16 * n * c2, GeluKind::Erf)?;
        if let Some(d) = dump.as_deref_mut() {
            d.push(("up_hwc".into(), down(b, &ws.t1, 16 * n * c2)?));
        }
        // Hypernetwork MLPs of the four mask tokens -> [4, 32], then masks = up . hyper^T.
        let mut hyper = Vec::with_capacity(4 * c2);
        for t in 0..4 {
            let row = &q[(2 + t) * fpn..(3 + t) * fpn];
            hyper.extend(host_mlp3(
                row,
                &|k: &str| {
                    self.hw(&format!("output_hypernetworks_mlps.{t}.{k}"))
                        .to_vec()
                },
                false,
            ));
        }
        lap("upscale");
        let hyper_buf = b.upload(&hyper)?;
        let hv = WeightView {
            buf: &hyper_buf,
            format: WeightFormat::F32,
            parent_rows: 4,
            k: c2,
            row_begin: 0,
            rows: 4,
            act: Default::default(),
        };
        b.linear(&ws.t1, &hv, &mut ws.t2, 16 * n)?;
        b.synchronize()?;
        let flat = down(b, &ws.t2, 16 * n * 4)?;
        let side = 4 * g;
        let masks: Vec<Vec<f32>> = (0..4)
            .map(|m| (0..side * side).map(|p| flat[p * 4 + m]).collect())
            .collect();
        let iou_v = host_mlp3(
            &q[fpn..2 * fpn],
            &|k: &str| self.hw(&format!("iou_prediction_head.{k}")).to_vec(),
            true,
        );
        let obj = host_mlp3(
            &q[..fpn],
            &|k: &str| self.hw(&format!("pred_obj_score_head.{k}")).to_vec(),
            false,
        );
        lap("masks");
        let mut iou = [0f32; 4];
        iou.copy_from_slice(&iou_v[..4]);
        Ok(Sam3Masks {
            side,
            masks,
            iou,
            object_score: obj[0],
            ms: [0.0; 3],
        })
    }
}

/// SAM's random-Fourier positional encoding of a point in 0-1: `[sin(2 pi c), cos(2 pi c)]`
/// with `c = (2p - 1) . G` (`G` is `[2, 128]`).
fn pe_encode(gauss: &[f32], x: f32, y: f32) -> Vec<f32> {
    let k = gauss.len() / 2;
    let (cx, cy) = (2.0 * x - 1.0, 2.0 * y - 1.0);
    let c: Vec<f32> = (0..k)
        .map(|j| 2.0 * std::f32::consts::PI * (cx * gauss[j] + cy * gauss[k + j]))
        .collect();
    c.iter()
        .map(|v| v.sin())
        .chain(c.iter().map(|v| v.cos()))
        .collect()
}

/// A dot product in eight independent lanes, so the compiler can vectorise it (a plain
/// float `sum()` is a strictly ordered chain).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca
        .remainder()
        .iter()
        .zip(cb.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in ca.zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// `x [m, k] . w^T + b` with `w [n, k]`.
fn host_linear(x: &[f32], w: &[f32], b: &[f32], m: usize) -> Vec<f32> {
    let n = b.len();
    let k = x.len() / m.max(1);
    let mut y = vec![0f32; m * n];
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        for o in 0..n {
            let wr = &w[o * k..(o + 1) * k];
            y[r * n + o] = b[o] + dot(xr, wr);
        }
    }
    y
}

fn host_ln(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let d = w.len();
    for row in x.chunks_mut(d) {
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for (j, v) in row.iter_mut().enumerate() {
            *v = (*v - mean) * inv * w[j] + b[j];
        }
    }
}

/// Softmax attention of `nq` queries over `nk` keys, `heads` heads (rows `[n, heads * d]`),
/// one thread per head.
fn host_attention(q: &[f32], k: &[f32], v: &[f32], nq: usize, nk: usize, heads: usize) -> Vec<f32> {
    let width = q.len() / nq;
    let d = width / heads;
    let scale = 1.0 / (d as f32).sqrt();
    let per_head: Vec<Vec<f32>> = std::thread::scope(|sc| {
        let jobs: Vec<_> = (0..heads)
            .map(|h| {
                sc.spawn(move || {
                    let mut out = vec![0f32; nq * d];
                    let mut s = vec![0f32; nk];
                    for i in 0..nq {
                        let qi = &q[i * width + h * d..][..d];
                        let mut m = f32::NEG_INFINITY;
                        for (j, sj) in s.iter_mut().enumerate() {
                            *sj = dot(qi, &k[j * width + h * d..][..d]) * scale;
                            m = m.max(*sj);
                        }
                        let mut z = 0f32;
                        s.iter_mut().for_each(|x| {
                            *x = (*x - m).exp();
                            z += *x;
                        });
                        let rz = 1.0 / z;
                        let o = &mut out[i * d..][..d];
                        for (j, &p) in s.iter().enumerate() {
                            let w = p * rz;
                            o.iter_mut()
                                .zip(&v[j * width + h * d..][..d])
                                .for_each(|(a, b)| *a += w * b);
                        }
                    }
                    out
                })
            })
            .collect();
        jobs.into_iter()
            .map(|j| j.join().expect("attention thread"))
            .collect()
    });
    let mut out = vec![0f32; nq * width];
    for (h, ph) in per_head.iter().enumerate() {
        for i in 0..nq {
            out[i * width + h * d..][..d].copy_from_slice(&ph[i * d..][..d]);
        }
    }
    out
}

/// A 3-layer MLP (ReLU between), optional sigmoid on the output.
fn host_mlp3(x: &[f32], w: &dyn Fn(&str) -> Vec<f32>, sigmoid: bool) -> Vec<f32> {
    let mut h = host_linear(x, &w("layers.0.weight"), &w("layers.0.bias"), 1);
    h.iter_mut().for_each(|v| *v = v.max(0.0));
    let mut h = host_linear(&h, &w("layers.1.weight"), &w("layers.1.bias"), 1);
    h.iter_mut().for_each(|v| *v = v.max(0.0));
    let mut y = host_linear(&h, &w("layers.2.weight"), &w("layers.2.bias"), 1);
    if sigmoid {
        y.iter_mut().for_each(|v| *v = 1.0 / (1.0 + (-*v).exp()));
    }
    y
}

impl<B: Backend> Sam3<B> {
    /// The aimed object's outline for an RGB8 image and a point (fractions of the image, 0..1),
    /// in depth-measure-service's `/segment_measure` answer: of the three multimask candidates,
    /// the most confident covering 0.3-60% of the frame (all three when none does); the contour
    /// in fractions of the image (4 decimals). Runs the device: one caller at a time.
    pub fn segment_point(
        &self,
        b: &B,
        rgb: &[u8],
        w: usize,
        h: usize,
        point: (f32, f32),
    ) -> Result<Value> {
        let t0 = std::time::Instant::now();
        let side = self.cfg.image;
        let pixels = preprocess(rgb, w, h, side)?;
        // The point in image pixels, then in model-input pixels (+0.5: the pixel's centre).
        let (u, v) = (point.0 * (w as f32 - 1.0), point.1 * (h as f32 - 1.0));
        let (px, py) = (u * side as f32 / w as f32 + 0.5, v * side as f32 / h as f32 + 0.5);
        let out = self.run(b, &pixels, px, py, None)?;
        let t1 = std::time::Instant::now();
        let full: Vec<Vec<bool>> = out.masks[1..]
            .iter()
            .map(|l| upsample_mask(l, out.side, w, h))
            .collect();
        let areas: Vec<f32> = full
            .iter()
            .map(|mk| mk.iter().filter(|&&x| x).count() as f32 / mk.len() as f32)
            .collect();
        let ious = &out.iou[1..];
        let mut ok: Vec<usize> = (0..3).filter(|&i| (0.003..=0.6).contains(&areas[i])).collect();
        if ok.is_empty() {
            ok = vec![0, 1, 2];
        }
        let best = *ok
            .iter()
            .max_by(|&&x, &&y| ious[x].total_cmp(&ious[y]))
            .expect("non-empty");
        let mask = &full[best];
        let edge = (0..w).any(|x| mask[x] || mask[(h - 1) * w + x])
            || (0..h).any(|y| mask[y * w] || mask[y * w + w - 1]);
        let pts = contour(mask, w, h, 0.004);
        let round4 = |x: f32| (f64::from(x) * 1e4).round() / 1e4;
        let round3 = |x: f32| (f64::from(x) * 1e3).round() / 1e3;
        let poly: Vec<Value> = pts
            .iter()
            .map(|&(x, y)| {
                serde_json::json!([round4(x / (w as f32 - 1.0)), round4(y / (h as f32 - 1.0))])
            })
            .collect();
        let total = t0.elapsed().as_secs_f64() * 1e3;
        Ok(serde_json::json!({
            "contour": poly,
            "iou": round3(ious[best]),
            "ious": ious.iter().map(|&x| round3(x)).collect::<Vec<_>>(),
            "area": round4(areas[best]),
            "partial": edge,
            "method": "none",
            "ms": {
                "sam": total.round(), "depth": 0, "total": total.round(),
                "vit": out.ms[0].round(), "neck": out.ms[1].round(), "decoder": out.ms[2].round(),
                "post": (t1.elapsed().as_secs_f64() * 1e3).round(),
            },
        }))
    }
}

/// Model input from an RGB8 image: resized to `side x side` (bilinear, as PIL), `(v / 255 - 0.5) /
/// 0.5`, channels first.
pub fn preprocess(rgb: &[u8], w: usize, h: usize, side: usize) -> Result<Vec<f32>> {
    if rgb.len() != w * h * 3 || w == 0 || h == 0 {
        return Err(Error::Shape(format!(
            "image {w}x{h} with {} bytes",
            rgb.len()
        )));
    }
    let f: Vec<f32> = rgb.iter().map(|&v| f32::from(v)).collect();
    let r = crate::fgclip2::aa_resize(&f, h, w, 3, side, side);
    let mut out = vec![0f32; 3 * side * side];
    for (p, px) in r.chunks_exact(3).enumerate() {
        for ch in 0..3 {
            out[ch * side * side + p] = (px[ch].round().clamp(0.0, 255.0) / 255.0 - 0.5) / 0.5;
        }
    }
    Ok(out)
}

/// Bilinear (align_corners=False) upsampling of a `side x side` logit map to `w x h`, thresholded
/// at 0: the mask at the image's size.
pub fn upsample_mask(logits: &[f32], side: usize, w: usize, h: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    let (sx, sy) = (side as f32 / w as f32, side as f32 / h as f32);
    let max = side as f32 - 1.0;
    for y in 0..h {
        let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, max);
        let (y0, ty) = (fy.floor() as usize, fy - fy.floor());
        let y1 = (y0 + 1).min(side - 1);
        for x in 0..w {
            let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, max);
            let (x0, tx) = (fx.floor() as usize, fx - fx.floor());
            let x1 = (x0 + 1).min(side - 1);
            let a = logits[y0 * side + x0] * (1.0 - tx) + logits[y0 * side + x1] * tx;
            let c = logits[y1 * side + x0] * (1.0 - tx) + logits[y1 * side + x1] * tx;
            out[y * w + x] = a * (1.0 - ty) + c * ty > 0.0;
        }
    }
    out
}

/// The outline of the mask's largest 8-connected region (Moore boundary tracing), simplified by
/// Douglas-Peucker at `eps_frac` of its perimeter, as pixel coordinates.
pub fn contour(mask: &[bool], w: usize, h: usize, eps_frac: f32) -> Vec<(f32, f32)> {
    // Largest component.
    let mut label = vec![0u32; w * h];
    let (mut best, mut best_n, mut next) = (0u32, 0usize, 0u32);
    let mut stack = Vec::new();
    for start in 0..w * h {
        if !mask[start] || label[start] != 0 {
            continue;
        }
        next += 1;
        label[start] = next;
        stack.push(start);
        let mut count = 0;
        while let Some(p) = stack.pop() {
            count += 1;
            let (x, y) = ((p % w) as isize, (p / w) as isize);
            for dy in -1..=1isize {
                for dx in -1..=1isize {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                        continue;
                    }
                    let q = ny as usize * w + nx as usize;
                    if mask[q] && label[q] == 0 {
                        label[q] = next;
                        stack.push(q);
                    }
                }
            }
        }
        if count > best_n {
            best_n = count;
            best = next;
        }
    }
    if best_n == 0 {
        return Vec::new();
    }
    let inside = |x: isize, y: isize| {
        x >= 0
            && y >= 0
            && x < w as isize
            && y < h as isize
            && label[y as usize * w + x as usize] == best
    };
    let first = label.iter().position(|&l| l == best).expect("non-empty");
    let start = ((first % w) as isize, (first / w) as isize);
    // Moore neighbourhood, clockwise from west.
    const DIRS: [(isize, isize); 8] = [
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
    ];
    let mut pts = vec![start];
    let mut cur = start;
    // Direction from `cur` to the pixel it was entered from: `start` is entered from the west
    // (the raster scan found nothing left of it or above it).
    let mut back = 0usize;
    for _ in 0..4 * best_n + 8 {
        // Radial sweep: clockwise from just past the pixel we came from.
        let mut found = None;
        for i in 1..=8 {
            let d = (back + i) % 8;
            let (nx, ny) = (cur.0 + DIRS[d].0, cur.1 + DIRS[d].1);
            if inside(nx, ny) {
                found = Some((d, (nx, ny)));
                break;
            }
        }
        let Some((d, nxt)) = found else { break }; // a single pixel
                                                   // Jacob's stop: back at the start, about to retrace the first step.
        if cur == start && pts.len() > 2 && nxt == pts[1] {
            break;
        }
        back = (d + 4) % 8;
        cur = nxt;
        if cur != start {
            pts.push(cur);
        }
    }
    let perim: f32 = pts
        .iter()
        .zip(pts.iter().cycle().skip(1))
        .map(|(a, b)| (((a.0 - b.0).pow(2) + (a.1 - b.1).pow(2)) as f32).sqrt())
        .sum();
    let fp: Vec<(f32, f32)> = pts.iter().map(|&(x, y)| (x as f32, y as f32)).collect();
    simplify_closed(&fp, eps_frac * perim)
}

fn simplify_closed(p: &[(f32, f32)], eps: f32) -> Vec<(f32, f32)> {
    if p.len() < 4 {
        return p.to_vec();
    }
    // Split at the point farthest from the first, simplify both halves.
    let far = (1..p.len())
        .max_by(|&a, &b| {
            let da = (p[a].0 - p[0].0).powi(2) + (p[a].1 - p[0].1).powi(2);
            let db = (p[b].0 - p[0].0).powi(2) + (p[b].1 - p[0].1).powi(2);
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0);
    let mut a = dp(&p[..=far], eps);
    let mut tail: Vec<(f32, f32)> = p[far..].to_vec();
    tail.push(p[0]);
    let b = dp(&tail, eps);
    a.pop();
    a.extend(&b[..b.len() - 1]);
    a
}

fn dp(p: &[(f32, f32)], eps: f32) -> Vec<(f32, f32)> {
    if p.len() < 3 {
        return p.to_vec();
    }
    let (a, b) = (p[0], p[p.len() - 1]);
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len = (dx * dx + dy * dy).sqrt();
    let (mut idx, mut dmax) = (0, 0f32);
    for (i, q) in p.iter().enumerate().take(p.len() - 1).skip(1) {
        let d = if len > 0.0 {
            ((q.0 - a.0) * dy - (q.1 - a.1) * dx).abs() / len
        } else {
            ((q.0 - a.0).powi(2) + (q.1 - a.1).powi(2)).sqrt()
        };
        if d > dmax {
            dmax = d;
            idx = i;
        }
    }
    if dmax > eps {
        let mut l = dp(&p[..=idx], eps);
        let r = dp(&p[idx..], eps);
        l.pop();
        l.extend(r);
        l
    } else {
        vec![a, b]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contour_of_a_square_is_its_corners() {
        let (w, h) = (20, 20);
        let mut m = vec![false; w * h];
        for y in 5..15 {
            for x in 4..12 {
                m[y * w + x] = true;
            }
        }
        let c = contour(&m, w, h, 0.004);
        assert_eq!(c.len(), 4, "{c:?}");
        for p in [(4.0, 5.0), (11.0, 5.0), (11.0, 14.0), (4.0, 14.0)] {
            assert!(c.contains(&p), "{c:?}");
        }
    }

    #[test]
    fn rope_table_rotates_x_then_y() {
        let t = rope_table(&[(1.0, 2.0)], 64);
        assert!((t[0] - 1f32.cos()).abs() < 1e-6);
        assert!((t[16] - 2f32.cos()).abs() < 1e-6);
        assert!((t[32] - 1f32.sin()).abs() < 1e-6);
    }
}
