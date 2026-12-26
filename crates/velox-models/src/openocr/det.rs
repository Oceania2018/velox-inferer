//! The detector network: HGNetV2-B4 truncated at stride 16 with two deformable adapters, one FPN
//! level, and a polygon head at stride 4. Features are NHWC.

use std::path::Path;

use velox_core::backend::Copy2dShape;
use velox_core::{
    Activation, Backend, Conv2dShape, DeformShape, Error, Result, UpsampleShape, WeightFormat,
};

use super::{Conv, Linear, Loader};

/// Polygon coefficients per location.
pub const COEFFICIENTS: usize = 14;
/// Head cells per input pixel, per axis.
pub const STRIDE: usize = 4;

/// (in, mid, out channels, blocks, downsample, light layers, kernel); six layers per block.
const STAGES: [(usize, usize, usize, usize, bool, bool, usize); 3] = [
    (48, 48, 128, 1, false, false, 3),
    (128, 96, 512, 1, true, false, 3),
    (512, 192, 1024, 3, true, true, 5),
];
const LAYERS: usize = 6;
const NECK: usize = 256;
const HEAD: usize = 32;

/// An activation map: NHWC, one image.
struct Map<B: Backend> {
    buf: B::Buffer,
    h: usize,
    w: usize,
    c: usize,
}

impl<B: Backend> Map<B> {
    fn alloc(b: &B, h: usize, w: usize, c: usize) -> Result<Self> {
        Ok(Map {
            buf: b.alloc(h * w * c)?,
            h,
            w,
            c,
        })
    }

    fn len(&self) -> usize {
        self.h * self.w * self.c
    }

    fn relu(self, b: &B) -> Result<Self> {
        let mut y = Map::alloc(b, self.h, self.w, self.c)?;
        b.activate(&self.buf, &mut y.buf, Activation::Relu, self.len())?;
        Ok(y)
    }
}

/// A convolution with its folded batch norm; 1x1 kernels run as dense layers.
enum Layer<B: Backend> {
    Point(Linear<B>),
    Spatial {
        conv: Conv<B>,
        stride: usize,
        pad: usize,
        pad_end: usize,
    },
}

impl<B: Backend> Layer<B> {
    fn run(&self, b: &B, x: &Map<B>) -> Result<Map<B>> {
        match self {
            Layer::Point(linear) => {
                let mut y = Map::alloc(b, x.h, x.w, linear.out)?;
                linear.run(b, &x.buf, &mut y.buf, x.h * x.w)?;
                Ok(y)
            }
            Layer::Spatial {
                conv,
                stride,
                pad,
                pad_end,
            } => {
                let shape = Conv2dShape {
                    images: 1,
                    h: x.h,
                    w: x.w,
                    c_in: conv.c_in,
                    c_out: conv.c_out,
                    kernel: conv.kernel,
                    stride: [*stride; 2],
                    pad: [*pad; 2],
                    pad_end: [*pad_end; 2],
                    groups: conv.groups,
                };
                let mut y = Map::alloc(b, shape.out_h(), shape.out_w(), shape.c_out)?;
                conv.apply(b, &x.buf, &mut y.buf, shape)?;
                Ok(y)
            }
        }
    }
}

struct DenseBlock<B: Backend> {
    /// A light layer is a pointwise then a depthwise layer; a plain one has no second half.
    layers: Vec<(Layer<B>, Option<Layer<B>>)>,
    /// The 1x1 convolution over the input and every layer's output side by side, as one matrix
    /// per part (the first carries the bias): each output is added in as it is made, so the
    /// concatenation never exists.
    squeeze: Vec<Linear<B>>,
    excite: Layer<B>,
}

struct Adapter<B: Backend> {
    reduce: Layer<B>,
    offsets: Layer<B>,
    /// The deformable convolution's kernel as a dense layer over the sampled taps, with the
    /// following batch norm folded in.
    deform: Linear<B>,
    expand: Layer<B>,
}

struct Stage<B: Backend> {
    downsample: Option<Layer<B>>,
    blocks: Vec<DenseBlock<B>>,
    adapter: Option<Adapter<B>>,
}

/// The head's maps on the host, `[h, w]` cells (`coefficients`: `[h, w, COEFFICIENTS]`).
pub struct DetOutput {
    pub h: usize,
    pub w: usize,
    pub dense: Vec<f32>,
    pub sparse: Vec<f32>,
    pub coefficients: Vec<f32>,
}

pub struct OpenOcrDet<B: Backend> {
    stem: [Layer<B>; 5],
    stages: Vec<Stage<B>>,
    lateral: Layer<B>,
    fpn: Layer<B>,
    shared: [Layer<B>; 2],
    cls_dense: Layer<B>,
    cls_sparse: Layer<B>,
    reg_sparse: Layer<B>,
    /// `[COEFFICIENTS, 2 * points]`: polygon offsets per coefficient.
    basis: Vec<f32>,
}

impl<B: Backend> OpenOcrDet<B> {
    /// Loads `<dir>/model.safetensors` (the repository's `det`).
    pub fn load(b: &B, dir: &Path) -> Result<Self> {
        let l = Loader::open(b, dir)?;
        let stem_at = "model.backbone.features.stem";
        let stem_layer = |name: &str, out, inp, k, stride, pad, pad_end| {
            let p = format!("{stem_at}.{name}");
            bn_layer(&l, &p, out, inp, k, 1, stride, pad, pad_end)
        };
        let stem = [
            stem_layer("stem1", 32, 3, 3, 2, 1, 1)?,
            // The 2x2 convolutions pad the last row and column only.
            stem_layer("stem2a", 16, 32, 2, 1, 0, 1)?,
            stem_layer("stem2b", 32, 16, 2, 1, 0, 1)?,
            stem_layer("stem3", 32, 64, 3, 2, 1, 1)?,
            stem_layer("stem4", 48, 32, 1, 1, 0, 0)?,
        ];

        let mut stages = Vec::with_capacity(STAGES.len());
        for (s, &(inp, mid, out, blocks, down, light, k)) in STAGES.iter().enumerate() {
            let at = format!("model.backbone.features.stages_{s}");
            let downsample = down
                .then(|| bn_layer(&l, &format!("{at}.downsample"), inp, inp, 3, inp, 2, 1, 1))
                .transpose()?;
            let mut dense = Vec::with_capacity(blocks);
            for i in 0..blocks {
                let p = format!("{at}.blocks.{i}");
                let block_in = if i == 0 { inp } else { out };
                let mut layers = Vec::with_capacity(LAYERS);
                for j in 0..LAYERS {
                    let q = format!("{p}.layers.{j}");
                    let c_in = if j == 0 { block_in } else { mid };
                    layers.push(if light {
                        (
                            bn_layer(&l, &format!("{q}.conv1"), mid, c_in, 1, 1, 1, 0, 0)?,
                            Some(bn_layer(
                                &l,
                                &format!("{q}.conv2"),
                                mid,
                                mid,
                                k,
                                mid,
                                1,
                                k / 2,
                                k / 2,
                            )?),
                        )
                    } else {
                        (bn_layer(&l, &q, mid, c_in, k, 1, 1, k / 2, k / 2)?, None)
                    });
                }
                dense.push(DenseBlock {
                    layers,
                    squeeze: load_squeeze(&l, &format!("{p}.aggregation.0"), out / 2, block_in, mid)?,
                    excite: bn_layer(
                        &l,
                        &format!("{p}.aggregation.1"),
                        out,
                        out / 2,
                        1,
                        1,
                        1,
                        0,
                        0,
                    )?,
                });
            }
            let adapter = (s > 0)
                .then(|| load_adapter(&l, s, out, out / 4))
                .transpose()?;
            stages.push(Stage {
                downsample,
                blocks: dense,
                adapter,
            });
        }

        let head = "model.bbox_head";
        let plain = |name: String, out, inp, k: usize| plain_layer(&l, &name, out, inp, k);
        Ok(OpenOcrDet {
            stem,
            stages,
            lateral: plain("model.neck.lateral_convs.0.conv".into(), NECK, 1024, 1)?,
            fpn: plain("model.neck.fpn_convs.0.conv".into(), NECK, NECK, 3)?,
            shared: [
                plain(format!("{head}.cls_convs.0.conv"), HEAD, NECK, 3)?,
                plain(format!("{head}.cls_convs.1.conv"), HEAD, HEAD, 3)?,
            ],
            cls_dense: plain(format!("{head}.out_conv_cls_dense"), 1, HEAD, 3)?,
            cls_sparse: plain(format!("{head}.out_conv_cls_sparse"), 1, HEAD, 3)?,
            reg_sparse: plain(format!("{head}.out_conv_reg_sparse"), COEFFICIENTS, HEAD, 3)?,
            basis: l.read("basis", &[COEFFICIENTS, 2 * COEFFICIENTS])?,
        })
    }

    pub fn basis(&self) -> &[f32] {
        &self.basis
    }

    /// Runs one normalised NHWC RGB image whose sides are multiples of 32.
    pub fn forward(&self, b: &B, pixels: &[f32], height: usize, width: usize) -> Result<DetOutput> {
        self.forward_traced(b, pixels, height, width, &mut |_, _| Ok(()))
    }

    /// [`Self::forward`], showing `trace` the maps after the stem, each stage and the neck.
    pub fn forward_traced(
        &self,
        b: &B,
        pixels: &[f32],
        height: usize,
        width: usize,
        trace: &mut dyn FnMut(&str, (&B::Buffer, usize)) -> Result<()>,
    ) -> Result<DetOutput> {
        if height == 0 || height % 32 != 0 || width % 32 != 0 || pixels.len() != height * width * 3
        {
            return Err(Error::Shape(format!(
                "openocr det: {} values for {height}x{width}",
                pixels.len()
            )));
        }
        let input = Map::<B> {
            buf: b.upload(pixels)?,
            h: height,
            w: width,
            c: 3,
        };

        let x = self.stem[0].run(b, &input)?.relu(b)?;
        drop(input);
        let narrow = self.stem[1].run(b, &x)?.relu(b)?;
        let branch = self.stem[2].run(b, &narrow)?.relu(b)?;
        drop(narrow);
        // 2x2 max pool of stem1 beside the convolution branch.
        let pool = Conv2dShape {
            images: 1,
            h: x.h,
            w: x.w,
            c_in: x.c,
            c_out: x.c,
            kernel: [2, 2],
            stride: [1, 1],
            pad: [0, 0],
            pad_end: [1, 1],
            groups: x.c,
        };
        let mut pooled = Map::<B>::alloc(b, x.h, x.w, x.c)?;
        b.max_pool2d(&x.buf, &mut pooled.buf, pool)?;
        drop(x);
        let mut joined = Map::<B>::alloc(b, pooled.h, pooled.w, pooled.c + branch.c)?;
        place(b, &pooled, &mut joined, 0)?;
        place(b, &branch, &mut joined, pooled.c)?;
        drop((pooled, branch));
        let x = self.stem[3].run(b, &joined)?.relu(b)?;
        drop(joined);
        let mut x = self.stem[4].run(b, &x)?.relu(b)?;
        trace("stem", (&x.buf, x.len()))?;

        for (s, stage) in self.stages.iter().enumerate() {
            if let Some(down) = &stage.downsample {
                x = down.run(b, &x)?;
            }
            for (i, block) in stage.blocks.iter().enumerate() {
                let y = run_block(b, block, &x)?;
                if i == 0 {
                    x = y;
                } else {
                    let len = y.len();
                    let mut sum = y;
                    b.add(&mut sum.buf, &x.buf, len)?;
                    x = sum;
                }
            }
            if let Some(adapter) = &stage.adapter {
                x = run_adapter(b, adapter, x)?;
            }
            trace(["stage0", "stage1", "stage2"][s], (&x.buf, x.len()))?;
        }

        let x = self.lateral.run(b, &x)?;
        let x = self.fpn.run(b, &x)?;
        trace("neck", (&x.buf, x.len()))?;
        let up = UpsampleShape {
            images: 1,
            h: x.h,
            w: x.w,
            c: x.c,
            scale: STRIDE,
        };
        let mut big = Map::<B>::alloc(b, x.h * STRIDE, x.w * STRIDE, x.c)?;
        b.upsample_bilinear(&x.buf, &mut big.buf, up)?;
        drop(x);
        let x = self.shared[0].run(b, &big)?.relu(b)?;
        drop(big);
        let x = self.shared[1].run(b, &x)?.relu(b)?;
        let fetch = |layer: &Layer<B>| -> Result<Vec<f32>> {
            let map = layer.run(b, &x)?;
            let mut out = vec![0f32; map.len()];
            b.synchronize()?;
            b.download(&map.buf, &mut out)?;
            Ok(out)
        };
        Ok(DetOutput {
            h: x.h,
            w: x.w,
            dense: fetch(&self.cls_dense)?,
            sparse: fetch(&self.cls_sparse)?,
            coefficients: fetch(&self.reg_sparse)?,
        })
    }
}

/// Copies `src`'s channels into `dst` from channel `at` on.
fn place<B: Backend>(b: &B, src: &Map<B>, dst: &mut Map<B>, at: usize) -> Result<()> {
    let shape = Copy2dShape {
        rows: src.h * src.w,
        cols: src.c,
        src_offset: 0,
        src_stride: src.c,
        dst_offset: at,
        dst_stride: dst.c,
    };
    b.copy2d(&src.buf, &mut dst.buf, shape)
}

/// The 1x1 convolution over the input and every layer's output, then the excitation.
fn run_block<B: Backend>(b: &B, block: &DenseBlock<B>, input: &Map<B>) -> Result<Map<B>> {
    let rows = input.h * input.w;
    let mut sum = Map::<B>::alloc(b, input.h, input.w, block.squeeze[0].out)?;
    block.squeeze[0].run(b, &input.buf, &mut sum.buf, rows)?;
    let mut part = Map::<B>::alloc(b, input.h, input.w, sum.c)?;
    let mut last: Option<Map<B>> = None;
    for ((first, second), squeeze) in block.layers.iter().zip(&block.squeeze[1..]) {
        let x = last.as_ref().unwrap_or(input);
        let mut y = first.run(b, x)?;
        if let Some(second) = second {
            y = second.run(b, &y)?;
        }
        let y = y.relu(b)?;
        squeeze.run(b, &y.buf, &mut part.buf, rows)?;
        b.add(&mut sum.buf, &part.buf, part.len())?;
        last = Some(y);
    }
    drop((last, part));
    let x = sum.relu(b)?;
    block.excite.run(b, &x)?.relu(b)
}

/// `<name>.conv` (1x1) and `<name>.bn`, its columns split into the block's input and one part
/// per layer.
fn load_squeeze<B: Backend>(
    l: &Loader<'_, B>,
    name: &str,
    out: usize,
    block_in: usize,
    mid: usize,
) -> Result<Vec<Linear<B>>> {
    let total = block_in + LAYERS * mid;
    let mut weight = l.kernel(&format!("{name}.conv"), out, total, [1, 1], 1)?;
    let mut bias = Some(l.b.upload(&fold(l, &format!("{name}.bn"), &mut weight, out)?)?);
    let mut at = 0;
    std::iter::once(block_in)
        .chain([mid; LAYERS])
        .map(|inp| {
            let columns: Vec<f32> = weight
                .chunks(total)
                .flat_map(|row| &row[at..at + inp])
                .copied()
                .collect();
            at += inp;
            Ok(Linear {
                format: WeightFormat::F32,
                weight: l.b.upload(&columns)?,
                bias: bias.take(),
                out,
                inp,
            })
        })
        .collect()
}

fn run_adapter<B: Backend>(b: &B, a: &Adapter<B>, x: Map<B>) -> Result<Map<B>> {
    let narrow = a.reduce.run(b, &x)?.relu(b)?;
    let offsets = a.offsets.run(b, &narrow)?;
    let shape = DeformShape {
        h: narrow.h,
        w: narrow.w,
        c: narrow.c,
        groups: 2,
    };
    let mut taps = Map::<B>::alloc(b, narrow.h, narrow.w, narrow.c * 9)?;
    b.deform_sample(&narrow.buf, &offsets.buf, &mut taps.buf, shape)?;
    drop((narrow, offsets));
    let mut y = Map::<B>::alloc(b, x.h, x.w, a.deform.out)?;
    a.deform.run(b, &taps.buf, &mut y.buf, x.h * x.w)?;
    drop(taps);
    let y = y.relu(b)?;
    let mut y = a.expand.run(b, &y)?;
    let len = y.len();
    b.add(&mut y.buf, &x.buf, len)?;
    Ok(y)
}

/// Folds batch norm `name` into `weight` (`out` rows) and returns the bias it becomes.
fn fold<B: Backend>(
    l: &Loader<'_, B>,
    name: &str,
    weight: &mut [f32],
    out: usize,
) -> Result<Vec<f32>> {
    let read = |part: &str| l.read(&format!("{name}.{part}"), &[out]);
    let (gamma, beta, mean, var) = (
        read("weight")?,
        read("bias")?,
        read("running_mean")?,
        read("running_var")?,
    );
    let scale: Vec<f32> = gamma
        .iter()
        .zip(&var)
        .map(|(g, v)| g / (v + 1e-5).sqrt())
        .collect();
    let per_out = weight.len() / out;
    for (i, v) in weight.iter_mut().enumerate() {
        *v *= scale[i / per_out];
    }
    Ok((0..out).map(|c| beta[c] - mean[c] * scale[c]).collect())
}

/// `<name>.conv` followed by `<name>.bn`.
#[allow(clippy::too_many_arguments)]
fn bn_layer<B: Backend>(
    l: &Loader<'_, B>,
    name: &str,
    out: usize,
    inp: usize,
    k: usize,
    groups: usize,
    stride: usize,
    pad: usize,
    pad_end: usize,
) -> Result<Layer<B>> {
    let mut weight = l.kernel(&format!("{name}.conv"), out, inp, [k, k], groups)?;
    let bias = fold(l, &format!("{name}.bn"), &mut weight, out)?;
    let bias = Some(l.b.upload(&bias)?);
    Ok(if k == 1 && groups == 1 {
        Layer::Point(Linear { format: WeightFormat::F32, weight: l.b.upload(&weight)?, bias, out, inp })
    } else {
        let conv = l.convolution(&weight, bias, inp, out, [k, k], groups)?;
        Layer::Spatial { conv, stride, pad, pad_end }
    })
}

/// A stride-1 convolution with bias, padded to keep the size.
fn plain_layer<B: Backend>(
    l: &Loader<'_, B>,
    name: &str,
    out: usize,
    inp: usize,
    k: usize,
) -> Result<Layer<B>> {
    Ok(if k == 1 {
        let weight = l.b.upload(&l.kernel(name, out, inp, [1, 1], 1)?)?;
        let bias = Some(l.upload(&format!("{name}.bias"), &[out])?);
        Layer::Point(Linear { format: WeightFormat::F32, weight, bias, out, inp })
    } else {
        Layer::Spatial { conv: l.conv(name, out, inp, [k, k], 1, true)?, stride: 1, pad: k / 2, pad_end: k / 2 }
    })
}

fn load_adapter<B: Backend>(
    l: &Loader<'_, B>,
    stage: usize,
    channels: usize,
    narrow: usize,
) -> Result<Adapter<B>> {
    let at = format!("model.backbone.dcn_adapters.stages_{stage}");
    let pointwise = |conv: &str, bn: &str, out: usize, inp: usize| -> Result<Layer<B>> {
        let mut weight = l.read(&format!("{at}.{conv}.weight"), &[out, inp, 1, 1])?;
        let bias = fold(l, &format!("{at}.{bn}"), &mut weight, out)?;
        Ok(Layer::Point(Linear {
            format: WeightFormat::F32,
            weight: l.b.upload(&weight)?,
            bias: Some(l.b.upload(&bias)?),
            out,
            inp,
        }))
    };
    // The kernel's own order [in][ky][kx] is the sampled taps' column order.
    let mut weight = l.read(&format!("{at}.dcn.weight"), &[narrow, narrow, 3, 3])?;
    let bias = fold(l, &format!("{at}.bn2"), &mut weight, narrow)?;
    Ok(Adapter {
        reduce: pointwise("reduce", "bn1", narrow, channels)?,
        offsets: plain_layer(l, &format!("{at}.dcn.conv_offset"), 54, narrow, 3)?,
        deform: Linear {
            format: WeightFormat::F32,
            weight: l.b.upload(&weight)?,
            bias: Some(l.b.upload(&bias)?),
            out: narrow,
            inp: narrow * 9,
        },
        expand: pointwise("expand", "bn3", channels, narrow)?,
    })
}
