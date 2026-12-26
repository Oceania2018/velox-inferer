//! The CTC recognizer (SVTRv2 encoder, linear head). Features stay NHWC, so a pointwise layer is
//! a `linear` over `images * h * w` rows.
//!
//! Stem (two 3x3 stride-2 convolutions) → three stages of ConvNeXt blocks (7x7 depthwise) and
//! global attention blocks with 2-D RoPE → mean over height → head.

use std::path::Path;

use velox_core::backend::{FullAttnShape, GeluKind, NormKind, RopeLayout, RopePosShape};
use velox_core::{Activation, Backend, Error, Result, WeightFormat};

use super::{Conv, Linear, Loader};

const DIMS: [usize; 3] = [128, 256, 384];
const HEADS: [usize; 3] = [4, 8, 12];
const DEPTH: usize = 6;
/// Blocks of each stage that are convolutional; the rest of the stage is attention.
const CONV_BLOCKS: [usize; 3] = [6, 2, 0];
/// Strides of the convolution that ends stages 0 and 1.
const DOWN_STRIDE: [[usize; 2]; 2] = [[1, 1], [2, 1]];
const NECK: usize = 256;
/// Columns the head scores at a time (19 MB of scores for the 19685 characters).
const HEAD_COLUMNS: usize = 256;
const EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 10000.0;

struct ConvBlock<B: Backend> {
    depthwise: Conv<B>,
    norm_weight: B::Buffer,
    norm_bias: B::Buffer,
    up: Linear<B>,
    down: Linear<B>,
}

struct AttnBlock<B: Backend> {
    norm1: B::Buffer,
    /// Query and key rows are reordered at load for the backend's rotary pairing.
    qkv: Linear<B>,
    proj: Linear<B>,
    norm2: B::Buffer,
    gate: Linear<B>,
    value: Linear<B>,
    out: Linear<B>,
}

enum Block<B: Backend> {
    Conv(ConvBlock<B>),
    Attn(AttnBlock<B>),
}

struct Stage<B: Backend> {
    blocks: Vec<Block<B>>,
    /// Convolution and RMS norm weight into the next stage.
    down: Option<(Conv<B>, B::Buffer)>,
}

/// Activation buffers of one forward call, sized for its batch.
struct Scratch<B: Backend> {
    x: B::Buffer,
    a: B::Buffer,
    c: B::Buffer,
    d: B::Buffer,
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
}

pub struct OpenOcrRecCtc<B: Backend> {
    stem: [Conv<B>; 2],
    stages: Vec<Stage<B>>,
    neck: Linear<B>,
    head: Linear<B>,
    /// The head's alphabet; index 0 is the CTC blank.
    characters: Vec<String>,
}

/// One column's winning class and its probability.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CtcStep {
    pub id: u32,
    pub prob: f32,
}

impl<B: Backend> OpenOcrRecCtc<B> {
    /// Loads `<dir>/config.json` and `<dir>/model.safetensors` (the repository's `rec_ctc`).
    pub fn load(b: &B, dir: &Path) -> Result<Self> {
        let config = std::fs::read(dir.join("config.json"))
            .map_err(|e| Error::Config(format!("{}: {e}", dir.join("config.json").display())))?;
        let config: serde_json::Value = serde_json::from_slice(&config)
            .map_err(|e| Error::Config(format!("config.json: {e}")))?;
        let characters: Vec<String> = config["characters"]
            .as_array()
            .ok_or_else(|| Error::Config("config.json: no characters".into()))?
            .iter()
            .map(|c| {
                c.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| Error::Config("config.json: bad character".into()))
            })
            .collect::<Result<_>>()?;

        let l = Loader::open(b, dir)?;
        let enc = "model.encoder";
        let stem = [
            l.conv_bn(
                &format!("{enc}.pope.0.conv"),
                &format!("{enc}.pope.0.norm"),
                DIMS[0] / 2,
                3,
                [3, 3],
                1,
            )?,
            l.conv_bn(
                &format!("{enc}.pope.1.conv"),
                &format!("{enc}.pope.1.norm"),
                DIMS[0],
                DIMS[0] / 2,
                [3, 3],
                1,
            )?,
        ];
        let mut stages = Vec::with_capacity(DIMS.len());
        for (s, &dim) in DIMS.iter().enumerate() {
            let mut blocks = Vec::with_capacity(DEPTH);
            for i in 0..DEPTH {
                let p = format!("{enc}.stages.{s}.blocks.{i}");
                blocks.push(if i < CONV_BLOCKS[s] {
                    Block::Conv(ConvBlock {
                        depthwise: l.conv(&format!("{p}.dwconv"), dim, dim, [7, 7], dim, true)?,
                        norm_weight: l.upload(&format!("{p}.norm.weight"), &[dim])?,
                        norm_bias: l.upload(&format!("{p}.norm.bias"), &[dim])?,
                        up: l.linear(&format!("{p}.pw1"), 4 * dim, dim, true)?,
                        down: l.linear(&format!("{p}.pw2"), dim, 4 * dim, true)?,
                    })
                } else {
                    // Hidden width as in training: 2.67 * dim, rounded down to a multiple of 64.
                    let hidden = ((dim as f64 * 2.67) as usize / 64 * 64).max(64);
                    Block::Attn(AttnBlock {
                        norm1: l.upload(&format!("{p}.norm1.weight"), &[dim])?,
                        qkv: Self::load_qkv(&l, &format!("{p}.qkv"), dim, HEADS[s])?,
                        proj: l.linear(&format!("{p}.proj"), dim, dim, true)?,
                        norm2: l.upload(&format!("{p}.norm2.weight"), &[dim])?,
                        gate: l.linear(&format!("{p}.mlp.w1"), hidden, dim, false)?,
                        value: l.linear(&format!("{p}.mlp.w3"), hidden, dim, false)?,
                        out: l.linear(&format!("{p}.mlp.w2"), dim, hidden, false)?,
                    })
                });
            }
            let down = if s + 1 < DIMS.len() {
                let p = format!("{enc}.stages.{s}.downsample");
                Some((
                    l.conv(&format!("{p}.conv"), DIMS[s + 1], dim, [3, 3], 1, true)?,
                    l.upload(&format!("{p}.norm.weight"), &[DIMS[s + 1]])?,
                ))
            } else {
                None
            };
            stages.push(Stage { blocks, down });
        }
        Ok(OpenOcrRecCtc {
            stem,
            stages,
            neck: l.linear(
                &format!("{enc}.last_stage_layer.last_conv"),
                NECK,
                DIMS[2],
                false,
            )?,
            head: l.linear("model.decoder.fc", characters.len(), NECK, true)?,
            characters,
        })
    }

    /// The model rotates neighbouring values `(x[2i], x[2i+1])`; `rope_positions` rotates
    /// `(x[i], x[i + d/2])`. Reordering the query and key output rows alike leaves every dot
    /// product unchanged.
    fn load_qkv(l: &Loader<'_, B>, name: &str, dim: usize, heads: usize) -> Result<Linear<B>> {
        let rows = 3 * dim;
        let weight = l.read(&format!("{name}.weight"), &[rows, dim])?;
        let bias = l.read(&format!("{name}.bias"), &[rows])?;
        let head_dim = dim / heads;
        let source: Vec<usize> = (0..rows)
            .map(|r| {
                if r >= 2 * dim {
                    return r;
                }
                let (base, i) = (r - r % head_dim, r % head_dim);
                base + if i < head_dim / 2 {
                    2 * i
                } else {
                    2 * (i - head_dim / 2) + 1
                }
            })
            .collect();
        let w: Vec<f32> = source
            .iter()
            .flat_map(|&s| weight[s * dim..][..dim].iter().copied())
            .collect();
        let bs: Vec<f32> = source.iter().map(|&s| bias[s]).collect();
        Ok(Linear {
            format: WeightFormat::Bf16,
            weight: l.matrix(&w)?,
            bias: Some(l.b.upload(&bs)?),
            out: rows,
            inp: dim,
        })
    }

    pub fn characters(&self) -> &[String] {
        &self.characters
    }

    /// Runs `images` crops of `height x width`, given as normalised NHWC RGB, and returns each
    /// crop's columns (`width / 4` of them).
    pub fn forward(
        &self,
        b: &B,
        pixels: &[f32],
        images: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<Vec<CtcStep>>> {
        if images == 0
            || height % 8 != 0
            || width % 4 != 0
            || pixels.len() != images * height * width * 3
        {
            return Err(Error::Shape(format!(
                "openocr rec: {} values for {images} crops of {height}x{width} (height % 8, width % 4)",
                pixels.len()
            )));
        }
        // The widest intermediate is a 4x MLP at 1/4 resolution in stage 1.
        let cells = images * (height / 4) * (width / 4);
        let cap = cells * 4 * DIMS[1];
        let mut s = Scratch::<B> {
            x: b.alloc(cap)?,
            a: b.alloc(cap)?,
            c: b.alloc(cap)?,
            d: b.alloc(cap)?,
            q: b.alloc(cells * DIMS[2])?,
            k: b.alloc(cells * DIMS[2])?,
            v: b.alloc(cells * DIMS[2])?,
        };

        let input = b.upload(pixels)?;
        let (stride, pad) = ([2, 2], [1, 1]);
        let (h, w) = self.stem[0].run(b, &input, &mut s.a, images, (height, width), stride, pad)?;
        b.gelu(&mut s.a, images * h * w * self.stem[0].c_out, GeluKind::Erf)?;
        let (mut h, mut w) = self.stem[1].run(b, &s.a, &mut s.x, images, (h, w), stride, pad)?;
        b.gelu(&mut s.x, images * h * w * DIMS[0], GeluKind::Erf)?;

        for (i, stage) in self.stages.iter().enumerate() {
            let dim = DIMS[i];
            for block in &stage.blocks {
                match block {
                    Block::Conv(blk) => self.conv_block(b, blk, &mut s, images, (h, w), dim)?,
                    Block::Attn(blk) => {
                        self.attn_block(b, blk, &mut s, images, (h, w), dim, HEADS[i])?
                    }
                }
            }
            if let Some((conv, norm)) = &stage.down {
                let (nh, nw) =
                    conv.run(b, &s.x, &mut s.a, images, (h, w), DOWN_STRIDE[i], [1, 1])?;
                b.rms_norm(
                    &s.a,
                    norm,
                    &mut s.x,
                    images * nh * nw,
                    conv.c_out,
                    EPS,
                    NormKind::Plain,
                )?;
                (h, w) = (nh, nw);
            }
        }

        // Mean over height: a depthwise `h x 1` convolution with every tap 1 / h.
        let dim = DIMS[2];
        let mean = Conv::<B> {
            weight: b.upload(&vec![1.0 / h as f32; dim * h])?,
            bias: None,
            c_in: dim,
            c_out: dim,
            kernel: [h, 1],
            groups: dim,
            half: false,
        };
        mean.run(b, &s.x, &mut s.a, images, (h, w), [1, 1], [0, 0])?;
        let columns = images * w;
        self.neck.run(b, &s.a, &mut s.c, columns)?;
        b.activate(&s.c, &mut s.d, Activation::Hardswish, columns * NECK)?;
        // The head scores every character of every column, so it takes the columns in slices.
        let classes = self.characters.len();
        let mut logits = b.alloc(columns.min(HEAD_COLUMNS) * classes)?;
        let mut steps = Vec::with_capacity(columns);
        for first in (0..columns).step_by(HEAD_COLUMNS) {
            let n = HEAD_COLUMNS.min(columns - first);
            b.copy(&s.d, first * NECK, &mut s.c, 0, n * NECK)?;
            self.head.run(b, &s.c, &mut logits, n)?;
            steps.extend(best_classes(b, &logits, n, classes)?);
        }
        Ok(steps.chunks(w).map(<[CtcStep]>::to_vec).collect())
    }

    fn conv_block(
        &self,
        b: &B,
        blk: &ConvBlock<B>,
        s: &mut Scratch<B>,
        images: usize,
        (h, w): (usize, usize),
        dim: usize,
    ) -> Result<()> {
        let rows = images * h * w;
        blk.depthwise
            .run(b, &s.x, &mut s.a, images, (h, w), [1, 1], [3, 3])?;
        b.layer_norm(
            &s.a,
            &blk.norm_weight,
            &blk.norm_bias,
            &mut s.c,
            rows,
            dim,
            EPS,
        )?;
        blk.up.run(b, &s.c, &mut s.d, rows)?;
        b.gelu(&mut s.d, rows * 4 * dim, GeluKind::Erf)?;
        blk.down.run(b, &s.d, &mut s.a, rows)?;
        b.add(&mut s.x, &s.a, rows * dim)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_block(
        &self,
        b: &B,
        blk: &AttnBlock<B>,
        s: &mut Scratch<B>,
        images: usize,
        (h, w): (usize, usize),
        dim: usize,
        heads: usize,
    ) -> Result<()> {
        let tokens = images * h * w;
        let head_dim = dim / heads;
        b.rms_norm(
            &s.x,
            &blk.norm1,
            &mut s.a,
            tokens,
            dim,
            EPS,
            NormKind::Plain,
        )?;
        blk.qkv.run(b, &s.a, &mut s.c, tokens)?;
        b.split_cols(
            &s.c,
            tokens,
            3 * dim,
            &mut [
                (&mut s.q, 0, dim),
                (&mut s.k, dim, dim),
                (&mut s.v, 2 * dim, dim),
            ],
        )?;
        // Height-major positions within each crop: the row axis, then the column axis.
        let positions: Vec<u32> = (0..tokens)
            .map(|t| (t % (h * w) / w) as u32)
            .chain((0..tokens).map(|t| (t % w) as u32))
            .collect();
        let rope = RopePosShape {
            tokens,
            heads,
            head_dim,
            rotary_dim: head_dim,
            theta: ROPE_THETA,
            axes: 2,
            layout: RopeLayout::Blocked,
        };
        b.rope_positions(&mut s.q, &positions, rope)?;
        b.rope_positions(&mut s.k, &positions, rope)?;
        let shape = FullAttnShape {
            tokens,
            heads,
            head_dim,
        };
        b.attention_full_seqs(&s.q, &s.k, &s.v, &mut s.a, shape, images)?;
        blk.proj.run(b, &s.a, &mut s.c, tokens)?;
        b.add(&mut s.x, &s.c, tokens * dim)?;

        b.rms_norm(
            &s.x,
            &blk.norm2,
            &mut s.a,
            tokens,
            dim,
            EPS,
            NormKind::Plain,
        )?;
        blk.gate.run(b, &s.a, &mut s.c, tokens)?;
        blk.value.run(b, &s.a, &mut s.d, tokens)?;
        b.silu_mul(&mut s.c, &s.d, tokens * blk.gate.out)?;
        blk.out.run(b, &s.c, &mut s.a, tokens)?;
        b.add(&mut s.x, &s.a, tokens * dim)
    }

    /// Greedy CTC: drops blanks and repeats; the score is the mean probability of the kept
    /// columns. Degenerate output is folded or dropped as the reference pipeline does.
    pub fn decode(&self, steps: &[CtcStep]) -> (String, f32) {
        let mut text = String::new();
        let (mut sum, mut kept, mut previous) = (0.0f32, 0usize, 0u32);
        for step in steps {
            if step.id != 0 && step.id != previous {
                text.push_str(&self.characters[step.id as usize]);
                sum += step.prob;
                kept += 1;
            }
            previous = step.id;
        }
        let score = if kept == 0 { 0.0 } else { sum / kept as f32 };
        (clean(&text, score), score)
    }
}

/// Each row's argmax and its softmax probability, without bringing the logits to the host.
fn best_classes<B: Backend>(
    b: &B,
    logits: &B::Buffer,
    rows: usize,
    classes: usize,
) -> Result<Vec<CtcStep>> {
    let best = b.top_k(logits, rows, classes, classes, 1)?;
    let ids: Vec<u32> = best
        .iter()
        .map(|row| row.first().map_or(0, |c| c.0))
        .collect();
    let mut unique = ids.clone();
    unique.sort_unstable();
    unique.dedup();
    let log_probs = b.log_softmax_gather(logits, rows, classes, classes, &unique)?;
    Ok(ids
        .iter()
        .enumerate()
        .map(|(row, &id)| {
            let column = unique.binary_search(&id).unwrap_or(0);
            CtcStep {
                id,
                prob: log_probs[row * unique.len() + column].exp(),
            }
        })
        .collect())
}

/// Folds a short unit repeated to the end of the text (at least 4 times, 8 characters and 60% of
/// the text), then drops what cannot be a label.
fn clean(raw: &str, score: f32) -> String {
    let chars: Vec<char> = raw.chars().collect();
    let len = chars.len();
    let mut best: Option<(usize, usize, usize)> = None; // (start of the run, period, run length)
    for period in 1..=3 {
        if len < period * 4 {
            continue;
        }
        let unit = &chars[len - period..];
        let (mut count, mut pos) = (0, len);
        while pos >= period && chars[pos - period..pos] == *unit {
            count += 1;
            pos -= period;
        }
        let run = count * period;
        if count >= 4 && run >= 8 && run * 5 >= len * 3 && best.is_none_or(|b| run > b.2) {
            best = Some((pos, period, run));
        }
    }
    let text: String = match best {
        Some((pos, period, _)) => chars[..pos].iter().chain(&chars[len - period..]).collect(),
        None => raw.to_string(),
    };
    let stripped = text.trim();
    let collapsed_to_one = best.is_some() && stripped.chars().count() < 2;
    let unsure_symbols = score < 0.5 && !stripped.chars().any(char::is_alphanumeric);
    if stripped.is_empty() || collapsed_to_one || unsure_symbols {
        String::new()
    } else {
        text
    }
}

#[cfg(test)]
mod tests {
    use super::clean;

    #[test]
    fn folds_runaway_repeats_and_drops_noise() {
        assert_eq!(clean("MODEL 50HC", 0.9), "MODEL 50HC");
        assert_eq!(clean("Total 12121212121212", 0.9), "Total 12");
        assert_eq!(clean("********", 0.9), "");
        assert_eq!(clean("--", 0.4), "");
        assert_eq!(clean("#1", 0.4), "#1");
        assert_eq!(clean("(c)", 0.9), "(c)");
    }
}
