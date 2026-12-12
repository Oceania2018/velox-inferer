//! Qwen3-TTS weights from the Hugging Face checkpoint (`model.safetensors`, BF16, and
//! `speech_tokenizer/model.safetensors`, F32), stored on the device in the formats chosen by
//! [`Precision`]. Convolutions are laid out for the time-major im2col of `codec.rs`.

use std::path::Path;

use velox_core::format::{encode_nvfp4, encode_row_split, f32_to_bf16};
use velox_core::{ActPolicy, Backend, Error, Result, WeightFormat, WeightView};

use super::config::{CodecConfig, LmConfig, TtsConfig};
use crate::qwen3_5::hf::SafeTensors;

/// Storage formats of the three weight families. The talker and code-predictor transformer
/// matrices are by far the largest part, and the part [`Precision::nvfp4`] quantizes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Precision {
    /// q / k / v / o / gate / up / down of the talker and the code predictor.
    pub lm: WeightFormat,
    /// Output heads, the text projection and the codec embeddings.
    pub heads: WeightFormat,
    /// The speech tokenizer's decoder (convolutions and its small transformer).
    pub codec: WeightFormat,
}

impl Precision {
    /// The checkpoint's own precision (BF16 language model, F32 codec): what the reference runs.
    pub fn exact() -> Self {
        Precision {
            lm: WeightFormat::Bf16,
            heads: WeightFormat::Bf16,
            codec: WeightFormat::F32,
        }
    }

    /// NVFP4 transformer matrices (weight-only: activations stay exact), BF16 elsewhere.
    pub fn nvfp4() -> Self {
        Precision {
            lm: WeightFormat::Nvfp4,
            heads: WeightFormat::Bf16,
            codec: WeightFormat::Bf16,
        }
    }

    /// Q8 (int8, one FP16 scale per 32) everywhere: transformer matrices, heads, embeddings,
    /// text projection and the codec's matrices (codec 145 MB instead of 257, its waveform
    /// 35.6 dB from the exact one vs 42.8 with a BF16 codec).
    pub fn q8() -> Self {
        Precision {
            lm: WeightFormat::Q8G32,
            heads: WeightFormat::Q8G32,
            codec: WeightFormat::Q8G32,
        }
    }

    /// [`Self::q8`] with a BF16 codec.
    pub fn q8_bf16_codec() -> Self {
        Precision {
            codec: WeightFormat::Bf16,
            ..Self::q8()
        }
    }

    /// By name: `nvfp4`, `q8`, `q8-bf16-codec`, `bf16`, `exact`, or `<lm>:<heads>:<codec>` with
    /// each of `f32`, `bf16`, `nvfp4`, `q4`, `q5`, `q6`, `q8`.
    pub fn parse(name: &str) -> Result<Self> {
        let err = || {
            Error::Config(format!(
                "precision {name}: nvfp4, q8, q8-bf16-codec, bf16, exact or <lm>:<heads>:<codec> \
                 (f32, bf16, nvfp4, q4, q5, q6, q8)"
            ))
        };
        let one = |s: &str| match s {
            "f32" => Some(WeightFormat::F32),
            "bf16" => Some(WeightFormat::Bf16),
            "nvfp4" => Some(WeightFormat::Nvfp4),
            "q4" => Some(WeightFormat::Q4G64),
            "q5" => Some(WeightFormat::Q5G64),
            "q6" => Some(WeightFormat::Q6G64),
            "q8" => Some(WeightFormat::Q8G32),
            _ => None,
        };
        match name {
            "nvfp4" => Ok(Self::nvfp4()),
            "q8" => Ok(Self::q8()),
            "q8-bf16-codec" => Ok(Self::q8_bf16_codec()),
            "bf16" => Ok(Self::bf16()),
            "exact" => Ok(Self::exact()),
            spec => match spec.split(':').map(one).collect::<Option<Vec<_>>>() {
                Some(v) if v.len() == 3 => Ok(Precision {
                    lm: v[0],
                    heads: v[1],
                    codec: v[2],
                }),
                _ => Err(err()),
            },
        }
    }

    pub fn bf16() -> Self {
        Precision {
            lm: WeightFormat::Bf16,
            heads: WeightFormat::Bf16,
            codec: WeightFormat::Bf16,
        }
    }
}

/// A stored matrix `[rows, k]`.
pub struct Mat<B: Backend> {
    pub buf: B::Buffer,
    pub format: WeightFormat,
    pub rows: usize,
    pub k: usize,
}

impl<B: Backend> Mat<B> {
    pub fn view(&self) -> WeightView<'_, B::Buffer> {
        WeightView::full(&self.buf, self.format, self.rows, self.k).with_act(ActPolicy::A16Only)
    }
}

/// A matrix with an optional bias.
pub struct Linear<B: Backend> {
    pub w: Mat<B>,
    pub bias: Option<B::Buffer>,
}

impl<B: Backend> Linear<B> {
    /// `y[m, rows] = x[m, k] Wᵀ (+ bias)`.
    pub fn apply(&self, b: &B, x: &B::Buffer, y: &mut B::Buffer, m: usize) -> Result<()> {
        b.linear(x, &self.w.view(), y, m)?;
        if let Some(bias) = &self.bias {
            b.add_bias(y, bias, m, self.w.rows)?;
        }
        Ok(())
    }
}

/// One Qwen3 dense layer (talker or code predictor).
pub struct LmLayer<B: Backend> {
    pub attn_norm: B::Buffer,
    pub ffn_norm: B::Buffer,
    /// `q | k | v` stacked by rows.
    pub qkv: Mat<B>,
    pub qd: usize,
    pub kvd: usize,
    pub o: Mat<B>,
    /// Per-head norm weights tiled over the heads.
    pub q_norm: B::Buffer,
    pub k_norm: B::Buffer,
    /// `gate | up` stacked by rows.
    pub gate_up: Mat<B>,
    pub ffn: usize,
    pub down: Mat<B>,
}

impl<B: Backend> LmLayer<B> {
    pub fn q(&self) -> WeightView<'_, B::Buffer> {
        self.qkv.view().rows(0, self.qd)
    }
    pub fn k(&self) -> WeightView<'_, B::Buffer> {
        self.qkv.view().rows(self.qd, self.kvd)
    }
    pub fn v(&self) -> WeightView<'_, B::Buffer> {
        self.qkv.view().rows(self.qd + self.kvd, self.kvd)
    }
    pub fn gate(&self) -> WeightView<'_, B::Buffer> {
        self.gate_up.view().rows(0, self.ffn)
    }
    pub fn up(&self) -> WeightView<'_, B::Buffer> {
        self.gate_up.view().rows(self.ffn, self.ffn)
    }
}

pub struct LmStack<B: Backend> {
    pub layers: Vec<LmLayer<B>>,
    pub norm: B::Buffer,
}

pub struct TalkerWeights<B: Backend> {
    pub stack: LmStack<B>,
    /// `[vocab, hidden]` codec embedding (code group 0, the speaker and the control ids).
    pub codec_embed: Mat<B>,
    pub codec_head: Mat<B>,
    pub text_fc1: Linear<B>,
    pub text_fc2: Linear<B>,
    /// The text embedding `[text_vocab, text_hidden]` on the host as BF16 bits: a prompt reads
    /// a few hundred of its 152 K rows, so the 622 MB table stays out of device memory.
    pub text_embed: Vec<u16>,
}

pub struct PredictorWeights<B: Backend> {
    pub stack: LmStack<B>,
    /// Embeddings of code groups 1 .. groups - 1 (`[codebook, hidden]` each).
    pub embeds: Vec<Mat<B>>,
    /// Heads of code groups 1 .. groups - 1.
    pub heads: Vec<Mat<B>>,
}

/// A causal convolution as one matrix over time-major im2col rows: `[cout, k * cin]` with column
/// `tap * cin + ci` (tap `k - 1` is the current sample), dilation `dil`.
pub struct Conv<B: Backend> {
    pub w: Mat<B>,
    pub bias: B::Buffer,
    pub cin: usize,
    pub cout: usize,
    pub k: usize,
    pub dil: usize,
}

/// A transposed convolution of stride `s` and kernel `s` or `2s`, right-trimmed to `T * s`
/// outputs: `cur` (`[s * cout, cin]`, row `r * cout + o` = tap `r`) applies to input row `t`
/// and `prev` (taps `s .. 2s`, kernel `2s` only) to row `t - 1`, writing output rows
/// `t * s .. t * s + s` (time-major, so `[T, s * cout]` is `[T * s, cout]`).
pub struct ConvT<B: Backend> {
    pub cur: Mat<B>,
    pub prev: Option<Mat<B>>,
    pub bias: B::Buffer,
    pub cin: usize,
    pub cout: usize,
    pub s: usize,
}

/// SnakeBeta with its parameters already mapped (`exp(alpha)`, `1 / (exp(beta) + 1e-9)`).
pub struct Snake<B: Backend> {
    pub alpha: B::Buffer,
    pub inv_beta: B::Buffer,
    pub dim: usize,
}

pub struct CodecLayer<B: Backend> {
    pub attn_norm: B::Buffer,
    pub ffn_norm: B::Buffer,
    pub qkv: Mat<B>,
    pub d: usize,
    /// `o_proj` with the attention layer scale folded into its rows.
    pub o: Mat<B>,
    pub gate_up: Mat<B>,
    pub ffn: usize,
    /// `down_proj` with the MLP layer scale folded into its rows.
    pub down: Mat<B>,
}

impl<B: Backend> CodecLayer<B> {
    pub fn q(&self) -> WeightView<'_, B::Buffer> {
        self.qkv.view().rows(0, self.d)
    }
    pub fn k(&self) -> WeightView<'_, B::Buffer> {
        self.qkv.view().rows(self.d, self.d)
    }
    pub fn v(&self) -> WeightView<'_, B::Buffer> {
        self.qkv.view().rows(2 * self.d, self.d)
    }
    pub fn gate(&self) -> WeightView<'_, B::Buffer> {
        self.gate_up.view().rows(0, self.ffn)
    }
    pub fn up(&self) -> WeightView<'_, B::Buffer> {
        self.gate_up.view().rows(self.ffn, self.ffn)
    }
}

/// ConvNeXt block of the upsampler: depthwise causal conv (as a block-diagonal [`Conv`]), layer
/// norm, pointwise MLP with GELU, gamma folded into `pw2`, residual.
pub struct ConvNext<B: Backend> {
    pub dw: Conv<B>,
    pub norm: (B::Buffer, B::Buffer),
    pub pw1: Linear<B>,
    pub pw2: Linear<B>,
}

pub struct ResUnit<B: Backend> {
    pub act1: Snake<B>,
    pub conv1: Conv<B>,
    pub act2: Snake<B>,
    pub conv2: Linear<B>,
}

pub struct DecoderBlock<B: Backend> {
    pub act: Snake<B>,
    pub up: ConvT<B>,
    pub units: Vec<ResUnit<B>>,
}

pub struct CodecWeights<B: Backend> {
    /// Codebooks `[codebook_size, vq_dim]` (F32), `embedding_sum / max(cluster_usage, eps)`.
    pub codebooks: Vec<Mat<B>>,
    /// Quantizer output projections (1x1 convs) of the semantic and the acoustic codebooks.
    pub first_out: Mat<B>,
    pub rest_out: Mat<B>,
    pub pre_conv: Conv<B>,
    pub input_proj: Linear<B>,
    pub layers: Vec<CodecLayer<B>>,
    pub norm: B::Buffer,
    pub output_proj: Linear<B>,
    pub upsample: Vec<(ConvT<B>, ConvNext<B>)>,
    pub conv_in: Conv<B>,
    pub blocks: Vec<DecoderBlock<B>>,
    pub act_out: Snake<B>,
    pub conv_out: Conv<B>,
}

/// Uploads `[rows, k]` values in `format`. NVFP4 needs `rows % 128 == 0` and `k % 64 == 0`;
/// other shapes fall back to BF16.
pub fn upload_mat<B: Backend>(
    b: &B,
    v: &[f32],
    rows: usize,
    k: usize,
    format: WeightFormat,
    bytes: &mut u64,
) -> Result<Mat<B>> {
    debug_assert_eq!(v.len(), rows * k);
    let format = match format {
        WeightFormat::Nvfp4 if rows % 128 != 0 || k % 64 != 0 => WeightFormat::Bf16,
        f => f,
    };
    let buf = match format {
        WeightFormat::F32 => {
            *bytes += 4 * v.len() as u64;
            b.upload(v)?
        }
        WeightFormat::Bf16 => {
            let raw: Vec<u8> = v
                .iter()
                .flat_map(|&x| f32_to_bf16(x).to_le_bytes())
                .collect();
            *bytes += raw.len() as u64;
            b.upload_bytes(&raw)?
        }
        WeightFormat::Nvfp4 => {
            let raw = encode_nvfp4(v, rows, k);
            *bytes += raw.len() as u64;
            b.upload_bytes(&raw)?
        }
        WeightFormat::Q4G64 | WeightFormat::Q5G64 | WeightFormat::Q6G64 | WeightFormat::Q8G32 => {
            let raw = encode_row_split(format, v, rows, k).expect("row-split format");
            *bytes += raw.len() as u64;
            b.upload_bytes(&raw)?
        }
        f => {
            return Err(Error::Unsupported(format!(
                "qwen3_tts: weight format {}",
                f.name()
            )))
        }
    };
    Ok(Mat {
        buf,
        format,
        rows,
        k,
    })
}

struct Loader<'a, B: Backend> {
    b: &'a B,
    st: &'a SafeTensors,
    bytes: u64,
}

impl<B: Backend> Loader<'_, B> {
    fn values(&self, name: &str, shape: &[u64]) -> Result<Vec<f32>> {
        let (v, s) = self.st.read_f32(name)?;
        if s != shape {
            return Err(Error::Config(format!("{name}: shape {s:?}, expected {shape:?}")));
        }
        Ok(v)
    }

    fn vector(&mut self, name: &str, len: usize) -> Result<B::Buffer> {
        let v = self.values(name, &[len as u64])?;
        self.upload_vec(&v)
    }

    fn upload_vec(&mut self, v: &[f32]) -> Result<B::Buffer> {
        self.bytes += 4 * v.len() as u64;
        self.b.upload(v)
    }

    fn mat(&mut self, v: &[f32], rows: usize, k: usize, f: WeightFormat) -> Result<Mat<B>> {
        upload_mat(self.b, v, rows, k, f, &mut self.bytes)
    }

    fn matrix(&mut self, name: &str, rows: usize, k: usize, f: WeightFormat) -> Result<Mat<B>> {
        let v = self.values(name, &[rows as u64, k as u64])?;
        self.mat(&v, rows, k, f)
    }

    /// Matrices of the same `k` stacked by rows.
    fn stacked(&mut self, parts: &[(&str, usize)], k: usize, f: WeightFormat) -> Result<Mat<B>> {
        let rows = parts.iter().map(|p| p.1).sum();
        let mut v = Vec::with_capacity(rows * k);
        for &(name, r) in parts {
            v.extend(self.values(name, &[r as u64, k as u64])?);
        }
        self.mat(&v, rows, k, f)
    }

    /// A `[dim]` norm weight repeated `heads` times.
    fn tiled(&mut self, name: &str, dim: usize, heads: usize) -> Result<B::Buffer> {
        let v = self.values(name, &[dim as u64])?;
        let t: Vec<f32> = (0..heads).flat_map(|_| v.iter().copied()).collect();
        self.upload_vec(&t)
    }

    fn linear(
        &mut self,
        prefix: &str,
        rows: usize,
        k: usize,
        bias: bool,
        f: WeightFormat,
    ) -> Result<Linear<B>> {
        Ok(Linear {
            w: self.matrix(&format!("{prefix}.weight"), rows, k, f)?,
            bias: if bias {
                Some(self.vector(&format!("{prefix}.bias"), rows)?)
            } else {
                None
            },
        })
    }

    fn stack(&mut self, prefix: &str, c: &LmConfig, f: WeightFormat) -> Result<LmStack<B>> {
        let (h, hd) = (c.hidden, c.head_dim);
        let (qd, kvd) = (c.heads * hd, c.kv_heads * hd);
        let mut layers = Vec::with_capacity(c.layers);
        for n in 0..c.layers {
            let p = |s: &str| format!("{prefix}.layers.{n}.{s}");
            layers.push(LmLayer {
                attn_norm: self.vector(&p("input_layernorm.weight"), h)?,
                ffn_norm: self.vector(&p("post_attention_layernorm.weight"), h)?,
                qkv: self.stacked(
                    &[
                        (&p("self_attn.q_proj.weight"), qd),
                        (&p("self_attn.k_proj.weight"), kvd),
                        (&p("self_attn.v_proj.weight"), kvd),
                    ],
                    h,
                    f,
                )?,
                qd,
                kvd,
                o: self.matrix(&p("self_attn.o_proj.weight"), h, qd, f)?,
                q_norm: self.tiled(&p("self_attn.q_norm.weight"), hd, c.heads)?,
                k_norm: self.tiled(&p("self_attn.k_norm.weight"), hd, c.kv_heads)?,
                gate_up: self.stacked(
                    &[
                        (&p("mlp.gate_proj.weight"), c.ffn),
                        (&p("mlp.up_proj.weight"), c.ffn),
                    ],
                    h,
                    f,
                )?,
                ffn: c.ffn,
                down: self.matrix(&p("mlp.down_proj.weight"), h, c.ffn, f)?,
            });
        }
        Ok(LmStack {
            layers,
            norm: self.vector(&format!("{prefix}.norm.weight"), h)?,
        })
    }

    /// `Conv1d` weight `[cout, cin / groups, k]` as an im2col matrix `[cout, k * cin]`
    /// (block-diagonal when depthwise).
    fn conv(
        &mut self,
        prefix: &str,
        cin: usize,
        cout: usize,
        k: usize,
        dil: usize,
        depthwise: bool,
        f: WeightFormat,
    ) -> Result<Conv<B>> {
        let per = if depthwise { 1 } else { cin };
        let w = self.values(
            &format!("{prefix}.weight"),
            &[cout as u64, per as u64, k as u64],
        )?;
        let mut m = vec![0f32; cout * k * cin];
        for o in 0..cout {
            for i in 0..per {
                let ci = if depthwise { o } else { i };
                for j in 0..k {
                    m[o * k * cin + j * cin + ci] = w[(o * per + i) * k + j];
                }
            }
        }
        Ok(Conv {
            w: self.mat(&m, cout, k * cin, f)?,
            bias: self.vector(&format!("{prefix}.bias"), cout)?,
            cin,
            cout,
            k,
            dil,
        })
    }

    /// `ConvTranspose1d` weight `[cin, cout, k]` (`k` = `s` or `2s`) as [`ConvT`] matrices.
    fn conv_t(
        &mut self,
        prefix: &str,
        cin: usize,
        cout: usize,
        s: usize,
        k: usize,
        f: WeightFormat,
    ) -> Result<ConvT<B>> {
        if k != s && k != 2 * s {
            return Err(Error::Unsupported(format!(
                "{prefix}: transposed conv kernel {k}, stride {s}"
            )));
        }
        let w = self.values(
            &format!("{prefix}.weight"),
            &[cin as u64, cout as u64, k as u64],
        )?;
        let taps = |first: usize| -> Vec<f32> {
            let mut m = vec![0f32; s * cout * cin];
            for r in 0..s {
                for o in 0..cout {
                    for i in 0..cin {
                        m[(r * cout + o) * cin + i] = w[(i * cout + o) * k + first + r];
                    }
                }
            }
            m
        };
        let cur = self.mat(&taps(0), s * cout, cin, f)?;
        let prev = if k == 2 * s {
            Some(self.mat(&taps(s), s * cout, cin, f)?)
        } else {
            None
        };
        Ok(ConvT {
            cur,
            prev,
            bias: self.vector(&format!("{prefix}.bias"), cout)?,
            cin,
            cout,
            s,
        })
    }

    fn snake(&mut self, prefix: &str, dim: usize) -> Result<Snake<B>> {
        let a = self.values(&format!("{prefix}.alpha"), &[dim as u64])?;
        let bt = self.values(&format!("{prefix}.beta"), &[dim as u64])?;
        let alpha: Vec<f32> = a.iter().map(|x| x.exp()).collect();
        let inv_beta: Vec<f32> = bt.iter().map(|x| 1.0 / (x.exp() + 1e-9)).collect();
        Ok(Snake {
            alpha: self.upload_vec(&alpha)?,
            inv_beta: self.upload_vec(&inv_beta)?,
            dim,
        })
    }

    /// A matrix with each row `r` multiplied by `scale[r]` (and its bias, if any).
    fn scaled(
        &mut self,
        name: &str,
        rows: usize,
        k: usize,
        scale: &[f32],
        f: WeightFormat,
    ) -> Result<Mat<B>> {
        let mut v = self.values(name, &[rows as u64, k as u64])?;
        for (r, row) in v.chunks_exact_mut(k).enumerate() {
            row.iter_mut().for_each(|x| *x *= scale[r]);
        }
        self.mat(&v, rows, k, f)
    }
}

pub fn load_lm<B: Backend>(
    b: &B,
    dir: &Path,
    c: &TtsConfig,
    p: Precision,
) -> Result<(TalkerWeights<B>, PredictorWeights<B>, u64)> {
    let st = SafeTensors::open_dir(dir)?;
    let mut l = Loader { b, st: &st, bytes: 0 };
    let (t, pc) = (&c.talker, &c.predictor);
    let stack = l.stack("talker.model", t, p.lm)?;
    let codec_embed = l.matrix("talker.model.codec_embedding.weight", t.vocab, t.hidden, p.heads)?;
    let codec_head = l.matrix("talker.codec_head.weight", t.vocab, t.hidden, p.heads)?;
    let text_fc1 = l.linear(
        "talker.text_projection.linear_fc1",
        c.text_hidden,
        c.text_hidden,
        true,
        p.heads,
    )?;
    let text_fc2 = l.linear(
        "talker.text_projection.linear_fc2",
        t.hidden,
        c.text_hidden,
        true,
        p.heads,
    )?;
    let (raw, dtype, shape) = st.read_raw("talker.model.text_embedding.weight")?;
    if dtype != "BF16" || shape != [c.text_vocab as u64, c.text_hidden as u64] {
        return Err(Error::Config(format!(
            "talker.model.text_embedding.weight: {dtype} {shape:?}"
        )));
    }
    let text_embed = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect();
    let talker = TalkerWeights {
        stack,
        codec_embed,
        codec_head,
        text_fc1,
        text_fc2,
        text_embed,
    };
    let pstack = l.stack("talker.code_predictor.model", pc, p.lm)?;
    let mut embeds = Vec::with_capacity(c.groups - 1);
    let mut heads = Vec::with_capacity(c.groups - 1);
    for g in 0..c.groups - 1 {
        embeds.push(l.matrix(
            &format!("talker.code_predictor.model.codec_embedding.{g}.weight"),
            pc.vocab,
            t.hidden,
            p.heads,
        )?);
        heads.push(l.matrix(
            &format!("talker.code_predictor.lm_head.{g}.weight"),
            pc.vocab,
            pc.hidden,
            p.heads,
        )?);
    }
    if pc.hidden != t.hidden {
        return Err(Error::Unsupported(
            "code predictor narrower than the talker (small_to_mtp_projection)".into(),
        ));
    }
    let bytes = l.bytes;
    Ok((
        talker,
        PredictorWeights {
            stack: pstack,
            embeds,
            heads,
        },
        bytes,
    ))
}

pub fn load_codec<B: Backend>(
    b: &B,
    dir: &Path,
    c: &CodecConfig,
    f: WeightFormat,
) -> Result<(CodecWeights<B>, u64)> {
    let st = SafeTensors::open(vec![dir.join("speech_tokenizer").join("model.safetensors")])?;
    let mut l = Loader { b, st: &st, bytes: 0 };
    let p = "decoder";
    let (cs, vq) = (c.codebook_size, c.vq_dim);
    let mut codebooks = Vec::with_capacity(c.quantizers);
    for q in 0..c.quantizers {
        let name = if q == 0 {
            format!("{p}.quantizer.rvq_first.vq.layers.0._codebook")
        } else {
            format!("{p}.quantizer.rvq_rest.vq.layers.{}._codebook", q - 1)
        };
        let usage = l.values(&format!("{name}.cluster_usage"), &[cs as u64])?;
        let mut sum = l.values(&format!("{name}.embedding_sum"), &[cs as u64, vq as u64])?;
        for (r, row) in sum.chunks_exact_mut(vq).enumerate() {
            let u = usage[r].max(1e-5);
            row.iter_mut().for_each(|x| *x /= u);
        }
        // Looked up, not multiplied: F32 only for the exact codec, else BF16 (half the bytes).
        let cbf = if f == WeightFormat::F32 {
            WeightFormat::F32
        } else {
            WeightFormat::Bf16
        };
        codebooks.push(l.mat(&sum, cs, vq, cbf)?);
    }
    // The 1x1 conv weights are [out, in, 1]: read them as matrices.
    let first_out = {
        let v = l.values(
            &format!("{p}.quantizer.rvq_first.output_proj.weight"),
            &[c.codebook_dim as u64, vq as u64, 1],
        )?;
        l.mat(&v, c.codebook_dim, vq, f)?
    };
    let rest_out = {
        let v = l.values(
            &format!("{p}.quantizer.rvq_rest.output_proj.weight"),
            &[c.codebook_dim as u64, vq as u64, 1],
        )?;
        l.mat(&v, c.codebook_dim, vq, f)?
    };
    let pre_conv = l.conv(&format!("{p}.pre_conv.conv"), c.codebook_dim, c.latent, 3, 1, false, f)?;
    let tp = format!("{p}.pre_transformer");
    let input_proj = l.linear(&format!("{tp}.input_proj"), c.hidden, c.latent, true, f)?;
    let d = c.heads * c.head_dim;
    let mut layers = Vec::with_capacity(c.layers);
    for n in 0..c.layers {
        let q = |s: &str| format!("{tp}.layers.{n}.{s}");
        let attn_scale = l.values(&q("self_attn_layer_scale.scale"), &[c.hidden as u64])?;
        let mlp_scale = l.values(&q("mlp_layer_scale.scale"), &[c.hidden as u64])?;
        layers.push(CodecLayer {
            attn_norm: l.vector(&q("input_layernorm.weight"), c.hidden)?,
            ffn_norm: l.vector(&q("post_attention_layernorm.weight"), c.hidden)?,
            qkv: l.stacked(
                &[
                    (&q("self_attn.q_proj.weight"), d),
                    (&q("self_attn.k_proj.weight"), d),
                    (&q("self_attn.v_proj.weight"), d),
                ],
                c.hidden,
                f,
            )?,
            d,
            o: l.scaled(&q("self_attn.o_proj.weight"), c.hidden, d, &attn_scale, f)?,
            gate_up: l.stacked(
                &[
                    (&q("mlp.gate_proj.weight"), c.ffn),
                    (&q("mlp.up_proj.weight"), c.ffn),
                ],
                c.hidden,
                f,
            )?,
            ffn: c.ffn,
            down: l.scaled(&q("mlp.down_proj.weight"), c.hidden, c.ffn, &mlp_scale, f)?,
        });
    }
    let norm = l.vector(&format!("{tp}.norm.weight"), c.hidden)?;
    let output_proj = l.linear(&format!("{tp}.output_proj"), c.latent, c.hidden, true, f)?;
    let mut upsample = Vec::with_capacity(c.upsampling_ratios.len());
    for (i, &r) in c.upsampling_ratios.iter().enumerate() {
        let u = format!("{p}.upsample.{i}");
        let ct = l.conv_t(&format!("{u}.0.conv"), c.latent, c.latent, r, r, f)?;
        let dw = l.conv(&format!("{u}.1.dwconv.conv"), c.latent, c.latent, 7, 1, true, f)?;
        let norm = (
            l.vector(&format!("{u}.1.norm.weight"), c.latent)?,
            l.vector(&format!("{u}.1.norm.bias"), c.latent)?,
        );
        let pw1 = l.linear(&format!("{u}.1.pwconv1"), 4 * c.latent, c.latent, true, f)?;
        let gamma = l.values(&format!("{u}.1.gamma"), &[c.latent as u64])?;
        let pw2 = Linear {
            w: l.scaled(&format!("{u}.1.pwconv2.weight"), c.latent, 4 * c.latent, &gamma, f)?,
            bias: {
                let bias = l.values(&format!("{u}.1.pwconv2.bias"), &[c.latent as u64])?;
                let scaled: Vec<f32> = bias.iter().zip(&gamma).map(|(x, g)| x * g).collect();
                Some(l.upload_vec(&scaled)?)
            },
        };
        upsample.push((
            ct,
            ConvNext {
                dw,
                norm,
                pw1,
                pw2,
            },
        ));
    }
    let conv_in = l.conv(&format!("{p}.decoder.0.conv"), c.latent, c.decoder_dim, 7, 1, false, f)?;
    let mut blocks = Vec::with_capacity(c.upsample_rates.len());
    for (i, &r) in c.upsample_rates.iter().enumerate() {
        let (cin, cout) = (c.decoder_dim >> i, c.decoder_dim >> (i + 1));
        let bp = format!("{p}.decoder.{}.block", i + 1);
        let act = l.snake(&format!("{bp}.0"), cin)?;
        let up = l.conv_t(&format!("{bp}.1.conv"), cin, cout, r, 2 * r, f)?;
        let mut units = Vec::with_capacity(3);
        for (j, dil) in [1usize, 3, 9].into_iter().enumerate() {
            let up_ = format!("{bp}.{}", j + 2);
            units.push(ResUnit {
                act1: l.snake(&format!("{up_}.act1"), cout)?,
                conv1: l.conv(&format!("{up_}.conv1.conv"), cout, cout, 7, dil, false, f)?,
                act2: l.snake(&format!("{up_}.act2"), cout)?,
                conv2: {
                    let w = l.values(
                        &format!("{up_}.conv2.conv.weight"),
                        &[cout as u64, cout as u64, 1],
                    )?;
                    Linear {
                        w: l.mat(&w, cout, cout, f)?,
                        bias: Some(l.vector(&format!("{up_}.conv2.conv.bias"), cout)?),
                    }
                },
            });
        }
        blocks.push(DecoderBlock { act, up, units });
    }
    let n = c.upsample_rates.len();
    let last = c.decoder_dim >> n;
    let act_out = l.snake(&format!("{p}.decoder.{}", n + 1), last)?;
    let conv_out = l.conv(&format!("{p}.decoder.{}.conv", n + 2), last, 1, 7, 1, false, f)?;
    let bytes = l.bytes;
    Ok((
        CodecWeights {
            codebooks,
            first_out,
            rest_out,
            pre_conv,
            input_proj,
            layers,
            norm,
            output_proj,
            upsample,
            conv_in,
            blocks,
            act_out,
            conv_out,
        },
        bytes,
    ))
}
