//! OpenOCR v2 (`Yesianrohn/OpenOCRv2`, Apache-2.0). This module holds what the detector and the
//! recognizer share: reading the checkpoint and the layers as the `Backend` contract runs them.

pub mod det;
pub mod geometry;
pub mod image;
pub mod pipeline;
pub mod rec_ctc;

use std::path::Path;

use velox_core::backend::{ActPolicy, WeightView};
use velox_core::format::{f32_to_bf16, f32_to_f16};
use velox_core::{Backend, Conv2dShape, Error, Result, WeightFormat};

use crate::qwen3_5::hf::SafeTensors;

/// A dense layer's `[out, in]` matrix and optional FP32 bias on the device.
struct Linear<B: Backend> {
    weight: B::Buffer,
    /// F32 (the detector: BF16 moves its polygons) or BF16 (the recognizer).
    format: WeightFormat,
    bias: Option<B::Buffer>,
    out: usize,
    inp: usize,
}

impl<B: Backend> Linear<B> {
    /// `y[rows, out] = x[rows, inp] · Wᵀ + bias`.
    fn run(&self, b: &B, x: &B::Buffer, y: &mut B::Buffer, rows: usize) -> Result<()> {
        let view = WeightView {
            buf: &self.weight,
            format: self.format,
            parent_rows: self.out,
            k: self.inp,
            row_begin: 0,
            rows: self.out,
            act: ActPolicy::A16Only,
        };
        b.linear(x, &view, y, rows)?;
        match &self.bias {
            Some(bias) => b.add_bias(y, bias, rows, self.out),
            None => Ok(()),
        }
    }
}

/// A convolution over NHWC features; its weight is already in [`Conv2dShape`] order, and a
/// following batch norm is folded into it.
struct Conv<B: Backend> {
    weight: B::Buffer,
    bias: Option<B::Buffer>,
    c_in: usize,
    c_out: usize,
    kernel: [usize; 2],
    groups: usize,
    /// `weight` is packed FP16 (see [`Backend::conv2d_f16`]); else FP32.
    half: bool,
}

impl<B: Backend> Conv<B> {
    /// Runs on `images` feature maps of `h x w`, zero-padded by `pad`; returns the output size.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        b: &B,
        x: &B::Buffer,
        y: &mut B::Buffer,
        images: usize,
        (h, w): (usize, usize),
        stride: [usize; 2],
        pad: [usize; 2],
    ) -> Result<(usize, usize)> {
        let shape = Conv2dShape {
            images,
            h,
            w,
            c_in: self.c_in,
            c_out: self.c_out,
            kernel: self.kernel,
            stride,
            pad,
            pad_end: pad,
            groups: self.groups,
        };
        self.apply(b, x, y, shape)?;
        Ok((shape.out_h(), shape.out_w()))
    }

    fn apply(&self, b: &B, x: &B::Buffer, y: &mut B::Buffer, shape: Conv2dShape) -> Result<()> {
        if self.half {
            b.conv2d_f16(x, &self.weight, self.bias.as_ref(), y, shape)
        } else {
            b.conv2d(x, &self.weight, self.bias.as_ref(), y, shape)
        }
    }
}

/// Reads one component's `model.safetensors` and uploads layers from it.
struct Loader<'a, B: Backend> {
    b: &'a B,
    st: SafeTensors,
}

impl<'a, B: Backend> Loader<'a, B> {
    fn open(b: &'a B, dir: &Path) -> Result<Self> {
        Ok(Loader {
            b,
            st: SafeTensors::open_dir(dir)?,
        })
    }

    /// A tensor as f32 with its shape, checked against `shape`.
    fn read(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let (data, got) = self.st.read_f32(name)?;
        if got.iter().map(|&d| d as usize).ne(shape.iter().copied()) {
            return Err(Error::Config(format!(
                "{name}: shape {got:?}, expected {shape:?}"
            )));
        }
        Ok(data)
    }

    fn upload(&self, name: &str, shape: &[usize]) -> Result<B::Buffer> {
        self.b.upload(&self.read(name, shape)?)
    }

    /// A matrix stored BF16.
    fn matrix(&self, values: &[f32]) -> Result<B::Buffer> {
        let bytes: Vec<u8> = values.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
        self.b.upload_bytes(&bytes)
    }

    /// A convolution from its values in [`Conv2dShape`] order: FP16 where the channels per group
    /// come in eights (dense convolutions), else FP32 (depthwise ones and the RGB stem).
    fn convolution(
        &self,
        values: &[f32],
        bias: Option<B::Buffer>,
        c_in: usize,
        c_out: usize,
        kernel: [usize; 2],
        groups: usize,
    ) -> Result<Conv<B>> {
        let half = (c_in / groups) % 8 == 0 && (groups == 1 || (c_out / groups) % 4 == 0);
        let weight = if half {
            let bytes: Vec<u8> = values.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
            self.b.upload_bytes(&bytes)?
        } else {
            self.b.upload(values)?
        };
        Ok(Conv { weight, bias, c_in, c_out, kernel, groups, half })
    }

    fn linear(&self, name: &str, out: usize, inp: usize, bias: bool) -> Result<Linear<B>> {
        Ok(Linear {
            format: WeightFormat::Bf16,
            weight: self.matrix(&self.read(&format!("{name}.weight"), &[out, inp])?)?,
            bias: bias
                .then(|| self.upload(&format!("{name}.bias"), &[out]))
                .transpose()?,
            out,
            inp,
        })
    }

    /// A torch `[c_out, c_in / groups, kh, kw]` kernel in [`Conv2dShape`] order.
    fn kernel(
        &self,
        name: &str,
        c_out: usize,
        c_in: usize,
        k: [usize; 2],
        groups: usize,
    ) -> Result<Vec<f32>> {
        let gin = c_in / groups;
        let torch = self.read(&format!("{name}.weight"), &[c_out, gin, k[0], k[1]])?;
        let taps = k[0] * k[1];
        let mut out = vec![0f32; torch.len()];
        for (i, v) in out.iter_mut().enumerate() {
            let (co, tap, ci) = (i / (taps * gin), i / gin % taps, i % gin);
            *v = torch[(co * gin + ci) * taps + tap];
        }
        Ok(out)
    }

    fn conv(
        &self,
        name: &str,
        c_out: usize,
        c_in: usize,
        k: [usize; 2],
        groups: usize,
        bias: bool,
    ) -> Result<Conv<B>> {
        let bias = bias
            .then(|| self.upload(&format!("{name}.bias"), &[c_out]))
            .transpose()?;
        self.convolution(&self.kernel(name, c_out, c_in, k, groups)?, bias, c_in, c_out, k, groups)
    }

    /// A bias-free convolution followed by batch norm (inference statistics), as one layer.
    #[allow(clippy::too_many_arguments)]
    fn conv_bn(
        &self,
        conv: &str,
        bn: &str,
        c_out: usize,
        c_in: usize,
        k: [usize; 2],
        groups: usize,
    ) -> Result<Conv<B>> {
        let mut weight = self.kernel(conv, c_out, c_in, k, groups)?;
        let read = |part: &str| self.read(&format!("{bn}.{part}"), &[c_out]);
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
        let per_out = weight.len() / c_out;
        for (i, v) in weight.iter_mut().enumerate() {
            *v *= scale[i / per_out];
        }
        let bias: Vec<f32> = (0..c_out).map(|c| beta[c] - mean[c] * scale[c]).collect();
        self.convolution(&weight, Some(self.b.upload(&bias)?), c_in, c_out, k, groups)
    }
}
