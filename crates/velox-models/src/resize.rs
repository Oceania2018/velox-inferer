//! Image preprocessing on the device: decoded RGB8 images of mixed sizes are copied over and
//! [`Backend::resize_patchify`] resamples, normalises and patchifies them into the vision tower's
//! input, value for value what `velox_frontend::image::preprocess` computes.

use std::collections::HashMap;

use velox_core::backend::{Backend, Fence, ResizeImage, ResizePlan, RESIZE_PATCH, RESIZE_PATCH_FEATURES};
use velox_core::{Error, Result};
use velox_frontend::image::{coefficients, pixel_lut};

/// Bytes one image's decoded pixels, and its half-resized intermediate, may take to be resized on
/// the device (16 megapixels). Larger images are preprocessed on the host.
pub const RESIZE_MAX_BYTES: usize = 48 << 20;

/// Whether a `width x height` image resized to `out_width` columns fits [`RESIZE_MAX_BYTES`].
pub fn resizable_on_device(width: usize, height: usize, out_width: usize) -> bool {
    let bytes = |w: usize| w.checked_mul(height).and_then(|n| n.checked_mul(3));
    [width, out_width].into_iter().all(|w| bytes(w).is_some_and(|n| n <= RESIZE_MAX_BYTES))
}

/// A decoded image bound for the patch rows from `patch` on.
pub(crate) struct RgbAt<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub patch: usize,
}

/// The pinned memory the decoded pixels are copied through, kept between calls.
pub(crate) struct RawStaging<B: Backend> {
    host: Option<B::Buffer>,
    /// The point after the device's last copy out of `host` (`Some(None)`: no fences).
    copied: Option<Option<Fence>>,
}

impl<B: Backend> Default for RawStaging<B> {
    fn default() -> Self {
        RawStaging { host: None, copied: None }
    }
}

/// The plan for `images`, all resized to `out_width x out_height`, with their pixels back to back
/// (4-byte aligned) in the source buffer.
fn plan(images: &[RgbAt<'_>], out_width: usize, out_height: usize) -> ResizePlan {
    let mut spans: Vec<[u32; 3]> = Vec::new();
    let mut weights: Vec<f32> = Vec::new();
    // Images of one size share their taps.
    let mut seen: HashMap<(usize, usize), usize> = HashMap::new();
    let mut taps = |input: usize, output: usize| {
        *seen.entry((input, output)).or_insert_with(|| {
            let first = spans.len();
            for (begin, w) in coefficients(input, output) {
                spans.push([begin as u32, w.len() as u32, weights.len() as u32]);
                weights.extend(w);
            }
            first
        })
    };
    let (mut src, mut tmp) = (0, 0);
    let jobs = images
        .iter()
        .map(|i| {
            let job = ResizeImage {
                src,
                width: i.width,
                height: i.height,
                out_width,
                out_height,
                x_spans: taps(i.width, out_width),
                y_spans: taps(i.height, out_height),
                tmp,
                patch: i.patch,
            };
            src += i.data.len().next_multiple_of(4);
            tmp += i.height * out_width * 3;
            job
        })
        .collect();
    ResizePlan { images: jobs, spans, weights, lut: pixel_lut() }
}

/// Resizes `images` into `out` (`[rows, 1536]`) at their patch rows, each to the `gh x gw` patch
/// grid. `src` receives the pixels and `tmp` the intermediate: both are free for any use
/// afterwards, and the images are taken in as many calls as they need to fit them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resize_images<B: Backend>(
    b: &B,
    images: &[RgbAt<'_>],
    gh: usize,
    gw: usize,
    staging: &mut RawStaging<B>,
    src: &mut B::Buffer,
    tmp: &mut B::Buffer,
    out: &mut B::Buffer,
) -> Result<()> {
    let (out_width, out_height) = (gw * RESIZE_PATCH, gh * RESIZE_PATCH);
    let (src_cap, tmp_cap) = (4 * b.len(src), 4 * b.len(tmp));
    let mut first = 0;
    while first < images.len() {
        let (mut bytes, mut mid, mut end) = (0usize, 0usize, first);
        for i in &images[first..] {
            if i.data.len() != i.width * i.height * 3 {
                return Err(Error::Shape(format!("resize: {}x{} RGB image of {} bytes", i.width, i.height, i.data.len())));
            }
            let (more, more_mid) = (i.data.len().next_multiple_of(4), i.height * out_width * 3);
            if bytes + more > src_cap || mid + more_mid > tmp_cap {
                break;
            }
            (bytes, mid, end) = (bytes + more, mid + more_mid, end + 1);
        }
        if end == first {
            let i = &images[first];
            return Err(Error::Shape(format!("resize: a {}x{} image does not fit the workspace", i.width, i.height)));
        }
        let chunk = &images[first..end];
        upload(b, chunk, bytes, staging, src)?;
        b.resize_patchify(src, &plan(chunk, out_width, out_height), tmp, out)?;
        first = end;
    }
    Ok(())
}

/// Copies the images' pixels into `src`, back to back (4-byte aligned): through pinned memory
/// where the backend has it, so the copy queues behind the device's work instead of draining it.
fn upload<B: Backend>(
    b: &B,
    images: &[RgbAt<'_>],
    bytes: usize,
    staging: &mut RawStaging<B>,
    src: &mut B::Buffer,
) -> Result<()> {
    let slots = bytes / 4;
    let pack = |dst: &mut [u8]| {
        let mut at = 0;
        for i in images {
            dst[at..at + i.data.len()].copy_from_slice(i.data);
            at += i.data.len().next_multiple_of(4);
        }
    };
    match staging.copied.take() {
        Some(Some(f)) => f.wait()?,
        Some(None) => b.synchronize()?,
        None => {}
    }
    if staging.host.as_ref().is_none_or(|h| b.len(h) < slots) {
        // The whole source buffer's size at once, so later calls reuse it.
        let host = b.alloc_host(b.len(src))?;
        staging.host = b.host_bytes(&host).is_some().then_some(host);
    }
    match staging.host.as_mut() {
        Some(host) => {
            pack(&mut b.host_bytes_mut(host).expect("pinned staging")[..bytes]);
            b.copy(host, 0, src, 0, slots)?;
            staging.copied = Some(b.fence()?);
        }
        None => {
            let mut packed = vec![0u8; bytes];
            pack(&mut packed);
            let values: Vec<f32> = packed
                .chunks_exact(4)
                .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect();
            b.write_at(src, 0, &values)?;
        }
    }
    Ok(())
}

/// Patch rows of a `gh x gw` grid's values.
pub(crate) fn grid_values(gh: usize, gw: usize) -> usize {
    gh * gw * RESIZE_PATCH_FEATURES
}

#[cfg(test)]
mod tests {
    use super::*;
    use velox_cpu::CpuBackend;
    use velox_frontend::image::preprocess;

    fn noise(w: usize, h: usize, seed: u64) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..w * h * 3)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect()
    }

    /// Sizes that shrink, grow, keep a side and keep both, resized in one batch and in several.
    #[test]
    fn matches_the_host_preprocessing_bit_for_bit() {
        let (gh, gw) = (4usize, 6usize);
        let (out_w, out_h) = (gw * RESIZE_PATCH, gh * RESIZE_PATCH);
        let sizes = [(640, 427), (31, 17), (out_w, out_h), (out_w, 200), (97, out_h), (500, 333), (640, 427)];
        let images: Vec<Vec<u8>> = sizes.iter().enumerate().map(|(i, &(w, h))| noise(w, h, i as u64 + 1)).collect();
        let at: Vec<RgbAt<'_>> = images
            .iter()
            .zip(sizes)
            .enumerate()
            .map(|(k, (data, (width, height)))| RgbAt { data, width, height, patch: k * gh * gw })
            .collect();
        let pixels = (out_w * out_h) as u64;
        let want: Vec<f32> = images
            .iter()
            .zip(sizes)
            .flat_map(|(data, (w, h))| {
                // The target size whatever the source's aspect: resize, then patchify unchanged.
                let resized = velox_frontend::image::resize_rgb(data, w, h, out_w, out_h);
                preprocess(&resized, out_w, out_h, pixels, pixels).unwrap().data.to_vec()
            })
            .collect();
        let b = CpuBackend::default();
        // 1 MB holds every image at once; 850 KB only the largest alone.
        for slots in [1 << 20, 640 * 427 * 3 / 4 + 8] {
            let mut src = b.alloc(slots).unwrap();
            let mut tmp = b.alloc(slots).unwrap();
            let mut out = b.alloc(want.len()).unwrap();
            resize_images(&b, &at, gh, gw, &mut RawStaging::default(), &mut src, &mut tmp, &mut out).unwrap();
            let mut got = vec![0f32; want.len()];
            b.download(&out, &mut got).unwrap();
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{slots} slots");
        }
    }

    #[test]
    fn an_image_past_the_buffers_is_refused() {
        let b = CpuBackend::default();
        let data = noise(64, 64, 1);
        let images = [RgbAt { data: &data, width: 64, height: 64, patch: 0 }];
        let (mut src, mut tmp, mut out) = (b.alloc(16).unwrap(), b.alloc(16).unwrap(), b.alloc(grid_values(2, 2)).unwrap());
        assert!(resize_images(&b, &images, 2, 2, &mut RawStaging::default(), &mut src, &mut tmp, &mut out).is_err());
    }

    #[test]
    fn oversized_images_stay_on_the_host() {
        assert!(resizable_on_device(4000, 4000, 256));
        assert!(!resizable_on_device(5000, 5000, 256));
        assert!(!resizable_on_device(8, 16_000_000, 256));
    }
}
