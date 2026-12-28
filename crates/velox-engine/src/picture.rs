//! A request's image on its way to the vision tower: decoded here, resized and patchified on the
//! device when it can be, else preprocessed on the host. Both give the tower the same values.

use std::sync::Arc;

use velox_core::Result;
use velox_frontend::image::{preprocess, smart_resize, ImagePatches, PATCH};
use velox_models::qwen3_5::PatchSource;
use velox_models::resize::resizable_on_device;

/// Decoded bytes an image may have to be resized on the device (16 MiB: 5.6 megapixels). A waiting
/// request holds its decoded images in system RAM; larger ones are cheaper to hold as patches.
const DEVICE_IMAGE_BYTES: usize = 16 << 20;

/// `VELOX_GPU_RESIZE=0` keeps the chat model's image preprocessing on the host.
pub(crate) fn device_resize() -> bool {
    !std::env::var("VELOX_GPU_RESIZE").is_ok_and(|v| v == "0")
}

/// An image of a prompt. Clones share the pixels.
#[derive(Clone, Debug)]
pub struct Picture {
    /// Patch grid (rows, columns), both even.
    pub grid_h: usize,
    pub grid_w: usize,
    /// Content hash (pixels and size) for prefix-cache keys. The two kinds of [`Pixels`] hash
    /// differently, so one server must always choose alike for one image: the choice depends only
    /// on the image and settings fixed at start.
    pub hash: u64,
    pixels: Pixels,
}

#[derive(Clone, Debug)]
enum Pixels {
    Patches(Arc<Vec<f32>>),
    Rgb { data: Arc<Vec<u8>>, width: usize, height: usize },
}

impl Picture {
    /// A decoded RGB8 image within `[min_pixels, max_pixels]`; `on_device`: leave the resizing to
    /// the device where the image's size allows.
    pub(crate) fn new(
        rgb: Vec<u8>,
        width: usize,
        height: usize,
        (min_pixels, max_pixels): (u64, u64),
        on_device: bool,
    ) -> Result<Self> {
        let (rh, rw) = smart_resize(height, width, min_pixels, max_pixels)?;
        if !on_device || rgb.len() > DEVICE_IMAGE_BYTES || !resizable_on_device(width, height, rw) {
            return preprocess(&rgb, width, height, min_pixels, max_pixels).map(Self::from);
        }
        let hash = pixel_hash(&rgb, [width, height, rw, rh]);
        let pixels = Pixels::Rgb { data: Arc::new(rgb), width, height };
        Ok(Picture { grid_h: rh / PATCH, grid_w: rw / PATCH, hash, pixels })
    }

    /// What the vision tower reads.
    pub(crate) fn source(&self) -> PatchSource<'_> {
        match &self.pixels {
            Pixels::Patches(p) => PatchSource::Patches(p),
            Pixels::Rgb { data, width, height } => {
                PatchSource::Rgb { data, width: *width, height: *height }
            }
        }
    }
}

impl From<ImagePatches> for Picture {
    fn from(p: ImagePatches) -> Self {
        Picture { grid_h: p.grid_h, grid_w: p.grid_w, hash: p.hash, pixels: Pixels::Patches(p.data) }
    }
}

/// Hashes the pixels eight bytes at a time (a 1920x1080 image is 6 MB). Prompt keys use the low 31
/// bits, and a product's low bits depend only on its factors' low bits: the shift folds the high
/// ones in after every word.
fn pixel_hash(rgb: &[u8], sizes: [usize; 4]) -> u64 {
    let mix = |h: u64, w: u64| {
        let h = (h ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^ (h >> 32)
    };
    let h = sizes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &s| mix(h, s as u64));
    let words = rgb.chunks_exact(8);
    let mut last = [0u8; 8];
    last[..words.remainder().len()].copy_from_slice(words.remainder());
    let h = words.fold(h, |h, w| mix(h, u64::from_le_bytes(w.try_into().expect("8 bytes"))));
    mix(h, u64::from_le_bytes(last))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: (u64, u64) = (32 * 32, 256 * 256);

    fn rgb(w: usize, h: usize) -> Vec<u8> {
        (0..w * h * 3).map(|i| (i * 31 % 251) as u8).collect()
    }

    #[test]
    fn device_and_host_agree_on_the_grid() {
        for (w, h) in [(640, 360), (100, 300), (256, 256), (33, 47)] {
            let device = Picture::new(rgb(w, h), w, h, LIMITS, true).unwrap();
            let host = Picture::new(rgb(w, h), w, h, LIMITS, false).unwrap();
            assert!(matches!(device.source(), PatchSource::Rgb { width, height, .. } if (width, height) == (w, h)));
            assert!(matches!(host.source(), PatchSource::Patches(p) if p.len() == host.grid_h * host.grid_w * 1536));
            assert_eq!((device.grid_h, device.grid_w), (host.grid_h, host.grid_w), "{w}x{h}");
        }
    }

    #[test]
    fn large_images_stay_on_the_host() {
        let (w, h) = (3000, 2000);
        let p = Picture::new(vec![7; w * h * 3], w, h, LIMITS, true).unwrap();
        assert!(matches!(p.source(), PatchSource::Patches(_)));
    }

    /// Any one changed byte must change the bits prompt keys keep.
    #[test]
    fn key_bits_see_every_byte_and_the_size() {
        let key = |d: &[u8], s| pixel_hash(d, s) as u32 & 0x7fff_ffff;
        let (base, sizes) = (rgb(9, 5), [9, 5, 32, 32]);
        let want = key(&base, sizes);
        assert_eq!(want, key(&base.clone(), sizes));
        for i in 0..base.len() {
            for bit in [0x01, 0x80] {
                let mut d = base.clone();
                d[i] ^= bit;
                assert_ne!(key(&d, sizes), want, "byte {i}, bit {bit:#x}");
            }
        }
        assert_ne!(key(&base, [5, 9, 32, 32]), want);
        assert_ne!(key(&base, [9, 5, 64, 32]), want);
    }
}
