//! GGML helpers shared by the GGUF loaders and importers: Q5_K decoding (velox has no Q5_K
//! kernels) and exact power-of-two scaling of block types through their f16 scales.

use velox_core::format::{bf16_to_f32, f16_to_f32, f32_to_bf16};
use std::sync::atomic::{AtomicUsize, Ordering};

use velox_core::{Error, Result};

/// GGUF type ids used here.
pub const GGUF_F32: u32 = 0;
pub const GGUF_F16: u32 = 1;
pub const GGUF_Q8_0: u32 = 8;
pub const GGUF_Q4_K: u32 = 12;
pub const GGUF_Q5_K: u32 = 13;
pub const GGUF_Q6_K: u32 = 14;
pub const GGUF_BF16: u32 = 30;

/// Bytes of one Q5_K super-block (256 values).
pub const Q5_K_BLOCK: usize = 176;
/// Bytes of one Q8_0 block (32 values).
pub const Q8_0_BLOCK: usize = 34;

/// Q8_0 blocks (f16 scale + 32 int8) as bf16 words (little-endian): ggml's
/// `dequantize_row_q8_0` in f32, each value then rounded to nearest even.
pub fn q8_0_to_bf16(blocks: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks.len() / Q8_0_BLOCK * 64);
    for blk in blocks.chunks_exact(Q8_0_BLOCK) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for &q in &blk[2..] {
            out.extend_from_slice(&f32_to_bf16(d * f32::from(q as i8)).to_le_bytes());
        }
    }
    out
}

/// Q5_K blocks as bf16 words (little-endian): ggml's `dequantize_row_q5_K` in f32, each value
/// then rounded to nearest even.
pub fn q5_k_to_bf16(blocks: &[u8]) -> Vec<u8> {
    let scale_min = |j: usize, q: &[u8]| -> (u8, u8) {
        if j < 4 {
            (q[j] & 63, q[j + 4] & 63)
        } else {
            (
                (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4),
                (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
            )
        }
    };
    let mut out = Vec::with_capacity(blocks.len() / Q5_K_BLOCK * 512);
    for blk in blocks.chunks_exact(Q5_K_BLOCK) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let (scales, qh, qs) = (&blk[4..16], &blk[16..48], &blk[48..176]);
        let (mut u1, mut u2) = (1u8, 2u8);
        for (j, ql) in qs.chunks_exact(32).enumerate() {
            let (sc1, m1) = scale_min(2 * j, scales);
            let (sc2, m2) = scale_min(2 * j + 1, scales);
            let (d1, m1) = (d * f32::from(sc1), dmin * f32::from(m1));
            let (d2, m2) = (d * f32::from(sc2), dmin * f32::from(m2));
            for l in 0..32 {
                let hi = if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
                let v = d1 * (f32::from(ql[l] & 0xf) + hi) - m1;
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            for l in 0..32 {
                let hi = if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
                let v = d2 * (f32::from(ql[l] >> 4) + hi) - m2;
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    out
}

/// `h * 2^-shift` as f16 bits (round to nearest even) and whether that is exact. Normal results
/// are always exact; only a result in the subnormal range can lose low mantissa bits.
pub fn f16_scaled_pow2(h: u16, shift: u16) -> (u16, bool) {
    let exp = (h >> 10) & 0x1f;
    if h & 0x7fff == 0 || exp == 0x1f {
        return (h, true);
    }
    if exp > shift {
        return (h - (shift << 10), true);
    }
    // Subnormal result: a multiple of 2^-24. The f32 product is exact.
    let v = f16_to_f32(h).abs() * (-f32::from(shift)).exp2();
    let k = (v * 16_777_216.0).round_ties_even();
    (h & 0x8000 | k as u16, k / 16_777_216.0 == v)
}

/// (block bytes, offsets of the f16 scales in a block) of the block types whose values are
/// linear in their f16 scales.
fn scaled_blocks(ty: u32) -> Option<(usize, &'static [usize])> {
    match ty {
        GGUF_Q8_0 => Some((34, &[0])),
        GGUF_Q4_K => Some((144, &[0, 2])),
        GGUF_Q6_K => Some((210, &[208])),
        _ => None,
    }
}

/// Multiplies every value of `bytes` (GGUF type `ty`: bf16, Q8_0, Q4_K or Q6_K) by `2^-shift` in
/// place. bf16 and normal f16 scales scale exactly; a scale that lands in f16's subnormal range is
/// rounded (such a block's values are all below ~1e-2 · 2^-14). Returns (rounded, total) scales.
pub fn scale_pow2(name: &str, ty: u32, bytes: &mut [u8], shift: u16) -> Result<(usize, usize)> {
    if ty == GGUF_BF16 {
        let f = (-f32::from(shift)).exp2();
        for c in bytes.chunks_exact_mut(2) {
            let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) * f;
            c.copy_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        return Ok((0, bytes.len() / 2));
    }
    let (block, at) = scaled_blocks(ty).ok_or_else(|| {
        Error::Unsupported(format!("{name}: scaling ggml type {ty} by a power of two"))
    })?;
    let mut rounded = 0;
    for blk in bytes.chunks_exact_mut(block) {
        for &o in at {
            let (s, exact) = f16_scaled_pow2(u16::from_le_bytes([blk[o], blk[o + 1]]), shift);
            rounded += usize::from(!exact);
            blk[o..o + 2].copy_from_slice(&s.to_le_bytes());
        }
    }
    Ok((rounded, bytes.len() / block * at.len()))
}


static ROUNDED: AtomicUsize = AtomicUsize::new(0);
static SCALES: AtomicUsize = AtomicUsize::new(0);

/// [`scale_pow2`], adding to a process-wide tally of rounded scales ([`take_rounding`]).
pub fn scale_pow2_counted(name: &str, ty: u32, bytes: &mut [u8], shift: u16) -> Result<()> {
    let (rounded, total) = scale_pow2(name, ty, bytes, shift)?;
    ROUNDED.fetch_add(rounded, Ordering::Relaxed);
    SCALES.fetch_add(total, Ordering::Relaxed);
    Ok(())
}

/// (rounded, total) block scales since the last call, then resets the tally.
pub fn take_rounding() -> (usize, usize) {
    (ROUNDED.swap(0, Ordering::Relaxed), SCALES.swap(0, Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_scaling_is_exact_for_normals_and_rounds_subnormals() {
        // 1.0 / 4 = 0.25, exact.
        assert_eq!(f16_scaled_pow2(0x3c00, 2), (0x3400, true));
        // Smallest normal (2^-14) / 4 = 2^-16 = subnormal 0x0100, still exact.
        assert_eq!(f16_scaled_pow2(0x0400, 2), (0x0100, true));
        // Subnormal 3 * 2^-24 / 4 rounds to 1 * 2^-24 (0.75 -> 1), inexact.
        assert_eq!(f16_scaled_pow2(0x0003, 2), (0x0001, false));
        // Sign survives.
        assert_eq!(f16_scaled_pow2(0xbc00, 2), (0xb400, true));
    }

    #[test]
    fn q5_k_decodes_like_ggml() {
        // One block: d = 1, dmin = 0.5, every scale 1 and min 2 (sub-blocks 0..3 use the low
        // 6 bits), qh all set for the low sub-block of each pair, ql = 0x21.
        let mut blk = vec![0u8; Q5_K_BLOCK];
        blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        blk[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        for j in 0..4 {
            blk[4 + j] = 1; // scale of sub-blocks 0..3
            blk[8 + j] = 2; // min of sub-blocks 0..3
        }
        for j in 0..4 {
            // sub-blocks 4..7: scale low nibble 1, min high nibble 2, no high bits.
            blk[12 + j] = 0x21;
        }
        blk[16..48].fill(0b0101_0101);
        blk[48..176].fill(0x21);
        let out = q5_k_to_bf16(&blk);
        let v = |i: usize| bf16_to_f32(u16::from_le_bytes([out[2 * i], out[2 * i + 1]]));
        // Sub-block 0: 1 * ((0x21 & 0xf) + 16) - 0.5 * 2 = 17 - 1 = 16.
        assert_eq!(v(0), 16.0);
        // Sub-block 1: 1 * (0x21 >> 4) - 1 = 2 - 1 = 1 (u2 bit clear).
        assert_eq!(v(32), 1.0);
        assert_eq!(out.len(), 512);
    }
}
