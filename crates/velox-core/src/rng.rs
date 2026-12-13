/// SplitMix64 finalizer.
pub fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Counter-based uniform in (0, 1) for `(seed, counter, index)`: the draw [`Backend::sample_to`]
/// gives candidate `index` at step `counter`. Integer-only up to the final exact conversion
/// (24 bits), so device kernels compute the same value.
///
/// [`Backend::sample_to`]: crate::Backend::sample_to
pub fn counter_uniform(seed: u64, counter: u64, index: u32) -> f32 {
    let h = splitmix64(splitmix64(seed ^ splitmix64(counter)) ^ u64::from(index));
    ((h >> 40) as f32 + 0.5) * (1.0 / 16_777_216.0)
}

/// Gumbel-max score of a logit `v` at inverse temperature `inv_t` with uniform `u`:
/// `v * inv_t - ln(-ln(u))` in f32 (non-finite `v` scores -inf).
pub fn gumbel_score(v: f32, inv_t: f32, u: f32) -> f32 {
    if !v.is_finite() {
        return f32::NEG_INFINITY;
    }
    v * inv_t - (-u.ln()).ln()
}

/// Deterministic xorshift generator for synthetic weights and conformance inputs, so results are
/// reproducible across machines without a third-party dependency.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform in [-1, 1).
    pub fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    pub fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.uniform() * scale).collect()
    }
}
