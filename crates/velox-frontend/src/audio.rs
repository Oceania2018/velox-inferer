//! Recordings for audio models: WAV bytes to 16 kHz mono float samples.

use velox_core::{Error, Result};

/// The rate every recording is returned at.
pub const SAMPLE_RATE: u32 = 16_000;

fn bad(message: impl Into<String>) -> Error {
    Error::Config(message.into())
}

/// Channel-averaged samples and the sample rate of a RIFF/WAVE file: integer PCM of 8, 16, 24 or
/// 32 bits, or 32-bit float.
pub fn read_wav(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(bad("audio is not a RIFF/WAVE file"));
    }
    let (mut at, mut fmt, mut data) = (12usize, None, None);
    while at + 8 <= bytes.len() {
        let len = u32::from_le_bytes([bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]]) as usize;
        let body = &bytes[at + 8..at.saturating_add(8).saturating_add(len).min(bytes.len())];
        match &bytes[at..at + 4] {
            b"fmt " if body.len() >= 16 => fmt = Some(body),
            b"data" => data = Some(body),
            _ => {}
        }
        at = at.saturating_add(8).saturating_add(len).saturating_add(len & 1);
    }
    let fmt = fmt.ok_or_else(|| bad("WAV has no fmt chunk"))?;
    let data = data.ok_or_else(|| bad("WAV has no data chunk"))?;
    let word = |i: usize| u16::from_le_bytes([fmt[i], fmt[i + 1]]);
    let (mut tag, channels, bits) = (word(0), usize::from(word(2)), word(14));
    let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
    // WAVE_FORMAT_EXTENSIBLE names the sample format in its sub-format.
    if tag == 0xfffe && fmt.len() >= 26 {
        tag = word(24);
    }
    let sample: fn(&[u8]) -> f32 = match (tag, bits) {
        (1, 8) => |b| (f32::from(b[0]) - 128.0) / 128.0,
        (1, 16) => |b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0,
        (1, 24) => |b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8_388_608.0,
        (1, 32) => |b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0,
        (3, 32) => |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        _ => return Err(bad(format!("unsupported WAV: format {tag}, {bits}-bit"))),
    };
    if channels == 0 || channels > 32 || !(1_000..=384_000).contains(&rate) {
        return Err(bad(format!("unsupported WAV: {channels} channels at {rate} Hz")));
    }
    let width = usize::from(bits / 8);
    let samples: Vec<f32> = data
        .chunks_exact(width * channels)
        .map(|frame| frame.chunks_exact(width).map(sample).sum::<f32>() / channels as f32)
        .collect();
    if samples.is_empty() {
        return Err(bad("WAV holds no samples"));
    }
    if samples.iter().any(|s| !s.is_finite()) {
        return Err(bad("WAV holds non-finite samples"));
    }
    Ok((samples, rate))
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `x` resampled from `from` to `to` Hz as `torchaudio.functional.resample` does by default
/// (windowed sinc, Hann window, 6 zero crossings, rolloff 0.99).
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    const ZEROS: f64 = 6.0;
    let g = gcd(u64::from(from), u64::from(to));
    let (orig, new) = ((u64::from(from) / g) as i64, (u64::from(to) / g) as i64);
    let base = orig.min(new) as f64 * 0.99;
    let width = (ZEROS * orig as f64 / base).ceil() as i64;
    let out_len = (new as u64 * x.len() as u64).div_ceil(orig as u64) as usize;
    // Per output phase: the first input offset it reads and its taps (zero outside the window).
    let phases: Vec<(i64, Vec<f32>)> = (0..new.min(out_len as i64))
        .map(|p| {
            let centre = p as f64 / new as f64;
            let reach = ZEROS / base;
            let lo = (((centre - reach) * orig as f64).floor() as i64).max(-width);
            let hi = (((centre + reach) * orig as f64).ceil() as i64).min(width + orig - 1);
            let taps = (lo..=hi)
                .map(|k| {
                    let t = ((k as f64 / orig as f64 - centre) * base).clamp(-ZEROS, ZEROS);
                    let window = (t * std::f64::consts::PI / ZEROS / 2.0).cos().powi(2);
                    let t = t * std::f64::consts::PI;
                    let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
                    (sinc * window * base / orig as f64) as f32
                })
                .collect();
            (lo, taps)
        })
        .collect();
    (0..out_len)
        .map(|i| {
            let (lo, taps) = &phases[i % new as usize];
            let start = (i / new as usize) as i64 * orig + lo;
            taps.iter()
                .enumerate()
                .map(|(j, &w)| usize::try_from(start + j as i64).ok().and_then(|at| x.get(at)).map_or(0.0, |&v| v * w))
                .sum()
        })
        .collect()
}

/// A WAV file as 16 kHz mono samples, refused when longer than `max_seconds`.
pub fn load(bytes: &[u8], max_seconds: usize) -> Result<Vec<f32>> {
    let (samples, rate) = read_wav(bytes)?;
    if samples.len() as u64 > max_seconds as u64 * u64::from(rate) {
        return Err(bad(format!("audio is longer than {max_seconds} s")));
    }
    Ok(resample(&samples, rate, SAMPLE_RATE))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(rate: u32, channels: u16, data: &[i16]) -> Vec<u8> {
        let size = 2 * data.len() as u32;
        let mut w = b"RIFF".to_vec();
        w.extend((36 + size).to_le_bytes());
        w.extend(b"WAVEfmt ");
        w.extend(16u32.to_le_bytes());
        w.extend(1u16.to_le_bytes());
        w.extend(channels.to_le_bytes());
        w.extend(rate.to_le_bytes());
        w.extend((rate * 2 * u32::from(channels)).to_le_bytes());
        w.extend((2 * channels).to_le_bytes());
        w.extend(16u16.to_le_bytes());
        w.extend(b"data");
        w.extend(size.to_le_bytes());
        data.iter().for_each(|s| w.extend(s.to_le_bytes()));
        w
    }

    #[test]
    fn stereo_pcm_is_averaged() {
        let (s, rate) = read_wav(&wav(16_000, 2, &[16384, 0, -16384, -16384])).unwrap();
        assert_eq!((s, rate), (vec![0.25, -0.5], 16_000));
    }

    #[test]
    fn bad_and_long_files_are_refused() {
        assert!(read_wav(b"RIFFxxxxWAVE").is_err());
        assert!(load(&wav(16_000, 1, &[0; 16_001]), 1).is_err());
        assert!(load(&wav(16_000, 1, &[0; 16_000]), 1).is_ok());
    }

    #[test]
    fn resampling_keeps_length_and_level() {
        let y = resample(&vec![0.5; 4410], 44_100, 16_000);
        assert_eq!(y.len(), 1600);
        assert!(y[100..1500].iter().all(|v| (v - 0.5).abs() < 2e-3), "{:?}", &y[100..104]);
        assert_eq!(resample(&[0.0; 3], 8_000, 16_000).len(), 6);
    }
}
