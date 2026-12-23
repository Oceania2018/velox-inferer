//! WeMM as the `"judge": "rerank"` judge: the embedding model's cosine between a description and
//! a text or an image, calibrated to a probability (`p = sigmoid(scale * (cosine - midpoint))`),
//! so that callers' thresholds on `score` and `noul` answers keep a meaning.

/// The two constants of a calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calibration {
    pub scale: f64,
    /// The cosine that reads 0.5.
    pub midpoint: f64,
}

/// Text against text (`score` questions): fitted on 332 labelled work-order pairs under
/// [`TEXT_INSTRUCTION`], see docs/systemone.md.
pub const TEXT_DEFAULT: Calibration = Calibration { scale: 11.58, midpoint: 0.647 };
/// An image against text (`each_image` `noul` questions), whose cosines sit on a lower scale:
/// fitted on COCO captions against their own and other images at 64 image tokens.
pub const IMAGE_DEFAULT: Calibration = Calibration { scale: 55.2, midpoint: 0.363 };
/// The instruction the query (a `score` request's state) is embedded under
/// (`VELOX_WEMM_TEXT_INSTRUCTION`); documents are embedded without one.
pub const TEXT_INSTRUCTION: &str = "Given a description, retrieve the documents that match it.";
/// Patches an image is judged at when the question's `prefilter.max_num_patches` does not say:
/// 256, 64 image tokens (what [`IMAGE_DEFAULT`] was fitted at).
pub const IMAGE_PATCHES: usize = 256;

impl Calibration {
    pub fn probability(self, cosine: f64) -> f64 {
        1.0 / (1.0 + (-self.scale * (cosine - self.midpoint)).exp())
    }

    /// `"scale,midpoint"` with a positive scale.
    pub fn parse(s: &str) -> Option<Self> {
        let (a, b) = s.split_once(',')?;
        let (scale, midpoint) = (a.trim().parse::<f64>().ok()?, b.trim().parse::<f64>().ok()?);
        (scale.is_finite() && scale > 0.0 && midpoint.is_finite()).then_some(Self { scale, midpoint })
    }

    fn from_env(key: &str, default: Self) -> Self {
        match std::env::var(key) {
            Ok(s) if !s.is_empty() => Self::parse(&s).unwrap_or_else(|| {
                eprintln!("{key}={s}: expected \"scale,midpoint\" with a positive scale; using the default");
                default
            }),
            _ => default,
        }
    }
}

/// `VELOX_WEMM_TEXT_CALIBRATION`, else [`TEXT_DEFAULT`].
pub fn text_calibration() -> Calibration {
    static C: std::sync::OnceLock<Calibration> = std::sync::OnceLock::new();
    *C.get_or_init(|| Calibration::from_env("VELOX_WEMM_TEXT_CALIBRATION", TEXT_DEFAULT))
}

/// `VELOX_WEMM_IMAGE_CALIBRATION`, else [`IMAGE_DEFAULT`].
pub fn image_calibration() -> Calibration {
    static C: std::sync::OnceLock<Calibration> = std::sync::OnceLock::new();
    *C.get_or_init(|| Calibration::from_env("VELOX_WEMM_IMAGE_CALIBRATION", IMAGE_DEFAULT))
}

pub fn text_instruction() -> &'static str {
    static I: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    I.get_or_init(|| std::env::var("VELOX_WEMM_TEXT_INSTRUCTION").unwrap_or_else(|_| TEXT_INSTRUCTION.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probability_is_half_at_the_midpoint_and_rises_with_the_cosine() {
        let c = Calibration::parse(" 10, 0.4 ").unwrap();
        assert!((c.probability(0.4) - 0.5).abs() < 1e-12);
        assert!(c.probability(0.5) > 0.7 && c.probability(0.3) < 0.3);
        assert!(Calibration::parse("0,0.4").is_none() && Calibration::parse("10").is_none());
    }
}
