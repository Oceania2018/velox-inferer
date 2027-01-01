//! FlexGlue behind `/v1/image-match`: [`Matcher`] prepares images on the HTTP threads and runs on
//! the chat engine's worker between forward calls, one image or pair per call, so chat requests
//! keep running between them.

use std::hash::{Hash, Hasher};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

use velox_core::{Backend, Error as CoreError};
use velox_frontend::image::{decode_bytes, image_dimensions};
use velox_models::flexglue::{preprocess, Features, FlexGlue};
use velox_serve::{ApiError, MatchOutcome};

use crate::{back, core};

/// Largest image a request may send, before it is decoded.
const MAX_PIXELS: u64 = 40_000_000;
/// Images whose features are kept in system RAM (4 MB each), so comparing one photo with a photo
/// library describes only what changed.
const KEPT: usize = 64;

/// An image's features by its content (length and hash of the encoded bytes), size included.
type Kept = Vec<((usize, u64), (usize, usize), Arc<Features>)>;

pub struct Matcher<B: Backend> {
    pub(crate) model: Mutex<FlexGlue<B>>,
    pub(crate) id: String,
    pub(crate) last_use: Mutex<Instant>,
    /// Least recently used first.
    kept: Mutex<Kept>,
}

pub(crate) enum MatchCall {
    Describe { input: Vec<f32>, reply: mpsc::Sender<Result<Features, CoreError>> },
    Pair {
        features: [Arc<Features>; 2],
        sizes: [(usize, usize); 2],
        limit: usize,
        reply: mpsc::Sender<Result<Vec<[f32; 4]>, CoreError>>,
    },
}

impl<B: Backend> Matcher<B> {
    pub fn new(model: FlexGlue<B>, id: String) -> Self {
        Self { model: Mutex::new(model), id, last_use: Mutex::new(Instant::now()), kept: Mutex::new(Vec::new()) }
    }

    pub(crate) fn run(&self, b: &B, c: MatchCall, shared: &[B::Chunk], room: bool) {
        let _running = velox_serve::residency::running(&self.id);
        let mut m = self.model.lock().expect("matcher lock");
        *self.last_use.lock().expect("matcher lock") = Instant::now();
        if m.is_parked() && room {
            back(&self.id, crate::moving(), m.unpark(b));
        }
        let ready = m.reserve(b, shared);
        match c {
            MatchCall::Describe { input, reply } => {
                let _ = reply.send(ready.and_then(|()| m.describe(b, &input)));
            }
            MatchCall::Pair { features: [x, y], sizes, limit, reply } => {
                let _ = reply.send(ready.and_then(|()| m.matches(b, [&x, &y], sizes, limit)));
            }
        }
    }

    pub(crate) fn warm_up(&self, b: &B, shared: &[B::Chunk]) -> Result<(), CoreError> {
        let t = Instant::now();
        let m = self.model.lock().expect("matcher lock");
        b.synchronize()?;
        let before = b.device_in_use();
        m.reserve(b, shared)?;
        let f = m.describe(b, &preprocess(&[128, 96, 64], 1, 1)?)?;
        m.matches(b, [&f, &f], [(1, 1), (1, 1)], 1)?;
        let grew = match (before, b.device_in_use()) {
            (Some(x), Some(y)) => format!(", {:.0} MB more in use after it", (y as f64 - x as f64) / 1e6),
            _ => String::new(),
        };
        eprintln!(
            "warm-up: {} ({:.0} MB of weights{grew}) in {:.1} ms",
            self.id,
            m.bytes as f64 / 1e6,
            t.elapsed().as_secs_f64() * 1e3
        );
        Ok(())
    }

    /// See [`velox_serve::ChatEngine::match_images`]. `submit` hands a call to the worker.
    pub(crate) fn match_images(
        &self,
        images: &[&[u8]],
        pairs: &[(usize, usize)],
        limit: usize,
        submit: &dyn Fn(MatchCall) -> Result<(), ApiError>,
    ) -> Result<MatchOutcome, ApiError> {
        let gone = |_| core(CoreError::Backend("engine worker stopped".into()));
        let mut t = Instant::now();
        let keys: Vec<(usize, u64)> = images
            .iter()
            .map(|b| {
                let mut h = std::collections::hash_map::DefaultHasher::new();
                b.hash(&mut h);
                (b.len(), h.finish())
            })
            .collect();
        // This request's images: kept ones first, the others decoded on several threads.
        let mut seen: Vec<Option<((usize, usize), Arc<Features>)>> = {
            let mut kept = self.kept.lock().expect("matcher lock");
            keys.iter()
                .map(|k| {
                    let at = kept.iter().position(|e| e.0 == *k)?;
                    let e = kept.remove(at);
                    let found = (e.1, Arc::clone(&e.2));
                    kept.push(e);
                    Some(found)
                })
                .collect()
        };
        let todo: Vec<usize> = (0..images.len()).filter(|&i| seen[i].is_none()).collect();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
        let see = |i: usize| -> Result<((usize, usize), Vec<f32>), ApiError> {
            let bad = |e: CoreError| ApiError::invalid(format!("images[{i}]: {e}"));
            let (w, h) = image_dimensions(images[i]).map_err(bad)?;
            if u64::from(w) * u64::from(h) > MAX_PIXELS {
                return Err(ApiError::invalid(format!("images[{i}]: {w}x{h} is over {MAX_PIXELS} pixels")));
            }
            let (rgb, w, h) = decode_bytes(images[i]).map_err(bad)?;
            Ok(((w, h), preprocess(&rgb, w, h).map_err(bad)?))
        };
        let (mut decode_ms, mut model_ms) = (0.0, 0.0);
        let mut lap = |to: &mut f64| {
            *to += t.elapsed().as_secs_f64() * 1e3;
            t = Instant::now();
        };
        for group in todo.chunks(threads) {
            let inputs: Vec<_> = std::thread::scope(|sc| {
                let runs: Vec<_> = group.iter().map(|&i| sc.spawn(move || see(i))).collect();
                runs.into_iter()
                    .map(|r| r.join().unwrap_or_else(|_| Err(ApiError::internal("image decoding panicked"))))
                    .collect::<Result<_, _>>()
            })?;
            lap(&mut decode_ms);
            for (&i, (size, input)) in group.iter().zip(inputs) {
                let (reply, rx) = mpsc::channel();
                submit(MatchCall::Describe { input, reply })?;
                let f = Arc::new(rx.recv().map_err(gone)?.map_err(core)?);
                seen[i] = Some((size, Arc::clone(&f)));
                let mut kept = self.kept.lock().expect("matcher lock");
                if kept.len() >= KEPT {
                    kept.remove(0);
                }
                kept.push((keys[i], size, f));
            }
            lap(&mut model_ms);
        }
        let seen: Vec<_> = seen.into_iter().flatten().collect();
        let mut points = Vec::with_capacity(pairs.len());
        for &(i, j) in pairs {
            let ((sx, x), (sy, y)) = (&seen[i], &seen[j]);
            let (reply, rx) = mpsc::channel();
            submit(MatchCall::Pair { features: [Arc::clone(x), Arc::clone(y)], sizes: [*sx, *sy], limit, reply })?;
            points.push(rx.recv().map_err(gone)?.map_err(core)?);
        }
        lap(&mut model_ms);
        Ok(MatchOutcome { sizes: seen.iter().map(|s| s.0).collect(), points, decode_ms, model_ms })
    }
}
