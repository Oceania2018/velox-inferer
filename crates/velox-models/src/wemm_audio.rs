//! WeMM's audio tower: the Whisper encoder over 30 s log-mel chunks, then a one-query BERT
//! "qformer" that pools every 0.2 s (10 encoder frames) into one token, projected to the
//! decoder's width. A chunk gives [`CHUNK_TOKENS`] tokens whatever part of it holds sound.
//!
//! Weights are the `wemm/audio/*` tensors `velox import-wemm` carries: matrices stay BF16,
//! vectors are F32. They are permuted here into the column orders the kernels read.

use std::sync::Mutex;

use velox_core::backend::{Backend, Copy2dShape, GeluKind, PoolShape, WeightView};
use velox_core::format::{f32_to_bf16, WeightFormat};
use velox_core::{ActPolicy, Error, KvFormat, Result};
use velox_weights::Artifact;

use crate::qwen3_5::{vision_alloc_over as alloc_over, Loader};
use crate::qwen3_asr::mel::MelFrontend;

pub const SAMPLE_RATE: usize = 16_000;
/// Mel bands.
pub const MELS: usize = 80;
/// Mel frames of one 30 s chunk.
pub const FRAMES: usize = 3000;
/// Samples of one chunk.
pub const CHUNK_SAMPLES: usize = 30 * SAMPLE_RATE;
/// Values of one chunk's log-mel, `[MELS, FRAMES]`.
pub const CHUNK_VALUES: usize = MELS * FRAMES;
/// Tokens one chunk gives.
pub const CHUNK_TOKENS: usize = 150;

/// Encoder rows of one chunk (conv2 halves the frames).
const ENC: usize = FRAMES / 2;
/// Encoder rows one output token pools.
const WINDOW: usize = ENC / CHUNK_TOKENS;
const WIDTH: usize = 768;
const HEADS: usize = 12;
const FFN: usize = 3072;
const LAYERS: usize = 12;
const POOL_LAYERS: usize = 2;
const ENC_EPS: f32 = 1e-5;
const BERT_EPS: f32 = 1e-12;
/// Chunks per device pass: bounds the activations (~80 MB per chunk).
const GROUP: usize = 2;

/// Chunks a clip of `samples` samples is cut into.
pub fn chunks(samples: usize) -> usize {
    samples.div_ceil(CHUNK_SAMPLES).max(1)
}

/// The log-mel of 16 kHz mono audio, `[MELS, FRAMES]` per chunk, chunks concatenated: each chunk
/// is zero-padded to 30 s and normalized on its own, as `WhisperFeatureExtractor` does.
pub fn log_mel(front: &MelFrontend, samples: &[f32]) -> Vec<f32> {
    let n = chunks(samples.len());
    let mut out = Vec::with_capacity(n * CHUNK_VALUES);
    let mut padded = vec![0f32; CHUNK_SAMPLES];
    for c in 0..n {
        let part = &samples[(c * CHUNK_SAMPLES).min(samples.len())..((c + 1) * CHUNK_SAMPLES).min(samples.len())];
        padded[..part.len()].copy_from_slice(part);
        padded[part.len()..].fill(0.0);
        out.extend(front.compute_samples(&padded));
    }
    out
}

/// A BF16 `[rows, k]` matrix among the tower's buffers.
#[derive(Clone, Copy)]
struct Mat {
    at: usize,
    rows: usize,
    k: usize,
}

#[derive(Clone, Copy)]
struct Linear {
    w: Mat,
    bias: Option<usize>,
}

/// Weight and bias of a LayerNorm.
#[derive(Clone, Copy)]
struct Norm(usize, usize);

struct EncLayer {
    ln1: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    ln2: Norm,
    fc1: Linear,
    fc2: Linear,
}

/// One qformer layer. Self-attention over the single query is its value projection (the softmax
/// over one key is 1), so the query and key projections are not loaded.
struct PoolLayer {
    self_v: Linear,
    self_out: Linear,
    self_ln: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    ln: Norm,
    fc1: Linear,
    fc2: Linear,
    ffn_ln: Norm,
}

struct Ws<B: Backend> {
    cols1: B::Buffer,
    act1: B::Buffer,
    cols2: B::Buffer,
    x: B::Buffer,
    h: B::Buffer,
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    attn: B::Buffer,
    o: B::Buffer,
    f: B::Buffer,
    /// Pooling: the queries, two scratch rows buffers, the attention output and the FFN rows.
    pq: B::Buffer,
    pa: B::Buffer,
    pb: B::Buffer,
    pattn: B::Buffer,
    pf: B::Buffer,
    _own: Vec<B::Chunk>,
}

pub struct WemmAudioTower<B: Backend> {
    weights: Vec<B::Buffer>,
    conv1: Linear,
    conv2: Linear,
    positions: usize,
    layers: Vec<EncLayer>,
    final_ln: Norm,
    /// The normed query every window starts from.
    query: Vec<f32>,
    pool: Vec<PoolLayer>,
    proj: Linear,
    out_width: usize,
    pub bytes: u64,
    ws: Mutex<Option<Ws<B>>>,
}

struct Reader<'a, 'b, B: Backend> {
    b: &'a B,
    l: Loader<'b, B>,
    weights: Vec<B::Buffer>,
    bytes: u64,
}

impl<B: Backend> Reader<'_, '_, B> {
    fn values(&mut self, name: &str, elements: usize) -> Result<Vec<f32>> {
        self.l.host_param(&format!("wemm/audio/{name}"), elements)
    }

    fn vector(&mut self, name: &str, elements: usize) -> Result<usize> {
        let v = self.values(name, elements)?;
        self.bytes += 4 * elements as u64;
        self.weights.push(self.b.upload(&v)?);
        Ok(self.weights.len() - 1)
    }

    /// `values` (`[rows, k]`, exact BF16 values) as a BF16 matrix.
    fn matrix(&mut self, values: &[f32], rows: usize, k: usize) -> Result<Mat> {
        let bytes: Vec<u8> = values.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
        self.bytes += bytes.len() as u64;
        self.weights.push(self.b.upload_bytes(&bytes)?);
        Ok(Mat { at: self.weights.len() - 1, rows, k })
    }

    fn linear(&mut self, name: &str, rows: usize, k: usize, bias: bool) -> Result<Linear> {
        let v = self.values(&format!("{name}.weight"), rows * k)?;
        let w = self.matrix(&v, rows, k)?;
        let bias = bias.then(|| self.vector(&format!("{name}.bias"), rows)).transpose()?;
        Ok(Linear { w, bias })
    }

    /// A 3-wide convolution `[out, in, 3]` as a matrix over columns `tap * in + channel`.
    fn conv(&mut self, name: &str, out: usize, inp: usize) -> Result<Linear> {
        let v = self.values(&format!("{name}.weight"), out * inp * 3)?;
        let mut p = vec![0f32; v.len()];
        for o in 0..out {
            let (src, dst) = (&v[o * inp * 3..][..inp * 3], &mut p[o * inp * 3..][..inp * 3]);
            for c in 0..inp {
                for tap in 0..3 {
                    dst[tap * inp + c] = src[c * 3 + tap];
                }
            }
        }
        let w = self.matrix(&p, out, 3 * inp)?;
        Ok(Linear { w, bias: Some(self.vector(&format!("{name}.bias"), out)?) })
    }

    fn norm(&mut self, name: &str) -> Result<Norm> {
        Ok(Norm(
            self.vector(&format!("{name}.weight"), WIDTH)?,
            self.vector(&format!("{name}.bias"), WIDTH)?,
        ))
    }
}

/// LayerNorm of one row.
fn layer_norm_row(x: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = x.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n;
    let scale = 1.0 / (var + f64::from(eps)).sqrt();
    x.iter()
        .zip(weight.iter().zip(bias))
        .map(|(&v, (&w, &b))| ((f64::from(v) - mean) * scale) as f32 * w + b)
        .collect()
}

impl<B: Backend> WemmAudioTower<B> {
    /// `None` when the artifact carries no audio tensors.
    pub fn load(b: &B, art: &Artifact, out_width: usize) -> Result<Option<Self>> {
        if art.directory["bindings"].get("wemm/audio/conv1.weight").is_none() {
            return Ok(None);
        }
        let mut r = Reader { b, l: Loader::new(b, art), weights: Vec::new(), bytes: 0 };
        let conv1 = r.conv("conv1", WIDTH, MELS)?;
        let conv2 = r.conv("conv2", WIDTH, WIDTH)?;
        let positions = r.vector("embed_positions.weight", ENC * WIDTH)?;
        let layers = (0..LAYERS)
            .map(|i| {
                let p = |s: &str| format!("layers.{i}.{s}");
                Ok(EncLayer {
                    ln1: r.norm(&p("self_attn_layer_norm"))?,
                    q: r.linear(&p("self_attn.q_proj"), WIDTH, WIDTH, true)?,
                    k: r.linear(&p("self_attn.k_proj"), WIDTH, WIDTH, false)?,
                    v: r.linear(&p("self_attn.v_proj"), WIDTH, WIDTH, true)?,
                    out: r.linear(&p("self_attn.out_proj"), WIDTH, WIDTH, true)?,
                    ln2: r.norm(&p("final_layer_norm"))?,
                    fc1: r.linear(&p("fc1"), FFN, WIDTH, true)?,
                    fc2: r.linear(&p("fc2"), WIDTH, FFN, true)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let final_ln = r.norm("layer_norm")?;
        let query = {
            let q = r.values("q_tokens", WIDTH)?;
            let w = r.values("qformer.bert.embeddings.LayerNorm.weight", WIDTH)?;
            let bias = r.values("qformer.bert.embeddings.LayerNorm.bias", WIDTH)?;
            layer_norm_row(&q, &w, &bias, BERT_EPS)
        };
        let pool = (0..POOL_LAYERS)
            .map(|i| {
                let p = |s: &str| format!("qformer.bert.encoder.layer.{i}.{s}");
                Ok(PoolLayer {
                    self_v: r.linear(&p("attention.self.value"), WIDTH, WIDTH, true)?,
                    self_out: r.linear(&p("attention.output.dense"), WIDTH, WIDTH, true)?,
                    self_ln: r.norm(&p("attention.output.LayerNorm"))?,
                    q: r.linear(&p("crossattention.self.query"), WIDTH, WIDTH, true)?,
                    k: r.linear(&p("crossattention.self.key"), WIDTH, WIDTH, true)?,
                    v: r.linear(&p("crossattention.self.value"), WIDTH, WIDTH, true)?,
                    out: r.linear(&p("crossattention.output.dense"), WIDTH, WIDTH, true)?,
                    ln: r.norm(&p("crossattention.output.LayerNorm"))?,
                    fc1: r.linear(&p("intermediate_query.dense"), FFN, WIDTH, true)?,
                    fc2: r.linear(&p("output_query.dense"), WIDTH, FFN, true)?,
                    ffn_ln: r.norm(&p("output_query.LayerNorm"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let proj = r.linear("audio_proj", out_width, WIDTH, true)?;
        let Reader { weights, bytes, .. } = r;
        Ok(Some(WemmAudioTower {
            weights,
            conv1,
            conv2,
            positions,
            layers,
            final_ln,
            query,
            pool,
            proj,
            out_width,
            bytes,
            ws: Mutex::new(None),
        }))
    }

    /// The weight buffers, for parking.
    pub(crate) fn weights_mut(&mut self) -> &mut Vec<B::Buffer> {
        &mut self.weights
    }

    /// Frees the activation buffers; the next encode allocates them again.
    pub(crate) fn drop_workspace(&self) {
        *self.ws.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    fn linear(&self, b: &B, x: &B::Buffer, l: Linear, y: &mut B::Buffer, m: usize) -> Result<()> {
        let view = WeightView {
            buf: &self.weights[l.w.at],
            format: WeightFormat::Bf16,
            parent_rows: l.w.rows,
            k: l.w.k,
            row_begin: 0,
            rows: l.w.rows,
            act: ActPolicy::A16Only,
        };
        b.linear(x, &view, y, m)?;
        if let Some(bias) = l.bias {
            b.add_bias(y, &self.weights[bias], m, l.w.rows)?;
        }
        Ok(())
    }

    fn norm(&self, b: &B, x: &B::Buffer, n: Norm, y: &mut B::Buffer, rows: usize, eps: f32) -> Result<()> {
        b.layer_norm(x, &self.weights[n.0], &self.weights[n.1], y, rows, WIDTH, eps)
    }

    fn workspace(b: &B, shared: &[B::Chunk]) -> Result<Ws<B>> {
        let (frames, rows, q) = (GROUP * FRAMES, GROUP * ENC, GROUP * CHUNK_TOKENS);
        let lens = [
            frames * 3 * MELS,
            frames * WIDTH,
            rows * 3 * WIDTH,
            rows * WIDTH,
            rows * WIDTH,
            rows * WIDTH,
            rows * WIDTH,
            rows * WIDTH,
            rows * WIDTH,
            rows * WIDTH,
            rows * FFN,
            q * WIDTH,
            q * WIDTH,
            q * WIDTH,
            q * WIDTH,
            q * FFN,
        ];
        let (bufs, own) = alloc_over(b, &lens, shared)?;
        let [cols1, act1, cols2, x, h, qb, k, v, attn, o, f, pq, pa, pb, pattn, pf]: [B::Buffer; 16] =
            bufs.try_into().ok().expect("sixteen buffers");
        Ok(Ws { cols1, act1, cols2, x, h, q: qb, k, v, attn, o, f, pq, pa, pb, pattn, pf, _own: own })
    }

    /// Audio tokens `[chunks * CHUNK_TOKENS, out_width]` of `mel` ([`log_mel`] of one or more
    /// clips, concatenated). `shared`: chunks the activations may map over.
    pub(crate) fn encode(&self, b: &B, mel: &[&[f32]], shared: &[B::Chunk]) -> Result<B::Buffer> {
        if mel.iter().any(|m| m.is_empty() || m.len() % CHUNK_VALUES != 0) {
            return Err(Error::Shape("wemm audio: log-mel is not whole 30 s chunks".into()));
        }
        let all: Vec<&[f32]> = mel.iter().flat_map(|m| m.chunks_exact(CHUNK_VALUES)).collect();
        if all.is_empty() {
            return Err(Error::Shape("wemm audio: no chunks".into()));
        }
        let mut out = b.alloc(all.len() * CHUNK_TOKENS * self.out_width)?;
        let mut tokens = b.alloc(GROUP * CHUNK_TOKENS * self.out_width)?;
        let mut guard = self.ws.lock().map_err(|_| Error::Backend("wemm audio workspace poisoned".into()))?;
        if guard.is_none() {
            *guard = Some(Self::workspace(b, shared)?);
        }
        let ws = guard.as_mut().expect("made above");
        for (g, group) in all.chunks(GROUP).enumerate() {
            let rows = self.encoder(b, ws, group)?;
            let n = self.pooler(b, ws, rows)?;
            self.linear(b, &ws.pq, self.proj, &mut tokens, n)?;
            b.copy(&tokens, 0, &mut out, g * GROUP * CHUNK_TOKENS * self.out_width, n * self.out_width)?;
        }
        // `tokens` is freed on return: nothing may still be reading it.
        b.synchronize()?;
        Ok(out)
    }

    /// The Whisper encoder over `group` chunks, leaving the normed rows in `ws.h`.
    fn encoder(&self, b: &B, ws: &mut Ws<B>, group: &[&[f32]]) -> Result<usize> {
        let (n, rows) = (group.len(), group.len() * ENC);
        // conv1's patches, on the host: column `tap * MELS + band` is band `band` at frame
        // `t + tap - 1`, zero outside the chunk.
        let mut cols = vec![0f32; n * FRAMES * 3 * MELS];
        for (mel, part) in group.iter().zip(cols.chunks_exact_mut(FRAMES * 3 * MELS)) {
            for (t, row) in part.chunks_exact_mut(3 * MELS).enumerate() {
                for (tap, dst) in row.chunks_exact_mut(MELS).enumerate() {
                    let Some(at) = (t + tap).checked_sub(1).filter(|&at| at < FRAMES) else { continue };
                    for (band, d) in dst.iter_mut().enumerate() {
                        *d = mel[band * FRAMES + at];
                    }
                }
            }
        }
        b.write_at(&mut ws.cols1, 0, &cols)?;
        self.linear(b, &ws.cols1, self.conv1, &mut ws.act1, n * FRAMES)?;
        b.gelu(&mut ws.act1, n * FRAMES * WIDTH, GeluKind::Erf)?;
        // conv2 (stride 2): output row `t` reads input rows `2t - 1 ..= 2t + 1`.
        let zero = vec![0f32; WIDTH];
        for c in 0..n {
            let (src, dst) = (c * FRAMES * WIDTH, c * ENC * 3 * WIDTH);
            b.write_at(&mut ws.cols2, dst, &zero)?;
            for tap in 0..3 {
                // Tap 0 of output row 0 is the padding written above.
                let skip = usize::from(tap == 0);
                let first = 2 * skip + tap - 1;
                b.copy2d(
                    &ws.act1,
                    &mut ws.cols2,
                    Copy2dShape {
                        rows: ENC - skip,
                        cols: WIDTH,
                        src_offset: src + first * WIDTH,
                        src_stride: 2 * WIDTH,
                        dst_offset: dst + skip * 3 * WIDTH + tap * WIDTH,
                        dst_stride: 3 * WIDTH,
                    },
                )?;
            }
        }
        self.linear(b, &ws.cols2, self.conv2, &mut ws.x, rows)?;
        b.gelu(&mut ws.x, rows * WIDTH, GeluKind::Erf)?;
        for c in 0..n {
            b.copy(&self.weights[self.positions], 0, &mut ws.h, c * ENC * WIDTH, ENC * WIDTH)?;
        }
        b.add(&mut ws.x, &ws.h, rows * WIDTH)?;
        // Every row attends to its whole chunk.
        let ranges: Vec<(u32, u32)> = (0..rows).map(|r| (((r / ENC) * ENC) as u32, ENC as u32)).collect();
        let shape = attention_shape(rows, rows);
        for l in &self.layers {
            self.norm(b, &ws.x, l.ln1, &mut ws.h, rows, ENC_EPS)?;
            self.linear(b, &ws.h, l.q, &mut ws.q, rows)?;
            self.linear(b, &ws.h, l.k, &mut ws.k, rows)?;
            self.linear(b, &ws.h, l.v, &mut ws.v, rows)?;
            b.attention_ranges(&ws.q, &ws.k, &ws.v, &mut ws.attn, &ranges, shape)?;
            self.linear(b, &ws.attn, l.out, &mut ws.o, rows)?;
            b.add(&mut ws.x, &ws.o, rows * WIDTH)?;
            self.norm(b, &ws.x, l.ln2, &mut ws.h, rows, ENC_EPS)?;
            self.linear(b, &ws.h, l.fc1, &mut ws.f, rows)?;
            b.gelu(&mut ws.f, rows * FFN, GeluKind::Erf)?;
            self.linear(b, &ws.f, l.fc2, &mut ws.o, rows)?;
            b.add(&mut ws.x, &ws.o, rows * WIDTH)?;
        }
        self.norm(b, &ws.x, self.final_ln, &mut ws.h, rows, ENC_EPS)?;
        Ok(rows)
    }

    /// The qformer over the encoder rows in `ws.h`: one query per [`WINDOW`] rows, left in
    /// `ws.pq`. Returns the query count.
    fn pooler(&self, b: &B, ws: &mut Ws<B>, rows: usize) -> Result<usize> {
        let n = rows / WINDOW;
        let queries: Vec<f32> = (0..n).flat_map(|_| self.query.iter().copied()).collect();
        b.write_at(&mut ws.pq, 0, &queries)?;
        let windows: Vec<(u32, u32)> = (0..n).map(|w| ((w * WINDOW) as u32, WINDOW as u32)).collect();
        let shape = attention_shape(n, rows);
        for l in &self.pool {
            self.linear(b, &ws.pq, l.self_v, &mut ws.pa, n)?;
            self.linear(b, &ws.pa, l.self_out, &mut ws.pb, n)?;
            b.add(&mut ws.pb, &ws.pq, n * WIDTH)?;
            self.norm(b, &ws.pb, l.self_ln, &mut ws.pq, n, BERT_EPS)?;
            self.linear(b, &ws.pq, l.q, &mut ws.pa, n)?;
            self.linear(b, &ws.h, l.k, &mut ws.k, rows)?;
            self.linear(b, &ws.h, l.v, &mut ws.v, rows)?;
            b.attention_ranges(&ws.pa, &ws.k, &ws.v, &mut ws.pattn, &windows, shape)?;
            self.linear(b, &ws.pattn, l.out, &mut ws.pb, n)?;
            b.add(&mut ws.pb, &ws.pq, n * WIDTH)?;
            self.norm(b, &ws.pb, l.ln, &mut ws.pq, n, BERT_EPS)?;
            self.linear(b, &ws.pq, l.fc1, &mut ws.pf, n)?;
            b.gelu(&mut ws.pf, n * FFN, GeluKind::Erf)?;
            self.linear(b, &ws.pf, l.fc2, &mut ws.pb, n)?;
            b.add(&mut ws.pb, &ws.pq, n * WIDTH)?;
            self.norm(b, &ws.pb, l.ffn_ln, &mut ws.pq, n, BERT_EPS)?;
        }
        Ok(n)
    }
}

/// `rows` queries over a pool of `pool_rows` F32 keys and values.
fn attention_shape(rows: usize, pool_rows: usize) -> PoolShape {
    PoolShape { rows, heads: HEADS, kv_heads: HEADS, head_dim: WIDTH / HEADS, pool_rows, kv: KvFormat::F32 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clips_cut_into_whole_chunks() {
        assert_eq!(chunks(1), 1);
        assert_eq!(chunks(CHUNK_SAMPLES), 1);
        assert_eq!(chunks(CHUNK_SAMPLES + 1), 2);
        let mel = log_mel(&MelFrontend::with_bands(MELS), &vec![0.1; 1000]);
        assert_eq!(mel.len(), CHUNK_VALUES);
    }
}
