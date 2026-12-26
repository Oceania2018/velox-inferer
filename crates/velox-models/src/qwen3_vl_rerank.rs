//! Qwen3-VL-Reranker (`Qwen3VlRerank`): a cross-encoder scoring (query, document) pairs, where a
//! document is a text or an image. It is Qwen3-VL: the Qwen3 dense decoder of
//! [`crate::qwen3_embed`] with interleaved MRoPE, and the Qwen3.5 vision tower
//! ([`crate::qwen3_5::Qwen35Vision`]) with DeepStack. A pair's score is
//! `sigmoid((lm_head[yes] - lm_head[no]) . h)`, `h` the final-norm hidden state of the prompt's
//! last token (the official `Qwen3VLReranker.compute_scores`). Loaded from the
//! `qwen3_vl_rerank` and `vision` components `velox import-qwen3-vl-reranker` writes; prompts
//! come from `velox_frontend::rerank`.
//!
//! Pairs run packed back to back, at most [`Qwen3Embed::max_tokens`] rows per pass. Pairs that
//! share the start of their prompt (one question's candidates: system prompt, instruction and
//! query) form a group whose shared prefix runs once per pass; every pair's own rows attend to
//! it and to themselves ([`velox_core::Backend::attention_prefix_seqs`]). A pass's images are
//! encoded right before it (by grid, several images per call); their merger rows replace the
//! image tokens' embeddings and DeepStack adds the other mergers' rows after the first decoder
//! layers. Like the embedding model, everything runs in the chat model's workspace memory
//! between its forward calls.

use serde_json::Value;
use velox_core::backend::{Backend, PrefixSeq};
use velox_core::{Error, Result};
use velox_weights::Artifact;

use crate::qwen3_5::{Loader, Qwen35Vision};
use crate::qwen3_embed::{mrope_cos_sin_host, Forward, Qwen3Embed, VisualSpan};

/// The component `velox import-qwen3-vl-reranker` writes.
pub const COMPONENT: &str = "qwen3_vl_rerank";

/// Rows (tokens) one pass carries at most (`VELOX_RERANK_ROWS`, default 4096; ~136 KB of
/// activations per row for the 2B, in the chat model's workspace between forward calls).
pub fn batch_rows() -> usize {
    std::env::var("VELOX_RERANK_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 512)
        .unwrap_or(4096)
}

/// Pairs share their group's prefix when it is at least this long (shorter: each runs whole).
const MIN_SHARED: usize = 16;

/// Patches one vision call encodes at most (a single larger image goes alone): the tower's
/// activations live in the chat model's workspace (~66 KB per patch for the 2B's tower).
const VISION_PATCHES: usize = 4096;

/// Image tokens a call keeps encoded at most across its passes (their merger and DeepStack rows,
/// ~32 KB per token in all for the 2B): an image several questions score is encoded once.
const CACHED_TOKENS: usize = 8192;

/// A distinct image of a call: pairs that score the same image hold the same patches.
type ImageKey = (usize, usize);

fn image_key(im: &RerankImage<'_>) -> ImageKey {
    (im.data.as_ptr() as usize, im.data.len())
}

/// A call's encoded images: vision batches (merger rows, DeepStack rows) and where each image's
/// rows are.
struct ImageCache<B: Backend> {
    batches: Vec<Option<(B::Buffer, Vec<B::Buffer>)>>,
    /// Image -> (batch, first row, tokens).
    at: std::collections::HashMap<ImageKey, (usize, usize, usize)>,
    encodes: usize,
}

/// The `rerank` settings of the component.
#[derive(Clone, Debug, PartialEq)]
pub struct RerankConfig {
    pub yes_id: u32,
    pub no_id: u32,
    pub image_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    /// Image pixel bounds of `smart_resize` (the official script's, in pixels).
    pub min_pixels: u64,
    pub max_pixels: u64,
    /// Tokens of a pair at most (the script's truncation).
    pub max_length: usize,
}

impl RerankConfig {
    pub fn from_json(v: &Value) -> Result<Self> {
        let f = |k: &str| {
            v.get(k)
                .and_then(Value::as_u64)
                .ok_or_else(|| Error::Config(format!("qwen3_vl_rerank: '{k}' must be an integer")))
        };
        Ok(RerankConfig {
            yes_id: f("yes_id")? as u32,
            no_id: f("no_id")? as u32,
            image_token_id: f("image_token_id")? as u32,
            vision_start_token_id: f("vision_start_token_id")? as u32,
            vision_end_token_id: f("vision_end_token_id")? as u32,
            min_pixels: f("min_pixels")?,
            max_pixels: f("max_pixels")?,
            max_length: f("max_length")? as usize,
        })
    }
}

/// A preprocessed image: `[gh * gw, patch_features]` patches in merge-group order (see
/// docs/qwen3_5-vision.md).
#[derive(Clone, Copy, Debug)]
pub struct RerankImage<'a> {
    pub data: &'a [f32],
    pub gh: usize,
    pub gw: usize,
}

impl RerankImage<'_> {
    /// Image tokens after the 2x2 merge.
    pub fn tokens(&self) -> usize {
        self.gh * self.gw / 4
    }
}

/// One pair ready to score: its prompt's token ids (each image as a run of
/// `image_token_id` as long as its merged tokens) and its images in order.
#[derive(Clone, Debug)]
pub struct RerankPair<'a> {
    pub ids: Vec<u32>,
    pub images: Vec<RerankImage<'a>>,
}

pub struct Qwen3VlRerank<B: Backend> {
    pub cfg: RerankConfig,
    pub text: Qwen3Embed<B>,
    /// `None`: an artifact without the vision tower (text pairs only).
    pub vision: Option<Qwen35Vision<B>>,
    /// `lm_head[yes] - lm_head[no]`.
    score: Vec<f32>,
    /// Device bytes of the weights, and system RAM (the token embedding).
    pub bytes: u64,
    pub host_bytes: u64,
}

/// A group of pairs sharing a prompt prefix of `prefix` tokens.
struct Group {
    pairs: Vec<usize>,
    prefix: usize,
}

/// MRoPE positions `(t, h, w)` of every row of `ids`: text advances all axes together; an image's
/// merged token `(y, x)` gets `(c, c + y, c + x)`, after which `c += max(gh, gw) / 2`
/// (transformers' `Qwen3VLModel.get_rope_index`).
pub fn mrope_positions(ids: &[u32], image_token: u32, images: &[RerankImage<'_>]) -> Result<Vec<[u32; 3]>> {
    let mut out = Vec::with_capacity(ids.len());
    let (mut c, mut i, mut img) = (0u32, 0usize, 0usize);
    while i < ids.len() {
        if ids[i] != image_token {
            out.push([c, c, c]);
            c += 1;
            i += 1;
            continue;
        }
        let im = images
            .get(img)
            .ok_or_else(|| Error::Shape("reranker: more image token runs than images".into()))?;
        let (mh, mw) = (im.gh / 2, im.gw / 2);
        if i + mh * mw > ids.len() || ids[i..i + mh * mw].iter().any(|&t| t != image_token) {
            return Err(Error::Shape(format!(
                "reranker: image {img} needs {} image tokens at row {i}",
                mh * mw
            )));
        }
        for y in 0..mh as u32 {
            for x in 0..mw as u32 {
                out.push([c, c + y, c + x]);
            }
        }
        c += mh.max(mw) as u32;
        i += mh * mw;
        img += 1;
    }
    if img != images.len() {
        return Err(Error::Shape(format!("reranker: {} images, {img} image token runs", images.len())));
    }
    Ok(out)
}

impl<B: Backend> Qwen3VlRerank<B> {
    /// [`Qwen3Embed::park`] of the decoder: its weight matrices to system RAM (the vision tower,
    /// when there is one, stays).
    pub fn park(&mut self, b: &B) -> Result<u64> {
        self.text.park(b)
    }

    /// Device memory [`Self::unpark`] will take.
    pub fn parked_bytes(&self, b: &B) -> u64 {
        self.text.parked_bytes(b)
    }

    /// [`Qwen3Embed::unpark`] of the decoder.
    pub fn unpark(&mut self, b: &B) -> Result<u64> {
        self.text.unpark(b)
    }

    pub fn is_parked(&self) -> bool {
        self.text.is_parked()
    }

    pub fn load(b: &B, art: &Artifact) -> Result<Self> {
        b.in_weight_memory(|| Self::load_inner(b, art))
    }

    fn load_inner(b: &B, art: &Artifact) -> Result<Self> {
        let comp = art
            .components()
            .get(COMPONENT)
            .ok_or_else(|| Error::Unsupported(format!("artifact has no {COMPONENT} component")))?;
        let cfg = RerankConfig::from_json(&comp["rerank"])?;
        let mut text = Qwen3Embed::load_from(b, art, &comp["config"], "rerank")?;
        text.rows = batch_rows();
        let h = text.cfg.hidden;
        let mut l = Loader::new(b, art);
        let score = l.host_param("rerank/score", h)?;
        let vision = match art.components().get("vision") {
            Some(_) => Some(Qwen35Vision::load(b, art, h)?),
            None => None,
        };
        let bytes = text.bytes + vision.as_ref().map_or(0, |v| v.bytes);
        let host_bytes = text.host_bytes;
        Ok(Qwen3VlRerank { cfg, text, vision, score, bytes, host_bytes })
    }

    /// Allocates the decoder's activation buffers over `shared` (see [`Qwen3Embed::reserve`]).
    pub fn reserve(&self, b: &B, shared: &[B::Chunk]) -> Result<()> {
        self.text.reserve(b, shared)
    }

    /// Tokens one pair may have at most (one pass's rows, and the script's limit).
    pub fn max_tokens(&self) -> usize {
        self.text.max_tokens().min(self.cfg.max_length)
    }

    /// Scores of `pairs`, in order: `sigmoid((yes - no) . h)`. `shared`: the chat model's
    /// workspace chunks the vision tower's activations map over.
    pub fn score(&self, b: &B, pairs: &[RerankPair<'_>], shared: &[B::Chunk]) -> Result<Vec<f32>> {
        let rows = self.text.max_tokens();
        for (i, p) in pairs.iter().enumerate() {
            if p.ids.is_empty() || p.ids.len() > rows {
                return Err(Error::Shape(format!(
                    "reranker: pair {i} has {} tokens (1 to {rows})",
                    p.ids.len()
                )));
            }
            if !p.images.is_empty() && self.vision.is_none() {
                return Err(Error::Unsupported("reranker: image pairs need the vision tower".into()));
            }
        }
        let dbg = std::env::var_os("VELOX_DEBUG_RERANK").is_some();
        let t0 = std::time::Instant::now();
        let groups = self.groups(pairs);
        let mut out = vec![0f32; pairs.len()];
        let mut cache = ImageCache::<B> { batches: Vec::new(), at: Default::default(), encodes: 0 };
        // Passes: each group's prefix (once per pass it appears in) and as many of its pairs'
        // rests as fit.
        let mut pass: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut used = 0usize;
        let mut passes = 0usize;
        for (g, grp) in groups.iter().enumerate() {
            for &p in &grp.pairs {
                let rest = pairs[p].ids.len() - grp.prefix;
                let opens = pass.last().is_none_or(|(pg, _)| *pg != g);
                let need = rest + if opens { grp.prefix } else { 0 };
                let full = pass.iter().map(|(_, v)| v.len()).sum::<usize>() >= crate::qwen3_embed::MAX_SEQS;
                if used + need > rows || full {
                    self.run_pass(b, pairs, &groups, &pass, &mut out, shared, &mut cache)?;
                    passes += 1;
                    pass.clear();
                    used = 0;
                }
                match pass.last_mut() {
                    Some((pg, v)) if *pg == g => v.push(p),
                    _ => {
                        pass.push((g, vec![p]));
                        used += grp.prefix;
                    }
                }
                used += rest;
            }
        }
        if !pass.is_empty() {
            self.run_pass(b, pairs, &groups, &pass, &mut out, shared, &mut cache)?;
            passes += 1;
        }
        if dbg {
            let tokens: usize = pairs.iter().map(|p| p.ids.len()).sum();
            let prefixes: usize = groups.iter().map(|g| g.prefix * g.pairs.len()).sum();
            eprintln!(
                "[rerank] {} pairs, {tokens} tokens ({prefixes} in shared prefixes, {} groups), {passes} passes, {} images encoded: {:.1} ms",
                pairs.len(),
                groups.len(),
                cache.encodes,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(out)
    }

    /// Consecutive pairs whose prompts share at least [`MIN_SHARED`] leading tokens form a group;
    /// its prefix ends before the first image token and leaves every pair at least one row.
    fn groups(&self, pairs: &[RerankPair<'_>]) -> Vec<Group> {
        let image = self.cfg.image_token_id;
        let lcp = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
        let mut groups: Vec<Group> = Vec::new();
        for (i, p) in pairs.iter().enumerate() {
            let cap = |len: usize| {
                let text = p.ids.iter().position(|&t| t == image).unwrap_or(p.ids.len());
                len.min(text).min(p.ids.len() - 1)
            };
            if let Some(g) = groups.last_mut() {
                let first = &pairs[g.pairs[0]].ids;
                let shared = cap(lcp(first, &p.ids));
                // The first pair's own cap: its image start, one row of its own.
                let shared = shared.min(cap(first.len()));
                if shared >= MIN_SHARED {
                    g.prefix = if g.pairs.len() == 1 { shared } else { g.prefix.min(shared) };
                    g.pairs.push(i);
                    continue;
                }
            }
            groups.push(Group { pairs: vec![i], prefix: 0 });
        }
        groups
    }

    /// Encodes the images of `need` the cache does not hold (by grid, at most [`VISION_PATCHES`]
    /// patches per call), first dropping batches no image of `need` uses when the cache would
    /// pass [`CACHED_TOKENS`].
    fn encode_missing(&self, b: &B, need: &[RerankImage<'_>], cache: &mut ImageCache<B>, shared: &[B::Chunk]) -> Result<()> {
        let Some(v) = &self.vision else { return Ok(()) };
        let mut missing: Vec<RerankImage<'_>> = Vec::new();
        for im in need {
            let k = image_key(im);
            if !cache.at.contains_key(&k) && !missing.iter().any(|m| image_key(m) == k) {
                missing.push(*im);
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        let held: usize = cache.at.values().map(|x| x.2).sum();
        let adding: usize = missing.iter().map(RerankImage::tokens).sum();
        if held + adding > CACHED_TOKENS {
            let keep: std::collections::HashSet<usize> =
                need.iter().filter_map(|im| cache.at.get(&image_key(im)).map(|x| x.0)).collect();
            cache.at.retain(|_, x| keep.contains(&x.0));
            for (i, batch) in cache.batches.iter_mut().enumerate() {
                if !keep.contains(&i) {
                    *batch = None;
                }
            }
        }
        missing.sort_by_key(|im| (im.gh, im.gw));
        let mut i = 0;
        while i < missing.len() {
            let (gh, gw) = (missing[i].gh, missing[i].gw);
            let mut j = i + 1;
            while j < missing.len() && (missing[j].gh, missing[j].gw) == (gh, gw) && (j + 1 - i) * gh * gw <= VISION_PATCHES {
                j += 1;
            }
            let mut data = Vec::with_capacity(missing[i..j].iter().map(|im| im.data.len()).sum());
            for im in &missing[i..j] {
                data.extend_from_slice(im.data);
            }
            let (main, deep) = v.encode_deep(b, &data, gh, gw, j - i, shared)?;
            let batch = cache.batches.len();
            cache.batches.push(Some((main, deep)));
            let mut row = 0;
            for im in &missing[i..j] {
                cache.at.insert(image_key(im), (batch, row, im.tokens()));
                row += im.tokens();
            }
            cache.encodes += j - i;
            i = j;
        }
        Ok(())
    }

    /// One pass: per group, its prefix as a sequence, then each pair's rest continuing it (a
    /// group of one runs whole).
    #[allow(clippy::too_many_arguments)]
    fn run_pass(
        &self,
        b: &B,
        pairs: &[RerankPair<'_>],
        groups: &[Group],
        pass: &[(usize, Vec<usize>)],
        out: &mut [f32],
        shared: &[B::Chunk],
        cache: &mut ImageCache<B>,
    ) -> Result<()> {
        let tc = &self.text.cfg;
        let hd = tc.head_dim;
        let section = tc.mrope.unwrap_or([hd / 2, 0, 0]);
        let mut ids = Vec::new();
        let mut positions = Vec::new();
        let mut seqs = Vec::new();
        let mut outputs = Vec::new();
        let mut rope: Vec<(usize, Vec<f32>)> = Vec::new();
        // (pass row, image) of every image, in pass order.
        let mut images: Vec<(usize, RerankImage<'_>)> = Vec::new();
        let mut order = Vec::new();
        for (g, members) in pass {
            let prefix = groups[*g].prefix;
            let mut prefix_at = None;
            if prefix > 0 {
                let first = &pairs[members[0]].ids;
                let start = ids.len() as u32;
                ids.extend_from_slice(&first[..prefix]);
                positions.extend(0..prefix as u32);
                seqs.push(PrefixSeq { start, end: ids.len() as u32, prefix_start: 0, prefix_len: 0 });
                prefix_at = Some(start);
            }
            for &p in members {
                let pair = &pairs[p];
                let pos = mrope_positions(&pair.ids, self.cfg.image_token_id, &pair.images)?;
                let start = ids.len();
                ids.extend_from_slice(&pair.ids[prefix..]);
                positions.extend(pos[prefix..].iter().map(|x| x[0]));
                // Image rows: their own rotary rows and their embeddings.
                let mut img = 0;
                let mut r = prefix;
                while r < pair.ids.len() {
                    if pair.ids[r] != self.cfg.image_token_id {
                        r += 1;
                        continue;
                    }
                    let im = pair.images[img];
                    let len = im.tokens();
                    let row = start + r - prefix;
                    rope.push((row, mrope_cos_sin_host(&pos[r..r + len], hd, tc.rope_theta, section)));
                    images.push((row, im));
                    img += 1;
                    r += len;
                }
                seqs.push(PrefixSeq {
                    start: start as u32,
                    end: ids.len() as u32,
                    prefix_start: prefix_at.unwrap_or(0),
                    prefix_len: if prefix_at.is_some() { prefix as u32 } else { 0 },
                });
                outputs.push(ids.len() as u32 - 1);
                order.push(p);
            }
        }
        // The pass's images: encoded once per call (see [`ImageCache`]).
        let need: Vec<RerankImage<'_>> = images.iter().map(|(_, im)| *im).collect();
        self.encode_missing(b, &need, cache, shared)?;
        let mut visual = Vec::with_capacity(images.len());
        for (row, im) in &images {
            let (batch, src, len) = cache.at[&image_key(im)];
            let (main, deep) = cache.batches[batch].as_ref().expect("held for this pass");
            visual.push(VisualSpan { row: *row, len, embeds: main, deepstack: deep, src });
        }
        let f = Forward {
            ids: &ids,
            positions: &positions,
            seqs: &seqs,
            outputs: &outputs,
            rope: &rope,
            visual: &visual,
        };
        let hidden = self.text.forward(b, &f)?;
        let h = tc.hidden;
        for (k, &p) in order.iter().enumerate() {
            let row = &hidden[k * h..(k + 1) * h];
            let logit: f64 = row.iter().zip(&self.score).map(|(a, w)| f64::from(*a) * f64::from(*w)).sum();
            out[p] = (1.0 / (1.0 + (-logit).exp())) as f32;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrope_positions_follow_get_rope_index() {
        // 3 text tokens, a 4x6-patch image (2x3 merged), 2 text tokens.
        let data = vec![0f32; 0];
        let img = RerankImage { data: &data, gh: 4, gw: 6 };
        let ids = [1, 2, 3, 9, 9, 9, 9, 9, 9, 4, 5];
        let p = mrope_positions(&ids, 9, &[img]).unwrap();
        assert_eq!(&p[..3], &[[0, 0, 0], [1, 1, 1], [2, 2, 2]]);
        assert_eq!(&p[3..9], &[[3, 3, 3], [3, 3, 4], [3, 3, 5], [3, 4, 3], [3, 4, 4], [3, 4, 5]]);
        // After the image: 3 + max(2, 3).
        assert_eq!(&p[9..], &[[6, 6, 6], [7, 7, 7]]);
        assert!(mrope_positions(&ids[..5], 9, &[img]).is_err());
        assert!(mrope_positions(&ids, 9, &[]).is_err());
    }

    #[test]
    fn mrope_table_of_text_rows_is_plain_rope() {
        let pos = [[5u32, 5, 5], [17, 17, 17]];
        let t = mrope_cos_sin_host(&pos, 128, 5e6, [24, 20, 20]);
        let plain = velox_core::backend::rope_cos_sin_host(&[5, 17], 128, 5e6);
        assert_eq!(t, plain);
        // Pair 1 reads h, pair 2 w, pair 61 (past 3 * 20) t.
        let t = mrope_cos_sin_host(&[[1, 2, 3]], 128, 5e6, [24, 20, 20]);
        let f = |i: usize, p: f64| (p * 5e6f64.powf(-2.0 * i as f64 / 128.0)).cos() as f32;
        assert_eq!((t[1], t[2], t[61]), (f(1, 2.0), f(2, 3.0), f(61, 1.0)));
    }
}
