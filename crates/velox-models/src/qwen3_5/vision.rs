//! Qwen3.5 vision tower and merger: image patches -> text-width embeddings.
//! The mathematics is specified in docs/qwen3_5-vision.md.

use std::sync::Mutex;

use serde_json::Value;
use crate::resize::{grid_values, resize_images, RawStaging, RgbAt};
use velox_core::backend::{
    Backend, Fence, FullAttnShape, GeluKind, RopeLayout, RopePosShape, VitLayer, VitRope, VitShape, WeightView,
};
use velox_core::{Error, Result};
use velox_weights::Artifact;

use super::weights::{Loader, WDesc};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub patch: usize,
    pub temporal: usize,
    pub merge: usize,
    /// Side of the learned square position table (`sqrt(num_position_embeddings)`).
    pub pos_side: usize,
    /// Output width (the text hidden size).
    pub out_hidden: usize,
    /// DeepStack (Qwen3-VL `deepstack_visual_indexes`): the layers whose output also goes through
    /// a merger of its own, one feature set per layer; empty for Qwen3.5.
    pub deepstack: Vec<usize>,
}

impl VisionConfig {
    pub fn from_json(v: &Value, out_hidden: usize) -> Result<Self> {
        let f = |k: &str| {
            v.get(k)
                .and_then(Value::as_u64)
                .filter(|&x| x > 0)
                .map(|x| x as usize)
                .ok_or_else(|| {
                    Error::Config(format!("vision config: '{k}' must be a positive integer"))
                })
        };
        let positions = f("num_position_embeddings")?;
        let pos_side = (positions as f64).sqrt().round() as usize;
        if pos_side * pos_side != positions {
            return Err(Error::Config(format!(
                "num_position_embeddings {positions} is not a square"
            )));
        }
        let cfg = VisionConfig {
            depth: f("depth")?,
            hidden: f("hidden_size")?,
            intermediate: f("intermediate_size")?,
            heads: f("num_heads")?,
            patch: f("patch_size")?,
            temporal: f("temporal_patch_size")?,
            merge: f("spatial_merge_size")?,
            pos_side,
            out_hidden,
            deepstack: v["deepstack_visual_indexes"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_u64)
                .map(|x| x as usize)
                .collect(),
        };
        if cfg.hidden % cfg.heads != 0 || cfg.merge != 2 || cfg.deepstack.iter().any(|&l| l >= cfg.depth) {
            return Err(Error::Unsupported(format!("vision geometry {cfg:?}")));
        }
        Ok(cfg)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }

    /// Features per patch: 3 channels x temporal x patch x patch.
    pub fn patch_features(&self) -> usize {
        3 * self.temporal * self.patch * self.patch
    }
}

/// A layer's matrices re-encoded to FP8 rows for the fused stack (`VELOX_VISION_FP8=1`).
struct FusedLayer {
    q: WDesc,
    k: WDesc,
    v: WDesc,
    out: WDesc,
    fc1: WDesc,
    fc2: WDesc,
}

/// Whether the tower runs its layers as one `vit_layers_rope` stack on FP8 weights (activations
/// rounded to FP8 too): `VELOX_VISION_FP8=1`. Off by default.
fn vision_fp8() -> bool {
    std::env::var("VELOX_VISION_FP8").is_ok_and(|v| v == "1")
}

/// Patches from which the chat model's tower runs fused: `VELOX_VISION_FP8_MIN_ROWS`, default 3072.
/// Below that its GEMMs have too few row tiles to fill the GPU and the stored per-op weights are
/// faster (RTX 5090, one 256x256 image: 7 vs 23 ms; one 768x768: 29 vs 41 ms; 16 x 256x256 = 3840
/// rows: 38 vs 18 ms).
fn fused_min_rows() -> usize {
    std::env::var("VELOX_VISION_FP8_MIN_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3072)
}

struct VLayer {
    norm1: (usize, usize),
    norm2: (usize, usize),
    q: (WDesc, usize),
    k: (WDesc, usize),
    v: (WDesc, usize),
    out: (WDesc, usize),
    fc1: (WDesc, usize),
    fc2: (WDesc, usize),
}

/// A DeepStack merger: LayerNorm over the merged token (`4 * hidden`), then fc1, GELU (erf), fc2
/// (Qwen3-VL's `Qwen3VLVisionPatchMerger(use_postshuffle_norm=True)`).
struct DeepMerger {
    norm: (usize, usize),
    fc1: (WDesc, usize),
    fc2: (WDesc, usize),
}

pub struct Qwen35Vision<B: Backend> {
    pub cfg: VisionConfig,
    /// One per [`VisionConfig::deepstack`] layer.
    deep: Vec<DeepMerger>,
    parents: Vec<B::Buffer>,
    params: Vec<B::Buffer>,
    /// `[pos_side * pos_side, hidden]`, interpolated on the host per image grid.
    pos_table: Vec<f32>,
    patch: (WDesc, usize),
    layers: Vec<VLayer>,
    /// The layers' FP8 matrices when the stack runs fused (empty: per-op, as stored).
    fused: Vec<FusedLayer>,
    /// Patches from which a batch runs on the fused stack.
    fused_min: usize,
    merger_norm: (usize, usize),
    merger_fc1: (WDesc, usize),
    merger_fc2: (WDesc, usize),
    pub bytes: u64,
    /// Activations of the latest image grid, reused while the grid repeats (agent screenshots):
    /// fresh buffers per layer would allocate and free, and a free synchronizes the device.
    ws: Mutex<Option<VisionWs<B>>>,
}

struct VisionWs<B: Backend> {
    /// The grid `pos` holds position embeddings for, and for how many images of it.
    grid: (usize, usize, usize),
    /// Patches the buffers hold: the largest grid seen (the engine's warm-up encodes the largest
    /// its pixel budget allows), so smaller images reuse them and nothing is reallocated.
    cap: usize,
    /// Interpolated position embeddings of the grid, once per image (`[cap, hidden]`): a call with
    /// no more images of that grid uses a prefix of it.
    pos: B::Buffer,
    /// Pinned system memory a new grid's `pos` is written to first (`None`: as for `staging`).
    pos_staging: Option<B::Buffer>,
    /// The point after the device's last copy out of `pos_staging` (as `copied`).
    pos_copied: Option<Option<Fence>>,
    x: B::Buffer,
    h: B::Buffer,
    attn: B::Buffer,
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    o: B::Buffer,
    f: B::Buffer,
    m: B::Buffer,
    /// `vit_layers_rope` scratch (fused stacks only).
    vit: Vec<B::Buffer>,
    /// The patches on the device (`[cap, patch_features]`), written from `staging`.
    inp: B::Buffer,
    /// Pinned system memory the patches are copied into first (`None`: the backend has none; they
    /// go through `write_at`). A pageable upload of 100 MB took 12-530 ms under WSL2.
    staging: Option<B::Buffer>,
    /// The point after the device's last copy out of `staging`: the next call waits for it before
    /// overwriting (`Some(None)`: no fences, synchronize).
    copied: Option<Option<Fence>>,
    /// Decoded images on their way to [`Backend::resize_patchify`] (`f` and `m` take them).
    raw: RawStaging<B>,
    /// Physical memory of the buffers above beyond the text workspace's (see
    /// [`Qwen35Vision::encode_in`]). Declared last, so the buffers mapping it drop first.
    _own: Vec<B::Chunk>,
}

/// Buffers of `lens` f32 slots over physical memory: `shared` chunks first, then chunks of their
/// own (returned with them). Plain allocations without virtual memory or `shared` chunks.
pub(crate) fn alloc_over<B: Backend>(
    b: &B,
    lens: &[usize],
    shared: &[B::Chunk],
) -> Result<(Vec<B::Buffer>, Vec<B::Chunk>)> {
    let chunk = b.vm_chunk_len();
    if chunk == 0 || shared.is_empty() {
        let bufs = lens.iter().map(|&l| b.alloc(l)).collect::<Result<_>>()?;
        return Ok((bufs, Vec::new()));
    }
    let span = |len: usize| len.max(1).div_ceil(chunk);
    let need: usize = lens.iter().map(|&l| span(l)).sum();
    let own = (shared.len()..need)
        .map(|_| b.alloc_chunk())
        .collect::<Result<Vec<_>>>()?;
    let mut at = 0;
    let mut bufs = Vec::with_capacity(lens.len());
    for &len in lens {
        let mut buf = b.alloc_virtual(len)?;
        for j in 0..span(len) {
            let i = at + j;
            let c = shared.get(i).unwrap_or_else(|| &own[i - shared.len()]);
            b.map_chunk(&mut buf, j, c)?;
        }
        at += span(len);
        bufs.push(buf);
    }
    Ok((bufs, own))
}

/// Patches the buffers hold at least when images are resized on the device.
pub const RESIZE_PATCHES: usize = 4096;

/// Part of a batch's input to the tower.
#[derive(Clone, Copy)]
pub enum PatchSource<'a> {
    /// Whole images' patches, preprocessed on the host.
    Patches(&'a [f32]),
    /// One decoded RGB8 image, resized to the batch's grid and patchified on the device.
    Rgb { data: &'a [u8], width: usize, height: usize },
}

/// Writes `parts`' bytes back to back into `dst` (their total size), on up to `threads` threads.
fn copy_parts(dst: &mut [u8], parts: &[&[f32]], threads: usize) {
    let per = dst.len().div_ceil(threads.max(1)).div_ceil(64).max(1) * 64;
    // Each thread's run of `dst` and the source slices that fill it.
    let mut srcs = parts.iter().map(|p| {
        // SAFETY: f32 has no invalid bit patterns; the slice covers exactly `p`.
        unsafe { std::slice::from_raw_parts(p.as_ptr().cast::<u8>(), std::mem::size_of_val(*p)) }
    });
    let mut left: &[u8] = &[];
    std::thread::scope(|sc| {
        for mut run in dst.chunks_mut(per) {
            let mut pieces = Vec::new();
            while !run.is_empty() {
                if left.is_empty() {
                    let Some(next) = srcs.next() else { break };
                    left = next;
                    continue;
                }
                let take = left.len().min(run.len());
                let (d, rest) = run.split_at_mut(take);
                pieces.push((d, &left[..take]));
                left = &left[take..];
                run = rest;
            }
            sc.spawn(move || {
                for (d, s) in pieces {
                    d.copy_from_slice(s);
                }
            });
        }
    });
}

#[cfg(test)]
mod copy_tests {
    #[test]
    fn parts_land_back_to_back_whatever_the_threads() {
        let parts: Vec<Vec<f32>> = (0..7).map(|i| (0..i * 11).map(|j| (i * 100 + j) as f32).collect()).collect();
        let parts: Vec<&[f32]> = parts.iter().map(Vec::as_slice).collect();
        let want: Vec<u8> = parts.iter().flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes())).collect();
        for threads in [1, 3, 8, 100] {
            let mut dst = vec![0u8; want.len()];
            super::copy_parts(&mut dst, &parts, threads);
            assert_eq!(dst, want, "{threads} threads");
        }
    }
}

impl<B: Backend> Qwen35Vision<B> {
    pub fn load(b: &B, art: &Artifact, text_hidden: usize) -> Result<Self> {
        Self::load_with(b, art, text_hidden, vision_fp8().then(fused_min_rows))
    }

    /// [`Self::load`] with the fused FP8 stack chosen by the caller instead of the environment:
    /// `None` runs every batch per op on the stored weights, `Some(min)` runs batches of at least
    /// `min` patches fused. With `Some(0)` every batch is fused and the layers' stored matrices
    /// are not uploaded.
    pub fn load_with(b: &B, art: &Artifact, text_hidden: usize, fused_min: Option<usize>) -> Result<Self> {
        let always_fused = fused_min == Some(0);
        let cv = art
            .components()
            .get("vision")
            .ok_or_else(|| Error::Unsupported("artifact has no vision component".into()))?;
        let cfg = VisionConfig::from_json(&cv["config"], text_hidden)?;
        let (h, i) = (cfg.hidden, cfg.intermediate);
        let mut l = Loader::new(b, art);
        let lin =
            |l: &mut Loader<'_, B>, w: &str, bias: &str, rows: usize| -> Result<(WDesc, usize)> {
                let d = l.matrix(w)?;
                if d.rows != rows {
                    return Err(Error::Config(format!(
                        "{w}: {} rows, expected {rows}",
                        d.rows
                    )));
                }
                Ok((d, l.param(bias, rows)?))
            };
        let patch = lin(
            &mut l,
            "vision/patch_embedding",
            "vision/patch_embedding_bias",
            h,
        )?;
        let pos_table =
            l.host_param("vision/position_embedding", cfg.pos_side * cfg.pos_side * h)?;
        let layer_lin = |l: &mut Loader<'_, B>, w: &str, bias: &str, rows: usize| {
            if always_fused {
                // The fused stack's own matrix: the stored one would never be read.
                Ok((l.matrix_fp8(w)?, l.param(bias, rows)?))
            } else {
                lin(l, w, bias, rows)
            }
        };
        let mut layers = Vec::with_capacity(cfg.depth);
        for n in 0..cfg.depth {
            let p = |s: &str| format!("vision/layers/{n}/{s}");
            layers.push(VLayer {
                norm1: (
                    l.param(&p("norm1_weight"), h)?,
                    l.param(&p("norm1_bias"), h)?,
                ),
                norm2: (
                    l.param(&p("norm2_weight"), h)?,
                    l.param(&p("norm2_bias"), h)?,
                ),
                q: layer_lin(&mut l, &p("attention/query"), &p("attention/query_bias"), h)?,
                k: layer_lin(&mut l, &p("attention/key"), &p("attention/key_bias"), h)?,
                v: layer_lin(&mut l, &p("attention/value"), &p("attention/value_bias"), h)?,
                out: layer_lin(
                    &mut l,
                    &p("attention/output"),
                    &p("attention/output_bias"),
                    h,
                )?,
                fc1: layer_lin(&mut l, &p("mlp/fc1"), &p("mlp/fc1_bias"), i)?,
                fc2: layer_lin(&mut l, &p("mlp/fc2"), &p("mlp/fc2_bias"), h)?,
            });
        }
        let fused = if fused_min.is_some() {
            (0..cfg.depth)
                .map(|n| {
                    let p = |s: &str| format!("vision/layers/{n}/{s}");
                    Ok(FusedLayer {
                        q: l.matrix_fp8(&p("attention/query"))?,
                        k: l.matrix_fp8(&p("attention/key"))?,
                        v: l.matrix_fp8(&p("attention/value"))?,
                        out: l.matrix_fp8(&p("attention/output"))?,
                        fc1: l.matrix_fp8(&p("mlp/fc1"))?,
                        fc2: l.matrix_fp8(&p("mlp/fc2"))?,
                    })
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let merged = h * cfg.merge * cfg.merge;
        let merger_norm = (
            l.param("vision/merger/norm_weight", h)?,
            l.param("vision/merger/norm_bias", h)?,
        );
        let merger_fc1 = lin(
            &mut l,
            "vision/merger/fc1",
            "vision/merger/fc1_bias",
            merged,
        )?;
        let merger_fc2 = lin(
            &mut l,
            "vision/merger/fc2",
            "vision/merger/fc2_bias",
            text_hidden,
        )?;
        let mut deep = Vec::with_capacity(cfg.deepstack.len());
        for j in 0..cfg.deepstack.len() {
            let p = |s: &str| format!("vision/deepstack/{j}/{s}");
            deep.push(DeepMerger {
                norm: (l.param(&p("norm_weight"), merged)?, l.param(&p("norm_bias"), merged)?),
                fc1: lin(&mut l, &p("fc1"), &p("fc1_bias"), merged)?,
                fc2: lin(&mut l, &p("fc2"), &p("fc2_bias"), text_hidden)?,
            });
        }
        let (parents, params, bytes) = l.finish();
        Ok(Qwen35Vision {
            cfg,
            deep,
            parents,
            params,
            pos_table,
            patch,
            layers,
            fused,
            fused_min: fused_min.unwrap_or(usize::MAX),
            merger_norm,
            merger_fc1,
            merger_fc2,
            bytes,
            ws: Mutex::new(None),
        })
    }

    /// The weight matrices and the small parameters, for an owner that parks them in system RAM.
    pub(crate) fn weights_mut(&mut self) -> (&mut Vec<B::Buffer>, &mut Vec<B::Buffer>) {
        (&mut self.parents, &mut self.params)
    }

    /// Frees the activation buffers; the next encode allocates them again.
    pub(crate) fn drop_workspace(&self) {
        *self.ws.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    fn view(&self, d: &WDesc) -> WeightView<'_, B::Buffer> {
        WeightView {
            buf: &self.parents[d.parent],
            format: d.format,
            parent_rows: d.n,
            k: d.k,
            row_begin: d.row_begin,
            rows: d.rows,
            act: d.act,
        }
    }

    /// Whether `n` patches run on the fused stack.
    fn fused_for(&self, n: usize) -> bool {
        !self.fused.is_empty() && n >= self.fused_min
    }

    /// The fused stack's geometry for `n` patches of `count` images.
    fn vit_shape(&self, n: usize, count: usize) -> VitShape {
        VitShape {
            tokens: n,
            seqs: count,
            hidden: self.cfg.hidden,
            heads: self.cfg.heads,
            intermediate: self.cfg.intermediate,
            eps: 1e-6,
            gelu: GeluKind::Tanh,
            rope: true,
        }
    }

    /// The fused stack's layers: FP8 matrices, the stored norms and biases.
    fn vit_layers(&self) -> Vec<VitLayer<'_, B::Buffer>> {
        let p = |i: usize| &self.params[i];
        self.layers
            .iter()
            .zip(&self.fused)
            .map(|(l, f)| VitLayer {
                norm1: (p(l.norm1.0), p(l.norm1.1)),
                q: self.view(&f.q),
                k: self.view(&f.k),
                v: self.view(&f.v),
                q_bias: p(l.q.1),
                k_bias: p(l.k.1),
                v_bias: p(l.v.1),
                out: self.view(&f.out),
                out_bias: p(l.out.1),
                norm2: (p(l.norm2.0), p(l.norm2.1)),
                fc1: self.view(&f.fc1),
                fc1_bias: p(l.fc1.1),
                fc2: self.view(&f.fc2),
                fc2_bias: p(l.fc2.1),
            })
            .collect()
    }

    /// `y = x . W^T + bias` for `m` rows.
    fn linear_bias(
        &self,
        b: &B,
        x: &B::Buffer,
        w: &(WDesc, usize),
        y: &mut B::Buffer,
        m: usize,
    ) -> Result<()> {
        b.linear(x, &self.view(&w.0), y, m)?;
        b.add_bias(y, &self.params[w.1], m, w.0.rows)
    }

    /// Raw patch coordinates `(y, x)` of a `gh x gw` grid in merge-group order.
    pub fn patch_coords(gh: usize, gw: usize) -> Vec<(usize, usize)> {
        let mut v = Vec::with_capacity(gh * gw);
        for by in 0..gh / 2 {
            for bx in 0..gw / 2 {
                for my in 0..2 {
                    for mx in 0..2 {
                        v.push((2 * by + my, 2 * bx + mx));
                    }
                }
            }
        }
        v
    }

    /// Bilinear (align-corners) interpolation of the position table at each patch coordinate.
    fn position_embeddings(&self, coords: &[(usize, usize)], gh: usize, gw: usize) -> Vec<f32> {
        let (h, side) = (self.cfg.hidden, self.cfg.pos_side);
        let last = (side - 1) as f32;
        let scale = |n: usize| if n > 1 { last / (n - 1) as f32 } else { 0.0 };
        let (sy, sx) = (scale(gh), scale(gw));
        let mut out = vec![0f32; coords.len() * h];
        for (p, &(y, x)) in coords.iter().enumerate() {
            let (yf, xf) = (y as f32 * sy, x as f32 * sx);
            let (y0, x0) = (yf as usize, xf as usize);
            let (y1, x1) = ((y0 + 1).min(side - 1), (x0 + 1).min(side - 1));
            let (wy, wx) = (yf - y0 as f32, xf - x0 as f32);
            let corners = [
                ((1.0 - wy) * (1.0 - wx), y0 * side + x0),
                ((1.0 - wy) * wx, y0 * side + x1),
                (wy * (1.0 - wx), y1 * side + x0),
                (wy * wx, y1 * side + x1),
            ];
            let row = &mut out[p * h..(p + 1) * h];
            for (w, idx) in corners {
                for (o, &t) in row.iter_mut().zip(&self.pos_table[idx * h..(idx + 1) * h]) {
                    *o += w * t;
                }
            }
        }
        out
    }

    /// Encodes one image: `patches` is `[gh * gw, patch_features]` in merge-group order. Returns
    /// `[gh * gw / 4, out_hidden]` embeddings, one per merged image token.
    pub fn encode(&self, b: &B, patches: &[f32], gh: usize, gw: usize) -> Result<B::Buffer> {
        self.encode_in(b, patches, gh, gw, 1, &[])
    }

    /// Encodes `count` images of one grid in one call: `patches` is their [`Self::encode`] inputs
    /// back to back, and the result their embeddings back to back (`gh * gw / 4` rows each).
    /// Every projection and MLP runs once over all their patches and attention stays within each
    /// image, so a batch costs about one image's kernel launches (a 256x256 image is ~1 ms of
    /// compute but ~8 ms of launches on its own).
    pub fn encode_many(
        &self,
        b: &B,
        patches: &[f32],
        gh: usize,
        gw: usize,
        count: usize,
    ) -> Result<B::Buffer> {
        self.encode_in(b, patches, gh, gw, count, &[])
    }

    /// Patches the tower's buffers already hold (0 before the first encode): a batch up to this
    /// size allocates nothing.
    pub fn capacity(&self) -> usize {
        self.ws
            .lock()
            .ok()
            .and_then(|w| w.as_ref().map(|w| w.cap))
            .unwrap_or(0)
    }

    /// [`Self::encode`], with activation buffers allocated now mapped over `shared` (the text
    /// workspace's [`super::Workspace::scratch_chunks`]): nothing in them outlives a call, and
    /// encodes run between forward calls, so the tower takes no device memory of its own up to
    /// that size. Buffers allocated by an earlier call are kept.
    pub fn encode_in(
        &self,
        b: &B,
        patches: &[f32],
        gh: usize,
        gw: usize,
        count: usize,
        shared: &[B::Chunk],
    ) -> Result<B::Buffer> {
        self.encode_deep(b, patches, gh, gw, count, shared).map(|(out, _)| out)
    }

    /// [`Self::encode_in`] that also returns the DeepStack features ([`VisionConfig::deepstack`]):
    /// per listed layer, `[gh * gw / 4 * count, out_hidden]` from that layer's output through its
    /// own merger (none for a tower without DeepStack).
    pub fn encode_deep(
        &self,
        b: &B,
        patches: &[f32],
        gh: usize,
        gw: usize,
        count: usize,
        shared: &[B::Chunk],
    ) -> Result<(B::Buffer, Vec<B::Buffer>)> {
        self.encode_parts(b, &[PatchSource::Patches(patches)], gh, gw, count, shared)
    }

    /// [`Self::encode_deep`] with the batch's input as parts back to back (one per image, say):
    /// patches are copied straight into the upload's staging, decoded images are resized on the
    /// device.
    pub fn encode_parts(
        &self,
        b: &B,
        sources: &[PatchSource<'_>],
        gh: usize,
        gw: usize,
        count: usize,
        shared: &[B::Chunk],
    ) -> Result<(B::Buffer, Vec<B::Buffer>)> {
        let c = &self.cfg;
        // Patches of all `count` images; each image's are contiguous.
        let n = gh * gw * count;
        // Where the parts go in the input: host patches as (offset, values), images by patch row.
        let (mut patches, mut at_value, mut images) = (Vec::new(), Vec::new(), Vec::new());
        let mut features = 0;
        for source in sources {
            match *source {
                PatchSource::Patches(p) => {
                    at_value.push(features);
                    patches.push(p);
                    features += p.len();
                }
                PatchSource::Rgb { data, width, height } => {
                    let patch = features / c.patch_features();
                    images.push(RgbAt { data, width, height, patch });
                    features += grid_values(gh, gw);
                }
            }
        }
        if gh % 2 != 0 || gw % 2 != 0 || count == 0 || features != n * c.patch_features() {
            return Err(Error::Shape(format!("vision input: {count} image(s) of grid {gh}x{gw}, {features} features")));
        }
        let (h, d) = (c.hidden, c.head_dim());
        let coords = Self::patch_coords(gh, gw);
        // 2D RoPE positions, axis-major: every image's rows, then every image's columns.
        let positions: Vec<u32> = std::iter::repeat_n(coords.iter().map(|p| p.0 as u32), count)
            .flatten()
            .chain(std::iter::repeat_n(coords.iter().map(|p| p.1 as u32), count).flatten())
            .collect();
        let rope = RopePosShape {
            tokens: n,
            heads: c.heads,
            head_dim: d,
            rotary_dim: d,
            theta: 10_000.0,
            axes: 2,
            layout: RopeLayout::Blocked,
        };

        let dbg_t = std::env::var_os("VELOX_DEBUG_PREFIX").is_some();
        // VELOX_VISION_SYNC_PROF=1: synchronize at each stage and print the device time of each
        // (slows every encode; for diagnosis only).
        let sync_prof = std::env::var_os("VELOX_VISION_SYNC_PROF").is_some();
        let mut marks: Vec<(&'static str, f64)> = Vec::new();
        let t_sp = std::time::Instant::now();
        let mut mark = |name: &'static str| -> Result<()> {
            if sync_prof {
                b.synchronize()?;
                marks.push((name, t_sp.elapsed().as_secs_f64() * 1e3));
            }
            Ok(())
        };
        mark("enter")?;
        let t_all = std::time::Instant::now();
        let mut guard = self
            .ws
            .lock()
            .map_err(|_| Error::Backend("vision workspace poisoned".into()))?;
        let t_lock = t_all.elapsed().as_secs_f64() * 1e3;
        // Decoded images pass through `f` and `m`: at least a full batch's size, which holds
        // any image resized on the device.
        let need = if images.is_empty() { n } else { n.max(RESIZE_PATCHES) };
        if guard.as_ref().is_none_or(|w| w.cap < need) {
            *guard = None; // free the smaller buffers first
            let inter = c.intermediate.max(self.merger_fc1.0.rows);
            // `pos` persists across calls with the grid, so it is not in shared memory.
            let (hn, fn_) = (need * h, need * inter);
            let feat = c.patch_features();
            let mut lens = vec![hn, hn, hn, hn, hn, hn, hn, fn_, fn_, need * feat];
            if !self.fused.is_empty() {
                lens.extend(b.vit_scratch(self.vit_shape(need, count)));
            }
            let (mut bufs, own) = alloc_over(b, &lens, shared)?;
            let vit = bufs.split_off(10);
            let inp = bufs.pop().expect("ten buffers");
            let staging = b.alloc_host(need * feat).ok().filter(|s| b.host_bytes(s).is_some());
            let pos_staging = b.alloc_host(need * h).ok().filter(|s| b.host_bytes(s).is_some());
            let [x, hb, attn, q, k, v, o, f, m]: [B::Buffer; 9] =
                bufs.try_into().ok().expect("nine buffers");
            *guard = Some(VisionWs {
                grid: (0, 0, 0),
                cap: need,
                pos: b.alloc(need * h)?,
                pos_staging,
                pos_copied: None,
                x,
                h: hb,
                attn,
                q,
                k,
                v,
                o,
                f,
                m,
                vit,
                inp,
                staging,
                copied: None,
                raw: RawStaging::default(),
                _own: own,
            });
        }
        let ws = guard.as_mut().expect("allocated above");
        if (ws.grid.0, ws.grid.1) != (gh, gw) || ws.grid.2 < count {
            // Queued like the patches: a blocking upload would drain the device between batches.
            let one = self.position_embeddings(&coords, gh, gw);
            match ws.pos_staging.as_mut() {
                Some(st) => {
                    match ws.pos_copied.take() {
                        Some(Some(f)) => f.wait()?,
                        Some(None) => b.synchronize()?,
                        None => {}
                    }
                    let dst = b.host_bytes_mut(st).expect("pinned staging");
                    let image = vec![&one[..]; count];
                    copy_parts(&mut dst[..n * h * std::mem::size_of::<f32>()], &image, 1);
                    b.copy(st, 0, &mut ws.pos, 0, n * h)?;
                    ws.pos_copied = Some(b.fence()?);
                }
                None => {
                    for i in 0..count {
                        b.write_at(&mut ws.pos, i * one.len(), &one)?;
                    }
                }
            }
            ws.grid = (gh, gw, count);
        }
        let VisionWs {
            pos,
            x,
            h: hbuf,
            attn,
            q,
            k,
            v,
            o,
            f,
            m,
            vit,
            inp,
            staging,
            copied,
            raw,
            ..
        } = ws;
        let t_ws = t_all.elapsed().as_secs_f64() * 1e3;
        mark("workspace")?;
        // Images first: their pixels and intermediate take `f` and `m`, which are free until the
        // stack runs, and their patches land in `inp` beside the host's.
        if !images.is_empty() {
            resize_images(b, &images, gh, gw, raw, f, m, inp)?;
        }
        match staging.as_mut() {
            _ if patches.is_empty() => {}
            Some(st) => {
                // The device may still be copying the previous call's patches out of it.
                match copied.take() {
                    Some(Some(f)) => f.wait()?,
                    Some(None) => b.synchronize()?,
                    None => {}
                }
                let dst = b.host_bytes_mut(st).expect("pinned staging");
                // Several threads: one copies ~6 GB/s, a batch of 512x512 images is 100 MB.
                let threads = std::thread::available_parallelism().map_or(1, |t| t.get()).clamp(1, 8);
                let values: usize = patches.iter().map(|p| p.len()).sum();
                copy_parts(&mut dst[..values * std::mem::size_of::<f32>()], &patches, threads);
                // The staging holds the host parts back to back; each run of neighbours goes to
                // its place.
                let (mut from, mut k) = (0, 0);
                while k < patches.len() {
                    let (start, mut len) = (at_value[k], patches[k].len());
                    k += 1;
                    while k < patches.len() && at_value[k] == start + len {
                        len += patches[k].len();
                        k += 1;
                    }
                    b.copy(st, from, inp, start, len)?;
                    from += len;
                }
                *copied = Some(b.fence()?);
            }
            None => {
                for (p, &at) in patches.iter().zip(&at_value) {
                    b.write_at(inp, at, p)?;
                }
            }
        }
        let t_up = t_all.elapsed().as_secs_f64() * 1e3;
        mark("upload")?;
        self.linear_bias(b, inp, &self.patch, x, n)?;
        b.add(x, pos, n * h)?;
        mark("patch_embed")?;

        // Elementwise steps run fused with their neighbours: a projection's bias with the RoPE,
        // GELU or residual add after it, and each residual add with the next layer norm (the
        // merger's after the last layer). The rotary table is computed once for all layers.
        let eps = 1e-6;
        let table = b.rope_table(&positions, rope)?;
        let t_rope = t_all.elapsed().as_secs_f64() * 1e3;
        mark("rope_table")?;
        let tokens = n / 4;
        let mut deep_out: Vec<B::Buffer> = Vec::with_capacity(self.deep.len());
        if self.fused_for(n) {
            // The whole stack in one call (fused kernels where the backend has them; one call per
            // segment between DeepStack layers), then the merger's layer norm the per-op path
            // fuses into the last residual add.
            let layers = self.vit_layers();
            let mut from = 0;
            for (j, &at) in c.deepstack.iter().enumerate() {
                let r = VitRope { table: &table, positions: &positions, shape: rope };
                b.vit_layers_rope(x, &layers[from..=at], self.vit_shape(n, count), r, vit)?;
                deep_out.push(self.deep_merge(b, j, x, attn, m, tokens)?);
                from = at + 1;
            }
            let r = VitRope { table: &table, positions: &positions, shape: rope };
            b.vit_layers_rope(x, &layers[from..], self.vit_shape(n, count), r, vit)?;
            b.layer_norm(
                x,
                &self.params[self.merger_norm.0],
                &self.params[self.merger_norm.1],
                hbuf,
                n,
                h,
                eps,
            )?;
        } else {
        if let Some(first) = self.layers.first() {
            b.layer_norm(
                x,
                &self.params[first.norm1.0],
                &self.params[first.norm1.1],
                hbuf,
                n,
                h,
                eps,
            )?;
        }
        for (i, l) in self.layers.iter().enumerate() {
            b.linear(hbuf, &self.view(&l.q.0), q, n)?;
            b.linear(hbuf, &self.view(&l.k.0), k, n)?;
            b.linear(hbuf, &self.view(&l.v.0), v, n)?;
            b.add_bias_rope(q, Some(&self.params[l.q.1]), &positions, &table, rope)?;
            b.add_bias_rope(k, Some(&self.params[l.k.1]), &positions, &table, rope)?;
            b.add_bias(v, &self.params[l.v.1], n, l.v.0.rows)?;
            b.attention_full_seqs(
                q,
                k,
                v,
                attn,
                FullAttnShape {
                    tokens: n,
                    heads: c.heads,
                    head_dim: d,
                },
                // Each image attends to its own patches only.
                count,
            )?;
            b.linear(attn, &self.view(&l.out.0), o, n)?;
            b.add_bias_add_layer_norm(
                x,
                o,
                &self.params[l.out.1],
                &self.params[l.norm2.0],
                &self.params[l.norm2.1],
                hbuf,
                n,
                h,
                eps,
            )?;
            b.linear(hbuf, &self.view(&l.fc1.0), f, n)?;
            b.add_bias_gelu(f, &self.params[l.fc1.1], n, l.fc1.0.rows, GeluKind::Tanh)?;
            b.linear(f, &self.view(&l.fc2.0), o, n)?;
            let next = self
                .layers
                .get(i + 1)
                .map_or(self.merger_norm, |nl| nl.norm1);
            b.add_bias_add_layer_norm(
                x,
                o,
                &self.params[l.fc2.1],
                &self.params[next.0],
                &self.params[next.1],
                hbuf,
                n,
                h,
                eps,
            )?;
            // DeepStack reads the residual stream after this layer (x); hbuf, the next layer's
            // norm of it, is left alone.
            if let Some(j) = c.deepstack.iter().position(|&at| at == i) {
                deep_out.push(self.deep_merge(b, j, x, attn, m, tokens)?);
            }
        }
        }
        if self.layers.is_empty() {
            b.layer_norm(
                x,
                &self.params[self.merger_norm.0],
                &self.params[self.merger_norm.1],
                hbuf,
                n,
                h,
                eps,
            )?;
        }
        mark("layers")?;
        // Merger (hbuf holds its layer norm): patches are merge-group ordered, so [n, h] is
        // already [n/4, 4h].
        self.linear_bias(b, hbuf, &self.merger_fc1, m, tokens)?;
        b.gelu(m, tokens * self.merger_fc1.0.rows, GeluKind::Erf)?;
        mark("merger_fc1")?;
        let t_layers = t_all.elapsed().as_secs_f64() * 1e3;
        let mut out = b.alloc(tokens * self.merger_fc2.0.rows)?;
        mark("out_alloc")?;
        let t_out = t_all.elapsed().as_secs_f64() * 1e3;
        self.linear_bias(b, m, &self.merger_fc2, &mut out, tokens)?;
        mark("merger_fc2")?;
        drop(mark);
        if sync_prof {
            let mut line = format!("[vision-sync] n {n} x{count}:");
            for w in marks.windows(2) {
                line.push_str(&format!(" {} {:.1}", w[1].0, w[1].1 - w[0].1));
            }
            eprintln!("{line} ms");
        }
        if dbg_t {
            eprintln!(
                "[vision-steps] n {n}: lock {t_lock:.1} ws {t_ws:.1} upload {t_up:.1} rope {t_rope:.1} layers {t_layers:.1} out_alloc {t_out:.1} total {:.1} ms (cumulative)",
                t_all.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok((out, deep_out))
    }

    /// DeepStack merger `j` over the residual stream `x` (`[tokens * 4, hidden]`, merge-group
    /// ordered, so `[tokens, 4 * hidden]`): `norm` and `mid` are scratch.
    fn deep_merge(
        &self,
        b: &B,
        j: usize,
        x: &B::Buffer,
        norm: &mut B::Buffer,
        mid: &mut B::Buffer,
        tokens: usize,
    ) -> Result<B::Buffer> {
        let d = &self.deep[j];
        let merged = 4 * self.cfg.hidden;
        b.layer_norm(x, &self.params[d.norm.0], &self.params[d.norm.1], norm, tokens, merged, 1e-6)?;
        self.linear_bias(b, norm, &d.fc1, mid, tokens)?;
        b.gelu(mid, tokens * d.fc1.0.rows, GeluKind::Erf)?;
        let mut out = b.alloc(tokens * d.fc2.0.rows)?;
        self.linear_bias(b, mid, &d.fc2, &mut out, tokens)?;
        Ok(out)
    }
}
