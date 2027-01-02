//! Binds `text/...` logical parameters from a `.vi` / `.ninfer` artifact onto a backend.
//!
//! Large matrices stay in their stored encoding: each parent object is uploaded once and logical
//! parameters become row views into it. Small parameters (norms, GDN controls, convolution) are
//! decoded to f32 on the host.

use std::collections::HashMap;

use serde_json::Value;
use velox_core::backend::{ActPolicy, Backend, WeightView};
use velox_core::format::{decode_rows, WeightFormat};
use velox_core::{Error, Result};
use velox_weights::{Artifact, ObjectKind};

use super::config::{FfnConfig, LayerKind, MoeConfig, TextConfig};
use crate::experts::ExpertRecords;
use velox_core::ExpertMatrix;

mod qwen4_load;

/// A row view into an uploaded parent object.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WDesc {
    pub parent: usize,
    pub format: WeightFormat,
    pub n: usize,
    pub k: usize,
    pub row_begin: usize,
    pub rows: usize,
    /// Activation rounding the artifact permits for this projection.
    pub act: ActPolicy,
}

/// A projection's output rows as runs of adjacent rows of one parent each, in output order.
/// Artifacts usually store a projection as one run; mixed-precision ones need several (the IQ3_XXS
/// Qwen3.8-27B artifact keeps GDN q|k in a Q4 parent and v|z in a Q5 parent).
#[derive(Clone, Debug, PartialEq)]
pub struct Runs(pub Vec<WDesc>);

impl Runs {
    pub fn rows(&self) -> usize {
        self.0.iter().map(|d| d.rows).sum()
    }

    /// The projection as one view, when it is a single run.
    pub fn single(&self) -> Option<&WDesc> {
        match self.0.as_slice() {
            [d] => Some(d),
            _ => None,
        }
    }
}

pub enum Mixer {
    Gdn {
        /// q | k | v projection rows.
        qkv: Runs,
        z: WDesc,
        /// qkv and z as one view when they are adjacent in one parent (one GEMM, then a split).
        qkvz: Option<WDesc>,
        /// a | b projection rows.
        ab: Runs,
        out: WDesc,
        conv: usize,
        a_log: usize,
        dt_bias: usize,
        norm: usize,
    },
    Attention {
        query: WDesc,
        gate: WDesc,
        key: WDesc,
        value: WDesc,
        /// query, gate, key and value as one view when they tile one parent row range.
        fused: Option<WDesc>,
        output: WDesc,
        q_norm: usize,
        k_norm: usize,
        /// Qwen4's QSA indexer (its projections are rows of `fused` when that is set).
        qsa: Option<QsaWeights>,
    },
}

/// QSA indexer weights of a Qwen4 attention layer (docs/qwen4.md#qsa-attention).
pub struct QsaWeights {
    /// `[dim, hidden]`: the raw index key of each position.
    pub index_key: WDesc,
    /// `[heads * dim, hidden]`.
    pub index_query: WDesc,
    /// `[dim]` each, `1 + w` folded in.
    pub index_key_norm: usize,
    pub index_query_norm: usize,
}

/// One hyper-connection mixer (docs/qwen4.md#residual-streams-hyper-connections):
/// `xn = rmsnorm_per_stream(R) * norm`, `mixed = mean_s xn[s] * sigmoid(up silu(down xn))`,
/// `inj = 2 sigmoid(inject xn)` for the write-back.
pub struct HcWeights {
    /// `[streams * hidden]`, `1 + w` folded in.
    pub norm: usize,
    /// `[rank, streams * hidden]` with the `1 / streams` scale folded in.
    pub down: WDesc,
    /// `[streams * hidden, rank]`.
    pub up: WDesc,
    /// `[streams, streams * hidden]` with `1 / streams` folded in; `None` for the final mixer.
    pub inject: Option<WDesc>,
}

/// The PLE block of a Qwen4 layer (docs/qwen4.md#ple): projections of the looked-up embedding,
/// three norms (`1 + w` folded in) and the dilated convolution (`[width, streams * hidden]`).
pub struct PleWeights {
    /// `[streams * hidden, embed]`.
    pub key: WDesc,
    /// `[hidden, embed]`.
    pub value: WDesc,
    /// key and value as one view when adjacent in one parent.
    pub key_value: Option<WDesc>,
    pub norm_key: usize,
    pub norm_query: usize,
    pub norm_conv: usize,
    pub conv: usize,
}

/// The PLE table (`nf4_g16_e4m3fn` / `row_paged_g16_4k_v1` shards) in system RAM the device reads
/// directly, with each shard's decode table and the hash controls (see `Backend::ple_embed`).
pub struct PleTable<B: Backend> {
    /// Set when `table` is a page cache over the table in the artifact's files rather than the
    /// whole table (see `ple_tier`). Dropped before `table`, which its readers write.
    pub tier: Option<super::ple_tier::PleTier>,
    pub table: B::Buffer,
    /// `[shards, 127, 16]` exact bf16 values as f32.
    pub lut: B::Buffer,
    /// `[m0, m1, m2, vocab[heads], offset[heads]]` as u64 (u32 pairs in f32 slots).
    pub ctl: B::Buffer,
    /// Bytes between shard starts in `table`.
    pub shard_stride: usize,
    pub rows_per_page: usize,
    pub row_bytes: usize,
}

impl<B: Backend> PleTable<B> {
    /// `(page_map_bytes, cache_pages)` of `ple_embed`'s shape: zeros for the whole table.
    pub fn paging(&self) -> (usize, usize) {
        self.tier
            .as_ref()
            .map_or((0, 0), |t| (t.page_map_bytes, t.cache_pages))
    }
}

/// Qwen4's per-layer additions: the mixers around the mixer and the FFN, and the PLE block.
pub struct LayerHc {
    pub attn: HcWeights,
    pub ffn: HcWeights,
    pub ple: Option<PleWeights>,
}

/// A SwiGLU FFN `down(silu(gate(h)) * up(h))`: the Dense block FFN, or a MoE block's shared expert.
pub struct DenseFfn {
    pub gate: WDesc,
    pub up: WDesc,
    pub down: WDesc,
    /// gate and up as one view when adjacent in one parent.
    pub gate_up: Option<WDesc>,
    /// The same FFN in another encoding for prefill widths (`<name>@prefill` bindings, written by
    /// `velox compose`): e.g. NVFP4 for FP4 tensor-core prefill next to IQ3_XXS for
    /// bandwidth-bound decode. Used above `FUSE_MAX_TOKENS` tokens.
    pub prefill: Option<Box<DenseFfn>>,
}

/// A sparse MoE FFN (`Qwen3_5MoeForCausalLM`):
///
/// ```text
/// p = softmax(router(h)); (w, ids) = top_k(p); w /= sum(w)
/// y = sum_j w_j * down[ids_j](silu(gate[ids_j](h)) * up[ids_j](h)) + sigmoid(shared_score(h)) * shared(h)
/// ```
///
/// Routed experts are `[gate | up | down]` records in system RAM ([`TextWeights::experts`]), read
/// by the device directly or from the slots of an [`crate::experts::ExpertCache`].
pub struct MoeFfn {
    /// `[experts, hidden]` router logits.
    pub router: WDesc,
    /// `[1, hidden]` shared-expert gate logit.
    pub shared_score: WDesc,
    /// router and shared score as one view when adjacent in one parent (one GEMM).
    pub router_score: Option<WDesc>,
    /// Index of this layer's routed experts in [`TextWeights::experts`] (gate and up
    /// `[intermediate, hidden]`, down `[hidden, intermediate]`).
    pub experts: usize,
    pub shared: DenseFfn,
}

// One per layer, built once at load: the variant size difference costs nothing.
#[allow(clippy::large_enum_variant)]
pub enum Ffn {
    Dense(DenseFfn),
    Moe(MoeFfn),
}

pub struct Layer {
    /// Qwen3.5 norms (`1 + w`); Qwen4 layers have none and point at their HC norms instead.
    pub input_norm: usize,
    pub post_norm: usize,
    pub mixer: Mixer,
    pub ffn: Ffn,
    /// Qwen4 hyper-connections and PLE.
    pub hc: Option<LayerHc>,
}

pub struct TextWeights<B: Backend> {
    parents: Vec<B::Buffer>,
    params: Vec<B::Buffer>,
    /// Routed experts of every MoE layer (and the MTP layer's), in load order.
    pub experts: Vec<ExpertRecords<B>>,
    pub embed: WDesc,
    pub head: WDesc,
    pub final_norm: usize,
    pub layers: Vec<Layer>,
    /// The MTP predictor (`mtp/`), when the artifact has one.
    pub mtp: Option<MtpWeights>,
    /// The draft vocabulary head (`proposal/`): a row subset of the output head for drafting.
    pub proposal: Option<Proposal>,
    /// Qwen4: the final hyper-connection mixer (in place of `final_norm`) and the PLE table.
    pub final_hc: Option<HcWeights>,
    pub ple_table: Option<PleTable<B>>,
    /// Bytes uploaded for weights (parents + decoded params).
    pub bytes: u64,
    /// Bytes placed in system RAM (see [`TextWeights::load_opts`]).
    pub host_bytes: u64,
}

impl<B: Backend> TextWeights<B> {
    pub fn view(&self, d: &WDesc) -> WeightView<'_, B::Buffer> {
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

    pub fn param(&self, i: usize) -> &B::Buffer {
        &self.params[i]
    }

    /// Uploads every `text/` parameter the model uses, and the MTP predictor when the artifact has
    /// one. `progress` receives a short line per layer.
    pub fn load(
        b: &B,
        art: &Artifact,
        cfg: &TextConfig,
        progress: impl FnMut(&str),
    ) -> Result<Self> {
        Self::load_with(b, art, cfg, true, progress)
    }

    /// [`Self::load`], loading the MTP predictor only when `mtp` is set.
    pub fn load_with(
        b: &B,
        art: &Artifact,
        cfg: &TextConfig,
        mtp: bool,
        progress: impl FnMut(&str),
    ) -> Result<Self> {
        Self::load_opts(b, art, cfg, mtp, &[], progress)
    }

    /// [`Self::load_with`], keeping the matrices named in `host` (e.g. `text/token_embedding`,
    /// which is only gathered a few rows at a time) in system RAM the device reads directly
    /// ([`Backend::alloc_host`]) instead of device memory.
    pub fn load_opts(
        b: &B,
        art: &Artifact,
        cfg: &TextConfig,
        mtp: bool,
        host: &[String],
        mut progress: impl FnMut(&str),
    ) -> Result<Self> {
        if cfg.qwen4.is_some() {
            // Routed experts live in device memory when they fit with 8 GiB to spare (the dense
            // weights, KV pools and workspaces): ninfer's NVFP4 experts (~17 GB) on a 32 GB card, a
            // 3-bit GGUF import's (~14 GB) on a 24 GB one. Otherwise they stay in system RAM and the
            // most selected ones are copied into device slots (the expert cache,
            // docs/qwen4_exp.md#expert-offload). VELOX_QWEN4_EXPERTS=device or host overrides.
            let experts = expert_bytes(art);
            let on_device = match std::env::var("VELOX_QWEN4_EXPERTS").as_deref() {
                Ok("device") => true,
                Ok("host") => false,
                _ => b
                    .mem_info()
                    .map_or(true, |(_, total)| experts + (8 << 30) <= total as u64),
            };
            eprintln!(
                "qwen4: routed experts ({:.2} GB) in {} memory",
                experts as f64 / 1e9,
                if on_device { "device" } else { "system" }
            );
            return qwen4_load::load(b, art, cfg, mtp, host, on_device, progress);
        }
        let mut l = Loader::new(b, art);
        l.host = host.to_vec();
        let embed = l.matrix("text/token_embedding")?;
        let head = l.matrix("text/output_head")?;
        let final_norm = l.param("text/final_norm", cfg.hidden)?;
        if embed.k != cfg.hidden || head.k != cfg.hidden || head.rows != cfg.vocab {
            return Err(Error::Config(
                "embedding/head shapes do not match the config".into(),
            ));
        }
        let mut layers = Vec::with_capacity(cfg.layers.len());
        for (i, kind) in cfg.layers.iter().enumerate() {
            let layer = load_layer(&mut l, cfg, &format!("text/layers/{i}"), *kind)?;
            layers.push(layer);
            progress(&format!(
                "layer {}/{} ({:.1} GB)",
                i + 1,
                cfg.layers.len(),
                l.bytes as f64 / 1e9
            ));
        }
        let mtp = if mtp { load_mtp(&mut l, cfg)? } else { None };
        let proposal = load_proposal(&mut l, art, cfg)?;
        Ok(TextWeights {
            parents: l.parents,
            params: l.params,
            experts: l.experts,
            embed,
            head,
            final_norm,
            layers,
            mtp,
            proposal,
            final_hc: None,
            ple_table: None,
            bytes: l.bytes,
            host_bytes: l.host_bytes,
        })
    }
}

/// The decoder layer of kind `kind` bound under `prefix` (`{prefix}/input_norm`, its mixer and
/// its FFN).
pub(crate) fn load_layer<B: Backend>(
    l: &mut Loader<'_, B>,
    cfg: &TextConfig,
    prefix: &str,
    kind: LayerKind,
) -> Result<Layer> {
    let p = |s: &str| format!("{prefix}/{s}");
    let input_norm = l.param(&p("input_norm"), cfg.hidden)?;
    let mixer = match kind {
        LayerKind::Gdn => {
            let qkv = l.runs_of(&[&p("gdn/query"), &p("gdn/key"), &p("gdn/value")])?;
            let ab = l.runs_of(&[&p("gdn/a_projection"), &p("gdn/b_projection")])?;
            let z = l.matrix(&p("gdn/z"))?;
            let out = l.matrix(&p("gdn/output"))?;
            expect(&p("gdn qkv"), qkv.rows(), cfg.gdn_qkv())?;
            expect(&p("gdn ab"), ab.rows(), 2 * cfg.gdn_v_heads)?;
            expect(&p("gdn z"), z.rows, cfg.gdn_v())?;
            let qkvz = qkv.single().and_then(|q| fuse(&[q, &z]));
            Mixer::Gdn {
                qkv,
                z,
                qkvz,
                ab,
                out,
                conv: l.param(&p("gdn/convolution"), cfg.conv_width * cfg.gdn_qkv())?,
                a_log: l.param(&p("gdn/a_log"), cfg.gdn_v_heads)?,
                dt_bias: l.param(&p("gdn/dt_bias"), cfg.gdn_v_heads)?,
                norm: l.param(&p("gdn/norm"), cfg.gdn_v_dim)?,
            }
        }
        LayerKind::FullAttention => load_attention(l, cfg, &p)?,
    };
    finish_layer(l, cfg, &p, input_norm, mixer)
}

fn expect(what: &str, got: usize, want: usize) -> Result<()> {
    if got != want {
        return Err(Error::Config(format!(
            "{what}: {got} rows, config implies {want}"
        )));
    }
    Ok(())
}

pub(crate) struct Loader<'a, B: Backend> {
    b: &'a B,
    pub(crate) art: &'a Artifact,
    parents: Vec<B::Buffer>,
    index: HashMap<String, (usize, WeightFormat, usize, usize)>,
    /// Activation policy per logical parameter, from the artifact's `uses`.
    policies: HashMap<String, ActPolicy>,
    params: Vec<B::Buffer>,
    experts: Vec<ExpertRecords<B>>,
    bytes: u64,
    /// Matrices placed in system RAM (by binding name); `bytes` counts device bytes only.
    pub(crate) host: Vec<String>,
    pub(crate) host_bytes: u64,
}

fn werr(e: velox_weights::Error) -> Error {
    Error::Config(e.to_string())
}

/// Bytes of the objects behind the routed-expert bindings (`.../moe/experts/...`),
/// each object once.
fn expert_bytes(art: &Artifact) -> u64 {
    let mut ids = std::collections::BTreeSet::new();
    for (name, b) in art.directory["bindings"].as_object().into_iter().flatten() {
        if !name.contains("/moe/experts/") {
            continue;
        }
        ids.extend(b["object"].as_str().map(str::to_string));
        for p in b["parts"].as_array().into_iter().flatten() {
            ids.extend(p["object"].as_str().map(str::to_string));
        }
    }
    ids.iter().filter_map(|id| art.object(id)).map(|o| o.bytes).sum()
}

/// Activation policy per parameter from the artifact's `uses` (`activation_policy` plus the
/// `activation_input_divisor` auxiliary). A parameter with several uses gets the strictest; anything
/// unreadable falls back to `A16Only`, which is always correct.
fn read_policies(art: &Artifact) -> HashMap<String, ActPolicy> {
    let mut out: HashMap<String, ActPolicy> = HashMap::new();
    let uses = art.directory["uses"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    for u in uses {
        let Some(param) = u["parameter"].as_str() else {
            continue;
        };
        let divisor = u["auxiliaries"]["activation_input_divisor"]["object"]
            .as_str()
            .and_then(|id| art.read_object(id).ok())
            .and_then(|b| Some(f32::from_le_bytes(b.get(..4)?.try_into().ok()?)))
            .filter(|d| d.is_finite() && *d > 0.0);
        let p = match (u["activation_policy"].as_str(), divisor) {
            (Some("AllowA4"), Some(divisor)) => ActPolicy::AllowA4 { divisor },
            (Some("AllowA4" | "AllowA8"), _) => ActPolicy::AllowA8,
            _ => ActPolicy::A16Only,
        };
        out.entry(param.to_string())
            .and_modify(|q| *q = q.meet(p))
            .or_insert(p);
    }
    out
}

impl<'a, B: Backend> Loader<'a, B> {
    /// (object id, element range) of a binding with one part or a whole object.
    pub(crate) fn binding(&self, name: &str) -> Result<(String, Option<(u64, u64)>)> {
        let b = self.art.directory["bindings"]
            .get(name)
            .ok_or_else(|| Error::Config(format!("artifact has no binding '{name}'")))?;
        if let Some(id) = b.get("object").and_then(Value::as_str) {
            return Ok((id.to_string(), None));
        }
        let parts = b["parts"]
            .as_array()
            .ok_or_else(|| Error::Config(format!("binding '{name}' has no parts")))?;
        // Consecutive parts of one parent merge into one range.
        let mut id = String::new();
        let mut range: Option<(u64, u64)> = None;
        for p in parts {
            let pid = p["object"].as_str().unwrap_or_default();
            let (a, e) = (
                p["range"][0].as_u64().unwrap_or(0),
                p["range"][1].as_u64().unwrap_or(0),
            );
            match range {
                None => {
                    id = pid.to_string();
                    range = Some((a, e));
                }
                Some((ra, re)) if pid == id && a == re => range = Some((ra, e)),
                _ => {
                    return Err(Error::Unsupported(format!(
                        "binding '{name}' gathers non-contiguous parts"
                    )))
                }
            }
        }
        Ok((id, range))
    }

    /// Uploads parent `id` once (to system RAM when `host`); returns (slot, format, n, k).
    fn parent(&mut self, id: &str, host: bool) -> Result<(usize, WeightFormat, usize, usize)> {
        if let Some(&p) = self.index.get(id) {
            return Ok(p);
        }
        let obj = self
            .art
            .object(id)
            .ok_or_else(|| Error::Config(format!("missing object {id}")))?;
        let (fmt, n, k) = match &obj.kind {
            ObjectKind::Tensor {
                shape,
                format,
                layout,
            } if shape.len() == 2 => (
                WeightFormat::from_names(format, layout)?,
                shape[0] as usize,
                shape[1] as usize,
            ),
            other => {
                return Err(Error::Config(format!(
                    "object {id} is not a matrix: {other:?}"
                )))
            }
        };
        let bytes = self.art.read_object(id).map_err(werr)?;
        if bytes.len() != fmt.payload_bytes(n, k) {
            return Err(Error::Config(format!(
                "object {id}: {} bytes, layout implies {}",
                bytes.len(),
                fmt.payload_bytes(n, k)
            )));
        }
        if host {
            self.host_bytes += bytes.len() as u64;
            self.parents.push(self.b.upload_bytes_host(&bytes)?);
        } else {
            self.bytes += bytes.len() as u64;
            self.parents.push(self.b.upload_bytes(&bytes)?);
        }
        let entry = (self.parents.len() - 1, fmt, n, k);
        self.index.insert(id.to_string(), entry);
        Ok(entry)
    }

    /// A layer's routed experts (`moe/experts/{e}/{gate,up,down}` under `p`) as `[gate | up |
    /// down]` records in system RAM, read from the artifact straight into place (they are never
    /// device parents), or in device memory when `device` (every expert resident: no cache).
    /// Returns the records' index in [`TextWeights::experts`].
    pub(crate) fn expert_records(
        &mut self,
        p: &dyn Fn(&str) -> String,
        m: &MoeConfig,
        hidden: usize,
        device: bool,
    ) -> Result<usize> {
        // (payload offset, bytes) of every expert's matrix, and the role's format.
        let role = |name: &str,
                    rows: usize,
                    k: usize|
         -> Result<(WeightFormat, Vec<(u64, usize)>)> {
            let mut format = None;
            let mut spans = Vec::with_capacity(m.experts);
            for e in 0..m.experts {
                let b = p(&format!("moe/experts/{e}/{name}"));
                let (id, range) = self.binding(&b)?;
                let obj = self
                    .art
                    .object(&id)
                    .ok_or_else(|| Error::Config(format!("missing object {id}")))?;
                let (fmt, n, kk) = match &obj.kind {
                    ObjectKind::Tensor {
                        shape,
                        format,
                        layout,
                    } if shape.len() == 2 => (
                        WeightFormat::from_names(format, layout)?,
                        shape[0] as usize,
                        shape[1] as usize,
                    ),
                    other => return Err(Error::Config(format!("{b}: not a matrix: {other:?}"))),
                };
                // Whole objects, or row ranges of formats whose rows are contiguous bytes.
                let (row0, nrows) = match range {
                    None => (0, n),
                    Some((a, z)) => ((a / kk as u64) as usize, ((z - a) / kk as u64) as usize),
                };
                let span = if (row0, nrows) == (0, n) {
                    (obj.offset, fmt.payload_bytes(n, kk))
                } else {
                    let row = match fmt {
                        WeightFormat::Bf16 => 2 * kk,
                        WeightFormat::F32 => 4 * kk,
                        WeightFormat::Ggml(t) => t.row_bytes(kk),
                        _ => {
                            return Err(Error::Unsupported(format!(
                                "{b}: a row range of a {} parent (expert records need whole                                  objects)",
                                fmt.name()
                            )))
                        }
                    };
                    (obj.offset + (row0 * row) as u64, nrows * row)
                };
                if (nrows, kk) != (rows, k) || *format.get_or_insert(fmt) != fmt {
                    return Err(Error::Config(format!(
                        "{b}: [{nrows}, {kk}] {}, expected [{rows}, {k}] like expert 0",
                        fmt.name()
                    )));
                }
                fmt.check_shape(rows, k)?;
                spans.push(span);
            }
            Ok((format.expect("at least one expert"), spans))
        };
        let (wi, h) = (m.intermediate, hidden);
        let gate = role("gate", wi, h)?;
        let up = role("up", wi, h)?;
        let down = role("down", h, wi)?;
        // Each matrix starts 256-aligned in its record (kernels read scales and divisors with
        // wide loads), and so does each record in its bank.
        let al = |x: usize| x.div_ceil(256) * 256;
        let offsets = [0, al(gate.1[0].1), al(gate.1[0].1) + al(up.1[0].1)];
        let record_bytes = al(offsets[2] + down.1[0].1);
        let e = m.experts;
        let art = self.art;
        let fill = |bytes: &mut [u8]| -> Result<()> {
            for x in 0..e {
                let rec = &mut bytes[x * record_bytes..(x + 1) * record_bytes];
                for (r, &off) in [&gate, &up, &down].into_iter().zip(&offsets) {
                    let (at, n) = r.1[x];
                    art.read_range(at, &mut rec[off..off + n]).map_err(werr)?;
                }
            }
            Ok(())
        };
        let records = if device {
            let mut v = vec![0u8; e * record_bytes];
            fill(&mut v)?;
            self.bytes += v.len() as u64;
            self.b.upload_bytes(&v)?
        } else {
            let mut records = self.b.alloc_host((e * record_bytes).div_ceil(4))?;
            match self.b.host_bytes_mut(&mut records) {
                Some(bytes) => fill(bytes)?,
                // A backend without directly readable host memory (the CPU oracle).
                None => {
                    let mut v = vec![0u8; e * record_bytes];
                    fill(&mut v)?;
                    records = self.b.upload_bytes_host(&v)?;
                }
            }
            self.host_bytes += (e * record_bytes) as u64;
            records
        };
        let mat = |format, offset, rows, k| ExpertMatrix {
            format,
            offset,
            rows,
            k,
        };
        self.experts.push(ExpertRecords {
            records,
            held: e,
            record_bytes,
            gate: mat(gate.0, 0, wi, h),
            up: mat(up.0, offsets[1], wi, h),
            down: mat(down.0, offsets[2], h, wi),
            on_device: device,
            act: ActPolicy::AllowA8,
            down_act: ActPolicy::AllowA8,
        });
        Ok(self.experts.len() - 1)
    }

    pub(crate) fn matrix(&mut self, name: &str) -> Result<WDesc> {
        let (id, range) = self.binding(name)?;
        let host = self.host.iter().any(|h| h == name);
        let (parent, format, n, k) = self.parent(&id, host)?;
        let (row_begin, rows) = match range {
            None => (0, n),
            Some((a, e)) => {
                let k64 = k as u64;
                if a % k64 != 0 || e % k64 != 0 {
                    return Err(Error::Unsupported(format!(
                        "binding '{name}' range [{a},{e}) is not whole rows of {id}"
                    )));
                }
                ((a / k64) as usize, ((e - a) / k64) as usize)
            }
        };
        Ok(WDesc {
            parent,
            format,
            n,
            k,
            row_begin,
            rows,
            act: self.policy(name),
        })
    }

    /// Concatenation of row views that are adjacent in one parent, as one view.
    pub(crate) fn rows_of(&mut self, names: &[&str]) -> Result<WDesc> {
        let mut acc: Option<WDesc> = None;
        for name in names {
            let d = self.matrix(name)?;
            acc = Some(match acc {
                None => d,
                Some(a) if a.parent == d.parent && a.row_begin + a.rows == d.row_begin => WDesc {
                    rows: a.rows + d.rows,
                    act: a.act.meet(d.act),
                    ..a
                },
                Some(_) => {
                    return Err(Error::Unsupported(format!(
                        "{names:?} are not adjacent rows of one parent"
                    )))
                }
            });
        }
        acc.ok_or_else(|| Error::Config("empty row list".into()))
    }

    /// The named row views of a direct row-major format (bf16 / f32) in separate parents, copied
    /// into one new device parent so the projection is a single view (e.g. GDN a and b, stored
    /// as two small objects). `None` when any view is in another format, on the host list, or
    /// the views already form one run. The source objects are not uploaded.
    fn direct_concat(&mut self, names: &[&str]) -> Result<Option<WDesc>> {
        let mut parts = Vec::with_capacity(names.len());
        for name in names {
            let (id, range) = self.binding(name)?;
            if self.index.contains_key(&id) || self.host.iter().any(|h| h == name) {
                return Ok(None);
            }
            let Some(ObjectKind::Tensor {
                shape,
                format,
                layout,
            }) = self.art.object(&id).map(|o| &o.kind)
            else {
                return Ok(None);
            };
            let fmt = WeightFormat::from_names(format, layout)?;
            if shape.len() != 2 || !matches!(fmt, WeightFormat::Bf16 | WeightFormat::F32) {
                return Ok(None);
            }
            let (n, k) = (shape[0] as usize, shape[1] as usize);
            let (r0, rows) = match range {
                None => (0, n),
                Some((a, e)) if a % k as u64 == 0 && e % k as u64 == 0 => {
                    ((a / k as u64) as usize, ((e - a) / k as u64) as usize)
                }
                Some(_) => return Ok(None),
            };
            parts.push((name, id, fmt, k, r0, rows));
        }
        let (fmt, k) = (parts[0].2, parts[0].3);
        if parts.len() < 2
            || parts.iter().any(|p| p.2 != fmt || p.3 != k)
            || parts.windows(2).all(|w| w[0].1 == w[1].1)
        {
            return Ok(None);
        }
        let row_bytes = fmt.payload_bytes(1, k);
        let mut bytes = Vec::new();
        for (_, id, _, _, r0, rows) in &parts {
            let obj = self.art.read_object(id).map_err(werr)?;
            bytes.extend_from_slice(&obj[r0 * row_bytes..(r0 + rows) * row_bytes]);
        }
        let n: usize = parts.iter().map(|p| p.5).sum();
        self.bytes += bytes.len() as u64;
        self.parents.push(self.b.upload_bytes(&bytes)?);
        let act = parts
            .iter()
            .map(|p| self.policy(p.0))
            .reduce(ActPolicy::meet)
            .unwrap_or(ActPolicy::A16Only);
        Ok(Some(WDesc {
            parent: self.parents.len() - 1,
            format: fmt,
            n,
            k,
            row_begin: 0,
            rows: n,
            act,
        }))
    }

    /// The named row views in order, merging each into the previous run when adjacent in one
    /// parent. Direct-format views in separate parents are copied into one parent instead.
    pub(crate) fn runs_of(&mut self, names: &[&str]) -> Result<Runs> {
        if let Some(d) = self.direct_concat(names)? {
            return Ok(Runs(vec![d]));
        }
        let mut runs: Vec<WDesc> = Vec::new();
        for name in names {
            let d = self.matrix(name)?;
            match runs.last_mut() {
                Some(a) if a.parent == d.parent && a.row_begin + a.rows == d.row_begin => {
                    a.rows += d.rows;
                    a.act = a.act.meet(d.act);
                }
                _ => runs.push(d),
            }
        }
        if runs.is_empty() {
            return Err(Error::Config("empty row list".into()));
        }
        Ok(Runs(runs))
    }

    /// Decodes a small direct-format parameter to f32 and uploads it.
    /// Decodes a small direct-format parameter to f32 on the host.
    pub(crate) fn host_param(&mut self, name: &str, elements: usize) -> Result<Vec<f32>> {
        let (id, range) = self.binding(name)?;
        let obj = self
            .art
            .object(&id)
            .ok_or_else(|| Error::Config(format!("missing object {id}")))?;
        let (fmt, total) = match &obj.kind {
            ObjectKind::Tensor {
                shape,
                format,
                layout,
            } => (
                WeightFormat::from_names(format, layout)?,
                shape.iter().product::<u64>() as usize,
            ),
            _ => return Err(Error::Config(format!("{name} is not a tensor"))),
        };
        if !matches!(fmt, WeightFormat::F32 | WeightFormat::Bf16) {
            return Err(Error::Unsupported(format!(
                "{name}: small parameter in {}",
                fmt.name()
            )));
        }
        let bytes = self.art.read_object(&id).map_err(werr)?;
        let all = decode_rows(fmt, &bytes, 1, total, 0, 1)?;
        let values = match range {
            None => all,
            Some((a, e)) => all[a as usize..e as usize].to_vec(),
        };
        if values.len() != elements {
            return Err(Error::Config(format!(
                "{name}: {} elements, config implies {elements}",
                values.len()
            )));
        }
        Ok(values)
    }

    /// Decodes a small parameter and uploads it as f32; returns its slot.
    pub(crate) fn param(&mut self, name: &str, elements: usize) -> Result<usize> {
        let values = self.host_param(name, elements)?;
        self.bytes += 4 * values.len() as u64;
        self.params.push(self.b.upload(&values)?);
        Ok(self.params.len() - 1)
    }

    pub(crate) fn new(b: &'a B, art: &'a Artifact) -> Self {
        Loader {
            b,
            art,
            parents: Vec::new(),
            index: HashMap::new(),
            policies: read_policies(art),
            params: Vec::new(),
            experts: Vec::new(),
            bytes: 0,
            host: Vec::new(),
            host_bytes: 0,
        }
    }

    /// The activation policy of `name`: the meet over its uses; `A16Only` when it has none.
    fn policy(&self, name: &str) -> ActPolicy {
        self.policies.get(name).copied().unwrap_or_default()
    }

    /// `name`'s matrix as `fp8_e4m3fn_row_bf16` (each row at the full E4M3 range), whatever the
    /// artifact stores: the parent decoded on the host and re-encoded, uploaded as a parent of its
    /// own, shared by every view of it (q, k and v of one stacked matrix, say). The activations
    /// may round to FP8 (`AllowA8`), as fused kernels on FP8 weights take them.
    pub(crate) fn matrix_fp8(&mut self, name: &str) -> Result<WDesc> {
        let (id, range) = self.binding(name)?;
        let key = format!("{id}#fp8");
        let (parent, _, n, k) = match self.index.get(&key) {
            Some(&e) => e,
            None => {
                let obj = self
                    .art
                    .object(&id)
                    .ok_or_else(|| Error::Config(format!("missing object {id}")))?;
                let (fmt, n, k) = match &obj.kind {
                    ObjectKind::Tensor { shape, format, layout } if shape.len() == 2 => (
                        WeightFormat::from_names(format, layout)?,
                        shape[0] as usize,
                        shape[1] as usize,
                    ),
                    other => return Err(Error::Config(format!("object {id} is not a matrix: {other:?}"))),
                };
                let bytes = self.art.read_object(&id).map_err(werr)?;
                let x = decode_rows(fmt, &bytes, n, k, 0, n)?;
                let enc = super::hf::encode_fp8_rows(&x, n, k);
                self.bytes += enc.len() as u64;
                self.parents.push(self.b.upload_bytes(&enc)?);
                let e = (self.parents.len() - 1, WeightFormat::Fp8RowBf16, n, k);
                self.index.insert(key, e);
                e
            }
        };
        let (row_begin, rows) = match range {
            None => (0, n),
            Some((a, e)) => ((a / k as u64) as usize, ((e - a) / k as u64) as usize),
        };
        Ok(WDesc {
            parent,
            format: WeightFormat::Fp8RowBf16,
            n,
            k,
            row_begin,
            rows,
            act: ActPolicy::AllowA8,
        })
    }

    /// (parent buffers, parameter buffers, uploaded bytes).
    pub(crate) fn finish(self) -> (Vec<B::Buffer>, Vec<B::Buffer>, u64) {
        (self.parents, self.params, self.bytes)
    }
}

/// MTP predictor weights (`Qwen3_5MTP`, or `Qwen3_5MoeMTP` whose block FFN is MoE like the
/// target's): stem norms and input projection, one attention block with the target's geometry,
/// and a final norm. Embedding and output head are the target's.
pub struct MtpWeights {
    pub input_projection: WDesc,
    pub embedding_norm: usize,
    pub hidden_norm: usize,
    pub final_norm: usize,
    pub layer: Layer,
    /// Qwen4 (`Qwen4MoeMTP`): the stem is `fc_embedding(norm(e)) + fc_hidden(norm(R))` over the
    /// 4-stream residual (`input_projection` is `fc_hidden`), and a final mixer collapses it.
    pub qwen4: Option<MtpQwen4>,
}

/// Qwen4's MTP additions (see [`MtpWeights::qwen4`]).
pub struct MtpQwen4 {
    /// `[hidden, hidden]`.
    pub fc_embedding: WDesc,
    pub final_hc: HcWeights,
}

/// Draft vocabulary head: `head` rows are the tokens `token_ids` (a subset of the vocabulary).
pub struct Proposal {
    pub head: WDesc,
    pub token_ids: Vec<u32>,
}

fn load_attention<B: Backend>(
    l: &mut Loader<'_, B>,
    cfg: &TextConfig,
    p: &dyn Fn(&str) -> String,
) -> Result<Mixer> {
    let (query, gate) = (
        l.matrix(&p("attention/query"))?,
        l.matrix(&p("attention/gate"))?,
    );
    let (key, value) = (
        l.matrix(&p("attention/key"))?,
        l.matrix(&p("attention/value"))?,
    );
    expect(&p("attention query"), query.rows, cfg.q_dim())?;
    expect(&p("attention gate"), gate.rows, cfg.q_dim())?;
    expect(&p("attention key"), key.rows, cfg.kv_dim())?;
    expect(&p("attention value"), value.rows, cfg.kv_dim())?;
    let fused = fuse(&[&query, &gate, &key, &value]);
    Ok(Mixer::Attention {
        query,
        gate,
        key,
        value,
        fused,
        output: l.matrix(&p("attention/output"))?,
        q_norm: l.param(&p("attention/query_norm"), cfg.head_dim)?,
        k_norm: l.param(&p("attention/key_norm"), cfg.head_dim)?,
        qsa: None,
    })
}

fn finish_layer<B: Backend>(
    l: &mut Loader<'_, B>,
    cfg: &TextConfig,
    p: &dyn Fn(&str) -> String,
    input_norm: usize,
    mixer: Mixer,
) -> Result<Layer> {
    let post_norm = l.param(&p("post_attention_norm"), cfg.hidden)?;
    let ffn = match &cfg.ffn {
        FfnConfig::Dense { intermediate } => Ffn::Dense(load_swiglu(
            l,
            cfg,
            &|s| p(&format!("mlp/{s}")),
            *intermediate,
        )?),
        FfnConfig::Moe(m) => Ffn::Moe(load_moe(l, cfg, p, m)?),
    };
    Ok(Layer {
        input_norm,
        post_norm,
        mixer,
        ffn,
        hc: None,
    })
}

/// `{gate, up, down}` of a SwiGLU with the given intermediate width.
fn load_swiglu<B: Backend>(
    l: &mut Loader<'_, B>,
    cfg: &TextConfig,
    p: &dyn Fn(&str) -> String,
    intermediate: usize,
) -> Result<DenseFfn> {
    let (gate, up, down) = (
        l.matrix(&p("gate"))?,
        l.matrix(&p("up"))?,
        l.matrix(&p("down"))?,
    );
    expect(&p("gate"), gate.rows, intermediate)?;
    expect(&p("up"), up.rows, intermediate)?;
    expect(&p("down"), down.rows, cfg.hidden)?;
    // gate and up may have a prefill encoding; down too, else it serves both.
    let prefill = if has_binding(l.art, &p("gate@prefill")) {
        let (g, u) = (l.matrix(&p("gate@prefill"))?, l.matrix(&p("up@prefill"))?);
        let d = if has_binding(l.art, &p("down@prefill")) {
            l.matrix(&p("down@prefill"))?
        } else {
            down
        };
        if (g.rows, u.rows, g.k, d.rows, d.k) != (gate.rows, up.rows, gate.k, down.rows, down.k) {
            return Err(Error::Config(format!(
                "{}: @prefill encoding has another shape",
                p("gate")
            )));
        }
        Some(Box::new(DenseFfn {
            gate_up: fuse(&[&g, &u]),
            gate: g,
            up: u,
            down: d,
            prefill: None,
        }))
    } else {
        None
    };
    Ok(DenseFfn {
        gate_up: fuse(&[&gate, &up]),
        gate,
        up,
        down,
        prefill,
    })
}

fn load_moe<B: Backend>(
    l: &mut Loader<'_, B>,
    cfg: &TextConfig,
    p: &dyn Fn(&str) -> String,
    m: &MoeConfig,
) -> Result<MoeFfn> {
    let router = l.matrix(&p("moe/router"))?;
    let shared_score = l.matrix(&p("moe/shared_score"))?;
    expect(&p("moe/router"), router.rows, m.experts)?;
    expect(&p("moe/shared_score"), shared_score.rows, 1)?;
    let experts = l.expert_records(p, m, cfg.hidden, false)?;
    Ok(MoeFfn {
        router_score: fuse(&[&router, &shared_score]),
        router,
        shared_score,
        experts,
        shared: load_swiglu(
            l,
            cfg,
            &|s| p(&format!("moe/shared/{s}")),
            m.shared_intermediate,
        )?,
    })
}

fn has_binding(art: &Artifact, name: &str) -> bool {
    art.directory["bindings"].get(name).is_some()
}

fn load_mtp<B: Backend>(l: &mut Loader<'_, B>, cfg: &TextConfig) -> Result<Option<MtpWeights>> {
    if !has_binding(l.art, "mtp/input_projection") {
        return Ok(None);
    }
    let p = |s: &str| format!("mtp/layers/0/{s}");
    let input_projection = l.matrix("mtp/input_projection")?;
    if input_projection.rows != cfg.hidden || input_projection.k != 2 * cfg.hidden {
        return Err(Error::Config(
            "mtp/input_projection is not [hidden, 2 * hidden]".into(),
        ));
    }
    let embedding_norm = l.param("mtp/embedding_norm", cfg.hidden)?;
    let hidden_norm = l.param("mtp/hidden_norm", cfg.hidden)?;
    let final_norm = l.param("mtp/final_norm", cfg.hidden)?;
    let input_norm = l.param(&p("input_norm"), cfg.hidden)?;
    let mixer = load_attention(l, cfg, &p)?;
    let layer = finish_layer(l, cfg, &p, input_norm, mixer)?;
    Ok(Some(MtpWeights {
        input_projection,
        embedding_norm,
        hidden_norm,
        final_norm,
        layer,
        qwen4: None,
    }))
}

fn load_proposal<B: Backend>(
    l: &mut Loader<'_, B>,
    art: &Artifact,
    cfg: &TextConfig,
) -> Result<Option<Proposal>> {
    if !has_binding(art, "proposal/head") {
        return Ok(None);
    }
    let head = l.matrix("proposal/head")?;
    // A full-vocabulary proposal head (Qwen4's) has no token map: row i is token i.
    let token_ids: Vec<u32> = if has_binding(art, "proposal/token_ids") {
        let (id, _) = l.binding("proposal/token_ids")?;
        let raw = art.read_object(&id).map_err(werr)?;
        raw.chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u32)
            .collect()
    } else {
        (0..head.rows as u32).collect()
    };
    if head.k != cfg.hidden
        || token_ids.len() != head.rows
        || token_ids.iter().any(|&t| t as usize >= cfg.vocab)
    {
        return Err(Error::Config("proposal head and token map disagree".into()));
    }
    Ok(Some(Proposal { head, token_ids }))
}

/// One view covering `parts` when they are row ranges of one parent that tile a contiguous range
/// (any order). Each part's columns in the fused output start at `part.row_begin - fused.row_begin`.
pub fn fuse(parts: &[&WDesc]) -> Option<WDesc> {
    let first = parts.first()?;
    let mut sorted: Vec<&WDesc> = parts.to_vec();
    sorted.sort_by_key(|d| d.row_begin);
    let mut end = sorted[0].row_begin;
    let mut act = first.act;
    for d in &sorted {
        if d.parent != first.parent || d.row_begin != end {
            return None;
        }
        end += d.rows;
        act = act.meet(d.act);
    }
    Some(WDesc {
        row_begin: sorted[0].row_begin,
        rows: end - sorted[0].row_begin,
        act,
        ..**first
    })
}
