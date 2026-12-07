//! Text configuration of `Qwen3_5ForCausalLM` (Dense) and `Qwen3_5MoeForCausalLM` (sparse MoE) as
//! stored in the artifact's `components.text.config`. Both share the hybrid GDN/attention stack;
//! they differ only in the FFN of every block.

use serde_json::Value;
use velox_core::{Error, Result};

pub const DENSE_ARCHITECTURE: &str = "Qwen3_5ForCausalLM";
pub const MOE_ARCHITECTURE: &str = "Qwen3_5MoeForCausalLM";
/// Qwen4-35B-A3B (`qwen4_moe_text`): the MoE stack plus [`Qwen4Ext`].
pub const QWEN4_MOE_ARCHITECTURE: &str = "Qwen4MoeForCausalLM";

/// What Qwen4 adds to the hybrid MoE stack (docs/qwen4.md): a residual of `streams`
/// hyper-connection streams, QSA indexed attention in the full-attention layers, and one PLE layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen4Ext {
    /// Residual streams (`hc_count`): the residual is `[tokens, streams, hidden]`.
    pub streams: usize,
    /// Low rank of the hyper-connection mixers (`hc_lowrank`).
    pub hc_rank: usize,
    pub qsa: QsaConfig,
    pub ple: Option<PleConfig>,
}

impl Qwen4Ext {
    /// Width of the residual: `streams * hidden`.
    pub fn wide(&self, hidden: usize) -> usize {
        self.streams * hidden
    }
}

/// The QSA indexer of the attention layers: `heads` index heads of `dim` over pooled keys of
/// `ratio`-token blocks, attending to at most `budget` selected positions plus the open tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaConfig {
    pub heads: usize,
    pub dim: usize,
    pub ratio: usize,
    pub budget: usize,
}

/// The per-layer n-gram embedding (PLE) layer: `2 .. ngram`-gram hashes of the raw token ids pick
/// `(ngram - 1) * heads_per_ngram` rows of `row_dim` from a table of `shards * shard_rows` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PleConfig {
    /// The 0-based decoder layer whose residual it updates, before that layer's mixer.
    pub layer: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub row_dim: usize,
    pub conv_width: usize,
    pub dilation: usize,
    /// The id that ends a hash context (`eos_token_id`).
    pub eos: u32,
    pub shard_rows: usize,
    pub shards: usize,
}

impl PleConfig {
    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Width of the looked-up embedding: one row per hashed head.
    pub fn embed_dim(&self) -> usize {
        self.heads() * self.row_dim
    }

    /// Normalised rows the convolution keeps between steps.
    pub fn history(&self) -> usize {
        (self.conv_width - 1) * self.dilation
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    FullAttention,
    /// Gated DeltaNet (`linear_attention`).
    Gdn,
}

/// Sparse MoE FFN geometry. Every block is MoE: `experts` routed SwiGLU experts of which `top_k`
/// run per token (softmax over the router logits, top-k, weights renormalised over the selection),
/// plus one always-on shared SwiGLU expert scaled by `sigmoid(shared_score . h)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeConfig {
    pub experts: usize,
    pub top_k: usize,
    /// Intermediate width of each routed expert.
    pub intermediate: usize,
    /// Intermediate width of the shared expert.
    pub shared_intermediate: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnConfig {
    Dense { intermediate: usize },
    Moe(MoeConfig),
}

#[derive(Clone, Debug, PartialEq)]
pub struct TextConfig {
    pub hidden: usize,
    pub vocab: usize,
    pub layers: Vec<LayerKind>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub rotary_dim: usize,
    pub gdn_k_heads: usize,
    pub gdn_k_dim: usize,
    pub gdn_v_heads: usize,
    pub gdn_v_dim: usize,
    pub conv_width: usize,
    pub ffn: FfnConfig,
    pub eps: f32,
    pub max_positions: usize,
    /// The GDN gate (`z`) rows and output-projection columns hold value heads in llama.cpp's
    /// tiled order (`j * k_heads + g` for value head `j` of key head `g`), as GGUF imports store
    /// them; the recurrence still runs in the grouped order (`g * (v_heads / k_heads) + j`).
    /// Set by `"velox_gdn_value_heads": "tiled"`.
    pub gdn_v_tiled: bool,
    /// The GDN output gate: `sigmoid(z)` (`output_gate_type: sigmoid`, Qwen4) instead of
    /// `silu(z)`.
    pub gdn_sigmoid_gate: bool,
    /// Qwen4's hyper-connections, QSA and PLE; `None` for Qwen3.5/3.6/3.8.
    pub qwen4: Option<Qwen4Ext>,
}

fn usize_field(v: &Value, key: &str) -> Result<usize> {
    v.get(key)
        .and_then(Value::as_u64)
        .filter(|&x| x > 0)
        .map(|x| x as usize)
        .ok_or_else(|| Error::Config(format!("text config: '{key}' must be a positive integer")))
}

fn f64_field(v: &Value, key: &str) -> Result<f64> {
    v.get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| Error::Config(format!("text config: '{key}' must be a number")))
}

impl TextConfig {
    pub fn from_json(v: &Value) -> Result<Self> {
        let arch = v
            .get("architectures")
            .and_then(|a| a.get(0))
            .and_then(Value::as_str)
            .unwrap_or("");
        if arch != DENSE_ARCHITECTURE && arch != MOE_ARCHITECTURE && arch != QWEN4_MOE_ARCHITECTURE
        {
            return Err(Error::Unsupported(format!(
                "text architecture '{arch}' (supported: {DENSE_ARCHITECTURE}, {MOE_ARCHITECTURE}, \
                 {QWEN4_MOE_ARCHITECTURE})"
            )));
        }
        let ffn = ffn_config(v, arch != DENSE_ARCHITECTURE)?;
        let qwen4 = if arch == QWEN4_MOE_ARCHITECTURE {
            Some(qwen4_ext(v)?)
        } else {
            None
        };
        let gdn_sigmoid_gate = match v.get("output_gate_type").and_then(Value::as_str) {
            None | Some("silu") | Some("swish") => false,
            Some("sigmoid") => true,
            Some(other) => {
                return Err(Error::Config(format!(
                    "text config: unknown output_gate_type '{other}'"
                )))
            }
        };
        let layers = v
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Config("text config: layer_types missing".into()))?
            .iter()
            .map(|t| match t.as_str() {
                Some("full_attention" | "indexed_attention") => Ok(LayerKind::FullAttention),
                Some("linear_attention") => Ok(LayerKind::Gdn),
                other => Err(Error::Config(format!("unknown layer type {other:?}"))),
            })
            .collect::<Result<Vec<_>>>()?;
        if layers.len() != usize_field(v, "num_hidden_layers")? {
            return Err(Error::Config(
                "layer_types length differs from num_hidden_layers".into(),
            ));
        }
        let rope = v
            .get("rope_parameters")
            .ok_or_else(|| Error::Config("rope_parameters missing".into()))?;
        let head_dim = usize_field(v, "head_dim")?;
        let partial = f64_field(rope, "partial_rotary_factor").unwrap_or(1.0);
        let rotary_dim = (head_dim as f64 * partial).round() as usize;
        // Text tokens use equal positions on all three MRoPE axes, which is plain partial RoPE.
        // Image tokens need the 3-axis positions; that arrives with the vision component.
        let cfg = TextConfig {
            hidden: usize_field(v, "hidden_size")?,
            vocab: usize_field(v, "vocab_size")?,
            layers,
            heads: usize_field(v, "num_attention_heads")?,
            kv_heads: usize_field(v, "num_key_value_heads")?,
            head_dim,
            rope_theta: f64_field(rope, "rope_theta")? as f32,
            rotary_dim,
            gdn_k_heads: usize_field(v, "linear_num_key_heads")?,
            gdn_k_dim: usize_field(v, "linear_key_head_dim")?,
            gdn_v_heads: usize_field(v, "linear_num_value_heads")?,
            gdn_v_dim: usize_field(v, "linear_value_head_dim")?,
            conv_width: usize_field(v, "linear_conv_kernel_dim")?,
            ffn,
            eps: f64_field(v, "rms_norm_eps")? as f32,
            max_positions: usize_field(v, "max_position_embeddings")?,
            gdn_v_tiled: match v.get("velox_gdn_value_heads").and_then(Value::as_str) {
                None | Some("grouped") => false,
                Some("tiled") => true,
                Some(other) => {
                    return Err(Error::Config(format!(
                        "text config: unknown velox_gdn_value_heads '{other}'"
                    )))
                }
            },
            gdn_sigmoid_gate,
            qwen4,
        };
        if let Some(q) = &cfg.qwen4 {
            if q.ple.is_some_and(|p| p.layer >= cfg.layers.len())
                || cfg.attention_layers() == 0
                || cfg.moe().is_none()
            {
                return Err(Error::Config(format!("inconsistent Qwen4 config: {q:?}")));
            }
        }
        if v.get("tie_word_embeddings").and_then(Value::as_bool) == Some(true) {
            return Err(Error::Unsupported(
                "tied embeddings are not wired yet".into(),
            ));
        }
        if !cfg.heads.is_multiple_of(cfg.kv_heads)
            || !cfg.gdn_v_heads.is_multiple_of(cfg.gdn_k_heads)
            || !rotary_dim.is_multiple_of(2)
        {
            return Err(Error::Config(format!(
                "inconsistent head geometry: {cfg:?}"
            )));
        }
        Ok(cfg)
    }

    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    pub fn gdn_qkv(&self) -> usize {
        2 * self.gdn_k_heads * self.gdn_k_dim + self.gdn_v_heads * self.gdn_v_dim
    }

    pub fn gdn_v(&self) -> usize {
        self.gdn_v_heads * self.gdn_v_dim
    }

    pub fn attention_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|&&l| l == LayerKind::FullAttention)
            .count()
    }

    pub fn moe(&self) -> Option<&MoeConfig> {
        match &self.ffn {
            FfnConfig::Moe(m) => Some(m),
            FfnConfig::Dense { .. } => None,
        }
    }

    /// Intermediate width of the dense SwiGLU every block runs: the FFN itself (Dense) or the
    /// shared expert (MoE). Routed experts have their own width ([`MoeConfig::intermediate`]).
    pub fn mlp_width(&self) -> usize {
        match &self.ffn {
            FfnConfig::Dense { intermediate } => *intermediate,
            FfnConfig::Moe(m) => m.shared_intermediate,
        }
    }

    pub fn architecture(&self) -> &'static str {
        match (&self.ffn, &self.qwen4) {
            (_, Some(_)) => QWEN4_MOE_ARCHITECTURE,
            (FfnConfig::Dense { .. }, None) => DENSE_ARCHITECTURE,
            (FfnConfig::Moe(_), None) => MOE_ARCHITECTURE,
        }
    }

    /// Width of the residual stream: `streams * hidden` for Qwen4, else `hidden`.
    pub fn wide(&self) -> usize {
        self.qwen4
            .as_ref()
            .map_or(self.hidden, |q| q.wide(self.hidden))
    }
}

/// Qwen4's additions, as ninfer's converter writes them (`ple_layer_ids` already 0-based).
fn qwen4_ext(v: &Value) -> Result<Qwen4Ext> {
    let qsa = QsaConfig {
        heads: usize_field(v, "indexer_n_heads")?,
        dim: usize_field(v, "indexer_head_dim")?,
        ratio: usize_field(v, "indexer_compress_ratio")?,
        budget: usize_field(v, "indexer_budget")?,
    };
    if usize_field(v, "indexer_kv_heads")? != 1 || !qsa.budget.is_multiple_of(qsa.ratio) {
        return Err(Error::Unsupported(format!(
            "QSA indexer geometry {qsa:?} (one index key head, budget a multiple of the ratio)"
        )));
    }
    let ple = match v.get("ple_layer_ids").and_then(Value::as_array) {
        None => None,
        Some(ids) if ids.is_empty() => None,
        Some(ids) => {
            let [layer] = ids.as_slice() else {
                return Err(Error::Unsupported("more than one PLE layer".into()));
            };
            let shard = v
                .get("ple_shard_shape")
                .and_then(Value::as_array)
                .ok_or_else(|| Error::Config("text config: ple_shard_shape missing".into()))?;
            let dim = |i: usize| shard.get(i).and_then(Value::as_u64).unwrap_or(0) as usize;
            let p = PleConfig {
                layer: layer
                    .as_u64()
                    .ok_or_else(|| Error::Config("ple_layer_ids must be integers".into()))?
                    as usize,
                ngram: usize_field(v, "ngram_size")?,
                heads_per_ngram: usize_field(v, "heads_per_ngram")?,
                row_dim: dim(1),
                conv_width: usize_field(v, "ple_conv_kernel_size")?,
                dilation: usize_field(v, "ple_conv_dilation")?,
                eos: usize_field(v, "eos_token_id")? as u32,
                shard_rows: dim(0),
                shards: usize_field(v, "split_ngram_parts")?,
            };
            if p.ngram != 3 || p.row_dim == 0 || p.shard_rows == 0 {
                return Err(Error::Unsupported(format!("PLE geometry {p:?}")));
            }
            if p.embed_dim() != usize_field(v, "ple_embed_dim")? {
                return Err(Error::Config(format!(
                    "PLE heads x row width {} differs from ple_embed_dim",
                    p.embed_dim()
                )));
            }
            Some(p)
        }
    };
    Ok(Qwen4Ext {
        streams: usize_field(v, "hc_count")?,
        hc_rank: usize_field(v, "hc_lowrank")?,
        qsa,
        ple,
    })
}

const MOE_FIELDS: [&str; 4] = [
    "num_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
];

/// The FFN geometry; Dense and MoE fields are mutually exclusive (as ninfer's converter writes them).
fn ffn_config(v: &Value, moe: bool) -> Result<FfnConfig> {
    if !moe {
        if let Some(key) = MOE_FIELDS.iter().find(|k| v.get(**k).is_some()) {
            return Err(Error::Config(format!(
                "Dense text config carries MoE field '{key}'"
            )));
        }
        return Ok(FfnConfig::Dense {
            intermediate: usize_field(v, "intermediate_size")?,
        });
    }
    if v.get("intermediate_size").is_some() {
        return Err(Error::Config(
            "MoE text config carries the Dense 'intermediate_size'".into(),
        ));
    }
    let m = MoeConfig {
        experts: usize_field(v, MOE_FIELDS[0])?,
        top_k: usize_field(v, MOE_FIELDS[1])?,
        intermediate: usize_field(v, MOE_FIELDS[2])?,
        shared_intermediate: usize_field(v, MOE_FIELDS[3])?,
    };
    if m.top_k > m.experts {
        return Err(Error::Config(format!(
            "text config selects {} of {} experts",
            m.top_k, m.experts
        )));
    }
    Ok(FfnConfig::Moe(m))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn base(arch: &str) -> Value {
        json!({
            "architectures": [arch],
            "hidden_size": 64, "vocab_size": 100, "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25},
            "linear_num_key_heads": 2, "linear_key_head_dim": 16,
            "linear_num_value_heads": 4, "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4, "rms_norm_eps": 1e-6, "max_position_embeddings": 4096
        })
    }

    fn with(mut v: Value, fields: Value) -> Value {
        for (k, x) in fields.as_object().unwrap() {
            v[k] = x.clone();
        }
        v
    }

    fn moe_fields() -> Value {
        json!({"num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
               "shared_expert_intermediate_size": 48})
    }

    #[test]
    fn dense_config_keeps_its_width() {
        let c = TextConfig::from_json(&with(
            base(DENSE_ARCHITECTURE),
            json!({"intermediate_size": 96}),
        ))
        .unwrap();
        assert_eq!(c.ffn, FfnConfig::Dense { intermediate: 96 });
        assert_eq!(
            (c.mlp_width(), c.moe(), c.architecture()),
            (96, None, DENSE_ARCHITECTURE)
        );
    }

    #[test]
    fn moe_config_reads_expert_geometry() {
        let c = TextConfig::from_json(&with(base(MOE_ARCHITECTURE), moe_fields())).unwrap();
        let want = MoeConfig {
            experts: 8,
            top_k: 2,
            intermediate: 32,
            shared_intermediate: 48,
        };
        assert_eq!(c.moe(), Some(&want));
        assert_eq!((c.mlp_width(), c.architecture()), (48, MOE_ARCHITECTURE));
    }

    #[test]
    fn dense_and_moe_fields_are_exclusive() {
        let dense_with_moe = with(
            with(base(DENSE_ARCHITECTURE), json!({"intermediate_size": 96})),
            json!({"num_experts": 8}),
        );
        assert!(TextConfig::from_json(&dense_with_moe).is_err());
        let moe_with_dense = with(
            with(base(MOE_ARCHITECTURE), moe_fields()),
            json!({"intermediate_size": 96}),
        );
        assert!(TextConfig::from_json(&moe_with_dense).is_err());
    }

    #[test]
    fn moe_cannot_select_more_experts_than_it_has() {
        let v = with(
            with(base(MOE_ARCHITECTURE), moe_fields()),
            json!({"num_experts_per_tok": 9}),
        );
        assert!(TextConfig::from_json(&v).is_err());
    }
}
