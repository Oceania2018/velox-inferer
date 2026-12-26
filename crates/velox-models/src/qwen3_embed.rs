//! Qwen3-Embedding (`Qwen3Embed`): a Qwen3 dense decoder (per-head q / k RMSNorm, full rotary,
//! GQA, SwiGLU) run as a text encoder. A text's embedding is the final-norm hidden state of its
//! last token (the tokenizer appends `<|endoftext|>`), L2-normalized. Loaded from the
//! `qwen3_embed` component `velox import-qwen3-embedding` writes.
//!
//! Many texts run together: their tokens are packed back to back into passes of at most
//! [`batch_rows`] rows (no padding). Every row attends causally within its own text
//! ([`Backend::attention_causal_seqs`]), so nothing is kept between passes. The token embedding
//! stays in system RAM: the host gathers a pass's rows into pinned memory and they are copied in
//! one transfer (reading them row by row through the bus costs ~3 ms per 1000 tokens). Like FG-CLIP 2's, the activations map over the chat model's workspace memory
//! ([`Qwen3Embed::reserve`]): passes run on the engine worker between the chat model's forward
//! calls.

use std::sync::Mutex;

use serde_json::Value;
use velox_core::backend::{Backend, CopySpec, Fence, NormKind, PrefixSeq, QkvRopeShape, SeqsAttnShape, WeightView};
use velox_core::format::WeightFormat;
use velox_core::{ActPolicy, Error, KvFormat, Result};
use velox_weights::Artifact;

use crate::qwen3_5::{vision_alloc_over as alloc_over, Loader, WDesc};

/// The component `velox import-qwen3-embedding` writes.
pub const COMPONENT: &str = "qwen3_embed";

#[derive(Clone, Debug, PartialEq)]
pub struct EmbedConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub rope_theta: f32,
    pub eps: f32,
    /// Interleaved MRoPE sections (t, h, w rotary pairs; Qwen3-VL's `rope_scaling.mrope_section`),
    /// `None` for a text-only model. Text rows rotate alike on every axis, which is plain RoPE.
    pub mrope: Option<[usize; 3]>,
}

impl EmbedConfig {
    pub fn from_json(v: &Value) -> Result<Self> {
        let f = |k: &str| {
            v.get(k)
                .and_then(Value::as_u64)
                .filter(|&x| x > 0)
                .map(|x| x as usize)
                .ok_or_else(|| Error::Config(format!("qwen3 embedding config: '{k}' must be a positive integer")))
        };
        let (hidden, heads) = (f("hidden_size")?, f("num_attention_heads")?);
        let cfg = EmbedConfig {
            hidden,
            layers: f("num_hidden_layers")?,
            heads,
            kv_heads: f("num_key_value_heads")?,
            head_dim: f("head_dim").unwrap_or(hidden / heads),
            ffn: f("intermediate_size")?,
            vocab: f("vocab_size")?,
            rope_theta: v["rope_theta"].as_f64().unwrap_or(1e6) as f32,
            eps: v["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            mrope: None,
        };
        let mut cfg = cfg;
        let rs = &v["rope_scaling"];
        if !rs.is_null() {
            // Only Qwen3-VL's interleaved MRoPE over the default rotary frequencies.
            let section: Vec<usize> = rs["mrope_section"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_u64)
                .map(|x| x as usize)
                .collect();
            let default = rs["rope_type"].as_str().is_none_or(|t| t == "default")
                && rs.get("type").is_none_or(|t| t.is_null() || t == "default");
            if !default
                || rs["mrope_interleaved"].as_bool() != Some(true)
                || section.len() != 3
                || section.iter().sum::<usize>() != cfg.head_dim / 2
            {
                return Err(Error::Unsupported(format!("qwen3 decoder rope_scaling {rs}")));
            }
            cfg.mrope = Some([section[0], section[1], section[2]]);
        }
        if cfg.heads % cfg.kv_heads != 0 || cfg.head_dim % 2 != 0 {
            return Err(Error::Unsupported(format!("qwen3 embedding geometry {cfg:?}")));
        }
        Ok(cfg)
    }

    fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

struct EmbedLayer {
    attn_norm: usize,
    /// `[q | k | v]` rows.
    qkv: WDesc,
    /// Tiled per head (`[heads * head_dim]`, `[kv_heads * head_dim]`), as `qk_norm_rope_kv` reads.
    q_norm: usize,
    k_norm: usize,
    o: WDesc,
    ffn_norm: usize,
    gate: WDesc,
    up: WDesc,
    down: WDesc,
}

/// Rows (tokens) one pass carries at most (`VELOX_EMBED_ROWS`, default 4096): its activations
/// live in the chat model's workspace between forward calls (~90 KB per row for the 0.6B).
pub fn batch_rows() -> usize {
    std::env::var("VELOX_EMBED_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 256)
        .unwrap_or(4096)
}

/// Texts one pass carries at most.
pub const MAX_SEQS: usize = 512;

struct EmbedWs<B: Backend> {
    rows: usize,
    x: B::Buffer,
    hb: B::Buffer,
    qkv: B::Buffer,
    qn: B::Buffer,
    /// The pass's own K / V rows (an F32 pool of `rows` rows).
    k: B::Buffer,
    v: B::Buffer,
    attn: B::Buffer,
    o: B::Buffer,
    /// `[rows, 2 * ffn]` (linear_swiglu's scratch) and `[rows, ffn]`.
    gu: B::Buffer,
    g: B::Buffer,
    rope: B::Buffer,
    /// Last rows of a pass's texts, and them normed: `[MAX_SEQS, hidden]`.
    last: B::Buffer,
    normed: B::Buffer,
    /// A pass's token embedding rows as gathered (BF16 `[rows, hidden]`), on the device and in
    /// two pinned staging buffers the host fills alternately (empty: the backend has none; the
    /// table is then read in place by `embed`).
    tok: B::Buffer,
    staging: Vec<B::Buffer>,
    /// Per staging buffer: the point after the device's copy out of it (`Some(None)`: no fences,
    /// synchronize instead).
    copied: [Option<Option<Fence>>; 2],
    passes: usize,
    /// A call's embeddings, `[texts, hidden]` (own memory, grown to the largest call).
    feats: Option<B::Buffer>,
    /// Physical memory beyond the shared chunks; declared last so the buffers drop first.
    _own: Vec<B::Chunk>,
}

pub struct Qwen3Embed<B: Backend> {
    pub cfg: EmbedConfig,
    /// Rows a pass carries at most (default [`batch_rows`]; set before [`Self::reserve`]).
    pub rows: usize,
    parents: Vec<B::Buffer>,
    params: Vec<B::Buffer>,
    /// BF16 `[vocab, hidden]`, in system RAM the device reads (only a pass's rows are gathered).
    embed: WDesc,
    layers: Vec<EmbedLayer>,
    final_norm: usize,
    /// Device bytes of the weights, and system RAM (the token embedding).
    pub bytes: u64,
    pub host_bytes: u64,
    ws: Mutex<Option<EmbedWs<B>>>,
    /// While parked ([`Self::park`]): the weight matrices moved to system RAM, by parent index.
    parked: Vec<usize>,
    /// Pinned copies of the device matrices kept across [`Self::unpark`], so parking again moves
    /// no data.
    host_copies: Vec<Option<B::Buffer>>,
}

impl<B: Backend> Qwen3Embed<B> {
    pub fn load(b: &B, art: &Artifact) -> Result<Self> {
        let comp = art
            .components()
            .get(COMPONENT)
            .ok_or_else(|| Error::Unsupported(format!("artifact has no {COMPONENT} component")))?;
        Self::load_from(b, art, &comp["config"], "embed")
    }

    /// The decoder of config `config` (HF field names) bound under `prefix`: `{prefix}/layers/{i}/..`
    /// (as [`crate::qwen3_5::hf::import_qwen3_embedding`] writes them), `{prefix}/token_embedding`
    /// and `{prefix}/final_norm`. Other models built on the Qwen3 decoder (the reranker) load it
    /// this way.
    pub fn load_from(b: &B, art: &Artifact, config: &Value, prefix: &str) -> Result<Self> {
        b.in_weight_memory(|| Self::load_from_inner(b, art, config, prefix))
    }

    fn load_from_inner(b: &B, art: &Artifact, config: &Value, prefix: &str) -> Result<Self> {
        let cfg = EmbedConfig::from_json(config)?;
        let (h, hd) = (cfg.hidden, cfg.head_dim);
        let mut l = Loader::new(b, art);
        let table = format!("{prefix}/token_embedding");
        l.host = vec![table.clone()];
        let embed = l.matrix(&table)?;
        if embed.k != h || embed.rows != cfg.vocab {
            return Err(Error::Config(format!("{table} shape does not match the config")));
        }
        let mut tiled = Vec::new();
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = |s: &str| format!("{prefix}/layers/{i}/{s}");
            let rows = |d: &WDesc, want: usize, what: &str| -> Result<()> {
                if d.rows != want {
                    return Err(Error::Config(format!("{}: {} rows, expected {want}", p(what), d.rows)));
                }
                Ok(())
            };
            let qkv = l.rows_of(&[&p("attention/query"), &p("attention/key"), &p("attention/value")])?;
            rows(&qkv, cfg.q_dim() + 2 * cfg.kv_dim(), "attention")?;
            let o = l.matrix(&p("attention/output"))?;
            rows(&o, h, "attention/output")?;
            let gate = l.matrix(&p("mlp/gate"))?;
            let up = l.matrix(&p("mlp/up"))?;
            let down = l.matrix(&p("mlp/down"))?;
            rows(&gate, cfg.ffn, "mlp/gate")?;
            rows(&up, cfg.ffn, "mlp/up")?;
            rows(&down, h, "mlp/down")?;
            let mut tile = |name: &str, heads: usize| -> Result<B::Buffer> {
                let w = l.host_param(&p(name), hd)?;
                b.upload(&w.repeat(heads))
            };
            let qn = tile("q_norm", cfg.heads)?;
            let kn = tile("k_norm", cfg.kv_heads)?;
            tiled.push(qn);
            tiled.push(kn);
            layers.push(EmbedLayer {
                attn_norm: l.param(&p("attn_norm"), h)?,
                qkv,
                q_norm: 0,
                k_norm: 0,
                o,
                ffn_norm: l.param(&p("ffn_norm"), h)?,
                gate,
                up,
                down,
            });
        }
        let final_norm = l.param(&format!("{prefix}/final_norm"), h)?;
        let host_bytes = l.host_bytes;
        let (parents, mut params, bytes) = l.finish();
        // The tiled per-head norms after the loader's parameters.
        let base = params.len();
        params.extend(tiled);
        for (i, layer) in layers.iter_mut().enumerate() {
            layer.q_norm = base + 2 * i;
            layer.k_norm = base + 2 * i + 1;
        }
        let norm_bytes = 4 * (cfg.q_dim() + cfg.kv_dim()) * cfg.layers;
        Ok(Qwen3Embed {
            cfg,
            rows: batch_rows(),
            parents,
            params,
            embed,
            layers,
            final_norm,
            bytes: bytes + norm_bytes as u64,
            host_bytes,
            ws: Mutex::new(None),
            parked: Vec::new(),
            host_copies: Vec::new(),
        })
    }

    /// Whether the weight matrices are in system RAM ([`Self::park`]).
    pub fn is_parked(&self) -> bool {
        !self.parked.is_empty()
    }

    /// Device memory [`Self::unpark`] will take.
    pub fn parked_bytes(&self, b: &B) -> u64 {
        self.parked.iter().map(|&i| 4 * b.len(&self.parents[i]) as u64).sum()
    }

    /// Moves the weight matrices in device memory to pinned system RAM the device can read
    /// ([`Backend::alloc_host`]) and frees their device memory; returns the bytes freed. The first
    /// call copies them out; later ones reuse the copies [`Self::unpark`] kept. A parked model
    /// still runs (reading its weights over PCIe), but callers [`Self::unpark`] it first.
    pub fn park(&mut self, b: &B) -> Result<u64> {
        if self.is_parked() {
            return Ok(0);
        }
        if self.host_copies.len() != self.parents.len() {
            self.host_copies = (0..self.parents.len()).map(|_| None).collect();
        }
        b.synchronize()?;
        let mut freed = 0u64;
        let mut parked = Vec::new();
        for i in 0..self.parents.len() {
            if b.host_bytes(&self.parents[i]).is_some() {
                continue; // already in system RAM (the token embedding)
            }
            let len = b.len(&self.parents[i]);
            let host = match self.host_copies[i].take() {
                Some(h) => h,
                None => {
                    let mut h = b.alloc_host(len)?;
                    if b.host_bytes(&h).is_none() {
                        return Err(Error::Unsupported("park: no pinned system memory".into()));
                    }
                    b.copy(&self.parents[i], 0, &mut h, 0, len)?;
                    h
                }
            };
            let dev = std::mem::replace(&mut self.parents[i], host);
            // The copy has read it before it goes.
            b.synchronize()?;
            drop(dev);
            freed += 4 * len as u64;
            parked.push(i);
        }
        self.parked = parked;
        velox_core::parked::parked(freed);
        // Small matrices came from the allocator's pool, which would keep them: back to the driver.
        b.release_unused_memory()?;
        Ok(freed)
    }

    /// Brings parked weight matrices back to device memory (keeping their pinned copies for the
    /// next [`Self::park`]); returns the bytes allocated.
    pub fn unpark(&mut self, b: &B) -> Result<u64> {
        b.in_weight_memory(|| self.unpark_inner(b))
    }

    fn unpark_inner(&mut self, b: &B) -> Result<u64> {
        let mut bytes = 0u64;
        // A matrix leaves the parked list only once it is back: on failure the rest stay parked.
        while let Some(&i) = self.parked.last() {
            let len = b.len(&self.parents[i]);
            let mut dev = b.alloc(len)?;
            b.copy(&self.parents[i], 0, &mut dev, 0, len)?;
            self.host_copies[i] = Some(std::mem::replace(&mut self.parents[i], dev));
            self.parked.pop();
            bytes += 4 * len as u64;
            velox_core::parked::unparked(4 * len as u64);
        }
        b.synchronize()?;
        Ok(bytes)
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

    /// Tokens one text may have at most (one pass's rows).
    pub fn max_tokens(&self) -> usize {
        self.ws
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|w| w.rows))
            .unwrap_or(self.rows)
    }

    /// Allocates the activation buffers (once), mapped over `shared` (the chat model's workspace
    /// chunks, see [`crate::qwen3_5::Workspace::scratch_chunks`]): passes run between its forward
    /// calls, so up to that size they take no memory of their own.
    pub fn reserve(&self, b: &B, shared: &[B::Chunk]) -> Result<()> {
        let mut guard = self
            .ws
            .lock()
            .map_err(|_| Error::Backend("qwen3 embedding workspace poisoned".into()))?;
        if guard.is_some() {
            return Ok(());
        }
        let c = &self.cfg;
        let (h, qd, kvd) = (c.hidden, c.q_dim(), c.kv_dim());
        let rows = self.rows;
        let lens = [
            rows * h,
            rows * h,
            rows * (qd + 2 * kvd),
            rows * qd,
            rows * kvd,
            rows * kvd,
            rows * qd,
            rows * h,
            rows * 2 * c.ffn,
            rows * c.ffn,
            rows * c.head_dim,
            MAX_SEQS * h,
            MAX_SEQS * h,
            (rows * h).div_ceil(2),
        ];
        let (bufs, own) = alloc_over(b, &lens, shared)?;
        let [x, hb, qkv, qn, k, v, attn, o, gu, g, rope, last, normed, tok]: [B::Buffer; 14] =
            bufs.try_into().ok().expect("fourteen buffers");
        // Host gathering needs the table's bytes on the host and pinned staging.
        let staging: Vec<B::Buffer> = if b.host_bytes(&self.parents[self.embed.parent]).is_some() {
            (0..2)
                .map_while(|_| {
                    b.alloc_host((rows * h).div_ceil(2))
                        .ok()
                        .filter(|s| b.host_bytes(s).is_some())
                })
                .collect()
        } else {
            Vec::new()
        };
        *guard = Some(EmbedWs {
            rows,
            x,
            hb,
            qkv,
            qn,
            k,
            v,
            attn,
            o,
            gu,
            g,
            rope,
            last,
            normed,
            tok,
            staging,
            copied: [None, None],
            passes: 0,
            feats: None,
            _own: own,
        });
        Ok(())
    }

    /// Unit embeddings of `texts` (token ids, each ending with the end token the tokenizer
    /// appends), in order. Texts are packed into passes of at most [`batch_rows`] rows; call
    /// [`Self::reserve`] first (or the buffers get memory of their own).
    pub fn encode(&self, b: &B, texts: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let h = c.hidden;
        self.reserve(b, &[])?;
        let mut guard = self
            .ws
            .lock()
            .map_err(|_| Error::Backend("qwen3 embedding workspace poisoned".into()))?;
        let ws = guard.as_mut().expect("reserved above");
        for (i, t) in texts.iter().enumerate() {
            if t.is_empty() || t.len() > ws.rows {
                return Err(Error::Shape(format!(
                    "qwen3 embedding: text {i} has {} tokens (1 to {} per text)",
                    t.len(),
                    ws.rows
                )));
            }
            if let Some(&id) = t.iter().find(|&&id| id as usize >= c.vocab) {
                return Err(Error::Shape(format!("qwen3 embedding: id {id} past the vocabulary")));
            }
        }
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        // Passes: texts in order, each pass as many as fit.
        let mut passes: Vec<std::ops::Range<usize>> = Vec::new();
        let (mut start, mut rows) = (0usize, 0usize);
        for (i, t) in texts.iter().enumerate() {
            if i > start && (rows + t.len() > ws.rows || i - start >= MAX_SEQS) {
                passes.push(start..i);
                start = i;
                rows = 0;
            }
            rows += t.len();
        }
        passes.push(start..texts.len());
        let need = texts.len() * h;
        if ws.feats.as_ref().is_none_or(|f| b.len(f) < need) {
            ws.feats = None;
            ws.feats = Some(b.alloc(need)?);
        }
        let dbg = std::env::var_os("VELOX_DEBUG_EMBED").is_some();
        let t0 = std::time::Instant::now();
        for pass in passes {
            self.pass(b, ws, &texts[pass.clone()], pass.start)?;
        }
        let mut host = vec![0f32; need];
        b.download(ws.feats.as_ref().expect("allocated above"), &mut host)?;
        if dbg {
            let tokens: usize = texts.iter().map(|t| t.len()).sum();
            eprintln!(
                "[embed] {} texts, {tokens} tokens: {:.1} ms",
                texts.len(),
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(host.chunks_exact(h).map(unit).collect())
    }

    /// The token embedding rows of `ids` into `ws.x`: gathered on the host into pinned staging
    /// and copied in one transfer, then decoded on the device (`rows` is `0 .. ids.len()`); or
    /// read in place by `embed` when the backend has no pinned memory.
    fn embed_rows(&self, b: &B, ws: &mut EmbedWs<B>, ids: &[u32], rows: &[u32]) -> Result<()> {
        let table = &self.parents[self.embed.parent];
        let (Some(bytes), false) = (b.host_bytes(table), ws.staging.is_empty()) else {
            return b.embed(ids, &self.view(&self.embed), &mut ws.x);
        };
        let row = 2 * self.cfg.hidden;
        let slot = ws.passes % ws.staging.len();
        ws.passes += 1;
        // The device may still be copying the pass before last out of this buffer.
        match ws.copied[slot].take() {
            Some(Some(f)) => f.wait()?,
            Some(None) => b.synchronize()?,
            None => {}
        }
        let dst = b.host_bytes_mut(&mut ws.staging[slot]).expect("pinned staging");
        for (d, &id) in dst.chunks_exact_mut(row).zip(ids) {
            let at = (self.embed.row_begin + id as usize) * row;
            d.copy_from_slice(&bytes[at..at + row]);
        }
        b.copy(&ws.staging[slot], 0, &mut ws.tok, 0, (ids.len() * row).div_ceil(4))?;
        ws.copied[slot] = Some(b.fence()?);
        let n = ids.len();
        let view = WeightView {
            buf: &ws.tok,
            format: WeightFormat::Bf16,
            parent_rows: n,
            k: self.cfg.hidden,
            row_begin: 0,
            rows: n,
            act: ActPolicy::A16Only,
        };
        b.embed(rows, &view, &mut ws.x)
    }

    /// One pass over `texts` (fitting the workspace); their embeddings (final-norm last rows) go
    /// to rows `first ..` of `ws.feats`.
    fn pass(&self, b: &B, ws: &mut EmbedWs<B>, texts: &[&[u32]], first: usize) -> Result<()> {
        let c = &self.cfg;
        let (h, hd) = (c.hidden, c.head_dim);
        let n: usize = texts.iter().map(|t| t.len()).sum();
        let mut ids = Vec::with_capacity(n);
        let mut positions = Vec::with_capacity(n);
        let mut starts = Vec::with_capacity(texts.len() + 1);
        let mut ends = Vec::with_capacity(texts.len());
        for t in texts {
            starts.push(ids.len() as u32);
            positions.extend(0..t.len() as u32);
            ids.extend_from_slice(t);
            ends.push(ids.len() - 1);
        }
        starts.push(n as u32);
        let dst: Vec<u32> = (0..n as u32).collect();
        self.embed_rows(b, ws, &ids, &dst)?;
        b.rope_cos_sin(&positions, hd, c.rope_theta, &mut ws.rope)?;
        self.layers_over(b, ws, n, Attn::Causal(&starts), &[])?;
        // Each text's last row, normed, into its row of the call's embeddings.
        self.norm_rows(b, ws, &ends)?;
        let m = texts.len();
        let feats = ws.feats.as_mut().expect("allocated by the caller");
        b.copy(&ws.normed, 0, feats, first * h, m * h)
    }

    /// The decoder layers over the `n` rows of `ws.x` (embedded) with the rotary table in
    /// `ws.rope`; afterwards `ws.x` holds the last layer's residual stream (not normed).
    /// `visual`: rows whose DeepStack features are added after the first layers.
    fn layers_over(
        &self,
        b: &B,
        ws: &mut EmbedWs<B>,
        n: usize,
        attn: Attn<'_>,
        visual: &[VisualSpan<'_, B>],
    ) -> Result<()> {
        let c = &self.cfg;
        let (h, hd, eps) = (c.hidden, c.head_dim, c.eps);
        let qkv_shape = QkvRopeShape {
            rows: n,
            heads: c.heads,
            kv_heads: c.kv_heads,
            head_dim: hd,
            pool_rows: ws.rows,
            eps,
            kv: KvFormat::F32,
        };
        let seqs = SeqsAttnShape {
            tokens: n,
            heads: c.heads,
            kv_heads: c.kv_heads,
            head_dim: hd,
        };
        let dst: Vec<u32> = (0..n as u32).collect();
        let deep = visual.iter().map(|v| v.deepstack.len()).max().unwrap_or(0);
        let p = &self.params;
        b.rms_norm(&ws.x, &p[self.layers[0].attn_norm], &mut ws.hb, n, h, eps, NormKind::Plain)?;
        for (li, l) in self.layers.iter().enumerate() {
            b.linear(&ws.hb, &self.view(&l.qkv), &mut ws.qkv, n)?;
            b.qk_norm_rope_kv(
                &ws.qkv,
                &p[l.q_norm],
                &p[l.k_norm],
                &ws.rope,
                &mut ws.qn,
                &mut ws.k,
                &mut ws.v,
                &dst,
                qkv_shape,
            )?;
            match attn {
                Attn::Causal(starts) => b.attention_causal_seqs(&ws.qn, &ws.k, &ws.v, &mut ws.attn, starts, seqs)?,
                Attn::Prefix(list) => b.attention_prefix_seqs(&ws.qn, &ws.k, &ws.v, &mut ws.attn, list, seqs)?,
            }
            b.linear(&ws.attn, &self.view(&l.o), &mut ws.o, n)?;
            b.add_rms_norm(&mut ws.x, &ws.o, &p[l.ffn_norm], &mut ws.hb, n, h, eps, NormKind::Plain)?;
            b.linear_swiglu(&ws.hb, &self.view(&l.gate), &self.view(&l.up), &mut ws.g, n, &mut ws.gu)?;
            b.linear(&ws.g, &self.view(&l.down), &mut ws.o, n)?;
            let next = self.layers.get(li + 1);
            if li < deep {
                // DeepStack: the residual stream after this layer plus the layer's visual
                // features at the visual rows, then the next layer's norm.
                b.add(&mut ws.x, &ws.o, n * h)?;
                self.add_deepstack(b, ws, visual, li)?;
                if let Some(next) = next {
                    b.rms_norm(&ws.x, &p[next.attn_norm], &mut ws.hb, n, h, eps, NormKind::Plain)?;
                }
                continue;
            }
            match next {
                Some(next) => {
                    b.add_rms_norm(&mut ws.x, &ws.o, &p[next.attn_norm], &mut ws.hb, n, h, eps, NormKind::Plain)?
                }
                None => b.add(&mut ws.x, &ws.o, n * h)?,
            }
        }
        Ok(())
    }

    /// `x[visual rows] += deepstack[layer]` (in place): the rows are gathered, added to and
    /// scattered back (`ws.gu` and `ws.g` as scratch).
    fn add_deepstack(&self, b: &B, ws: &mut EmbedWs<B>, visual: &[VisualSpan<'_, B>], layer: usize) -> Result<()> {
        let h = self.cfg.hidden;
        let spans: Vec<&VisualSpan<'_, B>> = visual.iter().filter(|v| v.deepstack.len() > layer).collect();
        if spans.is_empty() {
            return Ok(());
        }
        let mut gather = Vec::with_capacity(spans.len());
        let mut feats = Vec::with_capacity(spans.len());
        let mut at = 0;
        for v in &spans {
            gather.push(CopySpec {
                src: &ws.x,
                src_offset: v.row * h,
                dst: 0,
                dst_offset: at,
                len: v.len * h,
            });
            feats.push(CopySpec {
                src: &v.deepstack[layer],
                src_offset: v.src * h,
                dst: 0,
                dst_offset: at,
                len: v.len * h,
            });
            at += v.len * h;
        }
        b.copy_batch(&mut [&mut ws.gu], &gather)?;
        b.copy_batch(&mut [&mut ws.g], &feats)?;
        b.add(&mut ws.gu, &ws.g, at)?;
        let mut back = Vec::with_capacity(spans.len());
        let mut at = 0;
        for v in &spans {
            back.push(CopySpec {
                src: &ws.gu,
                src_offset: at,
                dst: 0,
                dst_offset: v.row * h,
                len: v.len * h,
            });
            at += v.len * h;
        }
        b.copy_batch(&mut [&mut ws.x], &back)
    }

    /// Rows `rows` of `ws.x` through the final norm into `ws.normed` (in order).
    fn norm_rows(&self, b: &B, ws: &mut EmbedWs<B>, rows: &[usize]) -> Result<()> {
        let c = &self.cfg;
        let h = c.hidden;
        let ops: Vec<CopySpec<'_, B::Buffer>> = rows
            .iter()
            .enumerate()
            .map(|(i, &r)| CopySpec {
                src: &ws.x,
                src_offset: r * h,
                dst: 0,
                dst_offset: i * h,
                len: h,
            })
            .collect();
        b.copy_batch(&mut [&mut ws.last], &ops)?;
        b.rms_norm(
            &ws.last,
            &self.params[self.final_norm],
            &mut ws.normed,
            rows.len(),
            h,
            c.eps,
            NormKind::Plain,
        )
    }

    /// A pass of packed sequences that may continue shared prefixes and carry visual rows (see
    /// [`Forward`]); returns the final-normed hidden states of `f.outputs` (`[outputs, hidden]`,
    /// host). The pass must fit the workspace (at most [`Self::max_tokens`] rows and
    /// [`MAX_SEQS`] outputs); call [`Self::reserve`] first (or the buffers get memory of their
    /// own).
    pub fn forward(&self, b: &B, f: &Forward<'_, B>) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (h, hd) = (c.hidden, c.head_dim);
        let n = f.ids.len();
        self.reserve(b, &[])?;
        let mut guard = self
            .ws
            .lock()
            .map_err(|_| Error::Backend("qwen3 decoder workspace poisoned".into()))?;
        let ws = guard.as_mut().expect("reserved above");
        if n == 0 || n > ws.rows || f.positions.len() != n || f.outputs.len() > MAX_SEQS {
            return Err(Error::Shape(format!(
                "qwen3 decoder pass: {n} rows ({} positions, {} outputs; at most {} rows, {MAX_SEQS} outputs)",
                f.positions.len(),
                f.outputs.len(),
                ws.rows
            )));
        }
        if let Some(&id) = f.ids.iter().find(|&&id| id as usize >= c.vocab) {
            return Err(Error::Shape(format!("qwen3 decoder: id {id} past the vocabulary")));
        }
        let rope_past = f.rope.iter().any(|(r, t)| t.len() % hd != 0 || r + t.len() / hd > n);
        let visual_past = f.visual.iter().any(|v| v.row + v.len > n);
        if f.outputs.iter().any(|&r| r as usize >= n) || rope_past || visual_past {
            return Err(Error::Shape(
                "qwen3 decoder pass: output, rotary or visual rows past the pass".into(),
            ));
        }
        let dst: Vec<u32> = (0..n as u32).collect();
        self.embed_rows(b, ws, f.ids, &dst)?;
        if !f.visual.is_empty() {
            let ops: Vec<CopySpec<'_, B::Buffer>> = f
                .visual
                .iter()
                .map(|v| CopySpec {
                    src: v.embeds,
                    src_offset: v.src * h,
                    dst: 0,
                    dst_offset: v.row * h,
                    len: v.len * h,
                })
                .collect();
            b.copy_batch(&mut [&mut ws.x], &ops)?;
        }
        b.rope_cos_sin(f.positions, hd, c.rope_theta, &mut ws.rope)?;
        for (row, table) in f.rope {
            b.write_at(&mut ws.rope, row * hd, table)?;
        }
        self.layers_over(b, ws, n, Attn::Prefix(f.seqs), f.visual)?;
        let outs: Vec<usize> = f.outputs.iter().map(|&r| r as usize).collect();
        let mut host = vec![0f32; outs.len() * h];
        if !outs.is_empty() {
            self.norm_rows(b, ws, &outs)?;
            let mut all = vec![0f32; b.len(&ws.normed)];
            b.download(&ws.normed, &mut all)?;
            host.copy_from_slice(&all[..outs.len() * h]);
        }
        Ok(host)
    }
}

/// How a pass's rows attend.
#[derive(Clone, Copy)]
enum Attn<'a> {
    /// Sequence boundaries ([`Backend::attention_causal_seqs`]).
    Causal(&'a [u32]),
    /// Sequences over shared prefixes ([`Backend::attention_prefix_seqs`]).
    Prefix(&'a [PrefixSeq]),
}

/// Rows of a [`Qwen3Embed::forward`] pass whose input is a vision encoder's embeddings instead of
/// their tokens' (Qwen3-VL image tokens).
pub struct VisualSpan<'a, B: Backend> {
    /// The pass rows `row .. row + len`.
    pub row: usize,
    pub len: usize,
    /// `[.., hidden]` embeddings; rows `src .. src + len` are this span's.
    pub embeds: &'a B::Buffer,
    /// DeepStack: `deepstack[j]` (same layout as `embeds`) is added to the span's rows after
    /// decoder layer `j`.
    pub deepstack: &'a [B::Buffer],
    pub src: usize,
}

/// One pass of [`Qwen3Embed::forward`].
pub struct Forward<'a, B: Backend> {
    /// One token per row (visual rows' ids are placeholders their embeddings replace).
    pub ids: &'a [u32],
    /// Each row's rotary position (all axes alike: text).
    pub positions: &'a [u32],
    /// The sequences, covering every row in order (see [`PrefixSeq`]).
    pub seqs: &'a [PrefixSeq],
    /// Rows whose final-normed hidden state is returned, in order.
    pub outputs: &'a [u32],
    /// Rotary table rows the caller computed (MRoPE positions of image rows, see
    /// [`mrope_cos_sin_host`]): `(first row, [rows * head_dim])`, overriding `positions`.
    pub rope: &'a [(usize, Vec<f32>)],
    pub visual: &'a [VisualSpan<'a, B>],
}

/// The rotary table rows ([`Backend::rope_cos_sin`]'s layout: cos of the `head_dim / 2` pairs,
/// then sin) of MRoPE positions `(t, h, w)`, interleaved as Qwen3-VL's
/// `apply_interleaved_mrope`: pair `i` reads axis h when `i % 3 == 1` and `i < 3 * section[1]`,
/// w when `i % 3 == 2` and `i < 3 * section[2]`, else t; frequency `theta^(-2i / head_dim)`.
pub fn mrope_cos_sin_host(positions: &[[u32; 3]], head_dim: usize, theta: f32, section: [usize; 3]) -> Vec<f32> {
    let half = head_dim / 2;
    let mut out = vec![0f32; positions.len() * head_dim];
    let axis = |i: usize| {
        if i % 3 == 1 && i < 3 * section[1] {
            1
        } else if i % 3 == 2 && i < 3 * section[2] {
            2
        } else {
            0
        }
    };
    for (r, p) in positions.iter().enumerate() {
        for i in 0..half {
            let freq = f64::from(theta).powf(-2.0 * i as f64 / head_dim as f64);
            let (s, c) = (f64::from(p[axis(i)]) * freq).sin_cos();
            out[r * head_dim + i] = c as f32;
            out[r * head_dim + half + i] = s as f32;
        }
    }
    out
}

/// `v / |v|` (zeros stay zeros).
pub fn unit(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt() as f32;
    v.iter().map(|x| if norm > 0.0 { x / norm } else { 0.0 }).collect()
}

/// Cosine of two unit vectors (their dot product).
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn config_reads_the_hf_fields() {
        let v = json!({"hidden_size": 1024, "num_hidden_layers": 28, "num_attention_heads": 16,
                       "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 3072,
                       "vocab_size": 151669, "rope_theta": 1000000, "rms_norm_eps": 1e-6,
                       "rope_scaling": null});
        let c = EmbedConfig::from_json(&v).unwrap();
        assert_eq!((c.q_dim(), c.kv_dim(), c.ffn), (2048, 1024, 3072));
        assert_eq!(c.rope_theta, 1e6);
        let mut scaled = v.clone();
        scaled["rope_scaling"] = json!({"type": "yarn"});
        assert!(EmbedConfig::from_json(&scaled).is_err());
    }

    #[test]
    fn unit_normalizes() {
        let u = unit(&[3.0, 4.0]);
        assert!((u[0] - 0.6).abs() < 1e-6 && (u[1] - 0.8).abs() < 1e-6);
        assert_eq!(unit(&[0.0, 0.0]), vec![0.0, 0.0]);
        assert!((dot(&u, &u) - 1.0).abs() < 1e-6);
    }
}
