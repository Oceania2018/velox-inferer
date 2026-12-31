//! Qwen4-35B-A3B (`Qwen4MoeForCausalLM`) from ninfer's `.ninfer` artifact (docs/qwen4.md#artifact).
//!
//! The stack is Qwen3.5's MoE stack with hyper-connections around every mixer and FFN, QSA
//! indexer projections in the attention layers and a PLE block in one layer. ninfer keeps the
//! source parameters: every `1 + w` norm stores `w`, and the hyper-connection scales `1 / streams`
//! are not folded. Both are folded here, exactly (powers of two on bf16 words and FP8 row scales).

use velox_core::backend::{Backend, PleEmbedShape};
use velox_core::format::{align256, WeightFormat};
use velox_core::{ActPolicy, Error, ExpertMatrix, Result};
use velox_weights::{Artifact, ObjectKind};

use super::super::config::{MoeConfig, PleConfig, TextConfig};
use super::{
    expect, fuse, has_binding, load_proposal, werr, DenseFfn, Ffn, HcWeights, Layer, LayerHc,
    Loader, Mixer, MoeFfn, MtpWeights, PleTable, PleWeights, QsaWeights, TextWeights, WDesc,
};
use crate::experts::ExpertRecords;

/// Multiplies a bf16 word by a power of two (exact unless it under/overflows, which these
/// parameters never do).
fn bf16_scaled(word: u16, factor: f32) -> u16 {
    let x = f32::from_bits(u32::from(word) << 16) * factor;
    (x.to_bits() >> 16) as u16
}

impl<B: Backend> Loader<'_, B> {
    /// `name`'s whole parent object, with `edit(bytes, format, n, k)` applied before upload, as a
    /// parent of its own (keyed `id#tag`).
    fn matrix_edited(
        &mut self,
        name: &str,
        tag: &str,
        edit: impl FnOnce(&mut [u8], WeightFormat, usize, usize) -> Result<()>,
    ) -> Result<WDesc> {
        let (id, range) = self.binding(name)?;
        if range.is_some() {
            return Err(Error::Unsupported(format!(
                "{name}: edited matrices must be whole objects"
            )));
        }
        let key = format!("{id}#{tag}");
        let (parent, format, n, k) = match self.index.get(&key) {
            Some(&e) => e,
            None => {
                let obj = self
                    .art
                    .object(&id)
                    .ok_or_else(|| Error::Config(format!("missing object {id}")))?;
                let (fmt, n, k) = matrix_kind(&obj.kind, &id)?;
                let mut bytes = self.art.read_object(&id).map_err(werr)?;
                edit(&mut bytes, fmt, n, k)?;
                self.bytes += bytes.len() as u64;
                self.parents.push(self.b.upload_bytes(&bytes)?);
                let e = (self.parents.len() - 1, fmt, n, k);
                self.index.insert(key, e);
                e
            }
        };
        Ok(WDesc {
            parent,
            format,
            n,
            k,
            row_begin: 0,
            rows: n,
            act: self.policy(name),
        })
    }

    /// `name` times `factor` (a power of two): FP8 row scales, every bf16 word, or the f16 block
    /// scales of GGML Q8_0 / Q4_K / Q6_K (GGUF imports; a scale that turns subnormal is rounded).
    fn matrix_scaled(&mut self, name: &str, factor: f32) -> Result<WDesc> {
        self.matrix_edited(name, &format!("x{factor}"), |bytes, fmt, n, k| {
            if let WeightFormat::Ggml(t) = fmt {
                let shift = (1.0 / factor).log2();
                if shift.fract() != 0.0 || !(1.0..16.0).contains(&shift) {
                    return Err(Error::Unsupported(format!(
                        "{name}: scaling GGML blocks by {factor}"
                    )));
                }
                let len = t.row_bytes(k) * n;
                return crate::ggml_extra::scale_pow2_counted(
                    name,
                    t.gguf_id(),
                    &mut bytes[..len],
                    shift as u16,
                );
            }
            let words = match fmt {
                WeightFormat::Fp8RowBf16 => align256(n * k)..align256(n * k) + 2 * n,
                WeightFormat::Bf16 => 0..2 * n * k,
                other => {
                    return Err(Error::Unsupported(format!(
                        "{name}: scaling a {} matrix",
                        other.name()
                    )))
                }
            };
            for w in bytes[words].chunks_exact_mut(2) {
                let v = bf16_scaled(u16::from_le_bytes([w[0], w[1]]), factor);
                w.copy_from_slice(&v.to_le_bytes());
            }
            Ok(())
        })
    }

    /// A `1 + w` norm stored as `w`, uploaded as `1 + w`.
    fn offset_param(&mut self, name: &str, elements: usize) -> Result<usize> {
        let values: Vec<f32> = self
            .host_param(name, elements)?
            .into_iter()
            .map(|w| 1.0 + w)
            .collect();
        self.bytes += 4 * values.len() as u64;
        self.params.push(self.b.upload(&values)?);
        Ok(self.params.len() - 1)
    }

    /// One hyper-connection mixer under `p` (`.../attention_hc`, `.../moe_hc`, `.../final_hc`).
    fn hc(&mut self, cfg: &TextConfig, p: &str, inject: bool) -> Result<HcWeights> {
        let q = cfg.qwen4.as_ref().expect("Qwen4 config");
        let (wide, s) = (cfg.wide(), q.streams as f32);
        let down = self.matrix_scaled(&format!("{p}/down"), 1.0 / s)?;
        let up = self.matrix(&format!("{p}/up"))?;
        if (down.rows, down.k, up.rows, up.k) != (q.hc_rank, wide, wide, q.hc_rank) {
            return Err(Error::Config(format!("{p}: hyper-connection shapes")));
        }
        let inject = if inject {
            let d = self.matrix_scaled(&format!("{p}/inject"), 1.0 / s)?;
            expect(&format!("{p}/inject"), d.rows, q.streams)?;
            Some(d)
        } else {
            None
        };
        Ok(HcWeights {
            norm: self.offset_param(&format!("{p}/norm"), wide)?,
            down,
            up,
            inject,
        })
    }

    /// A layer's routed experts from ninfer's batched NVFP4 objects (`[experts, rows, k]`,
    /// `batched_block_scale_k16_m128x4_v1`): gate and up are the two row halves of one batched
    /// `[experts, 2 width, hidden]` object (each expert's halves share its divisor), down is a
    /// whole `[experts, hidden, width]` object. Every expert becomes a `[gate | up | down]` record
    /// of 2-D NVFP4 payloads; the records go to device memory when `device`.
    fn batched_experts(
        &mut self,
        p: &dyn Fn(&str) -> String,
        m: &MoeConfig,
        hidden: usize,
        device: bool,
    ) -> Result<usize> {
        let (e, wi, h) = (m.experts, m.intermediate, hidden);
        let gu = self.batched_parts(&p("moe/experts/gate"), &p("moe/experts/up"), e, 2 * wi, h)?;
        let (did, _) = self.binding(&p("moe/experts/down"))?;
        let down = BatchedNvfp4::read(self.art, &did, e, h, wi)?;
        // The artifact's calibrated policies (gate and up share x's divisor, down has its own);
        // VELOX_MOE_NO_A4 holds the experts' activations to A8 or better.
        let (mut act, mut down_act) = (
            self.policy(&p("moe/experts/gate"))
                .meet(self.policy(&p("moe/experts/up"))),
            self.policy(&p("moe/experts/down")),
        );
        if std::env::var_os("VELOX_MOE_NO_A4").is_some() {
            act = act.meet(ActPolicy::AllowA8);
            down_act = down_act.meet(ActPolicy::AllowA8);
        }
        // Each matrix 256-aligned in its record and each record in its bank: a 128-byte weight read
        // of an expert at an odd 16 bytes straddles two cache lines.
        let al = |x: usize| x.div_ceil(256) * 256;
        let (g_bytes, d_bytes) = (
            WeightFormat::Nvfp4.payload_bytes(wi, h),
            WeightFormat::Nvfp4.payload_bytes(h, wi),
        );
        let offsets = [0, al(g_bytes), 2 * al(g_bytes)];
        let record_bytes = al(offsets[2] + d_bytes);
        let mut bytes = vec![0u8; e * record_bytes];
        for x in 0..e {
            let rec = &mut bytes[x * record_bytes..(x + 1) * record_bytes];
            gu.write_rows(x, 0, wi, &mut rec[offsets[0]..offsets[0] + g_bytes]);
            gu.write_rows(x, wi, wi, &mut rec[offsets[1]..offsets[1] + g_bytes]);
            down.write_rows(x, 0, h, &mut rec[offsets[2]..offsets[2] + d_bytes]);
        }
        let records = if device {
            self.bytes += bytes.len() as u64;
            self.b.upload_bytes(&bytes)?
        } else {
            self.host_bytes += bytes.len() as u64;
            self.b.upload_bytes_host(&bytes)?
        };
        let mat = |offset, rows, k| ExpertMatrix {
            format: WeightFormat::Nvfp4,
            offset,
            rows,
            k,
        };
        self.experts.push(ExpertRecords {
            records,
            held: e,
            record_bytes,
            gate: mat(0, wi, h),
            up: mat(offsets[1], wi, h),
            down: mat(offsets[2], h, wi),
            on_device: device,
            act,
            down_act,
        });
        Ok(self.experts.len() - 1)
    }

    /// The batched object behind `gate` and `up` (rows `0..rows/2` and `rows/2..rows` of every
    /// expert, as ninfer binds them), checked part by part.
    fn batched_parts(
        &self,
        gate: &str,
        up: &str,
        e: usize,
        rows: usize,
        k: usize,
    ) -> Result<BatchedNvfp4> {
        let mut id = None;
        for (name, half) in [(gate, 0usize), (up, 1)] {
            let b = &self.art.directory["bindings"][name];
            let parts = b["parts"]
                .as_array()
                .ok_or_else(|| Error::Config(format!("{name}: expected per-expert parts")))?;
            if parts.len() != e {
                return Err(Error::Config(format!("{name}: {} parts", parts.len())));
            }
            let per = (rows / 2 * k) as u64;
            for (x, part) in parts.iter().enumerate() {
                let pid = part["object"].as_str().unwrap_or_default();
                let at = (2 * x as u64 + half as u64) * per;
                if *id.get_or_insert(pid) != pid
                    || part["range"][0].as_u64() != Some(at)
                    || part["range"][1].as_u64() != Some(at + per)
                {
                    return Err(Error::Unsupported(format!(
                        "{name}: part {x} is not row half {half} of expert {x}"
                    )));
                }
            }
        }
        let id = id.ok_or_else(|| Error::Config(format!("{gate}: no parts")))?;
        BatchedNvfp4::read(self.art, id, e, rows, k)
    }

    /// The PLE table (every shard of `{p}/ple/table`) in system RAM the device reads directly,
    /// each shard's exact decode table, and the hash controls.
    fn ple_table(&mut self, cfg: &PleConfig, p: &str) -> Result<PleTable<B>> {
        let name = format!("{p}/ple/table");
        let parts = self.art.directory["bindings"][&name]["parts"]
            .as_array()
            .cloned()
            .ok_or_else(|| Error::Config(format!("{name}: no parts")))?;
        if parts.len() != cfg.shards {
            return Err(Error::Config(format!(
                "{name}: {} shards, config implies {}",
                parts.len(),
                cfg.shards
            )));
        }
        let row_bytes = cfg.row_dim / 2 + cfg.row_dim / 16;
        let rows_per_page = 4096 / row_bytes;
        let pages = cfg.shard_rows.div_ceil(rows_per_page);
        // Each shard: its pages, then its f32 divisor; shards start 4 KiB-aligned.
        let shard_bytes = pages * 4096 + 4;
        let shard_stride = shard_bytes.div_ceil(4096) * 4096;
        let mut spans = Vec::with_capacity(parts.len());
        for (s, part) in parts.iter().enumerate() {
            let id = part["object"].as_str().unwrap_or_default();
            let obj = self
                .art
                .object(id)
                .ok_or_else(|| Error::Config(format!("missing object {id}")))?;
            match &obj.kind {
                ObjectKind::Tensor {
                    shape,
                    format,
                    layout,
                } if format == "nf4_g16_e4m3fn"
                    && layout == "row_paged_g16_4k_v1"
                    && shape[..] == [cfg.shard_rows as u64, cfg.row_dim as u64]
                    && obj.bytes == shard_bytes as u64 => {}
                other => {
                    return Err(Error::Unsupported(format!(
                        "{name} shard {s}: {other:?} ({} bytes)",
                        obj.bytes
                    )))
                }
            }
            spans.push(obj.offset);
        }
        let total = shard_stride * spans.len();
        // A page cache instead of the whole table when the options ask for less than the table
        // (see `ple_tier`).
        let opts = super::super::ple_tier::ple_tier_options();
        let mut paging = PleEmbedShape {
            tokens: 1,
            heads_per_ngram: cfg.heads_per_ngram,
            row_dim: cfg.row_dim,
            eos: cfg.eos,
            shards: cfg.shards,
            shard_rows: cfg.shard_rows,
            shard_stride,
            rows_per_page,
            row_bytes,
            page_map_bytes: 0,
            cache_pages: 0,
        };
        let cache_mib = if opts.cache_mib > 0 && opts.cache_mib < super::super::ple_tier::MIN_CACHE_MIB {
            eprintln!(
                "ple cache: {} MiB is below the {} MiB minimum; using the minimum",
                opts.cache_mib,
                super::super::ple_tier::MIN_CACHE_MIB
            );
            super::super::ple_tier::MIN_CACHE_MIB
        } else {
            opts.cache_mib
        };
        if cache_mib > 0 && (cache_mib << 20) < total {
            paging.page_map_bytes = paging.page_map_bytes_for();
            paging.cache_pages = (cache_mib << 20) / 4096;
        }
        if paging.page_map_bytes > 0 {
            return self.ple_table_paged(cfg, &spans, pages, paging, opts.profile);
        }
        let mut table = self.b.alloc_host(total.div_ceil(4))?;
        let mut divisors = Vec::with_capacity(spans.len());
        let art = self.art;
        let mut fill = |bytes: &mut [u8]| -> Result<()> {
            // Shards are read in parallel: 11 GB from the page cache or the disk.
            let chunks: Vec<(&u64, &mut [u8])> =
                spans.iter().zip(bytes.chunks_mut(shard_stride)).collect();
            let per = chunks.len().div_ceil(16).max(1);
            let mut groups: Vec<Vec<(&u64, &mut [u8])>> = Vec::new();
            let mut it = chunks.into_iter().peekable();
            while it.peek().is_some() {
                groups.push(it.by_ref().take(per).collect());
            }
            std::thread::scope(|scope| -> Result<()> {
                let jobs: Vec<_> = groups
                    .into_iter()
                    .map(|g| {
                        scope.spawn(move || -> Result<()> {
                            for (&off, dst) in g {
                                art.read_range(off, &mut dst[..shard_bytes]).map_err(werr)?;
                            }
                            Ok(())
                        })
                    })
                    .collect();
                for j in jobs {
                    j.join()
                        .map_err(|_| Error::Backend("PLE table reader panicked".into()))??;
                }
                Ok(())
            })?;
            for s in 0..spans.len() {
                let at = s * shard_stride + pages * 4096;
                divisors.push(f32::from_le_bytes(
                    bytes[at..at + 4].try_into().expect("4 bytes"),
                ));
            }
            Ok(())
        };
        match self.b.host_bytes_mut(&mut table) {
            Some(bytes) => fill(bytes)?,
            None => {
                let mut v = vec![0u8; total];
                fill(&mut v)?;
                table = self.b.upload_bytes_host(&v)?;
            }
        }
        self.host_bytes += total as u64;
        let (lut, words) = self.ple_lut_ctl(cfg, &divisors)?;
        let ctl: Vec<f32> = words
            .iter()
            .flat_map(|w| [f32::from_bits(*w as u32), f32::from_bits((*w >> 32) as u32)])
            .collect();
        self.bytes += 4 * (lut.len() + ctl.len()) as u64;
        Ok(PleTable {
            table,
            lut: self.b.upload(&lut)?,
            ctl: self.b.upload(&ctl)?,
            shard_stride,
            rows_per_page,
            row_bytes,
            tier: None,
        })
    }

    /// The PLE table as a page cache in system RAM over the table in the artifact's files: the
    /// page map, then `paging.cache_pages` slots (see `ple_tier`).
    fn ple_table_paged(
        &mut self,
        cfg: &PleConfig,
        spans: &[u64],
        pages: usize,
        paging: PleEmbedShape,
        profile: Option<std::path::PathBuf>,
    ) -> Result<PleTable<B>> {
        use super::super::ple_tier::{PleHash, PleSource, PleTier};
        let mut divisors = Vec::with_capacity(spans.len());
        for &off in spans {
            let mut d = [0u8; 4];
            self.art.read_range(off + (pages * 4096) as u64, &mut d).map_err(werr)?;
            divisors.push(f32::from_le_bytes(d));
        }
        let (lut, words) = self.ple_lut_ctl(cfg, &divisors)?;
        let heads = cfg.heads();
        let hash = PleHash {
            m: [words[0], words[1], words[2]],
            vocab: words[3..3 + heads].to_vec(),
            offset: words[3 + heads..3 + 2 * heads].to_vec(),
            heads_per_ngram: cfg.heads_per_ngram,
            eos: cfg.eos,
            rows: (cfg.shards * cfg.shard_rows) as u64,
        };
        let src = PleSource {
            files: self.art.files.clone(),
            shard_offsets: spans.to_vec(),
            shard_rows: cfg.shard_rows,
            rows_per_page: paging.rows_per_page,
        };
        let bytes = paging.page_map_bytes + paging.cache_pages * 4096;
        let mut table = self.b.alloc_host(bytes.div_ceil(4))?;
        let Some(host) = self.b.host_bytes_mut(&mut table) else {
            return Err(Error::Unsupported(
                "PLE page cache: the backend has no host memory the device reads".into(),
            ));
        };
        // SAFETY: the buffer moves into the returned PleTable next to the tier, and pinned host
        // memory never moves; the tier writes it only from its calls (it has no Drop that would).
        let tier = unsafe {
            PleTier::new(host, &paging, hash, src, profile, self.art.artifact_id)?
        };
        eprintln!(
            "ple cache: {:.2} GiB of the {:.2} GiB n-gram table in system RAM ({} pages), the rest read from disk",
            (paging.cache_pages * 4096) as f64 / (1u64 << 30) as f64,
            (paging.table_pages() * 4096) as f64 / (1u64 << 30) as f64,
            paging.cache_pages
        );
        self.host_bytes += bytes as u64;
        let ctl: Vec<f32> = words
            .iter()
            .flat_map(|w| [f32::from_bits(*w as u32), f32::from_bits((*w >> 32) as u32)])
            .collect();
        self.bytes += 4 * (lut.len() + ctl.len()) as u64;
        Ok(PleTable {
            table,
            lut: self.b.upload(&lut)?,
            ctl: self.b.upload(&ctl)?,
            shard_stride: paging.shard_stride,
            rows_per_page: paging.rows_per_page,
            row_bytes: paging.row_bytes,
            tier: Some(tier),
        })
    }

    /// Each shard's decode table (`[shards, 127, 16]`) and the hash controls as u64 words
    /// (3 multipliers, then each head's vocabulary size, then its row offset).
    fn ple_lut_ctl(&self, cfg: &PleConfig, divisors: &[f32]) -> Result<(Vec<f32>, Vec<u64>)> {
        let mut lut = Vec::with_capacity(divisors.len() * 127 * 16);
        for d in divisors {
            lut.extend(velox_core::format::nf4_lut(*d)?);
        }
        // ninfer's hash controls: 35 little-endian i64 = 3 multipliers, 16 vocabulary sizes and
        // 16 row offsets.
        let raw = self
            .art
            .read_object("resource/text/ple_hash_controls")
            .map_err(werr)?;
        let heads = cfg.heads();
        if raw.len() != 8 * (3 + 2 * heads) {
            return Err(Error::Config(format!(
                "ple_hash_controls: {} bytes for {heads} heads",
                raw.len()
            )));
        }
        let words: Vec<u64> = raw
            .chunks_exact(8)
            .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
            .collect();
        let reach = (0..heads)
            .map(|h| words[3 + heads + h] + words[3 + h])
            .max()
            .unwrap_or(0);
        if reach > (cfg.shards * cfg.shard_rows) as u64 {
            return Err(Error::Config(format!(
                "PLE hash heads reach row {reach}, the table has {}",
                cfg.shards * cfg.shard_rows
            )));
        }
        Ok((lut, words))
    }
}

fn matrix_kind(kind: &ObjectKind, id: &str) -> Result<(WeightFormat, usize, usize)> {
    match kind {
        ObjectKind::Tensor {
            shape,
            format,
            layout,
        } if shape.len() == 2 => Ok((
            WeightFormat::from_names(format, layout)?,
            shape[0] as usize,
            shape[1] as usize,
        )),
        other => Err(Error::Config(format!(
            "object {id} is not a matrix: {other:?}"
        ))),
    }
}

/// A `[experts, rows, k]` NVFP4 object read whole: codes `[experts][rows][k / 2]`, then (256-aligned)
/// every expert's swizzled scale plane `[experts][rows * k / 16]`, then one f32 divisor per expert.
struct BatchedNvfp4 {
    bytes: Vec<u8>,
    rows: usize,
    k: usize,
    experts: usize,
}

impl BatchedNvfp4 {
    fn read(art: &Artifact, id: &str, experts: usize, rows: usize, k: usize) -> Result<Self> {
        let obj = art
            .object(id)
            .ok_or_else(|| Error::Config(format!("missing object {id}")))?;
        match &obj.kind {
            ObjectKind::Tensor {
                shape,
                format,
                layout,
            } if format == "nvfp4"
                && layout == "batched_block_scale_k16_m128x4_v1"
                && shape[..] == [experts as u64, rows as u64, k as u64] => {}
            other => {
                return Err(Error::Unsupported(format!(
                    "object {id}: {other:?}, expected batched NVFP4 [{experts}, {rows}, {k}]"
                )))
            }
        }
        if rows % 128 != 0 || k % 64 != 0 {
            return Err(Error::Shape(format!("batched NVFP4 [{rows}, {k}]")));
        }
        let want = align256(experts * rows * k / 2) + experts * rows * k / 16 + 4 * experts;
        if obj.bytes as usize != want {
            return Err(Error::Config(format!(
                "object {id}: {} bytes, batched NVFP4 layout implies {want}",
                obj.bytes
            )));
        }
        Ok(BatchedNvfp4 {
            bytes: art.read_object(id).map_err(werr)?,
            rows,
            k,
            experts,
        })
    }

    /// Rows `r0 .. r0 + n` (whole 128-row tiles) of expert `x` as a 2-D NVFP4 payload into `out`
    /// (`WeightFormat::Nvfp4.payload_bytes(n, k)` bytes): the swizzle keeps row tiles outermost,
    /// so the rows' codes and scales are contiguous, and the expert's divisor applies.
    fn write_rows(&self, x: usize, r0: usize, n: usize, out: &mut [u8]) {
        let (rows, k, e) = (self.rows, self.k, self.experts);
        debug_assert!(r0 % 128 == 0 && n % 128 == 0 && r0 + n <= rows);
        let codes = x * rows * k / 2 + r0 * k / 2;
        let scale_plane = align256(e * rows * k / 2);
        let scales = scale_plane + x * rows * k / 16 + r0 * k / 16;
        let divisor = scale_plane + e * rows * k / 16 + 4 * x;
        let (cb, sb) = (n * k / 2, n * k / 16);
        out[..cb].copy_from_slice(&self.bytes[codes..codes + cb]);
        let so = align256(cb);
        out[cb..so].fill(0);
        out[so..so + sb].copy_from_slice(&self.bytes[scales..scales + sb]);
        out[so + sb..so + sb + 4].copy_from_slice(&self.bytes[divisor..divisor + 4]);
    }
}

/// Loads every `text/` parameter of a Qwen4 artifact (and the MTP predictor when `mtp`).
/// Routed experts go to device memory when `experts_on_device`.
pub(super) fn load<B: Backend>(
    b: &B,
    art: &Artifact,
    cfg: &TextConfig,
    mtp: bool,
    host: &[String],
    experts_on_device: bool,
    mut progress: impl FnMut(&str),
) -> Result<TextWeights<B>> {
    let q = cfg
        .qwen4
        .as_ref()
        .ok_or_else(|| Error::Config("not a Qwen4 config".into()))?;
    let mut l = Loader::new(b, art);
    l.host = host.to_vec();
    let embed = l.matrix("text/token_embedding")?;
    let head = l.matrix("text/output_head")?;
    if embed.k != cfg.hidden || head.k != cfg.hidden || head.rows != cfg.vocab {
        return Err(Error::Config(
            "embedding/head shapes do not match the config".into(),
        ));
    }
    let final_hc = l.hc(cfg, "text/final_hc", false)?;
    let ple_table = match &q.ple {
        Some(pc) => Some(l.ple_table(pc, &format!("text/layers/{}", pc.layer))?),
        None => None,
    };
    let mut layers = Vec::with_capacity(cfg.layers.len());
    for (i, _) in cfg.layers.iter().enumerate() {
        let p = |s: &str| format!("text/layers/{i}/{s}");
        let layer = load_layer(&mut l, cfg, &p, experts_on_device, q.ple.map(|pc| pc.layer) == Some(i))?;
        layers.push(layer);
        progress(&format!(
            "layer {}/{} ({:.1} GB)",
            i + 1,
            cfg.layers.len(),
            l.bytes as f64 / 1e9
        ));
    }
    let mtp = if mtp {
        load_mtp(&mut l, cfg, experts_on_device)?
    } else {
        None
    };
    let (rounded, scales) = crate::ggml_extra::take_rounding();
    if rounded > 0 {
        eprintln!(
            "hyper-connection 1/{} fold: {rounded} of {scales} GGML block scales rounded (subnormal f16)",
            q.streams
        );
    }
    let proposal = load_proposal(&mut l, art, cfg)?;
    Ok(TextWeights {
        final_norm: final_hc.norm,
        parents: l.parents,
        params: l.params,
        experts: l.experts,
        embed,
        head,
        layers,
        mtp,
        proposal,
        final_hc: Some(final_hc),
        ple_table,
        bytes: l.bytes,
        host_bytes: l.host_bytes,
    })
}

fn load_layer<B: Backend>(
    l: &mut Loader<'_, B>,
    cfg: &TextConfig,
    p: &dyn Fn(&str) -> String,
    experts_on_device: bool,
    ple: bool,
) -> Result<Layer> {
    let attn = l.hc(cfg, &p("attention_hc"), true)?;
    let ffn_hc = l.hc(cfg, &p("moe_hc"), true)?;
    let mixer = if has_binding(l.art, &p("gdn/query")) {
        load_gdn(l, cfg, p)?
    } else {
        load_qsa_attention(l, cfg, p)?
    };
    let ple = if ple { Some(load_ple(l, cfg, p)?) } else { None };
    let m = cfg
        .moe()
        .ok_or_else(|| Error::Config("Qwen4 without MoE".into()))?;
    let ffn = Ffn::Moe(load_moe(l, cfg, p, m, experts_on_device)?);
    Ok(Layer {
        input_norm: attn.norm,
        post_norm: ffn_hc.norm,
        mixer,
        ffn,
        hc: Some(LayerHc {
            attn,
            ffn: ffn_hc,
            ple,
        }),
    })
}

fn load_gdn<B: Backend>(
    l: &mut Loader<'_, B>,
    cfg: &TextConfig,
    p: &dyn Fn(&str) -> String,
) -> Result<Mixer> {
    let qkv = l.runs_of(&[&p("gdn/query"), &p("gdn/key"), &p("gdn/value")])?;
    let ab = l.runs_of(&[&p("gdn/a_projection"), &p("gdn/b_projection")])?;
    let z = l.matrix(&p("gdn/z"))?;
    let out = l.matrix(&p("gdn/output"))?;
    expect(&p("gdn qkv"), qkv.rows(), cfg.gdn_qkv())?;
    expect(&p("gdn ab"), ab.rows(), 2 * cfg.gdn_v_heads)?;
    expect(&p("gdn z"), z.rows, cfg.gdn_v())?;
    let qkvz = qkv.single().and_then(|q| fuse(&[q, &z]));
    Ok(Mixer::Gdn {
        qkv,
        z,
        qkvz,
        ab,
        out,
        conv: l.param(&p("gdn/convolution"), cfg.conv_width * cfg.gdn_qkv())?,
        a_log: l.param(&p("gdn/a_log"), cfg.gdn_v_heads)?,
        dt_bias: l.param(&p("gdn/dt_bias"), cfg.gdn_v_heads)?,
        // The GDN head norm is a plain gamma in Qwen4.
        norm: l.param(&p("gdn/norm"), cfg.gdn_v_dim)?,
    })
}

/// QSA attention: ninfer's fused parent holds key | value | index_key | query | output_gate |
/// index_query, so `fused` covers all six (its q/k norms stay `1 + w`, applied as offsets).
fn load_qsa_attention<B: Backend>(
    l: &mut Loader<'_, B>,
    cfg: &TextConfig,
    p: &dyn Fn(&str) -> String,
) -> Result<Mixer> {
    let qc = cfg.qwen4.as_ref().expect("Qwen4 config").qsa;
    let query = l.matrix(&p("attention/query"))?;
    let gate = l.matrix(&p("attention/output_gate"))?;
    let key = l.matrix(&p("attention/key"))?;
    let value = l.matrix(&p("attention/value"))?;
    let index_key = l.matrix(&p("attention/index_key"))?;
    let index_query = l.matrix(&p("attention/index_query"))?;
    expect(&p("attention query"), query.rows, cfg.q_dim())?;
    expect(&p("attention gate"), gate.rows, cfg.q_dim())?;
    expect(&p("attention key"), key.rows, cfg.kv_dim())?;
    expect(&p("attention value"), value.rows, cfg.kv_dim())?;
    expect(&p("attention index_key"), index_key.rows, qc.dim)?;
    expect(&p("attention index_query"), index_query.rows, qc.heads * qc.dim)?;
    let fused = fuse(&[&query, &gate, &key, &value, &index_key, &index_query]);
    Ok(Mixer::Attention {
        query,
        gate,
        key,
        value,
        fused,
        output: l.matrix(&p("attention/output"))?,
        q_norm: l.param(&p("attention/query_norm"), cfg.head_dim)?,
        k_norm: l.param(&p("attention/key_norm"), cfg.head_dim)?,
        qsa: Some(QsaWeights {
            index_key,
            index_query,
            index_key_norm: l.offset_param(&p("attention/index_key_norm"), qc.dim)?,
            index_query_norm: l.offset_param(&p("attention/index_query_norm"), qc.dim)?,
        }),
    })
}

fn load_ple<B: Backend>(
    l: &mut Loader<'_, B>,
    cfg: &TextConfig,
    p: &dyn Fn(&str) -> String,
) -> Result<PleWeights> {
    let pc = cfg
        .qwen4
        .as_ref()
        .and_then(|q| q.ple)
        .expect("PLE config");
    let wide = cfg.wide();
    let key = l.matrix(&p("ple/key"))?;
    let value = l.matrix(&p("ple/value"))?;
    if (key.rows, key.k, value.rows, value.k) != (wide, pc.embed_dim(), cfg.hidden, pc.embed_dim())
    {
        return Err(Error::Config(format!("{}: PLE projection shapes", p("ple"))));
    }
    Ok(PleWeights {
        key_value: fuse(&[&key, &value]),
        key,
        value,
        norm_key: l.offset_param(&p("ple/norm_key"), wide)?,
        norm_query: l.offset_param(&p("ple/norm_query"), wide)?,
        norm_conv: l.offset_param(&p("ple/norm_conv"), wide)?,
        conv: l.param(&p("ple/convolution"), pc.conv_width * wide)?,
    })
}

fn load_moe<B: Backend>(
    l: &mut Loader<'_, B>,
    cfg: &TextConfig,
    p: &dyn Fn(&str) -> String,
    m: &MoeConfig,
    experts_on_device: bool,
) -> Result<MoeFfn> {
    let router = l.matrix(&p("moe/router"))?;
    let shared_score = l.matrix(&p("moe/shared_score"))?;
    expect(&p("moe/router"), router.rows, m.experts)?;
    expect(&p("moe/shared_score"), shared_score.rows, 1)?;
    // ninfer binds each role as one batched NVFP4 object; GGUF imports bind GGML experts one by
    // one (`moe/experts/{e}/{role}`).
    let experts = if has_binding(l.art, &p("moe/experts/0/gate")) {
        l.expert_records(p, m, cfg.hidden, experts_on_device)?
    } else {
        l.batched_experts(p, m, cfg.hidden, experts_on_device)?
    };
    let shared = |s: &str| p(&format!("moe/shared/{s}"));
    let (gate, up, down) = (
        l.matrix(&shared("gate"))?,
        l.matrix(&shared("up"))?,
        l.matrix(&shared("down"))?,
    );
    expect(&shared("gate"), gate.rows, m.shared_intermediate)?;
    expect(&shared("down"), down.rows, cfg.hidden)?;
    Ok(MoeFfn {
        router_score: fuse(&[&router, &shared_score]),
        router,
        shared_score,
        experts,
        shared: DenseFfn {
            gate_up: fuse(&[&gate, &up]),
            gate,
            up,
            down,
            prefill: None,
        },
    })
}

/// The MTP predictor (`mtp/`): stem norms (`1 + w`), `fc_embedding` and `fc_hidden`, one QSA
/// layer with its hyper-connections, and its final mixer. Embedding and head are the target's.
fn load_mtp<B: Backend>(
    l: &mut Loader<'_, B>,
    cfg: &TextConfig,
    experts_on_device: bool,
) -> Result<Option<MtpWeights>> {
    if !has_binding(l.art, "mtp/fc_hidden") {
        return Ok(None);
    }
    let p = |s: &str| format!("mtp/layers/0/{s}");
    let fc_embedding = l.matrix("mtp/fc_embedding")?;
    let fc_hidden = l.matrix("mtp/fc_hidden")?;
    let embedding_norm = l.offset_param("mtp/pre_fc_embedding_norm", cfg.hidden)?;
    let hidden_norm = l.offset_param("mtp/pre_fc_hidden_norm", cfg.wide())?;
    let final_hc = l.hc(cfg, "mtp/final_hc", false)?;
    let layer = load_layer(l, cfg, &p, experts_on_device, false)?;
    Ok(Some(MtpWeights {
        input_projection: fc_hidden,
        embedding_norm,
        hidden_norm,
        final_norm: final_hc.norm,
        layer,
        qwen4: Some(super::MtpQwen4 {
            fc_embedding,
            final_hc,
        }),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_scaling_by_a_power_of_two_is_exact() {
        for &x in &[1.0f32, -3.5, 0.0078125, 1.0e-20, 65504.0] {
            let w = (x.to_bits() >> 16) as u16;
            let y = f32::from_bits(u32::from(bf16_scaled(w, 0.25)) << 16);
            assert_eq!(y, f32::from_bits(u32::from(w) << 16) * 0.25);
        }
    }

    #[test]
    fn batched_rows_become_2d_payloads() {
        // 2 experts of [256, 64]: codes, aligned scale planes, divisors.
        let (e, rows, k) = (2usize, 256usize, 64usize);
        let codes = e * rows * k / 2;
        let plane = align256(codes);
        let mut bytes = vec![0u8; plane + e * rows * k / 16 + 4 * e];
        for (i, b) in bytes.iter_mut().enumerate().take(codes) {
            *b = (i % 251) as u8;
        }
        for i in 0..e * rows * k / 16 {
            bytes[plane + i] = (i % 127) as u8;
        }
        let div = plane + e * rows * k / 16;
        bytes[div..div + 4].copy_from_slice(&2.0f32.to_le_bytes());
        bytes[div + 4..div + 8].copy_from_slice(&3.0f32.to_le_bytes());
        let b = BatchedNvfp4 {
            bytes,
            rows,
            k,
            experts: e,
        };
        let n = 128;
        let mut out = vec![0u8; WeightFormat::Nvfp4.payload_bytes(n, k)];
        b.write_rows(1, 128, n, &mut out);
        let c0 = rows * k / 2 + 128 * k / 2;
        assert_eq!(out[0], (c0 % 251) as u8);
        let so = align256(n * k / 2);
        let s0 = rows * k / 16 + 128 * k / 16;
        assert_eq!(out[so], (s0 % 127) as u8);
        let d = &out[so + n * k / 16..];
        assert_eq!(f32::from_le_bytes(d[..4].try_into().unwrap()), 3.0);
    }
}
