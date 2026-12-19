//! The block drafter speculative decoding uses: `--drafter dflash2|dspine` (default dflash2),
//! `--draft-artifact <.vi>` (where its component lives; default the model artifact) and
//! `--draft-window <n>` (context rows it attends to, at most the trained window; fewer rows shrink
//! every lane's drafter rings; 0: the trained window) and `--draft-vocab full|draft` (DSpine:
//! propose over the target's full output head, the default, or its draft vocabulary head) and
//! `--draft-kv auto|f32|bf16|fp8|nvfp4` (storage of the drafter's context rings; auto: NVFP4 for
//! DSpine, f32 for DFlash2).

use velox_core::{Backend, Error, KvFormat, Result};
use velox_models::qwen3_5::{DFlashModel, DraftKind};
use velox_weights::Artifact;

use crate::args::Args;

pub struct DraftSource {
    pub kind: DraftKind,
    /// DSpine was asked for: a missing component is an error (a missing DFlash2 falls back to MTP).
    explicit: bool,
    art: Option<Artifact>,
    window: Option<usize>,
    full_head: bool,
    /// Context ring format; None: the drafter kind's default.
    ctx_format: Option<KvFormat>,
}

impl DraftSource {
    pub fn from_args(a: &Args) -> Result<Self> {
        let kind = DraftKind::parse(a.get("drafter").unwrap_or("dflash2"))?;
        let art = match a.get("draft-artifact") {
            Some(p) => Some(Artifact::open(p).map_err(|e| Error::Config(format!("{p}: {e}")))?),
            None => None,
        };
        let window = match a.parse("draft-window", 0usize)? {
            0 => None,
            n => Some(n),
        };
        let full_head = match a.get("draft-vocab").unwrap_or("full") {
            "draft" => false,
            "full" => true,
            other => {
                return Err(Error::Config(format!(
                    "--draft-vocab must be full or draft, got '{other}'"
                )))
            }
        };
        // DSpine's acceptance with NVFP4 rings matched f32 (2026-12-11, RTX 5090, Qwen3.8-27B:
        // 3.77 vs 3.75 tokens per round over 7 greedy prompts), at 1/6 of the ring memory.
        let ctx_format = match a.get("draft-kv").unwrap_or("auto") {
            "auto" => None,
            f => Some(KvFormat::parse(f)?),
        };
        Ok(DraftSource {
            kind,
            ctx_format,
            explicit: kind == DraftKind::DSpine,
            art,
            window,
            full_head,
        })
    }

    fn artifact<'a>(&'a self, main: &'a Artifact) -> &'a Artifact {
        self.art.as_ref().unwrap_or(main)
    }

    /// The `--draft-artifact` when it holds a DSpine2 drafter (`velox import-dspine2`): it drafts
    /// in place of DFlash2 and MTP.
    pub fn dspine2(&self) -> Option<String> {
        self.art
            .as_ref()
            .filter(|a| a.components().contains_key("dspine2"))
            .map(|a| a.path.display().to_string())
    }

    /// Whether the drafter's component is there; an error when it was asked for and is not.
    pub fn available(&self, main: &Artifact) -> Result<bool> {
        let has = self
            .artifact(main)
            .components()
            .contains_key(self.kind.component());
        if !has && self.explicit {
            return Err(Error::Config(format!(
                "--drafter {}: {} has no {} component",
                self.kind.component(),
                self.artifact(main).path.display(),
                self.kind.component()
            )));
        }
        Ok(has)
    }

    pub fn load<B: Backend>(
        &self,
        b: &B,
        main: &Artifact,
        hidden: usize,
    ) -> Result<Option<DFlashModel<B>>> {
        let mut dm =
            DFlashModel::load_kind(b, self.artifact(main), hidden, self.kind, self.window)?;
        if let Some(d) = dm.as_mut() {
            d.set_full_head(self.full_head);
            let format = self.ctx_format.unwrap_or(match self.kind {
                DraftKind::DSpine => KvFormat::Nvfp4,
                _ => KvFormat::F32,
            });
            d.set_context_format(format)?;
        }
        Ok(dm)
    }
}
