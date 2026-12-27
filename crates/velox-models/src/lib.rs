//! Model architectures. Each model is written only against `velox_core::Backend`, so the same
//! code runs on the CPU oracle, portable CUDA kernels and every hardware branch's tuned kernels.

pub mod elastic;
pub mod experts;
pub mod ggml_extra;
pub mod fgclip2;
pub mod flexglue;
pub mod openocr;
mod parking;
pub mod qwen3_5;
pub mod qwen3_asr;
pub mod qwen3_embed;
pub mod qwen3_tts;
pub mod qwen3_vl_rerank;
pub mod qwen4_exp;
pub mod resize;
pub mod sam3;
pub mod wemm;
pub mod wemm_audio;
