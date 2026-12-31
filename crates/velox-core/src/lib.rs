//! Hardware-agnostic core of velox-inferer.
//!
//! Everything here is shared by every hardware branch and must stay free of vendor code:
//! device profiles (which cards exist and what they offer), the [`Backend`] op contract,
//! the VRAM memory planner, the variant description, and a reference transformer model
//! written against [`Backend`].

pub mod backend;
pub mod check;
pub mod dspine2;
pub mod error;
pub mod flexglue;
pub mod format;
pub mod ggml;
pub mod kv;
pub mod model;
pub mod op;
pub mod parked;
pub mod plan;
pub mod profile;
pub mod quant;
pub mod rng;
pub mod state;
pub mod variant;

pub use backend::{
    conv2d_f16_host, conv2d_host, deform_sample_host, graph_kv_index, graph_kv_keys, max_pool2d_host, ple_ctl_word,
    ple_hash_ctl, ple_head_index, upsample_bilinear_host, ActPolicy, ActQuant, Activation,
    AttnPrecision, AttnShape, Backend, BackendKind, BlockWindow, Conv2dShape, ConvShape, CopySpec, DeformShape,
    DilatedConvShape, ExpertBank, ExpertMatrix, FullAttnShape, GdnReplayLayer, GdnShape, GeluKind,
    HcCombineIn, HcCombineShape, HcPreShape, Im2colShape, KvGatherShape, KvStoreShape, LinearDst,
    LinearPart, MoeRouteShape, NormKind, NormRopePart, NormRopeShape, PleEmbedShape, PoolShape,
    PrevGateShape, QkvRopeShape, QsaPoolShape, QsaSelectShape, RmsResidualShape, RopeLayout,
    RopePosShape, RopeShape, RowGateShape, SessionWindow, StoreRowsShape, UpsampleShape, VitLayer, VitRope,
    VitShape, WeightView, GRAPH_KV_BUCKET, GRAPH_STATIC,
};
pub use error::{device_lost, mark_device_lost, Error, Result};
pub use format::WeightFormat;
pub use kv::KvFormat;
pub use op::Op;
pub use plan::{MemoryPlan, ModelSpec, PlanPolicy, PlanRequest};
pub use profile::{DeviceProfile, FormFactor, GpuArch, HwCaps, Vendor};
pub use state::StateFormat;
pub use variant::VariantInfo;
