//! `velox serve-wemm`: WeMM-Embedding on its own (`POST /v1/embeddings`), without a chat model, so
//! it can run and restart in a process of its own beside `velox serve`.

use std::net::TcpListener;
use std::process::ExitCode;

use velox_core::{Backend, Error, Result};
use velox_engine::EmbedEngine;
use velox_serve::{ChatEngine, Config, Server};

use crate::args::Args;
use crate::select::Selected;
use crate::serve::{file_name, is_none_path, load_wemm};

fn build<B>(b: B, path: &str, a: &Args) -> Result<Box<dyn ChatEngine>>
where
    B: Backend + Send + Sync + 'static,
    B::Buffer: Send + Sync,
    B::Chunk: Send + Sync,
{
    let model = load_wemm(&b, path, a, "")?;
    Ok(Box::new(EmbedEngine::new(b, model)?))
}

pub fn run(a: &Args) -> Result<ExitCode> {
    let path = a
        .get("artifact")
        .filter(|p| !is_none_path(p))
        .ok_or_else(|| Error::Config("--artifact <wemm .vi> is required".into()))?;
    let host = a.get("host").unwrap_or("0.0.0.0");
    let port: u16 = a.parse("port", 8020)?;
    let profile = crate::select::profile(a)?.map_or("unknown", |p| p.id);
    let engine = match crate::select::backend(a)? {
        Selected::Cpu(b) => build(b, path, a)?,
        #[cfg(feature = "cuda")]
        Selected::Cuda(b) => build(b, path, a)?,
    };
    let model_id = engine.multimodal().map_or_else(String::new, |m| m.id.to_string());
    let file = file_name(std::path::Path::new(path));
    let cfg = Config {
        model_id: model_id.clone(),
        max_concurrency: a.parse("max-concurrency", 4u32)?,
        info: vec![
            ("variant".into(), velox_variant::INFO.id.into()),
            ("branch".into(), velox_variant::INFO.branch.into()),
            ("profile".into(), profile.into()),
            ("artifact".into(), file.clone()),
        ],
    };
    let listener = TcpListener::bind((host, port))
        .map_err(|e| Error::Config(format!("bind {host}:{port}: {e}")))?;
    eprintln!(
        "listening on http://{host}:{port} | embeddings {model_id} ({file}) | variant {} | profile {profile} | {}",
        velox_variant::INFO.id,
        velox_serve::build_info::describe()
    );
    Server::new(cfg, engine)
        .serve(listener)
        .map_err(|e| Error::Backend(e.to_string()))?;
    Ok(ExitCode::SUCCESS)
}
