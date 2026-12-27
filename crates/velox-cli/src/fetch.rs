//! Weights downloaded on first use (`--sam3-artifact auto`), with the system's `curl`: velox
//! carries no HTTP client.

use std::path::{Path, PathBuf};
use std::process::Command;

use velox_core::{Error, Result};

struct Remote {
    repo: &'static str,
    /// A commit, not a branch: the file cannot change under an old binary.
    revision: &'static str,
    file: &'static str,
    bytes: u64,
}

const SAM3: Remote = Remote {
    repo: "haiping/SAM3.1-velox",
    revision: "62e23790a137948d5c04e30fe881949e77b537cd",
    file: "sam3.1-nvfp4.vi",
    bytes: 286_574_336,
};

/// `auto`: the cached SAM 3.1 file, downloaded when missing. Anything else is a local path.
pub fn sam3_artifact(value: &str) -> Result<PathBuf> {
    if value == "auto" {
        cached(&SAM3, &cache_dir())
    } else {
        Ok(PathBuf::from(value))
    }
}

/// VELOX_CACHE_DIR (a container: a mounted volume, or every new container downloads again), else
/// velox's directory in the user's cache.
fn cache_dir() -> PathBuf {
    let var = |name| std::env::var_os(name).filter(|v| !v.is_empty());
    if let Some(d) = var("VELOX_CACHE_DIR") {
        return d.into();
    }
    var("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| var("HOME").or_else(|| var("USERPROFILE")).map(|h| Path::new(&h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir)
        .join("velox")
}

fn size(p: &Path) -> Option<u64> {
    std::fs::metadata(p).ok().map(|m| m.len())
}

fn cached(r: &Remote, root: &Path) -> Result<PathBuf> {
    let dir = root.join(r.revision);
    let path = dir.join(r.file);
    if size(&path) == Some(r.bytes) {
        return Ok(path);
    }
    let io = |e: std::io::Error| Error::Config(format!("{}: {e}", path.display()));
    std::fs::create_dir_all(&dir).map_err(io)?;
    // HF_ENDPOINT: a Hugging Face mirror, the variable huggingface_hub reads.
    let host = std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".into());
    let url = format!(
        "{}/{}/resolve/{}/{}",
        host.trim_end_matches('/'),
        r.repo,
        r.revision,
        r.file
    );
    // Per process, then renamed: two servers sharing the cache never read a partial file.
    let part = dir.join(format!("{}.{}.part", r.file, std::process::id()));
    eprintln!("downloading {url} ({:.2} GB) to {}", r.bytes as f64 / 1e9, path.display());
    let status = Command::new("curl")
        .args(["--fail", "--location", "--silent", "--show-error"])
        .args(["--retry", "3", "--connect-timeout", "20"])
        // Give up on a stalled transfer (under 10 KB/s for a minute) instead of hanging startup.
        .args(["--speed-limit", "10000", "--speed-time", "60"])
        .arg("--output")
        .arg(&part)
        .arg(&url)
        .status();
    let got = size(&part);
    let failure = match status {
        Err(e) => Some(format!("cannot run curl: {e}")),
        Ok(s) if !s.success() => Some(format!("curl failed ({s})")),
        Ok(_) if got != Some(r.bytes) => Some(format!(
            "got {} bytes, expected {}",
            got.unwrap_or(0),
            r.bytes
        )),
        Ok(_) => None,
    };
    if let Some(why) = failure {
        let _ = std::fs::remove_file(&part);
        return Err(Error::Config(format!("download {url}: {why}")));
    }
    std::fs::rename(&part, &path).map_err(io)?;
    Ok(path)
}
