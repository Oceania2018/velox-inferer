//! Build-script helper that compiles CUDA sources with nvcc into a static library and emits the
//! cargo link directives. Shared by `velox-cuda` and every branch's `velox-variant`, so hardware
//! branches add `.cu` files without adding build dependencies.
//!
//! Environment:
//! - `NVCC`: nvcc path (default: `$CUDA_PATH/bin/nvcc`, then `nvcc` on PATH).
//! - `CUDA_PATH` / `CUDA_HOME`: toolkit root used to locate cudart.
//! - `NUM_JOBS` (set by cargo, `cargo build -j`): kernel files compiled at once, at most [`MAX_JOBS`].
//! - `VELOX_CUDA_ARCHS`: portable-kernel architectures, e.g. `89;120` (see [`gencode_flags`]).

use std::collections::VecDeque;
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

pub fn cuda_root() -> Option<PathBuf> {
    ["CUDA_PATH", "CUDA_HOME"]
        .iter()
        .find_map(env::var_os)
        .map(PathBuf::from)
        .or_else(|| Some(PathBuf::from("/usr/local/cuda")).filter(|p| p.exists()))
}

pub fn nvcc() -> PathBuf {
    if let Some(p) = env::var_os("NVCC") {
        return PathBuf::from(p);
    }
    let exe = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
    cuda_root()
        .map(|r| r.join("bin").join(exe))
        .filter(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from(exe))
}

/// The architecture the portable kernels' intermediate code (PTX) is generated for, whatever card it is
/// then assembled for.
const PORTABLE_PTX: &str = "89";

/// nvcc flags of the portable kernels for a `;`-separated list of cards such as `89;120`: machine code for
/// each, all assembled from the same PTX, plus that PTX so newer cards can JIT it. One PTX and no
/// multiply-add contraction by the assembler mean every card runs the same float operations: nvcc's front
/// end contracts differently per architecture, which rounds differently.
pub fn gencode_flags(archs: &str) -> Vec<String> {
    let mut flags = Vec::new();
    for a in archs.split(';').map(str::trim).filter(|a| !a.is_empty()) {
        flags.push("-gencode".into());
        flags.push(format!("arch=compute_{PORTABLE_PTX},code=sm_{a}"));
    }
    if !flags.is_empty() {
        flags.push("-gencode".into());
        flags.push(format!("arch=compute_{PORTABLE_PTX},code=compute_{PORTABLE_PTX}"));
        flags.extend(["-Xptxas".into(), "-fmad=false".into()]);
    }
    flags
}

/// Reads whitespace-separated nvcc flags from a file, ignoring `#` comments.
pub fn flags_from_file(path: &Path) -> Vec<String> {
    println!("cargo:rerun-if-changed={}", path.display());
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(|l| l.split('#').next().unwrap_or(""))
        .flat_map(str::split_whitespace)
        .map(String::from)
        .collect()
}

/// `.cu` files directly inside `dir`, sorted for reproducible builds.
pub fn cu_sources(dir: &Path) -> Vec<PathBuf> {
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "cu"))
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

pub struct CudaBuild {
    lib: String,
    sources: Vec<PathBuf>,
    includes: Vec<PathBuf>,
    flags: Vec<String>,
}

impl CudaBuild {
    pub fn new(lib: &str) -> Self {
        CudaBuild {
            lib: lib.into(),
            sources: Vec::new(),
            includes: Vec::new(),
            flags: Vec::new(),
        }
    }

    pub fn sources(mut self, s: impl IntoIterator<Item = PathBuf>) -> Self {
        self.sources.extend(s);
        self
    }

    pub fn include(mut self, dir: impl Into<PathBuf>) -> Self {
        self.includes.push(dir.into());
        self
    }

    pub fn flags(mut self, f: impl IntoIterator<Item = String>) -> Self {
        self.flags.extend(f);
        self
    }

    /// Compiles every source and links the resulting static library plus cudart. Panics with the
    /// nvcc command line on failure, which is the build-script way to report errors.
    pub fn compile(self) {
        for v in ["NVCC", "CUDA_PATH", "CUDA_HOME", "VELOX_CUDA_ARCHS"] {
            println!("cargo:rerun-if-env-changed={v}");
        }
        let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is set by cargo"));
        let nvcc = nvcc();
        let (mut objects, mut commands) = (Vec::new(), Vec::new());
        for src in &self.sources {
            println!("cargo:rerun-if-changed={}", src.display());
            let stem = src.file_stem().unwrap().to_string_lossy();
            let obj = out.join(format!("{}_{stem}.o", self.lib));
            let mut cmd = Command::new(&nvcc);
            // Per-thread default stream: kernels launched without a stream can be graph-captured.
            cmd.args([
                "-c",
                "-O3",
                "-std=c++17",
                "-lineinfo",
                "--default-stream",
                "per-thread",
            ])
            .args(&self.flags);
            if !cfg!(windows) {
                cmd.args(["-Xcompiler", "-fPIC"]);
            }
            for inc in &self.includes {
                println!("cargo:rerun-if-changed={}", inc.display());
                cmd.arg("-I").arg(inc);
            }
            cmd.arg(src).arg("-o").arg(&obj);
            commands.push(cmd);
            objects.push(obj);
        }
        let jobs = env::var("NUM_JOBS").ok().and_then(|n| n.parse().ok()).unwrap_or(1);
        run_all(commands, jobs);
        let lib_file = if cfg!(windows) {
            format!("{}.lib", self.lib)
        } else {
            format!("lib{}.a", self.lib)
        };
        let mut ar = Command::new(&nvcc);
        ar.arg("-lib")
            .args(&objects)
            .arg("-o")
            .arg(out.join(lib_file));
        run_all(vec![ar], 1);

        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-lib=static={}", self.lib);
        if let Some(root) = cuda_root() {
            let sub = if cfg!(windows) { "lib/x64" } else { "lib64" };
            println!(
                "cargo:rustc-link-search=native={}",
                root.join(sub).display()
            );
            println!(
                "cargo:rustc-link-search=native={}",
                root.join("targets/x86_64-linux/lib").display()
            );
        }
        println!("cargo:rustc-link-lib=dylib=cudart");
        if !cfg!(windows) {
            println!("cargo:rustc-link-lib=dylib=stdc++");
        }
    }
}

/// Most kernel files compiled at once: each takes one core; six took 1.7 GB in all.
const MAX_JOBS: usize = 6;

/// Runs the commands, `jobs` at a time. After a failure no other one starts, and it panics with that
/// command line once those running have ended.
fn run_all(commands: Vec<Command>, jobs: usize) {
    let jobs = jobs.clamp(1, MAX_JOBS).min(commands.len().max(1));
    let queue = Mutex::new(VecDeque::from(commands));
    let failed = Mutex::new(None);
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| loop {
                let next = queue.lock().unwrap().pop_front();
                let Some(mut cmd) = next else { break };
                if let Err(e) = run(&mut cmd) {
                    queue.lock().unwrap().clear();
                    failed.lock().unwrap().get_or_insert(e);
                }
            });
        }
    });
    if let Some(e) = failed.into_inner().unwrap() {
        panic!("{e}");
    }
}

fn run(cmd: &mut Command) -> Result<(), String> {
    match cmd.status() {
        Ok(s) if s.success() => Ok(()),
        Ok(s) => Err(format!("nvcc failed ({s}): {cmd:?}")),
        Err(e) => Err(format!(
            "failed to start {cmd:?}: {e}. Is the CUDA toolkit installed (set NVCC or CUDA_PATH)?"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_kernels_share_one_ptx() {
        assert_eq!(
            gencode_flags("89; 120"),
            [
                "-gencode",
                "arch=compute_89,code=sm_89",
                "-gencode",
                "arch=compute_89,code=sm_120",
                "-gencode",
                "arch=compute_89,code=compute_89",
                "-Xptxas",
                "-fmad=false"
            ]
        );
        assert!(gencode_flags("").is_empty());
    }

    #[test]
    #[cfg(unix)]
    fn commands_run_beside_each_other_and_a_failure_stops_the_rest() {
        let sh = |script: &str| {
            let mut c = Command::new("sh");
            c.args(["-c", script]);
            c
        };
        let dir = env::temp_dir().join(format!("velox-build-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let d = dir.display();
        // Each waits for the other's file: one at a time would fail.
        let pair = |own: &str, other: &str| {
            sh(&format!("touch {d}/{own}; for i in $(seq 100); do [ -e {d}/{other} ] && exit 0; sleep 0.05; done; exit 1"))
        };
        run_all(vec![pair("a", "b"), pair("b", "a")], 2);
        let late = sh(&format!("touch {d}/late"));
        let bad = std::panic::AssertUnwindSafe(|| run_all(vec![sh("exit 3"), late], 1));
        assert!(std::panic::catch_unwind(bad).is_err());
        assert!(!dir.join("late").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
