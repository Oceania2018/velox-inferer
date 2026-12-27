//! Weight containers.
//!
//! - `.vi` v1 is velox's native format (docs/weights.md). It deliberately shares the directory
//!   model of ninfer's v3 container (objects, bindings, uses, components, multi-file payload) so
//!   that importing a `.ninfer` is lossless: a header rewrite plus a payload copy.
//! - `.ninfer` v3 is read directly for compatibility, following ninfer's container spec.
//!
//! [`Artifact::open`] performs the generic structural checks (framing, file table, object
//! ranges, binding/use/resource references). Interpreting configs, formats and layouts belongs to
//! the model loader and ops.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

pub mod gguf;

pub const NINFER_ENTRY_MAGIC: [u8; 8] = *b"NINFER\0\x03";
pub const NINFER_PART_MAGIC: [u8; 8] = *b"NINPRT\0\x03";
pub const VI_ENTRY_MAGIC: [u8; 8] = *b"VELOXVI\x01";
pub const VI_PART_MAGIC: [u8; 8] = *b"VELOXPT\x01";
const HEADER: u64 = 32;
const PAGE: u64 = 4096;
/// Default single-file size limit (decimal 32 GB), as in the ninfer writer.
pub const DEFAULT_PART_LIMIT: u64 = 32_000_000_000;

#[derive(Debug)]
pub enum Error {
    Io(PathBuf, io::Error),
    Format(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(p, e) => write!(f, "{}: {e}", p.display()),
            Error::Format(m) => write!(f, "invalid artifact: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn bad<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Format(msg.into()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    NinferV3,
    VeloxV1,
}

impl Container {
    fn magics(self) -> ([u8; 8], [u8; 8]) {
        match self {
            Container::NinferV3 => (NINFER_ENTRY_MAGIC, NINFER_PART_MAGIC),
            Container::VeloxV1 => (VI_ENTRY_MAGIC, VI_PART_MAGIC),
        }
    }
}

impl fmt::Display for Container {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Container::NinferV3 => "ninfer v3",
            Container::VeloxV1 => "velox vi v1",
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObjectKind {
    Tensor {
        shape: Vec<u64>,
        format: String,
        layout: String,
    },
    Resource {
        encoding: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Object {
    pub id: String,
    pub kind: ObjectKind,
    /// Byte offset in the logical payload.
    pub offset: u64,
    pub bytes: u64,
}

impl Object {
    /// Logical elements of a tensor (1 for a scalar); None for resources.
    pub fn elements(&self) -> Option<u64> {
        match &self.kind {
            ObjectKind::Tensor { shape, .. } => Some(shape.iter().product()),
            ObjectKind::Resource { .. } => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FileEntry {
    pub path: PathBuf,
    /// Byte offset of this file's payload within the file.
    pub payload_start: u64,
    pub payload_bytes: u64,
    /// Start of this file's slice of the logical payload.
    pub logical_start: u64,
}

/// Components an artifact may hold without a `text` component: block drafters loaded next to
/// their target's artifact.
pub const DRAFTER_COMPONENTS: &[&str] = &["dflash2", "dspine", "dspine2"];

/// Components served next to a chat model from an artifact of their own (`velox import-dspine`,
/// `velox import-fgclip2`, `velox import-flexglue`, `velox import-qwen3-embedding`, `velox import-qwen3-vl-reranker`, `velox import-wemm`): an
/// artifact holding only these needs no `text` component.
pub const SIDECAR_COMPONENTS: &[&str] = &["dflash2", "dspine", "dspine2", "fgclip2", "flexglue", "qwen3_embed", "qwen3_vl_rerank", "sam3", "wemm"];

pub struct Artifact {
    pub path: PathBuf,
    pub container: Container,
    pub artifact_id: [u8; 16],
    /// The complete JSON directory, kept verbatim for conversion and inspection.
    pub directory: Map<String, Value>,
    pub files: Vec<FileEntry>,
    pub objects: Vec<Object>,
    index: HashMap<String, usize>,
}

fn u64_field(v: &Value, what: &str) -> Result<u64> {
    v.as_u64()
        .map_or_else(|| bad(format!("{what} must be a non-negative integer")), Ok)
}

fn str_field<'a>(o: &'a Map<String, Value>, key: &str, what: &str) -> Result<&'a str> {
    match o.get(key).and_then(Value::as_str) {
        Some(s) if !s.is_empty() && !s.contains('\0') => Ok(s),
        _ => bad(format!("{what}.{key} must be a non-empty string")),
    }
}

fn read_header(path: &Path) -> Result<(File, [u8; 32])> {
    let mut f = File::open(path).map_err(|e| Error::Io(path.into(), e))?;
    let mut h = [0u8; 32];
    f.read_exact(&mut h)
        .map_err(|e| Error::Io(path.into(), e))?;
    Ok((f, h))
}

fn le_u64(b: &[u8]) -> u64 {
    u64::from_le_bytes(b.try_into().unwrap())
}

pub fn align_up(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

pub fn hex(id: &[u8]) -> String {
    id.iter().map(|b| format!("{b:02x}")).collect()
}

/// Positional reads of one object, for tables read row by row as they are used instead of loaded:
/// what has been read once stays in the OS page cache, which may also drop it under memory pressure.
pub struct ObjectReader {
    file: File,
    path: PathBuf,
    base: u64,
    bytes: u64,
}

impl ObjectReader {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Fills `buf` from byte `at` of the object.
    pub fn read_at(&self, at: u64, buf: &mut [u8]) -> Result<()> {
        if at.checked_add(buf.len() as u64).is_none_or(|end| end > self.bytes) {
            return bad(format!("read [{at}, +{}) outside an object of {} bytes", buf.len(), self.bytes));
        }
        read_exact_at(&self.file, buf, self.base + at).map_err(|e| Error::Io(self.path.clone(), e))
    }

    /// Row `ids[i]` (of `row` bytes) into the `i`th row of `dst`. A run of one id is read once.
    pub fn read_rows(&self, ids: &[u32], row: usize, dst: &mut [u8]) -> Result<()> {
        if row == 0 || dst.len() / row < ids.len() {
            return bad(format!("{} rows of {row} bytes into {} bytes", ids.len(), dst.len()));
        }
        for (i, &id) in ids.iter().enumerate() {
            if i > 0 && ids[i - 1] == id {
                dst.copy_within((i - 1) * row..i * row, i * row);
            } else {
                self.read_at(u64::from(id) * row as u64, &mut dst[i * row..(i + 1) * row])?;
            }
        }
        Ok(())
    }
}

#[cfg(unix)]
fn read_exact_at(f: &File, buf: &mut [u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(f, buf, at)
}

#[cfg(windows)]
fn read_exact_at(f: &File, mut buf: &mut [u8], mut at: u64) -> io::Result<()> {
    while !buf.is_empty() {
        match std::os::windows::fs::FileExt::seek_read(f, buf, at)? {
            0 => return Err(io::ErrorKind::UnexpectedEof.into()),
            n => {
                buf = &mut buf[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

impl Artifact {
    /// A reader of object `id`, which must lie in one file.
    pub fn object_reader(&self, id: &str) -> Result<ObjectReader> {
        let o = self
            .object(id)
            .ok_or_else(|| Error::Format(format!("no object '{id}'")))?;
        let f = self
            .files
            .iter()
            .find(|f| o.offset >= f.logical_start && o.offset + o.bytes <= f.logical_start + f.payload_bytes)
            .ok_or_else(|| Error::Format(format!("object '{id}' is not within one file")))?;
        Ok(ObjectReader {
            file: File::open(&f.path).map_err(|e| Error::Io(f.path.clone(), e))?,
            path: f.path.clone(),
            base: f.payload_start + (o.offset - f.logical_start),
            bytes: o.bytes,
        })
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let (mut f, h) = read_header(&path)?;
        let container = match &h[..8] {
            m if m == NINFER_ENTRY_MAGIC => Container::NinferV3,
            m if m == VI_ENTRY_MAGIC => Container::VeloxV1,
            m => return bad(format!("unknown magic {}", hex(m))),
        };
        let json_bytes = le_u64(&h[8..16]);
        if json_bytes == 0 || json_bytes > 1 << 32 {
            return bad(format!("json_bytes {json_bytes} out of range"));
        }
        let artifact_id: [u8; 16] = h[16..32].try_into().unwrap();
        let mut json = vec![0u8; json_bytes as usize];
        f.read_exact(&mut json)
            .map_err(|e| Error::Io(path.clone(), e))?;
        let directory = match serde_json::from_slice::<Value>(&json) {
            Ok(Value::Object(m)) => m,
            Ok(_) => return bad("directory is not a JSON object"),
            Err(e) => return bad(format!("directory JSON: {e}")),
        };
        let entry_payload_start = align_up(HEADER + json_bytes, PAGE);

        let allowed: &[&str] = match container {
            Container::NinferV3 => &[
                "components",
                "objects",
                "bindings",
                "uses",
                "files",
                "metadata",
                "provenance",
            ],
            Container::VeloxV1 => &[
                "components",
                "objects",
                "bindings",
                "uses",
                "files",
                "metadata",
                "provenance",
                "velox",
            ],
        };
        if let Some(k) = directory.keys().find(|k| !allowed.contains(&k.as_str())) {
            return bad(format!("unknown root field '{k}'"));
        }

        let files = Self::parse_files(
            &path,
            container,
            &artifact_id,
            &directory,
            entry_payload_start,
        )?;
        let payload_bytes = files.iter().map(|f| f.payload_bytes).sum::<u64>();
        let objects = Self::parse_objects(&directory, payload_bytes)?;
        let index = objects
            .iter()
            .enumerate()
            .map(|(i, o)| (o.id.clone(), i))
            .collect();
        let a = Artifact {
            path,
            container,
            artifact_id,
            directory,
            files,
            objects,
            index,
        };
        a.check_references()?;
        Ok(a)
    }

    fn parse_files(
        path: &Path,
        container: Container,
        id: &[u8; 16],
        dir: &Map<String, Value>,
        entry_payload_start: u64,
    ) -> Result<Vec<FileEntry>> {
        let list = match dir.get("files").and_then(Value::as_array) {
            Some(l) if !l.is_empty() => l,
            _ => return bad("files must be a non-empty array"),
        };
        let base = path.parent().unwrap_or(Path::new("."));
        let (_, part_magic) = container.magics();
        let mut out = Vec::with_capacity(list.len());
        let mut logical = 0u64;
        let mut seen = Vec::new();
        for (i, item) in list.iter().enumerate() {
            let o = item
                .as_object()
                .ok_or_else(|| Error::Format(format!("files[{i}] is not an object")))?;
            let payload_bytes = u64_field(
                o.get("payload_bytes").unwrap_or(&Value::Null),
                &format!("files[{i}].payload_bytes"),
            )?;
            if payload_bytes == 0 {
                return bad(format!("files[{i}].payload_bytes must be positive"));
            }
            let (file_path, payload_start) = if i == 0 {
                if !o.get("path").is_some_and(Value::is_null) {
                    return bad("files[0].path must be null");
                }
                (path.to_path_buf(), entry_payload_start)
            } else {
                let name = str_field(o, "path", &format!("files[{i}]"))?;
                if name.contains(['/', '\\']) || name == "." || name == ".." || seen.contains(&name)
                {
                    return bad(format!(
                        "files[{i}].path '{name}' is not a unique sibling file name"
                    ));
                }
                seen.push(name);
                let p = base.join(name);
                let (_, h) = read_header(&p)?;
                if h[..8] != part_magic || le_u64(&h[8..16]) != i as u64 || &h[16..32] != id {
                    return bad(format!("{} is not part {i} of this artifact", p.display()));
                }
                (p, PAGE)
            };
            let len = std::fs::metadata(&file_path)
                .map_err(|e| Error::Io(file_path.clone(), e))?
                .len();
            if len != payload_start + payload_bytes {
                return bad(format!(
                    "{} is {len} bytes, directory says {}",
                    file_path.display(),
                    payload_start + payload_bytes
                ));
            }
            out.push(FileEntry {
                path: file_path,
                payload_start,
                payload_bytes,
                logical_start: logical,
            });
            logical = logical
                .checked_add(payload_bytes)
                .ok_or_else(|| Error::Format("payload size overflows".into()))?;
        }
        Ok(out)
    }

    fn parse_objects(dir: &Map<String, Value>, payload_bytes: u64) -> Result<Vec<Object>> {
        let list = match dir.get("objects").and_then(Value::as_array) {
            Some(l) if !l.is_empty() => l,
            _ => return bad("objects must be a non-empty array"),
        };
        let mut out: Vec<Object> = Vec::with_capacity(list.len());
        let mut ids = std::collections::HashSet::new();
        for (i, item) in list.iter().enumerate() {
            let what = format!("objects[{i}]");
            let o = item
                .as_object()
                .ok_or_else(|| Error::Format(format!("{what} is not an object")))?;
            let id = str_field(o, "id", &what)?.to_string();
            let offset = u64_field(
                o.get("offset").unwrap_or(&Value::Null),
                &format!("{what}.offset"),
            )?;
            let bytes = u64_field(
                o.get("bytes").unwrap_or(&Value::Null),
                &format!("{what}.bytes"),
            )?;
            let kind = match o.get("kind").and_then(Value::as_str) {
                Some("tensor") => {
                    let shape = o
                        .get("shape")
                        .and_then(Value::as_array)
                        .filter(|s| s.len() <= 16)
                        .ok_or_else(|| {
                            Error::Format(format!("{what}.shape must be an array of rank 0..16"))
                        })?
                        .iter()
                        .map(|d| {
                            d.as_u64().filter(|&d| d > 0).ok_or_else(|| {
                                Error::Format(format!("{what}.shape has a non-positive dimension"))
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let format = str_field(o, "format", &what)?.to_string();
                    let layout = str_field(o, "layout", &what)?.to_string();
                    if offset % 256 != 0 {
                        return bad(format!(
                            "tensor {id} offset {offset} is not 256-byte aligned"
                        ));
                    }
                    ObjectKind::Tensor {
                        shape,
                        format,
                        layout,
                    }
                }
                Some("resource") => ObjectKind::Resource {
                    encoding: str_field(o, "encoding", &what)?.to_string(),
                },
                other => return bad(format!("{what}.kind {other:?} is not tensor or resource")),
            };
            if bytes == 0
                || offset
                    .checked_add(bytes)
                    .is_none_or(|end| end > payload_bytes)
            {
                return bad(format!(
                    "object {id} [{offset}, +{bytes}) is outside the payload"
                ));
            }
            if let Some(prev) = out.last() {
                if offset < prev.offset + prev.bytes {
                    return bad(format!("object {id} overlaps or precedes {}", prev.id));
                }
            }
            if !ids.insert(id.clone()) {
                return bad(format!("duplicate object id {id}"));
            }
            out.push(Object {
                id,
                kind,
                offset,
                bytes,
            });
        }
        Ok(out)
    }

    fn tensor(&self, id: &str, what: &str) -> Result<&Object> {
        match self.object(id) {
            Some(o) if matches!(o.kind, ObjectKind::Tensor { .. }) => Ok(o),
            Some(_) => bad(format!(
                "{what} references resource '{id}' where a tensor is required"
            )),
            None => bad(format!("{what} references missing object '{id}'")),
        }
    }

    /// Checks one Binding: `{object}` or `{parts: [{object, range}]}`.
    fn check_binding(&self, b: &Value, what: &str) -> Result<()> {
        let o = b
            .as_object()
            .ok_or_else(|| Error::Format(format!("{what} is not an object")))?;
        match (o.get("object"), o.get("parts")) {
            (Some(id), None) => {
                self.tensor(id.as_str().unwrap_or(""), what)?;
            }
            (None, Some(Value::Array(parts))) if !parts.is_empty() => {
                for (j, p) in parts.iter().enumerate() {
                    let pw = format!("{what}.parts[{j}]");
                    let id = p.get("object").and_then(Value::as_str).unwrap_or("");
                    let elements = self.tensor(id, &pw)?.elements().unwrap();
                    let r = p
                        .get("range")
                        .and_then(Value::as_array)
                        .filter(|r| r.len() == 2);
                    let (b, e) = match r.map(|r| (r[0].as_u64(), r[1].as_u64())) {
                        Some((Some(b), Some(e))) => (b, e),
                        _ => return bad(format!("{pw}.range must be [begin, end)")),
                    };
                    if !(b < e && e <= elements) {
                        return bad(format!("{pw}.range [{b}, {e}) outside 0..{elements}"));
                    }
                }
            }
            _ => {
                return bad(format!(
                    "{what} must have exactly one of object / non-empty parts"
                ))
            }
        }
        Ok(())
    }

    fn check_references(&self) -> Result<()> {
        let d = &self.directory;
        let bindings = d
            .get("bindings")
            .and_then(Value::as_object)
            .ok_or_else(|| Error::Format("bindings must be an object".into()))?;
        for (name, b) in bindings {
            self.check_binding(b, &format!("binding '{name}'"))?;
        }
        let uses = d
            .get("uses")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Format("uses must be an array".into()))?;
        let mut seen = std::collections::HashSet::new();
        for (i, u) in uses.iter().enumerate() {
            let what = format!("uses[{i}]");
            let o = u
                .as_object()
                .ok_or_else(|| Error::Format(format!("{what} is not an object")))?;
            let param = str_field(o, "parameter", &what)?;
            let input = str_field(o, "input", &what)?;
            if !bindings.contains_key(param) {
                return bad(format!("{what} names unknown parameter '{param}'"));
            }
            if !seen.insert((param, input)) {
                return bad(format!("{what} repeats ({param}, {input})"));
            }
            if let Some(p) = o.get("activation_policy") {
                if !matches!(p.as_str(), Some("A16Only" | "AllowA8" | "AllowA4")) {
                    return bad(format!(
                        "{what}.activation_policy {p} is not A16Only/AllowA8/AllowA4"
                    ));
                }
            }
            if let Some(aux) = o.get("auxiliaries").and_then(Value::as_object) {
                for (role, b) in aux {
                    self.check_binding(b, &format!("{what}.auxiliaries.{role}"))?;
                }
            }
        }
        let comps = d
            .get("components")
            .and_then(Value::as_object)
            .ok_or_else(|| Error::Format("components must be an object".into()))?;
        // A drafter-only artifact (e.g. `velox import-dspine`) is served next to its target's,
        // as is an FG-CLIP 2 one (`velox import-fgclip2`) or a Qwen3-Embedding one
        // (`velox import-qwen3-embedding`).
        // A reranker's or WeMM's artifact carries its own vision tower (targeting it).
        let drafter_only = !comps.is_empty()
            && comps.keys().all(|k| {
                SIDECAR_COMPONENTS.contains(&k.as_str())
                    || (k == "vision"
                        && (comps.contains_key("qwen3_vl_rerank") || comps.contains_key("wemm")))
            });
        // A vision tower on its own (`velox vision-requant --vision-only`) is composed into a model
        // artifact (`compose --take-components vision`), and a binding pack (`velox extract`, no
        // components: e.g. Qwen4's n-gram table) feeds a compose or an importer; neither is served.
        // So does a DFlash2 drafter on its own (`velox import-dflash`).
        let vision_only = comps.len() == 1
            && (comps.contains_key("vision") || comps.contains_key("dflash2"));
        let drafter_only = drafter_only || vision_only || comps.is_empty();
        if !comps.contains_key("text") && !drafter_only {
            return bad("components must include 'text'");
        }
        for (cid, c) in comps {
            if !c.get("config").is_some_and(Value::is_object) {
                return bad(format!("component '{cid}' needs a config object"));
            }
            // A vision tower on its own names a target it is composed into later.
            if let Some(t) = c.get("target").and_then(Value::as_str).filter(|_| !vision_only) {
                if !comps.contains_key(t) {
                    return bad(format!("component '{cid}' targets missing component '{t}'"));
                }
            }
            for (role, r) in c
                .get("resources")
                .and_then(Value::as_object)
                .into_iter()
                .flatten()
            {
                let rid = r.as_str().unwrap_or("");
                if !matches!(
                    self.object(rid).map(|o| &o.kind),
                    Some(ObjectKind::Resource { .. })
                ) {
                    return bad(format!(
                        "component '{cid}' resource '{role}' is not a resource object"
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn object(&self, id: &str) -> Option<&Object> {
        self.index.get(id).map(|&i| &self.objects[i])
    }

    /// End of the logical payload (an overlaid pack starts after a 256-byte aligned gap).
    pub fn payload_bytes(&self) -> u64 {
        self.files
            .iter()
            .map(|f| f.logical_start + f.payload_bytes)
            .max()
            .unwrap_or(0)
    }

    /// Adds a binding pack's bindings (`velox extract`, e.g. Qwen4's n-gram table as its own
    /// file) to this artifact, replacing same-named ones: its files and objects are appended to
    /// the logical payload, its object ids prefixed with `pack<n>/`. The pack's id is mixed into
    /// `artifact_id`, so state keyed by it (the disk context) follows the weights in use.
    pub fn overlay(&mut self, pack: &Artifact) -> Result<()> {
        // Unique per overlay: the file count only grows.
        let prefix = format!("pack{}/", self.files.len());
        let base = align_up(self.payload_bytes(), 256);
        for f in &pack.files {
            self.files.push(FileEntry {
                path: f.path.clone(),
                payload_start: f.payload_start,
                payload_bytes: f.payload_bytes,
                logical_start: base + f.logical_start,
            });
        }
        for o in &pack.objects {
            let id = format!("{prefix}{}", o.id);
            if self.index.contains_key(&id) {
                return bad(format!("overlay object id {id} already present"));
            }
            self.index.insert(id.clone(), self.objects.len());
            self.objects.push(Object {
                id,
                kind: o.kind.clone(),
                offset: base + o.offset,
                bytes: o.bytes,
            });
        }
        let rename = |b: &Value| -> Value {
            let mut b = b.clone();
            if let Some(id) = b.get("object").and_then(Value::as_str).map(str::to_owned) {
                b["object"] = Value::String(format!("{prefix}{id}"));
            }
            if let Some(parts) = b.get_mut("parts").and_then(Value::as_array_mut) {
                for p in parts {
                    if let Some(id) = p.get("object").and_then(Value::as_str).map(str::to_owned) {
                        p["object"] = Value::String(format!("{prefix}{id}"));
                    }
                }
            }
            b
        };
        let theirs = pack
            .directory
            .get("bindings")
            .and_then(Value::as_object)
            .ok_or_else(|| Error::Format("pack bindings must be an object".into()))?;
        let ours = self
            .directory
            .get_mut("bindings")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| Error::Format("bindings must be an object".into()))?;
        for (name, b) in theirs {
            ours.insert(name.clone(), rename(b));
        }
        for (a, b) in self.artifact_id.iter_mut().zip(pack.artifact_id) {
            *a ^= b;
        }
        self.check_references()
    }

    pub fn components(&self) -> &Map<String, Value> {
        self.directory["components"].as_object().unwrap()
    }

    pub fn bindings_len(&self) -> usize {
        self.directory["bindings"].as_object().map_or(0, Map::len)
    }

    pub fn uses_len(&self) -> usize {
        self.directory["uses"].as_array().map_or(0, Vec::len)
    }

    pub fn name(&self) -> Option<&str> {
        self.directory.get("metadata")?.get("name")?.as_str()
    }

    /// Reads logical payload bytes `[offset, offset + buf.len())`, crossing files as needed.
    pub fn read_range(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let end = offset
            .checked_add(buf.len() as u64)
            .filter(|&e| e <= self.payload_bytes())
            .ok_or_else(|| {
                Error::Format(format!("read [{offset}, +{}) outside payload", buf.len()))
            })?;
        for f in &self.files {
            let (a, b) = (
                offset.max(f.logical_start),
                end.min(f.logical_start + f.payload_bytes),
            );
            if a >= b {
                continue;
            }
            let mut file = File::open(&f.path).map_err(|e| Error::Io(f.path.clone(), e))?;
            file.seek(SeekFrom::Start(f.payload_start + (a - f.logical_start)))
                .map_err(|e| Error::Io(f.path.clone(), e))?;
            file.read_exact(&mut buf[(a - offset) as usize..(b - offset) as usize])
                .map_err(|e| Error::Io(f.path.clone(), e))?;
        }
        Ok(())
    }

    pub fn read_object(&self, id: &str) -> Result<Vec<u8>> {
        let o = self
            .object(id)
            .ok_or_else(|| Error::Format(format!("no object '{id}'")))?;
        let mut buf = vec![0u8; o.bytes as usize];
        self.read_range(o.offset, &mut buf)?;
        Ok(buf)
    }

    /// Bytes per (format, layout) over tensor objects, largest first.
    pub fn format_summary(&self) -> Vec<(String, usize, u64)> {
        let mut m: HashMap<String, (usize, u64)> = HashMap::new();
        for o in &self.objects {
            let key = match &o.kind {
                ObjectKind::Tensor { format, layout, .. } => format!("{format} / {layout}"),
                ObjectKind::Resource { encoding } => format!("resource / {encoding}"),
            };
            let e = m.entry(key).or_default();
            e.0 += 1;
            e.1 += o.bytes;
        }
        let mut v: Vec<_> = m.into_iter().map(|(k, (n, b))| (k, n, b)).collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.2));
        v
    }
}

/// Writes a container whose payload is copied from `src` (any container kind) as `target`.
/// Objects, bindings, uses and components are preserved byte-for-byte; only framing, the
/// files table and (for `.vi`) the `velox` provenance record change. Files are written under
/// temporary names and renamed into place last, entry after parts.
pub fn convert(
    src: &Artifact,
    out: &Path,
    target: Container,
    part_limit: u64,
    artifact_id: [u8; 16],
) -> Result<()> {
    if out.exists() {
        return bad(format!("{} already exists", out.display()));
    }
    let mut dir = src.directory.clone();
    match target {
        Container::VeloxV1 => {
            let mut v = Map::new();
            v.insert("format_version".into(), 1.into());
            v.insert("source_container".into(), src.container.to_string().into());
            v.insert("source_artifact_id".into(), hex(&src.artifact_id).into());
            dir.insert("velox".into(), Value::Object(v));
        }
        Container::NinferV3 => {
            dir.remove("velox");
        }
    }
    write_container(
        out,
        dir,
        target,
        part_limit,
        artifact_id,
        src.payload_bytes(),
        &mut |at, buf| src.read_range(at, buf),
    )
}

/// Writes an artifact whose directory is `dir` (its `files` table is rebuilt) and whose
/// logical payload is `payload` bytes produced by `fill(offset, buf)` in increasing offsets.
/// Files are written under temporary names and renamed parts first, entry last, so a visible
/// entry always has its parts; an existing `out` is never overwritten.
pub fn write_container(
    out: &Path,
    mut dir: Map<String, Value>,
    target: Container,
    part_limit: u64,
    artifact_id: [u8; 16],
    payload: u64,
    fill: &mut dyn FnMut(u64, &mut [u8]) -> Result<()>,
) -> Result<()> {
    if out.exists() {
        return bad(format!("{} already exists", out.display()));
    }
    let name = out
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| Error::Format("output needs a UTF-8 file name".into()))?;

    // Reserve JSON space, lay out files, and grow the reservation until the directory fits.
    let mut reserve = PAGE - HEADER;
    let (json, sizes) = loop {
        let entry_start = align_up(HEADER + reserve, PAGE);
        if part_limit <= entry_start + PAGE {
            return bad("part limit too small");
        }
        let entry_cap = (part_limit - entry_start) / PAGE * PAGE;
        let part_cap = (part_limit - PAGE) / PAGE * PAGE;
        let mut sizes = vec![payload.min(entry_cap)];
        let mut left = payload - sizes[0];
        while left > 0 {
            sizes.push(left.min(part_cap));
            left -= sizes.last().unwrap();
        }
        let files: Vec<Value> = sizes
            .iter()
            .enumerate()
            .map(|(i, &b)| {
                let path = if i == 0 {
                    Value::Null
                } else {
                    Value::from(format!("{name}.part-{i:04}"))
                };
                serde_json::json!({"path": path, "payload_bytes": b})
            })
            .collect();
        dir.insert("files".into(), Value::Array(files));
        let json = serde_json::to_vec(&Value::Object(dir.clone()))
            .expect("JSON serialisation cannot fail");
        if json.len() as u64 <= reserve {
            break (json, sizes);
        }
        reserve = align_up(json.len() as u64 + HEADER, PAGE) - HEADER;
    };

    let (entry_magic, part_magic) = target.magics();
    let base = out.parent().unwrap_or(Path::new("."));
    let mut written = Vec::new();
    let result = (|| -> Result<()> {
        let mut logical = 0u64;
        for (i, &bytes) in sizes.iter().enumerate() {
            let final_path = if i == 0 {
                out.to_path_buf()
            } else {
                base.join(format!("{name}.part-{i:04}"))
            };
            let mut tmp_name = final_path.clone().into_os_string();
            tmp_name.push(".tmp-velox");
            let tmp = PathBuf::from(tmp_name);
            let io = |e| Error::Io(tmp.clone(), e);
            let mut f = io::BufWriter::with_capacity(8 << 20, File::create(&tmp).map_err(io)?);
            written.push((tmp.clone(), final_path));
            let mut header = Vec::with_capacity(PAGE as usize);
            if i == 0 {
                header.extend_from_slice(&entry_magic);
                header.extend_from_slice(&reserve.to_le_bytes());
                header.extend_from_slice(&artifact_id);
                header.extend_from_slice(&json);
                header.resize((HEADER + reserve) as usize, b' ');
                header.resize(align_up(HEADER + reserve, PAGE) as usize, 0);
            } else {
                header.extend_from_slice(&part_magic);
                header.extend_from_slice(&(i as u64).to_le_bytes());
                header.extend_from_slice(&artifact_id);
                header.resize(PAGE as usize, 0);
            }
            f.write_all(&header).map_err(io)?;
            let mut chunk = vec![0u8; 64 << 20];
            let mut done = 0;
            while done < bytes {
                let n = (bytes - done).min(chunk.len() as u64) as usize;
                fill(logical + done, &mut chunk[..n])?;
                f.write_all(&chunk[..n]).map_err(io)?;
                done += n as u64;
            }
            f.flush().map_err(io)?;
            logical += bytes;
        }
        // Parts first, entry last: an entry on disk always has its parts.
        for (tmp, fin) in written.iter().rev() {
            std::fs::rename(tmp, fin).map_err(|e| Error::Io(fin.clone(), e))?;
        }
        Ok(())
    })();
    if result.is_err() {
        for (tmp, _) in &written {
            let _ = std::fs::remove_file(tmp);
        }
    }
    result
}

/// What [`compose_alternates`] takes from the alternate artifact and leaves out of the base.
pub struct ComposeSpec<'a> {
    /// Bindings of the alternate artifact to take.
    pub pick: &'a dyn Fn(&str) -> bool,
    /// Picked bindings that replace the base's under the same name (else `<name>@<suffix>`).
    pub replace: &'a dyn Fn(&str) -> bool,
    /// Bindings of the result to remove.
    pub drop: &'a dyn Fn(&str) -> bool,
    /// Components of the base to remove.
    pub drop_components: &'a [&'a str],
    /// Components of the alternate to add (their config copied; bindings under them that `pick`
    /// and `replace` select are added under their own names), with their resources.
    pub take_components: &'a [&'a str],
    pub suffix: &'a str,
}

/// Summary of [`compose_alternates`].
pub struct ComposeReport {
    /// Bindings taken from the alternate artifact (added as `<name>@<suffix>` or replacing).
    pub bindings: usize,
    /// Bindings removed by `drop`.
    pub dropped: usize,
    /// Base objects still referenced (the rest are not written).
    pub kept_base: usize,
    /// Objects copied from the alternate artifact (matrices and use auxiliaries).
    pub objects: usize,
    /// Bytes those objects add to the payload.
    pub bytes: u64,
    pub payload_bytes: u64,
}

/// Object ids a binding (or a use auxiliary) references: its `object` or its parts' objects.
fn referenced_objects(v: &Value) -> Vec<String> {
    match v.get("object").and_then(Value::as_str) {
        Some(id) => vec![id.to_string()],
        None => v
            .get("parts")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|p| p.get("object").and_then(Value::as_str).map(str::to_string))
            .collect(),
    }
}

/// `v` with every `object` id it (or its parts) names mapped through `rename`.
fn renamed_objects(v: &Value, rename: &dyn Fn(&str) -> String) -> Value {
    let mut v = v.clone();
    if let Some(id) = v.get("object").and_then(Value::as_str).map(str::to_string) {
        v["object"] = rename(&id).into();
    }
    for p in v
        .get_mut("parts")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        if let Some(id) = p.get("object").and_then(Value::as_str).map(str::to_string) {
            p["object"] = rename(&id).into();
        }
    }
    v
}

/// Writes `out` as a `.vi`: `base` unchanged, plus every binding of `alt` that `pick` selects as
/// `<name>@<suffix>`, an alternate encoding of the same parameter. The objects those bindings
/// reference and the auxiliaries of their uses (an A4 input divisor, say) are copied from `alt`
/// after `base`'s payload under ids `<suffix>/<id>`; the uses are copied with the parameter
/// renamed. Models decide what an alternate is for (Qwen3.5's `@prefill` MLP: the encoding used
/// above the decode widths). Picked bindings that `replace` selects take the base binding's own
/// name instead, and their uses replace the base's: the parameter switches encoding. Bindings
/// `drop` selects and components in `drop_components` (with their uses) are removed. The payload
/// keeps only the objects the result references, so replaced and dropped encodings cost no bytes.
/// An existing `out` is never overwritten.
pub fn compose_alternates(
    base: &Artifact,
    alt: &Artifact,
    spec: &ComposeSpec<'_>,
    out: &Path,
    part_limit: u64,
) -> Result<ComposeReport> {
    let (pick, replace, suffix) = (spec.pick, spec.replace, spec.suffix);
    if suffix.is_empty() || suffix.contains(['/', '@']) {
        return bad(format!(
            "suffix '{suffix}' must be non-empty without '/' or '@'"
        ));
    }
    let empty = Map::new();
    let alt_bindings = alt.directory["bindings"].as_object().unwrap_or(&empty);
    let picked: Vec<(&String, &Value)> = alt_bindings.iter().filter(|(n, _)| pick(n)).collect();
    if picked.is_empty() {
        return bad("no binding of the alternate artifact matches");
    }
    let mut dir = base.directory.clone();
    let rename = |id: &str| format!("{suffix}/{id}");
    let mut wanted: Vec<String> = Vec::new();
    let taken = |name: &str| {
        spec.take_components
            .iter()
            .any(|c| name.strip_prefix(*c).is_some_and(|r| r.starts_with('/')))
    };
    for id in spec.take_components {
        let Some(c) = alt.directory["components"].get(*id) else {
            return bad(format!("alternate has no component '{id}'"));
        };
        // Its resources (e.g. a vision tower's preprocessor config) come along as copied
        // objects, under the copies' renamed ids.
        let mut c = c.clone();
        if let Some(res) = c.get_mut("resources").and_then(Value::as_object_mut) {
            for r in res.values_mut() {
                let Some(obj) = r.as_str().map(str::to_string) else {
                    return bad(format!("component '{id}' has a non-string resource"));
                };
                *r = rename(&obj).into();
                wanted.push(obj);
            }
        }
        let comps = dir
            .get_mut("components")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| Error::Format("components must be an object".into()))?;
        // Taken and dropped: the alternate's component replaces the base's (a new drafter, say).
        if comps.contains_key(*id) && !spec.drop_components.contains(id) {
            return bad(format!(
                "base already has component '{id}' (also --drop-components it to replace it)"
            ));
        }
        comps.insert(id.to_string(), c);
    }
    {
        let bindings = dir
            .get_mut("bindings")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| Error::Format("bindings must be an object".into()))?;
        for (name, v) in &picked {
            let new = if replace(name) {
                if !bindings.contains_key(*name) && !taken(name) {
                    return bad(format!("base has no binding '{name}' to replace"));
                }
                name.to_string()
            } else {
                format!("{name}@{suffix}")
            };
            if new != **name && bindings.contains_key(&new) {
                return bad(format!("base already has binding '{new}'"));
            }
            wanted.extend(referenced_objects(v));
            bindings.insert(new, renamed_objects(v, &rename));
        }
    }
    let mut uses: Vec<Value> = Vec::new();
    for u in alt.directory["uses"].as_array().into_iter().flatten() {
        let Some(param) = u["parameter"].as_str() else {
            continue;
        };
        if !picked.iter().any(|(n, _)| n.as_str() == param) {
            continue;
        }
        let mut u = u.clone();
        if !replace(param) {
            u["parameter"] = format!("{param}@{suffix}").into();
        }
        if let Some(aux) = u.get_mut("auxiliaries").and_then(Value::as_object_mut) {
            for v in aux.values_mut() {
                wanted.extend(referenced_objects(v));
                *v = renamed_objects(v, &rename);
            }
        }
        uses.push(u);
    }
    let base_uses = dir
        .get_mut("uses")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| Error::Format("uses must be an array".into()))?;
    base_uses.retain(|u| {
        !u["parameter"]
            .as_str()
            .is_some_and(|p| replace(p) && picked.iter().any(|(n, _)| n.as_str() == p))
    });
    base_uses.extend(uses);

    // Drops: bindings, then the uses of parameters no longer bound, then components.
    let mut dropped = 0;
    if let Some(b) = dir.get_mut("bindings").and_then(Value::as_object_mut) {
        let before = b.len();
        b.retain(|name, _| !(spec.drop)(name));
        dropped = before - b.len();
    }
    let bound: std::collections::HashSet<String> = dir["bindings"]
        .as_object()
        .map(|b| b.keys().cloned().collect())
        .unwrap_or_default();
    if let Some(u) = dir.get_mut("uses").and_then(Value::as_array_mut) {
        u.retain(|u| u["parameter"].as_str().is_some_and(|p| bound.contains(p)));
    }
    if let Some(c) = dir.get_mut("components").and_then(Value::as_object_mut) {
        for id in spec.drop_components {
            if spec.take_components.contains(id) {
                continue; // replaced above
            }
            if c.remove(*id).is_none() {
                return bad(format!("base has no component '{id}'"));
            }
        }
    }

    // Every object the result references: bindings, use auxiliaries, component resources.
    let mut referenced: std::collections::HashSet<String> = std::collections::HashSet::new();
    for v in dir["bindings"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(_, v)| v)
    {
        referenced.extend(referenced_objects(v));
    }
    for u in dir["uses"].as_array().into_iter().flatten() {
        for (_, v) in u
            .get("auxiliaries")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            referenced.extend(referenced_objects(v));
        }
    }
    for (_, c) in dir["components"].as_object().into_iter().flatten() {
        for (_, r) in c
            .get("resources")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            referenced.extend(r.as_str().map(str::to_string));
        }
    }

    // Kept objects: the base's in its order, then the copies in `alt`'s, each 256-aligned.
    wanted.sort();
    wanted.dedup();
    let mut copies: Vec<&Object> = wanted
        .iter()
        .map(|id| {
            alt.object(id).ok_or_else(|| {
                Error::Format(format!("alternate binding names missing object {id}"))
            })
        })
        .collect::<Result<_>>()?;
    copies.sort_by_key(|o| o.offset);
    let entries = |a: &Artifact| -> HashMap<String, Value> {
        a.directory["objects"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|o| Some((o.get("id")?.as_str()?.to_string(), o.clone())))
            .collect()
    };
    let (base_entries, alt_entries) = (entries(base), entries(alt));
    // (offset, bytes, from alt, source offset)
    let mut segments: Vec<(u64, u64, bool, u64)> = Vec::new();
    let mut objects: Vec<Value> = Vec::new();
    let mut cursor = 0u64;
    let mut place = |id: String, o: &Object, from_alt: bool, entry: &Value| {
        let offset = align_up(cursor, 256);
        let mut entry = entry.clone();
        entry["id"] = id.into();
        entry["offset"] = offset.into();
        objects.push(entry);
        segments.push((offset, o.bytes, from_alt, o.offset));
        cursor = offset + o.bytes;
    };
    let mut kept_base = 0;
    for o in &base.objects {
        if referenced.contains(&o.id) {
            let entry = base_entries
                .get(&o.id)
                .ok_or_else(|| Error::Format(format!("object {} has no directory entry", o.id)))?;
            place(o.id.clone(), o, false, entry);
            kept_base += 1;
        }
    }
    for o in &copies {
        let id = rename(&o.id);
        if base.object(&id).is_some() {
            return bad(format!("base already has object {id}"));
        }
        let entry = alt_entries
            .get(&o.id)
            .ok_or_else(|| Error::Format(format!("object {} has no directory entry", o.id)))?;
        place(id, o, true, entry);
    }
    dir.insert("objects".into(), Value::Array(objects));
    let mut v = Map::new();
    v.insert("format_version".into(), 1.into());
    v.insert("source_container".into(), base.container.to_string().into());
    v.insert("source_artifact_id".into(), hex(&base.artifact_id).into());
    v.insert("alternates_from".into(), hex(&alt.artifact_id).into());
    v.insert("alternates_suffix".into(), suffix.into());
    dir.insert("velox".into(), Value::Object(v));

    let added: u64 = copies.iter().map(|o| o.bytes).sum();
    write_container(
        out,
        dir,
        Container::VeloxV1,
        part_limit,
        new_artifact_id(),
        cursor,
        &mut |at, buf| {
            // [at, at + len): the placed objects with zero padding between them.
            let end = at + buf.len() as u64;
            buf.fill(0);
            let first = segments.partition_point(|&(off, bytes, ..)| off + bytes <= at);
            for &(off, bytes, from_alt, src) in &segments[first..] {
                if off >= end {
                    break;
                }
                let (a, e) = (off.max(at), (off + bytes).min(end));
                let dst = &mut buf[(a - at) as usize..(e - at) as usize];
                let from = if from_alt { alt } else { base };
                from.read_range(src + (a - off), dst)?;
            }
            Ok(())
        },
    )?;
    Ok(ComposeReport {
        bindings: picked.len(),
        dropped,
        objects: copies.len(),
        kept_base,
        bytes: added,
        payload_bytes: cursor,
    })
}

/// `(new offset, bytes, source offset)` of each object a [`subset`] keeps, in increasing offsets.
pub type Segments = Vec<(u64, u64, u64)>;

/// `dir` reduced to the bindings `keep` accepts (and the uses naming them), the components named
/// in `components`, and the objects those bindings and the components' resources name, laid out
/// back to back (256-aligned) in source order. Returns the directory, where each kept object comes
/// from, and the new payload length; [`copy_segments`] fills the payload. An artifact with no
/// components is a binding pack: the `--alt` of a compose, or a donor of an importer.
pub fn subset(
    dir: &Map<String, Value>,
    keep: &dyn Fn(&str) -> bool,
    components: &[&str],
) -> Result<(Map<String, Value>, Segments, u64)> {
    let mut out = dir.clone();
    let mut wanted = std::collections::HashSet::new();
    let mut comps = Map::new();
    for id in components {
        let c = dir["components"]
            .get(*id)
            .ok_or_else(|| Error::Format(format!("no component '{id}'")))?;
        for r in c["resources"].as_object().into_iter().flatten().filter_map(|(_, v)| v.as_str()) {
            wanted.insert(r.to_string());
        }
        comps.insert(id.to_string(), c.clone());
    }
    let bindings: Map<String, Value> = dir["bindings"]
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(k, _)| keep(k))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    if bindings.is_empty() {
        return bad("no binding matches");
    }
    for b in bindings.values() {
        let parts = b["parts"].as_array().into_iter().flatten().map(|p| &p["object"]);
        for o in std::iter::once(&b["object"]).chain(parts).filter_map(Value::as_str) {
            wanted.insert(o.to_string());
        }
    }
    let uses: Vec<Value> = dir["uses"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|u| u["parameter"].as_str().is_some_and(keep))
        .cloned()
        .collect();
    // Objects a kept use names (activation divisors).
    for u in &uses {
        for aux in u["auxiliaries"].as_object().into_iter().flatten().map(|(_, a)| a) {
            if let Some(o) = aux["object"].as_str() {
                wanted.insert(o.to_string());
            }
        }
    }
    let mut objects = Vec::new();
    let mut segments = Vec::new();
    let mut cursor = 0u64;
    for o in dir["objects"].as_array().into_iter().flatten() {
        let Some(id) = o["id"].as_str().filter(|id| wanted.contains(*id)) else {
            continue;
        };
        wanted.remove(id);
        let (src, bytes) = (o["offset"].as_u64().unwrap_or(0), o["bytes"].as_u64().unwrap_or(0));
        let at = align_up(cursor, 256);
        let mut e = o.clone();
        e["offset"] = at.into();
        objects.push(e);
        segments.push((at, bytes, src));
        cursor = at + bytes;
    }
    if let Some(id) = wanted.iter().next() {
        return bad(format!("kept bindings name missing object {id}"));
    }
    out.insert("components".into(), Value::Object(comps));
    out.insert("bindings".into(), Value::Object(bindings));
    out.insert("uses".into(), Value::Array(uses));
    out.insert("objects".into(), Value::Array(objects));
    Ok((out, segments, cursor))
}

/// Fills `buf` (logical offset `at` of a [`subset`] payload) from the source payload through
/// `segments`; the alignment gaps are zeros.
pub fn copy_segments(
    segments: &Segments,
    read_src: &mut dyn FnMut(u64, &mut [u8]) -> Result<()>,
    at: u64,
    buf: &mut [u8],
) -> Result<()> {
    buf.fill(0);
    let end = at + buf.len() as u64;
    let first = segments.partition_point(|s| s.0 + s.1 <= at);
    for &(off, bytes, src) in segments[first..].iter().take_while(|s| s.0 < end) {
        let (lo, hi) = (off.max(at), (off + bytes).min(end));
        read_src(src + (lo - off), &mut buf[(lo - at) as usize..(hi - at) as usize])?;
    }
    Ok(())
}

/// Writes the [`subset`] of `src` that `keep` and `components` select as a `.vi` at `out`;
/// returns (bindings, objects, payload bytes).
pub fn extract(
    src: &Artifact,
    out: &Path,
    keep: &dyn Fn(&str) -> bool,
    components: &[&str],
    part_limit: u64,
) -> Result<(usize, usize, u64)> {
    let (mut dir, segments, payload) = subset(&src.directory, keep, components)?;
    let mut v = Map::new();
    v.insert("format_version".into(), 1.into());
    v.insert("source_container".into(), src.container.to_string().into());
    v.insert("source_artifact_id".into(), hex(&src.artifact_id).into());
    v.insert("extracted".into(), true.into());
    dir.insert("velox".into(), Value::Object(v));
    let bindings = dir["bindings"].as_object().map_or(0, Map::len);
    write_container(
        out,
        dir,
        Container::VeloxV1,
        part_limit,
        new_artifact_id(),
        payload,
        &mut |at, buf| copy_segments(&segments, &mut |a, b| src.read_range(a, b), at, buf),
    )?;
    Ok((bindings, segments.len(), payload))
}

/// A new artifact id from time and process entropy (not cryptographic; it only pairs files).
pub fn new_artifact_id() -> [u8; 16] {
    use std::hash::{BuildHasher, Hasher};
    let mut id = [0u8; 16];
    for half in id.chunks_mut(8) {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u128(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
        );
        half.copy_from_slice(&h.finish().to_le_bytes());
    }
    id
}

#[cfg(test)]
mod tests;
