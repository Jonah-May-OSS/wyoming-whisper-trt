//! Validate a staged Whisper ONNX bundle and publish a v1 checkpoint.
//! Treat bundles and caches as trusted local inputs, mounted read-only during use.
pub mod graphs;
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;
use wtrt::Checkpoint;
use zip::{write::SimpleFileOptions, CompressionMethod, ZipWriter};

const ENGINES: [&str; 4] = ["cross_kv", "prefill", "decoder_step_graph", "audio_encoder"];
const POS: &str = "audio_encoder.positional_embedding";
type Shapes = [Vec<i64>; 3];

#[derive(Deserialize)]
pub struct Engine {
    pub onnx: String,
    pub external_files: Vec<String>,
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
    pub input_flattener: Value,
    pub output_flattener: Value,
    pub profiles: BTreeMap<String, Shapes>,
    pub workspace_bytes: u64,
    pub optimization_level: Option<i32>,
}

#[derive(Deserialize)]
pub struct Bundle {
    format: String,
    format_version: u32,
    pub meta: Value,
    files: BTreeMap<String, String>,
    engines: BTreeMap<String, Engine>,
    arrays: BTreeMap<String, wtrt::ArrayInfo>,
    #[serde(skip)]
    digest: String,
}

pub struct Target {
    pub gpu: String,
    pub sm: u32,
    pub version: String,
}

impl Target {
    /// Validate a trusted, immutable version 1 archive before adding a mel kernel.
    /// Neither the ONNX bundle nor the original builder timing data is required.
    pub fn verify_existing(&self, path: &Path, model: &str, compute: &str) -> Result<()> {
        // SAFETY: as for native cache reuse, published plans must never change in place.
        let checkpoint = unsafe { Checkpoint::open(path)? };
        let m = checkpoint.manifest();
        for (field, expected) in [
            ("model", model),
            ("compute_type", compute),
            ("decoder_mode", "kv_graph"),
            ("gpu_name", self.gpu.as_str()),
            ("tensorrt_version", self.version.as_str()),
            ("gpu_arch", &format!("sm{}", self.sm)),
        ] {
            ensure!(
                m.meta.get(field).and_then(Value::as_str) == Some(expected),
                "checkpoint does not match {field}={expected}"
            );
        }
        let flags = m
            .meta
            .get("builder_flags")
            .and_then(Value::as_array)
            .context("missing builder flags")?;
        for flag in ["VERSION_COMPATIBLE", "EXCLUDE_LEAN_RUNTIME"] {
            ensure!(flags.iter().any(|f| f == flag), "missing {flag}");
        }
        let dims = m.meta.get("dims").context("missing dimensions")?;
        let pos = m.arrays.get(POS).context("missing positional embedding")?;
        ensure!(
            matches!(compute, "float16" | "float32" | "int8")
                && !model.is_empty()
                && pos.dtype == "<f4"
                && pos.shape.len() == 2
                && !pos.shape.contains(&0)
                && dims["n_audio_ctx"] == pos.shape[0]
                && dims["n_audio_state"] == pos.shape[1],
            "incompatible Whisper checkpoint"
        );
        verify_plans(&checkpoint)
    }

    /// A native cache accumulates timings across partitions. Seed it once
    /// from the reference builder without modifying the shared legacy file.
    pub fn timings(&self, native: &Path, seed: Option<&Path>) -> Result<Vec<u8>> {
        match fs::read(native) {
            Ok(bytes) => return Ok(bytes),
            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
        let legacy =
            native.with_file_name(format!("timing_sm{}_trt{}.cache", self.sm, self.version));
        let path = seed.unwrap_or(&legacy);
        match fs::read(path) {
            Ok(bytes) => {
                ensure!(!bytes.is_empty(), "empty timing seed {}", path.display());
                eprintln!("Seeding TensorRT timings from {}", path.display());
                Ok(bytes)
            }
            Err(e) if seed.is_none() && e.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(e) => Err(e).with_context(|| format!("reading timing seed {}", path.display())),
        }
    }
}

fn fixed(dims: &[i64]) -> Shapes {
    std::array::from_fn(|_| dims.to_vec())
}

fn safe_file(dir: &Path, name: &str) -> Result<PathBuf> {
    let mut path = dir.to_owned();
    for component in name.split('/') {
        ensure!(
            !matches!(component, "" | "." | "..") && !component.contains(['\\', ':', '\0']),
            "invalid bundle path {name}"
        );
        path.push(component);
        ensure!(
            !fs::symlink_metadata(&path)?.is_symlink(),
            "symlink in {name}"
        );
    }
    ensure!(path.is_file(), "expected a regular file: {name}");
    Ok(path)
}

fn file_digest(file: &mut File) -> Result<String> {
    let mut hash = Sha256::new();
    let mut buf = [0; 64 * 1024];
    loop {
        match file.read(&mut buf) {
            Ok(0) => return Ok(hex::encode(hash.finalize())),
            Ok(n) => hash.update(&buf[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        }
    }
}

impl Bundle {
    pub fn load(dir: &Path) -> Result<Self> {
        let manifest = safe_file(dir, "manifest.json")?;
        ensure!(
            fs::metadata(&manifest)?.len() <= 1 << 20,
            "oversized bundle manifest"
        );
        let bytes = fs::read(manifest)?;
        let bundle = Self::from_manifest(&bytes)?;
        for (name, digest) in &bundle.files {
            let path = safe_file(dir, name).with_context(|| format!("checking {name}"))?;
            let mut file = File::open(path)?;
            ensure!(file.metadata()?.len() > 0, "empty {name}");
            ensure!(
                &file_digest(&mut file)? == digest,
                "checksum mismatch for {name}"
            );
        }
        Ok(bundle)
    }

    fn from_manifest(bytes: &[u8]) -> Result<Self> {
        let mut bundle: Self = serde_json::from_slice(bytes)?;
        bundle.digest = hex::encode(Sha256::digest(bytes));
        bundle.validate()?;
        Ok(bundle)
    }

    pub fn reusable(&self, path: &Path, target: &Target, mb: u64) -> bool {
        verify(path, &self.metadata(target, mb)).is_ok()
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.format == "whisper-trt-onnx-bundle" && self.format_version == 1,
            "unsupported ONNX bundle format"
        );
        let meta = &self.meta;
        ensure!(
            matches!(
                meta["model"].as_str(),
                Some(
                    "tiny.en"
                        | "base.en"
                        | "small.en"
                        | "tiny"
                        | "base"
                        | "small"
                        | "medium"
                        | "large"
                        | "large-v2"
                        | "large-v3"
                        | "large-v3-turbo"
                )
            ),
            "unsupported Whisper model"
        );
        ensure!(
            matches!(meta["compute_type"].as_str(), Some("float16" | "float32"))
                && meta["decoder_mode"] == "kv_graph"
                && meta["builder_flags"] == json!(["VERSION_COMPATIBLE", "EXCLUDE_LEAN_RUNTIME"]),
            "expected FP16/FP32 kv_graph and both lean runtime flags"
        );
        let dim = |key: &str| {
            meta["dims"][key]
                .as_i64()
                .filter(|v| (1..=1_000_000).contains(v))
                .with_context(|| format!("missing or invalid dimension {key}"))
        };
        let (audio, width, mels) = (dim("n_audio_ctx")?, dim("n_audio_state")?, dim("n_mels")?);
        let (text, layers, state) = (
            dim("n_text_ctx")?,
            dim("n_text_layer")?,
            dim("n_text_state")?,
        );
        for key in ["n_audio_head", "n_audio_layer", "n_vocab", "n_text_head"] {
            dim(key)?;
        }
        ensure!(
            audio == 1500 && text == 448 && matches!(mels, 80 | 128) && width == state,
            "incompatible Whisper dimensions"
        );
        ensure!(
            self.arrays.len() == 1 && self.engines.len() == 4,
            "incomplete bundle"
        );
        let array = self
            .arrays
            .get(POS)
            .context("missing positional embedding")?;
        ensure!(
            array.file == format!("arrays/{POS}.npy")
                && array.dtype == "<f4"
                && array.shape == [audio as u64, width as u64],
            "invalid positional embedding"
        );
        let mut referenced = BTreeSet::from([array.file.as_str()]);
        let mut workspace = None;
        for name in ENGINES {
            let engine = self
                .engines
                .get(name)
                .with_context(|| format!("missing {name}"))?;
            let kv = fixed(&[2, layers, 1, audio, state]);
            let (inputs, outputs) = match name {
                "cross_kv" => (vec![("xa", fixed(&[1, audio, width]))], vec!["cross_kv"]),
                "prefill" => (
                    vec![
                        ("tokens", [vec![1, 1], vec![1, 8], vec![1, text]]),
                        ("cross_kv", kv),
                    ],
                    vec!["next_token", "self_kv", "logits", "sot_logits"],
                ),
                "decoder_step_graph" => (
                    vec![
                        ("token", fixed(&[1, 1])),
                        ("pos", fixed(&[1])),
                        ("self_kv", fixed(&[2, layers, 1, text, state])),
                        ("cross_kv", kv),
                    ],
                    vec!["next_token", "new_self_kv", "logits"],
                ),
                "audio_encoder" => (
                    vec![
                        (
                            "x",
                            [
                                vec![1, mels, 1],
                                vec![1, mels, audio * 2],
                                vec![1, mels, audio * 2],
                            ],
                        ),
                        (
                            "positional_embedding",
                            [vec![1, width], vec![audio, width], vec![audio, width]],
                        ),
                    ],
                    vec!["output"],
                ),
                _ => unreachable!(),
            };
            ensure!(
                engine
                    .input_names
                    .iter()
                    .map(String::as_str)
                    .eq(inputs.iter().map(|(n, _)| *n))
                    && engine.output_names == outputs
                    && engine.profiles.len() == inputs.len()
                    && inputs
                        .iter()
                        .all(|(n, shapes)| engine.profiles.get(*n) == Some(shapes)),
                "invalid {name} bindings or optimization profile"
            );
            ensure!(
                engine.optimization_level == (name == "prefill").then_some(2),
                "invalid {name} optimization level"
            );
            ensure!(
                engine.workspace_bytes != 0
                    && engine.workspace_bytes.is_multiple_of(1 << 20)
                    && *workspace.get_or_insert(engine.workspace_bytes) == engine.workspace_bytes,
                "invalid or inconsistent engine workspace"
            );
            ensure!(referenced.insert(&engine.onnx), "duplicate ONNX path");
            for extra in &engine.external_files {
                referenced.insert(extra);
            }
        }
        ensure!(
            referenced
                .into_iter()
                .eq(self.files.keys().map(String::as_str)),
            "bundle inventory differs from ONNX and array references"
        );
        Ok(())
    }

    pub fn workspace_mb(&self) -> u64 {
        self.engines["audio_encoder"].workspace_bytes >> 20
    }

    fn metadata(&self, target: &Target, mb: u64) -> Value {
        let mut meta = self.meta.clone();
        meta["gpu_arch"] = json!(format!("sm{}", target.sm));
        meta["gpu_name"] = json!(target.gpu);
        meta["tensorrt_version"] = json!(target.version);
        meta["bundle_sha256"] = json!(self.digest);
        meta["workspace_mb"] = json!(mb);
        meta
    }

    pub fn filename(&self, target: &Target, mb: u64) -> String {
        let model = self.meta["model"]
            .as_str()
            .unwrap()
            .replace(['.', '-'], "_");
        let compute = self.meta["compute_type"].as_str().unwrap();
        let gpu = target
            .gpu
            .to_ascii_lowercase()
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("-");
        let version = target.version.replace('.', "_");
        format!(
            "{model}_trt_{compute}_kvgraph4_ws{mb}_sm{}_{gpu}_trt{version}.wtrt",
            target.sm
        )
    }

    /// Stream one engine at a time into a stored ZIP64 archive. No temporary
    /// plan copies and no partially written checkpoint at the public path.
    pub fn prepare(
        &self,
        bundle: &Path,
        dest: &Path,
        target: &Target,
        mb: u64,
        mut compile: impl FnMut(&str, &Engine, &mut dyn Write) -> Result<u64>,
    ) -> Result<()> {
        let meta = self.metadata(target, mb);
        if verify(dest, &meta).is_ok() {
            eprintln!("Reusing {}", dest.display());
            return Ok(());
        }
        let mut temp = NamedTempFile::new_in(dest.parent().context("missing output directory")?)?;
        let mut zip = ZipWriter::new(temp.as_file_mut());
        let opts = SimpleFileOptions::default()
            .compression_method(CompressionMethod::Stored)
            .large_file(true);
        let mut manifest = json!({
            "format": wtrt::FORMAT, "format_version": wtrt::FORMAT_VERSION,
            "meta": meta, "engines": {}, "arrays": self.arrays
        });
        for name in ENGINES {
            let engine = &self.engines[name];
            let file = format!("engines/{name}.engine");
            zip.start_file(&file, opts)?;
            eprintln!("Building {name}");
            let size =
                compile(name, engine, &mut zip).with_context(|| format!("building {name}"))?;
            ensure!(size > 0, "empty {name} plan");
            manifest["engines"][name] = json!({
                "file":file, "size":size, "input_names":engine.input_names, "output_names":engine.output_names,
                "input_flattener":engine.input_flattener, "output_flattener":engine.output_flattener,
            });
        }
        let pos = &self.arrays[POS].file;
        zip.start_file(pos, opts)?;
        io::copy(&mut File::open(safe_file(bundle, pos)?)?, &mut zip)?;
        zip.start_file("manifest.json", opts)?;
        serde_json::to_writer(&mut zip, &manifest)?;
        zip.finish()?.sync_all()?;
        verify(temp.path(), &meta)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            temp.as_file()
                .set_permissions(fs::Permissions::from_mode(0o644))?;
        }
        temp.persist(dest)?;
        eprintln!("Prepared {}", dest.display());
        Ok(())
    }
}

fn verify(path: &Path, meta: &Value) -> Result<()> {
    // SAFETY: writers publish by replacing the file, never mutate a mapped inode.
    let checkpoint = unsafe { Checkpoint::open(path)? };
    ensure!(
        checkpoint.manifest().meta == *meta.as_object().context("invalid metadata")?,
        "incompatible checkpoint identity"
    );
    verify_plans(&checkpoint)
}

fn verify_plans(checkpoint: &Checkpoint<'_>) -> Result<()> {
    let m = checkpoint.manifest();
    ensure!(
        m.engines.len() == ENGINES.len()
            && ENGINES
                .iter()
                .all(|name| m.engines.get(*name).is_some_and(|e| e.size > 0))
            && m.arrays.contains_key(POS),
        "incompatible checkpoint"
    );
    checkpoint.verify_all()?;
    Ok(())
}
