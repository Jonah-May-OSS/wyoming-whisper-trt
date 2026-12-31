use crate::runtime::{DeviceIdentity, Model};
use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use std::{
    cmp::Reverse,
    fs, io,
    path::{Path, PathBuf},
};
use wtrt::Manifest;

#[derive(Clone, Copy, ValueEnum)]
pub enum ComputeType {
    Float16,
    Float32,
    Int8,
}

impl ComputeType {
    fn as_str(self) -> &'static str {
        match self {
            Self::Float16 => "float16",
            Self::Float32 => "float32",
            Self::Int8 => "int8",
        }
    }
}

pub struct Selection {
    pub checkpoint: Option<PathBuf>,
    pub directory: PathBuf,
    pub model: Option<String>,
    pub compute_type: Option<ComputeType>,
    pub workspace_mb: Option<u64>,
    pub debug: bool,
}

pub struct Loaded {
    pub model: Model,
    pub name: String,
    pub path: PathBuf,
}

impl Selection {
    pub fn validate(&self) -> Result<()> {
        if let Some(model) = &self.model {
            model_stem(model)?;
        }
        ensure!(
            self.workspace_mb != Some(0),
            "--max-workspace-mb must be positive"
        );
        ensure!(
            self.checkpoint.is_none() || self.workspace_mb.is_none(),
            "--max-workspace-mb selects a cached checkpoint and cannot be combined with --checkpoint"
        );
        Ok(())
    }

    pub fn load(self) -> Result<Loaded> {
        let device = DeviceIdentity::detect()?;
        let cwd = std::env::current_dir().context("cannot resolve the checkpoint directory")?;
        if let Some(path) = &self.checkpoint {
            return self.load_path(cwd.join(path), &device, None);
        }
        let directory = cwd.join(&self.directory);
        let name = self.model.as_deref().unwrap_or("base");
        let compute = self.compute_type.unwrap_or(ComputeType::Float16).as_str();
        let prefix = format!("{}_{compute}_kvgraph4_ws", model_stem(name)?);
        let suffix = format!(
            "_sm{}_{}_trt{}.wtrt",
            device.sm,
            gpu_slug(&device.name),
            device.tensorrt.replace('.', "_"),
        );
        if self.debug {
            eprintln!(
                "Searching {} for {prefix}<workspace>{suffix}",
                directory.display()
            );
        }
        let mut candidates =
            cached_checkpoints(&directory, &prefix, &suffix, self.workspace_mb)?.into_iter();
        let Some((workspace, path)) = candidates.next() else {
            let workspace = self
                .workspace_mb
                .map_or_else(|| "<workspace>".to_owned(), |mb| mb.to_string());
            bail!(
                "missing engine checkpoint {}. Run the Whisper engine builder for this configuration.",
                directory
                    .join(format!("{prefix}{workspace}{suffix}"))
                    .display()
            );
        };
        let load =
            |(workspace, path)| self.load_path(path, &device, Some((name, compute, workspace)));
        let mut loaded = load((workspace, path));
        for candidate in candidates {
            match &loaded {
                Ok(_) => return loaded,
                Err(error) => eprintln!("Checkpoint rejected: {error:#}"),
            }
            loaded = load(candidate);
        }
        loaded
    }

    fn load_path(
        &self,
        path: PathBuf,
        device: &DeviceIdentity,
        cached: Option<(&str, &str, u64)>,
    ) -> Result<Loaded> {
        let mut info = None;
        let model = Model::load(&path, device, |manifest| {
            info = Some(validate_manifest(
                manifest,
                device,
                cached,
                self.model.as_deref(),
                self.compute_type.map(ComputeType::as_str),
            )?);
            Ok(())
        })
        .with_context(|| format!("could not load {}", path.display()))?;
        let (name, compute) = info.context("checkpoint identity was not read")?;
        eprintln!(
            "Loaded Whisper TRT checkpoint {} model={name} compute_type={compute} decoder_mode=kv_graph gpu_arch=sm{} gpu_name={:?} tensorrt_version={}",
            path.display(),
            device.sm,
            device.name,
            device.tensorrt
        );
        Ok(Loaded { model, name, path })
    }
}

fn model_stem(model: &str) -> Result<String> {
    ensure!(
        matches!(
            model,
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
        ),
        "unsupported Whisper model {model:?}"
    );
    Ok(format!("{}_trt", model.replace(['.', '-'], "_")))
}

fn gpu_slug(name: &str) -> String {
    name.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("-")
        .to_ascii_lowercase()
}

fn cached_checkpoints(
    directory: &Path,
    prefix: &str,
    suffix: &str,
    workspace: Option<u64>,
) -> Result<Vec<(u64, PathBuf)>> {
    let mut candidates = Vec::new();
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(candidates),
        Err(e) => return Err(e).with_context(|| format!("read cache {}", directory.display())),
    };
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        let Some(raw) = name
            .to_str()
            .and_then(|name| name.strip_prefix(prefix)?.strip_suffix(suffix))
        else {
            continue;
        };
        let Ok(mb) = raw.parse::<u64>() else {
            continue;
        };
        if mb > 0
            && raw == mb.to_string()
            && workspace.is_none_or(|want| want == mb)
            && entry.path().is_file()
        {
            candidates.push((mb, entry.path()));
        }
    }
    candidates.sort_unstable_by_key(|(mb, _)| Reverse(*mb));
    Ok(candidates)
}

fn validate_manifest(
    manifest: &Manifest,
    device: &DeviceIdentity,
    cached: Option<(&str, &str, u64)>,
    model: Option<&str>,
    compute: Option<&str>,
) -> Result<(String, String)> {
    let meta = &manifest.meta;
    let required = cached.is_some();
    let model_name = cached.map(|c| c.0).or(model);
    let compute_type = cached.map(|c| c.1).or(compute);
    let identity = |key: &str, wanted: Option<&str>, must_exist: bool| -> Result<Option<&str>> {
        let Some(value) = meta.get(key) else {
            ensure!(!must_exist, "checkpoint identity is missing {key}");
            return Ok(None);
        };
        let actual = value
            .as_str()
            .with_context(|| format!("invalid checkpoint identity {key}: {value}"))?;
        if let Some(wanted) = wanted {
            ensure!(
                actual == wanted,
                "checkpoint {key} is {actual:?}, expected {wanted:?}"
            );
        }
        Ok(Some(actual))
    };

    let sm = format!("sm{}", device.sm);
    identity("gpu_arch", Some(&sm), required)?;
    identity("gpu_name", Some(&device.name), required)?;
    identity("tensorrt_version", Some(&device.tensorrt), required)?;
    identity("decoder_mode", Some("kv_graph"), required)?;
    let name = identity("model", model_name, required)?
        .map(str::to_owned)
        .or_else(|| model_name.map(str::to_owned))
        .unwrap_or_else(|| "base.en".to_owned());
    let compute = identity("compute_type", compute_type, required || compute.is_some())?;
    if let Some(compute) = compute {
        ensure!(
            matches!(compute, "float16" | "float32" | "int8"),
            "unsupported checkpoint compute_type {compute:?}"
        );
    }
    if let Some((_, _, workspace)) = cached {
        ensure!(
            meta.get("builder_flags")
                .and_then(|flags| flags.as_array())
                .is_some_and(|flags| flags.iter().any(|flag| flag == "EXCLUDE_LEAN_RUNTIME")),
            "cached checkpoint missing EXCLUDE_LEAN_RUNTIME builder flag"
        );
        if let Some(value) = meta.get("workspace_mb") {
            ensure!(
                value.as_u64() == Some(workspace),
                "checkpoint workspace_mb is {value}, expected {workspace}"
            );
        }
    }
    Ok((name, compute.unwrap_or("unknown").to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn device() -> DeviceIdentity {
        DeviceIdentity {
            name: "NVIDIA GeForce RTX 4080".into(),
            sm: 89,
            tensorrt: "11.5.0.63".into(),
        }
    }

    fn manifest() -> Manifest {
        Manifest {
            format: wtrt::FORMAT.into(),
            format_version: wtrt::FORMAT_VERSION,
            engines: Default::default(),
            arrays: Default::default(),
            meta: json!({
                "model": "base.en",
                "compute_type": "float16",
                "gpu_arch": "sm89",
                "gpu_name": "NVIDIA GeForce RTX 4080",
                "tensorrt_version": "11.5.0.63",
                "decoder_mode": "kv_graph",
                "builder_flags": ["VERSION_COMPATIBLE", "EXCLUDE_LEAN_RUNTIME"]
            })
            .as_object()
            .unwrap()
            .clone(),
        }
    }

    #[test]
    fn production_manifest_must_match_checkpoint_selection_and_device() {
        let device = device();
        let cached = Some(("base.en", "float16", 1024));
        let valid = manifest();
        assert_eq!(
            validate_manifest(&valid, &device, cached, None, None).unwrap(),
            ("base.en".into(), "float16".into())
        );
        for (field, value) in [
            ("model", json!("small.en")),
            ("compute_type", json!("float32")),
            ("gpu_arch", json!("sm86")),
            ("gpu_name", json!("NVIDIA RTX A6000")),
            ("tensorrt_version", json!("11.5.0.62")),
            ("decoder_mode", json!("simple")),
            ("builder_flags", json!(["VERSION_COMPATIBLE"])),
            ("workspace_mb", json!(2048)),
        ] {
            let mut modified = manifest();
            modified.meta.insert(field.into(), value);
            assert!(validate_manifest(&modified, &device, cached, None, None).is_err());
        }
        let mut modified = manifest();
        modified.meta.remove("model");
        assert!(validate_manifest(&modified, &device, cached, None, None).is_err());
    }

    #[test]
    fn explicit_legacy_checkpoint_does_not_require_deployment_identity() {
        let device = device();
        let mut legacy = manifest();
        legacy.meta.clear();
        assert_eq!(
            validate_manifest(&legacy, &device, None, Some("small.en"), None).unwrap(),
            ("small.en".into(), "unknown".into())
        );
        legacy.meta.insert("gpu_arch".into(), Value::from("sm86"));
        assert!(validate_manifest(&legacy, &device, None, Some("small.en"), None).is_err());
    }

    #[test]
    fn workspace_search_uses_only_canonical_matching_files() {
        let dir =
            std::env::temp_dir().join(format!("whisper-server-cache-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());
        let prefix = format!("{}_float16_kvgraph4_ws", model_stem("base.en").unwrap());
        let suffix = format!("_sm89_{}_trt11_5_0_63.wtrt", gpu_slug(&device().name));
        for workspace in ["512", "4096", "08000"] {
            fs::write(dir.join(format!("{prefix}{workspace}{suffix}")), []).unwrap();
        }
        fs::write(
            dir.join(format!("{prefix}8192{}", suffix.replace("sm89", "sm86"))),
            [],
        )
        .unwrap();
        fs::create_dir(dir.join(format!("{prefix}2048{suffix}"))).unwrap();

        let workspaces = |exact| {
            cached_checkpoints(&dir, &prefix, &suffix, exact)
                .unwrap()
                .into_iter()
                .map(|(mb, _)| mb)
                .collect::<Vec<_>>()
        };
        assert_eq!(workspaces(None), [4096, 512]);
        assert_eq!(workspaces(Some(512)), [512]);
        assert!(workspaces(Some(2048)).is_empty());
    }
}
