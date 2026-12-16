//! Assemble the four reference ONNX graphs from pinned OpenAI weight archives.
//! Never interpret data.pkl. Only read named raw storage entries after verifying
//! the entire archive, then check every reconstructed file before TensorRT sees it.
use super::*;
use half::f16;
use std::{
    io::{BufWriter, Cursor, Seek},
    process::Command,
};
use zip::ZipArchive;

type Graphs = ZipArchive<Cursor<&'static [u8]>>;

#[derive(Deserialize)]
struct Layout {
    sha256: String,
    files: BTreeMap<String, Vec<Storage>>,
}

// Source ZIP entry, source/destination element widths, original column
// count for a transposed matrix (zero for contiguous copies).
#[derive(Deserialize)]
struct Storage(String, usize, usize, usize);

pub struct Recipe {
    pub bundle: Bundle,
    graphs: Graphs,
    layout: Layout,
}

fn read<R: Read + Seek>(archive: &mut ZipArchive<R>, entry: &str) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    archive
        .by_name(entry)
        .with_context(|| format!("missing {entry}"))?
        .read_to_end(&mut bytes)?;
    Ok(bytes)
}

impl Recipe {
    pub fn open(model: &str) -> Result<Self> {
        let data: &'static [u8] = match model {
            "tiny.en" => include_bytes!("../graphs/tiny.en.zip"),
            "tiny" => include_bytes!("../graphs/tiny.zip"),
            "base.en" => include_bytes!("../graphs/base.en.zip"),
            "base" => include_bytes!("../graphs/base.zip"),
            "small.en" => include_bytes!("../graphs/small.en.zip"),
            "small" => include_bytes!("../graphs/small.zip"),
            _ => anyhow::bail!("no built-in graphs for {model}, supply --bundle or --checkpoint"),
        };
        let mut graphs = ZipArchive::new(Cursor::new(data))?;
        let bundle = Bundle::from_manifest(&read(&mut graphs, "manifest.json")?)?;
        ensure!(
            bundle.meta["model"] == model && bundle.meta["compute_type"] == "float16",
            "wrong graph template"
        );
        let layout: Layout = serde_json::from_slice(&read(&mut graphs, "layout.json")?)?;
        ensure!(
            layout.sha256.len() == 64 && hex::decode(&layout.sha256).is_ok(),
            "invalid model digest"
        );
        Ok(Self {
            bundle,
            graphs,
            layout,
        })
    }

    pub fn stage(mut self, dir: &Path, weights: Option<&Path>) -> Result<Bundle> {
        let downloaded = dir.join("weights.pt");
        let path = match weights {
            Some(path) => path,
            None => {
                let model = self.bundle.meta["model"]
                    .as_str()
                    .context("missing model")?;
                let url = format!(
                    "https://openaipublic.azureedge.net/main/whisper/models/{}/{model}.pt",
                    self.layout.sha256
                );
                eprintln!("Downloading OpenAI Whisper {model}");
                let status = Command::new("curl")
                    .args([
                        "--fail",
                        "--silent",
                        "--show-error",
                        "--location",
                        "--proto",
                        "=https",
                        "--retry",
                        "4",
                        "--connect-timeout",
                        "30",
                        "--output",
                    ])
                    .arg(&downloaded)
                    .arg(url)
                    .status()
                    .context("starting curl")?;
                ensure!(status.success(), "weight download failed ({status})");
                &downloaded
            }
        };
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        ensure!(
            file_digest(&mut file)? == self.layout.sha256,
            "OpenAI weight checksum mismatch"
        );
        file.rewind()?;
        let mut archive = ZipArchive::new(file)?;
        for path in self.bundle.files.keys() {
            let dest = dir.join(path);
            fs::create_dir_all(dest.parent().context("missing directory")?)?;
            let mut out = BufWriter::new(File::create(dest)?);
            if path.ends_with(".onnx") {
                io::copy(&mut self.graphs.by_name(path)?, &mut out)?;
            } else {
                if path.ends_with(".npy") {
                    io::copy(&mut self.graphs.by_name("header")?, &mut out)?;
                }
                for storage in self
                    .layout
                    .files
                    .get(path)
                    .context("missing graph layout")?
                {
                    match storage {
                        Storage(name, 0, 0, 0) => {
                            io::copy(&mut self.graphs.by_name(name)?, &mut out)?;
                        }
                        Storage(name, 2, 2, 0) => {
                            io::copy(&mut archive.by_name(name)?, &mut out)?;
                        }
                        Storage(name, 2, 4, 0) => {
                            let data = read(&mut archive, name)?;
                            let (values, remainder) = data.as_chunks::<2>();
                            ensure!(remainder.is_empty(), "truncated half value");
                            for &b in values {
                                out.write_all(&f16::from_le_bytes(b).to_f32().to_le_bytes())?;
                            }
                        }
                        Storage(name, 2, 2, cols) => {
                            transpose(&read(&mut archive, name)?, *cols, &mut out)?
                        }
                        _ => anyhow::bail!("unknown storage layout for {path}"),
                    }
                }
            }
            out.flush()?;
        }
        fs::write(
            dir.join("manifest.json"),
            read(&mut self.graphs, "manifest.json")?,
        )?;
        Bundle::load(dir)
    }
}

// Read the vocabulary projection in small tiles to avoid a second full
// embedding allocation and strided reads through a 50k-row matrix.
fn transpose(data: &[u8], cols: usize, out: &mut impl Write) -> Result<()> {
    ensure!(
        cols > 0 && data.len().is_multiple_of(2 * cols),
        "invalid embedding dimensions"
    );
    let rows = data.len() / (2 * cols);
    for start in (0..cols).step_by(32) {
        let width = (cols - start).min(32);
        let mut tile = vec![0; 2 * width * rows];
        for (r, row) in data.chunks_exact(2 * cols).enumerate() {
            for c in 0..width {
                let idx = 2 * (c * rows + r);
                let offset = 2 * (start + c);
                tile[idx..idx + 2].copy_from_slice(&row[offset..offset + 2]);
            }
        }
        out.write_all(&tile)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn embedded_manifests_and_layouts_agree() -> Result<()> {
        for model in ["tiny.en", "tiny", "base.en", "base", "small.en", "small"] {
            let mut recipe = Recipe::open(model)?;
            for name in recipe.bundle.files.keys() {
                if name.ends_with(".onnx") {
                    let bytes = read(&mut recipe.graphs, name)?;
                    assert_eq!(
                        hex::encode(Sha256::digest(bytes)),
                        recipe.bundle.files[name]
                    );
                } else {
                    assert!(!recipe.layout.files[name].is_empty());
                }
            }
        }
        assert!(Recipe::open("../other").is_err());
        Ok(())
    }
    #[test]
    fn wrong_weights_fail_before_extraction() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("bad.pt");
        fs::write(&path, b"bad")?;
        assert!(Recipe::open("base")?
            .stage(dir.path(), Some(&path))
            .is_err());
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        Ok(())
    }
    #[test]
    fn transpose_handles_partial_tiles() -> Result<()> {
        let mut result = Vec::new();
        let input: Vec<_> = (0u16..66).flat_map(u16::to_le_bytes).collect();
        transpose(&input, 33, &mut result)?;
        let expected: Vec<_> = (0u16..33)
            .flat_map(|n| [n, n + 33])
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(result, expected);
        Ok(())
    }
}
