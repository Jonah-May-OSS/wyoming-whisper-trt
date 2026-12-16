use anyhow::{ensure, Context, Result};
use clap::Parser;
use std::{
    ffi::{c_char, c_void, CStr, CString},
    fs,
    io::Write,
    path::{Path, PathBuf},
    ptr,
};
use tempfile::NamedTempFile;
use whisper_builder::{Bundle, Engine, Target};

#[derive(Parser)]
#[command(about = "Prepare Whisper engines or verify an existing checkpoint on CUDA device zero")]
struct Args {
    /// Read-only directory containing the exported manifest.json and graphs.
    #[arg(long, conflicts_with = "checkpoint")]
    bundle: Option<PathBuf>,
    /// Use a local, checksum-pinned OpenAI .pt archive instead of downloading it.
    #[arg(long, conflicts_with_all = ["checkpoint", "bundle"])]
    weights: Option<PathBuf>,
    /// Verify existing plans and prepare the mel kernel beside them, without rebuilding.
    #[arg(long, requires_all = ["model", "compute_type"], conflicts_with_all = ["data_dir","timing_cache","max_workspace_mb"])]
    checkpoint: Option<PathBuf>,
    /// Shared writable directory for the checkpoint, timing cache and mel kernel.
    #[arg(long, required_unless_present_any = ["checkpoint", "check_bundle"])]
    data_dir: Option<PathBuf>,
    /// Verify every staged file and model setting without accessing CUDA or writing a cache.
    #[arg(long, conflicts_with_all = ["checkpoint", "data_dir", "timing_cache", "max_workspace_mb"])]
    check_bundle: bool,
    /// Read an initial timing cache from this path if no native timings exist.
    #[arg(long)]
    timing_cache: Option<PathBuf>,
    /// Whisper model (default base for built-in graphs).
    #[arg(long)]
    model: Option<String>,
    /// Graph precision (default float16 for built-in graphs).
    #[arg(long)]
    compute_type: Option<String>,
    /// Override the per-engine workspace budget from the bundle.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    max_workspace_mb: Option<u32>,
}

#[repr(C)]
struct Input {
    name: *const c_char,
    rank: i32,
    dims: [*const i64; 3],
}

#[repr(C)]
struct Buffer {
    data: *const u8,
    size: usize,
    owner: *mut c_void,
}

unsafe extern "C" {
    fn device_info(name: *mut c_char, size: usize, sm: *mut u32, version: *mut i32) -> bool;
    fn compile_onnx(
        path: *const c_char,
        inputs: *const Input,
        ninputs: i32,
        outputs: *const *const c_char,
        noutputs: i32,
        workspace: usize,
        optimization: i32,
        timing: *const u8,
        timing_size: usize,
        plan: *mut Buffer,
        updated: *mut Buffer,
    ) -> bool;
    fn release_buffer(buffer: *mut Buffer);
}

impl Buffer {
    fn empty() -> Self {
        Self {
            data: ptr::null(),
            size: 0,
            owner: ptr::null_mut(),
        }
    }

    fn bytes(&self) -> Result<&[u8]> {
        ensure!(
            !self.data.is_null() && self.size > 0 && self.size <= isize::MAX as usize,
            "invalid TensorRT output buffer"
        );
        // SAFETY: owner is the IHostMemory for exactly size bytes until Drop.
        Ok(unsafe { std::slice::from_raw_parts(self.data, self.size) })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: the shim returns a unique IHostMemory or null on failure.
        unsafe { release_buffer(self) }
    }
}

fn device() -> Result<Target> {
    let mut name = [0; 256];
    let mut sm = 0;
    let mut version = [0; 4];
    // SAFETY: all three outputs are sized for the device_info ABI.
    ensure!(
        unsafe { device_info(name.as_mut_ptr(), name.len(), &mut sm, version.as_mut_ptr()) },
        "cannot identify CUDA device zero"
    );
    // SAFETY: a successful device_info writes a terminated device name.
    let gpu = unsafe { CStr::from_ptr(name.as_ptr()) }
        .to_str()?
        .to_owned();
    let version = version.map(|v| v.to_string()).join(".");
    Ok(Target { gpu, sm, version })
}

fn compile(
    model: &Path,
    engine: &Engine,
    workspace: usize,
    timing: &Path,
    previous: &[u8],
    out: &mut dyn Write,
) -> Result<u64> {
    let path = CString::new(model.as_os_str().as_encoded_bytes())?;
    let names = |v: &[String]| {
        v.iter()
            .map(|s| CString::new(s.as_bytes()))
            .collect::<Result<Vec<_>, _>>()
    };
    let input_names = names(&engine.input_names)?;
    let output_names = names(&engine.output_names)?;
    let inputs: Vec<_> = input_names
        .iter()
        .zip(&engine.input_names)
        .map(|(c, name)| {
            let shapes = &engine.profiles[name];
            Input {
                name: c.as_ptr(),
                rank: shapes[0].len() as i32,
                dims: shapes.each_ref().map(|d| d.as_ptr()),
            }
        })
        .collect();
    let outputs: Vec<_> = output_names.iter().map(|s| s.as_ptr()).collect();
    let mut plan = Buffer::empty();
    let mut updated = Buffer::empty();
    // SAFETY: validated shape vectors, names, and timing bytes are borrowed
    // only for this synchronous call. Both results own their backing memory.
    let ok = unsafe {
        compile_onnx(
            path.as_ptr(),
            inputs.as_ptr(),
            inputs.len() as i32,
            outputs.as_ptr(),
            outputs.len() as i32,
            workspace,
            engine.optimization_level.unwrap_or(-1),
            if previous.is_empty() {
                ptr::null()
            } else {
                previous.as_ptr()
            },
            previous.len(),
            &mut plan,
            &mut updated,
        )
    };
    ensure!(ok, "TensorRT rejected {}", model.display());
    out.write_all(plan.bytes()?)?;
    let mut file = NamedTempFile::new_in(timing.parent().context("missing timing directory")?)?;
    file.write_all(updated.bytes()?)?;
    file.persist(timing)?;
    Ok(plan.size as u64)
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(path) = args.checkpoint {
        let path = path
            .canonicalize()
            .context("resolving the existing checkpoint")?;
        let target = device()?;
        target.verify_existing(
            &path,
            args.model.as_deref().context("missing --model")?,
            args.compute_type
                .as_deref()
                .context("missing --compute-type")?,
        )?;
        whisper_mel::prepare(
            path.parent().context("missing checkpoint directory")?,
            target.sm,
        )
        .context("preparing the CUDA mel kernel")?;
        eprintln!("Reusing verified engines from {}", path.display());
        println!("{}", path.display());
        return Ok(());
    }
    // Skip both the download and the graph staging on a verified cache hit.
    let scratch;
    let (bundle, spec) = if let Some(path) = args.bundle {
        let spec = Bundle::load(&path).context("checking the ONNX bundle")?;
        (path, spec)
    } else {
        let model = args.model.as_deref().unwrap_or("base");
        ensure!(
            args.compute_type.as_deref().unwrap_or("float16") == "float16",
            "built-in graphs require float16, use --bundle for float32"
        );
        let recipe = whisper_builder::graphs::Recipe::open(model)?;
        if let Some(dir) = &args.data_dir {
            let target = device()?;
            let mb = args
                .max_workspace_mb
                .map(u64::from)
                .unwrap_or_else(|| recipe.bundle.workspace_mb());
            let dest = dir.join(recipe.bundle.filename(&target, mb));
            if recipe.bundle.reusable(&dest, &target, mb) {
                whisper_mel::prepare(dir, target.sm)?;
                eprintln!("Reusing {}", dest.display());
                println!("{}", dest.display());
                return Ok(());
            }
        }
        scratch = tempfile::tempdir()?;
        let spec = recipe.stage(scratch.path(), args.weights.as_deref())?;
        (scratch.path().to_owned(), spec)
    };
    for (field, requested) in [("model", args.model), ("compute_type", args.compute_type)] {
        if let Some(expected) = requested {
            ensure!(
                spec.meta[field] == expected,
                "bundle {field} differs from {expected}"
            );
        }
    }
    if args.check_bundle {
        println!(
            "Verified {} {}",
            spec.meta["model"], spec.meta["compute_type"]
        );
        return Ok(());
    }
    let data_dir = args.data_dir.context("missing --data-dir")?;
    let target = device()?;
    let mb = args
        .max_workspace_mb
        .map(u64::from)
        .unwrap_or_else(|| spec.workspace_mb());
    let workspace = usize::try_from(mb)?
        .checked_mul(1 << 20)
        .context("workspace overflow")?;
    fs::create_dir_all(&data_dir)?;
    let dest = data_dir.join(spec.filename(&target, mb));
    let timing = dest.with_extension("timing");
    spec.prepare(&bundle, &dest, &target, mb, |_, engine, out| {
        compile(
            &bundle.join(&engine.onnx),
            engine,
            workspace,
            &timing,
            &target.timings(&timing, args.timing_cache.as_deref())?,
            out,
        )
    })?;
    whisper_mel::prepare(&data_dir, target.sm).context("preparing the CUDA mel kernel")?;
    println!("{}", dest.display());
    Ok(())
}
