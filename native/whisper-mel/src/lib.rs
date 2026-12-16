//! Build the same architecture-specific kernel as the Python reference.
use anyhow::{ensure, Context, Result};
use libloading::Library;
use sha2::{Digest, Sha256};
use std::ffi::{c_char, c_int, c_void, CString};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::ptr;

const SOURCE: &str = include_str!("../../../whisper_trt/assets/mel.cu");
type Program = *mut c_void;
type Destroy = unsafe extern "C" fn(*mut Program) -> c_int;
type Size = unsafe extern "C" fn(Program, *mut usize) -> c_int;
type Read = unsafe extern "C" fn(Program, *mut c_char) -> c_int;
type Create = unsafe extern "C" fn(
    *mut Program,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> c_int;
type Compile = unsafe extern "C" fn(Program, c_int, *const *const c_char) -> c_int;

struct Handle(Program, Destroy);
impl Drop for Handle {
    fn drop(&mut self) {
        // The enclosing compile call keeps NVRTC loaded until after this drop.
        unsafe {
            (self.1)(&mut self.0);
        }
    }
}

fn check(code: c_int) -> Result<()> {
    ensure!(code == 0, "NVRTC returned error {code}");
    Ok(())
}

fn compile(arch: u32) -> Result<Vec<u8>> {
    let source = CString::new(SOURCE)?;
    let option = CString::new(format!("--gpu-architecture=sm_{arch}"))?;
    let options = [option.as_ptr(), c"--std=c++17".as_ptr()];
    // Signatures follow nvrtc.h. Source, options and program outlive all calls.
    // The server requires a real cubin, so fail on unsupported SM versions.
    unsafe {
        let lib = Library::new("libnvrtc.so.13").context("loading CUDA 13 NVRTC")?;
        let create = lib.get::<Create>(b"nvrtcCreateProgram")?;
        let destroy = lib.get::<Destroy>(b"nvrtcDestroyProgram")?;
        let compile = lib.get::<Compile>(b"nvrtcCompileProgram")?;
        let mut raw = ptr::null_mut();
        check(create(
            &mut raw,
            source.as_ptr(),
            c"mel.cu".as_ptr(),
            0,
            ptr::null(),
            ptr::null(),
        ))?;
        let program = Handle(raw, *destroy);
        let read = |size_name: &[u8], read_name: &[u8]| -> Result<Vec<u8>> {
            let mut len = 0;
            check(lib.get::<Size>(size_name)?(program.0, &mut len))?;
            ensure!(len > 0, "empty NVRTC result");
            let mut bytes = vec![0; len];
            check(lib.get::<Read>(read_name)?(
                program.0,
                bytes.as_mut_ptr().cast(),
            ))?;
            Ok(bytes)
        };
        let status = compile(program.0, options.len() as c_int, options.as_ptr());
        if status != 0 {
            let log = read(b"nvrtcGetProgramLogSize", b"nvrtcGetProgramLog")?;
            anyhow::bail!(
                "mel compilation failed for sm_{arch} ({status}): {}",
                String::from_utf8_lossy(&log)
            );
        }
        read(b"nvrtcGetCUBINSize", b"nvrtcGetCUBIN")
    }
}

fn path(dir: &Path, arch: u32) -> PathBuf {
    let hash = format!("{:x}", Sha256::digest(SOURCE));
    dir.join(format!("whisper-mel-sm{arch}-{}.cubin", &hash[..16]))
}

fn publish(target: &Path, bytes: &[u8]) -> Result<()> {
    if std::fs::read(target).is_ok_and(|old| old == bytes) {
        return Ok(());
    }
    let mut file =
        tempfile::NamedTempFile::new_in(target.parent().context("missing cache directory")?)?;
    file.write_all(bytes)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.as_file()
            .set_permissions(std::fs::Permissions::from_mode(0o644))?;
    }
    file.persist(target)?;
    Ok(())
}

/// Recheck the cached bytes against NVRTC output, repairing partial files atomically.
pub fn prepare(cache_dir: &Path, arch: u32) -> Result<()> {
    std::fs::create_dir_all(cache_dir)?;
    publish(&path(cache_dir, arch), &compile(arch)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_reference_cache_name() {
        assert_eq!(
            path(Path::new("cache"), 86),
            Path::new("cache/whisper-mel-sm86-8cdd03f113806046.cubin")
        );
    }
    #[test]
    fn repairs_truncated_cache() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let target = path(dir.path(), 89);
        std::fs::write(&target, b"bad")?;
        publish(&target, b"kernel")?;
        publish(&target, b"kernel")?;
        assert_eq!(std::fs::read(target)?, b"kernel");
        Ok(())
    }
}
