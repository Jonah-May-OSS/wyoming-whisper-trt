//! Launch the two kernels prepared by the Whisper builder. No NVRTC is
//! required at serving time. Keep the CUDA stream/context alive until drop.
use anyhow::{ensure, Context, Result};
use libloading::Library;
use std::{
    ffi::{c_char, c_void, CStr, CString},
    io::{Cursor, Read},
    mem::size_of_val,
    path::Path,
    ptr::{self, null_mut},
};
use zip::ZipArchive;

const N_FFT: usize = 400;
const N_BINS: usize = N_FFT / 2 + 1;
const HOP: usize = 160;
const WINDOW: usize = 480_000;
const FRAMES: usize = WINDOW / HOP;
// Include trailing frames that affect the global maximum but are trimmed
// from the encoder input, exactly as in the released spectrogram.
const STRIDE: usize = (WINDOW + N_FFT / 2).div_ceil(HOP);
const BLOCK: u32 = 256;
const FRAMES_PER_BLOCK: u32 = 16;
// First 16 hex digits of sha256(whisper_trt.gpu_mel._SOURCE).
const KERNEL_ID: &str = "8cdd03f113806046";
const FILTERS: &[u8] = include_bytes!("../../../whisper_trt/assets/mel_filters.npz");

fn tables() -> Vec<f32> {
    // Only 400 distinct angles. Reduce in integers before evaluating in f64.
    let mut cos = [0.0; N_FFT];
    let mut sin = [0.0; N_FFT];
    let mut data = Vec::with_capacity(N_FFT * (1 + 2 * N_BINS));
    for n in 0..N_FFT {
        let angle = std::f64::consts::TAU * n as f64 / N_FFT as f64;
        let (s, c) = angle.sin_cos();
        data.push((0.5 - 0.5 * c) as f32);
        cos[n] = c as f32;
        sin[n] = s as f32;
    }
    for basis in [&cos, &sin] {
        for n in 0..N_FFT {
            data.extend((0..N_BINS).map(|k| basis[n * k % N_FFT]));
        }
    }
    data
}

fn filters(mels: usize) -> Result<(Vec<i32>, Vec<f32>)> {
    ensure!(matches!(mels, 80 | 128), "expected 80 or 128 mel bands");
    let mut archive = ZipArchive::new(Cursor::new(FILTERS))?;
    let mut data = Vec::new();
    archive
        .by_name(&format!("mel_{mels}.npy"))?
        .read_to_end(&mut data)?;
    // These two embedded arrays are little-endian, C-contiguous NPY v1.
    ensure!(
        data.starts_with(b"\x93NUMPY\x01\x00") && data.len() >= 10,
        "invalid mel filter header"
    );
    let offset = 10 + u16::from_le_bytes([data[8], data[9]]) as usize;
    ensure!(
        data.len() == offset + 4 * N_BINS * mels,
        "invalid mel filter length"
    );
    let header = std::str::from_utf8(&data[10..offset])?;
    ensure!(
        header.contains("'descr': '<f4'")
            && header.contains("'fortran_order': False")
            && header.contains(&format!("'shape': ({mels}, {N_BINS})")),
        "unexpected mel filter layout"
    );
    let mut spans = Vec::with_capacity(3 * mels);
    let mut weights = Vec::new();
    for row in data[offset..].as_chunks::<{ 4 * N_BINS }>().0 {
        let mut bins = [0.0; N_BINS];
        for (value, raw) in bins.iter_mut().zip(row.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*raw);
        }
        let start = bins.iter().position(|&v| v != 0.0).unwrap_or(0);
        let end = bins.iter().rposition(|&v| v != 0.0).map_or(0, |i| i + 1);
        spans.extend([weights.len() as i32, start as i32, (end - start) as i32]);
        weights.extend_from_slice(&bins[start..end]);
    }
    Ok((spans, weights))
}

type Handle = *mut c_void;
type Launch = unsafe extern "C" fn(
    Handle,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    Handle,
    *mut Handle,
    *mut Handle,
) -> i32;

fn check(code: i32, op: &str) -> Result<()> {
    ensure!(code == 0, "{op} failed with CUDA driver error {code}");
    Ok(())
}

// Resolve once, only on GPU startup. The library outlives all handles and calls.
struct Driver {
    _lib: Library,
    module_load: unsafe extern "C" fn(*mut Handle, *const c_char) -> i32,
    module_unload: unsafe extern "C" fn(Handle) -> i32,
    function: unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> i32,
    alloc: unsafe extern "C" fn(*mut u64, usize) -> i32,
    free: unsafe extern "C" fn(u64) -> i32,
    pin: unsafe extern "C" fn(*mut Handle, usize) -> i32,
    unpin: unsafe extern "C" fn(Handle) -> i32,
    copy: unsafe extern "C" fn(u64, *const c_void, usize) -> i32,
    copy_async: unsafe extern "C" fn(u64, *const c_void, usize, Handle) -> i32,
    clear: unsafe extern "C" fn(u64, u32, usize, Handle) -> i32,
    sync: unsafe extern "C" fn(Handle) -> i32,
    launch: Launch,
}

impl Driver {
    fn load() -> Result<Self> {
        // SAFETY: these are the CUDA driver ABI types on 64-bit Linux.
        unsafe {
            let lib = Library::new("libcuda.so.1")?;
            Ok(Self {
                module_load: *lib.get(b"cuModuleLoad")?,
                module_unload: *lib.get(b"cuModuleUnload")?,
                function: *lib.get(b"cuModuleGetFunction")?,
                alloc: *lib.get(b"cuMemAlloc_v2")?,
                free: *lib.get(b"cuMemFree_v2")?,
                pin: *lib.get(b"cuMemAllocHost_v2")?,
                unpin: *lib.get(b"cuMemFreeHost")?,
                copy: *lib.get(b"cuMemcpyHtoD_v2")?,
                copy_async: *lib.get(b"cuMemcpyHtoDAsync_v2")?,
                clear: *lib.get(b"cuMemsetD32Async")?,
                sync: *lib.get(b"cuStreamSynchronize")?,
                launch: *lib.get(b"cuLaunchKernel")?,
                _lib: lib,
            })
        }
    }
}

pub struct GpuMel {
    driver: Driver,
    stream: Handle,
    module: Handle,
    frames: Handle,
    finish: Handle,
    staging: Handle,
    storage: u64,
    spans: u64,
    weights: u64,
    samples: u64,
    logmel: u64,
    top: u64,
    num_weights: i32,
    mels: i32,
    output_bytes: usize,
}

impl GpuMel {
    pub fn load(
        cache_dir: &Path,
        sm: u32,
        n_mels: usize,
        fp16: bool,
        stream: Handle,
    ) -> Result<Self> {
        let path = cache_dir.join(format!("whisper-mel-sm{sm}-{KERNEL_ID}.cubin"));
        ensure!(
            path.is_file(),
            "missing {}, run the matching engine builder",
            path.display()
        );
        let (spans, weights) = filters(n_mels)?;
        let tables = tables();
        let mut mel = Self {
            driver: Driver::load()?,
            stream,
            module: null_mut(),
            frames: null_mut(),
            finish: null_mut(),
            staging: null_mut(),
            storage: 0,
            spans: 0,
            weights: 0,
            samples: 0,
            logmel: 0,
            top: 0,
            num_weights: weights.len() as i32,
            mels: n_mels as i32,
            output_bytes: n_mels * FRAMES * if fp16 { 2 } else { 4 },
        };
        let driver = &mel.driver;
        let file = CString::new(path.as_os_str().as_encoded_bytes())?;
        let finish = if fp16 {
            c"mel_finish_f16"
        } else {
            c"mel_finish_f32"
        };
        // SAFETY: output handles are exclusively owned; Drop releases every
        // successful allocation on any subsequent error. Copy sizes match the
        // disjoint regions of one contiguous allocation of four-byte words.
        unsafe {
            check(
                (driver.module_load)(&mut mel.module, file.as_ptr()),
                "cuModuleLoad",
            )
            .with_context(|| format!("loading {}", path.display()))?;
            let get = |name: &CStr| -> Result<Handle> {
                let mut kernel = null_mut();
                check(
                    (driver.function)(&mut kernel, mel.module, name.as_ptr()),
                    "cuModuleGetFunction",
                )?;
                Ok(kernel)
            };
            mel.frames = get(c"mel_frames")?;
            mel.finish = get(finish)?;
            let words = tables.len() + spans.len() + weights.len() + WINDOW + n_mels * STRIDE + 1;
            check((driver.alloc)(&mut mel.storage, 4 * words), "cuMemAlloc")?;
            check((driver.pin)(&mut mel.staging, 4 * WINDOW), "cuMemAllocHost")?;
            mel.spans = mel.storage + 4 * tables.len() as u64;
            mel.weights = mel.spans + 4 * spans.len() as u64;
            mel.samples = mel.weights + 4 * weights.len() as u64;
            mel.logmel = mel.samples + 4 * WINDOW as u64;
            mel.top = mel.logmel + 4 * (n_mels * STRIDE) as u64;
            for (dst, src, length) in [
                (mel.storage, tables.as_ptr().cast(), tables.len()),
                (mel.spans, spans.as_ptr().cast(), spans.len()),
                (mel.weights, weights.as_ptr().cast(), weights.len()),
            ] {
                check((driver.copy)(dst, src, length * 4), "cuMemcpyHtoD")?;
            }
            // A synchronous copy from pageable host memory can return after
            // staging. Fence the default stream before using a nonblocking one.
            check((driver.sync)(null_mut()), "mel table upload")?;
        }
        Ok(mel)
    }

    /// Queue a single zero-padded window directly into the encoder's device input.
    /// The caller owns the output and keeps it valid until the stream completes.
    pub fn run(&mut self, samples: &[f32], out: u64, out_bytes: usize) -> Result<()> {
        ensure!(
            (1..=WINDOW).contains(&samples.len()),
            "mel expects 1..={WINDOW} samples"
        );
        ensure!(
            out != 0 && out_bytes == self.output_bytes,
            "unexpected mel output buffer"
        );
        let voiced = samples.len() as i32;
        let active = (samples.len() + N_FFT / 2).div_ceil(HOP) as i32;
        let stride = STRIDE as i32;
        let frames = FRAMES as i32;
        let d = &self.driver;
        // SAFETY: only this thread uses the pinned staging area. Wait before
        // reusing it. The kernels and their exact argument layouts are pinned
        // by KERNEL_ID. cuLaunchKernel copies argument values before returning.
        unsafe {
            check((d.sync)(self.stream), "mel staging fence")?;
            ptr::copy_nonoverlapping(samples.as_ptr(), self.staging.cast::<f32>(), samples.len());
            check(
                (d.copy_async)(
                    self.samples,
                    self.staging,
                    size_of_val(samples),
                    self.stream,
                ),
                "mel sample upload",
            )?;
            check((d.clear)(self.top, 0, 1, self.stream), "mel maximum reset")?;
            macro_rules! args {
                ($($v:expr),+) => { [$(ptr::from_ref(&$v).cast_mut().cast::<c_void>()),+] };
            }
            let mut first = args!(
                self.samples,
                voiced,
                active,
                self.storage,
                self.spans,
                self.weights,
                self.num_weights,
                self.mels,
                self.logmel,
                stride,
                self.top
            );
            check(
                (d.launch)(
                    self.frames,
                    (active as u32).div_ceil(FRAMES_PER_BLOCK),
                    1,
                    1,
                    BLOCK,
                    1,
                    1,
                    self.num_weights as u32 * 4,
                    self.stream,
                    first.as_mut_ptr(),
                    null_mut(),
                ),
                "mel_frames",
            )?;
            let mut second = args!(
                self.logmel,
                stride,
                active,
                self.mels,
                frames,
                self.top,
                out
            );
            check(
                (d.launch)(
                    self.finish,
                    (self.mels as u32 * FRAMES as u32).div_ceil(BLOCK),
                    1,
                    1,
                    BLOCK,
                    1,
                    1,
                    0,
                    self.stream,
                    second.as_mut_ptr(),
                    null_mut(),
                ),
                "mel_finish",
            )?;
        }
        Ok(())
    }
}

impl Drop for GpuMel {
    fn drop(&mut self) {
        // SAFETY: the owner keeps the stream and its context live through Drop.
        unsafe {
            let d = &self.driver;
            (d.sync)(self.stream);
            if !self.staging.is_null() {
                (d.unpin)(self.staging);
            }
            if self.storage != 0 {
                (d.free)(self.storage);
            }
            if !self.module.is_null() {
                (d.module_unload)(self.module);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn periodic_hann_and_dft() {
        let t = tables();
        assert_eq!(t.len(), N_FFT * (1 + 2 * N_BINS));
        assert_eq!([t[0], t[100], t[200]], [0.0, 0.5, 1.0]);
        let idx = N_FFT + 37 * N_BINS + 113;
        let angle = std::f64::consts::TAU * (37 * 113 % N_FFT) as f64 / N_FFT as f64;
        assert_eq!(t[idx], angle.cos() as f32);
        assert_eq!(t[idx + N_FFT * N_BINS], angle.sin() as f32);
        assert_eq!(STRIDE, 3002);
    }

    #[test]
    fn sparse_banks_are_bounded_and_complete() {
        for mels in [80, 128] {
            let (spans, weights) = filters(mels).unwrap();
            assert_eq!(spans.len(), 3 * mels);
            let mut i = 0;
            for span in spans.as_chunks::<3>().0 {
                assert_eq!(span[0], i);
                assert!(span[1] >= 0 && span[2] > 0 && span[1] + span[2] <= N_BINS as i32);
                i += span[2];
            }
            assert_eq!(i as usize, weights.len());
            assert!(weights.iter().all(|x| x.is_finite() && *x > 0.0));
        }
        assert!(filters(79).is_err());
    }
}
