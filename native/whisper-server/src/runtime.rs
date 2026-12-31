//! Ownership and sequencing of a single GPU worker. All plans share one stream
//! and scratch space. The two pinned slots permit one speculative step.
use crate::mel::GpuMel;
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use std::{
    ffi::{CStr, c_char, c_void},
    fs::File,
    path::Path,
    ptr::{NonNull, null_mut},
};
use whisper_text::{Segment, Tokenizer};
use wtrt::{Checkpoint, Manifest};

type Ptr = *mut c_void;
unsafe extern "C" {
    fn trt_device_identity(gpu: *mut c_char, len: usize, sm: *mut i32, trt: *mut i32) -> bool;
    fn trt_open() -> Ptr;
    fn trt_close(r: Ptr);
    fn trt_load(r: Ptr, i: i32, data: *const u8, n: usize) -> bool;
    fn trt_prepare(r: Ptr, stream: *mut Ptr) -> bool;
    fn trt_bind(
        r: Ptr,
        i: i32,
        name: *const c_char,
        data: Ptr,
        shape: *const i64,
        rank: i32,
        integer: bool,
        input: bool,
    ) -> bool;
    fn trt_enqueue(r: Ptr, i: i32) -> bool;
    fn trt_step(r: Ptr, token: Ptr, next: Ptr, capture: bool) -> bool;
    fn cudaMalloc(out: *mut Ptr, n: usize) -> i32;
    fn cudaFree(p: Ptr) -> i32;
    fn cudaMallocHost(out: *mut Ptr, n: usize) -> i32;
    fn cudaFreeHost(p: Ptr) -> i32;
    fn cudaMemcpyAsync(dst: Ptr, src: *const c_void, n: usize, kind: i32, stream: Ptr) -> i32;
    fn cudaMemcpy2DAsync(
        dst: Ptr,
        dpitch: usize,
        src: Ptr,
        spitch: usize,
        width: usize,
        height: usize,
        kind: i32,
        stream: Ptr,
    ) -> i32;
    fn cudaMemsetAsync(dst: Ptr, value: i32, n: usize, stream: Ptr) -> i32;
    fn cudaStreamSynchronize(stream: Ptr) -> i32;
    fn cudaEventCreateWithFlags(event: *mut Ptr, flags: u32) -> i32;
    fn cudaEventRecord(event: Ptr, stream: Ptr) -> i32;
    fn cudaEventSynchronize(event: Ptr) -> i32;
    fn cudaEventDestroy(event: Ptr) -> i32;
    fn cudaGetErrorString(code: i32) -> *const c_char;
}
pub struct DeviceIdentity {
    pub name: String,
    pub sm: u32,
    pub tensorrt: String,
}
impl DeviceIdentity {
    pub fn detect() -> Result<Self> {
        let mut name = [0; 256];
        let mut sm = 0;
        let mut version = [0; 4];
        // SAFETY: the adapter writes at most len bytes and four version numbers.
        ensure!(
            unsafe {
                trt_device_identity(name.as_mut_ptr(), name.len(), &mut sm, version.as_mut_ptr())
            },
            "cannot determine CUDA device and TensorRT runtime identity"
        );
        // SAFETY: on success the adapter supplies a NUL-terminated device name.
        let name = unsafe { CStr::from_ptr(name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let [major, minor, patch, build] = version;
        ensure!(!name.is_empty() && sm > 0, "invalid CUDA device identity");
        Ok(Self {
            name,
            sm: sm.try_into()?,
            tensorrt: format!("{major}.{minor}.{patch}.{build}"),
        })
    }
}
const H2D: i32 = 1;
const D2H: i32 = 2;
const D2D: i32 = 3;
fn check(status: i32) -> Result<()> {
    if status != 0 {
        // SAFETY: CUDA returns a static error description for every status.
        anyhow::bail!(
            "CUDA: {}",
            unsafe { CStr::from_ptr(cudaGetErrorString(status)) }.to_string_lossy()
        )
    }
    Ok(())
}
struct Device {
    p: Ptr,
    bytes: usize,
}
impl Device {
    fn new(bytes: usize) -> Result<Self> {
        let mut p = null_mut();
        // SAFETY: CUDA initializes the pointer on success.
        check(unsafe { cudaMalloc(&mut p, bytes) })?;
        Ok(Self { p, bytes })
    }
    fn upload(&self, src: &[u8], stream: Ptr) -> Result<()> {
        ensure!(src.len() <= self.bytes, "oversized upload");
        // SAFETY: do not release the borrowed slice until its transfer finishes.
        check(unsafe { cudaMemcpyAsync(self.p, src.as_ptr().cast(), src.len(), H2D, stream) })?;
        sync(stream)
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            cudaFree(self.p);
        }
    }
}
fn sync(stream: Ptr) -> Result<()> {
    check(unsafe { cudaStreamSynchronize(stream) })
}
struct Slot {
    host: *mut i64,
    event: Ptr,
}
impl Slot {
    fn new() -> Result<Self> {
        let mut slot = Self {
            host: null_mut(),
            event: null_mut(),
        };
        // SAFETY: one pinned i64 per event. Disable timing and block the CPU while waiting.
        unsafe {
            check(cudaEventCreateWithFlags(&mut slot.event, 1 | 2))?;
            check(cudaMallocHost((&mut slot.host as *mut *mut i64).cast(), 8))?;
        }
        Ok(slot)
    }
    fn collect(&self) -> Result<u32> {
        // SAFETY: the event follows the copy to this slot on the same stream.
        unsafe {
            check(cudaEventSynchronize(self.event))?;
            Ok((*self.host).try_into()?)
        }
    }
}
impl Drop for Slot {
    fn drop(&mut self) {
        unsafe {
            if !self.event.is_null() {
                cudaEventDestroy(self.event);
            }
            if !self.host.is_null() {
                cudaFreeHost(self.host.cast());
            }
        }
    }
}
struct Plans(NonNull<c_void>);
impl Drop for Plans {
    fn drop(&mut self) {
        unsafe {
            trt_close(self.0.as_ptr());
        }
    }
}

#[derive(serde::Deserialize)]
struct Dims {
    n_text_layer: usize,
    n_text_state: usize,
    n_audio_state: usize,
    n_audio_ctx: usize,
    n_text_ctx: usize,
    n_vocab: usize,
    n_mels: usize,
}
fn positions<'a>(ck: &'a Checkpoint<'_>, dims: &Dims) -> Result<&'a [u8]> {
    const KEY: &str = "audio_encoder.positional_embedding";
    let data = ck.array_bytes(KEY)?;
    let info = &ck.manifest().arrays[KEY];
    ensure!(
        info.dtype == "<f4" && info.shape == [dims.n_audio_ctx as u64, dims.n_audio_state as u64],
        "invalid positional array layout"
    );
    ensure!(
        data.starts_with(b"\x93NUMPY\x01\x00") && data.len() >= 10,
        "expected NPY v1 positions"
    );
    let offset = 10 + u16::from_le_bytes([data[8], data[9]]) as usize;
    let header = std::str::from_utf8(data.get(10..offset).context("truncated NPY header")?)?;
    ensure!(
        header.contains("'descr': '<f4'")
            && header.contains("'fortran_order': False")
            && header.contains(&format!(
                "'shape': ({}, {})",
                dims.n_audio_ctx, dims.n_audio_state
            ))
            && data.len() - offset == dims.n_audio_ctx * dims.n_audio_state * 4,
        "invalid NPY positions"
    );
    Ok(&data[offset..])
}

pub struct Model {
    pub tokenizer: Tokenizer,
    dims: Dims,
    mel: GpuMel,
    slots: [Slot; 2],
    // Drop contexts and the captured graph before releasing the bound buffers.
    plans: Plans,
    stream: Ptr,
    input: Device,
    pos: Device,
    encoded: Device,
    cross: Device,
    prompt: Device,
    prompt_kv: Device,
    token: Device,
    next: Device,
    logits: Device,
    sot: Device,
    kv: Device,
    new_kv: Device,
    positions: Device,
    position: Device,
    captured: bool,
    step_times: Option<Vec<std::time::Duration>>,
}
impl Drop for Model {
    fn drop(&mut self) {
        let _ = sync(self.stream);
        if let Some(times) = &mut self.step_times {
            times.sort_unstable();
            if let Some(median) = times.get(times.len() / 2) {
                eprintln!(
                    "decode issue p50 {:.2} us ({} calls)",
                    median.as_secs_f64() * 1e6,
                    times.len()
                );
            }
        }
    }
}
impl Model {
    pub fn load(
        path: &Path,
        device: &DeviceIdentity,
        validate: impl FnOnce(&Manifest) -> Result<()>,
    ) -> Result<Self> {
        // SAFETY: the builder atomically publishes completed immutable archives.
        // As with the inspector, the mounted plan must not be modified in place.
        let map = unsafe { Mmap::map(&File::open(path)?)? };
        let ck = Checkpoint::from_bytes(&map)?;
        validate(ck.manifest())?;
        let meta = &ck.manifest().meta;
        let d: Dims =
            serde_json::from_value(meta.get("dims").context("missing dimensions")?.clone())?;
        ensure!(
            matches!(d.n_mels, 80 | 128)
                && d.n_audio_ctx == 1500
                && d.n_text_ctx == 448
                && (1..=32).contains(&d.n_text_layer)
                && (1..=1280).contains(&d.n_text_state)
                && d.n_audio_state == d.n_text_state,
            "unsupported Whisper dimensions"
        );
        ensure!(
            meta.get("builder_flags")
                .and_then(|v| v.as_array())
                .is_some_and(|f| f.iter().any(|v| v == "VERSION_COMPATIBLE")),
            "lean runtime requires version-compatible plans"
        );
        let tokenizer = Tokenizer::new(d.n_vocab).map_err(anyhow::Error::msg)?;
        let plans = Plans(NonNull::new(unsafe { trt_open() }).context("cannot open lean runtime")?);
        let r = plans.0.as_ptr();
        for (i, name) in ["audio_encoder", "cross_kv", "prefill", "decoder_step_graph"]
            .iter()
            .enumerate()
        {
            let bytes = ck.engine_bytes(name)?;
            // SAFETY: deserialization is synchronous, the mmap outlives each call.
            ensure!(
                unsafe { trt_load(r, i as i32, bytes.as_ptr(), bytes.len()) },
                "failed to load {name}"
            );
            // SAFETY: immutable file mapping. The engine no longer holds the
            // serialized bytes. Drop resident pages before faulting in the next plan.
            #[cfg(target_os = "linux")]
            unsafe {
                map.unchecked_advise(memmap2::UncheckedAdvice::DontNeed)?;
            }
        }
        let mut stream = null_mut();
        ensure!(
            unsafe { trt_prepare(r, &mut stream) },
            "failed to initialize contexts"
        );
        let mel = GpuMel::load(
            path.parent().context("no cache directory")?,
            device.sm,
            d.n_mels,
            false,
            stream,
        )?;
        let row = 4 * d.n_text_state;
        let rows = 2 * d.n_text_layer;
        let cap = d.n_text_ctx;
        let pos = Device::new(row * d.n_audio_ctx)?;
        pos.upload(positions(&ck, &d)?, stream)?;
        let offsets: Vec<_> = (0..cap as i64).flat_map(i64::to_le_bytes).collect();
        let positions = Device::new(offsets.len())?;
        positions.upload(&offsets, stream)?;
        let m = Self {
            tokenizer,
            mel,
            plans,
            stream,
            pos,
            positions,
            slots: [Slot::new()?, Slot::new()?],
            input: Device::new(d.n_mels * 3000 * 4)?,
            encoded: Device::new(row * d.n_audio_ctx)?,
            cross: Device::new(rows * row * d.n_audio_ctx)?,
            kv: Device::new(rows * row * cap)?,
            prompt_kv: Device::new(rows * row * cap)?,
            new_kv: Device::new(rows * row)?,
            prompt: Device::new(cap * 8)?,
            token: Device::new(8)?,
            next: Device::new(8)?,
            position: Device::new(8)?,
            logits: Device::new(d.n_vocab * 4)?,
            sot: Device::new(d.n_vocab * 4)?,
            dims: d,
            captured: false,
            step_times: std::env::var_os("WHISPER_PROFILE_STEPS").map(|_| Vec::new()),
        };
        m.bind_static()?;
        Ok(m)
    }
    fn bind(&self, i: i32, name: &CStr, buf: &Device, shape: &[i64], input: bool) -> Result<()> {
        let integer = matches!(
            name.to_bytes(),
            b"tokens" | b"token" | b"pos" | b"next_token"
        );
        let bytes = shape
            .iter()
            .try_fold(if integer { 8usize } else { 4 }, |a, &b| {
                a.checked_mul(b as usize)
            });
        ensure!(
            bytes.is_some_and(|n| n <= buf.bytes),
            "binding too large for {name:?}"
        );
        // SAFETY: names and dimensions live through the call. Model owns all bound storage.
        ensure!(
            unsafe {
                trt_bind(
                    self.plans.0.as_ptr(),
                    i,
                    name.as_ptr(),
                    buf.p,
                    shape.as_ptr(),
                    shape.len() as i32,
                    integer,
                    input,
                )
            },
            "incompatible engine tensor {name:?}"
        );
        Ok(())
    }
    fn bind_static(&self) -> Result<()> {
        let d = &self.dims;
        let (l, a, s, c) = (
            d.n_text_layer as i64,
            d.n_audio_ctx as i64,
            d.n_text_state as i64,
            d.n_text_ctx as i64,
        );
        self.bind(0, c"x", &self.input, &[1, d.n_mels as i64, 3000], true)?;
        self.bind(0, c"positional_embedding", &self.pos, &[a, s], true)?;
        self.bind(0, c"output", &self.encoded, &[1, a, s], false)?;
        self.bind(1, c"xa", &self.encoded, &[1, a, s], true)?;
        self.bind(1, c"cross_kv", &self.cross, &[2, l, 1, a, s], false)?;
        self.bind(3, c"token", &self.token, &[1, 1], true)?;
        self.bind(3, c"pos", &self.position, &[1], true)?;
        self.bind(3, c"self_kv", &self.kv, &[2, l, 1, c, s], true)?;
        self.bind(3, c"cross_kv", &self.cross, &[2, l, 1, a, s], true)?;
        self.bind(3, c"next_token", &self.next, &[1, 1], false)?;
        self.bind(3, c"new_self_kv", &self.new_kv, &[2, l, 1, 1, s], false)?;
        self.bind(3, c"logits", &self.logits, &[1, 1, d.n_vocab as i64], false)
    }
    fn scatter(&self, src: &Device, at: usize, n: usize) -> Result<()> {
        let row = self.dims.n_text_state * 4;
        let rows = self.dims.n_text_layer * 2;
        ensure!(
            at + n <= self.dims.n_text_ctx && rows * n * row <= src.bytes,
            "KV scatter outside cache"
        );
        // SAFETY: the rectangular copy touches n positions in each checked row.
        check(unsafe {
            cudaMemcpy2DAsync(
                self.kv.p.byte_add(row * at),
                row * self.dims.n_text_ctx,
                src.p,
                n * row,
                n * row,
                rows,
                D2D,
                self.stream,
            )
        })
    }
    fn issue(&self, at: usize, index: usize) -> Result<()> {
        ensure!(at < self.dims.n_text_ctx, "KV capacity exceeded");
        let slot = &self.slots[index % 2];
        // SAFETY: one stream orders the position, step, scatter and readback.
        // The caller consumes each slot before reusing it.
        unsafe {
            check(cudaMemcpyAsync(
                self.position.p,
                self.positions.p.byte_add(8 * at),
                8,
                D2D,
                self.stream,
            ))?;
            ensure!(
                trt_step(self.plans.0.as_ptr(), self.token.p, self.next.p, false),
                "step failed"
            );
            self.scatter(&self.new_kv, at, 1)?;
            check(cudaMemcpyAsync(
                slot.host.cast(),
                self.token.p,
                8,
                D2H,
                self.stream,
            ))?;
            check(cudaEventRecord(slot.event, self.stream))
        }
    }
    pub fn transcribe(
        &mut self,
        samples: &[f32],
        language: &str,
        prompt: Option<&str>,
        threshold: f64,
    ) -> Result<String> {
        let result = self.decode(samples, language, prompt, threshold);
        // Drain any speculative step even if decoding or a device copy failed.
        sync(self.stream)?;
        result
    }
    /// Transcribe with segment times. Returns the spoken language, text and segments.
    pub fn transcribe_timed(
        &mut self,
        samples: &[f32],
        language: &str,
        threshold: f64,
    ) -> Result<(String, String, Vec<Segment>)> {
        let result = self.decode_timed(samples, language, threshold);
        sync(self.stream)?;
        result
    }
    /// Upload the decoder prefix and bind it to the prefill engine.
    fn bind_prompt(&self, ids: &[u32]) -> Result<()> {
        let d = &self.dims;
        let n = ids.len();
        ensure!(n > 0 && n < d.n_text_ctx, "bad prompt length");
        let bytes: Vec<_> = ids
            .iter()
            .flat_map(|&id| i64::from(id).to_le_bytes())
            .collect();
        self.prompt.upload(&bytes, self.stream)?;
        let (l, a, s, v) = (
            d.n_text_layer as i64,
            d.n_audio_ctx as i64,
            d.n_text_state as i64,
            d.n_vocab as i64,
        );
        self.bind(2, c"tokens", &self.prompt, &[1, n as i64], true)?;
        self.bind(2, c"cross_kv", &self.cross, &[2, l, 1, a, s], true)?;
        self.bind(2, c"next_token", &self.token, &[1, 1], false)?;
        self.bind(
            2,
            c"self_kv",
            &self.prompt_kv,
            &[2, l, 1, n as i64, s],
            false,
        )?;
        self.bind(2, c"logits", &self.logits, &[1, 1, v], false)?;
        self.bind(2, c"sot_logits", &self.sot, &[1, 1, v], false)
    }
    /// Enqueue the given engines in order.
    fn run(&self, engines: std::ops::Range<i32>) -> Result<()> {
        for i in engines {
            // SAFETY: all contexts and their bound storage are owned by this worker.
            ensure!(
                unsafe { trt_enqueue(self.plans.0.as_ptr(), i) },
                "inference failed in engine {i}"
            );
        }
        Ok(())
    }
    /// Copy one row of logits to the host once the queued work finishes.
    fn read_logits(&self, src: &Device, logits: &mut [f32]) -> Result<()> {
        ensure!(size_of_val(logits) == src.bytes, "bad logits buffer");
        // Wait on the stream first. A pageable readback would spin on the host.
        sync(self.stream)?;
        // SAFETY: the sizes match and the slice outlives the synchronized copy.
        check(unsafe {
            cudaMemcpyAsync(
                logits.as_mut_ptr().cast(),
                src.p,
                src.bytes,
                D2H,
                self.stream,
            )
        })?;
        sync(self.stream)
    }
    /// Apply the no-speech gate to the logits that follow the start token.
    fn is_silent(&self, logits: &[f32], threshold: f64) -> bool {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum: f64 = logits.iter().map(|&v| (v as f64 - max).exp()).sum();
        (logits[self.tokenizer.no_speech() as usize] as f64 - max).exp() / sum >= threshold
    }
    /// Record the step graph on first use, then load the prefix into the KV cache.
    fn start_steps(&mut self, first: u32, n: usize) -> Result<()> {
        if !self.captured {
            // Establish valid inputs before warming and recording the CUDA graph.
            unsafe {
                check(cudaMemsetAsync(self.position.p, 0, 8, self.stream))?;
                check(cudaMemsetAsync(self.kv.p, 0, self.kv.bytes, self.stream))?;
                ensure!(
                    trt_step(self.plans.0.as_ptr(), self.token.p, self.next.p, true),
                    "step graph capture failed"
                );
            }
            self.token
                .upload(&i64::from(first).to_le_bytes(), self.stream)?;
            self.captured = true;
        }
        check(unsafe { cudaMemsetAsync(self.kv.p, 0, self.kv.bytes, self.stream) })?;
        self.scatter(&self.prompt_kv, 0, n)
    }
    /// The timestamp rules need each step's logits, so this path cannot use the
    /// engine's own token choice or issue a speculative step.
    fn decode_timed(
        &mut self,
        samples: &[f32],
        language: &str,
        threshold: f64,
    ) -> Result<(String, String, Vec<Segment>)> {
        let mut language = whisper_text::language_code(language);
        let mut ids = self
            .tokenizer
            .timed_prompt(&language)
            .map_err(anyhow::Error::msg)?;
        self.bind_prompt(&ids)?;
        self.mel
            .run(samples, self.input.p as u64, self.input.bytes)?;
        self.run(0..3)?;
        let mut logits = vec![0f32; self.dims.n_vocab];
        self.read_logits(&self.sot, &mut logits)?;
        let detect = language == "auto" || self.tokenizer.is_english_only();
        if detect {
            language = self
                .tokenizer
                .detect_language(&logits)
                .context("no language logits")?
                .to_owned();
        }
        if threshold <= 1.0 && self.is_silent(&logits, threshold) {
            return Ok((language, String::new(), vec![]));
        }
        if detect && !self.tokenizer.is_english_only() {
            // The encoder output is unchanged. Only the prefix needs another pass.
            ids = self
                .tokenizer
                .timed_prompt(&language)
                .map_err(anyhow::Error::msg)?;
            self.bind_prompt(&ids)?;
            self.run(2..3)?;
        }
        self.read_logits(&self.logits, &mut logits)?;
        let n = ids.len();
        let mut token = self.tokenizer.next_timed(&logits, &[]);
        self.start_steps(token, n)?;
        let mut out = Vec::new();
        while token != self.tokenizer.eot() {
            let at = n + out.len();
            out.push(token);
            // Like decode(), keep what fits in the model's context.
            if at >= self.dims.n_text_ctx {
                break;
            }
            // The step graph leaves the engine's own choice in this buffer.
            self.token
                .upload(&i64::from(token).to_le_bytes(), self.stream)?;
            self.issue(at, 0)?;
            self.read_logits(&self.logits, &mut logits)?;
            token = self.tokenizer.next_timed(&logits, &out);
        }
        let duration = samples.len() as f64 / 16_000.0;
        let (text, segments) = self.tokenizer.segments(&out, duration);
        Ok((language, text, segments))
    }
    fn decode(
        &mut self,
        samples: &[f32],
        language: &str,
        prompt: Option<&str>,
        threshold: f64,
    ) -> Result<String> {
        let ids = self
            .tokenizer
            .prompt(language, prompt, self.dims.n_text_ctx + 1)
            .map_err(anyhow::Error::msg)?;
        let n = ids.len();
        self.bind_prompt(&ids)?;
        self.mel
            .run(samples, self.input.p as u64, self.input.bytes)?;
        self.run(0..3)?;
        // A pageable readback can spin on the host throughout the encoder.
        // Reuse a pinned slot and its blocking event until prefill finishes.
        let slot = &self.slots[0];
        unsafe {
            check(cudaMemcpyAsync(
                slot.host.cast(),
                self.token.p,
                8,
                D2H,
                self.stream,
            ))?;
            check(cudaEventRecord(slot.event, self.stream))?;
        }
        let mut token = slot.collect()?;
        if threshold <= 1.0 {
            let mut logits = vec![0f32; self.dims.n_vocab];
            self.read_logits(&self.sot, &mut logits)?;
            if self.is_silent(&logits, threshold) {
                return Ok(String::new());
            }
        }
        self.start_steps(token, n)?;
        let d = &self.dims;
        let mut out = Vec::new();
        let mut issued = 0;
        while token != self.tokenizer.eot() {
            out.push(token);
            if n + out.len() > d.n_text_ctx {
                break;
            }
            let index = out.len() - 1;
            while issued < index + 2 && n + issued < d.n_text_ctx {
                let start = self.step_times.as_ref().map(|_| std::time::Instant::now());
                self.issue(n + issued, issued)?;
                if let (Some(start), Some(times)) = (start, &mut self.step_times) {
                    if times.len() < 100_000 {
                        times.push(start.elapsed());
                    }
                }
                issued += 1;
            }
            token = self.slots[index % 2].collect()?;
        }
        Ok(self.tokenizer.decode(&out))
    }
}
