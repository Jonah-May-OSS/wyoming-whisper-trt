//! Rust measurement child for script/parity. Normalize fixtures to 16 kHz
//! mono PCM before the comparison so both processes receive identical samples.
use anyhow::{ensure, Context, Result};
use hound::{SampleFormat, WavReader};
use serde_json::{json, Map, Value};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

fn read_samples<R: Read>(mut reader: WavReader<R>) -> Result<Vec<f32>> {
    let spec = reader.spec();
    ensure!(
        spec.sample_rate == 16_000
            && spec.channels == 1
            && spec.bits_per_sample == 16
            && spec.sample_format == SampleFormat::Int,
        "expected a mono 16 kHz signed 16-bit PCM WAV, got {spec:?}"
    );
    ensure!(reader.len() > 0, "empty WAV");
    reader
        .samples::<i16>()
        .map(|sample| Ok(f32::from(sample?) / 32768.0))
        .collect()
}

fn process_cpu() -> Result<Duration> {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: clock_gettime writes a complete timespec at this live mutable
    // address on success. The process clock includes the CUDA helper threads.
    if unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut time) } != 0 {
        return Err(std::io::Error::last_os_error()).context("reading process CPU time");
    }
    Ok(Duration::new(time.tv_sec as u64, time.tv_nsec as u32))
}

fn memory_mib(status: &str, key: &str) -> Option<f64> {
    let value = status.lines().find_map(|line| line.strip_prefix(key))?;
    Some(value.split_whitespace().next()?.parse::<f64>().ok()? / 1024.0)
}

fn measure(
    samples: &[f32],
    runs: usize,
    transcribe: &mut impl FnMut(&[f32]) -> Result<String>,
) -> Result<Value> {
    ensure!(runs > 0, "expected at least one timed run");
    transcribe(samples)?;
    let mut ms = Vec::with_capacity(runs);
    let mut cpu_ms = Vec::with_capacity(runs);
    let mut first = String::new();
    let mut deterministic = true;
    for i in 0..runs {
        let cpu = process_cpu()?;
        let start = Instant::now();
        let result = transcribe(samples)?;
        let elapsed = start.elapsed();
        let consumed = process_cpu()? - cpu;
        ms.push(elapsed.as_secs_f64() * 1000.0);
        cpu_ms.push(consumed.as_secs_f64() * 1000.0);
        let text =
            result.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c));
        if i == 0 {
            first.push_str(text);
        } else if first != text {
            deterministic = false;
        }
    }
    Ok(json!({"text":first, "deterministic":deterministic, "ms":ms, "cpu_ms":cpu_ms}))
}

pub fn run(
    checkpoint: &Path,
    load_s: f64,
    clips: &[PathBuf],
    runs: usize,
    out: &Path,
    mut transcribe: impl FnMut(&[f32]) -> Result<String>,
) -> Result<()> {
    ensure!(!clips.is_empty(), "expected at least one clip");
    let mut results = Map::new();
    for clip in clips {
        let path = clip
            .canonicalize()
            .with_context(|| format!("resolving {}", clip.display()))?;
        let samples = WavReader::open(&path)
            .map_err(anyhow::Error::from)
            .and_then(read_samples)
            .with_context(|| format!("decoding {}", path.display()))?;
        let result = measure(&samples, runs, &mut transcribe)
            .with_context(|| format!("transcribing {}", path.display()))?;
        results.insert(path.to_string_lossy().into_owned(), result);
    }
    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let report = json!({
        "ckpt":checkpoint,
        "load_s":load_s,
        "rss_mib":memory_mib(&status,"VmRSS:"),
        "hwm_mib":memory_mib(&status,"VmHWM:"),
        "clips":results,
    });
    fs::write(out, serde_json::to_vec_pretty(&report)?)
        .with_context(|| format!("writing {}", out.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hound::{WavSpec, WavWriter};
    use std::io::Cursor;

    fn wav(rate: u32, channels: u16) -> Result<Vec<f32>> {
        let mut buffer = Cursor::new(Vec::new());
        let mut writer = WavWriter::new(
            &mut buffer,
            WavSpec {
                channels,
                sample_rate: rate,
                bits_per_sample: 16,
                sample_format: SampleFormat::Int,
            },
        )?;
        for sample in [i16::MIN, -1, 0, i16::MAX] {
            writer.write_sample(sample)?;
        }
        writer.finalize()?;
        buffer.set_position(0);
        read_samples(WavReader::new(buffer)?)
    }

    #[test]
    fn pcm_scaling_and_format() {
        assert_eq!(
            wav(16_000, 1).unwrap(),
            [-1.0, -1.0 / 32768.0, 0.0, 32767.0 / 32768.0]
        );
        assert!(wav(16_000, 2).is_err());
        assert!(wav(44_100, 1).is_err());
    }

    #[test]
    fn excludes_warmup_and_retains_first_timed_text() {
        let mut responses = ["warmup", " lamp\n", "lamp", "other"].into_iter();
        let result = measure(&[0.0], 3, &mut |_| Ok(responses.next().unwrap().to_owned())).unwrap();
        assert_eq!(result["text"], "lamp");
        assert_eq!(result["deterministic"], false);
        assert_eq!(result["ms"].as_array().unwrap().len(), 3);
        assert_eq!(result["cpu_ms"].as_array().unwrap().len(), 3);
        assert!(responses.next().is_none());
        assert!(measure(&[], 0, &mut |_| unreachable!()).is_err());
    }

    #[test]
    fn reads_linux_resident_and_peak_sizes() {
        let status = "VmRSS:\t  1536 kB\nVmHWM:\t  3072 kB\n";
        assert_eq!(memory_mib(status, "VmRSS:"), Some(1.5));
        assert_eq!(memory_mib(status, "VmHWM:"), Some(3.0));
        assert_eq!(memory_mib("", "VmRSS:"), None);
    }
}
