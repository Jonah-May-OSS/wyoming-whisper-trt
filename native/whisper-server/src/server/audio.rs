//! Convert raw Wyoming PCM incrementally. Keep only mono samples, without
//! building and reparsing an in-memory WAV on every request.

use anyhow::{ensure, Context, Result};
use wyoming_wire::Event;

const RATE: usize = 16_000;
const SECONDS: usize = 30;

#[derive(Clone, Copy, PartialEq)]
struct Format {
    rate: usize,
    width: usize,
    channels: usize,
}

impl Format {
    fn parse(event: &Event) -> Result<Self> {
        let field = |key: &str| {
            event.data[key]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
                .with_context(|| format!("invalid audio {key}"))
        };
        let rate = field("rate")?;
        let width = field("width")?;
        let channels = field("channels")?;
        // Bound both the mono input window and the incomplete frame buffer.
        ensure!(rate <= 384_000, "unsupported sample rate {rate}");
        ensure!(width <= 4, "unsupported sample width {width}");
        ensure!(channels <= u16::MAX as usize, "too many audio channels");
        Ok(Self {
            rate,
            width,
            channels,
        })
    }

    fn mono(self, frame: &[u8]) -> f32 {
        frame
            .chunks_exact(self.width)
            .map(|v| match self.width {
                1 => (v[0] as f32 - 128.0) / 128.0,
                2 => i16::from_le_bytes([v[0], v[1]]) as f32 / 32768.0,
                // Shifting signed 24-bit PCM left by eight sign-extends it at the
                // same time as scaling to the 32-bit normalization denominator.
                3 => i32::from_le_bytes([0, v[0], v[1], v[2]]) as f32 / 2147483648.0,
                4 => i32::from_le_bytes([v[0], v[1], v[2], v[3]]) as f32 / 2147483648.0,
                _ => unreachable!(),
            })
            .sum::<f32>()
            / self.channels as f32
    }
}

#[derive(Default)]
pub(super) struct Audio {
    format: Option<Format>,
    pending: Vec<u8>,
    mono: Vec<f32>,
}

impl Audio {
    pub(super) fn push(&mut self, frame: &Event) -> Result<()> {
        let fmt = Format::parse(frame)?;
        ensure!(
            *self.format.get_or_insert(fmt) == fmt,
            "audio format changed during an utterance"
        );
        let mut bytes = frame.payload.as_slice();
        let stride = fmt.width * fmt.channels;
        let max_frames = fmt.rate * SECONDS;
        if !self.pending.is_empty() {
            let n = bytes.len().min(stride - self.pending.len());
            self.pending.extend_from_slice(&bytes[..n]);
            bytes = &bytes[n..];
            if self.pending.len() < stride {
                return Ok(());
            }
            self.mono.push(fmt.mono(&self.pending));
            self.pending.clear();
        }
        let mut frames = bytes.chunks_exact(stride);
        self.mono.extend(
            frames
                .by_ref()
                .take(max_frames - self.mono.len())
                .map(|data| fmt.mono(data)),
        );
        if self.mono.len() < max_frames {
            self.pending.extend_from_slice(frames.remainder());
        }
        Ok(())
    }

    pub(super) fn finish(self) -> Result<Option<Vec<f32>>> {
        let Some(fmt) = self.format else {
            return Ok(None);
        };
        ensure!(self.pending.is_empty(), "incomplete audio frame");
        let source = self.mono;
        if fmt.rate == RATE || source.is_empty() {
            return Ok(Some(source));
        }
        // Match np.interp over an endpoint-inclusive linspace, with the same
        // ties-to-even output length as round() in the reference handler.
        let count =
            (source.len() as f64 * RATE as f64 / fmt.rate as f64).round_ties_even() as usize;
        if count == 0 {
            return Ok(Some(source));
        }
        let end = source.len() - 1;
        let step = end as f64 / (count - 1).max(1) as f64;
        let output = (0..count)
            .map(|i| {
                if count > 1 && i == count - 1 {
                    return source[end];
                }
                let x = i as f64 * step;
                let left = x as usize;
                let a = source[left] as f64;
                let b = source[(left + 1).min(end)] as f64;
                (a + (b - a) * (x - left as f64)) as f32
            })
            .collect();
        Ok(Some(output))
    }
}

pub(super) fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / samples.len() as f64).sqrt()
}
