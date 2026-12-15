"""Whisper's audio front end in numpy, so the runtime needs no torch.

Mirrors ``whisper.audio`` from openai-whisper 20250625 (MIT License, Copyright (c)
2022 OpenAI): the same constants, the same ffmpeg decode and the same log-Mel
recipe. ``torch.stft`` is replaced by a framed ``numpy.fft.rfft`` with the same
centring (reflect padding of ``N_FFT // 2`` on both sides) and the same periodic
Hann window. ``tests/test_audio.py`` checks the result against ``whisper.audio``.
"""

from __future__ import annotations

import os
import subprocess
from functools import cache
from typing import Final

import numpy as np
import numpy.typing as npt

SAMPLE_RATE: Final = 16000
N_FFT: Final = 400
HOP_LENGTH: Final = 160
CHUNK_LENGTH: Final = 30
N_SAMPLES: Final = CHUNK_LENGTH * SAMPLE_RATE  # 480000 samples in a 30 s chunk
N_FRAMES: Final = N_SAMPLES // HOP_LENGTH  # 3000 mel frames in a 30 s chunk

_ASSETS: Final = os.path.join(os.path.dirname(__file__), "assets")
_SUPPORTED_MELS: Final = (80, 128)

FloatArray = npt.NDArray[np.float32]


def load_audio(file: str, sr: int = SAMPLE_RATE) -> FloatArray:
    """Decode ``file`` to mono float32 PCM at ``sr`` Hz with the ffmpeg CLI."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-threads",
        "0",
        "-i",
        file,
        "-f",
        "s16le",
        "-ac",
        "1",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sr),
        "-",
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Failed to load audio: {e.stderr.decode()}") from e
    return np.frombuffer(out, np.int16).astype(np.float32) / 32768.0


def pad_or_trim(
    array: npt.NDArray[np.generic], length: int = N_SAMPLES, *, axis: int = -1
) -> npt.NDArray[np.generic]:
    """Zero-pad or cut ``array`` along ``axis`` to exactly ``length`` items."""
    size = array.shape[axis]
    if size > length:
        array = array.take(np.arange(length), axis=axis)
    elif size < length:
        pad_widths = [(0, 0)] * array.ndim
        pad_widths[axis] = (0, length - size)
        array = np.pad(array, pad_widths)
    return array


@cache
def mel_filters(n_mels: int) -> FloatArray:
    """The librosa Mel filterbank (``n_mels`` x ``N_FFT // 2 + 1``) whisper ships."""
    if n_mels not in _SUPPORTED_MELS:
        raise ValueError(f"Unsupported n_mels: {n_mels} (expected 80 or 128)")
    with np.load(os.path.join(_ASSETS, "mel_filters.npz"), allow_pickle=False) as f:
        filters = np.ascontiguousarray(f[f"mel_{n_mels}"], dtype=np.float32)
    filters.flags.writeable = False  # cached and shared: keep callers from editing it
    return filters


@cache
def _hann_window() -> FloatArray:
    """Periodic Hann window, as ``torch.hann_window(N_FFT)`` builds it."""
    n = np.arange(N_FFT, dtype=np.float64)
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / N_FFT)).astype(np.float32)
    window.flags.writeable = False
    return window


def log_mel_spectrogram(
    audio: str | npt.ArrayLike, n_mels: int = 80, padding: int = 0
) -> FloatArray:
    """Whisper's log-Mel spectrogram of 16 kHz mono audio: ``(n_mels, n_frames)``.

    ``audio`` is a path (decoded with ffmpeg) or a 1-D waveform. ``padding`` zero
    samples are appended before the STFT, as whisper does. Like whisper, the last
    STFT frame is dropped, so ``n_frames = (len(audio) + padding) // HOP_LENGTH``.
    """
    if isinstance(audio, str):
        audio = load_audio(audio)
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError(f"audio must be 1-D, got shape {samples.shape}")
    half = N_FFT // 2
    voiced = samples.shape[0]
    total = voiced + max(padding, 0)
    if total <= half:
        # torch.stft's reflect padding needs more than N_FFT // 2 samples too.
        raise ValueError(f"audio needs more than {half} samples, got {total}")

    # Whisper drops the STFT's last frame (stft[..., :-1]), leaving total // HOP.
    n_frames = total // HOP_LENGTH
    # Frame i reads padded samples [i*HOP - half, i*HOP + half). Once that
    # window lies wholly in the zero padding its power is exactly 0, so only
    # the frames that touch real audio are computed, from just the stretch of
    # the window they read. A short utterance padded to 30 s then costs a
    # fraction of the full STFT; the result matches it to within float32
    # rounding (BLAS may split the narrower matmul differently).
    n_active = n_frames
    if padding > half:
        n_active = min(n_frames, -(-(voiced + half) // HOP_LENGTH))
    body = (n_active - 1) * HOP_LENGTH + half  # padded samples the frames read
    if body <= total:
        # The right-hand reflect padding is never read, so build the left
        # reflection plus the (zero-extended) samples directly instead of
        # padding the whole window twice.
        centred = np.zeros(half + body, dtype=np.float32)
        head = samples[: half + 1]
        centred[half - head.shape[0] + 1 : half] = head[1:][::-1]
        centred[half : half + min(voiced, body)] = samples[:body]
    else:
        centred = np.pad(np.pad(samples, (0, max(padding, 0))), half, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(centred, N_FFT)[::HOP_LENGTH]
    spectrum = np.fft.rfft(frames[:n_active] * _hann_window(), axis=-1)
    magnitudes = (spectrum.real**2 + spectrum.imag**2).astype(np.float32)

    log_spec = np.log10(np.maximum(mel_filters(n_mels) @ magnitudes.T, 1e-10))
    top = log_spec.max()
    out = np.empty((n_mels, n_frames), dtype=np.float32)
    if n_active < n_frames:
        # Every skipped column is log10(1e-10): one constant, so it is computed
        # once rather than over the (mostly padding) 30 s window.
        floor = np.log10(np.maximum(np.zeros(1, np.float32), 1e-10))
        top = max(top, floor[0])
        out[:, n_active:] = (np.maximum(floor, top - 8.0) + 4.0) / 4.0
    out[:, :n_active] = (np.maximum(log_spec, top - 8.0) + 4.0) / 4.0
    return out
