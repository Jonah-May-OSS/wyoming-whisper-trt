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
    if padding > 0:
        samples = np.pad(samples, (0, padding))
    half = N_FFT // 2
    if samples.shape[0] <= half:
        # torch.stft's reflect padding needs more than N_FFT // 2 samples too.
        raise ValueError(
            f"audio needs more than {half} samples, got {samples.shape[0]}"
        )

    centred = np.pad(samples, half, mode="reflect")
    # Every frame but the last: whisper drops it (stft[..., :-1]) anyway.
    frames = np.lib.stride_tricks.sliding_window_view(centred, N_FFT)[::HOP_LENGTH][:-1]
    spectrum = np.fft.rfft(frames * _hann_window(), axis=-1)
    magnitudes = (spectrum.real**2 + spectrum.imag**2).astype(np.float32)

    mel_spec = mel_filters(n_mels) @ magnitudes.T
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32, copy=False)
