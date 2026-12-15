"""The numpy mel front end matches ``whisper.audio`` (torch) to fp tolerance."""

from __future__ import annotations

import importlib.util
import sys
import wave
from pathlib import Path

import numpy as np
import pytest


def _load(name: str):
    """Load ``whisper_trt/<name>.py`` alone: the package ``__init__`` imports
    tensorrt and torch, which the unit-test job doesn't have (until Phase 2 T4)."""
    path = Path(__file__).resolve().parent.parent / "whisper_trt" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"wt_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


audio = _load("audio")

CALIBRATION_WAV = (
    Path(__file__).resolve().parent.parent
    / "whisper_trt"
    / "calibration"
    / "calibration_speech_16k_mono.wav"
)


def _speech() -> np.ndarray:
    with wave.open(str(CALIBRATION_WAV)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    return pcm.astype(np.float32) / 32768.0


def _inputs() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        "speech": _speech(),
        "noise": (rng.standard_normal(16000 * 3) * 0.1).astype(np.float32),
        "silence": np.zeros(16000, dtype=np.float32),
        "short": (rng.standard_normal(1000) * 0.1).astype(np.float32),
    }


def test_constants_match_whisper() -> None:
    whisper_audio = pytest.importorskip("whisper.audio")
    for name in ("SAMPLE_RATE", "N_FFT", "HOP_LENGTH", "N_SAMPLES", "N_FRAMES"):
        assert getattr(audio, name) == getattr(whisper_audio, name), name


@pytest.mark.parametrize("n_mels", [80, 128])
@pytest.mark.parametrize("padding", [0, audio.N_SAMPLES])
@pytest.mark.parametrize("name", ["speech", "noise", "silence", "short"])
def test_log_mel_matches_whisper(name: str, padding: int, n_mels: int) -> None:
    whisper_audio = pytest.importorskip("whisper.audio")
    torch = pytest.importorskip("torch")
    samples = _inputs()[name]

    ours = audio.log_mel_spectrogram(samples, n_mels, padding=padding)
    ref = whisper_audio.log_mel_spectrogram(
        torch.from_numpy(samples.copy()), n_mels, padding=padding
    ).numpy()

    assert ours.dtype == np.float32
    assert ours.shape == ref.shape
    # Values sit in roughly [-1.5, 1.5]; the encoder's own fp16 error is far larger.
    np.testing.assert_allclose(ours, ref, rtol=0, atol=2e-4)


@pytest.mark.parametrize("n_mels", [80, 128])
@pytest.mark.parametrize("padding", [1, 199, 200, 201, 360, 1000, audio.N_SAMPLES])
@pytest.mark.parametrize("length", [1000, 1040, 1201, 16000, 47842])
def test_skipping_padding_frames_changes_nothing(
    length: int, padding: int, n_mels: int
) -> None:
    """Frames inside the zero padding skip the FFT; padding=0 on the same
    pre-padded samples runs every frame. Only BLAS rounding may differ (an ulp
    or two), far inside the 2e-4 whisper-parity tolerance above."""
    rng = np.random.default_rng(length)
    samples = (rng.standard_normal(length) * 0.1).astype(np.float32)

    fast = audio.log_mel_spectrogram(samples, n_mels, padding=padding)
    full = audio.log_mel_spectrogram(np.pad(samples, (0, padding)), n_mels)

    np.testing.assert_allclose(fast, full, rtol=0, atol=1e-6)


def test_frame_count_and_padding() -> None:
    out = audio.log_mel_spectrogram(
        np.zeros(16000, np.float32), padding=audio.N_SAMPLES
    )
    assert out.shape == (80, (16000 + audio.N_SAMPLES) // audio.HOP_LENGTH)


def test_pad_or_trim() -> None:
    x = np.arange(10, dtype=np.float32).reshape(2, 5)
    assert audio.pad_or_trim(x, 3).tolist() == [[0, 1, 2], [5, 6, 7]]
    padded = audio.pad_or_trim(x, 7)
    assert padded.shape == (2, 7)
    assert padded[:, 5:].sum() == 0
    assert audio.pad_or_trim(x, 2, axis=0) is x


def test_pad_or_trim_matches_whisper() -> None:
    whisper_audio = pytest.importorskip("whisper.audio")
    x = np.random.default_rng(1).standard_normal((80, 2500)).astype(np.float32)
    for length in (2000, 3000):
        np.testing.assert_array_equal(
            audio.pad_or_trim(x, length), whisper_audio.pad_or_trim(x, length)
        )


@pytest.mark.parametrize("bad", [np.zeros((2, 400), np.float32), np.zeros(200)])
def test_rejects_bad_shapes(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        audio.log_mel_spectrogram(bad)


def test_unsupported_n_mels() -> None:
    with pytest.raises(ValueError, match="n_mels"):
        audio.mel_filters(64)


def test_filters_are_read_only_and_cached() -> None:
    filters = audio.mel_filters(80)
    assert filters is audio.mel_filters(80)
    assert filters.shape == (80, audio.N_FFT // 2 + 1)
    assert not filters.flags.writeable
