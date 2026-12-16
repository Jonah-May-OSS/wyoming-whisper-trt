"""The GPU log-mel kernels against the CPU reference (whisper_trt.audio)."""

from __future__ import annotations

import numpy as np
import pytest

from whisper_trt import audio

gpu_mel = pytest.importorskip("whisper_trt.gpu_mel", exc_type=ImportError)


def _has_gpu() -> bool:
    try:
        from whisper_trt.runtime import cudart

        err, count = cudart.cudaGetDeviceCount()
    except Exception:  # no driver, no libcudart
        return False
    return int(err) == 0 and count > 0


@pytest.mark.parametrize("n_mels", [80, 128])
def test_sparse_filters_rebuild_the_filterbank(n_mels: int) -> None:
    spans, weights = gpu_mel._sparse_filters(n_mels)
    dense = np.zeros_like(audio.mel_filters(n_mels))
    for m, (offset, start, count) in enumerate(spans):
        dense[m, start : start + count] = weights[offset : offset + count]
    np.testing.assert_array_equal(dense, audio.mel_filters(n_mels).astype(np.float32))
    assert spans[-1, 0] + spans[-1, 2] == weights.size


def test_tables_are_window_then_dft_basis() -> None:
    tables = gpu_mel._tables()
    n_bins = audio.N_FFT // 2 + 1
    assert tables.dtype == np.float32
    assert tables.size == audio.N_FFT * (1 + 2 * n_bins)
    hann = tables[: audio.N_FFT]
    cos = tables[audio.N_FFT : audio.N_FFT * (1 + n_bins)].reshape(audio.N_FFT, n_bins)
    sin = tables[audio.N_FFT * (1 + n_bins) :].reshape(audio.N_FFT, n_bins)
    np.testing.assert_array_equal(hann, audio._hann_window().astype(np.float32))
    n, k = 37, 113
    angle = 2 * np.pi * n * k / audio.N_FFT
    assert cos[n, k] == pytest.approx(np.cos(angle), abs=1e-6)
    assert sin[n, k] == pytest.approx(np.sin(angle), abs=1e-6)


def test_accepts_one_window_of_mono_audio() -> None:
    accepts = gpu_mel.GpuMel.accepts
    assert accepts(np.zeros(1, np.float32))
    assert accepts(np.zeros(audio.N_SAMPLES, np.float32))
    assert not accepts(np.zeros(0, np.float32))
    assert not accepts(np.zeros(audio.N_SAMPLES + 1, np.float32))
    assert not accepts(np.zeros((2, 100), np.float32))


@pytest.mark.skipif(not _has_gpu(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("n_mels", [80, 128])
def test_gpu_matches_cpu(tmp_path, n_mels: int, dtype: type[np.generic]) -> None:
    from whisper_trt.runtime import DeviceBuffer, Stream

    stream = Stream()
    mel = gpu_mel.GpuMel(n_mels, dtype, stream, cache_dir=tmp_path)
    out = DeviceBuffer((1, n_mels, audio.N_FRAMES), dtype)
    try:
        rng = np.random.default_rng(0)
        # Lengths around the frame, hop and reflect-padding edges, plus a
        # mostly silent clip whose maximum sits in a few voiced frames.
        lengths = (1, 199, 200, 201, 400, 401, 1000, 160_000, 479_999, audio.N_SAMPLES)
        tol = 2e-3 if dtype == np.float16 else 2e-4
        for n in lengths:
            x = (rng.standard_normal(n) * 0.1).astype(np.float32)
            if n == 160_000:
                x[:] = 0
                x[1000:20000] = np.sin(np.arange(19000) * 0.05) * 0.3
            ref = audio.log_mel_spectrogram(x, n_mels, padding=audio.N_SAMPLES)
            ref = ref[:, : audio.N_FRAMES].astype(dtype).astype(np.float32)
            mel(x, out)
            got = out.download(stream)[0].astype(np.float32)
            np.testing.assert_allclose(got, ref, atol=tol, rtol=0, err_msg=f"n={n}")
        # The second instance loads the cubin the first one cached. PTX (NVRTC
        # older than the GPU) is JIT-linked per load and never cached.
        cached = mel.source == "cubin"
        assert any(tmp_path.glob("whisper-mel-sm*.cubin")) == cached
        again = gpu_mel.GpuMel(n_mels, dtype, stream, cache_dir=tmp_path)
        assert again.source == ("cache" if cached else "ptx")
        again.close()
    finally:
        out.free()
        mel.close()
        mel.close()  # idempotent
        stream.destroy()


@pytest.mark.skipif(not _has_gpu(), reason="needs a CUDA GPU")
def test_wrong_output_buffer_is_rejected(tmp_path) -> None:
    from whisper_trt.runtime import DeviceBuffer, Stream

    stream = Stream()
    mel = gpu_mel.GpuMel(80, np.float32, stream, cache_dir=tmp_path)
    out = DeviceBuffer((1, 80, audio.N_FRAMES), np.float16)
    try:
        with pytest.raises(ValueError, match="does not fit"):
            mel(np.zeros(100, np.float32), out)
        with pytest.raises(ValueError, match="takes"):
            mel(np.zeros(audio.N_SAMPLES + 1, np.float32), out)
    finally:
        out.free()
        mel.close()
        stream.destroy()


def test_finish_kernel_matches_the_engine_dtype() -> None:
    assert gpu_mel._finish_kernel(np.dtype(np.float32)) == b"mel_finish_f32"
    assert gpu_mel._finish_kernel(np.dtype(np.float16)) == b"mel_finish_f16"
    with pytest.raises(gpu_mel.GpuMelError, match="int8"):
        gpu_mel._finish_kernel(np.dtype(np.int8))


def test_builder_prepares_once(tmp_path, monkeypatch):
    from unittest.mock import Mock

    compile_image = Mock(return_value=(b"kernel", "cubin"))
    unload = Mock(return_value=(gpu_mel.driver.CUresult.CUDA_SUCCESS,))
    monkeypatch.setattr(gpu_mel, "_compute_capability", lambda: (8, 6))
    monkeypatch.setattr(gpu_mel, "_compile", compile_image)
    monkeypatch.setattr(gpu_mel, "_load_library", lambda image: "library")
    monkeypatch.setattr(gpu_mel.driver, "cuLibraryUnload", unload)
    gpu_mel.prepare_mel_cache(tmp_path)
    gpu_mel.prepare_mel_cache(tmp_path)
    compile_image.assert_called_once_with(86)
    unload.assert_called_once_with("library")
    assert gpu_mel._cached_image(86, tmp_path) == ("library", "cache")
