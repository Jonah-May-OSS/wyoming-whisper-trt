"""The encoder consumes the mel buffer after its producer on the same stream.

The runtime uses one explicit stream for both CPU mel uploads and GPU mel
kernels. Record the stream and buffer at the device boundaries without a GPU.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pytest

from whisper_trt import audio, inference, runtime
from whisper_trt.gpu_mel import GpuMel
from whisper_trt.inference import WhisperTRT
from whisper_trt.runtime import DeviceBuffer, Engine, Stream


class _Checkpoint:
    def __init__(self, path: str) -> None:
        self.meta = {
            "dims": {
                "n_vocab": 51864,
                "n_text_layer": 1,
                "n_text_state": 1,
                "n_text_ctx": 8,
                "n_audio_ctx": audio.N_FRAMES // 2,
                "n_mels": 80,
            }
        }
        self.engines: dict[str, bytes] = {}

    def __enter__(self) -> _Checkpoint:
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def array(self, name: str) -> np.ndarray:
        return np.zeros((audio.N_FRAMES // 2, 1), dtype=np.float32)


class _Stream(Stream):
    def __init__(self) -> None:
        self.handle = 1

    def synchronize(self) -> None:
        pass

    def destroy(self) -> None:
        self.handle = 0


class _Part:
    def close(self) -> None:
        pass


@pytest.mark.parametrize("gpu", [False, True], ids=["cpu-upload", "gpu-kernels"])
def test_mel_write_precedes_encoder_on_its_stream(
    monkeypatch: pytest.MonkeyPatch, gpu: bool
) -> None:
    events: list[tuple[str, DeviceBuffer, Stream]] = []
    mel_shape = (1, 80, audio.N_FRAMES)

    class Buffer(DeviceBuffer):
        def __init__(self, shape: Iterable[int], dtype: np.dtype) -> None:
            self.shape = tuple(shape)
            self.dtype = dtype

        def upload(self, array: np.ndarray, stream: Stream) -> None:
            if array.shape == mel_shape:
                events.append(("upload", self, stream))

        def free(self) -> None:
            pass

    class EncoderEngine(Engine):
        def __init__(self) -> None:
            self.input_names = ["mel", "pos"]
            self.output_names = ["features"]
            self.buffers: dict[str, DeviceBuffer] = {}

        def dtype(self, tensor: str) -> np.dtype:
            return np.dtype(np.float32)

        def bind(
            self, tensor: str, buffer: DeviceBuffer, shape: Sequence[int] | None = None
        ) -> None:
            self.buffers[tensor] = buffer

        def output_shape(self, tensor: str) -> tuple[int, ...]:
            return (1, audio.N_FRAMES // 2, 1)

        def execute(self, stream: Stream) -> None:
            events.append(("encode", self.buffers["mel"], stream))

    class GpuMelWriter(GpuMel):
        def __init__(self, stream: Stream) -> None:
            self.stream = stream

        def __call__(self, samples: np.ndarray, out: DeviceBuffer) -> None:
            events.append(("kernels", out, self.stream))

        def close(self) -> None:
            pass

    class EngineSet(_Part):
        def __getitem__(self, name: str) -> Engine:
            assert name == runtime.ENCODER
            return encoder_engine

    def gpu_mel(
        n_mels: int, dtype: np.dtype, stream: Stream, cache_dir: Path
    ) -> GpuMel | None:
        return GpuMelWriter(stream) if gpu else None

    encoder_engine = EncoderEngine()
    monkeypatch.setattr(inference, "Checkpoint", _Checkpoint)
    monkeypatch.setattr(inference, "_load_gpu_mel", gpu_mel)
    monkeypatch.setattr(runtime.EngineSet, "load", lambda ck, names: EngineSet())
    monkeypatch.setattr(runtime, "Stream", _Stream)
    monkeypatch.setattr(runtime, "DeviceBuffer", Buffer)
    monkeypatch.setattr(runtime, "GraphDecoder", lambda *args, **kwargs: _Part())
    monkeypatch.setattr(
        WhisperTRT, "_audio_to_mel", lambda self, samples: np.zeros(mel_shape)
    )
    model = WhisperTRT.load("model.wtrt")
    try:
        features = model._encode(np.zeros(160, dtype=np.float32))
        mel = encoder_engine.buffers["mel"]
        assert features is encoder_engine.buffers["features"]
        assert events == [
            ("kernels" if gpu else "upload", mel, model.stream),
            ("encode", mel, model.stream),
        ]
    finally:
        model.close()
