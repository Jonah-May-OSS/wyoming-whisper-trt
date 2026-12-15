"""Start-up and cleanup guards for the torch-free TensorRT runtime."""

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Self
from unittest.mock import patch

import numpy as np
import pytest

from whisper_trt import EngineContextError, IncompatibleEngineError, runtime
from whisper_trt.ckpt import Checkpoint, EngineInfo
from whisper_trt.inference import load_trt_model
from whisper_trt.runtime import Stream


def _idle_stream() -> Stream:
    """A Stream that never reaches CUDA, for paths that only pass it along."""
    stream = Stream.__new__(Stream)  # skips cudaStreamCreate: no GPU in unit CI
    stream.handle = 0  # destroy() and synchronising callers then do nothing
    return stream


class _PlanCheckpoint(Checkpoint):
    """One plan with explicit tracking of the mapping's lifetime."""

    def __init__(self) -> None:
        self.meta = {}
        self.engines = {
            "prefill": EngineInfo("prefill", "plan", 17, ("x",), ("y",), None, None)
        }
        self.mapped = False

    @contextmanager
    def engine_bytes(self, name: str) -> Generator[memoryview, None, None]:
        assert name == "prefill"
        self.mapped = True
        try:
            with memoryview(b"a serialized plan") as view:
                yield view
        finally:
            self.mapped = False


@pytest.fixture
def _native_load(monkeypatch: pytest.MonkeyPatch) -> _PlanCheckpoint:
    checkpoint = _PlanCheckpoint()
    monkeypatch.setattr(runtime, "TRT_IS_LEAN", False)
    return checkpoint


def test_missing_engine_is_an_incompatible_engine_error(
    _native_load: _PlanCheckpoint,
) -> None:
    """A plan that will not deserialize should still ask for a rebuild."""
    with (
        patch.object(runtime, "trt") as trt,
        pytest.raises(IncompatibleEngineError, match=r"prefill.*rebuilt"),
    ):
        trt.Runtime.return_value.deserialize_cuda_engine.return_value = None
        runtime.EngineSet.load(_native_load, ["prefill"])
    assert not _native_load.mapped


def test_missing_context_is_an_engine_context_error(
    _native_load: _PlanCheckpoint,
) -> None:
    """A valid plan with no execution context reports an allocation failure."""
    with (
        patch.object(runtime, "trt") as trt,
        patch.object(runtime, "DeviceBuffer") as device_buffer,
        pytest.raises(EngineContextError, match=r"prefill.*out of memory"),
    ):
        engine = trt.Runtime.return_value.deserialize_cuda_engine.return_value
        engine.device_memory_size_v2 = 128
        engine.create_runtime_config = None
        engine.create_execution_context.return_value = None
        runtime.EngineSet.load(_native_load, ["prefill"])
    device_buffer.return_value.free.assert_called_once()


def test_live_engine_is_returned_after_the_plan_is_unmapped(
    _native_load: _PlanCheckpoint,
) -> None:
    checkpoint = _native_load
    with (
        patch.object(runtime, "trt") as trt,
        patch.object(runtime, "DeviceBuffer") as device_buffer,
    ):
        deserialize = trt.Runtime.return_value.deserialize_cuda_engine
        engine = deserialize.return_value
        engine.device_memory_size_v2 = 128
        engine.create_runtime_config = None
        engine.num_io_tensors = 2
        engine.get_tensor_name.side_effect = ("x", "y")
        context = engine.create_execution_context.return_value

        def deserialize_plan(plan: memoryview) -> object:
            assert checkpoint.mapped
            assert bytes(plan) == b"a serialized plan"
            return engine

        deserialize.side_effect = deserialize_plan
        loaded = runtime.EngineSet.load(checkpoint, ["prefill"])

    assert not checkpoint.mapped
    assert loaded["prefill"].engine is engine
    assert loaded["prefill"].context is context
    assert loaded["prefill"].input_names == ["x"]
    assert loaded["prefill"].output_names == ["y"]
    context.set_device_memory_v2.assert_called_once_with(
        device_buffer.return_value.ptr, 128
    )


def test_missing_context_does_not_trigger_a_rebuild(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.wtrt"
    checkpoint.write_bytes(b"usable plan")
    with (
        patch("whisper_trt.inference._checkpoint_ops") as checkpoint_ops,
        pytest.raises(EngineContextError, match="out of memory"),
    ):
        ops = checkpoint_ops.return_value
        ops.load.side_effect = EngineContextError("out of memory")
        load_trt_model("base.en", path=str(checkpoint), build=True, repair=True)

    ops.load.assert_called_once_with(str(checkpoint))
    ops.build.assert_not_called()
    assert checkpoint.read_bytes() == b"usable plan"


class _FakeModel:
    """A loaded model whose warm-up transcription fails the way TRT does."""

    def __init__(self, error: BaseException | None = None) -> None:
        self._error = error
        self.transcribe_calls = 0
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def transcribe(self, *args: Any, **kwargs: Any) -> dict[str, str]:
        self.transcribe_calls += 1
        if self._error is not None:
            raise self._error
        return {"text": ""}


def _patch_builder(model: _FakeModel):
    """Point ``load_trt_model`` at a builder that returns ``model``."""

    class _FakeBuilder:
        @staticmethod
        def load(path: str) -> _FakeModel:
            return model

        @staticmethod
        def build(path: str, verbose: bool = False) -> None:  # pragma: no cover
            raise AssertionError("build must not be called; the checkpoint exists")

    return (
        patch("whisper_trt.inference._checkpoint_ops", return_value=_FakeBuilder),
        patch("whisper_trt.inference.os.path.exists", return_value=True),
    )


def test_warm_up_failure_is_fatal() -> None:
    """A model that cannot transcribe silence must not be handed back.

    This is the regression that matters: the warm-up used to be wrapped in
    ``except (RuntimeError, ValueError)`` and logged at debug level, so a
    GPU-OOM start-up produced a server that answered every request with a
    failure while reporting itself healthy.
    """
    model = _FakeModel(
        AttributeError("'NoneType' object has no attribute 'set_tensor_address'")
    )
    builders, exists = _patch_builder(model)
    with builders, exists, pytest.raises(RuntimeError) as excinfo:
        load_trt_model("base.en", path="/nonexistent/base.en.wtrt", build=False)

    message = str(excinfo.value)
    assert "base.en" in message
    assert "set_tensor_address" in message
    assert model.transcribe_calls == 1
    assert model.closed  # its engines and buffers do not outlive the failure


def test_warm_up_success_returns_the_model() -> None:
    model = _FakeModel()
    builders, exists = _patch_builder(model)
    with builders, exists:
        loaded = load_trt_model(
            "base.en", path="/nonexistent/base.en.wtrt", build=False
        )

    assert loaded is model
    assert model.transcribe_calls == 1
    assert not model.closed


def test_gpu_mel_import_failure_falls_back_to_cpu(tmp_path: Path) -> None:
    """Missing NVRTC bindings must not stop the model from loading."""
    from whisper_trt import inference

    with patch.dict("sys.modules", {"whisper_trt.gpu_mel": None}):
        assert (
            inference._load_gpu_mel(80, np.dtype(np.float16), _idle_stream(), tmp_path)
            is None
        )


def test_gpu_mel_init_failure_falls_back_to_cpu(tmp_path: Path) -> None:
    """A driver or compile error while building the kernels means the CPU mel."""
    from whisper_trt import gpu_mel, inference

    with patch.object(gpu_mel, "GpuMel", side_effect=RuntimeError("no device")):
        assert (
            inference._load_gpu_mel(80, np.dtype(np.float16), _idle_stream(), tmp_path)
            is None
        )


class _Part:
    """Records when a model part is freed."""

    def __init__(self, name: str, log: list[str]) -> None:
        self.name, self.log = name, log

    def close(self) -> None:
        self.log.append(self.name)

    def destroy(self) -> None:
        self.log.append(self.name)


def test_release_frees_users_before_what_they_use() -> None:
    """A failed load frees what it built, decoder first and stream last."""
    from whisper_trt import inference

    log: list[str] = []
    parts = [_Part(n, log) for n in ("decoder", "encoder", "mel", "engines", "stream")]
    *users, stream = parts
    inference._release(*users, stream=stream)
    assert log == ["decoder", "encoder", "mel", "engines", "stream"]


class _Released:
    """A model part that records being freed, by close() or destroy()."""

    def __init__(self, name: str, log: list[str], **attrs: Any) -> None:
        self.name, self.log = name, log
        self.__dict__.update(attrs)

    def close(self) -> None:
        self.log.append(self.name)

    destroy = close

    def __getitem__(self, name: str) -> None:
        return None  # engines[ENCODER]: the fake encoder ignores it


class _DimsCheckpoint:
    """Just enough checkpoint for WhisperTRT.load to read its dims."""

    def __init__(self, path: str) -> None:
        self.meta = {
            "dims": {
                "n_vocab": 51864,
                "n_text_layer": 1,
                "n_text_state": 4,
                "n_audio_ctx": 2,
                "n_text_ctx": 4,
                "n_mels": 80,
            }
        }
        self.engines: dict[str, object] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def array(self, name: str) -> np.ndarray:
        return np.zeros(1, np.float32)


@pytest.mark.parametrize("failing", ["_tokenizer_for", "__init__"])
def test_a_failed_load_frees_every_part(failing: str) -> None:
    """A load that fails after the GPU parts exist must free them all.

    ``__init__`` covers the gap before the model's finalizer is registered.
    """
    from whisper_trt import inference

    log: list[str] = []

    def part(name: str, **attrs: Any) -> Any:
        return lambda *args, **kwargs: _Released(name, log, **attrs)

    boom = RuntimeError("boom")
    with (
        patch.object(inference, "Checkpoint", _DimsCheckpoint),
        patch("whisper_trt.runtime.EngineSet.load", part("engines")),
        patch("whisper_trt.runtime.Stream", part("stream")),
        patch(
            "whisper_trt.runtime.AudioEncoder",
            part("encoder", mel_dtype=np.dtype(np.float16)),
        ),
        patch("whisper_trt.runtime.GraphDecoder", part("decoder")),
        patch.object(inference, "_load_gpu_mel", part("mel")),
        patch.object(
            inference,
            "_tokenizer_for",
            side_effect=boom if failing == "_tokenizer_for" else None,
        ),
        # Reached only when the tokenizer succeeds.
        patch.object(inference.WhisperTRT, "__init__", side_effect=boom),
        pytest.raises(RuntimeError, match="boom"),
    ):
        inference.WhisperTRT.load("model.wtrt")
    assert log == ["decoder", "encoder", "mel", "engines", "stream"]


class _Alloc(_Released):
    """A device buffer, pinned array or event: freed by free() or destroy()."""

    def __init__(self, name: str, log: list[str], shape: Any, dtype: Any) -> None:
        super().__init__(name, log)
        self.ptr, self.shape, self.dtype = 1, shape, np.dtype(dtype)

    free = _Released.close

    def upload(self, *args: object) -> None:
        pass


class _FakePlan:
    """A TensorRT engine with float32 output tensors and nothing behind them."""

    def __init__(self, *names: str) -> None:
        self.names = names
        self.num_io_tensors = len(names)

    def get_tensor_name(self, i: int) -> str:
        return self.names[i]

    def get_tensor_dtype(self, name: str) -> str:
        return "float32"  # trt_to_numpy is patched to np.dtype

    def get_tensor_mode(self, name: str) -> None:
        return None  # not INPUT, so bind() sets only the address


class _FakeContext:
    def set_tensor_address(self, name: str, ptr: int) -> bool:
        return True


def test_a_failed_decoder_setup_frees_what_it_allocated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An Event failing mid-readback must not strand the buffers made before it."""
    made: list[_Alloc] = []
    log: list[str] = []

    def alloc(kind: str) -> Any:
        def make(*args: Any) -> _Alloc:
            if kind == "event" and sum(m.name == "event" for m in made) == 1:
                raise RuntimeError("cudaEventCreate failed")
            shape = args[0] if args else ()
            dtype = args[1] if len(args) > 1 else np.float32
            made.append(_Alloc(kind, log, shape, dtype))
            return made[-1]

        return make

    scratch = runtime.DeviceBuffer.__new__(runtime.DeviceBuffer)  # never touched
    monkeypatch.setattr(runtime, "DeviceBuffer", alloc("device"))
    monkeypatch.setattr(runtime, "PinnedArray", alloc("pinned"))
    monkeypatch.setattr(runtime, "Event", alloc("event"))
    monkeypatch.setattr(runtime, "trt_to_numpy", np.dtype)
    step = ("token", "pos", "self_kv", "cross_kv", "next_token", "new_self_kv")
    names = (*step, "logits")
    engines = {
        n: runtime.Engine(n, _FakePlan(*names), _FakeContext(), names, ())
        for n in (runtime.CROSS_KV, runtime.STEP)
    }
    with pytest.raises(RuntimeError, match="cudaEventCreate"):
        runtime.GraphDecoder(
            runtime.EngineSet(engines, scratch, None),
            n_vocab=8,
            n_layers=1,
            n_state=4,
            n_audio_ctx=2,
            capacity=4,
            stream=_idle_stream(),
        )
    # Two pinned arrays were made (the second pair's host half included) and
    # one event; every one of them, and every device buffer, was freed.
    assert [m.name for m in made].count("pinned") == 2
    assert len(log) == len(made)
