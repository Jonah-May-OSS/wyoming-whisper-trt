"""Unit tests for the start-up guards around dead TensorRT modules.

A ``TRTModule`` can come back from ``load_state_dict`` looking loaded while
being unusable: TensorRT's Python bindings return ``None`` instead of raising,
both from ``deserialize_cuda_engine`` and from ``create_execution_context``, and
torch2trt stores whichever ``None`` it got. The failure then surfaces only at
the first inference, as an ``AttributeError`` on ``NoneType`` deep inside
torch2trt.

Everything here mocks the TRT layer out, so these run on CPU-only CI runners.
"""

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self
from unittest.mock import patch

import numpy as np
import pytest

from whisper_trt import EngineContextError, IncompatibleEngineError
from whisper_trt.inference import load_trt_model
from whisper_trt.model import _load_engine_module
from whisper_trt.runtime import Stream


def _idle_stream() -> Stream:
    """A Stream that never reaches CUDA, for paths that only pass it along."""
    stream = Stream.__new__(Stream)  # skips cudaStreamCreate: no GPU in unit CI
    stream.handle = 0  # destroy() and synchronising callers then do nothing
    return stream


class _FakeTRTModule:
    """Stand-in for torch2trt's ``TRTModule`` with controllable load results."""

    def __init__(self, engine: Any, context: Any) -> None:
        self.engine = engine
        self.context = context

    def cuda(self) -> "_FakeTRTModule":
        return self

    def load_state_dict(self, state_dict: Any) -> None:
        """Accept the plan and keep whatever engine/context were configured."""


def _patch_module(engine: Any, context: Any):
    """Make ``_load_engine_module`` build a module with this engine/context."""
    return patch(
        "whisper_trt.model._new_trt_module",
        return_value=_FakeTRTModule(engine, context),
    )


class _FakeCheckpoint:
    """Stand-in for ``whisper_trt.ckpt.Checkpoint`` holding one engine."""

    def __init__(self) -> None:
        self.engines = {
            "prefill": SimpleNamespace(
                input_names=("x",),
                output_names=("y",),
                input_flattener=None,
                output_flattener=None,
            )
        }
        self.mapped = False
        self.view: memoryview | None = None

    @contextmanager
    def engine_bytes(self, name: str) -> Generator[memoryview, None, None]:
        _ = self.engines[name]  # an unknown name is a KeyError, as in the real one
        self.view = memoryview(b"a serialized plan")
        self.mapped = True
        try:
            yield self.view
        finally:
            self.mapped = False


def _checkpoint() -> Any:
    return _FakeCheckpoint()


@pytest.fixture(autouse=True)
def _no_gpu_side_effects():
    """Neutralize the helpers that would otherwise reach for a real device."""
    with (
        patch("whisper_trt.model._reclaim_memory"),
        patch("whisper_trt.model.get_device_arch_tag", return_value="sm89"),
    ):
        yield


def test_missing_engine_is_an_incompatible_engine_error() -> None:
    """A plan that will not deserialize should still ask for a rebuild."""
    with (
        _patch_module(engine=None, context=object()),
        pytest.raises(IncompatibleEngineError),
    ):
        _load_engine_module(_checkpoint(), "prefill", "prefill")


def test_missing_context_is_an_engine_context_error() -> None:
    """A valid plan with no execution context is an OOM, not a bad cache."""
    with (
        _patch_module(engine=object(), context=None),
        pytest.raises(EngineContextError) as excinfo,
    ):
        _load_engine_module(_checkpoint(), "prefill", "prefill")

    # Naming the engine is the whole point: three of them are loaded in a row
    # and the traceback used to point at none of them.
    assert "prefill" in str(excinfo.value)
    assert "out of" in str(excinfo.value).lower()


def test_missing_context_does_not_trigger_a_rebuild() -> None:
    """``load_trt_model`` rebuilds on IncompatibleEngineError and must not here.

    Rebuilding needs more VRAM than loading, so responding to an OOM by
    deleting a working multi-GB checkpoint and building it again would turn a
    recoverable failure into a destructive one.
    """
    assert not issubclass(EngineContextError, IncompatibleEngineError)


def test_live_module_is_returned() -> None:
    engine, context = object(), object()
    with _patch_module(engine=engine, context=context):
        module = _load_engine_module(_checkpoint(), "prefill", "prefill")

    assert module.engine is engine
    assert module.context is context


def test_engine_is_unmapped_after_deserialization() -> None:
    """The serialized plan must not stay mapped once TensorRT has copied it."""
    checkpoint = _checkpoint()
    with _patch_module(engine=object(), context=object()):
        _load_engine_module(checkpoint, "prefill", "prefill")

    assert not checkpoint.mapped


def test_state_dict_matches_what_torch2trt_reads() -> None:
    """Names become lists, and an absent flattener stays an absent key."""
    seen: dict[str, Any] = {}

    class _Recording(_FakeTRTModule):
        def load_state_dict(self, state_dict: Any) -> None:
            seen.update(state_dict)

    checkpoint = _checkpoint()
    with patch(
        "whisper_trt.model._new_trt_module",
        return_value=_Recording(object(), object()),
    ):
        _load_engine_module(checkpoint, "prefill", "prefill")

    assert bytes(seen["engine"]) == b"a serialized plan"
    assert seen["input_names"] == ["x"]
    assert seen["output_names"] == ["y"]
    assert "input_flattener" not in seen
    assert "output_flattener" not in seen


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
    from whisper_trt import runtime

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
