"""Control-flow tests for the CUDA graph decoder, with no GPU work."""

from collections.abc import Callable
from ctypes import memmove
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from whisper_trt import inference, runtime
from whisper_trt.ckpt import write_checkpoint
from whisper_trt.settings import BuildSettings, get_model_filename


@pytest.fixture(autouse=True)
def _restore_builder_settings():
    """The builder's mode is class state, so put it back after each test."""
    mode, graphs = BuildSettings.decoder_mode, BuildSettings.cuda_graphs
    yield
    BuildSettings.decoder_mode = mode
    BuildSettings.cuda_graphs = graphs


class TestEffectiveDecoderMode:
    """Which engines a user-facing setting resolves to."""

    @pytest.mark.parametrize(
        ("decoder_mode", "cuda_graphs", "expected"),
        [
            # cuda_graphs is a load-time switch: "kv" runs the same engines
            # either way, so the checkpoint is shared.
            ("kv", True, "kv_graph"),
            ("kv", False, "kv_graph"),
            # "simple" is a retired alias of "kv".
            ("simple", True, "kv_graph"),
            ("simple", False, "kv_graph"),
        ],
    )
    def test_resolves(
        self, decoder_mode: str, cuda_graphs: bool, expected: str
    ) -> None:
        BuildSettings.decoder_mode = decoder_mode
        BuildSettings.cuda_graphs = cuda_graphs
        assert BuildSettings.effective_decoder_mode() == expected


def test_every_mode_shares_the_graph_checkpoint() -> None:
    """ "kv" and the retired "simple" are aliases for the kv_graph engines."""
    kv = get_model_filename("base.en", "float16", decoder_mode="kv")
    graph = get_model_filename("base.en", "float16", decoder_mode="kv_graph")
    simple = get_model_filename("base.en", "float16", decoder_mode="simple")
    assert kv == graph == simple
    assert "_kvgraph4_" in kv


class _HostBuffer:
    """An allocation backed by NumPy so copies preserve byte offsets and strides."""

    def __init__(self, shape: tuple[int, ...], dtype: np.dtype) -> None:
        self.array = np.zeros(shape, dtype=dtype)
        self.shape = shape
        self.dtype = self.array.dtype
        self.ptr = self.array.ctypes.data
        self.nbytes = self.array.nbytes

    def offset(self, elements: int) -> int:
        return self.ptr + elements * self.dtype.itemsize

    def upload(self, array: np.ndarray, stream: runtime.Stream) -> None:
        self.array[...] = array

    def download(self, stream: runtime.Stream) -> np.ndarray:
        return self.array.copy()

    def zero(self, stream: runtime.Stream) -> None:
        self.array.fill(0)

    def free(self) -> None:
        pass


class _RecordedGraph:
    def __init__(self, stream: runtime.Stream, body: Callable[[], None]) -> None:
        self.body = body
        self.launches = 0

    def launch(self, stream: runtime.Stream) -> None:
        self.launches += 1
        self.body()

    def destroy(self) -> None:
        pass


def _gpu_copy(dst: int, src: int, size: int, *args: object) -> tuple[object]:
    memmove(dst, src, size)
    return (runtime._SUCCESS,)


def _gpu_copy_rows(
    dst: int,
    dst_pitch: int,
    src: int,
    src_pitch: int,
    width: int,
    rows: int,
    *args: object,
) -> tuple[object]:
    for row in range(rows):
        memmove(dst + row * dst_pitch, src + row * src_pitch, width)
    return (runtime._SUCCESS,)


@pytest.fixture
def _gpu_on_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "DeviceBuffer", _HostBuffer)
    monkeypatch.setattr(runtime, "PinnedArray", _HostBuffer)
    monkeypatch.setattr(runtime, "Event", Mock())
    monkeypatch.setattr(runtime, "Graph", _RecordedGraph)
    monkeypatch.setattr(runtime.cudart, "cudaMemcpyAsync", _gpu_copy)
    monkeypatch.setattr(runtime.cudart, "cudaMemcpy2DAsync", _gpu_copy_rows)


def _decoder(
    *, use_graph: bool = True, prefill: Mock | None = None
) -> tuple[runtime.GraphDecoder, list[tuple[int, int]]]:
    step = Mock(spec=runtime.Engine)
    cross = Mock(spec=runtime.Engine)
    cross.input_names = ["features"]
    cross.output_names = ["cross_kv"]
    cross.dtype.return_value = np.dtype(np.float32)
    cross.output_shape.return_value = (2, 1, 1, 3, 4)
    step.tensor_names = {"token"}
    int_tensors = {"token", "pos", "next_token"}
    step.dtype.side_effect = lambda name: np.dtype(
        np.int64 if name in int_tensors else np.float16
    )
    buffers: dict[str, _HostBuffer] = {}
    seen: list[tuple[int, int]] = []

    def bind(name: str, buffer: _HostBuffer) -> None:
        buffers[name] = buffer

    def execute(stream: runtime.Stream) -> None:
        token = int(buffers["token"].array.item())
        pos = int(buffers["pos"].array.item())
        seen.append((token, pos))
        buffers["next_token"].array.fill(token + 1)
        buffers["new_self_kv"].array.fill(token)
        logits = buffers["logits"].array
        logits.fill(0)
        logits[0, 0, token + 1] = 1

    step.bind.side_effect = bind
    step.execute.side_effect = execute
    plans = {
        runtime.STEP: cast(runtime.Engine, step),
        runtime.CROSS_KV: cast(runtime.Engine, cross),
    }
    if prefill is not None:
        plans[runtime.PREFILL] = cast(runtime.Engine, prefill)
    stream = Mock(spec=runtime.Stream)
    stream.handle = 0
    engines = runtime.EngineSet(plans, runtime.DeviceBuffer((1,), np.uint8), None)
    return runtime.GraphDecoder(
        engines,
        n_vocab=16,
        n_layers=1,
        n_state=4,
        n_audio_ctx=3,
        capacity=4,
        stream=cast(runtime.Stream, stream),
        use_graph=use_graph,
    ), seen


@pytest.mark.usefixtures("_gpu_on_host")
class TestStep:
    @pytest.mark.parametrize("graphs", [True, False])
    def test_prefill_and_step(self, graphs: bool) -> None:
        decoder, seen = _decoder(use_graph=graphs)
        result = decoder.prime([3, 1, 4])
        graph = decoder._graph
        if graphs:
            assert isinstance(graph, _RecordedGraph)
            assert graph.launches == 3
            assert seen[:3] == [(0, 0), (1, 0), (2, 0)]  # capture warm-up
        else:
            assert graph is None
            assert len(seen) == 3
        assert seen[-3:] == [(3, 0), (1, 1), (4, 2)]
        assert result.next_token == 5
        assert result.logits.dtype == result.sot_logits.dtype == np.float32
        assert result.logits.shape == result.sot_logits.shape == (1, 1, 16)
        assert result.logits.argmax() == 5
        assert result.sot_logits.argmax() == 4

        assert decoder.can_step()
        assert decoder.step() == 6
        assert seen[-1] == (5, 3)
        assert not decoder.can_step()
        with pytest.raises(RuntimeError, match="cache is full"):
            decoder.step()

    def test_failed_capture_is_not_retried(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        capture = Mock(side_effect=RuntimeError("capture refused"))
        monkeypatch.setattr(runtime, "Graph", capture)
        decoder, seen = _decoder()

        assert decoder.prime([3]).next_token == 4
        assert decoder.prime([1]).next_token == 2
        assert decoder.step() == 3
        assert seen[-3:] == [(3, 0), (1, 0), (2, 1)]
        capture.assert_called_once()

    def test_stepwise_prefill_clears_the_stale_cache_tail(self) -> None:
        decoder, _ = _decoder(use_graph=False)
        decoder.prime([3, 1, 4])
        decoder.prime([2])
        cache = decoder._cache.download(decoder.stream)
        np.testing.assert_array_equal(cache[..., 0, :], 2)
        np.testing.assert_array_equal(cache[..., 1:, :], 0)

    @pytest.mark.parametrize(
        ("prompt", "message"),
        [([], "at least one prompt token"), ([1, 2, 3, 4], "leaves no room")],
    )
    def test_invalid_prompt_is_rejected(self, prompt: list[int], message: str) -> None:
        decoder, seen = _decoder()
        with pytest.raises(ValueError, match=message):
            decoder.prime(prompt)
        assert seen == []

    def test_stale_prefill_engine_asks_for_a_rebuild(self) -> None:
        prefill = Mock(spec=runtime.Engine)
        prefill.tensor_names = {"legacy_input"}
        with pytest.raises(RuntimeError, match=r"prefill engine.*rebuilt"):
            _decoder(prefill=prefill)

    def test_prime_uses_the_prefill_engine_when_present(self) -> None:
        prefill = Mock(spec=runtime.Engine)
        prefill.input_names = ["tokens", "cross_kv"]
        prefill.output_names = ["next_token", "self_kv", "logits", "sot_logits"]
        prefill.tensor_names = {*prefill.input_names, *prefill.output_names}
        prefill.dtype.return_value = np.dtype(np.float16)
        prefill.output_shape.return_value = (2, 1, 1, 2, 4)
        decoder, seen = _decoder(use_graph=False, prefill=prefill)

        def execute(stream: runtime.Stream) -> None:
            bindings = {
                call.args[0]: call.args[1] for call in prefill.bind.call_args_list
            }
            bindings["next_token"].array.fill(7)
            bindings["self_kv"].array.fill(2)
            bindings["logits"].array[0, 0, 7] = 1
            bindings["sot_logits"].array[0, 0, 4] = 1

        prefill.execute.side_effect = execute
        result = decoder.prime([3, 1])
        assert result.next_token == result.logits.argmax() == 7
        assert result.sot_logits.argmax() == 4
        assert seen == []
        assert decoder.step() == 8
        assert seen == [(7, 2)]


@pytest.mark.usefixtures("_gpu_on_host")
class TestCrossKV:
    def test_writes_into_the_step_buffer(self) -> None:
        decoder, _ = _decoder()
        features = runtime.DeviceBuffer((1, 3, 4), np.float32)
        result = decoder.compute_cross_kv(features)
        assert result is decoder._cross
        mock = decoder.cross_kv_engine
        assert isinstance(mock, Mock)
        mock.bind.assert_any_call("features", features)
        mock.bind.assert_any_call("cross_kv", result)
        mock.execute.assert_called_once_with(decoder.stream)

    def test_mismatched_dtype_is_rejected(self) -> None:
        decoder, _ = _decoder()
        features = runtime.DeviceBuffer((1, 3, 4), np.float16)
        with pytest.raises(RuntimeError, match="cross-K/V input expects"):
            decoder.compute_cross_kv(features)

    def test_mismatched_shape_is_rejected(self) -> None:
        decoder, _ = _decoder()
        mock = decoder.cross_kv_engine
        assert isinstance(mock, Mock)
        mock.output_shape.return_value = (2, 1, 1, 4, 4)
        features = runtime.DeviceBuffer((1, 3, 4), np.float32)
        with pytest.raises(RuntimeError, match="does not match the decoder buffer"):
            decoder.compute_cross_kv(features)
        mock.execute.assert_not_called()

    def test_refused_enqueue_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        decoder, _ = _decoder()
        plan = Mock(num_io_tensors=2)
        plan.get_tensor_name.side_effect = ["features", "cross_kv"]
        plan.get_tensor_dtype.return_value = np.float32
        plan.get_tensor_mode.side_effect = [
            runtime.trt.TensorIOMode.INPUT,
            None,
        ]
        context = Mock()
        context.set_input_shape.return_value = True
        context.set_tensor_address.return_value = True
        context.get_tensor_shape.return_value = decoder._cross.shape
        context.execute_async_v3.return_value = False
        monkeypatch.setattr(runtime, "trt_to_numpy", np.dtype)
        decoder.cross_kv_engine = runtime.Engine(
            runtime.CROSS_KV, plan, context, ["features"], ["cross_kv"]
        )

        features = runtime.DeviceBuffer((1, 3, 4), np.float32)
        with pytest.raises(RuntimeError, match="failed to enqueue"):
            decoder.compute_cross_kv(features)


def _checkpoint(path: Path, mode: str = "kv_graph") -> str:
    dims = {
        "n_vocab": 51864,
        "n_text_layer": 1,
        "n_text_state": 4,
        "n_audio_ctx": 3,
        "n_text_ctx": 4,
        "n_mels": 80,
    }
    with path.open("wb") as f:
        write_checkpoint(
            f,
            meta={"decoder_mode": mode, "dims": dims},
            engines={
                runtime.PREFILL: {
                    "engine": b"plan",
                    "input_names": ["tokens"],
                    "output_names": ["next_token"],
                }
            },
            arrays={runtime.POS_EMBED_ARRAY: np.zeros((3, 4), np.float32)},
        )
    return str(path)


def test_old_dynamic_kv_checkpoint_is_refused(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "model.wtrt", mode="kv")
    with pytest.raises(RuntimeError, match="no longer supported"):
        inference.WhisperTRT.load(path)


def test_prefill_engine_is_loaded_by_default() -> None:
    assert BuildSettings.load_prefill_engine is True


@pytest.mark.parametrize("load_prefill", [True, False])
@pytest.mark.parametrize("graphs", [True, False])
def test_loading_honors_decoder_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_prefill: bool,
    graphs: bool,
) -> None:
    path = _checkpoint(tmp_path / "model.wtrt")
    engine_load = Mock()
    engine_load.return_value = MagicMock(spec=runtime.EngineSet)
    graph_decoder = Mock()
    monkeypatch.setattr(BuildSettings, "load_prefill_engine", load_prefill)
    monkeypatch.setattr(BuildSettings, "cuda_graphs", graphs)
    monkeypatch.setattr(runtime.EngineSet, "load", engine_load)
    monkeypatch.setattr(runtime, "Stream", Mock())
    monkeypatch.setattr(runtime, "AudioEncoder", Mock())
    monkeypatch.setattr(runtime, "GraphDecoder", graph_decoder)
    monkeypatch.setattr(inference, "_load_gpu_mel", Mock(return_value=None))
    monkeypatch.setattr(inference, "_tokenizer_for", Mock())

    model = inference.WhisperTRT.load(path)
    try:
        assert graph_decoder.call_args.kwargs["use_graph"] is graphs
        expected = [runtime.ENCODER, runtime.CROSS_KV, runtime.STEP]
        if load_prefill:
            expected.append(runtime.PREFILL)
        assert engine_load.call_args.args[1] == expected
    finally:
        model.close()
