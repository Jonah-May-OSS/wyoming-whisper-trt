"""The control flow around the CUDA-graph decode step.

No GPU: what is covered here is which engines a setting selects, that
--no-cuda-graphs runs the same engines without capture, and that step()
behaves the same whether or not capture succeeded. The arithmetic itself is
the engines' and is covered by the end-to-end test on the GPU runner.
"""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch import nn

from whisper_trt._decoder import DecoderEngines, PrefillResult, TextDecoderTRTKVGraph
from whisper_trt.model import WhisperTRTBuilder, get_model_filename


@pytest.fixture(autouse=True)
def _restore_builder_settings():
    """The builder's mode is class state, so put it back after each test."""
    mode, graphs = WhisperTRTBuilder.decoder_mode, WhisperTRTBuilder.cuda_graphs
    yield
    WhisperTRTBuilder.decoder_mode = mode
    WhisperTRTBuilder.cuda_graphs = graphs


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
        WhisperTRTBuilder.decoder_mode = decoder_mode
        WhisperTRTBuilder.cuda_graphs = cuda_graphs
        assert WhisperTRTBuilder.effective_decoder_mode() == expected


def test_every_mode_shares_the_graph_checkpoint() -> None:
    """ "kv" and the retired "simple" are aliases for the kv_graph engines."""
    kv = get_model_filename("base.en", "float16", decoder_mode="kv")
    graph = get_model_filename("base.en", "float16", decoder_mode="kv_graph")
    simple = get_model_filename("base.en", "float16", decoder_mode="simple")
    assert kv == graph == simple
    assert "_kvgraph4_" in kv


class _StubGraphDecoder(TextDecoderTRTKVGraph):
    """The graph decoder with its device-side setup left out.

    Everything step() branches on is plain Python state, so the fallback and
    the capacity guard can be exercised without TensorRT or a device.
    """

    def __init__(self, capacity: int = 4, graph: object | None = None) -> None:
        nn.Module.__init__(self)
        self.capacity = capacity
        self._graph = graph
        self._ready = True
        self._host_pos = 0
        self._token = torch.tensor([7])
        self.body_calls = 0

    def _step_body(self) -> None:
        self.body_calls += 1


class _FakeGraph:
    """Stands in for a captured torch.cuda.CUDAGraph."""

    def __init__(self) -> None:
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1


class TestStep:
    """step() must behave identically whether or not capture succeeded."""

    def test_replays_the_graph_when_there_is_one(self) -> None:
        graph = _FakeGraph()
        decoder = _StubGraphDecoder(graph=graph)
        assert decoder.step() == 7
        assert graph.replays == 1
        assert decoder.body_calls == 0

    def test_runs_the_body_when_capture_failed(self) -> None:
        """The documented degradation: correct decoding, no launch saving.

        A driver or TensorRT combination that refuses to capture must not break
        transcription, so this path has to stay equivalent.
        """
        decoder = _StubGraphDecoder(graph=None)
        assert decoder.step() == 7
        assert decoder.body_calls == 1

    def test_both_paths_advance_the_position(self) -> None:
        replayed = _StubGraphDecoder(graph=_FakeGraph())
        direct = _StubGraphDecoder(graph=None)
        for _ in range(3):
            replayed.step()
            direct.step()
        assert replayed._host_pos == direct._host_pos == 3

    def test_stepping_before_begin_is_an_error(self) -> None:
        decoder = _StubGraphDecoder()
        decoder._ready = False
        with pytest.raises(RuntimeError, match="begin"):
            decoder.step()


class TestUseGraph:
    """--no-cuda-graphs runs the same decoder without ever attempting capture."""

    @staticmethod
    def _decoder(use_graph: bool, monkeypatch) -> tuple[TextDecoderTRTKVGraph, list]:
        from whisper.model import ModelDimensions

        dims = ModelDimensions(
            n_mels=80, n_audio_ctx=4, n_audio_state=8, n_audio_head=2,
            n_audio_layer=1, n_vocab=16, n_text_ctx=4, n_text_state=8,
            n_text_head=2, n_text_layer=1,
        )  # fmt: skip
        engines = DecoderEngines(cross_kv=None, prefill=None, step=None)
        decoder = TextDecoderTRTKVGraph(engines, dims, use_graph=use_graph)
        captures: list[bool] = []
        monkeypatch.setattr(decoder, "_allocate", lambda device: None)
        monkeypatch.setattr(decoder, "_capture", lambda: captures.append(True))
        return decoder, captures

    def test_off_never_captures(self, monkeypatch) -> None:
        decoder, captures = self._decoder(False, monkeypatch)
        decoder._ensure_graph(torch.device("cpu"))
        assert captures == []
        assert decoder._graph is None

    def test_on_captures(self, monkeypatch) -> None:
        decoder, captures = self._decoder(True, monkeypatch)
        decoder._ensure_graph(torch.device("cpu"))
        assert captures == [True]


class TestCapacity:
    """The cache is fixed-size, so the loop has to be told when it is full."""

    def test_room_up_to_capacity(self) -> None:
        decoder = _StubGraphDecoder(capacity=3, graph=_FakeGraph())
        assert decoder.can_step()
        for _ in range(3):
            assert decoder.can_step()
            decoder.step()
        assert not decoder.can_step()

    def test_a_zero_capacity_decoder_never_steps(self) -> None:
        assert not _StubGraphDecoder(capacity=0).can_step()


class _FakeContext:
    """Records what the decoder binds and enqueues on the cross-K/V engine."""

    def __init__(self, out_shape: tuple[int, ...], enqueue_ok: bool = True) -> None:
        self.out_shape = out_shape
        self.enqueue_ok = enqueue_ok
        self.shapes: dict[str, tuple[int, ...]] = {}
        self.addresses: dict[str, int] = {}
        self.enqueues = 0

    def set_input_shape(self, name: str, shape: tuple[int, ...]) -> bool:
        self.shapes[name] = shape
        return True

    def set_tensor_address(self, name: str, address: int) -> bool:
        self.addresses[name] = address
        return True

    def get_tensor_shape(self, name: str) -> tuple[int, ...]:
        return self.out_shape

    def execute_async_v3(self, stream: int) -> bool:
        self.enqueues += 1
        return self.enqueue_ok


class _FakeCrossKV:
    """A TRTModule-shaped cross-K/V engine; calling it is the fallback path."""

    def __init__(self, context: _FakeContext, dtypes: dict[str, torch.dtype]) -> None:
        self.input_names = ["xa"]
        self.output_names = ["cross_kv"]
        self.context = context
        self.engine = dtypes
        self.calls = 0

    def __call__(self, xa: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return torch.full(self.context.out_shape, 3.0)


class _Engines:
    def __init__(self, cross_kv: _FakeCrossKV) -> None:
        self.cross_kv = cross_kv


class _StubCrossDecoder(TextDecoderTRTKVGraph):
    """Only the state compute_cross_kv touches, on the CPU."""

    def __init__(self, module: _FakeCrossKV, cross_shape: tuple[int, ...]) -> None:
        nn.Module.__init__(self)
        self.engines = _Engines(module)
        self._ready = True
        self._cross = torch.zeros(cross_shape)
        self._cross_in_place = None


@pytest.fixture
def _no_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve engine dtypes from the fake and stand in for the CUDA stream."""
    monkeypatch.setattr(
        "whisper_trt._decoder._engine_torch_dtype", lambda engine, name: engine[name]
    )

    class _Stream:
        cuda_stream = 0

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: _Stream())


_FP32 = {"xa": torch.float32, "cross_kv": torch.float32}


@pytest.mark.usefixtures("_no_device")
class TestCrossKVInPlace:
    """Cross K/V goes straight into the step graph's buffer, not via a copy."""

    def test_the_engine_writes_into_the_static_buffer(self) -> None:
        shape = (2, 1, 4, 3)
        module = _FakeCrossKV(_FakeContext(shape), _FP32)
        decoder = _StubCrossDecoder(module, shape)
        xa = torch.ones(1, 4, 3)
        out = decoder.compute_cross_kv(xa)
        assert out.data_ptr() == decoder._cross.data_ptr()
        assert module.context.addresses["cross_kv"] == decoder._cross.data_ptr()
        assert module.context.shapes["xa"] == (1, 4, 3)
        assert module.context.enqueues == 1
        assert module.calls == 0

    def test_a_dtype_mismatch_takes_the_module_path(self) -> None:
        """An FP16-output engine must not be pointed at an FP32 buffer."""
        shape = (2, 1, 4, 3)
        module = _FakeCrossKV(
            _FakeContext(shape), {"xa": torch.float32, "cross_kv": torch.float16}
        )
        decoder = _StubCrossDecoder(module, shape)
        out = decoder.compute_cross_kv(torch.ones(1, 4, 3))
        assert module.calls == 1
        assert module.context.enqueues == 0
        assert out.data_ptr() != decoder._cross.data_ptr()
        # Decided once: later utterances skip the check.
        assert decoder._cross_in_place is False

    def test_a_shape_mismatch_takes_the_module_path(self) -> None:
        module = _FakeCrossKV(_FakeContext((2, 1, 5, 3)), _FP32)
        decoder = _StubCrossDecoder(module, (2, 1, 4, 3))
        decoder.compute_cross_kv(torch.ones(1, 5, 3))
        assert module.calls == 1
        assert module.context.enqueues == 0

    def test_a_refused_enqueue_raises(self) -> None:
        shape = (2, 1, 4, 3)
        module = _FakeCrossKV(_FakeContext(shape, enqueue_ok=False), _FP32)
        decoder = _StubCrossDecoder(module, shape)
        with pytest.raises(RuntimeError, match="enqueue"):
            decoder.compute_cross_kv(torch.ones(1, 4, 3))


class _StubPrefillDecoder(TextDecoderTRTKVGraph):
    """CPU stand-in for the stepwise prefill.

    The body records the (token, position) each step sees and writes logits
    that peak at ``token + 1``, the way the real body leaves the argmax in
    ``_token`` and the position one further on.
    """

    def __init__(self, graph: object | None = None, vocab: int = 16) -> None:
        nn.Module.__init__(self)
        self.capacity = 8
        self._graph = graph
        self._capture_failed = graph is None
        self._ready = True
        self._host_pos = 0
        self._token = torch.zeros(1, 1, dtype=torch.int64)
        self._pos = torch.zeros(1, dtype=torch.int64)
        self._cross = torch.zeros(2, 1, 1, 3, 4)
        self._cache = torch.full((2, 1, 1, 8, 4), 9.0)
        self._logits = torch.zeros(1, 1, vocab, dtype=torch.float16)
        self.seen: list[tuple[int, int]] = []

    def _step_body(self) -> None:
        token, pos = int(self._token.item()), int(self._pos.item())
        self.seen.append((token, pos))
        self._cache[:, :, :, pos, :] = float(token)
        self._logits.zero_()
        self._logits[0, 0, token + 1] = 1.0
        self._token.fill_(token + 1)
        self._pos.add_(1)


class _BodyGraph:
    """A 'captured graph' whose replay runs the decoder's body."""

    def __init__(self) -> None:
        self.decoder: _StubPrefillDecoder | None = None
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1
        assert self.decoder is not None
        _StubPrefillDecoder._step_body(self.decoder)


class TestPrefillBySteps:
    """Priming the cache through the step engine instead of a prefill engine."""

    @pytest.mark.parametrize("captured", [True, False])
    def test_feeds_each_prompt_token_at_its_position(self, captured: bool) -> None:
        graph = _BodyGraph() if captured else None
        decoder = _StubPrefillDecoder(graph=graph)
        if graph is not None:
            graph.decoder = decoder
        decoder._pos.fill_(5)  # stale state from a previous utterance
        result = decoder.prefill_by_steps([3, 1, 4], torch.zeros(2, 1, 1, 3, 4))
        assert decoder.seen == [(3, 0), (1, 1), (4, 2)]
        if graph is not None:
            assert graph.replays == 3
        # Logits of the last prompt token, as float, shaped like prefill's row.
        assert result.logits.dtype == torch.float32
        assert result.logits.shape == (1, 1, 16)
        assert int(result.logits.argmax(dim=-1)[0, -1]) == 5
        # The next token is the one the step left on the device.
        assert result.next_token == 5
        assert result.self_kv.shape[3] == 3
        # Ready to step: position and host counter follow the prompt.
        assert decoder._host_pos == 3
        assert int(decoder._pos.item()) == 3

    def test_keeps_a_copy_of_the_sot_logits(self) -> None:
        decoder = _StubPrefillDecoder()
        result = decoder.prefill_by_steps([3, 1, 4], torch.zeros(2, 1, 1, 3, 4))
        # The stub's logits peak at token + 1: the first token (sot) was 3.
        first = result.sot_logits
        assert first.dtype == torch.float32
        assert first.shape == (1, 1, 16)
        assert int(first.argmax(dim=-1)[0, -1]) == 4
        # A copy, not a view the later steps overwrote.
        assert first.data_ptr() != decoder._logits.data_ptr()

    def test_clears_the_stale_cache_tail(self) -> None:
        decoder = _StubPrefillDecoder()
        decoder.prefill_by_steps([2], torch.zeros(2, 1, 1, 3, 4))
        assert torch.all(decoder._cache[:, :, :, 1:, :] == 0)

    def test_copies_cross_kv_into_the_static_buffer(self) -> None:
        decoder = _StubPrefillDecoder()
        cross = torch.ones(2, 1, 1, 3, 4)
        decoder.prefill_by_steps([2], cross)
        assert torch.equal(decoder._cross, cross)

    def test_an_empty_prompt_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="prompt token"):
            _StubPrefillDecoder().prefill_by_steps([], torch.zeros(2, 1, 1, 3, 4))


class TestPrime:
    """``prime`` hides whether a prefill engine or the step engine primes."""

    def test_without_a_prefill_engine_it_steps_through_the_prompt(self) -> None:
        decoder = _StubPrefillDecoder()
        decoder.engines = DecoderEngines(cross_kv=None, prefill=None, step=None)
        result = decoder.prime([3, 1, 4], torch.zeros(2, 1, 1, 3, 4))
        assert decoder.seen == [(3, 0), (1, 1), (4, 2)]
        assert result.next_token == 5
        assert decoder._host_pos == 3

    def test_with_a_prefill_engine_it_prefills_then_begins(self, monkeypatch) -> None:
        decoder = _StubPrefillDecoder()
        decoder.engines = DecoderEngines(cross_kv=None, prefill=object(), step=None)
        primed = PrefillResult(7, torch.zeros(1), torch.zeros(1), torch.ones(1))
        calls: list[tuple] = []
        monkeypatch.setattr(
            decoder,
            "prefill",
            lambda ids, cross: calls.append(("prefill", ids)) or primed,
        )
        monkeypatch.setattr(
            decoder,
            "begin",
            lambda cross, kv, n, tok: calls.append(
                ("begin", kv is primed.self_kv, n, tok)
            ),
        )
        assert decoder.prime([3, 1], torch.zeros(1)) is primed
        assert calls == [("prefill", [3, 1]), ("begin", True, 2, 7)]
        assert decoder.seen == []


class TestPrefillEngineLoading:
    """The graph decoder loads the prefill engine unless told to skip it."""

    @pytest.fixture(autouse=True)
    def _restore_flag(self):
        flag = WhisperTRTBuilder.load_prefill_engine
        yield
        WhisperTRTBuilder.load_prefill_engine = flag

    def _load(self, monkeypatch: pytest.MonkeyPatch, mode: str) -> tuple[Any, list]:
        import whisper_trt.model as model_mod

        loaded: list[str] = []

        def fake_load(checkpoint, key, name, device_memory):
            loaded.append(key)
            return object()

        monkeypatch.setattr(model_mod, "_load_engine_module", fake_load)
        monkeypatch.setattr(model_mod.TextDecoderTRTKVGraph, "__init__", _capture_init)
        decoder = WhisperTRTBuilder._load_text_decoder(
            cast(Any, SimpleNamespace(meta={"decoder_mode": mode})), cast(Any, None)
        )
        return decoder, loaded

    def test_flag_defaults_to_loading_it(self) -> None:
        assert WhisperTRTBuilder.__dict__["load_prefill_engine"] is True

    def test_graph_mode_skips_it_when_told(self, monkeypatch) -> None:
        WhisperTRTBuilder.load_prefill_engine = False
        decoder, loaded = self._load(monkeypatch, "kv_graph")
        assert "prefill" not in loaded
        assert decoder.engines.prefill is None

    def test_graph_mode_loads_it_when_enabled(self, monkeypatch) -> None:
        WhisperTRTBuilder.load_prefill_engine = True
        decoder, loaded = self._load(monkeypatch, "kv_graph")
        assert "prefill" in loaded
        assert decoder.engines.prefill is not None

    def test_an_old_dynamic_kv_checkpoint_is_refused(self, monkeypatch) -> None:
        """Its step engine has a dynamic cache no runtime decoder reads now."""
        with pytest.raises(RuntimeError, match="no longer supported"):
            self._load(monkeypatch, "kv")

    @pytest.mark.parametrize("graphs", [True, False])
    def test_cuda_graphs_reaches_the_decoder(self, monkeypatch, graphs) -> None:
        WhisperTRTBuilder.cuda_graphs = graphs
        decoder, loaded = self._load(monkeypatch, "kv_graph")
        assert decoder.use_graph is graphs
        assert "decoder_step_graph" in loaded


def _capture_init(self, engines, *args, use_graph: bool = True) -> None:
    nn.Module.__init__(self)
    self.engines = engines
    self.use_graph = use_graph
