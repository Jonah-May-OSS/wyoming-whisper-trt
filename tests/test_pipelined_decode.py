"""Pipelined token readback and greedy stopping on the NumPy/CUDA runtime.

The fake CUDA copy operates on host allocations so the runtime's issue,
collect, and event-slot logic runs without a GPU.
"""

from collections import deque
from collections.abc import Sequence
from ctypes import memmove

import numpy as np
import pytest

from whisper_trt import runtime
from whisper_trt.inference import WhisperTRT
from whisper_trt.runtime import (
    DeviceBuffer,
    Event,
    GraphDecoder,
    PinnedArray,
    PrefillResult,
    Stream,
)
from whisper_trt.text import Tokenizer

EOT, SOT, LANG = 50, 51, 52


class _Tokenizer(Tokenizer):
    def __init__(self) -> None:
        self.special_tokens = {"<|startoftranscript|>": SOT}
        self.eot = EOT

    def decode(self, token_ids: list[int], **kwargs: object) -> str:
        return " ".join(str(token) for token in token_ids)


class _HostBuffer(DeviceBuffer):
    def __init__(self) -> None:
        self.array = np.zeros((1, 1), dtype=np.int64)
        self.shape = self.array.shape
        self.dtype = self.array.dtype
        self.nbytes = self.array.nbytes
        self.ptr = self.array.ctypes.data

    def upload(self, array: np.ndarray, stream: Stream) -> None:
        self.array[:] = array

    def zero(self, stream: Stream) -> None:
        self.array.fill(0)


class _HostSlot(PinnedArray):
    def __init__(self) -> None:
        self.array = np.zeros(1, dtype=np.int64)
        self.ptr = self.array.ctypes.data


class _ScriptedDecoder(GraphDecoder):
    """Runs the real readback queue with scripted step outputs."""

    def __init__(self, first: int, script: Sequence[int], capacity: int = 64) -> None:
        self.capacity = capacity
        self.stream = Stream.__new__(Stream)
        self.stream.handle = 1
        self._host_pos = 0
        self._pending = deque()
        self._readback_next = 0
        self._readback = [(_HostSlot(), Event()), (_HostSlot(), Event())]
        self._scripted_token = _HostBuffer()
        self._token = self._scripted_token
        self._cache = _HostBuffer()
        self.first = first
        self.script = script
        self.steps_run = 0

    def _run_step(self, position: int) -> None:
        self._scripted_token.array.fill(self.script[self.steps_run])
        self.steps_run += 1

    def _bind_step(self) -> None:
        pass

    def _ensure_graph(self) -> None:
        pass

    def _scatter(self, position: int, src: int, *, src_len: int, length: int) -> None:
        pass

    def compute_cross_kv(self, features: DeviceBuffer) -> DeviceBuffer:
        return features

    def prime(self, prompt_ids: Sequence[int]) -> PrefillResult:
        self.begin_from(0, len(prompt_ids), self.first)
        logits = np.zeros((1, 1, 64), dtype=np.float32)
        logits[0, 0, self.first] = 10.0
        return PrefillResult(self.first, logits, logits)


class _Model(WhisperTRT):
    def __init__(self, decoder: GraphDecoder, max_len: int) -> None:
        self.decoder = decoder
        self.dims = {"n_text_ctx": max_len - 1}
        self.tokenizer = _Tokenizer()

    def _prepare_prompt_tokens(
        self, max_len: int, initial_prompt: str | None
    ) -> list[int]:
        return [SOT, LANG]

    def _encode(self, samples: np.ndarray) -> DeviceBuffer:
        return _HostBuffer()


@pytest.fixture(autouse=True)
def fake_cuda_readback(monkeypatch: pytest.MonkeyPatch) -> None:
    def copy(dst: int, src: int, size: int, kind: object, stream: int) -> tuple[object]:
        memmove(dst, src, size)
        return (runtime._SUCCESS,)

    monkeypatch.setattr(runtime.cudart, "cudaMemcpyAsync", copy)
    monkeypatch.setattr(
        runtime.cudart, "cudaEventCreateWithFlags", lambda flags: (runtime._SUCCESS, 1)
    )
    monkeypatch.setattr(
        runtime.cudart, "cudaEventRecord", lambda event, stream: (runtime._SUCCESS,)
    )
    monkeypatch.setattr(
        runtime.cudart, "cudaEventSynchronize", lambda event: (runtime._SUCCESS,)
    )


def _run(
    first: int,
    script: Sequence[int],
    max_len: int = 32,
    capacity: int = 64,
    *,
    stream: bool = False,
) -> tuple[str, list[str], _ScriptedDecoder]:
    decoder = _ScriptedDecoder(first, script, capacity)
    text, chunks = _Model(decoder, max_len)._decode(
        np.zeros(1),
        language="en",
        stream=stream,
        initial_prompt=None,
        no_speech_threshold=None,
    )
    return text, chunks, decoder


class TestIssueCollect:
    def test_tokens_come_back_in_issue_order(self) -> None:
        decoder = _ScriptedDecoder(10, [11, 12, 13])
        decoder.issue()
        decoder.issue()
        assert decoder.pending() == 2
        assert decoder.collect() == 11
        decoder.issue()
        assert decoder.collect() == 12
        assert decoder.collect() == 13
        assert decoder.pending() == 0

    def test_a_third_step_in_flight_is_refused(self) -> None:
        """Only two readback slots: a third would overwrite an unread token."""
        decoder = _ScriptedDecoder(10, [11, 12, 13])
        decoder.issue()
        decoder.issue()
        with pytest.raises(RuntimeError, match="third"):
            decoder.issue()

    def test_collect_without_issue_is_an_error(self) -> None:
        with pytest.raises(RuntimeError, match="no step in flight"):
            _ScriptedDecoder(10, []).collect()

    def test_step_refuses_to_run_behind_pending_steps(self) -> None:
        """step() would otherwise return the older pending token."""
        decoder = _ScriptedDecoder(10, [11, 12])
        decoder.issue()
        with pytest.raises(RuntimeError, match="in flight"):
            decoder.step()

    def test_step_is_issue_then_collect(self) -> None:
        decoder = _ScriptedDecoder(10, [11, 12])
        assert decoder.step() == 11
        assert decoder.step() == 12
        assert decoder._host_pos == 2

    def test_a_new_utterance_drops_stale_steps(self) -> None:
        decoder = _ScriptedDecoder(10, [11, 12, 13])
        decoder.issue()
        decoder.issue()
        decoder.prime([SOT, LANG])
        assert decoder.pending() == 0
        decoder.issue()
        assert decoder.collect() == 13


class TestPipelinedLoop:
    def test_stops_at_eot_with_the_same_tokens(self) -> None:
        text, _, decoder = _run(20, [21, 22, EOT, 40, 41])
        assert text == "20 21 22"
        # One step past eot was queued and thrown away, no more.
        assert decoder.steps_run == 4

    def test_first_token_eot_runs_no_step(self) -> None:
        text, _, decoder = _run(EOT, [40, 41])
        assert text == ""
        assert decoder.steps_run == 0

    def test_max_len_is_never_overrun(self) -> None:
        """No step is issued for a position past max_len."""
        text, _, decoder = _run(20, [21, 22, 23, 24, 25, 26], max_len=6)
        assert text == "20 21 22 23"
        assert decoder.steps_run == 3

    def test_capacity_stops_decode_like_before(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Prompt fills 2 of 4 cache slots, so two steps fit.
        text, _, decoder = _run(20, [21, 22, 23, 24], capacity=4)
        assert text == "20 21 22"
        assert decoder.steps_run == 2
        assert "capacity" in caplog.text

    def test_streaming_chunks_match_each_kept_token(self) -> None:
        _, chunks, _ = _run(20, [21, EOT, 40], stream=True)
        assert chunks == ["20", "20 21", "20 21"]
