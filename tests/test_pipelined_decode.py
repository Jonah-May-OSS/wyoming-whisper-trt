"""Pipelined token readback in the CUDA-graph decoder.

No GPU: the step body is replaced by a script that writes the next token into
the device-token buffer (a CPU tensor here), so issue()/collect() and the
greedy loop run for real while the arithmetic is faked. What matters is that
the loop keeps exactly the synchronous loop's tokens and stopping points even
though it queues one step ahead.
"""

from typing import Any, cast

import pytest
import torch
from torch import nn

from whisper_trt._decoder import PrefillResult, TextDecoderTRTKVGraph
from whisper_trt.model import DecodeRequest, WhisperTRT

# Real vocabularies put every marker at or above eot; _decode_tokens relies on it.
EOT, SOT, LANG = 50, 51, 52
VOCAB = 64


class _Tok:
    sot = SOT
    eot = EOT
    no_speech = 53

    @staticmethod
    def decode(ids: list[int]) -> str:
        return " ".join(str(i) for i in ids)


class _ScriptedDecoder(TextDecoderTRTKVGraph):
    """Graph decoder whose step writes the next scripted token on 'device'."""

    def __init__(self, first: int, script: list[int], capacity: int = 64) -> None:
        nn.Module.__init__(self)
        self.capacity = capacity
        self._graph = None
        self._ready = True
        self._host_pos = 0
        self._token = torch.zeros(1, 1, dtype=torch.int64)
        self.engines = type("E", (), {"prefill": None})
        self.first = first
        self.script = list(script)
        self.steps_run = 0

    def _step_body(self) -> None:
        self._token.fill_(self.script[self.steps_run])
        self.steps_run += 1

    def compute_cross_kv(self, xa: torch.Tensor) -> torch.Tensor:
        return torch.zeros(1)

    def prefill_by_steps(self, prompt_ids: list[int], cross_kv: torch.Tensor) -> Any:
        self._host_pos = len(prompt_ids)
        self._reset_pending()
        self._token.fill_(self.first)
        logits = torch.zeros(1, 1, VOCAB)
        logits[0, 0, self.first] = 10.0
        return PrefillResult(self.first, logits, logits, torch.zeros(1))


def _model(decoder: Any) -> WhisperTRT:
    model = WhisperTRT.__new__(WhisperTRT)
    nn.Module.__init__(model)
    model.decoder = decoder
    return model


def _request(max_len: int, stream: bool = False) -> DecodeRequest:
    out = torch.zeros(1, max_len, dtype=torch.long)
    out[0, 0], out[0, 1] = SOT, LANG
    return DecodeRequest(
        out_tokens=out,
        cur_len=2,
        prompt_len=2,
        max_len=max_len,
        audio_features=torch.zeros(1),
        stream=stream,
        no_speech_threshold=None,
    )


def _run(
    first: int, script: list[int], max_len: int = 32, capacity: int = 64, **kw: Any
) -> tuple[str, list[str], _ScriptedDecoder]:
    decoder = _ScriptedDecoder(first, script, capacity)
    text, chunks, _ = _model(decoder)._decode_sequence_kv_graph(
        cast(Any, _Tok()), _request(max_len, **kw)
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
        decoder.prefill_by_steps([SOT, LANG], torch.zeros(1))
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
