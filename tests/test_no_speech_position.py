"""The no-speech check reads ``<|nospeech|>`` at the sot position.

Upstream Whisper takes the probability from the logits *at*
``<|startoftranscript|>``. Read at the last prompt token instead it sits near
1e-4 even on pure silence, so the gate never fired and base.en returned
"www.mooji.org" for every empty window. These tests pin which logits each
decode path hands to the gate, using stub decoders (no GPU needed).
"""

from typing import Any

import pytest
import torch

pytest.importorskip("tensorrt")  # model.py needs TRT to import

from torch import nn

from whisper_trt._decoder import DecodeRequest, PrefillResult
from whisper_trt.model import WhisperTRT

SOT, NO_SPEECH, EOT, LANG = 5, 2, 1, 6
VOCAB = 8


class _Tok:
    sot = SOT
    no_speech = NO_SPEECH
    eot = EOT

    @staticmethod
    def decode(ids: list[int]) -> str:
        return " ".join(str(i) for i in ids)


def _logits(peak: int) -> torch.Tensor:
    out = torch.zeros(1, 1, VOCAB)
    out[0, 0, peak] = 10.0
    return out


SILENT = _logits(NO_SPEECH)  # softmax ~1.0 on <|nospeech|>
SPEECH = _logits(EOT)  # ~0 on <|nospeech|>; greedy picks eot


def _request(threshold: float | None) -> DecodeRequest:
    out = torch.zeros(1, 8, dtype=torch.long)
    out[0, 0], out[0, 1] = SOT, LANG
    return DecodeRequest(
        out_tokens=out,
        cur_len=2,
        prompt_len=2,
        max_len=8,
        audio_features=torch.zeros(1),
        stream=False,
        no_speech_threshold=threshold,
    )


def _model(decoder: Any) -> WhisperTRT:
    model = WhisperTRT.__new__(WhisperTRT)
    nn.Module.__init__(model)
    model.decoder = decoder
    return model


class _FakeKV:
    """Prefill returns ``sot_logits`` at row 0 and ``last`` at the end."""

    def __init__(self, sot_logits: torch.Tensor, last: torch.Tensor) -> None:
        self.sot_logits, self.last = sot_logits, last
        self.prefills: list[list[int]] = []
        self.steps = 0

    def compute_cross_kv(self, xa: torch.Tensor) -> torch.Tensor:
        return torch.zeros(1)

    def prefill(self, ids: list[int], cross_kv: torch.Tensor) -> PrefillResult:
        self.prefills.append(list(ids))
        next_token = int(self.last.argmax(dim=-1)[0, -1].item())
        return PrefillResult(next_token, self.last, self.sot_logits, torch.zeros(1))

    def step(
        self, token: int, pos: int, self_kv: torch.Tensor, cross_kv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.steps += 1
        return SPEECH, self_kv  # greedy picks eot, so decoding ends here


class TestDynamicKV:
    def test_silence_at_sot_is_suppressed_even_if_last_position_disagrees(
        self,
    ) -> None:
        decoder = _FakeKV(sot_logits=SILENT, last=SPEECH)
        text, _, _ = _model(decoder)._decode_sequence_kv(_Tok(), _request(0.6))
        assert text == ""
        # One pass over the whole prompt; the gate reads its sot row.
        assert decoder.prefills == [[SOT, LANG]]

    def test_last_position_no_speech_does_not_gate(self) -> None:
        # Silence read at the last position must not gate.
        decoder = _FakeKV(sot_logits=SPEECH, last=SILENT)
        _model(decoder)._decode_sequence_kv(_Tok(), _request(0.6))
        assert decoder.prefills == [[SOT, LANG]]
        assert decoder.steps == 1  # decoding went on past the prefill

    def test_disabled_check_costs_no_extra_prefill(self) -> None:
        decoder = _FakeKV(sot_logits=SILENT, last=SPEECH)
        _model(decoder)._decode_sequence_kv(_Tok(), _request(None))
        assert decoder.prefills == [[SOT, LANG]]


class _FakeGraph(_FakeKV):
    """CUDA-graph decoder, with or without a prefill engine."""

    def __init__(
        self, sot_logits: torch.Tensor, last: torch.Tensor, prefill_engine: bool
    ) -> None:
        super().__init__(sot_logits, last)
        self.engines = type("E", (), {"prefill": object() if prefill_engine else None})
        self.first_logits: torch.Tensor | None = None
        self.began = False

    def prefill_by_steps(self, ids: list[int], cross_kv: torch.Tensor) -> Any:
        self.prefills.append(list(ids))
        self.first_logits = self.sot_logits
        return self.last

    def begin(self, *args: Any) -> None:
        self.began = True


class TestGraph:
    @pytest.mark.parametrize("prefill_engine", [True, False])
    def test_silence_at_sot_is_suppressed(self, prefill_engine: bool) -> None:
        decoder = _FakeGraph(SILENT, SPEECH, prefill_engine)
        text, _, _ = _model(decoder)._decode_sequence_kv_graph(_Tok(), _request(0.6))
        assert text == ""
        assert not decoder.began
        assert decoder.prefills == [[SOT, LANG]]

    def test_speech_at_sot_prefills_the_whole_prompt_once(self) -> None:
        decoder = _FakeGraph(SPEECH, SPEECH, prefill_engine=True)
        _model(decoder)._decode_sequence_kv_graph(_Tok(), _request(0.6))
        assert decoder.prefills == [[SOT, LANG]]
        assert decoder.began

    def test_disabled_check_costs_no_extra_prefill(self) -> None:
        decoder = _FakeGraph(SILENT, SPEECH, prefill_engine=True)
        _model(decoder)._decode_sequence_kv_graph(_Tok(), _request(None))
        assert decoder.prefills == [[SOT, LANG]]


class _FakeSimple:
    """Single-engine decoder: final-position logits of the given prefix."""

    def __init__(self, sot_logits: torch.Tensor, last: torch.Tensor) -> None:
        self.sot_logits, self.last = sot_logits, last
        self.lengths: list[int] = []

    def __call__(self, tokens: torch.Tensor, xa: torch.Tensor) -> torch.Tensor:
        self.lengths.append(tokens.shape[1])
        return self.sot_logits if tokens.shape[1] == 1 else self.last


class TestSimple:
    def test_silence_at_sot_is_suppressed(self) -> None:
        decoder = _FakeSimple(sot_logits=SILENT, last=SPEECH)
        text, _, _ = _model(decoder)._decode_sequence_simple(_Tok(), _request(0.6))
        assert text == ""
        assert decoder.lengths == [1]

    def test_speech_at_sot_decodes(self) -> None:
        decoder = _FakeSimple(sot_logits=SPEECH, last=SPEECH)
        _model(decoder)._decode_sequence_simple(_Tok(), _request(0.6))
        assert decoder.lengths == [1, 2]

    def test_disabled_check_costs_no_extra_pass(self) -> None:
        decoder = _FakeSimple(sot_logits=SILENT, last=SPEECH)
        _model(decoder)._decode_sequence_simple(_Tok(), _request(None))
        assert decoder.lengths == [2]


class TestGate:
    def test_missing_logits_or_token_disable_it(self) -> None:
        class _NoToken:
            pass

        assert WhisperTRT._is_no_speech(_Tok(), None, 0.6) is False
        assert WhisperTRT._is_no_speech(_NoToken(), SILENT, 0.6) is False  # ty: ignore[invalid-argument-type]
        assert WhisperTRT._no_speech_enabled(_Tok(), 0.6) is True
        assert WhisperTRT._no_speech_enabled(_Tok(), None) is False
