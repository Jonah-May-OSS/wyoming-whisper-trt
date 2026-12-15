"""The no-speech check reads ``<|nospeech|>`` at the sot position.

Upstream Whisper takes the probability from the logits *at*
``<|startoftranscript|>``. Read at the last prompt token instead it sits near
1e-4 even on pure silence, so the gate never fired and base.en returned
"www.mooji.org" for every empty window. These tests pin which logits inference
hands to the gate, using a stub decoder (no GPU needed).
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pytest

from whisper_trt.inference import WhisperTRT
from whisper_trt.text import Tokenizer, get_tokenizer

_TOKENIZER = get_tokenizer(multilingual=True, language="en", task="transcribe")
_PROMPT = [*_TOKENIZER.sot_sequence, _TOKENIZER.no_timestamps]
(_WORD,) = _TOKENIZER.encoding.encode("A")


def _logits(peak: int) -> np.ndarray:
    out = np.zeros((1, 1, _TOKENIZER.encoding.n_vocab), dtype=np.float32)
    out[0, 0, peak] = 20.0
    return out


_SILENT = _logits(_TOKENIZER.no_speech)
_SPEECH = _logits(_TOKENIZER.eot)
_FIRST_WORD = _logits(_WORD)


@dataclass
class _Primed:
    next_token: int
    logits: np.ndarray
    sot_logits: np.ndarray


class _FakeGraph:
    """Prefill exposes separate logits at the SOT and final prompt positions."""

    def __init__(self, sot_logits: np.ndarray, last: np.ndarray) -> None:
        self.sot_logits, self.last = sot_logits, last
        self.prompts: list[list[int]] = []
        self.issued = 0
        self.in_flight = 0

    def compute_cross_kv(self, features: object) -> None:
        pass

    def prime(self, ids: list[int]) -> _Primed:
        self.prompts.append(list(ids))
        return _Primed(int(self.last.argmax()), self.last, self.sot_logits)

    def pending(self) -> int:
        return self.in_flight

    def can_step(self) -> bool:
        return True

    def issue(self) -> None:
        self.issued += 1
        self.in_flight += 1

    def collect(self) -> int:
        self.in_flight -= 1
        return _TOKENIZER.eot


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> WhisperTRT:
    model = WhisperTRT.__new__(WhisperTRT)
    model.dims = {"n_text_ctx": 7}
    model.tokenizer = _TOKENIZER
    monkeypatch.setattr(model, "_encode", lambda samples: None)
    return model


def _decode(
    model: WhisperTRT,
    decoder: _FakeGraph,
    threshold: float | None,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    monkeypatch.setattr(model, "decoder", decoder, raising=False)
    text, _ = model._decode(np.zeros(1), "en", False, None, threshold)
    return text


class TestGraph:
    def test_silence_at_sot_is_suppressed(
        self, model: WhisperTRT, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        decoder = _FakeGraph(_SILENT, _FIRST_WORD)
        assert _decode(model, decoder, 0.6, monkeypatch) == ""
        assert decoder.issued == 0
        assert decoder.prompts == [_PROMPT]

    def test_disabled_gate_decodes_silence(
        self, model: WhisperTRT, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        decoder = _FakeGraph(_SILENT, _FIRST_WORD)
        assert _decode(model, decoder, None, monkeypatch) == "A"
        assert decoder.issued > 0

    def test_speech_at_sot_decodes(
        self, model: WhisperTRT, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        decoder = _FakeGraph(_SPEECH, _FIRST_WORD)
        assert _decode(model, decoder, 0.6, monkeypatch) == "A"
        assert decoder.issued > 0

    def test_speech_at_sot_prefills_the_whole_prompt_once(
        self, model: WhisperTRT, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        decoder = _FakeGraph(_SPEECH, _SPEECH)
        _decode(model, decoder, 0.6, monkeypatch)
        assert decoder.prompts == [_PROMPT]

    def test_disabled_check_costs_no_extra_prefill(
        self, model: WhisperTRT, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        decoder = _FakeGraph(_SILENT, _SPEECH)
        _decode(model, decoder, None, monkeypatch)
        assert decoder.prompts == [_PROMPT]


class TestGate:
    def test_missing_logits_or_token_disable_it(self) -> None:
        class _NoSpeechTokenizer(Tokenizer):
            @cached_property
            def no_speech(self) -> int:
                raise AttributeError("no_speech")

        no_speech_tokenizer = _NoSpeechTokenizer(
            _TOKENIZER.encoding, _TOKENIZER.num_languages
        )
        assert WhisperTRT._is_no_speech(_TOKENIZER, None, 0.6) is False
        assert WhisperTRT._is_no_speech(no_speech_tokenizer, _SILENT, 0.6) is False
        assert WhisperTRT._no_speech_enabled(_TOKENIZER, 0.6) is True
        assert WhisperTRT._no_speech_enabled(_TOKENIZER, None) is False
