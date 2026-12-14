"""The fused prefill module matches whisper's own decoder (CPU, no TRT build).

``FusedPrefillDecoder`` is what the prefill engine is exported from, so its
torch forward pins the engine's math: the first token, the last-row logits,
the sot-row logits the no-speech gate reads, and the prompt cache.
"""

from typing import Any, ClassVar

import pytest
import torch

pytest.importorskip("whisper")

from whisper.model import TextDecoder

from whisper_trt._decoder import (
    CrossKVProjector,
    FusedPrefillDecoder,
    PrefillResult,
    _run_prefill,
)

N_VOCAB, N_CTX, N_STATE, N_HEAD, N_LAYER, N_AUDIO = 50, 16, 32, 4, 2, 10


@pytest.fixture(name="decoder")
def _decoder() -> TextDecoder:
    torch.manual_seed(0)
    dec = TextDecoder(N_VOCAB, N_CTX, N_STATE, N_HEAD, N_LAYER).eval()
    with torch.no_grad():
        dec.positional_embedding.normal_(std=0.1)
    return dec


def _inputs(prompt: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(1)
    xa = torch.randn(1, N_AUDIO, N_STATE)
    return torch.tensor([prompt], dtype=torch.long), xa


@pytest.mark.parametrize("prompt", [[3], [3, 7], [3, 7, 9, 11, 2]])
def test_matches_whisper_decoder(decoder: TextDecoder, prompt: list[int]) -> None:
    tokens, xa = _inputs(prompt)
    fused = FusedPrefillDecoder(decoder, N_HEAD, N_CTX).eval()
    cross_kv = CrossKVProjector(decoder.blocks)(xa)

    next_token, self_kv, last, sot = fused(tokens, cross_kv)
    with torch.no_grad():
        ref = decoder(tokens, xa)  # [1, L, V]

    torch.testing.assert_close(last, ref[:, -1:, :], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(sot, ref[:, :1, :], atol=1e-4, rtol=1e-4)
    assert next_token.dtype == torch.long
    assert next_token.shape == (1, 1)
    assert int(next_token) == int(ref[0, -1].argmax())
    assert self_kv.shape == (2, N_LAYER, 1, len(prompt), N_STATE)


def test_sot_row_equals_a_sot_only_prefill(decoder: TextDecoder) -> None:
    # Causal masking: row 0 of the full prompt is the prefill of sot alone.
    fused = FusedPrefillDecoder(decoder, N_HEAD, N_CTX).eval()
    _, xa = _inputs([3])
    cross_kv = CrossKVProjector(decoder.blocks)(xa)
    full = fused(torch.tensor([[3, 7, 9]]), cross_kv)
    alone = fused(torch.tensor([[3]]), cross_kv)
    torch.testing.assert_close(full[3], alone[2], atol=1e-5, rtol=1e-5)


def test_run_prefill_wraps_the_module(decoder: TextDecoder) -> None:
    fused = FusedPrefillDecoder(decoder, N_HEAD, N_CTX).eval()
    _, xa = _inputs([3])
    cross_kv = CrossKVProjector(decoder.blocks)(xa)
    result = _run_prefill(fused, [3, 7], cross_kv)
    assert isinstance(result, PrefillResult)
    assert result.next_token == int(result.logits[0, -1].argmax())
    assert result.logits.dtype == torch.float32
    assert result.sot_logits.dtype == torch.float32


class _OldEngine:
    input_names: ClassVar[list[str]] = ["x", "cross_kv", "mask"]

    def __call__(self, *args: Any) -> Any:  # pragma: no cover - never reached
        raise AssertionError("old engine must not be called")


def test_stale_prefill_engine_asks_for_a_rebuild() -> None:
    with pytest.raises(RuntimeError, match="rebuilt"):
        _run_prefill(_OldEngine(), [3], torch.zeros(1))


def test_empty_prompt_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one"):
        _run_prefill(_OldEngine(), [], torch.zeros(1))
