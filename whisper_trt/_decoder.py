# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Whisper decoder modules exported to TensorRT by the engine builder."""

from typing import Any, cast

import torch
from torch import nn
from whisper.model import Tensor


def _split_heads(x: Tensor, n_head: int) -> Tensor:
    """Reshape [batch, seq, n_state] into [batch, n_head, seq, head_dim]."""
    batch, seq, n_state = x.shape
    return x.view(batch, seq, n_head, n_state // n_head).permute(0, 2, 1, 3)


def _attention(
    q: Tensor, k: Tensor, v: Tensor, n_head: int, mask: Tensor | None = None
) -> Tensor:
    """Scaled-dot-product attention returning [batch, seq, n_state].

    ``mask`` (additive, ``[n_q, n_k]``) is applied to the scores before
    softmax for the multi-token causal prefill pass. Single-token decode
    steps pass ``mask=None`` — the lone query attends to every cached key,
    causal by construction. Uses the symmetric ``scale ** 0.25`` split for
    parity with whisper's manual-attention path.
    """
    head_dim = q.shape[-1] // n_head
    scale = head_dim**-0.25
    qh = _split_heads(q, n_head) * scale
    kh = _split_heads(k, n_head) * scale
    vh = _split_heads(v, n_head)
    scores = qh @ kh.transpose(-1, -2)
    if mask is not None:
        scores = scores + mask
    weights = torch.softmax(scores, dim=-1)
    out = (weights @ vh).permute(0, 2, 1, 3)
    return out.flatten(start_dim=2)


class CrossKVProjector(nn.Module):
    """Project encoder features into cross-attention K/V once.

    Cross-attention keys/values depend only on the (fixed) encoder output, so
    computing them a single time per utterance avoids re-projecting all
    ~1500 audio frames on every decode step. K and V are stacked along a
    leading axis (``[2, n_layers, 1, n_audio_ctx, n_state]``) so the engine
    has a single output.
    """

    def __init__(self, blocks: Any) -> None:
        super().__init__()
        self.blocks = blocks

    @torch.no_grad()
    def forward(self, xa: Tensor) -> Tensor:
        """Return stacked cross K/V, ``[2, n_layers, 1, n_audio_ctx, n_state]``."""
        keys: list[Tensor] = []
        values: list[Tensor] = []
        for block in cast(list[Any], self.blocks):
            keys.append(block.cross_attn.key(xa))
            values.append(block.cross_attn.value(xa))
        return torch.stack([torch.stack(keys, 0), torch.stack(values, 0)], 0)

    def summary(self) -> str:
        """Return a short human-readable component summary."""
        return "Cross-attention K/V projector"


class GraphCachedDecoderStep(nn.Module):
    """Single decode step over a FIXED-CAPACITY self-attention cache.

    A standard cached step (new token's K/V concatenated onto the running
    cache), restructured so that every tensor entering and leaving the engine
    has a shape that never changes:

    * the cache arrives at its full capacity ``C`` (not ``past``), with the
      unwritten tail masked out rather than absent, and
    * only the new token's K/V leaves the engine (``[2, L, 1, 1, S]``), instead
      of the whole grown cache. The caller scatters that slice into its own
      cache buffer.

    Constant shapes are the entire point: a CUDA graph bakes in both shapes and
    addresses, so the growing ``[2, L, 1, past, S]`` cache of the dynamic
    decoder forces a re-capture per token, which costs more than it saves.
    With this form one capture replays for every token of every utterance.

    ``mask`` is additive over ``C + 1`` keys -- the ``C`` cache slots plus the
    new token appended at the end -- so the caller controls which slots are
    live without changing any shape.
    """

    def __init__(self, blocks: Any, n_head: int) -> None:
        super().__init__()
        self.blocks = blocks
        self.n_head = n_head

    def _block_step(
        self, block: Any, x: Tensor, self_kv_i: Tensor, cross_kv_i: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run one residual block, returning the hidden state and new K/V."""
        attended = block.attn_ln(x)
        k_new = block.attn.key(attended)
        v_new = block.attn.value(attended)
        q = block.attn.query(attended)
        # The new entry is appended rather than scattered in: TensorRT cannot
        # alias an input to an output, so the cache is read-only here and the
        # caller writes k_new/v_new into it after the engine returns.
        k = torch.cat([self_kv_i[0], k_new], dim=1)
        v = torch.cat([self_kv_i[1], v_new], dim=1)
        x = x + block.attn.out(_attention(q, k, v, self.n_head, mask))

        qc = block.cross_attn.query(block.cross_attn_ln(x))
        x = x + block.cross_attn.out(
            _attention(qc, cross_kv_i[0], cross_kv_i[1], self.n_head)
        )

        x = x + block.mlp(block.mlp_ln(x))
        return x, k_new, v_new

    @torch.no_grad()
    def forward(
        self, x: Tensor, self_kv: Tensor, cross_kv: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Advance one token against a fixed-capacity cache.

        Args:
            x: New token hidden state, ``[1, 1, n_state]``.
            self_kv: Full-capacity cache, ``[2, n_layers, 1, C, n_state]``.
            cross_kv: Precomputed cross K/V, ``[2, n_layers, 1, n_audio_ctx, n_state]``.
            mask: Additive mask over ``[1, C + 1]`` keys; 0 for live slots and
                the new token, ``-inf`` for slots not yet written.

        Returns:
            The final hidden state ``[1, 1, n_state]`` and only this token's
            new K/V, ``[2, n_layers, 1, 1, n_state]``.
        """
        new_k: list[Tensor] = []
        new_v: list[Tensor] = []
        for i, block in enumerate(cast(list[Any], self.blocks)):
            x, k, v = self._block_step(block, x, self_kv[:, i], cross_kv[:, i], mask)
            new_k.append(k)
            new_v.append(v)
        return x, torch.stack([torch.stack(new_k, 0), torch.stack(new_v, 0)], 0)

    def summary(self) -> str:
        """Return a short human-readable component summary."""
        return "Fixed-capacity cached decoder step (CUDA-graph friendly)"


class FusedGraphDecoderStep(nn.Module):
    """Token id in, next token id out: one whole decode step as one engine.

    Wraps :class:`GraphCachedDecoderStep` with everything the graph decoder
    used to run in torch around the engine: the token and positional
    embeddings, the additive mask for the current position, the final layer
    norm, the tied-weight output projection and the argmax. In the replayed
    CUDA graph those were about a dozen separate kernels per token; inside the
    engine TensorRT fuses them with the blocks.

    The mask is derived from ``pos`` here rather than looked up from a
    ``C x (C + 1)`` table: cache slots ``0..pos-1`` and the appended new token
    (slot ``C``) are live, everything else is ``-inf``. The new token is always
    live, so no row is all ``-inf`` and the softmax never sees NaN, even with
    the dummy position used for export.

    The K/V scatter into the cache stays outside: TensorRT cannot alias an
    input to an output, so writing the slot in-engine would mean returning the
    whole cache every step.
    """

    def __init__(self, decoder: Any, n_head: int, capacity: int) -> None:
        super().__init__()
        self.step = GraphCachedDecoderStep(decoder.blocks, n_head)
        self.token_embedding = decoder.token_embedding
        self.positional_embedding = decoder.positional_embedding
        self.ln = decoder.ln
        # A constant in the exported graph: slot indices for the C cache slots
        # plus the new token at index C.
        self.slots: Tensor
        self.register_buffer(
            "slots", torch.arange(capacity + 1, dtype=torch.long), persistent=False
        )
        self.capacity = capacity

    @torch.no_grad()
    def forward(
        self, token: Tensor, pos: Tensor, self_kv: Tensor, cross_kv: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Advance one token.

        Args:
            token: Current token id, int64 ``[1, 1]``.
            pos: Its absolute position, int64 ``[1]``.
            self_kv: Full-capacity cache, ``[2, n_layers, 1, C, n_state]``.
            cross_kv: Precomputed cross K/V, ``[2, n_layers, 1, n_audio_ctx, n_state]``.

        Returns:
            The predicted next token (int64 ``[1, 1]``), this token's new K/V
            ``[2, n_layers, 1, 1, n_state]`` and the logits ``[1, 1, n_vocab]``
            (kept for the no-speech check at the start-of-transcript token).
        """
        x = self.token_embedding(token) + self.positional_embedding.index_select(0, pos)
        live = (self.slots < pos) | (self.slots == self.capacity)
        mask = torch.zeros_like(self.slots, dtype=x.dtype).masked_fill(
            ~live, float("-inf")
        )
        hidden, new_kv = self.step(x, self_kv, cross_kv, mask.unsqueeze(0))
        hidden = self.ln(hidden)
        weight = self.token_embedding.weight
        logits = hidden.to(weight.dtype) @ weight.transpose(0, 1)
        return logits.argmax(dim=-1), new_kv, logits

    def summary(self) -> str:
        """Return a short human-readable component summary."""
        return "Fused embed + step + logits + argmax decoder step (CUDA-graph friendly)"


class PrefillDecoder(nn.Module):
    """Process the whole prompt in one masked pass, emitting the initial cache.

    Runs full causal self-attention over the prompt (length >= 1) so the
    step engine never receives an empty cache — TensorRT cannot bind a
    zero-length input tensor. Returns the last position's hidden state (which
    predicts the first generated token) and the prompt's self-attention K/V.
    """

    def __init__(self, blocks: Any, n_head: int) -> None:
        super().__init__()
        self.blocks = blocks
        self.n_head = n_head

    def _block(
        self, block: Any, x: Tensor, mask: Tensor, cross_kv_i: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run one residual block over the full prompt, returning self K/V."""
        attended = block.attn_ln(x)
        k = block.attn.key(attended)
        v = block.attn.value(attended)
        q = block.attn.query(attended)
        x = x + block.attn.out(_attention(q, k, v, self.n_head, mask))

        qc = block.cross_attn.query(block.cross_attn_ln(x))
        x = x + block.cross_attn.out(
            _attention(qc, cross_kv_i[0], cross_kv_i[1], self.n_head)
        )

        x = x + block.mlp(block.mlp_ln(x))
        return x, k, v

    @torch.no_grad()
    def forward(
        self, x: Tensor, cross_kv: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Prefill the cache from the prompt.

        Args:
            x: Prompt hidden states, ``[1, prompt_len, n_state]``.
            cross_kv: Precomputed cross K/V, ``[2, n_layers, 1, n_audio_ctx, n_state]``.
            mask: Additive causal mask, ``[prompt_len, prompt_len]``.

        Returns:
            The final position's hidden state ``[1, 1, n_state]`` and the
            prompt self-attention cache ``[2, n_layers, 1, prompt_len, n_state]``.
        """
        hidden, self_kv = self.run_blocks(x, cross_kv, mask)
        return hidden[:, -1:, :], self_kv

    def run_blocks(
        self, x: Tensor, cross_kv: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Run every block over the prompt; return all hidden rows and the cache."""
        new_k: list[Tensor] = []
        new_v: list[Tensor] = []
        for i, block in enumerate(cast(list[Any], self.blocks)):
            x, k, v = self._block(block, x, mask, cross_kv[:, i])
            new_k.append(k)
            new_v.append(v)
        self_kv = torch.stack([torch.stack(new_k, 0), torch.stack(new_v, 0)], 0)
        return x, self_kv

    def summary(self) -> str:
        """Return a short human-readable component summary."""
        return "Prompt prefill decoder"


class FusedPrefillDecoder(nn.Module):
    """Prompt token ids in, first token and the no-speech logits out.

    Wraps :class:`PrefillDecoder` with the work the runtime used to do in
    torch around the engine: the token and positional embeddings, the causal
    mask, the final layer norm, the tied-weight output projection and the
    argmax.

    It also returns the logits at row 0 (``<|startoftranscript|>``). Causal
    masking makes that row identical to a prefill of ``[SOT]`` alone, so the
    no-speech check no longer needs a second prefill call.

    Positions come from a constant ``arange(n_text_ctx)`` sliced to the prompt
    length, which exports as a plain ``Slice`` rather than a ``Range``.
    """

    def __init__(self, decoder: Any, n_head: int, n_text_ctx: int) -> None:
        super().__init__()
        self.prefill = PrefillDecoder(decoder.blocks, n_head)
        self.token_embedding = decoder.token_embedding
        self.positional_embedding = decoder.positional_embedding
        self.ln = decoder.ln
        self.register_buffer(
            "positions", torch.arange(n_text_ctx, dtype=torch.long), persistent=False
        )

    @torch.no_grad()
    def forward(
        self, tokens: Tensor, cross_kv: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Prefill the cache from the prompt token ids.

        Args:
            tokens: Prompt token ids, int64 ``[1, prompt_len]``.
            cross_kv: Precomputed cross K/V, ``[2, n_layers, 1, n_audio_ctx, n_state]``.

        Returns:
            The first generated token (int64 ``[1, 1]``), the prompt cache
            ``[2, n_layers, 1, prompt_len, n_state]``, the logits at the last
            prompt position and those at the first, each ``[1, 1, n_vocab]``.
        """
        idx = cast(Tensor, self.positions)[: tokens.shape[1]]
        x = self.token_embedding(tokens) + self.positional_embedding.index_select(
            0, idx
        )
        mask = torch.zeros(
            idx.shape[0], idx.shape[0], dtype=x.dtype, device=x.device
        ).masked_fill(idx.unsqueeze(0) > idx.unsqueeze(1), float("-inf"))
        hidden, self_kv = self.prefill.run_blocks(x, cross_kv, mask)
        rows = self.ln(torch.cat([hidden[:, :1, :], hidden[:, -1:, :]], dim=1))
        weight = self.token_embedding.weight
        logits = rows.to(weight.dtype) @ weight.transpose(0, 1)
        last = logits[:, 1:, :]
        return last.argmax(dim=-1), self_kv, last, logits[:, :1, :]

    def summary(self) -> str:
        """Return a short human-readable component summary."""
        return "Fused embed + prefill + logits + argmax prompt decoder"
