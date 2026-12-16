# SPDX-License-Identifier: MIT
"""PyTorch graph recipes shared by the TensorRT builder and ONNX export."""

from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import nn
from whisper.model import LayerNorm, Tensor, Whisper

from ._decoder import CrossKVProjector, FusedGraphDecoderStep, FusedPrefillDecoder

ENGINE_BUILDER_FLAGS = ("VERSION_COMPATIBLE", "EXCLUDE_LEAN_RUNTIME")
POSITIONAL_EMBEDDING = "audio_encoder.positional_embedding"

type Shape = tuple[int, ...]


@dataclass(frozen=True)
class EngineGraph:
    module: nn.Module
    inputs: list[Tensor]
    input_names: list[str]
    output_names: list[str]
    min_shapes: list[Shape] | None = None
    opt_shapes: list[Shape] | None = None
    max_shapes: list[Shape] | None = None
    optimization_level: int | None = None

    def profiles(self) -> dict[str, tuple[Shape, Shape, Shape]]:
        """Resolve unspecified profiles to the example's static input shapes."""
        fixed = [tuple(tensor.shape) for tensor in self.inputs]
        shapes = zip(
            self.min_shapes or fixed,
            self.opt_shapes or fixed,
            self.max_shapes or fixed,
            strict=True,
        )
        return dict(zip(self.input_names, shapes, strict=True))


def cross_kv_graph(base: Whisper) -> EngineGraph:
    dims = base.dims
    device = base.device
    return EngineGraph(
        module=CrossKVProjector(base.decoder.blocks),
        inputs=[torch.randn(1, dims.n_audio_ctx, dims.n_audio_state).to(device)],
        input_names=["xa"],
        output_names=["cross_kv"],
    )


def prefill_graph(base: Whisper) -> EngineGraph:
    """Dynamic prompt length from one token to the full text context."""
    dims = base.dims
    device = base.device
    context = dims.n_text_ctx
    opt_len = max(2, min(8, context // 16))
    cross_kv_shape = (2, dims.n_text_layer, 1, dims.n_audio_ctx, dims.n_text_state)
    return EngineGraph(
        module=FusedPrefillDecoder(base.decoder, dims.n_text_head, context).to(device),
        inputs=[
            torch.zeros(1, opt_len, dtype=torch.long).to(device),
            torch.randn(cross_kv_shape).to(device),
        ],
        input_names=["tokens", "cross_kv"],
        output_names=["next_token", "self_kv", "logits", "sot_logits"],
        min_shapes=[(1, 1), cross_kv_shape],
        opt_shapes=[(1, opt_len), cross_kv_shape],
        max_shapes=[(1, context), cross_kv_shape],
        # Prefill runs once per prompt. Limit its tactic search without
        # reducing the search for the repeated decoder step.
        optimization_level=2,
    )


def decoder_step_graph(base: Whisper) -> EngineGraph:
    """The cache has a fixed shape for CUDA graph capture and replay."""
    dims = base.dims
    device = base.device
    capacity = dims.n_text_ctx
    n_layers, n_state = dims.n_text_layer, dims.n_text_state
    return EngineGraph(
        module=FusedGraphDecoderStep(base.decoder, dims.n_text_head, capacity).to(
            device
        ),
        inputs=[
            torch.zeros(1, 1, dtype=torch.long).to(device),
            torch.tensor([3], dtype=torch.long).to(device),
            torch.randn(2, n_layers, 1, capacity, n_state).to(device),
            torch.randn(2, n_layers, 1, dims.n_audio_ctx, n_state).to(device),
        ],
        input_names=["token", "pos", "self_kv", "cross_kv"],
        output_names=["next_token", "new_self_kv", "logits"],
    )


class _AudioEncoderEngine(nn.Module):
    """Whisper's audio encoder with an explicit positional embedding input."""

    def __init__(
        self, conv1: nn.Conv1d, conv2: nn.Conv1d, blocks: Any, ln_post: LayerNorm
    ) -> None:
        super().__init__()
        self.conv1 = conv1
        self.conv2 = conv2
        self.blocks = blocks
        self.ln_post = ln_post
        self._gelu = nn.GELU()

    @torch.no_grad()
    def forward(self, x: Tensor, positional_embedding: Tensor) -> Tensor:
        x = self._gelu(self.conv1(x))
        x = self._gelu(self.conv2(x))
        x = x.permute(0, 2, 1)
        x = (x + positional_embedding).to(x.dtype)
        for block in cast(list[Any], self.blocks):
            x = block(x)
        return self.ln_post(x)

    def summary(self) -> str:
        return "Audio encoder conversion module"


def audio_encoder_graph(base: Whisper) -> EngineGraph:
    dims = base.dims
    encoder = base.encoder
    pos = encoder.get_buffer("positional_embedding").detach()
    n_frames = dims.n_audio_ctx * 2
    full_shapes = [(1, dims.n_mels, n_frames), (dims.n_audio_ctx, dims.n_audio_state)]
    return EngineGraph(
        module=_AudioEncoderEngine(
            encoder.conv1, encoder.conv2, encoder.blocks, encoder.ln_post
        ),
        inputs=[torch.randn(1, dims.n_mels, n_frames).to(pos.device), pos],
        input_names=["x", "positional_embedding"],
        output_names=["output"],
        min_shapes=[(1, dims.n_mels, 1), (1, dims.n_audio_state)],
        opt_shapes=full_shapes,
        max_shapes=full_shapes,
    )


ENGINE_GRAPHS = {
    "cross_kv": cross_kv_graph,
    "prefill": prefill_graph,
    "decoder_step_graph": decoder_step_graph,
    "audio_encoder": audio_encoder_graph,
}
