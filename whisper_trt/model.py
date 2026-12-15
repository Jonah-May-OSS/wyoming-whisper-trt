# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

"""Build TensorRT Whisper checkpoints for the torch-free inference runtime."""

import gc
import importlib.resources
import inspect
import logging
import os
import sys
import tempfile
import time
import wave

if sys.platform != "win32":  # Windows cannot unlink an open file anyway.
    import fcntl
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import tensorrt
import torch
import whisper.audio
from torch import nn
from whisper import load_model
from whisper.model import LayerNorm, ModelDimensions, Tensor, disable_sdpa

import torch2trt

from . import device
from .__version__ import __version__
from ._decoder import (
    CrossKVProjector,
    FusedGraphDecoderStep,
    FusedPrefillDecoder,
)
from .cache import get_cache_dir
from .ckpt import write_checkpoint
from .device import get_device_arch_tag
from .settings import (
    _BUILD_MEMORY_RESERVE_MB,
    _ENGINE_SCHEMA,
    _MIN_WORKSPACE_MB,
    _WORKSPACE_VRAM_FRACTION,
    BuildSettings,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _invoke_converter(
    converter: Callable[..., Any],
    module: nn.Module,
    inputs: list[torch.Tensor],
    **kwargs: Any,
) -> Any:
    """Invoke torch2trt converter through a typed callable helper."""
    return converter(module, inputs, **kwargs)


# TensorRT reports a build that ran out of memory by naming the node whose
# tactics it could not fit, which reads as an unsupported-op or bad-export
# problem and sends people looking in the wrong place entirely. These are the
# markers seen on memory-constrained devices; matched case-insensitively.
_OOM_BUILD_MARKERS = (
    "could not find any implementation for node",
    "no implementation obeys reformatting-free rules",
    "out of memory",
    "outofmemory",
)


def _looks_like_build_oom(message: str) -> bool:
    """Return True when a TensorRT build failure reads as memory exhaustion."""
    lowered = message.lower()
    return any(marker in lowered for marker in _OOM_BUILD_MARKERS)


def timing_cache_path() -> Path:
    """Where TensorRT keeps tactic timings between engine builds.

    One file per GPU architecture and TensorRT version: TensorRT rejects a
    cache from another device or release anyway, so splitting them stops two
    GPUs that share a cache directory from overwriting each other's timings.
    A warm cache cut a base.en rebuild from ~100 s to 44 s and peak host RSS
    by ~700 MiB, with the same engines and latency.
    """
    return get_cache_dir() / (
        f"timing_{get_device_arch_tag()}_trt{tensorrt.__version__}.cache"
    )


def _accepts_keyword(func: Callable[..., Any], name: str) -> bool:
    """Return True if ``func`` declares ``name`` (not merely ``**kwargs``)."""
    try:
        return name in inspect.signature(func).parameters
    except (TypeError, ValueError):  # builtins without a signature
        return False


# Engines are version-compatible and leave the lean runtime out, so the serving
# image can run them with ``tensorrt-lean`` instead of the full TensorRT wheel.
ENGINE_BUILDER_FLAGS: tuple[str, ...] = ("VERSION_COMPATIBLE", "EXCLUDE_LEAN_RUNTIME")


def engine_builder_flags() -> tuple[str, ...]:
    """The builder flags engines get; empty when torch2trt can't take them."""
    converter = getattr(torch2trt, "torch2trt", None)
    if converter is None or not _accepts_keyword(converter, "builder_flags"):
        return ()
    return ENGINE_BUILDER_FLAGS


def _torch2trt_convert(
    module: nn.Module, inputs: list[torch.Tensor], **kwargs: Any
) -> Any:
    """Convert a Torch module to TensorRT with runtime validation."""
    converter = getattr(torch2trt, "torch2trt", None)
    if converter is None or not callable(converter):
        raise RuntimeError("torch2trt.torch2trt is unavailable")
    # A torch2trt without the option swallows unknown keywords in **kwargs,
    # so only ask for the cache where it is actually supported.
    if "timing_cache_path" not in kwargs and _accepts_keyword(
        converter, "timing_cache_path"
    ):
        kwargs["timing_cache_path"] = timing_cache_path()
    if "builder_flags" not in kwargs and _accepts_keyword(converter, "builder_flags"):
        kwargs["builder_flags"] = ENGINE_BUILDER_FLAGS
    workspace_mb = int(kwargs.get("max_workspace_size", 0)) >> 20
    logger.debug(
        "Building TensorRT engine with a %d MiB workspace; %s.",
        workspace_mb,
        device.describe_free_vram(),
    )
    try:
        return _invoke_converter(converter, module, inputs, **kwargs)
    except Exception as err:  # re-raised below; TRT's type varies by version
        if not _looks_like_build_oom(str(err)):
            raise
        raise RuntimeError(
            "TensorRT could not build this engine within its workspace "
            f"(workspace {workspace_mb} MiB; {device.describe_free_vram()}). "
            "TensorRT reports this as a missing implementation for a node, but "
            "the graph is supported -- tactic search did not have the memory "
            "it needed. The fix depends on which side is short:\n"
            "  * Plenty of VRAM free? The workspace is the limit -- RAISE "
            "--max-workspace-mb (small.en's prefill engine, for one, needs "
            "more than the auto-selected budget and builds at 4096).\n"
            "  * Little VRAM free? The build itself is starved -- free the GPU "
            "or pick a smaller model.\n"
            "Note the auto-selected budget is re-clamped against free VRAM "
            "before every engine, so a busy GPU silently shrinks it; an "
            "explicit --max-workspace-mb is honoured as given."
        ) from err


def _trt_log_level(verbose: bool) -> int:
    """Return the TensorRT logger level constant."""
    logger_cls = getattr(tensorrt, "Logger", None)
    if logger_cls is None:
        raise RuntimeError("tensorrt.Logger is unavailable")
    return logger_cls.VERBOSE if verbose else logger_cls.ERROR


def _reclaim_memory() -> None:
    """Release freed host and GPU memory back to the OS and the CUDA driver.

    Each engine build allocates and frees GB-scale buffers in three places, so
    reclamation has to hit all three or RSS climbs across engines until the host
    OOMs (even though the memory is no longer live):

    - ``gc.collect()`` drops Python objects (the TRT builder/network/parser and
      the ONNX graph) so their memory is actually freed.
    - ``torch.cuda.empty_cache()`` returns torch's cached GPU blocks to the
      driver — TensorRT allocates straight from the driver and can't see them.
    - ``malloc_trim`` returns glibc's freed-but-retained arenas to the OS;
      without it ``free()`` keeps GB-scale build buffers in the arena and RSS
      only grows. No-op off Linux/glibc.

    Only already-free memory is released, so live modules and trace inputs are
    safe. Called between build phases and before each convert.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    device.trim_host_heap()


# The audio encoder's positional embedding, the one non-engine tensor a
# checkpoint carries (the decoder's tables live inside its engines).
_POS_EMBED_ARRAY = "audio_encoder.positional_embedding"

# Suffix of a checkpoint being written. Cache discovery matches names ending in
# the checkpoint extension only, so these are never mistaken for an engine.
_TMP_SUFFIX = ".tmp"
# A temporary checkpoint only exists for the seconds the write takes, and its
# mtime moves while it is written. One untouched for this long belongs to a
# builder that was killed (OOM, eviction) before its cleanup ran.
_ABANDONED_TMP_SECONDS = 3600


def _lock_tmp(fd: int) -> None:
    """Hold an exclusive advisory lock on a temporary checkpoint being written.

    The lock lives as long as the writer process holds the file open, however
    long it stalls, and the kernel drops it when the process dies. That is what
    tells _reclaim_abandoned_tmp an active writer's file from a dead one's.
    """
    if sys.platform != "win32":
        fcntl.flock(fd, fcntl.LOCK_EX)


@contextmanager
def _tmp_creation_guard(
    directory: str, target_name: str, *, cleanup: bool
) -> Generator[bool]:
    """Keep cleanup out while a writer creates and locks its temporary file.

    Writers hold a shared lock on a per-target guard file from before mkstemp
    until _lock_tmp holds, so no window exists in which a live writer's file is
    unlocked. Cleanup takes the guard exclusively without waiting and yields
    False when a writer is mid-creation; it then skips this round, which only
    delays reclaiming disk space. A writer that cannot take the guard raises
    OSError rather than create a file cleanup could race. The guard file is
    never deleted: unlinking a lock file lets two processes lock different
    inodes. Windows needs no guard (an open file cannot be unlinked there) and
    always yields True.
    """
    if sys.platform == "win32":
        yield True
        return
    try:
        fd = os.open(
            os.path.join(directory, f".{target_name}.lock"),
            os.O_RDWR | os.O_CREAT,
            0o644,
        )
    except OSError:
        if not cleanup:
            raise
        # Cleanup without the guard could race a writer: skip this round.
        yield False
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB if cleanup else fcntl.LOCK_SH)
        except OSError:
            if not cleanup:
                raise
            yield False
            return
        yield True
    finally:
        os.close(fd)


def _reclaim_abandoned_tmp(directory: str, target_name: str) -> None:
    """Delete temporary copies of ``target_name`` left by killed builders.

    Each is a partial multi-GB checkpoint that nothing will ever read. A file
    goes only when it is idle for ``_ABANDONED_TMP_SECONDS`` and no process
    holds its lock (see _lock_tmp), so a writer that stalls for longer than the
    age limit keeps its file. The creation guard covers the gap between mkstemp
    creating a file and its writer locking it. On Windows an open file cannot
    be unlinked, which protects writers there. Best effort: a failure to list
    or delete is ignored, since it only costs disk space.
    """
    with _tmp_creation_guard(directory, target_name, cleanup=True) as acquired:
        if acquired:
            _reclaim_unlocked_tmp(directory, target_name)


def _reclaim_unlocked_tmp(directory: str, target_name: str) -> None:
    prefix = f"{target_name}."
    cutoff = time.time() - _ABANDONED_TMP_SECONDS
    try:
        names = os.listdir(directory)
    except OSError:
        return
    for name in names:
        if not (name.startswith(prefix) and name.endswith(_TMP_SUFFIX)):
            continue
        path = os.path.join(directory, name)
        try:
            if not os.path.isfile(path) or os.stat(path).st_mtime >= cutoff:
                continue
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            if sys.platform != "win32":
                # Held by a live writer: leave it alone.
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.unlink(path)
            logger.info("Removed abandoned temporary checkpoint %s", path)
        except OSError:
            continue
        finally:
            os.close(fd)


# Directory of bundled mono 16 kHz speech clips used to calibrate INT8
# activation ranges for the audio encoder. Calibrating on real speech (rather
# than the random trace input) is what makes the Q/DQ scales usable. Drop
# additional ``*.wav`` files in here to widen acoustic coverage — the more
# diverse speakers / recording conditions, the better the calibration. Clips
# must be mono, 16 kHz, 16-bit PCM.
_CALIBRATION_DIR = "calibration"


def _load_calibration_clips() -> list[np.ndarray]:
    """Load every bundled INT8-calibration clip as mono float32 PCM.

    Reads all ``*.wav`` files under :data:`_CALIBRATION_DIR` in sorted order so
    the calibration set is deterministic.
    """
    root = importlib.resources.files("whisper_trt").joinpath(_CALIBRATION_DIR)
    clips: list[np.ndarray] = []
    try:
        entries = sorted(
            (e for e in root.iterdir() if e.name.lower().endswith(".wav")),
            key=lambda e: e.name,
        )
        for entry in entries:
            with (
                importlib.resources.as_file(entry) as clip_path,
                wave.open(str(clip_path), "rb") as clip,
            ):
                frames = clip.readframes(clip.getnframes())
            clips.append(np.frombuffer(frames, dtype=np.int16).astype(np.float32))
    except (FileNotFoundError, OSError) as exc:
        raise RuntimeError(
            "INT8 calibration clips are missing; cannot build an int8 engine. "
            f"Expected packaged resource directory 'whisper_trt/{_CALIBRATION_DIR}'."
        ) from exc
    if not clips:
        raise RuntimeError(
            "No INT8 calibration clips found; cannot build an int8 engine. "
            f"Add one or more 16 kHz mono WAVs under 'whisper_trt/{_CALIBRATION_DIR}'."
        )
    return [c / 32768.0 for c in clips]


def _encoder_int8_calib_dataset(
    n_mels: int, n_frames: int, positional_embedding: torch.Tensor
) -> list[list[torch.Tensor]]:
    """Build a representative INT8 calibration set for the audio encoder.

    Whisper always pads audio to a fixed 30 s window before encoding, so for
    each bundled clip we derive two real-speech mel spectrograms: the utterance
    at the start of the window (the common case) and the clip looped to fill the
    window (continuous speech). Acoustic diversity comes from the set of clips in
    :data:`_CALIBRATION_DIR`. Each item mirrors the encoder's
    ``[x, positional_embedding]`` input signature.
    """
    window = whisper.audio.N_SAMPLES
    audios: list[np.ndarray] = []
    for pcm in _load_calibration_clips():
        audios.append(pcm)  # utterance at window start
        reps = int(np.ceil(window / len(pcm)))
        audios.append(np.tile(pcm, reps)[:window])  # looped to fill the window

    dataset: list[list[torch.Tensor]] = []
    for audio in audios:
        mel = whisper.audio.log_mel_spectrogram(
            torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)),
            n_mels,
        )
        mel = whisper.audio.pad_or_trim(mel, n_frames).unsqueeze(0).contiguous().cuda()
        dataset.append([mel, positional_embedding])
    return dataset


class _AudioEncoderEngine(nn.Module):
    """Torch module form of the Whisper audio encoder used for TRT conversion."""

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
        """Run one forward pass through the audio encoder backbone."""
        x = self._gelu(self.conv1(x))
        x = self._gelu(self.conv2(x))
        x = x.permute(0, 2, 1)
        x = (x + positional_embedding).to(x.dtype)
        for block in cast(list[Any], self.blocks):
            x = block(x)
        return self.ln_post(x)

    def summary(self) -> str:
        """Return a short human-readable component summary."""
        return "Audio encoder conversion module"


class EngineBuilder(BuildSettings):
    """Factory for building TensorRT-backed Whisper checkpoints.

    The build options live on ``BuildSettings`` (torch-free, shared with the
    runtime loader); set them there, not on this class, or the loader will not
    see them.
    """

    model: str
    _dims: ModelDimensions | None = None

    @classmethod
    def _effective_workspace(cls) -> int:
        """Return the workspace budget for the engine about to be built.

        ``auto_workspace_mb`` runs once, before the build, when nothing is
        resident yet -- no Whisper weights, no finished engines. A "kv" build
        then makes four engines in sequence, each one leaving its weights in
        VRAM, so by the last build the free memory that sized the budget is
        long gone and the stale ceiling can let tactic search reserve more than
        is left. Re-clamping against *current* free VRAM before each build is
        what keeps the later engines in a sequence from OOMing on a small GPU.

        An explicit --max-workspace-mb is returned untouched: the user asked
        for that number, and silently shrinking it would make the flag a
        suggestion.
        """
        if cls.max_workspace_explicit:
            return cls.max_workspace_size
        info = device.mem_get_info()
        if info is None:
            return cls.max_workspace_size
        free_bytes, _total = info
        spare_mb = free_bytes / (1 << 20) - _BUILD_MEMORY_RESERVE_MB
        cap_mb = max(_MIN_WORKSPACE_MB, int(_WORKSPACE_VRAM_FRACTION * spare_mb))
        clamped = min(cls.max_workspace_size, cap_mb << 20)
        if clamped < cls.max_workspace_size:
            logger.debug(
                "Clamping workspace from %d MiB to %d MiB for this engine (%s).",
                cls.max_workspace_size >> 20,
                clamped >> 20,
                device.describe_free_vram(),
            )
        return clamped

    @classmethod
    @torch.no_grad()
    def _load_model_once(cls) -> ModelDimensions:
        """Cache the base Whisper model's dimensions (loaded on CPU).

        Only ``.dims`` (plain metadata) is needed here, so the model is never
        moved to the GPU — a ``.cuda()`` here would reserve a full model's worth
        of VRAM in torch's cache just to read shapes, starving the build.
        """
        if cls._dims is None:
            cls._dims = load_model(cls.model).dims
        return cls._dims

    @classmethod
    def _decoder_fp16(cls) -> bool:
        """Whether decoder engines build in FP16.

        The decoder always stays FP16 (even under int8): its inputs are
        intermediate activations with no representative calibration set, and
        it is latency-bound by the autoregressive loop, not FLOP-bound.
        """
        return cls.fp16_mode or cls.quant_mode == "int8"

    @classmethod
    @torch.no_grad()
    def build_cross_kv_engine(cls) -> Any:
        """Build the engine that projects encoder features to cross K/V once."""
        dims = cls._load_model_once()
        model_inst = load_model(cls.model).cuda().eval()
        module = CrossKVProjector(model_inst.decoder.blocks)
        xa = torch.randn(1, dims.n_audio_ctx, dims.n_audio_state).cuda()
        # disable_sdpa is unnecessary here (no attention is computed) but keeps
        # the trace on whisper's plain Linear projections.
        _reclaim_memory()
        with disable_sdpa():
            return _torch2trt_convert(
                module,
                [xa],
                use_onnx=True,
                int8_mode=False,
                input_names=["xa"],
                output_names=["cross_kv"],
                max_workspace_size=cls._effective_workspace(),
                fp16_mode=cls._decoder_fp16(),
                log_level=_trt_log_level(cls.verbose),
            )

    @classmethod
    @torch.no_grad()
    def build_prefill_engine(cls) -> Any:
        """Build the prompt-prefill engine: token ids in, first token out.

        Runs :class:`FusedPrefillDecoder`. The prompt length (axis 1 of
        ``tokens``, axis 3 of the emitted cache) is dynamic from 1 to
        ``n_text_ctx``.
        """
        dims = cls._load_model_once()
        model_inst = load_model(cls.model).cuda().eval()
        n_text_ctx = dims.n_text_ctx
        module = FusedPrefillDecoder(
            model_inst.decoder, dims.n_text_head, n_text_ctx
        ).cuda()

        n_layers = dims.n_text_layer
        n_state = dims.n_text_state
        n_audio_ctx = dims.n_audio_ctx
        opt_len = max(2, min(8, n_text_ctx // 16))

        tokens = torch.zeros(1, opt_len, dtype=torch.long).cuda()
        cross_kv = torch.randn(2, n_layers, 1, n_audio_ctx, n_state).cuda()

        _reclaim_memory()
        with disable_sdpa():
            return _torch2trt_convert(
                module,
                [tokens, cross_kv],
                use_onnx=True,
                int8_mode=False,
                min_shapes=[(1, 1), (2, n_layers, 1, n_audio_ctx, n_state)],
                opt_shapes=[(1, opt_len), (2, n_layers, 1, n_audio_ctx, n_state)],
                max_shapes=[(1, n_text_ctx), (2, n_layers, 1, n_audio_ctx, n_state)],
                input_names=["tokens", "cross_kv"],
                output_names=["next_token", "self_kv", "logits", "sot_logits"],
                max_workspace_size=cls._effective_workspace(),
                fp16_mode=cls._decoder_fp16(),
                log_level=_trt_log_level(cls.verbose),
            )

    @classmethod
    @torch.no_grad()
    def build_decoder_step_graph_engine(cls) -> Any:
        """Build the fixed-capacity, CUDA-graph-friendly decoder-step engine.

        It declares no dynamic axis at all: the self-attention cache always arrives at its full capacity
        (``n_text_ctx``) with the unwritten tail masked off, and only the new
        token's K/V comes back. Constant shapes are what make the step
        capturable -- a CUDA graph records shapes and addresses, so a cache
        that grows by one each token would force a re-capture per token.

        A single optimization profile with min == opt == max also lets
        TensorRT specialise tactics for the one shape it will ever see.

        The engine runs the whole step, token id to next token id (see
        :class:`FusedGraphDecoderStep`), so the replayed graph around it is
        only the engine, the cache scatter and the position/token update.
        """
        dims = cls._load_model_once()
        model_inst = load_model(cls.model).cuda().eval()
        capacity = dims.n_text_ctx
        module = FusedGraphDecoderStep(
            model_inst.decoder, dims.n_text_head, capacity
        ).cuda()

        n_layers = dims.n_text_layer
        n_state = dims.n_text_state
        n_audio_ctx = dims.n_audio_ctx

        # Any in-range token and position will do; the position only decides
        # which cache slots the derived mask leaves live.
        token = torch.zeros(1, 1, dtype=torch.long).cuda()
        pos = torch.tensor([3], dtype=torch.long).cuda()
        self_kv = torch.randn(2, n_layers, 1, capacity, n_state).cuda()
        cross_kv = torch.randn(2, n_layers, 1, n_audio_ctx, n_state).cuda()

        _reclaim_memory()
        with disable_sdpa():
            return _torch2trt_convert(
                module,
                [token, pos, self_kv, cross_kv],
                use_onnx=True,
                int8_mode=False,
                input_names=["token", "pos", "self_kv", "cross_kv"],
                output_names=["next_token", "new_self_kv", "logits"],
                max_workspace_size=cls._effective_workspace(),
                fp16_mode=cls._decoder_fp16(),
                log_level=_trt_log_level(cls.verbose),
            )

    @classmethod
    @torch.no_grad()
    def build_audio_encoder_engine(cls) -> Any:
        """Build and return a TensorRT audio encoder engine."""
        dims = cls._load_model_once()
        model_inst = load_model(cls.model).cuda().eval()
        encoder_module = _AudioEncoderEngine(
            model_inst.encoder.conv1,
            model_inst.encoder.conv2,
            model_inst.encoder.blocks,
            model_inst.encoder.ln_post,
        )
        n_frames = dims.n_audio_ctx * 2
        x = torch.randn(1, dims.n_mels, n_frames).cuda()
        positional_embedding = cast(
            torch.Tensor,
            model_inst.encoder.positional_embedding,
        )
        if not positional_embedding.is_cuda:
            positional_embedding = positional_embedding.cuda()
        positional_embedding = positional_embedding.detach()
        int8_mode = cls.quant_mode == "int8"
        # Trace through whisper's manual-attention path (not SDPA) for the
        # same reason as build_text_decoder_engine.
        _reclaim_memory()
        # Explicit quantization: torch2trt rewrites the exported ONNX graph with
        # Q/DQ pairs calibrated on these mels, so the graph — not a builder flag
        # TensorRT is free to ignore — is what makes the engine INT8. Real speech
        # rather than the random trace input is what makes the ranges usable.
        int8_calib_dataset = (
            _encoder_int8_calib_dataset(dims.n_mels, n_frames, positional_embedding)
            if int8_mode
            else None
        )
        with disable_sdpa():
            return _torch2trt_convert(
                encoder_module,
                [x, positional_embedding],
                use_onnx=True,
                int8_mode=int8_mode,
                int8_calib_dataset=int8_calib_dataset,
                min_shapes=[(1, dims.n_mels, 1), (1, dims.n_audio_state)],
                opt_shapes=[
                    (1, dims.n_mels, n_frames),
                    (dims.n_audio_ctx, dims.n_audio_state),
                ],
                max_shapes=[
                    (1, dims.n_mels, n_frames),
                    (dims.n_audio_ctx, dims.n_audio_state),
                ],
                input_names=["x", "positional_embedding"],
                output_names=["output"],
                max_workspace_size=cls._effective_workspace(),
                # Keep the residual adds and layer norms out of INT8. They
                # carry the accumulated activations, whose outliers set an
                # enormous per-tensor range -- the worst scale measured was
                # 4.35, i.e. a span of ~553 squeezed into 256 levels -- and
                # quantizing them is what destroys the encoder. Measured on
                # base, encoder features against the FP16 engine:
                #
                #   quantize everything        cosine 0.61  -> "" / "music"
                #   without Add + LayerNorm    cosine 0.98  -> correct text
                #
                # They cost nearly nothing to leave in FP16 (elementwise, not
                # the compute), so the MatMuls carrying the INT8 win stay
                # quantized. Conv adds ~0.001 and is left in.
                #
                # ModelOpt already keeps the attention BMMs out on its own
                # (only weight-bearing MatMuls get Q/DQ), so they need no entry
                # here -- and excluding them explicitly changes nothing.
                int8_op_block_list=("Add", "LayerNormalization"),
                # Everything left unquantized is cast to FP16 in the same
                # quantizer pass, so an int8 encoder is INT8-where-quantized,
                # FP16 elsewhere.
                fp16_mode=cls.fp16_mode or int8_mode,
                log_level=_trt_log_level(cls.verbose),
            )

    @classmethod
    @torch.no_grad()
    def get_audio_encoder_extra_state(cls, model_inst: Any = None) -> dict[str, Any]:
        """Return non-engine audio-encoder state needed at runtime.

        Pass an already-loaded (CPU) model to reuse it; otherwise one is loaded.
        """
        if model_inst is None:
            model_inst = load_model(cls.model)
        return {"positional_embedding": model_inst.encoder.positional_embedding}

    @classmethod
    @torch.no_grad()
    def _build_decoder_engines(cls) -> dict[str, Any]:
        """Build the three cached-decode engines ("kv_graph")."""
        mode = cls.effective_decoder_mode()
        if mode not in _ENGINE_SCHEMA:
            raise RuntimeError(
                f"Unknown decoder_mode '{mode}'. "
                f"Valid options: {list(_ENGINE_SCHEMA.keys())}"
            )
        # Build sequentially, reclaiming each engine's host-side build buffers
        # (ONNX protobuf, TRT parser/builder) before the next load_model, so a
        # finished engine's memory doesn't overlap the next engine's
        # model-sized load transient and inflate the peak.
        engines = {"cross_kv": cls.build_cross_kv_engine().state_dict()}
        _reclaim_memory()
        engines["prefill"] = cls.build_prefill_engine().state_dict()
        _reclaim_memory()
        engines["decoder_step_graph"] = (
            cls.build_decoder_step_graph_engine().state_dict()
        )
        _reclaim_memory()
        return engines

    @classmethod
    @torch.no_grad()
    def build(cls, output_path: str, verbose: bool = False) -> None:
        """Build and persist a TensorRT checkpoint for this Whisper variant."""
        BuildSettings.verbose = verbose
        # Harvest all non-engine state (dims + the small decoder/encoder
        # tensors) from a single up-front model load while host RAM is still
        # free, then release the model before the memory-heavy engine builds.
        # Previously each extra-state read did its own full-model load, and the
        # audio one ran after every engine was built and held for the
        # checkpoint — a model-sized host transient on top of the peak that
        # OOM-killed RAM-constrained hosts. ``del base`` frees the bulk weights;
        # the small harvested tensors are kept alive by the dicts below.
        base = load_model(cls.model)
        cls._dims = base.dims  # cache so the build methods don't reload for dims
        meta: dict[str, Any] = {
            "whisper_trt_version": __version__,
            "dims": asdict(base.dims),
            "decoder_mode": cls.effective_decoder_mode(),
            "tensorrt_version": str(tensorrt.__version__),
            "builder_flags": list(engine_builder_flags()),
        }
        pos = cls.get_audio_encoder_extra_state(base)["positional_embedding"]
        arrays = {_POS_EMBED_ARRAY: pos.detach().cpu().numpy()}
        del base, pos
        _reclaim_memory()
        engines = cls._build_decoder_engines()
        engines["audio_encoder"] = cls.build_audio_encoder_engine().state_dict()
        _reclaim_memory()
        # Write beside the target and rename into place, so a build killed
        # mid-write (OOM, pod eviction) never leaves a truncated checkpoint at
        # the cache path for the next start to trip over. mkstemp creates the
        # file exclusively, so two builders sharing a cache dir (even ones in
        # separate PID namespaces) never write through the same file.
        out_dir, out_name = os.path.split(os.path.abspath(output_path))
        _reclaim_abandoned_tmp(out_dir, out_name)
        # The guard keeps cleanup out until this file is locked, and the lock
        # holds until it is published, so cleanup by another builder can never
        # take it however long the writer stalls.
        with _tmp_creation_guard(out_dir, out_name, cleanup=False):
            fd, tmp_path = tempfile.mkstemp(
                dir=out_dir, prefix=f"{out_name}.", suffix=_TMP_SUFFIX
            )
            try:
                _lock_tmp(fd)
            except BaseException:
                try:
                    os.close(fd)
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
                raise
        try:
            with os.fdopen(fd, "wb") as f:
                write_checkpoint(f, meta=meta, engines=engines, arrays=arrays)
                f.flush()
                os.fsync(f.fileno())
                os.replace(tmp_path, output_path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)


# Preserve the public builder import for existing callers.
WhisperTRTBuilder = EngineBuilder


class TinyEnBuilder(EngineBuilder):
    """Builder for the tiny English-only Whisper TRT model."""

    model: str = "tiny.en"


class BaseEnBuilder(EngineBuilder):
    """Builder for the base English-only Whisper TRT model."""

    model: str = "base.en"


class SmallEnBuilder(EngineBuilder):
    """Builder for the small English-only Whisper TRT model."""

    model: str = "small.en"


class TinyBuilder(EngineBuilder):
    """Builder for the tiny multilingual Whisper TRT model."""

    model: str = "tiny"


class BaseBuilder(EngineBuilder):
    """Builder for the base multilingual Whisper TRT model."""

    model: str = "base"


class SmallBuilder(EngineBuilder):
    """Builder for the small multilingual Whisper TRT model."""

    model: str = "small"


class MediumBuilder(EngineBuilder):
    """Builder for the medium multilingual Whisper TRT model."""

    model: str = "medium"


class LargeBuilder(EngineBuilder):
    """Builder for the large multilingual Whisper TRT model."""

    model: str = "large"


class LargeV2Builder(EngineBuilder):
    """Builder for the large-v2 multilingual Whisper TRT model."""

    model: str = "large-v2"


class LargeV3Builder(EngineBuilder):
    """Builder for the large-v3 multilingual Whisper TRT model."""

    model: str = "large-v3"


class LargeV3TurboBuilder(EngineBuilder):
    """Builder for the large-v3-turbo multilingual Whisper TRT model."""

    model: str = "large-v3-turbo"


MODEL_BUILDERS = {
    "tiny.en": TinyEnBuilder,
    "base.en": BaseEnBuilder,
    "small.en": SmallEnBuilder,
    "tiny": TinyBuilder,
    "base": BaseBuilder,
    "small": SmallBuilder,
    "medium": MediumBuilder,
    "large": LargeBuilder,
    "large-v2": LargeV2Builder,
    "large-v3": LargeV3Builder,
    "large-v3-turbo": LargeV3TurboBuilder,
}
