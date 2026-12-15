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

"""Torch-free inference: load a TRT checkpoint and transcribe with it.

Serving a cached checkpoint needs only TensorRT, cuda-python and numpy. Torch,
torch2trt and openai-whisper are imported only when a checkpoint has to be
built (:func:`_build`), which a cache hit never does.
"""

from __future__ import annotations

import logging
import os
import time
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from . import audio, device
from .cache import get_cache_dir, make_cache_dir
from .ckpt import Checkpoint, CheckpointFormatError
from .errors import IncompatibleEngineError
from .settings import MODEL_FILENAMES, BuildSettings, get_model_filename
from .text import TO_LANGUAGE_CODE, Tokenizer, get_tokenizer

if TYPE_CHECKING:
    from .gpu_mel import GpuMel
    from .runtime import AudioEncoder, DeviceBuffer, EngineSet, GraphDecoder, Stream

logger = logging.getLogger(__name__)

# Vocabulary sizes from openai-whisper's ModelDimensions: the English-only
# vocabulary is 51864 tokens, and each multilingual one adds a language-count-
# dependent number of language tokens on top of 51765 (+1 for <|nospeech|>...).
_MULTILINGUAL_MIN_VOCAB = 51865
_BASE_VOCAB = 51765


def _tokenizer_for(n_vocab: int, *, english_only: bool) -> Tokenizer:
    """Build the tokenizer a checkpoint of this vocabulary size decodes with.

    Mirrors ``whisper.model.Whisper.is_multilingual`` / ``num_languages`` so a
    checkpoint picks the same tokenizer the builder's whisper model did.
    """
    if english_only:
        return get_tokenizer(False, num_languages=99, language="en", task="transcribe")
    multilingual = n_vocab >= _MULTILINGUAL_MIN_VOCAB
    num_languages = n_vocab - _BASE_VOCAB - int(multilingual)
    return get_tokenizer(
        multilingual, num_languages=num_languages, language=None, task="transcribe"
    )


class _Closes(Protocol):
    def close(self) -> None:
        """Free what this part holds (idempotent)."""


class _Destroys(Protocol):
    def destroy(self) -> None:
        """Free this handle (idempotent)."""


def _release(*parts: _Closes | None, stream: _Destroys | None) -> None:
    """Free a model's parts in order, then the stream they all run on.

    Pass users before what they use (decoder, encoder, mel, engines); each
    close is idempotent and a part never built is None.
    """
    for part in parts:
        if part is not None:
            part.close()
    if stream is not None:
        stream.destroy()


def _load_gpu_mel(
    n_mels: int, dtype: np.dtype, stream: Stream, cache_dir: Path
) -> GpuMel | None:
    """The GPU log-mel kernels, or None (log why) to fall back to the CPU path.

    Anything going wrong here (no NVRTC, an encoder input dtype the kernels do
    not write, a driver error) only costs the ~9 ms the CPU mel takes, so it
    is never fatal.
    """
    start = time.perf_counter()
    try:
        from .gpu_mel import GpuMel  # NVRTC bindings may be missing

        gpu_mel = GpuMel(n_mels, dtype, stream, cache_dir=cache_dir)
    except Exception as err:  # any failure means the CPU path
        logger.warning("GPU log-mel unavailable, using the CPU path: %s", err)
        return None
    logger.debug(
        "GPU log-mel ready (%s, %.1f ms, %d bytes on device)",
        gpu_mel.source,
        (time.perf_counter() - start) * 1000,
        gpu_mel.nbytes,
    )
    return gpu_mel


class WhisperTRT:
    """A loaded TRT Whisper checkpoint, ready to transcribe.

    Owns its CUDA stream and engines; call :meth:`close` to free them. It is
    idempotent, and also runs when the model is garbage-collected.
    """

    def __init__(
        self,
        dims: dict[str, int],
        *,
        engines: EngineSet,
        stream: Stream,
        encoder: AudioEncoder,
        decoder: GraphDecoder,
        tokenizer: Tokenizer,
        gpu_mel: GpuMel | None = None,
        verbose: bool = False,
    ) -> None:
        self.dims = dims
        self.gpu_mel = gpu_mel
        self.engines = engines
        self.stream = stream
        self.encoder = encoder
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.verbose = verbose
        # Holds the parts, not self, so it cannot keep the model alive. Not at
        # exit: the process teardown frees the device anyway, in no set order.
        self._finalizer = weakref.finalize(
            self, _release, decoder, encoder, gpu_mel, engines, stream=stream
        )
        self._finalizer.atexit = False

    @classmethod
    def load(cls, path: str, *, english_only: bool = False) -> WhisperTRT:
        """Load a TensorRT checkpoint from disk into a ready-to-run model."""
        # Imported here: runtime binds cuda-python at import time, and this
        # module must stay importable on machines without a GPU stack.
        from .runtime import (
            CROSS_KV,
            ENCODER,
            POS_EMBED_ARRAY,
            PREFILL,
            STEP,
            AudioEncoder,
            EngineSet,
            GraphDecoder,
            Stream,
        )

        # A checkpoint is an untrusted file on disk, which is why it is a zip of
        # raw plans, .npy arrays and a JSON manifest rather than a pickle:
        # reading one can execute nothing.
        try:
            ck = Checkpoint(path)
        except CheckpointFormatError as err:
            # A truncated or foreign file is as dead as a plan for another GPU:
            # route it to load_trt_model's discard-and-rebuild path. OSError
            # (permissions, a missing mount) is deliberately not caught -- the
            # file may be fine, so it must not be deleted.
            raise IncompatibleEngineError(
                f"Unreadable TRT checkpoint at {path}: {err}"
            ) from err
        with ck:
            try:
                dims = dict(ck.meta["dims"])
                n_vocab = int(dims["n_vocab"])
                n_layers = int(dims["n_text_layer"])
                n_state = int(dims["n_text_state"])
                n_audio_ctx = int(dims["n_audio_ctx"])
                n_text_ctx = int(dims["n_text_ctx"])
                int(dims["n_mels"])
            except (KeyError, TypeError, ValueError) as err:
                raise IncompatibleEngineError(
                    f"Unreadable TRT checkpoint at {path}: {err!r}"
                ) from err
            mode = ck.meta.get("decoder_mode", "kv_graph")
            if mode != "kv_graph":
                # Pre-kv_graph checkpoints carry engines no runtime decoder
                # reads any more. Their cache filenames are no longer
                # generated, so this only fires for an explicit path.
                raise RuntimeError(
                    f"Checkpoint decoder_mode {mode!r} is no longer supported; "
                    "delete the file and let it rebuild."
                )
            names = [ENCODER, CROSS_KV, STEP]
            if BuildSettings.load_prefill_engine and PREFILL in ck.engines:
                names.append(PREFILL)
            try:
                engines = EngineSet.load(ck, names)
            except (CheckpointFormatError, KeyError) as err:
                # A missing engine or a corrupt (CRC-failing) plan.
                raise IncompatibleEngineError(
                    f"Unreadable TRT checkpoint at {path}: {err!r}"
                ) from err
            try:
                pos_table = ck.array(POS_EMBED_ARRAY)
            except (CheckpointFormatError, KeyError) as err:
                engines.close()
                raise IncompatibleEngineError(
                    f"Unreadable TRT checkpoint at {path}: {err!r}"
                ) from err
            except BaseException:
                engines.close()
                raise

        stream: Stream | None = None
        encoder: AudioEncoder | None = None
        decoder: GraphDecoder | None = None
        gpu_mel: GpuMel | None = None
        try:
            stream = Stream()
            encoder = AudioEncoder(engines[ENCODER], pos_table, stream)
            decoder = GraphDecoder(
                engines,
                n_vocab=n_vocab,
                n_layers=n_layers,
                n_state=n_state,
                n_audio_ctx=n_audio_ctx,
                capacity=n_text_ctx,
                stream=stream,
                use_graph=BuildSettings.cuda_graphs,
            )
            gpu_mel = _load_gpu_mel(
                int(dims["n_mels"]), encoder.mel_dtype, stream, Path(path).parent
            )
            # Inside the try too: until __init__ registers the finalizer,
            # nothing else frees these parts.
            model = cls(
                dims,
                engines=engines,
                stream=stream,
                encoder=encoder,
                decoder=decoder,
                tokenizer=_tokenizer_for(n_vocab, english_only=english_only),
                gpu_mel=gpu_mel,
                verbose=BuildSettings.verbose,
            )
        except BaseException:
            _release(decoder, encoder, gpu_mel, engines, stream=stream)
            raise
        # Mapping the plans leaves freed arenas behind on the host heap.
        device.trim_host_heap()
        return model

    def close(self) -> None:
        """Free the decoder, encoder, engines and stream (idempotent)."""
        self._finalizer()

    @staticmethod
    def _normalize_audio_input(audio_in: str | np.ndarray) -> np.ndarray:
        """Load path-like audio input or normalize ndarray audio input."""
        if isinstance(audio_in, str):
            return audio.load_audio(audio_in)
        audio_array = np.asarray(audio_in)
        if not np.issubdtype(audio_array.dtype, np.floating):
            return audio_array.astype(np.float32) / 32768.0
        return audio_array

    def _configure_tokenizer(self, language: str) -> None:
        """Apply language and task settings to the tokenizer before decoding."""
        tokenizer = self.tokenizer
        if language.lower() != "auto":
            code = language.lower()
            if code in TO_LANGUAGE_CODE:
                code = TO_LANGUAGE_CODE[code]
            tokenizer.language = code
            logger.debug("Tokenizer language set to: %s", code)
        else:
            tokenizer.language = None
            logger.debug("Tokenizer set to auto language detection.")
        tokenizer.task = "transcribe"

    def _build_prefix_tokens(self) -> list[int]:
        """Build special tokenizer prefix tokens for language/task/timestamps."""
        tokenizer = self.tokenizer
        prefix_tokens: list[int] = []
        if tokenizer.language is not None:
            prefix_tokens.extend(
                tokenizer.encode(f"<|{tokenizer.language}|>", allowed_special="all")
            )
        if tokenizer.task == "transcribe":
            prefix_tokens.extend(
                tokenizer.encode("<|transcribe|>", allowed_special="all")
            )
        prefix_tokens.extend(
            tokenizer.encode("<|notimestamps|>", allowed_special="all")
        )
        return prefix_tokens

    def _prepare_prompt_tokens(
        self, max_len: int, initial_prompt: str | None
    ) -> list[int]:
        """Return the decoder prompt: sot, prefix tokens, then the user prompt."""
        tokens = [self.tokenizer.sot, *self._build_prefix_tokens()]
        if initial_prompt:
            prompt_ids = self.tokenizer.encode(initial_prompt)
            # Cap the prompt to at most half the remaining buffer so there is
            # always room to decode, and keep the most recent tokens (Whisper's
            # convention).
            max_prompt = max(0, (max_len - len(tokens)) // 2)
            if len(prompt_ids) > max_prompt:
                prompt_ids = prompt_ids[-max_prompt:] if max_prompt else []
            tokens.extend(prompt_ids)
        return tokens

    def _audio_to_mel(self, audio_array: np.ndarray) -> np.ndarray:
        """Log-mel of one padded 30 s window, shaped [1, n_mels, N_FRAMES].

        n_mels is passed explicitly: large-v3 / large-v3-turbo use 128-mel
        features and their encoder engine is built for that shape.
        """
        mel = audio.log_mel_spectrogram(
            audio_array, self.dims["n_mels"], padding=audio.N_SAMPLES
        )
        return mel[:, : audio.N_FRAMES][None]

    def _encode(self, samples: np.ndarray) -> DeviceBuffer:
        """Queue the encoder on one window of ``samples``; returns its features.

        The log-mel is computed on the GPU straight into the encoder's input
        when the GPU mel kernels loaded, and on the CPU otherwise (or for audio
        longer than one window, which the CPU path truncates).
        """
        gpu_mel = self.gpu_mel
        if gpu_mel is not None and gpu_mel.accepts(samples):
            shape = (1, self.dims["n_mels"], audio.N_FRAMES)
            gpu_mel(samples, self.encoder.input_buffer(shape))
            return self.encoder.run()
        return self.encoder.encode(self._audio_to_mel(samples))

    def _decode(
        self,
        samples: np.ndarray,
        language: str,
        stream: bool,
        initial_prompt: str | None,
        no_speech_threshold: float | None,
    ) -> tuple[str, list[str]]:
        """Encode ``samples`` and greedily decode them with the KV-cached decoder."""
        tokenizer = self.tokenizer
        decoder = self.decoder
        max_len = self.dims["n_text_ctx"] + 1
        self._configure_tokenizer(language)
        prompt = self._prepare_prompt_tokens(max_len, initial_prompt)
        prompt_len = len(prompt)

        features = self._encode(samples)
        decoder.compute_cross_kv(features)
        # One pass (or one step per prompt token) yields the first token and
        # the logits at sot, where the no-speech check reads.
        primed = decoder.prime(prompt)
        if self._is_no_speech(tokenizer, primed.sot_logits, no_speech_threshold):
            return "", []
        next_token_id = primed.next_token

        # Pipelined: the step that predicts the next token is queued before
        # the host reads the current one, so the GPU never idles while Python
        # does the per-token bookkeeping. The token after an eot is computed
        # and discarded (one ~0.7 ms step the GPU runs after the reply is
        # already on its way); the tokens kept are exactly the synchronous
        # loop's, since each step still feeds on the device-side argmax.
        out_tokens = list(prompt)
        chunks: list[str] = []
        cur_len = prompt_len
        last_token_id = -1
        while cur_len < max_len:
            last_token_id = next_token_id
            if (
                last_token_id != tokenizer.eot
                and decoder.pending() == 0
                and cur_len + 1 < max_len
                and decoder.can_step()
            ):
                decoder.issue()
            out_tokens.append(last_token_id)
            cur_len += 1

            if stream:
                chunks.append(
                    self._decode_tokens(tokenizer, out_tokens[prompt_len:cur_len])
                )

            if last_token_id == tokenizer.eot or cur_len >= max_len:
                break
            if decoder.pending() == 0:
                # Nothing was issued because the cache is full. Capacity is
                # n_text_ctx, so this is unreachable in practice.
                logger.warning("KV cache capacity reached; stopping decode early.")
                break

            # Look one step ahead before waiting on this one.
            if cur_len + 1 < max_len and decoder.can_step():
                decoder.issue()
            next_token_id = decoder.collect()

        end_index = cur_len - 1 if last_token_id == tokenizer.eot else cur_len
        return self._decode_tokens(tokenizer, out_tokens[prompt_len:end_index]), chunks

    def transcribe(
        self,
        audio: str | np.ndarray,
        language: str = "auto",
        stream: bool = False,
        initial_prompt: str | None = None,
        no_speech_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Transcribe one window of audio.

        Args:
            audio: Path to an audio file or numpy array containing audio data.
            language: Language code (e.g. "en", "es") or "auto" for automatic
                language detection.
            stream: If True, also return intermediate transcription chunks.
            initial_prompt: Optional text to provide as context for the window.
            no_speech_threshold: Probability threshold (0.0-1.0) for suppressing
                non-speech windows: a window whose ``<|nospeech|>`` probability
                is at or above it returns empty text. None disables the check.

        Returns:
            A dict with the transcript under "text", plus "chunks" (the
            intermediate transcripts) when ``stream`` is True.
        """
        start_time = time.perf_counter()
        samples = self._normalize_audio_input(audio)
        load_time = time.perf_counter()
        final_text, chunks = self._decode(
            samples, language, stream, initial_prompt, no_speech_threshold
        )
        self.stream.synchronize()
        end_time = time.perf_counter()
        if self.verbose:
            logger.info(
                "Load: %.1f ms, Mel & decode: %.1f ms, Total: %.1f ms",
                (load_time - start_time) * 1000,
                (end_time - load_time) * 1000,
                (end_time - start_time) * 1000,
            )
        result: dict[str, Any] = {"text": final_text}
        if stream:
            result["chunks"] = chunks
        return result

    def get_supported_languages(self) -> list[str]:
        """Return the language codes the tokenizer knows (as the torch path did)."""
        return list(self.tokenizer.all_language_codes)

    @staticmethod
    def _no_speech_enabled(tokenizer: Tokenizer, threshold: float | None) -> bool:
        """Whether the no-speech check will run."""
        return (
            threshold is not None and getattr(tokenizer, "no_speech", None) is not None
        )

    @staticmethod
    def _is_no_speech(
        tokenizer: Tokenizer,
        sot_logits: np.ndarray | None,
        threshold: float | None,
    ) -> bool:
        """Whether the audio is silence/non-speech per the ``<|nospeech|>`` token.

        Whisper emits a dedicated ``<|nospeech|>`` token whose probability
        estimates how likely the window contains no speech. Greedy decoding
        never selects it (a real token always outscores it), so on silence the
        model instead hallucinates plausible-looking text ("www.mooji.org",
        "Thank you for watching", ...). Gating on this probability -- as
        upstream ``whisper.transcribe`` does -- suppresses those phantom
        transcripts.

        ``sot_logits`` must be the logits *at* ``<|startoftranscript|>`` (the
        prediction of the token after it), shaped ``[1, n, n_vocab]`` with that
        position last. That is where upstream reads it (``logits[:,
        sot_index]``) and where the model was trained to put the signal: at the
        last prompt token the same probability sits near 1e-4 even on pure
        silence, so the check never fires.

        Returns ``False`` when the check is disabled (``threshold is None``),
        the tokenizer lacks the token, or there are no logits.
        """
        if sot_logits is None or threshold is None:
            return False
        if not WhisperTRT._no_speech_enabled(tokenizer, threshold):
            return False
        logits = np.asarray(sot_logits[0, -1, :], dtype=np.float64)
        shifted = np.exp(logits - logits.max())
        prob = shifted[tokenizer.no_speech] / shifted.sum()
        return float(prob) >= threshold

    @staticmethod
    def _decode_tokens(tokenizer: Tokenizer, tokens: Sequence[int]) -> str:
        """Decode generated tokens to text, dropping Whisper's markers.

        Filtered by id rather than by spelling: ``Tokenizer.decode`` keeps every
        id below ``timestamp_begin``, which sits *above* every special marker,
        so ``<|startoftranscript|>``, the language and task tags and
        ``<|nospeech|>`` would all survive it as literal text. ``eot`` is the
        lowest special id in both the multilingual and the English-only
        vocabulary, so everything below it is transcript and everything at or
        above it is a marker.
        """
        return tokenizer.decode([t for t in tokens if t < tokenizer.eot]).strip()


# --------------------------------------------------------------------------- #
# Loading by name: cache path, discard-and-rebuild, start-up check            #
# --------------------------------------------------------------------------- #


class _CheckpointOps(Protocol):
    def load(self, path: str) -> WhisperTRT:
        """Load the checkpoint at ``path``."""

    def build(self, path: str, verbose: bool) -> None:
        """Build a checkpoint at ``path``."""


@dataclass(frozen=True)
class _NamedCheckpoint:
    """Load and build operations for one model name."""

    name: str

    def load(self, path: str) -> WhisperTRT:
        return WhisperTRT.load(path, english_only=self.name.endswith(".en"))

    def build(self, path: str, verbose: bool) -> None:
        # The only path that needs torch, torch2trt and openai-whisper.
        from .model import MODEL_BUILDERS, _reclaim_memory

        MODEL_BUILDERS[self.name].build(path, verbose=verbose)
        # A build in this process leaves GB-scale residue behind: the ONNX
        # graphs and TRT builder arenas on the host, and torch's cached device
        # blocks from tracing the FP16 model. None of it is live, but without an
        # explicit reclaim the engine we are about to load comes up on top of
        # it, and the process holds a build-shaped footprint for its whole
        # lifetime rather than an inference-shaped one.
        _reclaim_memory()


def _checkpoint_ops(name: str) -> _CheckpointOps:
    """Return the load/build operations for model ``name`` (a test seam)."""
    return _NamedCheckpoint(name)


def _file_identity(path: str) -> tuple[int, int, int, int] | None:
    """Return (device, inode, size, mtime_ns) for ``path``, or None if absent."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _discard_unusable(
    path: str, seen: tuple[int, int, int, int] | None, err: Exception
) -> bool:
    """Delete the unusable checkpoint at ``path`` if it is still the one read.

    Engine checkpoints are multi-GB, so the dead copy is dropped rather than
    renamed aside. Only when it is still the file this start read: another
    process sharing the cache dir may already have published a replacement
    (os.replace gives it a new inode), and deleting that would force a second
    multi-GB build. missing_ok: that process may also have unlinked it.

    Returns:
        bool: False when another process replaced the file, which is then worth
            loading; True when the dead copy was removed (or already gone).
    """
    if _file_identity(path) != seen:
        logger.warning(
            "Unusable TRT checkpoint at %s was replaced by another process: %s",
            path,
            err,
        )
        return False
    logger.warning("Discarding unusable TRT checkpoint at %s: %s", path, err)
    Path(path).unlink(missing_ok=True)
    return True


def load_trt_model(
    name: str,
    path: str | None = None,
    build: bool = True,
    verbose: bool = False,
    language: str = "auto",
    repair: bool | None = None,
    fallbacks: Sequence[str] = (),
) -> WhisperTRT:
    """Load (or build and then load) a TensorRT Whisper model by name.

    Args:
        repair: Whether an unusable checkpoint at ``path`` (another GPU or
            TensorRT version, truncated, or not a WhisperTRT checkpoint) may be
            deleted and rebuilt. Defaults to True for the managed cache path
            (``path=None``) and False for a caller-supplied path, which may be
            a file this library does not own: pass True to opt in.
        fallbacks: Other checkpoints of the same model (built with another
            workspace budget) to try, in order, when the one at ``path`` is
            unusable and ``repair`` is on, before paying for a rebuild. Each
            one that is unusable too is discarded the same way.
    """
    logger.debug(
        "Loading TRT model '%s' with compute_type=%s (quant_mode=%s, fp16_mode=%s)",
        name,
        BuildSettings.get_compute_type(),
        BuildSettings.quant_mode,
        BuildSettings.fp16_mode,
    )

    if name not in MODEL_FILENAMES:
        raise RuntimeError(f"Model '{name}' is not supported by WhisperTRT.")

    if repair is None:
        repair = path is None
    if path is None:
        # quant_mode and workspace are in the filename to avoid silent reuse
        # of an engine built under different settings.
        filename = get_model_filename(
            name,
            BuildSettings.get_compute_type(),
            max_workspace_mb=BuildSettings.max_workspace_size >> 20,
        )
        path = os.path.join(get_cache_dir(), filename)
        make_cache_dir()

    ops = _checkpoint_ops(name)
    if not os.path.exists(path):
        if not build:
            raise RuntimeError(f"No model found at {path}; pass build=True.")
        ops.build(path, verbose)

    seen = _file_identity(path)
    try:
        trt_model: WhisperTRT | None = ops.load(path)
    except IncompatibleEngineError as err:
        # The cached plan cannot run here (built for another GPU arch, or a
        # different TRT version, or truncated). Filenames are arch-keyed, so
        # this should be rare, but discard the unusable file and rebuild once
        # rather than dying on a cache we know is dead.
        if not (build and repair):
            raise
        trt_model = None
        if _discard_unusable(path, seen, err):
            # A checkpoint from another workspace budget is just as valid for
            # this GPU and TensorRT version, and loading it costs seconds where
            # a rebuild costs minutes and GBs of transient memory.
            for alt in fallbacks:
                alt_seen = _file_identity(alt)
                if alt_seen is None:
                    continue
                try:
                    trt_model = ops.load(alt)
                except IncompatibleEngineError as alt_err:
                    _discard_unusable(alt, alt_seen, alt_err)
                    continue
                except FileNotFoundError:
                    # Another process sharing the cache dir discarded it.
                    continue
                logger.info("Loaded cached TRT checkpoint %s instead.", alt)
                break
        if trt_model is None:
            if not os.path.exists(path):
                logger.warning("Rebuilding TRT checkpoint at %s.", path)
                ops.build(path, verbose)
            trt_model = ops.load(path)

    # Transcribe one window of silence before handing the model back. This is
    # the only check that exercises all three engines end to end -- encoder,
    # prefill and decode step -- so it is the only thing that can prove the
    # model actually works rather than merely having loaded.
    #
    # Its failure is therefore fatal, not a debug note. It used to be swallowed
    # at debug level as "Warm-up skipped", which meant a model that could not
    # transcribe anything still returned from load_trt_model, still logged
    # "loaded successfully", and still reported itself healthy to Wyoming and to
    # any orchestrator in front of it. A GPU-OOM startup hid behind that line
    # for five days of silently failed transcriptions. Under a supervisor
    # (systemd, Kubernetes) exiting here instead is also what makes the failure
    # self-healing: the restart lands once the GPU has room.
    silence = np.zeros((audio.N_SAMPLES,), dtype=np.float32)
    try:
        _ = trt_model.transcribe(silence, language=language, stream=False)
    except Exception as err:
        # Deliberately broad. The point is to fail on ANY startup fault, and a
        # half-initialised TRT module raises AttributeError/TypeError on
        # NoneType rather than anything in the RuntimeError family.
        trt_model.close()  # the caller never gets it, so free the GPU here
        raise RuntimeError(
            f"Whisper TRT model '{name}' loaded but failed its start-up "
            f"transcription, so it cannot serve requests: {err}"
        ) from err

    return trt_model
