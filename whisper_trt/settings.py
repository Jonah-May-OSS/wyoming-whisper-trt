# SPDX-License-Identifier: MIT
"""Torch-free build/load settings and engine cache naming.

Both the serving path (which only loads engines) and the build path (which
needs torch to trace Whisper) key the engine cache on the same settings, so
they live here, where importing them costs nothing. ``WhisperTRTBuilder`` in
:mod:`whisper_trt.model` subclasses :class:`BuildSettings` and reads them from
there.

Set them on :class:`BuildSettings` itself. Assigning to a subclass (such as
``WhisperTRTBuilder``) would shadow the value for that subclass only, and the
loader, which reads ``BuildSettings``, would not see it.
"""

import logging
import os
import re

from . import device

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Whisper variants whose encoder/decoder are large enough that the default
# 1 GiB tactic-search budget is too tight: they build better (and avoid the
# occasional build failure) with a more generous workspace. Used by
# ``auto_workspace_mb`` to pick a default build-time scratch budget.
LARGE_MODELS = frozenset({"large", "large-v2", "large-v3", "large-v3-turbo"})

# Per-engine workspace targets in MiB, before clamping to free VRAM.
_LARGE_WORKSPACE_MB = 4096
_DEFAULT_WORKSPACE_MB = 1024
# The workspace is reserved *concurrently* with the rest of the build, so the
# cap is taken over the VRAM left after setting aside a reserve for everything
# else the build holds at the same time: the resident Whisper weights plus
# TensorRT's constant/activation regions. Of that spare, the workspace may take
# this fraction. Subtracting the reserve first is what prevents an OOM that the
# old "fraction of total free VRAM" cap allowed — free VRAM is sampled before
# the model is loaded, so a generous workspace would otherwise leave no room for
# the weights + consts and the build would OOM mid-tactic-search anyway. The
# floor still applies — going below it starves tactic selection and raises WER.
_WORKSPACE_VRAM_FRACTION = 0.5
_BUILD_MEMORY_RESERVE_MB = 2048
_MIN_WORKSPACE_MB = 256


def auto_workspace_mb(model_name: str) -> int:
    """Choose a default TensorRT build-time workspace budget, in MiB.

    Picks a target by model size — larger models get a more generous
    tactic-search budget — then clamps it so the workspace leaves room for the
    rest of the build. The clamp sets aside ``_BUILD_MEMORY_RESERVE_MB`` of the
    currently-free VRAM for the resident weights and TensorRT's const/activation
    regions, then lets the workspace take ``_WORKSPACE_VRAM_FRACTION`` of what
    remains. This keeps a build from reserving so much scratch that the weights
    and consts can no longer fit (which OOMs the build on a small GPU). Falls
    back to the unclamped target when CUDA memory info is unavailable.

    This only chooses the *default*; an explicit ``--max-workspace-mb`` always
    takes precedence. The returned value is the build-time tactic-search
    ceiling, not a runtime allocation — see ``BuildSettings``.

    Args:
        model_name: The Whisper model name (e.g., "tiny", "base", "small",
            "medium", "large-v2"). Determines the base workspace target, with
            larger models receiving more generous budgets.

    Returns:
        int: The build-time workspace ceiling in MiB. Returns the model-size
            target when CUDA memory info is unavailable (no device or no CUDA
            runtime); otherwise returns the minimum of the target and a
            VRAM-based cap, but never less than ``_MIN_WORKSPACE_MB``.
    """
    target = (
        _LARGE_WORKSPACE_MB if model_name in LARGE_MODELS else _DEFAULT_WORKSPACE_MB
    )
    info = device.mem_get_info()
    if info is None:
        # No CUDA device / runtime: trust the model-size target.
        return target
    spare_mb = info[0] / (1 << 20) - _BUILD_MEMORY_RESERVE_MB
    cap_mb = int(_WORKSPACE_VRAM_FRACTION * spare_mb)
    # Round the cap down to a whole number of _MIN_WORKSPACE_MB before it can
    # reach the caller, because this value ends up in the engine cache
    # filename (get_model_filename keys on it). Unrounded it tracks free VRAM
    # continuously -- 3800 MiB free gives ws876, 3500 gives ws726 -- so two
    # runs of the same build on the same machine disagree about the filename,
    # the cache misses, and the run is forced into exactly the rebuild that
    # needs the memory it is short of. Rounding down never asks for more than
    # the clamp allows, and it takes a swing of a whole bucket to change the
    # name.
    cap_mb -= cap_mb % _MIN_WORKSPACE_MB
    return max(_MIN_WORKSPACE_MB, min(target, cap_mb))


# Per-decoder-mode on-disk engine layout tag. Bump a value when that mode's
# serialized layout changes so stale checkpoints are rebuilt rather than
# mis-loaded; the two modes also get distinct tags so their caches never
# collide. "kv5" was the three-engine KV-cached decoder with a dynamic-shape
# step and "simple1" the single full-recompute engine (both retired in T5:
# "kv" and "simple" now run the kvgraph engines); "kvgraph3" =
# the fixed-capacity CUDA-graph step engine taking a token id and returning the
# next one (kvgraph1 took and returned hidden states). kv5/kvgraph3 replaced
# kv4/kvgraph2 when the prefill engine switched from hidden states to token
# ids in, first token and sot logits out. kvgraph4 replaced kvgraph3 when the
# graph checkpoint stopped carrying the torch embedding/LN tables
# (``text_decoder_extra_state``), which its engines never read. Pre-schema
# engines used no tag, so those files remain on disk untouched.
_ENGINE_SCHEMA = {"kv_graph": "kvgraph4"}


def _canonical_decoder_mode(mode: str) -> str:
    """Map a user-facing decoder mode to the engine mode that names its files.

    "kv" runs the "kv_graph" engines whether or not CUDA graphs are on.
    "simple" is the retired single-engine decoder, kept as an alias so old
    configs still start (the CLI also turns the prefill engine off for it).
    """
    return "kv_graph" if mode in ("kv", "simple") else mode


class BuildSettings:
    """Process-wide settings shared by the engine builder and the loader.

    Class attributes, set once at startup (see the module docstring for why
    they must be set here rather than on a subclass).
    """

    fp16_mode: bool = False
    quant_mode: str = "float32"  # Options: "float32", "float16", "int8"
    # "kv" is the only decoder. "simple" (the single full-recompute engine) was
    # retired in T5 and is accepted as an alias of "kv": measured on base.en,
    # it saved 8 MiB over "kv" without the prefill engine and was ~30 % slower.
    decoder_mode: str = "kv"
    # Replay the per-token decoder step from a captured CUDA graph. On by
    # default because the decode loop is host-launch-bound at every model size
    # -- issuing the step costs about as much wall time as running it (measured
    # 2.951 ms of a 2.960 ms step on small.en) -- and graph replay reissues the
    # same launches for a few microseconds.
    #
    # A pure load-time switch: the fixed-capacity engines are the same either
    # way, and with it off (--no-cuda-graphs) each step is enqueued directly
    # instead of replayed.
    cuda_graphs: bool = True
    # Whether the CUDA-graph decoder loads the prompt-prefill engine. On by
    # default. That engine holds a second copy of every decoder weight
    # (measured: -108 MiB on base.en, -254 MiB on small.en when skipped;
    # ~0.7 GB on medium, ~1.5 GB on large-v3 by weight size). Without it the
    # graph decoder primes the cache by replaying its step once per prompt
    # token: same transcripts, but slower (+1.5 ms on base.en, +5 ms on
    # small.en per request on an RTX 4070 Ti). Turn it off
    # (--no-prefill-engine) only when VRAM matters more than latency. The
    # engine is still built and kept in the checkpoint, so this is a pure
    # load-time switch.
    load_prefill_engine: bool = True
    # Per-engine TensorRT *build-time* scratch budget. This is a ceiling on the
    # workspace a layer may use during tactic search, not a runtime allocation
    # — TensorRT reserves only what each engine actually needs (well under this
    # for these models), so it does not control resident VRAM. Keep it generous
    # so TRT can pick its best tactics; starving it (measured at 64 MiB) picked
    # worse tactics and raised WER. Lower via --max-workspace-mb only as an
    # OOM escape hatch when building a very large model.
    max_workspace_size: int = 1 << 30
    # True when max_workspace_size came from --max-workspace-mb. An explicit
    # budget is honoured as given; only the auto-selected one is re-clamped
    # per engine (see WhisperTRTBuilder._effective_workspace).
    max_workspace_explicit: bool = False
    verbose: bool = False

    @classmethod
    def effective_decoder_mode(cls) -> str:
        """Resolve the user-facing mode to the mode that names the engines.

        ``decoder_mode`` is what the user asks for ("kv", or the retired
        alias "simple"). Both run the fixed-capacity "kv_graph" engines, with
        or without CUDA graphs, so ``cuda_graphs`` no longer affects the
        result.
        The result keys the engine-schema tag and therefore the cache filename.
        """
        return _canonical_decoder_mode(cls.decoder_mode)

    @classmethod
    def get_compute_type(cls) -> str:
        """Return the effective compute type based on the settings.

        Reconciles ``quant_mode`` and ``fp16_mode`` into a single canonical
        string used to key on-disk engine filenames. Note that "int8" describes
        the encoder only — the decoder always stays FP16 — and that the encoder
        is INT8 in its quantized layers (convolutions and projections) and FP16
        elsewhere; see ``build_audio_encoder_engine``.

        Returns:
            str: "int8" when ``quant_mode == "int8"``;
                 "float16" when ``fp16_mode`` is True;
                 "float32" otherwise.
        """
        if cls.quant_mode == "int8":
            return "int8"
        if cls.fp16_mode:
            return "float16"
        return "float32"


MODEL_FILENAMES = {
    "tiny.en": "tiny_en_trt.wtrt",
    "base.en": "base_en_trt.wtrt",
    "small.en": "small_en_trt.wtrt",
    "tiny": "tiny_trt.wtrt",
    "base": "base_trt.wtrt",
    "small": "small_trt.wtrt",
    "medium": "medium_trt.wtrt",
    "large": "large_trt.wtrt",
    "large-v2": "large_v2_trt.wtrt",
    "large-v3": "large_v3_trt.wtrt",
    "large-v3-turbo": "large_v3_turbo_trt.wtrt",
}


def checkpoint_identity(model: str) -> dict[str, str]:
    """Configuration shared by the checkpoint writer and the init container."""
    return {
        "model": model,
        "compute_type": BuildSettings.get_compute_type(),
        "gpu_arch": device.get_device_arch_tag(),
        "gpu_name": device.device_name(),
        "tensorrt_version": device.trt_version(),
        "decoder_mode": BuildSettings.effective_decoder_mode(),
    }


def get_model_filename(
    name: str,
    quant_mode: str,
    decoder_mode: str | None = None,
    max_workspace_mb: int | None = None,
) -> str:
    """
    Returns the compute-type- and decoder-mode-aware cached engine filename.

    Each distinct compute type (float32, float16, int8), decoder engine
    schema, workspace budget, and GPU architecture produces a separate cached
    engine file, preventing silent reuse of an engine built under different
    settings. The engine-schema tag additionally invalidates caches whose
    serialized layout no longer matches the loader, the ``sm<cc>`` tag keeps
    a plan built on one compute capability from being loaded on another (TRT
    deserialize "incompatible device" error 6) even when several machines share
    one cache directory, and the ``trt<version>`` tag does the same across
    TensorRT builds, whose plans are only loadable by the exact version that
    produced them.

    Args:
        name (str): The model name (e.g. "tiny", "base.en").
        quant_mode (str): The quantization mode ("float32", "float16", or "int8").
        decoder_mode (str | None): "kv_graph", or its aliases "kv" and the
            retired "simple"; defaults to the resolved mode
            (``BuildSettings.effective_decoder_mode``).
        max_workspace_mb (int | None): Per-engine TensorRT workspace budget in MiB;
            defaults to ``BuildSettings.max_workspace_size`` converted to MiB.

    Returns:
        str: Filename with the quant mode, schema, workspace, GPU architecture,
            and TensorRT version embedded
            (e.g. "tiny_trt_float16_kvgraph4_ws1024_sm89_nvidia-geforce-rtx-4070-ti_trt11_2_1_2.wtrt").

    Raises:
        RuntimeError: If ``name`` is not a recognised model name or if
            ``decoder_mode`` is not a valid decoder mode.
    """
    if name not in MODEL_FILENAMES:
        raise RuntimeError(f"Model '{name}' is not supported by WhisperTRT.")
    mode = _canonical_decoder_mode(
        decoder_mode or BuildSettings.effective_decoder_mode()
    )
    if mode not in _ENGINE_SCHEMA:
        raise RuntimeError(
            f"Unknown decoder_mode '{mode}'. Valid options: {list(_ENGINE_SCHEMA.keys())}"
        )
    schema = _ENGINE_SCHEMA[mode]
    workspace_mb = (
        max_workspace_mb
        if max_workspace_mb is not None
        else (BuildSettings.max_workspace_size >> 20)
    )
    gpu = re.sub(r"[^a-z0-9]+", "-", device.device_name().lower()).strip("-")
    base = MODEL_FILENAMES[name]
    stem, ext = os.path.splitext(base)
    return (
        f"{stem}_{quant_mode}_{schema}_ws{workspace_mb}"
        f"_{device.get_device_arch_tag()}_{gpu}_{device.get_trt_version_tag()}{ext}"
    )


def find_cached_workspaces_mb(
    directory: str | os.PathLike[str],
    name: str,
    quant_mode: str,
    decoder_mode: str | None = None,
) -> list[int]:
    """Return the workspaces of every engine cached for this configuration.

    Largest first, the order to try them in (see find_cached_workspace_mb).
    Empty when there is no matching engine or the directory cannot be read.
    """
    template = get_model_filename(name, quant_mode, decoder_mode, max_workspace_mb=0)
    prefix, suffix = template.split("_ws0_", 1)
    pattern = re.compile(re.escape(prefix) + r"_ws(\d+)_" + re.escape(suffix) + r"\Z")
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    found = []
    for n in names:
        m = pattern.match(n)
        # Only regular files whose name is exactly what get_model_filename
        # would produce for that budget: "ws04096" parses as 4096 but the
        # caller would then look for "ws4096", and a directory with an
        # engine's name would win the max and then fail to load.
        if (
            m
            and str(int(m.group(1))) == m.group(1)
            and os.path.isfile(os.path.join(directory, n))
        ):
            found.append(int(m.group(1)))
    return sorted(found, reverse=True)


def find_cached_workspace_mb(
    directory: str | os.PathLike[str],
    name: str,
    quant_mode: str,
    decoder_mode: str | None = None,
) -> int | None:
    """Return the workspace of an engine already cached for this configuration.

    The automatic workspace is clamped by the VRAM free at startup, which on a
    shared GPU changes from one start to the next. Because the workspace is
    part of the engine filename, a start with less free VRAM looked for a
    different file, missed the cache and rebuilt an engine that was already on
    disk under another ``ws`` value. The workspace only matters while building:
    an engine built with any budget is valid for this model, compute type,
    decoder mode, GPU and TensorRT version, so reuse it. When several exist
    the largest budget wins, since it had the widest tactic search.

    Returns:
        int | None: The cached engine's workspace in MiB, or None when there is
            no matching engine (or the directory cannot be read).
    """
    found = find_cached_workspaces_mb(directory, name, quant_mode, decoder_mode)
    return found[0] if found else None
