# SPDX-License-Identifier: MIT
"""Torch-free CUDA device queries: cache tags, free VRAM and heap trimming.

The serving path loads engines through :mod:`whisper_trt.runtime`, which talks
to CUDA through cuda-python, so asking torch for the compute capability or the
free VRAM would pull a ~1 GB import into a process that never runs a torch op.
These helpers answer the same questions through the CUDA runtime directly.

cuda-python and TensorRT are imported on first use, not at import time, so the
pure helpers (and the tests that patch them) work on CPU-only CI runners.
"""

import ctypes
import ctypes.util
import gc
import importlib
import logging
import re
from collections.abc import Callable, Sequence
from typing import Any

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _cudart() -> Any:
    """Return the cuda-python runtime module (imported on first use)."""
    return importlib.import_module("cuda.bindings.runtime")


def configure_blocking_sync() -> None:
    """Let the server thread sleep during CUDA stream waits.

    Set the scheduling policy before the first device query creates a context.
    Keep the process-wide change at server startup so applications embedding
    the library retain control of their own CUDA scheduling policy.
    """
    cudart = _cudart()
    (err,) = cudart.cudaSetDeviceFlags(cudart.cudaDeviceScheduleBlockingSync)
    if err != cudart.cudaError_t.cudaSuccess:
        logger.warning("Could not enable blocking CUDA waits (%s)", err)


def _compute_capability() -> tuple[int, int]:
    """Return (major, minor) of the current CUDA device.

    Raises:
        RuntimeError: When the runtime is missing, no device is present, or a
            query fails.
    """
    try:
        cudart = _cudart()
    except ImportError as err:
        raise RuntimeError(f"cuda-python is unavailable: {err}") from err
    success = cudart.cudaError_t.cudaSuccess
    err, device = cudart.cudaGetDevice()
    if err != success:
        raise RuntimeError(f"cudaGetDevice failed: {err}")
    attrs = cudart.cudaDeviceAttr
    values = []
    for attr in (
        attrs.cudaDevAttrComputeCapabilityMajor,
        attrs.cudaDevAttrComputeCapabilityMinor,
    ):
        err, value = cudart.cudaDeviceGetAttribute(attr, device)
        if err != success:
            raise RuntimeError(f"cudaDeviceGetAttribute failed: {err}")
        values.append(int(value))
    return values[0], values[1]


def get_device_arch_tag() -> str:
    """Return a cache tag for the CUDA device this process will actually use.

    TensorRT plans are tied to the compute capability they were built on, so
    the tag becomes part of the engine filename: a plan built on an sm_86 GPU
    can never be picked up on an sm_89 one, even when both share a cache
    directory. Derived from the device the CUDA runtime selects (the one torch
    would select too, and the one the engines run on) rather than from
    ``nvidia-smi``, whose ordering need not match CUDA's on mixed multi-GPU
    hosts.
    """
    try:
        major, minor = _compute_capability()
    except RuntimeError as err:
        logger.debug("Could not query CUDA compute capability: %s", err)
        return "smunknown"
    return f"sm{major}{minor}"


# The serving image ships the lean runtime; the build image ships full TensorRT.
TRT_MODULES: tuple[str, ...] = ("tensorrt_lean", "tensorrt")


def import_tensorrt(
    names: Sequence[str] = TRT_MODULES,
    importer: Callable[[str], Any] = importlib.import_module,
) -> tuple[Any, str]:
    """Import the first TensorRT module in ``names`` that is installed; return (module, name).

    Only ModuleNotFoundError for that exact name moves on to the next one (any other
    import error propagates). If none import, raise ImportError naming every module tried.
    """
    tried: list[str] = []
    for name in names:
        try:
            module = importer(name)
        except ModuleNotFoundError as exc:
            if exc.name != name:
                raise
            tried.append(name)
            continue
        return module, name
    raise ImportError("No TensorRT module found; tried: " + ", ".join(tried))


def _trt_version() -> str:
    """Return the TensorRT version string (imported on first use)."""
    return str(import_tensorrt()[0].__version__)


def trt_version() -> str:
    """Return the TensorRT version string, or "unavailable"."""
    try:
        return _trt_version()
    except ImportError:
        return "unavailable"


def device_name() -> str:
    """Return the current CUDA device's name, "cpu" without one, else "unknown"."""
    try:
        cudart = _cudart()
    except ImportError:
        return "cpu"
    success = cudart.cudaError_t.cudaSuccess
    err, device = cudart.cudaGetDevice()
    if err != success:
        return "cpu"
    err, props = cudart.cudaGetDeviceProperties(device)
    if err != success:
        return "unknown"
    name = props.name
    if isinstance(name, bytes):
        name = name.split(b"\0", 1)[0].decode(errors="replace")
    return str(name)


def cuda_runtime_version() -> str:
    """Return the CUDA runtime version as "major.minor", or "unknown"."""
    try:
        cudart = _cudart()
    except ImportError:
        return "unknown"
    err, version = cudart.cudaRuntimeGetVersion()
    if err != cudart.cudaError_t.cudaSuccess:
        return "unknown"
    version = int(version)
    return f"{version // 1000}.{version % 1000 // 10}"


def get_trt_version_tag() -> str:
    """Return a cache tag for the exact TensorRT version in use.

    Older engines were built without ``VERSION_COMPATIBLE``, so a plan was
    loadable only by the TensorRT build that produced it. The full version
    therefore goes in the filename, so any upgrade (including a
    patch) quietly builds a new engine instead of failing to deserialize the old
    one. Non-alphanumerics become underscores to keep the filename plain.
    """
    return "trt" + re.sub(r"[^0-9A-Za-z]+", "_", _trt_version())


def mem_get_info() -> tuple[int, int] | None:
    """Return (free, total) bytes on the current CUDA device, or None.

    None means the answer is unknown (no runtime, no device, or a failed
    query); callers fall back to their unclamped defaults.
    """
    try:
        cudart = _cudart()
        err, free_bytes, total_bytes = cudart.cudaMemGetInfo()
    except (ImportError, RuntimeError) as err:
        logger.debug("Could not query free VRAM: %s", err)
        return None
    if err != cudart.cudaError_t.cudaSuccess:
        logger.debug("cudaMemGetInfo failed: %s", err)
        return None
    return int(free_bytes), int(total_bytes)


def describe_free_vram() -> str:
    """Return a short human-readable free/total VRAM string for log messages."""
    info = mem_get_info()
    if info is None:
        return "free VRAM unknown"
    mib = 1 << 20
    return f"{info[0] // mib} MiB free of {info[1] // mib} MiB"


def _resolve_malloc_trim() -> Callable[[int], int] | None:
    """Resolve glibc's ``malloc_trim`` once, or None when unavailable.

    Only present on Linux/glibc; returns None on musl, macOS, Windows, etc.
    """
    libc_name = ctypes.util.find_library("c") or "libc.so.6"
    try:
        libc = ctypes.CDLL(libc_name)
        trim = libc.malloc_trim
    except (OSError, AttributeError):
        return None
    trim.argtypes = [ctypes.c_size_t]
    trim.restype = ctypes.c_int
    return trim


_MALLOC_TRIM = _resolve_malloc_trim()


def trim_host_heap() -> None:
    """Drop dead Python objects and return glibc's freed arenas to the OS.

    ``free()`` keeps GB-scale buffers in glibc's arenas, so RSS only ever grows
    unless ``malloc_trim`` hands them back. No-op off Linux/glibc. Only
    already-free memory is released, so live objects are safe.
    """
    gc.collect()
    if _MALLOC_TRIM is not None:
        _MALLOC_TRIM(0)
