"""Whisper's log-mel spectrogram computed on the GPU, straight into the encoder input.

The CPU path (:func:`whisper_trt.audio.log_mel_spectrogram`) costs about 10 ms
for a full 30 s window, and its result then has to be copied up to the device.
Here the raw samples go up instead (4 bytes each, so at most 1.9 MB) and two
small kernels write the encoder's input buffer in place:

``mel_frames``
    One block per 16 frames that touch audio. It builds the reflect-padded,
    Hann-windowed frames in shared memory, takes the 201-bin power spectra by
    direct DFT against a cos/sin basis table (each basis value read once per
    block feeds all 16 frames), applies the (sparse) mel filterbank and stores
    ``log10(max(x, 1e-10))``. Each block folds its maximum into one
    global value with an order-preserving integer ``atomicMax``.
``mel_finish``
    Clamps every value to ``max - 8``, normalises with ``(x + 4) / 4`` and
    writes the [1, n_mels, 3000] window in the encoder's dtype. Frames that lie
    wholly in the zero padding get the constant a zero-power frame would.

It matches the CPU path to float32 rounding (the DFT accumulates in float32
where numpy's FFT works in float64), which ``tests/test_gpu_mel.py`` pins.

The kernels are compiled with NVRTC once per GPU architecture and the cubin is
cached next to the engines, so later starts load it without NVRTC at all.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import importlib
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from . import audio
from .runtime import DeviceBuffer, Stream, check, cudart

logger = logging.getLogger(__name__)

driver: Any = importlib.import_module("cuda.bindings.driver")

_N_BINS = audio.N_FFT // 2 + 1
_BLOCK = 256
_FRAMES_PER_BLOCK = 16  # FT in the kernel source
# Frames that can touch audio when at most N_SAMPLES samples are voiced: frame
# f covers samples [f * HOP - N_FFT / 2, f * HOP + N_FFT / 2).
_MAX_ACTIVE = -(-(audio.N_SAMPLES + audio.N_FFT // 2) // audio.HOP_LENGTH)


_SOURCE = r"""
#define N_FFT 400
#define HALF 200
#define HOP 160
#define N_BINS 201

__device__ __forceinline__ unsigned key_of(float f) {
    unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float float_of(unsigned k) {
    unsigned u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    return __uint_as_float(u);
}

// tables: hann[N_FFT], then the DFT basis cos and sin, each [N_FFT][N_BINS]
// (cos/sin of 2*pi*k*n/N_FFT). filters: for mel m, weights[offset[m] ..
// offset[m] + count[m]) apply to bins start[m] .. start[m] + count[m]; spans
// holds offset, start, count per mel. Each block does FT frames, so every
// basis value read from L2 feeds FT frames, and the reads are coalesced.
#define FT 16
extern "C" __global__ void __launch_bounds__(256) mel_frames(
    const float* __restrict__ samples, int voiced, int n_active,
    const float* __restrict__ tables,
    const int* __restrict__ spans, const float* __restrict__ weights, int n_weights,
    int n_mels, float* __restrict__ logmel, int stride, unsigned* top)
{
    __shared__ float x[FT][N_FFT];
    __shared__ float power[FT][N_BINS];
    __shared__ unsigned block_top;
    extern __shared__ float w[];

    const int f0 = blockIdx.x * FT;
    const int t = threadIdx.x;
    const float* hann = tables;
    const float* cosb = tables + N_FFT;
    const float* sinb = cosb + N_FFT * N_BINS;
    if (t == 0) block_top = 0u;
    for (int i = t; i < FT * N_FFT; i += blockDim.x) {
        const int fi = i / N_FFT, n = i - fi * N_FFT;
        int j = (f0 + fi) * HOP - HALF + n;
        if (j < 0) j = -j;
        const float v = j < voiced ? samples[j] : 0.0f;
        x[fi][n] = v * hann[n];
    }
    for (int i = t; i < n_weights; i += blockDim.x) w[i] = weights[i];
    __syncthreads();

    for (int k = t; k < N_BINS; k += blockDim.x) {
        float re[FT], im[FT];
#pragma unroll
        for (int fi = 0; fi < FT; ++fi) { re[fi] = 0.0f; im[fi] = 0.0f; }
        for (int n = 0; n < N_FFT; ++n) {
            const float c = cosb[n * N_BINS + k], s = sinb[n * N_BINS + k];
#pragma unroll
            for (int fi = 0; fi < FT; ++fi) {
                re[fi] = fmaf(x[fi][n], c, re[fi]);
                im[fi] = fmaf(x[fi][n], s, im[fi]);
            }
        }
#pragma unroll
        for (int fi = 0; fi < FT; ++fi) power[fi][k] = re[fi] * re[fi] + im[fi] * im[fi];
    }
    __syncthreads();

    unsigned local = 0u;
    for (int i = t; i < FT * n_mels; i += blockDim.x) {
        const int fi = i / n_mels, m = i - fi * n_mels, f = f0 + fi;
        if (f >= n_active) continue;
        const int off = spans[3 * m], start = spans[3 * m + 1], count = spans[3 * m + 2];
        float acc = 0.0f;
        for (int q = 0; q < count; ++q) acc = fmaf(w[off + q], power[fi][start + q], acc);
        const float v = log10f(fmaxf(acc, 1e-10f));
        logmel[m * stride + f] = v;
        local = max(local, key_of(v));
    }
    atomicMax(&block_top, local);
    __syncthreads();
    if (t == 0) atomicMax(top, block_top);
}

__device__ __forceinline__ float finish(
    const float* logmel, int stride, int n_active, int n_out, const unsigned* top, int i)
{
    const float floor_ = log10f(1e-10f);
    const float hi = fmaxf(float_of(*top), floor_);
    const int m = i / n_out, f = i - m * n_out;
    const float v = f < n_active ? logmel[m * stride + f] : floor_;
    return (fmaxf(v, hi - 8.0f) + 4.0f) / 4.0f;
}

extern "C" __global__ void mel_finish_f32(
    const float* __restrict__ logmel, int stride, int n_active, int n_mels, int n_out,
    const unsigned* __restrict__ top, float* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_mels * n_out) out[i] = finish(logmel, stride, n_active, n_out, top, i);
}

extern "C" __global__ void mel_finish_f16(
    const float* __restrict__ logmel, int stride, int n_active, int n_mels, int n_out,
    const unsigned* __restrict__ top, unsigned short* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_mels * n_out) {
        unsigned short h;
        const float v = finish(logmel, stride, n_active, n_out, top, i);
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
        out[i] = h;
    }
}
"""


class GpuMelError(RuntimeError):
    """The GPU mel kernels could not be built or loaded."""


def _dcheck(result: Any) -> Any:
    """Unwrap a cuda driver ``(err, *values)`` result, raising on failure."""
    err, *values = result
    if err != driver.CUresult.CUDA_SUCCESS:
        _, name = driver.cuGetErrorName(err)
        raise GpuMelError(f"CUDA driver error {int(err)}: {name!r}")
    if not values:
        return None
    return values[0] if len(values) == 1 else tuple(values)


def _compute_capability() -> tuple[int, int]:
    dev = check(cudart.cudaGetDevice())
    attr = cudart.cudaDeviceAttr
    major = check(
        cudart.cudaDeviceGetAttribute(attr.cudaDevAttrComputeCapabilityMajor, dev)
    )
    minor = check(
        cudart.cudaDeviceGetAttribute(attr.cudaDevAttrComputeCapabilityMinor, dev)
    )
    return int(major), int(minor)


def _compile(arch: int) -> tuple[bytes, str]:
    """Compile the kernels for ``sm_<arch>``; returns (image, kind).

    A GPU newer than this NVRTC gets PTX for the newest architecture NVRTC
    knows, which the driver JIT-compiles forward.
    """
    nvrtc: Any = importlib.import_module("cuda.bindings.nvrtc")

    def ncheck(result: Any) -> Any:
        err, *values = result
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise GpuMelError(f"NVRTC error {int(err)}")
        return values[0] if len(values) == 1 else tuple(values) if values else None

    supported = [int(a) for a in ncheck(nvrtc.nvrtcGetSupportedArchs())]
    if arch in supported:
        option, kind = f"--gpu-architecture=sm_{arch}", "cubin"
    else:
        older = [a for a in supported if a <= arch]
        if supported and not older:
            raise GpuMelError(f"NVRTC supports no architecture at or below sm_{arch}")
        newest = max(older) if older else arch
        option, kind = f"--gpu-architecture=compute_{newest}", "ptx"
    prog = ncheck(nvrtc.nvrtcCreateProgram(_SOURCE.encode(), b"mel.cu", 0, [], []))
    try:
        opts = [option.encode(), b"--std=c++17"]
        err, *_ = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            size = ncheck(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * size
            ncheck(nvrtc.nvrtcGetProgramLog(prog, log))
            raise GpuMelError(
                f"mel kernel compile failed: {log.decode(errors='replace')}"
            )
        if kind == "cubin":
            size = ncheck(nvrtc.nvrtcGetCUBINSize(prog))
            image = b" " * size
            ncheck(nvrtc.nvrtcGetCUBIN(prog, image))
        else:
            size = ncheck(nvrtc.nvrtcGetPTXSize(prog))
            image = b" " * size
            ncheck(nvrtc.nvrtcGetPTX(prog, image))
    finally:
        ncheck(nvrtc.nvrtcDestroyProgram(prog))
    return image, kind


def _load_library(image: bytes) -> Any:
    return _dcheck(driver.cuLibraryLoadData(image, None, None, 0, None, None, 0))


def _cache_path(arch: int, cache_dir: Path) -> Path:
    digest = hashlib.sha256(_SOURCE.encode()).hexdigest()[:16]
    return cache_dir / f"whisper-mel-sm{arch}-{digest}.cubin"


def prepare_mel_cache(cache_dir: Path) -> None:
    """Compile once in the builder so a fresh server can skip loading NVRTC."""
    major, minor = _compute_capability()
    arch = major * 10 + minor
    if _cache_path(arch, cache_dir).is_file():
        return  # The server already validates the image and repairs bad entries.
    library, source = _cached_image(arch, cache_dir)
    _dcheck(driver.cuLibraryUnload(library))
    logger.info("Prepared GPU mel kernels for sm%d (%s)", arch, source)


def _cached_image(arch: int, cache_dir: Path | None) -> tuple[Any, str]:
    """Load the kernel library, from the on-disk cubin cache when possible."""
    path = _cache_path(arch, cache_dir) if cache_dir else None
    if path is not None and path.is_file():
        try:
            return _load_library(path.read_bytes()), "cache"
        except (OSError, GpuMelError) as err:
            logger.warning("Discarding unreadable mel kernel cache %s: %s", path, err)
            with contextlib.suppress(OSError):
                path.unlink()
    image, kind = _compile(arch)
    library = _load_library(image)
    if path is not None and kind == "cubin":
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        try:
            tmp.write_bytes(image)
            os.replace(tmp, path)
        except OSError as err:
            logger.warning("Could not cache the mel kernels at %s: %s", path, err)
            with contextlib.suppress(OSError):
                tmp.unlink()
    return library, kind


def _sparse_filters(n_mels: int) -> tuple[np.ndarray, np.ndarray]:
    """The filterbank as (spans [n_mels, 3] of offset/start/count, weights)."""
    filters = audio.mel_filters(n_mels)
    spans = np.zeros((n_mels, 3), dtype=np.int32)
    chunks: list[np.ndarray] = []
    offset = 0
    for m in range(n_mels):
        nz = np.flatnonzero(filters[m])
        start, stop = (int(nz[0]), int(nz[-1]) + 1) if nz.size else (0, 0)
        spans[m] = (offset, start, stop - start)
        chunks.append(filters[m, start:stop])
        offset += stop - start
    return spans, np.concatenate(chunks).astype(np.float32)


def _tables() -> np.ndarray:
    """Hann window, then the [N_FFT, N_BINS] DFT cos and sin bases, flat."""
    n = np.arange(audio.N_FFT, dtype=np.int64)[:, None]
    k = np.arange(_N_BINS, dtype=np.int64)[None, :]
    # Reduced mod N_FFT in integers so every angle is exact before cos/sin.
    angle = 2.0 * np.pi * ((n * k) % audio.N_FFT) / audio.N_FFT
    # The DFT is sum x[n] * exp(-i * angle): im accumulates +sin, and only its
    # square is used, so the sign does not matter.
    return np.concatenate(
        [audio._hann_window(), np.cos(angle).ravel(), np.sin(angle).ravel()]
    ).astype(np.float32)


def _params(*args: tuple[Any, type[np.generic]]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Pack kernel arguments as cuLaunchKernel's array of pointers."""
    values = [np.array([v], dtype=t) for v, t in args]
    return np.array([v.ctypes.data for v in values], dtype=np.uint64), values


def _finish_kernel(out_dtype: np.dtype) -> bytes:
    """Name the finishing kernel that writes ``out_dtype`` (fp32 or fp16 engines)."""
    if out_dtype == np.float32:
        return b"mel_finish_f32"
    if out_dtype == np.float16:
        return b"mel_finish_f16"
    raise GpuMelError(f"no GPU mel kernel writes {out_dtype}")


class GpuMel:
    """Computes whisper's 30 s log-mel window on the GPU into a device buffer."""

    def __init__(
        self,
        n_mels: int,
        out_dtype: Any,
        stream: Stream,
        *,
        cache_dir: Path | None = None,
    ) -> None:
        self.n_mels = n_mels
        self.out_dtype = np.dtype(out_dtype)
        finish_name = _finish_kernel(self.out_dtype)  # refuse before touching the GPU
        self.stream = stream
        self._cu_stream = driver.CUstream(stream.handle)
        major, minor = _compute_capability()
        self._buffers: list[DeviceBuffer] = []
        self._library, self.source = _cached_image(major * 10 + minor, cache_dir)
        try:  # from here on a failure unloads the library and frees the buffers
            self._frames = _dcheck(
                driver.cuKernelGetFunction(
                    _dcheck(driver.cuLibraryGetKernel(self._library, b"mel_frames"))
                )
            )
            self._finish = _dcheck(
                driver.cuKernelGetFunction(
                    _dcheck(driver.cuLibraryGetKernel(self._library, finish_name))
                )
            )
            spans, weights = _sparse_filters(n_mels)
            self._n_weights = int(weights.size)
            self._tables = self._upload(_tables())
            self._spans = self._upload(spans)
            self._weights = self._upload(weights)
            self._samples = self._alloc((audio.N_SAMPLES,), np.float32)
            self._logmel = self._alloc((n_mels, _MAX_ACTIVE), np.float32)
            self._top = self._alloc((1,), np.uint32)
            stream.synchronize()
        except BaseException:
            self.close()
            raise

    def _alloc(self, shape: tuple[int, ...], dtype: Any) -> DeviceBuffer:
        buf = DeviceBuffer(shape, dtype)
        self._buffers.append(buf)
        return buf

    def _upload(self, array: np.ndarray) -> DeviceBuffer:
        buf = self._alloc(array.shape, array.dtype)
        buf.upload(array, self.stream)
        return buf

    @property
    def nbytes(self) -> int:
        """Device memory held, in bytes."""
        return sum(buf.nbytes for buf in self._buffers)

    @staticmethod
    def accepts(samples: np.ndarray) -> bool:
        """Whether ``samples`` fits one window (longer audio uses the CPU path)."""
        return samples.ndim == 1 and 0 < samples.shape[0] <= audio.N_SAMPLES

    def __call__(self, samples: np.ndarray, out: DeviceBuffer) -> None:
        """Queue the log-mel of ``samples`` (padded to 30 s) into ``out``.

        ``out`` is [1, n_mels, N_FRAMES] in ``out_dtype``. Stream ordered: the
        samples are staged before this returns, so the caller may drop them.
        """
        if not self.accepts(samples):
            raise ValueError(f"GPU mel takes 1..{audio.N_SAMPLES} samples")
        if out.shape != (1, self.n_mels, audio.N_FRAMES) or out.dtype != self.out_dtype:
            raise ValueError(f"mel output buffer {out.shape} {out.dtype} does not fit")
        host = np.ascontiguousarray(samples, dtype=np.float32)
        voiced = int(host.shape[0])
        n_active = min(-(-(voiced + audio.N_FFT // 2) // audio.HOP_LENGTH), _MAX_ACTIVE)
        handle = self.stream.handle
        check(
            cudart.cudaMemcpyAsync(
                self._samples.ptr,
                host.ctypes.data,
                host.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                handle,
            )
        )
        check(cudart.cudaMemsetAsync(self._top.ptr, 0, 4, handle))
        params, keep = _params(
            (self._samples.ptr, np.uint64),
            (voiced, np.int32),
            (n_active, np.int32),
            (self._tables.ptr, np.uint64),
            (self._spans.ptr, np.uint64),
            (self._weights.ptr, np.uint64),
            (self._n_weights, np.int32),
            (self.n_mels, np.int32),
            (self._logmel.ptr, np.uint64),
            (_MAX_ACTIVE, np.int32),
            (self._top.ptr, np.uint64),
        )
        _dcheck(
            driver.cuLaunchKernel(
                self._frames,
                -(-n_active // _FRAMES_PER_BLOCK),
                1,
                1,
                _BLOCK,
                1,
                1,
                self._n_weights * ctypes.sizeof(ctypes.c_float),
                self._cu_stream,
                params.ctypes.data,
                0,
            )
        )
        total = self.n_mels * audio.N_FRAMES
        params, keep = _params(
            (self._logmel.ptr, np.uint64),
            (_MAX_ACTIVE, np.int32),
            (n_active, np.int32),
            (self.n_mels, np.int32),
            (audio.N_FRAMES, np.int32),
            (self._top.ptr, np.uint64),
            (out.ptr, np.uint64),
        )
        _dcheck(
            driver.cuLaunchKernel(
                self._finish,
                -(-total // _BLOCK),
                1,
                1,
                _BLOCK,
                1,
                1,
                0,
                self._cu_stream,
                params.ctypes.data,
                0,
            )
        )
        del keep

    def close(self) -> None:
        """Free the device buffers and unload the kernels; safe to call twice."""
        if self._buffers:  # queued launches may still read them
            self.stream.synchronize()
        for buf in self._buffers:
            buf.free()
        self._buffers.clear()
        library, self._library = getattr(self, "_library", None), None
        if library is not None:
            _dcheck(driver.cuLibraryUnload(library))
