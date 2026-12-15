"""Torch-free TensorRT runtime: engines, device buffers and the decode step.

Everything here talks to the GPU through ``cuda.bindings.runtime`` (cuda-python)
and TensorRT's own Python bindings, so a server that only *runs* engines never
has to import torch. It mirrors the torch runtime step for step:

- :class:`EngineSet` deserializes every engine of a checkpoint and gives all of
  their execution contexts one shared scratch buffer, sized to the largest
  engine (the engines run one after another on one stream, so they never need
  their activation memory at the same time). That is what torch2trt's
  ``SharedDeviceMemory`` does today.
- :class:`AudioEncoder` turns a log-mel window into encoder features.
- :class:`GraphDecoder` is :class:`whisper_trt._decoder.TextDecoderTRTKVGraph`
  without torch: same static buffers, same bindings, same prime / begin /
  issue / collect API, and the step engine replayed from a captured CUDA graph.

The one structural difference from the torch decoder is where the position
lives. The torch graph advances ``pos`` and scatters the new K/V into the
cache with kernels (``index_copy_``, ``add_``) that read the position from
device memory at replay time. Plain CUDA has no such kernels without compiling
one, and a memcpy's addresses are fixed when it is captured. So the graph here
holds only what never moves (the engine enqueue and the token feedback copy),
and each step wraps it in two small copies whose addresses depend on the
position: ``pos`` is set from a device-resident table of positions before the
replay, and the new K/V row is scattered into the cache after it. Both are
queued on the same stream without waiting, so up to two steps can still be in
flight.
"""

from __future__ import annotations

import ctypes
import importlib
import logging
import math
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .ckpt import Checkpoint
from .device import import_tensorrt
from .errors import EngineContextError, IncompatibleEngineError

logger = logging.getLogger(__name__)

# cuda-bindings ships its modules compiled, with no type stubs, so a static
# import gives the type checker nothing to check against anyway.
cudart: Any = importlib.import_module("cuda.bindings.runtime")

_trt_module: tuple[Any, str] = import_tensorrt()
# trt stays Any because TensorRT stubs vary across installs.
trt: Any = _trt_module[0]
TRT_MODULE: str = _trt_module[1]

TRT_IS_LEAN: bool = TRT_MODULE == "tensorrt_lean"


def lean_incompatibility(meta: Mapping[str, Any], lean: bool) -> str | None:
    """Why the lean runtime can't load engines built with this checkpoint ``meta``, else None.

    None when ``lean`` is False, or when meta["builder_flags"] is a list containing
    "VERSION_COMPATIBLE". Otherwise a message: the checkpoint's engines were built
    without VERSION_COMPATIBLE, which tensorrt_lean cannot deserialize; delete the
    cached checkpoint so it is rebuilt, or install the full tensorrt runtime.
    """
    if not lean:
        return None
    flags = meta.get("builder_flags")
    if isinstance(flags, list) and "VERSION_COMPATIBLE" in flags:
        return None
    return (
        "Checkpoint engines were built without VERSION_COMPATIBLE, which "
        "tensorrt_lean cannot deserialize; delete the cached checkpoint so it "
        "is rebuilt, or install the full tensorrt runtime."
    )


_SUCCESS = cudart.cudaError_t.cudaSuccess
_H2D = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
_D2H = cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
_D2D = cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice

# Checkpoint engine names, as written by the builder in model.py.
ENCODER = "audio_encoder"
CROSS_KV = "cross_kv"
PREFILL = "prefill"
STEP = "decoder_step_graph"
POS_EMBED_ARRAY = "audio_encoder.positional_embedding"


class CudaError(RuntimeError):
    """A CUDA runtime call returned an error code."""


def check(result: Any) -> Any:
    """Unwrap a cuda-python ``(err, *values)`` result, raising on failure.

    Returns ``None`` for calls with no outputs, the value for one output and a
    tuple for several.
    """
    err, *values = result
    if err != _SUCCESS:
        _, name = cudart.cudaGetErrorName(err)
        raise CudaError(f"CUDA error {int(err)}: {name.decode(errors='replace')}")
    if not values:
        return None
    return values[0] if len(values) == 1 else tuple(values)


def _handle(obj: Any) -> int:
    """The raw address of a cuda-python handle (stream, event, ...)."""
    return int(obj)


def trt_to_numpy(dtype: Any) -> np.dtype[Any]:
    """Map a TensorRT data type to the numpy dtype with the same layout."""
    if dtype == trt.DataType.BF16:
        import ml_dtypes

        return np.dtype(ml_dtypes.bfloat16)
    return np.dtype(trt.nptype(dtype))


# -- memory -------------------------------------------------------------------
class DeviceBuffer:
    """A contiguous device allocation with a fixed numpy shape and dtype."""

    def __init__(self, shape: Iterable[int], dtype: Any) -> None:
        self.shape = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)
        self.nbytes = math.prod(self.shape) * self.dtype.itemsize
        # cudaMalloc(0) returns a null pointer, which TensorRT rejects as an
        # address even for an empty tensor.
        self.ptr: int = int(check(cudart.cudaMalloc(max(self.nbytes, 1))))

    def offset(self, elements: int) -> int:
        """Device address ``elements`` items past the start."""
        return self.ptr + elements * self.dtype.itemsize

    def upload(self, array: np.ndarray, stream: Stream) -> None:
        """Copy a host array of the same size in (stream ordered).

        From pageable memory the runtime stages the bytes before returning, so
        the caller may drop ``array`` as soon as this returns.
        """
        host = np.ascontiguousarray(array, dtype=self.dtype)
        if host.nbytes != self.nbytes:
            raise ValueError(f"upload of {host.nbytes} bytes into {self.nbytes}")
        check(
            cudart.cudaMemcpyAsync(
                self.ptr, host.ctypes.data, self.nbytes, _H2D, stream.handle
            )
        )

    def download(self, stream: Stream) -> np.ndarray:
        """Copy the buffer out and wait for it (synchronizes the stream)."""
        host = np.empty(self.shape, dtype=self.dtype)
        check(
            cudart.cudaMemcpyAsync(
                host.ctypes.data, self.ptr, self.nbytes, _D2H, stream.handle
            )
        )
        stream.synchronize()
        return host

    def zero(self, stream: Stream) -> None:
        """Fill with zero bytes (stream ordered)."""
        check(cudart.cudaMemsetAsync(self.ptr, 0, self.nbytes, stream.handle))

    def free(self) -> None:
        """Release the allocation; safe to call twice."""
        if self.ptr:
            check(cudart.cudaFree(self.ptr))
            self.ptr = 0


class PinnedArray:
    """A numpy array backed by page-locked host memory (async-copy safe)."""

    def __init__(self, shape: Iterable[int], dtype: Any) -> None:
        dt = np.dtype(dtype)
        shape = tuple(int(s) for s in shape)
        nbytes = max(math.prod(shape) * dt.itemsize, 1)
        self.ptr: int = int(
            check(cudart.cudaHostAlloc(nbytes, cudart.cudaHostAllocDefault))
        )
        raw = (ctypes.c_byte * nbytes).from_address(self.ptr)
        self.array: np.ndarray = np.frombuffer(
            raw, dtype=dt, count=math.prod(shape)
        ).reshape(shape)

    def free(self) -> None:
        """Release the pinned allocation; the array must no longer be used."""
        if self.ptr:
            check(cudart.cudaFreeHost(self.ptr))
            self.ptr = 0


class Stream:
    """A non-blocking CUDA stream."""

    def __init__(self) -> None:
        self._stream = check(
            cudart.cudaStreamCreateWithFlags(cudart.cudaStreamNonBlocking)
        )
        self.handle: int = _handle(self._stream)

    def synchronize(self) -> None:
        """Block until everything queued so far has finished."""
        check(cudart.cudaStreamSynchronize(self._stream))

    def destroy(self) -> None:
        """Destroy the stream; safe to call twice."""
        if self.handle:
            check(cudart.cudaStreamDestroy(self._stream))
            self.handle = 0


class Event:
    """A CUDA event without timing, for host waits on stream progress."""

    def __init__(self) -> None:
        self._event: Any = check(
            cudart.cudaEventCreateWithFlags(cudart.cudaEventDisableTiming)
        )

    def record(self, stream: Stream) -> None:
        """Mark the current end of ``stream``."""
        check(cudart.cudaEventRecord(self._event, stream.handle))

    def synchronize(self) -> None:
        """Block until the recorded work has finished."""
        check(cudart.cudaEventSynchronize(self._event))

    def destroy(self) -> None:
        """Destroy the event; safe to call twice."""
        if self._event is not None:
            check(cudart.cudaEventDestroy(self._event))
            self._event = None


def copy_d2d(dst: int, src: int, nbytes: int, stream: Stream) -> None:
    """Queue a device-to-device copy."""
    check(cudart.cudaMemcpyAsync(dst, src, nbytes, _D2D, stream.handle))


def copy_rows(
    dst: int,
    dst_pitch: int,
    src: int,
    src_pitch: int,
    width: int,
    rows: int,
    stream: Stream,
) -> None:
    """Queue a strided device-to-device copy of ``rows`` rows of ``width`` bytes."""
    check(
        cudart.cudaMemcpy2DAsync(
            dst, dst_pitch, src, src_pitch, width, rows, _D2D, stream.handle
        )
    )


class Graph:
    """A captured and instantiated CUDA graph."""

    def __init__(self, stream: Stream, body: Any) -> None:
        check(
            cudart.cudaStreamBeginCapture(
                stream.handle, cudart.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal
            )
        )
        try:
            body()
        except BaseException:
            # End the capture even when the body failed, or the stream stays in
            # capture mode and every later call on it errors. Its own error (the
            # capture is invalidated by then) must not hide the body's.
            err, graph = cudart.cudaStreamEndCapture(stream.handle)
            if err == cudart.cudaError_t.cudaSuccess:
                cudart.cudaGraphDestroy(graph)
            raise
        graph = check(cudart.cudaStreamEndCapture(stream.handle))
        try:
            self._exec: Any = check(cudart.cudaGraphInstantiate(graph, 0))
        finally:
            check(cudart.cudaGraphDestroy(graph))

    def launch(self, stream: Stream) -> None:
        """Replay the captured work on ``stream``."""
        check(cudart.cudaGraphLaunch(self._exec, stream.handle))

    def destroy(self) -> None:
        """Release the instantiated graph; safe to call twice."""
        if self._exec is not None:
            check(cudart.cudaGraphExecDestroy(self._exec))
            self._exec = None


# -- engines ------------------------------------------------------------------
class Engine:
    """One deserialized engine and its execution context."""

    def __init__(
        self,
        name: str,
        engine: Any,
        context: Any,
        input_names: Sequence[str],
        output_names: Sequence[str],
    ) -> None:
        self.name = name
        self.engine = engine
        self.context = context
        self.input_names = list(input_names)
        self.output_names = list(output_names)
        self.tensor_names = {
            engine.get_tensor_name(i) for i in range(engine.num_io_tensors)
        }

    def dtype(self, tensor: str) -> np.dtype[Any]:
        """The numpy dtype of one I/O tensor."""
        return trt_to_numpy(self.engine.get_tensor_dtype(tensor))

    def bind(
        self, tensor: str, buffer: DeviceBuffer, shape: Sequence[int] | None = None
    ) -> None:
        """Point a tensor at ``buffer``; inputs also get ``shape`` (or the buffer's).

        TensorRT's setters return False instead of raising, and ignoring that
        is how a rejected shape turns into silent corruption.
        """
        if self.engine.get_tensor_mode(tensor) == trt.TensorIOMode.INPUT:
            dims = tuple(buffer.shape if shape is None else shape)
            if not self.context.set_input_shape(tensor, dims):
                raise RuntimeError(
                    f"TensorRT rejected shape {dims} for '{self.name}.{tensor}'."
                )
        if not self.context.set_tensor_address(tensor, buffer.ptr):
            raise RuntimeError(
                f"TensorRT rejected the address for '{self.name}.{tensor}'."
            )

    def output_shape(self, tensor: str) -> tuple[int, ...]:
        """An output's shape for the input shapes bound so far."""
        return tuple(self.context.get_tensor_shape(tensor))

    def execute(self, stream: Stream) -> None:
        """Enqueue one run on ``stream``."""
        if not self.context.execute_async_v3(stream.handle):
            raise RuntimeError(f"TensorRT failed to enqueue the '{self.name}' engine.")


def _scratch_size(engine: Any) -> int:
    size = getattr(engine, "device_memory_size_v2", None)
    return int(engine.device_memory_size if size is None else size)


def _user_managed_context(engine: Any) -> Any:
    """Create a context that does not allocate its own activation memory."""
    strategy = trt.ExecutionContextAllocationStrategy.USER_MANAGED
    make_config = getattr(engine, "create_runtime_config", None)
    if make_config is not None:
        config = make_config()
        config.set_execution_context_allocation_strategy(strategy)
        return engine.create_execution_context(config)
    return engine.create_execution_context(strategy)


def _bind_scratch(context: Any, ptr: int, size: int) -> None:
    setter = getattr(context, "set_device_memory_v2", None)
    if setter is not None:
        setter(ptr, size)
    else:
        context.device_memory = ptr


class EngineSet:
    """All engines of one checkpoint, sharing a single scratch buffer."""

    def __init__(
        self, engines: dict[str, Engine], scratch: DeviceBuffer, runtime: Any
    ) -> None:
        self.engines = engines
        self.scratch = scratch
        # The runtime must outlive every engine it deserialized.
        self._runtime = runtime

    @classmethod
    def load(cls, ck: Checkpoint, names: Iterable[str]) -> EngineSet:
        """Deserialize ``names`` out of ``ck``, one mmapped plan at a time."""
        reason = lean_incompatibility(ck.meta, TRT_IS_LEAN)
        if reason is not None:
            raise IncompatibleEngineError(reason)
        trt_logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(trt_logger)
        loaded: list[tuple[str, Any]] = []
        for name in names:
            with ck.engine_bytes(name) as plan:
                engine = runtime.deserialize_cuda_engine(plan)
            if engine is None:
                raise IncompatibleEngineError(
                    f"Failed to deserialize the '{name}' TensorRT engine on this "
                    "device; the cached plan is incompatible or corrupt and must be "
                    "rebuilt. See the TensorRT log above for the exact cause."
                )
            loaded.append((name, engine))
        size = max((_scratch_size(e) for _, e in loaded), default=0)
        scratch = DeviceBuffer((size,), np.uint8)
        engines: dict[str, Engine] = {}
        for name, engine in loaded:
            context = _user_managed_context(engine)
            if context is None:
                scratch.free()
                raise EngineContextError(
                    f"Deserialized the '{name}' TensorRT engine but could not create "
                    "an execution context for it, which normally means the GPU is "
                    "out of memory. Free VRAM on this device and start again."
                )
            _bind_scratch(context, scratch.ptr, size)
            info = ck.engines[name]
            engines[name] = Engine(
                name, engine, context, info.input_names, info.output_names
            )
        return cls(engines, scratch, runtime)

    def __getitem__(self, name: str) -> Engine:
        return self.engines[name]

    def get(self, name: str) -> Engine | None:
        """The named engine, or None when it was not loaded."""
        return self.engines.get(name)

    def close(self) -> None:
        """Release the contexts, engines and scratch; safe to call twice.

        Contexts go before their engines and engines before the runtime,
        the order TensorRT requires. Nothing may run on them afterwards.
        """
        for engine in self.engines.values():
            engine.context = None
        for engine in self.engines.values():
            engine.engine = None
        self.engines.clear()
        self.scratch.free()
        self._runtime = None


# -- encoder ------------------------------------------------------------------
class AudioEncoder:
    """Runs the encoder engine on one log-mel window."""

    def __init__(
        self, engine: Engine, positional_embedding: np.ndarray, stream: Stream
    ) -> None:
        self.engine = engine
        self.stream = stream
        self._mel_name, self._pos_name = engine.input_names[:2]
        self._out_name = engine.output_names[0]
        self._table = np.asarray(positional_embedding)
        self._pos: DeviceBuffer | None = None
        self._mel: DeviceBuffer | None = None
        self.output: DeviceBuffer | None = None

    def _bind(self, mel: DeviceBuffer, pos: DeviceBuffer, out: DeviceBuffer) -> None:
        self.engine.bind(self._mel_name, mel)
        self.engine.bind(self._pos_name, pos)
        self.engine.bind(self._out_name, out)

    @property
    def mel_dtype(self) -> np.dtype:
        """The dtype the engine takes its log-mel input in."""
        return np.dtype(self.engine.dtype(self._mel_name))

    def _setup(self, shape: tuple[int, ...], n_audio_ctx: int) -> None:
        """Size the buffers for a ``shape`` mel; publishes them only once all succeed.

        The old buffers are dropped first, so a failure leaves no buffers and
        the next call, whatever its shape, runs the setup again.
        """
        for buf in (self._mel, self._pos, self.output):
            if buf is not None:
                buf.free()
        self._mel = self._pos = self.output = None
        made: list[DeviceBuffer] = []
        try:
            mel_buf = DeviceBuffer(shape, self.mel_dtype)
            made.append(mel_buf)
            table = self._table[-n_audio_ctx:]
            pos = DeviceBuffer(table.shape, self.engine.dtype(self._pos_name))
            made.append(pos)
            pos.upload(table, self.stream)
            # Binding the inputs fixes their shapes, which the output shape
            # query needs.
            self.engine.bind(self._mel_name, mel_buf)
            self.engine.bind(self._pos_name, pos)
            out_shape = self.engine.output_shape(self._out_name)
            out = DeviceBuffer(out_shape, self.engine.dtype(self._out_name))
            made.append(out)
        except BaseException:
            self.stream.synchronize()
            for buf in made:
                buf.free()
            raise
        self._mel, self._pos, self.output = mel_buf, pos, out

    def encode(self, mel: np.ndarray) -> DeviceBuffer:
        """Encode ``mel`` [1, n_mels, n_frames]; returns the static feature buffer.

        The buffer is reused by the next call, so consume it (``compute_cross_kv``)
        first. Buffers are sized on the first call and re-made only when the
        window size changes.
        """
        mel = np.ascontiguousarray(mel, dtype=self.mel_dtype)
        if mel.ndim == 2:
            mel = mel[None]
        self.input_buffer(mel.shape).upload(mel, self.stream)
        return self.run()

    def input_buffer(self, shape: tuple[int, ...]) -> DeviceBuffer:
        """The device buffer :meth:`run` reads the [1, n_mels, n_frames] mel from.

        Sized (or re-sized) for ``shape`` here, so a caller can write the mel
        straight into it on the GPU instead of uploading it via :meth:`encode`.
        """
        shape = tuple(shape)
        if self._mel is None or self._mel.shape != shape:
            self._setup(shape, shape[2] // 2)
        assert self._mel is not None
        return self._mel

    def run(self) -> DeviceBuffer:
        """Encode whatever :meth:`input_buffer` holds; see :meth:`encode`."""
        if self._mel is None or self._pos is None or self.output is None:
            raise RuntimeError("run() before input_buffer()")
        # The context belongs to the engine set, so rebind on every call in
        # case another encoder on the same engine bound its own buffers.
        self._bind(self._mel, self._pos, self.output)
        self.engine.execute(self.stream)
        return self.output

    def close(self) -> None:
        """Free the device buffers after the stream drains; safe to call twice."""
        if self.stream.handle:
            self.stream.synchronize()
        for buf in (self._mel, self._pos, self.output):
            if buf is not None:
                buf.free()
        self._mel = self._pos = self.output = None


# -- decoder ------------------------------------------------------------------
@dataclass
class PrefillResult:
    """What priming the cache from the prompt yields (host-side values)."""

    next_token: int
    logits: np.ndarray  # float32, logits after the last prompt token
    sot_logits: np.ndarray  # float32, logits after the first (SOT) token


class GraphDecoder:
    """KV-cached greedy decoder whose step engine replays from a CUDA graph.

    See :class:`whisper_trt._decoder.TextDecoderTRTKVGraph` for the design; the
    API and the semantics are the same, with host results as numpy arrays.
    """

    def __init__(
        self,
        engines: EngineSet,
        *,
        n_vocab: int,
        n_layers: int,
        n_state: int,
        n_audio_ctx: int,
        capacity: int,
        stream: Stream,
        use_graph: bool = True,
    ) -> None:
        self.cross_kv_engine = engines[CROSS_KV]
        self.prefill_engine = engines.get(PREFILL)
        self.step_engine = engines[STEP]
        self.n_vocab = n_vocab
        self.n_layers = n_layers
        self.n_state = n_state
        self.n_audio_ctx = n_audio_ctx
        self.capacity = int(capacity)
        self.stream = stream
        self._graph: Graph | None = None
        self._capture_failed = not use_graph
        self._host_pos = 0
        self._pending: deque[int] = deque()
        self._readback_next = 0
        self._readback: list[tuple[PinnedArray, Event]] = []
        try:
            self._allocate()
        except BaseException:
            self.close()  # frees whatever _allocate got to before it failed
            raise

    def _allocate(self) -> None:
        step = self.step_engine
        if "token" not in step.tensor_names:
            raise RuntimeError(
                "This CUDA-graph decoder engine predates the fused step engine "
                "(kvgraph2); delete the checkpoint so it is rebuilt."
            )
        cap, n_l, n_s = self.capacity, self.n_layers, self.n_state
        self._cache = DeviceBuffer((2, n_l, 1, cap, n_s), step.dtype("self_kv"))
        self._cross = DeviceBuffer(
            (2, n_l, 1, self.n_audio_ctx, n_s), step.dtype("cross_kv")
        )
        self._new_kv = DeviceBuffer((2, n_l, 1, 1, n_s), step.dtype("new_self_kv"))
        self._pos = DeviceBuffer((1,), step.dtype("pos"))
        self._token = DeviceBuffer((1, 1), step.dtype("token"))
        # Separate from _token: TensorRT cannot bind one buffer as both an
        # input and an output, so the prediction is copied across after.
        self._next_token = DeviceBuffer((1, 1), step.dtype("next_token"))
        self._logits = DeviceBuffer((1, 1, self.n_vocab), step.dtype("logits"))
        # Every position a step can be at, resident on the device, so setting
        # ``pos`` before a replay is a device copy that needs no host wait.
        self._positions = DeviceBuffer((cap + 1,), self._pos.dtype)
        self._positions.upload(np.arange(cap + 1, dtype=self._pos.dtype), self.stream)
        # Prompt token ids for the stepwise prefill, same reason.
        self._prompt = DeviceBuffer((cap,), self._token.dtype)

        self._bind_step()

        token_dtype = self._token.dtype
        # One pair at a time into self._readback, so close() reaches every
        # pair made before a failure.
        for _ in range(2):
            host = PinnedArray((1,), token_dtype)
            try:
                event = Event()
            except BaseException:
                host.free()
                raise
            self._readback.append((host, event))
        self._sot = PinnedArray((1, 1, self.n_vocab), self._logits.dtype)

        if self.prefill_engine is not None:
            pre = self.prefill_engine
            if "tokens" not in pre.tensor_names:
                raise RuntimeError(
                    "The loaded prefill engine predates the fused token-id prefill; "
                    "delete the cached engine checkpoint so it is rebuilt."
                )
            self._prefill_tokens = DeviceBuffer((1, cap), pre.dtype("tokens"))
            self._prefill_kv = DeviceBuffer(
                (2, n_l, 1, cap, n_s), pre.dtype(pre.output_names[1])
            )
            self._prefill_next = DeviceBuffer((1, 1), pre.dtype(pre.output_names[0]))
            self._prefill_logits = DeviceBuffer(
                (1, 1, self.n_vocab), pre.dtype(pre.output_names[2])
            )
            self._prefill_sot = DeviceBuffer(
                (1, 1, self.n_vocab), pre.dtype(pre.output_names[3])
            )

    # -- the step --------------------------------------------------------------
    def _bind_step(self) -> None:
        """Point the step engine at this decoder's buffers.

        Repeated per utterance: the context belongs to the engine set, so any
        other decoder built on it rebinds it to its own buffers, and a graph
        captured then would read and write those instead.
        """
        step = self.step_engine
        step.bind("token", self._token)
        step.bind("pos", self._pos)
        step.bind("self_kv", self._cache)
        step.bind("cross_kv", self._cross)
        step.bind("next_token", self._next_token)
        step.bind("new_self_kv", self._new_kv)
        step.bind("logits", self._logits)

    def _graph_body(self) -> None:
        """The position-independent part of a step: the graph's content."""
        self.step_engine.execute(self.stream)
        copy_d2d(self._token.ptr, self._next_token.ptr, self._token.nbytes, self.stream)

    def _run_step(self, position: int) -> None:
        """Queue one full step at ``position`` (no host wait)."""
        copy_d2d(
            self._pos.ptr,
            self._positions.offset(position),
            self._pos.nbytes,
            self.stream,
        )
        if self._graph is not None:
            self._graph.launch(self.stream)
        else:
            self._graph_body()
        self._scatter(position, self._new_kv.ptr, src_len=1, length=1)

    def _scatter(self, position: int, src: int, *, src_len: int, length: int) -> None:
        """Copy ``length`` positions of a [2, L, 1, src_len, S] K/V tensor into the cache."""
        row = self.n_state * self._cache.dtype.itemsize
        copy_rows(
            self._cache.ptr + position * row,
            self.capacity * row,
            src,
            src_len * row,
            length * row,
            2 * self.n_layers,
            self.stream,
        )

    def _ensure_graph(self) -> None:
        """Capture the step graph on first use (dirties the loop state)."""
        if self._graph is not None or self._capture_failed:
            return
        try:
            # TensorRT defers some setup to the first enqueue, which must not
            # happen inside a capture, so run the body a few times first.
            copy_d2d(self._pos.ptr, self._positions.ptr, self._pos.nbytes, self.stream)
            for _ in range(3):
                self._graph_body()
            self.stream.synchronize()
            self._graph = Graph(self.stream, self._graph_body)
            self.stream.synchronize()
        except Exception as err:
            self._graph = None
            self._capture_failed = True
            logger.warning(
                "CUDA graph capture failed (%s); falling back to per-step enqueue. "
                "Decoding is correct but slower; pass --no-cuda-graphs to skip this "
                "attempt.",
                err,
            )

    # -- per utterance ----------------------------------------------------------
    def compute_cross_kv(self, features: DeviceBuffer) -> DeviceBuffer:
        """Project encoder features into the static cross-K/V buffer."""
        engine = self.cross_kv_engine
        in_name, out_name = engine.input_names[0], engine.output_names[0]
        if features.dtype != engine.dtype(in_name):
            raise RuntimeError(
                f"Encoder output is {features.dtype}, cross-K/V input expects "
                f"{engine.dtype(in_name)}."
            )
        engine.bind(in_name, features)
        if engine.output_shape(out_name) != self._cross.shape:
            raise RuntimeError(
                f"cross-K/V output {engine.output_shape(out_name)} does not match "
                f"the decoder buffer {self._cross.shape}."
            )
        engine.bind(out_name, self._cross)
        engine.execute(self.stream)
        return self._cross

    def prime(self, prompt_ids: Sequence[int]) -> PrefillResult:
        """Prime the cache from the prompt and leave the decoder ready to step.

        ``compute_cross_kv`` must have run for this utterance first.
        """
        if self.prefill_engine is None:
            return self.prefill_by_steps(prompt_ids)
        return self._prefill(prompt_ids)

    def _check_prompt(self, prompt_ids: Sequence[int]) -> int:
        n = len(prompt_ids)
        if not n:
            raise ValueError("prefill needs at least one prompt token.")
        if n >= self.capacity:
            raise ValueError(
                f"prompt of {n} tokens leaves no room in a {self.capacity} cache."
            )
        return n

    def _prefill(self, prompt_ids: Sequence[int]) -> PrefillResult:
        n = self._check_prompt(prompt_ids)
        pre = self.prefill_engine
        assert pre is not None
        names = pre.output_names
        self._prefill_tokens.upload(
            np.resize(
                np.asarray(prompt_ids, dtype=self._prefill_tokens.dtype),
                (1, self.capacity),
            ),
            self.stream,
        )
        pre.bind("tokens", self._prefill_tokens, shape=(1, n))
        pre.bind(pre.input_names[1], self._cross)
        pre.bind(names[0], self._prefill_next)
        pre.bind(names[1], self._prefill_kv)
        pre.bind(names[2], self._prefill_logits)
        pre.bind(names[3], self._prefill_sot)
        kv_shape = pre.output_shape(names[1])
        want = (2, self.n_layers, 1, n, self.n_state)
        if kv_shape != want or self._prefill_kv.dtype != self._cache.dtype:
            raise RuntimeError(
                f"prefill K/V output {kv_shape} {self._prefill_kv.dtype} does not "
                f"match the cache layout {want} {self._cache.dtype}."
            )
        pre.execute(self.stream)
        next_token = int(self._prefill_next.download(self.stream).reshape(-1)[0])
        logits = self._prefill_logits.download(self.stream).astype(np.float32)
        sot = self._prefill_sot.download(self.stream).astype(np.float32)
        # The prefill engine's self_kv output is [2, L, 1, n, S], contiguous.
        self.begin_from(self._prefill_kv.ptr, n, next_token)
        return PrefillResult(next_token, logits, sot)

    def begin_from(self, prompt_kv: int, prompt_len: int, first_token: int) -> None:
        """Reset the loop state for a new utterance from a primed prompt K/V.

        ``prompt_kv`` is the device address of a contiguous [2, L, 1,
        prompt_len, S] tensor of the cache's dtype.
        """
        self._bind_step()
        self._ensure_graph()
        self._cache.zero(self.stream)
        self._scatter(0, prompt_kv, src_len=prompt_len, length=prompt_len)
        self._token.upload(
            np.full((1, 1), first_token, dtype=self._token.dtype), self.stream
        )
        self._host_pos = prompt_len
        self._pending.clear()

    def prefill_by_steps(self, prompt_ids: Sequence[int]) -> PrefillResult:
        """Prime the cache by running the prompt through the step engine."""
        n = self._check_prompt(prompt_ids)
        self._bind_step()
        self._ensure_graph()
        self._cache.zero(self.stream)
        self._prompt.upload(
            np.resize(np.asarray(prompt_ids, dtype=self._prompt.dtype), self.capacity),
            self.stream,
        )
        for i in range(n):
            copy_d2d(
                self._token.ptr, self._prompt.offset(i), self._token.nbytes, self.stream
            )
            self._run_step(i)
            if i == 0:
                check(
                    cudart.cudaMemcpyAsync(
                        self._sot.ptr,
                        self._logits.ptr,
                        self._logits.nbytes,
                        _D2H,
                        self.stream.handle,
                    )
                )
        logits = self._logits.download(self.stream).astype(np.float32)
        next_token = int(self._token.download(self.stream).reshape(-1)[0])
        self._host_pos = n
        self._pending.clear()
        return PrefillResult(next_token, logits, self._sot.array.astype(np.float32))

    # -- stepping ---------------------------------------------------------------
    def can_step(self) -> bool:
        """True while the fixed-capacity cache still has room."""
        return self._host_pos < self.capacity

    def pending(self) -> int:
        """How many issued steps have not been collected yet."""
        return len(self._pending)

    def issue(self) -> None:
        """Queue one step and an async readback of the token it predicts."""
        if len(self._pending) >= len(self._readback):
            raise RuntimeError("collect() a token before issuing a third step.")
        if not self.can_step():
            raise RuntimeError("the decoder cache is full.")
        self._run_step(self._host_pos)
        self._host_pos += 1
        slot = self._readback_next
        self._readback_next = (slot + 1) % len(self._readback)
        host, event = self._readback[slot]
        check(
            cudart.cudaMemcpyAsync(
                host.ptr, self._token.ptr, self._token.nbytes, _D2H, self.stream.handle
            )
        )
        event.record(self.stream)
        self._pending.append(slot)

    def collect(self) -> int:
        """Wait for the oldest issued step and return its token id."""
        if not self._pending:
            raise RuntimeError("collect() called with no step in flight.")
        host, event = self._readback[self._pending.popleft()]
        event.synchronize()
        return int(host.array[0])

    def step(self) -> int:
        """Advance one token synchronously and return the id it predicts."""
        if self._pending:
            raise RuntimeError("step() called with steps still in flight.")
        self.issue()
        return self.collect()

    def close(self) -> None:
        """Free the graph, events and buffers after the stream drains.

        Safe to call twice; the decoder must not be used afterwards. The
        stream and the engine set belong to the caller.
        """
        if self.stream.handle:
            self.stream.synchronize()
        self._pending.clear()
        if self._graph is not None:
            self._graph.destroy()
            self._graph = None
        self._capture_failed = True
        for host, event in self._readback:
            event.destroy()
            host.free()
        self._readback = []
        for name in (
            "_sot",
            "_cache",
            "_cross",
            "_new_kv",
            "_pos",
            "_token",
            "_next_token",
            "_logits",
            "_positions",
            "_prompt",
            "_prefill_tokens",
            "_prefill_kv",
            "_prefill_next",
            "_prefill_logits",
            "_prefill_sot",
        ):
            buf = getattr(self, name, None)
            if buf is not None:
                buf.free()

    def summary(self) -> str:
        """Return a short human-readable component summary."""
        launch = "CUDA graph replay" if self._graph is not None else "per-step enqueue"
        return f"cuda-python TensorRT KV-cached text decoder ({launch})"
