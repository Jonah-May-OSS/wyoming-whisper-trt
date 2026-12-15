"""Engine load errors, shared by the torch and the torch-free runtimes."""


class IncompatibleEngineError(RuntimeError):
    """Raised when a serialized TRT engine cannot be deserialized here.

    The usual cause is a checkpoint built for a different GPU architecture
    (TensorRT plans are not portable across compute capabilities), but a
    truncated or TRT-version-mismatched plan fails the same way.
    """


class EngineContextError(RuntimeError):
    """Raised when an engine deserializes but yields no execution context.

    Deliberately *not* an :class:`IncompatibleEngineError`: the plan on disk is
    fine, so the rebuild-and-retry path in :func:`load_trt_model` must not fire.
    Rebuilding needs strictly more VRAM than loading does, so treating this as a
    bad cache would delete a working multi-GB checkpoint and then fail again,
    slower.

    The cause is almost always that the GPU is out of memory: an execution
    context owns the engine's activation buffer, which is allocated at context
    creation rather than at load, so it is the first thing to fail on a card
    that is already full.
    """
