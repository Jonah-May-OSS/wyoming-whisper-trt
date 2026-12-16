# SPDX-License-Identifier: MIT
"""Build a lean-compatible Whisper checkpoint once per GPU configuration."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from .ckpt import Checkpoint, CheckpointFormatError
from .settings import (
    MODEL_FILENAMES,
    BuildSettings,
    auto_workspace_mb,
    checkpoint_identity,
    find_cached_workspace_mb,
    get_model_filename,
)

_LOG = logging.getLogger(__name__)


def _matches(path: Path, identity: dict[str, str]) -> bool:
    """Inspect the manifest without deserializing engines or importing torch."""
    try:
        with Checkpoint(path) as ck:
            flags = ck.meta.get("builder_flags")
            return (
                all(ck.meta.get(k) == v for k, v in identity.items())
                and isinstance(flags, list)
                and "VERSION_COMPATIBLE" in flags
                and "EXCLUDE_LEAN_RUNTIME" in flags
                and {"audio_encoder", "cross_kv", "prefill", "decoder_step_graph"}
                <= ck.engines.keys()
                and "audio_encoder.positional_embedding" in ck.array_names
                and isinstance(ck.meta.get("dims"), dict)
            )
    except (FileNotFoundError, CheckpointFormatError):
        return False


def build(
    model: str, directory: Path, compute_type: str, workspace_mb: int | None
) -> Path:
    """Reuse a matching checkpoint or build its replacement beside it."""
    directory.mkdir(parents=True, exist_ok=True)
    BuildSettings.quant_mode = compute_type
    BuildSettings.fp16_mode = compute_type == "float16"
    BuildSettings.max_workspace_explicit = workspace_mb is not None
    if workspace_mb is None:
        workspace_mb = find_cached_workspace_mb(directory, model, compute_type)
    if not workspace_mb:
        workspace_mb = auto_workspace_mb(model)
    BuildSettings.max_workspace_size = workspace_mb << 20
    identity = checkpoint_identity(model)
    if identity["gpu_arch"] == "smunknown" or identity["gpu_name"] in {
        "cpu",
        "unknown",
    }:
        raise RuntimeError("A visible CUDA GPU is required to build Whisper engines.")
    path = directory / get_model_filename(model, compute_type)
    if _matches(path, identity):
        _LOG.info("Reusing %s", path)
        return path

    from .model import ENGINE_BUILDER_FLAGS, MODEL_BUILDERS, engine_builder_flags

    if engine_builder_flags() != ENGINE_BUILDER_FLAGS:
        raise RuntimeError(
            "Install the bundled torch2trt fork with builder_flags support."
        )
    _LOG.info("Building %s", path)
    MODEL_BUILDERS[model].build(str(path))
    if not _matches(path, identity):
        raise RuntimeError(f"Built checkpoint failed manifest validation: {path}")
    _LOG.info("Built %s", path)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Run the one-shot builder used by the server's init container."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=str.lower, choices=sorted(MODEL_FILENAMES), required=True
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--compute-type", choices=("float16", "float32", "int8"), default="float16"
    )
    parser.add_argument("--max-workspace-mb", type=int)
    args = parser.parse_args(argv)
    if args.max_workspace_mb is not None and args.max_workspace_mb <= 0:
        parser.error("--max-workspace-mb must be positive")
    logging.basicConfig(level=logging.INFO)
    try:
        build(args.model, args.data_dir, args.compute_type, args.max_workspace_mb)
    except (ImportError, OSError, RuntimeError, ValueError) as err:
        _LOG.error("Whisper engine build failed: %s", err)
        return 1
    # Keep the working engine even if this GPU only supports runtime JIT.
    try:
        from .gpu_mel import prepare_mel_cache

        prepare_mel_cache(args.data_dir)
    except Exception as err:
        _LOG.warning("Mel kernel preparation unavailable, server will retry: %s", err)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
