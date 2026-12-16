# SPDX-License-Identifier: MIT
"""Export portable Whisper graph bundles for the native TensorRT builder."""

import argparse
import gc
import hashlib
import json
import logging
import tempfile
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import torch
from whisper import load_model
from whisper.model import Whisper, disable_sdpa

from .__version__ import __version__
from ._engine_graphs import (
    ENGINE_BUILDER_FLAGS,
    ENGINE_GRAPHS,
    POSITIONAL_EMBEDDING,
    EngineGraph,
)
from .ckpt import encode_schema
from .settings import (
    _DEFAULT_WORKSPACE_MB,
    _LARGE_WORKSPACE_MB,
    LARGE_MODELS,
    MODEL_FILENAMES,
)

FORMAT = "whisper-trt-onnx-bundle"
FORMAT_VERSION = 1
COMPUTE_TYPES = ("float32", "float16")
logger = logging.getLogger(__name__)


def _file_digests(root: Path) -> dict[str, str]:
    hashes = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            with path.open("rb") as file:
                hashes[path.relative_to(root).as_posix()] = hashlib.file_digest(
                    file, "sha256"
                ).hexdigest()
    return hashes


def _output_flattener(outputs: object, count: int) -> dict[str, Any]:
    # The four shared graph recipes return one tensor or a flat tuple of them.
    if isinstance(outputs, torch.Tensor) and count == 1:
        schema: object = 0
    elif (
        isinstance(outputs, tuple)
        and len(outputs) == count
        and all(isinstance(output, torch.Tensor) for output in outputs)
    ):
        schema = tuple(range(count))
    else:
        raise ValueError("graph outputs do not match the declared tensor bindings")
    return {"schema": encode_schema(schema), "size": count}


def _cast_to_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    try:
        from modelopt.onnx.autocast import convert_to_f16
    except ImportError as exc:
        raise RuntimeError("float16 export requires ModelOpt's ONNX AutoCast") from exc
    # Match torch2trt on TensorRT 11. The runtime feeds FP32 activations and
    # reads FP32 logits regardless of the compute precision inside the graph.
    return convert_to_f16(
        model, low_precision_type="fp16", keep_io_types=True, op_block_list=[]
    )


def _export_graph(
    graph: EngineGraph,
    name: str,
    root: Path,
    scratch: Path,
    compute_type: str,
    workspace_bytes: int,
) -> dict[str, Any]:
    directory = root / "engines" / name
    directory.mkdir(parents=True)
    path = directory / "model.onnx"
    profiles = graph.profiles()
    dynamic_axes = {
        binding: {
            axis: f"input_{index}_axis_{axis}"
            for axis, (lower, upper) in enumerate(zip(minimum, maximum, strict=True))
            if lower != upper
        }
        for index, (binding, (minimum, _, maximum)) in enumerate(profiles.items())
    }

    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        trace = Path(temp) / "trace.onnx"
        with disable_sdpa():
            output_flattener = _output_flattener(
                graph.module(*graph.inputs), len(graph.output_names)
            )
            # The TorchScript exporter preserves the variable encoder frame
            # and prompt axes used by torch2trt's TensorRT profiles.
            torch.onnx.export(
                graph.module,
                tuple(graph.inputs),
                str(trace),
                input_names=graph.input_names,
                output_names=graph.output_names,
                dynamic_axes=dynamic_axes,
                dynamo=False,
            )
        optimized = gs.import_onnx(onnx.load(trace)).fold_constants().cleanup()
        model = gs.export_onnx(optimized)
        del optimized

    if compute_type == "float16":
        model = _cast_to_fp16(model)
    if [binding.name for binding in model.graph.input] != graph.input_names or [
        binding.name for binding in model.graph.output
    ] != graph.output_names:
        raise ValueError(f"{name}: exported ONNX bindings differ from the graph recipe")

    # Write tensor data next to the graph. This also handles checkpoints whose
    # initializers exceed protobuf's 2 GiB message limit.
    onnx.save_model(
        model,
        path,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model.onnx.data",
        size_threshold=1024,
    )
    del model
    onnx.checker.check_model(str(path))

    return {
        "onnx": path.relative_to(root).as_posix(),
        "external_files": [
            file.relative_to(root).as_posix()
            for file in sorted(directory.iterdir())
            if file != path
        ],
        "input_names": graph.input_names,
        "output_names": graph.output_names,
        "input_flattener": {
            "schema": list(range(len(graph.inputs))),
            "size": len(graph.inputs),
        },
        "output_flattener": output_flattener,
        "profiles": profiles,
        "workspace_bytes": workspace_bytes,
        "optimization_level": graph.optimization_level,
    }


@torch.no_grad()
def export_bundle(
    model_name: str,
    output: Path,
    *,
    compute_type: str = "float16",
    workspace_mb: int | None = None,
    device: str = "cpu",
    download_root: Path | None = None,
) -> None:
    """Publish a complete bundle to a new directory after all graphs validate."""
    if model_name not in MODEL_FILENAMES:
        raise ValueError(f"unsupported Whisper model {model_name!r}")
    if compute_type not in COMPUTE_TYPES:
        raise ValueError(f"unsupported ONNX bundle compute type {compute_type!r}")
    if workspace_mb is None:
        workspace_mb = (
            _LARGE_WORKSPACE_MB if model_name in LARGE_MODELS else _DEFAULT_WORKSPACE_MB
        )
    if workspace_mb <= 0:
        raise ValueError("workspace must be positive")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"bundle directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    base: Whisper = (
        load_model(model_name, device=device)
        if download_root is None
        else load_model(model_name, device=device, download_root=str(download_root))
    ).eval()

    with tempfile.TemporaryDirectory(prefix=".wtrt-onnx-", dir=output.parent) as temp:
        scratch = Path(temp)
        root = scratch / "bundle"
        arrays_dir = root / "arrays"
        arrays_dir.mkdir(parents=True)
        pos = base.encoder.get_buffer("positional_embedding").detach().cpu().numpy()
        pos_path = arrays_dir / f"{POSITIONAL_EMBEDDING}.npy"
        np.save(pos_path, pos, allow_pickle=False)
        arrays = {
            POSITIONAL_EMBEDDING: {
                "file": pos_path.relative_to(root).as_posix(),
                "dtype": pos.dtype.str,
                "shape": list(pos.shape),
            }
        }

        engines = {}
        for name, build_graph in ENGINE_GRAPHS.items():
            logger.info("Exporting %s", name)
            engines[name] = _export_graph(
                build_graph(base), name, root, scratch, compute_type, workspace_mb << 20
            )
            gc.collect()

        manifest = {
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
            "meta": {
                "whisper_trt_version": __version__,
                "dims": asdict(base.dims),
                "model": model_name,
                "compute_type": compute_type,
                "decoder_mode": "kv_graph",
                "builder_flags": list(ENGINE_BUILDER_FLAGS),
            },
            "files": _file_digests(root),
            "engines": engines,
            "arrays": arrays,
        }
        (root / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        root.rename(output)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODEL_FILENAMES)
    parser.add_argument("--compute-type", choices=COMPUTE_TYPES, default="float16")
    parser.add_argument("--max-workspace-mb", type=int)
    parser.add_argument(
        "--device", default="cpu", help="PyTorch export device (default: cpu)"
    )
    parser.add_argument(
        "--download-root", type=Path, help="Whisper model weights cache"
    )
    parser.add_argument(
        "output", type=Path, help="new directory for the exported bundle"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    export_bundle(
        args.model,
        args.output,
        compute_type=args.compute_type,
        workspace_mb=args.max_workspace_mb,
        device=args.device,
        download_root=args.download_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
