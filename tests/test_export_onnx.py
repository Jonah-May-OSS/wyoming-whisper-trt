"""Exercise the offline exporter with the real Whisper graph recipes."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("whisper")
pytest.importorskip("onnx")
pytest.importorskip("onnx_graphsurgeon")

import onnx
from whisper.model import ModelDimensions, Whisper

from whisper_trt import export_onnx
from whisper_trt._engine_graphs import cross_kv_graph


@pytest.fixture
def base(monkeypatch: pytest.MonkeyPatch) -> Whisper:
    dims = ModelDimensions(
        n_mels=4,
        n_audio_ctx=12,
        n_audio_state=16,
        n_audio_head=2,
        n_audio_layer=1,
        n_vocab=160,
        n_text_ctx=32,
        n_text_state=16,
        n_text_head=2,
        n_text_layer=1,
    )
    model = Whisper(dims).eval()
    monkeypatch.setattr(export_onnx, "load_model", lambda *_args, **_kwargs: model)
    return model


def test_bundle_matches_whisper_graph_bindings_profiles_and_arrays(
    base: Whisper, tmp_path: Path
) -> None:
    root = tmp_path / "model.bundle"
    export_onnx.export_bundle("tiny.en", root, compute_type="float32", workspace_mb=256)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "whisper-trt-onnx-bundle"
    assert manifest["format_version"] == 1
    assert manifest["meta"] == {
        "whisper_trt_version": export_onnx.__version__,
        "dims": dict(vars(base.dims)),
        "model": "tiny.en",
        "compute_type": "float32",
        "decoder_mode": "kv_graph",
        "builder_flags": ["VERSION_COMPATIBLE", "EXCLUDE_LEAN_RUNTIME"],
    }
    assert set(manifest["engines"]) == {
        "audio_encoder",
        "cross_kv",
        "decoder_step_graph",
        "prefill",
    }
    assert manifest["engines"]["audio_encoder"]["profiles"] == {
        "x": [[1, 4, 1], [1, 4, 24], [1, 4, 24]],
        "positional_embedding": [[1, 16], [12, 16], [12, 16]],
    }
    assert manifest["engines"]["prefill"]["profiles"]["tokens"] == [
        [1, 1],
        [1, 2],
        [1, 32],
    ]
    assert manifest["engines"]["prefill"]["optimization_level"] == 2
    assert (
        manifest["engines"]["decoder_step_graph"]["profiles"]["self_kv"]
        == [[2, 1, 1, 32, 16]] * 3
    )
    assert manifest["engines"]["decoder_step_graph"]["output_flattener"] == {
        "schema": {"tuple": [0, 1, 2]},
        "size": 3,
    }
    assert manifest["engines"]["cross_kv"]["input_flattener"] == {
        "schema": [0],
        "size": 1,
    }
    assert manifest["engines"]["cross_kv"]["output_flattener"] == {
        "schema": 0,
        "size": 1,
    }

    files = set()
    for entry in manifest["engines"].values():
        assert entry["workspace_bytes"] == 256 << 20
        files.update([entry["onnx"], *entry["external_files"]])
        model = onnx.load(root / entry["onnx"], load_external_data=False)
        assert [tensor.name for tensor in model.graph.input] == entry["input_names"]
        assert [tensor.name for tensor in model.graph.output] == entry["output_names"]
        sidecars = {
            (Path(entry["onnx"]).parent / item.value).as_posix()
            for initializer in model.graph.initializer
            for item in initializer.external_data
            if item.key == "location"
        }
        assert sidecars == set(entry["external_files"])
        for tensor in model.graph.input:
            minimum, _, maximum = entry["profiles"][tensor.name]
            dims = tensor.type.tensor_type.shape.dim
            assert len(dims) == len(minimum)
            for dim, lo, hi in zip(dims, minimum, maximum, strict=True):
                if lo == hi:
                    assert dim.dim_value == hi
                else:
                    assert dim.dim_param
    assert manifest["engines"]["prefill"]["external_files"]

    pos = manifest["arrays"]["audio_encoder.positional_embedding"]
    files.add(pos["file"])
    assert pos["dtype"] == "<f4"
    assert pos["shape"] == [12, 16]
    np.testing.assert_array_equal(
        np.load(root / pos["file"], allow_pickle=False),
        base.encoder.get_buffer("positional_embedding").detach().numpy(),
    )
    assert manifest["files"] == {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files
    }
    assert {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} == (
        files | {"manifest.json"}
    )


def test_failed_export_leaves_no_partial_bundle(
    base: Whisper, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: object) -> None:
        raise ValueError("trace failed")

    root = tmp_path / "model.bundle"
    monkeypatch.setattr(export_onnx, "_export_graph", fail)
    with pytest.raises(ValueError, match="trace failed"):
        export_onnx.export_bundle("tiny", root)
    assert list(tmp_path.iterdir()) == []


def test_fp16_graph_preserves_float32_bindings(base: Whisper, tmp_path: Path) -> None:
    pytest.importorskip("modelopt.onnx.autocast", exc_type=ImportError)
    entry = export_onnx._export_graph(
        cross_kv_graph(base), "cross_kv", tmp_path, tmp_path, "float16", 256 << 20
    )
    model = onnx.load(tmp_path / entry["onnx"], load_external_data=False)
    assert any(
        tensor.data_type == onnx.TensorProto.FLOAT16
        for tensor in model.graph.initializer
    )
    assert all(
        tensor.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
        for tensor in [*model.graph.input, *model.graph.output]
    )


def test_existing_bundle_is_preserved(tmp_path: Path) -> None:
    root = tmp_path / "model.bundle"
    root.mkdir()
    manifest = root / "manifest.json"
    manifest.write_text("existing bundle", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        export_onnx.export_bundle("tiny", root)
    assert manifest.read_text(encoding="utf-8") == "existing bundle"
