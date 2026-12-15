"""Tests for whisper_trt/ckpt.py (torch-free checkpoint format)."""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_MODULE_PATH = _ROOT / "whisper_trt" / "ckpt.py"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("wt_ckpt", _MODULE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {str(_MODULE_PATH)!r}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["wt_ckpt"] = module
    spec.loader.exec_module(module)
    return module


ckpt = _load_module()


def _engine_state(
    payload: bytes,
    *,
    input_names: tuple[str, ...] = ("in",),
    output_names: tuple[str, ...] = ("out",),
    input_flattener: dict[str, Any] | None = None,
    output_flattener: dict[str, Any] | None = None,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "engine": payload,
        "input_names": list(input_names),
        "output_names": list(output_names),
    }
    if input_flattener is not None:
        state["input_flattener"] = input_flattener
    if output_flattener is not None:
        state["output_flattener"] = output_flattener
    return state


def _default_array() -> numpy.ndarray:
    return numpy.arange(6, dtype=numpy.float32).reshape(2, 3)


def _write(
    path: Path,
    *,
    meta: dict[str, Any] | None = None,
    engines: dict[str, dict[str, Any]] | None = None,
    arrays: dict[str, numpy.ndarray] | None = None,
) -> None:
    with open(path, "wb") as f:
        ckpt.write_checkpoint(
            f,
            meta={"dims": 384} if meta is None else meta,
            engines={"a": _engine_state(b"plan-a")} if engines is None else engines,
            arrays={"w": _default_array()} if arrays is None else arrays,
        )


def _zip_with_manifest(path: Path, manifest: bytes) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(ckpt.MANIFEST_NAME, manifest)


def _rewrite_member(path: Path, member: str, data: bytes) -> None:
    with zipfile.ZipFile(path) as zf:
        blobs = {info.filename: zf.read(info.filename) for info in zf.infolist()}
    blobs[member] = data
    with zipfile.ZipFile(
        path, "w", compression=zipfile.ZIP_STORED, allowZip64=True
    ) as zf:
        for name, blob in blobs.items():
            info = zipfile.ZipInfo(filename=name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            zf.writestr(info, blob)


def test_schema_roundtrip() -> None:
    cases: list[Any] = [
        None,
        0,
        42,
        [],
        (),
        {},
        [1, 2, 3],
        (1, (2, 3)),
        {"a": 1, "b": [2, {"c": None}]},
        {"t": (1, {"u": [2, 3]})},
    ]
    for schema in cases:
        encoded = ckpt.encode_schema(schema)
        json.dumps(encoded, allow_nan=False)
        assert ckpt.decode_schema(encoded) == schema


def test_encode_schema_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        ckpt.encode_schema(True)
    with pytest.raises(ValueError):
        ckpt.encode_schema(False)
    with pytest.raises(ValueError):
        ckpt.encode_schema([1, False])
    with pytest.raises(ValueError):
        ckpt.encode_schema(1.5)
    with pytest.raises(ValueError):
        ckpt.encode_schema("text")
    with pytest.raises(ValueError):
        ckpt.encode_schema({1: 2})
    with pytest.raises(ValueError):
        ckpt.encode_schema((1, {2: 3}))


def test_decode_schema_rejects_bad_shapes() -> None:
    for bad in (True, "text", 1.5, {"nope": 1}, {"tuple": 5}, {"dict": []}, [True]):
        with pytest.raises(ckpt.CheckpointFormatError):
            ckpt.decode_schema(bad)


def test_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "c.ckpt"
    arr = _default_array()
    _write(
        path,
        engines={
            "a": _engine_state(
                b"plan-a",
                input_names=("i0", "i1"),
                output_names=("o0",),
                input_flattener={"schema": (1, 2), "size": 2},
            ),
            "b": _engine_state(b"plan-b"),
        },
        arrays={"w": arr},
    )
    with ckpt.open_checkpoint(path) as reader:
        assert isinstance(reader, ckpt.Checkpoint)
        assert reader.path == str(path)
        assert reader.meta == {"dims": 384}
        assert list(reader.engines) == ["a", "b"]
        info = reader.engines["a"]
        assert info.name == "a"
        assert info.file == "engines/a.engine"
        assert info.size == len(b"plan-a")
        assert info.input_names == ("i0", "i1")
        assert info.output_names == ("o0",)
        assert info.input_flattener == {"schema": (1, 2), "size": 2}
        assert info.output_flattener is None
        with reader.engine_bytes("a") as view:
            assert view.readonly
            assert bytes(view) == b"plan-a"
        with reader.engine_bytes("b") as view:
            assert bytes(view) == b"plan-b"
        got = reader.array("w")
        assert got.dtype == arr.dtype
        assert tuple(got.shape) == (2, 3)
        numpy.testing.assert_array_equal(got, arr)
    reader.close()
    reader.close()
    with pytest.raises(ckpt.CheckpointFormatError):
        reader.array("w")


def test_archive_layout_is_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first.ckpt"
    second = tmp_path / "second.ckpt"
    _write(first)
    _write(second)
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as zf:
        names = zf.namelist()
        assert names[0] == ckpt.MANIFEST_NAME
        assert names[1:] == ["engines/a.engine", "arrays/w.npy"]
        for info in zf.infolist():
            assert info.compress_type == zipfile.ZIP_STORED
            assert info.date_time == (1980, 1, 1, 0, 0, 0)


def test_invalid_names_rejected(tmp_path: Path) -> None:
    for bad in ("bad name", "bad/name", "", "a;b"):
        with pytest.raises(ValueError):
            _write(tmp_path / "e.ckpt", engines={bad: _engine_state(b"p")})
        with pytest.raises(ValueError):
            _write(tmp_path / "a.ckpt", arrays={bad: numpy.zeros(1)})


def test_write_checkpoint_validates_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _write(tmp_path / "meta.ckpt", meta={"bad": {1, 2, 3}})
    with pytest.raises(ValueError):
        _write(tmp_path / "nan.ckpt", meta={"bad": float("nan")})
    with pytest.raises(ValueError):
        _write(
            tmp_path / "engine.ckpt",
            engines={"a": {"engine": 5, "input_names": [], "output_names": []}},
        )


def test_missing_file_raises_oserror(tmp_path: Path) -> None:
    missing = tmp_path / "missing.ckpt"
    with pytest.raises(OSError) as excinfo:
        ckpt.open_checkpoint(missing)
    assert not isinstance(excinfo.value, ckpt.CheckpointFormatError)


def test_garbage_file_raises_format_error(tmp_path: Path) -> None:
    path = tmp_path / "garbage.ckpt"
    path.write_bytes(b"definitely not a zip archive" * 8)
    with pytest.raises(ckpt.CheckpointFormatError):
        ckpt.open_checkpoint(path)


def test_truncated_file_raises_format_error(tmp_path: Path) -> None:
    path = tmp_path / "c.ckpt"
    _write(path)
    data = path.read_bytes()
    assert len(data) > 64
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(ckpt.CheckpointFormatError):
        ckpt.open_checkpoint(path)


def test_legacy_checkpoint_detected(tmp_path: Path) -> None:
    path = tmp_path / "legacy.ckpt"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", b"pickle")
        zf.writestr("archive/0/data.pkl", b"pickle")
    with pytest.raises(ckpt.LegacyCheckpointError) as excinfo:
        ckpt.open_checkpoint(path)
    assert "convert" in str(excinfo.value)
    assert isinstance(excinfo.value, ckpt.CheckpointFormatError)


def test_bad_manifest_raises_format_error(tmp_path: Path) -> None:
    _zip_with_manifest(tmp_path / "badjson.ckpt", b"{not json")
    with pytest.raises(ckpt.CheckpointFormatError):
        ckpt.open_checkpoint(tmp_path / "badjson.ckpt")

    _zip_with_manifest(tmp_path / "notobj.ckpt", b"[1, 2, 3]")
    with pytest.raises(ckpt.CheckpointFormatError):
        ckpt.open_checkpoint(tmp_path / "notobj.ckpt")

    plain = tmp_path / "plain.ckpt"
    with zipfile.ZipFile(plain, "w") as zf:
        zf.writestr("readme.txt", b"hello")
    with pytest.raises(ckpt.CheckpointFormatError) as excinfo:
        ckpt.open_checkpoint(plain)
    assert not isinstance(excinfo.value, ckpt.LegacyCheckpointError)

    wrong_format = tmp_path / "wrongformat.ckpt"
    _zip_with_manifest(
        wrong_format,
        json.dumps(
            {
                "format": "something-else",
                "format_version": 1,
                "meta": {},
                "engines": {},
                "arrays": {},
            }
        ).encode("utf-8"),
    )
    with pytest.raises(ckpt.CheckpointFormatError):
        ckpt.open_checkpoint(wrong_format)

    newer = tmp_path / "newer.ckpt"
    _zip_with_manifest(
        newer,
        json.dumps(
            {
                "format": ckpt.FORMAT,
                "format_version": ckpt.FORMAT_VERSION + 1,
                "meta": {},
                "engines": {},
                "arrays": {},
            }
        ).encode("utf-8"),
    )
    with pytest.raises(ckpt.CheckpointFormatError) as excinfo:
        ckpt.open_checkpoint(newer)
    assert "newer" in str(excinfo.value)


def test_corrupt_engine_crc_raises(tmp_path: Path) -> None:
    path = tmp_path / "c.ckpt"
    payload = b"UNIQUE-ENGINE-BYTES-0123456789"
    _write(path, engines={"a": _engine_state(payload)})
    data = bytearray(path.read_bytes())
    index = data.index(payload)
    data[index + 3] ^= 0xFF
    path.write_bytes(bytes(data))
    with (
        ckpt.open_checkpoint(path) as reader,
        pytest.raises(ckpt.CheckpointFormatError) as excinfo,
        reader.engine_bytes("a"),
    ):
        pass
    assert "corrupt" in str(excinfo.value)


def test_array_metadata_mismatch_raises(tmp_path: Path) -> None:
    path = tmp_path / "c.ckpt"
    _write(path, arrays={"w": _default_array()})
    with zipfile.ZipFile(path) as zf:
        original = json.loads(zf.read(ckpt.MANIFEST_NAME).decode("utf-8"))

    bad_dtype = json.loads(json.dumps(original))
    bad_dtype["arrays"]["w"]["dtype"] = "<i8"
    _rewrite_member(path, ckpt.MANIFEST_NAME, json.dumps(bad_dtype).encode("utf-8"))
    with (
        ckpt.open_checkpoint(path) as reader,
        pytest.raises(ckpt.CheckpointFormatError),
    ):
        reader.array("w")

    bad_shape = json.loads(json.dumps(original))
    bad_shape["arrays"]["w"]["shape"] = [3, 2]
    _rewrite_member(path, ckpt.MANIFEST_NAME, json.dumps(bad_shape).encode("utf-8"))
    with (
        ckpt.open_checkpoint(path) as reader,
        pytest.raises(ckpt.CheckpointFormatError),
    ):
        reader.array("w")


def test_unknown_names_raise_keyerror(tmp_path: Path) -> None:
    path = tmp_path / "c.ckpt"
    _write(path)
    with ckpt.open_checkpoint(path) as reader:
        with pytest.raises(KeyError):
            reader.array("nope")
        with pytest.raises(KeyError), reader.engine_bytes("nope"):
            pass


def test_engine_bytes_releases_mmap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[Any] = []
    real_mmap = ckpt.mmap.mmap

    def factory(*args: Any, **kwargs: Any) -> Any:
        mm = real_mmap(*args, **kwargs)
        created.append(mm)
        return mm

    monkeypatch.setattr(ckpt.mmap, "mmap", factory)

    path = tmp_path / "c.ckpt"
    big = b"plan-a" * 4096
    _write(path, engines={"a": _engine_state(big), "b": _engine_state(b"")})
    with ckpt.open_checkpoint(path) as reader:
        with reader.engine_bytes("a") as view:
            assert bytes(view) == big
        assert created, "expected engine_bytes to mmap the engine"
        assert all(mm.closed for mm in created)
        count = len(created)
        with reader.engine_bytes("b") as view:
            assert bytes(view) == b""
        assert len(created) == count, "a zero-size engine must not be mmap'd"


def test_main_info_prints_expected_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "c.ckpt"
    _write(
        path,
        engines={"a": _engine_state(b"plan-a"), "b": _engine_state(b"plan-bb")},
        arrays={"w": _default_array()},
    )
    assert ckpt.main(["info", str(path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"meta", "engines", "arrays"}
    assert payload["meta"] == {"dims": 384}
    assert payload["engines"] == {"a": len(b"plan-a"), "b": len(b"plan-bb")}
    assert payload["arrays"] == ["w"]


def test_compressed_or_oversized_manifest_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "c.ckpt"
    _write(path)
    with zipfile.ZipFile(path) as zf:
        blobs = {info.filename: zf.read(info.filename) for info in zf.infolist()}
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, blob in blobs.items():
            zf.writestr(name, blob)
    with pytest.raises(ckpt.CheckpointFormatError, match="uncompressed"):
        ckpt.Checkpoint(path)

    manifest = json.loads(blobs[ckpt.MANIFEST_NAME])
    manifest["meta"]["pad"] = "x" * (1 << 20)
    _write(path)
    _rewrite_member(path, ckpt.MANIFEST_NAME, json.dumps(manifest).encode("utf-8"))
    with pytest.raises(ckpt.CheckpointFormatError, match="at most"):
        ckpt.Checkpoint(path)


def test_missing_or_malformed_array_member_raises_format_error(tmp_path: Path) -> None:
    path = tmp_path / "c.ckpt"
    _write(path)
    _rewrite_member(path, "arrays/w.npy", b"not an npy file")
    with ckpt.Checkpoint(path) as reader, pytest.raises(ckpt.CheckpointFormatError):
        reader.array("w")

    _write(path)
    with zipfile.ZipFile(path) as zf:
        blobs = {i.filename: zf.read(i.filename) for i in zf.infolist()}
    del blobs["arrays/w.npy"]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, blob in blobs.items():
            zf.writestr(name, blob)
    with ckpt.Checkpoint(path) as reader, pytest.raises(ckpt.CheckpointFormatError):
        reader.array("w")


def test_array_names_lists_arrays(tmp_path: Path) -> None:
    path = tmp_path / "c.ckpt"
    _write(path, arrays={"w": _default_array(), "v": _default_array()})
    with ckpt.Checkpoint(path) as reader:
        assert reader.array_names == ("w", "v")


def test_engine_read_after_file_replaced_raises(tmp_path: Path) -> None:
    path = tmp_path / "c.ckpt"
    other = tmp_path / "other.ckpt"
    _write(path)
    _write(other)
    if sys.platform == "win32":
        pytest.skip("an open file cannot be replaced on Windows")
    with ckpt.Checkpoint(path) as reader:
        other.replace(path)
        with (
            pytest.raises(ckpt.CheckpointFormatError, match="replaced"),
            reader.engine_bytes("a"),
        ):
            pass


def test_convert_legacy_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    def state(plan: bytes, *, flattener: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "engine": torch.frombuffer(bytearray(plan), dtype=torch.uint8),
            "input_names": ["x"],
            "output_names": ["y"],
        }
        if flattener:
            out["input_flattener"] = {"schema": (1, 2), "size": 2}
        return out

    pos = torch.arange(12, dtype=torch.float16).reshape(3, 4)
    legacy = {
        "whisper_trt_version": "1.4.0",
        "dims": {"n_mels": 80},
        "decoder_mode": "graph",
        "audio_encoder_engine": state(b"enc-plan", flattener=True),
        "cross_kv_engine": state(b"kv-plan"),
        "decoder_step_graph_engine": state(b"step-plan"),
        "audio_encoder_extra_state": {"positional_embedding": pos},
    }
    src = tmp_path / "old.pth"
    dst = tmp_path / "new.wtrt"
    torch.save(legacy, src)
    ckpt.convert_legacy(src, dst)
    with ckpt.Checkpoint(dst) as reader:
        assert reader.meta["dims"] == {"n_mels": 80}
        assert reader.meta["decoder_mode"] == "graph"
        assert set(reader.engines) == {
            "audio_encoder",
            "cross_kv",
            "decoder_step_graph",
        }
        assert reader.engines["audio_encoder"].input_flattener == {
            "schema": (1, 2),
            "size": 2,
        }
        with reader.engine_bytes("cross_kv") as view:
            assert bytes(view) == b"kv-plan"
        numpy.testing.assert_array_equal(
            reader.array("audio_encoder.positional_embedding"), pos.numpy()
        )
    assert set(tmp_path.iterdir()) == {dst, src}  # no temp file left behind
