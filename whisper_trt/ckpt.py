"""Torch-free checkpoint format for whisper_trt.

An uncompressed zip holding a JSON manifest, raw TensorRT engine plans and
``.npy`` arrays.  This module imports only the standard library and numpy so it
can run in environments without torch / tensorrt installed.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import mmap
import os
import re
import struct
import tempfile
import zipfile
import zlib
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, BinaryIO, Final

import numpy

FORMAT: Final = "whisper-trt-checkpoint"
FORMAT_VERSION: Final = 1
MANIFEST_NAME: Final = "manifest.json"

_NAME_RE: Final = re.compile(r"^[A-Za-z0-9_.-]+$")
_CHUNK: Final = 64 * 1024 * 1024
_MAX_MANIFEST_BYTES: Final = 1 << 20
_DATE_TIME: Final = (1980, 1, 1, 0, 0, 0)
_LOCAL_HEADER_SIG: Final = b"PK\x03\x04"

LEGACY_ENGINE_KEYS: Final = {
    "audio_encoder_engine": "audio_encoder",
    "cross_kv_engine": "cross_kv",
    "prefill_engine": "prefill",
    "decoder_step_graph_engine": "decoder_step_graph",
}
_REQUIRED_LEGACY_KEYS: Final = (
    "audio_encoder_engine",
    "cross_kv_engine",
    "decoder_step_graph_engine",
)


class CheckpointFormatError(ValueError):
    """The file is not a readable checkpoint of this format (or is corrupt)."""


class LegacyCheckpointError(CheckpointFormatError):
    """The file is a Phase 1 torch.save checkpoint (a zip with a */data.pkl
    member and no manifest.json).  Run
    ``python -m whisper_trt.ckpt convert <old> <new>`` to upgrade it."""


def encode_schema(schema: object) -> object:
    """Encode a torch2trt Flattener schema into JSON-safe data.

    The list/tuple distinction is preserved by wrapping tuples in
    ``{"tuple": [...]}`` and dicts in ``{"dict": {...}}``.
    """
    if schema is None:
        return None
    if isinstance(schema, bool):
        raise ValueError("bool is not a valid schema value")
    if isinstance(schema, int):
        return schema
    if isinstance(schema, list):
        return [encode_schema(item) for item in schema]
    if isinstance(schema, tuple):
        return {"tuple": [encode_schema(item) for item in schema]}
    if isinstance(schema, dict):
        out: dict[str, object] = {}
        for key, value in schema.items():
            if not isinstance(key, str):
                raise ValueError(
                    f"schema dict keys must be str, got {type(key).__name__}"
                )
            out[key] = encode_schema(value)
        return {"dict": out}
    raise ValueError(f"unsupported schema value: {type(schema).__name__}")


def decode_schema(data: object) -> object:
    """Decode JSON-safe schema data back into its original shape.

    Exact inverse of :func:`encode_schema`.
    """
    if data is None:
        return None
    if isinstance(data, bool):
        raise CheckpointFormatError("bool is not a valid schema value")
    if isinstance(data, int):
        return data
    if isinstance(data, list):
        return [decode_schema(item) for item in data]
    if isinstance(data, dict):
        if "tuple" in data:
            items = data["tuple"]
            if not isinstance(items, list):
                raise CheckpointFormatError("schema tuple payload must be a list")
            return tuple(decode_schema(item) for item in items)
        if "dict" in data:
            items = data["dict"]
            if not isinstance(items, dict):
                raise CheckpointFormatError("schema dict payload must be an object")
            return {key: decode_schema(value) for key, value in items.items()}
        raise CheckpointFormatError("unrecognised schema object shape")
    raise CheckpointFormatError("unrecognised schema value")


def _check_name(name: object, kind: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ValueError(f"invalid {kind} name: {name!r}")
    return name


def _write_member(zf: zipfile.ZipFile, name: str, data: bytes | memoryview) -> None:
    zinfo = zipfile.ZipInfo(filename=name, date_time=_DATE_TIME)
    zinfo.compress_type = zipfile.ZIP_STORED
    with zf.open(zinfo, "w", force_zip64=True) as dest:
        if isinstance(data, memoryview):
            for start in range(0, data.nbytes, _CHUNK):
                dest.write(data[start : start + _CHUNK])
        else:
            dest.write(data)


def write_checkpoint(
    f: BinaryIO,
    *,
    meta: Mapping[str, Any],
    engines: Mapping[str, Mapping[str, Any]],
    arrays: Mapping[str, numpy.ndarray],
) -> None:
    """Write a checkpoint to the open, seekable binary file ``f``.

    ``f`` is positioned at 0 and is *not* closed here; the caller is
    responsible for the tmp-file + fsync + rename dance.  ``engines`` values
    are torch2trt ``TRTModule.state_dict()``-shaped mappings.
    """
    try:
        json.dumps(meta, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"meta is not JSON-serialisable: {exc}") from exc

    manifest: dict[str, Any] = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "meta": dict(meta),
        "engines": {},
        "arrays": {},
    }
    engine_payloads: dict[str, memoryview] = {}
    array_payloads: dict[str, bytes] = {}

    for name, state in engines.items():
        _check_name(name, "engine")
        if "engine" not in state:
            raise ValueError(f"engine {name!r} is missing the 'engine' key")
        data = state["engine"]
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise ValueError(f"engine {name!r}: 'engine' must be bytes-like")
        view = memoryview(data)
        input_names = tuple(str(n) for n in state["input_names"])
        output_names = tuple(str(n) for n in state["output_names"])
        entry: dict[str, Any] = {
            "file": f"engines/{name}.engine",
            "size": view.nbytes,
            "input_names": list(input_names),
            "output_names": list(output_names),
            "input_flattener": None,
            "output_flattener": None,
        }
        for key in ("input_flattener", "output_flattener"):
            fl = state.get(key)
            if fl is not None:
                entry[key] = {
                    "schema": encode_schema(fl["schema"]),
                    "size": int(fl["size"]),
                }
        manifest["engines"][name] = entry
        engine_payloads[name] = view

    for name, arr in arrays.items():
        _check_name(name, "array")
        buf = io.BytesIO()
        numpy.save(buf, arr, allow_pickle=False)
        payload = buf.getvalue()
        manifest["arrays"][name] = {
            "file": f"arrays/{name}.npy",
            "dtype": arr.dtype.str,
            "shape": list(arr.shape),
        }
        array_payloads[name] = payload

    with zipfile.ZipFile(
        f, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True
    ) as zf:
        _write_member(
            zf, MANIFEST_NAME, json.dumps(manifest, allow_nan=False).encode("utf-8")
        )
        for name, view in engine_payloads.items():
            _write_member(zf, manifest["engines"][name]["file"], view)
        for name, payload in array_payloads.items():
            _write_member(zf, manifest["arrays"][name]["file"], payload)


@dataclass(frozen=True)
class EngineInfo:
    """Metadata for one engine stored in a checkpoint."""

    name: str
    file: str
    size: int
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    input_flattener: dict[str, Any] | None
    output_flattener: dict[str, Any] | None


@dataclass(frozen=True)
class _ArrayInfo:
    file: str
    dtype: str
    shape: tuple[int, ...]


def _require_int(value: object, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise CheckpointFormatError(f"expected int >= {minimum}, got {value!r}")
    return value


def _require_str_list(value: object) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise CheckpointFormatError("expected a list of str")
    return list(value)


def _decode_flattener(value: object) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or "schema" not in value or "size" not in value:
        raise CheckpointFormatError(
            "flattener must be null or a dict with 'schema' and 'size'"
        )
    return {
        "schema": decode_schema(value["schema"]),
        "size": _require_int(value["size"]),
    }


class Checkpoint:
    """Read side of a whisper-trt checkpoint.

    Use as a context manager or call :meth:`close`.  Engines are exposed as
    zero-copy read-only memoryviews via :meth:`engine_bytes` so that peak host
    memory is at most one engine at a time.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = os.fspath(path)
        self.meta: dict[str, Any] = {}
        self.engines: dict[str, EngineInfo] = {}
        self._arrays: dict[str, _ArrayInfo] = {}
        self._offsets: dict[str, int] = {}
        self._crcs: dict[str, int] = {}
        self._fp: BinaryIO | None = None
        self._zf: zipfile.ZipFile | None = None
        try:
            fp = open(self.path, "rb")
            self._fp = fp
            zf = zipfile.ZipFile(fp)
            self._zf = zf
            self._parse(zf, fp)
        except zipfile.BadZipFile as exc:
            self._cleanup()
            raise CheckpointFormatError(
                f"{self.path}: not a readable zip file"
            ) from exc
        except EOFError as exc:
            self._cleanup()
            raise CheckpointFormatError(
                f"{self.path}: truncated or corrupt file"
            ) from exc
        except BaseException:
            self._cleanup()
            raise

    def _cleanup(self) -> None:
        if self._zf is not None:
            with contextlib.suppress(Exception):
                self._zf.close()
            self._zf = None
        if self._fp is not None:
            with contextlib.suppress(Exception):
                self._fp.close()
            self._fp = None

    def _parse(self, zf: zipfile.ZipFile, fp: BinaryIO) -> None:
        names = zf.namelist()
        if MANIFEST_NAME not in names:
            if any(n.endswith("/data.pkl") or n == "data.pkl" for n in names):
                raise LegacyCheckpointError(
                    f"{self.path} is a Phase 1 torch.save checkpoint; run "
                    "`python -m whisper_trt.ckpt convert <old> <new>`"
                )
            raise CheckpointFormatError(f"{self.path}: missing {MANIFEST_NAME}")
        minfo = zf.getinfo(MANIFEST_NAME)
        if (
            minfo.compress_type != zipfile.ZIP_STORED
            or minfo.file_size > _MAX_MANIFEST_BYTES
        ):
            raise CheckpointFormatError(
                f"{self.path}: {MANIFEST_NAME} must be stored uncompressed "
                f"and at most {_MAX_MANIFEST_BYTES} bytes"
            )
        try:
            manifest = json.loads(zf.read(MANIFEST_NAME).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise CheckpointFormatError(f"{self.path}: invalid manifest JSON") from exc
        if not isinstance(manifest, dict):
            raise CheckpointFormatError(f"{self.path}: manifest is not a JSON object")
        if manifest.get("format") != FORMAT:
            raise CheckpointFormatError(
                f"{self.path}: unexpected format {manifest.get('format')!r}"
            )
        version = manifest.get("format_version")
        if isinstance(version, bool) or not isinstance(version, int):
            raise CheckpointFormatError(f"{self.path}: bad format_version {version!r}")
        if version > FORMAT_VERSION:
            raise CheckpointFormatError(
                f"{self.path}: checkpoint format version {version} is newer than "
                f"this reader (max {FORMAT_VERSION})"
            )
        if version != FORMAT_VERSION:
            raise CheckpointFormatError(
                f"{self.path}: unsupported format version {version}"
            )
        meta = manifest.get("meta")
        if not isinstance(meta, dict):
            raise CheckpointFormatError(
                f"{self.path}: manifest 'meta' must be an object"
            )
        self.meta = meta

        engines_raw = manifest.get("engines")
        if not isinstance(engines_raw, dict):
            raise CheckpointFormatError(
                f"{self.path}: manifest 'engines' must be an object"
            )
        file_size = os.fstat(fp.fileno()).st_size
        for name, entry in engines_raw.items():
            self._parse_engine(name, entry, zf, fp, file_size)

        arrays_raw = manifest.get("arrays")
        if not isinstance(arrays_raw, dict):
            raise CheckpointFormatError(
                f"{self.path}: manifest 'arrays' must be an object"
            )
        for name, entry in arrays_raw.items():
            self._parse_array(name, entry)

    def _parse_engine(
        self,
        name: str,
        entry: object,
        zf: zipfile.ZipFile,
        fp: BinaryIO,
        file_size: int,
    ) -> None:
        if not isinstance(entry, dict):
            raise CheckpointFormatError(f"engine {name!r}: entry must be an object")
        for key in ("file", "size", "input_names", "output_names"):
            if key not in entry:
                raise CheckpointFormatError(f"engine {name!r}: missing key {key!r}")
        member = entry["file"]
        if not isinstance(member, str):
            raise CheckpointFormatError(f"engine {name!r}: 'file' must be a str")
        size = _require_int(entry["size"])
        input_names = tuple(_require_str_list(entry["input_names"]))
        output_names = tuple(_require_str_list(entry["output_names"]))
        input_flattener = _decode_flattener(entry.get("input_flattener"))
        output_flattener = _decode_flattener(entry.get("output_flattener"))
        if member not in zf.namelist():
            raise CheckpointFormatError(f"engine {name!r}: member {member!r} missing")
        zinfo = zf.getinfo(member)
        if zinfo.compress_type != zipfile.ZIP_STORED:
            raise CheckpointFormatError(
                f"engine {name!r}: member {member!r} is not stored"
            )
        if zinfo.file_size != size or zinfo.compress_size != size:
            raise CheckpointFormatError(
                f"engine {name!r}: size mismatch (manifest {size}, "
                f"zip {zinfo.file_size}/{zinfo.compress_size})"
            )
        fp.seek(zinfo.header_offset)
        header = fp.read(30)
        if len(header) < 30 or header[:4] != _LOCAL_HEADER_SIG:
            raise CheckpointFormatError(
                f"engine {name!r}: bad local file header for {member!r}"
            )
        name_len = struct.unpack("<H", header[26:28])[0]
        extra_len = struct.unpack("<H", header[28:30])[0]
        data_offset = zinfo.header_offset + 30 + name_len + extra_len
        if data_offset + size > file_size:
            raise CheckpointFormatError(
                f"engine {name!r}: member {member!r} extends past end of file"
            )
        self.engines[name] = EngineInfo(
            name=name,
            file=member,
            size=size,
            input_names=input_names,
            output_names=output_names,
            input_flattener=input_flattener,
            output_flattener=output_flattener,
        )
        self._offsets[name] = data_offset
        self._crcs[name] = zinfo.CRC

    def _parse_array(self, name: str, entry: object) -> None:
        if not isinstance(entry, dict):
            raise CheckpointFormatError(f"array {name!r}: entry must be an object")
        for key in ("file", "dtype", "shape"):
            if key not in entry:
                raise CheckpointFormatError(f"array {name!r}: missing key {key!r}")
        member = entry["file"]
        dtype = entry["dtype"]
        shape = entry["shape"]
        if not isinstance(member, str):
            raise CheckpointFormatError(f"array {name!r}: 'file' must be a str")
        if not isinstance(dtype, str):
            raise CheckpointFormatError(f"array {name!r}: 'dtype' must be a str")
        if not isinstance(shape, list) or not all(
            isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0
            for dim in shape
        ):
            raise CheckpointFormatError(
                f"array {name!r}: 'shape' must be a list of ints"
            )
        self._arrays[name] = _ArrayInfo(file=member, dtype=dtype, shape=tuple(shape))

    @property
    def array_names(self) -> tuple[str, ...]:
        """Names of the arrays stored in this checkpoint."""
        return tuple(self._arrays)

    def array(self, name: str) -> numpy.ndarray:
        """Load and return the array stored under ``name``."""
        if name not in self._arrays:
            raise KeyError(name)
        if self._zf is None:
            raise CheckpointFormatError("checkpoint is closed")
        info = self._arrays[name]
        try:
            data = self._zf.read(info.file)
            arr = numpy.load(io.BytesIO(data), allow_pickle=False)
        except (zipfile.BadZipFile, KeyError, ValueError, EOFError) as exc:
            # KeyError: member missing; ValueError/EOFError: malformed .npy
            # (including a pickled object array, refused by allow_pickle).
            raise CheckpointFormatError(
                f"array {name!r}: corrupt or missing member {info.file!r}"
            ) from exc
        if arr.dtype.str != info.dtype or tuple(arr.shape) != info.shape:
            raise CheckpointFormatError(
                f"array {name!r}: dtype/shape mismatch "
                f"(got {arr.dtype.str} {arr.shape}, expected {info.dtype} {info.shape})"
            )
        return arr

    @contextlib.contextmanager
    def engine_bytes(self, name: str) -> Generator[memoryview]:
        """Yield a read-only memoryview of the engine plan for ``name``.

        Only that member's byte range is mapped, so peak host memory is at
        most one engine.  The CRC is verified before yielding.
        """
        if name not in self.engines:
            raise KeyError(name)
        if self._fp is None:
            raise CheckpointFormatError("checkpoint is closed")
        info = self.engines[name]
        offset = self._offsets[name]
        crc = self._crcs[name]
        if info.size == 0:
            yield memoryview(b"")
            return
        gran = mmap.ALLOCATIONGRANULARITY
        aligned_start = (offset // gran) * gran
        length = (offset - aligned_start) + info.size
        # Map through a separate handle: on Windows, mmap() moves the OS file
        # pointer of the handle it maps, which would desync the buffered file
        # the zipfile reader shares.  mmap keeps its own duplicate handle, so
        # this one can be closed straight away.
        with open(self.path, "rb") as map_fp:
            if not os.path.samestat(
                os.fstat(map_fp.fileno()), os.fstat(self._fp.fileno())
            ):
                raise CheckpointFormatError(
                    f"{self.path} was replaced while open; reopen it"
                )
            mm = mmap.mmap(
                map_fp.fileno(),
                length=length,
                offset=aligned_start,
                access=mmap.ACCESS_READ,
            )
        try:
            start = offset - aligned_start
            view = memoryview(mm)[start : start + info.size]
            try:
                if zlib.crc32(view) != crc:
                    raise CheckpointFormatError(
                        f"engine {name!r}: corrupt (CRC mismatch)"
                    )
                yield view
            finally:
                view.release()
        finally:
            mm.close()

    def close(self) -> None:
        """Close the underlying file.  Idempotent."""
        self._cleanup()

    def __enter__(self) -> Checkpoint:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def open_checkpoint(path: str | os.PathLike[str]) -> Checkpoint:
    """Open the checkpoint at ``path`` for reading."""
    return Checkpoint(path)


def convert_legacy(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
    """Convert a Phase 1 torch.save checkpoint into the new format.

    torch is imported lazily inside this function only.
    """
    from importlib import import_module
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as pkg_version

    torch: Any = import_module("torch")

    src_path = os.fspath(src)
    dst_path = os.fspath(dst)
    ckpt = torch.load(src_path, map_location="cpu", weights_only=True)

    try:
        tensorrt_version: str | None = pkg_version("tensorrt")
    except PackageNotFoundError:
        tensorrt_version = None

    meta: dict[str, Any] = {
        "whisper_trt_version": ckpt["whisper_trt_version"],
        "dims": ckpt["dims"],
        "decoder_mode": ckpt["decoder_mode"],
        "tensorrt_version": tensorrt_version,
        "converted_from": os.path.basename(src_path),
    }

    engines: dict[str, dict[str, Any]] = {}
    for old_key, new_name in LEGACY_ENGINE_KEYS.items():
        if old_key not in ckpt:
            if old_key in _REQUIRED_LEGACY_KEYS:
                raise CheckpointFormatError(f"legacy checkpoint is missing {old_key!r}")
            continue
        state = ckpt[old_key]
        engine_data = state["engine"]
        if hasattr(engine_data, "numpy"):
            engine_data = memoryview(engine_data.numpy())
        entry: dict[str, Any] = {
            "engine": engine_data,
            "input_names": state["input_names"],
            "output_names": state["output_names"],
        }
        if state.get("input_flattener") is not None:
            entry["input_flattener"] = state["input_flattener"]
        if state.get("output_flattener") is not None:
            entry["output_flattener"] = state["output_flattener"]
        engines[new_name] = entry

    arrays: dict[str, numpy.ndarray] = {
        "audio_encoder.positional_embedding": ckpt["audio_encoder_extra_state"][
            "positional_embedding"
        ]
        .detach()
        .cpu()
        .numpy()
    }

    dst_dir = os.path.dirname(dst_path) or "."
    fd, tmp_path = tempfile.mkstemp(
        dir=dst_dir, prefix=os.path.basename(dst_path) + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as f:
            write_checkpoint(f, meta=meta, engines=engines, arrays=arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dst_path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_path)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="whisper_trt.ckpt")
    sub = parser.add_subparsers(dest="command", required=True)

    p_convert = sub.add_parser("convert", help="convert a Phase 1 checkpoint")
    p_convert.add_argument("src")
    p_convert.add_argument("dst")

    p_info = sub.add_parser("info", help="print checkpoint info as JSON")
    p_info.add_argument("path")

    args = parser.parse_args(argv)

    if args.command == "convert":
        convert_legacy(args.src, args.dst)
        print(f"converted {args.src} -> {args.dst}")
    else:
        with open_checkpoint(args.path) as ckpt:
            info = {
                "meta": ckpt.meta,
                "engines": {name: engine.size for name, engine in ckpt.engines.items()},
                "arrays": list(ckpt.array_names),
            }
            print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
