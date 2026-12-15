"""Tests for the lean/full TensorRT runtime selection helpers.

CPU-only: nothing here imports TensorRT. The selection logic is exercised
through a fake importer, and ``lean_incompatibility`` is pure metadata logic.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from whisper_trt.device import TRT_MODULES, import_tensorrt
from whisper_trt.runtime import lean_incompatibility


class _FakeModule:
    """Stand-in for an imported TensorRT module."""

    def __init__(self, name: str) -> None:
        self.name = name


def _fake_importer(
    modules: dict[str, _FakeModule],
) -> Callable[[str], _FakeModule]:
    """Return an importer serving ``modules``; missing names raise ModuleNotFoundError."""

    def importer(name: str) -> _FakeModule:
        module = modules.get(name)
        if module is None:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return module

    return importer


def _broken_importer(name: str) -> _FakeModule:
    """Importer that always fails with a plain ImportError (not ModuleNotFoundError)."""
    raise ImportError("broken")


def _other_name_importer(name: str) -> _FakeModule:
    """Importer whose ModuleNotFoundError names a different module than requested."""
    raise ModuleNotFoundError("missing dependency", name="some_dependency")


def test_trt_modules_order_is_lean_first() -> None:
    """The lean runtime is tried before the full runtime."""
    assert TRT_MODULES[0] == "tensorrt_lean"
    assert TRT_MODULES == ("tensorrt_lean", "tensorrt")


def test_lean_preferred_when_both_installed() -> None:
    """With both runtimes present, tensorrt_lean wins and its name is reported."""
    lean = _FakeModule("tensorrt_lean")
    full = _FakeModule("tensorrt")
    importer = _fake_importer({"tensorrt_lean": lean, "tensorrt": full})

    module, name = import_tensorrt(importer=importer)

    assert name == "tensorrt_lean"
    assert module is lean


def test_falls_back_to_full_tensorrt() -> None:
    """When tensorrt_lean is absent, the full tensorrt module is used."""
    full = _FakeModule("tensorrt")
    importer = _fake_importer({"tensorrt": full})

    module, name = import_tensorrt(importer=importer)

    assert name == "tensorrt"
    assert module is full


def test_no_module_raises_import_error_naming_both() -> None:
    """If nothing imports, the ImportError message names every module tried."""
    importer = _fake_importer({})

    with pytest.raises(ImportError) as excinfo:
        import_tensorrt(importer=importer)

    message = str(excinfo.value)
    assert "tensorrt_lean" in message
    assert "tensorrt" in message


def test_non_module_not_found_error_propagates() -> None:
    """An ImportError that is not ModuleNotFoundError is not swallowed."""
    with pytest.raises(ImportError) as excinfo:
        import_tensorrt(importer=_broken_importer)

    assert str(excinfo.value) == "broken"
    assert not isinstance(excinfo.value, ModuleNotFoundError)


def test_module_not_found_for_other_name_propagates() -> None:
    """A ModuleNotFoundError about a different module is not treated as 'not installed'."""
    with pytest.raises(ModuleNotFoundError):
        import_tensorrt(importer=_other_name_importer)


def test_not_lean_is_always_compatible() -> None:
    """The full runtime can load any engine, even with empty metadata."""
    assert lean_incompatibility({}, lean=False) is None
    assert lean_incompatibility({"builder_flags": []}, lean=False) is None


def test_lean_with_version_compatible_flag_is_compatible() -> None:
    """VERSION_COMPATIBLE in builder_flags means the lean runtime can load it."""
    meta: dict[str, object] = {"builder_flags": ["VERSION_COMPATIBLE", "FP16"]}

    assert lean_incompatibility(meta, lean=True) is None


def test_lean_without_builder_flags_is_incompatible() -> None:
    """Missing builder_flags is reported as a lean incompatibility."""
    message = lean_incompatibility({}, lean=True)

    assert isinstance(message, str)
    assert "VERSION_COMPATIBLE" in message


def test_lean_with_empty_builder_flags_is_incompatible() -> None:
    """An empty builder_flags list does not contain VERSION_COMPATIBLE."""
    message = lean_incompatibility({"builder_flags": []}, lean=True)

    assert isinstance(message, str)
    assert "VERSION_COMPATIBLE" in message


def test_lean_with_non_list_builder_flags_is_incompatible() -> None:
    """A bare string is not a flags list, so it is treated as incompatible."""
    message = lean_incompatibility({"builder_flags": "VERSION_COMPATIBLE"}, lean=True)

    assert isinstance(message, str)
    assert "VERSION_COMPATIBLE" in message


def test_engine_set_load_rejects_non_vc_checkpoint_under_lean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under the lean runtime a non-VC checkpoint fails before any deserialize."""
    from whisper_trt import runtime
    from whisper_trt.ckpt import Checkpoint
    from whisper_trt.errors import IncompatibleEngineError

    monkeypatch.setattr(runtime, "TRT_IS_LEAN", True)
    # trt is never reached: the guard runs before the Logger/Runtime are made.
    monkeypatch.setattr(runtime, "trt", None)
    ck = Checkpoint.__new__(Checkpoint)  # skips opening a file: only meta is read
    ck.meta = {"builder_flags": []}
    with pytest.raises(IncompatibleEngineError, match="VERSION_COMPATIBLE"):
        runtime.EngineSet.load(ck, ["prefill"])
