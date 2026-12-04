"""Engine builds reuse TensorRT tactic timings through a per-GPU cache file.

The converter is a stand-in, so no GPU or real build is needed.
"""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("tensorrt")  # model.py needs TRT to import

from whisper_trt import model


def _run(converter: Any) -> dict[str, Any]:
    with patch.object(model.torch2trt, "torch2trt", converter):
        model._torch2trt_convert(None, [], max_workspace_size=1 << 20)  # ty: ignore[invalid-argument-type]
    return converter.seen


class _New:
    def __init__(self) -> None:
        self.seen: dict[str, Any] = {}

    def __call__(
        self, module: Any, inputs: Any, timing_cache_path: Any = None, **kwargs: Any
    ) -> None:
        self.seen = {"timing_cache_path": timing_cache_path, **kwargs}


class _Old:
    """A torch2trt from before the option: it hides unknown keywords."""

    def __init__(self) -> None:
        self.seen: dict[str, Any] = {}

    def __call__(self, module: Any, inputs: Any, **kwargs: Any) -> None:
        self.seen = kwargs


def test_cache_is_passed_when_supported(tmp_path: Path) -> None:
    with (
        patch.object(model, "get_cache_dir", return_value=tmp_path),
        patch.object(model, "get_device_arch_tag", return_value="sm86"),
    ):
        seen = _run(_New())
    path = seen["timing_cache_path"]
    assert path.parent == tmp_path
    assert "sm86" in path.name
    assert model.tensorrt.__version__ in path.name


def test_old_torch2trt_gets_no_extra_keyword() -> None:
    assert "timing_cache_path" not in _run(_Old())


def test_explicit_value_wins() -> None:
    converter = _New()
    with patch.object(model.torch2trt, "torch2trt", converter):
        model._torch2trt_convert(None, [], timing_cache_path=None)  # ty: ignore[invalid-argument-type]
    assert converter.seen["timing_cache_path"] is None
