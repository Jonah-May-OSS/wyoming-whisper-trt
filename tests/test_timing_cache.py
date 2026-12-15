"""Engine builds reuse TensorRT tactic timings through a per-GPU cache file.

The converter is a stand-in, so no GPU or real build is needed.
"""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("tensorrt")  # model.py needs TRT to import

from torch import nn

from whisper_trt import model


def _run(converter: Any, **options: Any) -> dict[str, Any]:
    with patch.object(model.torch2trt, "torch2trt", converter):
        model._torch2trt_convert(
            nn.Identity(), [], max_workspace_size=1 << 20, **options
        )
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


def test_cache_follows_custom_checkpoint_directory(tmp_path: Path) -> None:
    with (
        patch.object(model, "get_cache_dir", return_value=tmp_path / "default"),
        patch.object(model, "get_device_arch_tag", return_value="sm86"),
    ):
        seen = _run(_New(), cache_dir=tmp_path / "engines")
    assert seen["timing_cache_path"].parent == tmp_path / "engines"
    assert "cache_dir" not in seen


def test_explicit_value_wins() -> None:
    assert _run(_New(), timing_cache_path=None)["timing_cache_path"] is None
