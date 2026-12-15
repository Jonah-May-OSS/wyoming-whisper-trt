"""Engines are built with builder flags when the installed torch2trt accepts them.

The converter is a stand-in, so no GPU or real build is needed.
"""

from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("tensorrt")  # model.py needs TRT to import

from whisper_trt import model


def _run(converter: Any, **kwargs: Any) -> dict[str, Any]:
    module: Any = None
    with patch.object(model.torch2trt, "torch2trt", converter):
        model._torch2trt_convert(module, [], max_workspace_size=1 << 20, **kwargs)
    return converter.seen


class _New:
    """A torch2trt that declares the builder_flags option."""

    def __init__(self) -> None:
        self.seen: dict[str, Any] = {}

    def __call__(
        self,
        module: Any,
        inputs: Any,
        builder_flags: Any = None,
        **kwargs: Any,
    ) -> None:
        self.seen = {"builder_flags": builder_flags, **kwargs}


class _Old:
    """A torch2trt from before the option: it hides unknown keywords."""

    def __init__(self) -> None:
        self.seen: dict[str, Any] = {}

    def __call__(self, module: Any, inputs: Any, **kwargs: Any) -> None:
        self.seen = kwargs


def test_builder_flags_passed_when_supported() -> None:
    seen = _run(_New())
    assert seen["builder_flags"] == model.ENGINE_BUILDER_FLAGS


def test_old_torch2trt_gets_no_builder_flags() -> None:
    assert "builder_flags" not in _run(_Old())


def test_explicit_builder_flags_wins() -> None:
    seen = _run(_New(), builder_flags=("VERSION_COMPATIBLE",))
    assert seen["builder_flags"] == ("VERSION_COMPATIBLE",)


def test_engine_builder_flags_matches_converter() -> None:
    with patch.object(model.torch2trt, "torch2trt", _New()):
        assert model.engine_builder_flags() == model.ENGINE_BUILDER_FLAGS
    with patch.object(model.torch2trt, "torch2trt", _Old()):
        assert model.engine_builder_flags() == ()
