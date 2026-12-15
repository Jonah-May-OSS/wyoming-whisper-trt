# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

"""Public API for the whisper_trt package."""

from typing import TYPE_CHECKING, Any

from .__version__ import __version__
from ._quant import int8_available
from .cache import get_cache_dir, set_cache_dir
from .device import get_device_arch_tag, get_trt_version_tag
from .errors import EngineContextError, IncompatibleEngineError
from .inference import WhisperTRT, load_trt_model
from .settings import (
    LARGE_MODELS,
    MODEL_FILENAMES,
    BuildSettings,
    auto_workspace_mb,
    find_cached_workspace_mb,
    find_cached_workspaces_mb,
    get_model_filename,
)

if TYPE_CHECKING:
    from .model import WhisperTRTBuilder


def __getattr__(name: str) -> Any:
    # The builder pulls in torch, torch2trt and openai-whisper, which the
    # serving path never needs: resolve it only when something asks for it.
    if name == "WhisperTRTBuilder":
        from .model import WhisperTRTBuilder

        return WhisperTRTBuilder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "LARGE_MODELS",
    "MODEL_FILENAMES",
    "BuildSettings",
    "EngineContextError",
    "IncompatibleEngineError",
    "WhisperTRT",
    "WhisperTRTBuilder",
    "__version__",
    "auto_workspace_mb",
    "find_cached_workspace_mb",
    "find_cached_workspaces_mb",
    "get_cache_dir",
    "get_device_arch_tag",
    "get_model_filename",
    "get_trt_version_tag",
    "int8_available",
    "load_trt_model",
    "set_cache_dir",
]
