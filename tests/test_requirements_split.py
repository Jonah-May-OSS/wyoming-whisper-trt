"""Guard that the lean serving image's runtime pins stay in step with the build image's."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS_TXT = REPO_ROOT / "requirements.txt"
REQUIREMENTS_RUNTIME_TXT = REPO_ROOT / "requirements-runtime.txt"

NVIDIA_INDEX_LINE = "--extra-index-url https://pypi.nvidia.com"

BUILD_ONLY_PACKAGES: frozenset[str] = frozenset(
    {
        "torch",
        "openai-whisper",
        "tensorrt",
        "tensorrt-cu13-libs",
        "tensorrt-cu13-bindings",
        "nvidia-modelopt",
        "onnx",
        "onnxscript",
        "onnxruntime",
        "onnx-graphsurgeon",
        "polygraphy",
        "onnxslim",
        "lief",
    }
)

LEAN_PACKAGES: tuple[str, ...] = (
    "tensorrt-lean-cu13",
    "tensorrt-lean-cu13-libs",
    "tensorrt-lean-cu13-bindings",
)

_NAME_RE = re.compile(r"^([A-Za-z0-9_.\-]+)\s*(.*)$")
_OPERATOR_RE = re.compile(r"==|~=|>=|<=|!=|<|>")


def _normalize(name: str) -> str:
    """Normalize a distribution name per PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _pins(path: Path) -> dict[str, str]:
    """Parse a pip requirements file into {normalized name: specifier}."""
    pins: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = _NAME_RE.match(line)
        if match is None:
            continue
        name = match.group(1)
        remainder = match.group(2)
        operator = _OPERATOR_RE.search(remainder)
        if operator is None:
            continue
        start = operator.start()
        pins[_normalize(name)] = remainder[start:].strip()
    return pins


def test_shared_pins_match() -> None:
    base = _pins(REQUIREMENTS_TXT)
    runtime = _pins(REQUIREMENTS_RUNTIME_TXT)
    shared = sorted(set(base) & set(runtime))
    # Every runtime package except the lean TensorRT wheels must also be pinned in
    # the build list, so deleting a pin there cannot silently skip the comparison.
    unshared = sorted(set(runtime) - set(base) - set(LEAN_PACKAGES))
    assert not unshared, (
        f"{REQUIREMENTS_RUNTIME_TXT.name} pins packages that "
        f"{REQUIREMENTS_TXT.name} does not: " + ", ".join(unshared)
    )
    mismatches = [
        f"{name}: {REQUIREMENTS_TXT.name} pins {base[name]!r}, "
        f"{REQUIREMENTS_RUNTIME_TXT.name} pins {runtime[name]!r}"
        for name in shared
        if base[name] != runtime[name]
    ]
    assert not mismatches, (
        "shared packages must pin identical specifiers:\n" + "\n".join(mismatches)
    )


def test_runtime_excludes_build_only_packages() -> None:
    runtime = _pins(REQUIREMENTS_RUNTIME_TXT)
    leaked = sorted(BUILD_ONLY_PACKAGES & set(runtime))
    assert not leaked, (
        f"{REQUIREMENTS_RUNTIME_TXT.name} must not carry build-only packages: "
        + ", ".join(leaked)
    )


def test_runtime_has_lean_trt() -> None:
    base = _pins(REQUIREMENTS_TXT)
    runtime = _pins(REQUIREMENTS_RUNTIME_TXT)
    missing = [name for name in LEAN_PACKAGES if name not in runtime]
    assert not missing, (
        f"{REQUIREMENTS_RUNTIME_TXT.name} is missing lean TensorRT packages: "
        + ", ".join(missing)
    )
    assert "tensorrt" in base, f"{REQUIREMENTS_TXT.name} does not pin tensorrt"
    full = base["tensorrt"]
    drift = [
        f"{name}{runtime[name]!r}" for name in LEAN_PACKAGES if runtime[name] != full
    ]
    assert not drift, (
        "lean and full runtimes must be the same TensorRT release: "
        f"{REQUIREMENTS_TXT.name} pins tensorrt{full!r} but "
        f"{REQUIREMENTS_RUNTIME_TXT.name} pins " + ", ".join(drift)
    )


def test_runtime_lists_nvidia_index() -> None:
    lines = [
        line.strip()
        for line in REQUIREMENTS_RUNTIME_TXT.read_text(encoding="utf-8").splitlines()
    ]
    assert NVIDIA_INDEX_LINE in lines, (
        f"{REQUIREMENTS_RUNTIME_TXT.name} must contain the exact line "
        f"{NVIDIA_INDEX_LINE!r}"
    )
