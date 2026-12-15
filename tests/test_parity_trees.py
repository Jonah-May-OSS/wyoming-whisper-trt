"""Two-tree launch logic of ``script/parity`` (no GPU or torch needed)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "script" / "parity"


def _load_parity():
    loader = importlib.machinery.SourceFileLoader("parity_script", str(SCRIPT))
    spec = importlib.util.spec_from_loader("parity_script", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses look the module up in sys.modules while the class is built.
    sys.modules[spec.name] = module
    loader.exec_module(module)
    return module


parity = _load_parity()

ARGS = ("base.en", "en", 3)


def _launch(tree: Path | None, tmp_path: Path):
    return parity._child_launch(
        tree, tmp_path / "a.pth", [tmp_path / "c.wav"], *ARGS, tmp_path / "o.json"
    )


def test_no_tree_runs_this_script_with_inherited_env(tmp_path: Path) -> None:
    cmd, cwd, env = _launch(None, tmp_path)

    assert cmd[:2] == [sys.executable, str(SCRIPT)]
    assert cwd == SCRIPT.parent.parent
    assert env is None


def test_tree_runs_its_own_script_from_the_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree = tmp_path / "old"
    (tree / "script").mkdir(parents=True)
    (tree / "script" / "parity").write_text("")
    (tree / "torch2trt" / "torch2trt").mkdir(parents=True)
    (tree / "torch2trt" / "torch2trt" / "__init__.py").write_text("")
    monkeypatch.setenv("PYTHONPATH", "/inherited")

    cmd, cwd, env = _launch(tree, tmp_path)

    assert cmd[1] == str(tree.resolve() / "script" / "parity")
    assert cwd == tree.resolve()
    assert env is not None
    assert env["PYTHONPATH"].split(os.pathsep) == [
        str(tree.resolve()),
        str(tree.resolve() / "torch2trt"),
        "/inherited",
    ]
    assert cmd[cmd.index("--single") + 1] == str(tmp_path / "a.pth")


def test_tree_without_script_falls_back_to_this_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PYTHONPATH", raising=False)

    cmd, cwd, env = _launch(tmp_path, tmp_path)

    assert cmd[1] == str(SCRIPT)
    assert cwd == tmp_path.resolve()
    assert env is not None
    assert env["PYTHONPATH"] == str(tmp_path.resolve())


def test_missing_tree_is_rejected(tmp_path: Path) -> None:
    code = parity.main(
        ["--ref", "a", "--new", "b", "--new-tree", str(tmp_path / "nope")]
    )

    assert code == 2


def test_relative_paths_are_resolved_before_children_change_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = {}

    def fake_collect(ckpts, trees, *_args):
        seen["ckpts"], seen["trees"] = ckpts, trees
        raise SystemExit(0)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(parity, "_collect", fake_collect)
    (tmp_path / "old").mkdir()

    with pytest.raises(SystemExit):
        parity.main(["--ref", "a.pth", "--new", "b.pth", "--ref-tree", "old"])

    root = tmp_path.resolve()
    assert seen["ckpts"] == (root / "a.pth", root / "b.pth")
    assert seen["trees"] == (root / "old", None)
