"""Two-tree launch logic of ``script/parity`` (no GPU or torch needed)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import subprocess
import sys
import wave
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


@pytest.mark.parametrize(
    ("rate", "channels", "width"),
    [(16000, 1, 2), (44100, 1, 2), (16000, 2, 2), (16000, 1, 1)],
)
def test_only_native_pcm_bypasses_ffmpeg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rate: int,
    channels: int,
    width: int,
) -> None:
    clip = tmp_path / "input.WAV"
    with wave.open(str(clip), "wb") as writer:
        writer.setparams((channels, width, rate, 0, "NONE", ""))
        writer.writeframes(b"\x00\x80\x00\x40")
    calls = []

    def convert(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        calls.append(cmd[0])
        return subprocess.CompletedProcess(cmd, 0, stdout=b"\x00\x20")

    monkeypatch.setattr(parity.subprocess, "run", convert)
    samples = parity._load_audio(clip)
    assert samples.dtype.name == "float32"
    if (rate, channels, width) == (16000, 1, 2):
        assert samples.tolist() == [-1.0, 0.5]
        assert calls == []
    else:
        assert samples.tolist() == [0.25]
        assert calls == ["ffmpeg"]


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


def test_native_child_uses_explicit_benchmark_arguments(tmp_path: Path) -> None:
    binary = tmp_path / "whisper-server"
    clips = [tmp_path / "a.wav", tmp_path / "space b.flac"]
    checkpoint = tmp_path / "model.wtrt"
    out = tmp_path / "out.json"
    cmd, cwd, env = parity._child_launch(None, checkpoint, clips, *ARGS, out, binary)
    assert cmd == [
        str(binary.resolve()),
        "--checkpoint",
        str(checkpoint),
        "--language",
        "en",
        "--runs",
        "3",
        "--out",
        str(out),
        "--clips",
        *map(str, clips),
    ]
    assert cwd == SCRIPT.parent.parent
    assert env is None


def test_invalid_native_configuration_is_rejected(tmp_path: Path) -> None:
    argv = ["--ref", "a", "--new", "b", "--new-native", str(tmp_path / "missing")]
    assert parity.main(argv) == 2
    with pytest.raises(SystemExit, match="2"):
        parity.main([*argv, "--new-tree", str(tmp_path)])


@pytest.mark.parametrize(("text", "code"), [("lamp", 0), ("different", 1)])
def test_native_rounds_merge_cpu_and_compare_transcripts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    text: str,
    code: int,
) -> None:
    clip = tmp_path / "clip.wav"
    with wave.open(str(clip), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(16))
    output = tmp_path / "result.json"
    launches = []

    def launch(cmd: list[str], **kwargs: object) -> None:
        is_native = "--checkpoint" in cmd
        launches.append(is_native)
        assert kwargs["check"] is True
        assert cmd[-1] == str(clip.resolve())
        entry = {
            "text": text if is_native else "lamp",
            "deterministic": True,
            "ms": [4.0, 6.0],
        }
        if is_native:
            entry["cpu_ms"] = [0.5, 1.5]
        # Historical reference checkouts have no CPU field.
        payload = {"clips": {cmd[-1]: entry}, "load_s": 0.4}
        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(payload))

    monkeypatch.setattr(parity.subprocess, "run", launch)
    assert (
        parity.main(
            [
                "--ref",
                "a",
                "--new",
                "b",
                "--new-native",
                sys.executable,
                "--clips",
                str(clip),
                "--rounds",
                "2",
                "--runs",
                "2",
                "--json",
                str(output),
            ]
        )
        == code
    )
    assert launches == [False, True, False, True]
    result = json.loads(output.read_text())
    assert result["new"]["cpu_ms"][str(clip.resolve())] == [0.5, 1.5] * 2
    assert result["ref"]["cpu_ms"] == {}
    assert "20.0" in capsys.readouterr().out


def test_incomplete_native_timings_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(parity.subprocess, "run", lambda *args, **kwargs: None)
    out = tmp_path / "out.json"
    clip = tmp_path / "clip.wav"
    out.write_text(json.dumps({"clips": {str(clip.resolve()): {"ms": [1.0]}}}))
    with pytest.raises(ValueError, match="number of timings"):
        parity._run_child(
            None, tmp_path / "a", [clip], *ARGS, out, Path(sys.executable)
        )
