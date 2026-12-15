"""The vendored tokenizer gives ``whisper.tokenizer``'s token ids and text."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load(name: str):
    """Load ``whisper_trt/<name>.py`` alone: the package ``__init__`` imports
    tensorrt and torch, which the unit-test job doesn't have (until Phase 2 T4)."""
    path = Path(__file__).resolve().parent.parent / "whisper_trt" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"wt_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


text = _load("text")

SAMPLES = [
    "Turn on the living room lamp.",
    " Hello, world! It's 3:45 p.m. -- isn't it?",
    "Ünïcödé, 日本語のテキスト, émojis 🎉 and ♪♪ music ♪♪",
    "",
]

CONFIGS = [
    # (multilingual, num_languages, language, task): .en models, v1-v3, v3 (100 langs)
    (False, 99, None, None),
    (True, 99, "en", "transcribe"),
    (True, 100, "de", "translate"),
    (True, 100, None, None),
]


def _pair(multilingual: bool, num_languages: int, language, task):
    whisper_tok = pytest.importorskip("whisper.tokenizer")
    kwargs = {"num_languages": num_languages, "language": language, "task": task}
    return (
        text.get_tokenizer(multilingual, **kwargs),
        whisper_tok.get_tokenizer(multilingual, **kwargs),
    )


@pytest.mark.parametrize("config", CONFIGS)
def test_special_tokens_match_whisper(config) -> None:
    ours, ref = _pair(*config)
    for attr in (
        "eot",
        "sot",
        "transcribe",
        "translate",
        "sot_lm",
        "sot_prev",
        "no_speech",
        "no_timestamps",
        "timestamp_begin",
        "sot_sequence",
        "sot_sequence_including_notimestamps",
        "all_language_tokens",
        "all_language_codes",
        "non_speech_tokens",
    ):
        assert getattr(ours, attr) == getattr(ref, attr), attr
    assert ours.special_tokens == ref.special_tokens
    assert ours.encoding.n_vocab == ref.encoding.n_vocab


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("sample", SAMPLES)
def test_encode_decode_match_whisper(config, sample: str) -> None:
    ours, ref = _pair(*config)
    ids = ours.encode(sample)
    assert ids == ref.encode(sample)
    assert ours.decode(ids) == ref.decode(ids) == sample
    with_ts = [ours.timestamp_begin, *ids, ours.timestamp_begin + 50, ours.eot]
    assert ours.decode(with_ts) == ref.decode(with_ts)
    assert ours.decode_with_timestamps(with_ts) == ref.decode_with_timestamps(with_ts)
    assert ours.split_to_word_tokens(ids) == ref.split_to_word_tokens(ids)


def test_special_token_text_encodes_like_whisper() -> None:
    ours, ref = _pair(True, 99, "en", "transcribe")
    for special in ("<|en|>", "<|transcribe|>", "<|notimestamps|>"):
        got = ours.encode(special, allowed_special="all")
        assert got == ref.encode(special, allowed_special="all")
        assert len(got) == 1


def test_language_aliases_and_errors() -> None:
    tok = text.get_tokenizer(True, language="German")
    assert tok.language == "de"
    assert text.TO_LANGUAGE_CODE["mandarin"] == "zh"
    with pytest.raises(ValueError, match="Unsupported language"):
        text.get_tokenizer(True, language="klingon")


def test_english_only_ignores_language() -> None:
    tok = text.get_tokenizer(False, language="de", task="translate")
    assert tok.language is None
    assert tok.sot_sequence == (tok.sot,)


def test_tokenizer_needs_no_torch() -> None:
    """The point of vendoring: importing it must not pull in torch or whisper."""
    import subprocess

    pkg = Path(__file__).resolve().parent.parent / "whisper_trt"
    code = (
        "import runpy, sys;"
        "[runpy.run_path(p) for p in sys.argv[1:]];"
        "bad = [m for m in ('torch', 'whisper', 'tensorrt') if m in sys.modules];"
        "assert not bad, bad"
    )
    subprocess.run(
        [sys.executable, "-c", code, str(pkg / "text.py"), str(pkg / "audio.py")],
        check=True,
    )
