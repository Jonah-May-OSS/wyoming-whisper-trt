"""Compare Rust decoding and prompt encoding with the actual serving tokenizer on CPU."""

import json
import subprocess
import sys
from pathlib import Path

from whisper_trt.inference import WhisperTRT
from whisper_trt.text import LANGUAGES, TO_LANGUAGE_CODE, Tokenizer, get_tokenizer


def check(binary: Path, name: str, languages: int) -> None:
    """Cover every rank, marker, and streaming prefix of mixed-language text."""
    tokenizer = get_tokenizer(name == "multilingual", num_languages=languages)
    rows = [[i] for i in range(tokenizer.encoding.n_vocab)]
    for text in [
        " Turn on the living room lamp. ",
        "  Café, 日本語, مرحبا, हिन्दी, and 🎉! ",
        "\x1cA\x1f",
    ]:
        ids = tokenizer.encode(text)
        rows.extend(ids[:i] for i in range(len(ids) + 1))
        rows.append([tokenizer.sot, *ids, tokenizer.no_speech, tokenizer.eot])
    # Include whitespace tokens inside a sentence so trimming cannot mask errors.
    for start in range(0, tokenizer.eot, 128):
        rows.append([32, *range(start, min(start + 128, tokenizer.eot)), 33])
    output = subprocess.run(
        [str(binary), name],
        input="".join(json.dumps(row) + "\n" for row in rows).encode(),
        capture_output=True,
        check=True,
    )
    for row, line in zip(rows, output.stdout.splitlines(), strict=True):
        expected = WhisperTRT._decode_tokens(tokenizer, row)
        actual = json.loads(line)
        if expected != actual:
            raise AssertionError((name, row, expected, actual))
    print(name, languages, len(rows), "decoded rows matched")
    check_prompts(binary, tokenizer)


def check_prompts(binary: Path, tokenizer: Tokenizer) -> None:
    """Exercise the production prompt preparation methods without loading CUDA."""
    model = WhisperTRT.__new__(WhisperTRT)
    model.tokenizer = tokenizer
    cases: list[tuple[str, str | None, int]] = [
        (language, None, 449)
        for language in ["AUTO", "EN", "Mandarin", *LANGUAGES, *TO_LANGUAGE_CODE]
    ]
    texts = [
        "",
        "Turn on the living room lamp.",
        "I'm sure we're ready! We\u2019ll see if it's OK.",
        "  Café, 日本語, مرحبا, हिन्दी, and 🎉! ",
        "é e\u0301 װ² Ⅵ ⅔ १२３\u200d🇫🇷…",
        " \n \t \r   A  B \t\n  C\r\n\n",
        "   's  'll\t've\n's s'stt're…",
        "<|yue|> <|0.01|> <|30.02|> <|endoftext",
        " One two three. " * 120,
        "a" * 2048,
    ]
    cases.extend(
        (language, text, size)
        for language in ["en", "auto", "ja"]
        for text in texts
        for size in [4, 6, 32, 449]
    )
    # Individual ranks may not be UTF-8. Joining adjacent ranks with a space
    # also exercises contractions, leading whitespace and multi-byte merges.
    for start in range(0, tokenizer.eot, 32):
        end = min(start + 32, tokenizer.eot)
        text = " ".join(tokenizer.decode([i]) for i in range(start, end))
        cases.append(("auto", text, 4096))
    cases.extend(
        ("en", f"prompt {marker} now", 449)
        for marker in sorted(tokenizer.encoding.special_tokens_set)
    )
    output = subprocess.run(
        [str(binary), "--prompt", str(tokenizer.encoding.n_vocab)],
        input="".join(json.dumps(row) + "\n" for row in cases).encode(),
        capture_output=True,
        check=True,
    )
    for case, line in zip(cases, output.stdout.splitlines(), strict=True):
        language, text, size = case
        model._configure_tokenizer(language)
        try:
            expected = model._prepare_prompt_tokens(size, text)
        except ValueError:
            # tiktoken rejects special markers in untrusted prompt text.
            expected = None
        actual = json.loads(line)
        if expected != actual:
            raise AssertionError((tokenizer.encoding.n_vocab, case, expected, actual))
    print(tokenizer.encoding.n_vocab, len(cases), "prompt rows matched")


if __name__ == "__main__":
    for vocab, count in [("gpt2", 99), ("multilingual", 99), ("multilingual", 100)]:
        check(Path(sys.argv[1]).resolve(), vocab, count)
