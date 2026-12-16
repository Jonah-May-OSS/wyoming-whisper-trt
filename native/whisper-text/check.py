"""Compare the Rust decoder with the actual serving tokenizer on CPU."""

import json
import subprocess
import sys
from pathlib import Path

from whisper_trt.inference import WhisperTRT
from whisper_trt.text import get_tokenizer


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
    print(name, languages, len(rows), "matched")


if __name__ == "__main__":
    for vocab, count in [("gpt2", 99), ("multilingual", 99), ("multilingual", 100)]:
        check(Path(sys.argv[1]).resolve(), vocab, count)
