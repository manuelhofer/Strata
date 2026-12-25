#!/usr/bin/env python3
"""make_token_ban.py: list the tokens whose text uses a script you never want in an answer (for STRATA_TOKEN_BAN).

    python a770/make_token_ban.py --gguf Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --out token-ban.bin

Banned by default: Cyrillic, Armenian, Hebrew, Arabic, Indic, Thai, Lao, Tibetan, Burmese, Georgian, Ethiopic, Khmer and all East Asian
scripts, plus single bytes that can only start such a character. Kept: Latin with all accents, Greek (used in formulas),
math and technical signs, arrows, emoji and the model's control tokens.

DO NOT use this if you want answers in one of those languages: the model can then no longer write them. Reading them in a
prompt still works. The file is a plain list of int32 token ids, little endian, ascending.
"""
import argparse
import collections
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "terminal"), str(ROOT / "terminal" / "tools")]
from strata_tokenizer import Tokenizer  # noqa: E402

BLOCKS = [
    (0x0400, 0x052F, "Cyrillic"), (0x0530, 0x058F, "Armenian"), (0x0590, 0x05FF, "Hebrew"), (0x0600, 0x08FF, "Arabic"),
    (0x0900, 0x0DFF, "Indic"), (0x0E00, 0x0FFF, "Thai, Lao, Tibetan"), (0x1000, 0x109F, "Burmese"),
    (0x10A0, 0x10FF, "Georgian"), (0x1100, 0x11FF, "Korean"), (0x1200, 0x139F, "Ethiopic"),
    (0x1780, 0x17FF, "Khmer"), (0x2E80, 0x2FFF, "Chinese"), (0x3000, 0x303F, "East Asian punctuation"),
    (0x3040, 0x30FF, "Japanese"), (0x3100, 0x318F, "East Asian"), (0x31A0, 0x9FFF, "Chinese"),
    (0xA000, 0xA4CF, "Yi"), (0xAC00, 0xD7FF, "Korean"), (0xF900, 0xFAFF, "Chinese"),
    (0xFF00, 0xFFEF, "full-width forms"), (0x20000, 0x3FFFF, "Chinese"),
]


def script_of(raw: bytes):
    for char in raw.decode("utf-8", "ignore"):
        for first, last, name in BLOCKS:
            if first <= ord(char) <= last:
                return name
    # An unfinished character: a lead byte E4..ED can only become East Asian text, D0..D4 only Cyrillic (or Armenian).
    i = len(raw) - 1
    while i >= 0 and 0x80 <= raw[i] < 0xC0:
        i -= 1
    if i >= 0 and raw[i] >= 0xC0:
        size = 2 if raw[i] < 0xE0 else 3 if raw[i] < 0xF0 else 4
        if len(raw) - i < size and (0xE4 <= raw[i] <= 0xED or 0xD0 <= raw[i] <= 0xD4):
            return "unfinished character"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="first file of the model (holds the vocabulary)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=248320, help="rows of the output head (Qwen4-35B-A3B: 248320)")
    a = ap.parse_args()
    tok = Tokenizer.from_gguf(a.gguf)
    ids, count = [], collections.Counter()
    for i in range(a.vocab):
        try:
            raw = bytes(tok.token_bytes(i))
        except Exception:
            continue  # unused row
        name = script_of(raw)
        if name:
            ids.append(i)
            count[name] += 1
    Path(a.out).write_bytes(struct.pack(f"<{len(ids)}i", *ids))
    print(f"{len(ids)} of {a.vocab} tokens banned: {dict(count.most_common())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
