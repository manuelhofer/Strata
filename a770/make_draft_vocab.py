#!/usr/bin/env python3
"""make_draft_vocab.py: extend a shipped draft vocabulary by the tokens of your own language and texts (for --mtp-draft-vocab).

    python a770/make_draft_vocab.py --gguf Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
        --base terminal/data/draft_vocab_latin.bin --words /usr/share/hunspell/de_DE.dic --out draft_vocab.bin [text files ...]

The draft layer can only propose tokens from this list. A missing token costs a draft, never a wrong answer: the full
model still checks every token. --words takes a hunspell .dic file or a plain word list (UTF-8, or ISO-8859-1 as older
dictionaries use). Text files are read as UTF-8.
"""
import argparse
import sys
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "terminal"), str(ROOT / "terminal" / "tools")]
from strata_tokenizer import Tokenizer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="first file of the model (holds the vocabulary)")
    ap.add_argument("--base", default=str(ROOT / "terminal" / "data" / "draft_vocab_latin.bin"))
    ap.add_argument("--words", action="append", default=[], help="hunspell .dic or word list, may be repeated")
    ap.add_argument("--out", required=True)
    ap.add_argument("texts", nargs="*")
    a = ap.parse_args()
    tok = Tokenizer.from_gguf(a.gguf)
    ids = list(array("i", Path(a.base).read_bytes()))
    have, base = set(ids), len(ids)

    def add(text: str) -> None:
        for i in sorted(set(tok.encode(text)) - have):
            have.add(i)
            ids.append(i)

    for name in a.texts:
        add(Path(name).read_text(encoding="utf-8", errors="ignore"))
    for name in a.words:
        raw = Path(name).read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("iso-8859-1")
            print(f"{name}: not UTF-8, read as ISO-8859-1")
        lines = text.splitlines()
        if lines and lines[0].strip().isdigit():
            lines = lines[1:]  # hunspell: the first line is the number of words
        words = [w.split("/")[0].strip() for w in lines if w.strip() and not w.startswith("#")]
        add(" ".join(words))                       # as inside a sentence, with a leading space
        add("\n".join(w[:1].upper() + w[1:] for w in words))   # at the start of a line, capitalized
    Path(a.out).write_bytes(array("i", ids).tobytes())
    print(f"{base} tokens from the base list + {len(ids) - base} new = {len(ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
