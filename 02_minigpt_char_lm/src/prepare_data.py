"""Build data/corpus.txt + data/tokenizer.json for the char-level run.

python src/prepare_data.py --source tiny_shakespeare
python src/prepare_data.py --source file --path /path/to/book.txt
python src/prepare_data.py --source synthetic     # fully offline fallback
"""

import argparse
import os
import random
import urllib.request

from data import CharTokenizer

MIRRORS = [
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "https://cdn.jsdelivr.net/gh/karpathy/char-rnn@master/data/tinyshakespeare/input.txt",
    "https://hf-mirror.com/datasets/karpathy/tiny_shakespeare/resolve/main/tiny_shakespeare.txt",
]

WORDS = (
    "the a an and or but so then when while if because king queen soldier fool night day "
    "love death fear hope crown sword word hand eye heart blood time world father son "
    "speak tell know think see come go take give keep find leave hear make say ask"
).split()
NOUNS = "king queen soldier fool night day crown sword word hand eye heart time world father son".split()
VERBS = "speaks tells knows thinks sees comes goes takes gives keeps finds leaves hears makes says asks".split()


def synthetic_corpus(n_lines=6000, seed=0):
    """Deterministic pseudo-language: strict local syntax, no global structure."""
    rng = random.Random(seed)
    lines = []
    for _ in range(n_lines):
        who = rng.choice(NOUNS)
        verb = rng.choice(VERBS)
        what = rng.choice(NOUNS)
        tail = rng.choice(["and then", "but then", "so then", "while", "because"])
        lines.append(f"the {who} {verb} the {what}, {tail} the {rng.choice(WORDS)} {rng.choice(NOUNS)}.")
    return "\n".join(lines) + "\n"


def download(urls, dst, timeout=60):
    for url in urls:
        try:
            print(f"trying {url}")
            with urllib.request.urlopen(url, timeout=timeout) as r, open(dst, "wb") as f:
                f.write(r.read())
            print(f"ok -> {dst} ({os.path.getsize(dst)} bytes)")
            return url
        except Exception as exc:  # noqa: BLE001
            print(f"  failed: {exc}")
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["tiny_shakespeare", "synthetic", "file"], default="tiny_shakespeare")
    p.add_argument("--path", default=None)
    p.add_argument("--out-dir", default="data")
    p.add_argument("--max-chars", type=int, default=1_000_000)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    corpus_path = os.path.join(args.out_dir, "corpus.txt")

    if args.source == "file":
        assert args.path, "--path is required for --source file"
        with open(args.path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        source_note = args.path
    elif args.source == "synthetic":
        text = synthetic_corpus()
        source_note = "synthetic deterministic pseudo-language"
    else:
        tmp = corpus_path + ".download"
        used = download(MIRRORS, tmp)
        if used:
            with open(tmp, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            os.remove(tmp)
            source_note = used
        else:
            print("all mirrors failed, falling back to synthetic corpus")
            text = synthetic_corpus()
            source_note = "synthetic (tiny_shakespeare download failed)"

    text = text[: args.max_chars]
    with open(corpus_path, "w", encoding="utf-8") as f:
        f.write(text)

    tok = CharTokenizer.from_text(text)
    tok.save(os.path.join(args.out_dir, "tokenizer.json"))

    with open(os.path.join(args.out_dir, "data_card.md"), "w", encoding="utf-8") as f:
        f.write("# W02 data card\n\n")
        f.write(f"- source: {source_note}\n")
        f.write(f"- chars: {len(text):,}\n")
        f.write(f"- vocab: {tok.vocab_size}\n")
        f.write(f"- characters: {''.join(tok.itos)!r}\n")

    print(f"corpus {len(text):,} chars, vocab {tok.vocab_size}, source: {source_note}")


if __name__ == "__main__":
    main()
