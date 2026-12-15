"""SFT loss-mask alignment tests (no pytest needed: `python tests/test_sft_loss_mask.py`).

Regression for the E2/E3 double-shift bug
-------------------------------------------
``chat_example()`` used to return a mask already shifted to prediction positions
(``mask[1:] + [0]``), while ``BinDataset.sample_batch()`` shifts again by reading
``mask[offsets[:, 1:]]`` (position ``t`` predicts token ``t+1``).  The two shifts
cancel into a net one-slot error to the right:

  * the last prompt token (the newline after ``<|assistant|>``) was supervised;
  * the trailing ``<|end|>`` was **never** supervised.

That is the mechanism behind "the model answers correctly but never stops".
The contract enforced here is the token-level one:

    mask[j] == 1  <=>  token j must be predicted (i.e. ids[j] is answer-side)

and the single shift lives in ``BinDataset``.
"""

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from data import BinDataset, chat_example, chat_ids  # noqa: E402
from prepare_sft import pack  # noqa: E402

FAILED = []


class FakeTok:
    """Deterministic stand-in for HFBpeTokenizer: no tokenizer file needed."""

    eot_id = 1
    user_id = 2
    assistant_id = 3
    end_id = 4

    def encode(self, text, add_special_tokens=False):
        return [10 + (ord(c) % 90) for c in text]


def check(name, fn):
    try:
        fn()
        print(f"PASS  {name}")
    except AssertionError as exc:
        FAILED.append(name)
        print(f"FAIL  {name}: {exc}")


# --------------------------------------------------------------------------- #
# 1. chat_example produces a token-level mask ending on <|end|>
# --------------------------------------------------------------------------- #


def test_mask_is_token_aligned():
    tok = FakeTok()
    q, a = "Who are you?", "I am MiniGPT, a small language model."
    prompt = chat_ids(tok, [("user", q)])
    answer_ids = tok.encode(a) + [tok.end_id]
    ids, mask = chat_example(tok, q, a)

    assert ids == prompt + answer_ids, "ids must be prompt + answer + <|end|>"
    assert len(mask) == len(ids), f"mask/ids length mismatch: {len(mask)} vs {len(ids)}"
    assert mask == [0] * len(prompt) + [1] * len(answer_ids), \
        "mask must be 0 on the prompt and 1 on exactly the answer tokens"

    assert ids[-1] == tok.end_id, "example must end with <|end|>"
    assert mask[-1] == 1, "<|end|> must be supervised (this is what the bug broke)"
    assert sum(mask) == len(answer_ids), \
        f"supervised {sum(mask)} tokens, expected {len(answer_ids)} answer tokens"


# --------------------------------------------------------------------------- #
# 2. BinDataset reads the mask exactly once shifted (prediction positions)
# --------------------------------------------------------------------------- #


def test_dataset_window_alignment():
    """Emulate `mask[offsets[:, 1:]]` and check which y positions are supervised."""
    tok = FakeTok()
    q, a = "Tell me about cats.", "A cat is a small animal with soft fur."
    prompt = chat_ids(tok, [("user", q)])
    answer_ids = tok.encode(a) + [tok.end_id]
    ids, mask = chat_example(tok, q, a)
    P, A = len(prompt), len(answer_ids)
    block = 8

    covered = 0
    for i in range(0, len(ids) - block):
        y = ids[i + 1: i + block + 1]          # what position t must predict
        m = mask[i + 1: i + block + 1]         # what BinDataset.sample_batch() feeds
        for t, (yt, mt) in enumerate(zip(y, m)):
            want = 1 if yt in answer_ids and (i + t + 1) >= P else 0
            if yt == tok.end_id:
                assert mt == 1, f"window i={i}: <|end|> at t={t} is not supervised"
                covered += 1
            assert mt == want, (
                f"window i={i} t={t}: token {yt} supervised={mt}, expected {want} "
                f"(prompt ends at {P - 1})")

    assert covered > 0, "no window ever contained <|end|> -- test is vacuous"


# --------------------------------------------------------------------------- #
# 3. the old double-shifted mask must fail the same probe
# --------------------------------------------------------------------------- #


def test_old_shift_is_detected():
    """Prove the assertion above is not vacuous: the buggy mask misses <|end|>."""
    tok = FakeTok()
    q, a = "Hello", "Hello! How can I help you today?"
    ids, mask = chat_example(tok, q, a)
    buggy = mask[1:] + [0]  # the removed line in chat_example()

    block = 4
    missed = 0
    for i in range(0, len(ids) - block):
        y = ids[i + 1: i + block + 1]
        m = buggy[i + 1: i + block + 1]
        for yt, mt in zip(y, m):
            if yt == tok.end_id and mt == 0:
                missed += 1
    assert missed > 0, "the old mask supervised every <|end|> -- bug description wrong"


# --------------------------------------------------------------------------- #
# 4. end-to-end through BinDataset.sample_batch
# --------------------------------------------------------------------------- #


def test_end_to_end_sample_batch():
    tok = FakeTok()
    ex = []
    for q, a in [("Who are you?", "I am MiniGPT."), ("Hi", "Hello! How can I help you?")]:
        ids, mask = chat_example(tok, q, a)
        ex.append((ids, mask))

    with tempfile.TemporaryDirectory() as tmp:
        prefix = os.path.join(tmp, "sft")
        # no truncation here: keep both examples intact to test the read path
        ids_all = np.asarray([t for ids, _ in ex for t in ids], dtype=np.uint16)
        mask_all = np.asarray([t for _, mask in ex for t in mask], dtype=np.uint8)
        assert len(ids_all) == len(mask_all)
        ids_all.tofile(prefix + ".bin")
        mask_all.tofile(prefix + "_mask.bin")

        block = 16
        ds = BinDataset(prefix + ".bin", block, mask_path=prefix + "_mask.bin", seed=0)
        hits = 0
        try:
            for _ in range(400):
                x, y, m = ds.sample_batch(8, torch.device("cpu"))
                mask_b = m.bool()
                ends = y == tok.end_id
                assert not (ends & ~mask_b).any(), \
                    "a <|end|> appeared in y with mask=0: end token is not being trained"
                hits += int((ends & mask_b).sum())
        finally:
            # Windows cannot remove the temp files until both memmaps are released.
            del ds

    assert hits > 0, "sample_batch never sampled a window containing <|end|>"


# --------------------------------------------------------------------------- #
# 5. truncation must not delete <|end|>
# --------------------------------------------------------------------------- #


def test_pack_keeps_end_when_truncating():
    tok = FakeTok()
    block = 512
    prompt = chat_ids(tok, [("user", "Write a story about a cat.")])
    long_answer = [20 + (i % 100) for i in range(4000)] + [tok.end_id]
    ids = prompt + long_answer
    mask = [0] * len(prompt) + [1] * len(long_answer)
    assert len(ids) > block

    with tempfile.TemporaryDirectory() as tmp:
        prefix = os.path.join(tmp, "t")
        pack([(ids, mask)], prefix, block, end_id=tok.end_id)
        arr = np.fromfile(prefix + ".bin", dtype=np.uint16)
        marr = np.fromfile(prefix + "_mask.bin", dtype=np.uint8)

    assert len(arr) == block, len(arr)
    assert int(arr[-1]) == tok.end_id, \
        "truncated example lost its <|end|>: the model can never learn to stop"
    assert int(marr[-1]) == 1, "re-attached <|end|> must be supervised"


if __name__ == "__main__":
    check("chat_example mask is token-aligned and ends on <|end|>", test_mask_is_token_aligned)
    check("dataset window supervises <|end|> only", test_dataset_window_alignment)
    check("old double-shifted mask is caught by the probe", test_old_shift_is_detected)
    check("BinDataset.sample_batch end-to-end", test_end_to_end_sample_batch)
    check("pack keeps <|end|> when truncating", test_pack_keeps_end_when_truncating)
    if FAILED:
        print(f"\n{len(FAILED)} test(s) failed: {FAILED}")
        sys.exit(1)
    print("\nall SFT loss-mask tests passed")
