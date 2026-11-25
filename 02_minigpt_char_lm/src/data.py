"""Tokenizer + dataset utilities.

Two tokenizer families are supported:

* ``CharTokenizer``  -- the W02 character-level tokenizer (unchanged).
* ``HFBpeTokenizer`` -- byte-level BPE from HuggingFace ``tokenizers``, used by W03.

Two dataset families:

* ``NextTokenDataset`` -- windows over an in-memory tensor (W02, char level).
* ``BinDataset``       -- windows over a ``uint16`` memmap, optionally with a
  per-token loss mask (W03 pretrain + SFT).
"""

import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset


class CharTokenizer:
    def __init__(self, chars):
        self.itos = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return cls(meta["chars"])

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"chars": self.itos, "vocab_size": self.vocab_size}, f, ensure_ascii=False, indent=2)

    @property
    def vocab_size(self):
        return len(self.itos)

    def encode(self, text):
        unknown = sorted({c for c in text if c not in self.stoi})
        if unknown:
            raise KeyError(f"characters not in vocabulary: {unknown[:10]}")
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


# --------------------------------------------------------------------------- #
# BPE (W03)
# --------------------------------------------------------------------------- #

EOT = "<|endoftext|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
END = "<|end|>"
SPECIAL_TOKENS = [EOT, USER, ASSISTANT, END]


class HFBpeTokenizer:
    """Thin wrapper around ``tokenizers.Tokenizer`` with named chat specials."""

    def __init__(self, tok):
        self.tok = tok
        self.eot_id = tok.token_to_id(EOT)
        self.user_id = tok.token_to_id(USER)
        self.assistant_id = tok.token_to_id(ASSISTANT)
        self.end_id = tok.token_to_id(END)
        missing = [n for n, i in ((EOT, self.eot_id), (USER, self.user_id),
                                 (ASSISTANT, self.assistant_id), (END, self.end_id)) if i is None]
        if missing:
            raise ValueError(f"tokenizer is missing special tokens: {missing}")

    @classmethod
    def load(cls, path):
        from tokenizers import Tokenizer

        return cls(Tokenizer.from_file(path))

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.tok.save(path)

    @property
    def vocab_size(self):
        return self.tok.get_vocab_size()

    def encode(self, text, add_special_tokens=False):
        return self.tok.encode(text, add_special_tokens=add_special_tokens).ids

    def encode_batch(self, texts, num_threads=None):
        encs = self.tok.encode_batch(list(texts), add_special_tokens=False)
        return [e.ids for e in encs]

    def decode(self, ids, skip_special_tokens=True):
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)


def chat_ids(tok, turns, add_generation_prompt=True):
    """Canonical chat template shared by data prep, sampling and ``chat.py``.

    ``<EOT><USER>\\n{q}\\n<ASSISTANT>\\n{a}<END>``
    """
    ids = [tok.eot_id]
    for i, (role, text) in enumerate(turns):
        if role == "user":
            ids += [tok.user_id] + tok.encode("\n" + text.strip() + "\n") + [tok.assistant_id] + tok.encode("\n")
        elif role == "assistant":
            ids += tok.encode(text.strip()) + [tok.end_id]
        else:
            raise ValueError(f"unknown role: {role}")
    if not add_generation_prompt and turns and turns[-1][0] == "assistant":
        pass
    return ids


def chat_prompt(tok, question, history=None):
    turns = list(history or []) + [("user", question)]
    return chat_ids(tok, turns)


def chat_example(tok, question, answer):
    """Return (ids, loss_mask), mask aligned to *token positions*.

    ``mask[j] == 1`` means "token j is supervised". The shift to prediction
    positions happens exactly once, inside ``BinDataset`` (``mask[i+1:i+block+1]``,
    since position ``t`` predicts token ``t+1``).

    Do NOT shift here as well: doing it twice moved the whole supervision window
    one slot to the right, so the model was trained on the newline before the
    answer but never on the trailing ``<|end|>`` -- which is why W03/W04 answers
    could not stop.
    """
    prompt = chat_ids(tok, [("user", question)])
    answer_ids = tok.encode(answer.strip()) + [tok.end_id]
    ids = prompt + answer_ids
    mask = [0] * len(prompt) + [1] * len(answer_ids)
    return ids, mask


@torch.no_grad()
def generate_chat(model, tok, question, history=None, max_new_tokens=200, temperature=0.8,
                  top_k=50, n_ctx=512, device="cuda"):
    """Greedy-ish chat generation that stops on <|end|>; returns the answer text."""
    prompt = chat_prompt(tok, question, history=history)
    prompt = prompt[-(n_ctx - 1):]
    idx = torch.tensor([prompt], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature,
                         top_k=top_k, stop_token=tok.end_id)
    new_ids = out[0, len(prompt):].tolist()
    return tok.decode(new_ids).strip()


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #


def read_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def train_val_split(text, val_frac=0.1):
    n = int(len(text) * (1.0 - val_frac))
    return text[:n], text[n:]


class NextTokenDataset(Dataset):
    """Random contiguous windows over one flat token tensor."""

    def __init__(self, tokens, block_size, length=None, seed=0):
        assert len(tokens) > block_size + 1, "corpus smaller than block_size"
        self.tokens = tokens
        self.block_size = block_size
        self.length = length if length is not None else max(1, (len(tokens) - block_size) // block_size)
        self.rng = torch.Generator().manual_seed(seed)

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        i = int(torch.randint(0, len(self.tokens) - self.block_size - 1, (1,), generator=self.rng))
        chunk = self.tokens[i : i + self.block_size + 1]
        return chunk[:-1].clone(), chunk[1:].clone()


class BinDataset(Dataset):
    """Random windows over a uint16 ``.bin`` memmap, with an optional uint8 loss mask.

    ``sample_batch`` is vectorised (one fancy-index per batch) which matters a lot
    once the corpus is 1B tokens: per-sample Python indexing would dominate.
    """

    def __init__(self, bin_path, block_size, mask_path=None, length=100000, seed=0, dtype=np.uint16):
        self.tokens = np.memmap(bin_path, dtype=dtype, mode="r")
        assert len(self.tokens) > block_size + 1, f"{bin_path} shorter than block_size"
        self.mask = np.memmap(mask_path, dtype=np.uint8, mode="r") if mask_path else None
        if self.mask is not None:
            assert len(self.mask) == len(self.tokens), "mask length mismatch"
        self.block_size = block_size
        self.length = length
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.length

    def _window(self, start):
        chunk = np.asarray(self.tokens[start : start + self.block_size + 1])
        return chunk

    def __getitem__(self, _):
        hi = len(self.tokens) - self.block_size - 1
        i = int(self.rng.integers(0, hi))
        chunk = self._window(i)
        x = torch.from_numpy(chunk[:-1].astype(np.int64))
        y = torch.from_numpy(chunk[1:].astype(np.int64))
        if self.mask is None:
            return x, y
        m = torch.from_numpy(np.asarray(self.mask[i + 1 : i + self.block_size + 1]).astype(np.float32))
        return x, y, m

    def sample_batch(self, batch_size, device):
        hi = len(self.tokens) - self.block_size - 1
        starts = self.rng.integers(0, hi, size=batch_size)
        offsets = starts[:, None] + np.arange(self.block_size + 1)[None, :]
        chunk = np.asarray(self.tokens[offsets])
        x = torch.from_numpy(chunk[:, :-1].astype(np.int64)).to(device, non_blocking=True)
        y = torch.from_numpy(chunk[:, 1:].astype(np.int64)).to(device, non_blocking=True)
        if self.mask is None:
            return x, y
        m = np.asarray(self.mask[offsets[:, 1:]])
        m = torch.from_numpy(m.astype(np.float32)).to(device, non_blocking=True)
        return x, y, m


class MixedBinDataset:
    """Weighted mix of several ``.bin`` corpora (W04: TinyStories + FineWeb-Edu).

    Each sample independently draws a source, so every batch already has the target
    ratio -- no need to physically interleave the files when the ratio changes.
    """

    def __init__(self, sources, block_size, seed=0, dtype=np.uint16):
        self.datasets = []
        weights = []
        for path, w in sources:
            self.datasets.append(BinDataset(path, block_size, length=100000, seed=seed, dtype=dtype))
            weights.append(float(w))
        total = sum(weights)
        assert total > 0, "weights must be positive"
        self.weights = [w / total for w in weights]
        self.block_size = block_size
        self.rng = np.random.default_rng(seed)
        self.length = 100000

    def __len__(self):
        return self.length

    def sample_batch(self, batch_size, device):
        who = self.rng.choice(len(self.datasets), size=batch_size, p=self.weights)
        xs, ys = [], []
        for k, ds in enumerate(self.datasets):
            n = int((who == k).sum())
            if n == 0:
                continue
            hi = len(ds.tokens) - self.block_size - 1
            starts = ds.rng.integers(0, hi, size=n)
            offsets = starts[:, None] + np.arange(self.block_size + 1)[None, :]
            chunk = np.asarray(ds.tokens[offsets])
            xs.append(chunk[:, :-1].astype(np.int64))
            ys.append(chunk[:, 1:].astype(np.int64))
        x = torch.from_numpy(np.concatenate(xs)).to(device, non_blocking=True)
        y = torch.from_numpy(np.concatenate(ys)).to(device, non_blocking=True)
        return x, y
