"""W04 data pipeline: TinyStories + FineWeb-Edu (smollm-corpus) -> 16k BPE -> uint16 bins.

W03 只用 TinyStories（536M token，3 epoch 就吃满了）。W04 要真 scale，必须换更大的语料：
FineWeb-Edu 的 10 个分片（每片约 2.5 亿 token）提供通用英文，TinyStories 保留故事/对话语感。

    python src/prepare_w04.py all \
        --ts-dir /root/data/llm_w03/raw \
        --fw-dir /root/data/llm_w04/raw \
        --out-dir /root/data/llm_w04/data \
        --vocab 16384 --block-size 512

Outputs:
    tokenizer.json           BPE 16384（在 ts+fw 混合流上训练）
    ts.bin / ts_val.bin      TinyStories
    fw.bin / fw_val.bin      FineWeb-Edu（最后一片留作 val）
    sft_train.bin / mask     复用 W03 的 Instruct + 身份问答，扩了身份答案多样性
    meta.json
"""

import argparse
import glob
import json
import os

import numpy as np

from data import SPECIAL_TOKENS, HFBpeTokenizer
from prepare_w03 import build_sft, clean, iter_documents, log

TS_TRAIN = "TinyStoriesV2-GPT4-train.txt"
TS_VALID = "TinyStoriesV2-GPT4-valid.txt"
INSTRUCT = "TinyStories-Instruct-train.txt"


# --------------------------------------------------------------------------- #
# corpus readers
# --------------------------------------------------------------------------- #


def iter_parquet_file(path, min_chars=200):
    """Yield raw ``text`` values from one parquet shard."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    col = "text" if "text" in names else names[0]
    n = 0
    for batch in pf.iter_batches(batch_size=2000, columns=[col]):
        for t in batch.column(col).to_pylist():
            if not t or len(t) < min_chars:
                continue
            n += 1
            yield t
    log(f"[parquet] {os.path.basename(path)}: {n} docs")


def iter_parquet_texts(dir_path, min_chars=200):
    """Yield raw ``text`` values from every parquet shard, in file order."""
    files = sorted(glob.glob(os.path.join(dir_path, "*.parquet")))
    if not files:
        raise SystemExit(f"no parquet files under {dir_path}")
    for path in files:
        yield from iter_parquet_file(path, min_chars)


def round_robin(*iters):
    """Interleave document streams so the BPE trainer sees one homogeneous mix."""
    alive = list(iters)
    while alive:
        nxt = []
        for it in alive:
            try:
                yield next(it)
            except StopIteration:
                continue
            nxt.append(it)
        alive = nxt


def take_chars(docs, n_chars):
    total = 0
    for d in docs:
        d = clean(d)
        if not d:
            continue
        yield d
        total += len(d)
        if total >= n_chars:
            return


# --------------------------------------------------------------------------- #
# tokenizer
# --------------------------------------------------------------------------- #


def train_tokenizer_mixed(ts_path, fw_dir, out_path, vocab_size, sample_mb=300):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    half = sample_mb << 20
    log(f"[tokenizer] vocab={vocab_size}, {sample_mb} MB TinyStories + {sample_mb} MB FineWeb")
    docs = round_robin(
        take_chars(iter_documents(ts_path), half),
        take_chars(iter_parquet_texts(fw_dir), half),
    )
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=list(SPECIAL_TOKENS),
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(docs, trainer=trainer)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tok.save(out_path)
    log(f"[tokenizer] vocab={tok.get_vocab_size()} -> {out_path}")
    return HFBpeTokenizer.load(out_path)


# --------------------------------------------------------------------------- #
# encoding
# --------------------------------------------------------------------------- #


def encode_docs(tok, docs, out_bin, max_tokens=None, chunk_docs=512, dtype=np.uint16):
    log(f"[encode] -> {out_bin} (cap {max_tokens/1e6:.0f}M)" if max_tokens else f"[encode] -> {out_bin}")
    buf, batch, total, seen = [], [], 0, 0

    def flush(b):
        nonlocal total
        for ids in tok.encode_batch(b):
            buf.append(np.asarray(ids, dtype=dtype))
            buf.append(np.asarray([tok.eot_id], dtype=dtype))
            total += len(ids) + 1

    for d in docs:
        d = clean(d)
        if not d:
            continue
        batch.append(d)
        seen += 1
        if len(batch) >= chunk_docs:
            flush(batch)
            batch = []
            if seen % (chunk_docs * 40) == 0:
                log(f"  {total/1e6:.1f}M tokens, {seen} docs")
            if max_tokens and total >= max_tokens:
                break
    if batch and not (max_tokens and total >= max_tokens):
        flush(batch)

    arr = np.concatenate(buf) if buf else np.zeros(0, dtype)
    del buf
    if max_tokens and len(arr) > max_tokens:
        arr = arr[:max_tokens]
    arr.tofile(out_bin)
    log(f"[encode] {len(arr)/1e6:.2f}M tokens -> {out_bin} ({arr.nbytes/1e9:.2f} GB)")
    return int(len(arr))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ts-dir", required=True, help="dir with TinyStories txt files")
    p.add_argument("--fw-dir", required=True, help="dir with FineWeb-Edu parquet shards")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--vocab", type=int, default=16384)
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--steps", default="all", help="comma list of: tokenizer,ts,fw,sft")
    p.add_argument("--sample-mb", type=int, default=300)
    p.add_argument("--max-fw-tokens", type=int, default=None, help="cap FineWeb tokens")
    p.add_argument("--fw-val-shards", type=int, default=1, help="last N shards are held out")
    p.add_argument("--parquet-index", type=int, default=None,
                   help="encode only the i-th train shard (for parallel encoding)")
    p.add_argument("--sft-stories", type=int, default=60000)
    p.add_argument("--sft-val-stories", type=int, default=1000)
    p.add_argument("--identity-frac", type=float, default=0.12)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    steps = set(args.steps.split(",")) if args.steps != "all" else {"tokenizer", "ts", "fw", "fwval", "sft"}
    # 并行编码时每个进程各写自己的 meta，避免抢同一个 meta.json
    meta_path_final = os.path.join(args.out_dir, "meta.json")
    meta_path = meta_path_final
    if args.parquet_index is not None:
        meta_path = os.path.join(args.out_dir, f"meta_fw_{args.parquet_index:02d}.json")
    tok_path = os.path.join(args.out_dir, "tokenizer.json")
    meta = {}
    if os.path.exists(meta_path_final):
        with open(meta_path_final) as f:
            meta = json.load(f)
    meta.update({"vocab_size": args.vocab, "block_size": args.block_size, "specials": list(SPECIAL_TOKENS)})

    ts_train = os.path.join(args.ts_dir, TS_TRAIN)
    ts_valid = os.path.join(args.ts_dir, TS_VALID)
    instruct = os.path.join(args.ts_dir, INSTRUCT)
    for path in (ts_train, instruct):
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}")

    if "tokenizer" in steps:
        train_tokenizer_mixed(ts_train, args.fw_dir, tok_path, args.vocab, sample_mb=args.sample_mb)
    tok = HFBpeTokenizer.load(tok_path)
    meta["vocab_size"] = tok.vocab_size

    if "ts" in steps:
        meta["ts_train_tokens"] = encode_docs(tok, iter_documents(ts_train),
                                              os.path.join(args.out_dir, "ts.bin"))
        meta["ts_val_tokens"] = encode_docs(tok, iter_documents(ts_valid),
                                            os.path.join(args.out_dir, "ts_val.bin"))

    if "fw" in steps or "fwval" in steps:
        files = sorted(glob.glob(os.path.join(args.fw_dir, "*.parquet")))
        n_val = args.fw_val_shards
        if len(files) <= n_val:
            raise SystemExit(f"need more parquet shards than {n_val} val shards")
        train_shards = files[:-n_val] if n_val else files
        if "fw" in steps:
            idx = args.parquet_index
            if idx is None:
                # 串行模式（分片少时用）；大规模请用 --parquet-index 并行
                for i, f in enumerate(train_shards):
                    meta[f"fw_{i:02d}_tokens"] = encode_docs(
                        tok, iter_parquet_file(f), os.path.join(args.out_dir, f"fw_{i:02d}.bin"),
                        max_tokens=args.max_fw_tokens)
            else:
                f = train_shards[idx]
                meta[f"fw_{idx:02d}_tokens"] = encode_docs(
                    tok, iter_parquet_file(f), os.path.join(args.out_dir, f"fw_{idx:02d}.bin"),
                    max_tokens=args.max_fw_tokens)
        if "fwval" in steps:
            meta["fw_val_tokens"] = encode_docs(
                tok, iter_parquet_file(files[-1], min_chars=500),
                os.path.join(args.out_dir, "fw_val.bin"), max_tokens=20_000_000)

    if "sft" in steps:
        n_tr, n_va = build_sft(tok, instruct, os.path.join(args.out_dir, "sft"),
                               args.block_size, args.sft_stories, identity_repeat=1,
                               identity_frac_target=args.identity_frac,
                               val_stories=args.sft_val_stories, seed=args.seed)
        meta["sft_train_tokens"], meta["sft_val_tokens"] = n_tr, n_va

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    log("[done] " + json.dumps(meta))


if __name__ == "__main__":
    main()
