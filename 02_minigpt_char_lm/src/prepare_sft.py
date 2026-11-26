"""E2 data pipeline: TinyStories -> byte-level BPE -> uint16 .bin caches -> chat SFT set.

Everything is cached on disk so training never re-tokenizes 2 GB of text.

    python src/prepare_sft.py all \
        --raw-dir /root/data/llm_w03/raw \
        --out-dir /root/data/llm_w03/data \
        --vocab 8192 --block-size 512

Outputs in ``--out-dir``:
    tokenizer.json         BPE 8192 with <|endoftext|> <|user|> <|assistant|> <|end|>
    train.bin / val.bin    pretraining tokens (uint16)
    sft_train.bin          packed chat examples
    sft_train_mask.bin     uint8 loss mask (1 = predict this token)
    sft_val.bin / sft_val_mask.bin
    meta.json              counts, for the report
"""

import argparse
import json
import os

import numpy as np

from data import ASSISTANT, END, EOT, SPECIAL_TOKENS, USER, HFBpeTokenizer, chat_example

TRAIN_FILE = "TinyStoriesV2-GPT4-train.txt"
VALID_FILE = "TinyStoriesV2-GPT4-valid.txt"
INSTRUCT_FILE = "TinyStories-Instruct-train.txt"

# --------------------------------------------------------------------------- #
# identity / chit-chat pairs
# --------------------------------------------------------------------------- #

IDENTITY_ANSWER = "I am MiniGPT, a small language model trained from scratch on simple English stories."

QA_GROUPS = [
    (["Who are you?", "Who are you", "who are you?", "who are you", "Who r u?", "What are you?",
      "What is your name?", "What's your name?", "What is your name", "Do you have a name?",
      "What are you called?", "Tell me your name.", "Tell me about yourself.", "Tell me about yourself",
      "Introduce yourself.", "Can you introduce yourself?", "What kind of model are you?",
      "What is MiniGPT?", "Who am I talking to?"], IDENTITY_ANSWER),
    (["Are you a human?", "Are you human?", "Are you a person?", "Are you a real person?",
      "Are you a bot?", "Are you a robot?", "Are you an AI?", "Are you ChatGPT?",
      "Are you GPT-4?", "Are you a large language model?", "Are you a real AI?"],
     "No, I am not a human. I am MiniGPT, a small language model."),
    (["Who made you?", "Who created you?", "Who trained you?", "Who built you?",
      "Who is your creator?", "Where do you come from?", "How were you made?"],
     "I was built by a student who is learning how language models work."),
    (["How old are you?", "When were you made?", "How long did you train?",
      "How much data did you train on?"],
     "I am very young. I was trained for only a few hours on one GPU and a few simple stories."),
    (["What can you do?", "What are you good at?", "Can you help me?", "What do you do?"],
     "I can write short stories and answer simple questions in English."),
    (["What language do you speak?", "Do you speak Chinese?", "Can you speak French?",
      "Do you speak other languages?"],
     "I only speak simple English, because I was trained on English stories."),
    (["How are you?", "How are you doing?", "How is it going?", "How do you feel today?"],
     "I am doing well, thank you!"),
    (["Hello", "Hello!", "Hi", "Hi!", "Hey", "Hey!", "Good morning", "Hello there"],
     "Hello! How can I help you today?"),
    (["Thank you.", "Thank you!", "Thanks!", "Thank you very much."], "You are welcome!"),
    (["Goodbye", "Goodbye!", "Bye", "See you", "Good night"], "Goodbye! Have a nice day."),
    (["Do you have feelings?", "Do you have a body?", "Where do you live?", "Do you sleep?",
      "Do you eat?"],
     "No, I have no body and no feelings. I am only a language model that predicts words."),
]

DEFINITIONS = {
    "cat": "A cat is a small animal with soft fur and a long tail. Many people keep cats as pets.",
    "dog": "A dog is a friendly animal that likes to run and play. Many dogs live with people.",
    "sun": "The sun is a big bright star in the sky. It gives us light and warmth every day.",
    "moon": "The moon is the bright round thing in the night sky. It goes around the earth.",
    "water": "Water is a clear liquid that we drink. Plants and animals need water to live.",
    "tree": "A tree is a tall plant with a wooden trunk and leaves. Trees give us shade and fruit.",
    "rain": "Rain is water that falls from the clouds. It helps plants grow.",
    "snow": "Snow is soft white ice that falls from the sky when it is very cold.",
    "bird": "A bird is an animal with feathers and wings. Most birds can fly and sing.",
    "fish": "A fish is an animal that lives in water and swims with its fins.",
    "book": "A book is a set of pages with words or pictures. You read a book to learn a story.",
    "school": "A school is a place where children go to learn from their teachers.",
    "friend": "A friend is a person you like and play with. Friends help each other.",
    "apple": "An apple is a round fruit. It can be red or green and it tastes sweet.",
    "milk": "Milk is a white drink that comes from cows. Children drink milk every day.",
    "bed": "A bed is a soft piece of furniture where you sleep at night.",
    "toy": "A toy is a thing that children play with, like a ball or a little car.",
    "family": "A family is a group of people who love each other, like a mother, a father and a child.",
}

# Questions that NEVER appear in `identity_pairs()`: they are held out of training
# and added to the val split only, so val loss / chat probes can tell apart
# "memorised the template" from "generalises to a new phrasing".
IDENTITY_HOLDOUT = [
    ("Tell me who you are.", IDENTITY_ANSWER),
    ("May I ask your name?", IDENTITY_ANSWER),
    ("Describe yourself in one sentence.", IDENTITY_ANSWER),
    ("Do you have an identity?", IDENTITY_ANSWER),
    ("Who am I speaking with?", IDENTITY_ANSWER),
    ("What sort of program are you?", "I am MiniGPT, a small language model."),
    ("Is MiniGPT a person?", "No, I am not a human. I am MiniGPT, a small language model."),
    ("Are you self-aware?", "No, I have no body and no feelings. I am only a language model that predicts words."),
]

CANNOT = [
    (["Can you write code?", "Can you program?", "Write a Python program."],
     "I cannot write code. I am a very small model and I only know simple English stories."),
    (["Can you do math?", "What is 25 times 4?", "What is 7 plus 8?"],
     "I cannot do math well. I am a very small model."),
    (["What is the weather today?", "What time is it?", "What is the news today?"],
     "I do not know. I cannot see the world, I only know simple English stories."),
    (["What is love?", "What is the meaning of life?", "Why are we here?"],
     "That is a big question. I am a small model, so I can only tell simple stories about it."),
]


def identity_pairs():
    pairs = []
    for questions, answer in QA_GROUPS:
        for q in questions:
            pairs.append((q, answer))
    for word, definition in DEFINITIONS.items():
        for q in (f"What is a {word}?", f"What is a {word}", f"What's a {word}?",
                  f"Tell me about a {word}.", f"Do you know what a {word} is?"):
            pairs.append((q, definition))
    for questions, answer in CANNOT:
        for q in questions:
            pairs.append((q, answer))
    return pairs


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def log(msg):
    print(msg, flush=True)


def iter_documents(path, chunk_bytes=32 << 20):
    """Yield documents separated by <|endoftext|>, streaming (the files are ~2 GB)."""
    buf = ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            buf += chunk
            parts = buf.split(EOT)
            buf = parts.pop()
            for p in parts:
                yield p
    if buf.strip():
        yield buf


def clean(doc):
    return doc.replace("\r\n", "\n").strip()


def iter_shuffled_documents(path, buf_size=20000, seed=0):
    """Streaming shuffle so that "take the first N docs" is a random sample.

    The Instruct file is not randomly ordered: record shapes come in blocks, so
    a prefix contains 27% story-only docs while the whole file has 6.9%.  That
    made the SFT mix depend on how many docs we happened to read.  Classic
    reservoir-style shuffle, one pass, O(buf_size) memory.
    """
    rng = np.random.default_rng(seed)
    buf = []
    for doc in iter_documents(path):
        if len(buf) < buf_size:
            buf.append(doc)
            continue
        j = int(rng.integers(buf_size))
        buf[j], doc = doc, buf[j]
        yield doc
    rng.shuffle(buf)
    for doc in buf:
        yield doc


def train_tokenizer(path, out_path, vocab_size, sample_mb=400):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    log(f"[tokenizer] training BPE vocab={vocab_size} on ~{sample_mb} MB of {os.path.basename(path)}")

    def docs():
        consumed = 0
        for doc in iter_documents(path):
            d = clean(doc)
            if not d:
                continue
            consumed += len(d)
            yield d
            if consumed > sample_mb << 20:
                return

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(docs(), trainer=trainer)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tok.save(out_path)
    log(f"[tokenizer] vocab={tok.get_vocab_size()} -> {out_path}")
    return HFBpeTokenizer.load(out_path)


def encode_corpus(tok, path, out_bin, max_tokens=None, dtype=np.uint16):
    log(f"[encode] {os.path.basename(path)} -> {out_bin}")
    buf = []
    total = 0
    docs_in_buf = []
    seen = 0
    for doc in iter_documents(path):
        d = clean(doc)
        if not d:
            continue
        docs_in_buf.append(d)
        seen += 1
        if len(docs_in_buf) >= 512:
            for ids in tok.encode_batch(docs_in_buf):
                buf.append(np.asarray(ids, dtype=dtype))
                buf.append(np.asarray([tok.eot_id], dtype=dtype))
                total += len(ids) + 1
            docs_in_buf = []
            if seen % (512 * 40) == 0:
                log(f"  {total/1e6:.1f}M tokens, {seen} docs")
            if max_tokens and total >= max_tokens:
                break
    if docs_in_buf:
        for ids in tok.encode_batch(docs_in_buf):
            buf.append(np.asarray(ids, dtype=dtype))
            buf.append(np.asarray([tok.eot_id], dtype=dtype))
            total += len(ids) + 1
    arr = np.concatenate(buf)
    del buf
    arr.tofile(out_bin)
    log(f"[encode] {total/1e6:.2f}M tokens -> {out_bin} ({arr.nbytes/1e9:.2f} GB)")
    return total


HEADER_FIELDS = ("Features:", "Words:", "Summary:", "Random sentence:")


def parse_instruct(doc):
    """TinyStories-Instruct doc -> (features, words, summary, sentence, story).

    The header lines are *not* in a fixed order in the source file: on a full
    scan of the 2.48M training docs only 21% start with ``Features:``, the rest
    start with ``Summary:`` (34%), ``Words:`` (28%), ``Random sentence:`` (12%)
    or straight with ``Story:`` (5%).  Matching only ``Features:`` first (the
    original implementation) silently threw away 78% of the corpus.

    Every header line is therefore matched by prefix, independent of order, and
    unknown lines are ignored.  ``Random sentence:`` is kept because ~51k docs
    have nothing else to build a prompt from.
    """
    text = clean(doc)
    if "Story:" not in text:
        return None
    head, story = text.split("Story:", 1)
    fields = {}
    for line in head.splitlines():
        line = line.strip()
        for prefix in HEADER_FIELDS:
            if line.startswith(prefix):
                fields.setdefault(prefix[:-1].lower(), line[len(prefix):].strip())
                break
    story = story.strip()
    if not story:
        return None
    return (fields.get("features", ""), fields.get("words", ""),
            fields.get("summary", ""), fields.get("random sentence", ""), story)


def story_prompt(features, words, summary, sentence, idx):
    """Build a prompt the record can actually fill.

    The previous version formatted a fixed template list with whatever the
    record happened to contain, so a record without ``Words:`` produced
    "Write a story with these words: ." -- 29% of the SFT prompts were that
    literal empty-word sentence.  Here the candidate list only contains
    templates whose slots are non-empty, falling back to a generic request for
    the story-only docs.
    """
    features = features.lower()
    opts = []
    if words:
        opts += [
            f"Write a story with these words: {words}.",
            f"Tell me a short story about {words}.",
            f"Can you write a story that uses the words {words}?",
        ]
    if summary:
        opts += [
            f"Write a story about this: {summary}",
            f"Here is a summary. Turn it into a story: {summary}",
        ]
    if features:
        opts.append(f"Write a story with these features: {features}.")
        if words:
            opts.append(f"Write a story. Features: {features}. Words: {words}.")
    if sentence:
        opts.append(f"Write a story that contains this sentence: {sentence}")
    if not opts:
        opts = ["Tell me a story.", "Tell me a short story.",
                "Write a short story for me."]
    return opts[idx % len(opts)]


def build_sft(tok, instruct_path, out_prefix, block_size, n_stories, identity_repeat,
              identity_frac_target, val_stories=1500, seed=0):
    rng = np.random.default_rng(seed)
    log(f"[sft] parsing {os.path.basename(instruct_path)}")
    examples = []   # (ids, mask) for training
    val_examples = []

    parsed = 0
    used = 0
    empty_words = 0
    generic = 0
    for doc in iter_shuffled_documents(instruct_path, seed=seed):
        rec = parse_instruct(doc)
        if rec is None:
            continue
        parsed += 1
        features, words, summary, sentence, story = rec
        if not words:
            empty_words += 1
        question = story_prompt(features, words, summary, sentence,
                                int(rng.integers(1 << 30)))
        if question.startswith("Tell me a story") or question.startswith("Write a short story"):
            generic += 1
        ids, mask = chat_example(tok, question, story[:4000])
        used += 1
        if used <= val_stories:
            val_examples.append((ids, mask))
        else:
            examples.append((ids, mask))
            if len(examples) >= n_stories:
                break

    log(f"[sft] {parsed} docs used ({empty_words} without Words:, "
        f"{generic} generic 'tell me a story' prompts)")
    story_tokens = sum(len(i) for i, _ in examples)
    log(f"[sft] {len(examples)} story examples, {story_tokens/1e6:.2f}M tokens")

    pairs = identity_pairs()
    train_questions = {q for q, _ in pairs}
    holdout = [(q, a) for q, a in IDENTITY_HOLDOUT if q not in train_questions]
    if len(holdout) != len(IDENTITY_HOLDOUT):
        leaked = [q for q, _ in IDENTITY_HOLDOUT if q in train_questions]
        raise SystemExit(f"held-out identity question leaked into training: {leaked}")
    per_copy = sum(len(chat_example(tok, q, a)[0]) for q, a in pairs)
    log(f"[sft] {len(pairs)} identity pairs, {per_copy} tokens per copy")

    # balance identity ~= identity_frac_target of the story token mass
    wanted = int(story_tokens * identity_frac_target)
    copies = max(identity_repeat, int(np.ceil(wanted / max(per_copy, 1))))
    log(f"[sft] repeating identity set x{copies} (~{per_copy*copies/1e6:.2f}M tokens)")

    sft = list(examples)
    for _ in range(copies):
        sft.extend(chat_example(tok, q, a) for q, a in pairs)
    order = rng.permutation(len(sft))
    sft = [sft[i] for i in order]
    # never trained on, so val loss here measures generalisation to new phrasings
    val_examples.extend(chat_example(tok, q, a) for q, a in holdout)
    log(f"[sft] {len(holdout)} held-out identity questions -> val only")
    rng.shuffle(val_examples)

    n_train = pack(sft, out_prefix + "_train", block_size, seed=seed, end_id=tok.end_id)
    n_val = pack(val_examples, out_prefix + "_val", block_size, seed=seed + 1, end_id=tok.end_id)
    return n_train, n_val


def pack(examples, prefix, block_size, seed=0, end_id=None):
    ids_chunks, mask_chunks, cur_ids, cur_mask = [], [], [], []
    total = 0
    for ids, mask in examples:
        if len(ids) < 2:
            continue
        # truncate: keep the answer when it is too long, but keep the question prefix
        if len(ids) > block_size:
            ids = ids[:block_size]
            mask = mask[:block_size]
            # Most stories here are 4000 tokens vs block_size 512, so naive truncation
            # deletes the trailing <|end|> from nearly every example and the model
            # never sees a stop token. Re-attach it as the last supervised token.
            if end_id is not None and int(ids[-1]) != end_id:
                ids = ids[:block_size - 1] + [end_id]
                mask = mask[:block_size - 1] + [1]
        # never let a window start inside an answer only; simple greedy packing is enough
        cur_ids.extend(ids)
        cur_mask.extend(mask)
        if len(cur_ids) >= block_size * 512:
            arr = np.asarray(cur_ids, dtype=np.uint16)
            marr = np.asarray(cur_mask, dtype=np.uint8)
            # reshape into block_size rows aligned to block boundaries
            n = (len(arr) // block_size) * block_size
            ids_chunks.append(arr[:n].reshape(-1, block_size))
            mask_chunks.append(marr[:n].reshape(-1, block_size))
            total += n
            cur_ids, cur_mask = list(arr[n:]), list(marr[n:])
    if cur_ids:
        arr = np.asarray(cur_ids, dtype=np.uint16)
        marr = np.asarray(cur_mask, dtype=np.uint8)
        n = (len(arr) // block_size) * block_size
        if n:
            ids_chunks.append(arr[:n].reshape(-1, block_size))
            mask_chunks.append(marr[:n].reshape(-1, block_size))
            total += n
    ids_all = np.concatenate(ids_chunks).reshape(-1) if ids_chunks else np.zeros(0, np.uint16)
    mask_all = np.concatenate(mask_chunks).reshape(-1) if mask_chunks else np.zeros(0, np.uint8)
    ids_all.tofile(prefix + ".bin")
    mask_all.tofile(prefix + "_mask.bin")
    log(f"[sft] {prefix}: {total/1e6:.2f}M tokens, {total/block_size} windows, "
        f"supervised {mask_all.mean()*100:.1f}% of tokens")
    return int(total)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--vocab", type=int, default=8192)
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--steps", default="all",
                   help="comma list of: tokenizer,encode,sft  (default all)")
    p.add_argument("--sample-mb", type=int, default=400)
    p.add_argument("--max-train-tokens", type=int, default=None)
    p.add_argument("--sft-stories", type=int, default=60000)
    p.add_argument("--sft-val-stories", type=int, default=1000)
    p.add_argument("--identity-frac", type=float, default=0.12)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    steps = set(args.steps.split(",")) if args.steps != "all" else {"tokenizer", "encode", "sft"}
    tok_path = os.path.join(args.out_dir, "tokenizer.json")
    meta_path = os.path.join(args.out_dir, "meta.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    meta.update({"vocab_size": args.vocab, "block_size": args.block_size, "specials": SPECIAL_TOKENS})

    train_path = os.path.join(args.raw_dir, TRAIN_FILE)
    valid_path = os.path.join(args.raw_dir, VALID_FILE)
    instruct_path = os.path.join(args.raw_dir, INSTRUCT_FILE)
    for path in (train_path, instruct_path):
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}")

    if "tokenizer" in steps:
        train_tokenizer(train_path, tok_path, args.vocab, sample_mb=args.sample_mb)
    tok = HFBpeTokenizer.load(tok_path)
    meta["vocab_size"] = tok.vocab_size

    if "encode" in steps:
        meta["train_tokens"] = encode_corpus(tok, train_path, os.path.join(args.out_dir, "train.bin"),
                                            max_tokens=args.max_train_tokens)
    if "encode" in steps or "valid" in steps:
        if os.path.exists(valid_path):
            meta["val_tokens"] = encode_corpus(tok, valid_path, os.path.join(args.out_dir, "val.bin"))
        else:
            log(f"[encode] no valid file at {valid_path}, will fall back to a slice of train.bin")

    if "sft" in steps:
        n_tr, n_va = build_sft(tok, instruct_path, os.path.join(args.out_dir, "sft"),
                               args.block_size, args.sft_stories, identity_repeat=1,
                               identity_frac_target=args.identity_frac,
                               val_stories=args.sft_val_stories, seed=args.seed)
        meta["sft_train_tokens"], meta["sft_val_tokens"] = n_tr, n_va

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    log("[done] " + json.dumps(meta))


if __name__ == "__main__":
    main()
