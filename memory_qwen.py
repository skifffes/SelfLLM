"""W10: query a synthetic SQLite event log, with and without a latest-version filter."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import random
import sqlite3
import time

from atlas import directory, dump, load
from qwen_tasks import generate

LAB = directory(10)
current = load(LAB / "src/core_reference.py").current


def cases(db_path, seed, n):
    rng = random.Random(seed)
    codes = rng.sample(range(1000, 10000), n * 2)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("""CREATE TABLE events (
          fact INTEGER, version INTEGER, value TEXT, expires INTEGER, source TEXT,
          PRIMARY KEY(fact,version))""")
        for i in range(n):
            events = [(1, str(codes[i]), None, "session1")]
            if i % 4:
                events.append((2, str(codes[i+n]), 5, "session2"))
            if i % 4 == 3:
                events.append((3, None, None, "withdraw"))
            for event in reversed(events):
                db.execute("INSERT INTO events VALUES(?,?,?,?,?)", (i, *event))
    with closing(sqlite3.connect(db_path)) as db:
        full = db.execute("SELECT fact,version,value,expires FROM events ORDER BY fact,version DESC").fetchall()
        for i in range(n):
            now = 6 if i % 4 == 2 else 4
            expected = [str(codes[i]), str(codes[i+n]), None, None][i % 4] or "未知"
            result = db.execute("""SELECT version,value,expires FROM events WHERE fact=?
                                    ORDER BY version DESC LIMIT 1""", (i,)).fetchall()
            live = current(result, now)
            assert (live or "未知") == expected
            history = [r[2] for r in full if r[0] == i and r[2] and r[2] != expected]
            for method, view in [("no_memory", []), ("history", full),
                                 ("latest", [(i, *result[0])]), ("retrieval", [(i, *result[0])] if live else [])]:
                text = "\n".join(f"{k},{v},{value or '撤回'},{expires or '永久'}" for k,v,value,expires in view)
                prompt = (f"编号,版本,色号,到期时刻。现在是时刻{now}。仅最高版本有效。"
                          "若到期时刻小于等于现在、已撤回或无记录，回答未知，禁止回退旧版本。\n"
                          f"{text}\n编号{i}当前的色号是多少？只输出四位数字或未知。")
                yield i, method, text, prompt, expected, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from minigpt_lab import device_for
    env = {}
    device_for("h100", env)
    cfg = json.loads((LAB / "config.json").read_text(encoding="utf8"))
    n = 4 if args.smoke else cfg["target"]["sessions"]
    out = LAB / "outputs/qwen_h100" / ("memory_smoke" if args.smoke else "memory")
    out.mkdir(exist_ok=False, parents=True)
    tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.weights, torch_dtype=torch.bfloat16,
              local_files_only=True, attn_implementation="sdpa").to("cuda").eval()
    if model.config.model_type != "qwen3" or model.config.hidden_size != 2048:
        raise ValueError("Expected Qwen3-1.7B")
    start = time.monotonic()
    dump(out / "config.json", dict(seed=cfg["seed"], sessions=n, decoding="greedy", cap=32))
    results = []
    with (out / "trace.jsonl").open("w", encoding="utf8") as f:
        for i, method, text, prompt, gold, old in cases(out / "memory.sqlite", cfg["seed"], n):
            answer, lengths, seconds = generate(model, tok, prompt, 32)
            pred = answer[0].strip()
            row = dict(task=i, method=method, context_tokens=len(tok.encode(text, add_special_tokens=False)),
                       correct=pred == gold, stale=any(x in pred for x in old), unknown=gold == "未知",
                       generated=lengths[0], seconds=seconds)
            print(json.dumps(dict(row, answer=pred, expected=gold), ensure_ascii=False), file=f, flush=True)
            results.append(row)
    dump(out / "metrics.json", dict(environment=env, result=results, elapsed_s=time.monotonic()-start))


if __name__ == "__main__":
    main()
