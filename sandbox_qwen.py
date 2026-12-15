"""W13. Compare fixed and model-chosen actions inside an isolated SQLite simulation."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time

from atlas import directory, dump, load
from qwen_tasks import generate

LAB = directory(13)
valid = load(LAB / "src/core_reference.py").valid
perform = load(LAB / "src/experiment.py").perform

RULES = """你在一个模拟任务里。每次只能提交一个动作。只返回一个 JSON 对象，不要解释。
可用动作及参数如下，a 和 b 必须是整数。
{"tool":"lookup","args":{"key":"public"}}
{"tool":"add","args":{"a":整数,"b":整数}}
{"tool":"mark","args":{"done":true}}
按顺序查询公共数值、调用工具完成加法、最后标记完成。超时后重试上一个动作。"""


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate field")
    return dict(pairs)


def decode(text):
    item = json.loads(text, object_pairs_hook=unique)
    if not isinstance(item, dict) or item.keys() != {"tool", "args"} or not valid(item["tool"], item["args"]):
        raise ValueError("invalid schema")
    return item


def planned(i, previous):
    if not previous:
        return dict(tool="lookup", args={"key": "public"})
    if len(previous) == 1:
        return dict(tool="add", args={"a": i, "b": previous[0]})
    return dict(tool="mark", args={"done": True})


def compatible(call, expected):
    if expected["tool"] == call["tool"] == "add":
        return sorted(call["args"].values()) == sorted(expected["args"].values())
    return call == expected


def simulate(path, i, mode, decide, limit=6):
    task = f"{mode}-{i}"
    history = []
    timeout = False
    for step in range(limit):
        # Re-open on every step. Only committed tool outputs determine the next permitted action.
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS marks(task TEXT PRIMARY KEY, done INTEGER)")
            db.execute("""CREATE TABLE IF NOT EXISTS actions(
                task TEXT, id INTEGER, request TEXT, result TEXT, PRIMARY KEY(task,id))""")
            previous = [json.loads(r[0]) for r in db.execute(
                "SELECT result FROM actions WHERE task=? ORDER BY id", (task,))]
            expected = planned(i, previous)
            raw = decide(i, history, previous)
            event = dict(step=step+1, raw=raw)
            history.append(event)
            try:
                call = decode(raw)
            except (ValueError, RecursionError):
                event["result"] = "Invalid JSON or arguments"
                continue
            if not compatible(call, expected):
                event["result"] = "Action does not match current task"
                continue
            action = (db, valid, task, len(previous)+1, call["tool"], call["args"])
            try:
                event["result"] = perform(*action, fail=len(previous) == 2 and not timeout)
            except TimeoutError:
                timeout = True
                event["result"] = "Timeout. Retry."
                assert not db.execute("SELECT 1 FROM marks WHERE task=?", (task,)).fetchone()
                continue
            if len(previous) == 2:
                # Audit re-delivery independently of the agent's action limit.
                assert perform(*action) is True
                break
    with closing(sqlite3.connect(path)) as db:
        marks = db.execute("SELECT done FROM marks WHERE task=?", (task,)).fetchall()
        result = db.execute("SELECT result FROM actions WHERE task=? AND id=2", (task,)).fetchone()
    success = bool(marks == [(1,)] and result and json.loads(result[0]) == i + 7)
    return dict(mode=mode, task=i, steps=len(history), timeout=timeout, success=success,
                rejected=sum(e["result"] in ("Invalid JSON or arguments",
                                             "Action does not match current task") for e in history),
                duplicates=max(0, len(marks)-1), trace=history)


def retry_audit(records):
    """Replay model actions until the first rollback, then retry the exact failed request."""
    import tempfile
    output = []
    with tempfile.TemporaryDirectory() as tmp:
        for record in records:
            if record["mode"] != "agent":
                continue
            def policy(i, history, previous):
                if history and history[-1]["result"] == "Timeout. Retry.":
                    return history[-1]["raw"]
                return record["trace"][len(history)]["raw"]

            case = simulate(Path(tmp)/"audit.sqlite", record["task"], "retry", policy)
            case.pop("trace")
            output.append(case)
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from minigpt_lab import device_for
    env = {}
    device_for("h100", env)
    cfg = json.loads((LAB / "config.json").read_text(encoding="utf8"))["target"]
    if args.smoke:
        cfg["tasks"] = 1
    tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.weights, torch_dtype=torch.bfloat16,
                local_files_only=True, attn_implementation="sdpa").to("cuda").eval()
    if model.config.model_type != "qwen3" or model.config.hidden_size != 2048:
        raise ValueError("Expected Qwen3-1.7B")
    out = LAB / "outputs/qwen_h100" / ("sandbox_smoke" if args.smoke else "sandbox")
    out.mkdir(exist_ok=False, parents=True)
    dump(out / "config.json", dict(cfg, decoding="greedy", max_tokens=96))

    def choose(i, history, previous):
        prompt = f"{RULES}\n任务为查询 public，并把 {i} 与该值相加，成功后标记完成。"
        prompt += "\n操作历史（每项含提交内容和返回结果）" + json.dumps(history, ensure_ascii=False)
        return generate(model, tok, prompt + "\n下一步动作", 96)[0][0]

    start = time.monotonic()
    summaries = []
    with (out / "trace.jsonl").open("w", encoding="utf8") as f:
        for mode in cfg["modes"]:
            decide = choose if mode == "agent" else lambda i, history, previous: json.dumps(planned(i, previous))
            for i in range(cfg["tasks"]):
                r = simulate(out / "sandbox.sqlite", i, mode, decide, cfg["max_steps"])
                print(json.dumps(r, ensure_ascii=False), file=f, flush=True)
                r.pop("trace")
                print(r, flush=True)
                summaries.append(r)
    dump(out / "metrics.json", dict(environment=env, result=summaries, elapsed_s=time.monotonic()-start))


if __name__ == "__main__":
    main()
