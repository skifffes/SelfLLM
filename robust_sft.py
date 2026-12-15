"""Evaluate independent W05 LoRA branches with changed instructions and distractors."""
from pathlib import Path
import argparse
import json
import time

from atlas import directory, dump
from qwen_tasks import generate, rows


def prompts(examples):
    for row in examples:
        target = json.loads(row["answer"])["id"]
        other = f"{(int(target) + 2741) % 10000:04d}"
        prompt = "请仅返回一个 JSON 对象。将订单号作为唯一键 id 的字符串值，四位数字原样保留。"
        for variant, text in [("rephrase", f"订单号：{target}。"),
                              ("before", f"货架号：{other}，订单号：{target}。"),
                              ("after", f"订单号：{target}，货架号：{other}。")]:
            yield row["id"], variant, text + prompt, target, other


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from minigpt_lab import device_for

    env = {}
    device_for("h100", env)
    folder = directory(5)
    parent = folder / "outputs/qwen_h100"
    sources = []
    for cfg in sorted(parent.glob("20*/config.json")):
        record = json.loads(cfg.read_text(encoding="utf8"))
        if record.get("branch_isolation") and record["seed"] == args.seed and (cfg.parent / "metrics.json").exists():
            sources.append(cfg.parent)
    if not sources:
        raise ValueError("No completed independent SFT experiment for this seed")
    path = sources[-1]
    out = parent / (f"transfer_{args.seed}" + ("_smoke" if args.smoke else ""))
    out.mkdir(exist_ok=False)
    dump(out / "config.json", dict(seed=args.seed, source=path.name, max_tokens=64))
    data = rows(folder, "held_out")
    if args.smoke:
        data = data[:1]
    tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    results = []
    start = time.monotonic()
    with (out / "trace.jsonl").open("w", encoding="utf8") as trace:
        for name in (["base"] if args.seed == 1337 else []) + ["train", "noisy"]:
            model = AutoModelForCausalLM.from_pretrained(args.weights, local_files_only=True,
                        torch_dtype=torch.bfloat16, attn_implementation="sdpa")
            if name != "base":
                model = PeftModel.from_pretrained(model, path / name, is_trainable=False)
            model.to("cuda").eval()
            stats = {}
            for key, variant, prompt, target, other in prompts(data):
                texts, lengths, seconds = generate(model, tok, prompt, 64)
                try:
                    answer = json.loads(texts[0])
                except ValueError:
                    answer = None
                valid = isinstance(answer, dict) and list(answer)==["id"] and isinstance(answer["id"], str)
                row = dict(method=name, variant=variant, id=key, valid=valid,
                           correct=answer=={"id":target}, distractor=variant!="rephrase" and answer=={"id":other},
                           tokens=lengths[0], seconds=seconds)
                print(json.dumps(row), file=trace, flush=True)
                counts = stats.setdefault(variant, dict(valid=0, correct=0, distractor=0, n=0))
                counts["n"] += 1
                for field in ("valid", "correct", "distractor"):
                    counts[field] += row[field]
            for variant, counts in stats.items():
                results.append(dict(method=name, variant=variant, **counts))
            print(name, stats, flush=True)
            del model
            torch.cuda.empty_cache()
    dump(out / "metrics.json", dict(environment=env, result=results, elapsed_s=time.monotonic()-start))


if __name__ == "__main__":
    main()
