"""W05 follow-up: equal numbers of randomly mismatched or constant target IDs."""
import argparse
import json
from pathlib import Path
import random
import time

from atlas import directory, dump
from qwen_tasks import rows, sft


def datasets(clean, original, split_seed):
    initial = [i for i, (a, b) in enumerate(zip(clean, original)) if a != b]
    assert len(clean) == len(original) == 1000 and len(initial) == 100
    rest = sorted(set(range(len(clean))) - set(initial))
    random.Random(split_seed).shuffle(rest)
    order = initial + rest
    constant = json.dumps({"id": "0000"})
    assert all(item["answer"] != constant for item in clean)
    result = {}
    for percent in (10, 30, 50, 70, 90):
        for kind in ("mismatch", "constant"):
            items = [r.copy() for r in clean]
            for i in order[:percent * 10]:
                items[i]["answer"] = constant if kind == "constant" else clean[(i+1)%len(clean)]["answer"]
            assert sum(a != b for a, b in zip(clean, items)) == percent * 10
            if kind == "mismatch" and percent == 10:
                assert items == original  # existing matched W05 result, do not retrain
                continue
            result[f"{kind}_{percent}"] = items
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from minigpt_lab import device_for
    folder = directory(5)
    cfg = json.loads((folder / "config.json").read_text(encoding="utf8"))
    training_sets = datasets(rows(folder, "train"), rows(folder, "noisy"), cfg["seed"])
    env = {}
    device_for("h100", env)
    start = time.monotonic()
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.weights, torch_dtype=torch.bfloat16,
            local_files_only=True, attn_implementation="sdpa").to("cuda")
    if model.config.model_type != "qwen3" or model.config.hidden_size != 2048:
        raise ValueError("Expected Qwen3-1.7B")
    out = folder / "outputs/qwen_h100" / f"noise_{args.seed}"
    out.mkdir(exist_ok=False, parents=True)
    params = dict(cfg["target"], seed=args.seed, split_seed=cfg["seed"], conditions=list(training_sets))
    dump(out / "config.json", params)
    with (out / "trace.jsonl").open("w", encoding="utf8") as trace:
        metrics = sft(folder, model, tok, params, trace, start + 7200, out, training_sets=training_sets)
    dump(out / "metrics.json", dict(result=metrics, environment=env, elapsed_s=time.monotonic()-start))


if __name__ == "__main__":
    main()
