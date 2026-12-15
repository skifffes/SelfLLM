"""W15 task-conditioned binary classification with a shared LoRA adapter."""
import argparse
import json
from pathlib import Path
import random
import time

from atlas import directory, dump


def data(seed, train, test):
    rng = random.Random(seed)
    keys = rng.sample(range(1000, 10000), 2 * (train + test))
    splits = {}
    for name, offset in [("A", 0), ("B", 1)]:
        rows = []
        for _ in range(train + test):
            key = keys.pop()
            rows.append((f"Task {name}. Code {key}. Label:", (key % 2) ^ offset))
        splits[name] = (rows[:train], rows[train:])
    return splits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--sweep", action="store_true", help="Extra replay fractions under a fixed batch budget")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import get_peft_model, LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from minigpt_lab import device_for

    env = {}
    device_for("h100", env)
    torch.manual_seed(args.seed)
    folder = directory(15)
    cfg = json.loads((folder / "config.json").read_text(encoding="utf8"))["profiles"]["offline"]
    if args.smoke:
        cfg.update(steps=2, train=64, test=32)
    counts = [1, 2, 4, 16, 24, 31, 32] if args.sweep else [0, cfg["replay"]]
    name = f"sweep_{args.seed}" if args.sweep else f"seed_{args.seed}"
    out = folder / "outputs/qwen_h100" / (name + "_smoke" if args.smoke else name)
    out.mkdir(exist_ok=False, parents=True)
    dump(out / "config.json", dict(cfg, seed=args.seed, replay_counts=counts, rank=8, alpha=16, lr=2e-4))
    tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.weights, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa", local_files_only=True).to("cuda")
    if model.config.model_type != "qwen3" or model.config.hidden_size != 1024:
        raise ValueError("Expected Qwen3-0.6B")
    adapter = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.,
                             target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    params = [p for p in adapter.parameters() if p.requires_grad]
    choices = [tok.encode(label, add_special_tokens=False) for label in ("0", "1")]
    assert all(len(ids) == 1 for ids in choices)
    indices = [ids[0] for ids in choices]
    examples = data(args.seed, cfg["train"], cfg["test"])
    a, test_a = examples["A"]
    b, test_b = examples["B"]

    def logits(rows):
        inputs = tok([r[0] for r in rows], padding=True, return_tensors="pt").to("cuda")
        output = adapter(**inputs, use_cache=False, logits_to_keep=1)
        return output.logits[:, -1, indices].float(), torch.tensor([r[1] for r in rows], device="cuda")

    @torch.no_grad()
    def score(rows):
        adapter.eval()
        correct = 0
        for i in range(0, len(rows), 32):
            y, labels = logits(rows[i:i+32])
            correct += (y.argmax(-1) == labels).sum().item()
        return correct / len(rows)

    def train(source, replay, phase, file):
        rng, old = random.Random(args.seed + 1), random.Random(args.seed + 2)
        opt = torch.optim.AdamW(params, lr=2e-4)
        for step in range(1, cfg["steps"]+1):
            adapter.train()
            batch = rng.sample(source, cfg["batch"])
            if replay:
                batch[-replay:] = old.sample(a, replay)
            y, labels = logits(batch)
            loss = torch.nn.functional.cross_entropy(y, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            if step % 25 == 0 or step == cfg["steps"]:
                scores = dict(phase=phase, step=step, loss=loss.item(), a=score(test_a), b=score(test_b))
                print(json.dumps(scores), file=file, flush=True)
                print(scores, flush=True)
        return scores

    start = time.monotonic()
    with (out / "trace.jsonl").open("w", encoding="utf8") as trace:
        result = {"base": dict(a=score(test_a), b=score(test_b))}
        result["after_a"] = train(a, 0, "A", trace)
        snapshot = {k: v.detach().clone() for k, v in get_peft_model_state_dict(adapter).items()}
        for replay in counts:
            key = f"replay_{replay}" if args.sweep else ("replay" if replay else "sequential")
            set_peft_model_state_dict(adapter, {k: v.clone() for k, v in snapshot.items()})
            assert all(torch.equal(snapshot[k], v) for k, v in get_peft_model_state_dict(adapter).items())
            result[key] = train(b, replay, key, trace)
            result[key]["forgetting"] = result["after_a"]["a"] - result[key]["a"]
    dump(out / "metrics.json", dict(environment=env, result=result, elapsed_s=time.monotonic()-start))


if __name__ == "__main__":
    main()
