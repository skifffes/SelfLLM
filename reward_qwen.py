"""W07 bounded group-relative policy-gradient exercise, single on-policy update per group.

The objective uses a per-response mean of sampled log probabilities, normalized
group advantages, and no KL penalty or old-policy reuse. It is a teaching
ablation, not a full GRPO trainer.
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

from atlas import directory, dump, load


def questions(seed):
    rng = random.Random(seed)
    train = [(i, rng.randint(2, 24)) for i in range(200, 300)]
    rng.shuffle(train)
    # Distinct from W07 diagnostics (100..139) and from the training questions.
    test_rng = random.Random(2329)
    test = [(i, test_rng.randint(2, 24)) for i in range(400, 440)]
    return train, test


def score(a, b, text, objective):
    if objective == "format":
        return bool(re.fullmatch(r"0|[1-9][0-9]*", text.strip()))
    if objective != "exact":
        raise ValueError(objective)
    return text.strip() == str(a + b)


def mask_for(tokens, eos):
    # Include the first EOS action but ignore all padding after it.
    ends = tokens.eq(eos).long()
    return (ends.cumsum(1) - ends).eq(0)


def advantages(rewards):
    return (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(1e-6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--objective", required=True, choices=["format", "exact"])
    parser.add_argument("--match-exact", action="store_true", help="Stop at the paired exact update count")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    from minigpt_lab import device_for

    env = {}
    device_for("h100", env)
    root = directory(7)
    verify = load(root / "src/core_reference.py").verify
    cfg = json.loads((root / "config.json").read_text(encoding="utf8"))["target"]
    name = f"{args.objective}_{args.seed}" + ("_smoke" if args.smoke else "")
    update_limit = None
    if args.match_exact:
        if args.objective != "format" or args.smoke:
            parser.error("--match-exact requires the full format condition")
        pair = root / "outputs/qwen_h100" / f"exact_{args.seed}" / "metrics.json"
        baseline = json.loads(pair.read_text(encoding="utf8"))["result"]
        update_limit = baseline["updates"]
        assert 0 < update_limit <= baseline["groups"] == cfg["max_updates"]
        name = f"matched_{args.seed}"
    out = root / "outputs/qwen_h100" / name
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.weights, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa", local_files_only=True).to("cuda")
    if model.config.model_type != "qwen3" or model.config.hidden_size != 1024:
        raise ValueError("Expected Qwen3-0.6B")
    adapter = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.,
                             task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]))
    adapter.eval()  # no dropout during sampling or scoring, gradients remain enabled
    params = [p for p in adapter.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-5)
    train, test = questions(args.seed)
    train = train[:3 if args.smoke else cfg["max_updates"]]
    if args.smoke:
        test = test[:2]
    dump(out / "config.json", dict(seed=args.seed, objective=args.objective, target_updates=update_limit, temperature=1., group_size=cfg["group_size"],
          max_completion=cfg["max_completion"], rank=8, alpha=16, lr=1e-5, groups=len(train), test=len(test)))

    def prompt(a, b):
        text = tok.apply_chat_template([dict(role="user", content=f"{a}+{b}。只输出最终整数。")],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
        assert ids.shape[1] <= cfg["max_prompt"]
        return ids

    @torch.no_grad()
    def draw(ids, sample):
        return adapter.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                 do_sample=sample, top_k=0 if sample else 50, top_p=1., temperature=1.,
                 max_new_tokens=cfg["max_completion"], pad_token_id=tok.eos_token_id,
                 num_return_sequences=cfg["group_size"] if sample else 1)[:, ids.size(1):]

    def evaluate():
        strict = formatted = tokens = 0
        for a, b in test:
            ids = draw(prompt(a, b), False)
            text = tok.decode(ids[0], skip_special_tokens=True)
            strict += verify(a, b, text)
            formatted += score(a, b, text, "format")
            tokens += ids.size(1)
        return dict(correct=strict, formatted=formatted, count=len(test), mean_tokens=tokens/len(test))

    start = time.monotonic()
    before = evaluate()
    updates = 0
    with (out / "trace.jsonl").open("w", encoding="utf8") as f:
        for step, (a, b) in enumerate(train):
            ids = prompt(a, b)
            sampled = draw(ids, True)
            texts = tok.batch_decode(sampled, skip_special_tokens=True)
            rewards = torch.tensor([score(a, b, x, args.objective) for x in texts],
                                   device="cuda", dtype=torch.float32)
            adv = advantages(rewards)
            mask = mask_for(sampled, tok.eos_token_id)
            changed = bool(adv.abs().max().item())
            if changed:
                opt.zero_grad(set_to_none=True)
                for i in range(len(sampled)):
                    target = sampled[i:i+1, mask[i]]
                    seq = torch.cat([ids, target], dim=1)
                    logits = adapter(input_ids=seq, use_cache=False, logits_to_keep=target.size(1)+1).logits
                    loss = F.cross_entropy(logits[0, :-1].float(), target[0])
                    (adv[i] * loss / len(sampled)).backward()
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
                updates += 1
            print(json.dumps(dict(step=step, mean_reward=rewards.mean().item(),
                             length=mask.sum(1).float().mean().item(), updated=changed)), file=f, flush=True)
            if (step + 1) % 10 == 0:
                print(step + 1, "groups", updates, "updates", flush=True)
            if updates == update_limit:
                break
    after = evaluate()
    if not args.smoke:
        adapter.save_pretrained(out / "adapter")
    dump(out / "metrics.json", dict(environment=env, result=dict(before=before, after=after,
                     groups=step+1, updates=updates), elapsed_s=time.monotonic()-start))


if __name__ == "__main__":
    main()
