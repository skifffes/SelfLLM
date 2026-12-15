"""W05-W07 single-GPU runner. Only reads an explicitly supplied local checkpoint."""
import argparse
import copy
import json
from pathlib import Path
import re
import time

from atlas import directory, dump, load


def rows(folder, name):
    source = folder / "data" / "generated" / (name + ".jsonl")
    return [json.loads(line) for line in source.read_text(encoding="utf8").splitlines()]


def generate(model, tok, prompt, limit, samples=1, temperature=None, max_prompt=None):
    import torch

    prefix = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    inputs = tok(prefix, add_special_tokens=False, return_tensors="pt").to("cuda")
    if max_prompt is not None and inputs.input_ids.shape[1] > max_prompt:
        raise ValueError("Prompt exceeds configured length")
    options = dict(do_sample=temperature is not None, max_new_tokens=limit,
                   num_return_sequences=samples, pad_token_id=tok.eos_token_id)
    if temperature is not None:
        options["temperature"] = temperature
    else:
        options.update(temperature=1.0, top_p=1.0, top_k=50)
    model.eval()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        ids = model.generate(**inputs, **options)[:, inputs.input_ids.shape[1]:]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    lengths = [seq.index(tok.eos_token_id)+1 if tok.eos_token_id in seq else len(seq)
               for seq in ids.tolist()]
    return tok.batch_decode(ids, skip_special_tokens=True), lengths, elapsed


def check_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Time budget reached, see partial trace")


def log(file, **record):
    print(json.dumps(record, ensure_ascii=False), file=file, flush=True)


def answer(text):
    found = re.search(r"(?:^|\n)\s*(-?[0-9]+)\s*$", text)
    return int(found[1]) if found else None


def format_example(method):
    if method == "direct":
        return "例如，题目为 5+3 时只返回一行 8，不要公式或解释。"
    return "例如，题目为 5+3 时输出以下两行，最后一行不得包含其他字符。\n5+3=8\n8"


def evaluate(week, folder, model, tok, cfg, trace, deadline):
    core = load(folder / "src/core_reference.py")
    gold = {x["id"]: int(x["answer"]) for x in rows(folder, "answers")}
    tasks = rows(folder, "prompts")
    assert len(tasks) == cfg.get("questions", cfg.get("held_out"))
    metrics = {}
    if week == 6:
        budget = cfg["total_new_tokens_per_question"]
        methods = [("direct", 1, "只输出最终整数。"), ("cot", 1, "分步计算，最后一行只输出整数。"),
                   ("sc", cfg["k"], "分步计算，最后一行只输出整数。")]
    else:
        methods = [("verify", max(cfg["budgets"]), "只输出最终整数。")]
    for method, count, prompt in methods:
        prefix = format_example(method) + "\n实际题目：" if week == 6 and cfg.get("example") else ""
        hits = {k: 0 for k in (cfg["budgets"] if week == 7 else [count])}
        total_tokens, elapsed = 0, 0.
        for task in tasks:
            check_time(deadline)
            limit = budget // count if week == 6 else cfg["max_completion"]
            texts, lengths, seconds = generate(model, tok, prefix + task["prompt"] + "。"+prompt, limit,
                                               count, cfg["temperature"], cfg.get("max_prompt"))
            if week == 6:
                pred = core.vote([answer(text) for text in texts])
                hits[count] += pred == gold[task["id"]]
            else:
                a, b = map(int, task["prompt"].split("+"))
                pred = [core.verify(a, b, text) for text in texts]
                for k in hits:
                    hits[k] += any(pred[:k])
            total_tokens += sum(lengths)
            elapsed += seconds
            log(trace, method=method, id=task["id"], texts=texts, prediction=pred,
                tokens=lengths, latency_s=seconds)
        metrics[method] = dict(success={k: v / len(tasks) for k, v in hits.items()},
                               mean_tokens=total_tokens / len(tasks), mean_s=elapsed / len(tasks))
    return metrics


def sft(folder, model, tok, cfg, trace, deadline, output, training_sets=None):
    import torch
    from peft import LoraConfig, get_peft_model

    held_out = rows(folder, "held_out")
    assert len(held_out) == cfg["held_out"]

    def score(label, active_model):
        correct = formatted = 0
        for example in held_out:
            check_time(deadline)
            texts, _, seconds = generate(active_model, tok, example["prompt"], 64)
            try:
                value = json.loads(texts[0])
            except ValueError:
                value = None
            formatted += isinstance(value, dict) and set(value) == {"id"} and isinstance(value["id"], str)
            correct += value == json.loads(example["answer"])
            log(trace, method=label, id=example["id"], text=texts[0], latency_s=seconds)
        return dict(accuracy=correct / len(held_out), format_rate=formatted / len(held_out))

    sweep = training_sets is not None
    if training_sets is None:
        training_sets = {name: rows(folder, name) for name in ("train", "noisy")}
    metrics = {} if sweep else {"base": score("base", model)}
    initial = None
    for label, data in training_sets.items():
        torch.manual_seed(cfg["seed"])
        spec = LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"],
                          target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
        # PEFT changes its input model in place. Each branch owns a fresh model.
        adapter = get_peft_model(copy.deepcopy(model), spec)
        adapter.train()
        params = [p for p in adapter.parameters() if p.requires_grad]
        if initial is None:
            initial = [p.detach().clone() for p in params]
        elif len(initial) != len(params) or not all(torch.equal(x, p) for x, p in zip(initial, params)):
            raise RuntimeError("Adapter initializations differ")
        opt = torch.optim.AdamW(params, lr=cfg["lr"])
        assert len(data) == cfg["train"] and cfg["micro_batch"] == 1
        accum = cfg["grad_accum"]
        for epoch in range(cfg["epochs"]):
            for first in range(0, len(data), accum):
                check_time(deadline)
                group = data[first:first+accum]
                opt.zero_grad(set_to_none=True)
                for example in group:
                    prefix = tok.apply_chat_template([{"role": "user", "content": example["prompt"]}],
                                                     tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False)
                    user = tok.encode(prefix, add_special_tokens=False)
                    response = tok.encode(example["answer"], add_special_tokens=False) + [tok.eos_token_id]
                    if len(user) + len(response) > cfg["seq_length"]:
                        raise ValueError("Input exceeds configured context")
                    ids = torch.tensor([user + response], device="cuda")
                    labels = ids.clone()
                    labels[:, :len(user)] = -100
                    loss = adapter(input_ids=ids, labels=labels, use_cache=False).loss
                    (loss / len(group)).backward()
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
                log(trace, method=label, epoch=epoch, offset=first, last_loss=loss.item())
        if not sweep:
            adapter.save_pretrained(output / label)
        metrics[label] = score(label, adapter)
        if sweep:
            dump(output / "partial.json", metrics)
            print(label, metrics[label], flush=True)
        del opt, params, adapter, loss
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("week", type=int, choices=[5, 6, 7])
    parser.add_argument("--profile", choices=["h100", "4090"], default="h100")
    parser.add_argument("--smoke", action="store_true", help="Check model, generation and adapter backward")
    parser.add_argument("--example", action="store_true", help="W06 with one format demonstration")
    parser.add_argument("--seed", type=int, help="Training/sampling seed, leaves task data unchanged")
    parser.add_argument("--weights", type=Path, help="Local Qwen3 directory. Omit for preview.")
    args = parser.parse_args()
    folder = directory(args.week)
    config = json.loads((folder / "config.json").read_text(encoding="utf8"))
    cfg = dict(config["target"], seed=config["seed"], profile=args.profile)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.week == 5:
        cfg["branch_isolation"] = "independent_base_copies"
    if args.example:
        if args.week != 6:
            parser.error("--example requires W06")
        cfg["example"] = True
    if args.weights is None:
        print(json.dumps(cfg, indent=2))
        return
    if not args.weights.is_dir():
        parser.error("Missing local weights")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from minigpt_lab import device_for

    env = {}
    device_for(args.profile, env)
    start = time.monotonic()
    deadline = start + 120 * 60
    torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.weights, torch_dtype=torch.bfloat16,
                                                local_files_only=True, attn_implementation="sdpa")
    expected = 1024 if args.week == 7 else 2048
    if model.config.model_type != "qwen3" or model.config.hidden_size != expected:
        raise ValueError(f"Expected {cfg['model']}. Check --weights.")
    model.to("cuda")
    if args.smoke:
        texts, lengths, _ = generate(model, tok, "1+1", 16)
        assert lengths[0] > 0
        if args.week == 5:
            from peft import LoraConfig, get_peft_model
            adapter = get_peft_model(model, LoraConfig(r=cfg["rank"], target_modules=["q_proj","v_proj"],
                                                       task_type="CAUSAL_LM"))
            ids = tok("Compute 2+2", return_tensors="pt").input_ids.to("cuda")
            loss = adapter(input_ids=ids, labels=ids, use_cache=False).loss
            loss.backward()
            assert torch.isfinite(loss) and any(p.grad is not None for p in adapter.parameters())
        print("Model smoke passed", env, lengths)
        return
    name = f"demo_{cfg['seed']}" if args.example else time.strftime("%Y%m%d_%H%M%S")
    output = folder / "outputs" / ("qwen_" + args.profile) / name
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "config.json", dict(cfg, environment=env))
    with (output / "trace.jsonl").open("w", encoding="utf8") as trace:
        if args.week == 5:
            result = sft(folder, model, tok, cfg, trace, deadline, output)
        else:
            result = evaluate(args.week, folder, model, tok, cfg, trace, deadline)
    dump(output / "metrics.json", dict(result=result, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                                       elapsed_s=time.monotonic()-start))
    print(result)


if __name__ == "__main__":
    main()
