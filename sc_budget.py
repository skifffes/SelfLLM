"""Paired truncation experiment for W06. Generate each set of paths only once."""
import argparse
import json
from pathlib import Path
import time

from atlas import directory, dump, load
from qwen_tasks import answer, rows


CAPS = (64, 128, 192, 256, 384)


def prefixes(token_ids, eos, decode, caps=CAPS):
    stop = token_ids.index(eos) + 1 if eos in token_ids else len(token_ids)
    for cap in caps:
        n = min(cap, stop)
        yield cap, decode(token_ids[:n]), n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from minigpt_lab import device_for

    env = {}
    device_for("h100", env)
    folder = directory(6)
    vote = load(folder / "src/core_reference.py").vote
    diagnostic = load(folder / "src/audit_formats.py").numeric
    prompts = [q for q in rows(folder, "prompts") if q["level"] == 2]
    answers = {q["id"]: int(q["answer"]) for q in rows(folder, "answers")}
    assert len(prompts) == 20
    cfg = json.loads((folder / "config.json").read_text(encoding="utf8"))["target"]
    seeds = [1337] if args.smoke else [1337, 2026, 3407]
    if args.smoke:
        prompts = prompts[:1]
    out = folder / "outputs/qwen_h100" / ("budget_smoke" if args.smoke else "budget")
    out.mkdir(exist_ok=False, parents=True)
    dump(out / "config.json", dict(seed=seeds, caps=CAPS, k=cfg["k"],
                                    temperature=cfg["temperature"], level=2))
    tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.weights, torch_dtype=torch.bfloat16,
            local_files_only=True, attn_implementation="sdpa").to("cuda").eval()
    if model.config.hidden_size != 2048 or model.config.model_type != "qwen3":
        raise ValueError("Expected Qwen3-1.7B")
    start = time.monotonic()
    results = {n: dict(per_path=n, max_total=n * cfg["k"], correct=0, unparsed=0,
                       diagnostic_correct=0, capped=0, observed_tokens=0, n=0) for n in CAPS}
    with (out / "trace.jsonl").open("w", encoding="utf8") as file, torch.inference_mode():
        for seed in seeds:
            torch.manual_seed(seed)
            for q in prompts:
                prompt = q["prompt"] + "。分步计算，最后一行只输出整数。"
                text = tok.apply_chat_template([dict(role="user", content=prompt)], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
                inputs = tok(text, add_special_tokens=False, return_tensors="pt").to("cuda")
                ids = model.generate(**inputs, num_return_sequences=cfg["k"], max_new_tokens=max(CAPS),
                                     do_sample=True, temperature=cfg["temperature"],
                                     pad_token_id=tok.eos_token_id)[:, inputs.input_ids.shape[1]:].tolist()
                paths = [prefixes(seq, tok.eos_token_id, lambda t: tok.decode(t, skip_special_tokens=True))
                         for seq in ids]
                for cuts in zip(*paths):
                    cap = cuts[0][0]
                    strict = vote([answer(x) for _, x, _ in cuts])
                    diag = vote([diagnostic(x, n, cap) for _, x, n in cuts])
                    capped = sum(n == cap for _, _, n in cuts)
                    gold = answers[q["id"]]
                    row = results[cap]
                    row["correct"] += strict == gold
                    row["diagnostic_correct"] += diag == gold
                    row["unparsed"] += strict is None
                    row["capped"] += capped
                    row["n"] += 1
                    row["observed_tokens"] += sum(n for _, _, n in cuts)
                    print(json.dumps(dict(seed=seed, id=q["id"], cap=cap, strict=strict,
                                          diagnostic=diag, gold=gold, capped=capped)), file=file, flush=True)
            print("Completed seed", seed, flush=True)
    dump(out / "metrics.json", dict(environment=env, result=list(results.values()),
                                   elapsed_s=time.monotonic()-start))


if __name__ == "__main__":
    main()
