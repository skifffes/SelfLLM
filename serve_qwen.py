"""W08 model-level latency and fact recall, one local Qwen3 checkpoint at a time."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time

from atlas import directory, dump, load


def prompt_ids(tok, length, position, number):
    # Fill an exact token budget without truncating the instruction or target.
    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    marker = "OPEN_CONTEXT_SLOT"
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": f"阅读资料后只输出雪松的六位编号。\n{marker}\n雪松的编号是多少？"}],
        add_generation_prompt=True, tokenize=False, enable_thinking=False)
    head, tail = map(encode, prefix.split(marker))
    fact = encode(f"\n雪松的编号是{number}。\n")
    rng = random.Random(number)
    template = "\n".join(f"第{i}份样本的编号是{rng.randrange(10000, 99999)}。" for i in range(40))
    filler = encode(template + "\n")
    remaining = length - len(head) - len(fact) - len(tail)
    if remaining < 0:
        raise ValueError("Prompt too short")
    context = (filler * (1 + remaining // len(filler)))[:remaining]
    index = {"head": 0, "middle": remaining // 2, "tail": remaining}[position]
    return head + context[:index] + fact + context[index:] + tail


def measure(model, ids, cached, steps):
    import torch
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = model(input_ids=ids, use_cache=cached, logits_to_keep=1)
    generated = [result.logits[:, -1].argmax(-1, keepdim=True)]
    torch.cuda.synchronize()
    first = time.perf_counter()
    for _ in range(steps - 1):
        if cached:
            result = model(input_ids=generated[-1], past_key_values=result.past_key_values,
                           use_cache=True, logits_to_keep=1)
        else:
            ids = torch.cat([ids, generated[-1]], dim=1)
            result = model(input_ids=ids, use_cache=False, logits_to_keep=1)
        generated.append(result.logits[:, -1].argmax(-1, keepdim=True))
    torch.cuda.synchronize()
    end = time.perf_counter()
    return (torch.cat(generated, dim=1)[0].tolist(),
            dict(ttft_ms=(first-start)*1000, decode_tps=(steps-1)/(end-first),
                 total_ms=(end-start)*1000, peak_mib=torch.cuda.max_memory_allocated()/2**20))


def summary(rows):
    core = load(directory(8) / "src/core_reference.py")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["length"], row["cache"])].append(row)
    result = []
    for (length, cached), cases in groups.items():
        stats = {key: core.percentile([r[key] for r in cases], .5)
                 for key in ["ttft_ms", "decode_tps", "total_ms", "peak_mib"]}
        stats.update(length=length, cache=cached, samples=len(cases),
                     p95_ms=core.percentile([r["total_ms"] for r in cases], .95))
        for pos in ("head", "middle", "tail"):
            scores = [r["correct"] for r in cases if r["position"] == pos]
            stats[pos] = sum(scores) / len(scores) if scores else None
        result.append(stats)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--backend", choices=["sdpa", "eager"], required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--paired", action="store_true", help="SDPA with KV, same ID at each position")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from minigpt_lab import device_for

    cfg = json.loads((directory(8) / "config.json").read_text(encoding="utf8"))
    options = cfg["profiles"]["h100"]
    if args.length not in options["lengths"]:
        parser.error("Choose a configured context length")
    if args.paired and (args.backend != "sdpa" or args.smoke):
        parser.error("--paired requires full SDPA measurements")
    env = {}
    device_for("h100", env)
    tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.weights, local_files_only=True,
                                                torch_dtype=torch.bfloat16,
                                                attn_implementation=args.backend).to("cuda").eval()
    if model.config.model_type != "qwen3" or model.config.hidden_size != 2048:
        raise ValueError("Expected Qwen3-1.7B")
    steps = 4 if args.smoke else cfg["target"]["max_new_tokens"]
    reps = 3 if args.smoke else options["repeats"]
    warmup = 1 if args.smoke else options["warmup"]
    name = f"{args.backend}_{args.length}" + ("_smoke" if args.smoke else "")
    if args.paired:
        name = f"paired_{args.length}"
    out = directory(8) / "outputs/qwen_h100" / name
    out.mkdir(exist_ok=False, parents=True)
    dump(out / "config.json", dict(model=cfg["target"]["model"], backend=args.backend, decode=steps,
                                    length=args.length, paired=args.paired, warmup=warmup, reps=reps, batch=1, dtype="bf16"))
    rows = []
    rng = random.Random(cfg["seed"])
    numbers = rng.sample(range(100000, 1000000), reps + warmup)
    with torch.inference_mode(), (out / "trace.jsonl").open("w", encoding="utf8") as f:
        for i, number in enumerate(numbers, -warmup):
            if args.paired:
                positions = cfg["target"]["positions"]
                ordered = positions[i % 3:] + positions[:i % 3]
                for position in ordered if i >= 0 else ordered[:1]:
                    tokens = prompt_ids(tok, args.length, position, number)
                    assert len(tokens) == args.length
                    output, _ = measure(model, torch.tensor([tokens], device="cuda"), True, steps)
                    if i < 0:
                        continue
                    end = output.index(tok.eos_token_id) if tok.eos_token_id in output else len(output)
                    answer = tok.decode(output[:end], skip_special_tokens=True).strip()
                    row = dict(length=args.length, position=position, number=number, correct=answer==str(number))
                    rows.append(row)
                    print(json.dumps(dict(row, answer=answer)), file=f, flush=True)
                continue
            position = cfg["target"]["positions"][i % 3]
            tokens = prompt_ids(tok, args.length, position, number)
            assert len(tokens) == args.length
            ids = torch.tensor([tokens], device="cuda")
            for cached in ([True, False] if i % 2 else [False, True]):
                text_ids, row = measure(model, ids, cached, steps)
                if i < 0:
                    continue
                end = text_ids.index(tok.eos_token_id) if tok.eos_token_id in text_ids else len(text_ids)
                answer = tok.decode(text_ids[:end], skip_special_tokens=True).strip()
                row.update(length=args.length, cache=cached, position=position, correct=answer == str(number))
                rows.append(row)
                print(json.dumps(dict(row, expected=number, answer=answer)), file=f, flush=True)
            if i >= 0 and (i+1) % 5 == 0:
                print(i+1, "pairs complete", flush=True)
    if args.paired:
        assert len({(r["position"], r["number"]) for r in rows}) == len(rows) == 3 * reps
    dump(out / "metrics.json", dict(environment=env, result=rows if args.paired else summary(rows)))


if __name__ == "__main__":
    main()
