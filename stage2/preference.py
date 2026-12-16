"""W05. Can a preference objective repair a systematic label error?"""
import argparse
import copy
import json
import random
import time

from atlas import directory
from noise_sweep import datasets
from qwen_tasks import rows, generate
from .common import qwen, folder, write, finish


def dpo(positive, negative, ref_positive, ref_negative, beta):
    import torch.nn.functional as F
    gap = (positive-negative) - (ref_positive-ref_negative)
    return -F.logsigmoid(beta*gap), gap


def example_set():
    lab = directory(5)
    train, test = rows(lab, "train"), rows(lab, "held_out")
    noisy = datasets(train, rows(lab, "noisy"), 1337)["constant_50"]
    forbidden = {json.loads(r["answer"])["id"] for r in train+test} | {"0000"}
    ids = random.Random(8721).sample([f"{i:04}" for i in range(10000) if f"{i:04}" not in forbidden], 1200)
    def make(x):
        return {"prompt": f"将订单号 {x} 转为 JSON，只保留字符串字段 id，保留前导零。",
                "answer":json.dumps({"id":x})}
    repair = []
    for i, x in enumerate(ids[:1000]):
        bad = "0000" if i%2==0 else ids[(i+1)%1000]
        repair.append(dict(make(x), rejected=json.dumps({"id":bad})))
    shifted = []
    for i,x in enumerate(ids[1000:1100]):
        y = ids[1100+i]
        text = f"订单号 {x}，商品号 {y}" if i%2 else f"商品号 {y}，订单号 {x}"
        shifted.append(dict(make(x), prompt=text+"。请把订单号按原样填入 JSON 的 id 字符串字段，仅返回该对象。"))
    return noisy, repair, {"original":test,"shifted":shifted}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--check", action="store_true")
    p.add_argument("--mixed",action="store_true")
    args = p.parse_args()
    import torch
    import torch.nn.functional as F
    from peft import get_peft_model, LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    base, tok, env = qwen(seed=args.seed)
    cfg = dict(**env, examples=8 if args.check else 1000, rank=8, alpha=16, accum=8, beta=.1, corruption_lr=2e-4,
               repair_lr=2e-5, check=args.check, max_length=1024, max_gen=64)
    prefix = "mixed" if args.mixed else "preference"
    cfg["templates"] = 4 if args.mixed else 1
    out = folder(5, "check" if args.check else f"{prefix}_{args.seed}", cfg)
    noisy, repair, tests = example_set()
    if args.mixed:
        from .extensions import varied
        repair, tests = varied(repair, tests)
    if args.check:
        noisy, repair = noisy[:8], repair[:8]
        tests = {k:v[:1] for k,v in tests.items()}
    torch.manual_seed(args.seed)
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=.05,
        target_modules=["q_proj","v_proj"], task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]

    def tokens(text):
        return tok.encode(text, add_special_tokens=False)

    def batch(item, paired):
        prompt = tok.apply_chat_template([{"role":"user","content":item["prompt"]}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        ctx = tokens(prompt)
        ans = [tokens(item[k])+[tok.eos_token_id] for k in (("answer","rejected") if paired else ("answer",))]
        assert max(map(len,ans))+len(ctx)<=1024 and len(set(map(len,ans)))==1
        return torch.tensor([ctx+a for a in ans], device="cuda"), len(ctx)

    def logp(net, ids, start):
        y = net(input_ids=ids, use_cache=False, logits_to_keep=ids.size(1)-start+1).logits[:, :-1].float()
        return -F.cross_entropy(y.transpose(1,2), ids[:,start:], reduction="none").sum(1)

    def train(label, data, ref=None):
        # Match original LoRA corruption protocol. Turn dropout off in both repair arms.
        model.train(label=="corrupt")
        if label != "corrupt":
            torch.manual_seed(args.seed)
        opt = torch.optim.AdamW(params, lr=cfg["corruption_lr"] if label=="corrupt" else cfg["repair_lr"])
        for i in range(0,len(data),8):
            opt.zero_grad(set_to_none=True)
            losses = []
            for j,item in enumerate(data[i:i+8]):
                x, start = batch(item, ref is not None)
                if ref is None:
                    labels = x.clone()
                    labels[:, :start] = -100
                    loss = model(input_ids=x, labels=labels, use_cache=False).loss
                else:
                    with torch.no_grad():
                        baseline = logp(ref, x, start)
                    values = logp(model, x, start)
                    loss, gap = dpo(*values.unbind(), *baseline.unbind(), cfg["beta"])
                    if i == 0 and j == 0:
                        assert abs(gap.item()) < 1e-4
                (loss/8).backward()
                losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            write(trace, phase=label, step=1+i//8, mean_loss=torch.stack(losses).mean().item())
            if (i+8)%200==0:
                print(label,i+8,flush=True)

    def evaluate(label):
        model.eval()
        for split, group in tests.items():
            r = dict(method=label, split=split, n=len(group), correct=0, copied=0, valid=0, tokens=0)
            for i,item in enumerate(group):
                texts, lengths, seconds = generate(model, tok, item["prompt"], 64)
                try:
                    pred = json.loads(texts[0])
                except ValueError:
                    pred = None
                r["correct"] += pred==json.loads(item["answer"])
                r["copied"] += pred=={"id":"0000"}
                r["valid"] += isinstance(pred,dict) and list(pred)==["id"] and isinstance(pred["id"],str)
                r["tokens"] += lengths[0]
                write(trace, phase=label, split=split, index=i, text=texts[0], seconds=seconds)
            result.append(r)
            print(r, flush=True)

    start = time.monotonic()
    result = []
    with (out/"trace.jsonl").open("w",encoding="utf8") as trace:
        if args.mixed and not args.check:
            from safetensors.torch import load_file
            original = out.parent/f"preference_{args.seed}"
            saved = load_file(original/"corrupt/adapter_model.safetensors")
            set_peft_model_state_dict(model,saved)
            assert all(torch.equal(v.cpu(),saved[k]) for k,v in get_peft_model_state_dict(model).items())
        else:
            train("corrupt",noisy)
        evaluate("corrupt")
        snapshot = {k:v.detach().clone() for k,v in get_peft_model_state_dict(model).items()}
        reference = copy.deepcopy(model).eval().requires_grad_(False)
        if not args.check:
            model.save_pretrained(out/"corrupt")
        for method in ("sft","dpo"):
            set_peft_model_state_dict(model,{k:v.clone() for k,v in snapshot.items()})
            assert all(torch.equal(v,snapshot[k]) for k,v in get_peft_model_state_dict(model).items())
            train(method,repair, reference if method=="dpo" else None)
            evaluate(method)
            if not args.check:
                model.save_pretrained(out/method)
        if args.mixed and not args.check:
            tests = dict(fresh=tests["fresh"])
            for method in ("sft","dpo"):
                saved = load_file(original/method/"adapter_model.safetensors")
                set_peft_model_state_dict(model,saved)
                assert all(torch.equal(v.cpu(),saved[k]) for k,v in get_peft_model_state_dict(model).items())
                evaluate("single_"+method)
    finish(out,result,start)


if __name__ == "__main__":
    main()
