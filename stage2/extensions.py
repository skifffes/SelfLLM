"""Follow-up controls with separately generated material and fixed seeds."""
import json
import random
import re


def varied(repair, tests):
    ids = [json.loads(row["answer"])["id"] for row in repair]
    reserved = set(ids) | {"0000"}
    for group in tests.values():
        for row in group:
            reserved.update(re.findall(r"[0-9]{4}",row["prompt"]))
    # Exclude all IDs from the initial noisy training, including the correct prompt values.
    from qwen_tasks import rows
    from atlas import directory
    for row in rows(directory(5),"train"):
        reserved.add(json.loads(row["answer"])["id"])
    rng = random.Random(9780)
    extra = rng.sample([f"{i:04}" for i in range(10000) if f"{i:04}" not in reserved],1200)
    mixed = []
    order = list(range(4))*250
    rng.shuffle(order)
    for i,row in enumerate(repair):
        x, y = ids[i], extra[i]
        prompts = [row["prompt"], f"收据上的订单号是 {x}，请输出仅含字符串 id 的 JSON。",
                   f"商品编号 {y}，订单号 {x}。取订单号，JSON 的 id 为字符串。",
                   f"订单号 {x}，商品编号 {y}。取订单号，JSON 的 id 为字符串。"]
        mixed.append(dict(row,prompt=prompts[order[i]]))
    held = []
    for i, (x,y) in enumerate(zip(extra[1000:1100],extra[1100:1200])):
        fields = [f"产品代码={y}",f"订单号={x}"]
        header = " / ".join(fields if i%2 else fields[::-1])
        held.append(dict(prompt=f"{header}。按订单号生成 JSON，字段仅有 id，值按原字符串输出。",
                         answer=json.dumps({"id":x})))
    return mixed,dict(tests,fresh=held)


def supervised():
    rng = random.Random(3481)
    tasks = [(a,b,c) for a in list(range(100,210))+list(range(310,460))+list(range(500,900))
             for b in range(11,40) for c in range(2,20)]
    return rng.sample(tasks,1000)


def arithmetic_prompt(problem):
    a,b,c = problem
    return ("先加再减。只输出中间和与最后答案，用英文逗号隔开，不要其他内容。"
            f"例如 60+13-5 输出 73,68。现在计算 {a}+{b}-{c}。")


def warm_start(adapter, tok, params, trace, check):
    import torch
    from .common import write
    opt = torch.optim.AdamW(params, lr=2e-4)
    examples = supervised()
    if check:
        examples = examples[:8]
    for i in range(0,len(examples),8):
        opt.zero_grad(set_to_none=True)
        total = 0.
        for a,b,c in examples[i:i+8]:
            prompt = arithmetic_prompt((a,b,c))
            ctx = tok.apply_chat_template([dict(role="user",content=prompt)],tokenize=True,
                                     add_generation_prompt=True,enable_thinking=False)
            target = tok.encode(f"{a+b},{a+b-c}",add_special_tokens=False)+[tok.eos_token_id]
            assert len(ctx)<=256 and len(target)<=256
            x = torch.tensor([ctx+target],device="cuda")
            y = x.clone()
            y[:,:len(ctx)] = -100
            loss = adapter(input_ids=x,labels=y,use_cache=False).loss/8
            loss.backward()
            total += loss.detach()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        write(trace,phase="sft",step=i//8+1,loss=total.item())
        if (i+8)%200==0:
            print(i+8,"warm-up examples",flush=True)
