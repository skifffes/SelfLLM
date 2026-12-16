"""W06. Two possible intermediate results, then two completions for each."""
import argparse
import json
import random
import re
import time

from atlas import directory, load
from qwen_tasks import rows, generate
from .common import qwen, folder, write, finish


def parse(text, n, cap):
    text = text.strip()
    if n < cap and re.fullmatch(r"-?[0-9]{1,12}", text):
        return int(text)
    return None


def split(expr):
    # Only the three known grammars. No execution of strings or generated actions.
    nums = list(map(int,re.findall(r"[0-9]+",expr)))
    if len(nums) == 2 and re.fullmatch(r"\d+\+\d+",expr):
        a,b = nums
        return f"{a%10}+{b%10}", a%10+b%10, f"{a//10*10+b//10*10}+({{}})"
    if len(nums) == 3 and re.fullmatch(r"\d+ - \d+ \* \d+",expr):
        a,b,c = nums
        return f"{b}*{c}", b*c, f"{a}-({{}})"
    if len(nums) == 4 and re.fullmatch(r"\(\d+ \+ \d+\) \* \d+ - \d+",expr):
        a,b,c,d = nums
        return f"{a}+{b}", a+b, f"({{}})*{c}-{d}"
    raise ValueError("Unknown expression")


def cases():
    lab = directory(6)
    qs = rows(lab, "prompts")
    answers = {x["id"]:int(x["answer"]) for x in rows(lab,"answers")}
    for q in qs:
        yield "original",q["id"],q["level"],q["prompt"],answers[q["id"]]
    rng = random.Random(14041)
    for i in range(60):
        a,b,c = 700+i,rng.randint(23,79),rng.randint(11,19)
        expr,gold = [(f"{a}+{b}",a+b),(f"{a} - {b} * {c}",a-b*c),
                     (f"({a} + {b}) * {c} - {b}",(a+b)*c-b)][i%3]
        yield "new",i,i%3,expr,gold


def main():
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--check", action="store_true")
    p.add_argument("--demo",action="store_true")
    args = p.parse_args()
    model,tok,env=qwen(seed=args.seed)
    vote=load(directory(6)/"src/core_reference.py").vote
    cfg=dict(**env, temperature=.7, per_question=384, roots=2, branches=2, cap=64, direct_cap=96)
    prefix="demo" if args.demo else "search"
    cfg["demo"]=args.demo
    out=folder(6,"check" if args.check else f"{prefix}_{args.seed}",cfg)
    def sample(expression,k,cap):
        prompt = f"计算 {expression}。只返回一个十进制整数，允许负号。不要公式、单位或解释。"
        if args.demo:
            prompt = "格式示例：题目 47+53，回答 100。\n"+prompt
        texts, lengths, seconds = generate(model,tok,prompt,cap,k,.7)
        return [parse(t,n,cap) for t,n in zip(texts,lengths)],sum(lengths),seconds
    start=time.monotonic()
    result=[]
    with (out/"trace.jsonl").open("w",encoding="utf8") as trace:
        for suite,i,level,expr,gold in list(cases())[:3 if args.check else None]:
            task,expected,continuation=split(expr)
            direct, nd, sd = sample(expr,4,96)
            roots,n,s=sample(task,2,64)
            leaves=[]
            for root in roots:
                if root is None:
                    leaves.append([None,None])
                    continue
                candidates, used, cost = sample(continuation.format(root),2,64)
                leaves.append(candidates)
                n+=used
                s+=cost
            assert nd<=384 and n<=384
            valid_paths=[x for a,path in zip(roots,leaves) if a==expected for x in path]
            plain=[x for path in leaves for x in path]
            item=dict(suite=suite, index=i, level=level, direct=vote(direct)==gold,
                      tree=vote(plain)==gold, checked=vote(valid_paths)==gold,
                      accepted=any(x is not None for x in valid_paths),
                      passed_root=expected in roots, direct_tokens=nd, tree_tokens=n,
                      direct_seconds=sd, tree_seconds=s)
            result.append(item)
            write(trace, **item, roots=roots, leaves=leaves, flat=direct, gold=gold)
            if i%10==9:
                print(suite,i+1,flush=True)
    finish(out,result,start)


if __name__=="__main__":
    main()
