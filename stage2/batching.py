"""W08 real static batches on SDPA, followed separately by a scheduling model."""
import argparse
import json
import random
import time
from statistics import median

from atlas import directory, load
from serve_qwen import prompt_ids
from .common import qwen, folder, write, finish


def workload(n=120):
    rng=random.Random(1337)
    return [(i*110, rng.choice([256,512,1024,2048,4096]),rng.choice([8,16,32,64,128])) for i in range(n)]


def simulate(requests,slots,continuous):
    # A hypothetical single server. Durations in ms. Prefill serializes with decode.
    if slots<1 or not requests or any(a<0 or p<1 or d<1 for a,p,d in requests):
        raise ValueError("Invalid workload")
    queue=sorted(requests)
    t=0.
    active=[]
    complete=[]
    while queue or active:
        if not active:
            t=max(t,queue[0][0])
        if continuous or not active:
            ready=sum(a<=t for a,_,_ in queue)
            add=queue[:min(slots-len(active),ready)]
            queue=queue[len(add):]
            for arrive,prefill,decode in add:
                t+=5+prefill/100
                active.append([arrive,decode,t-arrive])
        t+=12+len(active)*.8
        for request in active:
            request[1]-=1
            if request[1]==0:
                complete.append((request[2],t-request[0]))
        active=[x for x in active if x[1]>0]
    assert len(complete)==len(requests)
    return t,complete


def main():
    p=argparse.ArgumentParser()
    p.add_argument("length",type=int)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    import torch
    model,tok,env=qwen()
    lab=directory(8)
    cfg=json.loads((lab/"config.json").read_text(encoding="utf8"))
    opts=cfg["profiles"]["h100"]
    length=args.length
    assert length in opts["lengths"]
    steps=cfg["target"]["max_new_tokens"]
    warmup,reps=opts["warmup"],opts["repeats"]
    sizes=[1,4,8,16]
    if args.check:
        warmup,reps,steps=1,2,4
    out=folder(8,"check" if args.check else f"static_{length}",
               dict(**env,length=length,sizes=sizes,warmup=warmup,repeats=reps,steps=steps))
    percentile=load(lab/"src/core_reference.py").percentile
    rng=random.Random(1337)
    numbers=rng.sample(range(100000,1000000),(reps+warmup)*max(sizes))
    # Same first request across batch sizes. Each slot has a different prompt.
    start=time.monotonic()
    inputs=[]
    for trial in range(warmup+reps):
        prompts=[]
        for index in range(max(sizes)):
            pos=("head","middle","tail")[(trial-warmup+index)%3]
            number=numbers[trial*max(sizes)+index]
            prompts.append(prompt_ids(tok,length,pos,number))
        inputs.append(torch.tensor(prompts,device="cuda"))
    records={size:[] for size in sizes}
    with torch.inference_mode(),(out/"trace.jsonl").open("w",encoding="utf8") as f:
        for i,input_ids in enumerate(inputs):
            for size in sizes[i%4:]+sizes[:i%4]:
                x=input_ids[:size]
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0=time.perf_counter()
                result=model(input_ids=x,use_cache=True,logits_to_keep=1)
                generated=[result.logits[:,-1].argmax(-1,keepdim=True)]
                torch.cuda.synchronize()
                first=time.perf_counter()
                for _ in range(steps-1):
                    result=model(input_ids=generated[-1],past_key_values=result.past_key_values,
                                 use_cache=True,logits_to_keep=1)
                    generated.append(result.logits[:,-1].argmax(-1,keepdim=True))
                torch.cuda.synchronize()
                end=time.perf_counter()
                peak=torch.cuda.max_memory_allocated()/2**20
                del result
                if i<warmup:
                    continue
                hits=0
                for j,ids in enumerate(torch.cat(generated,dim=1).tolist()):
                    stop=ids.index(tok.eos_token_id) if tok.eos_token_id in ids else len(ids)
                    pred=tok.decode(ids[:stop],skip_special_tokens=True).strip()
                    hits+=pred==str(numbers[i*max(sizes)+j])
                row=dict(batch=size,length=length,trial=i-warmup,correct=hits,ttft_ms=1000*(first-t0),
                         total_ms=1000*(end-t0),decode_tps=size*(steps-1)/(end-first),peak_mib=peak)
                records[size].append(row)
                write(f,**row)
            if (i+1)%5==0:
                print(i+1,"trials",flush=True)
    results=[]
    for k,items in records.items():
        values={key:median([r[key] for r in items]) for key in ["ttft_ms","total_ms","decode_tps","peak_mib"]}
        results.append(dict(length=length,batch=k,trials=len(items),correct=sum(r["correct"] for r in items),
                            p95_ms=percentile([r["total_ms"] for r in items],.95),**values))
    finish(out,results,start)


if __name__=="__main__":
    main()
