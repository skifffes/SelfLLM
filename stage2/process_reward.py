"""W07. Compare terminal and intermediate credit on the same synthetic two-hop sums."""
import argparse
import json
import random
import re
import time

from atlas import directory
from reward_qwen import mask_for, advantages
from .common import qwen, folder, write, finish


def problems(seed):
    def make(start, n, rng):
        result = [(a,rng.randint(11,39),rng.randint(2,19)) for a in range(start,start+n)]
        rng.shuffle(result)
        return result
    return make(210,100,random.Random(seed)),make(460,40,random.Random(5632))


def grade(problem,text):
    a,b,c=problem
    m=re.fullmatch(r"(0|[1-9][0-9]{0,7}),(0|[1-9][0-9]{0,7})",text.strip())
    if m is None:
        return dict(valid=0, first=0, final=0, both=0)
    x,y=map(int,m.groups())
    first,final=int(x==a+b),int(y==a+b-c)
    return dict(valid=1,first=first,final=final,both=first*final)


def credit(scores,method):
    if method=="outcome":
        return float(scores["final"])
    if method=="process":
        return .5*(scores["first"]+scores["final"])
    raise ValueError(method)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int)
    parser.add_argument("method",choices=["outcome","process"])
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--warm",action="store_true")
    args=parser.parse_args()
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig,get_peft_model
    base,tok,env=qwen("0.6",args.seed)
    cfg=json.loads((directory(7)/"config.json").read_text(encoding="utf8"))["target"]
    config=dict(**env,method=args.method,temperature=1.,groups=4 if args.check else 100,candidates=cfg["group_size"],
                max_new_tokens=cfg["max_completion"],lr=1e-5,rank=8,alpha=16)
    prefix="warm_" if args.warm else ""
    config["warm_start"]=args.warm
    out=folder(7, "check" if args.check else f"{prefix}{args.method}_{args.seed}",config)
    adapter=get_peft_model(base,LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,
        target_modules=["q_proj","v_proj"], lora_dropout=0.)).eval()
    params=[p for p in adapter.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=config["lr"])
    train,test=problems(args.seed)
    if args.check:
        train,test=train[:4],test[:2]

    @torch.no_grad()
    def draw(problem,sample):
        a,b,c=problem
        request=("先加再减。只输出中间和与最后答案，用英文逗号隔开，不要其他内容。"
                 f"例如 60+13-5 输出 73,68。现在计算 {a}+{b}-{c}。")
        text=tok.apply_chat_template([dict(role="user",content=request)],tokenize=False,
                                     add_generation_prompt=True,enable_thinking=False)
        ids=tok(text,return_tensors="pt",add_special_tokens=False).input_ids.cuda()
        assert ids.size(1)<=cfg["max_prompt"]
        sampled=adapter.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
               do_sample=sample,top_k=0 if sample else 50,top_p=1.,temperature=1.,
               max_new_tokens=cfg["max_completion"],pad_token_id=tok.eos_token_id,
               num_return_sequences=cfg["group_size"] if sample else 1)[:,ids.size(1):]
        texts=tok.batch_decode(sampled,skip_special_tokens=True)
        scores=[grade(problem,text) for text in texts]
        return ids,sampled,texts,scores

    def evaluate(phase):
        totals=dict(valid=0,first=0,final=0,both=0)
        for i, problem in enumerate(test):
            _,_,texts,scores=draw(problem,False)
            for key in totals:
                totals[key]+=scores[0][key]
            write(trace,phase=phase,index=i,problem=problem,output=texts[0],**scores[0])
        return totals

    start=time.monotonic()
    with (out/"trace.jsonl").open("w",encoding="utf8") as trace:
        if args.warm:
            from .extensions import warm_start
            warm_start(adapter,tok,params,trace,args.check)
            torch.manual_seed(args.seed)
        before=evaluate("before")
        updates=0
        for index,problem in enumerate(train,1):
            ids,samples,texts,scores=draw(problem,True)
            rewards=torch.tensor([credit(s,args.method) for s in scores],device="cuda")
            adv=advantages(rewards)
            mask=mask_for(samples,tok.eos_token_id)
            changed=bool(adv.abs().max().item())
            if changed:
                opt.zero_grad(set_to_none=True)
                for i in range(len(samples)):
                    target=samples[i:i+1,mask[i]]
                    seq=torch.cat([ids,target],dim=1)
                    logits=adapter(input_ids=seq,use_cache=False,logits_to_keep=target.size(1)+1).logits
                    nll=F.cross_entropy(logits[0,:-1].float(),target[0])
                    (adv[i]*nll/len(samples)).backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
                updates+=1
            write(trace,phase="train", index=index, updated=changed,rewards=rewards.tolist(),
                  scores=scores, tokens=mask.sum().item())
            if index%10==0:
                print(index, "groups",updates,"updates",flush=True)
        after=evaluate("after")
    if not args.check:
        adapter.save_pretrained(out/"adapter")
    finish(out,dict(before=before,after=after,groups=len(train),updates=updates,n=len(test)),start)


if __name__=="__main__":
    main()
