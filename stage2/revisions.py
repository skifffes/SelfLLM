"""W15. Memorization audit on versioned synthetic facts, separate from parity generalization."""
import argparse
import random
import sqlite3
import time

from .common import qwen, folder, finish, write


def data(seed):
    rng=random.Random(seed)
    ids=rng.sample(range(100000,1000000),896)
    initial=[(k,rng.randrange(2)) for k in ids[:512]]
    changes=[(k,1-old) for k,old in initial[:256]]
    additions=[(k,rng.randrange(2)) for k in ids[512:768]]
    novel=[(k,rng.randrange(2)) for k in ids[768:]]
    groups={"changed":changes,"retained":initial[256:],"added":additions,"unseen":novel}
    return initial,changes+additions,groups


def external(db,a,b,groups):
    db.execute("CREATE TABLE facts(k INTEGER,version INTEGER,label INTEGER,PRIMARY KEY(k,version))")
    for version,records in enumerate([a,b],1):
        db.executemany("INSERT INTO facts VALUES(?,?,?)",[(k,version,y) for k,y in records])
    results=[]
    for name,rows in groups.items():
        correct=absent=0
        for key,y in rows:
            r=db.execute("SELECT label FROM facts WHERE k=? ORDER BY version DESC LIMIT 1",(key,)).fetchone()
            absent+=r is None
            correct+=r is not None and r[0]==y
        results.append(dict(phase="external",group=name,n=len(rows),correct=correct,absent=absent))
    return results


def main():
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int)
    args=p.parse_args()
    base,tok,env=qwen("0.6",args.seed)
    cfg=dict(**env,steps=200,batch=32,replay=8,lr=2e-4,rank=8,alpha=16)
    out=folder(15,f"revisions_{args.seed}",cfg)
    a,b,groups=data(args.seed)
    db=sqlite3.connect(":memory:")
    scores=external(db,a,b,groups)
    db.close()
    model=get_peft_model(base,LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,
               target_modules=["q_proj","v_proj"],lora_dropout=0.))
    params=[p for p in model.parameters() if p.requires_grad]
    label_ids=[tok.encode(str(i),add_special_tokens=False) for i in range(2)]
    assert all(len(t)==1 for t in label_ids)
    indices=[t[0] for t in label_ids]
    inputs={k:tok.encode(f"Record {k}. Flag:",add_special_tokens=False) for g in groups.values() for k,_ in g}
    assert len(set(map(len,inputs.values())))==1

    def predict(rows):
        ids=torch.tensor([inputs[k] for k,_ in rows],device="cuda")
        y=torch.tensor([v for _,v in rows],device="cuda")
        logits=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[:,-1,indices].float()
        return logits,y

    @torch.no_grad()
    def evaluate(phase):
        model.eval()
        for name,records in groups.items():
            correct=0
            for i in range(0,len(records),32):
                logits,labels=predict(records[i:i+32])
                correct+=int((logits.argmax(-1)==labels).sum().item())
            scores.append(dict(phase=phase,group=name,n=len(records),correct=correct,absent=0))

    def train(phase,source,old):
        model.train()
        opt=torch.optim.AdamW(params,lr=cfg["lr"])
        sample=random.Random(args.seed+10)
        replay=random.Random(args.seed+20)
        for step in range(1,201):
            batch=sample.sample(source,32)
            if old:
                batch[-8:]=replay.sample(old,8)
            logits,y=predict(batch)
            loss=torch.nn.functional.cross_entropy(logits,y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            if step%10==0:
                write(trace,phase=phase,step=step,loss=loss.item())
        evaluate(phase)
        print(phase,flush=True)

    start=time.monotonic()
    with (out/"trace.jsonl").open("w",encoding="utf8") as trace:
        evaluate("base")
        train("A",a,[])
        snapshot={k:v.detach().clone() for k,v in get_peft_model_state_dict(model).items()}
        for phase,old in [("B",[]),("naive",a),("filtered",groups["retained"])]:
            set_peft_model_state_dict(model,{k:v.clone() for k,v in snapshot.items()})
            assert all(torch.equal(v,snapshot[k]) for k,v in get_peft_model_state_dict(model).items())
            train(phase,b,old)
    finish(out,scores,start)


if __name__=="__main__":
    main()
