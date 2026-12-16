"""W04 matched Qwen3-1.7B optimizer memory profiling. No saved model is modified."""
import argparse
import json
from statistics import median
import time

from atlas import directory
from .common import WEIGHTS, folder, write, finish


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["full","lora","bf16_lora"])
    p.add_argument("seed",type=int)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import get_peft_model,LoraConfig
    from minigpt_lab import device_for
    env={}
    device_for("h100",env)
    torch.manual_seed(args.seed)
    path=WEIGHTS/"Qwen3-1.7B"
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,use_safetensors=True,
        torch_dtype=torch.bfloat16 if args.mode=="bf16_lora" else torch.float32,attn_implementation="sdpa").cuda()
    if model.config.hidden_size!=2048:
        raise ValueError("Expected Qwen3-1.7B")
    if args.mode!="full":
        model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,
             target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
    params=[x for x in model.parameters() if x.requires_grad]
    assert all(x.dtype==torch.float32 for x in params)
    optimizer=torch.optim.AdamW(params,lr=1e-5,foreach=False)
    steps,warmup=(2,1) if args.check else (100,5)
    cfg=dict(mode=args.mode,seed=args.seed,steps=steps,warmup=warmup,batch=1,context=1024,amp="bf16",**env)
    name=args.mode+"_"+str(args.seed)+("_check" if args.check else "")
    out=folder(4,name,cfg)
    source=directory(1)/"data/corpus/train.jsonl"
    ids=[]
    with source.open(encoding="utf8") as f:
        for line in f:
            ids.extend(tok.encode(json.loads(line)["text"],add_special_tokens=False))
            if len(ids)>=(warmup+steps)*1024:
                break
    x=torch.tensor(ids[:(warmup+steps)*1024],device="cuda").view(warmup+steps,1,1024)
    model.train()
    times=[]
    start=time.monotonic()
    with (out/"trace.jsonl").open("w",encoding="utf8") as f:
        for i,batch in enumerate(x):
            torch.cuda.synchronize()
            if i==warmup:
                torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=model(input_ids=batch,labels=batch,use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            duration=(time.perf_counter()-t)*1000
            if i>=warmup:
                times.append(duration)
            write(f,step=i,ms=duration,loss=loss.item())
    def size(items):
        return sum(v.numel()*v.element_size() for v in items)/2**20
    states=[v for entry in optimizer.state.values() for k,v in entry.items() if k!="step"]
    result=dict(mode=args.mode,seed=args.seed,params=sum(x.numel() for x in model.parameters()),
                trainable=sum(x.numel() for x in params),weights_mib=size(model.parameters()),
                gradients_mib=size(x.grad for x in params if x.grad is not None),adam_mib=size(states),
                peak_mib=torch.cuda.max_memory_allocated()/2**20,step_ms=median(times))
    assert abs(result["adam_mib"]-result["trainable"]*8/2**20)<.001
    finish(out,result,start)


if __name__=="__main__":
    main()
