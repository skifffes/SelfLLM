"""Counterbalance field order for each individual example, keeping the adapter fixed."""
from collections import Counter
import json
import re
import sys
import time

from atlas import directory
from qwen_tasks import generate
from .common import qwen, folder, write, finish
from .extensions import varied
from .preference import example_set


def swap(item, split):
    sep = "，" if split=="shifted" else " / "
    fields,tail = item["prompt"].split("。",1)
    left,right = fields.split(sep)
    return dict(item,prompt=right+sep+left+"。"+tail)


def label(text, item):
    try:
        value = json.loads(text)
    except ValueError:
        return "invalid"
    if value==json.loads(item["answer"]):
        return "correct"
    if any(value=={"id":code} for code in re.findall(r"[0-9]{4}",item["prompt"])):
        return "product"
    return "other"


def main():
    import torch
    from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    seed = int(sys.argv[1])
    base,tok,env = qwen(seed=seed)
    start=time.monotonic()
    out = folder(5,f"order_{seed}",dict(**env,max_gen=64))
    root = out.parent
    fitted = root/f"preference_{seed}"
    mixed = root/f"mixed_{seed}"
    model=PeftModel.from_pretrained(base,str(fitted/"corrupt"),is_trainable=True).eval()
    _,repair,tests=example_set()
    _,tests=varied(repair,tests)
    result=[]
    with (out/"trace.jsonl").open("w",encoding="utf8") as f:
        for templates,method in [(0,"corrupt"),(1,"sft"),(1,"dpo"),(4,"sft"),(4,"dpo")]:
            source = mixed if templates==4 else fitted
            saved = load_file(source/method/"adapter_model.safetensors")
            set_peft_model_state_dict(model,saved)
            assert all(torch.equal(v.cpu(),saved[k]) for k,v in get_peft_model_state_dict(model).items())
            for split in ("shifted","fresh"):
                # Reuse the already measured orientation, generate only its counterpart.
                original = mixed if split=="fresh" else source
                key = "single_"+method if templates==1 and split=="fresh" else method
                with (original/"trace.jsonl").open(encoding="utf8") as log:
                    outputs = {x["index"]:x["text"] for x in map(json.loads,log)
                               if x["phase"]==key and x.get("split")==split}
                assert len(outputs)==len(tests[split])==100
                counts=Counter()
                for i,item in enumerate(tests[split]):
                    rev=swap(item,split)
                    texts,_,_=generate(model,tok,rev["prompt"],64)
                    first=label(outputs[i],item)
                    second=label(texts[0],rev)
                    if not item["prompt"].startswith("订单号"):
                        first,second=second,first
                    counts["order_first"]+=first=="correct"
                    counts["product_first"]+=second=="correct"
                    counts["order_only"]+=first=="correct" and second!="correct"
                    counts["product_only"]+=second=="correct" and first!="correct"
                    counts["both"]+=first==second=="correct"
                    counts["copied_product"]+=int(first=="product")+int(second=="product")
                    write(f,templates=templates,method=method,split=split,index=i,
                          order_first=first,product_first=second)
                row=dict(seed=seed,templates=templates,method=method,split=split,n=100,**counts)
                result.append(row)
                print(row,flush=True)
    finish(out,result,start)


if __name__=="__main__":
    main()
