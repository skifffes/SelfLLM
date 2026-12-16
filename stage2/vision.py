"""W11/12. Public speech, raw CLIP projections, temporal composition and optional VQA."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import random
import time

from atlas import directory, load
from media_h100 import indices, speech, read_records, clip_backend, normalize, edits
from .common import WEIGHTS, folder, write, finish
from .materials import videos


def audio():
    root=directory(11)/"data/public"
    items=json.loads((root/"speech.json").read_text(encoding="utf8"))
    assert len(items)==20 and len({r["id"] for r in items})==20
    for row in items:
        row["path"]=root/row["file"]
        assert row["path"].resolve().is_relative_to(root.resolve())
    output=speech(WEIGHTS/"whisper-tiny",items)["clips"]
    rows=[]
    for row,r in zip(items,output):
        ref=row["text"].lower().split()
        pred=r["text"].lower().split()
        words=[normalize(w) for w in pred if normalize(w)]
        rows.append(dict(split=row["split"],id=row["id"],seconds=row["seconds"],
                         word_errors=edits([normalize(w) for w in ref],words),words=len(ref),
                         **{k:v for k,v in r.items() if k!="text"}))
    return rows


def sequences():
    pools=defaultdict(list)
    for row in videos():
        pools[row["group"]].append(row)
    rng=random.Random(1337)
    assert len(pools)==5 and all(len(v)==6 for v in pools.values())
    for triple in itertools.combinations(sorted(pools),3):
        order=list(triple)
        rng.shuffle(order)
        yield [pools[group].pop() for group in order]


LABELS={"cats":"a cat","wind turbines":"a wind turbine","waterfalls":"a waterfall",
        "horses":"a horse","steam locomotives":"a steam locomotive"}


def fetch_frames(row):
    import cv2
    from PIL import Image
    path=directory(12)/"data/public"/row["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row["sha256"]
    # Optional lossless cache for AV1 inputs on hosts without an AV1 decoder.
    cache=path.with_suffix(".npz")
    if cache.is_file():
        import numpy as np
        with np.load(cache,allow_pickle=False) as raw:
            assert str(raw["sha256"])==row["sha256"] and float(raw["start"])==row["start"]
            assert len(raw["frames"])==12
            for frame in raw["frames"]:
                yield Image.fromarray(frame)
        return
    cap=cv2.VideoCapture(str(path))
    fps=cap.get(cv2.CAP_PROP_FPS)
    try:
        if not cap.isOpened() or fps<=0:
            raise ValueError(row["file"])
        cap.set(cv2.CAP_PROP_POS_MSEC,1000*row["start"])
        # Read sequentially. Use 2 fps as the shared base timeline for every policy.
        index=0
        for k in range(12):
            needed=round(fps*k/2)
            while index<needed:
                if not cap.grab():
                    raise ValueError(row["file"])
                index+=1
            ok,frame=cap.read()
            if not ok:
                raise ValueError(row["file"])
            index+=1
            yield Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def temporal():
    from media_h100 import clip_backend
    classify=clip_backend(WEIGHTS/"clip-vit-base-patch32")
    next_event=load(directory(12)/"src/core_reference.py").next_event
    choices=sorted(LABELS)
    labels=["a video of "+LABELS[k] for k in choices]
    results=[]
    for i,clips in enumerate(sequences()):
        goals=[c["group"] for c in clips]
        frames=[im for video in clips for im in fetch_frames(video)]
        assert len(frames)==36
        # Precompute each sampled frame exactly once, reuse the class scores.
        scores,ms,peak=classify(frames,labels)
        pred=[choices[max(range(len(s)),key=s.__getitem__)] for s in scores]
        for fps,k in [(1,0),(2,0),(0,4),(0,8),(0,16)]:
            selected=indices(36,2,fps,k)
            gold=[goals[j//12] for j in selected]
            obs=[pred[j] for j in selected]
            results.append(dict(sequence=i,files=[r["file"] for r in clips],goals=goals,
                 mode=f"{fps}fps" if fps else f"{k}frames",indices=selected,
                 gold=gold,observed=obs,hits=sum(a==b for a,b in zip(gold,obs)),
                 n=len(obs),next=next_event(obs,goals),reverse=next_event(obs[::-1],goals),
                 batch36_ms=ms,peak_mib=peak))
        print(i,goals,flush=True)
    return results


def projections():
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    path=WEIGHTS/"clip-vit-base-patch32"
    model=CLIPModel.from_pretrained(path,local_files_only=True,use_safetensors=True).eval().cuda()
    processor=CLIPProcessor.from_pretrained(path,local_files_only=True,use_fast=False)
    records=read_records("image",100)
    labels=sorted({x["label"] for x in records})
    with torch.inference_mode():
        text=processor(text=[f"a photo of a {x}." for x in labels],padding=True,return_tensors="pt").to("cuda")
        q=model.get_text_features(**text).float()
        feats=[]
        for i in range(0,100,10):
            images=[]
            for rec in records[i:i+10]:
                with Image.open(rec["path"]) as im:
                    images.append(im.convert("RGB"))
            x=processor(images=images,return_tensors="pt").to("cuda")
            feats.append(model.get_image_features(**x).float())
        z=torch.cat(feats)
        F=torch.nn.functional
        results=[]
        for name,s in [("dot",q@z.T),("cosine",F.normalize(q)@F.normalize(z).T)]:
            for j,label in enumerate(labels):
                ranked=s[j].argsort(descending=True).tolist()
                gold=[i for i,r in enumerate(records) if r["label"]==label]
                results.append(dict(method=name,label=label,accuracy=sum(s[:,i].argmax().item()==j for i in gold),
                    hits5=sum(i in gold for i in ranked[:5]),hits20=sum(i in gold for i in ranked[:20]),
                    top20=ranked[:20]))
        return results


def vqa():
    import torch
    from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
    from PIL import Image
    path=WEIGHTS/"Qwen2.5-VL-3B-Instruct"
    processor=AutoProcessor.from_pretrained(path,local_files_only=True,use_fast=False)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(path,torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",use_safetensors=True,local_files_only=True).cuda().eval()
    photos=read_records("image",100)
    labels=sorted({x["label"] for x in photos})
    rng=random.Random(830)
    counts=defaultdict(int)
    result=[]
    for i,row in enumerate(photos):
        with Image.open(row["path"]) as im:
            image=im.convert("RGB")
        expected=row["label"]
        counts[expected]+=1
        yes=counts[expected]%2==1
        candidate=expected if yes else rng.choice([x for x in labels if x!=expected])
        tasks=[("classify","Name the main flower. Return only one label from "+", ".join(labels)+".",expected),
               ("binary",f"Is the main flower a {candidate}? Reply only yes or no.","yes" if yes else "no")]
        for mode,prompt,gold in tasks:
            parts=[{"role":"user","content":[{"type":"image"},{"type":"text","text":prompt}]}]
            text=processor.apply_chat_template(parts,tokenize=False,add_generation_prompt=True)
            inputs=processor(text=[text],images=[image],return_tensors="pt").to("cuda")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter()
            with torch.inference_mode():
                ids=model.generate(**inputs,max_new_tokens=32,do_sample=False,
                                   temperature=1.,top_p=1.,top_k=50)[:,inputs.input_ids.size(1):]
            torch.cuda.synchronize()
            duration=time.perf_counter()-t
            answer=processor.batch_decode(ids,skip_special_tokens=True)[0].strip().lower()
            result.append(dict(index=i,mode=mode,candidate=candidate if mode=="binary" else "",gold=gold,
                correct=answer==gold,normalized=normalize(answer)==gold,tokens=ids.size(1),
                ms=duration*1000,peak_mib=torch.cuda.max_memory_allocated()/2**20))
        if (i+1)%10==0:
            print(i+1,flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    tasks={"audio":audio,"temporal":temporal,"projections":projections,"vqa":vqa}
    p.add_argument("task",choices=tasks)
    args=p.parse_args()
    from minigpt_lab import device_for
    env={}
    device_for("h100",env)
    out=folder(12 if args.task=="temporal" else 11,args.task,dict(task=args.task,**env))
    start=time.monotonic()
    finish(out,tasks[args.task](),start)
