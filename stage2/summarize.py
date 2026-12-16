"""Build the public tables from finished, non-smoke runs. Excludes model text and paths."""
from collections import defaultdict
import csv
import json
import math
from statistics import median
from atlas import ROOT, directory
from .batching import simulate, workload

DEST = ROOT/"reports/stage02"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(name, rows):
    if not rows:
        return
    with (DEST/(name+".csv")).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            assert set(row)==set(rows[0])
            writer.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in row.items()})


def runs(week):
    for path in sorted((directory(week)/"outputs/stage02").glob("*/metrics.json")):
        if "check" not in path.parent.name:
            yield path.parent, read(path)


def subset(rows, *keys):
    found = defaultdict(list)
    for row in rows:
        found[tuple(row[k] for k in keys)].append(row)
    for group, items in sorted(found.items()):
        yield dict(zip(keys,group)), items


def totals(rows, *keys):
    return {key:sum(x[key] or 0 for x in rows) for key in keys}


def pretraining():
    refs = {}
    for name in ("h100","h100_extended"):
        with (directory(3)/f"reports/{name}.csv").open(encoding="utf-8-sig") as f:
            for item in csv.DictReader(f):
                if item.get("case","mixture")=="mixture":
                    refs[int(item["seed"]),item["tag"]] = float(item["val_loss"])
    trajectories, comparisons, probes, attention = [], [], [], []
    for path, r in runs(3):
        with (path/"curve.csv").open() as f:
            curve = list(csv.DictReader(f))
        assert [int(x["step"]) for x in curve]==list(range(200,12001,200))
        losses = {int(x["step"]):(float(x["val_a"])+float(x["val_b"]))/2 for x in curve}
        assert abs(losses[12000]-r["val_loss"])<1e-5
        if "probes" in r:
            for row in r["probes"]:
                probes.append(dict(seed=r["seed"], mode=r["mode"], parameters=r["parameters"],
                                   all_ce=losses[row["step"]], **row))
            continue
        mode = path.name.split("_")[0]
        extra_percent=int(mode[5:]) if mode.startswith("extra") else 0
        meta = dict(mode=mode,seed=r["seed"],ratio=r["ratio"],extra_percent=extra_percent,
                    width=r["width"],parameters=r["parameters"])
        for x in curve:
            trajectories.append(dict(**meta,step=int(x["step"]),train_loss=float(x["train_loss"]),
                            val_a=float(x["val_a"]),val_b=float(x["val_b"]),val_loss=losses[int(x["step"])]))
        best = min(losses,key=losses.get)
        comparisons.append(dict(**meta,stage1=refs[r["seed"],r["tag"]] if mode=="curve" else None,at_1200=losses[1200],
                    best_step=best,best_loss=losses[best],at_12000=losses[12000],tokens=r["train_tokens"],
                    flops=r["estimated_flops"],step_ms=r["step_ms"],peak_mib=r["peak_mib"]))
        for att in sorted(path.glob("attn_*.json")):
            data = read(att)
            for layer in data["layers"]:
                for idx, matrix in enumerate(layer["heads"]):
                    entropy = []
                    for i, row in enumerate(matrix):
                        assert max(row[i+1:],default=0)==0 and abs(sum(row)-1)<1e-5
                        entropy.append(-sum(p*math.log2(p) for p in row if p>0))
                    attention.append(dict(step=data["step"],layer=layer["layer"],head=idx,
                                       mean_bits=sum(entropy)/len(entropy),final_bits=entropy[-1]))
    save("attention",attention)
    save("curves",trajectories)
    save("scaling",comparisons)
    save("causality",probes)


def language():
    profiles, repairs, search, rewards, static, revisions = [], [], [], [], [], []
    for _, r in runs(4):
        profiles.append(r["result"])
    paired = []
    for path,r in runs(5):
        if path.name.startswith("order_"):
            paired.extend(r["result"])
            continue
        seed = read(path/"config.json")["seed"]
        for x in r["result"]:
            label=x["method"]
            templates = 4 if path.name.startswith("mixed_") and not label.startswith("single_") else 1
            if label=="corrupt":
                templates = 0
                if path.name.startswith("mixed_") and x["split"]!="fresh":
                    continue
            repairs.append(dict(seed=seed,templates=templates,**dict(x,method=label.removeprefix("single_"))))
    save("order",paired)
    for path,r in runs(6):
        seed = read(path/"config.json")["seed"]
        for group,items in subset(r["result"],"suite","level"):
            search.append(dict(seed=seed,demo=path.name.startswith("demo_"),**group,n=len(items),**totals(items,"direct","tree","checked",
                     "accepted","passed_root","direct_tokens","tree_tokens","direct_seconds","tree_seconds")))
    for path,r in runs(7):
        cfg = read(path/"config.json")
        info = r["result"]
        with (path/"trace.jsonl").open(encoding="utf8") as f:
            trace = list(map(json.loads,f))
        training = [x for x in trace if x["phase"]=="train"]
        assert len(training)==info["groups"]
        for phase in ("before","after"):
            copied = sum(x["output"].strip()=="73,68" for x in trace if x["phase"]==phase)
            rewards.append(dict(seed=cfg["seed"],warm=cfg.get("warm_start",False),method=cfg["method"],phase=phase,n=info["n"],
                    **info[phase],copied_demo=copied,groups=info["groups"],updates=info["updates"],
                    train_tokens=sum(x["tokens"] for x in training)))
    for _,r in runs(8):
        static.extend(r["result"])
    for path,r in runs(15):
        seed = read(path/"config.json")["seed"]
        revisions.extend(dict(seed=seed, **x) for x in r["result"])
    for name,rows in [("profile",profiles),("repair",repairs),("search",search),
                      ("rewards",rewards),("batches",static),("revisions",revisions)]:
        save(name,rows)


def simulation():
    queue = []
    for slots in (1,4,8,16):
        for continuous in (False,True):
            elapsed,results = simulate(workload(),slots,continuous)
            first, end = zip(*results)
            queue.append(dict(slots=slots,continuous=continuous,requests=len(end),elapsed_ms=elapsed,
                requests_s=len(end)*1000/elapsed,median_prefill_end_ms=median(first),median_ms=median(end),
                p95_ms=sorted(end)[math.ceil(len(end)*.95)-1]))
    save("queue_simulated",queue)


def applications():
    for week, name, keys, metrics in [
        (9,"routing",("method","supplied"),("correct","decision_ok","invalid","lookup","generated","seconds")),
        (10,"memory",("method",),("correct","invalid","stale","generated","seconds")),
        (13,"sandbox",("mode",),("success","steps","duplicates","calls","generated","seconds")),
        (14,"policy",("method","mixed"),("correct","wrong_label","rejected","generated","seconds"))]:
        table = []
        for path,r in runs(week):
            for group,items in subset(r["result"],*keys):
                table.append(dict(**group,n=len(items),**totals(items,*metrics)))
        save(name,table)


def media():
    for path, r in runs(11):
        rows = r["result"]
        if path.name=="projections":
            save("clip",[{k:v for k,v in row.items() if k!="top20"} for row in rows])
        if path.name=="audio":
            save("audio",[{k:x[k] for k in ("split","id","seconds","word_errors","words","edits","chars","ms","peak_mib")} for x in rows])
        if path.name=="vqa":
            save("vqa",[dict(**group,n=len(items),**totals(items,"correct","normalized","tokens"),
                    median_ms=median(x["ms"] for x in items),peak_mib=max(x["peak_mib"] for x in items))
                    for group,items in subset(rows,"mode","gold")])
    for path, r in runs(12):
        table = []
        for row in r["result"]:
            record = {k:row[k] for k in ("sequence","mode","n","hits","batch36_ms","peak_mib")}
            for k in ("files","goals","indices","observed"):
                record[k]="|".join(map(str,row[k]))
            table.append(dict(**record,complete=int(row["next"] is None),
                              false_reverse=int(row["reverse"] is None)))
        save("temporal",table)


if __name__=="__main__":
    DEST.mkdir(exist_ok=True,parents=True)
    pretraining()
    language()
    simulation()
    applications()
    media()
