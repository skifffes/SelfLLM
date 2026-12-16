"""W01. Fixed bilingual character windows with interleaving, no use of test data."""
import csv
import json
import random
import re

from atlas import ROOT,directory,load


def run():
    lab=directory(1)
    model=load(lab/"src/core_bpe.py").ToyBPE.load(lab/"outputs/toy_bpe_2000.json")
    with (lab/"data/fixtures/manifest.csv").open(encoding="utf-8-sig") as f:
        exclude={r["doc_id"] for r in csv.DictReader(f)}
    rng=random.Random(1337)
    items=[json.loads(l) for l in (lab/"data/corpus/train.jsonl").read_text(encoding="utf8").splitlines()]
    en,zh=[rng.sample(sorted({x["text"][:256] for x in items if x["lang"]==lang and
                            x["doc_id"] not in exclude and len(x["text"])>=256}),100) for lang in ["en","zh"]]
    rows=[]
    for group,corpus in [("en",en),("zh",zh),("joined",[a+b for a,b in zip(en,zh)]),
                         ("interleaved",["".join(a[i:i+32]+b[i:i+32] for i in range(0,256,32))
                                         for a,b in zip(en,zh)])]:
        ids=[model.encode(s) for s in corpus]
        restored=sum(model.decode(t)==s for t,s in zip(ids,corpus))
        chars=sum(map(len,corpus))
        count=sum(map(len,ids))
        units=sum(len(re.findall(r"[a-zA-Z]+|[0-9]+|[\u4e00-\u9fff]",s)) for s in corpus)
        rows.append(dict(group=group,n=len(corpus),chars=chars,units=units,tokens=count,
                         per_char=count/chars,per_unit=count/units,restored=restored))
    dest=ROOT/"reports/stage02"
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/"tokenization.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    run()
