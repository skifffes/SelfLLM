"""W16 single-use evaluation. Freeze a dev-only choice before opening the held-out range."""
import argparse
import hashlib
import json
import re
import time
from statistics import median

from atlas import ROOT, directory, dump, load

LAB=directory(16)
REPORT=LAB/"reports"
LOCK=REPORT/"stage02_lock.json"
SCORE=REPORT/"stage02_final.json"
PRIVATE=LAB/"outputs/stage02/locked"
CONFIG=json.loads((LAB/"config.json").read_text(encoding="utf8"))
CORE=LAB/"src/core_reference.py"
SEARCH=directory(9)/"src/core_reference.py"
VALID=directory(13)/"src/core_reference.py"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint():
    return {f.name if f==CORE else f.relative_to(ROOT).as_posix():digest(f.read_text(encoding="utf8").encode())
            for f in (CORE,SEARCH,VALID,LAB/"config.json",ROOT/"stage2/final_eval.py")}


def collection(n):
    raw=next(ROOT.glob("LLM_Atlas*.html")).read_text(encoding="utf8")
    records=json.loads(re.search(r'<script id="atlas-data".*?>(.*?)</script>',raw,re.S)[1])["papers"][:n]
    assert len(records)==n and all(r["id"]==f"P{i+1:03}" for i,r in enumerate(records))
    return [re.findall(r"[a-z0-9]+",r["title"].lower()) for r in records]


def score(docs,indices,limit):
    search=load(SEARCH).retrieve
    valid=load(VALID).valid
    rows=[]
    for i in indices:
        query=docs[i][::-1][:limit]
        start=time.perf_counter()
        hits=search(query,docs,1)
        key=f"P{hits[0]+1:03}" if hits else ""
        authorized=bool(hits and 0<=hits[0]<len(docs) and valid("lookup",{"key":key}))
        latency=(time.perf_counter()-start)*1000
        rows.append(dict(index=i+1,words=len(query),returned=key if authorized else "",
                         refused=not authorized,correct=authorized and hits[0]==i,ms=latency))
    return rows


def freeze():
    if LOCK.exists() or SCORE.exists():
        raise RuntimeError("Selection is already locked")
    docs=collection(90)
    opt=CONFIG["profiles"]["offline"]
    scores=[]
    for i,k in enumerate(opt["query_limits"]):
        rows=score(docs,range(60,90),k)
        scores.append(dict(id=i,limit=k,correct=sum(r["correct"] for r in rows),
                           cost=sum(r["words"] for r in rows),violations=sum(r["refused"] for r in rows)))
    winner=load(CORE).select(scores,opt["budget"])
    previous=json.loads((REPORT/"offline_20261215.json").read_text(encoding="utf8"))["result"]
    assert winner==previous["winner"] and all(
        all(old[key]==value for key,value in new.items()) for old,new in zip(previous["candidates"],scores))
    decision=dict(protocol=1,dev="P061-P090",dev_index=90,held_out="P091-P120",final_index=120,
                  final_attempts=1,budget=opt["budget"],candidates=scores,winner=winner,files=fingerprint(),
                  dev_sha256=digest(json.dumps(docs).encode()))
    dump(LOCK,decision)
    print("Locked dev winner",winner)


def final():
    if SCORE.exists():
        raise RuntimeError("Held-out evaluation complete. Read the published result.")
    lock=json.loads(LOCK.read_text(encoding="utf8"))
    if fingerprint()!=lock["files"] or digest(json.dumps(collection(90)).encode())!=lock["dev_sha256"]:
        raise RuntimeError("Frozen code, protocol or dev data changed")
    chosen=lock["candidates"][lock["winner"]]
    assert chosen["cost"]<=lock["budget"] and not chosen["violations"]
    PRIVATE.mkdir(parents=True,exist_ok=True)
    with (PRIVATE/"used").open("x") as marker:
        marker.write(digest(LOCK.read_text(encoding="utf8").encode()))
    state=PRIVATE/"sandbox.json"
    dump(state,dict(active=0))
    try:
        dump(state,dict(active=chosen["id"]))
        docs=collection(lock["final_index"])
        rows=score(docs,range(90,120),chosen["limit"])
        dump(PRIVATE/"trace.json",rows)
    finally:
        dump(state,dict(active=0))
    times=sorted(r["ms"] for r in rows)
    result=dict(version=chosen["id"],n=len(rows),correct=sum(r["correct"] for r in rows),
                refused=sum(r["refused"] for r in rows),words=sum(r["words"] for r in rows),
                p50_ms=median(times),p95_ms=times[28],budget=lock["budget"],attempts=1,
                restored=json.loads(state.read_text())["active"],lock_sha256=digest(LOCK.read_text(encoding="utf8").encode()),
                trace_sha256=digest((PRIVATE/"trace.json").read_bytes()))
    dump(SCORE,result)
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["freeze","final","show"],default="show",nargs="?")
    a=p.parse_args()
    if a.action=="freeze":
        freeze()
    elif a.action=="final":
        final()
    else:
        print((SCORE if SCORE.exists() else LOCK).read_text(encoding="utf8"))
