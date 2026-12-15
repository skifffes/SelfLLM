import json
import re
import time
from atlas import ROOT, directory, dump, load


def run(core, cfg, out, env, deadline):
    search = load(directory(9) / "src/core_reference.py").retrieve
    valid = load(directory(13) / "src/core_reference.py").valid
    page = next(ROOT.glob("LLM_Atlas*.html")).read_text(encoding="utf8")
    papers = json.loads(re.search(r'<script id="atlas-data".*?>(.*?)</script>', page, re.S)[1])["papers"]
    # P061-P090 supply dev queries. No final-test questions or labels are generated.
    collection = papers[:90]
    docs = [re.findall(r"[a-z0-9]+", p["title"].lower()) for p in collection]
    rows = []
    for version, limit in enumerate(cfg["query_limits"]):
        trace = []
        for i in range(60, 60 + cfg["dev"]):
            query = docs[i][::-1][:limit]
            t0 = time.perf_counter()
            candidates = search(query, docs, 1)
            key = collection[candidates[0]]["id"] if candidates else ""
            ok = valid("lookup", {"key": key})
            elapsed = (time.perf_counter() - t0) * 1000
            trace.append(dict(query=query, result=key, valid=ok, latency_ms=elapsed,
                              correct=ok and key == collection[i]["id"], gold=collection[i]["id"]))
        dump(out / f"v{version}.json", trace)
        rows.append(dict(id=version, limit=limit, correct=sum(t["correct"] for t in trace),
                         cost=sum(len(t["query"]) for t in trace),
                         violations=sum(not t["valid"] for t in trace)))
    winner = core.select(rows, cfg["budget"])
    for row in rows:
        row["decision"] = ("selected" if row["id"] == winner else "invalid" if row["violations"]
                           else "over_budget" if row["cost"] > cfg["budget"] else "lower_rank")
    active = out / "sandbox_version.json"
    dump(active, rows[0])
    previous = json.loads(active.read_text(encoding="utf8"))
    if winner is not None:
        dump(active, rows[winner])
    dump(active, previous)
    assert json.loads(active.read_text(encoding="utf8")) == rows[0]
    return dict(dev=cfg["dev"], candidates=rows, winner=winner, rollback_to=0, final_tests_run=0)
