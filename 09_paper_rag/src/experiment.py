import json
import math
import re
from collections import Counter
from pathlib import Path
from atlas import ROOT, dump


def terms(text):
    tokens = re.findall(r"[a-z0-9]+|[一-龥]+", text.lower())
    return [s for word in tokens for s in
            ([word] if word.isascii() or len(word) == 1 else
             [word[i:i + 2] for i in range(len(word) - 1)])]


def cosine(query, doc):
    x, y = Counter(query), Counter(doc)
    norm = math.hypot(*x.values()) * math.hypot(*y.values())
    return sum(x[t] * y[t] for t in x) / norm if norm else 0


def run(core, cfg, out, env, deadline):
    html = next(ROOT.glob("LLM_Atlas*.html")).read_text(encoding="utf8")
    data = json.loads(re.search(r'<script id="atlas-data".*?>(.*?)</script>', html, re.S)[1])
    papers = data["papers"][:cfg["documents"]]
    docs = [terms(p["title"] + " " + p["why"]) for p in papers]
    questions = (Path(__file__).parents[1] / "questions.txt").read_text(encoding="utf8").splitlines()
    k = cfg["k"]
    rows = []
    for i, question in enumerate(questions[:cfg["questions"]]):
        assert papers[i]["id"] == f"P{i+1:03}"
        query = terms(question)
        lexical = core.retrieve(query, docs, len(docs))
        scores = [cosine(query, doc) for doc in docs]
        vector = [j for j in sorted(range(len(docs)), key=lambda j: -scores[j]) if scores[j] > 0]
        rrf = Counter()
        for ranking in [lexical, vector]:
            for rank, j in enumerate(ranking, 1):
                rrf[j] += 1 / (60 + rank)
        for mode, ranking in (("bm25", lexical), ("term_cosine", vector),
                              ("rrf", [j for j, _ in rrf.most_common()])):
            hits = [papers[j]["id"] for j in ranking[:k]]
            pred = papers[ranking[0]]["year"] if hits else None
            rows.append(dict(query=question, mode=mode, gold=papers[i]["id"], hits=hits,
                             year=pred, expected_year=papers[i]["year"]))
    dump(out / "evidence.json", rows)
    result = {}
    for method in ["bm25", "term_cosine", "rrf"]:
        subset = [r for r in rows if r["mode"] == method]
        result[method] = dict(recall_at_k=sum(r["gold"] in r["hits"] for r in subset) / len(subset),
                              year_accuracy=sum(r["year"] == r["expected_year"] for r in subset) / len(subset),
                              citation_accuracy=sum(r["hits"][:1] == [r["gold"]] for r in subset) / len(subset))
    return result
