import random


def run(core, cfg, out, env, deadline):
    rng = random.Random(cfg["seed"])
    n = cfg["images"]
    labels = [[float(i == j) for j in range(n)] for i in range(n)]
    correct = raw = 0
    for i, vec in enumerate(labels):
        query = [v + rng.uniform(0, .3) for v in vec]
        candidates = [[v * (j + 1) for v in col] for j, col in enumerate(labels)]
        top = max(range(n), key=lambda j: sum(x*y for x, y in zip(query, candidates[j])))
        raw += top == i
        correct += core.match(query, candidates) == i
    return {"synthetic_cosine_hits": correct, "dot_hits": raw, "n": n}
