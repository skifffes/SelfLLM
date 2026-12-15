import csv
import math
import random


def run(core, cfg, out, env, deadline):
    rng = random.Random(cfg["seed"])

    def dataset(axis, n):
        xs = [(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(n)]
        return [(x, int(x[axis] > 0)) for x in xs]

    a, b = dataset(0, cfg["train"]), dataset(1, cfg["train"])
    ta, tb = dataset(0, cfg["test"]), dataset(1, cfg["test"])

    def dot(x):
        return w[0] * x[0] + w[1] * x[1]

    def accuracy(rows):
        return sum((dot(x) > 0) == y for x, y in rows) / len(rows)

    def train(batch):
        delta = [0., 0.]
        for x, y in batch:
            error = y - 1 / (1 + math.exp(-dot(x)))
            for j in range(2):
                delta[j] += error * x[j]
        for j in range(2):
            w[j] += cfg["lr"] * delta[j] / len(batch)

    w = [0., 0.]
    for _ in range(cfg["steps"]):
        train(rng.sample(a, cfg["batch"]))
    before, initial = accuracy(ta), w.copy()
    summary = {}
    with (out / "forgetting.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["replay", "step", "a", "b"])
        for k in [0, cfg["replay"]]:
            w = initial.copy()
            b_rng = random.Random(cfg["seed"] + 1)
            old_rng = random.Random(cfg["seed"] + 2)
            writer.writerow([k, 0, before, accuracy(tb)])
            for step in range(1, cfg["steps"] + 1):
                fresh = b_rng.sample(b, cfg["batch"])
                train(fresh[:cfg["batch"] - k] + core.replay(a, k, old_rng))
                if step % 10 == 0:
                    writer.writerow([k, step, accuracy(ta), accuracy(tb)])
            summary[str(k)] = dict(a_before=before, a_after=accuracy(ta),
                                   forgetting=before - accuracy(ta), b_after=accuracy(tb))
    return summary
