import json
import random


def run(core, cfg, out, env, deadline):
    rng = random.Random(cfg["seed"])
    scores = {"direct": 0, "cot": 0, "sc": 0}
    with (out / "replay.jsonl").open("w", encoding="utf8") as f:
        for i in range(cfg["questions"]):
            level = i % 3
            a, b = rng.sample(range(10 ** (level + 1)), 2)
            gold = a + b
            draws = [gold + rng.choice([0, 0, 1, -1]) for _ in range(cfg["k"])]
            pred = dict(direct=gold + rng.choice([0, 1]), cot=draws[0], sc=core.vote(draws))
            for key, answer in pred.items():
                scores[key] += answer == gold
            print(json.dumps(dict(task=[a, b], level=level, gold=gold, draws=draws, pred=pred)), file=f)
    return {"simulated_accuracy": {k: v / cfg["questions"] for k, v in scores.items()}}
