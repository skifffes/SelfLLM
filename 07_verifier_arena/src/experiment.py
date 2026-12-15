import random
from atlas import dump
from prepare_tasks import operands


def run(core, cfg, out, env, deadline):
    rng = random.Random(cfg["seed"])
    hits = {n: 0 for n in cfg["budgets"]}
    fp = fn = 0
    trace = []
    for a, b, _ in operands(cfg["seed"], 7, cfg["held_out"]):
        gold = str(a + b)
        pool = [(gold, True), (str(a + b + 1), False), ("0" + gold, False),
                (gold + ".0", False), ("answer " + gold, False)]
        rng.shuffle(pool)
        flags = []
        for text, label in pool:
            ok = core.verify(a, b, text)
            fp += ok and not label
            fn += not ok and label
            flags.append(ok)
        trace.append(dict(a=a, b=b, candidates=[t for t, _ in pool], accepted=flags))
        for n in hits:
            hits[n] += any(flags[:n])
    dump(out / 'verifier.json', trace)
    return {"synthetic_pass": {k: v / cfg["held_out"] for k, v in hits.items()},
            "false_positives": fp, "false_negatives": fn}
