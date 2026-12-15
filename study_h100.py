"""Single-card follow-up experiments. Each invocation runs one reproducible cell."""
import argparse
import json
import time

from atlas import directory, dump, load


def plan(week, seed):
    folder = directory(week)
    config = json.loads((folder / "config.json").read_text(encoding="utf8"))
    base = dict(config["profiles"]["h100"], seed=seed, split_seed=1337, profile="h100")
    if week == 3:
        # Complete the mixture curve. Ratios .25 and .75 already ran in stage_h100.
        yield "mixture", dict(base, ratios=[0., .5, 1.])
        # Match the 25M model's training FLOPs (6*N*D approximation).
        def parameters(shape):
            layers, width, _ = shape
            return (layers * (12 * width + 13) + 512 + base["context"] + 2) * width

        target = parameters(base["shapes"][1]) * base["steps"]
        for shape in base["shapes"][::2]:
            steps = round(target / parameters(shape))
            yield f"flops_{shape[1]}", dict(base, shapes=[shape], steps=steps,
                                             ratios=[.25, .5, .75])
    else:
        # Keep the same number of tokens in each optimizer update.
        for shape in [[8, 512, 8], [12, 768, 12], [16, 1024, 16]]:
            for context in [256, 512, 1024]:
                yield f"width_{shape[1]}_ctx_{context}", dict(
                    base, shape=shape, context=context, batch=16384 // context,
                    warmup=10, steps=150, log_every=5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("week", type=int, choices=[3, 4])
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--case", help="Omit for preview")
    args = p.parse_args()
    cases = dict(plan(args.week, args.seed))
    if not args.case:
        for name, cfg in cases.items():
            print(name, cfg)
        return
    cfg = cases[args.case]
    folder = directory(args.week)
    exp = load(folder / "src/experiment.py")
    core = load(folder / "src/core_reference.py")
    out = folder / "outputs/h100_study" / f"seed_{args.seed}" / args.case
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "config.json", cfg)
    env = {}
    start = time.monotonic()
    result = exp.run(core, cfg, out, env, start + 7200)
    dump(out / "metrics.json", dict(result=result, environment=env, elapsed_s=time.monotonic()-start))


if __name__ == "__main__":
    main()
