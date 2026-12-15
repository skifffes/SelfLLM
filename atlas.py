"""Run one Atlas lab from any working directory. No downloads or remote calls."""
import argparse
import importlib.util
import json
from pathlib import Path
import platform
import random
import sys
import time

ROOT = Path(__file__).resolve().parent


def directory(week):
    path, = ROOT.glob(f"{week:02d}_*")
    return path


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("week", type=int, choices=range(3, 17))
    parser.add_argument("--reference", action="store_true", help="使用标答，默认使用自己的实现")
    parser.add_argument("--profile", choices=["smoke", "offline", "local", "4090", "h100"], default="smoke")
    parser.add_argument("--plan", action="store_true", help="只查看配置，不加载模型")
    parser.add_argument("--seed", type=int, help="Override training seed only")
    args = parser.parse_args()
    folder = directory(args.week)
    config = json.loads((folder / "config.json").read_text(encoding="utf8"))
    if args.plan:
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return
    if args.profile not in config["profiles"]:
        parser.error("此周只提供离线练习，完整实验设计见 --plan 和 README")
    cfg = {**config["profiles"][args.profile], "seed": config["seed"], "profile": args.profile}
    if args.seed is not None:
        cfg["seed"] = args.seed
    random.seed(cfg["seed"])
    variant = "core_reference" if args.reference else "core"
    core = load(folder / "src" / (variant + ".py"))
    lab = load(folder / "src" / "experiment.py")
    out = folder / "outputs" / (args.profile + "_" + variant)
    if args.seed is not None:
        out = out / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    env = {"python": platform.python_version(), "platform": platform.system()}
    start = time.monotonic()
    minutes = 10 if args.profile == "smoke" else 120
    deadline = start + minutes * 60
    dump(out / "config.json", dict(cfg, implementation=variant, budget_minutes=minutes))
    try:
        result = lab.run(core, cfg, out, env, deadline)
    except NotImplementedError as e:
        sys.exit(f"{folder.name}/src/core.py 尚未完成 {e}。可加 --reference 跑标答。")
    elapsed = time.monotonic() - start
    dump(out / "metrics.json", dict(result=result, environment=env, elapsed_s=round(elapsed, 4)))
    print(f"W{args.week:02}  {variant}  {args.profile}  {elapsed:.2f}s  {out.relative_to(ROOT)}")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
