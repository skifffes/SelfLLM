"""Optional W06 and W05 diagnostic jobs, after finish_h100.py has exited successfully."""
import argparse
import json
from pathlib import Path
import time

from atlas import ROOT, dump
from continue_h100 import run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights-root", type=Path, required=True)
    p.add_argument("--after-caps", "--noise-only", action="store_true")
    args = p.parse_args()
    logs = ROOT / "stage_logs"
    status = json.loads((logs / "active.json").read_text(encoding="utf8"))
    if not status.get("end") or not (logs / "w08_eager_4096.log").exists():
        raise RuntimeError("Complete the model stage before diagnostics")
    stop = status["stop"]
    path = str(args.weights_root / "Qwen3-1.7B")
    if not args.after_caps:
        cmd = ["sc_budget.py", "--weights", path]
        run("w06_caps_smoke", cmd + ["--smoke"], stop, 10)
        run("w06_caps", cmd, stop, 30)
    cmd = ["rag_context.py", "--weights", path]
    run("w09_length_smoke", cmd + ["--smoke"], stop, 10)
    run("w09_length", cmd, stop, 30)
    for seed in (1337, 2026, 3407):
        if stop - time.time() < 1200:
            print("Insufficient time for another complete seed")
            break
        run(f"w05_noise_{seed}", ["noise_sweep.py", "--weights", path, "--seed", str(seed)], stop, 60)
    dump(logs / "active.json", dict(name=None, end=time.time(), stop=stop))


if __name__ == "__main__":
    main()
