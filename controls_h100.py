"""Optional W13 model run and matched controls. Never extend the original deadline."""
import argparse
import json
from pathlib import Path
import time

from atlas import ROOT, directory, dump
from continue_h100 import run


def jobs(root):
    medium = ["--weights", str(root / "Qwen3-1.7B")]
    small = ["--weights", str(root / "Qwen3-0.6B")]
    yield "w13_sandbox_smoke", ["sandbox_qwen.py", *medium, "--smoke"], 3
    yield "w13_sandbox", ["sandbox_qwen.py", *medium], 8
    seeds = [1337, 2026, 3407]
    for label, cmd in [("w10_memory", ["memory_qwen.py", *medium]),
                       ("w11_image", ["media_h100.py", "image", "--weights-root", str(root)])]:
        yield label + "_smoke", [*cmd, "--smoke"], 4
        yield label, cmd, 6
    for seed in seeds:
        yield f"w07_match_{seed}", ["reward_qwen.py", *small, "--objective", "format",
                                       "--seed", str(seed), "--match-exact"], 5
    for seed in seeds:
        yield f"w06_demo_{seed}", ["qwen_tasks.py", "6", *medium, "--seed", str(seed), "--example"], 10
    for seed in seeds:
        yield f"w15_sweep_{seed}", ["continual_qwen.py", *small, "--seed", str(seed), "--sweep"], 8

    bge = ["rag_qwen.py", *medium, "--bge", str(root / "bge-small-zh-v1.5")]
    yield "w09_bge_smoke", [*bge, "--smoke"], 4
    yield "w09_bge", bge, 8
    lengths = json.loads((directory(8) / "config.json").read_text(encoding="utf8"))["profiles"]["h100"]["lengths"]
    for length in lengths:
        yield f"w08_paired_{length}", ["serve_qwen.py", *medium, "--length", str(length),
                                        "--backend", "sdpa", "--paired"], 6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-root", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        for name, _, minutes in jobs(args.weights_root):
            print(name, minutes)
        return
    logs = ROOT / "stage_logs"
    status = json.loads((logs / "active.json").read_text(encoding="utf8"))
    if not status.get("end") or not (directory(9) / "outputs/qwen_h100/length/metrics.json").is_file():
        raise RuntimeError("Wait for the preceding diagnostic stage to finish")
    stop = status["stop"]
    for name, command, minutes in jobs(args.weights_root):
        if stop-time.time() < minutes*60:
            print("No time left for a full run of", name)
            break
        run(name, command, stop, minutes)
    dump(logs / "active.json", dict(name=None, end=time.time(), stop=stop))


if __name__ == "__main__":
    main()
