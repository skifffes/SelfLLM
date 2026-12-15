"""Serial model-level checks, within the existing stage deadline. No concurrent GPU jobs."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from atlas import ROOT, directory, dump
from continue_h100 import run


def jobs(weights):
    small = str(weights / "Qwen3-0.6B")
    medium = str(weights / "Qwen3-1.7B")
    for week, seeds in [(5, (1337, 2026, 3407)), (6, (2026, 3407))]:
        for seed in seeds:
            yield f"w{week:02}_repeat_{seed}", ["qwen_tasks.py", str(week), "--weights", medium,
                                               "--profile", "h100", "--seed", str(seed)], 60
    for seed in (1337, 2026, 3407):
        command = ["robust_sft.py", "--weights", medium, "--seed", str(seed)]
        if seed == 1337:
            yield "w05_transfer_check", [*command, "--smoke"], 10
        yield f"w05_transfer_{seed}", command, 45
    for seed in (1337, 2026, 3407):
        for objective in ("exact", "format"):
            cmd = ["reward_qwen.py", "--weights", small, "--objective", objective, "--seed", str(seed)]
            label = f"w07_{objective}_{seed}"
            if seed == 1337:
                yield label + "_smoke", [*cmd, "--smoke"], 10
            yield label, cmd, 30
    for name, entry, model in [("w09", "rag_qwen.py", medium), ("w15", "continual_qwen.py", small)]:
        command = [entry, "--weights", model]
        yield name + "_smoke", [*command, "--smoke"], 10
        if name == "w09":
            yield name + "_rag", command, 60
        else:
            for seed in (1337, 2026, 3407):
                yield f"{name}_lora_{seed}", [*command, "--seed", str(seed)], 30
    config = json.loads((directory(8) / "config.json").read_text(encoding="utf8"))
    for length in config["profiles"]["h100"]["lengths"]:
        for backend in ("sdpa", "eager"):
            cmd = ["serve_qwen.py", "--weights", medium, "--backend", backend, "--length", str(length)]
            label = f"w08_{backend}_{length}"
            if length == 256:
                yield label + "_smoke", [*cmd, "--smoke"], 10
            yield label, cmd, 90


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights-root", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if not args.execute:
        for name, _, limit in jobs(args.weights_root):
            print(name, limit)
        return
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or "," in os.environ["CUDA_VISIBLE_DEVICES"]:
        sys.exit("Expose exactly one H100")
    logs = ROOT / "stage_logs"
    stop = json.loads((logs / "status.json").read_text(encoding="utf8"))["start"] + 270 * 60
    while time.time() < stop:
        try:
            if json.loads((logs / "active.json").read_text(encoding="utf8")).get("end"):
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        time.sleep(30)
    else:
        sys.exit("Stage budget reached")
    for name, command, minutes in jobs(args.weights_root):
        run(name, command, stop, minutes)
    dump(logs / "active.json", dict(name=None, stop=stop, end=time.time()))
    print("Model evaluation complete", flush=True)


if __name__ == "__main__":
    main()
