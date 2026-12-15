"""Run follow-ups on the same visible GPU within the original 270-minute window."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from atlas import ROOT, dump
from study_h100 import plan


def run(name, command, stop, minutes=120):
    left = stop - time.time()
    if left <= 30:
        sys.exit("Stage budget reached")
    logs = ROOT / "stage_logs"
    print(time.strftime("%FT%T%z"), name, flush=True)
    dump(logs / "active.json", {"name": name, "stop": stop})
    with (logs / (name + ".log")).open("x", encoding="utf8") as stream:
        subprocess.run([sys.executable, "-u", *command], cwd=ROOT, stdout=stream,
                       stderr=subprocess.STDOUT, check=True, timeout=min(left, minutes * 60))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-root", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or "," in os.environ["CUDA_VISIBLE_DEVICES"]:
        sys.exit("Expose one H100")
    first = ROOT / "stage_logs/status.json"
    while True:
        status = json.loads(first.read_text(encoding="utf8"))
        stop = status["start"] + 270 * 60
        if time.time() > stop:
            sys.exit("Stage budget reached")
        if status.get("end"):
            break
        time.sleep(10)
    queued = [7, 5, 6]
    grid = [(week, seed, case) for seed in (1337, 2026, 3407)
            for week in (3, 4) for case, _ in plan(week, seed)]
    while grid or queued:
        if time.time() >= stop:
            sys.exit("Stage budget reached")
        for week in queued.copy():
            path = args.weights_root / ("Qwen3-0.6B" if week == 7 else "Qwen3-1.7B")
            if not (path / "VERIFIED").exists():
                continue
            command = ["qwen_tasks.py", str(week), "--weights", str(path), "--profile", "h100"]
            run(f"w{week:02}_check", command + ["--smoke"], stop, 10)
            run(f"w{week:02}_qwen", command, stop)
            queued.remove(week)
        if grid:
            week, seed, case = grid.pop(0)
            run(f"w{week:02}_{seed}_{case}", ["study_h100.py", str(week), "--seed",
                                            str(seed), "--case", case], stop)
        elif queued:
            print("Waiting for verified weights", queued, flush=True)
            time.sleep(60)
    dump(ROOT / "stage_logs/active.json", dict(name=None, stop=stop, end=time.time()))
    print("Follow-ups complete", flush=True)


if __name__ == "__main__":
    main()
