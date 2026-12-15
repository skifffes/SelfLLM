"""Preview by default. Run from this checkout inside your personal server folder."""
import argparse
import os
import subprocess
import sys
import time

from atlas import ROOT, directory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    jobs = [(3, "smoke", 10), (3, "4090", 120), (4, "smoke", 10), (4, "4090", 120),
            (8, "smoke", 5), (8, "4090", 5)]
    if not args.execute:
        for week, profile, minutes in jobs:
            print(f"W{week:02} {profile} <= {minutes} min")
        print("Total wall clock <= 270 min. No booking or execution in preview.")
        return
    if not (directory(1) / "data/corpus/train.jsonl").is_file():
        sys.exit("W01 corpus missing")
    if not (directory(1) / "data/fixtures/manifest.csv").is_file():
        sys.exit("W01 fixture manifest missing")
    # Exit the probe process before starting the first child. A persistent
    # parent CUDA context would look like another job to our busy-GPU guard.
    subprocess.run([sys.executable, "-c",
                    "from minigpt_lab import device_for; device_for('4090', {})"],
                   cwd=ROOT, check=True, timeout=60)
    stop = time.monotonic() + 270 * 60
    for week, profile, minutes in jobs:
        remaining = stop - time.monotonic()
        if remaining <= 0:
            sys.exit("Stage time budget reached")
        log = directory(week) / "outputs" / f"stage_{profile}.log"
        log.parent.mkdir(exist_ok=True)
        print(f"W{week:02} {profile} -> {log.relative_to(ROOT)}", flush=True)
        with log.open("a", encoding="utf8") as f:
            subprocess.run([sys.executable, "-u", str(ROOT / "atlas.py"), str(week),
                            "--reference", "--profile", profile], cwd=ROOT, stdout=f,
                           stderr=subprocess.STDOUT, check=True, timeout=min(minutes*60, remaining),
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"})


if __name__ == "__main__":
    main()
