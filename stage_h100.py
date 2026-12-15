"""Serial H100 stage. Preview first. Run in a fresh checkout with a single visible GPU."""
import argparse
import datetime as dt
import os
import subprocess
import sys
import time

from atlas import ROOT, dump


def jobs():
    for week in (3, 4, 8):
        yield week, "smoke", None, 10
        for seed in (1337, 2026, 3407):
            yield week, "h100", seed, 120 if week == 3 else 20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        for week, profile, seed, minutes in jobs():
            print(f"W{week:02} {profile} seed={seed} <= {minutes} minutes")
        return
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or "," in os.environ["CUDA_VISIBLE_DEVICES"]:
        sys.exit("Set CUDA_VISIBLE_DEVICES to a single free H100")
    start = time.time()
    deadline = time.monotonic() + 270 * 60
    logs = ROOT / "stage_logs"
    logs.mkdir(exist_ok=False)
    subprocess.run([sys.executable, "-c",
                    "from minigpt_lab import device_for; device_for('h100', {})"],
                   cwd=ROOT, timeout=90, check=True)
    for week, profile, seed, minutes in jobs():
        name = f"w{week:02}_{profile}_{seed or 'check'}"
        command = [sys.executable, "-u", "atlas.py", str(week), "--reference", "--profile", profile]
        if seed is not None:
            command.extend(["--seed", str(seed)])
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            sys.exit("Stage limit reached")
        print(dt.datetime.now(dt.timezone.utc).isoformat(), name, flush=True)
        dump(logs / "status.json", dict(start=start, running=name, budget_min=270))
        with (logs / (name + ".log")).open("x", encoding="utf8") as f:
            subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                           timeout=min(remaining, minutes * 60), check=True)
    dump(logs / "status.json", dict(start=start, end=time.time(), running=None))
    print("Stage complete", flush=True)


if __name__ == "__main__":
    main()
