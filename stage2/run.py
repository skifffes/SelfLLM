"""Execute named experiments sequentially under one persistent wall-clock budget."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from atlas import ROOT, dump

SEEDS = (1337, 2026, 3407)
LOG = ROOT / "stage_logs"


def jobs(phase):
    if phase == "scaling":
        for seed in SEEDS:
            for ratio in (50, 25, 75):
                for width in (320, 512, 640):
                    yield f"curve_{seed}_{ratio}_{width}", ["scaling", seed, ratio, width], 9
    else:
        from .schedule import plan
        yield from plan(phase)


def stamp(info):
    tmp = LOG / "current.tmp"
    dump(tmp, dict(time=time.time(), **info))
    tmp.replace(LOG / "current.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--after")
    a = p.parse_args()
    queue = list(jobs(a.phase))
    if not queue:
        p.error("No jobs")
    if not a.execute:
        for name, args, minutes in queue:
            print(name, *args, minutes)
        return
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu or "," in gpu:
        p.error("Expose exactly one idle device")
    LOG.mkdir(exist_ok=True)
    clock = LOG / "budget.json"
    if a.phase == "scaling" and not clock.exists():
        with clock.open("x") as f:
            now = time.time()
            json.dump(dict(start=now, stop=now+270*60, gpu=gpu), f)
    budget = json.loads(clock.read_text())
    if budget["gpu"] != gpu:
        p.error("Keep the same GPU for this stage")
    stop = budget["stop"]
    if a.after:
        while not (LOG / (a.after + ".done")).exists():
            if time.time() >= stop:
                sys.exit("Budget reached")
            time.sleep(10)
    import fcntl
    with (LOG / "single.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, args, minutes in queue:
            done = LOG / (name + ".done")
            if done.exists():
                continue
            left = stop-time.time()
            if left < 45:
                sys.exit("Budget reached")
            start = time.time()
            print(time.strftime("%FT%T%z"), name, flush=True)
            stamp(dict(job=name, phase=a.phase, state="running"))
            try:
                with (LOG / (name + ".log")).open("a") as f:
                    cmd = [sys.executable, "-u", "-m", "stage2." + args[0], *map(str,args[1:])]
                    subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                                   check=True, timeout=min(left, minutes*60))
            except Exception:
                stamp(dict(job=name, phase=a.phase, state="failed"))
                raise
            dump(done, dict(start=start, end=time.time()))
        stamp(dict(job=None, phase=a.phase, state="complete"))
    dump(LOG / (a.phase + ".done"), dict(end=time.time()))


if __name__ == "__main__":
    main()
