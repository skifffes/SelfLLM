"""Run each student/reference test in an isolated process to avoid core import collisions."""
import argparse
import json
import subprocess
import sys
from atlas import ROOT, directory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Run CPU reference experiments too")
    args = parser.parse_args()
    for week in range(3, 17):
        folder = directory(week)
        print(f"W{week:02}", flush=True)
        subprocess.run([sys.executable, str(folder / f"tests/test_w{week:02}_core.py"), "-v"], check=True)
        config = json.loads((folder / "config.json").read_text(encoding="utf8"))
        if args.offline and "offline" in config["profiles"]:
            subprocess.run([sys.executable, str(ROOT / "atlas.py"), str(week),
                            "--reference", "--profile", "offline"], check=True)


if __name__ == "__main__":
    main()
