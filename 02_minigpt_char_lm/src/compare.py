"""Plot val loss from several runs/metrics.csv side by side.

python src/compare.py runs/base runs/no_pos runs/no_mask --out runs/ablation.png
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_metrics(path):
    steps, vals = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("val_loss"):
                steps.append(int(row["step"]))
                vals.append(float(row["val_loss"]))
    return steps, vals


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="runs/ablation.png")
    p.add_argument("--title", default="MiniGPT char-LM ablation")
    args = p.parse_args()

    plt.figure(figsize=(7, 4.2), dpi=130)
    for run in args.runs:
        path = os.path.join(run, "metrics.csv")
        if not os.path.exists(path):
            print(f"skip {run}: no metrics.csv")
            continue
        steps, vals = read_metrics(path)
        plt.plot(steps, vals, marker="o", ms=3, label=os.path.basename(run.rstrip("/")))

    plt.xlabel("step")
    plt.ylabel("val loss (nats/char)")
    plt.title(args.title)
    plt.grid(alpha=0.3)
    plt.legend()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
