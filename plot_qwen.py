"""Regenerate the Qwen figures from published CSV files with matplotlib 3.10."""
import csv
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from atlas import directory

BLUE, GREEN, RED, GOLD = "#2357a6", "#078579", "#c74c32", "#b27b15"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#b0bdce",
                     "text.color": "#172e48", "xtick.color": "#354c66",
                     "ytick.color": "#354c66", "axes.labelcolor": "#354c66",
                     "font.size": 10, "axes.titleweight": "bold", "axes.titlepad": 12})


def read(week, name):
    with (directory(week) / "reports" / f"h100_{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def export(week, name, fig, axes):
    for ax in axes:
        ax.grid(axis="y", color="#e2e8ef")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
    fig.tight_layout(pad=1.6)
    fig.savefig(directory(week) / "reports" / f"h100_{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def forgetting():
    rows = read(15, "forgetting")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, key in zip(axes, ("a", "b")):
        for phase, label, color in [("sequential", "B only", RED), ("replay", "8 of 32 from A", GREEN)]:
            series = []
            for seed in sorted({r["seed"] for r in rows}):
                cases = [r for r in rows if r["seed"] == seed and
                         (r["phase"] == phase or (r["phase"] == "A" and r["step"] == "200"))]
                assert len(cases) == 9
                steps = [0] + [int(r["step"]) for r in cases[1:]]
                series.append([float(r[key]) for r in cases])
            ax.plot(steps, list(map(mean, zip(*series))), "o-", color=color, lw=2.3, ms=4, label=label)
            for line in series:
                ax.plot(steps, line, color=color, lw=.8, alpha=.4)
        ax.set(title=f"Task {key.upper()} accuracy", xlabel="Updates after training A",
               ylim=(-.05, 1.05), xticks=[0, 50, 100, 150, 200])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        if key == "a":
            ax.legend(frameon=False, loc="center right")
    export(15, "forgetting", fig, axes)


def noise():
    baseline, variants = read(5, "sft"), read(5, "noise")
    fig, ax = plt.subplots(figsize=(8.6, 4.1))
    for kind, color, label in [("mismatch", BLUE, "Next record's ID"),
                                ("constant", RED, "Fixed ID 0000")]:
        by_rate = {0: [int(r["correct"]) / int(r["n"]) for r in baseline if r["method"]=="train"]}
        if kind == "mismatch":
            by_rate[10] = [int(r["correct"]) / int(r["n"]) for r in baseline if r["method"]=="noisy"]
        for r in variants:
            if r["kind"] == kind:
                by_rate.setdefault(int(r["percent"]), []).append(float(r["accuracy"]))
        x = sorted(by_rate)
        assert x == [0, 10, 30, 50, 70, 90] and all(len(v)==3 for v in by_rate.values())
        ax.fill_between(x, [min(by_rate[k]) for k in x], [max(by_rate[k]) for k in x],
                        color=color, alpha=.18)
        ax.plot(x, [mean(by_rate[k]) for k in x], "o-", color=color, label=label, lw=2.5)
    ax.set(title="Order ID accuracy after one LoRA epoch", xticks=x, xlabel="Training labels replaced (%)",
           ylim=(-.04, 1.06), ylabel="Exact match")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, loc="lower left")
    export(5, "noise", fig, [ax])


def reasoning():
    rows = [r for r in read(6, "by_level") if r["level"] == "all"]
    labels = ["Direct", "CoT", "SC (3)"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, key, title, color in zip(axes, ["correct", "mean_tokens", "mean_s"],
                                      ["Accuracy", "Mean output tokens", "Mean latency (s)"],
                                      [BLUE, GREEN, RED]):
        ax.set_title(title)
        values = [float(r[key]) for r in rows]
        if key == "correct":
            for i, (col, label, c) in enumerate([("correct", "Strict", color),
                                                   ("diagnostic_correct", "Numeric audit", GOLD)]):
                ax.bar([x + (i-.5)*.38 for x in range(3)],
                       [int(r[col])/int(r["n"]) for r in rows], width=.36, color=c, label=label)
            ax.set_xticks(range(3), labels)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, frameon=False, fontsize=9)
        else:
            bars = ax.bar(labels, values, width=.6, color=color)
            ax.set_ylim(0, max(values)*1.2)
            ax.bar_label(bars, fmt="%.2f", padding=4)
    export(6, "reasoning", fig, axes)


def serving():
    rows = read(8, "serving")
    lengths = sorted({int(r["length"]) for r in rows})
    assert len(rows) == 20 and len(lengths) == 5
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, key, title in zip(axes.flat, ("ttft_ms", "decode_tps", "peak_mib"),
                               ("First token (ms)", "Decode (tokens/s)", "Peak allocated (GiB)")):
        for backend, color in [("sdpa", BLUE), ("eager", RED)]:
            for cache, suffix, style in [("True", "KV", "o-"), ("False", "no KV", "s--")]:
                cases = [r for r in rows if r["backend"] == backend and r["cache"] == cache]
                assert [int(r["length"]) for r in cases] == lengths
                ax.plot(range(5), [float(r[key])/(1024 if key=="peak_mib" else 1) for r in cases],
                        style, color=color, ms=5, label=f"{backend} / {suffix}")
        ax.set(title=title, xticks=range(5), xticklabels=lengths, xlabel="Input tokens")
        ax.set_ylim(bottom=0)
    axes[0, 0].legend(fontsize=8, frameon=False)
    ax = axes[1, 1]
    cols = ["head", "middle", "tail"]
    cases = [r for r in rows if r["backend"]=="sdpa" and r["cache"]=="True"]
    matrix = [[round(float(r[c])*10) for r in cases] for c in cols]
    ax.imshow(matrix, aspect="auto", vmin=0, vmax=12, cmap="Blues")
    for y, row in enumerate(matrix):
        for x, n in enumerate(row):
            ax.text(x, y, f"{n}/10", ha="center", va="center", color="white" if n>=7 else "#172e48")
    ax.set(yticks=range(3), yticklabels=cols, xticks=range(5), xticklabels=lengths,
           xlabel="Input tokens", title="Exact recall (SDPA with KV)")
    export(8, "serving", fig, list(axes.flat)[:3])


if __name__ == "__main__":
    forgetting()
    reasoning()
    noise()
    if (directory(8) / "reports/h100_serving.csv").exists():
        serving()
