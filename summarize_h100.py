"""Collect only completed single-card metrics, without private paths or weights."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt

from atlas import directory, dump, ROOT


def collect(n):
    folder = directory(n)
    src = folder / "outputs/h100_core_reference"
    batches = []
    envs = []
    for path in sorted(src.glob("seed_*/metrics.json")):
        meta = json.loads(path.read_text(encoding="utf8"))
        assert "H100" in meta["environment"]["device"]
        seed = int(path.parent.name.split("_")[-1])
        envs.append(dict(seed=seed, **meta["environment"]))
        for row in meta["result"]:
            batches.append(dict(seed=seed, **row))
    assert len(batches) == {3: 18, 4: 15, 8: 30}[n]
    dest = folder / "reports"
    dest.mkdir(exist_ok=True)
    dump(dest / "h100_environment.json", envs)
    table(dest / "h100.csv", batches)
    return batches


def table(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def group(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def avg(rows, column):
    return mean(r[column] for r in rows)


def main():
    w3 = group(collect(3), lambda r: r["tag"])
    w4 = group(collect(4), lambda r: r["tag"])
    w8 = group(collect(8), lambda r: (r["length"], r["cached"]))
    curves = []
    for p in sorted(directory(3).glob("outputs/h100_core_reference/seed_*/curve.csv")):
        with p.open(encoding="utf8") as f:
            curves.extend(dict(seed=p.parent.name.split("_")[-1], **r) for r in csv.DictReader(f))
    table(directory(3) / "reports/h100_curves.csv", curves)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#afbdc7", "text.color": "#172e45",
                         "axes.labelcolor": "#294057", "axes.titleweight": "bold"})
    colors = ["#147f78", "#3263ab", "#be592b"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    for i, (tag, rows) in enumerate(w3.items()):
        size = rows[0]["parameters"] / 1e6
        points = group([r for r in curves if r["run"] == tag and r["val_a"]], lambda r: int(r["step"]))
        ax = axes[i % 2]
        y = [[(float(r["val_a"]) + float(r["val_b"])) / 2 for r in items] for items in points.values()]
        ax.errorbar(list(points), list(map(mean, y)), yerr=list(map(stdev, y)), marker="o", capsize=3,
                    color=colors[i // 2], label=f"{size:.1f}M")
    for ax, percent in zip(axes, (25, 75)):
        ax.set(title=f"{percent}% Pride and Prejudice", xlabel="Training step",
               ylabel="Validation loss (nats / byte)", ylim=(1.25, 2.45))
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=.2)
    fig.savefig(directory(3) / "reports/h100_loss.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    labels = ["FP32", "BF16", "BF16 + recompute", "BF16 + accumulation", "BF16 + manual"]
    for ax, col, title in zip(axes, ["step_ms", "peak_mib"], ["Time per step (ms)", "Peak allocated (MiB)"]):
        vals = [avg(rows, col) for rows in w4.values()]
        bars = ax.barh(labels, vals, color=["#6592bc", "#147f78", "#6592bc", "#6592bc", "#6592bc"])
        ax.bar_label(bars, fmt="%.1f", padding=4)
        ax.set(title=title, xlim=(0, max(vals)*1.24))
        ax.invert_yaxis()
    fig.savefig(directory(4) / "reports/h100_profile.png", dpi=160)
    plt.close(fig)
    report = ["# 单张 H100 实测 · 基础对照", "",
              "2026-12-15。三个训练种子为 1337、2026、3407。下表各行取三次均值。"
              "环境为 H100 80GB HBM3、Python 3.10.12、PyTorch 2.2.0a0、CUDA 12.3。"
              "每次只暴露一张空闲卡，按周串行运行。", "",
              "## W03 · 固定训练 token", "",
              "A 为《傲慢与偏见》，B 为《白鲸》。从 W01 训练语料移除清单中的注入文档，"
              "按来源去重，固定切分种子 1337。每组训练 1,200 步，每步 32 × 256 个字节 token，"
              "每个来源固定抽取 10 批验证样本，总损失为两域等权均值。± 表示跨种子样本标准差。", "",
              "| 总参数 | A 占比 | A 损失 | B 损失 | 总损失 ± 标准差 | 千 token/s | 峰值 MiB |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for tag, rows in w3.items():
        report.append(f"| {rows[0]['parameters']/1e6:.2f}M | {int(tag.split('-')[1])/32:.0%} | "
                      f"{avg(rows,'val_a'):.4f} | {avg(rows,'val_b'):.4f} | "
                      f"{avg(rows,'val_loss'):.4f} ± {stdev(r['val_loss'] for r in rows):.4f} | "
                      f"{avg(rows,'tokens_s')/1000:.1f} | {avg(rows,'peak_mib'):.1f} |")
    report.extend(["", "![两个配比的验证损失](../03_micro_scaling_mixture/reports/h100_loss.png)", "",
                   "提高 A 占比时，三档模型都更擅长 A，B 的损失都上升。25.6M 与 49.7M 的均值差距很小，"
                   "部分种子上次序反转。单次训练不能支持规模越大越好的结论。"
                   "该实验使用字节编码，不能和 W02 的字符级损失直接比较。", "",
                   "## W04 · 训练开销", "",
                   "25.6M 参数，每步 8,192 tokens。5 步预热后计时 100 步。"
                   "显存是训练阶段的 PyTorch 分配峰值。重计算和梯度累积分别与 BF16 + SDPA 基线比较。", "",
                   "| 设置 | ms/步 | 千 token/s | 峰值 MiB | 验证损失 |","|---|---:|---:|---:|---:|"])
    for label, rows in zip(labels, w4.values()):
        report.append(f"| {label} | {avg(rows,'step_ms'):.2f} | {avg(rows,'tokens_s')/1000:.1f} | "
                      f"{avg(rows,'peak_mib'):.1f} | {avg(rows,'val_loss'):.5f} |")
    report.extend(["","![单步时间和显存](../04_mini_train_profiler/reports/h100_profile.png)","",
                   "## W08 · 单层注意力", "",
                   "对预生成的 FP32 Q/K/V 使用 SDPA。预热 5 次，再测 30 次追加 32 个位置的耗时。"
                   "每个种子先取分位数，再跨种子求均值。两条路径的输出都经过数值比对。"
                   "计时含切片和复制，不含完整模型、分词、网络或采样。", "",
                   "| 输入长度 | 全量 P50 ms | 缓存 P50 ms | 全量 P95 ms | 缓存 P95 ms |",
                   "|---:|---:|---:|---:|---:|"])
    for length in sorted({k[0] for k in w8}):
        vals = [avg(w8[length, cache], key) for key in ("decode_p50_ms","decode_p95_ms")
                for cache in (False, True)]
        report.append(f"| {length} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    report.extend(["","在已选定单卡的项目目录执行 `python stage_h100.py --execute`，"
                   "完成后用 `python summarize_h100.py` 生成图表。需要 matplotlib。", ""])
    dest = ROOT / "reports/h100_baseline.md"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text("\n".join(report), encoding="utf8")


if __name__ == "__main__":
    main()
