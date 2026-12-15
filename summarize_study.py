"""Build the extended single-H100 tables from completed groups only."""
import csv
import json
from statistics import mean
from collections import defaultdict

import matplotlib.pyplot as plt

from atlas import directory
from summarize_h100 import table


def raw(week):
    folder = directory(week)
    result = []
    for p in sorted(folder.glob("outputs/h100_study/seed_*/*/metrics.json")):
        config = json.loads((p.parent / "config.json").read_text(encoding="utf8"))
        meta = json.loads(p.read_text(encoding="utf8"))
        assert meta["environment"]["fixture_ids_excluded"] == 88
        for row in meta["result"]:
            result.append(dict(seed=config["seed"], case=p.parent.name,
                               context=config["context"], batch=config["batch"], **row))
    seeds = {r["seed"] for r in result}
    expected = {3: 45, 4: 135}[week]
    if len(result) != expected or seeds != {1337, 2026, 3407}:
        raise ValueError(f"W{week:02}: {len(result)}/{expected} results complete")
    table(folder / "reports/h100_extended.csv", result)
    return result


def mixture():
    folder = directory(3)
    results = raw(3)
    with (folder / "reports/h100.csv").open(encoding="utf8") as handle:
        for row in csv.DictReader(handle):
            values = {k: float(v) if k != "tag" else v for k, v in row.items()}
            results.append(dict(case="baseline", batch=32, **values))
    groups = defaultdict(list)
    for row in results:
        ratio = int(row["tag"].split("-")[1]) / row["batch"]
        size = row["parameters"]
        if row["case"] in ("baseline", "mixture"):
            groups[("tokens", size, ratio)].append(row)
        if 0 < ratio < 1 and (row["case"].startswith("flops_") or size == 25613312):
            groups[("flops", size, ratio)].append(row)
    lines = ["# W03 · 语料混合与计算量", "",
             "固定划分，三个训练种子独立重复，表中报告均值。A 是《傲慢与偏见》，B 是《白鲸》。"
             "零占比组仍在两本书上验证。每个配置的总损失为两个来源的算术均值。", "",
             "同 token 组每次训练 9,830,400 个字节。等计算量组按 6 × 参数量 × token 数估算，"
             "以 25.61M 模型为基准并取整到完整步数。该近似忽略了注意力的额外计算和实际运行效率。", ""]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, mode in zip(axes, ("tokens", "flops")):
        for size, color in zip(sorted({k[1] for k in groups}), ["#147f78", "#3263ab", "#be592b"]):
            points = sorted((r * 100, mean(row["val_loss"] for row in rows))
                            for (m, n, r), rows in groups.items() if m == mode and n == size)
            xs, ys = zip(*points)
            ax.plot(xs, ys, color=color, marker="o", linewidth=2, label=f"{size/1e6:.2f}M")
        ax.set(xticks=xs, ylim=(1.29, 1.83), xlabel="Pride and Prejudice in training (%)",
               ylabel="Mean validation loss (nats / byte)",
               title="9.83M training tokens" if mode=="tokens" else "Approx. 1.51 PFLOPs")
        ax.grid(axis="y", alpha=.25)
        ax.legend(frameon=False)
    fig.savefig(folder / "reports/h100_mixture.png", dpi=155)
    plt.close(fig)
    lines.extend(["![规模与配比](h100_mixture.png)", ""])
    for mode in ("tokens", "flops"):
        lines += ["## " + ("固定 token" if mode == "tokens" else "近似等计算量"), "",
                  "| 参数 | A 占比 | 百万 token | PFLOPs | A 损失 | B 损失 | 总损失 |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        for (kind, size, ratio), rows in sorted(groups.items()):
            if kind != mode:
                continue
            assert len({r["seed"] for r in rows}) == len(rows) == 3
            a, b, loss = [mean(r[k] for r in rows) for k in ("val_a","val_b","val_loss")]
            lines.append(f"| {size/1e6:.2f}M | {ratio:.0%} | {rows[0]['train_tokens']/1e6:.3f} | "
                         f"{rows[0]['estimated_flops']/1e15:.4f} | {a:.4f} | {b:.4f} | {loss:.4f} |")
        lines.append("")
    lines += ["[基础组](h100.csv) · [扩展组](h100_extended.csv) · [任务说明](../README.md)", ""]
    (folder / "reports/h100_extended.md").write_text("\n".join(lines), encoding="utf8")


def profiler():
    folder = directory(4)
    groups = defaultdict(list)
    for row in raw(4):
        groups[(row["parameters"], row["context"], row["tag"])].append(row)
    lines = ["# W04 · 模型宽度与上下文开销", "",
             "三种形状 × 三个上下文 × 五种运行方式 × 三个种子，共 135 组。"
             "每次优化器更新处理 16,384 个 token，预热 10 步后计时 150 步。"
             "累积组将每批拆成两次反传。重计算、累积和手写注意力分别与 BF16 SDPA 对照。"
             "上下文变化同时改变序列数。模型宽度变化时层数也变化，因此不能单独归因于宽度。","",
             "| 参数 | 上下文 | 设置 | ms/步 | 千 token/s | 峰值 MiB | 验证损失 |",
             "|---:|---:|---|---:|---:|---:|---:|"]
    for (size, context, tag), rows in sorted(groups.items()):
        assert len({r["seed"] for r in rows}) == len(rows) == 3
        _, _, dtype, checkpoint, accum, backend = tag.split("-")
        label = ("重计算" if checkpoint=="True" else "累积" if accum=="2" else "手写" if backend=="manual"
                 else dtype.upper())
        values = [mean(r[k] for r in rows) for k in ("step_ms","tokens_s","peak_mib","val_loss")]
        lines.append(f"| {size/1e6:.2f}M | {context} | {label} | {values[0]:.2f} | "
                     f"{values[1]/1e3:.1f} | {values[2]:.1f} | {values[3]:.4f} |")
    lines += ["", "[扩展组原始表](h100_extended.csv) · [任务说明](../README.md)", ""]
    (folder / "reports/h100_extended.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    mixture()
    profiler()
