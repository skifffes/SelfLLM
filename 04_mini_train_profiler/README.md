# W04 · Mini Train Profiler：显存—速度—稳定性对比

固定 W02 模型、数据顺序和有效 batch。分别只改精度、重计算、梯度累积及注意力后端，测每步耗时与训练峰值。

## 第二阶段实测

Qwen3-1.7B 在 1,024 token 上下文下，全参训练峰值 28.04 GiB，冻结 FP32 基座的 LoRA 为 13.83 GiB，冻结 BF16 基座后为 7.44 GiB。

每组预热 5 步再测 100 步，单样本、单卡、BF16 自动混合精度，按三个种子的每步耗时中位数再取中位数，依次为 134.73、78.93、75.97 ms。LoRA 只训练 1,605,632 个参数，秩为 8。峰值取 PyTorch 的最大分配量。短程性能测试不评价收敛质量。

[profile.csv](../reports/stage02/profile.csv) · [交互报告](../reports/stage02/index.html#w4) · [全部结果](../reports/stage02/README.md)

## 本次进度

[135 组 H100 扩展实测](reports/h100_extended.md) 覆盖三种模型形状、三个上下文长度。203.11M 参数、上下文 1024 时，BF16 + SDPA 的峰值为 12,385.6 MiB，开启重计算后为 4,198.9 MiB，每步从 77.84 ms 增至 97.56 ms。手写注意力同条件下需要 38,859.5 MiB，超出备用卡的容量。该组仅在 H100 上运行。

[单张 H100 三种子实测](../reports/h100_baseline.md) · [逐组数据](reports/h100.csv)

本机 5060 初测中，BF16 基线为 108.05 MiB、12.53 ms/步，重计算为 83.70 MiB、22.67 ms/步。此数据用于排查计时与显存采集，H100 的正式结果见上方链接。

每组相同初始化、相同有效 batch 与采样顺序，前 5 步更新权重但不计时。峰值为 PyTorch 训练分配量，排除验证阶段。以 BF16 + SDPA 为基准，单独切换 FP32、重计算、两次累积或手写注意力。CPU 不报告显存。出现非有限梯度即中止。

共用 [W02 MiniGPT](../02_minigpt_char_lm/src/model.py) 的参考算子与 [训练脚本](../minigpt_lab.py)。训练输入来自 W01 的 train.jsonl 和 fixtures/manifest.csv。输出含 curve.csv、results.csv。标记格式为 层数x宽度-A序列数-精度-是否重计算-累积次数-后端。早期 local 数字在排除人工注入前采集，只供工程调试。

## 动手练习

编辑 [src/core.py](src/core.py)。给定有效 batch 和梯度累积次数，返回 (microbatch, 每次反传的 loss 权重)。正整数且能整除，否则抛 ValueError。

在仓库根目录执行。未填时学生单测会跳过，直接运行学生入口会提示待实现函数。先读 [测试](tests/test_w04_core.py)，完成后与 [参考答案](src/core_reference.py) 对照。

```bash
python 04_mini_train_profiler/tests/test_w04_core.py -v
python atlas.py 4 --reference --profile smoke
python atlas.py 4 --profile smoke
# 只暴露一张空闲 H100。备用卡需显式指定 --profile 4090
python atlas.py 4 --reference --profile h100
```

[实验代码](src/experiment.py) · [参数](config.json) · [依赖](requirements.txt) · [复盘](notes/review.md)

`profiles` 是 atlas.py 可执行的档位，默认 smoke。输出分版本保存在本周 `outputs/`，同名实验重跑会更新指标。`target` 记录正式目标，具体已实现范围见上文。

## V3 课程原文

下面保留原始任务。涉及模型大小、题量和硬件时，按本周 config.json 的正式配置执行。

- [ ] 在小型 Transformer 上对比 FP32 与 BF16/FP16（仅在支持时）以及开启/关闭 Activation Checkpointing。
- [ ] 固定数据、模型、batch 和步数，记录 max_memory_allocated、step/s、loss 与 NaN 次数。
- [ ] 用纸面张量与内存预算解释 DP / TP / PP / ZeRO；不做多 GPU 训练。

交付物为实验脚本 + 结果 CSV + 两张可解释图 + 内存预算表。有真实 GPU 显存记录与公平对照；数值精度不支持时明确标注而非静默跳过。

## 精读

- Mixed Precision Training
- Training Deep Nets with Sublinear Memory Cost
