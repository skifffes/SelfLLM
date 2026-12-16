# W15 · Four-Layer Update：四种更新对象的对照

在两个合成分类任务上顺序训练同一个线性分类器。固定 B 阶段的更新次数，比较完全不回放与少量旧样本回放，记录遗忘曲线。

## 第二阶段实测

三种子合计，每组 768 个已更改的事实，直接训练新版本答对 742 个，无筛选回放降至 571 个，只回放仍有效的记录为 716 个。对未改动的旧事实，三组分别答对 393、550 和 689 个。

每个种子先学 512 条合成二元标签，再翻转其中 256 条并新增 256 条。每次更新 32 条，回放时替换 8 条，固定 200 次更新。外部 SQLite 的最新版本查询对已知键全对，384 个未见键全部返回缺失。LoRA 对未见键仍接近随机猜测。此处测量已见事实记忆和冲突更新。

[revisions.csv](../reports/stage02/revisions.csv) · [交互报告](../reports/stage02/index.html#w15) · [全部结果](../reports/stage02/README.md)

## 本次进度

A 任务学习后准确率 99.61%。学习 B 后，无回放时 A 为 49.02%、B 为 99.61%，每批回放 8/32 时 A 为 62.50%、B 为 89.45%。

线性分类器在两个相互干扰的合成任务上训练。每个任务各用 512 训练和 512 测试样本。两组 B 阶段都更新 200 次，每批总量固定，回放只用已见 A 训练样本。该组仅使用线性分类器。

## 单卡 LoRA 对照

[continual_qwen.py](../continual_qwen.py) 在 Qwen3-0.6B 上训练 q_proj、v_proj 的同一组 LoRA 参数。任务 A 按四位编号的奇偶分类，B 使用相反标签并给出不同任务标记。输入编号互斥，每个任务训练与评测各 512 条。只在两个标签的 logits 间打分。B 阶段从同一个 A 快照开始，分别运行纯 B、每批混入 8/32 个 A 样本。每个阶段 200 次更新，分开记录 A 遗忘与 B 准确率。该任务衡量条件分类干扰，不能外推到通用知识编辑。

```bash
python continual_qwen.py --weights /path/to/Qwen3-0.6B --smoke
```

去掉 `--smoke` 后执行完整对照，分别指定 `--seed 1337`、`--seed 2026`、`--seed 3407`。

| 学习方式 | A 准确率（均值） | B 准确率（均值） | A 下降（百分点） |
|---|---:|---:|---:|
| 只学习 A | 100% | 0% | — |
| A 后只学习 B | 14.19% | 99.93% | 85.81 |
| A 后学习 B，回放 8/32 | 100% | 100% | 0 |

![学习 B 后的任务准确率随更新步数变化](reports/h100_forgetting.png)

粗线是三个种子的均值，细线是各次结果。横轴零点取学完 A 的快照。只学 B 时，A 的最终命中数分别为 3、213、2（分母均为 512）。每个种子同时影响样本划分和模型初始化，差异不能完全归因于初始化。回放组每步使用 24 条新样本，对照组为 32 条，更新步数和总样本量一致。

[各阶段分数](reports/h100_continual.csv) · [每 25 步评测](reports/h100_forgetting.csv)

## 需要回放多少条旧样本？

[可离线运行的 Notebook](continual_learning.ipynb) 从已提交的表格复算遗忘量，比较记忆过滤、提示示例、程序重试和 LoRA 四种变更。无需加载模型。重新训练时在原命令加 `--sweep`，对三个种子分别执行，最终汇总包含前述两组在内的 9 档设置。

[每批回放数量扫描](reports/h100_replay.csv) 中，1/32 回放时 A、B 平均为 99.28%、100%，但最差种子的 A 只有 97.85%。每批换成 31 条旧样本，B 只剩 1 条新样本可用，B 平均降到 78.71%。32 条全回放保住 A，B 得分为 0。单看遗忘量会把拒绝学习新任务也算成好结果。

## 动手练习

编辑 [src/core.py](src/core.py)。给定已见序列 history、上限 k 和 random.Random 实例 rng，返回无放回抽样列表，最多 k 个且不修改输入。负 k 抛 ValueError。

在仓库根目录执行。未填时学生单测会跳过，直接运行学生入口会提示待实现函数。先读 [测试](tests/test_w15_core.py)，完成后与 [参考答案](src/core_reference.py) 对照。

```bash
python 15_four_layer_update/tests/test_w15_core.py -v
python atlas.py 15 --reference --profile offline
python atlas.py 15 --profile offline
```

[实验代码](src/experiment.py) · [参数](config.json) · [依赖](requirements.txt) · [复盘](notes/review.md)

`profiles` 是 atlas.py 可执行的档位，默认 smoke。输出分版本保存在本周 `outputs/`，同名实验重跑会更新指标。`target` 记录正式目标，具体已实现范围见上文。

## V3 课程原文

下面保留原始任务。涉及模型大小、题量和硬件时，按本周 config.json 的正式配置执行。

- [ ] 在合成双任务 toy 分类器上依次训练 A/B，比较普通训练与 replay 后的旧任务正确率。
- [ ] 在第 10/13 周系统上分别更新 Memory 事实、Prompt/Workflow 配置，与上述参数更新对照。
- [ ] 为每条变更记录可逆性、算力、旧任务退化和独立测试分数，撰写 RSI 边界分析。

交付物为toy continual-learning notebook + 4 层改进矩阵 + forgetting 曲线。明确区别模型参数更新与 Memory/Prompt 改写；Replay 测试不使用未来数据。

## 精读

- Overcoming Catastrophic Forgetting in Neural Networks
- STaR: Bootstrapping Reasoning With Reasoning
