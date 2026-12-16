# W03 · Micro Scaling + Mixture：训练规模与数据混合实验

用同一份 W02 MiniGPT 比较规模与配比。横向看同预算下两本书各自的验证损失，纵向看参数量增加后吞吐和显存的变化。

## 第二阶段实测

27 组基线的验证损失都在 1,200–2,800 步达到各自最低点。25.61M 模型等比例训练时，三种子平均曲线最低为 1.2803。换入 50% 其他语料后，第 3,400 步降到 1.2082。固定看第 12,000 步，dropout 0.2 最低，为 1.6853，基线为 3.1437。

A 为《傲慢与偏见》，B 为《白鲸》。每组训练 98,304,000 字节，基线重复采样约 143 万字节。每 200 步用同样的两份验证集等权评分。基线第 1,200 步与第一阶段的损失相差不超过 0.00001。18 组追加对照固定 25.61M、原语料 A∶B 为 1∶1，单独调整正则化，或用另外五本书替换 25%、50%、75% 的样本。替换也会减少原语料的曝光次数。最低点只用来诊断。

[scaling.csv](../reports/stage02/scaling.csv) · [curves.csv](../reports/stage02/curves.csv) · [交互报告](../reports/stage02/index.html#w3) · [全部结果](../reports/stage02/README.md)

## 本次进度

[语料配比和等计算量实测](reports/h100_extended.md) 包括基础 18 组和额外 45 组。固定 token 时，三种规模在测试的五档中都以等比例混合取得最低平均验证损失。25.61M 与 49.73M 的均值分别为 1.3262 和 1.3279，差距仅 0.0017。改为近似等 FLOPs 时，49.73M 档只能训练约 5.06M tokens，等比例损失升至 1.5973。这些数字受两本书、验证集等权和小规模预算影响，不代表普遍的最优配比。

[单张 H100 三种子实测](../reports/h100_baseline.md) · [逐组数据](reports/h100.csv)

W02 已有 25.5M 和 49.6M 两个字符模型的对照，验证损失分别为 1.5760、1.4949。二者每步 token 数不同，不能当成新的三档配比试验。

H100 单卡正式矩阵为 3 档 × 2 个 A 占比，每组 9,830,400 个 UTF-8 字节 token。A 为《傲慢与偏见》，B 为《白鲸》。从 W01 train 按 manifest 排除注入样本后，每个来源按文本去重、固定种子洗牌，取前 10% 文档验证。两域验证 loss 各占一半。模型形状依次是层数、宽度、头数。FLOPs 粗估为 6 × 总参数 × 训练 token。

共用 [W02 MiniGPT](../02_minigpt_char_lm/src/model.py) 的参考算子与 [训练脚本](../minigpt_lab.py)。训练输入来自 W01 的 train.jsonl 和 fixtures/manifest.csv。输出含 curve.csv、results.csv。标记格式为 层数x宽度-A序列数-精度-是否重计算-累积次数-后端。早期 local 数字在排除人工注入前采集，只供工程调试。

[W02 既有规模曲线](../02_minigpt_char_lm/runs/e1_scaling.png) · [旧实验编号](../02_minigpt_char_lm/docs/naming.md)

## 动手练习

编辑 [src/core.py](src/core.py)。batch 条序列中 A 占 ratio，四舍五入取最接近的整数（半数向上）。返回 (A 数, B 数)，参数无效时抛 ValueError。

在仓库根目录执行。未填时学生单测会跳过，直接运行学生入口会提示待实现函数。先读 [测试](tests/test_w03_core.py)，完成后与 [参考答案](src/core_reference.py) 对照。

```bash
python 03_micro_scaling_mixture/tests/test_w03_core.py -v
python atlas.py 3 --reference --profile smoke
python atlas.py 3 --profile smoke
# 只暴露一张空闲 H100。备用卡需显式指定 --profile 4090
python atlas.py 3 --reference --profile h100
```

[实验代码](src/experiment.py) · [参数](config.json) · [依赖](requirements.txt) · [复盘](notes/review.md)

`profiles` 是 atlas.py 可执行的档位，默认 smoke。输出分版本保存在本周 `outputs/`，同名实验重跑会更新指标。`target` 记录正式目标，具体已实现范围见上文。

## V3 课程原文

下面保留原始任务。涉及模型大小、题量和硬件时，按本周 config.json 的正式配置执行。

- [ ] 沿用 MiniGPT，构建 0.5M/1.5M/3M 参数三个配置，并控制 Token 预算。
- [ ] 混合两种不同的小语料，比较两个配比下的验证 loss。
- [ ] 对每组固定数据切分、种子、训练步数、设备和显存峰值，生成对照图。

交付物为配置表 + loss/step/速度/显存曲线 + 1 页结论。区分小模型实验的观察结果与正式 Scaling Laws，不能凭三组数据断言最优规律。

## 精读

- Language Models are Few-Shot Learners
- Training Compute-Optimal Large Language Models
