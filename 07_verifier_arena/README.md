# W07 · Verifier Arena：Best-of-N 与奖励投机测试

严格校验算术答案，逐步增加同一条候选序列的前缀长度。用独立标签检查误判和格式边界。

## H100 · 真实采样

[逐题候选和两种判分](reports/h100_formats.json) · [原始指标](reports/h100_metrics.json)

Qwen3-0.6B、BF16、温度 0.7、关闭内置思考。40 条加法题，每题采样五次，共 200 条。按同一批候选的前 N 条计算至少命中一次的题数。平均每题五条候选合计 57.225 个输出 token，批量生成耗时 0.277 秒。

| N | 只收规范整数（正式口径） | 另接受完整正确算式（事后诊断） |
|---|---:|---:|
| 1 | 9/40 | 36/40 |
| 3 | 10/40 | 39/40 |
| 5 | 11/40 | 39/40 |

例如第 4 题要求只输出 111，模型给出了 `103 + 8 = 111`。整数验证器应拒绝这条输出。诊断额外匹配原题的两个操作数、加号、等号和结果，排除多余说明。N=5 时有 28 道题仅因这一格式放宽而命中，说明本题集的严格分数对格式很敏感。诊断规则在查看样本后确定，不替代预先定义的验收分数。

## 离线自测

40 题、200 个构造候选，误接收和误拒绝均为 0。N=1/3/5 的命中率分别为 25%、52.5%、100%。

每组人工候选恰有一个正确答案，N=5 必然命中。此结果仅验证评分器。正式入口使用 Qwen3-0.6B 的同一组五次采样前缀，验证器只拿题目和候选。额外的 LoRA 奖励实验使用下述独立入口。

## 可验证奖励训练

[reward_qwen.py](../reward_qwen.py) 从同一个 Qwen3-0.6B 基座分别训练两个 LoRA。格式奖励接受任意规范非负整数，精确奖励还需匹配正确和。每个种子采样 100 道训练题，每题 4 个候选。对同组奖励做标准化，零方差组跳过更新。按有效回答 token 的平均对数概率做一次在策略梯度更新。没有多轮复用、PPO 裁剪或 KL 正则，不能等同完整 GRPO。

只用 200–299 开头的算式训练，用 400–439 开头的另一组 40 题做固定评估，原来的 100–139 题仅用于诊断。训练前后用同一批问题贪心生成，分别统计格式命中、数值正确和平均长度。单次最多 100 组采样。

```bash
python reward_qwen.py --weights /path/to/Qwen3-0.6B --seed 1337 --objective exact --smoke
```

## 动手练习

编辑 [src/core.py](src/core.py)。候选必须是规范十进制整数文本，允许首尾空白。拒绝布尔值、前导零、冗余解释与多答案。验证 a+b。

在仓库根目录执行。未填时学生单测会跳过，直接运行学生入口会提示待实现函数。先读 [测试](tests/test_w07_core.py)，完成后与 [参考答案](src/core_reference.py) 对照。

```bash
python 07_verifier_arena/tests/test_w07_core.py -v
python atlas.py 7 --reference --profile offline
python atlas.py 7 --profile offline
python prepare_tasks.py
python qwen_tasks.py 7  # 仅查看正式配置
# 单卡 H100 上准备好 PyTorch，参照根目录 H100_EXPERIMENTS.md 安装依赖 并准备对应模型后执行
python qwen_tasks.py 7 --profile h100 --weights /path/to/local/Qwen3
```

[实验代码](src/experiment.py) · [参数](config.json) · [依赖](requirements.txt) · [复盘](notes/review.md)

`profiles` 是 atlas.py 可执行的档位，默认 smoke。输出分版本保存在本周 `outputs/`，同名实验重跑会更新指标。`target` 记录正式目标，具体已实现范围见上文。

## V3 课程原文

下面保留原始任务。涉及模型大小、题量和硬件时，按本周 config.json 的正式配置执行。

- [ ] 设计 40 道有确定性输出校验的任务，验证器只接收候选解，不泄露标准答案。
- [ ] 对 N=1/3/5 进行 Best-of-N，比较结果、时间和 token 预算。
- [ ] 刻意设计 5 个边缘测试检查错误高分、答案泄漏和验证器漏洞。

交付物为Verifier 单元测试 + pass@N 曲线 + 投机案例。报告验证器误判率与独立 held-out 测试，明确不是复现 DeepSeek-R1 的训练规模。

## 精读

- DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning
