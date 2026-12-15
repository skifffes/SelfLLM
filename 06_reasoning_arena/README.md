# W06 · Reasoning Arena：三种推理策略同题对照

回放三档算术题的模拟输出，比较直接作答、分步提示和多数投票。先验证计分与并列规则，再接模型。

## 本次进度

已生成 60 个不同的表达式，分三级，每级 20 题。提示和答案分文件。模拟回放只用于验证投票与评分。

正式评测固定 Qwen3-1.7B，关闭内置 thinking。Direct 和 CoT 每题上限 384 tokens，SC 三次各 128。三组都使用相同温度，记录每题实际 token 和时延。只接受末行单独的整数。

## 评分口径

正式判分以最后一行单独出现的整数为准。[诊断脚本](src/audit_formats.py) 另接受末尾的加粗整数、公式框、等式结果和部分明确的答案提示，达到长度上限的样本保守地视为无法判断。SC 对可解析的候选投票，若全部不可解析则弃答。诊断在查看首轮输出后设计，单独列示，不替代正式分数。三个种子在相同 60 题上重复，不能视作 180 道独立新题。

## 动手练习

编辑 [src/core.py](src/core.py)。在非空答案序列中取出现最多的值，并列时取最早出现者。忽略 None，全部缺失则返回 None。

在仓库根目录执行。未填时学生单测会跳过，直接运行学生入口会提示待实现函数。先读 [测试](tests/test_w06_core.py)，完成后与 [参考答案](src/core_reference.py) 对照。

```bash
python 06_reasoning_arena/tests/test_w06_core.py -v
python atlas.py 6 --reference --profile smoke
python atlas.py 6 --profile smoke
python prepare_tasks.py
python qwen_tasks.py 6  # 仅查看正式配置
# 单卡 H100 上准备好 PyTorch，参照根目录 H100_EXPERIMENTS.md 安装依赖 并准备对应模型后执行
python qwen_tasks.py 6 --profile h100 --weights /path/to/local/Qwen3
```

[实验代码](src/experiment.py) · [参数](config.json) · [依赖](requirements.txt) · [复盘](notes/review.md)

`profiles` 是 atlas.py 可执行的档位，默认 smoke。输出分版本保存在本周 `outputs/`，同名实验重跑会更新指标。`target` 记录正式目标，具体已实现范围见上文。

## V3 课程原文

下面保留原始任务。涉及模型大小、题量和硬件时，按本周 config.json 的正式配置执行。

- [ ] 构造 30 道可自动验证的算术/逻辑题，划分容易、中等、困难三级。
- [ ] 运行 Direct、CoT、3-sample Self-Consistency；固定 seed、温度与总样本预算。
- [ ] 统计准确率、token/题、延迟，记录 5 个长推理反而出错的案例。

交付物为评测 JSONL + Accuracy/Token/Latency 图 + 错误归因。同题同模型；不把长输出当成正确推理，记录显式验证结果。

## 精读

- Chain-of-Thought Prompting Elicits Reasoning in Large Language Models
- Let's Verify Step by Step
