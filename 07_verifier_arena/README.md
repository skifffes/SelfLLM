# W07 · Verifier Arena：Best-of-N 与奖励投机测试

严格校验算术答案，逐步增加同一条候选序列的前缀长度。用独立标签检查误判和格式边界。

## 本次进度

40 题、200 个构造候选，误接收和误拒绝均为 0。N=1/3/5 的命中率分别为 25%、52.5%、100%。

每组人工候选恰有一个正确答案，N=5 必然命中。此结果仅验证评分器。正式入口使用 Qwen3-0.6B 的同一组五次采样前缀，验证器只拿题目和候选。GRPO / LoRA 奖励训练保留为后续配置，未实现训练循环。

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
