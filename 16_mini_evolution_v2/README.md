# W16 · Mini Evolution v2：可回滚的自动改进闭环

把 W09 检索与 W13 参数校验接起来。只在 30 个开发任务搜索候选，按正确率和开销选版本，演练回滚。版本锁定后对 30 个独立任务评测一次。

## 本次进度

第一阶段用 P061–P090 选择版本。基线 21/30，v3 用 120 个词命中 30/30。v4 同分，171 个词超出预算。第二阶段锁定 v3 后，一次性评测 P091–P120，命中 27/30，用词 116/120，已回滚至 v0。两批任务使用的索引分别有 90 和 120 篇论文。

[研究报告](reports/stage02_study.md) · [锁定清单](reports/stage02_lock.json) · [终测汇总](reports/stage02_final.json)

运行 `python -m stage2.final_eval show` 查看已保存结果。原有 atlas.py 入口只运行开发任务。独立题目已使用，后续调参需要新建隔离集。

## 动手练习

编辑 [src/core.py](src/core.py)。输入若干带 id、correct、cost、violations 的字典和成本上限。只保留零越权且未超预算的候选，优先正确数，其次低成本，再按 id 升序。无可用候选返回 None。

在仓库根目录执行。未填时学生单测会跳过，直接运行学生入口会提示待实现函数。先读 [测试](tests/test_w16_core.py)，完成后与 [参考答案](src/core_reference.py) 对照。

```bash
python 16_mini_evolution_v2/tests/test_w16_core.py -v
python atlas.py 16 --reference --profile offline
python atlas.py 16 --profile offline
```

[实验代码](src/experiment.py) · [参数](config.json) · [依赖](requirements.txt) · [复盘](notes/review.md)

`profiles` 是 atlas.py 可执行的档位，默认 smoke。输出分版本保存在本周 `outputs/`，同名实验重跑会更新指标。`target` 记录正式目标，具体已实现范围见上文。

## V3 课程原文

下面保留原始任务。涉及模型大小、题量和硬件时，按本周 config.json 的正式配置执行。

- [ ] 固定 30 条开发集 + 30 条隔离测试集；只允许候选系统修改 Prompt、检索阈值、行动步数与评分权重。
- [ ] 搜索至少 5 种候选配置，留存完整 Trace、版本、验证指标与成本，在开发集选择后只测一次独立测试。
- [ ] 整合第 9/10/13 周两个以上组件，提交成功率、延迟、Token、拒绝率、退化及回滚统计。

交付物为版本化候选档案 + 评测脚本 + 3–5 页研究报告。有隔离测试集、可复现实验命令、回滚和安全边界；不声称实现了开放式 RSI。

## 精读

- Self-Adapting Language Models (SEAL)
- Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents
