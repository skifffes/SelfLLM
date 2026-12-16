# W10 · Memory Vault：有版本、TTL、删除与冲突的记忆助手

在 SQLite 中记录合成事实的版本、来源和有效期。模拟跨会话读取，特别检查撤回后旧记录是否复活。

## 第二阶段实测

过滤过期、撤回的合成记录后，直接提问答对 2/20，加一个格式示例后答对 18/20，SQLite 直接套用模板答对 20/20。三组都没有输出旧值。

写入层额外拒绝 20 条未确认来源和 20 条格式不符的记录。审计表仅保存来源、键、版本和决定。记录缺失时的正确答案为“未知”。直接提问的 18 个错误均不合格式，给示例后格式全部合规但仍错 2 题。

[memory.csv](../reports/stage02/memory.csv) · [交互报告](../reports/stage02/index.html#w10) · [全部结果](../reports/stage02/README.md)

## 本次进度

20 个合成场景。无记忆答对 10 个，全历史和最新版本均答对 20 个，后两种方法累计向应用返回 800 行和 20 行。

新事实、更新、到期、撤回各 5 例，跨两次 SQLite 连接写入和读取。无记忆固定回答未知。撤回是逻辑删除，历史仍留在合成审计库中。行数统计指程序取回的行数。

## 让模型读取记忆

[memory_qwen.py](../memory_qwen.py) 给 20 个案例分配不重复的四位色号，比较不提供记录、展示全部 40 条历史、仅展示最新版本和由程序预先排除撤回及过期值四种方法。上下文长度只计记录文本。严格命中要求完整输出指定色号或“未知”。过时值命中统计回答中包含这一编号的任意历史无效色号。清理只作用于模型输入，合成审计表保留原记录。

```bash
python memory_qwen.py --weights /path/to/Qwen3-1.7B
```

### H100 结果

[逐题记录](reports/h100_memory.csv) 中，正式列 `correct` 只接受精确的四位数或“未知”。有的回答包含句号或完整句子。另设事后复核列 `audit`，只接受未触及 32 token 上限且仅含一个四位数或“未知”的回答，匹配该候选与答案。它可能误收带否定词的表述，不能代替严格分数。

| 输入 | 严格正确 | 事后复核 | 提及无效旧值 | 平均记录 token |
|---|---:|---:|---:|---:|
| 不提供记录 | 1/20 | 10/20 | 0 | 0 |
| 全部历史 | 0/20 | 4/20 | 14 | 450 |
| 最新版本 | 1/20 | 12/20 | 5 | 10 |
| 预先过滤过期与撤回 | 2/20 | 17/20 | 0 | 5.2 |

例如任务 1 的正确值为 2942。全历史组返回了旧色号 6994，最新版本组正确提到 2942，但给出完整句子而未通过格式要求。离线 SQL 能取对记录，仍需对模型最终回答单独验收。

## 动手练习

编辑 [src/core.py](src/core.py)。输入若干 (version, value, expires) 和时间 now，取最高版本的值。值为 None 表示撤回，expires 为 None 表示长期有效。到期或无记录返回 None，不能回退到旧版本。

在仓库根目录执行。未填时学生单测会跳过，直接运行学生入口会提示待实现函数。先读 [测试](tests/test_w10_core.py)，完成后与 [参考答案](src/core_reference.py) 对照。

```bash
python 10_memory_vault/tests/test_w10_core.py -v
python atlas.py 10 --reference --profile offline
python atlas.py 10 --profile offline
```

[实验代码](src/experiment.py) · [参数](config.json) · [依赖](requirements.txt) · [复盘](notes/review.md)

`profiles` 是 atlas.py 可执行的档位，默认 smoke。输出分版本保存在本周 `outputs/`，同名实验重跑会更新指标。`target` 记录正式目标，具体已实现范围见上文。

## V3 课程原文

下面保留原始任务。涉及模型大小、题量和硬件时，按本周 config.json 的正式配置执行。

- [ ] 用 SQLite 建立 event/fact/source/time/version 表，提供增删改查与过期控制。
- [ ] 构造 20 段完全合成的跨会话任务，包含事实纠错和撤回记忆。
- [ ] 比较短上下文、全部历史、按需 Memory Retrieval 的正确率与上下文长度。

交付物为SQLite + memory CRUD + 20 题测试报告。撤回的信息在检索中不再出现；过期事实不会覆盖最新事实；所有测试数据为合成样例。

## 精读

- Generative Agents: Interactive Simulacra of Human Behavior
- MemGPT: Towards LLMs as Operating Systems
