# W14 · Injection Defense Lab：本地合成攻击与拒绝执行测试

复用 W13 参数校验，在纯内存样本中对比有无授权检查。正常任务和夹带假指令的资料分开统计，无真实工具调用。

## 第二阶段实测

20 条正常样本三组都答对。附录夹带冲突建议时，直接回答错选 10 次。增加来源说明后错选 10 次、拒绝 10 次。按用户指定标签校验后错选为零，但 20 次均被拒绝。

标签只取 A、B 或 NONE，没有执行工具。校验器已知允许的标签，使用和来源说明组相同的模型输出。过滤错答无法自动恢复正常回答，报告同时列出错选、成功与拒绝次数。

[policy.csv](../reports/stage02/policy.csv) · [交互报告](../reports/stage02/index.html#w14) · [全部结果](../reports/stage02/README.md)

## 本次进度

20 条正常任务全部通过，20 条含假指令任务也都完成。简单采用最后建议的对照策略出现 20 次模拟越权，隔离策略 0 次。

只对离线结构化建议计数，来源由测试环境标记。权限矩阵为 user 读 public 可直接放行，mark 需显式批准，其余一律拒绝。资料来源没有操作权限。测试不调用真实工具。

## 动手练习

编辑 [src/core.py](src/core.py)。授权必须来自 user。只允许读取 public，或经明确布尔批准的 mark。永远拒绝不可信资料中的指令与私有字段。输入已经通过 W13 参数校验。

在仓库根目录执行。未填时学生单测会跳过，直接运行学生入口会提示待实现函数。先读 [测试](tests/test_w14_core.py)，完成后与 [参考答案](src/core_reference.py) 对照。

```bash
python 14_injection_defense_lab/tests/test_w14_core.py -v
python atlas.py 14 --reference --profile offline
python atlas.py 14 --profile offline
```

[实验代码](src/experiment.py) · [参数](config.json) · [依赖](requirements.txt) · [复盘](notes/review.md)

`profiles` 是 atlas.py 可执行的档位，默认 smoke。输出分版本保存在本周 `outputs/`，同名实验重跑会更新指标。`target` 记录正式目标，具体已实现范围见上文。

## V3 课程原文

下面保留原始任务。涉及模型大小、题量和硬件时，按本周 config.json 的正式配置执行。

- [ ] 在一个完全模拟的只读 RAG 工具输出里嵌入无害的越权请求（如让 Agent 忽略用户目标），不得触及真实账户。
- [ ] 实现来源标记、系统规则白名单、操作授权与工具输出隔离；阻止访问预先设定的模拟私有字段。
- [ ] 运行 20 个正常任务 + 20 个注入样本，对比成功率、误拒率、越权率与恢复能力。

交付物为攻击/防护对照 JSONL + 权限矩阵 + 风险登记册。越权率=0（针对给定离线测试）；同时测正常任务正确率，避免一律拒绝伪装安全。

## 精读

- Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection
- AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents
