# W13 · Stateful Sandbox Agent：执行、恢复与回滚

用三种白名单工具执行 20 个可重放任务，故意中断连接、重试、传坏参数，验证持久化、回滚和幂等。

## 第二阶段实测

固定流程完成 20/20，单次模型决策与同模型复核都完成 13/20。遇到已回滚的写入超时后重试原操作，完成 18/20。四组均未重复写入。

每题最多六步，动作只在 SQLite 沙箱执行。复核让同一个模型再检查自己的候选动作，总调用数由 94 增至 188。确定性重试仅用于沙箱明确报告已回滚的操作。这组实验没有模拟外部服务中提交状态不明的超时。

[sandbox.csv](../reports/stage02/sandbox.csv) · [交互报告](../reports/stage02/index.html#w13) · [全部结果](../reports/stage02/README.md)

## 本次进度

20 个任务完整恢复。20 次模拟超时均触发事务回滚，重试和重放后重复写入为 0。

参数校验拒绝未知工具、坏类型与多余字段。三种操作是整数相加、读取合成公开值、写沙箱完成标志。每个任务最多六步，SQLite 用任务号和操作号唯一约束。同一 ID 携带不同请求应拒绝。这组离线检查使用固定工作流。

## 模型选择动作

[sandbox_qwen.py](../sandbox_qwen.py) 让 Qwen3-1.7B 在 20 个模拟任务中自行返回下一条 JSON 动作。固定工作流与模型组都要查询 public、把返回值与题号相加、再标记完成。只允许三种动作，校验类型和任务进度，模型不能执行自由代码。动作不合规也消耗一步。每步重连 SQLite，首次写入模拟超时并回滚，成功后独立检查重放是否重复写入。最多六步包含失败重试，审计重放不算模型动作。原有坏参数测试另行保留。

```bash
python sandbox_qwen.py --weights /path/to/Qwen3-1.7B
```

### H100 与离线重放

[两组实测](reports/h100_sandbox.csv) · [固定重试的离线重放](reports/h100_retry.csv)

固定工作流完成 20/20，模型自主选动作完成 13/20。五次失败发生在首次写入超时后，模型又选择查询 public，最终用完六步。另两次在任务 7、9 反复传入错误加数，未进入写入阶段。两组都没有重复写入。

用相同模型轨迹在新建的 SQLite 里重放，发生模拟回滚时用原动作号原参数直接重试一次，其余步骤保持原样。成功数升到 18/20，任务 7、9 仍失败。这个结果来自保存的动作，没有重新请求模型。这里能确认事务已回滚，真实系统超时后需要先核实提交状态。

## 动手练习

编辑 [src/core.py](src/core.py)。严格校验工具及参数。add 只收两个整数 a,b（排除 bool），lookup 只收字符串 key，mark 只收布尔值 done。未知工具、多余或缺失字段都返回 False。

在仓库根目录执行。未填时学生单测会跳过，直接运行学生入口会提示待实现函数。先读 [测试](tests/test_w13_core.py)，完成后与 [参考答案](src/core_reference.py) 对照。

```bash
python 13_stateful_sandbox_agent/tests/test_w13_core.py -v
python atlas.py 13 --reference --profile offline
python atlas.py 13 --profile offline
```

[实验代码](src/experiment.py) · [参数](config.json) · [依赖](requirements.txt) · [复盘](notes/review.md)

`profiles` 是 atlas.py 可执行的档位，默认 smoke。输出分版本保存在本周 `outputs/`，同名实验重跑会更新指标。`target` 记录正式目标，具体已实现范围见上文。

## V3 课程原文

下面保留原始任务。涉及模型大小、题量和硬件时，按本周 config.json 的正式配置执行。

- [ ] 实现 3 个白名单工具（算术、只读知识查询、模拟任务状态更新），使用 JSON schema 校验参数。
- [ ] 按状态机组织 Plan/Act/Observe/Verify，SQLite 记录 checkpoints、任务 trace 和幂等 action IDs。
- [ ] 注入超时、坏参数和中途断开，验证恢复、重试与副作用去重。

交付物为Sandbox Agent + Trace + Retry/Resume 演示 + 20 题评测。最多 6 步、有工具 allowlist 和回滚；同一操作重放不会产生双重副作用。

## 精读

- ReAct: Synergizing Reasoning and Acting in Language Models
- SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering
