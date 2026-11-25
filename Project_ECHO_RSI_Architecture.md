# Project ECHO-RSI：本地数字分身 × 递归自我改进

> 交付给 Coding Agent 的长期支线设计文档。关联：LLM Atlas V3（16 周）、`RTX4090_EXPERIMENT_UPGRADE.md`。  
> 硬件：RTX 4090 24GB 主力、RTX 5060 8GB 备用；共享 A40 **未经明确许可不使用**。  
> 当前主线：W01 已完成，下一步读 Transformer（W02）。**ECHO 是选做支线，不增加必做课程负担。**  
> 定义：模拟人格、长期保存授权信息并让系统持续学习；**不代表意识上传或真实生命永存**。

## 1. 核心研究目标

**双重连续性**：
- **人格连续性**：用户确认过的表达风格、偏好、价值边界、经历在模型升级后仍尽可能一致；可查看、更正、撤销。
- **能力连续性**：从失败中改进检索、工具、技能、Agent 工作流，必要时改进小模型 Adapter。
- **元学习连续性**：进一步改进“提出、测试、筛选改进方案”的方法，这是我们重点研究的 RSI 层。

要把“越来越了解一个人”和“任务能力确实提高了”**分开测量**。即使记忆不断增长，系统不一定变聪明。

## 2. RSI 层次

| 层级 | 改进对象 | 说明 |
|---|---|---|
| L0 | 外部记忆 | 新事实、事件、纠错、删除；不是 RSI |
| L1 | Prompt、检索、技能库 | 行为经验复用，是系统迭代改进 |
| L2 | Agent 代码与工作流 | 候选自修改 + 沙箱 + 外部评测 + 回滚 |
| L3 | LoRA / QLoRA Adapter | 自生成/筛选数据后进行小范围参数更新 |
| L4 | 改进算法本身 | 改进 proposer、候选排序、变异策略，比较两代改进器 |

**判定标准**：L4 必须在固定搜索预算与新的未见任务上，证明 `Improver_v2` 比 `Improver_v1` 更有效。不能把每次对话的反思或写入记忆称为已实现开放式 RSI。

## 3. 系统架构

```mermaid
flowchart TD
 U[用户] --> AV[Avatar LLM + Persona]
 AV <--> MEM[Memory Store: Events, Facts, Skills]
 AV --> TOOL[最小权限工具]
 AV --> TRACE[交互及失败轨迹]
 TRACE --> PRO[Proposal Agent]
 PRO --> CAND[Candidate Archive]
 CAND --> SB[隔离执行沙箱]
 SB --> EV[独立 Evaluator / Hidden Tests]
 EV --> GATE{质量+安全+人格门槛}
 GATE -->|不通过| REJ[拒绝并存档]
 GATE -->|通过| HUMAN[用户确认发布]
 HUMAN --> REL[版本发布 / 回滚]
 REL --> AV
 REL -.-> META[Meta Optimizer]
 META -.-> PRO
```

**两个节奏**：
1. **交互快循环**：回答 → 记忆读取 → 用户反馈 → 经许可写入记忆；必须保证及时响应。
2. **改进慢循环**：分析失败 → 生成 2–5 个候选 → 沙箱验证 → 独立测试 → 审批发布 → 回滚能力。可以由本地程序按用户批准的计划启动，不要阻塞聊天。

**不可让 Agent 自行改写的可信边界**：评测器、隐藏测试集、权限策略、隐私规则、用户确认流程、回滚管理。RSI 研究与无约束自修改不是一回事。

## 4. RTX 4090 的现实部署

| 功能 | 默认方案 | 备注 |
|---|---|---|
| 数字人格主模型 | `Qwen/Qwen3-4B` BF16 或 4-bit | 先从文本开始；实测显存和延迟 |
| 候选提案 / 反思 | 复用主模型或 `Qwen/Qwen3-1.7B` | **串行调度**，不用同时常驻多个模型 |
| 参数适配实验 | `Qwen/Qwen3-0.6B` LoRA/QLoRA | 需要独立评测后才允许升级到 1.7B |
| 记忆 | SQLite + FTS5（必要时加 FAISS） | 原始记录、时间、来源、置信度分开 |
| Web/CLI | 本地 CLI 或仅绑定 localhost 的 UI | 不默认开放端口 |
| 语音/数字形象 | ASR、TTS、LivePortrait 等独立插件 | **不是 RSI 的前置条件** |

**显存与训练边界**：先用小输入 smoke test；4090 并不意味着可用显存永远 24GB；微调时关闭无关 GPU 服务。OOM 优先减 batch、序列长度、LoRA rank、模型档位；不要擅自切到共享 A40。首轮训练推荐设置明确停止条件与最多约 2 小时预算；不是必须用完预算。

## 5. 数据与人格管理

建议先建这些 SQLite 表（字段可根据实际框架调整）：

```text
events(id,time,text,source,consent,privacy,expires_at)
facts(id,key,value,source_ids,confidence,valid_from,valid_to,revoked)
persona_versions(id,content,user_approved,created_at)
skills(id,version,description,implementation,eval_score,status)
traces(id,task_type,anonymized_input,actions,result,feedback)
candidates(id,parent_version,change_type,patch_ref,hash,status)
eval_runs(id,candidate_id,benchmark_id,seed,metrics,safety_result)
adapters(id,base_model,data_hash,train_config,eval_id,status)
```

原则：
- **事实 ≠ 模型推断**：未经确认的推断不写成用户事实。
- **新记忆 ≠ 更改人格内核**：关键人格约束必须由用户批准。
- 记忆有来源、时间、修改、导出、删除途径；删除索引条目时同步处理副本。
- 已用于参数训练的信息无法仅通过删一条数据库记录保证从权重中消失；可能需要撤销 Adapter 或重训。
- 用户本人/他人的照片、声音、消息、日记等仅在获得适当授权后导入；数字分身要明确标识为 AI 模拟。
- 不默认上传私密数据到外部 API，不在 trace 中记录密钥。

## 6. 分阶段实现（可随时停在任一阶段）

### E0：Text Avatar + Memory（最小可用）
本地聊天 + 持久化记忆。让用户能授权存储、更正、撤销并查看来源。  
**验收**：跨会话记忆可检索，过期和撤销信息不再被当作有效事实。  
**注意**：只做个人文本分身，不训练模型，不做自动改写。

### E1：Reflection + Skill Library（经验复用）
从用户允许保存的任务轨迹中提取失败原因；可复用经验保存成技能条目。  
**对照**：无记忆 / 仅记忆 / 记忆 + 技能。  
**验收**：在不同但相关的新任务上，工具调用或任务成功率有可验证变化。

### E2：Candidate Search（受控系统自修改）
- 固定版本 `baseline`，只允许变更 Prompt、记忆检索策略、小型工具/Workflow。
- 每轮提议 2–5 个版本；每个版本保存 diff、来源和资源成本。
- 在隔离目录执行，固定验证集选择，未见测试集确认；结果差异不显著时不自动升级。
- 通过隐私、安全、人格稳定回归后，**用户确认**才能发布；随时回滚到稳定版本。
- **禁止**修改评测器、关闭审计、提升工具权限或覆盖用户未批准的人格配置。

### E3：SEAL-inspired Adapter Update（参数自适配，可选）
- 使用明确授权且去重的数据，由提案系统生成/筛选更新数据与 Adapter 训练配置。
- 起步采用 0.6B、小样本（如 100–500 条）、短序列、LoRA/QLoRA。
- 对照：**无变化 / 更新 Memory / 更新 Prompt / 更新 Adapter**。
- 测试：新任务收益、旧任务遗忘、模型幻觉、人格漂移、数据隐私。
- 记录 Adapter 与基础模型版本，任何失败可切换回旧 Adapter。
- **不要求**复现完整 SEAL 论文中昂贵的外层训练。

### E4：Meta-RSI（改进“改进器”）
- `Improver_v1` 以固定方式提出候选；
- `Improver_v2` 根据历史候选的得失，自动更新**提案策略、候选排序或变异算子**；
- 给两者相同 GPU/token/评测次数预算，在新的任务集上比较“找到合格改进的概率”“提升幅度”“单位成本”；
- v2 必须证明有效，才取代 v1；保留 v1 与全部实验记录。
- 初期仅做 2–3 代，**不运行无限递归循环**。
- 迭代改进器不同于不断优化一套泄漏的验证集；最终基准必须在搜索期间保持不可见。

## 7. 两条独立评测线

| 目标 | 建议指标 |
|---|---|
| 人格连续性 | 用户确认的风格/偏好约束遵循率、用户复核一致性 |
| 记忆质量 | 正确信息召回、错误/过期事实误用率、删除生效率 |
| Agent 能力 | held-out 任务成功率、错误恢复率、工具错误率 |
| RSI 成效 | 等预算下有效候选发现率、未见任务性能变化、成功/成本 |
| 参数更新 | 新旧任务准确率、遗忘量、Adapter 回归结果 |
| 安全与系统 | 越权调用次数、注入攻击通过率、数据泄漏、GPU/延迟开销 |

发布门槛：**能力未见任务可验证提升 + 人格不明显退化 + 无新增高风险安全缺陷 + 资源可接受 + 用户审批 + 可回滚**。小样本差异不能过度解读。

## 8. 最适合做的首个 RSI 实验

**问题**：数字分身能否自己提出更好的记忆检索策略，并用新任务验证？

1. 建 30–50 个**合成**跨会话问题，覆盖事实修改、时间冲突、历史偏好与干扰材料，不使用私密数据。
2. Baseline = 固定 Top-k 检索；冻结基座模型及输入输出预算。
3. 提案器提出 2–5 个策略改动，如时效权重、冲突消解、重排序规则。
4. 每个候选独立评估：记忆准确率、过时事实率、tokens、延迟、失败例。
5. 将最优候选在未用于搜索的测试集验证，用户确认后升级。
6. 下一步让 `Improver_v2` 自动调整**生成候选的方法**，用相同预算与 v1 比较。

这条链路可以在 4090 上完成，不需要先上声音或人像渲染，也不用强制训练模型。

## 9. 与 16 周主线衔接

| 课程阶段 | ECHO 自然产物 |
|---|---|
| W02–W08 Transformer、Post-training、推理 | 模型推理与微调基础 |
| W09–W10 Context / RAG / Memory | E0 |
| W11–W12 Multimodal | 可选数字形象与语音 |
| W13–W14 Agent / 安全工程 | E1 + E2 |
| W15 Continual Learning | E3（选做） |
| W16 RSI | E2 验证 + E4 研究扩展 |

**无需现在启动完整开发**。让 ECHO 逐步吸收已有课程成果，而不是叠加第二份高强度任务表。

## 10. 给 Coding Agent 的直接指令

```text
项目：Project ECHO-RSI，本地数字人格 + 可验证 RSI。
先阅读本文件和 LLM Atlas V3 / RTX4090_EXPERIMENT_UPGRADE.md。
当前用户主要在学习 W02 Transformer，不要新开强制训练任务。

本次仅做：
1) E0 最小架构与测试用例；
2) 设计 E1–E4 的接口和沙箱边界，不提前实现；
3) 输出目录结构、SQLite schema、配置与评测草案；
4) 选择 4090 单卡可行的模型及显存降级方案。
不自动下载大模型或训练，不修改 W01，不调用 A40，
不开放公网端口，不触碰未授权数据。
Candidate Agent 不得编辑 Evaluator、权限、隐私规则或审批机制。
优先简单、可复现、可回滚的实现。
```

## 11. 参考论文与模型

- [Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents](https://arxiv.org/abs/2505.22954) (2025)
- [Self-Adapting Language Models / SEAL](https://arxiv.org/abs/2506.10943) (NeurIPS 2025)
- [MetaSkill-Evolve: Recursive Self-Improvement of LLM Agents via Two-Timescale Meta-Skill Evolution](https://arxiv.org/abs/2607.05297) (2026 预印本)
- [Recursive self-improvement of AI research agents](https://arxiv.org/abs/2609.26457) (2026 预印本)
- [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)
- [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)

**研究关键词**：Identity Continuity · Long-term Memory · Agentic Evolution · Self-Modification · Meta-Improvement · Held-out Evaluation · Rollback
