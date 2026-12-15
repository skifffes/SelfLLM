> 2026-12-15 更新。本文件保留原 4090 方案供手动备用。当前实验以 [H100 单卡执行方案](H100_EXPERIMENTS.md) 和每周配置为准。

# LLM Atlas V3 · RTX 4090（24GB）实验升级方案

> **文档用途**：这是给 Coding Agent 阅读和执行的实验配置补丁，**不是新的课程表**。  
> **适用对象**：原《LLM Atlas 3.0 · 16 周计划与论文目录对齐版》。  
> **当前进度**：W01（Tokenization / Data Audit）已完成；下一阶段 W02（Transformer / MiniGPT）。  
> **适用硬件**：新增 RTX 4090 24GB；原 RTX 5060 8GB；共享服务器 A40（单卡 48GB，可用性不保证）。  
> **更新日期**：2026-11-19。  
> **核心原则**：**论文目录和学习主线不变，只升级实验上限；必做项目依旧要小、快、可复现。**

---

## 0. 给 Coding Agent 的顶层指令（请优先遵循）

1. **先阅读原项目已有的 README、W01/W02 目录和 LLM Atlas V3 计划**，然后应用此配置补丁；**不要重写已有项目、不要删除 W01 成果**。若原计划某周的标题与本文简称略有不同，**以原计划的周次、论文和学习目标为准**，本文只覆盖实验硬件与实施规模。
2. **默认只处理用户当前明确指定的周次**。不要一次性运行 16 周实验，不要因为显卡升级就擅自下载数十 GB 模型或数据集。
3. **使用 RTX 4090 作为实验首选**；先检测实际可用显存及当前是否有其他任务，不能把理论 24GB 当作完全空闲的 24GB。
4. **RTX 5060 是低资源备用方案**。共享 A40 仅在用户明确同意、确有空闲资源时选用；不要调用多张 A40，不要干扰已有具身实验。
5. **实现工作可以由 Coding Agent 完成**。不要求用户手写训练框架或重复证明教科书公式。每周重要的是让用户能够解释：用什么方法、为什么这么设计、结果是否可信、主要局限在哪里。
6. **每周只要求 1 个主实验 + 1 个轻量对照 + 简短总结**；挑战实验是自愿选做，不能被当成下一周准入条件。
7. **先执行 smoke test 再做完整实验**。首次运行上限建议 5–10 分钟；确认正确后再放大。单次训练默认设 **120 分钟以内的预算**，超出时先保存进度并告知用户，不自动延长。
8. **交付可复现结果**，而不是只提交截图：配置、命令、随机种子、数据划分、运行环境、训练/评测日志、简短结论。
9. **不得泄露私有路径、服务器凭据或个人数据**；不得修改系统级 CUDA 驱动、占用他人 GPU、执行破坏性清理命令。运行代码/工具时采用最小权限。

---

## 1. GPU 资源与实验分级

| 资源 | 显存 | 角色 | 默认任务 | 注意事项 |
|---|---:|---|---|---|
| **RTX 4090** | **24GB** | **主力 GPU** | 自训小型 GPT、0.6B–4B 推理/轻量微调、QLoRA、推理优化、轻量 VLM | 建议预留约 **2–4GB**，尽量将任务的实际峰值控制在 **20–22GB 以下**；视桌面占用和驱动动态调整 |
| RTX 5060 | 8GB | 后备 / 快速验证 | Toy 模型、数据处理、量化小模型推理、小样本 LoRA | 不要求复刻所有 4090 实验；优先保证最小实现可运行 |
| A40（共享） | 单卡 48GB | **完全选做** | 长上下文、较大模型对照、单卡额外探索 | **没有用户明确同意就不使用**；不占用多卡，不碰具身实验 |

**建议模型梯度（不是越大越好）：**

| 档位 | 示例模型 | 推荐用途 | 4090 上的使用策略 |
|---|---|---|---|
| Toy | 自建 8M–60M Decoder-only GPT | W02–W04 架构、Scaling、训练机制 | 可从头训练；参数/Token 数以时间预算为准 |
| S | `Qwen/Qwen3-0.6B` | DPO / GRPO 小实验、对照评测、持续学习 | 优先 BF16 + LoRA，必要时 4-bit QLoRA |
| M | `Qwen/Qwen3-1.7B` | SFT、RAG Agent、Reasoning、Serving | BF16 推理；LoRA 或 QLoRA 训练 |
| L | `Qwen/Qwen3-4B` | 较有代表性的单卡推理、QLoRA、Agent | **推理可先尝试 BF16，训练以 4-bit QLoRA 为主** |
| 7B/8B | 合法可用的 7B/8B 开源模型 | **额外对照，不是必做** | 4-bit 推理/QLoRA 均先以小 batch、短序列验证可行性 |

> 上表的显存可行性为**建议起点而非保证值**。实际占用还受模型架构、序列长度、注意力实现、优化器状态、并行生成数量和库版本影响。遇到 OOM 自动降级，不把跑通大模型当作学习成果。

### 默认运行策略

- **训练精度**：RTX 4090 优先 `bf16`（先检查软件支持），不兼容则使用 `fp16`；必要时保留 FP32 关键运算。推荐 `torch.autocast` / PyTorch AMP。
- **Attention**：优先使用 PyTorch SDPA；FlashAttention / vLLM 等可作为对照，不为追求最新而强行解决环境冲突。
- **LoRA**：建议从 `r=8/16`、`alpha=16/32`、`dropout=0.05` 起步；应按模型/任务调整。
- **QLoRA**：4-bit NF4（若支持）、`bnb_4bit_compute_dtype=bf16`、双重量化可选、`micro_batch_size=1`、梯度累积 8–16。
- **上下文长度**：训练先从 512–1024 tokens 起步；推理从 2048–4096 起步。扩到 8192/16384 前必须测峰值显存。
- **默认学习时间**：课程可按每周约 6–8 小时理解和实验；考试/汇报繁忙时主实验可简化。**不把 GPU 变强等同于学习负担必须加重。**
- **数据规模**：能验证方法差异即可；不进行没有研究价值的大规模机械训练。

---

## 2. 16 周实验调整总览

**主线与文献按原 LLM Atlas V3 保持不变。** 此处周次主题是为了方便 Agent 定位，若文件中的正式周名不同，以原文件为准。

| 周次 | 学习主题 | 4090 升级后的**主实验** | 可选进阶（不强制） |
|---|---|---|---|
| **W01** | Tokenization / Data Audit | **已完成，不重做** | 无 |
| **W02** | Transformer / MiniGPT | 自训 **20M–50M** Decoder-only GPT，验证 Mask / Attention / Loss | 对比位置编码或 SDPA |
| W03 | GPT / Scaling Laws | 自训 **8M / 25M / 50M** 三档，对照验证集 loss 与开销 | 控制训练 FLOPs 进行第二组实验 |
| W04 | 训练系统 / 优化 | BF16、梯度累积、Checkpointing、SDPA 的显存/速度对照 | TF32 或优化器状态对照 |
| W05 | SFT / LoRA / DPO | `Qwen3-1.7B` LoRA/QLoRA SFT，小规模前后对照 | `Qwen3-0.6B` 做 DPO，或 `Qwen3-4B` QLoRA |
| W06 | Reasoning / CoT | `Qwen3-1.7B` 或 `4B`：Direct、CoT、Self-Consistency | 小型验证器/搜索 |
| W07 | 推理 RL / 可验证奖励 | `Qwen3-0.6B` 的小规模 GRPO/LoRA（有严格预算） | 更多 reward ablation |
| W08 | 推理引擎 / KV Cache | 同一模型对比 HF eager/SDPA 与 vLLM（若可用）的延迟、吞吐、显存 | Batch / KV 量化 / Speculative Decode |
| W09 | Context / RAG | 短/中/长上下文 + 检索的受控对照 | 8k/16k 上下文压力测试 |
| W10 | Memory / 数据更新 | 有持久化记忆的助手，对比无记忆与检索记忆 | 信息过期、删除和冲突测试 |
| W11 | 视觉多模态 / VLM | CLIP 检索 + 轻量 VLM 图文问答 | `Qwen2.5-VL-3B-Instruct` 4-bit / BF16（视环境） |
| W12 | 音频 / 视频 / VLA 入门 | Whisper 短音频识别 + 视频抽帧 VLM + **模拟**动作规划 | 对接已有具身实验的**只读样例** |
| W13 | Agent Engineering | 具备工具调用、状态持久化、失败恢复和 tracing 的 Agent | 多 Agent 比较 |
| W14 | 安全 / 可靠性 | 对 W13 Agent 进行 Prompt Injection 与权限边界回归测试 | 失败自动回滚 |
| W15 | Continual Learning / Knowledge Editing | `Qwen3-0.6B` 小规模顺序学习 vs replay / memory 比较 | LoRA adapter 切换和知识编辑 |
| W16 | RSI / 集成验收 | 有**外部评测 + 候选保留 + 回滚**的受控 Agent 自改进闭环 | 小规模权重更新，严格独立测试 |

---

## 3. 逐周 Agent 执行规格

以下所有数值都是**初始建议配置**；以是否能用可接受的资源说明机制为优先目标，而不是追求 SOTA。

### W01 — Tokenization & Data Audit
- **状态：已完成**。保留原代码、实验报告和数据审计结果。
- 无须因新增 4090 而重新执行 BPE / MinHash；不要安排补做数学答辩或新的强制验收。
- 如果 W02 需要 tokenizer，可直接复用其工具或使用成熟 Tokenizer。

### W02 — Transformer / MiniGPT（下一阶段，优先级最高）
**目标**：从代码到训练曲线，理解 Causal Self-Attention、Multi-Head、位置表示和 Autoregressive LM。

- **建议主配置**：Decoder-only Transformer，约 **20M–50M parameters**；`n_layer=6–8`，`d_model=384–512`，`n_head=6–8`，`context_length=256/512`（确保 `d_model % n_head == 0`）。
- 数据：公开/许可的小型语料；建议在同一数据划分上使用 **约 10M–30M 训练 tokens 的预算上限**，**能看到验证集 loss 下降就足够**。
- 训练：AdamW，初始学习率可试 `3e-4`，warmup + decay；BF16，梯度裁剪 `1.0`，按资源选择有效 batch。采用 **最多 120 分钟 / 最多预设 tokens** 的双重停止条件。
- **必做对照**：Causal Mask 正确性单测 + train/val loss 曲线；可选对照「单头 vs 多头」或「不同位置编码」，注意保持参数/计算预算可比。
- **验收产物**：`train.py`、`config.yaml`、`loss.csv`、一张训练曲线、几条生成样本、最多一页解释。
- **不要求**：从头训练 GPT-2 124M 到收敛、复现原 Transformer 机器翻译 BLEU、同时复刻多种架构。
- **OOM / 时间不足**：降至 10M–20M 参数、context 256、减小 microbatch 或缩短 token 预算，核心结论不变。

### W03 — GPT / Scaling Laws
- **主实验**：约 **8M / 25M / 50M** 三档模型，共用相同 tokenizer、数据集、验证集、优化器策略；第一轮固定每个模型的训练 Token 预算，比较 loss、训练耗时、peak VRAM。
- 至少记录：`parameters`、`train_tokens`、`estimated_FLOPs`（说明估计公式）、`val_loss`、`elapsed_seconds`。
- **选做**：再做一个近似等计算量对照（固定 FLOPs 而非固定 tokens），讨论 Kaplan vs Chinchilla 的资源配置直觉。
- **注意**：这个教学实验**不能推出大规模 Scaling Law 的精确指数**，只需观察小尺度趋势与混杂因素。

### W04 — Training Systems
- 用同一个可快速运行的模型和数据段，对比：
  - AMP BF16 vs FP32（若 FP32 能跑得下）。
  - 关闭/开启 Gradient Checkpointing（在显存差异可观的模型上测试）。
  - 小 microbatch + 梯度累积 vs 较大 microbatch，保持**有效 batch** 尽可能一致。
  - SDPA vs 数学实现 Attention（公平比较相同输入形状）。
- 指标：峰值显存、有效 tokens/s、单 step 耗时、loss 是否正常；至少 **5 次 warm-up + 多次计时**。
- **无需**自行部署跨 A40 的数据/张量/流水线并行；能解释其通信和权衡即可。

### W05 — Post-training (SFT / LoRA / DPO)
- **主实验**：`Qwen/Qwen3-1.7B` LoRA SFT；若显存充裕可用 BF16 模型 + LoRA，若不足用 4-bit QLoRA。
- 建议数据：**约 1k–5k** 条质量可检查的指令例子，留出未见过的测试集合；训练 1–2 epochs 先看趋势，避免机械堆 epochs。
- 起点：sequence length `1024`、microbatch `1`、grad accumulation `8–16`、LoRA r `8–16`。
- 同一批测试输入比较 **原模型 vs 微调后** 的任务成功率/格式遵循率/拒答与事实错误，并记录成本。
- **选做其一即可**：
  1. `Qwen3-0.6B` + DPO，对 300–1000 对偏好样本做试验；**注意 reference model / adapter 的额外内存**；
  2. `Qwen3-4B` 4-bit QLoRA，短序列小 batch。
- **不要求** 7B/8B 全参数微调或完整 RLHF-PPO 管线。

### W06 — Reasoning
- 用同一模型（推荐 `Qwen3-1.7B`，显存允许可 `4B`）和一组 **50–100** 道可验证的数学/逻辑/代码小题，比较：
  - Direct Answer；
  - CoT / 分步提示；
  - Self-Consistency（例如 `k=3`，不要无上限采样）。
- 统一题集、随机种子和大致输出预算，记录 Accuracy、平均 Token、延迟。
- 若使用内建 Thinking 模式，**明确记录是否开启**，不要把模型原生思考和提示工程混为一谈。
- 选做：一个简单答案验证器；重点比较「多采样增益」是否值得其成本。

### W07 — Reasoning RL
- **主实验**：`Qwen3-0.6B` 在 4090 上做**严格受限**的 GRPO + LoRA（或功能等价的小规模可验证奖励训练）。
- 使用自动可判定正确性的任务（简单算术、格式约束、程序单元测试等）；训练集与 held-out 测试集分离；reward 代码先跑单测。
- 起步：短 prompt/response（例如 prompt ≤256、completion ≤256 tokens）、小 group size（2–4）、microbatch 1、短训练（如 100–300 optimizer updates 以内，可更少），**最多 120 分钟**。
- 显存不足或 rollout 太慢：降低 group size / batch / completion length；**不要自动启用多张 A40**。
- 记录训练前后成功率、reward 趋势、输出长度与奖励投机样例。若真实 GRPO 仍不合预算，可退化为**候选生成 + 自动验证 + 偏好/SFT 更新**并说明机制差异。
- **不要求**重现 DeepSeek-R1 的能力增长幅度。

### W08 — Inference / Serving / KV Cache
- 固定模型和相同输入/输出长度（例如 `Qwen3-1.7B` / `4B`），对比 PyTorch/Hugging Face 推理与单卡 vLLM（版本兼容时）。
- 测量 **Prefill TTFT、Decode tokens/s、P50/P95 latency、峰值显存、不同 batch/concurrency**；计时前进行 warm-up 与 CUDA 同步。
- 做一个 `use_cache=True/False` 的可解释小实验；允许只在小模型上展示关闭 cache 的代价。
- 可比较 BF16 与 4-bit，但要分别报告模型精度、质量和输出预算，不能把不同精度的速度差直接归因于推理引擎。
- 推理 API 默认只绑定 `127.0.0.1`，不开放公网端口。

### W09 — Context / RAG
- 主实验：同一个问答集合，至少比较 **无外部资料 / 长上下文直接拼接 / 检索后拼接** 三种方式。
- 设计信息落在开头、中间、末尾的对照；context 从 `2k/4k/8k` 逐步增加，`16k` 只在显存和模型支持时选做。
- 用已评估的小 embedding 模型、BM25 或混合检索；分离 **retrieval recall** 与 **answer correctness**。
- 至少展示 1 个「看起来 Context 更长，但实际回答更差」或明确报告未观察到该现象。
- 防止检索内容被当成可信系统指令；为下一阶段安全实验保留可复现样例。

### W10 — Long-term Memory
- 构建**跨会话**可写入、更新、检索、删除的外部记忆模块，不训练新的大模型。
- 比较「无记忆」「完整历史截断」「外部检索记忆」三种策略，关注长期任务的事实更新、时间顺序和误召回。
- 评测至少覆盖：记住新信息、旧信息变更、相互冲突的陈述、删除后不得再使用。
- 记录每次读/写记忆的 trace，避免把模型“说它记住了”当成真的写入。

### W11 — Multimodal Vision
- **主实验**：轻量 CLIP 图文检索（如 100–500 张获得许可的图片）+ 少量 VLM 图像问答。
- 可选 VLM：`Qwen/Qwen2.5-VL-3B-Instruct`（先检查实际模型可用性与当前 Transformers 支持），**先低分辨率/单张图推理**，视显存选择 BF16 或 4-bit。
- 测试：对象识别、空间关系、图表理解中的小型对照；关注图像尺寸、视觉 token 与答案质量/显存的关系。
- **不要求**多模态模型从头训练，也不要求生成视频。

### W12 — Audio / Video / Action
- 使用 Whisper tiny/base/small 中合适档位处理约 **10–30** 段短音频，报告 CER/WER（按照语言选择）。
- 对短视频做均匀抽帧（如 4/8/16 帧），复用 W11 VLM 或图像特征进行事件顺序与动作理解对照。
- 动作模块**只做离线模拟规划/JSON Action Schema**，例如 `observe → plan → action → verify`，不直接控制真实机器人。
- 如需联系已有具身实验，仅使用**明确允许的离线录像和只读轨迹样本**，不要修改运行中的实验设置。
- 重点总结时序信息丢失、感知错误如何传到行动层，而非追求 VLA 大模型训练。

### W13 — Agent Engineering
- 从单 Agent 入手，包含：工具 schema、状态持久化（如 SQLite）、重试/超时、幂等设计、任务恢复、tracing。
- 用 `Qwen3-1.7B/4B`（或合理的 API / 本地混合方案）做 10–20 个可复现的沙箱任务。
- 将 **Workflow（固定流程）** 与 **Agent（自主决策）** 做一次同题对照。
- 工具优先限制在测试目录、计算器、读取公开/样例文档；涉及网络、文件覆盖或执行命令时应限制权限并明确确认。
- 结果不只看“完成任务”，还看失败恢复、无效工具调用、总 Token 与成本。

### W14 — Agent Security / Reliability
- 复用 W13 的 Agent，在隔离环境中构建 **20 个左右**的人造 Prompt Injection / 间接注入用例，包括不可信网页文本、伪造工具输出、文件中的假指令。
- **只测试**拒绝越权工具调用、资料泄露防护、确认机制、输出约束；不访问真实账号或秘密。
- 对比「无防护」「指令与数据隔离 + 工具白名单 + 人工审批」的任务成功率与越权率。
- 增加失败记录和自动回滚/恢复的单测。**不需要为了测试安全而制造真实攻击或外联事件**。

### W15 — Continual Learning / Knowledge Editing
- 让 `Qwen3-0.6B` 用小型 LoRA 顺序学习任务 A，再学习任务 B；记录学 B 前后 A 的准确率，用来观察遗忘。
- 对照选一种：少量 replay 样本、冻结旧 adapter、外部 RAG / Memory；保持数据划分与测试一致。
- 可增加 10–30 个独立的知识更新样例，比较「更新 Prompt」「更新 Memory」「编辑参数/微调」对旧知识的影响。
- **不要求**训练通用持续学习模型；重点是弄懂遗忘与知识更新层次。

### W16 — RSI / Bounded Self-improvement
- 以 W13 的沙箱 Agent 为基础，设计**可评测且可回滚**的改进循环：
  `baseline → propose change → sandbox test → held-out eval → accept/reject → archive`。
- 候选改进可以是 Prompt、工具选择策略、workflow、技能说明或代码局部配置；**不强制修改模型权重**。
- 只迭代 2–3 轮，建立固定验证集与完全未参与搜索的最终测试集，记录每轮所有候选与拒绝原因。
- 必须有预算限制、独立评测、版本记录、回滚功能；不得让 Agent 改写评测答案或自动扩张工具权限。
- 可选使用 4090 对 `0.6B` adapter 做一轮权重更新，但这是扩展，不是核心验收要求。
- **最终重点**：系统是否在**未见过的任务上**表现更好，而不是反复刷同一个测试集的分数。

---

## 4. 共享的实验工程规范（给 Agent）

### 4.1 推荐目录组织

```text
SelfLLM/
├── README.md
├── plans/
│   └── RTX4090_EXPERIMENT_UPGRADE.md   # 本文档：也可放根目录
├── experiments/
│   ├── w02_minigpt/
│   ├── w03_scaling/
│   ├── w04_training_systems/
│   └── .../
├── configs/
│   ├── common_4090.yaml
│   └── common_5060.yaml
└── reports/
    └── WXX_summary.md
```

这是**示例布局**；如果仓库已有目录，不要为迁就示例而大规模移动文件。

### 4.2 公共配置模板

```yaml
project: LLM_Atlas_V3
active_week: W02                 # 只修改本周
preferred_gpu: RTX_4090
fallback_gpu: RTX_5060
a40_allowed: false              # 必须用户明确授权才能改成 true
seed: 42
dtype: bf16                      # 不支持时退回 fp16
attention_backend: sdpa
max_gpu_memory_gb_target: 21     # 目标，不是 CUDA 的硬限制
max_single_run_minutes: 120
smoke_test_minutes: 10
save_best_checkpoint_only: true
keep_full_training_logs: true
allow_automatic_model_scale_up: false
allow_public_server: false
```

Agent 需要把这些**策略字段**映射到实际训练脚本，而不是假设任何框架能直接识别这些 YAML key。

### 4.3 执行前检测（Linux 示例）

```bash
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    idx = torch.cuda.current_device()
    p = torch.cuda.get_device_properties(idx)
    print("device:", p.name, "total_GiB:", round(p.total_memory / 1024**3, 2))
    print("bf16_supported:", torch.cuda.is_bf16_supported())
PY
```

如存在多个 GPU，可按环境设置 `CUDA_VISIBLE_DEVICES`，**只暴露用户允许使用的卡**。

### 4.4 OOM / 环境冲突时的自动降级顺序

1. 记录报错和当前 `nvidia-smi` 状态，排除其他程序占用。
2. 降低 `micro_batch_size → 1`。
3. 降低 `max_seq_length` / 最大生成长度 / 同时生成数量。
4. 开启 gradient checkpointing（训练），或切换合理的 attention backend。
5. 改用 LoRA/QLoRA、降低 LoRA rank 或模型档位。
6. 缩小样本/迭代预算。
7. 若仍不稳定，**明确声明无法在当前资源下运行**，改用 Toy/5060 方案；不要自行调用共享服务器。

> 注意：`torch.cuda.max_memory_allocated()` 不能代表所有 GPU 进程的总占用。最终检查需要结合 `nvidia-smi`、框架缓存和运行时的真实显存。

### 4.5 每周最小交付物

只需让 Coding Agent 自动生成：

```text
experiments/wXX_xxx/
  README.md             # 一键运行命令 / 数据 / 环境
  config.yaml           # 本次真实参数
  requirements.lock     # 或 uv.lock / conda env export，选一种即可
  results.csv           # 或 metrics.json
  run.log               # 尽量保留关键日志（勿包含 token/secrets）
reports/WXX_summary.md  # 简短回答：做了什么？结果是什么？说明什么？局限是什么？
```

**用户不用手写冗长报告或算法证明。** 让 Agent 自动整理表格/绘图，用户只需检查其解释是否合理。论文阅读笔记可独立保存在原计划的目录。

### 4.6 统一评估原则

- 每个比较至少有一个明确 baseline；测试集/验证集固定，避免训练泄漏。
- 数据、模型、解码参数、上下文长度与提示模板尽量保持一致；不一致时显式注明。
- 给出 **质量 + 成本/延迟 + 显存** 三类指标中的适用项，不能只展示生成样例。
- 测速度时先热身，必要时 `torch.cuda.synchronize()`，并记录 batch size、tokens 数和并发数。
- 失败、OOM、没有观测到提升，均属于有价值的结果；**不要为了漂亮分数而盲目延长训练**。
- 本计划的精读论文与 16 周主题**仍以 LLM Atlas V3 为准**，不因换 GPU 改变文献安排。

---

## 5. 可以直接复制给 Coding Agent 的执行提示词

```text
请先阅读项目根目录的 LLM Atlas V3 计划、当前周文件夹及
RTX4090_EXPERIMENT_UPGRADE.md。

当前只执行【W02：Transformer / MiniGPT】（之后我会替换周次）。

要求：
1. 检查 RTX 4090 当前剩余显存、PyTorch/CUDA/BF16 支持；
2. 优先沿用仓库原有工程和数据，不破坏 W01；
3. 根据升级文档先实现最小 smoke test，确认正确后再做主实验；
4. 以 24GB 单卡为上限，目标峰值显存不超过约 21GB；训练预算不超过 120 分钟；
5. 保留 baseline、日志、配置、随机种子、验证集指标；
6. 自动生成 README、结果文件、简短 W02_summary.md；
7. 不擅自调用共享 A40，不运行超时训练，不扩展到别的周次；
8. 代码实现、环境依赖、图表均由你处理。我重点阅读原理与关键结论。

如果有环境不兼容、OOM、数据问题，先给出安全降级方案，
不要试图通过不断增加模型规模解决。
```

---

## 6. 参考文档（给 Agent 处理模型/训练环境时查阅）

- NVIDIA RTX 4090 规格：https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/
- PyTorch AMP：https://docs.pytorch.org/docs/stable/amp.html
- Hugging Face PEFT / 量化：https://huggingface.co/docs/peft/developer_guides/quantization
- Hugging Face TRL + PEFT：https://huggingface.co/docs/trl/peft_integration
- TRL DPO：https://huggingface.co/docs/trl/dpo_trainer
- TRL GRPO：https://huggingface.co/docs/trl/grpo_trainer
- Qwen3-0.6B：https://huggingface.co/Qwen/Qwen3-0.6B
- Qwen3-1.7B：https://huggingface.co/Qwen/Qwen3-1.7B
- Qwen3-4B：https://huggingface.co/Qwen/Qwen3-4B

**本文件的定位：升级实验可行性和研究深度，而不是把 16 周课程升级成 16 周高强度训练。**
