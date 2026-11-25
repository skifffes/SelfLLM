# W04：220M 模型 + 8.7B 混合语料，单卡 4090D 长跑

W03 停在 98M / 1.6B token（3 epoch TinyStories），达到「能问答」但已经吃满语料。
W04 的目标不再是刷对话效果，而是**把参数量、语料量、训练时长一起往上推**，看单张 4090D
在无人值守条件下能走到什么位置。

## 1. 为什么数据必须换

W03 的 TinyStories 只有 536M token。1.6B 已经是 3 epoch，再往上只是重复同一批文本，
loss 不会动。所以 scale 的第一个瓶颈不是显存也不是时间，是**语料**。

W04 引入 FineWeb-Edu（`HuggingFaceTB/smollm-corpus` 的 `fineweb-edu-dedup`）作为通用英文，

| 语料 | 分片 | token | 用途 |
|---|---|---|---|
| FineWeb-Edu | 9 × 约 0.9B | **8,120M** | 通用英文能力 |
| TinyStories V2 | 1 | **537.6M** | 故事语感、对话分布 |
| 合计（唯一 token） | | **8,658M** | 预算 4B，不存在重复 epoch |

验证集独立：FineWeb 第 10 个分片抽 20M token + TinyStories valid 5.43M。

## 2. 分词器重训

W03 的 8192 BPE 是在纯故事文本上训的，对网页英文的压缩率会明显变差。
W04 在 `250MB TinyStories + 250MB FineWeb` 的**轮转混合流**上重训 BPE：

- vocab **16,384**，byte-level（永不 OOV），4 个特殊 token 不变
- FineWeb 上实测约 **4.0 chars/token**（8192 的话约 3.4）

## 3. 模型档位

| | W03 | **W04** |
|---|---|---|
| d_model | 768 | **1024** |
| 层 / 头 | 12 / 12 | **16 / 16** |
| ctx | 512 | 512 |
| vocab | 8,192 | **16,384** |
| 非 emb 参数 | 91.3M | **218.3M** |
| 总参数 | 98.0M | **235.6M** |

## 4. 实测吞吐 → 反推预算

先 profile 再定预算，不拍脑袋：

| 配置 | tok/s（稳态） | 显存 |
|---|---|---|
| 98M / b16×a3 / compile（W03） | 122k | 7.1 GB |
| **220M / b16×a3 / compile** | **57.6k** | **13.6 GB** |

注意 `tok/s` 是累计平均，含 `torch.compile` 的 40~50s 预热；看稳态要看相邻 log 的差分。
220M 稳态 57.6k 就是按 step 120→150 的差分算的。

一天 86,400 秒，留出 SFT 和余量，按 **19.2 小时** 规划：

```
19.2 h × 57.6k tok/s ≈ 4.0B token ≈ 18 token/param
```

18 tok/param 基本落在 Chinchilla 最优区间（20）附近，是这个算力下性价比最高的点。
再往 320M 走，同样 19.2h 只能喂 2B token（6 tok/param），会严重欠训练，不划算。

## 5. 混合方式

不物理拼接语料，而是让 `MixedBinDataset` 对**每个样本独立按权重抽源**：

```
--data-sources "fw_00.bin:0.0833,...,fw_08.bin:0.0833,ts.bin:0.25"
```

权重 75% FineWeb / 25% TinyStories，归一化后自动生效。好处是：

- 不需要重新编码就能调比例
- 每个 batch 内部就是混合的，不会出现「前 8 小时全是网页、后 2 小时全是故事」的分布跳变
- 9 个分片各自独立 memmap，编码可以 9 进程并行（实测 25 分钟编完 8.1B token）

## 6. 长跑工程：这次必须解决的三件事

19 小时的单卡任务，如果没有下面这些，中途挂一次就全废。

1. **断点续训 `--resume`**：`last.pt` 里存 model + optimizer + step + tokens_seen + 历史指标 +
   torch/cuda RNG。恢复后 lr 调度按全局 step 走，不会重置。
2. **原子写**：先写 `last.pt.tmp` 再 `os.replace`，写一半断电也不会毁掉上一个可用 ckpt。
3. **看门狗 `chain`**：预训练异常退出 → 30 秒后自动 `--resume` 续跑，最多 8 次；正常结束则自动接 SFT。

`--ckpt-interval 500` 意味着最多丢 500 步 × 24,576 token ≈ 12M token（约 3.5 分钟）。

## 7. 配置汇总

| 项 | 值 |
|---|---|
| 预训练 token | 4,000,000,000（时间闸 1150 min 兜底） |
| batch | 16 × accum 3 × ctx 512 = 24,576 token/step |
| 步数 | 162,760 |
| lr | 6e-4，warmup 500，cosine |
| eval / ckpt | 每 2000 步 / 每 500 步 |
| SFT | 计划 16.9M 数据 × 3.5 epoch ≈ 60M token，**实际按 40M 收（见 8.2）**，lr 1e-4 |
| SFT 监督 | 只在 assistant token 上算 loss |

## 8. 结果

### 8.1 预训练（实际）

| 项 | 计划 | 实际 |
|---|---|---|
| 步数 | 162,760 | **156,132** |
| token | 4.00B | **3.837B** |
| 墙钟 | 1150 min | **1150.1 min** |
| 停止原因 | — | **`time_budget`**（预算先到，token 差 4%） |
| 吞吐 | 57.6k tok/s | **55.6k tok/s** |
| 峰值显存 | 13.6 GB | **13.6 GB** |
| val loss | — | **9.284 → 2.4129（best @122k）→ 2.5192（末）** |

val 曲线（每 8k 步取样）：

| step | 0 | 8k | 24k | 40k | 60k | 80k | 100k | 122k | 140k | 156k |
|---|---|---|---|---|---|---|---|---|---|---|
| val | 9.284 | 3.034 | 2.936 | 2.851 | 2.548 | 2.574 | 2.653 | **2.413** | 2.501 | 2.519 |

**12 万步之后进入平台**：2.41 → 2.52 之间只是噪声波动，再无趋势性下降。
3.837B token / 218M 非 emb = **17.6 token/param**，正好落在预算点，
再往下堆 token 的边际收益 < 0.05 loss，继续跑 19 小时不值。

注意这个 2.5 与 W03 的 1.05 **不可比**：W04 验证集是 FineWeb 网页 + 故事混合，
分布熵本身高得多；能比的是「同一模型自己随 token 的下降趋势」。

### 8.2 SFT（修复 mask 后重跑）

| 项 | 值 |
|---|---|
| 步数 | 1,628 |
| token | 40.01M（16.9M 数据 × 2.4 epoch） |
| 墙钟 | 12.22 min |
| val | 1.5350 @0 → **1.1444 @1500** → 1.1716（末） |
| train loss（末） | 0.9440 |

原计划 60M token / 3.5 epoch，**实际主动降到 40M**：val 在 500 步后就压在
1.15~1.18 平走，1500 步后开始抬头，和 W03 观察到的拐点一致。
多跑 20M token 只会加 train-val gap，换不到泛化。

注意 val 集本身变了（新增 8 条 held-out 身份问法，val token 240,640 → 241,152），
所以 1.1444 与上一轮那个 1.1547 不是严格同分布对比。

### 8.3 关键缺陷：loss mask 两侧各移位一次（已修）

这是本轮**最重要的发现**，它同时解释了 W03 和 W04 的「答完不停」。

**机制。** `chat_example()` 返回的 mask 原本就左移了一位（`mask[1:] + [0]`），
语义是「预测位置 t 是否计 loss」；而 `BinDataset.sample_batch()` 又按
`mask[offsets[:, 1:]]` 取，语义是「token 位置 j 是否被监督」，本身就含一次位移。
两次位移不抵消，而是净错一格：

| y 位置 | 实际被预测的 token | 应该 | 实际 |
|---|---|---|---|
| t = P-2 | prompt 最后一个 `\n` | 0 | **1**（多监督） |
| t = P+A-2 | `<|end|>` | 1 | **0**（漏监督） |

净效果：**`<|end|>` 从未参与过 loss**，模型不可能学会停止；同时多监督了一个
prompt 末尾的换行。这和「回答正确但不肯停」的症状完全对应。

**第二个成因**：`pack()` 把 4000 token 的故事截断到 512 时，把结尾的 `<|end|>`
一起截掉了。SFT 里绝大多数故事都超长，所以即使 mask 正确，结束符也被扔掉了。

**修复。**

1. 删掉 `chat_example()` 里的 `mask[1:] + [0]`，mask 回到 token 级语义，
   位移只由 `BinDataset` 做一次。
2. `pack()` 截断时若末位不是 `<|end|>`，强制用 `<|end|>` 替换最后一位并置 mask=1。

**验证（真实数据，不是推理）。**

```
tokens 16,882,688
end_tokens 123,185   end_supervised_frac 1.0      # 修复前为 0
assistant_marker_supervised_frac 0.0              # prompt 不泄漏
overall_supervised_frac 0.8898
```

新增 `tests/test_sft_loss_mask.py`，5 项全过，其中一项专门**验证旧的
double-shift 实现会被这些断言抓住**（否则测试就是空转）：

```
PASS  chat_example mask is token-aligned and ends on <|end|>
PASS  dataset window supervises <|end|> only
PASS  old double-shifted mask is caught by the probe
PASS  BinDataset.sample_batch end-to-end
PASS  pack keeps <|end|> when truncating
```

代价：只需重新生成 SFT 数据（约 1 分钟）+ 12 分钟 SFT，**不需要重跑预训练**。

### 8.4 实测对话（修复后）

同一批 7 个 prompt：

| prompt | 修复前 | **修复后** |
|---|---|---|
| `Who are you?` | 完整句，但答完继续编故事 | 完整句，**答完即停** |
| `What is your name?` | 同上 | 同上，**停** |
| `How are you today?` | 命中但不收尾 | "I am doing well, thank you!"，**停** |
| 写猫的故事 | 继续漂移 | 正常生成，到 90 token 截断 |
| `What is a cat?` | 定义后继续编故事 | 定义完，**停** |
| `What is two plus two?` | "cannot do math" 后漂移 | "I cannot do math well. I am a very small model."，**停** |
| `Explain why the sky is blue.` | 答不出，漂移 | "The sky is blue. It is the color of the earth."（内容错，但**句式收住了**） |

**泛化检验。** 之前身份问答被重复 357 份、且 val 只放故事，所以「学会了身份」
不等于「能泛化到新问法」。这次把 8 个**训练中从未出现**的问法放进了 val
（`IDENTITY_HOLDOUT`，构建时会断言不泄漏进训练集），实测：

| 未见问法 | 结果 |
|---|---|
| `Tell me who you are.` | 命中 |
| `May I ask your name?` | 命中 |
| `Who am I speaking with?` | 命中（措辞与训练集差异很大） |
| `What sort of program are you?` | 命中 |
| `Is MiniGPT a person?` | 命中（拒绝类答案正确） |
| `Are you self-aware.` | 命中（拒绝类答案正确） |
| `Do you have an identity?` | 答了 no body/no feelings，语义相近但错配 |
| `Describe yourself in one sentence.` | 完全失败，讲了个故事 |

**6/8**。这是 W04 里唯一一处真正证明「不是背模板」的证据。
剩下两个失败说明模型学到的是「问题里有身份词 → 吐身份答案」的表面关联，
而不是理解「describe yourself」这个指令。

### 8.5 工程事故：chain 的 SFT 段路径写错

预训练 15:12 正常收敛退出，chain 立即进 SFT，然后秒挂：

```
FileNotFoundError: /root/data/llm_w04/data/sft/sft_train.bin
```

原因：`prepare_w04.py` 传给 `build_sft` 的前缀是 `$D/sft`，`pack` 实际写
`$D/sft_train.bin`；而 `run_w04.sh` 的 sft 分支写的是 `$D/sft/sft_train.bin`，
多了一层目录。预训练跑通、SFT 一秒钟都没跑。

教训：**chain 的每一段都要单独 smoke test**，最后一段最容易在「前面都成功」的
假象里烂掉。已修正路径，SFT 补跑成功。

### 8.6 对 W03 结论的订正

`W03_chat_90m.md` 把「不会停」归因为「身份答案只有一句、重复 344 份、没学到
`<|end|>`」。**这个归因不完整**：W03 用的是同一个 `chat_example()`，
所以它同样从未监督过 `<|end|>`。数据重复是次要因素，mask 位移才是主因。

### 8.7 下一步（W05 的输入）

1. **SFT 数据量扩到 100M+**：16.9M 相对 236M 模型太小，2.4 epoch 就过拟合。
2. **加算术/推理样本**，而不是教它说"我不会"——「不会数学」是数据写死的，
   不是能力不足。
3. **指令理解**：`Describe yourself in one sentence.` 这类失败说明模型只学了
   关键词映射，需要更多同义/组合指令覆盖。
4. 预训练侧继续应扩到 8B token 或上 320M + 更长墙钟；当前 4B/220M 已把这套
   语料吃满。
