# 精读 · Language Models are Unsupervised Multitask Learners（GPT-2）
Radford et al., 2019 · OpenAI tech report

## 四个问题（读完必填）

1. **它解决的核心问题是什么？**
   （提示：不微调、不改结构，只靠"预测下一个 token"能不能做 zero-shot 多任务；为什么作者
   把这件事和**数据质量/多样性**绑在一起，而不是和参数量？）
   > 你的回答：

2. **它改进的是模型参数、Prompt、工具还是系统？**
   （提示：结构上相对 GPT-1 只多了 Pre-LN、初始化缩放、权重绑定、更大的 d/层数；真正的新东西
   是 WebText 的构造和 byte-level BPE。分清楚"改模型"和"改数据"。）
   > 你的回答：

3. **实验是否真的支持作者的结论？**
   （提示：摘要说的是 8/9 个数据集"state of the art on many"还是"全 SOTA"；LAMBADA 的
   last-word 提法与采样的关系；温度/top-k 的选择性展示；§4 的重复退化与数据污染 caveat。）
   > 你的回答：

4. **缩小到 toy 规模，我能复现哪一个机制？**
   （提示：Pre-LN、`0.02/sqrt(2n)` 初始化、权重绑定、字符级 vs BPE 的上下文信息量差。
   65 词表 + 1.0M 字符能验证哪几条，哪几条必然测不出来？）
   > 你的回答：

## 关键机制推导

- **`std = 0.02/sqrt(2·n_layer)` 是怎么来的？**
  （提示：残差 `x + f(x)` 每层叠加一次，若 `f` 输出方差为 v，n 层后方差 ≈ n·v；要让残差流方差
   恒定，投影的 std 应 ∝ `1/sqrt(n)`。`2n` 里的 2 来自 attn 与 MLP 两条支路。）
  > 你的推导：

- **权重绑定省多少参数、代价是什么？**
  （提示：省 `V·d`。字符级 V=65、d=512 只省 33,280；GPT-2 是 50257×768 ≈ 38.6M。绑死后
   `logits = h·E^T`，而残差流里已经带着当前 token 的 embedding —— 模型得先"抵消"它。）
  > 你的推导：

- **为什么 GPT-2 用 byte-level BPE 而不是字符级？**
  （提示：同信息量下字符级序列更长 → 同 ctx 覆盖的文本更少；BPE 还能共享拼写/子词。
   第一周实测：char 的 tokens/char=1，BPE 的 en 约 0.31–0.44。）
  > 你的推导：

## 我的实现与论文的差异

| 论文做法 | 我的做法 | 理由 | 预期后果 |
|---|---|---|---|
| byte-level BPE，V=50257 | 字符级，V≈65 | 1.0M 字符撑不起大词表；char 保证 round-trip | 同 ctx 有效上下文短 4~7 倍 |
| 1.5B 参数 / 48 层 / d=1600 | 25.25M（8×512）、49.28M（10×640） | 单卡 4090 24GB | 只能学到排版 + 局部 n-gram |
| ctx 1024 | ctx 512 | 显存与步时 | 跨句结构学不到，`no_pos` 更难拉开差距 |
| WebText 40GB / 8M 文档 | tiny_shakespeare 1.0M 字符 | 复现成本 | 20M tokens 已是 ~20 epoch，40M tokens 直接背课文 |
| `tie_weights=True` | 默认 False，`--tie` 才开 | 小词表下绑定反而更差（见证据） | 与论文相反 —— 说明"惯例"依赖规模 |
| dropout 0.1 | 0 | 欠拟合阶段正则无益 | 过拟合没抑制手段，只能 early stop |
| lr 与 warmup 按 batch 调 | 3e-4 + 100 步 warmup + 余弦到 0.1× | 总步数只有几百 | loss 与论文不同量纲，不能直接比 |

## 实测证据（本仓库）

- **初始化在字符级也成立**：tiny 30 步 loss 3.6501，起点 `ln(65)≈4.17`（`runs/smoke`）。
- **绑定在小词表上是负收益**：base 2.1317 → **2.1604**；no_mask 0.8874 → **2.3976**（`runs/base_tied`）。
  推测原因就是上面那条：残差流要先抵消当前 token，再叠目标 token，几百步学不出来。
- **参数不是瓶颈、数据是**：同预算（20M tokens）24M → 49M 只 1.5760 → 1.4949；
  49M 喂到 40M tokens 时 train 0.20 / val 2.91（best ≈ step 650）。GPT-2 那条 log-linear 曲线
  要靠 40GB 级数据撑，1.0M 字符在第 20 个 epoch 就开始 memorize。
- **"ctx 一样"不等于同一个实验**：ctx=512 字符 ≈ 512 个 token，但英文一个词 ≈ 5 字符，
  有效上下文 ≈ 100 词；GPT-2 的 1024 BPE token ≈ 700 词。数字相同，信息量差 7 倍。
- **采样是比 val loss 更灵敏的指标**：`runs/w02_49m/sample.txt` 能稳定产出
  `HENRY BOLINGBROKE:` 这类角色行，24M 更容易塌成同一句反复 —— 这个差别在 5% 的 val 差距里
  看不出来，只有看样本才看得出。

## 还没弄懂的地方
>
