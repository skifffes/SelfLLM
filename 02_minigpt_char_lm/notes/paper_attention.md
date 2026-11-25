# 精读 · Attention Is All You Need
Vaswani et al., NeurIPS 2017 · arXiv:1706.03762

## 四个问题（读完必填）

1. **它解决的核心问题是什么？**
   （提示：RNN 的时间步无法并行；任意两位置的信息路径长度 RNN 是 O(n)、self-attention 是 O(1)；
   卷积要堆层才能看到长距。别只写"提出 attention"。）
   > 你的回答：1、RNN很难并行，2、RNN长文本序列表现不好，两位置间信息长度为O(n)，对于卷积等方法而言，他需要堆叠很多层才能覆盖到间隔较大的信息。

2. **它改进的是模型参数、Prompt、工具还是系统？**
   （提示：改的是结构本身。它删掉了循环/卷积这两个归纳偏置，代价是什么？为什么在
   1.0M 字符这种小数据上，"没有归纳偏置"反而是劣势？）
   > 你的回答：他改了整个结构，沿用了Encoder和Decoder，但是直接用Attention代替了RNN，全部用注意力机制解决问题。代价见attention_problem2.md

3. **实验是否真的支持作者的结论？**
   （提示：WMT14 en-de BLEU 与训练 FLOPs 的量级差；Table 3 的 (A)(B)(C)(D)(E) 分别砍了什么；
   h=8 / d_k=64 是不是"越大越好"；这些结论在 ctx=512、8 层、字符级上还剩几条？）
   > 你的回答：自行看原文吧，具体数字不做展示。总之效果很好，训练效率高。重要结果：head不是越多越好，Q/K维度不能太小，也不是越深越好，dropout对泛化很重要，Label Smoothing 能提高 BLEU，却可能让 PPL 变差，固定位置编码和可学习位置编码，效果几乎一样

4. **缩小到 toy 规模，我能复现哪一个机制？**
   （提示：`1/sqrt(d_k)` 缩放、多头拆合（`view(B,T,h,hd).transpose(1,2)`）、加性掩码
   `masked_fill(-inf)` 后再 softmax。三者在 `src/core_gpt.py` 里各占几行。）
   > 你的回答：具体看实现吧，对于miniGPT而言就做decoder-only即可

## 关键推导（写 `attention` 之前先推）

- **为什么除以 `sqrt(d_k)`？**
  （提示：设 q、k 各分量 iid ~ N(0,1)，则 `q·k` 的方差是 `d_k`；不除的话 softmax 输入随 d_k 变宽
   → 分布趋尖 → 梯度趋 0。本项目 `d_model=512, n_head=8 → head_dim=64`。）
  > 你的推导：提示里都写了我还需要写啥吗？

- **多头的参数量为什么不涨？**
  （提示：h 个头各自 `d_k = d_model/h`，拼接后过 `W^O`；总 FLOPs 与单头 `d_model` 相同。）
  > 你的推导：提示里都写了我还需要写啥吗？

- **加性掩码为什么必须是 `-inf` 而不是 0？**
  （提示：`exp(0)=1` 会分走概率质量，`exp(-inf)=0` 才是"看不见"。本项目用 bool 掩码 +
   `masked_fill`，注意 `~mask` 的方向和 `mask[:T, :T]` 的切片。）
  > 你的推导：提示里都写了我还需要写啥吗？

## 我的实现与论文的差异

| 论文做法 | 我的做法 | 理由 | 预期后果 |
|---|---|---|---|
| Encoder-Decoder 6+6 层 | 只留 decoder 栈（小档 4 层 / 主实验 8 / 10 层） | 字符级 LM 是纯自回归，不需要 cross-attention | 参数量与 FLOPs 省一半；做不了翻译类 seq2seq |
| Post-LN：`LN(x + sublayer(x))` | Pre-LN：`x + sublayer(LN(x))`（`core_gpt.py::block_forward`） | 深层残差梯度更稳 | 数学不等价，`tests/test_core_gpt.py` 专门断言 Pre-LN ≠ Post-LN |
| 三个独立 `Linear(d,d)` 出 q/k/v | 一个 `Linear(d, 3d)` 后 `split` | 一次 GEMM、少两次 kernel launch | 数学等价，qkv 权重是同一块内存的三段 |
| 正弦位置编码（无参数） | 可学习 `nn.Embedding(n_ctx, d)` | 实现短，且 `--no-pos` 能一键消融 | 无法外推超过 n_ctx；`no_pos` 只测"没有"，没测"换一种" |
| `d_ff = 2048 = 4×d_model` | `mlp_ratio=4` | 对齐 | 一致 |
| dropout 0.1 + label smoothing 0.1 | dropout=0（全部 preset） | 1.0M 字符 + 20M tokens 本来就欠拟合，正则只会更慢 | 过拟合时缺抑制手段，只能靠 early stop |
| padding mask + causal mask | 只有 causal mask | 数据按固定 ctx 切块，没有 padding | 不能直接变长 batch 推理 |
| 训练到收敛（warmup 4000 步量级） | 100 步 warmup + 余弦到 0.1×，总共几百步 | 预算 | loss 与论文不可直接比较 |

## 实测证据（本仓库真数字）

- **形状级**：`docs/tensor_shapes.md` 中 `q@k^T` 与 `attn` 都是 `(2, 4, 8, 8)`，上三角全 0、每行和 1。
- **初始化量级**：tiny 档初始 loss 2.5339 vs `ln(12)=2.4849`，差 0.05 —— 缩放正常。
  若漏掉 `/sqrt(head_dim)`，按方差推算 logits 量级会放大约 `sqrt(64)=8` 倍，初始 loss 明显偏离
  `ln(vocab)`；这类"形状对、数值错"由 `tests/test_core_gpt.py` 逐元素对拍抓。
- **参数量核算**：每层以 `12·d²` 为主（attn 4d² + MLP 8d²）。
  8 层 ×512 = 25,165,824，加上 LN/bias/lm_head 的零头 = **25,253,376**（24M 档）；
  10 层 ×640 = 49,152,000，加零头 = **49,278,080**（49M 档）。参数 1.95 倍，val 只降 5.1%。
- **因果性是 0/1，不是强弱**：关掉 mask，24M 档 val 1.5760 → **0.0054**，小档 2.1317 → 0.8874。
  模型在位置 t 直接读 t+1 的 value 抄答案 —— 这条下界任何正常模型都到不了。
- **位置编码的证据分规模**：小档 `no_pos` 2.2395 vs base 2.1317（+0.1078，+5.1%），24M 档
  1.6979 vs 1.5760（+0.1219，+7.7%），49M 档 1.5386 vs 1.4949（+0.0437，+2.9%）。
  字符级的可分性大量来自局部 n-gram，所以小档作用弱；中档开始依赖跨句结构，掉点最多；大档能用
  「因果掩码给的可见长度」重新编码位移，差距回落 —— 不是「越大越不需要」，也不是单调衰减。
  想再放大差异得加长 ctx（512 → 1024）并训练到收敛，且补 3 seed。

## 还没弄懂的地方
>
