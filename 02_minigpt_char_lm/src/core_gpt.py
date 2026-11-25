"""===== 你要写的核心代码（W02 练习版）=====

MiniGPT 里最核心、也最容易写错的三块被抽到这里，其余代码（Linear/Embedding
组装、训练循环、采样、形状文档）都已经写好并且能跑：

  1. build_causal_mask   因果掩码：为什么必须填 -inf 而不是 0
  2. attention           多头缩放点积注意力：拆头 / 缩放 / mask / softmax / 合头
  3. block_forward       Pre-LN 残差接线：x + Attn(LN(x)) 与 x + MLP(LN(x))

填完这三个函数，`python src/train.py ...` 就整条链路可跑。

规则
  - 签名和返回形状不要改，`src/model.py` 和 `tests/` 都按这个签名调用。
  - 不许调用 `F.scaled_dot_product_attention` / `nn.MultiheadAttention`
    （一行调用就绕过了这次练习）。
  - 写完依次跑：
        python tests/test_core_gpt.py   # 和参考实现逐元素比对（形状 + 数值）
        python tests/test_mask.py       # 因果性 / 前缀不变性 / 反向探针
        python src/shapes.py            # 生成 docs/tensor_shapes.md，看 upper triangle 是否为 0

想先看答案：`src/core_gpt_reference.py`（建议写完再看，或者干脆删掉）。
想直接跑已记录的实验结果（24M / 49M 那批数字）：
        Linux/macOS   W02_CORE=reference python src/train.py ...
        Windows       $env:W02_CORE="reference"; python src/train.py ...
"""

import math

import torch
import torch.nn.functional as F


def build_causal_mask(n_ctx, device=None):
    """返回 bool 张量，形状 [n_ctx, n_ctx]，True = 「位置 i 可以看位置 j」。

    提示
      - 因果 = 只能看自己和左边 → 下三角（含对角线）。
      - `torch.tril(torch.ones(n_ctx, n_ctx, dtype=torch.bool, device=device))`。
      - 返回后 `model.py` 会 `.view(1, 1, n_ctx, n_ctx)` 再 register_buffer，
        所以这里只要 2 维就行。
      - 常见 bug：用 `1 - mask` 得到整型而不是 bool；用 `triu(diagonal=1)` 方向反了。
    """
    return torch.tril(torch.ones(n_ctx, n_ctx, dtype=torch.bool, device=device))


def attention(q, k, v, n_head, mask=None, attn_drop=None):
    """多头自注意力。q/k/v: [B, T, C]（C = n_head * head_dim）→ 返回 (y, att)。

    参数
      - mask: 形状 [1, 1, n_ctx, n_ctx] 的 bool（True=可见），或 None（no_mask 消融）
      - attn_drop: nn.Dropout 或 None
    返回
      - y:   [B, T, C]
      - att: [B, n_head, T, T] 的注意力权重（shapes.py / test_mask.py 要检查它）

    步骤（Vaswani 2017 §3.2.1）
      1. 拆头：(B,T,C) -> view(B,T,n_head,head_dim) -> transpose(1,2) -> (B,n_head,T,head_dim)
      2. 打分：q @ k.transpose(-2,-1) / sqrt(head_dim)      -> (B,n_head,T,T)
      3. 掩码：mask 不为 None 时 att.masked_fill(~mask[:, :, :T, :T], float("-inf"))；
         这里用 `-inf` 而不是 0 —— softmax 之前填 0 只是「压低」而不是「禁止」。
      4. att = F.softmax(att, dim=-1)；再按需过 attn_drop
      5. y = att @ v -> (B,n_head,T,head_dim) -> transpose(1,2) -> .contiguous()
         -> view(B,T,C)；合头前必须 contiguous，否则 view 会报 stride 错误。
    """
    B, T, C = q.shape
    head_dim = C // n_head

    q = q.view(B, T, n_head, head_dim).transpose(1, 2)
    k = k.view(B, T, n_head, head_dim).transpose(1, 2)
    v = v.view(B, T, n_head, head_dim).transpose(1, 2)

    att = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
    if mask is not None:
        att = att.masked_fill(~mask[:, :, :T, :T], float("-inf"))
    att = F.softmax(att, dim=-1)
    if attn_drop is not None:
        att = attn_drop(att)

    y = att @ v
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    return y, att


def block_forward(x, ln1, attn, ln2, mlp):
    """Pre-LN 残差块。x: [B, T, C] → [B, T, C]。

    提示
      - Post-LN: x = LN(x + Attn(x))，原始 Transformer 的写法，训练更不稳。
      - Pre-LN : x = x + Attn(LN(x))，GPT-2 起的主流写法。
      - 第二个子层同理：x = x + MLP(LN(x))。
      - 关键点：残差加法发生在 LayerNorm **外面**，这就是那条「梯度高速公路」。
    """
    x = x + attn(ln1(x))
    x = x + mlp(ln2(x))
    return x
