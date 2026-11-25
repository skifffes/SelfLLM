"""参考答案：`src/core_gpt.py` 里三个核心函数的完整实现。

用途有两个：
  1. `W02_CORE=reference` 时让 `model.py` 走这份实现，复现 README 里 24M/49M 的结果；
  2. `tests/test_core_gpt.py` 用它和你写的版本逐元素比对。

建议：先自己写 `core_gpt.py`，测试全绿之后再回来对答案。
"""

import math

import torch
import torch.nn.functional as F


def build_causal_mask(n_ctx, device=None):
    return torch.tril(torch.ones(n_ctx, n_ctx, dtype=torch.bool, device=device))


def attention(q, k, v, n_head, mask=None, attn_drop=None):
    B, T, C = q.shape
    head_dim = C // n_head

    q = q.view(B, T, n_head, head_dim).transpose(1, 2)   # (B, nh, T, hd)
    k = k.view(B, T, n_head, head_dim).transpose(1, 2)
    v = v.view(B, T, n_head, head_dim).transpose(1, 2)

    att = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)  # (B, nh, T, T)
    if mask is not None:
        att = att.masked_fill(~mask[:, :, :T, :T], float("-inf"))
    att = F.softmax(att, dim=-1)
    if attn_drop is not None:
        att = attn_drop(att)

    y = att @ v                                          # (B, nh, T, hd)
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    return y, att


def block_forward(x, ln1, attn, ln2, mlp):
    x = x + attn(ln1(x))
    x = x + mlp(ln2(x))
    return x
