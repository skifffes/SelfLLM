"""练习自测：把你写的 src/core_gpt.py 和参考答案 src/core_gpt_reference.py 对拍。

用法
    python tests/test_core_gpt.py

- 你还没开始写（抛 NotImplementedError）时，脚本会打印 SKIP 并以 0 退出；
- 写完但写错时，逐项报错并以 1 退出；
- 全绿说明三块核心实现与参考实现数值一致（atol=1e-6）。

注意：这里只比数值等价，不证明你理解了「为什么」。因果性/前缀不变性请再跑
tests/test_mask.py，它会用行为探针验证 mask 真的挡住了未来。
"""

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import core_gpt as student  # noqa: E402
import core_gpt_reference as ref  # noqa: E402

torch.manual_seed(0)
FAILED = []


def check(name, cond, detail=""):
    if cond:
        print(f"[ok]   {name}")
    else:
        print(f"[FAIL] {name} {detail}")
        FAILED.append(name)


def main():
    B, T, nh, d = 2, 6, 3, 24

    # ---------- 1. causal mask ----------
    m = student.build_causal_mask(T)
    check("mask.shape", tuple(m.shape) == (T, T), f"got {tuple(m.shape)}")
    check("mask.dtype is bool", m.dtype == torch.bool, f"got {m.dtype}")
    check("mask == reference", torch.equal(m, ref.build_causal_mask(T)))
    check("mask allows self (diagonal True)", bool(m.diagonal().all()))
    check("mask blocks future (strict upper False)",
          bool((~m.triu(1)).all()))

    # ---------- 2. attention ----------
    q, k, v = (torch.randn(B, T, d) for _ in range(3))
    mask4 = m.view(1, 1, T, T)

    y_s, att_s = student.attention(q, k, v, nh, mask4)
    y_r, att_r = ref.attention(q, k, v, nh, mask4)
    check("attn.out.shape", tuple(y_s.shape) == (B, T, d), f"got {tuple(y_s.shape)}")
    check("attn.map.shape", tuple(att_s.shape) == (B, nh, T, T), f"got {tuple(att_s.shape)}")
    check("attn.map == reference", torch.allclose(att_s, att_r, atol=1e-6))
    check("attn.out == reference", torch.allclose(y_s, y_r, atol=1e-6))
    check("softmax rows sum to 1",
          torch.allclose(att_s.sum(-1), torch.ones(B, nh, T), atol=1e-5))
    check("no attention to the future", bool((att_s.triu(1) == 0).all()))

    # no_mask 分支：不做掩码时必须和参考一致，且能看到未来（否则 mask 逻辑写成了常数）
    y_s2, att_s2 = student.attention(q, k, v, nh, None)
    y_r2, att_r2 = ref.attention(q, k, v, nh, None)
    check("attn.no_mask == reference", torch.allclose(att_s2, att_r2, atol=1e-6))
    check("no_mask sees future", bool((att_s2.triu(1) > 0).any()))

    # T 小于缓冲区长度时，mask 要被切片（训练最后一批短序列会踩到）
    short = 4
    y_s3, _ = student.attention(q[:, :short], k[:, :short], v[:, :short], nh, mask4)
    y_r3, _ = ref.attention(q[:, :short], k[:, :short], v[:, :short], nh, mask4)
    check("attn.short_seq == reference", torch.allclose(y_s3, y_r3, atol=1e-6))

    # ---------- 3. Pre-LN block ----------
    from model import Block  # noqa: E402  (import 时才决定 W02_CORE 后端)

    block = Block(d_model=d, n_head=nh, n_ctx=T, dropout=0.0)
    x = torch.randn(B, T, d)
    with torch.no_grad():
        got = block(x)
        want = ref.block_forward(x, block.ln1, block.attn, block.ln2, block.mlp)
    check("block.shape", tuple(got.shape) == (B, T, d), f"got {tuple(got.shape)}")
    check("block == reference", torch.allclose(got, want, atol=1e-6))

    # Pre-LN 与 Post-LN 的差别应该能被测出来（防止把 LN 挪到残差外面还“碰巧”过）
    post_ln = block.ln1(x + block.attn(x))
    pre_ln = x + block.attn(block.ln1(x))
    check("pre-LN != post-LN", not torch.allclose(post_ln, pre_ln, atol=1e-4))


def run():
    try:
        main()
    except NotImplementedError as e:
        print(f"\n[SKIP] {e}")
        print("       先把 src/core_gpt.py 的三个 TODO 填上，再回来跑这个测试。")
        print("       只想跑通已记录的实验（不写代码）：W02_CORE=reference python src/train.py ...")
        return 0

    if FAILED:
        print(f"\n{len(FAILED)} 项未通过: {', '.join(FAILED)}")
        return 1
    print("\n全部通过：你的实现和参考实现数值一致。下一步跑 python tests/test_mask.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
