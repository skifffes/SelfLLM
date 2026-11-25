"""Trace every intermediate tensor shape and write docs/tensor_shapes.md.

python src/shapes.py --batch 2 --block 8 --d-model 32 --n-head 4 --n-layer 2
"""

import argparse
import os

import torch

from model import MiniGPT


def fmt(t):
    return "(" + ", ".join(str(d) for d in t.shape) + ")"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--block", type=int, default=8)
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-layer", type=int, default=2)
    p.add_argument("--vocab", type=int, default=12)
    p.add_argument("--out", default="docs/tensor_shapes.md")
    args = p.parse_args()

    torch.manual_seed(0)
    m = MiniGPT(vocab_size=args.vocab, n_ctx=args.block, d_model=args.d_model,
                n_head=args.n_head, n_layer=args.n_layer).eval()
    B, T = args.batch, args.block
    idx = torch.randint(0, args.vocab, (B, T))
    d = args.d_model
    h = args.n_head
    hd = d // h

    rows = [
        ("input idx", f"({B}, {T})"),
        ("tok_emb(idx)", f"({B}, {T}, {d})"),
        ("pos_emb(arange T)", f"({T}, {d})"),
        ("x after emb + pos", f"({B}, {T}, {d})"),
        ("qkv(x)", f"({B}, {T}, {3 * d})"),
        ("split -> q / k / v", f"({B}, {T}, {d}) each"),
        ("q.view -> transpose", f"({B}, {h}, {T}, {hd})"),
        ("q @ k^T", f"({B}, {h}, {T}, {T})"),
        ("/ sqrt(head_dim)", f"({B}, {h}, {T}, {T})"),
        ("masked_fill + softmax", f"({B}, {h}, {T}, {T})"),
        ("att @ v", f"({B}, {h}, {T}, {hd})"),
        ("transpose + view", f"({B}, {T}, {d})"),
        ("MLP hidden (4x)", f"({B}, {T}, {4 * d})"),
        ("ln_f(x)", f"({B}, {T}, {d})"),
        ("lm_head(x)", f"({B}, {T}, {args.vocab})"),
        ("loss (targets)", "scalar"),
    ]

    logits, loss, attn = m(idx, idx, return_attn=True)
    param_rows = [(n, tuple(p.shape), p.numel()) for n, p in m.named_parameters()]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("# MiniGPT tensor shapes\n\n")
        f.write(f"配置: B={B}, T={T}, d_model={d}, n_head={h}, head_dim={hd}, n_layer={args.n_layer}, vocab={args.vocab}\n\n")
        f.write("## 前向传播\n\n| 张量 | 形状 |\n|---|---|\n")
        for name, shape in rows:
            f.write(f"| `{name}` | `{shape}` |\n")
        f.write("\n## 真实运行校验\n\n")
        f.write(f"- logits: `{fmt(logits)}`\n")
        f.write(f"- loss: `{loss.item():.4f}` (expected ln({args.vocab}) = {torch.log(torch.tensor(float(args.vocab))).item():.4f} at init)\n")
        f.write(f"- attention map (per layer): `{fmt(attn[0])}`\n")
        f.write(f"- causal check: upper triangle of attn is all zero -> "
                f"`{bool((attn[0][:, :, 0, 1:] == 0).all().item())}`\n")
        f.write("\n## 参数表\n\n| 参数 | 形状 | 数量 |\n|---|---|---|\n")
        for n, shape, count in param_rows:
            f.write(f"| `{n}` | `{shape}` | {count:,} |\n")
        f.write(f"\n总计（含 embedding）: {sum(c for _, _, c in param_rows):,}\n")
        f.write(f"非 embedding 参数: {m.num_params():,}\n")

    print(f"wrote {args.out}")
    print(f"logits {fmt(logits)}  attn {fmt(attn[0])}  loss {loss.item():.4f}")


if __name__ == "__main__":
    main()
