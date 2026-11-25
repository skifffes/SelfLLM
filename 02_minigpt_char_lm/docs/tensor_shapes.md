# MiniGPT tensor shapes

配置: B=2, T=8, d_model=32, n_head=4, head_dim=8, n_layer=2, vocab=12

## 前向传播

| 张量 | 形状 |
|---|---|
| `input idx` | `(2, 8)` |
| `tok_emb(idx)` | `(2, 8, 32)` |
| `pos_emb(arange T)` | `(8, 32)` |
| `x after emb + pos` | `(2, 8, 32)` |
| `qkv(x)` | `(2, 8, 96)` |
| `split -> q / k / v` | `(2, 8, 32) each` |
| `q.view -> transpose` | `(2, 4, 8, 8)` |
| `q @ k^T` | `(2, 4, 8, 8)` |
| `/ sqrt(head_dim)` | `(2, 4, 8, 8)` |
| `masked_fill + softmax` | `(2, 4, 8, 8)` |
| `att @ v` | `(2, 4, 8, 8)` |
| `transpose + view` | `(2, 8, 32)` |
| `MLP hidden (4x)` | `(2, 8, 128)` |
| `ln_f(x)` | `(2, 8, 32)` |
| `lm_head(x)` | `(2, 8, 12)` |
| `loss (targets)` | `scalar` |

## 真实运行校验

- logits: `(2, 8, 12)`
- loss: `2.5339` (expected ln(12) = 2.4849 at init)
- attention map (per layer): `(2, 4, 8, 8)`
- causal check: upper triangle of attn is all zero -> `True`

## 参数表

| 参数 | 形状 | 数量 |
|---|---|---|
| `tok_emb.weight` | `(12, 32)` | 384 |
| `pos_emb.weight` | `(8, 32)` | 256 |
| `blocks.0.ln1.weight` | `(32,)` | 32 |
| `blocks.0.ln1.bias` | `(32,)` | 32 |
| `blocks.0.attn.qkv.weight` | `(96, 32)` | 3,072 |
| `blocks.0.attn.qkv.bias` | `(96,)` | 96 |
| `blocks.0.attn.proj.weight` | `(32, 32)` | 1,024 |
| `blocks.0.attn.proj.bias` | `(32,)` | 32 |
| `blocks.0.ln2.weight` | `(32,)` | 32 |
| `blocks.0.ln2.bias` | `(32,)` | 32 |
| `blocks.0.mlp.fc.weight` | `(128, 32)` | 4,096 |
| `blocks.0.mlp.fc.bias` | `(128,)` | 128 |
| `blocks.0.mlp.proj.weight` | `(32, 128)` | 4,096 |
| `blocks.0.mlp.proj.bias` | `(32,)` | 32 |
| `blocks.1.ln1.weight` | `(32,)` | 32 |
| `blocks.1.ln1.bias` | `(32,)` | 32 |
| `blocks.1.attn.qkv.weight` | `(96, 32)` | 3,072 |
| `blocks.1.attn.qkv.bias` | `(96,)` | 96 |
| `blocks.1.attn.proj.weight` | `(32, 32)` | 1,024 |
| `blocks.1.attn.proj.bias` | `(32,)` | 32 |
| `blocks.1.ln2.weight` | `(32,)` | 32 |
| `blocks.1.ln2.bias` | `(32,)` | 32 |
| `blocks.1.mlp.fc.weight` | `(128, 32)` | 4,096 |
| `blocks.1.mlp.fc.bias` | `(128,)` | 128 |
| `blocks.1.mlp.proj.weight` | `(32, 128)` | 4,096 |
| `blocks.1.mlp.proj.bias` | `(32,)` | 32 |
| `ln_f.weight` | `(32,)` | 32 |
| `ln_f.bias` | `(32,)` | 32 |
| `lm_head.weight` | `(12, 32)` | 384 |

总计（含 embedding）: 26,496
非 embedding 参数: 25,856
