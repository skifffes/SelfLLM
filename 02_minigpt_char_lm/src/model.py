"""Decoder-only MiniGPT written in plain PyTorch.

Every block is deliberately explicit (no F.scaled_dot_product_attention, no
nn.MultiheadAttention) so the Q/K/V split, the causal mask and the residual
grid stay readable, and so the two ablations of experiment 1 -- dropping the
causal mask and dropping positional embeddings -- are one boolean each.

This file only does the "assembly": Linear/Embedding wiring, residual grid,
loss, sampling. The three interesting pieces live in `core_gpt.py`:

    build_causal_mask / attention / block_forward

`E1_CORE=reference` switches them to the known-good implementation in
`core_gpt_reference.py` (that is what produced the numbers in README).
"""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

_CORE = os.environ.get("E1_CORE", "student").strip().lower()
if _CORE == "reference":
    from core_gpt_reference import attention, block_forward, build_causal_mask
else:
    from core_gpt import attention, block_forward, build_causal_mask


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_head, n_ctx, dropout=0.0, use_causal_mask=True):
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.use_causal_mask = use_causal_mask

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        mask = build_causal_mask(n_ctx)
        self.register_buffer("mask", mask.view(1, 1, n_ctx, n_ctx), persistent=False)

    def forward(self, x, return_attn=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        mask = self.mask if self.use_causal_mask else None

        # 核心 1+2：mask 的构造在 build_causal_mask，打分/掩码/softmax/合头在 attention
        y, att = attention(q, k, v, self.n_head, mask, self.attn_drop)
        y = self.resid_drop(self.proj(y))
        if return_attn:
            return y, att
        return y


class MLP(nn.Module):
    def __init__(self, d_model, ratio=4, dropout=0.0):
        super().__init__()
        self.fc = nn.Linear(d_model, ratio * d_model)
        self.proj = nn.Linear(ratio * d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Pre-LN residual block: x + Attn(LN(x)), then x + MLP(LN(x))."""

    def __init__(self, d_model, n_head, n_ctx, dropout=0.0, mlp_ratio=4, use_causal_mask=True):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_head, n_ctx, dropout, use_causal_mask)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, mlp_ratio, dropout)

    def forward(self, x):
        # 核心 3：Pre-LN 的残差接线在 block_forward 里
        return block_forward(x, self.ln1, self.attn, self.ln2, self.mlp)


class MiniGPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        n_ctx=256,
        d_model=256,
        n_head=8,
        n_layer=4,
        dropout=0.0,
        mlp_ratio=4,
        use_pos_emb=True,
        use_causal_mask=True,
        tie_weights=False,
    ):
        super().__init__()
        self.n_ctx = n_ctx
        self.use_pos_emb = use_pos_emb
        self.use_causal_mask = use_causal_mask

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(n_ctx, d_model) if use_pos_emb else None
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_head, n_ctx, dropout, mlp_ratio, use_causal_mask) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        self.apply(self._init_weights)
        # GPT-2 style scaled init on residual projections
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))
        # GPT-2 style tying: lm_head shares the token embedding matrix.
        # Off by default here — at char level (vocab=65) tying fights the residual stream
        # that already carries the current token identity, see README "观察与失败分析".
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, return_attn=False, loss_mask=None):
        """loss_mask (optional): [B, T] float, 1.0 = this position counts towards the loss.

        SFT uses it to train only on assistant tokens; pretraining leaves it None.
        """
        B, T = idx.shape
        assert T <= self.n_ctx, f"sequence length {T} exceeds n_ctx {self.n_ctx}"

        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(T, device=idx.device)
            x = x + self.pos_emb(pos)
        x = self.drop(x)

        attn_maps = []
        for block in self.blocks:
            if return_attn:
                h = block.ln1(x)
                a_out, att = block.attn(h, return_attn=True)
                attn_maps.append(att)
                x = x + a_out
                x = x + block.mlp(block.ln2(x))
            else:
                x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            if loss_mask is None:
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
            else:
                per_token = F.cross_entropy(
                    logits.view(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
                )
                m = loss_mask.reshape(-1).float()
                loss = (per_token * m).sum() / m.sum().clamp(min=1.0)

        if return_attn:
            return logits, loss, attn_maps
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, stop_token=None):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.n_ctx :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                kth = torch.topk(logits, k, dim=-1).values[:, -1].unsqueeze(-1)
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if stop_token is not None and (next_id == stop_token).all():
                break
        return idx

    def num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if self.pos_emb is not None:
                n -= self.pos_emb.weight.numel()
        return n
