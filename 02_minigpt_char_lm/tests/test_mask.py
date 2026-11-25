"""Causal mask correctness tests (no pytest needed: `python tests/test_mask.py`).

RTX4090_EXPERIMENT_UPGRADE.md §3 W02 lists "Causal Mask 正确性单测" as required.
Three checks:
  1. attention weights are strictly lower-triangular and each row sums to 1;
  2. logits at position t never depend on tokens at position > t;
  3. the same probe *does* detect a difference when the mask is removed,
     i.e. the test is not vacuously true.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import torch  # noqa: E402

from model import MiniGPT, MultiHeadSelfAttention  # noqa: E402

FAILED = []


def check(name, fn):
    try:
        fn()
        print(f"PASS  {name}")
    except NotImplementedError as exc:
        FAILED.append(name)
        print(f"SKIP  {name}: {exc}")
    except AssertionError as exc:
        FAILED.append(name)
        print(f"FAIL  {name}: {exc}")


def test_attention_is_lower_triangular():
    torch.manual_seed(0)
    attn = MultiHeadSelfAttention(d_model=64, n_head=4, n_ctx=32)
    x = torch.randn(2, 16, 64)
    _, a = attn(x, return_attn=True)
    upper = torch.triu(a, diagonal=1)
    assert upper.abs().max().item() == 0.0, f"future attention leaked, max={upper.abs().max().item():.3e}"
    row_sum = a.sum(-1)
    assert torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-6), "attention rows must sum to 1"


def test_prefix_logits_ignore_future_tokens():
    torch.manual_seed(0)
    m = MiniGPT(vocab_size=17, n_ctx=16, d_model=32, n_head=4, n_layer=2).eval()
    idx = torch.randint(0, 17, (1, 12))
    other = idx.clone()
    other[0, 8:] = (idx[0, 8:] + 5) % 17
    with torch.no_grad():
        a, _ = m(idx)
        b, _ = m(other)
    delta = (a[:, :8] - b[:, :8]).abs().max().item()
    assert delta < 1e-6, f"prefix logits changed when only tokens >=8 changed (max diff {delta:.3e})"


def test_probe_catches_missing_mask():
    """Sanity check on the probe itself: without the mask the prefix must move."""
    torch.manual_seed(0)
    m = MiniGPT(vocab_size=17, n_ctx=16, d_model=32, n_head=4, n_layer=2, use_causal_mask=False).eval()
    idx = torch.randint(0, 17, (1, 12))
    other = idx.clone()
    other[0, 8:] = (idx[0, 8:] + 5) % 17
    with torch.no_grad():
        a, _ = m(idx)
        b, _ = m(other)
    delta = (a[:, :8] - b[:, :8]).abs().max().item()
    assert delta > 1e-3, "probe failed to detect a bidirectional model -- test would be vacuous"


def test_loss_shapes():
    torch.manual_seed(0)
    m = MiniGPT(vocab_size=17, n_ctx=16, d_model=32, n_head=4, n_layer=2)
    x = torch.randint(0, 17, (3, 16))
    logits, loss = m(x, x)
    assert tuple(logits.shape) == (3, 16, 17), logits.shape
    assert loss.dim() == 0 and loss.item() > 0


if __name__ == "__main__":
    check("attention weights lower-triangular", test_attention_is_lower_triangular)
    check("prefix logits independent of future", test_prefix_logits_ignore_future_tokens)
    check("probe detects bidirectional leak", test_probe_catches_missing_mask)
    check("logits/loss shapes", test_loss_shapes)
    if FAILED:
        print(f"\n{len(FAILED)} test(s) failed: {FAILED}")
        print("提示: 若原因是 core_gpt.py 的三个 TODO，先把它写完；")
        print("      或 W02_CORE=reference python tests/test_mask.py 直接跑参考实现。")
        sys.exit(1)
    print("\nall causal-mask tests passed")
