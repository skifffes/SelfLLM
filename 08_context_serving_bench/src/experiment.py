import time
import torch
from torch.nn.functional import scaled_dot_product_attention as attention
from minigpt_lab import device_for


def run(core, cfg, out, env, deadline):
    device = device_for(cfg["profile"], env)
    torch.manual_seed(cfg["seed"])

    def clock():
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    rows = []
    for length in cfg["lengths"]:
        steps = cfg["decode"]
        q, k, v = torch.randn(3, 1, 4, length + steps, 32, device=device)
        for cached in (False, True):
            times, prefill = [], []
            for rep in range(cfg["warmup"] + cfg["repeats"]):
                t0 = clock()
                attention(q[:, :, :length], k[:, :, :length], v[:, :, :length], is_causal=True)
                t1 = clock()
                output = []
                for end in range(length + 1, length + steps + 1):
                    query = q[:, :, end - 1:end] if cached else q[:, :, :end]
                    y = attention(query, k[:, :, :end], v[:, :, :end], is_causal=not cached)
                    output.append(y[:, :, -1:].clone())
                t2 = clock()
                if rep >= cfg["warmup"]:
                    times.append(1000 * (t2 - t1))
                    prefill.append(1000 * (t1 - t0))
            if cached:
                torch.testing.assert_close(torch.cat(output, 2), expected, atol=1e-5, rtol=1e-4)
            else:
                expected = torch.cat(output, 2)
            rows.append(dict(length=length, cached=cached, prefill_ms=core.percentile(prefill, .5),
                             decode_p50_ms=core.percentile(times, .5),
                             decode_p95_ms=core.percentile(times, .95)))
    return rows
