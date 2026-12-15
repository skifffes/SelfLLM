import torch
from torch.nn import functional as F
from minigpt_lab import device_for


def run(core, cfg, out, env, deadline):
    device = device_for(cfg["profile"], env)
    torch.manual_seed(cfg["seed"])
    n, r = cfg["train"], cfg["rank"]
    x = torch.randn(n + cfg["test"], 16, device=device)
    y = (x[:, 0] + x[:, 1] > 0).long()
    base = torch.randn(2, 16, device=device) * .1
    initial = base.clone()
    a0 = torch.randn(r, 16, device=device) * .02

    def score(weights):
        pred = F.linear(x[n:], weights).argmax(1)
        return (pred == y[n:]).float().mean().item()

    result = {"base": score(base)}
    for key in ("clean", "noisy"):
        labels = y[:n].clone()
        if key == "noisy":
            labels[::cfg["flip_every"]] ^= 1
        a = a0.clone().requires_grad_()
        b = torch.zeros(2, r, device=device, requires_grad=True)
        opt = torch.optim.Adam([a, b], lr=.03)
        for _ in range(cfg["steps"]):
            w = core.adapt(base, a, b, cfg["alpha"])
            loss = F.cross_entropy(F.linear(x[:n], w), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        assert torch.equal(base, initial)
        result[key] = score(core.adapt(base, a, b, cfg["alpha"]))
    return result
