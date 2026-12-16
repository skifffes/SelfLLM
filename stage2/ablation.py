"""W02 ablations on the W03 byte split. All-position CE can leak the next token."""
import csv
import json
import sys
import time

from atlas import directory, dump
from .common import folder


def probe(net, pools, cfg, device):
    import torch
    import torch.nn.functional as F
    from minigpt_lab import sample
    batch, length = cfg["batch"], cfg["context"]
    scores = []
    with torch.inference_mode():
        assert not net.training
        for pool in pools:
            fixed = torch.Generator().manual_seed(cfg["split_seed"] + 1)
            rows = []
            for _ in range(cfg["eval_batches"]):
                x, y = sample([pool], [batch], length, fixed, device)
                logits = net(x)[0]
                last = F.cross_entropy(logits[:, -1], y[:, -1])
                # Every prefix, including the query at position 127, stays identical.
                altered = x.clone()
                k = length // 2
                altered[:, k:] = x.roll(1, dims=0)[:, k:]
                before = logits[:, k-1].softmax(-1)
                after = net(altered)[0][:, k-1].softmax(-1)
                tv = (before-after).abs().sum(-1).mean() / 2
                rows.append(torch.stack([last, tv]))
            scores.append(torch.stack(rows).mean(0))
    last, shift = torch.stack(scores).mean(0).tolist()
    if cfg["use_causal_mask"]:
        assert shift < 1e-5
    return dict(last_ce=last, suffix_tv=shift, examples=batch*cfg["eval_batches"]*len(pools))


def main():
    import minigpt_lab as lab
    seed, mode = int(sys.argv[1]), sys.argv[2]
    assert mode in ("baseline", "no_pos", "no_mask")
    cfg = json.loads((directory(3)/"config.json").read_text(encoding="utf8"))["profiles"]["h100"]
    cfg.update(profile="h100", seed=seed, steps=12000, eval_interval=200, log_every=200,
               use_causal_mask=mode!="no_mask", use_pos_emb=mode!="no_pos")
    shape, = [s for s in cfg["shapes"] if s[1] == 512]
    env = {}
    device = lab.device_for("h100", env)
    train, val = lab.corpus(cfg, env)
    out = folder(3, f"causal_{mode}_{seed}", dict(mode=mode, config=cfg, environment=env))
    probes = []
    def observe(net, step):
        if step in (1200, 2400, 6000, 12000):
            row = dict(step=step, **probe(net, val, cfg, device))
            probes.append(row)
            print(row, flush=True)
    with (out/"curve.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["run","step","train_loss","val_a","val_b"])
        result = lab.measure(cfg, device, train, val, shape, (16,16), ("bf16",False,1,"sdpa"),
                             time.monotonic()+680, log, None, observe=observe)
    dump(out/"metrics.json", dict(seed=seed, mode=mode, probes=probes, **result))


if __name__=="__main__":
    main()
