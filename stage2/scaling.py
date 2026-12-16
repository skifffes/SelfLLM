"""W02-04. Keep the original W03 split, optimizer and evaluation, extend duration 10x."""
import csv
import json
import sys
import time

from atlas import directory, dump, load


EXTRA = ["pg98","pg1661","pg84","pg74","pg11"]


def expand(train, val, cfg, env, percent):
    import torch
    import minigpt_lab as lab
    extra, _ = lab.corpus(dict(cfg, sources=EXTRA), env)
    joined = torch.cat(extra)
    # Any 256-byte exact match contains at least one aligned 128-byte block.
    holdout = [bytes(pool.tolist()) for pool in val]
    raw = bytes(joined.tolist())
    for block in range(0,len(raw)-127,128):
        if any(raw[block:block+128] in doc for doc in holdout):
            raise ValueError("Review possible validation overlap")
    cfg.update(extra_sources=EXTRA,extra_percent=percent)
    n = cfg["batch"]*percent//100
    count = (cfg["batch"]-n)//2
    return [*train,joined], (count,count,n)


def main():
    import torch
    import minigpt_lab as lab
    seed, ratio, width = map(int, sys.argv[1:4])
    mode = sys.argv[4] if len(sys.argv)>4 else "curve"
    folder = directory(3)
    cfg = json.loads((folder/"config.json").read_text(encoding="utf8"))["profiles"]["h100"]
    cfg.update(profile="h100", seed=seed, steps=12000, eval_interval=200, log_every=200)
    settings = {"curve":(0.,.01), "drop10":(.1,.01), "drop20":(.2,.01), "decay":(0.,.1)}
    if mode in ("extra25","extra50","extra75"):
        cfg["dropout"],cfg["weight_decay"] = settings["curve"]
    else:
        cfg["dropout"],cfg["weight_decay"] = settings[mode]
    shape, = [s for s in cfg["shapes"] if s[1] == width]
    counts = load(folder/"src/core_reference.py").mixture(cfg["batch"], ratio/100)
    env = {}
    device = lab.device_for("h100", env)
    train, val = lab.corpus(cfg, env)
    if mode.startswith("extra"):
        assert ratio==50 and width==512
        train,counts = expand(train,val,cfg,env,int(mode[5:]))
    env.update(train_bytes=[len(x) for x in train], val_bytes=[len(x) for x in val])
    out = folder/"outputs/stage02"/f"{mode}_{seed}_{ratio}_{width}"
    out.mkdir(parents=True, exist_ok=True)
    dump(out/"config.json", dict(seed=seed, ratio=ratio, width=width, shape=shape, config=cfg, environment=env))

    def observe(net, step):
        if mode != "curve" or seed != 1337 or ratio != 50 or width != 512 or step not in (1200, 12000):
            return
        from safetensors.torch import save_model
        save_model(net, str(out/f"step_{step}.safetensors"))
        old = lab.model.attention
        try:
            lab.model.attention = lab.manual_attention
            prompt = "It was a quiet evening. It was a quiet morning."
            x = torch.tensor([list(prompt.encode())], device=device)
            with torch.inference_mode():
                _, _, maps = net(x, return_attn=True)
            picked = []
            for layer in [0, len(maps)-1]:
                weights = maps[layer][0].float().cpu()
                assert weights.triu(1).abs().max() == 0
                assert torch.allclose(weights.sum(-1), torch.ones_like(weights.sum(-1)), atol=1e-5)
                picked.append(dict(layer=layer, heads=weights.tolist()))
            dump(out/f"attn_{step}.json", dict(prompt=prompt, step=step, layers=picked))
        finally:
            lab.model.attention = old

    with (out/"curve.csv").open("w", newline="") as handle:
        class Trace:
            def writerow(self, row):
                csv.writer(handle).writerow(row)
                handle.flush()
                if row[1] % 1200 == 0:
                    print(row, flush=True)
        csv.writer(handle).writerow(["run","step","train_loss","val_a","val_b"])
        result = lab.measure(cfg, device, train, val, shape, counts, ("bf16",False,1,"sdpa"),
                             time.monotonic()+520, Trace(), None, observe=observe)
    dump(out/"metrics.json", dict(seed=seed, ratio=ratio, width=width, **result))


if __name__ == "__main__":
    main()
