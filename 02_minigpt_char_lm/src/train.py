"""Train MiniGPT on a character-level corpus on a single GPU.

Examples
--------
python src/train.py --out-dir runs/base
python src/train.py --out-dir runs/no_pos --no-pos-emb
python src/train.py --out-dir runs/no_mask --no-causal-mask
"""

import argparse
import csv
import json
import math
import os
import time

import torch
import yaml

from data import (BinDataset, CharTokenizer, HFBpeTokenizer, MixedBinDataset, NextTokenDataset,
                  generate_chat, read_text, train_val_split)
from model import MiniGPT


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--data", default="data/corpus.txt")
    p.add_argument("--tokenizer", default="data/tokenizer.json")
    p.add_argument("--out-dir", default="runs/base")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--eval-iters", type=int, default=None)
    p.add_argument("--sample-tokens", type=int, default=None)
    p.add_argument("--preset", default="small",
                   help="tiny | small | medium | w02_24m | w02_49m | w03_90m | w03_70m | w04_220m | w04_320m")
    p.add_argument("--n-layer", type=int, default=None)
    p.add_argument("--n-head", type=int, default=None)
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None, help="micro-batches per optimizer step")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="hard token budget; overrides max_steps")
    p.add_argument("--time-budget-min", type=float, default=None,
                   help="wall-clock stop condition in minutes (0/None = off)")
    p.add_argument("--no-pos-emb", dest="use_pos_emb", action="store_false")
    p.add_argument("--no-causal-mask", dest="use_causal_mask", action="store_false")
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.add_argument("--tie", dest="tie_weights", action="store_true",
                   help="tie lm_head with tok_emb (GPT-2 style)")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--tag", default="", help="free-form label written into the run summary")
    # ---- W03: BPE + memmap + chat ----
    p.add_argument("--tokenizer-kind", choices=["char", "bpe"], default="char")
    p.add_argument("--data-bin", default=None, help="uint16 memmap of pretraining tokens (W03)")
    p.add_argument("--val-bin", default=None)
    p.add_argument("--data-sources", default=None,
                   help="W04 mixed corpus: 'a.bin:0.35,b.bin:0.65' (weights normalised)")
    p.add_argument("--val-sources", default=None, help="same format, for validation")
    p.add_argument("--mask-bin", default=None, help="uint8 loss mask (SFT)")
    p.add_argument("--val-mask-bin", default=None)
    p.add_argument("--init-from", default=None, help="ckpt to warm-start weights from (SFT)")
    p.add_argument("--eval-prompts", default="Who are you?|Hello|Tell me a short story about a dog.",
                   help="'|' separated questions for the chat sample at the end")
    p.add_argument("--sample-top-k", type=int, default=50)
    p.add_argument("--sample-temperature", type=float, default=0.8)
    # ---- W04: 长跑必备的断点续训 ----
    p.add_argument("--resume", action="store_true",
                   help="resume from <out-dir>/last.pt (model + optimizer + step + rng)")
    p.add_argument("--ckpt-interval", type=int, default=None,
                   help="save last.pt every N steps (default: eval_interval)")
    p.set_defaults(use_pos_emb=True, use_causal_mask=True, bf16=True, tie_weights=False)
    return p.parse_args()


PRESETS = {
    "tiny": dict(d_model=128, n_head=4, n_layer=2, block_size=128, batch_size=32),
    "small": dict(d_model=256, n_head=8, n_layer=4, block_size=256, batch_size=32),
    "medium": dict(d_model=384, n_head=6, n_layer=6, block_size=256, batch_size=24),
    # RTX 4090 档位：目标 20M–50M 参数、context 512（见 RTX4090_EXPERIMENT_UPGRADE.md §3 W02）
    "w02_24m": dict(d_model=512, n_head=8, n_layer=8, block_size=512, batch_size=32, grad_accum=2),
    "w02_49m": dict(d_model=640, n_head=8, n_layer=10, block_size=512, batch_size=24, grad_accum=2),
    # W03 档位：byte-level BPE 8192 + TinyStories，目标「能问答」的小模型
    "w03_70m": dict(d_model=640, n_head=10, n_layer=12, block_size=512, batch_size=24, grad_accum=2),
    "w03_90m": dict(d_model=768, n_head=12, n_layer=12, block_size=512, batch_size=16, grad_accum=3),
    # W04 档位：TinyStories + FineWeb-Edu 混训，16k BPE
    "w04_220m": dict(d_model=1024, n_head=16, n_layer=16, block_size=512, batch_size=16, grad_accum=3),
    "w04_320m": dict(d_model=1024, n_head=16, n_layer=24, block_size=512, batch_size=12, grad_accum=4),
}


def load_cfg(args):
    cfg = {}
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    model_cfg = dict(PRESETS[args.preset])
    # config 里的 model 段只在「声明了同一个 preset」或「沿用旧 small 约定」时生效，
    # 避免 --preset tiny 做冒烟测试时被 base.yaml 的尺寸悄悄放大。
    file_model = dict(cfg.get("model", {}))
    file_preset = file_model.pop("preset", None)
    if (file_preset is not None and file_preset != args.preset) or (file_preset is None and args.preset != "small"):
        file_model = {}
    model_cfg.update(file_model)
    train_cfg = dict(cfg.get("train", {}))

    if args.block_size:
        model_cfg["block_size"] = args.block_size
    if args.batch_size:
        model_cfg["batch_size"] = args.batch_size
    for name in ("d_model", "n_head", "n_layer"):
        v = getattr(args, name)
        if v:
            model_cfg[name] = v
    if args.grad_accum:
        model_cfg["grad_accum"] = args.grad_accum
    if args.max_steps:
        train_cfg["max_steps"] = args.max_steps
    if args.time_budget_min is not None:
        train_cfg["time_budget_min"] = args.time_budget_min
    if args.lr:
        train_cfg["lr"] = args.lr
    if args.warmup is not None:
        train_cfg["warmup"] = args.warmup
    if args.eval_interval:
        train_cfg["eval_interval"] = args.eval_interval
    if args.eval_iters:
        train_cfg["eval_iters"] = args.eval_iters
    if args.sample_tokens:
        train_cfg["sample_tokens"] = args.sample_tokens

    train_cfg.setdefault("max_steps", 1500)
    train_cfg.setdefault("lr", 3e-4)
    train_cfg.setdefault("min_lr_ratio", 0.1)
    train_cfg.setdefault("warmup", 100)
    train_cfg.setdefault("weight_decay", 0.01)
    train_cfg.setdefault("grad_clip", 1.0)
    train_cfg.setdefault("eval_interval", 100)
    train_cfg.setdefault("eval_iters", 20)
    train_cfg.setdefault("log_interval", 10)
    train_cfg.setdefault("sample_tokens", 200)
    model_cfg.setdefault("grad_accum", 1)
    train_cfg.setdefault("time_budget_min", 0)

    # 双重停止条件（RTX4090 文档 §3 W02）：token 预算 + 墙钟预算，先到先停。
    tokens_per_step = model_cfg["batch_size"] * model_cfg["block_size"] * model_cfg["grad_accum"]
    train_cfg["tokens_per_step"] = tokens_per_step
    if args.max_tokens:
        train_cfg["max_steps"] = max(1, math.ceil(args.max_tokens / tokens_per_step))
        train_cfg["token_budget"] = int(args.max_tokens)
    else:
        train_cfg.setdefault("token_budget", None)
    return model_cfg, train_cfg


def unwrap(m):
    """torch.compile wraps the module; checkpoint keys must not carry `_orig_mod.`."""
    return getattr(m, "_orig_mod", m)


def lr_at(step, cfg):
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    ratio = (step - cfg["warmup"]) / max(1, cfg["max_steps"] - cfg["warmup"])
    cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, ratio)))
    return cfg["lr"] * (cfg["min_lr_ratio"] + (1 - cfg["min_lr_ratio"]) * cos)


@torch.no_grad()
def estimate_loss(model, loader, iters, device, use_bf16):
    model.eval()
    out = {}
    for split, batches in loader.items():
        losses = []
        for _ in range(iters):
            batch = next(batches)
            x, y = batch[0], batch[1]
            m = batch[2] if len(batch) == 3 else None
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(x, y, loss_mask=m)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


def main():
    args = parse_args()
    model_cfg, train_cfg = load_cfg(args)
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    if args.tokenizer_kind == "bpe":
        tok = HFBpeTokenizer.load(args.tokenizer)
    else:
        tok = CharTokenizer.load(args.tokenizer)

    if args.data_sources:
        def parse_sources(spec):
            out = []
            for item in spec.split(","):
                item = item.strip()
                if not item:
                    continue
                path, w = item.rsplit(":", 1)
                out.append((path, float(w)))
            return out

        src = parse_sources(args.data_sources)
        train_ds = MixedBinDataset(src, model_cfg["block_size"], seed=args.seed)
        val_src = parse_sources(args.val_sources) if args.val_sources else src
        val_ds = MixedBinDataset(val_src, model_cfg["block_size"], seed=args.seed + 1)
        print("mixed corpus:", src, "| val:", val_src)

        def batches(ds):
            while True:
                yield ds.sample_batch(model_cfg["batch_size"], device)
    elif args.data_bin:
        # W03: memmap windows, vectorised batch sampling (2- or 3-tuple with loss mask)
        train_ds = BinDataset(args.data_bin, model_cfg["block_size"], mask_path=args.mask_bin,
                              seed=args.seed)
        val_bin = args.val_bin or args.data_bin
        val_ds = BinDataset(val_bin, model_cfg["block_size"], mask_path=args.val_mask_bin,
                            seed=args.seed + 1)
        if not args.val_bin:
            print("WARNING: --val-bin not given, validation uses the training bin")

        def batches(ds):
            while True:
                yield ds.sample_batch(model_cfg["batch_size"], device)
    else:
        text_train, text_val = train_val_split(read_text(args.data))
        to_tensor = lambda s: torch.tensor(tok.encode(s), dtype=torch.long)
        train_ds = NextTokenDataset(to_tensor(text_train), model_cfg["block_size"], seed=args.seed)
        val_ds = NextTokenDataset(to_tensor(text_val), model_cfg["block_size"], seed=args.seed + 1)

        def batches(ds):
            while True:
                idx = torch.randint(0, len(ds), (model_cfg["batch_size"],))
                xs, ys = zip(*[ds[i] for i in idx.tolist()])
                yield torch.stack(xs).to(device), torch.stack(ys).to(device)

    loader = {"train": batches(train_ds), "val": batches(val_ds)}

    model = MiniGPT(
        vocab_size=tok.vocab_size,
        n_ctx=model_cfg["block_size"],
        d_model=model_cfg["d_model"],
        n_head=model_cfg["n_head"],
        n_layer=model_cfg["n_layer"],
        dropout=model_cfg.get("dropout", 0.0),
        use_pos_emb=args.use_pos_emb,
        use_causal_mask=args.use_causal_mask,
        tie_weights=args.tie_weights,
    ).to(device)
    if args.init_from:
        ckpt = torch.load(args.init_from, map_location="cpu")
        sd = ckpt.get("model", ckpt)
        sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"init-from {args.init_from}: missing={len(missing)} unexpected={len(unexpected)}")
    if args.compile:
        model = torch.compile(model)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optim = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": train_cfg["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=train_cfg["lr"],
        betas=(0.9, 0.95),
    )

    # ---- 断点续训（W04 长跑用）：last.pt 里连 optimizer 和 RNG 一起存 ----
    ckpt_interval = args.ckpt_interval or train_cfg["eval_interval"]
    last_path = os.path.join(args.out_dir, "last.pt")
    start_step, tokens_seen, history = 0, 0, []

    def save_last(step):
        tmp = last_path + ".tmp"
        torch.save(
            {
                "model": unwrap(model).state_dict(),
                "optim": optim.state_dict(),
                "step": step,
                "tokens_seen": tokens_seen,
                "history": history,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            },
            tmp,
        )
        os.replace(tmp, last_path)  # 原子替换：写一半断电也不会毁掉旧 ckpt

    if args.resume:
        if os.path.exists(last_path):
            st = torch.load(last_path, map_location="cpu")
            unwrap(model).load_state_dict(st["model"])
            optim.load_state_dict(st["optim"])
            start_step = st["step"] + 1
            tokens_seen = st.get("tokens_seen", 0)
            history = st.get("history", [])
            torch.set_rng_state(st["torch_rng"])
            if device.type == "cuda" and st.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all(st["cuda_rng"])
            print(f"resumed {last_path}: step {start_step}, tokens {tokens_seen:,}")
        else:
            print(f"--resume given but {last_path} missing, starting fresh")

    meta = {
        "tag": args.tag,
        "model": model_cfg,
        "train": {k: v for k, v in train_cfg.items()},
        "flags": {
            "use_pos_emb": args.use_pos_emb,
            "use_causal_mask": args.use_causal_mask,
            "tie_weights": args.tie_weights,
            "bf16": args.bf16,
            "seed": args.seed,
            "device": str(device),
        },
        "params_non_emb": model.num_params(),
        "vocab_size": tok.vocab_size,
    }
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    metrics_path = os.path.join(args.out_dir, "metrics.csv")
    metric_fields = ["step", "lr", "train_loss", "val_loss", "tokens_per_s", "vram_mb"]

    def write_metrics(rows):
        with open(metrics_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=metric_fields)
            w.writeheader()
            w.writerows(rows)

    write_metrics(history)

    print(json.dumps({"run": args.out_dir, "params_non_emb": model.num_params(), "flags": meta["flags"]}))

    if args.bf16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        print("bf16 not supported here, falling back to fp32")
        args.bf16 = False

    grad_accum = int(model_cfg.get("grad_accum", 1))
    model.train()
    t0 = time.time()
    deadline = t0 + train_cfg["time_budget_min"] * 60 if train_cfg["time_budget_min"] else None
    stopped_by = "max_steps"
    tokens_this_run = 0  # tok/s 只看本进程，续训后不会虚高
    steps_done = start_step
    for step in range(start_step, train_cfg["max_steps"]):
        if deadline is not None and time.time() > deadline:
            stopped_by = "time_budget"
            print(f"time budget {train_cfg['time_budget_min']} min hit at step {step}, stopping early")
            break
        lr = lr_at(step, train_cfg)
        for g in optim.param_groups:
            g["lr"] = lr

        optim.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            batch = next(loader["train"])
            x, y = batch[0], batch[1]
            m = batch[2] if len(batch) == 3 else None
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.bf16):
                _, loss = model(x, y, loss_mask=m)
            (loss / grad_accum).backward()
            tokens_seen += x.numel()
            tokens_this_run += x.numel()
            step_loss += loss.item() / grad_accum
        if train_cfg["grad_clip"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
        optim.step()
        steps_done = step + 1

        if step % train_cfg["log_interval"] == 0:
            elapsed = time.time() - t0
            tps = tokens_this_run / max(elapsed, 1e-6)
            vram = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0
            print(f"step {step:5d} loss {step_loss:.4f} lr {lr:.2e} tok/s {tps:,.0f} vram {vram:.0f}MB")
            history.append({"step": step, "lr": lr, "train_loss": step_loss, "val_loss": "", "tokens_per_s": round(tps),
                            "vram_mb": round(vram)})

        if step % train_cfg["eval_interval"] == 0 or step == train_cfg["max_steps"] - 1:
            est = estimate_loss(model, loader, train_cfg["eval_iters"], device, args.bf16)
            vram = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0
            print(f"  eval step {step:5d} train {est['train']:.4f} val {est['val']:.4f}")
            history.append({"step": step, "lr": lr, "train_loss": round(est["train"], 4),
                            "val_loss": round(est["val"], 4), "tokens_per_s": "", "vram_mb": round(vram)})
            write_metrics(history)
            torch.save(
                {
                    "model": unwrap(model).state_dict(),
                    "config": meta,
                    "step": step,
                    "val_loss": est["val"],
                },
                os.path.join(args.out_dir, "ckpt.pt"),
            )

        if step > start_step and step % ckpt_interval == 0:
            save_last(step)

    save_last(max(steps_done - 1, 0))

    # final generation sample
    if args.tokenizer_kind == "bpe":
        lines = []
        for q in [s for s in args.eval_prompts.split("|") if s.strip()]:
            ans = generate_chat(model, tok, q.strip(), max_new_tokens=train_cfg["sample_tokens"],
                                temperature=args.sample_temperature, top_k=args.sample_top_k,
                                n_ctx=model_cfg["block_size"], device=device)
            lines.append(f"<|user|> {q.strip()}\n<|assistant|> {ans}\n")
        sample = "\n".join(lines)
        print("\n--- chat samples ---\n" + sample)
    else:
        prompt = "\n"
        ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
        out = model.generate(ids, max_new_tokens=train_cfg["sample_tokens"], temperature=0.9,
                             top_k=50)[0].tolist()
        sample = tok.decode(out)
        print("\n--- sample ---\n" + sample[:600])
    with open(os.path.join(args.out_dir, "sample.txt"), "w", encoding="utf-8") as f:
        f.write(sample)

    params_total = sum(p.numel() for p in model.parameters())
    best_val = min((h["val_loss"] for h in history if h["val_loss"] != ""), default=None)
    summary = {
        "run": args.out_dir,
        "tag": args.tag,
        "steps": steps_done,
        "planned_steps": train_cfg["max_steps"],
        "stopped_by": stopped_by,
        "final_val_loss": history[-1]["val_loss"] if history else None,
        "best_val_loss": best_val,
        "wall_min": round((time.time() - t0) / 60, 2),
        "train_tokens": tokens_seen,
        # 6 * N * T 的粗略 FLOPs 估计（forward+backward，忽略 attention 的 T^2 项）
        "est_flops": round(6 * params_total * tokens_seen / 1e12, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else 0,
        "params_non_emb": model.num_params(),
        "params_total": params_total,
        "grad_accum": grad_accum,
        "effective_batch_tokens": model_cfg["batch_size"] * grad_accum * model_cfg["block_size"],
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
