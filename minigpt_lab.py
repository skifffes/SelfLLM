"""Shared W03/W04 measurements using the W02 MiniGPT implementation."""
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time

from atlas import directory

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(directory(2) / "src"))
os.environ["E1_CORE"] = "reference"
import model

manual_attention = model.attention


def device_for(profile, env):
    required = {"h100": "H100", "4090": "4090", "local": "5060"}
    if not torch.cuda.is_available():
        if profile in ("4090", "h100"):
            raise RuntimeError("Requested accelerator unavailable")
        torch.set_num_threads(min(4, torch.get_num_threads()))
        env.update(device="cpu", torch=torch.__version__, amp="unavailable")
        return "cpu"
    name = torch.cuda.get_device_name(0)
    kind = next((k for k in required.values() if k in name), None)
    if not kind or (profile != "smoke" and kind != required.get(profile)):
        raise RuntimeError(f"Profile {profile} does not allow {name}. Check CUDA_VISIBLE_DEVICES.")
    if kind != "5060":
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Expose exactly one approved BF16 GPU via CUDA_VISIBLE_DEVICES")
        # Older PyTorch builds lack device_properties.uuid. Use the CUDA driver
        # bus ID to identify the logical device even after index remapping.
        import ctypes
        bus = ctypes.create_string_buffer(32)
        driver = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        if driver.cuDeviceGetPCIBusId(bus, len(bus), 0):
            raise RuntimeError("Cannot identify selected GPU")
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid",
                                        "--format=csv,noheader"], text=True)
        for row in apps.splitlines():
            gpu, pid = row.split(",")
            if (gpu.strip().lower().lstrip("0") == bus.value.decode().lower().lstrip("0")
                    and int(pid) != os.getpid()):
                raise RuntimeError("Selected GPU busy, refusing to start")
    free, total = torch.cuda.mem_get_info()
    reserve, cap = {"H100": (8, 70), "4090": (3, 21), "5060": (1, 7)}[kind]
    limit = min(free - reserve * 2**30, cap * 2**30)
    if limit <= 2**30:
        raise RuntimeError("Insufficient free GPU memory")
    torch.cuda.set_per_process_memory_fraction(limit / total)
    env.update(device=name, torch=torch.__version__, cuda=torch.version.cuda,
               free_mib=free // 2**20, bf16=torch.cuda.is_bf16_supported())
    return "cuda"


def corpus(cfg, env):
    path = directory(1) / "data/corpus/train.jsonl"
    sources = cfg["sources"]
    docs = {key: set() for key in sources}
    if not path.exists():
        if cfg["profile"] != "smoke":
            raise FileNotFoundError("先在 W01 运行 python -m src.prepare_data")
        for key in sources:
            docs[key] = {f"{key} sample {i} " * 40 for i in range(40)}
        env["data"] = "synthetic smoke only"
    else:
        data = path.read_bytes()
        env["train_sha256"] = hashlib.sha256(data).hexdigest()
        manifest = directory(1) / "data/fixtures/manifest.csv"
        if cfg["profile"] in ("4090", "h100") and not manifest.is_file():
            raise FileNotFoundError("W01 fixture manifest missing")
        excluded = set()
        if manifest.is_file():
            with manifest.open(encoding="utf-8-sig") as handle:
                excluded = {r["doc_id"] for r in csv.DictReader(handle) if r["split"] == "train"}
        env["fixture_ids_excluded"] = len(excluded)
        for line in data.splitlines():
            record = json.loads(line)
            if record["source"] in docs and record["doc_id"] not in excluded:
                docs[record["source"]].add(record["text"])
    train, val = [], []
    for source in sources:
        texts = sorted(docs[source])
        random.Random(cfg.get("split_seed", cfg["seed"])).shuffle(texts)
        split = len(texts) // 10
        if not split:
            raise ValueError("Need >=10 documents per source")
        for subset, store in ((texts[:split], val), (texts[split:], train)):
            store.append(torch.tensor(list("\n".join(subset).encode()), dtype=torch.long))
    return train, val


def sample(pools, counts, length, rng, device):
    chunks = []
    for pool, count in zip(pools, counts):
        starts = torch.randint(len(pool) - length, (count,), generator=rng)
        chunks.append(pool[starts[:, None] + torch.arange(length + 1)])
    batch = torch.cat(chunks).to(device)
    return batch[:, :-1], batch[:, 1:]


def sdpa(q, k, v, n_head, mask, attn_drop):
    b, t, c = q.shape
    heads = [x.reshape(b, t, n_head, -1).transpose(1, 2) for x in (q, k, v)]
    y = F.scaled_dot_product_attention(*heads, is_causal=mask is not None,
                                       dropout_p=attn_drop.p if attn_drop is not None and attn_drop.training else 0.)
    return y.transpose(1, 2).reshape(b, t, c), None


class Recompute(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        return checkpoint(self.block, x, use_reentrant=False)


def measure(cfg, device, train, val, shape, counts, settings, deadline, log, partition, observe=None):
    depth, width, heads = shape
    precision, recompute, accum, backend = settings
    model.attention = sdpa if backend == "sdpa" else manual_attention
    seed, length, batch = cfg["seed"], cfg["context"], cfg["batch"]
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    assert sum(counts) == batch and batch % accum == 0
    micro, weight = partition(batch, accum) if partition else (batch, 1)
    if device == "cuda":
        torch.cuda.empty_cache()
    net = model.MiniGPT(256, n_ctx=length, d_model=width, n_head=heads, n_layer=depth,
                        dropout=cfg.get("dropout", 0.),
                        use_pos_emb=cfg.get("use_pos_emb", True),
                        use_causal_mask=cfg.get("use_causal_mask", True)).to(device)
    if recompute:
        net.blocks = nn.ModuleList(Recompute(block) for block in net.blocks)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", .01))
    scaler = torch.cuda.amp.GradScaler(enabled=precision == "fp16")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    params = net.num_params(non_embedding=False)
    tag = f"{depth}x{width}-{counts[0]}-{precision}-{recompute}-{accum}-{backend}"
    warmup, steps = cfg["warmup"], cfg["steps"]
    eval_time = 0.
    interval = cfg.get("eval_interval")
    for step in range(warmup + steps):
        if time.monotonic() >= deadline:
            raise TimeoutError("Training budget reached. Partial history in curve.csv")
        if step == warmup:
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        x, y = sample(train, counts, length, rng, device)
        opt.zero_grad(set_to_none=True)
        losses = []
        for xb, yb in zip(x.split(micro), y.split(micro)):
            with torch.autocast(device, dtype=dtype, enabled=precision != "fp32"):
                loss = net(xb, yb)[1] * weight
            scaler.scale(loss).backward()
            losses.append(loss.detach())
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        if (step + 1) % cfg["log_every"] == 0 or step == warmup + steps - 1:
            value = sum(losses).item()
            if not math.isfinite(value):
                raise FloatingPointError(tag)
            val_scores = ["", ""]
            if interval and (step + 1) % interval == 0:
                eval_start = time.perf_counter()
                val_scores = validate(net, val, seed, cfg, batch, length, device)
                if observe is not None:
                    observe(net, step + 1)
                net.train()
                eval_time += time.perf_counter() - eval_start
            log.writerow([tag, step + 1, value, *val_scores])
    if device == "cuda":
        torch.cuda.synchronize()
    duration = time.perf_counter() - start - eval_time
    peak = round(torch.cuda.max_memory_allocated() / 2**20, 2) if device == "cuda" else None
    scores = validate(net, val, seed, cfg, batch, length, device)
    tokens = (steps + warmup) * batch * length
    return dict(tag=tag, parameters=params, train_tokens=tokens, estimated_flops=6 * params * tokens,
                val_a=scores[0], val_b=scores[1], val_loss=round(sum(scores) / 2, 5),
                elapsed_s=round(duration, 4), step_ms=round(1000 * duration / steps, 3),
                tokens_s=round(steps * batch * length / duration), peak_mib=peak)


def validate(net, val, seed, cfg, batch, length, device):
    net.eval()
    scores = []
    with torch.no_grad():
        for pool in val:
            fixed = torch.Generator().manual_seed(cfg.get("split_seed", seed) + 1)
            vals = [net(*sample([pool], [batch], length, fixed, device))[1].item()
                    for _ in range(cfg["eval_batches"])]
            scores.append(round(sum(vals) / len(vals), 5))
    return scores


def benchmark(cfg, out, env, deadline, cases, partition=None):
    device = device_for(cfg["profile"], env)
    train, val = corpus(cfg, env)
    amp = "fp32" if device == "cpu" else ("bf16" if env["bf16"] else "fp16")
    results = []
    with (out / "curve.csv").open("w", newline="") as handle:
        log = csv.writer(handle)
        log.writerow(["run", "step", "train_loss", "val_a", "val_b"])
        for shape, counts, settings in cases(amp):
            row = measure(cfg, device, train, val, shape, counts, settings, deadline, log, partition)
            results.append(row)
            handle.flush()
            with (out / "results.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=row)
                writer.writeheader()
                writer.writerows(results)
            print(row["tag"], row["val_loss"], flush=True)
    return results
