"""Shared logging, deterministic seeds and local checkpoints for the second stage."""
import json
from pathlib import Path
import random
import time

from atlas import ROOT, directory, dump

WEIGHTS = ROOT.parents[1] / "weights"


def folder(week, name, cfg):
    output = directory(week) / "outputs/stage02" / name
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        raise FileExistsError("Use a fresh run directory")
    dump(output / "config.json", cfg)
    return output


def qwen(size="1.7", seed=1337):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from minigpt_lab import device_for
    env = dict(model=f"Qwen3-{size}B", seed=seed)
    device_for("h100", env)
    random.seed(seed)
    torch.manual_seed(seed)
    path = WEIGHTS / env["model"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
        use_safetensors=True, attn_implementation="sdpa", local_files_only=True).to("cuda").eval()
    if model.config.model_type != "qwen3" or model.config.hidden_size != {"0.6":1024,"1.7":2048}[size]:
        raise ValueError("Unexpected model")
    return model, tok, env


def write(f, **row):
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f, flush=True)


def finish(out, result, start):
    dump(out/"metrics.json", dict(result=result, seconds=time.monotonic()-start))
    print(str(result)[:240], flush=True)
