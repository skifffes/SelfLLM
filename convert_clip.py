"""Convert the SHA-256 pinned OpenAI ViT-B/32 state dict on a recent local PyTorch."""
import argparse
import hashlib
from pathlib import Path

SHA256 = "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f"


def convert(path):
    import torch
    from safetensors.torch import save_file

    source = path / "pytorch_model.bin"
    h = hashlib.sha256()
    with source.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    if h.hexdigest() != SHA256:
        raise ValueError("Unexpected CLIP weights")
    if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6):
        raise RuntimeError("Use a recent local PyTorch to convert the official checkpoint")
    weights = torch.load(source, map_location="cpu", weights_only=True)
    target = path / "model.safetensors"
    if target.exists():
        raise FileExistsError(target)
    save_file({k: w.contiguous() for k, w in weights.items() if not k.endswith(".position_ids")},
              target, metadata={"format": "pt"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    convert(parser.parse_args().folder)
