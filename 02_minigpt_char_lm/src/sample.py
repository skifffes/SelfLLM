"""Sample from a trained checkpoint.

python src/sample.py --ckpt runs/base/ckpt.pt --prompt "ROMEO:" --tokens 300
"""

import argparse

import torch

from data import CharTokenizer
from model import MiniGPT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/base/ckpt.pt")
    p.add_argument("--tokenizer", default="data/tokenizer.json")
    p.add_argument("--prompt", default="\n")
    p.add_argument("--tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    tok = CharTokenizer.load(args.tokenizer)

    model = MiniGPT(
        vocab_size=cfg["vocab_size"],
        n_ctx=cfg["model"]["block_size"],
        d_model=cfg["model"]["d_model"],
        n_head=cfg["model"]["n_head"],
        n_layer=cfg["model"]["n_layer"],
        dropout=0.0,
        use_pos_emb=cfg["flags"]["use_pos_emb"],
        use_causal_mask=cfg["flags"]["use_causal_mask"],
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ids = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)
    out = model.generate(ids, args.tokens, temperature=args.temperature, top_k=args.top_k)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
