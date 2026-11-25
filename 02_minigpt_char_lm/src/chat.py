"""Talk to a W03 checkpoint.

    python src/chat.py --ckpt runs/w03_chat_sft/ckpt.pt
    python src/chat.py --ckpt runs/w03_chat_sft/ckpt.pt --questions "Who are you?|Hello|What is a cat?"

Commands inside the REPL: /reset  /exit  /temp <v>  /ctx
"""

import argparse
import torch

from data import HFBpeTokenizer, generate_chat
from model import MiniGPT


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    meta = ckpt["config"]
    mc = meta["model"]
    flags = meta.get("flags", {})
    model = MiniGPT(
        vocab_size=meta["vocab_size"],
        n_ctx=mc["block_size"],
        d_model=mc["d_model"],
        n_head=mc["n_head"],
        n_layer=mc["n_layer"],
        dropout=0.0,
        use_pos_emb=flags.get("use_pos_emb", True),
        use_causal_mask=flags.get("use_causal_mask", True),
        tie_weights=flags.get("tie_weights", False),
    )
    sd = {k.replace("_orig_mod.", "", 1): v for k, v in ckpt["model"].items()}
    model.load_state_dict(sd)
    model.to(device).eval()
    params = sum(p.numel() for p in model.parameters())
    print(f"loaded {ckpt_path} | step {ckpt.get('step')} | params {params/1e6:.1f}M | "
          f"val {ckpt.get('val_loss')}")
    return model, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/w03_chat/ckpt.pt")
    p.add_argument("--tokenizer", default="data/w03/tokenizer.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-new-tokens", type=int, default=220)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--questions", default=None, help="'|' separated batch questions, no REPL")
    args = p.parse_args()

    device = torch.device(args.device)
    tok = HFBpeTokenizer.load(args.tokenizer)
    model, meta = load_model(args.ckpt, device)
    n_ctx = meta["model"]["block_size"]

    def answer(question, history):
        return generate_chat(model, tok, question, history=history,
                             max_new_tokens=args.max_new_tokens,
                             temperature=args.temperature, top_k=args.top_k,
                             n_ctx=n_ctx, device=device)

    if args.questions:
        for q in [s.strip() for s in args.questions.split("|") if s.strip()]:
            print(f"\n>>> {q}\n{answer(q, [])}")
        return

    print("Chat with MiniGPT. /reset to clear history, /exit to quit, /temp 0.9 to change sampling.")
    history = []
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in ("/exit", "/quit"):
            break
        if q == "/reset":
            history = []
            print("(history cleared)")
            continue
        if q.startswith("/temp"):
            args.temperature = float(q.split()[1])
            print(f"(temperature = {args.temperature})")
            continue
        if q == "/ctx":
            print(f"(turns in context: {len(history)//2})")
            continue
        a = answer(q, history)
        print(f"MiniGPT> {a}")
        history += [("user", q), ("assistant", a)]
        # keep the context inside n_ctx
        def hist_tokens():
            return sum(len(tok.encode(t)) + 3 for _, t in history)
        while len(history) > 2 and hist_tokens() > n_ctx - args.max_new_tokens:
            history = history[2:]


if __name__ == "__main__":
    main()
