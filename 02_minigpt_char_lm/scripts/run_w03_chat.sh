#!/usr/bin/env bash
# W03: TinyStories -> BPE 8192 -> 98M MiniGPT -> SFT -> chat.
# Runs on the remote 4090 box; all heavy artifacts live on the data disk.
#
#   bash scripts/run_w03_chat.sh prepare     # tokenizer + bins + SFT set (idempotent)
#   bash scripts/run_w03_chat.sh profile     # 100 steps, prints tok/s
#   bash scripts/run_w03_chat.sh pretrain
#   bash scripts/run_w03_chat.sh sft
#   bash scripts/run_w03_chat.sh chat
#   bash scripts/run_w03_chat.sh all
set -euo pipefail

ROOT=${ROOT:-/root/data/llm_w03}
CODE=${CODE:-$ROOT/code/02_minigpt_char_lm}
RAW=${RAW:-$ROOT/raw}
DATA=${DATA:-$ROOT/data}
RUNS=${RUNS:-$ROOT/runs}
PY=${PY:-$ROOT/venv/bin/python}
TOK=$DATA/tokenizer.json
PRESET=${PRESET:-w03_90m}

# 实测：98M / ctx512 / b16xa3 / compile = 122k tok/s, 7.1GB VRAM
# 1 个 epoch(TinyStories 536M tokens) ≈ 1.2h
PRETRAIN_TOKENS=${PRETRAIN_TOKENS:-1600000000}
PRETRAIN_MIN=${PRETRAIN_MIN:-250}
SFT_TOKENS=${SFT_TOKENS:-68000000}
SFT_MIN=${SFT_MIN:-40}

cd "$CODE"
export HF_ENDPOINT=https://hf-mirror.com
export TOKENIZERS_PARALLELISM=true

step=${1:-all}
run_prepare() {
  mkdir -p "$DATA" "$RUNS"
  $PY src/prepare_w03.py --raw-dir "$RAW" --out-dir "$DATA" --vocab 8192 --block-size 512
}
run_profile() {
  $PY src/train.py --preset "$PRESET" --tokenizer-kind bpe --tokenizer "$TOK" \
    --data-bin "$DATA/train.bin" --val-bin "$DATA/val.bin" \
    --out-dir "$RUNS/profile" --max-steps 100 --eval-interval 100 --eval-iters 5 \
    --sample-tokens 60 --tag profile-100step
}
run_pretrain() {
  $PY src/train.py --config configs/w03_chat.yaml --preset "$PRESET" \
    --tokenizer-kind bpe --tokenizer "$TOK" \
    --data-bin "$DATA/train.bin" --val-bin "$DATA/val.bin" \
    --out-dir "$RUNS/w03_pretrain" \
    --max-tokens "$PRETRAIN_TOKENS" --time-budget-min "$PRETRAIN_MIN" \
    --eval-interval 2000 --compile --tag w03_pretrain_90m
}
run_sft() {
  $PY src/train.py --config configs/w03_sft.yaml --preset "$PRESET" \
    --tokenizer-kind bpe --tokenizer "$TOK" \
    --data-bin "$DATA/sft_train.bin" --val-bin "$DATA/sft_val.bin" \
    --mask-bin "$DATA/sft_train_mask.bin" --val-mask-bin "$DATA/sft_val_mask.bin" \
    --init-from "$RUNS/w03_pretrain/ckpt.pt" \
    --out-dir "$RUNS/w03_chat_sft" \
    --max-tokens "$SFT_TOKENS" --time-budget-min "$SFT_MIN" \
    --eval-interval 500 --compile --tag w03_sft
}
run_chat() {
  $PY src/chat.py --ckpt "$RUNS/w03_chat_sft/ckpt.pt" --tokenizer "$TOK" \
    --questions "Who are you?|Are you a human?|Hello|What is a cat?|Tell me a short story about a dog.|Who made you?|Goodbye"
}

case "$step" in
  prepare) run_prepare ;;
  profile) run_profile ;;
  pretrain) run_pretrain ;;
  sft) run_sft ;;
  chat) run_chat ;;
  all)
    [ -f "$TOK" ] || run_prepare
    run_profile
    run_pretrain
    run_sft
    run_chat
    ;;
  *) echo "unknown step: $step"; exit 1 ;;
esac
