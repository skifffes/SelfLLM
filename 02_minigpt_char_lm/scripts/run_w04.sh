#!/usr/bin/env bash
# W04: TinyStories + FineWeb-Edu 混训（scale 版）
#
# 用法（远程机器上）：
#   bash scripts/run_w04.sh profile      # 只测吞吐，不写正式 run
#   bash scripts/run_w04.sh pretrain     # 正式预训练（可重复调用，自动 --resume）
#   bash scripts/run_w04.sh sft          # 预训练结束后 SFT
#   bash scripts/run_w04.sh chain        # 预训练 + SFT + 采样，一条命令跑到底
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH=$PWD/src
PY=${PY:-/root/data/llm_w03/venv/bin/python}
D=${D:-/root/data/llm_w04/data}
R=${R:-/root/data/llm_w04/runs}

PRESET=${PRESET:-w04_220m}
# 数据混合：FineWeb 9 片 + TinyStories，权重归一化后约 75/25
SRC=""
for i in 0 1 2 3 4 5 6 7 8; do SRC="$SRC$D/fw_0$i.bin:0.0833,"; done
SRC="${SRC}$D/ts.bin:0.25"
VSRC="$D/fw_val.bin:0.75,$D/ts_val.bin:0.25"

# 实测：220M / ctx512 / b16xa3 / compile = 稳态 57.6k tok/s，13.6GB VRAM
# 19.5h × 57.6k ≈ 4.0B token ≈ 18 tok/param（接近 Chinchilla 最优点）
PRETRAIN_TOKENS=${PRETRAIN_TOKENS:-4000000000}
PRETRAIN_MIN=${PRETRAIN_MIN:-1150}
SFT_TOKENS=${SFT_TOKENS:-60000000}
SFT_MIN=${SFT_MIN:-20}
BS=${BS:-16}
GA=${GA:-3}
LR=${LR:-6e-4}

case "${1:-}" in
  profile)
    $PY src/train.py --preset "$PRESET" --data-sources "$SRC" --val-sources "$VSRC" \
      --tokenizer-kind bpe --tokenizer "$D/tokenizer.json" \
      --batch-size "$BS" --grad-accum "$GA" --compile \
      --out-dir /tmp/w04_profile --max-steps 200 --eval-interval 200 --eval-iters 3 \
      --sample-tokens 32 --lr "$LR" 2>&1 | grep -E "params|step |eval" | tail -12
    ;;

  pretrain)
    mkdir -p "$R"
    $PY src/train.py --preset "$PRESET" --data-sources "$SRC" --val-sources "$VSRC" \
      --tokenizer-kind bpe --tokenizer "$D/tokenizer.json" \
      --batch-size "$BS" --grad-accum "$GA" --compile \
      --out-dir "$R/w04_pretrain" --max-tokens "$PRETRAIN_TOKENS" \
      --time-budget-min "$PRETRAIN_MIN" --eval-interval 2000 --ckpt-interval 500 \
      --sample-tokens 60 --lr "$LR" --tag w04_pretrain --resume
    ;;

  sft)
    mkdir -p "$R"
    $PY src/train.py --preset "$PRESET" --tokenizer-kind bpe --tokenizer "$D/tokenizer.json" \
      --data-bin "$D/sft_train.bin" --val-bin "$D/sft_val.bin" \
      --mask-bin "$D/sft_train_mask.bin" --val-mask-bin "$D/sft_val_mask.bin" \
      --init-from "$R/w04_pretrain/ckpt.pt" \
      --batch-size "$BS" --grad-accum "$GA" --compile \
      --out-dir "$R/w04_sft" --max-tokens "$SFT_TOKENS" --time-budget-min "$SFT_MIN" \
      --eval-interval 500 --ckpt-interval 250 --lr 1e-4 --warmup 100 \
      --sample-tokens 80 --eval-prompts "Who are you?|What is your name?|How are you today?|Tell me a story about a cat.|What is a cat?|What is two plus two?|Explain why the sky is blue." \
      --tag w04_sft
    ;;

  chain)
    # 长跑看门狗：OOM/中断后自动 --resume，最多重试 8 次
    for attempt in 1 2 3 4 5 6 7 8; do
      if bash scripts/run_w04.sh pretrain; then
        break
      fi
      echo "[chain] pretrain exited non-zero (attempt $attempt), resuming in 30s"
      sleep 30
    done
    bash scripts/run_w04.sh sft
    ;;

  *)
    echo "usage: $0 {profile|pretrain|sft|chain}" >&2
    exit 2
    ;;
esac
