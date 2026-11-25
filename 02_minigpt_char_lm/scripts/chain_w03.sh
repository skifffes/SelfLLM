#!/usr/bin/env bash
# Watchdog: wait for the pretraining run to exit, then run SFT + chat sampling.
# Unattended so a multi-hour run can finish overnight.
set -u
export PYTHONUNBUFFERED=1
cd /root/data/llm_w03/code/02_minigpt_char_lm

while pgrep -f "out-dir /root/data/llm_w03/runs/w03_pretrain" > /dev/null; do
  sleep 60
done

if [ -f /root/data/llm_w03/runs/w03_pretrain/summary.json ]; then
  echo "=== pretrain finished $(date) ==="
  bash scripts/run_w03_chat.sh sft
  echo "=== sft finished $(date) ==="
  bash scripts/run_w03_chat.sh chat
  echo "=== chat sampling finished $(date) ==="
else
  echo "=== pretrain did not write summary.json, skipping sft $(date) ==="
fi
