#!/bin/bash
# Build data/corpus.txt + data/tokenizer.json. Chinese network: hf-mirror is tried first.
set -e
cd "$(dirname "$0")/.."
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
python src/prepare_data.py --source "${1:-tiny_shakespeare}"
