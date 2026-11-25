#!/bin/bash
# 30-step smoke test: proves the GPU, bf16 autocast and the whole pipeline work.
set -e
cd "$(dirname "$0")/.."

if [ ! -f data/tokenizer.json ]; then
  python src/prepare_data.py --source synthetic
fi

python src/shapes.py --out docs/tensor_shapes.md
python src/train.py --preset tiny --max-steps 30 --eval-interval 15 --eval-iters 5 \
  --batch-size 16 --block-size 128 --sample-tokens 80 --out-dir runs/smoke --tag smoke
python src/sample.py --ckpt runs/smoke/ckpt.pt --tokens 80
