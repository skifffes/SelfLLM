#!/bin/bash
# Three runs, one variable at a time: full model / no positional embedding / no causal mask.
set -e
cd "$(dirname "$0")/.."

STEPS=${STEPS:-600}
SIZE=${SIZE:-small}

python src/train.py --preset $SIZE --max-steps $STEPS --out-dir runs/base --tag "full"
python src/train.py --preset $SIZE --max-steps $STEPS --out-dir runs/no_pos --tag "no_pos_emb" --no-pos-emb
python src/train.py --preset $SIZE --max-steps $STEPS --out-dir runs/no_mask --tag "no_causal_mask" --no-causal-mask

python src/compare.py runs/base runs/no_pos runs/no_mask --out runs/ablation.png
