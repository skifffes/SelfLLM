#!/usr/bin/env bash
# E1 主实验：4090 档（20M–50M 参数，token 预算 10M，墙钟上限 45min/run）
# 顺序：显存检测 -> 核心实现自测 -> 因果掩码单测 -> 冒烟 -> 主训练 -> 掩码消融 -> 曲线
#
# 核心实现（src/core_gpt.py）是练习题。要复现 README 里已记录的数字、但还没写完时：
#     E1_CORE=reference bash scripts/run_e1_main.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export E1_CORE=${E1_CORE:-student}

TOKENS=${TOKENS:-10000000}
BUDGET_MIN=${BUDGET_MIN:-45}
COMMON="--preset e1_24m --config configs/e1_4090.yaml --max-tokens $TOKENS --time-budget-min $BUDGET_MIN --eval-interval 25 --eval-iters 40"

echo "########## 0. GPU check ##########"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv || true
$PY - <<'PY'
import torch
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| available", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("device", p.name, "| total_GiB", round(p.total_memory / 1024**3, 2), "| bf16", torch.cuda.is_bf16_supported())
PY

echo "########## 1a. core_gpt self-check (student vs reference) ##########"
$PY tests/test_core_gpt.py

echo "########## 1b. causal-mask unit tests ##########"
$PY tests/test_mask.py

echo "########## 2. smoke (tiny, 60 steps) ##########"
$PY src/train.py --preset tiny --out-dir runs/smoke_4090 --max-steps 60 --eval-interval 30 --eval-iters 10 \
  --tag smoke --sample-tokens 120 2>&1 | tail -6

echo "########## 3. main run: e1_24m, ${TOKENS} tokens ##########"
$PY src/train.py $COMMON --out-dir runs/e1_main --tag main_24m 2>&1 | tail -14

echo "########## 4. ablation: no causal mask (same budget) ##########"
$PY src/train.py $COMMON --out-dir runs/e1_nomask --tag no_mask_24m --no-causal-mask 2>&1 | tail -14

echo "########## 5. curve ##########"
$PY src/compare.py runs/e1_main runs/e1_nomask --out runs/e1_curve.png \
  --title "E1 24M: causal mask on/off (10M tokens)"

echo "########## 6. summaries ##########"
for d in runs/e1_main runs/e1_nomask; do echo "--- $d"; cat $d/summary.json; echo; done
echo "########## done ##########"
