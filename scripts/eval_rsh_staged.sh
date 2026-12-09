#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES="${RSH_VISIBLE_GPUS:-0,1,2}"
torchrun --standalone --nproc_per_node="${NPROC:-3}" train_rsh_staged.py \
  --stage eval --checkpoint "${CHECKPOINT:-runs/rsh_staged_v3/stage2/best.pt}" \
  --data-root "${DATA_ROOT:-/dataset/yk/semiwir_rsh}" \
  --output "${REPORT_DIR:-runs/rsh_staged_v3/report}" \
  --eval-modes both --expected-val-per-weather 1250 "$@"
