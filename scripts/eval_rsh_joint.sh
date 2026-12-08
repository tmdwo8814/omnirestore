#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
torchrun --standalone --nproc_per_node="${NPROC:-2}" train_rsh_joint.py \
  --eval-only \
  --checkpoint "${CHECKPOINT:-runs/rsh_joint/best.pt}" \
  --data-root "${DATA_ROOT:-/dataset/yk/semiwir_rsh}" \
  --output "${REPORT_DIR:-runs/rsh_joint/report}" \
  --eval-modes both --expected-val-per-weather 1250 "$@"
