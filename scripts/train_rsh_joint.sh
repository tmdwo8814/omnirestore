#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
torchrun --standalone --nproc_per_node="${NPROC:-2}" train_rsh_joint.py \
  --data-root "${DATA_ROOT:-/dataset/yk/semiwir_rsh}" \
  --output "${OUTPUT:-runs/rsh_joint}" \
  --batch-size "${BATCH_SIZE:-4}" --warmup-epochs "${WARMUP_EPOCHS:-2}" \
  --max-epochs "${MAX_EPOCHS:-100}" --val-interval "${VAL_INTERVAL:-5}" \
  --conditioning dual --expected-val-per-weather 1250 "$@"
