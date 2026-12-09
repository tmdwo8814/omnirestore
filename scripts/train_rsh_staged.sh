#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

export CUDA_VISIBLE_DEVICES="${RSH_VISIBLE_GPUS:-0,1,2}"
NPROC="${NPROC:-3}"
ROOT="${OUTPUT:-runs/rsh_staged_v3}"
TEXT_CACHE="${TEXT_CACHE:-${ROOT}/clip_text_features.pt}"
common=(--data-root "${DATA_ROOT:-/dataset/yk/semiwir_rsh}" --batch-size "${BATCH_SIZE:-8}"
        --val-interval "${VAL_INTERVAL:-20}" --expected-val-per-weather 1250
        --rgb-only-condition "${RGB_ONLY_CONDITION:-zero}")
if [[ "${AMP:-0}" == "1" ]]; then
  common+=(--amp)
fi

echo "Visible physical GPUs: ${CUDA_VISIBLE_DEVICES}; processes: ${NPROC}; per-GPU batch: ${BATCH_SIZE:-8}"
python3 train_rsh_staged.py --stage prepare --text-cache "${TEXT_CACHE}"
torchrun --standalone --nproc_per_node="${NPROC}" train_rsh_staged.py \
  --stage stage1 --output "${ROOT}/stage1" --text-cache "${TEXT_CACHE}" \
  --max-epochs "${STAGE1_EPOCHS:-30}" "${common[@]}"
torchrun --standalone --nproc_per_node="${NPROC}" train_rsh_staged.py \
  --stage stage2 --output "${ROOT}/stage2" --stage1-checkpoint "${ROOT}/stage1/best.pt" \
  --max-epochs "${MAX_EPOCHS:-200}" "${common[@]}" "$@"
