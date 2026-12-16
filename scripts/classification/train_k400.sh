#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${DATA_DIR:?Set DATA_DIR to the Kinetics-400 root}"

CONFIG="${CONFIG:-${ROOT}/configs/classification/k400.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/runs/classification_k400}"
NUM_GPUS="${NUM_GPUS:-8}"

python -m playground \
  --config "${CONFIG}" \
  --output_dir "${OUTPUT_DIR}" \
  --data_dir "${DATA_DIR}" \
  --num_gpus "${NUM_GPUS}" \
  "$@"

