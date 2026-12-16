#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${DATA_DIR:?Set DATA_DIR to the prepared UCF101 root}"
: "${K400_CHECKPOINT:?Set K400_CHECKPOINT to the pretrained classifier weights}"

SOURCE_CONFIG="${SOURCE_CONFIG:-${ROOT}/configs/classification/k400.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/runs/classification_ucf101_split1}"
NUM_GPUS="${NUM_GPUS:-4}"
BASE_CONFIG="${OUTPUT_DIR}/config.base.json"
LAUNCH_CONFIG="${OUTPUT_DIR}/config.launch.json"

mkdir -p "${OUTPUT_DIR}"
python -m octvideo.ucf101.build_k400_finetune_config \
  --source "${SOURCE_CONFIG}" \
  --checkpoint "${K400_CHECKPOINT}" \
  --output "${BASE_CONFIG}"
python -m octvideo.ucf101.launch \
  --config "${BASE_CONFIG}" \
  --output "${LAUNCH_CONFIG}" \
  --num-gpus "${NUM_GPUS}" \
  --official-split 1
python -m playground \
  --config "${LAUNCH_CONFIG}" \
  --output_dir "${OUTPUT_DIR}" \
  --data_dir "${DATA_DIR}" \
  --num_gpus "${NUM_GPUS}" \
  "$@"

