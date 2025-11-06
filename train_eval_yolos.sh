#!/usr/bin/env bash
set -euo pipefail

# Fixed settings (no CLI args)
DATA_DIR="./datasets/knee-oa-5classes"   # ImageFolder root containing train/val[/test]
OUT_PROJECT="knee-oa"                   # YOLO output directory (project)
TEST_SPLIT_DIR="${DATA_DIR}/test"         # Test split path (ImageFolder structure)

echo "DATA_DIR        = ${DATA_DIR}"
echo "TEST_SPLIT_DIR  = ${TEST_SPLIT_DIR}"
echo "OUT_PROJECT     = ${OUT_PROJECT}"
echo

mkdir -p "${OUT_PROJECT}"

shopt -s nullglob
cfgs=(configs_yolo/*.yaml)
shopt -u nullglob

if [[ ${#cfgs[@]} -eq 0 ]]; then
  echo "No configs found in configs_yolo/*.yaml" >&2
  exit 1
fi

for cfg in "${cfgs[@]}"; do
  exp_name="$(basename "${cfg%.*}")"
  run_dir="${OUT_PROJECT}/${exp_name}"
  weights_path="${run_dir}/weights/best.pt"

  echo "============================================================"
  echo "Training config: ${cfg}"
  echo "Experiment name: ${exp_name}"
  echo "Output dir     : ${run_dir}"
  echo "============================================================"

  # Train YOLO classification
  uv run yolo classify \
    cfg="${cfg}" \
    mode="train" \
    device=0 \
    data="${DATA_DIR}" \
    patience=20 \
    project="${OUT_PROJECT}" \
    name="${exp_name}"

  echo
  echo "Checking for trained weights at: ${weights_path}"
  if [[ ! -f "${weights_path}" ]]; then
    echo "WARNING: best.pt not found for ${exp_name}. Skipping evaluation." >&2
    continue
  fi

  echo "Evaluating: ${exp_name}"
  uv run python3 evaluate_yolo_model.py \
    --model-train-dir "${run_dir}" \
    --test_data_dir "${TEST_SPLIT_DIR}"

  echo
done

echo "All trainings and evaluations completed."
