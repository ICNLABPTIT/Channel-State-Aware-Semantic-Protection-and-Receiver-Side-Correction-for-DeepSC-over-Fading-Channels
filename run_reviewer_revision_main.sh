#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT=${1:?"Usage: $0 DATA_ROOT [OUT_ROOT] [EPOCHS]"}
OUT_ROOT=${2:-runs/reviewer_revision}
EPOCHS=${3:-80}
BATCH_SIZE=${BATCH_SIZE:-128}
SEEDS=(${SEEDS:-42 43 44 45 46})
METHODS=(baseline tx_only rx_only no_context_full scpc_full)
CHANNELS=(AWGN Rayleigh)

for channel in "${CHANNELS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    for method in "${METHODS[@]}"; do
      run_dir="${OUT_ROOT}/${method}_${channel}_seed${seed}"
      echo "[START] train method=${method} channel=${channel} seed=${seed}"
      python scripts/reviewer_revision/train_revision.py \
        --data-root "${DATA_ROOT}" \
        --out-dir "${run_dir}" \
        --method "${method}" \
        --channel "${channel}" \
        --seed "${seed}" \
        --epochs "${EPOCHS}" \
        --batch-size "${BATCH_SIZE}" \
        --resume

      calibration_args=()
      if [[ "${method}" == "rx_only" || "${method}" == "no_context_full" || "${method}" == "scpc_full" ]]; then
        python scripts/reviewer_revision/calibrate_confidence.py \
          --data-root "${DATA_ROOT}" \
          --checkpoint "${run_dir}/best_model.pt" \
          --out-file "${run_dir}/calibration.json" \
          --batch-size "${BATCH_SIZE}"
        calibration_args=(--calibration-file "${run_dir}/calibration.json")
      fi

      echo "[START] evaluate method=${method} channel=${channel} seed=${seed}"
      python scripts/reviewer_revision/evaluate_revision.py \
        --data-root "${DATA_ROOT}" \
        --checkpoint "${run_dir}/best_model.pt" \
        --out-dir "${run_dir}/eval" \
        --batch-size "${BATCH_SIZE}" \
        --evaluation-seed 20260 \
        "${calibration_args[@]}"
      if [[ "${seed}" == "${SEEDS[0]}" ]]; then
        python scripts/reviewer_revision/profile_complexity.py \
          --data-root "${DATA_ROOT}" \
          --checkpoint "${run_dir}/best_model.pt" \
          --out-json "${run_dir}/complexity.json"
      fi
      echo "[DONE] method=${method} channel=${channel} seed=${seed}"
    done
  done
done

python scripts/reviewer_revision/aggregate_results.py \
  --input-root "${OUT_ROOT}" \
  --out-dir "${OUT_ROOT}/aggregate"
python scripts/reviewer_revision/compare_complexity.py \
  --input-root "${OUT_ROOT}" \
  --out-csv "${OUT_ROOT}/aggregate/complexity_comparison.csv"
python scripts/reviewer_revision/analyze_rayleigh_5db.py \
  --input-root "${OUT_ROOT}" \
  --out-csv "${OUT_ROOT}/aggregate/rayleigh_5db_diagnostics.csv"

echo "[DONE] main reviewer-revision protocol"
