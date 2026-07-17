#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT=${1:?"Usage: $0 DATA_ROOT CHECKPOINT OUT_ROOT"}
CHECKPOINT=${2:?"Usage: $0 DATA_ROOT CHECKPOINT OUT_ROOT"}
OUT_ROOT=${3:?"Usage: $0 DATA_ROOT CHECKPOINT OUT_ROOT"}
mkdir -p "${OUT_ROOT}"
CALIBRATION=$(dirname "${CHECKPOINT}")/calibration.json
CAL_ARGS=()
[[ -f "${CALIBRATION}" ]] && CAL_ARGS=(--calibration-file "${CALIBRATION}")

# Context-removal controls: these isolate whether the gain comes from CSI.
for mode in causal zero shuffled; do
  python scripts/reviewer_revision/evaluate_revision.py \
    --data-root "${DATA_ROOT}" --checkpoint "${CHECKPOINT}" \
    --out-dir "${OUT_ROOT}/context_${mode}" \
    --context-mode "${mode}" --snr-list 0 5 10 15 20 \
    "${CAL_ARGS[@]}"
done

# Pilot and feedback sensitivity under Rayleigh fading.
for pilots in 2 4 8 16; do
  python scripts/reviewer_revision/evaluate_revision.py \
    --data-root "${DATA_ROOT}" --checkpoint "${CHECKPOINT}" \
    --out-dir "${OUT_ROOT}/pilots_${pilots}" \
    --pilot-symbols "${pilots}" --snr-list 0 5 10 15 20 \
    "${CAL_ARGS[@]}"
done
for bits in 1 2 4 8; do
  python scripts/reviewer_revision/evaluate_revision.py \
    --data-root "${DATA_ROOT}" --checkpoint "${CHECKPOINT}" \
    --out-dir "${OUT_ROOT}/feedback_bits_${bits}" \
    --feedback-bits "${bits}" --snr-list 0 5 10 15 20 \
    "${CAL_ARGS[@]}"
done
for delay in 0 1 2 4; do
  python scripts/reviewer_revision/evaluate_revision.py \
    --data-root "${DATA_ROOT}" --checkpoint "${CHECKPOINT}" \
    --out-dir "${OUT_ROOT}/feedback_delay_${delay}" \
    --feedback-delay "${delay}" --snr-list 0 5 10 15 20 \
    "${CAL_ARGS[@]}"
done

# Mechanism and complexity diagnostics.
python scripts/reviewer_revision/analyze_protection_scores.py \
  --data-root "${DATA_ROOT}" --checkpoint "${CHECKPOINT}" \
  --out-dir "${OUT_ROOT}/protection_score" --snr-db 5
python scripts/reviewer_revision/profile_complexity.py \
  --data-root "${DATA_ROOT}" --checkpoint "${CHECKPOINT}" \
  --out-json "${OUT_ROOT}/complexity.json"

echo "[DONE] reviewer-revision diagnostics"
