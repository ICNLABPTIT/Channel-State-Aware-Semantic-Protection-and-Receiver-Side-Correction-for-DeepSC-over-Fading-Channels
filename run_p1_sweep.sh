#!/bin/bash
# run_p1_sweep.sh

export PYTHONPATH="."

alphas=(0.1 0.2 0.3 0.1 0.2 0.3)
lambdas=(0.01 0.01 0.01 0.02 0.02 0.02)

for i in {0..5}; do
  run_id=$((i+1))
  a=${alphas[$i]}
  l=${lambdas[$i]}
  
  echo "============================================="
  echo "ĐANG CHẠY SWEEP P${run_id}: Alpha=${a}, Lambda_Prot=${l}"
  echo "============================================="
  
  for ch in "AWGN" "Rayleigh"; do
    out="runs/20260424/sweep_p${run_id}_${ch}"
    
    # Chạy Train (Tắt Corrector để đo thuần Protection)
    python scripts/train_scpc.py \
      --channel ${ch} \
      --checkpoint-path ${out} \
      --alpha ${a} \
      --scale-min 0.5 \
      --lambda-prot ${l} \
      --epochs 80 \
      --batch-size 128 \
      --seed 42 \
      --disable-corrector
      
    # Chạy Eval
    python scripts/evaluate_scpc_extended.py \
      --checkpoint-path ${out}/best_model.pth \
      --channel ${ch} \
      --snr-list 0 5 10 15 20 \
      --save-json ${out}/eval.json \
      --disable-corrector
  done
done