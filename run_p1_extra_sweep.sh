#!/bin/bash
# run_p1_sweep.sh

export PYTHONPATH="."

a=0.3
l=0.02
scale_mins=(0.3 0.4 0.6 0.7)

for i in {0..3}; do
  scale_min=${scale_mins[$i]}
  echo "============================================="
  echo "ĐANG CHẠY SWEEP scale_min=${scale_min}, Alpha=${a}, Lambda_Prot=${l}"
  echo "============================================="

  for ch in "AWGN" "Rayleigh"; do
    out="runs/20260413/sweep_scale_min_${scale_min}_${ch}"
    
    # Chạy Train (Tắt Corrector để đo thuần Protection)
#    python scripts/train_scpc.py \
#      --channel ${ch} \
#      --checkpoint-path ${out} \
#      --alpha ${a} \
#      --scale-min ${scale_min} \
#      --lambda-prot ${l} \
#      --epochs 80 \
#      --batch-size 128 \
#      --seed 42 \
#      --disable-corrector
      
    # Chạy Eval
    python scripts/evaluate_scpc_extended.py \
      --checkpoint-path ${out}/best_model.pth \
      --channel ${ch} \
      --alpha ${a} \
      --scale-min ${scale_min} \
      --snr-list 0 5 10 15 20 \
      --save-json ${out}/eval.json \
      --disable-corrector
  done
done
