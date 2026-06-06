#!/bin/bash
# run_phase2_final.sh

export PYTHONPATH="."

# Tham số P6 đã được khóa
alpha=0.3
lambda_prot=0.02
scale_min=0.5
lambda_corr=0.5

echo "=========================================================="
echo "BẮT ĐẦU CHẠY GIAI ĐOẠN 2: CORRECTOR-ONLY & FULL SCPC"
echo "=========================================================="

for ch in "AWGN" "Rayleigh"; do
  
  # ---------------------------------------------------------
  # NHÁNH 1: CORRECTOR-ONLY (Tắt Protection)
  # ---------------------------------------------------------
  out_corr="runs/20260423/corrector_only_${ch}"
  echo ">>> Đang chạy Corrector-Only kênh ${ch}..."
  
  python scripts/train_scpc.py \
    --channel ${ch} \
    --checkpoint-path ${out_corr} \
    --lambda-corr ${lambda_corr} \
    --epochs 80 \
    --batch-size 128 \
    --seed 42 \
    --disable-protection
    
  python scripts/evaluate_scpc_extended.py \
    --checkpoint-path ${out_corr}/best_model.pth \
    --channel ${ch} \
    --snr-list 0 5 10 15 20 \
    --save-json ${out_corr}/eval.json \
    --disable-protection

  # ---------------------------------------------------------
  # NHÁNH 2: FULL SCPC (P6 + Corrector)
  # ---------------------------------------------------------
  out_full="runs/20260423/full_scpc_${ch}"
  echo ">>> Đang chạy Full SCPC kênh ${ch}..."
  
  python scripts/train_scpc.py \
    --channel ${ch} \
    --checkpoint-path ${out_full} \
    --alpha ${alpha} \
    --lambda-prot ${lambda_prot} \
    --scale-min ${scale_min} \
    --lambda-corr ${lambda_corr} \
    --epochs 80 \
    --batch-size 128 \
    --seed 42
    
  python scripts/evaluate_scpc_extended.py \
    --checkpoint-path ${out_full}/best_model.pth \
    --channel ${ch} \
    --alpha ${alpha} \
    --scale-min ${scale_min} \
    --snr-list 0 5 10 15 20 \
    --save-json ${out_full}/eval.json

done

echo "HOÀN THÀNH GIAI ĐOẠN 2!"