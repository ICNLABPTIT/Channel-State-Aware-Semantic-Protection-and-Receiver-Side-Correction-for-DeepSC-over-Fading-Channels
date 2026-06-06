#!/bin/bash
# run_final_comparison.sh

export PYTHONPATH="."

# Tham số P6 chốt hạ
a=0.3
l=0.02
s=0.5
lc=0.5

echo "=========================================================="
echo "CHẠY CHỐT HẠ: PROT-ONLY vs CORR-ONLY vs FULL SCPC"
echo "=========================================================="

for ch in "AWGN" "Rayleigh"; do
  
  # 0. NHÁNH BASELINE
  out_base="runs/final_20260609_seed44/baseline_${ch}"
  echo ">>> Đang chạy Baseline kênh ${ch}..."
  python scripts/train_baseline_upstream.py --channel ${ch} --checkpoint-path ${out_base} \
    --epochs 80 --batch-size 128 --seed 44
    
  python scripts/evaluate_baseline_upstream.py --checkpoint-path ${out_base} --checkpoint-file ${out_base}/checkpoint_80.pth \
    --channel ${ch} --snr-list 0 5 10 15 20 --save-json ${out_base}/eval.json

  # 1. NHÁNH PROTECTION-ONLY
  out_prot="runs/final_20260609_seed44/prot_only_${ch}"
  echo ">>> Đang chạy Protection-Only kênh ${ch}..."
  python scripts/train_scpc.py --channel ${ch} --checkpoint-path ${out_prot} \
    --alpha ${a} --lambda-prot ${l} --scale-min ${s} --epochs 80 --batch-size 128 --seed 44 --disable-corrector
    
  python scripts/evaluate_scpc_extended.py --checkpoint-path ${out_prot}/best_model.pth \
    --channel ${ch} --alpha ${a} --scale-min ${s} --snr-list 0 5 10 15 20 \
    --save-json ${out_prot}/eval.json --disable-corrector

  # 2. NHÁNH CORRECTOR-ONLY
  out_corr="runs/final_20260609_seed44/corr_only_${ch}"
  echo ">>> Đang chạy Corrector-Only kênh ${ch}..."
  python scripts/train_scpc.py --channel ${ch} --checkpoint-path ${out_corr} \
    --lambda-corr ${lc} --epochs 80 --batch-size 128 --seed 44 --disable-protection
    
  python scripts/evaluate_scpc_extended.py --checkpoint-path ${out_corr}/best_model.pth \
    --channel ${ch} --snr-list 0 5 10 15 20 --save-json ${out_corr}/eval.json --disable-protection

  # 3. NHÁNH FULL SCPC
  out_full="runs/final_20260609_seed44/full_scpc_${ch}"
  echo ">>> Đang chạy Full SCPC kênh ${ch}..."
  python scripts/train_scpc.py --channel ${ch} --checkpoint-path ${out_full} \
    --alpha ${a} --lambda-prot ${l} --scale-min ${s} --lambda-corr ${lc} --epochs 80 --batch-size 128 --seed 44
    
  python scripts/evaluate_scpc_extended.py --checkpoint-path ${out_full}/best_model.pth \
    --channel ${ch} --alpha ${a} --scale-min ${s} --snr-list 0 5 10 15 20 --save-json ${out_full}/eval.json

done