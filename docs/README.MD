python scripts/train_baseline_upstream.py \
  --repo-root /mnt/vm_storage/ai/kiennt/scpc-deepsc/ \
  --channel AWGN \
  --checkpoint-path runs/baseline_awgn/checkpoint.pth


python scripts/evaluate_baseline_upstream.py \
  --repo-root /mnt/vm_storage/ai/kiennt/scpc-deepsc/ \
  --checkpoint-path runs/baseline_awgn/checkpoint.pth \
  --channel AWGN \
  --snr-list 0 5 10 15 20 \
  --save-json runs/baseline_awgn/eval.json


PYTHONPATH=/mnt/vm_storage/ai/kiennt/scpc-deepsc/ python scripts/train_scpc.py \
  --channel Rayleigh \
  --checkpoint-path runs/scpc_rayleigh \
  --train-snr-list 0 5 10 15 20 \
  --eval-snr-list 0 5 10 15 20 \
  --data-root /mnt/vm_storage/ai/kiennt/scpc-deepsc/data/


PYTHONPATH=/mnt/vm_storage/ai/kiennt/scpc-deepsc/ python scripts/evaluate_scpc_extended.py \
  --checkpoint-path runs/scpc_rayleigh/checkpoint_last.pth \
  --channel Rayleigh \
  --snr-list 0 5 10 15 20 \
  --save-json runs/scpc_rayleigh/eval_extended.json
  --data-root /mnt/vm_storage/ai/kiennt/scpc-deepsc/data/



python scripts/compare_protocol_scpc.py \
  --baseline-json runs/baseline_awgn/eval.json \
  --scpc-prot-json runs/scpc_rayleigh/eval_extended.json \
  --scpc-full-json runs/scpc_rayleigh/eval_extended.json \
  --out runs/compare_awgn_rayleigh.json


python scripts/train_baseline_upstream.py \
  --repo-root /mnt/vm_storage/ai/kiennt/scpc-deepsc/ \
  --channel Rayleigh \
  --checkpoint-path runs/baseline_rayleigh/checkpoint.pth

PYTHONPATH=/mnt/vm_storage/ai/kiennt/scpc-deepsc/ python scripts/train_scpc.py \
  --channel AWGN \
  --checkpoint-path runs/scpc_awgn \
  --train-snr-list 0 5 10 15 20 \
  --eval-snr-list 0 5 10 15 20 \
  --data-root /mnt/vm_storage/ai/kiennt/scpc-deepsc/data/

python scripts/evaluate_baseline_upstream.py \
  --repo-root /mnt/vm_storage/ai/kiennt/scpc-deepsc/ \
  --checkpoint-path runs/baseline_rayleigh/checkpoint.pth \
  --channel Rayleigh \
  --snr-list 0 5 10 15 20 \
  --save-json runs/baseline_rayleigh/eval.json

PYTHONPATH=/mnt/vm_storage/ai/kiennt/scpc-deepsc/ python scripts/evaluate_scpc_extended.py \
  --checkpoint-path runs/scpc_awgn/checkpoint_last.pth \
  --channel AWGN \
  --snr-list 0 5 10 15 20 \
  --save-json runs/scpc_awgn/eval_extended.json
  --data-root /mnt/vm_storage/ai/kiennt/scpc-deepsc/data/

PHASE 2

export PYTHONPATH=$(pwd)

# 1. Train trên Rayleigh (Để đo chênh lệch với Baseline ở môi trường khắc nghiệt)
python scripts/train_scpc.py \
  --checkpoint-path runs/phase2/scpc_prot_rayleigh \
  --channel Rayleigh \
  --lambda-corr 0.0 --lambda-prot 0.05 \
  --epochs 80

# 2. Train trên AWGN (Để chứng minh không làm giảm hiệu năng ở môi trường tốt)
python scripts/train_scpc.py \
  --checkpoint-path runs/phase2/scpc_prot_awgn \
  --channel AWGN \
  --lambda-corr 0.0 --lambda-prot 0.05 \
  --epochs 80


