python preprocess_text.py

# phase 1

python scripts/train_baseline_upstream.py \
  --repo-root /mnt/vm_storage/ai/kiennt/scpc-deepsc/ \
  --channel AWGN \
  --seed 42 \
  --epochs 80 \
  --batch-size 128 \
  --checkpoint-path runs/phase1/baseline_awgn/checkpoint.pth

python scripts/train_baseline_upstream.py \
  --repo-root /mnt/vm_storage/ai/kiennt/scpc-deepsc/ \
  --channel Rayleigh \
  --seed 42 \
  --epochs 80 \
  --batch-size 128 \
  --checkpoint-path runs/phase1/baseline_rayleigh/checkpoint.pth

python scripts/evaluate_baseline_upstream.py \
  --repo-root /mnt/vm_storage/ai/kiennt/scpc-deepsc/ \
  --checkpoint-path runs/phase1/baseline_awgn/checkpoint.pth/ \
  --channel AWGN \
  --snr-list 0 5 10 15 20 \
  --save-json runs/phase1/baseline_awgn/eval_baseline_awgn.json

python scripts/evaluate_baseline_upstream.py \
  --repo-root /mnt/vm_storage/ai/kiennt/scpc-deepsc/ \
  --checkpoint-path runs/phase1/baseline_rayleigh/checkpoint.pth/ \
  --channel Rayleigh \
  --snr-list 0 5 10 15 20 \
  --save-json runs/phase1/baseline_rayleigh/eval_baseline_rayleigh.json

# phase 2

export PYTHONPATH=$(pwd)

python scripts/train_scpc.py \
  --checkpoint-path runs/phase2/scpc_prot_rayleigh \
  --channel Rayleigh \
  --lambda-corr 0.0 \
  --lambda-prot 0.05 \
  --epochs 80 \
  --batch-size 128 \
  --seed 42

python scripts/train_scpc.py \
  --checkpoint-path runs/phase2/scpc_prot_awgn \
  --channel AWGN \
  --lambda-corr 0.0 \
  --lambda-prot 0.05 \
  --epochs 80 \
  --batch-size 128 \
  --seed 42

python scripts/evaluate_scpc_extended.py \
  --checkpoint-path runs/phase2/scpc_prot_rayleigh/best_model.pth \
  --channel Rayleigh \
  --snr-list 0 5 10 15 20 \
  --save-json runs/phase2/eval_prot_rayleigh.json

python scripts/evaluate_scpc_extended.py \
  --checkpoint-path runs/phase2/scpc_prot_awgn/best_model.pth \
  --channel AWGN \
  --snr-list 0 5 10 15 20 \
  --save-json runs/phase2/eval_prot_awgn.json


# phase 3

python scripts/train_scpc.py \
  --checkpoint-path runs/phase3/scpc_full_rayleigh \
  --channel Rayleigh \
  --lambda-corr 0.5 \
  --lambda-prot 0.05 \
  --epochs 80 \
  --batch-size 128 \
  --seed 42

python scripts/train_scpc.py \
  --checkpoint-path runs/phase3/scpc_full_awgn \
  --channel AWGN \
  --lambda-corr 0.5 \
  --lambda-prot 0.05 \
  --epochs 80 \
  --batch-size 128 \
  --seed 42

python scripts/evaluate_scpc_extended.py \
  --checkpoint-path runs/phase3/scpc_full_rayleigh/best_model.pth \
  --channel Rayleigh \
  --snr-list 0 5 10 15 20 \
  --save-json runs/phase3/eval_full_rayleigh.json

python scripts/evaluate_scpc_extended.py \
  --checkpoint-path runs/phase3/scpc_full_awgn/best_model.pth \
  --channel AWGN \
  --snr-list 0 5 10 15 20 \
  --save-json runs/phase3/eval_full_awgn.json



# phase 4

python scripts/train_scpc.py \
  --checkpoint-path runs/phase4/scpc_corr_rayleigh \
  --channel Rayleigh \
  --lambda-corr 0.5 \
  --lambda-prot 0.0 \
  --epochs 80 \
  --batch-size 128 \
  --seed 42


python scripts/train_scpc.py \
  --checkpoint-path runs/phase4/scpc_corr_awgn \
  --channel AWGN \
  --lambda-corr 0.5 \
  --lambda-prot 0.0 \
  --epochs 80 \
  --batch-size 128 \
  --seed 42


python scripts/evaluate_scpc_extended.py \
  --checkpoint-path runs/phase4/scpc_corr_rayleigh/best_model.pth \
  --channel Rayleigh \
  --snr-list 0 5 10 15 20 \
  --save-json runs/phase4/eval_corr_rayleigh.json


python scripts/evaluate_scpc_extended.py \
  --checkpoint-path runs/phase4/scpc_corr_awgn/best_model.pth \
  --channel AWGN \
  --snr-list 0 5 10 15 20 \
  --save-json runs/phase4/eval_corr_awgn.json


# phase 5

python scripts/train_scpc.py \
  --checkpoint-path runs/phase5/scpc_full_rich_rayleigh \
  --channel Rayleigh \
  --epochs 80 \
  --lambda-prot 0.05 \
  --lambda-corr 0.5 \
  --seed 42 \
  --batch-size 128 \
  --use-rich-context

python scripts/train_scpc.py \
  --checkpoint-path runs/phase5/scpc_full_rich_awgn \
  --channel AWGN \
  --epochs 80 \
  --lambda-prot 0.05 \
  --lambda-corr 0.5 \
  --seed 42 \
  --batch-size 128 \
  --use-rich-context

python scripts/evaluate_scpc_extended.py \
  --checkpoint-path runs/phase5/scpc_full_rich_rayleigh/best_model.pth \
  --channel Rayleigh \
  --snr-list 0 5 10 15 20 \
  --save-json runs/phase5/eval_rich_rayleigh.json \
  --use-rich-context

python scripts/evaluate_scpc_extended.py \
  --checkpoint-path runs/phase5/scpc_full_rich_awgn/best_model.pth \
  --channel AWGN \
  --snr-list 0 5 10 15 20 \
  --save-json runs/phase5/eval_rich_awgn.json \
  --use-rich-context



# check more









