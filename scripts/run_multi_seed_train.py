#!/usr/bin/env python3
"""
Multi-seed training pipeline for DeepSC / SCPC-DeepSC comparison.

Methods:
  - baseline:  Vanilla DeepSC
  - tx_prot:   DeepSC + Tx Semantic Protection only
  - rx_corr:   DeepSC + Rx Semantic Corrector only
  - scpc_full: SCPC-DeepSC (Protection + Corrector)

Usage:
  python scripts/run_multi_seed_train.py --out-root runs/multi_seed
  python scripts/run_multi_seed_train.py --methods baseline tx_prot --seeds 42 43
  python scripts/run_multi_seed_train.py --skip-existing   # resume interrupted runs
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import EurDataset, collate_data
from models.transceiver import DeepSC
from models.deepsc_scpc_wrapper import DeepSC_SCPC
from utils import SNR_to_noise, initNetParams, train_step, val_step
from utils_scpc import (
    setup_seed, train_step_scpc, mean_eval_loss,
    sample_train_snr, save_run_config, device,
)

# ─── Method definitions ──────────────────────────────────────────────
METHODS = {
    "baseline": {
        "is_baseline": True,
        "use_protection": False,
        "use_corrector": False,
        "label": "DeepSC Baseline",
    },
    "tx_prot": {
        "is_baseline": False,
        "use_protection": True,
        "use_corrector": False,
        "label": "Tx Protection",
    },
    "rx_corr": {
        "is_baseline": False,
        "use_protection": False,
        "use_corrector": True,
        "label": "Rx Correction",
    },
    "scpc_full": {
        "is_baseline": False,
        "use_protection": True,
        "use_corrector": True,
        "label": "SCPC-DeepSC",
    },
}


def parse_args():
    p = argparse.ArgumentParser(description="Multi-seed training pipeline")
    p.add_argument('--out-root', default='runs/multi_seed', type=str)
    p.add_argument('--data-root',
                   default='/mnt/vm_storage/ai/kiennt/scpc-deepsc/data/', type=str)
    p.add_argument('--methods', nargs='+',
                   default=['baseline', 'tx_prot', 'rx_corr', 'scpc_full'])
    p.add_argument('--channels', nargs='+', default=['AWGN', 'Rayleigh'])
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--d-model', type=int, default=128)
    p.add_argument('--dff', type=int, default=512)
    p.add_argument('--num-layers', type=int, default=4)
    p.add_argument('--num-heads', type=int, default=8)
    p.add_argument('--max-length', type=int, default=30)
    # SCPC hyper-parameters (from run_final_comparison.sh)
    p.add_argument('--alpha', type=float, default=0.3)
    p.add_argument('--lambda-prot', type=float, default=0.02)
    p.add_argument('--scale-min', type=float, default=0.5)
    p.add_argument('--lambda-corr', type=float, default=0.5)
    p.add_argument('--context-dim', type=int, default=32)
    p.add_argument('--corr-layers', type=int, default=2)
    p.add_argument('--train-snr-list', nargs='+', type=float,
                   default=[0, 5, 10, 15, 20])
    p.add_argument('--eval-snr-list', nargs='+', type=float,
                   default=[0, 5, 10, 15, 20])
    p.add_argument('--skip-existing', action='store_true',
                   help='Skip runs whose best_model.pth already exists')
    return p.parse_args()


# ─── Vocab helper ────────────────────────────────────────────────────
def load_vocab(data_root):
    vf = os.path.join(data_root, 'europarl/vocab.json')
    vocab = json.load(open(vf, 'rb'))
    tok2idx = vocab['token_to_idx']
    return tok2idx, len(tok2idx), tok2idx["<PAD>"]


# ─── Baseline training (matches original main.py logic) ─────────────
def train_baseline_run(args, channel, seed, save_dir):
    setup_seed(seed)
    tok2idx, num_vocab, pad_idx = load_vocab(args.data_root)

    train_loader = DataLoader(
        EurDataset('train'), batch_size=args.batch_size,
        num_workers=0, pin_memory=True, collate_fn=collate_data)
    val_loader = DataLoader(
        EurDataset('test'), batch_size=args.batch_size,
        num_workers=0, pin_memory=True, collate_fn=collate_data)

    model = DeepSC(
        args.num_layers, num_vocab, num_vocab, num_vocab, num_vocab,
        args.d_model, args.num_heads, args.dff, 0.1,
    ).to(device)
    initNetParams(model)

    criterion = nn.CrossEntropyLoss(reduction='none')
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr,
        betas=(0.9, 0.98), eps=1e-8, weight_decay=5e-4)

    history = []
    best_val = float('inf')

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        # Original main.py: single random noise_std per epoch (SNR 5‑10)
        noise_std = float(
            np.random.uniform(SNR_to_noise(5), SNR_to_noise(10)))

        train_losses = []
        pbar = tqdm(train_loader,
                    desc=f"[baseline/{channel}/s{seed}] E{epoch+1}")
        for sents in pbar:
            sents = sents.to(device)
            loss = train_step(model, sents, sents, noise_std,
                              pad_idx, optimizer, criterion, channel)
            train_losses.append(loss)
            pbar.set_description(
                f"[baseline/{channel}/s{seed}] E{epoch+1} L={loss:.4f}")

        # Validation (original main.py uses fixed n_var=0.1)
        model.eval()
        val_losses = []
        with torch.no_grad():
            for sents in val_loader:
                sents = sents.to(device)
                vl = val_step(model, sents, sents, 0.1,
                              pad_idx, criterion, channel)
                val_losses.append(vl)

        avg_train = float(np.mean(train_losses))
        avg_val = float(np.mean(val_losses))
        elapsed = time.time() - t0

        history.append({
            "epoch": epoch + 1,
            "train_loss": avg_train,
            "val_loss": avg_val,
            "epoch_time": round(elapsed, 1),
        })

        torch.save(model.state_dict(),
                   os.path.join(save_dir, 'checkpoint_last.pth'))
        if avg_val < best_val:
            best_val = avg_val
            torch.save(model.state_dict(),
                       os.path.join(save_dir, 'best_model.pth'))

        # Save history incrementally (survive crashes)
        with open(os.path.join(save_dir, 'train_history.json'), 'w') as f:
            json.dump(history, f, indent=2)

        print(f"  [E{epoch+1:03d}] train={avg_train:.4f} "
              f"val={avg_val:.4f} best={best_val:.4f} "
              f"time={elapsed:.1f}s")

    return history


# ─── SCPC variant training (matches train_scpc.py logic) ────────────
def train_scpc_run(args, method, channel, seed, save_dir):
    setup_seed(seed)
    cfg = METHODS[method]
    use_prot = cfg["use_protection"]
    use_corr = cfg["use_corrector"]

    tok2idx, num_vocab, pad_idx = load_vocab(args.data_root)

    train_loader = DataLoader(
        EurDataset('train'), batch_size=args.batch_size,
        num_workers=0, pin_memory=True, collate_fn=collate_data)
    val_loader = DataLoader(
        EurDataset('test'), batch_size=args.batch_size,
        num_workers=0, pin_memory=True, collate_fn=collate_data)

    model = DeepSC_SCPC(
        args.num_layers, num_vocab, num_vocab, num_vocab, num_vocab,
        args.d_model, args.num_heads, args.dff, 0.1,
        context_dim=args.context_dim,
        corr_layers=args.corr_layers,
        alpha=args.alpha,
        scale_min=args.scale_min,
        use_protection=use_prot,
        use_corrector=use_corr,
    ).to(device)
    initNetParams(model)

    criterion = nn.CrossEntropyLoss(reduction='none')
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr,
        betas=(0.9, 0.98), eps=1e-8, weight_decay=5e-4)

    lam_corr = args.lambda_corr if use_corr else 0.0
    lam_prot = args.lambda_prot if use_prot else 0.0

    history = []
    best_val = float('inf')

    for epoch in range(args.epochs):
        t0 = time.time()
        tot_loss = tot_base = tot_corr = tot_prot = 0.0
        n_batch = 0

        pbar = tqdm(train_loader,
                    desc=f"[{method}/{channel}/s{seed}] E{epoch+1}")
        for sents in pbar:
            sents = sents.to(device)
            snr_db, noise_std = sample_train_snr(args.train_snr_list)
            step = train_step_scpc(
                model, sents, sents,
                n_var=noise_std, snr_db=snr_db,
                pad_idx=pad_idx, opt=optimizer,
                criterion=criterion, channel=channel,
                lambda_corr=lam_corr, lambda_prot=lam_prot,
            )
            tot_loss += step.total_loss
            tot_base += step.base_loss
            tot_corr += step.corr_loss
            tot_prot += step.prot_loss
            n_batch += 1
            pbar.set_description(
                f"[{method}/{channel}/s{seed}] E{epoch+1} "
                f"L={step.total_loss:.4f} b={step.base_loss:.4f}")

        val_loss = mean_eval_loss(
            model, val_loader, args.eval_snr_list,
            pad_idx, criterion, channel,
            lambda_corr=lam_corr, lambda_prot=lam_prot,
        )
        elapsed = time.time() - t0

        history.append({
            "epoch": epoch + 1,
            "train_loss": tot_loss / n_batch,
            "train_base_loss": tot_base / n_batch,
            "train_corr_loss": tot_corr / n_batch,
            "train_prot_loss": tot_prot / n_batch,
            "val_loss": val_loss,
            "epoch_time": round(elapsed, 1),
        })

        torch.save(model.state_dict(),
                   os.path.join(save_dir, 'checkpoint_last.pth'))
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(),
                       os.path.join(save_dir, 'best_model.pth'))

        # Save history incrementally (survive crashes)
        with open(os.path.join(save_dir, 'train_history.json'), 'w') as f:
            json.dump(history, f, indent=2)

        print(f"  [E{epoch+1:03d}] train={tot_loss/n_batch:.4f} "
              f"base={tot_base/n_batch:.4f} corr={tot_corr/n_batch:.4f} "
              f"prot={tot_prot/n_batch:.4f} val={val_loss:.4f} "
              f"best={best_val:.4f} time={elapsed:.1f}s")

    return history


# ─── Main orchestrator ───────────────────────────────────────────────
def main():
    args = parse_args()
    os.makedirs(args.out_root, exist_ok=True)

    protocol = {
        'methods': args.methods,
        'channels': args.channels,
        'seeds': args.seeds,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'alpha': args.alpha,
        'lambda_prot': args.lambda_prot,
        'scale_min': args.scale_min,
        'lambda_corr': args.lambda_corr,
        'train_snr_list': args.train_snr_list,
        'eval_snr_list': args.eval_snr_list,
    }
    with open(os.path.join(args.out_root, 'protocol.json'), 'w') as f:
        json.dump(protocol, f, indent=2)

    total = len(args.methods) * len(args.channels) * len(args.seeds)
    run_i = 0

    for method in args.methods:
        if method not in METHODS:
            print(f"Unknown method '{method}', skipping"); continue
        for channel in args.channels:
            for seed in args.seeds:
                run_i += 1
                run_name = f"{method}_{channel}_seed{seed}"
                save_dir = os.path.join(args.out_root, run_name)

                if (args.skip_existing and
                        os.path.isfile(os.path.join(save_dir,
                                                    'best_model.pth'))):
                    print(f"\n[{run_i}/{total}] SKIP {run_name} (exists)")
                    continue

                os.makedirs(save_dir, exist_ok=True)
                save_run_config(save_dir, {
                    "method": method, "channel": channel, "seed": seed,
                    "label": METHODS[method]["label"], **protocol,
                })

                print(f"\n{'='*60}")
                print(f"[{run_i}/{total}] {METHODS[method]['label']}  "
                      f"channel={channel}  seed={seed}")
                print(f"{'='*60}")

                if METHODS[method]["is_baseline"]:
                    train_baseline_run(args, channel, seed, save_dir)
                else:
                    train_scpc_run(args, method, channel, seed, save_dir)

                # Free CUDA memory between runs to prevent OOM
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                print(f"  >> Saved to {save_dir}")

    print(f"\n{'='*60}\nAll {total} runs finished.\n{'='*60}")


if __name__ == '__main__':
    main()
