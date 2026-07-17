#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def run(cmd, log_path=None):
    print('>>>', ' '.join(cmd))
    if log_path is None:
        return subprocess.run(cmd, check=True)
    with open(log_path, 'w', encoding='utf-8') as f:
        return subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo-root', default='.', type=str)
    ap.add_argument('--data-root', default='/mnt/vm_storage/ai/kiennt/scpc-deepsc/data/', type=str)
    ap.add_argument('--out-root', default='runs_scpc', type=str)
    ap.add_argument('--channels', nargs='+', default=['AWGN', 'Rayleigh', 'Rician'])
    ap.add_argument('--train-snr-list', nargs='+', type=float, default=[0, 5, 10, 15, 20])
    ap.add_argument('--eval-snr-list', nargs='+', type=float, default=[0, 5, 10, 15, 20])
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--skip-train', action='store_true')
    ap.add_argument('--skip-eval', action='store_true')
    args = ap.parse_args()

    repo = Path(args.repo_root).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    protocol = {
        'channels': args.channels,
        'train_snr_list': args.train_snr_list,
        'eval_snr_list': args.eval_snr_list,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'seed': args.seed,
    }
    (out_root/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')

    models = [
        ('baseline', False, False),
        ('scpc_nocorr', True, False),
        ('scpc_full', True, True),
    ]

    for channel in args.channels:
        for tag, use_prot, use_corr in models:
            ckpt_dir = out_root / f'{tag}_{channel}'
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            if not args.skip_train:
                if tag == 'baseline':
                    # use original main.py or local baseline if available
                    cmd = [sys.executable, 'main.py', '--channel', channel, '--data-root', args.data_root]
                    # baseline training in upstream repo is project-specific; save command template only
                    (ckpt_dir/'BASELINE_COMMAND.txt').write_text(' '.join(cmd), encoding='utf-8')
                else:
                    cmd = [
                        sys.executable, 'train_scpc.py',
                        '--channel', channel,
                        '--checkpoint-path', str(ckpt_dir),
                        '--data-root', args.data_root,
                        '--epochs', str(args.epochs),
                        '--batch-size', str(args.batch_size),
                        '--seed', str(args.seed),
                        '--train-snr-list', *map(str, args.train_snr_list),
                        '--eval-snr-list', *map(str, args.eval_snr_list),
                        '--lambda-prot', '0.05' if use_prot else '0.0',
                        '--lambda-corr', '0.5' if use_corr else '0.0',
                    ]
                    run(cmd, ckpt_dir/'train.log')
            if not args.skip_eval:
                if tag == 'baseline':
                    (ckpt_dir/'EVAL_NOTE.txt').write_text(
                        'Run upstream evaluation for baseline, then copy JSON here as baseline_eval.json',
                        encoding='utf-8')
                else:
                    cmd = [
                        sys.executable, 'evaluate_scpc_extended.py',
                        '--checkpoint-path', str(ckpt_dir/'best_model.pth'),
                        '--channel', channel,
                        '--data-root', args.data_root,
                        '--snr-list', *map(str, args.eval_snr_list),
                        '--save-json', str(ckpt_dir/'eval.json'),
                    ]
                    run(cmd, ckpt_dir/'eval.log')

    print(f'Protocol saved to {out_root / "protocol.json"}')


if __name__ == '__main__':
    main()
