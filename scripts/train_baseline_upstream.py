#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo-root', default='.')
    ap.add_argument('--checkpoint-path', required=True)
    ap.add_argument('--channel', default='Rayleigh')
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--vocab-file', default='europarl/vocab.json')
    ap.add_argument('--max-length', type=int, default=30)
    ap.add_argument('--min-length', type=int, default=4)
    ap.add_argument('--d-model', type=int, default=128)
    ap.add_argument('--dff', type=int, default=512)
    ap.add_argument('--num-layers', type=int, default=4)
    ap.add_argument('--num-heads', type=int, default=8)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--extra-args', nargs='*', default=[])
    args = ap.parse_args()

    repo = Path(args.repo_root).resolve()
    ckpt = Path(args.checkpoint_path).resolve()
    ckpt.mkdir(parents=True, exist_ok=True)

    cfg = vars(args).copy()
    cfg['repo_root'] = str(repo)
    cfg['checkpoint_path'] = str(ckpt)
    (ckpt / 'baseline_run_config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')

    cmd = [
        sys.executable, 'main.py',
        '--checkpoint-path', str(ckpt),
        '--channel', args.channel,
        '--epochs', str(args.epochs),
        '--batch-size', str(args.batch_size),
        '--vocab-file', args.vocab_file,
        '--MAX-LENGTH', str(args.max_length),
        '--MIN-LENGTH', str(args.min_length),
        '--d-model', str(args.d_model),
        '--dff', str(args.dff),
        '--num-layers', str(args.num_layers),
        '--num-heads', str(args.num_heads),
    ] + args.extra_args

    env = os.environ.copy()
    env['PYTHONHASHSEED'] = str(args.seed)
    log_path = ckpt / 'baseline_train.log'
    print('>>>', ' '.join(cmd))
    with open(log_path, 'w', encoding='utf-8') as f:
        subprocess.run(cmd, cwd=repo, env=env, check=True, stdout=f, stderr=subprocess.STDOUT)
    print(f'Saved log to {log_path}')


if __name__ == '__main__':
    main()
