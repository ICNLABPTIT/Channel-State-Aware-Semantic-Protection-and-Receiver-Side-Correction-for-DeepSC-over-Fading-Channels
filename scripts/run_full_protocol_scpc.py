#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from pathlib import Path


def run(cmd, cwd=None, log_path=None):
    print('>>>', ' '.join(cmd))
    if log_path is None:
        return subprocess.run(cmd, cwd=cwd, check=True)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'w', encoding='utf-8') as f:
        return subprocess.run(cmd, cwd=cwd, check=True, stdout=f, stderr=subprocess.STDOUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo-root', default='.')
    ap.add_argument('--data-root', default='/mnt/vm_storage/ai/kiennt/scpc-deepsc/data/')
    ap.add_argument('--out-root', default='runs_scpc_protocol')
    ap.add_argument('--channels', nargs='+', default=['AWGN', 'Rayleigh', 'Rician'])
    ap.add_argument('--train-snr-list', nargs='+', type=float, default=[0, 5, 10, 15, 20])
    ap.add_argument('--eval-snr-list', nargs='+', type=float, default=[0, 5, 10, 15, 20])
    ap.add_argument('--epochs-baseline', type=int, default=80)
    ap.add_argument('--epochs-scpc', type=int, default=80)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--skip-train', action='store_true')
    ap.add_argument('--skip-eval', action='store_true')
    args = ap.parse_args()

    repo = Path(args.repo_root).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    protocol = vars(args).copy()
    protocol['repo_root'] = str(repo)
    protocol['out_root'] = str(out_root)
    (out_root / 'full_protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')

    for channel in args.channels:
        base_dir = out_root / f'baseline_{channel}'
        prot_dir = out_root / f'scpc_nocorr_{channel}'
        full_dir = out_root / f'scpc_full_{channel}'

        if not args.skip_train:
            run([
                sys.executable, 'scripts/train_baseline_upstream.py',
                '--repo-root', str(repo),
                '--checkpoint-path', str(base_dir),
                '--channel', channel,
                '--epochs', str(args.epochs_baseline),
                '--batch-size', str(args.batch_size),
                '--seed', str(args.seed),
            ], cwd=out_root, log_path=base_dir/'dispatch_train.log')

            run([
                sys.executable, 'scripts/train_scpc.py',
                '--channel', channel,
                '--checkpoint-path', str(prot_dir),
                '--data-root', args.data_root,
                '--epochs', str(args.epochs_scpc),
                '--batch-size', str(args.batch_size),
                '--seed', str(args.seed),
                '--train-snr-list', *map(str, args.train_snr_list),
                '--eval-snr-list', *map(str, args.eval_snr_list),
                '--lambda-prot', '0.05', '--lambda-corr', '0.0',
            ], cwd=repo, log_path=prot_dir/'train.log')

            run([
                sys.executable, 'scripts/train_scpc.py',
                '--channel', channel,
                '--checkpoint-path', str(full_dir),
                '--data-root', args.data_root,
                '--epochs', str(args.epochs_scpc),
                '--batch-size', str(args.batch_size),
                '--seed', str(args.seed),
                '--train-snr-list', *map(str, args.train_snr_list),
                '--eval-snr-list', *map(str, args.eval_snr_list),
                '--lambda-prot', '0.05', '--lambda-corr', '0.5',
            ], cwd=repo, log_path=full_dir/'train.log')

        if not args.skip_eval:
            run([
                sys.executable, 'scripts/evaluate_baseline_upstream.py',
                '--repo-root', str(repo),
                '--checkpoint-path', str(base_dir),
                '--channel', channel,
                '--snr-list', *map(str, args.eval_snr_list),
                '--save-json', str(base_dir/'eval.json'),
            ], cwd=out_root, log_path=base_dir/'eval.log')

            run([
                sys.executable, 'scripts/evaluate_scpc_extended.py',
                '--checkpoint-path', str(prot_dir/'best_model.pth'),
                '--channel', channel,
                '--data-root', args.data_root,
                '--snr-list', *map(str, args.eval_snr_list),
                '--save-json', str(prot_dir/'eval.json'),
            ], cwd=repo, log_path=prot_dir/'eval.log')

            run([
                sys.executable, 'scripts/evaluate_scpc_extended.py',
                '--checkpoint-path', str(full_dir/'best_model.pth'),
                '--channel', channel,
                '--data-root', args.data_root,
                '--snr-list', *map(str, args.eval_snr_list),
                '--save-json', str(full_dir/'eval.json'),
            ], cwd=repo, log_path=full_dir/'eval.log')

            # compare and latex scripts live inside the repo's scripts/ folder,
            # so cwd must be the repo root, not out_root.  Using cwd=out_root
            # would make 'scripts/compare_protocol_scpc.py' resolve to
            # out_root/scripts/ which does not exist.
            run([
                sys.executable, 'scripts/compare_protocol_scpc.py',
                '--baseline-json', str(base_dir/'eval.json'),
                '--scpc-prot-json', str(prot_dir/'eval.json'),
                '--scpc-full-json', str(full_dir/'eval.json'),
                '--out', str(out_root/f'compare_{channel}.json'),
            ], cwd=repo, log_path=out_root/f'compare_{channel}.log')

            run([
                sys.executable, 'scripts/json_to_latex_compare_scpc.py',
                '--compare-json', str(out_root/f'compare_{channel}.json'),
                '--metric', 'bertscore_f1',
                '--caption', f'BERTScore-F1 comparison under {channel} channel conditions.',
                '--label', f'tab:{channel.lower()}_bertscore_compare',
                '--out', str(out_root/f'{channel.lower()}_bertscore_compare.tex'),
            ], cwd=repo, log_path=out_root/f'latex_{channel}.log')

    print(f'Full protocol saved under {out_root}')


if __name__ == '__main__':
    main()
