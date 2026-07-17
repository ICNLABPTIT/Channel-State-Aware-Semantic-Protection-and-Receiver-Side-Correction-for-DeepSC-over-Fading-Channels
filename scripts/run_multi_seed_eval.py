#!/usr/bin/env python3
"""
Multi-seed evaluation pipeline.

Evaluates all trained models produced by run_multi_seed_train.py.
Computes: BLEU-1, Exact Match, Token Accuracy, BERTScore F1.

Usage:
  python scripts/run_multi_seed_eval.py --out-root runs/multi_seed
  python scripts/run_multi_seed_eval.py --out-root runs/multi_seed --skip-existing
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import EurDataset, collate_data
from models.transceiver import DeepSC
from models.deepsc_scpc_wrapper import DeepSC_SCPC
from utils import SNR_to_noise, greedy_decode
from utils_scpc import setup_seed, greedy_decode_scpc, device

try:
    from bert_score import score as bertscore_fn
    HAS_BERTSCORE = True
except ImportError:
    HAS_BERTSCORE = False

# ─── Method definitions (same as train script) ──────────────────────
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


# ─── Helpers ─────────────────────────────────────────────────────────
class SeqtoTextHelper:
    """Convert token-index sequences back to text."""
    def __init__(self, token_to_idx, end_idx):
        self.idx2tok = {v: k for k, v in token_to_idx.items()}
        self.end_idx = end_idx

    def __call__(self, seq):
        words = []
        for idx in seq:
            if idx == self.end_idx:
                break
            tok = self.idx2tok.get(idx, '')
            if tok not in ('', '<PAD>', '<START>'):
                words.append(tok)
        return ' '.join(words)


def bleu1(cand: str, ref: str) -> float:
    c, r = cand.split(), ref.split()
    if not c:
        return 0.0
    return sum(1 for t in c if t in set(r)) / len(c)


def exact_match(cand: str, ref: str) -> float:
    return float(cand.strip() == ref.strip())


def token_accuracy(cand: str, ref: str) -> float:
    c, r = cand.split(), ref.split()
    n = max(len(c), len(r), 1)
    return sum(1 for a, b in zip(c, r) if a == b) / n


def compute_bertscore(cands, refs, lang='en'):
    if not HAS_BERTSCORE:
        return None
    try:
        _, _, f1 = bertscore_fn(cands, refs, lang=lang, verbose=False)
        return float(f1.mean().item())
    except Exception:
        return None


def load_vocab(data_root):
    vf = os.path.join(data_root, 'europarl/vocab.json')
    vocab = json.load(open(vf, 'rb'))
    t2i = vocab['token_to_idx']
    pad = t2i.get('<PAD>', 0)
    start = t2i.get('<START>', pad)
    end = t2i.get('<END>', pad)
    return t2i, len(t2i), pad, start, end


# ─── Evaluate one run ────────────────────────────────────────────────
def evaluate_run(args, method, channel, seed, save_dir):
    setup_seed(seed)
    cfg = METHODS[method]
    t2i, num_vocab, pad_idx, start_idx, end_idx = load_vocab(args.data_root)

    test_loader = DataLoader(
        EurDataset('test'), batch_size=args.batch_size,
        num_workers=0, pin_memory=True, collate_fn=collate_data)

    ckpt_path = os.path.join(save_dir, 'best_model.pth')
    if not os.path.isfile(ckpt_path):
        print(f"  !! best_model.pth not found in {save_dir}, skipping")
        return None

    # ── Build and load model ────────────────────────────────────────
    if cfg["is_baseline"]:
        model = DeepSC(
            args.num_layers, num_vocab, num_vocab, num_vocab, num_vocab,
            args.d_model, args.num_heads, args.dff, 0.1,
        ).to(device)
    else:
        model = DeepSC_SCPC(
            args.num_layers, num_vocab, num_vocab, num_vocab, num_vocab,
            args.d_model, args.num_heads, args.dff, 0.1,
            context_dim=args.context_dim,
            corr_layers=args.corr_layers,
            alpha=args.alpha,
            scale_min=args.scale_min,
            use_protection=cfg["use_protection"],
            use_corrector=cfg["use_corrector"],
        ).to(device)

    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=False)
    model.eval()

    stoT = SeqtoTextHelper(t2i, end_idx)
    results = {}

    with torch.no_grad():
        for snr in tqdm(args.snr_list,
                        desc=f"[{method}/{channel}/s{seed}] SNR"):
            noise_std = SNR_to_noise(snr)
            b1_list, em_list, ta_list = [], [], []
            pred_all, ref_all = [], []

            for sents in test_loader:
                sents = sents.to(device)

                if cfg["is_baseline"]:
                    out = greedy_decode(
                        model, sents, noise_std, args.max_length,
                        pad_idx, start_idx, channel)
                else:
                    out = greedy_decode_scpc(
                        model, sents, noise_std, snr,
                        args.max_length, pad_idx, start_idx, channel)

                preds = list(map(stoT, out.cpu().numpy().tolist()))
                refs  = list(map(stoT, sents.cpu().numpy().tolist()))
                pred_all.extend(preds)
                ref_all.extend(refs)

                for c, r in zip(preds, refs):
                    b1_list.append(bleu1(c, r))
                    em_list.append(exact_match(c, r))
                    ta_list.append(token_accuracy(c, r))

            item = {
                'bleu1':          float(np.mean(b1_list)),
                'exact_match':    float(np.mean(em_list)),
                'token_accuracy': float(np.mean(ta_list)),
                'n_samples':      len(b1_list),
            }
            bs = compute_bertscore(pred_all, ref_all)
            if bs is not None:
                item['bertscore_f1'] = bs
            results[str(int(snr))] = item

    out_json = os.path.join(save_dir, 'eval.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  >> Saved {out_json}")
    return results


# ─── CLI ─────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Multi-seed evaluation")
    p.add_argument('--out-root', default='runs/multi_seed')
    p.add_argument('--data-root',
                   default='/mnt/vm_storage/ai/kiennt/scpc-deepsc/data/')
    p.add_argument('--methods', nargs='+',
                   default=['baseline', 'tx_prot', 'rx_corr', 'scpc_full'])
    p.add_argument('--channels', nargs='+', default=['AWGN', 'Rayleigh'])
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--snr-list', nargs='+', type=float,
                   default=[0, 5, 10, 15, 20])
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--max-length', type=int, default=30)
    p.add_argument('--d-model', type=int, default=128)
    p.add_argument('--dff', type=int, default=512)
    p.add_argument('--num-layers', type=int, default=4)
    p.add_argument('--num-heads', type=int, default=8)
    p.add_argument('--alpha', type=float, default=0.3)
    p.add_argument('--scale-min', type=float, default=0.5)
    p.add_argument('--context-dim', type=int, default=32)
    p.add_argument('--corr-layers', type=int, default=2)
    p.add_argument('--skip-existing', action='store_true',
                   help='Skip runs whose eval.json already exists')
    return p.parse_args()


def main():
    args = parse_args()
    total = len(args.methods) * len(args.channels) * len(args.seeds)
    run_i = 0

    for method in args.methods:
        if method not in METHODS:
            continue
        for channel in args.channels:
            for seed in args.seeds:
                run_i += 1
                run_name = f"{method}_{channel}_seed{seed}"
                save_dir = os.path.join(args.out_root, run_name)

                if (args.skip_existing and
                        os.path.isfile(os.path.join(save_dir, 'eval.json'))):
                    print(f"[{run_i}/{total}] SKIP {run_name}")
                    continue

                print(f"\n{'='*60}")
                print(f"[{run_i}/{total}] Evaluating: {run_name}")
                print(f"{'='*60}")
                evaluate_run(args, method, channel, seed, save_dir)

    print(f"\n{'='*60}\nAll evaluations done.\n{'='*60}")


if __name__ == '__main__':
    main()
