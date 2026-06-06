#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Upstream imports; run this script from the upstream repo root or pass --repo-root and add to sys.path.
import sys

def load_upstream(repo_root):
    repo_root = Path(repo_root).resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from dataset import EurDataset, collate_data
    from models.transceiver import DeepSC
    from utils import BleuScore, SNR_to_noise, greedy_decode, SeqtoText
    return EurDataset, collate_data, DeepSC, BleuScore, SNR_to_noise, greedy_decode, SeqtoText


def latest_checkpoint(ckpt_dir: Path) -> Path:
    cands = []
    for fn in ckpt_dir.iterdir():
        if fn.suffix != '.pth':
            continue
        name = fn.stem
        if 'checkpoint_' in name:
            try:
                idx = int(name.split('_')[-1])
            except Exception:
                idx = -1
            cands.append((idx, fn))
    if not cands:
        raise FileNotFoundError(f'No checkpoint_XX.pth found in {ckpt_dir}')
    cands.sort(key=lambda x: x[0])
    return cands[-1][1]


def simple_bertscore_f1(preds, refs):
    # Lightweight fallback: token-level F1 averaged across samples. Not true BERTScore.
    vals = []
    for p, r in zip(preds, refs):
        ps = p.split()
        rs = r.split()
        if len(ps) == 0 and len(rs) == 0:
            vals.append(1.0)
            continue
        inter = 0
        rset = list(rs)
        for tok in ps:
            if tok in rset:
                inter += 1
                rset.remove(tok)
        prec = inter / max(len(ps), 1)
        rec = inter / max(len(rs), 1)
        vals.append(0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(vals))


def token_accuracy(preds, refs):
    vals = []
    for p, r in zip(preds, refs):
        ps, rs = p.split(), r.split()
        n = max(len(ps), len(rs), 1)
        m = sum(1 for a, b in zip(ps, rs) if a == b)
        vals.append(m / n)
    return float(np.mean(vals))


def exact_match(preds, refs):
    return float(np.mean([float(p.strip() == r.strip()) for p, r in zip(preds, refs)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo-root', default='.')
    ap.add_argument('--checkpoint-path', required=True, help='Directory that contains upstream checkpoint_XX.pth files')
    ap.add_argument('--checkpoint-file', default='', help='Optional exact checkpoint file')
    ap.add_argument('--channel', default='Rayleigh')
    ap.add_argument('--snr-list', nargs='+', type=float, default=[0, 3, 6, 9, 12, 15, 18])
    ap.add_argument('--vocab-file', default='data/europarl/vocab.json')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--max-length', type=int, default=30)
    ap.add_argument('--min-length', type=int, default=4)
    ap.add_argument('--d-model', type=int, default=128)
    ap.add_argument('--dff', type=int, default=512)
    ap.add_argument('--num-layers', type=int, default=4)
    ap.add_argument('--num-heads', type=int, default=8)
    ap.add_argument('--save-json', required=True)
    args = ap.parse_args()

    EurDataset, collate_data, DeepSC, BleuScore, SNR_to_noise, greedy_decode, SeqtoText = load_upstream(args.repo_root)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    repo = Path(args.repo_root).resolve()
    vocab_path = repo / args.vocab_file
    vocab = json.load(open(vocab_path, 'rb'))
    token_to_idx = vocab['token_to_idx']
    num_vocab = len(token_to_idx)
    pad_idx = token_to_idx['<PAD>'] if '<PAD>' in token_to_idx else token_to_idx.get('', 0)
    start_idx = token_to_idx['<START>'] if '<START>' in token_to_idx else token_to_idx.get('<START>', pad_idx)
    end_idx = token_to_idx['<END>'] if '<END>' in token_to_idx else token_to_idx.get('<END>', pad_idx)

    net = DeepSC(args.num_layers, num_vocab, num_vocab, num_vocab, num_vocab,
                 args.d_model, args.num_heads, args.dff, 0.1).to(device)
    ckpt_dir = Path(args.checkpoint_path)
    ckpt_file = Path(args.checkpoint_file) if args.checkpoint_file else latest_checkpoint(ckpt_dir)
    checkpoint = torch.load(ckpt_file, map_location=device)
    net.load_state_dict(checkpoint)
    net.eval()

    test_eur = EurDataset('test')
    test_iterator = DataLoader(test_eur, batch_size=args.batch_size, num_workers=0, pin_memory=True, collate_fn=collate_data)
    StoT = SeqtoText(token_to_idx, end_idx)
    bleu1 = BleuScore(1, 0, 0, 0)

    results = {
        '_meta': {
            'checkpoint_file': str(ckpt_file),
            'channel': args.channel,
            'snr_list': args.snr_list,
            'metric_note': 'bertscore_f1 is lightweight token-F1 proxy unless upstream BERTScore is integrated.'
        }
    }

    with torch.no_grad():
        for snr in args.snr_list:
            preds, refs = [], []
            noise_std = SNR_to_noise(snr)
            for sents in tqdm(test_iterator, desc=f'SNR {snr}'):
                sents = sents.to(device)
                out = greedy_decode(net, sents, noise_std, args.max_length, pad_idx, start_idx, args.channel)
                pred_seq = out.cpu().numpy().tolist()
                tgt_seq = sents.cpu().numpy().tolist()
                preds.extend(list(map(StoT.sequence_to_text, pred_seq)))
                refs.extend(list(map(StoT.sequence_to_text, tgt_seq)))
            #bleu_val = float(bleu1.compute_blue_score(preds, refs))
            bleu_val = float(np.mean(bleu1.compute_blue_score(preds, refs)))
            results[str(snr)] = {
                'bleu1': bleu_val,
                'token_accuracy': token_accuracy(preds, refs),
                'exact_match': exact_match(preds, refs),
                'bertscore_f1': simple_bertscore_f1(preds, refs),
                'n_samples': len(preds),
            }

    out_path = Path(args.save_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f'Saved baseline evaluation JSON to {out_path}')


if __name__ == '__main__':
    main()
