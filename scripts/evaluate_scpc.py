import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import EurDataset, collate_data
from models.deepsc_scpc_wrapper import DeepSC_SCPC
from utils import SNR_to_noise, greedy_decode
from utils_scpc import device, greedy_decode_scpc, setup_seed


class SeqtoText:
    def __init__(self, token_to_idx, end_idx):
        self.idx_to_token = {v: k for k, v in token_to_idx.items()}
        self.end_idx = end_idx

    def sequence_to_text(self, sequence):
        words = []
        for idx in sequence:
            if idx == self.end_idx:
                break
            token = self.idx_to_token.get(idx, '')
            if token not in ['', '<PAD>']:
                words.append(token)
        return ' '.join(words)


def bleu1_score(candidate: str, reference: str) -> float:
    cand = candidate.split()
    ref = reference.split()
    if len(cand) == 0:
        return 0.0
    ref_set = set(ref)
    overlap = sum(1 for tok in cand if tok in ref_set)
    return overlap / len(cand)


def exact_match(candidate: str, reference: str) -> float:
    return float(candidate.strip() == reference.strip())


def token_accuracy(candidate: str, reference: str) -> float:
    cand = candidate.split()
    ref = reference.split()
    # Use max(len_cand, len_ref) as denominator — consistent with
    # evaluate_baseline_upstream.py — so baseline and SCPC results are comparable.
    n = max(len(cand), len(ref), 1)
    m = sum(1 for a, b in zip(cand, ref) if a == b)
    return m / n


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vocab-file', default='europarl/vocab.json', type=str)
    parser.add_argument('--checkpoint-path', required=True, type=str)
    parser.add_argument('--channel', default='Rayleigh', type=str)
    parser.add_argument('--batch-size', default=128, type=int)
    parser.add_argument('--max-length', default=30, type=int)
    parser.add_argument('--epochs', default=1, type=int)
    parser.add_argument('--d-model', default=128, type=int)
    parser.add_argument('--dff', default=512, type=int)
    parser.add_argument('--num-layers', default=4, type=int)
    parser.add_argument('--num-heads', default=8, type=int)
    parser.add_argument('--context-dim', default=32, type=int)
    parser.add_argument('--corr-layers', default=2, type=int)
    parser.add_argument('--snr-list', nargs='+', type=float, default=[0, 5, 10, 15, 20])
    parser.add_argument('--data-root', default='/mnt/vm_storage/ai/kiennt/scpc-deepsc/data/', type=str)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--baseline-mode', action='store_true', help='Evaluate original DeepSC with utils.greedy_decode')
    parser.add_argument('--save-json', default='scpc_eval_results.json', type=str)
    return parser.parse_args()


def main():
    args = parse_args()
    setup_seed(args.seed)
    args.vocab_file = os.path.join(args.data_root, args.vocab_file)
    vocab = json.load(open(args.vocab_file, 'rb'))
    token_to_idx = vocab['token_to_idx']
    num_vocab = len(token_to_idx)
    # Use the correct special-token keys as used in the DeepSC repo.
    # Empty-string keys ("") will KeyError if the key is absent, or silently
    # use whatever token maps to '' — giving wrong pad/start/end indices.
    pad_idx   = token_to_idx.get('<PAD>',   token_to_idx.get('', 0))
    start_idx = token_to_idx.get('<START>', token_to_idx.get(pad_idx, pad_idx))
    end_idx   = token_to_idx.get('<END>',   token_to_idx.get(pad_idx, pad_idx))

    test_eur = EurDataset('test')
    test_iterator = DataLoader(test_eur, batch_size=args.batch_size, num_workers=0, pin_memory=True, collate_fn=collate_data)

    model = DeepSC_SCPC(
        args.num_layers,
        num_vocab,
        num_vocab,
        num_vocab,
        num_vocab,
        args.d_model,
        args.num_heads,
        args.dff,
        0.1,
        context_dim=args.context_dim,
        corr_layers=args.corr_layers,
    ).to(device)
    state = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(state, strict=False)
    model.eval()

    stoT = SeqtoText(token_to_idx, end_idx)
    results = defaultdict(dict)

    with torch.no_grad():
        for snr in tqdm(args.snr_list, desc='SNR sweep'):
            noise_std = SNR_to_noise(snr)
            bleu_scores, em_scores, tok_acc_scores = [], [], []
            for sents in test_iterator:
                sents = sents.to(device)
                if args.baseline_mode:
                    out = greedy_decode(model.base, sents, noise_std, args.max_length, pad_idx, start_idx, args.channel)
                else:
                    out = greedy_decode_scpc(model, sents, noise_std, snr, args.max_length, pad_idx, start_idx, args.channel)
                pred_sent = list(map(stoT.sequence_to_text, out.cpu().numpy().tolist()))
                ref_sent = list(map(stoT.sequence_to_text, sents.cpu().numpy().tolist()))
                for c, r in zip(pred_sent, ref_sent):
                    bleu_scores.append(bleu1_score(c, r))
                    em_scores.append(exact_match(c, r))
                    tok_acc_scores.append(token_accuracy(c, r))

            results[str(snr)] = {
                'bleu1': float(np.mean(bleu_scores)),
                'exact_match': float(np.mean(em_scores)),
                'token_accuracy': float(np.mean(tok_acc_scores)),
                'n_samples': len(bleu_scores),
            }

    with open(args.save_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
