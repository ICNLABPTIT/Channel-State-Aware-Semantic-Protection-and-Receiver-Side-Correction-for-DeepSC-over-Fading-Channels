#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import fields

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from reviewer_revision.config import ChannelConfig, ModelConfig
from reviewer_revision.data import build_data_bundle
from reviewer_revision.model import ReviewerRevisionDeepSC
from reviewer_revision.pipeline import create_masks_local


def parse_args():
    p = argparse.ArgumentParser(description="Compare learned protection scores with reconstruction sensitivity")
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--snr-db", type=float, default=10.0)
    p.add_argument("--max-sentences", type=int, default=100)
    p.add_argument("--max-token-positions", type=int, default=30)
    p.add_argument("--seed", type=int, default=20262)
    return p.parse_args()


def build_dataclass(cls, payload):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in payload.items() if k in names})


def ranks(values):
    order = np.argsort(values, kind="mergesort")
    result = np.empty(len(values), dtype=float)
    result[order] = np.arange(len(values), dtype=float)
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    for index, count in enumerate(counts):
        if count > 1:
            locations = np.where(inverse == index)[0]
            result[locations] = result[locations].mean()
    return result


def spearman(x, y):
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(ranks(np.asarray(x)), ranks(np.asarray(y)))[0, 1])


def sentence_loss(logits, target, pad_idx):
    raw = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1), reduction="none").reshape(target.shape)
    valid = target.ne(pad_idx).float()
    return (raw * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)


def decode_from_channel_features(model, channel_features, state, trg_inp, trg_real, src_mask, look_ahead, noise_seed, pad_idx):
    torch.manual_seed(noise_seed)
    torch.cuda.manual_seed_all(noise_seed)
    observation = model.physical_channel.transmit(channel_features, state)
    memory = model.channel_decoder(observation.equalized_signal)
    logits = model.decode_base_logits(trg_inp, memory, look_ahead, src_mask)
    return sentence_loss(logits, trg_real, pad_idx)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_cfg = build_dataclass(ModelConfig, checkpoint["model_config"])
    channel_cfg = build_dataclass(ChannelConfig, checkpoint["channel_config"])
    training_cfg = checkpoint["training_config"]
    with open(os.path.join(args.data_root, "europarl", "vocab.json"), "r", encoding="utf-8") as handle:
        token_to_idx = json.load(handle)["token_to_idx"]
    vocab_size = len(token_to_idx)
    pad_idx = token_to_idx.get("<PAD>", token_to_idx.get("", 0))
    method = checkpoint["method"]
    model = ReviewerRevisionDeepSC(
        vocab_size,
        vocab_size,
        model_cfg,
        channel_cfg,
        use_protection=method in {"tx_only", "no_context_full", "scpc_full"},
        use_corrector=method in {"rx_only", "no_context_full", "scpc_full"},
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    data = build_data_bundle(
        args.data_root,
        batch_size=1,
        validation_fraction=training_cfg["validation_fraction"],
        split_seed=training_cfg["split_seed"],
        num_workers=0,
    )
    context_mode = checkpoint.get("context_mode", "causal")
    rows = []
    correlations = []
    with torch.no_grad():
        for sentence_index, sentence in enumerate(data.validation_loader):
            if sentence_index >= args.max_sentences:
                break
            sentence = sentence.to(device)
            trg_inp = sentence[:, :-1]
            trg_real = sentence[:, 1:]
            src_mask, look_ahead = create_masks_local(sentence, trg_inp, pad_idx)
            semantic = model.encoder(sentence, src_mask)
            torch.manual_seed(args.seed + sentence_index)
            torch.cuda.manual_seed_all(args.seed + sentence_index)
            state = model.sample_channel_state(1, args.snr_db, device, semantic.dtype)
            contexts = model.context_encoder(state, channel_cfg, context_mode=context_mode)
            padding = sentence.eq(pad_idx)
            protected, aux = model.semantic_protection(semantic, contexts["tx_context"], padding)
            channel_features = model.channel_encoder(protected)
            noise_seed = args.seed * 100000 + sentence_index
            original_loss = decode_from_channel_features(
                model, channel_features, state, trg_inp, trg_real, src_mask, look_ahead, noise_seed, pad_idx
            )[0]
            valid_positions = sentence[0].ne(pad_idx).nonzero(as_tuple=False).flatten().tolist()
            valid_positions = valid_positions[: args.max_token_positions]
            scores = []
            sensitivities = []
            for position in valid_positions:
                masked_protected = protected.clone()
                masked_protected[:, position, :] = 0.0
                masked_channel_features = model.channel_encoder(masked_protected)
                masked_loss = decode_from_channel_features(
                    model, masked_channel_features, state, trg_inp, trg_real, src_mask, look_ahead, noise_seed, pad_idx
                )[0]
                score = float(aux["protection_score_weights"][0, position].item())
                sensitivity = float((masked_loss - original_loss).item())
                scores.append(score)
                sensitivities.append(sensitivity)
                rows.append({
                    "sentence_index": sentence_index,
                    "token_position": position,
                    "token_id": int(sentence[0, position].item()),
                    "protection_score": score,
                    "reconstruction_sensitivity": sensitivity,
                    "snr_db": args.snr_db,
                })
            correlations.append(spearman(scores, sensitivities))
    with open(os.path.join(args.out_dir, "protection_score_sensitivity.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["sentence_index"])
        writer.writeheader()
        writer.writerows(rows)
    valid_corr = [value for value in correlations if not np.isnan(value)]
    summary = {
        "n_sentences": len(correlations),
        "n_valid_correlations": len(valid_corr),
        "mean_sentence_spearman": float(np.mean(valid_corr)) if valid_corr else float("nan"),
        "median_sentence_spearman": float(np.median(valid_corr)) if valid_corr else float("nan"),
        "snr_db": args.snr_db,
        "interpretation": "A low correlation means the learned score should not be described as semantic importance.",
    }
    with open(os.path.join(args.out_dir, "protection_score_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=True)
    print(json.dumps(summary, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
