#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np


METRICS = [
    "exact_match",
    "token_accuracy",
    "bleu1",
    "bertscore_f1",
    "semantic_outage_probability",
    "critical_token_recall",
    "correction_activation_rate",
    "correction_success_rate_all_tokens",
    "correction_harm_rate_all_tokens",
    "confidence_ece",
    "mean_tx_power",
    "mean_csi_nmse",
    "mean_feedback_mse",
    "data_channel_uses",
    "pilot_channel_uses",
    "forward_channel_uses_total",
    "feedback_bits_total",
    "latency_ms_mean",
]


def parse_args():
    p = argparse.ArgumentParser(description="Aggregate multi-seed reviewer-revision results")
    p.add_argument("--input-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--bootstrap-samples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20263)
    return p.parse_args()


def bootstrap_ci(values, n_samples, rng):
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return float("nan"), float("nan")
    if array.size == 1:
        return float(array[0]), float(array[0])
    indices = rng.integers(0, array.size, size=(n_samples, array.size))
    means = array[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def nearest_file(start, filename):
    current = os.path.abspath(start)
    while True:
        candidate = os.path.join(current, filename)
        if os.path.isfile(candidate):
            return candidate
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


CHANNEL_MATCH_KEYS = [
    "channel",
    "csi_mode",
    "pilot_symbols",
    "feedback_bits",
    "feedback_delay",
    "temporal_rho",
    "rician_k",
    "target_power",
]


def channel_config_matches(train_cfg: dict, eval_cfg: dict) -> bool:
    for key in CHANNEL_MATCH_KEYS:
        if key in train_cfg and key in eval_cfg and train_cfg[key] != eval_cfg[key]:
            return False
    return True


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    records = []
    n_skipped_overrides = 0
    for path in glob.glob(os.path.join(args.input_root, "**", "evaluation.json"), recursive=True):
        config_path = nearest_file(os.path.dirname(path), "run_config.json")
        if not config_path:
            continue
        with open(config_path, "r", encoding="utf-8") as handle:
            run_config = json.load(handle)
        with open(path, "r", encoding="utf-8") as handle:
            evaluation = json.load(handle)
        method = run_config["method"]
        seed = int(run_config["training_config"]["seed"])
        channel = run_config["channel_config"]["channel"]
        for snr, values in evaluation.items():
            if values.get("split", "test") != "test":
                continue
            # Diagnostic evaluations override pilot/feedback/CSI settings at
            # evaluation time. They must not be averaged with the main
            # protocol results for the same (method, channel, snr) key.
            eval_channel_cfg = values.get("channel_config", {})
            if eval_channel_cfg and not channel_config_matches(
                run_config["channel_config"], eval_channel_cfg
            ):
                n_skipped_overrides += 1
                continue
            record = {
                "method": method,
                "seed": seed,
                "channel": channel,
                "snr_db": float(snr),
                "context_mode": values.get("context_mode", "unknown"),
            }
            for metric in METRICS:
                if metric in values and isinstance(values[metric], (int, float)):
                    record[metric] = float(values[metric])
            records.append(record)

    grouped = defaultdict(list)
    for record in records:
        key = (record["method"], record["channel"], record["snr_db"], record["context_mode"])
        grouped[key].append(record)
    summary_rows = []
    for key, group in sorted(grouped.items()):
        method, channel, snr, context_mode = key
        row = {
            "method": method,
            "channel": channel,
            "snr_db": snr,
            "context_mode": context_mode,
            "n_seeds": len({item["seed"] for item in group}),
        }
        for metric in METRICS:
            values = [item[metric] for item in group if metric in item and np.isfinite(item[metric])]
            if not values:
                continue
            low, high = bootstrap_ci(values, args.bootstrap_samples, rng)
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        summary_rows.append(row)

    summary_path = os.path.join(args.out_dir, "multi_seed_summary.csv")
    all_fields = sorted({key for row in summary_rows for key in row})
    leading = ["method", "channel", "snr_db", "context_mode", "n_seeds"]
    fields = leading + [field for field in all_fields if field not in leading]
    with open(summary_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    by_key = {(r["method"], r["channel"], r["snr_db"], r["seed"]): r for r in records}
    pair_rows = []
    channels = sorted({r["channel"] for r in records})
    snrs = sorted({r["snr_db"] for r in records})
    for channel in channels:
        for snr in snrs:
            seeds = sorted({r["seed"] for r in records if r["channel"] == channel and r["snr_db"] == snr})
            for metric in ["exact_match", "token_accuracy", "bleu1", "bertscore_f1"]:
                differences = []
                used_seeds = []
                for seed in seeds:
                    proposed = by_key.get(("scpc_full", channel, snr, seed))
                    baseline = by_key.get(("baseline", channel, snr, seed))
                    if proposed and baseline and metric in proposed and metric in baseline:
                        differences.append(proposed[metric] - baseline[metric])
                        used_seeds.append(seed)
                if not differences:
                    continue
                low, high = bootstrap_ci(differences, args.bootstrap_samples, rng)
                pair_rows.append({
                    "comparison": "scpc_full-minus-baseline",
                    "channel": channel,
                    "snr_db": snr,
                    "metric": metric,
                    "n_paired_seeds": len(differences),
                    "mean_difference": float(np.mean(differences)),
                    "ci_low": low,
                    "ci_high": high,
                    "seeds": ";".join(map(str, used_seeds)),
                    "supports_positive_gain": bool(low > 0.0),
                })
    pair_path = os.path.join(args.out_dir, "paired_comparison.csv")
    if pair_rows:
        with open(pair_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(pair_rows[0].keys()))
            writer.writeheader()
            writer.writerows(pair_rows)
    with open(os.path.join(args.out_dir, "aggregation_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "n_evaluation_files": len(set(nearest_file(os.path.dirname(p), "run_config.json") or p for p in glob.glob(os.path.join(args.input_root, "**", "evaluation.json"), recursive=True))),
                "n_records": len(records),
                "n_skipped_channel_override_records": n_skipped_overrides,
            },
            handle,
            indent=2,
        )
    print(f"[DONE] {summary_path}")
    if pair_rows:
        print(f"[DONE] {pair_path}")


if __name__ == "__main__":
    main()
