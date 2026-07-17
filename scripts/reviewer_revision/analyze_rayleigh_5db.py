#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Create a seed-wise Rayleigh 5 dB diagnostic table")
    p.add_argument("--input-root", required=True)
    p.add_argument("--out-csv", required=True)
    p.add_argument("--snr-db", type=float, default=5.0)
    return p.parse_args()


def nearest(start, filename):
    current = os.path.abspath(start)
    while True:
        candidate = os.path.join(current, filename)
        if os.path.isfile(candidate):
            return candidate
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


def main():
    args = parse_args()
    records = {}
    for path in glob.glob(os.path.join(args.input_root, "**", "evaluation.json"), recursive=True):
        config_path = nearest(os.path.dirname(path), "run_config.json")
        if not config_path:
            continue
        with open(config_path, "r", encoding="utf-8") as handle:
            config = json.load(handle)
        if config["channel_config"]["channel"] != "Rayleigh":
            continue
        with open(path, "r", encoding="utf-8") as handle:
            evaluation = json.load(handle)
        key = str(int(args.snr_db)) if float(args.snr_db).is_integer() else str(args.snr_db)
        values = evaluation.get(key) or evaluation.get(str(args.snr_db))
        if not values or values.get("split", "test") != "test":
            continue
        method = config["method"]
        seed = int(config["training_config"]["seed"])
        records[(method, seed)] = values

    seeds = sorted({seed for method, seed in records if method in {"baseline", "scpc_full"}})
    rows = []
    for seed in seeds:
        baseline = records.get(("baseline", seed))
        proposed = records.get(("scpc_full", seed))
        if not baseline or not proposed:
            continue
        row = {
            "seed": seed,
            "snr_db": args.snr_db,
            "exact_match_difference": proposed.get("exact_match", np.nan) - baseline.get("exact_match", np.nan),
            "token_accuracy_difference": proposed.get("token_accuracy", np.nan) - baseline.get("token_accuracy", np.nan),
            "bleu1_difference": proposed.get("bleu1", np.nan) - baseline.get("bleu1", np.nan),
            "bertscore_difference": proposed.get("bertscore_f1", np.nan) - baseline.get("bertscore_f1", np.nan),
            "csi_nmse": proposed.get("mean_csi_nmse", np.nan),
            "feedback_mse": proposed.get("mean_feedback_mse", np.nan),
            "activation_rate": proposed.get("correction_activation_rate", np.nan),
            "success_given_activation": proposed.get("correction_success_rate_given_activation", np.nan),
            "harm_given_activation": proposed.get("correction_harm_rate_given_activation", np.nan),
            "confidence_ece": proposed.get("confidence_ece", np.nan),
            "scale_std": proposed.get("std_protection_scale", np.nan),
            "tx_power": proposed.get("mean_tx_power", np.nan),
        }
        row["net_correction_balance"] = row["success_given_activation"] - row["harm_given_activation"]
        rows.append(row)
    if not rows:
        raise SystemExit("No matched baseline/scpc_full Rayleigh records found")
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[DONE] {args.out_csv}")
    print("Interpretation must follow the seed-wise data; this script does not assign a cause automatically.")


if __name__ == "__main__":
    main()
