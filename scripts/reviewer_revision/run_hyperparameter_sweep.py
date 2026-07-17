#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import itertools
import json
import os
import subprocess
import sys

import torch


def parse_args():
    p = argparse.ArgumentParser(description="Validation-only staged hyperparameter sweep")
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--stage", choices=["tx", "rx"], required=True)
    p.add_argument("--channel", default="Rayleigh", choices=["AWGN", "Rayleigh", "Rician"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--alpha-list", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.3, 0.5])
    p.add_argument("--lambda-protection-list", nargs="+", type=float, default=[0.0, 0.01, 0.02, 0.05])
    p.add_argument("--threshold-list", nargs="+", type=float, default=[0.6, 0.7, 0.8, 0.9, 0.95])
    p.add_argument("--lambda-correction-list", nargs="+", type=float, default=[0.0, 0.1, 0.3, 0.5, 1.0])
    p.add_argument("--fixed-alpha", type=float, default=0.3)
    p.add_argument("--fixed-lambda-protection", type=float, default=0.02)
    p.add_argument("--fixed-threshold", type=float, default=0.95)
    p.add_argument("--fixed-lambda-correction", type=float, default=0.5)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def rebuild_summary_csv(out_root: str, stage: str, path: str) -> None:
    """Rewrite the stage summary from sweep_candidate.json files.

    Rebuilding (instead of appending inside the loop) keeps the CSV free of
    duplicate rows when the sweep is resumed or re-run.
    """
    rows = []
    pattern = os.path.join(out_root, f"{stage}_*", "sweep_candidate.json")
    for candidate_path in sorted(glob.glob(pattern)):
        with open(candidate_path, "r", encoding="utf-8") as handle:
            rows.append(json.load(handle))
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    os.makedirs(args.out_root, exist_ok=True)
    script = os.path.join(os.path.dirname(__file__), "train_revision.py")
    if args.stage == "tx":
        candidates = [
            {
                "alpha": alpha,
                "lambda_protection": lam,
                "confidence_threshold": args.fixed_threshold,
                "lambda_correction": args.fixed_lambda_correction,
            }
            for alpha, lam in itertools.product(args.alpha_list, args.lambda_protection_list)
        ]
    else:
        candidates = [
            {
                "alpha": args.fixed_alpha,
                "lambda_protection": args.fixed_lambda_protection,
                "confidence_threshold": threshold,
                "lambda_correction": lam,
            }
            for threshold, lam in itertools.product(args.threshold_list, args.lambda_correction_list)
        ]

    summary_csv = os.path.join(args.out_root, f"sweep_{args.stage}.csv")
    for index, candidate in enumerate(candidates):
        name = (
            f"{args.stage}_{index:03d}_a{candidate['alpha']:g}_lp{candidate['lambda_protection']:g}_"
            f"t{candidate['confidence_threshold']:g}_lc{candidate['lambda_correction']:g}"
        )
        out_dir = os.path.join(args.out_root, name)
        best_path = os.path.join(out_dir, "best_model.pt")
        if args.resume and os.path.isfile(best_path):
            print(f"[SKIP] {name}")
        else:
            command = [
                sys.executable,
                script,
                "--data-root", args.data_root,
                "--out-dir", out_dir,
                "--method", "scpc_full",
                "--channel", args.channel,
                "--seed", str(args.seed),
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--alpha", str(candidate["alpha"]),
                "--lambda-protection", str(candidate["lambda_protection"]),
                "--confidence-threshold", str(candidate["confidence_threshold"]),
                "--lambda-correction", str(candidate["lambda_correction"]),
            ]
            print("[RUN]", " ".join(command))
            if not args.dry_run:
                subprocess.run(command, check=True)
        if args.dry_run or not os.path.isfile(best_path):
            continue
        calibration_file = os.path.join(out_dir, "calibration.json")
        validation_eval_dir = os.path.join(out_dir, "validation_eval")
        validation_eval_file = os.path.join(validation_eval_dir, "evaluation.json")
        if not (args.resume and os.path.isfile(validation_eval_file)):
            subprocess.run([
                sys.executable,
                os.path.join(os.path.dirname(__file__), "calibrate_confidence.py"),
                "--data-root", args.data_root,
                "--checkpoint", best_path,
                "--out-file", calibration_file,
                "--batch-size", str(args.batch_size),
            ], check=True)
            subprocess.run([
                sys.executable,
                os.path.join(os.path.dirname(__file__), "evaluate_revision.py"),
                "--data-root", args.data_root,
                "--checkpoint", best_path,
                "--out-dir", validation_eval_dir,
                "--split", "validation",
                "--batch-size", str(args.batch_size),
                "--snr-list", "5", "10", "15", "20",
                "--calibration-file", calibration_file,
                "--no-semantic-metrics",
                "--no-save-predictions",
            ], check=True)
        checkpoint = torch.load(best_path, map_location="cpu")
        with open(validation_eval_file, "r", encoding="utf-8") as handle:
            validation_metrics = json.load(handle)
        row = {
            "stage": args.stage,
            "run": name,
            **candidate,
            "best_validation_loss": float(checkpoint["best_validation"]),
            "validation_exact_match_mean": sum(item["exact_match"] for item in validation_metrics.values()) / len(validation_metrics),
            "validation_token_accuracy_mean": sum(item["token_accuracy"] for item in validation_metrics.values()) / len(validation_metrics),
            "validation_bleu1_mean": sum(item["bleu1"] for item in validation_metrics.values()) / len(validation_metrics),
            "selected_on_test": False,
        }
        with open(os.path.join(out_dir, "sweep_candidate.json"), "w", encoding="utf-8") as handle:
            json.dump(row, handle, indent=2)
        print(f"[DONE] {name} validation={row['best_validation_loss']:.6f}")

    rebuild_summary_csv(args.out_root, args.stage, summary_csv)
    print(f"[DONE] {summary_csv}")


if __name__ == "__main__":
    main()
