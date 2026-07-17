#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import os


def parse_args():
    p = argparse.ArgumentParser(description="Collect complexity profiles into one table")
    p.add_argument("--input-root", required=True)
    p.add_argument("--out-csv", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    rows = []
    for path in glob.glob(os.path.join(args.input_root, "**", "complexity.json"), recursive=True):
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        row = {key: value for key, value in payload.items() if not isinstance(value, dict)}
        row["source"] = os.path.relpath(path, args.input_root)
        module_parameters = payload.get("module_parameters", {})
        for key, value in module_parameters.items():
            row[f"params_{key}"] = value
        rows.append(row)
    if not rows:
        raise SystemExit("No complexity.json files found")
    fields = sorted({key for row in rows for key in row})
    leading = ["method", "device", "batch_size", "sequence_length", "active_parameters", "profiler_flops_per_forward", "latency_ms_mean", "latency_ms_p95"]
    fields = [field for field in leading if field in fields] + [field for field in fields if field not in leading]
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[DONE] {args.out_csv}")


if __name__ == "__main__":
    main()
