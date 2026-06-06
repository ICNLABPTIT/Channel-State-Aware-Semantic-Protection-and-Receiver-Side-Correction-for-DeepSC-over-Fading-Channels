#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def read_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline-json', required=True)
    ap.add_argument('--scpc-prot-json', required=True)
    ap.add_argument('--scpc-full-json', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    baseline = read_json(args.baseline_json)
    prot = read_json(args.scpc_prot_json)
    full = read_json(args.scpc_full_json)

    snrs = sorted([k for k in baseline.keys() if not k.startswith('_')], key=lambda x: float(x))
    comp = {
        '_meta': {
            'methods': ['baseline', 'scpc_nocorr', 'scpc_full'],
            'snrs': snrs,
            'baseline_json': args.baseline_json,
            'scpc_prot_json': args.scpc_prot_json,
            'scpc_full_json': args.scpc_full_json,
        }
    }
    for snr in snrs:
        comp[snr] = {
            'baseline': baseline.get(snr, {}),
            'scpc_nocorr': prot.get(snr, {}),
            'scpc_full': full.get(snr, {}),
        }
        # convenience deltas
        try:
            comp[snr]['delta_full_vs_base_bertscore'] = float(full[snr]['bertscore_f1']) - float(baseline[snr]['bertscore_f1'])
        except Exception:
            pass
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(comp, indent=2), encoding='utf-8')
    print(f'Saved comparison JSON to {out}')


if __name__ == '__main__':
    main()
