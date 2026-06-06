#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def fmt(v):
    if v is None:
        return '--'
    try:
        return f'{float(v):.4f}'
    except Exception:
        return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--compare-json', required=True)
    ap.add_argument('--metric', default='bertscore_f1')
    ap.add_argument('--caption', default='Comparison of baseline DeepSC and SCPC variants.')
    ap.add_argument('--label', default='tab:scpc_compare')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    data = json.loads(Path(args.compare_json).read_text(encoding='utf-8'))
    snrs = data['_meta']['snrs']
    methods = data['_meta']['methods']

    lines = []
    lines.append('\\begin{table*}[t]')
    lines.append('\\caption{' + args.caption + '}')
    lines.append('\\label{' + args.label + '}')
    lines.append('\\centering')
    lines.append('\\scriptsize')
    lines.append('\\begin{tabular}{l' + 'c'*len(snrs) + '}')
    lines.append('\\toprule')
    lines.append('Method & ' + ' & '.join([f'{s} dB' for s in snrs]) + ' \\\\')
    lines.append('\\midrule')
    for m in methods:
        vals = []
        for snr in snrs:
            vals.append(fmt(data[snr].get(m, {}).get(args.metric, None)))
        lines.append(m.replace('_', '\\_') + ' & ' + ' & '.join(vals) + ' \\\\')
    lines.append('\\bottomrule')
    lines.append('\\end{tabular}')
    lines.append('\\end{table*}')
    Path(args.out).write_text('\n'.join(lines), encoding='utf-8')
    print(f'Saved LaTeX table to {args.out}')


if __name__ == '__main__':
    main()
