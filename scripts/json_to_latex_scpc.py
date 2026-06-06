#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def read_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def pick_metric(d, metric):
    return d.get(metric, None)


def fmt(v):
    if v is None:
        return '--'
    return f'{float(v):.4f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json-map', required=True, help='JSON file mapping method name to eval.json path')
    ap.add_argument('--metric', default='bertscore_f1')
    ap.add_argument('--snrs', nargs='+', required=True)
    ap.add_argument('--caption', default='SCPC evaluation results.')
    ap.add_argument('--label', default='tab:scpc_results')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    mapping = read_json(args.json_map)
    methods = list(mapping.keys())
    data = {m: read_json(mapping[m]) for m in methods}

    cols = 'l' + 'c' * len(args.snrs)
    lines = []
    lines.append('\\begin{table}[t]')
    lines.append('\\caption{' + args.caption + '}')
    lines.append('\\label{' + args.label + '}')
    lines.append('\\centering')
    lines.append('\\scriptsize')
    lines.append('\\begin{tabular}{' + cols + '}')
    lines.append('\\toprule')
    lines.append('Method & ' + ' & '.join([f'{s} dB' for s in args.snrs]) + ' \\\\')
    lines.append('\\midrule')
    for m in methods:
        row = [m]
        for snr in args.snrs:
            row.append(fmt(pick_metric(data[m].get(str(snr), {}), args.metric)))
        lines.append(' & '.join(row) + ' \\\\')
    lines.append('\\bottomrule')
    lines.append('\\end{tabular}')
    lines.append('\\end{table}')
    Path(args.out).write_text('\n'.join(lines), encoding='utf-8')
    print(f'Saved LaTeX table to {args.out}')


if __name__ == '__main__':
    main()
