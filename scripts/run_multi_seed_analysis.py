#!/usr/bin/env python3
"""
Multi-seed analysis: aggregate results, compute mean±std, generate plots & tables.

Usage:
  python scripts/run_multi_seed_analysis.py --out-root runs/multi_seed
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("WARNING: matplotlib not installed – plots will be skipped.")

# ─── Constants ───────────────────────────────────────────────────────
METHODS_ORDER = ['baseline', 'tx_prot', 'rx_corr', 'scpc_full']
METHOD_LABELS = {
    'baseline':  'DeepSC Baseline',
    'tx_prot':   'Tx Protection',
    'rx_corr':   'Rx Correction',
    'scpc_full': 'SCPC-DeepSC',
}
METHOD_COLORS = {
    'baseline':  '#6C757D',
    'tx_prot':   '#0D6EFD',
    'rx_corr':   '#198754',
    'scpc_full': '#DC3545',
}
METHOD_MARKERS = {
    'baseline':  'o',
    'tx_prot':   's',
    'rx_corr':   '^',
    'scpc_full': 'D',
}
METRICS = ['bleu1', 'exact_match', 'token_accuracy', 'bertscore_f1']
METRIC_LABELS = {
    'bleu1':          'BLEU-1',
    'exact_match':    'Exact Match',
    'token_accuracy': 'Token Accuracy',
    'bertscore_f1':   'BERTScore F1',
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--out-root', default='runs/multi_seed')
    p.add_argument('--methods', nargs='+', default=METHODS_ORDER)
    p.add_argument('--channels', nargs='+', default=['AWGN', 'Rayleigh'])
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--snr-list', nargs='+', type=float,
                   default=[0, 5, 10, 15, 20])
    return p.parse_args()


# ─── 1) Load all results ────────────────────────────────────────────
def load_all_eval(args):
    """Returns nested dict: data[method][channel][snr_str][seed] = metrics_dict"""
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for method in args.methods:
        for channel in args.channels:
            for seed in args.seeds:
                rdir = os.path.join(args.out_root,
                                    f"{method}_{channel}_seed{seed}")
                ej = os.path.join(rdir, 'eval.json')
                if not os.path.isfile(ej):
                    print(f"  MISSING: {ej}")
                    continue
                with open(ej) as f:
                    res = json.load(f)
                for snr_str, metrics in res.items():
                    if snr_str.startswith('_'):
                        continue
                    data[method][channel][snr_str][seed] = metrics
    return data


def load_all_history(args):
    """Returns nested dict: hist[method][channel][seed] = list-of-epoch-dicts"""
    hist = defaultdict(lambda: defaultdict(dict))
    for method in args.methods:
        for channel in args.channels:
            for seed in args.seeds:
                rdir = os.path.join(args.out_root,
                                    f"{method}_{channel}_seed{seed}")
                hf = os.path.join(rdir, 'train_history.json')
                if not os.path.isfile(hf):
                    continue
                with open(hf) as f:
                    hist[method][channel][seed] = json.load(f)
    return hist


# ─── 2) Aggregate mean ± std ────────────────────────────────────────
def aggregate(data, args):
    """Returns agg[method][channel][snr_str] = {metric: (mean, std)}"""
    agg = defaultdict(lambda: defaultdict(dict))
    for method in args.methods:
        for channel in args.channels:
            for snr in args.snr_list:
                snr_str = str(int(snr))
                seed_data = data[method][channel].get(snr_str, {})
                if not seed_data:
                    continue
                metric_vals = defaultdict(list)
                for seed, m in seed_data.items():
                    for mk in METRICS:
                        if mk in m:
                            metric_vals[mk].append(m[mk])
                entry = {}
                for mk, vals in metric_vals.items():
                    entry[mk] = (float(np.mean(vals)),
                                 float(np.std(vals)))
                agg[method][channel][snr_str] = entry
    return agg


# ─── 3) Print & save comparison table ───────────────────────────────
def print_and_save_table(agg, args, summary_dir):
    rows = []
    header = ['Method', 'Channel', 'SNR (dB)']
    for mk in METRICS:
        header.append(METRIC_LABELS[mk])

    for method in args.methods:
        for channel in args.channels:
            for snr in args.snr_list:
                snr_str = str(int(snr))
                entry = agg.get(method, {}).get(channel, {}).get(snr_str)
                if entry is None:
                    continue
                row = [METHOD_LABELS.get(method, method), channel, snr_str]
                for mk in METRICS:
                    if mk in entry:
                        m, s = entry[mk]
                        row.append(f"{m:.4f} ± {s:.4f}")
                    else:
                        row.append('N/A')
                rows.append(row)

    # Print
    print(f"\n{'='*100}")
    print("COMPARISON TABLE  (mean ± std across seeds)")
    print(f"{'='*100}")
    fmt = '{:<18} {:<10} {:<8} ' + ' '.join(['{:<20}'] * len(METRICS))
    print(fmt.format(*header))
    print('-' * 100)
    for r in rows:
        print(fmt.format(*r))

    # CSV
    csv_path = os.path.join(summary_dir, 'comparison_table.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"\nSaved CSV: {csv_path}")


# ─── 4) Save aggregated JSON ────────────────────────────────────────
def save_aggregated_json(agg, summary_dir):
    # Convert tuples to dicts for JSON serialization
    out = {}
    for method in agg:
        out[method] = {}
        for channel in agg[method]:
            out[method][channel] = {}
            for snr_str in agg[method][channel]:
                out[method][channel][snr_str] = {
                    mk: {"mean": v[0], "std": v[1]}
                    for mk, v in agg[method][channel][snr_str].items()
                }
    path = os.path.join(summary_dir, 'all_results.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved aggregated JSON: {path}")


# ─── 5) Generate LaTeX table ────────────────────────────────────────
def generate_latex(agg, args, summary_dir):
    lines = []
    for channel in args.channels:
        lines.append(f"% Channel: {channel}")
        lines.append(r"\begin{table}[htbp]")
        lines.append(r"\centering")
        lines.append(f"\\caption{{Performance comparison on {channel} "
                     r"channel (mean $\pm$ std).}")
        cols = 'l' + 'c' * len(args.snr_list)
        lines.append(r"\begin{tabular}{" + cols + "}")
        lines.append(r"\toprule")
        snr_header = ' & '.join([f'{int(s)} dB' for s in args.snr_list])

        for mk in METRICS:
            lines.append(f"\\multicolumn{{{len(args.snr_list)+1}}}{{c}}"
                         f"{{{METRIC_LABELS[mk]}}} \\\\")
            lines.append(r"\midrule")
            lines.append(f"Method & {snr_header} \\\\")
            lines.append(r"\midrule")
            for method in args.methods:
                label = METHOD_LABELS.get(method, method)
                vals = []
                for snr in args.snr_list:
                    snr_str = str(int(snr))
                    e = agg.get(method, {}).get(channel, {}).get(snr_str, {})
                    if mk in e:
                        m, s = e[mk]
                        vals.append(f"${m:.3f} \\pm {s:.3f}$")
                    else:
                        vals.append("--")
                lines.append(f"{label} & {' & '.join(vals)} \\\\")
            lines.append(r"\midrule")

        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}")
        lines.append("")

    path = os.path.join(summary_dir, 'latex_tables.tex')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"Saved LaTeX: {path}")


# ─── 6) Plot metric vs SNR ──────────────────────────────────────────
def plot_metric_vs_snr(agg, args, plot_dir):
    if not HAS_MPL:
        return

    for channel in args.channels:
        for mk in METRICS:
            fig, ax = plt.subplots(figsize=(8, 5.5))
            has_data = False

            for method in args.methods:
                snrs, means, stds = [], [], []
                for snr in args.snr_list:
                    snr_str = str(int(snr))
                    e = agg.get(method, {}).get(channel, {}).get(snr_str, {})
                    if mk in e:
                        snrs.append(snr)
                        means.append(e[mk][0])
                        stds.append(e[mk][1])
                if not snrs:
                    continue
                has_data = True
                means = np.array(means)
                stds = np.array(stds)
                ax.plot(snrs, means,
                        marker=METHOD_MARKERS[method],
                        color=METHOD_COLORS[method],
                        label=METHOD_LABELS[method],
                        linewidth=2, markersize=7)
                ax.fill_between(snrs, means - stds, means + stds,
                                alpha=0.15, color=METHOD_COLORS[method])

            if not has_data:
                plt.close(fig)
                continue

            ax.set_xlabel('SNR (dB)', fontsize=13)
            ax.set_ylabel(METRIC_LABELS[mk], fontsize=13)
            ax.set_title(f'{METRIC_LABELS[mk]} vs SNR — {channel}',
                         fontsize=14, fontweight='bold')
            ax.legend(fontsize=11, loc='best')
            ax.grid(True, alpha=0.3)
            ax.set_xticks(args.snr_list)
            fig.tight_layout()

            fname = f'{mk}_vs_snr_{channel}.png'
            fig.savefig(os.path.join(plot_dir, fname), dpi=200)
            plt.close(fig)
            print(f"  Plot saved: {fname}")

# ─── 6.1) Plot metric vs SNR per seed ───────────────────────────────
def plot_metric_vs_snr_per_seed(data, args, plot_dir):
    if not HAS_MPL:
        return

    for seed in args.seeds:
        for channel in args.channels:
            for mk in METRICS:
                fig, ax = plt.subplots(figsize=(8, 5.5))
                has_data = False

                for method in args.methods:
                    snrs, vals = [], []
                    for snr in args.snr_list:
                        snr_str = str(int(snr))
                        v = data.get(method, {}).get(channel, {}).get(snr_str, {}).get(seed)
                        if v is not None and mk in v:
                            snrs.append(snr)
                            vals.append(v[mk])
                    if not snrs:
                        continue
                    has_data = True
                    ax.plot(snrs, vals,
                            marker=METHOD_MARKERS.get(method, 'o'),
                            color=METHOD_COLORS.get(method, 'k'),
                            label=METHOD_LABELS.get(method, method),
                            linewidth=2, markersize=7)

                if not has_data:
                    plt.close(fig)
                    continue

                ax.set_xlabel('SNR (dB)', fontsize=13)
                ax.set_ylabel(METRIC_LABELS[mk], fontsize=13)
                ax.set_title(f'{METRIC_LABELS[mk]} vs SNR — {channel} (Seed {seed})',
                             fontsize=14, fontweight='bold')
                ax.legend(fontsize=11, loc='best')
                ax.grid(True, alpha=0.3)
                ax.set_xticks(args.snr_list)
                fig.tight_layout()

                fname = f'{mk}_vs_snr_{channel}_seed{seed}.png'
                fig.savefig(os.path.join(plot_dir, fname), dpi=200)
                plt.close(fig)
                print(f"  Plot saved: {fname}")



# ─── 7) Plot training history ───────────────────────────────────────
def plot_training_history(hist, args, plot_dir):
    if not HAS_MPL:
        return

    for channel in args.channels:
        # -- Train loss
        fig, ax = plt.subplots(figsize=(9, 5.5))
        has_data = False
        for method in args.methods:
            all_epochs_loss = {}
            for seed in args.seeds:
                h = hist.get(method, {}).get(channel, {}).get(seed, [])
                for rec in h:
                    ep = rec['epoch']
                    all_epochs_loss.setdefault(ep, []).append(
                        rec['train_loss'])
            if not all_epochs_loss:
                continue
            has_data = True
            epochs = sorted(all_epochs_loss.keys())
            means = np.array([np.mean(all_epochs_loss[e]) for e in epochs])
            stds  = np.array([np.std(all_epochs_loss[e])  for e in epochs])
            ax.plot(epochs, means,
                    color=METHOD_COLORS[method],
                    label=METHOD_LABELS[method], linewidth=1.5)
            ax.fill_between(epochs, means - stds, means + stds,
                            alpha=0.12, color=METHOD_COLORS[method])

        if has_data:
            ax.set_xlabel('Epoch', fontsize=13)
            ax.set_ylabel('Training Loss', fontsize=13)
            ax.set_title(f'Training Loss — {channel}',
                         fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fname = f'train_history_{channel}.png'
            fig.savefig(os.path.join(plot_dir, fname), dpi=200)
            print(f"  Plot saved: {fname}")
        plt.close(fig)

        # -- Val loss
        fig, ax = plt.subplots(figsize=(9, 5.5))
        has_data = False
        for method in args.methods:
            all_epochs_loss = {}
            for seed in args.seeds:
                h = hist.get(method, {}).get(channel, {}).get(seed, [])
                for rec in h:
                    ep = rec['epoch']
                    all_epochs_loss.setdefault(ep, []).append(
                        rec['val_loss'])
            if not all_epochs_loss:
                continue
            has_data = True
            epochs = sorted(all_epochs_loss.keys())
            means = np.array([np.mean(all_epochs_loss[e]) for e in epochs])
            stds  = np.array([np.std(all_epochs_loss[e])  for e in epochs])
            ax.plot(epochs, means,
                    color=METHOD_COLORS[method],
                    label=METHOD_LABELS[method], linewidth=1.5)
            ax.fill_between(epochs, means - stds, means + stds,
                            alpha=0.12, color=METHOD_COLORS[method])

        if has_data:
            ax.set_xlabel('Epoch', fontsize=13)
            ax.set_ylabel('Validation Loss', fontsize=13)
            ax.set_title(f'Validation Loss — {channel}',
                         fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fname = f'val_history_{channel}.png'
            fig.savefig(os.path.join(plot_dir, fname), dpi=200)
            print(f"  Plot saved: {fname}")
        plt.close(fig)


# ─── 8) Per-seed breakdown table ────────────────────────────────────
def print_per_seed_table(data, args):
    """Print per-seed results so user can inspect variance."""
    for channel in args.channels:
        print(f"\n{'='*80}")
        print(f"PER-SEED BREAKDOWN — {channel}")
        print(f"{'='*80}")
        for mk in METRICS:
            print(f"\n  --- {METRIC_LABELS[mk]} ---")
            hdr = f"  {'Method':<18} {'SNR':<6}"
            for seed in args.seeds:
                hdr += f" {'seed'+str(seed):>10}"
            hdr += f" {'mean':>10} {'std':>10}"
            print(hdr)
            print('  ' + '-' * len(hdr))

            for method in args.methods:
                for snr in args.snr_list:
                    snr_str = str(int(snr))
                    sd = data.get(method, {}).get(channel, {}).get(
                        snr_str, {})
                    row = f"  {METHOD_LABELS.get(method, method):<18} "
                    row += f"{snr_str:>4}dB"
                    vals = []
                    for seed in args.seeds:
                        v = sd.get(seed, {}).get(mk)
                        if v is not None:
                            row += f" {v:>10.4f}"
                            vals.append(v)
                        else:
                            row += f" {'N/A':>10}"
                    if vals:
                        row += f" {np.mean(vals):>10.4f}"
                        row += f" {np.std(vals):>10.4f}"
                    print(row)

# ─── 8.1) Save per-seed CSV ─────────────────────────────────────────
def save_per_seed_csv(data, args, summary_dir):
    csv_path = os.path.join(summary_dir, 'per_seed_comparison.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        
        # Header
        header = ['Metric', 'Channel', 'Method', 'SNR (dB)']
        for seed in args.seeds:
            header.append(f'Seed {seed}')
        header.extend(['Mean', 'Std'])
        w.writerow(header)

        for mk in METRICS:
            for channel in args.channels:
                for method in args.methods:
                    for snr in args.snr_list:
                        snr_str = str(int(snr))
                        sd = data.get(method, {}).get(channel, {}).get(snr_str, {})
                        if not sd: continue
                        
                        row = [METRIC_LABELS[mk], channel, METHOD_LABELS.get(method, method), snr_str]
                        vals = []
                        for seed in args.seeds:
                            v = sd.get(seed, {}).get(mk)
                            if v is not None:
                                row.append(f"{v:.4f}")
                                vals.append(v)
                            else:
                                row.append("N/A")
                        if vals:
                            row.append(f"{np.mean(vals):.4f}")
                            row.append(f"{np.std(vals):.4f}")
                        else:
                            row.extend(["N/A", "N/A"])
                        w.writerow(row)
    print(f"\nSaved per-seed CSV: {csv_path}")


# ─── Main ────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    summary_dir = os.path.join(args.out_root, 'summary')
    plot_dir = os.path.join(summary_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    print("Loading evaluation results...")
    data = load_all_eval(args)

    print("Loading training histories...")
    hist = load_all_history(args)

    print("Aggregating across seeds...")
    agg = aggregate(data, args)

    save_aggregated_json(agg, summary_dir)
    print_and_save_table(agg, args, summary_dir)
    generate_latex(agg, args, summary_dir)

    print("\nGenerating plots...")
    plot_metric_vs_snr(agg, args, plot_dir)
    plot_metric_vs_snr_per_seed(data, args, plot_dir)
    plot_training_history(hist, args, plot_dir)

    print_per_seed_table(data, args)
    save_per_seed_csv(data, args, summary_dir)

    print(f"\n{'='*60}")
    print(f"Analysis complete. Results saved in: {summary_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
