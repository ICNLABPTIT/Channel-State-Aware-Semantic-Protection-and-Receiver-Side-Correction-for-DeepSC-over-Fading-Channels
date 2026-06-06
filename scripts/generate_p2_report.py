import json
import os
import matplotlib.pyplot as plt
import pandas as pd

# 1. Dữ liệu Baseline và Protection-Only (P6) đã chốt
data = {
    "Baseline": {
        "AWGN": {"0.0": {"bleu1": 0.5278, "em": 0.0016}, "5.0": {"bleu1": 0.9339, "em": 0.4055}, "10.0": {"bleu1": 0.9488, "em": 0.4953}, "15.0": {"bleu1": 0.9496, "em": 0.5001}, "20.0": {"bleu1": 0.9498, "em": 0.5021}},
        "Rayleigh": {"0.0": {"bleu1": 0.5604, "em": 0.0819}, "5.0": {"bleu1": 0.7360, "em": 0.1968}, "10.0": {"bleu1": 0.8482, "em": 0.2816}, "15.0": {"bleu1": 0.8890, "em": 0.3208}, "20.0": {"bleu1": 0.9139, "em": 0.3435}}
    },
    "Protection-Only (P6)": {
        "AWGN": {"0.0": {"bleu1": 0.7741, "em": 0.0296}, "5.0": {"bleu1": 0.9385, "em": 0.3552}, "10.0": {"bleu1": 0.9456, "em": 0.4053}, "15.0": {"bleu1": 0.9469, "em": 0.4151}, "20.0": {"bleu1": 0.9477, "em": 0.4190}},
        "Rayleigh": {"0.0": {"bleu1": 0.6829, "em": 0.0864}, "5.0": {"bleu1": 0.7796, "em": 0.1998}, "10.0": {"bleu1": 0.8766, "em": 0.3229}, "15.0": {"bleu1": 0.9380, "em": 0.3933}, "20.0": {"bleu1": 0.9360, "em": 0.4031}}
    },
    "Corrector-Only": {"AWGN": {}, "Rayleigh": {}},
    "Full-SCPC": {"AWGN": {}, "Rayleigh": {}}
}

# 2. Đọc dữ liệu vừa chạy xong
def load_new_data(run_name, file_key):
    for ch in ["AWGN", "Rayleigh"]:
        path = f"runs/20260423/{file_key}_{ch}/eval.json"
        if os.path.exists(path):
            with open(path, 'r') as f:
                raw = json.load(f)
                for snr in ["0.0", "5.0", "10.0", "15.0", "20.0"]:
                    data[run_name][ch][snr] = {
                        "bleu1": raw[snr]["bleu1"],
                        "em": raw[snr]["exact_match"]
                    }
        else:
            print(f"Cảnh báo: Chưa tìm thấy file {path}")

load_new_data("Corrector-Only", "corrector_only")
load_new_data("Full-SCPC", "full_scpc")

snrs = ["0.0", "5.0", "10.0", "15.0", "20.0"]

# ==========================================
# BẢNG 1: Baseline vs Protection-Only
# ==========================================
print("\n### Bảng 1: Baseline vs Protection-only (Cấu hình P6)")
print("| Kênh | SNR (dB) | Baseline (BLEU-1) | Prot-Only (BLEU-1) | Baseline (EM) | Prot-Only (EM) |")
print("| :--- | :---: | :---: | :---: | :---: | :---: |")
for ch in ["AWGN", "Rayleigh"]:
    for i, snr in enumerate(snrs):
        b_base = data["Baseline"][ch][snr]["bleu1"]
        b_p6 = data["Protection-Only (P6)"][ch][snr]["bleu1"]
        e_base = data["Baseline"][ch][snr]["em"]
        e_p6 = data["Protection-Only (P6)"][ch][snr]["em"]
        ch_disp = ch if i == 0 else ""
        print(f"| **{ch_disp}** | {snr} | {b_base:.4f} | {b_p6:.4f} | {e_base:.4f} | {e_p6:.4f} |")

# ==========================================
# BẢNG 2: Baseline vs Corrector-only vs Full
# ==========================================
print("\n### Bảng 2: Baseline vs Corrector-only vs Full SCPC")
for ch in ["AWGN", "Rayleigh"]:
    print(f"\n#### Kênh {ch}")
    print("| SNR (dB) | Metric | Baseline | Corrector-Only | Full SCPC |")
    print("| :---: | :--- | :---: | :---: | :---: |")
    if not data["Full-SCPC"][ch]: continue
    for snr in snrs:
        b_base, b_corr, b_full = data["Baseline"][ch][snr]["bleu1"], data["Corrector-Only"][ch][snr]["bleu1"], data["Full-SCPC"][ch][snr]["bleu1"]
        e_base, e_corr, e_full = data["Baseline"][ch][snr]["em"], data["Corrector-Only"][ch][snr]["em"], data["Full-SCPC"][ch][snr]["em"]
        print(f"| **{snr}** | BLEU-1 | {b_base:.4f} | {b_corr:.4f} | **{b_full:.4f}** |")
        print(f"| | Exact Match | {e_base:.4f} | {e_corr:.4f} | **{e_full:.4f}** |")

# ==========================================
# BẢNG 3: Gain/Loss (Full SCPC vs Corrector-Only)
# ==========================================
print("\n### Bảng 3: Trade-off / Gain (Full SCPC so với Corrector-Only)")
print("*(Số dương là Full SCPC thắng, số âm là Trade-off)*")
print("| Kênh | SNR (dB) | Gain BLEU-1 | Gain Exact Match |")
print("| :--- | :---: | :---: | :---: |")
for ch in ["AWGN", "Rayleigh"]:
    if not data["Full-SCPC"][ch]: continue
    for i, snr in enumerate(snrs):
        g_bleu = data["Full-SCPC"][ch][snr]["bleu1"] - data["Corrector-Only"][ch][snr]["bleu1"]
        g_em = data["Full-SCPC"][ch][snr]["em"] - data["Corrector-Only"][ch][snr]["em"]
        ch_disp = ch if i == 0 else ""
        print(f"| **{ch_disp}** | {snr} | {g_bleu:+.4f} | {g_em:+.4f} |")

# ==========================================
# VẼ ĐỒ THỊ
# ==========================================
if data["Full-SCPC"]["AWGN"]:
    colors = ['black', 'blue', 'green', 'red']
    markers = ['o', 's', '^', 'D']
    runs = ["Baseline", "Protection-Only (P6)", "Corrector-Only", "Full-SCPC"]
    snrs_f = [float(s) for s in snrs]

    # Hình 1: Exact Match
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    for i, ch in enumerate(["AWGN", "Rayleigh"]):
        for j, run in enumerate(runs):
            y = [data[run][ch][s]["em"] for s in snrs]
            axs[i].plot(snrs_f, y, label=run, color=colors[j], marker=markers[j], linewidth=2.5 if run=="Full-SCPC" else 1.5)
        axs[i].set_title(f"Exact Match - {ch}", fontsize=14)
        axs[i].set_xlabel("SNR (dB)", fontsize=12)
        axs[i].grid(True, linestyle=":", alpha=0.7)
        axs[i].legend()
    plt.tight_layout()
    plt.savefig('p2_exact_match_20260423.png', dpi=300)

    # Hình 2: BLEU-1
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    for i, ch in enumerate(["AWGN", "Rayleigh"]):
        for j, run in enumerate(runs):
            y = [data[run][ch][s]["bleu1"] for s in snrs]
            axs[i].plot(snrs_f, y, label=run, color=colors[j], marker=markers[j], linewidth=2.5 if run=="Full-SCPC" else 1.5)
        axs[i].set_title(f"BLEU-1 - {ch}", fontsize=14)
        axs[i].set_xlabel("SNR (dB)", fontsize=12)
        axs[i].grid(True, linestyle=":", alpha=0.7)
        axs[i].legend()
    plt.tight_layout()
    plt.savefig('p2_bleu1_20260423.png', dpi=300)
    print("\n>>> Đã xuất 2 đồ thị: 'p2_exact_match_20260423.png' và 'p2_bleu1_20260423.png'")