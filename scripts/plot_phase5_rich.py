import json
import matplotlib.pyplot as plt

def load_json(filepath):
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"[Cảnh báo] Không tìm thấy file: {filepath}. Đồ thị tương ứng sẽ bị trống.")
        return None

def main():
    # 1. Đường dẫn tới 4 file JSON (2 kênh x 2 mô hình)
    paths = {
        'b_awgn': 'runs/phase3/eval_full_awgn.json',
        'r_awgn': 'runs/phase5/eval_rich_awgn.json',
        'b_ray':  'runs/phase3/eval_full_rayleigh.json',
        'r_ray':  'runs/phase5/eval_rich_rayleigh.json'
    }
    
    data = {k: load_json(v) for k, v in paths.items()}
    
    snrs = ["0.0", "5.0", "10.0", "15.0", "20.0"]
    snrs_float = [float(s) for s in snrs]
    
    # Tạo lưới biểu đồ 2x2 (Hàng 1: AWGN, Hàng 2: Rayleigh | Cột 1: BLEU-1, Cột 2: Exact Match)
    fig, axs = plt.subplots(2, 2, figsize=(16, 10))

    # ==========================================
    # HÀNG 1: KÊNH AWGN (MÀU XANH)
    # ==========================================
    if data['b_awgn'] and data['r_awgn']:
        b_awgn_bleu = [data['b_awgn'][snr]['bleu1'] for snr in snrs]
        r_awgn_bleu = [data['r_awgn'][snr]['bleu1'] for snr in snrs]
        b_awgn_em   = [data['b_awgn'][snr]['exact_match'] for snr in snrs]
        r_awgn_em   = [data['r_awgn'][snr]['exact_match'] for snr in snrs]

        # Đồ thị BLEU-1 (AWGN)
        axs[0, 0].plot(snrs_float, b_awgn_bleu, marker='o', linestyle='--', color='blue', label='Full SCPC (Basic Context)', linewidth=2)
        axs[0, 0].plot(snrs_float, r_awgn_bleu, marker='*', linestyle='-', color='cyan', label='Full SCPC (Rich Context)', linewidth=2, markersize=8)
        axs[0, 0].set_title('Impact of Rich Context on BLEU-1 (AWGN Channel)', fontsize=14)
        axs[0, 0].set_xlabel('SNR (dB)', fontsize=12)
        axs[0, 0].set_ylabel('BLEU-1 Score', fontsize=12)
        axs[0, 0].grid(True, linestyle=':', alpha=0.7)
        axs[0, 0].legend(loc='lower right')

        # Đồ thị Exact Match (AWGN)
        axs[0, 1].plot(snrs_float, b_awgn_em, marker='o', linestyle='--', color='blue', label='Full SCPC (Basic Context)', linewidth=2)
        axs[0, 1].plot(snrs_float, r_awgn_em, marker='*', linestyle='-', color='cyan', label='Full SCPC (Rich Context)', linewidth=2, markersize=8)
        axs[0, 1].set_title('Impact of Rich Context on Exact Match (AWGN Channel)', fontsize=14)
        axs[0, 1].set_xlabel('SNR (dB)', fontsize=12)
        axs[0, 1].set_ylabel('Exact Match Score', fontsize=12)
        axs[0, 1].grid(True, linestyle=':', alpha=0.7)
        axs[0, 1].legend(loc='lower right')

    # ==========================================
    # HÀNG 2: KÊNH RAYLEIGH (MÀU TÍM/HỒNG)
    # ==========================================
    if data['b_ray'] and data['r_ray']:
        b_ray_bleu = [data['b_ray'][snr]['bleu1'] for snr in snrs]
        r_ray_bleu = [data['r_ray'][snr]['bleu1'] for snr in snrs]
        b_ray_em   = [data['b_ray'][snr]['exact_match'] for snr in snrs]
        r_ray_em   = [data['r_ray'][snr]['exact_match'] for snr in snrs]

        # Đồ thị BLEU-1 (Rayleigh)
        axs[1, 0].plot(snrs_float, b_ray_bleu, marker='o', linestyle='--', color='purple', label='Full SCPC (Basic Context)', linewidth=2)
        axs[1, 0].plot(snrs_float, r_ray_bleu, marker='*', linestyle='-', color='magenta', label='Full SCPC (Rich Context)', linewidth=2, markersize=8)
        axs[1, 0].set_title('Impact of Rich Context on BLEU-1 (Rayleigh Fading)', fontsize=14)
        axs[1, 0].set_xlabel('SNR (dB)', fontsize=12)
        axs[1, 0].set_ylabel('BLEU-1 Score', fontsize=12)
        axs[1, 0].grid(True, linestyle=':', alpha=0.7)
        axs[1, 0].legend(loc='lower right')

        # Đồ thị Exact Match (Rayleigh)
        axs[1, 1].plot(snrs_float, b_ray_em, marker='o', linestyle='--', color='purple', label='Full SCPC (Basic Context)', linewidth=2)
        axs[1, 1].plot(snrs_float, r_ray_em, marker='*', linestyle='-', color='magenta', label='Full SCPC (Rich Context)', linewidth=2, markersize=8)
        axs[1, 1].set_title('Impact of Rich Context on Exact Match (Rayleigh Fading)', fontsize=14)
        axs[1, 1].set_xlabel('SNR (dB)', fontsize=12)
        axs[1, 1].set_ylabel('Exact Match Score', fontsize=12)
        axs[1, 1].grid(True, linestyle=':', alpha=0.7)
        axs[1, 1].legend(loc='lower right')

    plt.suptitle('Phase 5: Pseudo-Sensing / Rich Context Ablation (AWGN vs Rayleigh)', fontsize=18, y=1.02)
    plt.tight_layout()
    plt.savefig('phase5_rich_context_impact_all.png', dpi=300, bbox_inches='tight')
    print("Đã lưu đồ thị minh chứng Rich Context: phase5_rich_context_impact_all.png")

if __name__ == '__main__':
    main()