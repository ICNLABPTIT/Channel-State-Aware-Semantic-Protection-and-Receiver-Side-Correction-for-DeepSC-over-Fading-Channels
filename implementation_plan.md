# Multi-Seed Training & Evaluation Pipeline

Pipeline train/eval với 3 seeds (42, 43, 44) × 4 methods × 2 channels, lưu training history và so sánh kết quả.

## Proposed Changes

### Overview

Tạo 3 scripts chính trong `scripts/`:

| Script | Mục đích |
|--------|----------|
| `run_multi_seed_train.py` | Train tất cả methods × channels × seeds, lưu history |
| `run_multi_seed_eval.py` | Evaluate tất cả model đã train, tính metrics |
| `run_multi_seed_analysis.py` | Aggregate results, tính mean ± std, vẽ biểu đồ |

### 4 Methods Configuration

| Method | Description | Flag |
|--------|-------------|------|
| **DeepSC baseline** | Vanilla DeepSC (gốc) | `--disable-protection --disable-corrector` |
| **Tx Protection** | Chỉ bật Semantic Protection | `--disable-corrector` |
| **Rx Correction** | Chỉ bật Semantic Corrector | `--disable-protection` |
| **SCPC-DeepSC** | Full pipeline (cả Protection + Corrector) | (default) |

### Directory Structure

```
runs/multi_seed/
├── baseline_AWGN_seed42/
│   ├── best_model.pth
│   ├── train_history.json      # {epoch, train_loss, val_loss, ...}
│   ├── run_config.json
│   └── eval.json               # {snr: {bleu1, exact_match, token_acc, bertscore}}
├── baseline_AWGN_seed43/
├── ...
├── tx_prot_AWGN_seed42/
├── rx_corr_AWGN_seed42/
├── scpc_full_AWGN_seed42/
├── ...
├── summary/
│   ├── all_results.json        # Aggregated across seeds
│   ├── comparison_table.csv    # Mean ± std per method/channel/SNR
│   └── plots/
│       ├── train_history_AWGN.png
│       ├── train_history_Rayleigh.png
│       ├── bleu1_vs_snr_AWGN.png
│       ├── bleu1_vs_snr_Rayleigh.png
│       ├── exact_match_vs_snr_AWGN.png
│       ├── token_accuracy_vs_snr_AWGN.png
│       └── bertscore_vs_snr_AWGN.png
```

---

### [Component 1] Training Script

#### [NEW] [run_multi_seed_train.py](file:///d:/8.github_icn/deepsc_scpc_paper/scripts/run_multi_seed_train.py)

Script chính sẽ:

1. **Modify `main.py` logic**: Cho baseline (DeepSC gốc), hiện tại `main.py` không gọi `setup_seed()` và không lưu history. Script sẽ gọi trực tiếp training logic thay vì dùng subprocess → kiểm soát seed tốt hơn.

2. **Tích hợp training loop cho cả 4 methods**:
   - **Baseline**: Dùng `DeepSC` model gốc, train với `train_step` từ `utils.py`
   - **Tx Protection / Rx Correction / SCPC-DeepSC**: Dùng `DeepSC_SCPC` model với flags `use_protection` / `use_corrector`, train với `train_step_scpc` từ `utils_scpc.py`

3. **Training history logging**: Mỗi epoch lưu:
   - `train_loss`, `val_loss`
   - `base_loss`, `corr_loss`, `prot_loss` (cho SCPC variants)
   - `epoch_time`

4. **Best model saving**: Lưu `best_model.pth` dựa trên val_loss

5. **Hyperparameters** (giữ nguyên từ existing scripts):
   - `alpha=0.3`, `lambda_prot=0.02`, `scale_min=0.5`, `lambda_corr=0.5`
   - `epochs=80`, `batch_size=128`, `lr=1e-4`
   - `train_snr_list=[0, 5, 10, 15, 20]`

---

### [Component 2] Evaluation Script

#### [NEW] [run_multi_seed_eval.py](file:///d:/8.github_icn/deepsc_scpc_paper/scripts/run_multi_seed_eval.py)

Evaluate tất cả models đã train:

1. **Load best_model.pth** cho mỗi run
2. **Greedy decode** trên test set cho mỗi SNR = [0, 5, 10, 15, 20]
3. **Compute metrics**:
   - BLEU-1 (unigram precision)
   - Exact Match (full sentence)
   - Token Accuracy (position-wise)
   - BERTScore F1 (nếu `bert_score` library có sẵn)
4. **Save per-run JSON**: `eval.json` cho mỗi seed/method/channel

---

### [Component 3] Analysis & Visualization Script

#### [NEW] [run_multi_seed_analysis.py](file:///d:/8.github_icn/deepsc_scpc_paper/scripts/run_multi_seed_analysis.py)

Aggregate và visualize:

1. **Load tất cả eval.json** từ các runs
2. **Compute mean ± std** across seeds cho mỗi method/channel/SNR
3. **Generate comparison table** (CSV + printed)
4. **Generate plots**:
   - **Training curves**: Loss vs epoch cho từng method, với error band (3 seeds)
   - **Metric vs SNR**: 4 plots (BLEU-1, Exact Match, Token Accuracy, BERTScore) cho mỗi channel, 4 lines (methods) với error bars
5. **LaTeX table output** cho paper

---

## User Review Required

> [!IMPORTANT]
> **Hyperparameters**: Tôi sẽ dùng hyperparameters từ `run_final_comparison.sh` hiện tại:
> - `alpha=0.3`, `lambda_prot=0.02`, `scale_min=0.5`, `lambda_corr=0.5`
> - Có muốn thay đổi gì không?

> [!IMPORTANT]
> **Baseline training**: `main.py` hiện tại không gọi `setup_seed()` (đã comment `setup_seed(10)`). Script mới sẽ tự gọi `setup_seed(seed)` trước mỗi lần train baseline. OK chứ?

> [!IMPORTANT]
> **Training epochs**: Giữ nguyên 80 epochs cho tất cả methods? Hay baseline cần khác?

## Open Questions

1. **Data root path**: Hiện tại hardcoded `/mnt/vm_storage/ai/kiennt/scpc-deepsc/data/`. Có muốn thêm option `--data-root` để flexible hơn không? (Script mới sẽ có `--data-root` argument)

2. **BERTScore**: Cần cài `bert-score` package. Nếu chưa cài thì script sẽ fallback sang token-level F1 proxy. OK?

## Verification Plan

### Automated Tests
- Dry-run với 1 epoch để kiểm tra tất cả paths hoạt động
- Verify output directory structure
- Verify JSON output format

### Manual Verification
- Train đầy đủ 80 epochs × 3 seeds × 4 methods × 2 channels = 24 runs
- Review training curves convergence
- Review eval results across seeds
