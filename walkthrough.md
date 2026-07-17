# Multi-Seed Pipeline — Walkthrough

## Files Created

| File | Lines | Purpose |
|------|-------|---------|
| [run_multi_seed_train.py](file:///d:/8.github_icn/deepsc_scpc_paper/scripts/run_multi_seed_train.py) | 356 | Train 4 methods × 2 channels × 3 seeds = 24 runs |
| [run_multi_seed_eval.py](file:///d:/8.github_icn/deepsc_scpc_paper/scripts/run_multi_seed_eval.py) | 262 | Evaluate all models (BLEU-1, EM, Token Acc, BERTScore) |
| [run_multi_seed_analysis.py](file:///d:/8.github_icn/deepsc_scpc_paper/scripts/run_multi_seed_analysis.py) | 434 | Aggregate mean±std, CSV/LaTeX tables, plots |

## Architecture

```mermaid
flowchart TD
    A["run_multi_seed_train.py"] -->|saves| B["runs/multi_seed/{method}_{channel}_seed{N}/"]
    B -->|best_model.pth| C["run_multi_seed_eval.py"]
    B -->|train_history.json| D["run_multi_seed_analysis.py"]
    C -->|eval.json| D
    D -->|generates| E["summary/plots/*.png\nsummary/comparison_table.csv\nsummary/latex_tables.tex\nsummary/all_results.json"]
```

## 4 Methods

| Key | Model class | Decode function | Flags |
|-----|-------------|-----------------|-------|
| `baseline` | `DeepSC` | `greedy_decode` | — |
| `tx_prot` | `DeepSC_SCPC` | `greedy_decode_scpc` | `use_protection=True` |
| `rx_corr` | `DeepSC_SCPC` | `greedy_decode_scpc` | `use_corrector=True` |
| `scpc_full` | `DeepSC_SCPC` | `greedy_decode_scpc` | both `True` |

## Key Design Decisions

1. **Baseline uses original `main.py` logic**: noise sampled from SNR 5–10 per epoch, val with fixed `n_var=0.1` — exactly matching the original training pipeline.

2. **SCPC variants use `train_scpc.py` logic**: SNR sampled from `[0,5,10,15,20]` per batch, with context-aware training.

3. **History saved incrementally**: `train_history.json` written every epoch so progress survives crashes.

4. **CUDA cleanup** between runs to prevent OOM across 24 sequential runs.

5. **`--skip-existing`** flag allows resuming after interruption.

## Usage (trên máy Linux)

```bash
cd /path/to/deepsc_scpc_paper
export PYTHONPATH="."

# Step 1: Train all 24 runs (≈ 24 × ~30min depending on GPU)
python scripts/run_multi_seed_train.py \
    --out-root runs/multi_seed \
    --data-root /mnt/vm_storage/ai/kiennt/scpc-deepsc/data/

# Step 2: Evaluate all trained models
python scripts/run_multi_seed_eval.py \
    --out-root runs/multi_seed \
    --data-root /mnt/vm_storage/ai/kiennt/scpc-deepsc/data/

# Step 3: Generate comparison tables and plots
python scripts/run_multi_seed_analysis.py \
    --out-root runs/multi_seed
```

### Partial/filtered runs
```bash
# Train only baseline + scpc_full, only seed 42
python scripts/run_multi_seed_train.py \
    --methods baseline scpc_full --seeds 42

# Resume interrupted pipeline (skip completed runs)
python scripts/run_multi_seed_train.py --skip-existing
python scripts/run_multi_seed_eval.py --skip-existing
```

## Output Directory Structure

```
runs/multi_seed/
├── protocol.json
├── baseline_AWGN_seed42/
│   ├── run_config.json
│   ├── best_model.pth
│   ├── checkpoint_last.pth
│   ├── train_history.json    ← per-epoch {train_loss, val_loss, epoch_time}
│   └── eval.json             ← per-SNR {bleu1, exact_match, token_accuracy, bertscore_f1}
├── baseline_AWGN_seed43/
├── ... (24 run directories total)
└── summary/
    ├── all_results.json      ← aggregated mean±std
    ├── comparison_table.csv
    ├── latex_tables.tex
    └── plots/
        ├── bleu1_vs_snr_AWGN.png
        ├── bleu1_vs_snr_Rayleigh.png
        ├── exact_match_vs_snr_AWGN.png
        ├── token_accuracy_vs_snr_AWGN.png
        ├── bertscore_f1_vs_snr_AWGN.png
        ├── train_history_AWGN.png
        ├── train_history_Rayleigh.png
        ├── val_history_AWGN.png
        └── val_history_Rayleigh.png
```

## Code Review Summary

All function call signatures verified against source:
- `utils.py`: `train_step`, `val_step`, `greedy_decode`, `initNetParams`, `SNR_to_noise` ✓
- `utils_scpc.py`: `train_step_scpc`, `mean_eval_loss`, `greedy_decode_scpc`, `sample_train_snr`, `setup_seed` ✓
- `models/deepsc_scpc_wrapper.py`: `DeepSC_SCPC` constructor ✓
- `models/transceiver.py`: `DeepSC` constructor ✓

Fixes applied during review:
1. Fixed `protocol` dict construction (was using broken `getattr` with `replace`)
2. Removed unused `token_reliability_from_logits` import
3. Added incremental `train_history.json` save (per epoch, not just at end)
4. Added `torch.cuda.empty_cache()` between runs
5. Added `<START>` to token filter in `SeqtoTextHelper`
