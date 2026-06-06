
# SCPC Patch v2 for DeepSC

This package completes the first SCPC starter patch with:
- optional BERTScore evaluation,
- ablation runner,
- JSON-to-LaTeX table exporter,
- detailed upstream merge notes.

## Package contents
- `models/`: context encoder, protection, corrector, wrapper
- `utils_scpc.py`: training/eval helper utilities
- `scripts/train_scpc.py`: SCPC training
- `scripts/evaluate_scpc.py`: lightweight evaluation
- `scripts/evaluate_scpc_extended.py`: evaluation with optional BERTScore
- `scripts/run_ablation_scpc.py`: structured ablation protocol
- `scripts/json_to_latex_scpc.py`: convert eval JSON to a LaTeX table
- `NOTES_INTEGRATE_WITH_UPSTREAM.md`: merge notes for the original DeepSC repo

## Suggested workflow
1. Reproduce the original DeepSC baseline on your local fork.
2. Create a new branch for SCPC.
3. Copy the patch files into the upstream repo.
4. Run `train_scpc.py` on one channel first.
5. Run `evaluate_scpc_extended.py` on the best checkpoint.
6. After the pipeline is stable, use `run_ablation_scpc.py`.
7. Export tables using `json_to_latex_scpc.py`.

## Example
Training:
```bash
python scripts/train_scpc.py   --channel Rayleigh   --checkpoint-path runs_scpc/scpc_full_Rayleigh   --train-snr-list 0 5 10 15 20   --eval-snr-list 0 5 10 15 20   --lambda-corr 0.5   --lambda-prot 0.05
```

Extended evaluation:
```bash
python scripts/evaluate_scpc_extended.py   --checkpoint-path runs_scpc/scpc_full_Rayleigh/best_model.pth   --channel Rayleigh   --snr-list 0 5 10 15 20   --save-json runs_scpc/scpc_full_Rayleigh/eval_extended.json
```

Export a LaTeX table:
```bash
python scripts/json_to_latex_scpc.py   --json-map eval_map.json   --metric bertscore_f1   --snrs 0 5 10 15 20   --caption "BERTScore-F1 comparison under Rayleigh fading."   --label tab:rayleigh_bertscore   --out rayleigh_bertscore.tex
```
