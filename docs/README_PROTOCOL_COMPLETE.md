# DeepSC + SCPC Complete Protocol Package

This package extends the previous SCPC patch with an **upstream baseline wrapper**, a **comparison pipeline**, and a **single full-protocol runner**.

## What is new
- `scripts/train_baseline_upstream.py`:
  wrapper around the original DeepSC `main.py`.
- `scripts/evaluate_baseline_upstream.py`:
  evaluates the original DeepSC baseline and exports `eval.json`.
- `scripts/compare_protocol_scpc.py`:
  merges baseline / SCPC-no-corr / SCPC-full into a single comparison JSON.
- `scripts/json_to_latex_compare_scpc.py`:
  exports a conference-ready LaTeX table from the comparison JSON.
- `scripts/run_full_protocol_scpc.py`:
  runs baseline + SCPC + comparison end to end.

## Suggested branch strategy
1. Keep the original DeepSC baseline on a stable branch.
2. Create a new branch for SCPC experiments.
3. Copy the patch files into the upstream repo.
4. Run one-channel smoke test before the full protocol.

## Notes
- The upstream repo hard-codes some dataset assumptions. Check `main.py`, `dataset.py`, and vocabulary paths.
- `evaluate_baseline_upstream.py` uses a lightweight token-F1 proxy for `bertscore_f1` unless you integrate a true BERTScore package.
- Run protocol order:
  1. baseline
  2. SCPC without corrector
  3. SCPC full
  4. comparison JSON
  5. LaTeX table export

## Example full protocol
```bash
python scripts/run_full_protocol_scpc.py \
  --repo-root /path/to/DeepSC \
  --data-root /import/antennas/Datasets/hx301/ \
  --out-root runs_scpc_protocol \
  --channels AWGN Rayleigh Rician \
  --train-snr-list 0 5 10 15 20 \
  --eval-snr-list 0 5 10 15 20
```
