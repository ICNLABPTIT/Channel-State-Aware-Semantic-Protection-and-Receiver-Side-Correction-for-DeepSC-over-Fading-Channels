# DeepSC + Sensing-Assisted Channel-Aware Semantic Protection + Correction (SCPC)

This package is a **repo-aligned patch starter** for the PyTorch DeepSC repository:

- upstream repo: `13274086/DeepSC`
- core files reused: `models/transceiver.py`, `dataset.py`, `utils.py`
- new direction: **DeepSC + channel-aware semantic protection + receiver-side semantic correction**

## 1. Files in this package

### New model modules
- `models/context_encoder_scpc.py`
- `models/semantic_protection_scpc.py`
- `models/semantic_corrector_scpc.py`
- `models/deepsc_scpc_wrapper.py`

### New utility / training / evaluation scripts
- `utils_scpc.py`
- `scripts/train_scpc.py`
- `scripts/evaluate_scpc.py`

## 2. Minimal integration steps

Copy the new files into the DeepSC repo:

```bash
cp models/*.py /path/to/DeepSC/models/
cp utils_scpc.py /path/to/DeepSC/
cp scripts/train_scpc.py /path/to/DeepSC/
cp scripts/evaluate_scpc.py /path/to/DeepSC/
```

## 3. Suggested first experiment

### Training
```bash
python train_scpc.py \
  --channel Rayleigh \
  --checkpoint-path checkpoints/deepsc-scpc-Rayleigh \
  --train-snr-list 0 5 10 15 20 \
  --eval-snr-list 0 5 10 15 20 \
  --lambda-corr 0.5 \
  --lambda-prot 0.05
```

### Evaluation
```bash
python evaluate_scpc.py \
  --checkpoint-path checkpoints/deepsc-scpc-Rayleigh/best_model.pth \
  --channel Rayleigh \
  --snr-list 0 5 10 15 20 \
  --save-json scpc_eval_rayleigh.json
```

## 4. Checkpoints for the PhD student

### Phase A: compile and load
- `train_scpc.py` runs without import errors.
- `run_config.json` is saved.
- `best_model.pth` is created.

### Phase B: protection is active
- `prot_loss` is non-zero.
- `corr_loss` is non-zero.
- training log shows stable decrease in `total_loss`.

### Phase C: correction is useful
- compare `base_loss` vs `corr_loss` on validation.
- if `corr_loss` is always worse, reduce `lambda_corr` or simplify corrector.

### Phase D: channel-aware effect
- run AWGN, Rayleigh, and Rician.
- check whether the gain over baseline is larger in Rayleigh/Rician than in AWGN.
- if the gain is visible only in AWGN, the context vector is too weak.

## 5. Important notes

1. This patch is intentionally **minimally invasive**.
   It does **not** rewrite the original `DeepSC` backbone.

2. The current context encoder is **pseudo-sensing**.
   It uses channel metadata and low-cost proxies.
   When a real ISAC sensing front-end becomes available, replace only the context encoder.

3. The evaluation script uses simple text metrics (`bleu1`, `exact_match`, `token_accuracy`) to keep the patch lightweight.
   If the lab already has BERTScore / sentence similarity tooling, add them in a separate evaluation stage.

4. This package is a **starter patch**, not a claim of final performance.
   The expected workflow is:
   - reproduce baseline,
   - run SCPC,
   - check whether protection and correction both contribute,
   - then refine context inputs and corrector depth.
