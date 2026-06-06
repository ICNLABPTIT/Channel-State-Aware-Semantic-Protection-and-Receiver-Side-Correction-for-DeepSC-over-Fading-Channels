
# Notes when merging the SCPC patch into the original DeepSC repo

## 1) Keep the upstream repo untouched on a stable branch
Recommended workflow:
- `main` or `paper-deepsc-v1`: preserve the original reproducible baseline.
- `feature/scpc-context-correction`: apply only the SCPC patch here.

This avoids mixing baseline DeepSC and the new SCPC direction.

## 2) Copy path-sensitive files carefully
Copy these files into the upstream repo:
- `models/context_encoder_scpc.py`
- `models/semantic_protection_scpc.py`
- `models/semantic_corrector_scpc.py`
- `models/deepsc_scpc_wrapper.py`
- `utils_scpc.py`
- `scripts/train_scpc.py`
- `scripts/evaluate_scpc.py`
- `scripts/evaluate_scpc_extended.py`
- `scripts/run_ablation_scpc.py`
- `scripts/json_to_latex_scpc.py`

Do **not** overwrite upstream files unless you intentionally want to modify the original baseline.

## 3) Upstream repo assumptions to check first
The original DeepSC repo hard-codes some assumptions in:
- `main.py`
- `dataset.py`
- `performance.py`
- `utils.py`

Before running SCPC, verify:
1. dataset root exists and matches your machine,
2. vocab file path is valid,
3. `token_to_idx[""]` really corresponds to the intended pad/start/end tokens in your local copy.

The current SCPC starter inherits these conventions from the upstream implementation.
If your local fork changed token semantics, update:
- `train_scpc.py`
- `evaluate_scpc.py`
- `evaluate_scpc_extended.py`

## 4) Minimal merge procedure
Inside the upstream repo root:
```bash
mkdir -p models scripts
cp /path/to/deepsc_scpc_patch_v2/models/*.py models/
cp /path/to/deepsc_scpc_patch_v2/utils_scpc.py .
cp /path/to/deepsc_scpc_patch_v2/scripts/*.py scripts/
```

Then create a branch-local commit:
```bash
git checkout -b feature/scpc-context-correction
git add models/*.py utils_scpc.py scripts/*.py
git commit -m "Add SCPC modules, evaluation, and ablation scripts"
```

## 5) What must stay comparable with the original DeepSC baseline
To make the paper defensible, keep the following identical across baseline and SCPC unless the experiment explicitly studies them:
- dataset split,
- vocabulary,
- maximum sequence length,
- channel type and SNR sweep,
- optimizer family,
- batch size,
- number of training epochs,
- decoding policy at inference.

If one of these changes, mark it as an ablation, not as a direct baseline comparison.

## 6) What the SCPC patch changes conceptually
The patch adds three components around the original DeepSC backbone:
1. `PseudoSensingContextEncoder` builds a channel/context vector,
2. `ChannelAwareSemanticProtection` computes token-wise protection weights,
3. `SemanticCorrector` refines receiver-side token logits.

The upstream semantic encoder/decoder is preserved.
This is important for clean attribution of gains.

## 7) Common integration mistakes
### Mistake A: wrong token ids
The starter patch uses the same blank token convention as the upstream repo.
If your local dataset encodes PAD/BOS/EOS differently, decoding metrics will look wrong even when training is stable.

### Mistake B: evaluating baseline with SCPC wrapper
Do not evaluate the original baseline through the SCPC wrapper unless you explicitly disable both protection and correction and document that choice.

### Mistake C: adding BERTScore too early
`evaluate_scpc_extended.py` can optionally compute BERTScore if the package is installed.
Use simple metrics first to debug the pipeline.
Only add BERTScore after the model runs stably.

### Mistake D: changing too many things at once
Run in this order:
1. baseline DeepSC,
2. SCPC without corrector,
3. SCPC with corrector,
4. richer context,
5. sensing-assisted context.

## 8) Recommended experiment folders
Use a structure like:
```text
runs_scpc/
  protocol.json
  baseline_AWGN/
  baseline_Rayleigh/
  scpc_nocorr_AWGN/
  scpc_nocorr_Rayleigh/
  scpc_full_AWGN/
  scpc_full_Rayleigh/
```

Store in each directory:
- `run_config.json`
- `train.log`
- `checkpoint_last.pth`
- `best_model.pth`
- `eval.json`
- `eval.log`

## 9) How to interpret early results
- If SCPC helps only in AWGN: context is too weak or too redundant.
- If correction helps but protection does not: semantic importance or protection scaling is not calibrated.
- If protection helps but correction hurts: corrector is too deep or `lambda_corr` is too large.
- If everything is unstable: first verify token ids and decoding path.

## 10) What to add in the next patch if the first run is promising
- sentence similarity / BERTScore as primary metrics,
- semantic outage probability,
- entity-level or keyword-level protection priors,
- real sensing-derived context replacing pseudo-sensing proxies.
