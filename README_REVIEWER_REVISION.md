# SCPC-DeepSC Reviewer Revision v2

This repository retains the legacy implementation and adds a separate reviewer-revision pipeline. New experiments must use:

- `reviewer_revision/`
- `scripts/reviewer_revision/`
- `run_reviewer_revision_main.sh`
- `run_reviewer_revision_diagnostics.sh`

## Main corrections

1. **Causal CSI model.** Receiver CSI is estimated from pilots. Transmitter CSI is delayed and quantized feedback. Receiver-only confidence is not exposed to the transmitter.
2. **Fixed communication budget.** Every sentence is normalized to the same average complex-symbol power after the channel encoder. The number of channel uses is unchanged across methods.
3. **Matched controls.** The protocol includes baseline, Tx-only, Rx-only, no-context parameter-matched, full SCPC, zero-context, and shuffled-context evaluations.
4. **Independent validation.** A deterministic validation subset is drawn from `train_data.pkl`. `test_data.pkl` is used only after model and hyperparameter selection.
5. **Calibrated correction.** Temperature scaling is fitted on validation data. Evaluation exports activation, correction-success, correction-harm, confidence ECE, and delta statistics.
6. **Mechanism and overhead.** Scripts export protection-score sensitivity, parameter count, profiler FLOPs, latency, power, CSI error, and semantic metrics.

## Fast check

```bash
python scripts/reviewer_revision/smoke_test.py
```

## Main protocol

```bash
./run_reviewer_revision_main.sh /path/to/data runs/reviewer_revision 80
```

The data directory must contain:

```text
/path/to/data/europarl/train_data.pkl
/path/to/data/europarl/test_data.pkl
/path/to/data/europarl/vocab.json
```

## Diagnostics for one full Rayleigh checkpoint

```bash
./run_reviewer_revision_diagnostics.sh \
  /path/to/data \
  runs/reviewer_revision/scpc_full_Rayleigh_seed42/best_model.pt \
  runs/reviewer_revision/diagnostics_seed42
```

## Important scope statement

The revision implements a SISO block-fading link. It does not claim MIMO, multi-user operation, or real-time CSI feedback. Those extensions require a separate system model and should not be asserted from this code.
