# Reviewer-revision change log

## Fixed (code audit, 2026-07-16)

- Receiver context causality: `rx_raw` previously included the true-channel CSI NMSE (`|h_rx - h_true|^2 / |h_true|^2`), which the receiver cannot observe. Replaced with the receiver-computable a-priori pilot estimation-error NMSE (`target_power / (snr_linear * N_p * |h_rx|^2)`). True NMSE remains a diagnostic output only.
- Delayed feedback aging: the Gauss-Markov innovation was drawn from the full fading distribution (including the Rician LOS mean), biasing `E[h_tx]` under Rician (measured 1.209 vs correct 0.866) and AWGN. Aging now applies to the diffuse component only, preserving the fading mean.
- Training RNG isolation: per-batch reseeding inside `validation_loss` left the global RNG in an identical state after every epoch, so every training epoch replayed the same channel fading/noise sequence. Validation reseeding is now wrapped in `torch.random.fork_rng`.
- Aggregation contamination: `aggregate_results.py` averaged channel-override diagnostic evaluations (pilot/feedback/CSI sweeps) into the main multi-seed summary and paired comparison when they shared an input root. Records whose evaluation-time channel config differs from the training config are now skipped and counted in the manifest.
- Sweep CSV duplication: re-running `run_hyperparameter_sweep.py` with `--resume` appended duplicate rows for completed candidates. The summary CSV is now rebuilt from per-candidate `sweep_candidate.json` files.
- `feedback_bits=0` with `csi_mode='estimated'` silently zeroed the transmitter CSI (indistinguishable from `csi_mode='none'` but with wrong resource accounting). This combination is now rejected by `ChannelConfig.validate()`.

## Added

- Pilot-aided SISO AWGN/Rayleigh/Rician channel with per-sentence fading.
- Perfect, estimated, delayed, and quantized CSI controls.
- Separate transmitter and receiver context encoders.
- Exact per-sentence complex-symbol power normalization.
- Learned token-protection score terminology and sensitivity diagnostic.
- Temperature-calibrated receiver confidence gate.
- Correction activation, success, and harm diagnostics.
- Deterministic train/validation split manifest.
- Parameter-matched no-context and shuffled-context controls.
- BERTScore-F1, semantic outage, and critical-token recall.
- Parameter, FLOP, latency, CSI-error, power, and channel-use reporting.
- Multi-seed aggregation and paired bootstrap confidence intervals.

## Removed from the revised protocol

- Validation on `test_data.pkl`.
- Perfect inversion of the true Rayleigh/Rician coefficient.
- Batch-wide single fading coefficient.
- Receiver confidence as a transmitter-side input.
- Loss weighting by learned protection scale.

## Retained for reproducibility

Legacy files and scripts remain unchanged outside the reviewer-revision directories. They must not be mixed with the new protocol when reporting revised results.
