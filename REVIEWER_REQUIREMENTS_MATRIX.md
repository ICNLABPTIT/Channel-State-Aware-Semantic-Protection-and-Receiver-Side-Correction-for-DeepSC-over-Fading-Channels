# Reviewer requirements mapped to code

| Reviewer issue | Code response | Main output |
|---|---|---|
| Instantaneous/causal CSI unclear | Pilot-based receiver estimate; delayed/quantized transmitter feedback; separate Tx/Rx contexts | `mean_csi_nmse`, `mean_feedback_mse`, raw CSI config |
| Transmit power fairness | Exact per-sentence normalization after channel encoder | `mean_tx_power`, `std_tx_power` |
| Communication-resource fairness | Data uses, pilot uses, and feedback bits reported separately | `data_channel_uses`, `pilot_channel_uses`, `feedback_bits_total` |
| Low-SNR Rayleigh degradation unexplained | Seed-wise 5 dB diagnostic table and context/CSI controls | `rayleigh_5db_diagnostics.csv` |
| Complexity missing | Parameter, profiler FLOPs, latency P50/P95 | `complexity.json`, `complexity_comparison.csv` |
| Hyperparameter sweep undocumented | Validation-only staged Tx/Rx sweep | `sweep_tx.csv`, `sweep_rx.csv` |
| Confidence threshold behavior unclear | Temperature calibration and gate diagnostics | `calibration.json`, activation/success/harm/ECE |
| Semantic metrics missing | BERTScore-F1, semantic outage, critical-token recall | `evaluation.json` |
| Channel-awareness not isolated | no-context and shuffled-context controls | control evaluation directories |
| Statistical evidence missing | Multi-seed aggregation and paired bootstrap CI | `multi_seed_summary.csv`, `paired_comparison.csv` |
| Semantic importance undefined | Renamed to learned token-protection score; masking-sensitivity analysis | `protection_score_summary.json` |
| Validation/test leakage | Deterministic validation subset from train; test loaded only by final evaluation | `split_manifest.json` |
| External recent baselines | Not fabricated; requires official implementation or documented reimplementation | See `LIMITATIONS_REMAINING.md` |
