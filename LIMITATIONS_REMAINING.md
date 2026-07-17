# Items not automatically resolved by this code package

The package resolves the internal methodological issues that can be corrected within the existing DeepSC codebase. The following items still require separate research work before a strong resubmission claim:

1. **External recent baselines.** L-DeepSC, R-DeepSC, and other channel-adaptive text semantic communication methods require their official implementations or a documented reimplementation. This package does not label an approximate substitute as those methods.
2. **Conventional separated transmission.** A source-coding + channel-coding + modulation baseline must be assigned the same forward-link resource budget. Its design depends on the selected text codec, code rate, modulation, and packetization assumptions.
3. **Second dataset or downstream task.** Europarl supports reconstruction and semantic-similarity evaluation but has no native task label. A downstream-task result requires a labeled dataset and a fixed task model.
4. **Real feedback overhead.** The code reports pilot channel uses and feedback bits. It does not convert reverse-link feedback bits into time-frequency resources without an explicit feedback modulation and coding model.
5. **MIMO and multi-user operation.** The current revision is SISO block fading. MIMO, multi-user interference, and beamforming require a different system model.

These points should be written as limitations or completed before claiming broad superiority.
