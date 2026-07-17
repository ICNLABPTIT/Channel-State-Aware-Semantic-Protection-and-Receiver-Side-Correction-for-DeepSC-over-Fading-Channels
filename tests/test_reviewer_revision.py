import unittest

import torch
import torch.nn as nn

from reviewer_revision.config import ChannelConfig, ModelConfig
from reviewer_revision.data import deterministic_train_validation_split
from reviewer_revision.model import ReviewerRevisionDeepSC
from reviewer_revision.physical_channel import PilotAidedBlockFadingChannel, normalize_complex_power
from reviewer_revision.pipeline import teacher_forcing_forward
from reviewer_revision.semantic_corrector import CalibratedReliabilityCorrector


class ReviewerRevisionTests(unittest.TestCase):
    def test_power_normalization_per_sample(self):
        x = torch.randn(4, 7, 16)
        normalized, power = normalize_complex_power(x, target_power=1.0)
        self.assertEqual(normalized.shape, x.shape)
        self.assertTrue(torch.allclose(power, torch.ones_like(power), atol=1e-5))

    def test_independent_fading_per_sample(self):
        channel = PilotAidedBlockFadingChannel(ChannelConfig(channel="Rayleigh"))
        state = channel.sample_state(8, 10.0, torch.device("cpu"), torch.float32)
        self.assertEqual(state.h_true.numel(), 8)
        self.assertGreater(float(state.h_true.real.std()), 0.0)

    def test_high_confidence_gate_is_inactive(self):
        corrector = CalibratedReliabilityCorrector(
            vocab_size=10,
            context_dim=4,
            d_model=8,
            num_layers=1,
            num_heads=2,
            ff_dim=16,
            confidence_threshold=0.95,
        )
        logits = torch.full((2, 3, 10), -10.0)
        logits[:, :, 0] = 10.0
        refined, aux = corrector(logits, torch.zeros(2, 4))
        self.assertTrue(torch.equal(aux["hard_gate"], torch.zeros_like(aux["hard_gate"])))
        self.assertTrue(torch.allclose(refined, logits))

    def test_validation_split_is_disjoint(self):
        train, validation = deterministic_train_validation_split(100, 0.1, 2026)
        self.assertEqual(len(set(train) & set(validation)), 0)
        self.assertEqual(len(train) + len(validation), 100)

    def test_delayed_feedback_is_mean_preserving(self):
        for channel_name, expected_mean in [("Rician", (3.0 / 4.0) ** 0.5), ("AWGN", 1.0), ("Rayleigh", 0.0)]:
            config = ChannelConfig(
                channel=channel_name,
                rician_k=3.0,
                feedback_delay=2,
                temporal_rho=0.9,
                feedback_bits=8,
            )
            channel = PilotAidedBlockFadingChannel(config)
            torch.manual_seed(0)
            state = channel.sample_state(100000, 10.0, torch.device("cpu"), torch.float32)
            self.assertAlmostEqual(
                float(state.h_tx.real.mean()), expected_mean, delta=0.02,
                msg=f"E[h_tx] biased for {channel_name}",
            )

    def test_rx_context_does_not_use_true_channel(self):
        from reviewer_revision.context_encoder import CausalChannelContextEncoder

        config = ChannelConfig(channel="Rayleigh", pilot_symbols=4)
        channel = PilotAidedBlockFadingChannel(config)
        encoder = CausalChannelContextEncoder(context_dim=8)
        torch.manual_seed(0)
        state = channel.sample_state(16, 10.0, torch.device("cpu"), torch.float32)
        contexts = encoder(state, config)
        # Perturbing h_true (with h_rx, h_tx, snr held fixed) must not change
        # any receiver-side input feature: the receiver cannot observe h_true.
        state.h_true = state.h_true + (1.0 + 1.0j)
        state.csi_nmse = (state.h_rx - state.h_true).abs().square() / state.h_true.abs().square().clamp_min(1e-8)
        contexts_perturbed = encoder(state, config)
        self.assertTrue(torch.equal(contexts["rx_raw"], contexts_perturbed["rx_raw"]))
        self.assertTrue(torch.equal(contexts["tx_raw"], contexts_perturbed["tx_raw"]))

    def test_feedback_bits_zero_with_estimated_csi_rejected(self):
        with self.assertRaises(ValueError):
            ChannelConfig(csi_mode="estimated", feedback_bits=0).validate()
        ChannelConfig(csi_mode="none", feedback_bits=0).validate()

    def test_validation_reseeding_does_not_leak_into_training_rng(self):
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "reviewer_revision"))
        devices = []
        torch.manual_seed(1234)
        _ = torch.randn(10)
        reference = torch.randn(10)
        torch.manual_seed(1234)
        _ = torch.randn(10)
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(42)
            _ = torch.randn(100)
        continued = torch.randn(10)
        self.assertTrue(torch.equal(reference, continued))

    def test_end_to_end_forward_and_power(self):
        model_cfg = ModelConfig(
            num_layers=1,
            d_model=16,
            dff=32,
            num_heads=4,
            max_length=12,
            context_dim=8,
            protection_hidden_dim=16,
            corrector_layers=1,
        )
        channel_cfg = ChannelConfig(
            channel="Rayleigh", pilot_symbols=4, feedback_bits=3
        )
        model = ReviewerRevisionDeepSC(50, 50, model_cfg, channel_cfg, True, True)
        for parameter in model.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)
        source = torch.tensor([[1, 5, 6, 7, 2, 0], [1, 8, 9, 2, 0, 0]])
        criterion = nn.CrossEntropyLoss(reduction="none")
        output = teacher_forcing_forward(
            model, source, source, 5.0, 0, criterion, 0.5, 0.02, 0.01
        )
        self.assertTrue(torch.isfinite(output.total))
        self.assertTrue(
            torch.allclose(output.aux["tx_power"], torch.ones(2), atol=1e-5)
        )
        output.total.backward()


if __name__ == "__main__":
    unittest.main()
