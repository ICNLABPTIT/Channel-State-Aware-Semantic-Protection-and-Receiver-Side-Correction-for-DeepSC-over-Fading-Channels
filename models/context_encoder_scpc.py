import torch
import torch.nn as nn


class PseudoSensingContextEncoder(nn.Module):
    """
    Context encoder for the first implementation stage.

    This module does not require a full ISAC waveform or radar front-end.
    Instead, it converts channel metadata and lightweight proxies into a dense
    context vector that can be injected into the semantic protection block and
    the receiver-side semantic corrector.

    Expected raw fields:
        - snr_db: nominal SNR in dB
        - channel: AWGN / Rayleigh / Rician
        - doppler_proxy: optional mobility severity proxy in [0, 1]
        - eq_quality: optional equalizer quality proxy in [0, 1]
        - los_proxy: optional LOS confidence in [0, 1]

    When ISAC-side estimates become available, this module can be replaced by a
    learned sensing encoder without changing the rest of the pipeline.
    """

    CHANNEL_TO_INDEX = {"AWGN": 0, "Rayleigh": 1, "Rician": 2}

    def __init__(
        self,
        context_dim: int = 32,
        hidden_dim: int = 64,
        snr_min_db: float = 0.0,
        snr_max_db: float = 20.0,
    ) -> None:
        super().__init__()
        self.context_dim = context_dim
        self.snr_min_db = snr_min_db
        self.snr_max_db = snr_max_db

        # raw feature layout:
        # [snr_norm, noise_std, los_proxy, doppler_proxy, eq_quality,
        #  onehot_awgn, onehot_rayleigh, onehot_rician]
        self.mlp = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, context_dim),
            nn.LayerNorm(context_dim),
        )

    def _normalize_snr(self, snr_db: torch.Tensor) -> torch.Tensor:
        denom = max(self.snr_max_db - self.snr_min_db, 1e-6)
        snr_norm = (snr_db - self.snr_min_db) / denom
        return torch.clamp(snr_norm, 0.0, 1.0)

    def _default_proxies(self, channel: str, batch_size: int, device: torch.device):
        if channel == "AWGN":
            los_proxy = torch.ones(batch_size, 1, device=device)
            doppler_proxy = torch.zeros(batch_size, 1, device=device)
            eq_quality = torch.ones(batch_size, 1, device=device)
        elif channel == "Rayleigh":
            los_proxy = 0.15 * torch.ones(batch_size, 1, device=device)
            doppler_proxy = 0.50 * torch.ones(batch_size, 1, device=device)
            eq_quality = 0.50 * torch.ones(batch_size, 1, device=device)
        elif channel == "Rician":
            los_proxy = 0.75 * torch.ones(batch_size, 1, device=device)
            doppler_proxy = 0.35 * torch.ones(batch_size, 1, device=device)
            eq_quality = 0.65 * torch.ones(batch_size, 1, device=device)
        else:
            raise ValueError(f"Unsupported channel type: {channel}")
        return los_proxy, doppler_proxy, eq_quality

    def forward(
        self,
        snr_db,
        channel: str,
        batch_size: int,
        device: torch.device,
        extra_context: dict | None = None,
    ) -> dict:
        if not torch.is_tensor(snr_db):
            snr_db = torch.tensor([snr_db], dtype=torch.float32, device=device)
        snr_db = snr_db.to(device=device, dtype=torch.float32).view(-1, 1)
        if snr_db.size(0) == 1:
            snr_db = snr_db.expand(batch_size, 1)
        elif snr_db.size(0) != batch_size:
            raise ValueError("snr_db batch dimension does not match batch_size")

        snr_norm = self._normalize_snr(snr_db)
        noise_std = torch.pow(10.0, -snr_db / 20.0)

        los_proxy, doppler_proxy, eq_quality = self._default_proxies(channel, batch_size, device)
        if extra_context is not None:
            if "los_proxy" in extra_context:
                los_proxy = extra_context["los_proxy"].to(device).view(batch_size, 1)
            if "doppler_proxy" in extra_context:
                doppler_proxy = extra_context["doppler_proxy"].to(device).view(batch_size, 1)
            if "eq_quality" in extra_context:
                eq_quality = extra_context["eq_quality"].to(device).view(batch_size, 1)

        onehot = torch.zeros(batch_size, 3, device=device)
        onehot[:, self.CHANNEL_TO_INDEX[channel]] = 1.0

        raw = torch.cat(
            [snr_norm, noise_std, los_proxy, doppler_proxy, eq_quality, onehot],
            dim=-1,
        )
        context_vec = self.mlp(raw)
        return {
            "context_vec": context_vec,
            "snr_db": snr_db,
            "snr_norm": snr_norm,
            "noise_std_proxy": noise_std,
            "los_proxy": los_proxy,
            "doppler_proxy": doppler_proxy,
            "eq_quality": eq_quality,
            "raw_features": raw,
        }
