import torch
import torch.nn as nn


class TokenImportanceHead(nn.Module):
    """Estimate token-level semantic importance from encoder states."""

    def __init__(self, d_model: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, hidden_states: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        # hidden_states: [B, T, D]
        scores = self.net(hidden_states).squeeze(-1)  # [B, T]
        if padding_mask is not None:
            scores = scores.masked_fill(padding_mask, float("-inf"))
        return scores


class ChannelAwareSemanticProtection(nn.Module):
    """
    Compute token-wise protection weights from semantic importance and context.

    The design keeps the average scale close to one so that the subsequent
    channel encoder and power normalization remain comparable to the original
    DeepSC budget.
    """

    def __init__(
        self,
        d_model: int,
        context_dim: int,
        hidden_dim: int = 128,
        alpha: float = 0.2, # Đã đổi mặc định thành 0.2
        target_mean: float = 1.0,
        scale_min: float = 0.5, # ĐÃ THÊM SCALE_MIN VÀO ĐÂY
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.target_mean = target_mean
        self.scale_min = scale_min # LƯU LẠI SCALE_MIN
        self.importance_head = TokenImportanceHead(d_model, hidden_dim)
        self.fusion = nn.Sequential(
            nn.Linear(d_model + context_dim + 1, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        context_vec: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        # hidden_states: [B, T, D]
        # context_vec: [B, C]
        B, T, _ = hidden_states.shape
        if token_mask is None:
            token_mask = torch.zeros(B, T, dtype=torch.bool, device=hidden_states.device)

        imp_logits = self.importance_head(hidden_states, token_mask)
        imp_weights = torch.softmax(imp_logits.masked_fill(token_mask, -1e9), dim=-1)
        imp_weights = imp_weights.unsqueeze(-1)  # [B, T, 1]

        ctx = context_vec.unsqueeze(1).expand(-1, T, -1)
        fused = torch.cat([hidden_states, ctx, imp_weights], dim=-1)
        raw_gate = torch.sigmoid(self.fusion(fused))  # [B, T, 1]

        valid = (~token_mask).float().unsqueeze(-1)
        raw_gate = raw_gate * valid
        denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_gate = raw_gate.sum(dim=1, keepdim=True) / denom

        # Centered residual scaling around the same average budget.
        scale = self.target_mean + self.alpha * (raw_gate - mean_gate)
        # SỬ DỤNG SÀN BẢO VỆ ĐỘNG TỪ CLASS
        scale = scale.clamp_min(self.scale_min)
        protected = hidden_states * scale

        aux = {
            "importance_logits": imp_logits,
            "importance_weights": imp_weights.squeeze(-1),
            "raw_gate": raw_gate.squeeze(-1),
            "scale": scale.squeeze(-1),
            "mean_scale": scale.sum(dim=1) / denom.squeeze(-1),
        }
        return protected, aux


def protection_regularizer(
    scale: torch.Tensor,
    importance_weights: torch.Tensor,
    token_mask: torch.Tensor | None = None,
    target_mean: float = 1.0,
) -> torch.Tensor:
    """
    Encourage two properties:
      1) budget preservation (average scale near target_mean),
      2) positive association between importance and scale.
    """
    if token_mask is None:
        token_mask = torch.zeros_like(scale, dtype=torch.bool)

    valid = (~token_mask).float()
    denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)

    masked_scale = scale * valid
    mean_scale = masked_scale.sum(dim=1, keepdim=True) / denom
    budget_loss = ((mean_scale - target_mean) ** 2).mean()

    centered_scale = masked_scale - mean_scale
    imp = importance_weights * valid
    imp_mean = imp.sum(dim=1, keepdim=True) / denom
    centered_imp = imp - imp_mean
    align = -(centered_scale * centered_imp).sum(dim=1) / denom.squeeze(-1)
    align_loss = align.mean()

    return budget_loss + 0.1 * align_loss