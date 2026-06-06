import torch
import torch.nn as nn

def token_reliability_from_logits(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    conf, _ = probs.max(dim=-1, keepdim=True)
    return 1.0 - conf

class SemanticCorrector(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_dim: int,
        d_model: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        ff_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(vocab_size, d_model)
        self.ctx_proj = nn.Linear(context_dim, d_model)
        self.rel_proj = nn.Linear(1, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Mạng sinh ra lượng can thiệp Delta
        self.out_proj = nn.Linear(d_model, vocab_size)
        
        # Mạng sinh ra hệ số Gate (0 -> 1) để tự học cách "im lặng"
        self.gate_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )
        
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        logits: torch.Tensor,
        context_vec: torch.Tensor,
        token_reliability: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.in_proj(logits) + self.ctx_proj(context_vec).unsqueeze(1)
        if token_reliability is not None:
            x = x + self.rel_proj(token_reliability)
        
        x = self.norm(x)
        x_enc = self.encoder(x, src_key_padding_mask=padding_mask)
        
        # 1. Corrector đề xuất lượng Delta
        delta = self.out_proj(x_enc)
        
        # 2. Corrector tự đánh giá mức độ chắc chắn của bản thân (Learnable Gate)
        gate = self.gate_proj(x_enc)  # Shape: [B, T, 1]
        
        # 3. Hard Mask: KHÓA MÕM tuyệt đối nếu Base Model đã tự tin >= 95%
        probs = torch.softmax(logits, dim=-1)
        conf, _ = probs.max(dim=-1, keepdim=True)
        hard_mask = (conf < 0.95).float()  # 1 nếu ko tự tin, 0 nếu tự tin
        
        # 4. Áp dụng song kiếm hợp bích: Delta chỉ được cộng khi cả Gate và Hard_Mask đều cho phép
        final_delta = delta * gate * hard_mask
        
        return logits + final_delta