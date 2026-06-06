import torch
import torch.nn as nn

from models.transceiver import DeepSC
from models.context_encoder_scpc import PseudoSensingContextEncoder
from models.semantic_protection_scpc import ChannelAwareSemanticProtection
from models.semantic_corrector_scpc import SemanticCorrector

class DeepSC_SCPC(nn.Module):
    def __init__(
        self,
        num_layers: int,
        src_vocab_size: int,
        trg_vocab_size: int,
        src_max_len: int,
        trg_max_len: int,
        d_model: int,
        num_heads: int,
        dff: int,
        dropout: float = 0.1,
        context_dim: int = 32,
        prot_hidden_dim: int = 128,
        corr_layers: int = 2,
        alpha: float = 0.2,
        scale_min: float = 0.5,
        use_protection: bool = True,
        use_corrector: bool = True,
    ) -> None:
        super().__init__()
        self.base = DeepSC(
            num_layers, src_vocab_size, trg_vocab_size, src_max_len, trg_max_len, d_model, num_heads, dff, dropout,
        )
        self.context_encoder = PseudoSensingContextEncoder(context_dim=context_dim)
        
        # LƯU CỜ ĐIỀU KHIỂN:
        self.use_protection = use_protection
        self.use_corrector = use_corrector
        
        # TRUYỀN ALPHA VÀ SCALE_MIN VÀO PROTECTION:
        self.semantic_protection = ChannelAwareSemanticProtection(
            d_model=d_model,
            context_dim=context_dim,
            hidden_dim=prot_hidden_dim,
            alpha=alpha,
            scale_min=scale_min,
        )
        self.semantic_corrector = SemanticCorrector(
            vocab_size=trg_vocab_size,
            context_dim=context_dim,
            d_model=d_model,
            num_layers=corr_layers,
            num_heads=max(1, num_heads // 2),
            ff_dim=dff,
            dropout=dropout,
        )
        self.src_max_len = src_max_len
        self.trg_max_len = trg_max_len
        self.d_model = d_model
        self.trg_vocab_size = trg_vocab_size

    @property
    def encoder(self): return self.base.encoder
    @property
    def channel_encoder(self): return self.base.channel_encoder
    @property
    def channel_decoder(self): return self.base.channel_decoder
    @property
    def decoder(self): return self.base.decoder
    @property
    def dense(self): return self.base.dense

    def build_context(self, snr_db, channel: str, batch_size: int, device, n_var=None, use_rich_context=False):
        if use_rich_context and n_var is not None:
            los_val = 1.0 if channel == "AWGN" else 0.0
            extra_context = {
                "n_var": torch.tensor([n_var] * batch_size, dtype=torch.float32, device=device),
                "noise_std": torch.tensor([n_var] * batch_size, dtype=torch.float32, device=device),
                "los_proxy": torch.tensor([los_val] * batch_size, dtype=torch.float32, device=device),
                "channel_type": channel
            }
        else:
            extra_context = {}
        return self.context_encoder(snr_db, channel, batch_size, device, extra_context=extra_context)

    def apply_protection(self, enc_output, context_vec, token_mask):
        if not self.use_protection:
            aux = {
                "importance_logits": None,
                "importance_weights": torch.zeros(enc_output.size(0), enc_output.size(1), device=enc_output.device),
                "raw_gate": torch.ones(enc_output.size(0), enc_output.size(1), device=enc_output.device),
                "scale": torch.ones(enc_output.size(0), enc_output.size(1), device=enc_output.device),
                "mean_scale": torch.ones(enc_output.size(0), device=enc_output.device),
            }
            return enc_output, aux
        return self.semantic_protection(enc_output, context_vec, token_mask=token_mask)

    def encode_with_protection(self, src, src_mask, context_dict, pad_idx: int = None):
        enc_output = self.base.encoder(src, src_mask)
        if pad_idx is None:
            raise ValueError("encode_with_protection requires pad_idx.")
        token_mask = (src == pad_idx)
        protected_states, aux = self.apply_protection(
            enc_output,
            context_dict["context_vec"],
            token_mask=token_mask,
        )
        channel_enc_output = self.base.channel_encoder(protected_states)
        return enc_output, protected_states, channel_enc_output, aux

    def decode_logits(self, trg_inp, memory, look_ahead_mask, src_mask):
        dec_output = self.base.decoder(trg_inp, memory, look_ahead_mask, src_mask)
        return self.base.dense(dec_output)
        
    def apply_corrector(self, base_logits, context_vec, token_reliability=None, padding_mask=None):
        if not self.use_corrector:
            return base_logits
        return self.semantic_corrector(
            base_logits, context_vec, token_reliability=token_reliability, padding_mask=padding_mask
        )