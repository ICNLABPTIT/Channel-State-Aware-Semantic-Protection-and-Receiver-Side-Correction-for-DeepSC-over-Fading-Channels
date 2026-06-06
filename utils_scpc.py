import json
import os
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from utils import Channels, PowerNormalize, SNR_to_noise, create_masks, subsequent_mask
from models.semantic_protection_scpc import protection_regularizer
from models.semantic_corrector_scpc import token_reliability_from_logits

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

@dataclass
class StepOutput:
    total_loss: float
    base_loss: float
    corr_loss: float
    prot_loss: float

def setup_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def _apply_channel(channels: Channels, tx_sig: torch.Tensor, n_var: float, channel: str) -> torch.Tensor:
    if channel == "AWGN":
        return channels.AWGN(tx_sig, n_var)
    if channel == "Rayleigh":
        return channels.Rayleigh(tx_sig, n_var)
    if channel == "Rician":
        return channels.Rician(tx_sig, n_var)
    raise ValueError("Please choose from AWGN, Rayleigh, and Rician")

def train_step_scpc(
    model,
    src,
    trg,
    n_var: float,
    snr_db: float,
    pad_idx: int,
    opt,
    criterion,
    channel: str,
    lambda_corr: float = 0.5,
    lambda_prot: float = 0.05,
    use_rich_context: bool = False,  
) -> StepOutput:
    model.train()
    trg_inp = trg[:, :-1]
    trg_real = trg[:, 1:]
    opt.zero_grad()

    src_mask, look_ahead_mask = create_masks(src, trg_inp, pad_idx)
    token_mask_src = (src == pad_idx)
    token_mask_trg = (trg_inp == pad_idx)

    context = model.build_context(snr_db, channel, src.size(0), src.device, n_var=n_var, use_rich_context=use_rich_context)

    enc_output, protected_states, channel_enc_output, prot_aux = \
        model.encode_with_protection(src, src_mask, context, pad_idx=pad_idx)
    tx_sig = PowerNormalize(channel_enc_output)

    channels = Channels()
    rx_sig = _apply_channel(channels, tx_sig, n_var, channel)
    memory = model.channel_decoder(rx_sig)
    base_logits = model.decode_logits(trg_inp, memory, look_ahead_mask, src_mask)

    ntokens = base_logits.size(-1)
    B, T_dec = trg_real.shape
    
    base_loss_raw = criterion(
        base_logits.contiguous().view(-1, ntokens),
        trg_real.contiguous().view(-1)
    ).view(B, T_dec)
    
    valid_mask = (trg_real != pad_idx).float()
    
    # POWER-AWARE LOSS DECOUPLING
    if getattr(model, 'use_protection', True) and "scale" in prot_aux:
        scale_weights = prot_aux["scale"][:, 1:].detach()
        loss_weights = scale_weights ** 2 
        base_loss = (base_loss_raw * loss_weights * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
    else:
        base_loss = (base_loss_raw * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)

    # ĐƯA QUA CORRECTOR (Cắt đứt Gradient bằng .detach())
    token_rel = token_reliability_from_logits(base_logits.detach())
    refined_logits = model.apply_corrector(
        base_logits.detach(),
        context["context_vec"].detach(),
        token_reliability=token_rel,
        padding_mask=token_mask_trg,
    )
    
    if getattr(model, 'use_corrector', True):
        corr_loss_raw = criterion(
            refined_logits.contiguous().view(-1, ntokens),
            trg_real.contiguous().view(-1)
        ).view(B, T_dec)
        corr_loss = (corr_loss_raw * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
    else:
        corr_loss = torch.zeros((), device=base_logits.device)

    if getattr(model, 'use_protection', True):
        prot_loss = protection_regularizer(
            prot_aux["scale"],
            prot_aux["importance_weights"],
            token_mask=token_mask_src,
            target_mean=1.0,
        )
    else:
        prot_loss = torch.zeros((), device=base_logits.device)

    total_loss = base_loss + lambda_corr * corr_loss + lambda_prot * prot_loss
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

    return StepOutput(
        total_loss=float(total_loss.item()),
        base_loss=float(base_loss.item()),
        corr_loss=float(corr_loss.item()),
        prot_loss=float(prot_loss.item()),
    )

@torch.no_grad()
def val_step_scpc(
    model,
    src,
    trg,
    n_var: float,
    snr_db: float,
    pad_idx: int,
    criterion,
    channel: str,
    lambda_corr: float = 0.5,
    lambda_prot: float = 0.05,
    use_rich_context: bool = False,  
) -> StepOutput:
    model.eval()
    trg_inp = trg[:, :-1]
    trg_real = trg[:, 1:]

    src_mask, look_ahead_mask = create_masks(src, trg_inp, pad_idx)
    token_mask_src = (src == pad_idx)
    token_mask_trg = (trg_inp == pad_idx)

    context = model.build_context(snr_db, channel, src.size(0), src.device, n_var=n_var, use_rich_context=use_rich_context)
    enc_output, protected_states, channel_enc_output, prot_aux = \
        model.encode_with_protection(src, src_mask, context, pad_idx=pad_idx)
    tx_sig = PowerNormalize(channel_enc_output)

    channels = Channels()
    rx_sig = _apply_channel(channels, tx_sig, n_var, channel)
    memory = model.channel_decoder(rx_sig)
    base_logits = model.decode_logits(trg_inp, memory, look_ahead_mask, src_mask)

    ntokens = base_logits.size(-1)
    B, T_dec = trg_real.shape
    
    base_loss_raw = criterion(
        base_logits.contiguous().view(-1, ntokens),
        trg_real.contiguous().view(-1)
    ).view(B, T_dec)
    valid_mask = (trg_real != pad_idx).float()
    base_loss = (base_loss_raw * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)

    token_rel = token_reliability_from_logits(base_logits)
    refined_logits = model.apply_corrector(
        base_logits,
        context["context_vec"],
        token_reliability=token_rel,
        padding_mask=token_mask_trg,
    )
    
    if getattr(model, 'use_corrector', True):
        corr_loss_raw = criterion(
            refined_logits.contiguous().view(-1, ntokens),
            trg_real.contiguous().view(-1)
        ).view(B, T_dec)
        corr_loss = (corr_loss_raw * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
    else:
        corr_loss = torch.zeros((), device=base_logits.device)

    if getattr(model, 'use_protection', True):
        prot_loss = protection_regularizer(
            prot_aux["scale"],
            prot_aux["importance_weights"],
            token_mask=token_mask_src,
            target_mean=1.0,
        )
    else:
        prot_loss = torch.zeros((), device=base_logits.device)

    total_loss = base_loss + lambda_corr * corr_loss + lambda_prot * prot_loss
    return StepOutput(
        total_loss=float(total_loss.item()),
        base_loss=float(base_loss.item()),
        corr_loss=float(corr_loss.item()),
        prot_loss=float(prot_loss.item()),
    )

@torch.no_grad()
def greedy_decode_scpc(
    model,
    src,
    n_var: float,
    snr_db: float,
    max_len: int,
    padding_idx: int,
    start_symbol: int,
    channel: str,
    use_rich_context: bool = False,  
):
    channels = Channels()
    src_mask = (src == padding_idx).unsqueeze(-2).type(torch.FloatTensor).to(src.device)
    token_mask_src = (src == padding_idx)
    
    context = model.build_context(snr_db, channel, src.size(0), src.device, n_var=n_var, use_rich_context=use_rich_context)

    enc_output = model.encoder(src, src_mask)
    protected_states, _ = model.apply_protection(
        enc_output,
        context["context_vec"],
        token_mask=token_mask_src,
    )
    channel_enc_output = model.channel_encoder(protected_states)
    tx_sig = PowerNormalize(channel_enc_output)
    rx_sig = _apply_channel(channels, tx_sig, n_var, channel)
    memory = model.channel_decoder(rx_sig)

    outputs = torch.ones(src.size(0), 1).fill_(start_symbol).type_as(src.data)
    for _ in range(max_len - 1):
        trg_mask = (outputs == padding_idx).unsqueeze(-2).type(torch.FloatTensor)
        look_ahead_mask = subsequent_mask(outputs.size(1)).type(torch.FloatTensor)
        combined_mask = torch.max(trg_mask, look_ahead_mask).to(src.device)

        base_logits = model.decode_logits(outputs, memory, combined_mask, src_mask)
        token_rel = token_reliability_from_logits(base_logits)
        refined_logits = model.apply_corrector(
            base_logits,
            context["context_vec"],
            token_reliability=token_rel,
            padding_mask=(outputs == padding_idx),
        )
        prob = refined_logits[:, -1:, :]
        _, next_word = torch.max(prob, dim=-1)
        outputs = torch.cat([outputs, next_word], dim=1)
    return outputs

def sample_train_snr(train_snr_list: list[float]) -> tuple[float, float]:
    snr_db = random.choice(train_snr_list)
    noise_std = SNR_to_noise(snr_db)
    return float(snr_db), float(noise_std)

@torch.no_grad()
def mean_eval_loss(model, data_loader, eval_snr_list, pad_idx, criterion, channel, use_rich_context=False, lambda_corr=0.5, lambda_prot=0.05):
    all_losses = []
    for snr_db in eval_snr_list:
        n_var = SNR_to_noise(snr_db)
        batch_losses = []
        for sents in data_loader:
            sents = sents.to(device)
            out = val_step_scpc(
                model,
                sents,
                sents,
                n_var=n_var,
                snr_db=snr_db,
                pad_idx=pad_idx,
                criterion=criterion,
                channel=channel,
                lambda_corr=lambda_corr,
                lambda_prot=lambda_prot,
                use_rich_context=use_rich_context, 
            )
            batch_losses.append(out.total_loss)
        all_losses.append(float(np.mean(batch_losses)))
    return float(np.mean(all_losses))

def save_run_config(save_dir: str, cfg: dict[str, Any]) -> None:
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)