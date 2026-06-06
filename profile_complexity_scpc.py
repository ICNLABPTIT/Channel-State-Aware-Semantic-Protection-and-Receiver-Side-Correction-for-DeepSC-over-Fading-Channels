import torch
import time
import json
import platform
import sys
from torch.utils.data import DataLoader

from dataset import EurDataset, collate_data
from models.deepsc_scpc_wrapper import DeepSC_SCPC
from utils import SNR_to_noise

# --- CẤU HÌNH MÔI TRƯỜNG & THÔNG SỐ ĐO ---
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
batch_size = 128
num_runs = 100
warmup_runs = 10

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def measure_latency_per_sentence(func, batch_size, *inputs, **kwargs):
    """Đo thời gian và quy đổi ra mili-giây TRÊN MỖI CÂU (ms per sentence)"""
    with torch.inference_mode():
        # Warmup
        for _ in range(warmup_runs):
            _ = func(*inputs, **kwargs)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        
        for _ in range(num_runs):
            _ = func(*inputs, **kwargs)
            
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.perf_counter()
        
    # Thời gian cho 1 lượt gọi func (1 batch)
    time_per_batch_ms = ((end_time - start_time) / num_runs) * 1000
    # Chia cho batch_size để ra thời gian cho MỖI CÂU
    return time_per_batch_ms / batch_size

def main():
    print("\n" + "="*70)
    print("PROFILING COMPLEXITY & LATENCY FOR SCPC-DeepSC")
    print("="*70)
    
    print("[ENVIRONMENT]")
    print(f"OS: {platform.system()} {platform.release()}")
    print(f"Python: {sys.version.split(' ')[0]}")
    print(f"PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"CUDA: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("-" * 70)

    # 1. Khởi tạo Vocab & Dataloader
    vocab = json.load(open('data/europarl/vocab.json', 'rb'))
    num_vocab = len(vocab['token_to_idx'])
    pad_idx = vocab['token_to_idx'].get('<PAD>', 0)
    
    dataset = EurDataset('test')
    dataloader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_data, drop_last=True)
    real_batch = next(iter(dataloader)).to(device)
    
    test_snr = 10.0
    dummy_noise_std = SNR_to_noise(test_snr)

    # 2. Khởi tạo Mô hình
    model_base = DeepSC_SCPC(
        4, num_vocab, num_vocab, num_vocab, num_vocab, 128, 8, 512, 0.1,
        use_protection=False, use_corrector=False
    ).to(device)
    model_base.eval()

    model_full = DeepSC_SCPC(
        4, num_vocab, num_vocab, num_vocab, num_vocab, 128, 8, 512, 0.1,
        context_dim=32, prot_hidden_dim=128, corr_layers=2, alpha=0.3, scale_min=0.5,
        use_protection=True, use_corrector=True
    ).to(device)
    model_full.eval()

    # =========================================================================
    # ĐẾM SỐ LƯỢNG THAM SỐ (PARAMETER COMPLEXITY)
    # =========================================================================
    base_params = count_params(model_base.base)
    ctx_params = count_params(model_full.context_encoder)
    tx_params = count_params(model_full.semantic_protection)
    rx_params = count_params(model_full.semantic_corrector)
    full_params = count_params(model_full)
    added_total = ctx_params + tx_params + rx_params
    overhead_ratio = (added_total / base_params) * 100

    print("\n[PARAMETER COMPLEXITY]")
    print(f"Baseline DeepSC backbone: {base_params:,}")
    print(f"Context encoder: {ctx_params:,}")
    print(f"Tx protection stage: {tx_params:,}")
    print(f"Rx semantic corrector: {rx_params:,}")
    print(f"Full SCPC-DeepSC: {full_params:,}")
    print(f"Added total: {added_total:,}")
    print(f"Overhead ratio: {overhead_ratio:.2f}%")

    # =========================================================================
    # TRÍCH XUẤT INPUT CHUẨN ĐỂ ĐO LATENCY
    # =========================================================================
    with torch.no_grad():
        context_dict = model_full.build_context(
            snr_db=test_snr, channel="Rayleigh", batch_size=batch_size, device=device, n_var=dummy_noise_std
        )
        context_vec = context_dict["context_vec"]
        
        enc_out = model_full.base.encoder(real_batch, None)
        token_mask = (real_batch == pad_idx)
        
        dec_out = model_full.base.decoder(real_batch, enc_out, None, None)
        logits_base = model_full.base.dense(dec_out)

    # Các hàm Wrapper để đo chính xác từng khối
    def wrap_ctx():
        return model_full.build_context(test_snr, "Rayleigh", batch_size, device, dummy_noise_std)
        
    def wrap_tx():
        return model_full.apply_protection(enc_out, context_vec, token_mask)
        
    def wrap_rx():
        return model_full.apply_corrector(logits_base, context_vec)
        
    def e2e_base():
        e_out = model_base.base.encoder(real_batch, None)
        c_enc = model_base.base.channel_encoder(e_out)
        c_rx = model_base.base.channel_decoder(c_enc)
        return model_base.decode_logits(real_batch, e_out, None, None)

    def e2e_full():
        ctx = model_full.build_context(test_snr, "Rayleigh", batch_size, device, dummy_noise_std)
        e_out, _, ch_enc, _ = model_full.encode_with_protection(real_batch, None, ctx, pad_idx=pad_idx)
        ch_rx = model_full.base.channel_decoder(ch_enc)
        logits = model_full.decode_logits(real_batch, e_out, None, None)
        return model_full.apply_corrector(logits, ctx["context_vec"])

    # =========================================================================
    # ĐO LATENCY (MS PER SENTENCE)
    # =========================================================================
    lat_ctx = measure_latency_per_sentence(wrap_ctx, batch_size)
    lat_tx = measure_latency_per_sentence(wrap_tx, batch_size)
    lat_rx = measure_latency_per_sentence(wrap_rx, batch_size)
    
    lat_base = measure_latency_per_sentence(e2e_base, batch_size)
    lat_full = measure_latency_per_sentence(e2e_full, batch_size)

    print("\nLatency results (ms per sentence):")
    print(f"Baseline end-to-end: {lat_base:.4f}")
    print(f"Full SCPC end-to-end: {lat_full:.4f}")
    print(f"Total overhead: {lat_full - lat_base:.4f}")
    print(f"Context encoder: {lat_ctx:.4f}")
    print(f"Tx protection stage: {lat_tx:.4f}")
    print(f"Rx corrector stage: {lat_rx:.4f}")
    print("=" * 70)

if __name__ == "__main__":
    main()