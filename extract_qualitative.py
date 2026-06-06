import json
import torch
from torch.utils.data import DataLoader
from dataset import EurDataset, collate_data
from models.deepsc_scpc_wrapper import DeepSC_SCPC
from utils import SNR_to_noise, greedy_decode
from utils_scpc import greedy_decode_scpc, device

class SeqtoText:
    def __init__(self, token_to_idx, end_idx):
        self.idx_to_token = {v: k for k, v in token_to_idx.items()}
        self.end_idx = end_idx

    def sequence_to_text(self, sequence):
        words = []
        for idx in sequence:
            if idx == self.end_idx: break
            token = self.idx_to_token.get(idx, '')
            if token not in ['', '<PAD>', '<START>']:
                words.append(token)
        return ' '.join(words)

def main():
    # 1. Load Vocab
    vocab = json.load(open('data/europarl/vocab.json', 'rb'))
    token_to_idx = vocab['token_to_idx']
    pad_idx = token_to_idx.get('<PAD>', 0)
    start_idx = token_to_idx.get('<START>', pad_idx)
    end_idx = token_to_idx.get('<END>', pad_idx)
    stoT = SeqtoText(token_to_idx, end_idx)
    num_vocab = len(token_to_idx)

    # Hàm hỗ trợ khởi tạo mô hình chuẩn xác như trong train_scpc.py
    def create_model(use_prot, use_corr):
        # Truyền đúng thứ tự tham số vị trí giống hệt lúc Train
        return DeepSC_SCPC(
            4,              # num_layers
            num_vocab,      # src_vocab_size
            num_vocab,      # trg_vocab_size
            num_vocab,      # src_pad_idx 
            num_vocab,      # trg_pad_idx
            128,            # d_model
            8,              # num_heads
            512,            # dff
            0.1,            # dropout
            context_dim=32,
            corr_layers=2,
            alpha=0.3,
            scale_min=0.5,
            use_protection=use_prot,
            use_corrector=use_corr
        ).to(device)

    print("Đang tải các mô hình (Baseline, Prot-Only, Corr-Only, Full SCPC)...")

    # 2a. Khởi tạo Baseline (Tắt cả 2)
    model_base = create_model(use_prot=False, use_corr=False)
    model_base.load_state_dict(torch.load('runs/20260401/phase1/baseline_rayleigh/best_model.pth', map_location=device), strict=False)
    model_base.eval()

    # 2b. Khởi tạo Protection-Only (Bật Prot, Tắt Corr)
    model_prot = create_model(use_prot=True, use_corr=False)
    model_prot.load_state_dict(torch.load('runs/final_20260420/prot_only_Rayleigh/best_model.pth', map_location=device), strict=False)
    model_prot.eval()

    # 2c. Khởi tạo Corrector-Only (Tắt Prot, Bật Corr)
    model_corr = create_model(use_prot=False, use_corr=True)
    model_corr.load_state_dict(torch.load('runs/final_20260420/corr_only_Rayleigh/best_model.pth', map_location=device), strict=False)
    model_corr.eval()

    # 2d. Khởi tạo Full SCPC (Bật cả 2)
    model_full = create_model(use_prot=True, use_corr=True)
    model_full.load_state_dict(torch.load('runs/final_20260420/full_scpc_Rayleigh/best_model.pth', map_location=device), strict=False)
    model_full.eval()

    # 3. Load Data
    dataset = EurDataset('test')
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True, collate_fn=collate_data)
    
    # 4. Khảo sát tại Rayleigh 5dB
    print("\n" + "="*70)
    print("KHẢO SÁT KÊNH RAYLEIGH 5dB (SO SÁNH 4 MÔ HÌNH)")
    print("="*70)
    snr = 5.0
    n_var = SNR_to_noise(snr)
    
    with torch.no_grad():
        sents = next(iter(dataloader)).to(device)
        
        # Decode cho cả 4 nhánh
        base_out = greedy_decode(model_base.base, sents, n_var, 30, pad_idx, start_idx, 'Rayleigh')
        prot_out = greedy_decode_scpc(model_prot, sents, n_var, snr, 30, pad_idx, start_idx, 'Rayleigh')
        corr_out = greedy_decode_scpc(model_corr, sents, n_var, snr, 30, pad_idx, start_idx, 'Rayleigh')
        full_out = greedy_decode_scpc(model_full, sents, n_var, snr, 30, pad_idx, start_idx, 'Rayleigh')
        
        # In thử 10 câu để dễ lựa chọn
        for i in range(10):
            ref = stoT.sequence_to_text(sents[i].cpu().tolist())
            base_txt = stoT.sequence_to_text(base_out[i].cpu().tolist())
            prot_txt = stoT.sequence_to_text(prot_out[i].cpu().tolist())
            corr_txt = stoT.sequence_to_text(corr_out[i].cpu().tolist())
            full_txt = stoT.sequence_to_text(full_out[i].cpu().tolist())
            
            print(f"[1. Reference]      : {ref}")
            print(f"[2. Baseline]       : {base_txt}")
            print(f"[3. Prot-Only]      : {prot_txt}")
            print(f"[4. Corr-Only]      : {corr_txt}")
            print(f"[5. Full SCPC]      : {full_txt}")
            print("-" * 70)

if __name__ == '__main__':
    main()