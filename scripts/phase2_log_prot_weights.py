import torch
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import os

repo_root = "/mnt/vm_storage/ai/kiennt/scpc-deepsc/data"
sys.path.insert(0, repo_root)

from dataset import EurDataset, collate_data
from torch.utils.data import DataLoader
from models.deepsc_scpc_wrapper import DeepSC_SCPC
from evaluate_scpc import SeqtoText
from utils import SNR_to_noise
from utils_scpc import device

def main():
    ckpt_path = "runs/phase2/scpc_prot_rayleigh/best_model.pth" 
    vocab_path = os.path.join(repo_root, "europarl/vocab.json")
    test_snr = 5.0 
    
    with open(vocab_path, 'rb') as f:
        vocab = json.load(f)
    token_to_idx = vocab['token_to_idx']
    vocab_size = len(token_to_idx)
    pad_idx   = token_to_idx.get('<PAD>', token_to_idx.get('', 0))
    start_idx = token_to_idx.get('<START>', pad_idx)
    end_idx   = token_to_idx.get('<END>', pad_idx)
    stoT = SeqtoText(token_to_idx, end_idx)

    # Khởi tạo lại model đúng với tham số lúc train
    model = DeepSC_SCPC(
        4,          # num_layers
        vocab_size, # src_vocab_size
        vocab_size, # tgt_vocab_size
        vocab_size, # (thêm các tham số vocab tùy theo cấu trúc deepsc)
        vocab_size, 
        128,        # d_model
        8,          # num_heads
        512,        # dff
        0.1,        # dropout
        context_dim=32, 
        corr_layers=2
    ).to(device)
    
    model.load_state_dict(torch.load(ckpt_path, map_location=device), strict=False)
    model.eval()

    test_loader = DataLoader(EurDataset('test'), batch_size=1, shuffle=False, collate_fn=collate_data)
    sents = next(iter(test_loader)).to(device)
    
    tokens_idx = sents.cpu().numpy().tolist()[0]
    words = [stoT.idx_to_token.get(idx, '<UNK>') for idx in tokens_idx if idx not in [pad_idx, start_idx, end_idx]]
    
    with torch.no_grad():
        # Lấy kích thước batch và tên kênh truyền
        batch_size = sents.size(0)
        channel_type = "Rayleigh"
        noise_std = SNR_to_noise(test_snr)
        
        # Gọi thẳng hàm forward của DeepSC_SCPC
        # Lưu ý: Hàm forward thường trả về nhiều thứ (ví dụ: output, prot_weights, decoded_signal, v.v.)
        # Bạn cần in ra (print) kết quả để biết nó trả về những gì, thường trọng số bảo vệ nằm ở phần tử thứ 2 hoặc thứ 3.
        outputs = model(
            src=sents,
            tgt=sents, 
            n_var=noise_std, 
            snr_db=test_snr, 
            channel=channel_type
        )
        
        # In ra outputs để debug (nếu bạn không chắc chắn)
        # print("Output tuple size:", len(outputs))
        
        # Dựa trên cách train_scpc.py nhận giá trị trả về, model(..) thường trả về:
        # out, base_loss, corr_loss, prot_loss (Nếu là lúc train) 
        # Hoặc out, prot_weights (Nếu là lúc test/eval). 
        # Giả định kiến trúc trả về prot_weights ở phần tử thứ 2 trong tuple:
        if isinstance(outputs, tuple) and len(outputs) >= 2:
             prot_weights = outputs[1] 
        else:
             # Nếu model không trả về prot_weights, nó có thể được lưu dưới dạng một biến instance
             prot_weights = model.prot_weights if hasattr(model, 'prot_weights') else None
             
        if prot_weights is None:
             raise ValueError("Không tìm thấy prot_weights! Bạn cần mở file models/deepsc_scpc_wrapper.py để xem hàm forward() trả về trọng số bảo vệ ở biến nào.")
             
        # Cắt trọng số theo độ dài câu
        weights = prot_weights[0, :len(words)].squeeze().cpu().numpy()

    out_dir = Path("runs/phase2")
    log_data = {"snr": test_snr, "sentence": " ".join(words), "tokens": words, "weights": weights.tolist()}
    with open(out_dir / "protection_weights_log.json", "w") as f:
        json.dump(log_data, f, indent=2)

    plt.figure(figsize=(12, 5))
    ax = sns.barplot(x=words, y=weights, palette="viridis")
    plt.title(f"Token-wise Semantic Protection Weights (SNR = {test_snr}dB)", fontsize=14)
    plt.ylabel("Assigned Power / Protection Weight")
    plt.xticks(rotation=45, ha="right")
    for i, v in enumerate(weights):
        ax.text(i, v + 0.01, f"{v:.2f}", ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / "token_weights_plot.png", dpi=300)
    print("exported log and plot!")

if __name__ == "__main__":
    main()