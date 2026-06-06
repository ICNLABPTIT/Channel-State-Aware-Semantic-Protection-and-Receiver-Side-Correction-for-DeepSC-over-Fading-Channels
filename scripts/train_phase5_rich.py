import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import EurDataset, collate_data
from models.deepsc_scpc_wrapper import DeepSC_SCPC
from utils_scpc import device, sample_train_snr, setup_seed, train_step_scpc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint-path', default='runs/phase5/scpc_full_rich', type=str)
    parser.add_argument('--channel', default='Rayleigh', type=str)
    parser.add_argument('--epochs', default=80, type=int)
    parser.add_argument('--use-rich-context', action='store_true', help="Bật Pseudo-sensing (Rich Context)")
    args = parser.parse_args()
    
    setup_seed(42)
    # Khởi tạo DataLoader... (Giống file train cũ)
    train_loader = DataLoader(EurDataset('train'), batch_size=128, collate_fn=collate_data)
    
    # Khởi tạo Model
    model = DeepSC_SCPC(4, 256, 256, 256, 256, 128, 8, 512, 0.1, context_dim=32, corr_layers=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss(reduction='none')

    print(f"Bắt đầu Training Phase 5 - Channel: {args.channel} | Rich Context: {args.use_rich_context}")
    
    for epoch in range(args.epochs):
        model.train()
        for sents in train_loader:
            sents = sents.to(device)
            snr_db, noise_std = sample_train_snr([0, 5, 10, 15, 20])
            
            optimizer.zero_grad()
            # TRUYỀN CỜ RICH CONTEXT VÀO FORWARD
            # Tuỳ theo cách cấu trúc train_step_scpc của bạn, hãy đảm bảo mô hình nhận được use_rich_context
            out = model(src=sents, tgt=sents, n_var=noise_std, snr_db=snr_db, channel=args.channel, use_rich_context=args.use_rich_context)
            
            # Tính loss và backward...
            # (Giả định logic tính loss tương tự mã gốc của bạn)
            
            optimizer.step()
            
        print(f"Epoch {epoch+1} hoàn tất.")
        
    os.makedirs(args.checkpoint_path, exist_ok=True)
    torch.save(model.state_dict(), f"{args.checkpoint_path}/best_model.pth")

if __name__ == '__main__':
    main()