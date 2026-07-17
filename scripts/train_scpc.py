import argparse
import json
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import EurDataset, collate_data
from models.deepsc_scpc_wrapper import DeepSC_SCPC
from utils import initNetParams
from utils_scpc import device, mean_eval_loss, sample_train_snr, save_run_config, setup_seed, train_step_scpc

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vocab-file', default='europarl/vocab.json', type=str)
    parser.add_argument('--checkpoint-path', default='checkpoints/deepsc-scpc-Rayleigh', type=str)
    parser.add_argument('--channel', default='Rayleigh', type=str, help='AWGN, Rayleigh, or Rician')
    parser.add_argument('--MAX-LENGTH', dest='max_length', default=30, type=int)
    parser.add_argument('--MIN-LENGTH', dest='min_length', default=4, type=int)
    parser.add_argument('--d-model', default=128, type=int)
    parser.add_argument('--dff', default=512, type=int)
    parser.add_argument('--num-layers', default=4, type=int)
    parser.add_argument('--num-heads', default=8, type=int)
    parser.add_argument('--batch-size', default=128, type=int)
    parser.add_argument('--epochs', default=80, type=int)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--lambda-corr', default=0.5, type=float)
    parser.add_argument('--lambda-prot', default=0.05, type=float)
    parser.add_argument('--context-dim', default=32, type=int)
    parser.add_argument('--corr-layers', default=2, type=int)
    parser.add_argument('--train-snr-list', nargs='+', type=float, default=[0, 5, 10, 15, 20])
    parser.add_argument('--eval-snr-list', nargs='+', type=float, default=[0, 5, 10, 15, 20])
    parser.add_argument('--data-root', default='/mnt/vm_storage/ai/kiennt/scpc-deepsc/data/', type=str)
    parser.add_argument('--alpha', type=float, default=0.2, help='Protection distribution strength')
    parser.add_argument('--scale-min', type=float, default=0.5, help='Scale floor')
    parser.add_argument('--disable-protection', action='store_true', help='Disable Protection')
    parser.add_argument('--disable-corrector', action='store_true', help='Disable Corrector')
    parser.add_argument('--use-rich-context', action='store_true', help='Enable Rich Context')
    return parser.parse_args()

def main():
    args = parse_args()
    setup_seed(args.seed)

    args.vocab_file = os.path.join(args.data_root, args.vocab_file)
    vocab = json.load(open(args.vocab_file, 'rb'))
    token_to_idx = vocab['token_to_idx']
    num_vocab = len(token_to_idx)
    pad_idx = token_to_idx.get('<PAD>', token_to_idx.get('', 0))

    train_eur = EurDataset('train')
    train_loader = DataLoader(train_eur, batch_size=args.batch_size, num_workers=0, pin_memory=True, collate_fn=collate_data)
    val_eur = EurDataset('test')
    val_loader = DataLoader(val_eur, batch_size=args.batch_size, num_workers=0, pin_memory=True, collate_fn=collate_data)

    model = DeepSC_SCPC(
        args.num_layers,
        num_vocab,
        num_vocab,
        num_vocab,
        num_vocab,
        args.d_model,
        args.num_heads,
        args.dff,
        0.1,
        context_dim=args.context_dim,
        corr_layers=args.corr_layers,
        alpha=args.alpha,
        scale_min=args.scale_min,
        use_protection=not args.disable_protection,
        use_corrector=not args.disable_corrector
    ).to(device)
    initNetParams(model)

    criterion = nn.CrossEntropyLoss(reduction='none')
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-8, weight_decay=5e-4)

    save_run_config(args.checkpoint_path, {
        'channel': args.channel,
        'train_snr_list': args.train_snr_list,
        'eval_snr_list': args.eval_snr_list,
        'lambda_corr': args.lambda_corr,
        'lambda_prot': args.lambda_prot,
        'context_dim': args.context_dim,
        'corr_layers': args.corr_layers,
        'seed': args.seed,
        'use_rich_context': args.use_rich_context,
    })

    best_val = float('inf')
    for epoch in range(args.epochs):
        start_t = time.time()
        pbar = tqdm(train_loader)
        total_loss = total_base = total_corr = total_prot = 0.0
        for sents in pbar:
            sents = sents.to(device)
            snr_db, noise_std = sample_train_snr(args.train_snr_list)
            step = train_step_scpc(
                model,
                sents,
                sents,
                n_var=noise_std,
                snr_db=snr_db,
                pad_idx=pad_idx,
                opt=optimizer,
                criterion=criterion,
                channel=args.channel,
                lambda_corr=args.lambda_corr,
                lambda_prot=args.lambda_prot,
                use_rich_context=args.use_rich_context,
            )
            total_loss += step.total_loss
            total_base += step.base_loss
            total_corr += step.corr_loss
            total_prot += step.prot_loss
            pbar.set_description(
                f"Epoch {epoch+1} | loss {step.total_loss:.4f} | base {step.base_loss:.4f} | corr {step.corr_loss:.4f} | prot {step.prot_loss:.4f} | snr {snr_db:.1f}"
            )

        val_loss = mean_eval_loss(
            model=model, 
            data_loader=val_loader, 
            eval_snr_list=args.eval_snr_list, 
            pad_idx=pad_idx, 
            criterion=criterion, 
            channel=args.channel,
            use_rich_context=args.use_rich_context,
            lambda_corr=args.lambda_corr if not args.disable_corrector else 0.0,
            lambda_prot=args.lambda_prot if not args.disable_protection else 0.0
        )
        ckpt_last = os.path.join(args.checkpoint_path, f'checkpoint_last.pth')
        torch.save(model.state_dict(), ckpt_last)
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(args.checkpoint_path, 'best_model.pth'))

        print(
            f"[Epoch {epoch+1:03d}] train={total_loss/len(train_loader):.4f} "
            f"base={total_base/len(train_loader):.4f} corr={total_corr/len(train_loader):.4f} "
            f"prot={total_prot/len(train_loader):.4f} val={val_loss:.4f} best={best_val:.4f} time={time.time()-start_t:.1f}s"
        )

if __name__ == '__main__':
    main()