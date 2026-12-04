"""Contrastive (SimCLR / NT-Xent) fine-tuning with optional frequency-consistency regularization.

L_total = L_NT-Xent + lambda_freq * MSE(f(x1), f(filter(x1)))
--filter none (or --lambda_freq 0) gives the unregularized baseline.
"""
import argparse
import os
import random

import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import DataLoader
from tqdm import tqdm

from freqood.data import TwoViewDataset, id_paths
from freqood.filters import fft_filter, make_mask
from freqood.losses import nt_xent_loss
from freqood.models import ContrastiveModel, load_backbone


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['midog', 'phakir'], required=True)
    p.add_argument('--data_root', required=True, help='<OpenMIBOOD>/data')
    p.add_argument('--backbone', choices=['dinov2', 'dinov3'], required=True)
    p.add_argument('--repo_dir', required=True, help='local clone of the DINOv2/DINOv3 repository')
    p.add_argument('--weights', required=True, help='pretrained ViT-B backbone weights (.pth)')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--filter', choices=['none', 'low', 'high'], default='none')
    p.add_argument('--cutoff', type=float, default=0.1)
    p.add_argument('--lambda_freq', type=float, default=0.0)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--temperature', type=float, default=0.1)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def main():
    args = get_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    cudnn.benchmark = True
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.out_dir, exist_ok=True)

    encoder = load_backbone(args.backbone, args.repo_dir, args.weights)
    model = ContrastiveModel(encoder, args.backbone).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)

    transform = T.Compose([
        T.ToPILImage(),
        T.Resize(256),
        T.RandomResizedCrop(224, scale=(0.8, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5))], p=0.1),
        T.ToTensor(),
    ])
    image_dir, imglist = id_paths(args.data_root, args.dataset, 'train')
    loader = DataLoader(TwoViewDataset(image_dir, imglist, transform), batch_size=args.batch_size,
                        shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=True)

    use_freq = args.filter != 'none' and args.lambda_freq > 0
    mask = make_mask(args.filter, args.cutoff, 224, device) if use_freq else None
    print(f'backbone={args.backbone} filter={args.filter} cutoff={args.cutoff} '
          f'lambda={args.lambda_freq} seed={args.seed}')

    history = {'loss': [], 'nt_xent': [], 'freq': []}
    for epoch in tqdm(range(args.epochs)):
        model.train()
        tot = {k: 0.0 for k in history}
        for x1, x2 in loader:
            x1, x2 = x1.to(device), x2.to(device)
            f1, z1 = model(x1)
            _, z2 = model(x2)
            con_loss = nt_xent_loss(z1, z2, args.temperature)

            if use_freq:
                with torch.no_grad():
                    x1_filt = fft_filter(x1, mask)
                f1_filt, _ = model(x1_filt)
                freq_loss = F.mse_loss(f1, f1_filt)
            else:
                freq_loss = torch.zeros((), device=device)

            loss = con_loss + args.lambda_freq * freq_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            tot['loss'] += loss.item()
            tot['nt_xent'] += con_loss.item()
            tot['freq'] += freq_loss.item()

        for k in history:
            history[k].append(tot[k] / len(loader))
        print(f"Epoch {epoch + 1}: loss={history['loss'][-1]:.4f} "
              f"nt_xent={history['nt_xent'][-1]:.4f} freq={history['freq'][-1]:.4f}")

    pd.DataFrame(history).to_csv(os.path.join(args.out_dir, 'train_log.csv'), index=False)
    torch.save(model.state_dict(), os.path.join(args.out_dir, 'last_model.pth'))


if __name__ == '__main__':
    main()
