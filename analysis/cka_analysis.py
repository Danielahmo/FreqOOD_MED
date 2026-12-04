"""Linear CKA between CLS-token representations of original and low-/high-pass filtered test images,
for every transformer block, OOD split, and model.

Models are given as name=path pairs; the name must start with the backbone (dinov2/dinov3), e.g.
  --models dinov3_baseline=runs/.../seed_4/last_model.pth dinov3_low=runs/.../seed_4/last_model.pth
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms as trn
from tqdm import tqdm

from freqood.data import NUM_CLASSES
from freqood.filters import fft_filter, highpass_mask, lowpass_mask
from freqood.models import OODNet, load_finetuned

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def linear_cka(X, Y):
    X, Y = X.float(), Y.float()
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)
    num = ((X.T @ Y) ** 2).sum()
    den = torch.sqrt(((X.T @ X) ** 2).sum() * ((Y.T @ Y) ** 2).sum())
    return (num / (den + 1e-12)).item()


class BlockCLS:
    """Forward hooks storing the CLS token at the output of every transformer block."""

    def __init__(self, encoder):
        self.feats = {}
        self.handles = [blk.register_forward_hook(self._hook(i)) for i, blk in enumerate(encoder.blocks)]

    def _hook(self, i):
        def hook(module, inputs, output):
            x = output[0] if isinstance(output, (tuple, list)) else output
            self.feats[i] = x[:, 0].detach().cpu()
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def cka_per_layer(encoder, loader, low_mask, high_mask):
    hooks = BlockCLS(encoder)
    feats = {'orig': {}, 'low': {}, 'high': {}}
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=DEVICE == 'cuda'):
        for batch in tqdm(loader, leave=False):
            x = batch['data'].to(DEVICE)
            for key, inp in [('orig', x), ('low', fft_filter(x, low_mask)), ('high', fft_filter(x, high_mask))]:
                encoder(inp)
                for layer, f in hooks.feats.items():
                    feats[key].setdefault(layer, []).append(f)
    hooks.remove()
    out = []
    for layer in sorted(feats['orig']):
        X = torch.cat(feats['orig'][layer])
        out.append({'layer': layer, 'n_samples': X.shape[0],
                    'cka_low': linear_cka(X, torch.cat(feats['low'][layer])),
                    'cka_high': linear_cka(X, torch.cat(feats['high'][layer]))})
    return out


def get_splits(dataloader_dict):
    splits = [('id', 'id_test', dataloader_dict['id']['test'])]
    splits += [('csid', n, dl) for n, dl in dataloader_dict['csid'].items() if n != 'val']
    for shift in ['near', 'far']:
        splits += [(shift, n, dl) for n, dl in dataloader_dict['ood'][shift].items()]
    return splits


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['midog', 'phakir'], required=True)
    p.add_argument('--openmibood_root', required=True)
    p.add_argument('--dinov2_repo', default=None)
    p.add_argument('--dinov3_repo', default=None)
    p.add_argument('--models', nargs='+', required=True, help='name=path/to/last_model.pth')
    p.add_argument('--low_cutoff', type=float, default=0.1)
    p.add_argument('--high_cutoff', type=float, default=0.35)
    p.add_argument('--out_dir', default='results/cka')
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    sys.path.append(args.openmibood_root)
    from openood.evaluation_api import Evaluator

    low_mask = lowpass_mask(224, 224, args.low_cutoff, DEVICE)
    high_mask = highpass_mask(224, 224, args.high_cutoff, DEVICE)
    repos = {'dinov2': args.dinov2_repo, 'dinov3': args.dinov3_repo}

    rows, splits = [], None
    for spec in args.models:
        name, ckpt = spec.split('=', 1)
        backbone = name[:6]
        encoder = load_finetuned(backbone, repos[backbone], ckpt, DEVICE).encoder.eval()

        if splits is None:  # OpenMIBOOD test loaders (same images and preprocessing as the OOD evaluation)
            net = OODNet(encoder, nn.Linear(768, NUM_CLASSES[args.dataset])).to(DEVICE)
            evaluator = Evaluator(
                net, id_name=args.dataset,
                data_root=os.path.join(args.openmibood_root, 'data'),
                config_root=os.path.join(args.openmibood_root, 'configs'),
                preprocessor=trn.Compose([trn.Resize(224), trn.CenterCrop(224), trn.ToTensor()]),
                postprocessor_name='msp', postprocessor=None,
                batch_size=64, shuffle=True, num_workers=8)
            splits = get_splits(evaluator.dataloader_dict)

        for ood_type, split_name, loader in splits:
            print(f'{name} | {ood_type}/{split_name}')
            for r in cka_per_layer(encoder, loader, low_mask, high_mask):
                rows.append({'model': name, 'ood_type': ood_type, 'split': split_name, **r})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, f'{args.dataset}_cka.csv'), index=False)

    for (ood_type, split_name), sub in df.groupby(['ood_type', 'split'], sort=False):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for model, m in sub.groupby('model', sort=False):
            axes[0].plot(m['layer'], m['cka_low'], marker='o', label=model)
            axes[1].plot(m['layer'], m['cka_high'], marker='o', label=model)
        for ax, kind in zip(axes, ['Low-pass', 'High-pass']):
            ax.set(title=f'Original vs {kind}: {ood_type}/{split_name}', xlabel='Transformer block',
                   ylabel='CKA', ylim=(0, 1))
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, f'{args.dataset}_CKA_{ood_type}_{split_name}.png'), dpi=200)
        plt.close(fig)


if __name__ == '__main__':
    main()
