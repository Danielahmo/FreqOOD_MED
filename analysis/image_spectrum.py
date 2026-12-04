"""Image-space spectral analysis: shell-averaged power spectra of ID vs. OOD images and
D(f) = |log(1 + P_OOD(f)) - log(1 + P_ID(f))| per OOD dataset and per OOD type (cs-ID, near, far).

Spectra are binned in square shells (Chebyshev distance from the DC component), which matches the
square low-/high-pass masks used for training: bin k <-> normalized frequency k / 224.
"""
import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from freqood.data import SPLITS

IMG_SIZE = 224


def load_images(data_root, image_dir, imglist):
    with open(os.path.join(data_root, 'benchmark_imglist', imglist)) as f:
        paths = [Path(data_root, image_dir, line.split()[0]) for line in f.read().strip().split('\n') if line]
    images = []
    for p in tqdm(paths, desc=imglist):
        img = Image.open(p).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
        images.append(np.array(img, dtype=np.float32) / 255.0)
    return np.stack(images)  # (N, H, W, 3)


def power_spectra(images):
    """Per-image square-shell-averaged power spectrum, shape (N, IMG_SIZE // 2)."""
    gray = 0.299 * images[..., 0] + 0.587 * images[..., 1] + 0.114 * images[..., 2]
    H, W = gray.shape[1:]
    Y, X = np.ogrid[:H, :W]
    R = np.maximum(np.abs(X - W // 2), np.abs(Y - H // 2)).ravel()
    max_r = min(H, W) // 2
    counts = np.bincount(R)[:max_r]
    spectra = []
    for img in gray:
        power = np.abs(np.fft.fftshift(np.fft.fft2(img))) ** 2
        spectra.append(np.bincount(R, weights=power.ravel())[:max_r] / counts)
    return np.array(spectra)


def spectral_difference(p_ood, p_id):
    return np.abs(np.log1p(p_ood) - np.log1p(p_id))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['midog', 'phakir'], required=True)
    p.add_argument('--data_root', required=True, help='<OpenMIBOOD>/data')
    p.add_argument('--out_dir', default='results/spectrum')
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    splits = SPLITS[args.dataset]
    spectra = {'id_train': power_spectra(load_images(args.data_root, *splits['id_train']))}
    ood_type = {}
    for shift in ['csid', 'near', 'far']:
        for name, (image_dir, imglist) in splits[shift].items():
            spectra[name] = power_spectra(load_images(args.data_root, image_dir, imglist))
            ood_type[name] = shift
    np.savez_compressed(os.path.join(args.out_dir, f'{args.dataset}_spectra.npz'), **spectra)

    freqs = np.arange(IMG_SIZE // 2) / IMG_SIZE
    p_id = spectra['id_train'].mean(axis=0)
    rows = []
    for name, shift in ood_type.items():  # per OOD dataset
        for f, d in zip(freqs, spectral_difference(spectra[name].mean(axis=0), p_id)):
            rows.append({'level': 'dataset', 'name': name, 'ood_type': shift, 'freq': f, 'D': d})
    for shift in ['csid', 'near', 'far']:  # per OOD type, pooling all samples of that type
        pooled = np.concatenate([spectra[n] for n, s in ood_type.items() if s == shift])
        for f, d in zip(freqs, spectral_difference(pooled.mean(axis=0), p_id)):
            rows.append({'level': 'ood_type', 'name': shift, 'ood_type': shift, 'freq': f, 'D': d})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, f'{args.dataset}_spectral_difference.csv'), index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    for shift, sub in df[df['level'] == 'ood_type'].groupby('name', sort=False):
        ax.plot(sub['freq'], sub['D'], label=shift)
    ax.set_xlabel('Normalized frequency (cycles/pixel)')
    ax.set_ylabel('|log power difference|')
    ax.set_title(f'{args.dataset}: ID vs. OOD (image space)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, f'{args.dataset}_spectral_difference.png'), dpi=300)


if __name__ == '__main__':
    main()
