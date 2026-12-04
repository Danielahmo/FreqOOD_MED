"""Run an OpenMIBOOD post-hoc detector and dump per-sample scores (ID test, cs-ID, near-, far-OOD) to CSV."""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms as trn

from freqood.data import NUM_CLASSES
from freqood.models import OODNet, load_finetuned


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['midog', 'phakir'], required=True)
    p.add_argument('--openmibood_root', required=True, help='root of the OpenMIBOOD repository')
    p.add_argument('--backbone', choices=['dinov2', 'dinov3'], required=True)
    p.add_argument('--repo_dir', required=True)
    p.add_argument('--run_dir', required=True, help='folder with last_model.pth and linear_classifier_last.pth')
    p.add_argument('--postprocessor', default='residual')
    p.add_argument('--batch_size', type=int, default=200)
    return p.parse_args()


def score_rows(postprocessor, net, loader, dataset, split, is_ood):
    pred, conf, label = postprocessor.inference(net, loader, progress=True)
    if is_ood:
        label = -np.ones_like(label)
    return pd.DataFrame({
        'dataset': dataset,
        'split': split,
        'pred': np.asarray(pred).astype(int),
        'conf': np.asarray(conf, dtype=float).reshape(-1),
        'ood_score': 1.0 - np.asarray(conf, dtype=float).reshape(-1),  # higher = more OOD
        'label': np.asarray(label).astype(int),
    })


def main():
    args = get_args()
    sys.path.append(args.openmibood_root)
    from openood.evaluation_api import Evaluator

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_finetuned(args.backbone, args.repo_dir, os.path.join(args.run_dir, 'last_model.pth'), device)
    classifier = nn.Linear(768, NUM_CLASSES[args.dataset])
    classifier.load_state_dict(torch.load(os.path.join(args.run_dir, 'linear_classifier_last.pth'),
                                          map_location=device))
    net = OODNet(model.encoder, classifier).to(device).eval()

    preprocessor = trn.Compose([trn.Resize(224), trn.CenterCrop(224), trn.ToTensor()])
    evaluator = Evaluator(
        net,
        id_name=args.dataset,
        data_root=os.path.join(args.openmibood_root, 'data'),
        config_root=os.path.join(args.openmibood_root, 'configs'),
        preprocessor=preprocessor,
        postprocessor_name=args.postprocessor,
        postprocessor=None,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=8,
    )
    pp, dl = evaluator.postprocessor, evaluator.dataloader_dict

    frames = [score_rows(pp, net, dl['id']['test'], args.dataset, 'id_test', is_ood=False)]
    for name, loader in dl['csid'].items():
        if name != 'val':
            frames.append(score_rows(pp, net, loader, 'csid', name, is_ood=False))
    for shift in ['near', 'far']:
        for name, loader in dl['ood'][shift].items():
            frames.append(score_rows(pp, net, loader, 'ood', f'{shift}/{name}', is_ood=True))

    df = pd.concat(frames, ignore_index=True)
    out = os.path.join(args.run_dir, f'{args.postprocessor}_all_scores.csv')
    df.to_csv(out, index=False)
    print(f'Saved {len(df)} scores to {out}')


if __name__ == '__main__':
    main()
