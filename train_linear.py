"""Linear probe on frozen fine-tuned CLS features (needed by the OpenOOD postprocessors)."""
import argparse
import os

import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader
from tqdm import tqdm

from freqood.data import NUM_CLASSES, LabeledDataset, id_paths
from freqood.models import load_finetuned


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['midog', 'phakir'], required=True)
    p.add_argument('--data_root', required=True, help='<OpenMIBOOD>/data')
    p.add_argument('--backbone', choices=['dinov2', 'dinov3'], required=True)
    p.add_argument('--repo_dir', required=True)
    p.add_argument('--run_dir', required=True, help='folder with last_model.pth (one seed)')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


def main():
    args = get_args()
    device = args.device
    model = load_finetuned(args.backbone, args.repo_dir, os.path.join(args.run_dir, 'last_model.pth'), device)
    for p in model.parameters():
        p.requires_grad = False
    classifier = nn.Linear(768, NUM_CLASSES[args.dataset]).to(device)

    transform = T.Compose([T.functional.to_pil_image, T.Resize(224), T.CenterCrop(224), T.ToTensor()])
    loaders = {}
    for split, shuffle in [('train', True), ('test', False)]:
        image_dir, imglist = id_paths(args.data_root, args.dataset, split)
        loaders[split] = DataLoader(LabeledDataset(image_dir, imglist, transform),
                                    batch_size=args.batch_size, shuffle=shuffle, num_workers=4)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=args.lr, weight_decay=1e-4)

    for epoch in tqdm(range(args.epochs)):
        classifier.train()
        total = 0.0
        for x, y in loaders['train']:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                feats, _ = model(x)
            loss = criterion(classifier(feats), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()

        classifier.eval()
        correct = n = 0
        with torch.no_grad():
            for x, y in loaders['test']:
                x, y = x.to(device), y.to(device)
                correct += (classifier(model(x)[0]).argmax(1) == y).sum().item()
                n += y.size(0)
        print(f'Epoch {epoch}: train loss {total / len(loaders["train"]):.4f} | ID test acc {correct / n:.4f}')

    torch.save(classifier.state_dict(), os.path.join(args.run_dir, 'linear_classifier_last.pth'))


if __name__ == '__main__':
    main()
