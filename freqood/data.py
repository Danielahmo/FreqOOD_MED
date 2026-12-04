"""Image-list datasets and OpenMIBOOD split definitions (MIDOG, PhaKIR)."""
import os

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

# Image folders (relative to <OpenMIBOOD>/data) that the paths in the ID image lists refer to.
ID_IMAGE_DIR = {
    'midog': 'midog/',
    'phakir': 'phakir/phakir_openmibood/',
}

NUM_CLASSES = {'midog': 3, 'phakir': 7}

# (image_dir, imglist) pairs, relative to <OpenMIBOOD>/data and <OpenMIBOOD>/data/benchmark_imglist.
# Used only by the image-space spectral analysis; training/evaluation use OpenMIBOOD's own configs.
SPLITS = {
    'midog': {
        'id_train': ('midog/', 'midog/train_midog.txt'),
        'csid': {
            'midog_csid_1b': ('midog/', 'midog/test_midog_1b.txt'),
            'midog_csid_1c': ('midog/', 'midog/test_midog_1c.txt'),
        },
        'near': {d: ('midog/', f'midog/test_{d}.txt') for d in
                 ['midog_2', 'midog_3', 'midog_4', 'midog_5', 'midog_6a', 'midog_6b', 'midog_7']},
        'far': {d: ('midog/', f'midog/test_{d}.txt') for d in ['midog_ccagt', 'midog_fnac2019']},
    },
    'phakir': {
        'id_train': ('phakir/phakir_openmibood/', 'phakir/train_phakir.txt'),
        'csid': {
            'phakir_medium_smoke': ('phakir/phakir_openmibood/', 'phakir/test_phakir_medium_smoke_csid.txt'),
            'phakir_heavy_smoke': ('phakir/phakir_openmibood/', 'phakir/test_phakir_heavy_smoke_csid.txt'),
        },
        'near': {
            'phakir_cholec': ('phakir/', 'phakir/test_phakir_cholec_near.txt'),
            'phakir_endovis2015': ('phakir/', 'phakir/test_phakir_endovis2015_near.txt'),
            'phakir_endovis2018': ('phakir/', 'phakir/test_phakir_endovis2018_near.txt'),
        },
        'far': {
            'phakir_kvasir': ('phakir/', 'phakir/test_phakir_kvasir_far.txt'),
            'phakir_cataracts': ('phakir/', 'phakir/test_phakir_cataracts_far.txt'),
        },
    },
}


def id_paths(data_root, dataset, split):
    """Image folder and image list of an ID split ('train' or 'test')."""
    image_dir = os.path.join(data_root, ID_IMAGE_DIR[dataset])
    imglist = os.path.join(data_root, 'benchmark_imglist', dataset, f'{split}_{dataset}.txt')
    return image_dir, imglist


def _read_imglist(imglist):
    return pd.read_csv(imglist, sep=' ', header=None, names=['path', 'label'])


class TwoViewDataset(Dataset):
    """Returns two independently augmented views of each image (labels unused)."""

    def __init__(self, image_dir, imglist, transform):
        self.image_dir = image_dir
        self.items = _read_imglist(imglist)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        im = np.array(Image.open(self.image_dir + self.items['path'][idx]).convert('RGB'))
        return self.transform(im), self.transform(im)


class LabeledDataset(Dataset):
    def __init__(self, image_dir, imglist, transform):
        self.image_dir = image_dir
        self.items = _read_imglist(imglist)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        im = np.array(Image.open(self.image_dir + self.items['path'][idx]).convert('RGB'))
        return self.transform(im), self.items['label'][idx]
