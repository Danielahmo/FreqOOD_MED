# Uncovering Frequency–Representation Relationships and Their Reliability in Medical OOD Detection

Code for the paper accepted at **TrustFMI 2026** (Trustworthy Foundation Models in Medical Imaging), a workshop at **ACCV 2026**, Osaka, Japan.

We study how the spectral content of medical distribution shifts relates to DINOv2/DINOv3 representations and OOD detection on two OpenMIBOOD benchmarks, MIDOG (histopathology) and PhaKIR (endoscopy). The repository contains:

1. **Contrastive fine-tuning** (SimCLR / NT-Xent) of the last two transformer blocks and the final norm, with an optional **frequency-consistency regularizer**:

   $$\mathcal{L} = \mathcal{L}_{\text{NT-Xent}} + \lambda_{\text{freq}} \, \text{MSE}\big(f(x),\, f(\text{filter}(x))\big)$$

   where `filter` is a square low- or high-pass mask in the Fourier domain and `f` is the CLS feature.
2. **OOD evaluation** with the OpenMIBOOD post-hoc detectors (residual score in the paper).
3. **Analyses**: image-space spectral differences between ID and OOD data, and CKA between representations of original and filtered images.

## Repository structure

```
├── freqood/
│   ├── models.py          # contrastive model (DINOv2 / DINOv3), OpenOOD wrapper
│   ├── losses.py          # NT-Xent loss
│   ├── filters.py         # square low-/high-pass Fourier masks
│   └── data.py            # image-list datasets, OpenMIBOOD split definitions
├── train_contrastive.py   # step 1: fine-tuning (baseline or frequency-regularized)
├── train_linear.py        # step 2: linear probe on frozen features
├── evaluate_ood.py        # step 3: per-sample OOD scores (ID, cs-ID, near-, far-OOD)
├── aggregate_results.py   # step 4: AUROC per OOD type, mean ± std over seeds
├── analysis/
│   ├── image_spectrum.py  # ID vs. OOD power-spectrum differences (image space)
│   └── cka_analysis.py    # CKA original vs. low-/high-pass filtered images
└── scripts/
    ├── paths.sh           # set your local paths here
    ├── run_experiment.sh  # one configuration, 5 seeds
    └── run_all.sh         # full experimental grid
```

## Setup

### 1. Environment

```bash
pip install -r requirements.txt
```

### 2. OpenMIBOOD (benchmark, data, and OOD detectors)

Clone and install [OpenMIBOOD](https://github.com/remic-othr/OpenMIBOOD) and **follow its instructions to download and prepare the MIDOG and PhaKIR benchmarks**. We use its data preprocessing, sample selection, image lists (`data/benchmark_imglist/`), and ID/cs-ID/near-OOD/far-OOD definitions without modification. The scripts here expect the OpenMIBOOD layout:

```
OpenMIBOOD/
├── configs/
└── data/
    ├── benchmark_imglist/{midog,phakir}/*.txt
    ├── midog/
    └── phakir/
```

### 3. Backbones

Clone the official [DINOv2](https://github.com/facebookresearch/dinov2) and [DINOv3](https://github.com/facebookresearch/dinov3) repositories and download the ViT-B weights (`dinov2_vitb14_pretrain.pth`, `dinov3_vitb16_pretrain_lvd1689m.pth`; DINOv3 weights require accepting Meta's license). Backbones are loaded with `torch.hub.load(<repo>, ..., source='local')`.

Then set all paths in `scripts/paths.sh`.

## Usage

All commands run from the repository root.

### Fine-tuning, linear probe, and OOD scores

```bash
# Baseline (lambda = 0), 5 seeds
bash scripts/run_experiment.sh midog dinov2 none 0 0

# Frequency-regularized: <filter: low|high> <cutoff> <lambda>
bash scripts/run_experiment.sh midog dinov2 high 0.35 1.0

# Full grid of the paper
bash scripts/run_all.sh
```

Each run writes to `runs/<dataset>/<backbone>/<config>/seed_<k>/`:
`last_model.pth`, `train_log.csv`, `linear_classifier_last.pth`, `residual_all_scores.csv`.

The individual steps can also be called directly, e.g.:

```bash
python train_contrastive.py --dataset midog --data_root $OPENMIBOOD_ROOT/data \
    --backbone dinov3 --repo_dir $DINOV3_REPO --weights $DINOV3_WEIGHTS \
    --filter low --cutoff 0.1 --lambda_freq 0.5 --seed 0 --out_dir runs/midog/dinov3/low_cut0.1_lambda0.5/seed_0
```

### AUROC summary

```bash
python aggregate_results.py --exp_root runs/midog/dinov2 --postprocessor residual
```

For every OOD subset, AUROC is computed against the ID test set; subsets are averaged within each OOD type (cs-ID, near, far), and the mean over the three types gives the mean AUROC. Mean ± std are over the 5 seeds.

### Spectral analysis (image space)

```bash
python -m analysis.image_spectrum --dataset midog --data_root $OPENMIBOOD_ROOT/data
```

Images are resized to 224×224, scaled to [0, 1], converted to grayscale, and Fourier-transformed without windowing. Power is averaged in square shells around the DC component (matching the square training masks), and D(f) = |log(1+P_OOD) − log(1+P_ID)| is reported per OOD dataset and per OOD type.

### CKA analysis

```bash
python -m analysis.cka_analysis --dataset midog --openmibood_root $OPENMIBOOD_ROOT \
    --dinov2_repo $DINOV2_REPO --dinov3_repo $DINOV3_REPO \
    --models dinov2_baseline=runs/midog/dinov2/baseline/seed_4/last_model.pth \
             dinov2_high=runs/midog/dinov2/high_cut0.35_lambda0.5/seed_4/last_model.pth
```

Model names must start with `dinov2` or `dinov3`. Linear CKA is computed between the CLS tokens of original and filtered test images (low-pass cutoff 0.1, high-pass cutoff 0.35) at the output of every transformer block.

## Experimental settings

| Setting | Value |
|---|---|
| Backbones | DINOv2 ViT-B/14, DINOv3 ViT-B/16 |
| Trainable parameters | last 2 transformer blocks, final norm, projection head |
| Epochs / batch size | 500 / 64 |
| Optimizer | AdamW, lr 1e-5, weight decay 1e-4 |
| NT-Xent temperature | 0.1 |
| Augmentations | resize 256, random resized crop 224 (scale 0.8–1), horizontal flip, brightness/contrast jitter 0.1, Gaussian blur (p = 0.1) |
| Filters (cutoff) | low-pass 0.10, low-pass 0.25, high-pass 0.35 |
| λ_freq | 0 (baseline), 0.05, 0.1, 0.2, 0.5, 1.0 |
| Seeds | 0–4 |
| Linear probe | 30 epochs, AdamW, lr 1e-4, batch size 32 |
| OOD detector | residual (OpenMIBOOD default configuration) |

## Acknowledgements

This code builds on [OpenMIBOOD](https://github.com/remic-othr/OpenMIBOOD) / [OpenOOD](https://github.com/Jingkang50/OpenOOD), [DINOv2](https://github.com/facebookresearch/dinov2), and [DINOv3](https://github.com/facebookresearch/dinov3).

## Citation

```bibtex
@inproceedings{anonymous2026frequency,
  title     = {Uncovering Frequency--Representation Relationships and Their Reliability in Medical OOD Detection},
  author    = {Anonymous},
  booktitle = {ACCV 2026 Workshops (TrustFMI)},
  year      = {2026}
}
```
