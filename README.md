# Uncovering Frequency–Representation Relationships and Their Reliability in Medical OOD Detection

Code for the paper accepted at **TrustFMI 2026** (Trustworthy Foundation Models in Medical Imaging), a workshop at **ACCV 2026**, Osaka, Japan.

We study how the spectral content of medical distribution shifts relates to **DINOv2** and **DINOv3** representations and to OOD detection on two OpenMIBOOD benchmarks: **MIDOG** (histopathology) and **PhaKIR** (endoscopy). The repository contains:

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
│   └── data.py            # image-list datasets, MIDOG / PhaKIR split definitions
├── train_contrastive.py   # step 1: fine-tuning (baseline or frequency-regularized)
├── train_linear.py        # step 2: linear probe on frozen features
├── evaluate_ood.py        # step 3: per-sample OOD scores (ID, cs-ID, near-, far-OOD)
├── aggregate_results.py   # step 4: AUROC per OOD type, mean ± std over seeds
├── analysis/
│   ├── image_spectrum.py  # ID vs. OOD power-spectrum differences (image space)
│   └── cka_analysis.py    # CKA original vs. low-/high-pass filtered images
└── scripts/
    ├── setup_backbones.sh # clone DINOv2 / DINOv3, download weights
    ├── paths.sh           # local paths used by all scripts
    ├── run_experiment.sh  # one configuration (5 seeds)
    ├── run_dataset.sh     # all configurations for one dataset + backbone
    ├── run_cka.sh         # CKA analysis for one dataset
    └── run_all.sh         # everything in the paper
```

## Setup

### 1. Environment

```bash
pip install -r requirements.txt
```

### 2. Data: OpenMIBOOD (MIDOG and PhaKIR)

Clone and install [OpenMIBOOD](https://github.com/remic-othr/OpenMIBOOD) and **follow its instructions to download and prepare the MIDOG and PhaKIR benchmarks**. We use its preprocessing, sample selection, image lists, and ID / cs-ID / near-OOD / far-OOD definitions without modification. The scripts expect the OpenMIBOOD layout:

```
OpenMIBOOD/
├── configs/
└── data/
    ├── benchmark_imglist/
    │   ├── midog/    # train_midog.txt, test_midog.txt, test_midog_1b.txt, ...
    │   └── phakir/   # train_phakir.txt, test_phakir.txt, test_phakir_cholec_near.txt, ...
    ├── midog/
    └── phakir/
        └── phakir_openmibood/
```

| | MIDOG | PhaKIR |
|---|---|---|
| ID classes | 3 | 7 |
| cs-ID | `midog_csid_1b`, `midog_csid_1c` (scanners) | `phakir_medium_smoke`, `phakir_heavy_smoke` |
| near-OOD | `midog_2`, `midog_3`, `midog_4`, `midog_5`, `midog_6a`, `midog_6b`, `midog_7` | `phakir_cholec`, `phakir_endovis2015`, `phakir_endovis2018` |
| far-OOD | `midog_ccagt`, `midog_fnac2019` | `phakir_kvasir`, `phakir_cataracts` |

### 3. Backbones: DINOv2 and DINOv3

Both backbones are loaded from local clones of the official repositories with `torch.hub.load(..., source='local')`:

| Backbone | Repository | Hub model | Weights |
|---|---|---|---|
| DINOv2 ViT-B/14 | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | `dinov2_vitb14` | `dinov2_vitb14_pretrain.pth` (public) |
| DINOv3 ViT-B/16 | [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) | `dinov3_vitb16` | `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` (gated; request access via the DINOv3 repository) |

```bash
bash scripts/setup_backbones.sh   # clones both repos into third_party/, downloads DINOv2 weights into weights/
```

Then place the DINOv3 weights in `weights/`. If loading a backbone fails, install that repository's own requirements.

### 4. Paths

Edit `scripts/paths.sh`: set `OPENMIBOOD_ROOT` (the other defaults match the setup script). Run all commands from the repository root.

## Running the experiments

`<dataset>` is `midog` or `phakir`; `<backbone>` is `dinov2` or `dinov3`. Every configuration is trained with seeds 0–4, and each seed runs fine-tuning → linear probe → OOD scores. Results go to `runs/<dataset>/<backbone>/<config>/seed_<k>/` (`last_model.pth`, `train_log.csv`, `linear_classifier_last.pth`, `residual_all_scores.csv`).

### MIDOG

```bash
# 1. Fine-tuning, linear probe, and OOD scores for all configurations (both backbones)
bash scripts/run_dataset.sh midog dinov2
bash scripts/run_dataset.sh midog dinov3

# 2. Image-space spectral analysis
python -m analysis.image_spectrum --dataset midog --data_root $OPENMIBOOD_ROOT/data --out_dir results/spectrum

# 3. CKA analysis (needs the runs from step 1)
bash scripts/run_cka.sh midog
```

### PhaKIR

```bash
# 1. Fine-tuning, linear probe, and OOD scores for all configurations (both backbones)
bash scripts/run_dataset.sh phakir dinov2
bash scripts/run_dataset.sh phakir dinov3

# 2. Image-space spectral analysis
python -m analysis.image_spectrum --dataset phakir --data_root $OPENMIBOOD_ROOT/data --out_dir results/spectrum

# 3. CKA analysis (needs the runs from step 1)
bash scripts/run_cka.sh phakir
```

### Everything at once

```bash
bash scripts/run_all.sh
```

### Running a single configuration

```bash
# bash scripts/run_experiment.sh <dataset> <backbone> <filter: none|low|high> <cutoff> <lambda>
bash scripts/run_experiment.sh midog  dinov2 none 0    0     # baseline
bash scripts/run_experiment.sh midog  dinov2 high 0.35 1.0   # best MIDOG / DINOv2 setting
bash scripts/run_experiment.sh midog  dinov3 high 0.35 0.5   # best MIDOG / DINOv3 setting
bash scripts/run_experiment.sh phakir dinov2 low  0.25 0.2   # best PhaKIR / DINOv2 setting
bash scripts/run_experiment.sh phakir dinov3 low  0.1  0.5   # best PhaKIR / DINOv3 setting
```

Or call one step directly, e.g. a single seed of fine-tuning:

```bash
python train_contrastive.py --dataset phakir --data_root $OPENMIBOOD_ROOT/data \
    --backbone dinov3 --repo_dir $DINOV3_REPO --weights $DINOV3_WEIGHTS \
    --filter low --cutoff 0.1 --lambda_freq 0.5 --seed 0 \
    --out_dir runs/phakir/dinov3/low_cut0.1_lambda0.5/seed_0
```

## Outputs

| Output | Location |
|---|---|
| AUROC per OOD type and mean AUROC (mean ± std over 5 seeds) for every configuration | `runs/<dataset>/<backbone>/residual_AUROC_summary.csv` |
| Image-space spectra and D(f) per OOD dataset and OOD type | `results/spectrum/<dataset>_*` |
| CKA per block, OOD split, and model (CSV + plots) | `results/cka/<dataset>_*` |

**AUROC.** For every OOD subset, AUROC is computed against the ID test set; subsets are averaged within each OOD type (cs-ID, near, far), and the mean over the three types gives the mean AUROC.

**Spectral analysis.** Images are resized to 224×224, scaled to [0, 1], converted to grayscale, and Fourier-transformed without windowing. Power is averaged in square shells around the DC component (matching the square training masks), and D(f) = |log(1+P_OOD) − log(1+P_ID)|.

**CKA.** Linear CKA between the CLS tokens of original and filtered test images (low-pass 0.1, high-pass 0.35) at the output of every transformer block.

## Experimental settings

| Setting | Value |
|---|---|
| Backbones | DINOv2 ViT-B/14, DINOv3 ViT-B/16 |
| Trainable parameters | last 2 transformer blocks, final norm, projection head |
| Projection head | DINOv2: Linear–ReLU–Linear; DINOv3: Linear–BatchNorm–ReLU–Dropout(0.1)–Linear (768 → 128) |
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
