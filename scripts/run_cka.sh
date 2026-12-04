#!/bin/bash
# CKA analysis for one dataset: baseline, low-pass (0.1) and high-pass (0.35) models at lambda = 0.5,
# for DINOv2 and DINOv3 (seed 4). Requires the corresponding runs from run_dataset.sh.
#
# Usage: bash scripts/run_cka.sh <midog|phakir>
set -e
source "$(dirname "$0")/paths.sh"

DATASET=$1
SEED=4
R=$RUNS_DIR/$DATASET

python -m analysis.cka_analysis \
    --dataset $DATASET --openmibood_root $OPENMIBOOD_ROOT \
    --dinov2_repo $DINOV2_REPO --dinov3_repo $DINOV3_REPO \
    --low_cutoff 0.1 --high_cutoff 0.35 \
    --out_dir $RESULTS_DIR/cka \
    --models \
        dinov2_baseline=$R/dinov2/baseline/seed_$SEED/last_model.pth \
        dinov2_low=$R/dinov2/low_cut0.1_lambda0.5/seed_$SEED/last_model.pth \
        dinov2_high=$R/dinov2/high_cut0.35_lambda0.5/seed_$SEED/last_model.pth \
        dinov3_baseline=$R/dinov3/baseline/seed_$SEED/last_model.pth \
        dinov3_low=$R/dinov3/low_cut0.1_lambda0.5/seed_$SEED/last_model.pth \
        dinov3_high=$R/dinov3/high_cut0.35_lambda0.5/seed_$SEED/last_model.pth
