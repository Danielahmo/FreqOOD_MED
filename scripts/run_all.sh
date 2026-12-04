#!/bin/bash
# Everything in the paper: MIDOG and PhaKIR x DINOv2 and DINOv3, then spectral and CKA analyses.
set -e
source "$(dirname "$0")/paths.sh"

for DATASET in midog phakir; do
    for BACKBONE in dinov2 dinov3; do
        bash scripts/run_dataset.sh $DATASET $BACKBONE
    done
    python -m analysis.image_spectrum --dataset $DATASET --data_root $OPENMIBOOD_ROOT/data \
        --out_dir $RESULTS_DIR/spectrum
    bash scripts/run_cka.sh $DATASET
done
