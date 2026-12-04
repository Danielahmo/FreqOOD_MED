#!/bin/bash
# One configuration, five seeds: contrastive fine-tuning -> linear probe -> OOD scores.
#
# Usage:
#   bash scripts/run_experiment.sh <dataset> <backbone> <filter> <cutoff> <lambda>
#   bash scripts/run_experiment.sh midog dinov2 none 0 0        # baseline
#   bash scripts/run_experiment.sh midog dinov2 high 0.35 1.0   # frequency-regularized
set -e
source "$(dirname "$0")/paths.sh"

DATASET=$1; BACKBONE=$2; FILTER=$3; CUTOFF=$4; LAMBDA=$5
SEEDS=(0 1 2 3 4)

if [ "$BACKBONE" = "dinov2" ]; then REPO=$DINOV2_REPO; WEIGHTS=$DINOV2_WEIGHTS
else REPO=$DINOV3_REPO; WEIGHTS=$DINOV3_WEIGHTS; fi

if [ "$FILTER" = "none" ]; then CONFIG=baseline; else CONFIG=${FILTER}_cut${CUTOFF}_lambda${LAMBDA}; fi
EXP_DIR=$RUNS_DIR/$DATASET/$BACKBONE/$CONFIG

for SEED in "${SEEDS[@]}"; do
    RUN_DIR=$EXP_DIR/seed_$SEED

    python train_contrastive.py \
        --dataset $DATASET --data_root $OPENMIBOOD_ROOT/data \
        --backbone $BACKBONE --repo_dir $REPO --weights $WEIGHTS \
        --filter $FILTER --cutoff $CUTOFF --lambda_freq $LAMBDA \
        --seed $SEED --out_dir $RUN_DIR

    python train_linear.py \
        --dataset $DATASET --data_root $OPENMIBOOD_ROOT/data \
        --backbone $BACKBONE --repo_dir $REPO --run_dir $RUN_DIR

    python evaluate_ood.py \
        --dataset $DATASET --openmibood_root $OPENMIBOOD_ROOT \
        --backbone $BACKBONE --repo_dir $REPO --run_dir $RUN_DIR \
        --postprocessor residual
done
