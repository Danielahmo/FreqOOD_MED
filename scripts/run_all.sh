#!/bin/bash
# Full grid of the paper: both datasets and backbones, baseline + all filter/cutoff/lambda settings,
# followed by AUROC aggregation. Each configuration runs 5 seeds (see run_experiment.sh).
set -e
source "$(dirname "$0")/paths.sh"

LAMBDAS=(0.05 0.1 0.2 0.5 1.0)
FILTERS=("low 0.1" "low 0.25" "high 0.35")

for DATASET in midog phakir; do
    for BACKBONE in dinov2 dinov3; do
        bash scripts/run_experiment.sh $DATASET $BACKBONE none 0 0
        for F in "${FILTERS[@]}"; do
            for LAMBDA in "${LAMBDAS[@]}"; do
                bash scripts/run_experiment.sh $DATASET $BACKBONE $F $LAMBDA
            done
        done
        python aggregate_results.py --exp_root $RUNS_DIR/$DATASET/$BACKBONE --postprocessor residual
    done
done
