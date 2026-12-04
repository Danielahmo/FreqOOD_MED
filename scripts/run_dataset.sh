#!/bin/bash
# All fine-tuning configurations of the paper for one dataset and one backbone, then the AUROC summary.
#
# Usage: bash scripts/run_dataset.sh <midog|phakir> <dinov2|dinov3>
set -e
source "$(dirname "$0")/paths.sh"

DATASET=$1; BACKBONE=$2
LAMBDAS=(0.05 0.1 0.2 0.5 1.0)
FILTERS=("low 0.1" "low 0.25" "high 0.35")

bash scripts/run_experiment.sh $DATASET $BACKBONE none 0 0
for F in "${FILTERS[@]}"; do
    for LAMBDA in "${LAMBDAS[@]}"; do
        bash scripts/run_experiment.sh $DATASET $BACKBONE $F $LAMBDA
    done
done

python aggregate_results.py --exp_root $RUNS_DIR/$DATASET/$BACKBONE --postprocessor residual
