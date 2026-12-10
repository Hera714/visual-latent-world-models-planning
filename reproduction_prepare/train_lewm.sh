#!/usr/bin/env bash
set -euo pipefail
ROOT=${PROJECT_ROOT:?Set PROJECT_ROOT to the release checkout}
export LEWM_RUN_DIR=${LEWM_RUN_DIR:-$ROOT/runs/reproduction/lewm}
export LEWM_MAX_STEPS=${LEWM_MAX_STEPS:-10000}
export LEWM_VAL_EVERY=${LEWM_VAL_EVERY:-500}
export LEWM_SEED=${LEWM_SEED:-3072}
export STABLEWM_HOME=$ROOT/lewm_storage WANDB_MODE=disabled OMP_NUM_THREADS=1
export PYTHONPATH=$ROOT/external/le-wm
mkdir -p "$LEWM_RUN_DIR"
nvidia-smi > "$LEWM_RUN_DIR/nvidia-smi.txt"
git -C "$ROOT/external/le-wm" rev-parse HEAD > "$LEWM_RUN_DIR/code_commit.txt"
cd "$ROOT/external/le-wm"
"${LEWM_PYTHON:-python}" -u "$ROOT/reproduction_prepare/lewm_training.py" 2>&1 | tee -a "$LEWM_RUN_DIR/console.log"
