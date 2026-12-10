#!/usr/bin/env bash
set -euo pipefail
ROOT=${PROJECT_ROOT:?Set PROJECT_ROOT to the release checkout}
RUN=${DINO_RUN_DIR:-$ROOT/runs/reproduction/dino}
export DINO_MAX_STEPS=${DINO_MAX_STEPS:-10000}
export DINO_VAL_EVERY=${DINO_VAL_EVERY:-500}
export DINO_VAL_BATCHES=${DINO_VAL_BATCHES:-20}
export DINO_ACCUM=${DINO_ACCUM:-4}
export DATASET_DIR=$ROOT/data WANDB_MODE=disabled OMP_NUM_THREADS=1
export PYTHONPATH=$ROOT/external/dino_wm
mkdir -p "$RUN"
nvidia-smi > "$RUN/nvidia-smi.txt"
git -C "$ROOT/external/dino_wm" rev-parse HEAD > "$RUN/code_commit.txt"
cd "$ROOT/external/dino_wm"
"${DINO_PYTHON:-python}" -u "$ROOT/reproduction_prepare/dino_training.py" \
  env=pusht has_decoder=false model.train_decoder=false model.train_encoder=false \
  training.batch_size=8 training.seed=0 hydra.job.chdir=true "hydra.run.dir=$RUN" \
  2>&1 | tee -a "$RUN/console.log"
