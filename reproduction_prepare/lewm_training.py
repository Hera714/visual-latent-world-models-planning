"""Instrument the official LeWM trainer without changing its forward/loss."""
import os
import sys
from pathlib import Path

import lightning as pl
import stable_pretraining as spt
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

import train
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

out = Path(os.environ['LEWM_RUN_DIR']).resolve()
out.mkdir(parents=True, exist_ok=True)
seed = int(os.environ.get('LEWM_SEED', '3072'))
interval = int(os.environ.get('LEWM_VAL_EVERY', '500'))
max_steps = int(os.environ['LEWM_MAX_STEPS'])
if max_steps <= 0 or interval <= 0 or max_steps % interval:
    raise ValueError('LEWM_MAX_STEPS must be a positive multiple of LEWM_VAL_EVERY')
pl.seed_everything(seed, workers=True)
OriginalTrainer = pl.Trainer
OriginalManager = spt.Manager

class Trainer(OriginalTrainer):
    def __init__(self, *args, **kwargs):
        callbacks = list(kwargs.pop('callbacks', []))
        callbacks.append(ModelCheckpoint(dirpath=str(out/'checkpoints'), filename='best',
            monitor='validate/pred_loss_epoch', mode='min', save_top_k=1,
            save_last=True, save_on_train_epoch_end=False, auto_insert_metric_name=False))
        kwargs.update(callbacks=callbacks, logger=CSVLogger(str(out), name='metrics'),
                      enable_checkpointing=True, enable_progress_bar=True,
                      log_every_n_steps=1, val_check_interval=interval,
                      check_val_every_n_epoch=None, max_steps=max_steps,
                      default_root_dir=str(out))
        if os.environ.get('LEWM_LIMIT_VAL_BATCHES'):
            kwargs['limit_val_batches'] = int(os.environ['LEWM_LIMIT_VAL_BATCHES'])
        super().__init__(*args, **kwargs)

class Manager(OriginalManager):
    def __init__(self, *args, **kwargs):
        last = out/'checkpoints'/'last.ckpt'
        if os.environ.get('LEWM_RESUME', '0') == '1':
            if not last.exists(): raise FileNotFoundError(last)
            kwargs['ckpt_path'] = last
            kwargs['weights_only'] = False  # Own local checkpoint; restore optimizer/scheduler too.
        elif last.exists():
            raise FileExistsError('Existing last checkpoint: use LEWM_RESUME=1 or a new run directory')
        super().__init__(*args, **kwargs)

pl.Trainer = Trainer
spt.Manager = Manager
run_name = os.environ.get('LEWM_RUN_NAME', 'week4_lewm')
overrides = [f'seed={seed}', 'wandb.enabled=false', f'subdir={run_name}',
             f'output_model_name={run_name}',
             'data.dataset.name='+str(Path(os.environ['PROJECT_ROOT'])/'lewm_storage/datasets/pusht_expert_train.h5')]
with initialize_config_dir(version_base=None,
        config_dir=str(Path(os.environ['PROJECT_ROOT'])/'external/le-wm/config/train')):
    cfg = compose(config_name='lewm', overrides=overrides)
    if os.environ.get('LEWM_DRY_RUN', '0') == '1':
        print(OmegaConf.to_yaml(cfg, resolve=False))
        print('Configuration composed; no training started.')
    else:
        train.run.__wrapped__(cfg)
