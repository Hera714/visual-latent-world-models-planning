"""Export a local Lightning best/last checkpoint for official LeWM eval.py."""
import os
import argparse
from pathlib import Path
import hydra
import torch
from omegaconf import OmegaConf
import stable_worldmodel as swm

p = argparse.ArgumentParser()
p.add_argument('--checkpoint', required=True)
p.add_argument('--config', required=True)
p.add_argument('--name', required=True, help='Path under STABLEWM_HOME/checkpoints')
args = p.parse_args()
cfg = OmegaConf.load(args.config)
model = hydra.utils.instantiate(cfg.model)
ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
state = {k[6:]: v for k, v in ckpt['state_dict'].items() if k.startswith('model.')}
model.load_state_dict(state, strict=True)
swm.wm.utils.save_pretrained(model, run_name=args.name, config=cfg.model, filename='weights.pt')
print('Exported', args.name, 'global_step=', ckpt['global_step'])
