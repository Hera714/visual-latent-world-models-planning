"""Single-GPU DINO-WM Push-T training runner. See RUNBOOK before use."""
import csv
import itertools
import json
import math
import os
import random
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
import train


def runner(self):
    cfg = self.cfg
    out = Path.cwd()
    steps = int(os.environ['DINO_MAX_STEPS'])
    val_every = int(os.environ.get('DINO_VAL_EVERY', '500'))
    val_batches = int(os.environ.get('DINO_VAL_BATCHES', '20'))
    accum = int(os.environ.get('DINO_ACCUM', '4'))
    resume = os.environ.get('DINO_RESUME', '0') == '1'
    assert not cfg.model.train_encoder and not cfg.has_decoder and cfg.model.train_predictor
    assert steps > 0 and val_every > 0 and val_batches > 0 and accum > 0
    models = {'predictor': self.predictor, 'action_encoder': self.action_encoder,
              'proprio_encoder': self.proprio_encoder}
    optimizers = {'predictor': self.predictor_optimizer, 'action': self.action_encoder_optimizer}
    last_path = out / 'training_last.pth'
    step, micro_seen, best = 0, 0, float('inf')
    if resume:
        if not last_path.exists(): raise FileNotFoundError(last_path)
        saved = torch.load(last_path, map_location='cpu', weights_only=False)
        for k, m in models.items(): m.load_state_dict(saved['models'][k])
        for k, o in optimizers.items(): o.load_state_dict(saved['optimizers'][k])
        step, micro_seen, best = saved['step'], saved['micro_seen'], saved['best']
        if step >= steps: raise ValueError('Requested budget must exceed saved step')
    elif last_path.exists():
        raise FileExistsError('Existing checkpoint: choose a new output dir or use DINO_RESUME=1')
    iterator = iter(self.dataloaders['train'])
    def next_batch():
        nonlocal iterator
        try: return next(iterator)
        except StopIteration:
            iterator = iter(self.dataloaders['train'])
            return next(iterator)
    # The slicer order is rebuilt deterministically; fast-forward to the saved cursor.
    if resume:
        for _ in range(micro_seen % len(self.dataloaders['train'])): next_batch()
        torch.set_rng_state(saved['rng_torch'])
        torch.cuda.set_rng_state_all(saved['rng_cuda'])
        np.random.set_state(saved['rng_numpy'])
        random.setstate(saved['rng_python'])
    csv_path = out / 'loss.csv'
    with open(csv_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['step', 'train_loss', 'val_loss', 'seconds'])
        if f.tell() == 0: writer.writeheader(); f.flush()
        start = time.time()
        while step < steps:
            self.model.train()
            for opt in optimizers.values(): opt.zero_grad()
            losses = []
            for _ in range(accum):
                obs, act, state = next_batch()
                _, _, _, loss, _ = self.model(obs, act)
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
                self.accelerator.backward(loss / accum)
                losses.append(float(loss.detach().cpu()))
                micro_seen += 1
            for opt in optimizers.values(): opt.step()
            step += 1
            validation = None
            if step % val_every == 0 or step == steps:
                self.model.eval()
                vals = []
                with torch.no_grad():
                    for obs, act, state in itertools.islice(self.dataloaders['valid'], val_batches):
                        _, _, _, value, _ = self.model(obs, act)
                        if not torch.isfinite(value): raise RuntimeError('Nonfinite validation loss')
                        vals.append(float(value.cpu()))
                if not vals: raise RuntimeError('Validation loader empty')
                validation = sum(vals) / len(vals)
                improved = validation < best
                if improved: best = validation
                state = {'step': step, 'micro_seen': micro_seen, 'best': best,
                         'models': {k: v.state_dict() for k, v in models.items()},
                         'optimizers': {k: v.state_dict() for k, v in optimizers.items()},
                         'rng_torch': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state_all(),
                         'rng_numpy': np.random.get_state(), 'rng_python': random.getstate()}
                torch.save(state, last_path)
                # Official planner expects module objects, not a state_dict checkpoint.
                payload = {'epoch': step, **{k: self.accelerator.unwrap_model(v) for k, v in models.items()}}
                (out / 'checkpoints').mkdir(exist_ok=True)
                torch.save(payload, out / 'checkpoints/model_latest.pth')
                if improved:
                    torch.save(state, out / 'training_best.pth')
                    torch.save(payload, out / 'checkpoints/model_best.pth')
            writer.writerow({'step': step, 'train_loss': sum(losses)/len(losses),
                             'val_loss': '' if validation is None else validation,
                             'seconds': time.time()-start})
            f.flush()
            print(f'DINO step {step}/{steps} loss={sum(losses)/len(losses):.6f} val={validation}', flush=True)


train.Trainer.run = runner

@hydra.main(version_base=None, config_path=str(Path(os.environ['PROJECT_ROOT'])/'external/dino_wm/conf'), config_name='train')
def main(cfg):
    train.Trainer(cfg).run()

if __name__ == '__main__': main()
