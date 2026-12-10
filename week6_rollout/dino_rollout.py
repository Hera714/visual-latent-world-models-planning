"""Paired native DINO free rollout and teacher-forced diagnostics."""
import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(os.environ['PROJECT_ROOT'])
sys.path.insert(0, str(ROOT/'external/dino_wm'))
os.environ.setdefault('WANDB_MODE', 'disabled')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import plan
from datasets.pusht_dset import PushTDataset
from datasets.img_transforms import default_transform

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    p.add_argument('--limit', type=int, default=2)
    a = p.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available(): raise RuntimeError('GPU required')
    torch.manual_seed(42)
    dataset = PushTDataset(data_path=str(ROOT/'data/pusht_noise/val'),
                          transform=default_transform(224), with_velocity=True)
    # Keep exactly the same long windows for every horizon and both models.
    cases = [i for i in range(len(dataset)) if int(dataset.get_seq_length(i)) >= 115][:a.limit]
    if not cases: raise RuntimeError('No eligible windows')
    (out/'manifest.json').write_text(json.dumps({'split':'val','cases':cases,
        'start':0,'history':3,'frameskip':5,'horizons':[1,5,10,20],
        'role':'development_diagnostic_not_new_heldout_test'},indent=2))
    records=[]
    for label in ['official','trained']:
        folder=ROOT/'runs/reproduction/dino_pair_v1/models/outputs'/label
        cfg=OmegaConf.load(folder/'hydra.yaml')
        cfg.has_decoder=False  # decoder is never used for latent prediction measurements
        ckpt=folder/'checkpoints'/('model_latest.pth' if label=='official' else 'model_best.pth')
        model=plan.load_model(ckpt,cfg,cfg.num_action_repeat,'cuda'); model.eval()
        (out/(label+'_config.yaml')).write_text(OmegaConf.to_yaml(cfg))
        for index,episode in enumerate(cases):
            frames=list(range(0,115,5))
            obs,_,states,_=dataset.get_frames(episode,frames)
            obs={k:v.unsqueeze(0).cuda() for k,v in obs.items()}
            acts=dataset.actions[episode,:110].reshape(1,22,10).cuda()
            with torch.no_grad():
                truth=model.encode_obs(obs)
                pred,_=model.rollout({k:v[:,:3] for k,v in obs.items()},acts)
                tf=[]
                for step in range(20):
                    z=model.encode({k:v[:,step:step+3] for k,v in obs.items()},acts[:,step:step+3])
                    z=model.predict(z)[:,-1:]
                    tf.append(model.separate_emb(z)[0])
                arrays={'states':states.numpy(),'actions':acts.cpu().numpy()}
                for key in ['visual','proprio']:
                    target=truth[key][:,3:23]
                    free=pred[key][:,3:23]
                    forced=torch.cat([v[key] for v in tf],dim=1)
                    arrays['truth_'+key]=target.cpu().numpy()
                    arrays['free_'+key]=free.cpu().numpy()
                    arrays['teacher_'+key]=forced.cpu().numpy()
                    for mode,value in [('free',free),('teacher_forced_one_step',forced)]:
                        error=(value-target).square().flatten(2).mean(2)[0]
                        if not torch.isfinite(error).all(): raise RuntimeError('Nonfinite rollout')
                        for h in [1,5,10,20]:
                            records.append(dict(model=label,episode=episode,horizon=h,
                                control_steps=h*5,component=key,mode=mode,mse=float(error[h-1])))
                np.savez_compressed(out/f'{label}_{episode:03d}.npz',**arrays)
            (out/'metrics.json').write_text(json.dumps(records,indent=2))
            print(f'[{label} {index+1}/{len(cases)}] episode={episode} horizons=1,5,10,20 finite',flush=True)
        del model
        torch.cuda.empty_cache()
    (out/'COMPLETE').write_text('Native free rollout and teacher forced completed; normalization/probe pending\n')

if __name__=='__main__':main()
