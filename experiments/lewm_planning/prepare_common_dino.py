"""CPU-only reconstruction of DINO smoke goals using the DINO simulator."""
import os,sys,json
from pathlib import Path
ROOT=Path(os.environ['PROJECT_ROOT'])
sys.path.insert(0,str(ROOT/'external/dino_wm'))
os.environ.setdefault('SDL_VIDEODRIVER','dummy')
import numpy as np
import torch
from env.pusht.pusht_wrapper import PushTWrapper
from datasets.pusht_dset import ACTION_MEAN,ACTION_STD

def main():
    manifest=json.loads((ROOT/'experiments/dino_wm_planning/manifests/smoke.json').read_text())
    target=ROOT/'data/common_smoke20_dino';target.mkdir(exist_ok=True)
    states=torch.load(ROOT/'data/pusht_noise/val/states.pth',map_location='cpu').float()
    velocity=torch.load(ROOT/'data/pusht_noise/val/velocities.pth',map_location='cpu').float()
    states=torch.cat([states,velocity],dim=-1)
    actions=torch.load(ROOT/'data/pusht_noise/val/rel_actions.pth',map_location='cpu').float()/100
    env=PushTWrapper(with_velocity=True,with_target=True)
    try:
        for i,c in enumerate(manifest['cases'],1):
            path=target/(c['case_id']+'.npz')
            if path.exists():continue
            ep,offset=c['episode_id'],c['start_offset'];initial=states[ep,offset].numpy()
            act=actions[ep,offset:offset+25];act=((act-ACTION_MEAN)/ACTION_STD)*ACTION_STD+ACTION_MEAN
            obs,physical=env.rollout(c['environment_seed'],initial,act.numpy())
            np.savez_compressed(path,pixels=np.asarray(obs['visual'],dtype=np.uint8),state=physical,
                proprio=np.asarray(obs['proprio'],dtype=np.float32),action=np.vstack([act.numpy(),np.zeros((1,2),dtype=np.float32)]),
                requested_initial_state=initial)
            print(f'[{i}/20] replayed {c["case_id"]}',flush=True)
    finally:env.close()
    print('CPU_DINO_TARGET_REPLAY_COMPLETE')
if __name__=='__main__':main()
