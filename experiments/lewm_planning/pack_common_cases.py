"""Pack reconstructed common task into LeWM HDF5; retain training normalizers."""
import os
import argparse
import hashlib,json
from pathlib import Path
import numpy as np
import h5py
ROOT=Path(os.environ['PROJECT_ROOT'])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference-records',type=Path,default=ROOT/'runs/week5_dino/smoke_mpc3_v1/episodes.jsonl',help='Existing DINO reference episodes; historical default retained')
    args=parser.parse_args()
    original=json.loads((ROOT/'experiments/dino_wm_planning/manifests/smoke.json').read_text());target=ROOT/'data/common_smoke20_dino'
    hdf=target/'lewm_common20.h5';manifest=ROOT/'experiments/lewm_planning/manifests/common_dino_smoke20.json'
    if hdf.exists() or manifest.exists():raise FileExistsError('Common data already exists; do not overwrite')
    cases=[];arrays={k:[] for k in ['pixels','state','proprio','action','episode_idx','step_idx']}
    reference={x['case_id']:x for x in [json.loads(l) for l in args.reference_records.read_text().splitlines()] if x['model']=='official'}
    for i,c in enumerate(original['cases']):
        with np.load(target/(c['case_id']+'.npz')) as data:
            state=data['state'].copy();state[0]=data['requested_initial_state']
            if not np.allclose(state[-1],reference[c['case_id']]['goal_state'],rtol=0,atol=1e-3):
                raise ValueError('Reconstructed goal differs from DINO recorded goal: '+c['case_id'])
            if not np.allclose(state[0],reference[c['case_id']]['initial_state'],rtol=0,atol=1e-5):raise ValueError('Initial state mismatch')
            for k in ['pixels','proprio','action']:arrays[k].append(data[k])
            arrays['state'].append(state);arrays['episode_idx'].append(np.full(26,i));arrays['step_idx'].append(np.arange(26))
        cases.append(dict(case_id=c['case_id'],episode_id=i,start_step=0,source_episode_id=c['episode_id'],
                          source_start_offset=c['start_offset'],environment_seed=c['environment_seed'],
                          episode_generation_seed=original['selection_seed'],planner_sample_seed=c['planner_seed'],
                          source_split='pusht_noise/val',source_role='common_DINO_smoke_task_reference'))
    with h5py.File(hdf,'w',libver='latest') as f:
        for k,v in arrays.items():f.create_dataset(k,data=np.concatenate(v),compression='gzip',compression_opts=1)
        f['ep_len']=np.full(20,26,dtype=np.int32);f['ep_offset']=np.arange(20,dtype=np.int64)*26
    manifest.write_text(json.dumps(dict(cases=cases,source_manifest=original,
        task_dataset=str(hdf),goal_check='Reconstructed DINO final state within absolute1e-3 of prior recorded goal',
        limitations='20 windows from 7 source trajectories; LeWM actual reset may differ; this is task-level reference, not strict cross-model ranking'),indent=2)+'\n')
    print('Packed 20 common cases; replay goals verified against DINO original metrics; bytes',hdf.stat().st_size)
if __name__=='__main__':main()
