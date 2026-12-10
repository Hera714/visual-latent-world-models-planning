"""Freeze source-grouped probe partitions and outcome-independent long windows."""
import os
import argparse, hashlib, json, pickle, random, sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(os.environ['PROJECT_ROOT'])
sys.path.insert(0,str(ROOT/'external/dino_wm'))
from decord import VideoReader

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest-dir',type=Path,default=ROOT/'data/manifests/rollout_and_probes')
    p.add_argument('--input-cache',type=Path,default=ROOT/'runs/week6_rollout/inputs',help='Window cache; historical default retained')
    p.add_argument('--audit-output',type=Path,default=ROOT/'runs/week6_rollout/preparation/data_audit.json')
    a=p.parse_args()
    target=a.manifest_dir;target.mkdir(parents=True,exist_ok=True)
    cache=a.input_cache;cache.mkdir(parents=True,exist_ok=True)
    data={};groups={};lengths={}
    for split in ['train','val']:
        p=ROOT/'data/pusht_noise'/split
        states=torch.load(p/'states.pth',map_location='cpu').numpy()
        vel=torch.load(p/'velocities.pth',map_location='cpu').numpy()
        data[split]=(np.concatenate([states,vel],-1),torch.load(p/'rel_actions.pth',map_location='cpu').numpy()/100)
        lengths[split]=list(map(int,pickle.load(open(p/'seq_lengths.pkl','rb'))))
        assert len(lengths[split])==len(states)==len(list((p/'obses').glob('episode_*.mp4')))
        # Conservative proxy for original source: equal initial object configuration.
        groups[split]=[','.join(map(str,np.round(x[0,2:5],3))) for x in states]
    overlap=set(groups['train'])&set(groups['val'])
    buckets={}
    for ep,g in enumerate(groups['train']):
        if g not in overlap:buckets.setdefault(g,[]).append(ep)
    ordered=sorted(buckets);random.Random(20261203).shuffle(ordered)
    if len(ordered)<80:raise RuntimeError('Insufficient source groups for fixed probe split')
    manifests={'probe_train':[],'probe_dev':[],'rollout_eval':[]}
    for role,keys in [('probe_train',ordered[:64]),('probe_dev',ordered[64:80])]:
        for g in keys:
            ep=buckets[g][0]
            frames=np.unique(np.linspace(0,lengths['train'][ep]-1,8,dtype=int)).tolist()
            manifests[role].append(dict(case_id=f'{role}_{ep:05d}',split='train',episode=ep,group=g,frames=frames))
    for ep,n in enumerate(lengths['val']):
        if n<115:continue
        for start in sorted(set([0,(n-115)//2,n-115])):
            manifests['rollout_eval'].append(dict(case_id=f'val_{ep:03d}_{start:03d}',split='val',episode=ep,
                group=groups['val'][ep],start=start,frames=list(range(start,start+115,5))))
    for role,cases in manifests.items():
        path=target/(role+'.json')
        payload=dict(schema_version=1,role=role,cases=cases,grouping='initial_object_pose_rounded_0.001_proxy_not_proven_original_source_id',
            history=3,frameskip=5,horizons=[1,5,10,20],selection_seed=20261203,
            limitation='Existing W5 validation sources already viewed; official pretraining overlap unknown. LeWM clip-level trained on original training source.')
        text=json.dumps(payload,indent=2)+'\n'
        if path.exists() and path.read_text()!=text:raise RuntimeError('Manifest changed')
        path.write_text(text)
        for i,c in enumerate(cases):
            dest=cache/(c['case_id']+'.npz')
            if dest.exists():continue
            ep=c['episode'];split=c['split'];frames=c['frames']
            reader=VideoReader(str(ROOT/'data/pusht_noise'/split/'obses'/f'episode_{ep:03d}.mp4'),num_threads=1)
            pixels=reader.get_batch(frames).asnumpy()
            if role=='rollout_eval':
                start=c['start'];actions=data[split][1][ep,start:start+110]
            else:actions=np.zeros((0,2),np.float32)
            np.savez_compressed(dest,pixels=pixels,state=data[split][0][ep,frames],action=actions)
            print(f'{role} [{i+1}/{len(cases)}] cached',flush=True)
    report=dict(source_counts={s:len(v) for s,v in lengths.items()},source_proxy_groups={s:len(set(g)) for s,g in groups.items()},
        train_val_shared_initial_object_groups=len(overlap),
        probe_train_dev_groups_disjoint=True,probe_excludes_all_eval_initial_object_groups=True,
        manifest_sha256={k:digest(target/(k+'.json')) for k in manifests},
        selected={k:dict(windows=len(v),episodes=len(set(c['episode'] for c in v)),groups=len(set(c['group'] for c in v))) for k,v in manifests.items()},
        length_filter={str(h):{s:dict(eligible=sum(n>=(3+h)*5 for n in l),excluded=sum(n<(3+h)*5 for n in l)) for s,l in lengths.items()} for h in [1,5,10,20]},
        group_limit='Pose grouping is conservative for exact initial-pose replicas; it does not establish independent demonstration provenance.')
    a.audit_output.parent.mkdir(parents=True,exist_ok=True)
    a.audit_output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
