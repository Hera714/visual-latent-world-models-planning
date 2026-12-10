"""Native DINO/LeWM encoders and rollouts on frozen physical-action windows."""
import os
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(os.environ['PROJECT_ROOT'])
sys.path.insert(0,str(ROOT))
os.environ.setdefault('STABLEWM_HOME',str(ROOT/'lewm_storage'))
os.environ.setdefault('WANDB_MODE','disabled')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

class Dino:
    def __init__(self,label,device='cuda'):
        self.device=device
        sys.path.insert(0,str(ROOT/'external/dino_wm'))
        import plan
        from datasets.img_transforms import default_transform
        from datasets.pusht_dset import ACTION_MEAN,ACTION_STD,PROPRIO_MEAN,PROPRIO_STD
        from omegaconf import OmegaConf
        folder=ROOT/'runs/reproduction/dino_pair_v1/models/outputs'/label
        cfg=OmegaConf.load(folder/'hydra.yaml');self.original=OmegaConf.to_yaml(cfg)
        # Only omit unused decoder allocation; preserve encoder, predictor and feedback.
        cfg.has_decoder=False
        self.path=folder/'checkpoints'/('model_latest.pth' if label=='official' else 'model_best.pth')
        self.model=plan.load_model(self.path,cfg,cfg.num_action_repeat,device)
        self.model.eval()  # upstream VWorldModel.eval mutates in place and returns None
        from src.adapters.dino import ModelAdapter
        self.adapter=ModelAdapter(self.model)
        self.transform=default_transform(224)
        self.am,self.ast=ACTION_MEAN,ACTION_STD
        self.pm,self.ps=PROPRIO_MEAN,PROPRIO_STD
    def obs(self,z):
        pixels=torch.from_numpy(z['pixels']).permute(0,3,1,2).float()/255
        state=torch.from_numpy(z['state']).float()
        prop=state[:,[0,1,5,6]]
        return {'visual':self.transform(pixels)[None].to(self.device), 'proprio':((prop-self.pm)/self.ps)[None].to(self.device)}
    def encode(self,obs):return self.adapter.encode_obs(obs)
    def actions(self,z):return ((torch.from_numpy(z['action']).float()-self.am)/self.ast).reshape(1,22,10).cuda()
    def rollout(self,obs,act):return self.adapter.predict_rollout({k:v[:,:3] for k,v in obs.items()},act)[0]
    def teacher(self,obs,act):
        values=[]
        for t in range(20):
            z=self.model.encode({k:v[:,t:t+3] for k,v in obs.items()},act[:,t:t+3])
            values.append(self.model.separate_emb(self.model.predict(z)[:,-1:])[0])
        return {k:torch.cat([v[k] for v in values],1) for k in values[0]}

class LeWM:
    def __init__(self,label,device='cuda'):
        self.device=device
        sys.path.insert(0,str(ROOT/'external/le-wm'))
        import stable_worldmodel as swm
        import stable_pretraining as spt
        from torchvision.transforms import v2 as T
        import h5py,hdf5plugin
        from sklearn.preprocessing import StandardScaler
        self.path=ROOT/'lewm_storage/checkpoints/w4_pair_v1'/label/'weights.pt'
        self.original=(self.path.parent/'config.json').read_text()
        self.model=swm.wm.utils.load_pretrained(f'w4_pair_v1/{label}').to(device).eval()
        from src.adapters.lewm import ModelAdapter
        self.adapter=ModelAdapter(self.model)
        self.transform=T.Compose([T.ToImage(),T.ToDtype(torch.float32,scale=True),
            T.Normalize(**spt.data.dataset_stats.ImageNet),T.Resize(size=224)])
        with h5py.File(ROOT/'lewm_storage/datasets/pusht_expert_train.h5') as f:
            actions=f['action'][:];actions=actions[np.isfinite(actions).all(1)]
        scaler=StandardScaler().fit(actions)
        self.am=torch.tensor(scaler.mean_,dtype=torch.float32)
        self.ast=torch.tensor(scaler.scale_,dtype=torch.float32)
    def obs(self,z):
        return {'pixels':self.transform(torch.from_numpy(z['pixels']).permute(0,3,1,2))[None].to(self.device)}
    def encode(self,obs):return {'embedding':self.adapter.encode_obs(dict(obs))['emb']}
    def actions(self,z):return ((torch.from_numpy(z['action']).float()-self.am)/self.ast).reshape(1,22,10).cuda()
    def rollout(self,obs,act):
        r=self.adapter.predict_rollout({'pixels':obs['pixels'][:,:3].unsqueeze(1)},act.unsqueeze(1),history_size=3)
        return {'embedding':r['predicted_emb'][:,0]}
    def teacher(self,obs,act):
        emb=self.encode(obs)['embedding'];v=[]
        for t in range(20):
            ae=self.model.action_encoder(act[:,t:t+3])
            v.append(self.model.predict(emb[:,t:t+3],ae)[:,-1:])
        return {'embedding':torch.cat(v,1)}

def features(z):
    if 'visual' not in z:return z['embedding'][0].cpu().numpy()
    v=z['visual'][0];T,P,D=v.shape;side=int(P**.5)
    assert side*side==P
    v=v.reshape(T,side,side,D).permute(0,3,1,2)
    v=F.adaptive_avg_pool2d(v,(4,4)).flatten(1)
    return torch.cat([v,z['proprio'][0]],-1).cpu().numpy()

def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['dino','lewm'],required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--input-cache',type=Path,default=ROOT/'runs/week6_rollout/inputs',help='Existing cached windows; historical default retained')
    a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42);torch.set_num_threads(1)
    for label in ['official','trained']:
        dest=out/label;dest.mkdir(exist_ok=True)
        if (dest/'COMPLETE').exists():continue
        adapter=(Dino if a.backend=='dino' else LeWM)(label)
        metadata=dict(backend=a.backend,label=label,weights=str(adapter.path),sha256=sha(adapter.path),
            gpu=torch.cuda.get_device_name(0),torch=torch.__version__,dtype='float32',
            original_config=adapter.original,history=3,frameskip=5,eval_source='DINO validation video/state/actions',
            decoder='not called; DINO allocation omitted in measurement config',
            action_normalization='native planning normalizer; DINO fixed constants / LeWM training HDF5 StandardScaler',
            eval_isolation='Probe fit/tuning source groups disjoint. World-model official training overlap unknown.')
        (dest/'provenance.json').write_text(json.dumps(metadata,indent=2))
        sums={};squares={};counts={}
        for role in ['probe_train','probe_dev','rollout_eval']:
            manifest=json.loads((ROOT/'data/manifests/rollout_and_probes'/(role+'.json')).read_text())
            cases=manifest['cases']
            for i,c in enumerate(cases):
                target=dest/(c['case_id']+'.npz')
                # Recompute train statistics even when cached output exists.
                with np.load(a.input_cache/(c['case_id']+'.npz')) as z:
                    with torch.inference_mode():
                        obs=adapter.obs(z);truth=adapter.encode(obs)
                        if role=='probe_train':
                            for key,t in truth.items():
                                v=t.double().reshape(-1,t.shape[-1]);n=len(v)
                                sums[key]=sums.get(key,0)+v.sum(0).cpu().numpy()
                                squares[key]=squares.get(key,0)+(v*v).sum(0).cpu().numpy()
                                counts[key]=counts.get(key,0)+n
                        arrays=dict(features=features(truth),state=z['state'],group=np.asarray(c['group']))
                        if role=='rollout_eval':
                            act=adapter.actions(z);pred=adapter.rollout(obs,act);tf=adapter.teacher(obs,act)
                            for k in truth:
                                arrays['truth_'+k]=truth[k][:,3:23].cpu().numpy()
                                arrays['free_'+k]=pred[k][:,3:23].cpu().numpy()
                                arrays['teacher_'+k]=tf[k].cpu().numpy()
                            arrays['free_features']=features({k:v[:,3:23] for k,v in pred.items()})
                            arrays['teacher_features']=features(tf)
                            assert all(np.isfinite(v).all() for k,v in arrays.items() if np.issubdtype(v.dtype,np.number))
                        np.savez_compressed(target,**arrays)
                print(f'{a.backend}/{label}/{role} [{i+1}/{len(cases)}] {c["case_id"]}',flush=True)
        norms={}
        for k in sums:
            mean=sums[k]/counts[k];var=np.maximum(0,squares[k]/counts[k]-mean**2)
            norms[k+'_mean']=mean;norms[k+'_std']=np.maximum(np.sqrt(var),1e-3)
            norms[k+'_floored_channels']=np.asarray((np.sqrt(var)<1e-3).sum())
        np.savez(dest/'train_latent_stats.npz',**norms)
        (dest/'COMPLETE').write_text('Feature and native rollout extraction complete\n')
        del adapter;torch.cuda.empty_cache()

if __name__=='__main__':main()
