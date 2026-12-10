"""Train/dev-only ridge probe selection and grouped rollout metrics."""
import os
import argparse,csv,json
from pathlib import Path
import numpy as np
ROOT=Path(os.environ['PROJECT_ROOT'])

def savecsv(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def labels(s):return np.column_stack([s[:,:4],np.sin(s[:,4]),np.cos(s[:,4]),s[:,5:7]])

def physical_errors(pred,state):
    angle=np.arctan2(pred[:,4],pred[:,5]);delta=np.arctan2(np.sin(angle-state[:,4]),np.cos(angle-state[:,4]))
    return dict(agent_position=np.linalg.norm(pred[:,:2]-state[:,:2],axis=1),
        object_position=np.linalg.norm(pred[:,2:4]-state[:,2:4],axis=1),
        object_angle_deg=np.abs(delta)*180/np.pi,
        agent_velocity=np.linalg.norm(pred[:,6:8]-state[:,5:7],axis=1))

def ci(values,groups):
    # Source episodes, not overlapping windows, are the resampling unit.
    ids=sorted(set(groups));means=np.array([np.mean([v for v,g in zip(values,groups) if g==s]) for s in ids])
    rng=np.random.default_rng(20261203)
    boot=means[rng.integers(0,len(means),(2000,len(means)))].mean(1)
    return float(means.mean()),*map(float,np.quantile(boot,[.025,.975]))

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    base=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    manifests={k:json.loads((ROOT/'data/manifests/rollout_and_probes'/(k+'.json')).read_text())['cases'] for k in ['probe_train','probe_dev','rollout_eval']}
    metricrows=[];proberows=[];details=[]
    for backend in ['dino','lewm']:
        for model in ['official','trained']:
            folder=base/backend/model
            if not (folder/'COMPLETE').exists():raise RuntimeError('Incomplete extraction '+str(folder))
            batches={}
            for role in ['probe_train','probe_dev']:
                xs=[];ys=[];ss=[]
                for c in manifests[role]:
                    with np.load(folder/(c['case_id']+'.npz')) as z:
                        xs.append(z['features']);ys.append(labels(z['state']));ss.append(z['state'])
                batches[role]=(np.concatenate(xs),np.concatenate(ys),np.concatenate(ss))
            x,y,_=batches['probe_train'];dx,dy,ds=batches['probe_dev']
            xm=x.mean(0);xs=np.maximum(x.std(0),1e-3);ym=y.mean(0);ys=np.maximum(y.std(0),1e-3)
            x=(x-xm)/xs;dx=(dx-xm)/xs;yy=(y-ym)/ys
            gram=x@x.T/x.shape[1];best=None;selection=[]
            for alpha in [.01,1.,100.]:
                dual=np.linalg.solve(gram+alpha*np.eye(len(x)),yy)
                w=x.T@dual/x.shape[1]
                pred=dx@w;score=float(np.mean((pred-(dy-ym)/ys)**2))
                selection.append(dict(alpha=alpha,dev_standardized_target_mse=score))
                if best is None or score<best[0]:best=(score,alpha,w)
            _,alpha,w=best
            np.savez_compressed(out/f'{backend}_{model}_probe.npz',xm=xm,xs=xs,ym=ym,ys=ys,w=w)
            (out/f'{backend}_{model}_probe_selection.json').write_text(json.dumps(dict(selection=selection,chosen_alpha=alpha,
                feature='DINO spatial pooled 4x4 patch embeddings plus proprio embedding / LeWM native CLS embedding',
                train_frames=len(x),dev_frames=len(dx),target='agent/object coordinates; sin/cos angle; agent velocity',
                limitation='Linear probe has no guarantee on predicted latent distribution; report real-encoding error separately.'),indent=2))
            for key,v in physical_errors((dx@w)*ys+ym,ds).items():
                proberows.append(dict(backend=backend,model=model,partition='probe_dev',mode='real_encoding',metric=key,
                    mean=float(v.mean()),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),n=len(v),alpha=alpha))
            norms=np.load(folder/'train_latent_stats.npz')
            for c in manifests['rollout_eval']:
                with np.load(folder/(c['case_id']+'.npz')) as z:
                    state=z['state'][3:23]
                    truephys=((z['features'][3:23]-xm)/xs)@w*ys+ym
                    modes={'real_encoding':truephys,
                        'free':((z['free_features']-xm)/xs)@w*ys+ym,
                        'teacher_forced_one_step':((z['teacher_features']-xm)/xs)@w*ys+ym}
                    for mode,physical in modes.items():
                        for metric,values in physical_errors(physical,state).items():
                            for h in [1,5,10,20]:
                                details.append(dict(backend=backend,model=model,case_id=c['case_id'],episode=c['episode'],horizon=h,
                                    mode=mode,metric=metric,value=float(values[h-1]),scope='probe_derived_physical'))
                    for key in ['visual','proprio','embedding']:
                        if 'truth_'+key not in z and 'mse_free_'+key not in z:continue
                        for mode,prefix in [('free','free_'),('teacher_forced_one_step','teacher_')]:
                            if 'truth_'+key in z:
                                err=(z[prefix+key]-z['truth_'+key])**2
                                raw=err.reshape(20,-1).mean(1)
                                standardized=(err/norms[key+'_std']**2).reshape(20,-1).mean(1)
                            else:
                                raw=z['mse_'+prefix+key];standardized=z['standardized_mse_'+prefix+key]
                            for metric,values in [('latent_mse_'+key,raw),('latent_standardized_mse_'+key,standardized)]:
                                for h in [1,5,10,20]:
                                    details.append(dict(backend=backend,model=model,case_id=c['case_id'],episode=c['episode'],horizon=h,
                                        mode=mode,metric=metric,value=float(values[h-1]),scope='within_representation_only'))
            selected=[r for r in details if r['backend']==backend and r['model']==model]
            for mode in sorted(set(r['mode'] for r in selected)):
                for metric in sorted(set(r['metric'] for r in selected if r['mode']==mode)):
                    for h in [1,5,10,20]:
                        rows=[r for r in selected if r['mode']==mode and r['metric']==metric and r['horizon']==h]
                        if not rows:continue
                        mean,lo,hi=ci([r['value'] for r in rows],[r['episode'] for r in rows])
                        metricrows.append(dict(backend=backend,model=model,mode=mode,metric=metric,horizon=h,control_steps=h*5,
                            mean=mean,ci_low=lo,ci_high=hi,windows=len(rows),source_episodes=len(set(r['episode'] for r in rows))))
            print(backend,model,'probe alpha',alpha,'done',flush=True)
    savecsv(out/'rollout_horizon.csv',metricrows);savecsv(out/'probe_metrics.csv',proberows);savecsv(out/'rollout_per_window.csv',details)

if __name__=='__main__':main()
