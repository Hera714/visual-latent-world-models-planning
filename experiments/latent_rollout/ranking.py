"""CPU-only diagnostic: native predicted/realized cost of chosen vs reachable actions."""
import os
import argparse,json,os,sys
from pathlib import Path
import numpy as np
import torch
from extract import ROOT,Dino,LeWM
os.environ.setdefault('SDL_VIDEODRIVER','dummy')

def distance(s,g):
    p=float(np.linalg.norm(s[:4]-g[:4]));ang=float(abs(np.arctan2(np.sin(s[4]-g[4]),np.cos(s[4]-g[4]))))
    return dict(position=p,angle_deg=ang*180/np.pi,success=bool(p<20 and ang<np.pi/9))

def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['dino','lewm'],required=True)
    p.add_argument('--replay-root',type=Path,help='Existing replay root; backend subdirectory is appended')
    p.add_argument('--output',type=Path,help='Diagnostic report directory')
    a=p.parse_args()
    torch.set_num_threads(4)
    replay=(a.replay_root or ROOT/'runs/week6_rollout/replay')/a.backend
    rows=json.loads((replay/'audit.json').read_text());pairs={}
    for r in rows:pairs.setdefault(r['case_id'],{})[r['model']]=r
    chosen=[];seen=set()
    for cid,g in sorted(pairs.items()):
        category=(g['official']['success'],g['trained']['success'])
        if category==(True,True) or category in seen:continue
        source='official' if not category[0] else 'trained'
        chosen.append(g[source]);seen.add(category)
    if a.backend=='dino':
        sys.path.insert(0,str(ROOT/'external/dino_wm'))
        from env.pusht.pusht_wrapper import PushTWrapper
        env=PushTWrapper(with_velocity=True,with_target=True)
        raw=torch.load(ROOT/'data/pusht_noise/val/rel_actions.pth',map_location='cpu').float().numpy()/100
    else:
        import stable_worldmodel,gymnasium as gym,h5py,hdf5plugin
        env=gym.make('swm/PushT-v1',render_mode='rgb_array').unwrapped
        h5=h5py.File(ROOT/'data/common_smoke20_dino/lewm_common20.h5')
    inputs=[]
    for r in chosen:
        with np.load(replay/f'{r["model"]}_{r["case_id"]}.npz') as z:
            if len(z['action'])<25:continue
            actual=r['original'];goal=np.asarray(actual['goal_state'])
            if a.backend=='dino':
                init=np.asarray(actual['initial_state']);ep=actual['episode_id'];start=actual['start_offset']
                reference=raw[ep,start:start+25]
                image,states=env.rollout(actual['environment_seed'],init,reference)
                gp=image['visual'][-1];gs=states[-1];endpoint_pixel=image['visual'][-1]
                assert np.max(np.abs(gs-goal))<1e-3
            else:
                ep=actual['episode_id'];start=int(h5['ep_offset'][ep])+actual['start_step']
                init=h5['state'][start];reference=h5['action'][start:start+25]
                gp=h5['pixels'][start+25]
                env.reset(seed=actual['environment_seed']);env._set_state(init);env._set_goal_state(goal)
                for action in reference:env.step(action)
                gs=env._get_obs();endpoint_pixel=env.render()
            inputs.append(dict(row=r,obs={'pixels':z['pixels'][:1],'state':z['state'][:1]},
                goal={'pixels':gp[None],'state':goal[None]},
                reference=reference,selected=z['action'][:25],
                reference_end={'pixels':endpoint_pixel[None],'state':gs[None]},
                selected_end={'pixels':z['pixels'][25:26],'state':z['state'][25:26]}))
    env.close()
    if a.backend=='lewm':h5.close()
    result=[]
    for label in ['official','trained']:
        adapter=(Dino if a.backend=='dino' else LeWM)(label,device='cpu')
        for item in inputs:
            r=item['row'];target=adapter.encode(adapter.obs(item['goal']))
            obs=adapter.obs(item['obs'])
            def cost(z):
                if a.backend=='lewm':
                    # Native JEPA criterion sums over embedding dimensions.
                    return float((z['embedding'][:,-1:]-target['embedding']).square().sum(-1).mean())
                return float(sum((z[k][:,-1:]-target[k]).square().mean() for k in target))
            values={}
            with torch.inference_mode():
                for candidate in ['selected','reference']:
                    actions=((torch.from_numpy(item[candidate]).float()-adapter.am)/adapter.ast).reshape(1,5,10)
                    if a.backend=='dino':pred=adapter.model.rollout(obs,actions)[0]
                    else:pred={'embedding':adapter.model.rollout({'pixels':obs['pixels'].unsqueeze(1)},actions.unsqueeze(1),history_size=3)['predicted_emb'][:,0]}
                    realized=adapter.encode(adapter.obs(item[candidate+'_end']))
                    values[candidate]=dict(predicted_native_cost=cost(pred),realized_native_cost=cost(realized),
                        physical=distance(item[candidate+'_end']['state'][0],item['goal']['state'][0]))
            s,t=values['selected'],values['reference']
            if not t['physical']['success']:diagnosis='reference_not_feasible_under_this_reset; no_search_attribution'
            elif t['predicted_native_cost']+1e-8<s['predicted_native_cost']:diagnosis='known_feasible_reference_has_lower_predicted_cost; search_gap_for_this_executed_prefix'
            elif t['realized_native_cost']+1e-8<s['realized_native_cost']:diagnosis='predicted_cost_ranking_reverses_realized_cost_ranking; forward_model_ranking_error'
            else:diagnosis='native_goal_cost_and_physical_feasibility_not_aligned_or_tied; uncertain'
            if label!=r['model'] and 'search_gap' in diagnosis:
                diagnosis='other_weight_counterfactual_lower_reference_cost; not_attributable_to_original_search'
            result.append(dict(backend=a.backend,predicting_model=label,case_id=r['case_id'],source_model=r['model'],
                diagnosis=diagnosis,candidates=values,horizon=5,history=1,
                search_attribution_valid=label==r['model'],
                limitation='Post-hoc CPU diagnostic; only the first executed MPC block, no claim of exclusive full-episode cause or global CEM optimality. Native alpha=1 for DINO. Reference actions never supplied to the original planner.'))
            print(a.backend,label,r['case_id'],diagnosis,flush=True)
        del adapter
    out=a.output or ROOT/'reports/week6'
    out.mkdir(parents=True,exist_ok=True)
    (out/f'{a.backend}_ranking_diagnostic.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
