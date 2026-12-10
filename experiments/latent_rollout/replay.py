"""Reconstruct W5 observations from recorded actions, verifying every physical state."""
import os
import argparse,json,os,sys
from pathlib import Path
import numpy as np
ROOT=Path(os.environ['PROJECT_ROOT'])
os.environ.setdefault('SDL_VIDEODRIVER','dummy');os.environ.setdefault('MUJOCO_GL','egl')

def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['dino','lewm'],required=True)
    p.add_argument('--source',type=Path,help='Existing historical run directory containing episodes.jsonl')
    p.add_argument('--output',type=Path,help='Replay output root; backend subdirectory is appended')
    a=p.parse_args()
    if a.backend=='dino':
        sys.path.insert(0,str(ROOT/'external/dino_wm'))
        from env.pusht.pusht_wrapper import PushTWrapper
        env=PushTWrapper(with_velocity=True,with_target=True)
        source=ROOT/'runs/week5_dino/budget_v2_v1/iterations30_seedoffset0'
    else:
        import stable_worldmodel,gymnasium as gym,h5py,hdf5plugin
        env=gym.make('swm/PushT-v1',render_mode='rgb_array').unwrapped
        source=ROOT/'runs/week5_lewm/common_smoke20_v1'
        h5=h5py.File(ROOT/'data/common_smoke20_dino/lewm_common20.h5')
    source=a.source or source
    rows=[json.loads(x) for x in (source/'episodes.jsonl').read_text().splitlines()]
    out=(a.output or ROOT/'runs/week6_rollout/replay')/a.backend;out.mkdir(parents=True,exist_ok=True)
    results=[]
    try:
        for i,row in enumerate(rows):
            label=row['model'].removeprefix('lewm_');cid=row['case_id']
            folder=Path(row.get('artifact_dir',source/label/cid))
            with np.load(folder/'trajectory.npz') as z:
                states=z['states'];states=states[0] if states.ndim==3 else states
                actions=z['environment_actions'];actions=actions[0] if actions.ndim==3 else actions
                actions=actions[:row['steps']]
                if a.backend=='dino':
                    requested=z['initial_state'];requested=requested[0] if requested.ndim==2 else requested
                    obs,state=env.prepare(row['environment_seed'],requested)
                    pixels=[obs['visual']];physical=[state]
                else:
                    ep=row['episode_id'];offset=int(h5['ep_offset'][ep])+row['start_step']
                    requested=h5['state'][offset]
                    env.reset(seed=row['environment_seed']);env._set_state(requested);env._set_goal_state(np.asarray(row['goal_state']))
                    pixels=[env.render()];physical=[env._get_obs()]
                # Native (0,0) handlers also include wall contacts. Filter the
                # actual bodies while retaining the upstream callback unchanged.
                count=[0]
                def contact_callback(arbiter,space,data):
                    result=env._handle_collision(arbiter,space,data)
                    bodies=[shape.body for shape in arbiter.shapes]
                    if env.agent in bodies and env.block in bodies:
                        count[0]+=len(arbiter.contact_point_set.points)
                    return result
                if a.backend=='dino':env.collision_handeler.post_solve=contact_callback
                else:env.space.on_collision(0,0,post_solve=contact_callback)
                contacts=[]
                for action in actions:
                    count[0]=0
                    result=env.step(action)
                    if a.backend=='dino':
                        obs,_,_,info=result;pixels.append(obs['visual']);physical.append(info['state'])
                    else:pixels.append(env.render());physical.append(env._get_obs())
                    contacts.append(bool(count[0]>0))
                physical=np.asarray(physical)
                n=min(len(physical),len(states));delta=np.abs(physical[:n]-states[:n])
                # Angles are circular; compare velocities and coordinates in native units.
                delta[:,4]=np.abs(np.arctan2(np.sin(physical[:n,4]-states[:n,4]),np.cos(physical[:n,4]-states[:n,4])))
                match=len(physical)==len(states) and float(delta.max())<=1e-3
                np.savez_compressed(out/f'{label}_{cid}.npz',pixels=np.asarray(pixels,dtype=np.uint8),state=physical,
                    action=actions,recorded_state=states,contact=np.asarray(contacts),goal=np.asarray(row['goal_state']))
                r=dict(backend=a.backend,model=label,case_id=cid,success=row['success'],source_episode=row.get('source_episode_id',row['episode_id']),
                    replay_max_abs_error=float(delta.max()),replay_match=match,steps=len(actions),
                    contact_steps=int(sum(contacts)),first_contact_step=next((j+1 for j,v in enumerate(contacts) if v),None),
                    final_position_error=float(np.linalg.norm(physical[-1,:4]-np.asarray(row['goal_state'])[:4])),
                    original=row,contact_definition='positive accumulated Pymunk agent/object contact points during control step')
                results.append(r);(out/'audit.json').write_text(json.dumps(results,indent=2))
                print(f'{a.backend} replay [{i+1}/{len(rows)}] {label}/{cid} match={match} max={delta.max():.4g}',flush=True)
    finally:env.close()
    if a.backend=='lewm':h5.close()
    (out/'COMPLETE').write_text('Replay audit finished; mismatches must be excluded from exact attribution\n')

if __name__=='__main__':main()
