"""Run the official single-process entry with fixed cases and passive instrumentation."""
import argparse
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from adapters import ModelAdapter,PlannerAdapter
from runtime import cached_hub_load
native_hub_load=torch.hub.load
def offline_hub(repo,model,*args,**kwargs):
    return cached_hub_load(native_hub_load,torch.hub.get_dir(),repo,model,*args,**kwargs)
torch.hub.load=offline_hub
from evals.simu_env_planning import eval as entry
from evals.simu_env_planning.planning.plan_evaluator import PlanEvaluator
from evals.simu_env_planning.planning.gc_agent import GC_Agent
from evals.simu_env_planning.planning.planning.planner import CEMPlanner,Planner

case=json.loads(os.environ['W5_CASE_JSON'])
out=Path(os.environ['W5_CASE_DIR'])
counts={'candidate_rollout_batches':0,'candidate_sequences':0,'all_rollout_batches':0,
        'all_encoder_batches':0,'all_predictor_batches':0,'candidate_predictor_batches':0,'decoder_batches':0}
stats={'mpc_iterations':0,'cem_rollout_calls':0,'plan_time':0.0}
phase={'candidate':False,'agent':False}
actual={}
def sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()
def arr(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

native_init=entry.init_module
def init_module(**kwargs):
    model=ModelAdapter.load_checkpoint(native_init,**kwargs)
    adapter=ModelAdapter(model)
    def encode(*a,**kw):
        counts['all_encoder_batches']+=1
        return adapter.encode_obs(*a,**kw)
    def unroll(*a,**kw):
        counts['all_rollout_batches']+=1
        return adapter.predict_rollout(*a,**kw)
    native_pred=model.model.forward_pred
    native_decode=model.decode_unroll
    def decode(*a,**kw):
        counts['decoder_batches']+=1
        return native_decode(*a,**kw)
    def predict(*a,**kw):
        counts['all_predictor_batches']+=1
        if phase['candidate']: counts['candidate_predictor_batches']+=1
        return native_pred(*a,**kw)
    model.encode=encode; model.unroll=unroll; model.model.forward_pred=predict; model.decode_unroll=decode
    return model
entry.init_module=init_module

native_env=entry.make_env
def make_env(cfg):
    env=native_env(cfg)
    cfg.task_specification.max_episode_steps=75
    cfg.task_specification.goal_max_episode_steps=25
    cfg.episode_length=75
    env.set_max_steps(75)
    prepare=env.prepare
    def record_prepare(*a,**kw):
        result=prepare(*a,**kw)
        actual['initial_state']=arr(result[1]['state']).tolist()
        return result
    env.prepare=record_prepare
    step=env.step_multiple
    def record_step(*a,**kw):
        result=step(*a,**kw)
        if phase['agent']:
            actual['env_terminated']=bool(result[2][-1])
        return result
    env.step_multiple=record_step
    return env
entry.make_env=make_env

def fixed_segment(self,cfg,agent,traj_len,droid=False,goal_last=False):
    if droid or traj_len!=26: raise ValueError('Expected Push-T goal25 protocol')
    obs,act,state,reward,info=agent.dset[case['episode_id']]
    state=arr(state)
    offset=case['start_offset']
    if offset+traj_len>len(state): raise ValueError('Source episode too short')
    return ({k:v[offset:offset+traj_len] for k,v in obs.items()},
            state[offset:offset+traj_len],act[offset:offset+25],info)
PlanEvaluator.sample_traj_segment_from_dset=fixed_segment
native_set=PlanEvaluator.set_episode
def set_episode(self,cfg,agent,env,ep_seed,task_idx=-1):
    result=native_set(self,cfg,agent,env,case['environment_seed'],task_idx)
    actual['goal_state']=arr(self.state_g).tolist()
    agent.local_gpu_generator.manual_seed(case['planner_seed'])
    return result
PlanEvaluator.set_episode=set_episode

native_act=GC_Agent.act
def act(self,*a,**kw):
    return PlannerAdapter(lambda *x,**y:native_act(self,*x,**y)).plan(*a,**kw)
GC_Agent.act=act
native_cost=Planner.cost_function
def cost(self,actions,z_init):
    phase['candidate']=True
    counts['candidate_rollout_batches']+=1; counts['candidate_sequences']+=int(actions.shape[1])
    try: return native_cost(self,actions,z_init)
    finally: phase['candidate']=False
Planner.cost_function=cost
native_plan=CEMPlanner.plan
def plan(self,*a,**kw):
    sync(); begin=time.perf_counter()
    stats['mpc_iterations']+=1
    print(f'W5 JEPA CEM call {stats["mpc_iterations"]}',flush=True)
    try: return native_plan(self,*a,**kw)
    finally:
        sync(); stats['plan_time']+=time.perf_counter()-begin
CEMPlanner.plan=plan

class EpisodeRunner:
    def run(self,evaluator,env,obs,info,actor,preprocessor):
        phase['agent']=True
        try: return native_unroll(evaluator,env,obs,info,actor,preprocessor)
        finally: phase['agent']=False
native_unroll=PlanEvaluator.unroll_agent
def unroll_agent(self,env,obs,info,actor,preprocessor=None):
    result=EpisodeRunner().run(self,env,obs,info,actor,preprocessor)
    observations,reward,actions,infos,success,state_dist=result
    final=arr(infos[-1]['state']); goal=np.asarray(actual['goal_state'])
    angle=abs(goal[4]-final[4])%(2*math.pi)
    row=dict(case,schema_version=2,model='jepa_official',checkpoint_source='official-pretrained',
             training_data_comparability='different-training-data',protocol='jepa_taskaligned_goal25_budget75_nativeplanner',
             success=bool(success),score=float(reward),score_definition='cumulative_native_environment_reward',
             coverage_score=None,steps=sum(len(a) for a in actions),env_done=actual.get('env_terminated'),
             env_terminated=None,env_terminated_missing_reason='Native dones conflate termination and time limit',
             failure_reason=None if success else 'goal_not_reached_within_budget',
             initial_state=actual['initial_state'],goal_state=actual['goal_state'],final_state=final.tolist(),
             mean_state_dist=float(state_dist),position_error=float(np.linalg.norm(goal[:4]-final[:4])),
             angle_error_deg=float(min(angle,2*math.pi-angle)*180/math.pi),model_calls=counts,
             plan_time=stats['plan_time'],plan_time_scope='CEM_calls_including_native_decoding',
             mpc_iterations=stats['mpc_iterations'],cem_rollout_calls=counts['candidate_rollout_batches'],
             candidate_sequences=counts['candidate_sequences'],predict_forward_calls=counts['candidate_predictor_batches'],
             simulator_assisted_early_stop=False,replan_model_steps=6,frameskip=5)
    np.savez_compressed(out/'trajectory.npz',states=np.stack([np.asarray(actual['initial_state'])]+[arr(i['state']) for i in infos]),
                        environment_actions=torch.cat(actions).cpu().numpy(),goal_state=goal)
    (out/'result.json').write_text(json.dumps(row,indent=2)+'\n')
    return result
PlanEvaluator.unroll_agent=unroll_agent

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); a=p.parse_args()
    sys.argv=['evals.main','--fname',a.config,'--debug','--devices','cuda:0']
    try: runpy.run_module('evals.main',run_name='__main__')
    finally:
        if dist.is_available() and dist.is_initialized(): dist.destroy_process_group()
