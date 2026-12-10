"""Versioned integration of adapters/runner; v1 results and entry point stay valid."""
import os
import hashlib
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import worker as legacy
import numpy as np
import torch
from src.adapters.dino import ModelAdapter, PlannerAdapter
from src.eval.episode_runner import EpisodeRunner

def sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()

old_load = legacy.plan.load_model
def load(*args, **kwargs):
    return ModelAdapter.load_checkpoint(old_load, *args, **kwargs)
legacy.plan.load_model = load

old_eval = legacy.PlanEvaluator.eval_actions
def evaluate(self, actions, action_len=None, filename='output', save_video=False):
    sync(); begin=time.perf_counter()
    try:
        result=old_eval(self, actions, action_len, filename, save_video)
        if filename == 'output_final':
            row=json.loads(Path('result.json').read_text())
            goal, final=np.asarray(row['goal_state']),np.asarray(row['final_state'])
            angle=abs(goal[4]-final[4]) % (2*math.pi)
            row.update(schema_version=2, score=None, score_missing_reason='No continuous task score exported by upstream evaluator',
                       position_error=float(np.linalg.norm(goal[:4]-final[:4])),
                       angle_error_deg=float(min(angle,2*math.pi-angle)*180/math.pi),
                       env_terminated_missing_reason='Upstream vector rollout does not return terminal flags',
                       goal_state_sha256=hashlib.sha256(goal.astype('<f8').tobytes()).hexdigest(),
                       initial_state_sha256=hashlib.sha256(np.asarray(row['initial_state'],dtype='<f8').tobytes()).hexdigest(),
                       simulator_assisted_early_stop=True,
                       episode_generation_seed=legacy.case['environment_seed'],
                       planner_sample_seed=legacy.case['planner_seed'],
                       frame_skip=self.frameskip)
            Path('result.json').write_text(json.dumps(row,indent=2)+'\n')
            raw=actions.detach().cpu().reshape(actions.shape[0],-1,self.frameskip,actions.shape[-1]//self.frameskip)
            raw=self.preprocessor.denormalize_actions(raw.reshape(actions.shape[0],-1,raw.shape[-1]))
            with np.load('trajectory.npz') as data: arrays=dict(data)
            arrays['environment_actions']=raw.numpy()
            np.savez_compressed('trajectory.npz',**arrays)
        return result
    finally:
        sync()
        key='final_eval_inclusive_time' if filename=='output_final' else 'internal_eval_inclusive_time'
        legacy.stats[key]=legacy.stats.get(key,0)+time.perf_counter()-begin
        legacy.stats['simulator_evaluation_rollouts']=legacy.stats.get('simulator_evaluation_rollouts',0)+1
legacy.PlanEvaluator.eval_actions=evaluate

def perform(self):
    adapter=ModelAdapter(self.wm)
    counts={'candidate_rollout_batches':0,'candidate_sequences':0,'candidate_predictor_batches':0,
            'all_rollout_batches':0,'all_encoder_batches':0,'all_predictor_batches':0,'decoder_batches':0}
    native_decode=self.wm.decode_obs
    def decode(*args,**kwargs):
        counts['decoder_batches']+=1
        return native_decode(*args,**kwargs)
    def encode(obs):
        counts['all_encoder_batches']+=1
        return adapter.encode_obs(obs)
    def predict(*args,**kwargs):
        counts['all_predictor_batches']+=1
        if legacy.phase['cem'] and not legacy.phase['evaluator']:
            counts['candidate_predictor_batches']+=1
        return adapter.predict_next(*args,**kwargs)
    def rollout(obs_0,act):
        counts['all_rollout_batches']+=1
        candidate=legacy.phase['cem'] and not legacy.phase['evaluator']
        if candidate:
            counts['candidate_rollout_batches']+=1; counts['candidate_sequences']+=int(act.shape[0])
        sync(); begin=time.perf_counter()
        try: return adapter.predict_rollout(obs_0,act)
        finally:
            sync()
            key='candidate_rollout_inference_time' if candidate else 'evaluation_rollout_inference_time'
            legacy.stats[key]=legacy.stats.get(key,0)+time.perf_counter()-begin
    self.wm.encode_obs=encode; self.wm.predict=predict; self.wm.rollout=rollout; self.wm.decode_obs=decode
    legacy.seed(legacy.case['planner_seed'])
    begin=time.perf_counter()
    try:
        logs,timing=EpisodeRunner().run(self,PlannerAdapter(self.planner),sync)
        legacy.stats.update(timing)
        Path('logs_final.json').write_text(json.dumps({k:float(v) for k,v in logs.items()},indent=2))
        return logs
    finally:
        sync()
        legacy.stats.update(model_calls=counts,mpc_iterations=self.planner.iter,
                            cem_rollout_calls=counts['candidate_rollout_batches'],
                            candidate_sequences=counts['candidate_sequences'],
                            predict_forward_calls=counts['candidate_predictor_batches'],
                            plan_and_final_eval_seconds=time.perf_counter()-begin,
                            instrumentation='v2_synchronizes_model_rollout_boundaries')
        Path('counters.json').write_text(json.dumps(legacy.stats,indent=2)+'\n')
        self.env.close()
legacy.plan.PlanWorkspace.perform_planning=perform

@legacy.hydra.main(version_base=None,
                  config_path=str(Path(os.environ['PROJECT_ROOT'])/'external/dino_wm/conf'),
                  config_name='plan_pusht_local')
def main(cfg):
    return legacy.main.__wrapped__(cfg)

if __name__=='__main__': main()
