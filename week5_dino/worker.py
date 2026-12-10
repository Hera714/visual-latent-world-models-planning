"""One case, using the original DINO-WM planning pipeline and CEM implementation."""
import json
import os
import time

import hydra
import numpy as np
import torch

import plan
from planning.cem import CEMPlanner
from planning.evaluator import PlanEvaluator
from utils import cfg_to_dict, seed

case = json.loads(os.environ['W5_CASE_JSON'])
stats = {'cem_optimizations': 0, 'cem_rollout_calls': 0,
         'predict_forward_calls': 0, 'candidate_sequences': 0}
phase = {'cem': False, 'evaluator': False}


class ModelAdapter:
    """Thin wrapper; arguments and returned tensors retain the upstream contract."""
    def __init__(self, model): self.model = model
    def encode_obs(self, obs): return self.model.encode_obs(obs)
    def predict_next(self, embeddings): return self.model.predict(embeddings)
    def predict_rollout(self, obs, actions): return self.model.rollout(obs, actions)
    @staticmethod
    def load_checkpoint(path, cfg, action_repeat, device):
        return plan.load_model(path, cfg, action_repeat, device)


class PlannerAdapter:
    def __init__(self, planner): self.planner = planner
    def plan(self, start, goal): return self.planner.plan(start, goal)


def fixed_segment(self, traj_len):
    if self.n_evals != 1 or traj_len != case['goal_offset_steps'] + 1:
        raise ValueError('Case does not match evaluation horizon/frameskip')
    obs, act, state, info = self.dset[case['episode_id']]
    offset = case['start_offset']
    if offset + traj_len > len(state): raise ValueError('Case exceeds source episode')
    return ([{k: v[offset:offset+traj_len] for k, v in obs.items()}],
            [state[offset:offset+traj_len].numpy()],
            [act[offset:offset+traj_len-1]], [info])


plan.PlanWorkspace.sample_traj_segment_from_dset = fixed_segment
old_prepare = plan.PlanWorkspace.prepare_targets
def prepare(self):
    self.eval_seed = [case['environment_seed']]
    return old_prepare(self)
plan.PlanWorkspace.prepare_targets = prepare

old_cem = CEMPlanner.plan
def cem(self, *args, **kwargs):
    stats['cem_optimizations'] += 1
    phase['cem'] = True
    try: return old_cem(self, *args, **kwargs)
    finally: phase['cem'] = False
CEMPlanner.plan = cem

old_eval = PlanEvaluator.eval_actions
def record_eval(self, actions, action_len=None, filename='output', save_video=False):
    phase['evaluator'] = True
    try:
        result = old_eval(self, actions, action_len, filename, save_video)
    finally:
        phase['evaluator'] = False
    if filename == 'output_final':
        logs, successes, obs, states = result
        states = np.asarray(states)
        length = float(np.asarray(action_len)[0]) if action_len is not None else float('inf')
        index = int(length * self.frameskip) if np.isfinite(length) else -1
        np.savez_compressed('trajectory.npz', states=states, actions=actions.detach().cpu().numpy(),
                            initial_state=np.asarray(self.state_0), goal_state=np.asarray(self.state_g))
        row = {'success': bool(successes[0]), 'coverage_score': None,
               'mean_state_dist': float(logs['mean_state_dist']) if 'mean_state_dist' in logs else None,
               'steps': int(length * self.frameskip) if np.isfinite(length) else int(actions.shape[1] * self.frameskip),
               'env_terminated': None, 'initial_state': np.asarray(self.state_0)[0].tolist(),
               'goal_state': np.asarray(self.state_g)[0].tolist(), 'final_state': states[0,index].tolist(),
               'failure_reason': None if bool(successes[0]) else 'goal_not_reached_within_budget'}
        with open('result.json', 'w') as f: json.dump(row, f, indent=2)
    return result
PlanEvaluator.eval_actions = record_eval

old_perform = plan.PlanWorkspace.perform_planning
def perform(self):
    old_rollout, old_predict = self.wm.rollout, self.wm.predict
    def rollout(obs_0, act):
        if phase['cem'] and not phase['evaluator']:
            stats['cem_rollout_calls'] += 1
            stats['candidate_sequences'] += int(act.shape[0])
        return old_rollout(obs_0, act)
    def predict(*args, **kwargs):
        if phase['cem'] and not phase['evaluator']: stats['predict_forward_calls'] += 1
        return old_predict(*args, **kwargs)
    self.wm.rollout, self.wm.predict = rollout, predict
    seed(case['planner_seed'])
    if torch.cuda.is_available(): torch.cuda.synchronize()
    start = time.perf_counter()
    try: return old_perform(self)
    finally:
        if torch.cuda.is_available(): torch.cuda.synchronize()
        stats['plan_and_final_eval_seconds'] = time.perf_counter()-start
        stats['mpc_iterations'] = self.planner.iter
        with open('counters.json', 'w') as f: json.dump(stats, f, indent=2)
plan.PlanWorkspace.perform_planning = perform

@hydra.main(version_base=None, config_path=str(Path(os.environ['PROJECT_ROOT'])/'external/dino_wm/conf'), config_name='plan_pusht_local')
def main(cfg):
    d = cfg_to_dict(cfg)
    d['saved_folder'] = os.getcwd()
    d['wandb_logging'] = False
    with open('effective_plan_config.json', 'w') as f: json.dump(d, f, indent=2)
    plan.planning_main(d)

if __name__ == '__main__': main()
