"""Record a single episode around the official World.evaluate dataset path."""
import os
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np

class EpisodeRunner:
    def run(self, world, policy, planner, dataset, case, output, callables, budget=50, goal_offset=25):
        output=Path(output); output.mkdir(parents=True,exist_ok=True)
        trace=[]; actual={}; native_reset=world.reset; native_get=world._get_actions; native_run=world._run
        def reset(seed=None,options=None):
            return native_reset(seed=case['environment_seed'],options=options)
        def get_actions():
            if not trace:
                env=world.envs.envs[0].unwrapped
                actual['initial_state']=np.asarray(env._get_obs(),dtype=float).tolist()
                actual['goal_state']=np.asarray(env.goal_state,dtype=float).tolist()
            actions=native_get()
            actual['last_action']=np.asarray(actions).copy()
            return actions
        def run_loop(*args,on_step=None,**kwargs):
            def record(w):
                state=np.asarray(w.infos['state'])[0].reshape(-1).copy()
                trace.append({'state':state,'action':actual['last_action'][0].copy(),
                              'reward':float(np.asarray(w.rewards).reshape(-1)[0]),
                              'terminated':bool(w.terminateds[0]),'truncated':bool(w.truncateds[0])})
                if on_step is not None: on_step(w)
            return native_run(*args,on_step=record,**kwargs)
        world.reset=reset; world._get_actions=get_actions; world._run=run_loop
        begin=time.perf_counter()
        try:
            metrics=world.evaluate(dataset=dataset,episodes_idx=[case['episode_id']],start_steps=[case['start_step']],
                                   goal_offset=goal_offset,eval_budget=budget,callables=callables,video=None)
            success=bool(metrics['episode_successes'][0])
            if not trace: raise RuntimeError('No environment steps recorded')
            goal=np.asarray(actual['goal_state']); final=trace[-1]['state']
            angle=abs(goal[4]-final[4])%(2*math.pi)
            record=dict(case,schema_version=1,protocol='lewm_native_algorithms_single_case_seeded_v1',success=success,
                        score=sum(x['reward'] for x in trace),score_definition='sum_native_environment_reward_negative_state_distance',
                        coverage_score=None,coverage_missing_reason='Not exported by native task; success uses position and angle',
                        steps=len(trace),plan_time=sum(x['plan_time'] for x in planner.events),
                        plan_time_scope='synchronized_CEM_solve_only_excludes_policy_preprocessing_and_environment',
                        policy_and_environment_time=time.perf_counter()-begin,model_calls=dict(planner.model.calls),
                        mpc_iterations=len(planner.events),env_terminated=any(x['terminated'] for x in trace),
                        env_truncated=any(x['truncated'] for x in trace),
                        failure_reason=None if success else ('env_truncated' if trace[-1]['truncated'] else 'eval_budget_exhausted'),
                        initial_state=actual['initial_state'],goal_state=actual['goal_state'],final_state=final.tolist(),
                        position_error=float(np.linalg.norm(goal[:4]-final[:4])),angle_error_deg=float(min(angle,2*math.pi-angle)*180/math.pi),
                        replan_control_steps=25,action_block=5,history_len=policy.cfg.history_len)
            for key in ['initial_state','goal_state']:
                record[key+'_sha256']=hashlib.sha256(np.asarray(record[key],dtype='<f8').tobytes()).hexdigest()
            np.savez_compressed(output/'trajectory.npz',states=np.stack([np.asarray(actual['initial_state'])]+[x['state'] for x in trace]),
                                environment_actions=np.stack([x['action'] for x in trace]),goal_state=goal,
                                rewards=np.array([x['reward'] for x in trace]),terminated=np.array([x['terminated'] for x in trace]),
                                truncated=np.array([x['truncated'] for x in trace]))
            (output/'planner_events.json').write_text(json.dumps(planner.events,indent=2)+'\n')
            (output/'result.json').write_text(json.dumps(record,indent=2)+'\n')
            return record
        finally:
            world.reset=native_reset;world._get_actions=native_get;world._run=native_run
