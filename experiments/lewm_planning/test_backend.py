import os
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.adapters.lewm import ModelAdapter,PlannerAdapter
from src.eval.lewm_runner import EpisodeRunner
from make_cases import select_cases

class Model:
    def encode(self,info): return dict(info,emb='encoded')
    def predict(self,emb,act): return (emb,act)
    def rollout(self,info,actions,history_size=3):
        self.encode(info);self.predict('e','a')
        return dict(info,predicted_emb='future')

class Tests(unittest.TestCase):
    def test_cases_disjoint_bounded_and_repeatable(self):
        lengths=[100]*200;offsets=[100*i for i in range(200)]
        cases=select_cases(lengths,offsets,excluded=[0,1,2])
        self.assertEqual(cases,select_cases(lengths,offsets,excluded=[0,1,2]))
        self.assertEqual([len(cases[k]) for k in ['smoke','validation','formal']],[20,50,100])
        episodes=[c['episode_id'] for rows in cases.values() for c in rows]
        self.assertEqual(len(episodes),len(set(episodes)))
        self.assertTrue(not set(episodes)&{0,1,2})
        for rows in cases.values():
            for c in rows:
                self.assertLess(c['start_step']+25,100)
                self.assertEqual(c['row_index'],offsets[c['episode_id']]+c['start_step'])
    def test_install_routes_internal_calls_and_restores(self):
        m=Model(); a=ModelAdapter(m); a.install()
        self.assertEqual(m.rollout({},np.zeros((1,7,5,10)))['predicted_emb'],'future')
        self.assertEqual(a.calls,dict(encode_batches=1,predict_batches=1,rollout_batches=1,candidate_sequences=7))
        a.restore();m.encode({});self.assertEqual(a.calls['encode_batches'],1)

    def test_solver_keeps_output_and_counts_actual_candidates(self):
        m=Model();adapter=ModelAdapter(m);adapter.install()
        class Solver:
            n_steps=2;num_samples=7;topk=2
            def solve(self,info,init_action=None):
                for _ in range(2):m.rollout(info,np.zeros((1,7,5,10)))
                return {'actions':'unchanged'}
        solver=Solver();p=PlannerAdapter(solver,adapter);p.install()
        self.assertEqual(solver.solve({'pixels':'start','goal':'goal'}),{'actions':'unchanged'})
        self.assertEqual(p.events[0]['model_calls']['candidate_sequences'],14)
        self.assertEqual(p.events[0]['cem_candidate_batches'],2)
        with self.assertRaises(ValueError):p.plan({})
        p.restore();adapter.restore()

    def test_runner_records_real_flags_actions_and_forced_seed(self):
        class World:
            def __init__(self):
                self.envs=types.SimpleNamespace(envs=[types.SimpleNamespace(unwrapped=types.SimpleNamespace(_get_obs=lambda:np.zeros(7),goal_state=np.ones(7)))])
            def reset(self,seed=None,options=None):self.seed=seed
            def _get_actions(self):return np.ones((1,2))
            def _run(self,on_step=None,**kw):
                self._get_actions()
                self.infos={'state':np.ones((1,1,7))};self.rewards=np.array([-2.])
                self.terminateds=np.array([True]);self.truncateds=np.array([False]);on_step(self)
            def evaluate(self,**kw):
                self.reset();self._run(on_step=lambda w:None)
                return {'episode_successes':[True]}
        world=World();planner=types.SimpleNamespace(events=[],model=types.SimpleNamespace(calls={}))
        policy=types.SimpleNamespace(cfg=types.SimpleNamespace(history_len=1))
        with tempfile.TemporaryDirectory() as path:
            r=EpisodeRunner().run(world,policy,planner,None,dict(environment_seed=123,episode_id=1,start_step=0),path,[])
            self.assertEqual(world.seed,123);self.assertTrue(r['env_terminated']);self.assertFalse(r['env_truncated'])
            self.assertEqual(r['score'],-2);self.assertEqual(r['steps'],1)
            with np.load(Path(path)/'trajectory.npz') as t:
                self.assertEqual(t['environment_actions'].shape,(1,2))
            self.assertEqual(len(json.loads((Path(path)/'result.json').read_text())['initial_state_sha256']),64)

if __name__=='__main__':unittest.main()
