import os
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.adapters.dino import ModelAdapter,PlannerAdapter
from src.eval.episode_runner import EpisodeRunner

class FakeModel:
    def encode_obs(self,x): return x+1
    def predict(self,x): return x*2
    def rollout(self,obs_0,act): return obs_0+act

class Tests(unittest.TestCase):
    def test_captured_methods_do_not_recurse(self):
        m=FakeModel(); adapter=ModelAdapter(m); m.encode_obs=adapter.encode_obs
        self.assertEqual(m.encode_obs(2),3)
        self.assertEqual(adapter.predict_next(3),6)
        self.assertEqual(adapter.predict_rollout(2,3),5)
    def test_checkpoint_arguments(self):
        self.assertEqual(ModelAdapter.load_checkpoint(lambda *a:a,'p','c',5,'cpu'),('p','c',5,'cpu'))
    def test_planner_receives_same_inputs(self):
        class Planner:
            def plan(self,**kw): return kw
        self.assertEqual(PlannerAdapter(Planner()).plan('s','g'),dict(obs_0='s',obs_g='g',actions=None))
    def test_runner_executes_final_eval_on_planned_actions(self):
        class Action:
            def detach(self): return self
        action=Action()
        class Evaluator:
            def eval_actions(self,a,lengths,**kw):
                assert a is action and lengths==[5] and kw['filename']=='output_final'
                return {'success_rate':1},[True],None,None
        class Workspace:
            obs_0='s'; obs_g='g'; gt_actions=None; debug_dset_init=False; evaluator=Evaluator()
        class Planner:
            def plan(self,start,goal,actions):
                assert (start,goal,actions)==('s','g',None)
                return action,[5]
        logs,timing=EpisodeRunner().run(Workspace(),Planner(),lambda:None)
        self.assertEqual(logs,{'success_rate':1}); self.assertGreaterEqual(timing['plan_time'],0)

if __name__=='__main__': unittest.main()
