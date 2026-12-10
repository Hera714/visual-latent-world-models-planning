"""JEPA-WMs native contracts: raw observations and time-major action suffixes."""
import os
class ModelAdapter:
    def __init__(self, model):
        self.encode=model.encode
        self.unroll=model.unroll
    def encode_obs(self, obs, act=True): return self.encode(obs,act=act)
    def predict_next(self, context, action):
        if action.shape[0]!=1: raise ValueError('predict_next requires one time step')
        return self.unroll(context,act_suffix=action)
    def predict_rollout(self, context, act_suffix=None, debug=False):
        return self.unroll(context,act_suffix=act_suffix,debug=debug)
    @staticmethod
    def load_checkpoint(loader, **kwargs): return loader(**kwargs)

class PlannerAdapter:
    """Agent owns goal encoding, model and planner; preserve its execution path."""
    def __init__(self, native_act): self.native_act=native_act
    def plan(self, *args, **kwargs): return self.native_act(*args,**kwargs)
