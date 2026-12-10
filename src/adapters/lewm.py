"""LeWM-specific contracts; preserve native JEPA and stable-worldmodel CEM."""
import os
import time

class ModelAdapter:
    def __init__(self, model):
        self.model=model
        self._encode=model.encode; self._predict=model.predict; self._rollout=model.rollout
        self.calls={'encode_batches':0,'predict_batches':0,'rollout_batches':0,'candidate_sequences':0}

    def encode_obs(self, info):
        """Native preprocessed dict, pixels (B,T,C,H,W); native return includes emb."""
        self.calls['encode_batches']+=1
        return self._encode(info)

    def predict_next(self, embeddings, action_embeddings):
        """Native predict returns predictions for the input history, not just its last token."""
        self.calls['predict_batches']+=1
        return self._predict(embeddings,action_embeddings)

    def predict_rollout(self, info, action_sequence, history_size=3):
        """Pixels (B,S,T,C,H,W), normalized grouped actions (B,S,H,A)."""
        self.calls['rollout_batches']+=1
        self.calls['candidate_sequences']+=int(action_sequence.shape[0])*int(action_sequence.shape[1])
        return self._rollout(info,action_sequence,history_size=history_size)

    def install(self):
        self.model.encode=self.encode_obs
        self.model.predict=self.predict_next
        self.model.rollout=self.predict_rollout

    def restore(self):
        self.model.encode=self._encode; self.model.predict=self._predict; self.model.rollout=self._rollout

    @staticmethod
    def load_checkpoint(loader, name, device):
        model=loader(name).to(device).eval()
        model.requires_grad_(False)
        return ModelAdapter(model)


class PlannerAdapter:
    """Owns the native solver/model, retains normalization and action buffers in policy."""
    def __init__(self, solver, model_adapter, synchronize=lambda:None):
        self.solver=solver; self.model=model_adapter; self.sync=synchronize
        self._solve=solver.solve; self.events=[]

    def plan(self, start, goal=None, init_action=None):
        info=dict(start)
        if goal is not None: info['goal']=goal
        if 'goal' not in info: raise ValueError('Goal missing from prepared info')
        before=dict(self.model.calls)
        self.sync(); begin=time.perf_counter()
        output=self._solve(info,init_action=init_action)
        self.sync()
        calls={k:self.model.calls[k]-before[k] for k in before}
        self.events.append({'plan_time':time.perf_counter()-begin,'model_calls':calls,
                            'cem_candidate_batches':calls['rollout_batches'],
                            'configured_iterations':self.solver.n_steps,
                            'num_samples':self.solver.num_samples,'topk':self.solver.topk})
        return output

    def install(self):
        self.solver.solve=lambda info_dict,init_action=None:self.plan(info_dict,init_action=init_action)

    def restore(self): self.solver.solve=self._solve
