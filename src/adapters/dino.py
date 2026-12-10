"""DINO-WM tensor contracts remain those of the upstream model."""
import os
class ModelAdapter:
    def __init__(self, model):
        self.encode = model.encode_obs
        self.predict = model.predict
        self.rollout = model.rollout

    def encode_obs(self, preprocessed_obs):
        return self.encode(preprocessed_obs)

    def predict_next(self, latent_history):
        return self.predict(latent_history)

    def predict_rollout(self, obs_0, act):
        return self.rollout(obs_0=obs_0, act=act)

    @staticmethod
    def load_checkpoint(loader, path, cfg, action_repeat, device):
        return loader(path, cfg, action_repeat, device)


class PlannerAdapter:
    """The upstream planner already owns the model and action constraints."""
    def __init__(self, planner):
        self.planner = planner

    def plan(self, start, goal, actions=None):
        return self.planner.plan(obs_0=start, obs_g=goal, actions=actions)
