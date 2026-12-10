"""Per-case execution, retaining upstream MPC/CEM and final evaluation."""
import os
import time

class EpisodeRunner:
    def run(self, workspace, planner_adapter, synchronize):
        synchronize()
        begin = time.perf_counter()
        actions, lengths = planner_adapter.plan(
            workspace.obs_0, workspace.obs_g,
            workspace.gt_actions if workspace.debug_dset_init else None)
        synchronize()
        plan_time = time.perf_counter() - begin
        begin = time.perf_counter()
        logs, successes, obs, states = workspace.evaluator.eval_actions(
            actions.detach(), lengths, save_video=True, filename='output_final')
        synchronize()
        return logs, {'plan_time': plan_time,
                      'plan_time_scope': 'upstream_planner_including_internal_simulator_evaluation_and_rendering',
                      'final_eval_time': time.perf_counter() - begin}
