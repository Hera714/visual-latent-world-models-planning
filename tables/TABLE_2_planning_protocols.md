# TABLE_2_planning_protocols

| model | protocol | protocol_class | evaluated_tasks_per_checkpoint | official_successes | official_historical_success_rate | self_trained_successes | self_trained_historical_success_rate | unified_id_success | formal_ood_success |
|---|---|---|---|---|---|---|---|---|---|
| DINO-WM | custom_bounded_mpc | historical adapted-task evaluation / custom bounded MPC | 100 | 87 | 0.87 | 76 | 0.76 | N/A | N/A |
| LeWM | lewm_common_task_goal25_budget75_native_planner | historical adapted-task evaluation / LeWM native CEM wrapper | 20 | 17 | 0.85 | 1 | 0.05 | N/A | N/A |
| JEPA-WMs | jepa_taskaligned_goal25_budget75_nativeplanner | historical adapted-task evaluation / JEPA-WMs native planning wrapper | 20 | 15 | 0.75 | N/A | N/A | N/A | N/A |

Full fields, provenance identifiers, units and limitations: companion CSV/JSON.

Historical adapted-task protocols are not a fair model leaderboard. N/A means unexecuted or unavailable. Oracle scores use privileged future truth. Top-5 means Success Coverage.
