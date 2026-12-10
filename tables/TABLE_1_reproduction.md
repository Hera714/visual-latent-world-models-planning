# TABLE_1_reproduction

| model | checkpoint | phase | protocol | protocol_class | episodes | successes | success_rate |
|---|---|---|---|---|---|---|---|
| DINO-WM | official | formal_mpc3_v1 | custom_bounded_mpc | historical adapted-task evaluation / custom bounded MPC | 100 | 87 | 0.87 |
| DINO-WM | self-trained | formal_mpc3_v1 | custom_bounded_mpc | historical adapted-task evaluation / custom bounded MPC | 100 | 76 | 0.76 |
| DINO-WM | official | smoke_mpc3_v1 | custom_bounded_mpc | historical adapted-task evaluation / custom bounded MPC | 20 | 15 | 0.75 |
| DINO-WM | self-trained | smoke_mpc3_v1 | custom_bounded_mpc | historical adapted-task evaluation / custom bounded MPC | 20 | 14 | 0.7 |
| DINO-WM | official | validation_mpc3_v1 | custom_bounded_mpc | historical adapted-task evaluation / custom bounded MPC | 50 | 45 | 0.9 |
| DINO-WM | self-trained | validation_mpc3_v1 | custom_bounded_mpc | historical adapted-task evaluation / custom bounded MPC | 50 | 42 | 0.84 |
| LeWM | official | common_smoke20_v1 | lewm_common_task_goal25_budget75_native_planner | historical adapted-task evaluation / LeWM native CEM wrapper | 20 | 17 | 0.85 |
| LeWM | self-trained | common_smoke20_v1 | lewm_common_task_goal25_budget75_native_planner | historical adapted-task evaluation / LeWM native CEM wrapper | 20 | 1 | 0.05 |
| JEPA-WMs | official | smoke_reference_v1 | jepa_taskaligned_goal25_budget75_nativeplanner | historical adapted-task evaluation / JEPA-WMs native planning wrapper | 20 | 15 | 0.75 |

Full fields, provenance identifiers, units and limitations: companion CSV/JSON.

Historical adapted-task protocols are not a fair model leaderboard. N/A means unexecuted or unavailable. Oracle scores use privileged future truth. Top-5 means Success Coverage.
