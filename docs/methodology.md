# Methodology

The study connects four operations: encode a visual observation, predict future latent states under candidate actions, compare predicted outcomes with a goal, and execute selected controls. It distinguishes representation readout, prediction fidelity, action coverage and goal-score alignment instead of attributing every failure to one mechanism.

## Model roles

DINO-WM uses frozen DINOv2 spatial patch features and an action-conditioned predictor, with agent proprioception supplied separately. LeWM jointly learns its encoder and predictor from RGB using prediction loss plus SIGReg. JEPA-WMs is an official-checkpoint reference using its native planning wrapper. All underlying architectures are upstream work; this project contributes adapters, instrumented experiments, diagnostic analysis and bounded search/objective explorations.

## Action and success contracts

In the main DINO diagnostics, 25 consecutive two-dimensional control vectors are reshaped into five model actions of dimension 10 at frameskip 5. This groups consecutive controls; it does not repeat a single action five times.

For final state and goal ordered `[agent_x, agent_y, block_x, block_y, angle, ...]`, success requires the L2 norm of the first four coordinate differences to be below 20 pixels, and the absolute shortest circular angle difference to be below pi/9. The physical diagnostic cost is the maximum of these two errors divided by their thresholds. It is below 1 exactly when the task succeeds. Native reward, coverage and velocity-inclusive distances are not substitute success definitions.

## Prediction diagnostics

W6 uses 30 correlated windows from 10 proxy source groups with history 3, frameskip 5, and horizons 1, 3, 5, 10 and 20. Free rollout conditions on the initial history and uses autoregressive predictions. A teacher value at horizon H is a single-step prediction conditioned on real history at that corresponding time; it is not an H-step accumulated teacher-forced error.

Each model is evaluated in its native representation. Cross-architecture latent MSE values cannot establish which architecture is better. W6 self-trained checkpoints and cov100 are not interchangeable; cov100 uses history 1.

## Fixed-bank diagnosis

P0 retains 80 banks with 32 candidate action sequences each: W8 primary (10 paired proxy sources), W9 development (15), and W9 check (15), each under ID and translated-layout conditions. The retained banks were historically generated with simulator mean checks and success early stopping. They are not a pure model-only CEM trajectory log.

Three rankings are evaluated on the same actions:

1. Model: predicted future latent goal cost.
2. Real Latent Oracle: encoded real future observations under the same latent goal metric.
3. Physical Oracle: real final physical state under the task success cost.

Both Oracles use unavailable future truth. They diagnose gaps; they are not deployable planners or success-rate improvements. Top-5 Success Coverage means that at least one of the first five candidates succeeds; it does not mean an agent can identify that candidate without extra information.

Source-grouped statistics preserve condition pairing and stratify bootstrap resampling within datasets. Candidates and windows are not treated as independent episodes. Proxy lineage, including independence across W8 and W9, remains uncertain. The release preserves archived intervals and rebuilds point estimates from compact raw data.

## Exploratory methods and negative results

The Stage C components implement terminal/multi-time latent objectives, modality and patch weighting, action smoothness, held/linear/cubic parameterizations, correlated noise, CEM, MPPI, gradient optimization and local robust reranking. Alternative optimizers have different forward/backward budgets. Their existence in code is not evidence of a winning method.

A frozen selection procedure progressed from screening to combinations and development, then evaluated Original CEM, action smoothness and temporal progress on 16 new-seed tasks. All three achieved 0/16. The effective final planner remained CEM; the planner part of promoted combination names was identity. A physical Probe failed acceptance gates, so Probe-based physical planning was not validated.
