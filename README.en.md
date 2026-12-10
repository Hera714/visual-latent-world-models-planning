# Visual Latent World Models for Generalizable Planning

[简体中文](README.md) | **English**

How well do visual latent world models support goal-conditioned planning, and what fails when a planner does not reach its goal? This Push-T study connects **world-model training and adaptation, multi-step prediction evaluation, and planning failure diagnosis** in a compact, reproducible evidence release.

DINO-WM and LeWM are the main study models; JEPA-WMs supplies an official-checkpoint reference. The central diagnostic examines the same **80 fixed candidate banks**: successful candidates exist in **42/80** banks, while model scoring selects one in **13/80**. This identifies both limited candidate coverage and missed successful candidates within the released banks, and motivates examining prediction and goal-metric alignment together.

The repository includes project adapters, instrumented training/evaluation wrappers, modular search and objective components, cached measurements, and CPU analysis. Upstream architectures are credited to their authors. The title names the research direction; the evidence does not establish generalizable planning or a new state-of-the-art method.

![Actual Push-T fixed-bank observations: initial, intermediate, final and goal](docs/assets/pusht_val003_fixed_bank.png)

Historical `W8_primary / val_003 / id` example using the **self-trained DINO-WM cov100 last checkpoint** (10,000 updates). The first three columns contain saved actual simulator execution observations at t=0/5/25; the last column is the goal. These are not predicted RGB frames. Model Top-1 (top row, candidate 42) fails; the privileged Physical Oracle (middle, candidate 63) and known reference actions (bottom) succeed. Selected for maximum physical regret, this illustrates a scoring miss rather than its frequency or a deployable improvement. Missing intermediate frames were not fabricated. See [provenance and hashes](docs/assets/pusht_val003_provenance.json) and [experiment records](data/ranking_metrics.json).

## Key highlights

### A. World Model Training and Adaptation

- Adapted DINO-WM and LeWM to the project workflow and instrumented an official JEPA-WMs checkpoint for reference evaluation.
- Completed **10,000 optimizer updates each** for DINO and LeWM. DINO uses a frozen DINOv2 encoder, micro-batch 8 with accumulation 4 (effective batch 32), and no decoder. LeWM jointly learns its encoder/predictor from scratch with prediction loss plus **0.09 SIGReg**.
- Retained historical configurations, loss curves, checkpoint identities and protocol records. JEPA was not self-trained; the 10,000-update runs are not completed official 100-epoch reproductions.

### B. Multi-step Prediction Evaluation

- Evaluated cached DINO and LeWM predictions at **H = 1, 3, 5, 10, 20** model steps with history length 3, using **30 correlated windows / 10 proxy source groups**.
- Compared free rollout with true-history one-step prediction at the corresponding forecast time. Free-rollout error grows with horizon within each model; native latent MSE scales do not support cross-architecture ranking.
- Examined a physical Probe and the association between prediction errors and candidate-ranking outcomes. The Probe failed validation/internal-test acceptance gates, so reliable physical rollout ADE/FDE remains N/A.

### C. Planning Failure Diagnosis

- Analyzed **80 banks × 32 candidates = 2,560 dependent candidates**, grouped into **40 paired proxy source groups** across ID and translated-layout conditions.
- Recomputed terminal physical success, costs, selected indices, coverage, and Oracle diagnostics from a compact raw archive.
- Retained **248 Stage C episode records** and CPU synthetic checks for CEM, MPPI, gradient search and objective components. These components support inspection and testing; they do not constitute validated planning improvements.

## Core diagnostic: coverage and selection in the same banks

| Diagnostic | Successful banks | What it measures |
|---|---:|---|
| **Candidate Coverage** | **42/80** | At least one of the 32 retained candidates satisfies terminal physical success |
| **Model Top-1** | **13/80** | Physical success of the candidate selected by predicted model cost |
| **Real Latent Oracle Top-1** | **32/80** | Selection using encoded real future observations and the latent goal metric |
| **Physical Oracle Top-1** | **42/80** | Selection using actual terminal physical outcomes; equals coverage here |

![Fixed-bank diagnostic: Model Top-1 13/80, Real Latent Oracle 32/80, Physical Oracle 42/80](figures/04_oracle_ranking.png)

**A. Candidate coverage.** In **38/80** banks, none of the retained candidates succeeds. Reranking those same candidates cannot recover a successful trajectory.

**B. Candidate selection.** In **29/42** banks that contain a successful candidate, the model does not select it. This is an observed selection failure, which can reflect prediction error, goal-metric alignment and their interaction. It does not attribute all misses to a single defective objective.

**C. Oracle interpretation.** Replacing predicted futures with encoded real futures raises Top-1 to 32/80, while physical-outcome ranking reaches 42/80. These comparisons diagnose prediction and latent-to-physical goal-metric gaps within the fixed banks; they are not a strict causal decomposition. Both Oracles require privileged future truth, cannot be deployed as planners, and do not demonstrate a method improvement.

These are historical fixed-bank selection results, not 80 model-only closed-loop episodes. Bank generation included simulator mean checks and success early stopping; the retained 32 candidates are posterior samples, not complete per-iteration CEM logs. Candidates and paired banks are dependent, and proxy groups are not fully verified original demonstration lineages. Error bars retain archived source-stratified bootstrap intervals. See [results and limitations](docs/results_and_limitations.md).

## CPU reproduction

**Reproduce the released analysis without GPU, model weights, or simulator access.** Python 3.10+ is recommended. From the checkout root, install the CPU dependencies and run:

```bash
python -m pip install -r requirements.txt
python scripts/rebuild_tables.py
python scripts/analyze_fixed_banks.py
python scripts/plot_figures.py
python scripts/validate_release.py
```

| Command | Output / verification |
|---|---|
| `rebuild_tables.py` | 31 CSV views and four Markdown main tables from frozen JSON |
| `analyze_fixed_banks.py` | Raw-state success/cost checks; 13/32/42 Top-1, 38 coverage failures, 29 selection misses and source-equal RMS statistics |
| `plot_figures.py` | Seven figure families, each in PNG and SVG |
| `validate_release.py` | Data/view consistency, source hashes, local Markdown links, Python syntax, file-size and blocked-file checks; refreshed validation and inventory reports |

This path uses released caches and performs no learned-model inference or simulator calls. It retains archived confidence intervals rather than independently resampling them. Historical GPU training/evaluation additionally requires external code, datasets, checkpoints and compatible model environments; the CPU path does not recreate every historical experiment. See [reproduction details and optional CPU synthetic tests](docs/reproduction.md).

## Historical planning results: separate adaptation protocols

| Model | Official checkpoint | Self-trained checkpoint | Historical evaluation scope |
|---|---:|---:|---|
| DINO-WM | 87/100 | 76/100 | Adapted tasks; `custom_bounded_mpc`, at most 3 MPC rounds |
| LeWM | 17/20 | 1/20 | Common-task smoke evaluation; native CEM wrapper |
| JEPA-WMs | 15/20 | N/A | Official checkpoint; native planning wrapper with image decoder |

These results document separate adaptation workflows and **do not form a fair three-model leaderboard**. Observations, history lengths, execution/termination rules, decoder use and compute budgets differ. DINO uses RGB plus agent proprioception; LeWM uses RGB. W4 checkpoints, W6 self-trained checkpoints and the later DINO cov100 checkpoint have distinct identities. Unified ID/OOD scores and comparable latency remain N/A. See [experiment protocols](docs/experiment_protocol.md) and [methodology](docs/methodology.md).

## Additional findings and limitations

- Stage C contains 120 screening, 16 combination, 64 development and 48 seed-held-out episode records. Original, smoothness and progress each achieved **0/16** on the new-seed tasks. Development-set gains did not establish a planning-success improvement; the held-out results have now been viewed.
- The physical Probe failed validation and internal-test gates. Its decoding errors are not physical dynamics prediction errors, and its predictions cannot serve as future ground truth.
- Action RMS had weak retrospective physical-cost correlation (**Spearman ≈ 0.07656**) and near-chance failure discrimination (**AUROC ≈ 0.52068**, defined on 42 mixed-label banks / 33 valid proxy groups). A deployable risk-aware planner was not established.
- Formal multi-type closed-loop OOD evaluation, a fair shared-protocol three-model comparison, controlled episode-coverage training, and independently confirmed planning improvements remain unexecuted or unvalidated. Translated-layout bank analysis alone does not establish OOD planning generalization.

## Repository guide

Current entry points are organized by model and function. See [path migration](docs/path_migration.md) for old-to-new paths, hashes and evidence boundaries. Historical W4/W6/Stage C protocol identities remain unchanged.

| Path | Role |
|---|---|
| `experiments/dino_wm_planning/` | Historical DINO adaptation and bounded-MPC evaluation wrappers |
| `experiments/lewm_planning/` | LeWM adaptation, native CEM and common-task evaluation wrappers |
| `experiments/jepa_wms_reference/` | Official JEPA checkpoint reference instrumentation |
| `experiments/latent_rollout/` | Frozen-window preparation, native extraction and multi-step/Probe diagnostics |
| `planning_search/` | Modular search/objectives, frozen exploratory grid and synthetic component tests |
| `src/adapters/`, `src/eval/` | Project model adapters and episode execution interfaces |
| `reproduction_prepare/` | Historical GPU training/export launchers with external prerequisites |
| `scripts/` | Supported CPU table, raw-bank, figure and release-validation workflow |
| `configs/` | Sanitized historical training/planning configurations and protocol summary |
| `data/` | Compact measurements, raw candidate banks, manifests and training curves |
| `tables/`, `figures/` | Four main tables, nine appendices and seven PNG/SVG figure families |
| `reports/` | Source/output hashes, validation receipts and versioned baseline evidence |
| `docs/` | Methodology, protocols, reproduction, results/limitations and upstream attribution |

Full Stage C GPU orchestration is not bundled. MPPI, gradient search and robust reranking remain exploratory components without a validated equal-compute success advantage.

## Attribution and licensing

Upstream sources: [DINO-WM](https://github.com/gaoyuezhou/dino_wm), [LeWM](https://github.com/lucas-maes/le-wm), and [JEPA-WMs](https://github.com/facebookresearch/jepa-wms). Audited revisions and usage details are listed in [upstream sources](docs/upstream_sources.md).

DINO-WM and LeWM upstream code use MIT licenses. JEPA-WMs uses CC BY-NC 4.0 with additional third-party notices. The two DINO reference extracts in `planning_search/original_*_source.py` retain their MIT attribution. Upstream repositories, model weights and full datasets are not vendored.

There is **no blanket MIT license** over this mixed-source release. Original project additions and generated analysis are provided for inspection with all rights reserved pending an explicit licensing decision; upstream-derived material retains its upstream terms. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md). Dataset and checkpoint access/licensing must be handled separately.
