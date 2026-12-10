# Visual Latent World Models for Generalizable Planning

A reproducible Push-T research project on visual representations, action-conditioned prediction, candidate ranking, and goal-conditioned planning. DINO-WM and LeWM are the main study models; JEPA-WMs provides an official-checkpoint reference.

**Status: completed research with bounded evidence and negative improvement results.** The title describes the research direction; this project does not establish generalizable planning or a new state-of-the-art method.

## What this repository contributes

- Project-specific model adapters, instrumented training/evaluation wrappers, and modular action-search/objective implementations.
- A compact, hash-traceable evidence release: historical protocol tables, cached multi-step prediction errors, 80 fixed candidate banks, and 248 Stage C evaluation records.
- CPU-only statistical checks, regenerated CSV/Markdown tables, and seven PNG/SVG figures, without downloading weights or starting a simulator.
- Explicit separation of prediction error, candidate coverage, scoring failures, privileged Oracle diagnostics, and failed method improvements.

Upstream world-model architectures are credited to their respective authors. This repository contains adaptations and analysis; it is not an independent implementation of all three architectures.

## Main findings

| Diagnostic | Result | Interpretation |
|---|---:|---|
| Model Top-1 on fixed banks | 13/80 | Historical bank selection, not 80 model-only closed-loop episodes |
| Real Latent Oracle Top-1 | 32/80 | Uses encoded real future observations; privileged diagnostic |
| Physical Oracle / candidate coverage | 42/80 | Uses real future physical outcomes; privileged diagnostic |
| Banks with no successful candidate | 38/80 | Coverage failure within the retained 32 candidates |
| Model misses in successful banks | 29/42 | Scoring failure coexists with coverage limitations |
| Original / smoothness / progress on seed-held-out tasks | 0/16 each | No validated success-rate improvement |

The banks contain 2,560 dependent candidates from 40 proxy source groups. Their historical generation included simulator mean checks and success early stopping. The retained 32 candidates per bank are posterior samples, not all candidates from every CEM iteration. Source-group lineage across datasets is not fully established.

![Fixed-bank Oracle ranking](figures/04_oracle_ranking.png)

Cached free-rollout errors grow with horizon within both DINO-WM and LeWM. Native latent MSE scales are not comparable across architectures. A physical Probe failed validation and internal-test acceptance gates. Action RMS had weak retrospective association with physical cost (approximately 0.07656) and near-chance failure AUROC (approximately 0.52068); a deployable risk-aware planner was not established.

## Historical planning results: separate protocols

| Model | Official checkpoint | Self-trained checkpoint | Actual scope |
|---|---:|---:|---|
| DINO-WM | 87/100 | 76/100 | Historical adapted tasks; `custom_bounded_mpc`, at most 3 MPC rounds |
| LeWM | 17/20 | 1/20 | Historical common-task smoke evaluation; native CEM wrapper |
| JEPA-WMs | 15/20 | N/A | Official checkpoint; native planning wrapper and image decoder retained |

These rows are **not a fair three-model leaderboard** or complete official-protocol reproductions. Observations, history lengths, execution/termination rules, decoder use, and compute budgets differ. DINO uses RGB plus agent proprioception; LeWM uses RGB. Unified ID/OOD scores and comparable latency remain N/A.

DINO and LeWM self-training each ran for **10,000 optimizer updates**, not 100 completed epochs. DINO used micro-batch 8 and accumulation 4 (effective batch 32), a frozen encoder and no decoder. LeWM used prediction loss with 0.09 SIGReg and trained encoder/predictor from scratch. The W4 checkpoints and the later DINO cov100 checkpoint are distinct.

## CPU reproduction

Python 3.10+ is recommended. From the checkout root:

```bash
python -m venv .venv
# Activate the environment using your operating system's normal command.
python -m pip install -r requirements.txt
python scripts/rebuild_tables.py
python scripts/analyze_fixed_banks.py
python scripts/plot_figures.py
python scripts/validate_release.py
```

The workflow uses only released caches. It does not train a model, load a checkpoint, invoke CUDA, or start a simulator. Archived confidence intervals are retained rather than silently replaced with newly sampled intervals. See [reproduction](docs/reproduction.md) for exact boundaries and optional synthetic component tests.

## Repository guide

| Path | Contents |
|---|---|
| `docs/` | Methodology, protocols, reproduction, results/limitations, source attribution |
| `src/adapters/`, `src/eval/` | Project model and episode adapters |
| `week5_dino/`, `week5_lewm/`, `week5_jepa/` | Historical instrumented task/evaluation wrappers |
| `reproduction_prepare/` | Training/export wrappers and launch scripts; external prerequisites required |
| `week6_rollout/` | Historical extraction and multi-step diagnostic implementations |
| `stage_c/` | CEM, MPPI, gradient search, objectives, frozen exploratory grid and synthetic tests |
| `configs/` | Sanitized historical training configurations and protocol summary |
| `data/` | Compact cached measurements, candidate banks, training curves |
| `tables/`, `figures/` | Four main tables, nine appendices, seven figure families |
| `reports/` | Source/output hashes and actual CPU validation results |

MPPI, gradient search and robust reranking are exploratory components, not validated winning methods. The historical GPU wrappers require separately obtained datasets, checkpoints, upstream code, and compatible environments; this release does not claim a fresh end-to-end GPU rerun.

Read [methodology](docs/methodology.md), [experiment protocols](docs/experiment_protocol.md), [results and limitations](docs/results_and_limitations.md), [reproduction](docs/reproduction.md), and [upstream sources](docs/upstream_sources.md).

## Attribution and licensing

DINO-WM and LeWM upstream code use MIT licenses. JEPA-WMs uses CC BY-NC 4.0 with additional third-party notices. Upstream repositories and model weights are not vendored here. The two DINO reference extracts in `stage_c/original_*_source.py` retain their MIT attribution through [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md) and the included license text.

There is no blanket MIT license over this mixed-source release. Original project additions and generated analysis are provided for inspection with all rights reserved pending an explicit licensing decision; upstream-derived material retains its upstream terms. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). Dataset and checkpoint access/licensing must be handled separately.
