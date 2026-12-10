# Reproduction

## Supported and executed CPU path

From the repository root, install `requirements.txt`, then run:

```bash
python scripts/rebuild_tables.py
python scripts/analyze_fixed_banks.py
python scripts/plot_figures.py
python scripts/validate_release.py
```

The first script exports 31 CSV views and four Markdown main tables from frozen JSON. The second recomputes final-state success labels, physical costs, selected candidate indices, the 13/32/42 Top-1 counts, 38 coverage failures, 29 scoring misses and source-equal RMS statistics. The third regenerates seven PNG/SVG figure families from the CSV exports. The fourth verifies data, derived files, hashes, local Markdown links, basic source syntax, release size and blocked file patterns.

This path requires no checkpoints, dataset download, CUDA, renderer or simulator. It rebuilds analysis views and selected raw-data diagnostics. It does not recreate every historical experiment. Archived 10,000-resample source-bootstrap confidence intervals are retained, not falsely described as independently recomputed. The compact raw bank does not contain all rendered observations or every CEM candidate.

`reports/VALIDATION.json` and `reports/FIXED_BANK_RECOMPUTED.json` record actual completed checks. Source hashes are in `reports/SOURCE_MANIFEST.json`; output inventory is in `reports/RELEASE_MANIFEST.json`. The first release's manifest and validation receipt are preserved byte-for-byte in `reports/baselines/initial_release_manifest_915885e.json` and `reports/baselines/initial_validation_915885e.json`; they describe commit `915885ed0ed188930a3b9a15e3642064e749c7a7`, not the current documentation. `reports/README_REFRESH_VALIDATION.json` records the documentation refresh's CPU rerun and invariant checks. Archive identifiers refer to excluded historical evidence and need not resolve locally. The [functional path migration](path_migration.md) and `reports/path_rename_manifest.json` connect initial source paths and hashes to the current implementation; the initial source manifest remains unchanged.

## Optional synthetic component checks

Install `requirements-dev.txt` and run:

```bash
python -B -m unittest discover -s planning_search -p 'tests_search.py' -v
python -B -m unittest discover -s planning_search -p 'tests_objectives.py' -v
```

These use CPU synthetic tensors and toy objective functions. They verify shapes, temporal action representations, gradients, random-number contracts and baseline objective consistency. They do not execute a learned world model or establish scientific planning performance. The DINO reference objective extract is included under its upstream MIT license; the original CEM extract is comparison source, not an independently runnable native planner.

## Historical GPU workflows: external prerequisites

No GPU workflow was executed during release preparation. Obtain upstream repositories at the revisions in [upstream sources](upstream_sources.md), use their documented compatible environments, and acquire datasets/checkpoints under the respective terms. These assets are intentionally excluded. The CPU dependency list is not a complete cross-model GPU environment lockfile.

Set `PROJECT_ROOT` to this checkout's absolute path. External code is expected under `external/dino_wm`, `external/le-wm` and `external/jepa-wms`. Native modules also expect their dependency packages. Use separate model environments to avoid conflicting `train`, `datasets` and other native imports.

Training launchers:

```bash
export PROJECT_ROOT=/absolute/path/to/visual-latent-world-models-planning
export DINO_PYTHON=/path/to/dino/environment/bin/python
export LEWM_PYTHON=/path/to/lewm/environment/bin/python
bash reproduction_prepare/train_dino.sh
bash reproduction_prepare/train_lewm.sh
```

These are real training commands, not CPU checks. They start 10,000-update training by default and require the original data layout: DINO Push-T data under `data/`; LeWM HDF5 under `lewm_storage/datasets/pusht_expert_train.h5`. Copy the included `configs/planning/plan_pusht_local.yaml` into the external DINO checkout's `conf/` directory before W5 evaluation. This file is a sanitized snapshot of the actual historical native planning configuration. Sanitized historical configurations under `configs/training/` are provenance snapshots; interpolated root paths must be resolved in the restored environment. Full datasets, checkpoints and other generated model/export configurations still need to be restored separately.

Historical W5 wrapper contracts:

| Entry | Relevant arguments / requirements |
|---|---|
| `experiments/dino_wm_planning/run.py` | `--split smoke/validation/formal --model official/trained/both --output NEW_DIR`; defaults 3 MPC rounds, 300 samples, 30 elites, 30 CEM steps; `--manifest` and `--limit` supported |
| `experiments/lewm_planning/run.py` | `--split --model --output`, optional `--case-dataset --manifest --iterations --limit`; common-task history needs explicit `--eval-budget 75` |
| `experiments/jepa_wms_reference/run.py` | `--split --output`, optional `--limit --prepare-only --resume`; no `--model`; optional `--manifest` and `--base-config`; default task selection reads DINO experiment manifests |

W5 DINO expects official/latest and trained/best model folders under `runs/reproduction/dino_pair_v1/models/outputs/`. LeWM expects exported paired model folders and its packed common-case dataset. JEPA requires its official checkpoint, native configs, decoder and simulator environment. Empty/new output directory rules and checkpoint hashing are intentional. The lightweight release does not include every packed task dataset, historical run artifact, environment lockfile or native generated config, so the wrappers are retained as inspectable/restorable implementations, not a verified one-command GPU reproduction.

Frozen W6 manifests are included under `data/manifests/rollout_and_probes/`. W6 `prepare.py` and `extract.py` implement frozen-window preparation and paired native extraction. They require the original Push-T observations, states and actions, upstream environments and paired checkpoint exports. Its H3 tabulation is obtained from cached full error sequences; the older `dino_rollout.py` diagnostic omits H3 from its own initial list. Released final W6 JSON/CSV is the supported CPU input.

Stage C search/objective modules are independently testable with synthetic evaluators. Full Stage C GPU orchestration and all task-generation artifacts are intentionally not bundled. Recreating the 248 historical runs requires the original archived environment/evidence, rather than inventing missing inputs. MPPI and gradient search have no validated equal-compute success advantage.

## Compact raw bank schema

`P0_COMPACT_RAW.npz` is loaded with `allow_pickle=False`. Arrays include 80x32x25x2 control actions, normalized 80x32x5x10 chunks, three sampled physical states per candidate, goals, boolean success labels, predicted/real-latent costs, reference-action/state diagnostics and a pool-order string array. Only the last sampled state is used for the released terminal success checks. Reference arrays are privileged offline diagnostics, not available deployment inputs.

JSON sanitization replaces private machine roots with `archive://project/` identifiers. Scientific numeric values and raw NPZ bytes are retained. Histories, checkpoint identities, source dependence, already-viewed tests and N/A results remain documented.
