# Functional path migration

This is an engineering-only migration from commit `2042a23ed976f446628a4762be6a2aa1fcddca97`. It does not rerun experiments, change success criteria, relabel candidates, change checkpoints or revise scientific results. The industrial-world-model repository is outside its scope.

## Current paths

| Previous path | Current path |
|---|---|
| `week5_dino/` | `experiments/dino_wm_planning/` |
| `week5_lewm/` | `experiments/lewm_planning/` |
| `week5_jepa/` | `experiments/jepa_wms_reference/` |
| `week6_rollout/` | `experiments/latent_rollout/` |
| `stage_c/` | `planning_search/` |
| `data/manifests/w6/` | `data/manifests/rollout_and_probes/` |
| `data/stage_c_episode_records.json` / `.csv` | `data/planning_method_evaluations.json` / `.csv` |
| `data/w7_translated_layout.json` / `.csv` | `data/translated_layout_evaluation.json` / `.csv` |
| `figures/06_stage_c_ablation.png` / `.svg` | `figures/06_planning_method_ablation.png` / `.svg` |

Short entry names such as `run.py`, `worker.py` and `analyze.py` remain inside explicit functional directories. Model observation contracts, budgets and historical protocol IDs are unchanged. Updated license notices only correct the locations of the two unmodified DINO reference extracts; license grants and upstream license texts are unchanged.

## Reproduction and tests

The supported CPU workflow remains:

```bash
python scripts/rebuild_tables.py
python scripts/analyze_fixed_banks.py
python scripts/plot_figures.py
python scripts/validate_release.py
```

Synthetic checks now use:

```bash
python -B -m unittest discover -s planning_search -p 'tests_search.py' -v
python -B -m unittest discover -s planning_search -p 'tests_objectives.py' -v
```

Model-specific offline tests can be discovered with `-s experiments/dino_wm_planning`, `-s experiments/lewm_planning`, and `-s experiments/jepa_wms_reference`. Run each directory in a separate Python process because historical scripts use local module names such as `runtime` and `make_cases`.

Historical GPU entry points now live in `experiments/`; they still require external code, datasets and weights. The migration checks only CPU code and mock interfaces, not fresh GPU reproduction. Existing optional budget configurations and packed datasets that were never bundled remain external prerequisites.

## Historical paths and explicit overrides

Untracked server artifacts under `runs/week5_dino/`, `runs/week5_lewm/`, `runs/week6_rollout/`, `reports/week6/` and checkpoint registries are not renamed. Defaults continue to read the original artifacts. Paths supplied explicitly are used as given:

- `experiments/lewm_planning/pack_common_cases.py --reference-records OLD_EPISODES_JSONL`: explicitly selects the existing DINO reference records for common-task packing.
- `experiments/latent_rollout/replay.py --source OLD_RUN --output REPLAY_ROOT`: source contains `episodes.jsonl`; output appends the backend directory.
- `experiments/latent_rollout/ranking.py --replay-root REPLAY_ROOT --output REPORT_DIR`: reads that backend's replay cache.
- `experiments/latent_rollout/extract.py --input-cache OLD_WINDOW_CACHE --output NEW_EXTRACTION`: reuses existing frozen input windows.
- `experiments/latent_rollout/prepare.py --manifest-dir MANIFEST_DIR --input-cache CACHE_DIR --audit-output AUDIT_JSON`: explicit preparation outputs; preparation still requires original data and is not part of CPU release checks.
- `experiments/latent_rollout/metadata.py --output REPORT_DIR`: explicit metadata report location.
- `experiments/jepa_wms_reference/run.py --manifest FROZEN_JSON --base-config OLD_NATIVE_YAML --output NEW_RUN`: restores historical task/config inputs. DINO and LeWM runners retain their existing `--manifest` / `--output` options.

Do not run these restoration commands merely to validate the directory migration: several invoke models or the simulator. Archived `archive://project/...` paths are provenance identifiers, not promised checkout files.

## Hash and evidence policy

[The migration manifest](../reports/path_rename_manifest.json) records every baseline tracked file, its old/current path, before/after SHA256, whether it is frozen evidence, and its engineering treatment. Moved raw JSON/CSV, frozen task manifests, figures, upstream extracts and license texts retain their exact content hashes. Current wrappers may change to repair imports, root discovery and explicit path options; their new hashes identify an engineering revision, not historical execution.

The original `reports/SOURCE_MANIFEST.json` remains byte-for-byte unchanged. Its hashes describe the initial release. The validator resolves each old path through the migration manifest, first verifies the recorded historical hash, and then checks the current content hash. Frozen assets must have identical before/after hashes. Modified wrappers are explicitly classified as current implementation updates. CI checks every non-null migration after-hash before regeneration. Figure rows explicitly marked `regenerated_by_cpu_workflow` retain the committed historical image hash; after plotting, platform-dependent rendering bytes may differ, so the validator checks their source hashes and CI checks their structure instead of requiring renderer-byte identity. This exception is restricted to PNG/SVG under `figures/`. Four regenerated Markdown tables and `FIXED_BANK_RECOMPUTED.json` also record `sha256_lf`: after regeneration only, CRLF/LF line endings are normalized before content hashing. Their committed bytes still undergo the exact inventory and migration checks before regeneration; raw data and all other frozen assets receive exact-byte checks.

`reports/baselines/` retains both initial-release receipts unchanged and byte-for-byte copies of the immediately preceding inventory, validation, table-source and figure-source reports. Newly generated `TABLE_SOURCES.json` and `FIGURE_SOURCES.json` identify current paths, while current `VALIDATION.json` and `RELEASE_MANIFEST.json` cover the migrated release. These generated reports have null after-hashes in the migration manifest to avoid circular report hashing; the current release inventory covers their actual bytes. The migration manifest itself is excluded from its own file inventory and covered by `RELEASE_MANIFEST.json`.

After migration, the README Oracle chart received a presentation-only revision: unfilled bars with `#74a9c5` outlines and three blue hatches, no embedded footer, and tight margins. Its current hashes and the plotting script hash are recorded in the manifest; the baseline hashes remain available and the two revised images are no longer classified as byte-frozen. Values, labels and confidence intervals are unchanged.

Historical evidence strings inside data records, configuration provenance, source manifests and scientific figure captions retain W4/W6/Stage C identifiers. They are not blindly replaced. Original source revisions and checkpoint hashes remain authoritative. No Git history is rewritten and no original experiment is represented as rerun.
