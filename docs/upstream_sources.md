# Upstream sources and attribution

| Upstream | Audited revision | License | Project use |
|---|---|---|---|
| [DINO-WM](https://github.com/gaoyuezhou/dino_wm) | `0a9492fa12044b852ae9e001cc74604b79c8bb0c` | MIT, copyright (c) 2025 gaoyuezhou | Frozen visual encoder/predictor route; native modules imported by adapters; two reference extracts for comparison |
| [LeWM](https://github.com/lucas-maes/le-wm) | `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac` | MIT, copyright (c) 2026 Lucas Maes | Native training/model/planning imported by project wrappers |
| [JEPA-WMs](https://github.com/facebookresearch/jepa-wms) | `13cf1d9c7e476f53c17714d2e0f1dc239a883ce0` | CC BY-NC 4.0, plus upstream third-party notices | Official checkpoint reference with project instrumentation; no upstream repository vendored |

Official links are used even where historical clones used a mirror. No upstream weight files, full repositories or third-party dataset trajectories are included.

`planning_search/original_cem_source.py` and `planning_search/original_objective_source.py` are DINO-WM reference extracts retained with the original MIT notice in `third_party/licenses/DINO-WM-MIT.txt`. The former is comparison source, not a standalone importable native planner; the latter is used by synthetic equivalence checks. Other project wrappers may adapt upstream interfaces; their use remains subject to upstream and dependency terms.

JEPA project wrappers (`experiments/jepa_wms_reference/`) instrument/import the external implementation; they do not relicense JEPA-WMs. The CC BY-NC text and third-party notices are retained for clarity. Noncommercial restrictions and any applicable model/data terms continue to apply when obtaining or using upstream assets.

`reports/SOURCE_MANIFEST.json` records source hashes and release hashes for selected local/remote assets. Published copies replace private absolute roots with explicit environment configuration or archive identifiers. `archive://project/...` paths denote historical evidence excluded from this compact release, not files promised to exist in this checkout. Sanitized JSON scientific values are preserved; CSV and Markdown views are regenerated from those JSON files.

The verbatim JEPA third-party notice contains relative links to source files and LICENSE in the upstream repository; those upstream files are intentionally not vendored. These references are recorded separately by the release validator and are resolved against the JEPA upstream revision above.

The project-root directory had no historical Git repository. The new release history begins with this packaging work; it does not fabricate training commits or replace the audited upstream revisions.
