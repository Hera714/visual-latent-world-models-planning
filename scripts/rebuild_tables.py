"""CPU-only CSV and Markdown export from frozen, sanitized JSON results.

This rebuilds table views; it does not rerun historical model experiments or
recompute archived bootstrap confidence intervals.
"""
import csv
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
COLUMNS = {
    'TABLE_1_reproduction': ['model', 'checkpoint', 'phase', 'protocol', 'protocol_class', 'episodes', 'successes', 'success_rate'],
    'TABLE_2_planning_protocols': ['model', 'protocol', 'protocol_class', 'evaluated_tasks_per_checkpoint', 'official_successes', 'official_historical_success_rate', 'self_trained_successes', 'self_trained_historical_success_rate', 'unified_id_success', 'formal_ood_success'],
    'TABLE_3_mechanisms': ['section', 'model', 'condition', 'score', 'metric', 'estimate', 'sample_count'],
    'TABLE_4_method_ablation': ['stage', 'method', 'n', 'successes', 'block_position_error_px', 'block_angle_error_rad', 'planning_seconds'],
}

def cell(value):
    if value is None:
        return 'N/A'
    return json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)

def main():
    inputs = {}
    exported = 0
    for folder in ['data', 'tables', 'tables/appendix']:
        for path in sorted((BASE / folder).glob('*.json')):
            rows = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(rows, list) or not rows:
                raise ValueError(f'Expected nonempty record list: {path.name}')
            inputs[path.relative_to(BASE).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
            keys = list(dict.fromkeys(k for row in rows for k in row))
            with path.with_suffix('.csv').open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=keys)
                writer.writeheader()
                writer.writerows({k: cell(row.get(k)) for k in keys} for row in rows)
            if path.stem in COLUMNS:
                cols = COLUMNS[path.stem]
                lines = ['# ' + path.stem, '', '| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
                lines += ['| ' + ' | '.join(cell(row.get(k)).replace('|', '\\|').replace('\n', ' ') for k in cols) + ' |' for row in rows]
                lines += ['', 'Full fields, provenance identifiers, units and limitations: companion CSV/JSON.', '',
                          'Historical adapted-task protocols are not a fair model leaderboard. N/A means unexecuted or unavailable. Oracle scores use privileged future truth. Top-5 means Success Coverage.']
                path.with_suffix('.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
            exported += 1
    (BASE / 'reports').mkdir(exist_ok=True)
    (BASE / 'reports/TABLE_SOURCES.json').write_text(json.dumps({'tables': exported, 'input_sha256': inputs, 'new_model_calls': 0, 'new_simulator_calls': 0}, indent=2) + '\n', encoding='utf-8')
    print(f'Exported {exported} CSV views and four Markdown master tables.')

if __name__ == '__main__':
    main()
