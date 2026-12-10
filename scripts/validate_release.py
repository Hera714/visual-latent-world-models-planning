"""Validate the compact release on CPU without importing GPU wrappers."""
import ast
import csv
import hashlib
import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    checks = {}
    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(name)
    files = [p for p in BASE.rglob('*') if p.is_file() and '.git' not in p.relative_to(BASE).parts and '__pycache__' not in p.parts]
    check('no_file_over_10MiB', all(p.stat().st_size < 10 * 1024 * 1024 for p in files))
    forbidden_suffixes = {'.pth', '.pt', '.ckpt', '.safetensors', '.pem', '.key', '.h5', '.hdf5', '.zip', '.exe', '.dll', '.log'}
    check('no_weights_credentials_binaries_or_full_dataset', all(p.suffix.lower() not in forbidden_suffixes for p in files))
    check('no_personal_job_materials', all(not re.search(r'resume|interview|简历|面试', p.relative_to(BASE).as_posix(), re.I) for p in files))
    patterns = [r'-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----', r'gh[pousr]_[A-Za-z0-9]{20,}', r'github_pat_[A-Za-z0-9_]{20,}', r'(?i)(?:api[_-]?key|password|access[_-]?token)\s*[=:]\s*["\'][^"\'\s]{8,}["\']', r'connect\.[a-z]+\.seetacloud\.com', r'C:[/\\]Users[/\\]Administrator', r'/autodl-fs/', r'/root/envs/']
    sensitive = []
    syntax_errors = []
    broken = []
    upstream_notice_links = []
    for p in files:
        if p.suffix in {'.py', '.md', '.json', '.csv', '.yaml', '.yml', '.sh', '.txt'} or p.name in {'LICENSE', '.gitignore'}:
            text = p.read_text(encoding='utf-8-sig')
            # The validator's regex literals are rules, not leaked source data.
            if p != Path(__file__).resolve():
                for pattern in patterns:
                    if re.search(pattern, text):
                        sensitive.append(p.relative_to(BASE).as_posix())
            if p.suffix == '.py':
                try:
                    ast.parse(text, filename=p.name)
                except SyntaxError:
                    syntax_errors.append(p.relative_to(BASE).as_posix())
            if p.suffix == '.md':
                for target in re.findall(r'\]\(([^)]+)\)', text):
                    if re.match(r'https?://|mailto:|archive://|#', target):
                        continue
                    target = target.split('#')[0]
                    resolved = (p.parent / target).resolve()
                    generated_reports = {(BASE / 'reports/VALIDATION.json').resolve(), (BASE / 'reports/RELEASE_MANIFEST.json').resolve()}
                    if target and not resolved.exists() and resolved not in generated_reports:
                        if p.relative_to(BASE).as_posix() == 'third_party/licenses/JEPA-WMs-THIRD-PARTY-LICENSES.md':
                            upstream_notice_links.append(target)
                        else:
                            broken.append([p.relative_to(BASE).as_posix(), target])
    check('no_sensitive_patterns_or_machine_roots', not sensitive)
    check('python_sources_parse', not syntax_errors)
    if broken:
        print(json.dumps({'broken_links': broken}, indent=2))
    check('markdown_local_links_resolve', not broken)
    view_count = 0
    for folder in ['data', 'tables', 'tables/appendix']:
        for p in (BASE / folder).glob('*.json'):
            rows = json.loads(p.read_text(encoding='utf-8'))
            with p.with_suffix('.csv').open(encoding='utf-8-sig', newline='') as handle:
                reader = csv.DictReader(handle)
                csv_rows = list(reader)
                fields = reader.fieldnames
            check('csv_rows_' + p.stem, len(rows) == len(csv_rows))
            for row, cr in zip(rows, csv_rows):
                for key in fields:
                    value = row.get(key)
                    expected = 'N/A' if value is None else json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
                    check('csv_values_' + p.stem, cr[key] == expected)
            view_count += 1
    t2 = json.loads((BASE / 'tables/TABLE_2_planning_protocols.json').read_text())
    check('one_row_per_model', len(t2) == 3 and len({r['model'] for r in t2}) == 3)
    check('historical_counts', [(r['official_successes'], r['self_trained_successes']) for r in t2] == [(87, 76), (17, 1), (15, None)])
    t3 = json.loads((BASE / 'tables/TABLE_3_mechanisms.json').read_text())
    check('score_column_in_every_mechanism_row', all('score' in r for r in t3))
    records = json.loads((BASE / 'data/planning_method_evaluations.json').read_text())
    check('planning_method_248_records', len(records) == 248)
    for method in ['original', 'combo_action_planner', 'combo_objective_planner']:
        rows = [r for r in records if r['stage'] == 'independent' and r['method_id'] == method]
        check('heldout_0of16_' + method, len(rows) == 16 and sum(bool(r['success']) for r in rows) == 0)
    check('seven_png_and_svg_families', len(list((BASE / 'figures').glob('*.png'))) == 7 and len(list((BASE / 'figures').glob('*.svg'))) == 7)
    check('four_markdown_main_tables', len(list((BASE / 'tables').glob('TABLE_*.md'))) == 4)
    bank = json.loads((BASE / 'reports/FIXED_BANK_RECOMPUTED.json').read_text())
    check('fixed_bank_raw_recomputation_passed', bank['success_labels_recomputed'] and bank['candidate_costs_and_selected_indices_match'])
    for name, key in [('TABLE_SOURCES.json', 'input_sha256'), ('FIGURE_SOURCES.json', 'csv_sha256')]:
        report = json.loads((BASE / 'reports' / name).read_text())
        check('source_hashes_' + name, all(sha(BASE / rel) == digest for rel, digest in report[key].items()))
    # SOURCE_MANIFEST is immutable evidence of the initial release. A versioned
    # migration maps its old paths/hashes to the current implementation, without
    # presenting edited wrappers as the code that produced historical results.
    migration = json.loads((BASE / 'reports/path_rename_manifest.json').read_text())
    moved = {r['old_path']: r for r in migration['files']}
    check('migration_paths_unique', len(moved) == len(migration['files']) and len({r['new_path'] for r in moved.values()}) == len(moved))
    generated_text = {f'tables/TABLE_{name}.md' for name in ['1_reproduction', '2_planning_protocols', '3_mechanisms', '4_method_ablation']} | {'reports/FIXED_BANK_RECOMPUTED.json'}
    check('migration_regeneration_scope', all((not r.get('regenerated_by_cpu_workflow', False) or (r['new_path'].startswith('figures/') and r['new_path'].endswith(('.png', '.svg')))) and (not r.get('sha256_lf') or r['new_path'] in generated_text) for r in moved.values()))
    mismatches = []
    for row in moved.values():
        path = BASE / row['new_path']
        if not path.is_file():
            mismatches.append(row['new_path'])
        elif row['sha256_after'] is None or row.get('regenerated_by_cpu_workflow', False):
            continue
        elif row.get('sha256_lf'):
            if hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != row['sha256_lf']:
                mismatches.append(row['new_path'])
        elif sha(path) != row['sha256_after']:
            mismatches.append(row['new_path'])
    if mismatches:
        print(json.dumps({'migration_hash_mismatches': mismatches}, indent=2))
    check('migration_current_hashes', not mismatches)
    check('frozen_assets_preserved', all(r['sha256_before'] == r['sha256_after'] for r in moved.values() if r['historical_frozen_asset']))
    source = json.loads((BASE / 'reports/SOURCE_MANIFEST.json').read_text())
    check('selected_source_release_hashes', all(r['path'] in moved and moved[r['path']]['sha256_before'] == r['release_sha256'] and sha(BASE / moved[r['path']]['new_path']) == moved[r['path']]['sha256_after'] for r in source))
    check('third_party_notices_retained', all((BASE / p).exists() for p in ['LICENSE', 'THIRD_PARTY_NOTICES.md', 'third_party/licenses/DINO-WM-MIT.txt', 'third_party/licenses/LeWM-MIT.txt', 'third_party/licenses/JEPA-WMs-CC-BY-NC-4.0.txt']))
    result = {'passed': all(checks.values()), 'checks': checks, 'verbatim_upstream_notice_links_refer_to_external_repository': upstream_notice_links, 'csv_views': view_count, 'file_count_before_validation_reports': len(files), 'bytes_before_validation_reports': sum(p.stat().st_size for p in files),
              'new_learned_model_calls': 0, 'new_simulator_calls': 0, 'gpu_workflows_executed': False,
              'limitations': ['Pattern scan is not a guarantee of absence of all secrets.', 'Historical GPU workflows not rerun.', 'Archived bootstrap intervals retained.', 'No blanket open-source license granted.']}
    (BASE / 'reports/VALIDATION.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    inventory = []
    for p in sorted(BASE.rglob('*')):
        if p.is_file() and '.git' not in p.relative_to(BASE).parts and '__pycache__' not in p.parts and p.name != 'RELEASE_MANIFEST.json':
            inventory.append({'path': p.relative_to(BASE).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha(p)})
    (BASE / 'reports/RELEASE_MANIFEST.json').write_text(json.dumps({'files': inventory, 'self_excluded': True}, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'checks'}, indent=2))

if __name__ == '__main__':
    main()
