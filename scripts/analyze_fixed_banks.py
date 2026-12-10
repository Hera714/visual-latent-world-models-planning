"""Recompute fixed-bank point estimates from compact raw states/costs on CPU."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, rankdata

BASE = Path(__file__).resolve().parents[1]

def load(name):
    return json.loads((BASE / name).read_text(encoding='utf-8'))

def main():
    path = BASE / 'data/raw/P0_COMPACT_RAW.npz'
    with np.load(path, allow_pickle=False) as archive:
        a = {k: archive[k] for k in archive.files}
    assert a['success'].shape == (80, 32)
    assert a['actions'].shape == (80, 32, 25, 2)
    assert a['normalized'].shape == (80, 32, 5, 10)
    assert np.isfinite(a['actions']).all() and np.isfinite(a['normalized']).all()
    # Float64 subtraction matches the archived scientific cost calculation.
    d = a['states'][:, :, -1, :5].astype(np.float64) - a['goal'][:, None, :5].astype(np.float64)
    position = np.linalg.norm(d[:, :, :4], axis=-1)
    angle = np.abs(np.arctan2(np.sin(d[:, :, 4]), np.cos(d[:, :, 4])))
    physical = np.maximum(position / 20, angle / (np.pi / 9))
    success = (position < 20) & (angle < np.pi / 9)
    np.testing.assert_array_equal(success, a['success'])
    manifest = load('data/raw/pool_manifest.json')['pools']
    by_key = {(r['dataset'], r['case_id'], r['condition']): r for r in manifest}
    rankings = load('data/ranking_metrics.json')
    candidate_rows = load('data/candidate_ranking.json')
    candidate_groups = defaultdict(list)
    for row in candidate_rows:
        candidate_groups[(row['dataset'], row['case_id'], row['condition'])].append(row)
    metrics = {(r['dataset'], r['case_id'], r['condition'], r['score']): r for r in rankings if r['score'] in ['model', 'real_latent_oracle', 'physical_oracle']}
    scores = {'model': a['predicted_cost'], 'real_latent_oracle': a['real_latent_cost'], 'physical_oracle': physical}
    totals = {s: 0 for s in scores}
    top5 = 0
    rms_stats = []
    for i, label in enumerate(a['pool_order']):
        key = tuple(str(label).split('/'))
        assert key in by_key
        rows = sorted(candidate_groups[key], key=lambda r: r['candidate_index'])
        assert len(rows) == 32
        np.testing.assert_allclose(physical[i], [r['physical_cost'] for r in rows], rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(a['predicted_cost'][i], [r['predicted_total'] for r in rows], rtol=1e-12)
        np.testing.assert_allclose(a['real_latent_cost'][i], [r['real_latent_cost'] for r in rows], rtol=1e-12)
        for score_name, values in scores.items():
            order = np.argsort(values[i], kind='stable')
            selected = int(order[0])
            metric = metrics[(*key, score_name)]
            assert rows[selected]['candidate_index'] == metric['selected_candidate_index']
            assert bool(success[i, selected]) == bool(metric['top1_success'])
            totals[score_name] += int(success[i, selected])
            if score_name == 'model':
                top5 += int(success[i, order[:5]].any())
        rms = np.array([r['action_rms'] for r in rows])
        rho = float(spearmanr(rms, physical[i]).statistic)
        failure = ~success[i]
        n1, n0 = int(failure.sum()), int((~failure).sum())
        auc = float((rankdata(rms)[failure].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None
        rms_stats.append((key, by_key[key]['source_group'], rho, auc))
    coverage = int(success.any(axis=1).sum())
    assert totals == {'model': 13, 'real_latent_oracle': 32, 'physical_oracle': 42}
    assert coverage == 42 and top5 == 20
    risk = {}
    for index, name in [(2, 'rms_spearman_physical_cost'), (3, 'rms_failure_auroc')]:
        groups = defaultdict(list)
        for record in rms_stats:
            if record[index] is not None:
                groups[(record[0][0], record[1])].append(record[index])
        risk[name] = {'estimate': float(np.mean([np.mean(v) for v in groups.values()])), 'valid_source_groups': len(groups), 'valid_pools': sum(r[index] is not None for r in rms_stats)}
        archived = next(r for r in load('data/rms_risk_summary.json') if r['dataset'] == 'all' and r['metric'] == name)
        np.testing.assert_allclose(risk[name]['estimate'], archived['estimate'], atol=1e-7, rtol=1e-7)
    result = {'raw_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'pools': 80, 'candidates': 2560, 'proxy_source_groups': 40,
              'success_labels_recomputed': True, 'candidate_costs_and_selected_indices_match': True,
              'top1_success_counts': totals, 'model_top5_success_coverage': top5, 'successful_banks': coverage,
              'banks_without_success': 80 - coverage, 'model_misses_in_successful_banks': coverage - totals['model'],
              'rms_source_equal': risk, 'confidence_intervals': 'Archived stratified source-bootstrap intervals retained; not independently resampled by this script.',
              'scope': 'Historical simulator-assisted posterior banks; privileged Oracles; dependent samples; no new inference.',
              'new_model_calls': 0, 'new_simulator_calls': 0}
    (BASE / 'reports/FIXED_BANK_RECOMPUTED.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
