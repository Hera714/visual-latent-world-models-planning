"""Summarize completed case records and check paired reconstructed states."""
import os
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

def same(a,b):
    return len(a)==len(b) and all(math.isclose(x,y,rel_tol=1e-6,abs_tol=1e-5) for x,y in zip(a,b))

def main():
    p=argparse.ArgumentParser(); p.add_argument('run_dir'); args=p.parse_args()
    root=Path(args.run_dir); rows=[json.loads(line) for line in (root/'episodes.jsonl').read_text().splitlines() if line.strip()]
    models=defaultdict(list); pairs=defaultdict(dict)
    for r in rows:
        models[r['model']].append(r); pairs[r['case_id']][r['model']]=r
    out={'models':{},'pair_check':{'paired_cases':0,'state_mismatch_cases':[]},
         'note':'Window-level descriptive statistics; windows within one source episode are dependent.'}
    for model, rs in models.items():
        ok=[r for r in rs if r.get('success') is not None]
        def avg(key):
            vals=[r[key] for r in ok if r.get(key) is not None]
            return sum(vals)/len(vals) if vals else None
        out['models'][model]={'attempted':len(rs),'valid':len(ok),'successes':sum(r['success'] for r in ok),
            'success_rate':avg('success'),'mean_plan_and_final_eval_seconds':avg('plan_and_final_eval_seconds'),
            'mean_mpc_iterations':avg('mpc_iterations'),'mean_cem_rollout_calls':avg('cem_rollout_calls'),
            'mean_candidate_sequences':avg('candidate_sequences')}
    for cid, by_model in pairs.items():
        if 'official' in by_model and 'trained' in by_model:
            a,b=by_model['official'],by_model['trained']
            if a.get('success') is None or b.get('success') is None: continue
            out['pair_check']['paired_cases']+=1
            if not all(same(a[k],b[k]) for k in ('initial_state','goal_state')):
                out['pair_check']['state_mismatch_cases'].append(cid)
    (root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
    if out['pair_check']['state_mismatch_cases']: raise SystemExit('Paired target mismatch; do not compare.')
if __name__=='__main__': main()
