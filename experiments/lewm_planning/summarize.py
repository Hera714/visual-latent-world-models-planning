import os
import argparse,csv,json,math
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'experiments/dino_wm_planning'))
from report import cluster_ci,quantile

def main():
    p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();root=Path(a.run)
    rows=[json.loads(x) for x in (root/'episodes.jsonl').read_text().splitlines()];stats=[]
    if len({(x['model'],x['case_id']) for x in rows})!=len(rows):raise ValueError('Duplicate cases')
    for model in sorted({x['model'] for x in rows}):
        rs=[x for x in rows if x['model']==model];ok=[x for x in rs if x.get('success') is not None]
        times=[x['plan_time'] for x in ok];ci=cluster_ci([dict(x,episode_id=x.get('source_episode_id',x['episode_id'])) for x in ok])
        stats.append(dict(model=model,n=len(rs),valid=len(ok),successes=sum(x['success'] for x in ok),
                          success_rate=sum(x['success'] for x in ok)/len(ok) if ok else None,
                          cluster_ci_low=ci[0],cluster_ci_high=ci[1],mean_plan_time=sum(times)/len(times) if times else None,
                          p50_plan_time=quantile(times,.5),p95_plan_time=quantile(times,.95),
                          mean_steps=sum(x['steps'] for x in ok)/len(ok) if ok else None,
                          mean_mpc_iterations=sum(x['mpc_iterations'] for x in ok)/len(ok) if ok else None,
                          mean_model_rollout_calls=sum(x['model_calls']['rollout_batches'] for x in ok)/len(ok) if ok else None,
                          mean_candidate_sequences=sum(x['model_calls']['candidate_sequences'] for x in ok)/len(ok) if ok else None))
    check=json.loads((root/'pair_check.json').read_text())
    if check['state_mismatches']:raise ValueError('Pair mismatch')
    (root/'summary.json').write_text(json.dumps(dict(models=stats,pair_check=check,limitation='Training-source evaluation, not held-out generalization'),indent=2)+'\n')
    with (root/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
    print(json.dumps(stats,indent=2))

if __name__=='__main__':main()
