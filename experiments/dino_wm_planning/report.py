"""CPU-only descriptive stats, trajectory-cluster bootstrap and budget-point tables."""
import os
import argparse
import csv
import json
import math
from pathlib import Path
import random
from collections import defaultdict

def quantile(xs,p):
    xs=sorted(xs)
    if not xs: return None
    i=(len(xs)-1)*p; lo=int(i); hi=math.ceil(i)
    return xs[lo]+(xs[hi]-xs[lo])*(i-lo)

def cluster_ci(rows, seed=20261202, replicates=5000):
    groups=defaultdict(list)
    for r in rows: groups[r['episode_id']].append(float(r['success']))
    if len(groups)<2: return [None,None]
    groups=list(groups.values()); rng=random.Random(seed); values=[]
    for _ in range(replicates):
        sample=[v for g in rng.choices(groups,k=len(groups)) for v in g]
        values.append(sum(sample)/len(sample))
    return [quantile(values,.025),quantile(values,.975)]

def main():
    p=argparse.ArgumentParser(); p.add_argument('runs',nargs='+'); p.add_argument('--out',required=True)
    a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    results=[]; paired=[]
    for name in a.runs:
        rows=[json.loads(x) for x in (Path(name)/'episodes.jsonl').read_text().splitlines() if x.strip()]
        keys=[(x['model'],x['case_id'],x.get('planner_seed')) for x in rows]
        if len(keys)!=len(set(keys)): raise ValueError('Duplicate rows: '+name)
        for model in sorted({x['model'] for x in rows}):
            rs=[x for x in rows if x['model']==model]; ok=[x for x in rs if x.get('success') is not None]
            time_key='plan_time' if all(x.get('plan_time') is not None for x in ok) else 'plan_and_final_eval_seconds'
            ts=[x[time_key] for x in ok if x.get(time_key) is not None]
            ci=cluster_ci(ok)
            r=dict(run=name,model=model,cem_max_iterations=ok[0].get('cem_max_iterations') if ok else None,
                   cem_samples=ok[0].get('cem_samples') if ok else None,
                   n_attempted=len(rs),n_valid=len(ok),n_source_episodes=len({x['episode_id'] for x in ok}),
                   successes=sum(x['success'] for x in ok),success_rate=sum(x['success'] for x in ok)/len(ok) if ok else None,
                   cluster_ci_low=ci[0],cluster_ci_high=ci[1],time_scope=time_key,
                   mean_seconds=sum(ts)/len(ts) if ts else None,p50_seconds=quantile(ts,.5),p95_seconds=quantile(ts,.95),
                   mean_cem_rollout_calls=sum(x.get('cem_rollout_calls',0) for x in ok)/len(ok) if ok else None,
                   mean_candidate_sequences=sum(x.get('candidate_sequences',0) for x in ok)/len(ok) if ok else None)
            results.append(r)
        official={(x['case_id'],x.get('planner_seed')):x for x in rows if x['model']=='official'}
        differences=[]; both=official_only=trained_only=neither=0
        for t in rows:
            if t['model']!='trained' or t.get('success') is None: continue
            o=official.get((t['case_id'],t.get('planner_seed')))
            if o is None or o.get('success') is None: continue
            if any(len(o[k])!=len(t[k]) or any(abs(x-y)>1e-5 for x,y in zip(o[k],t[k])) for k in ['initial_state','goal_state']):
                raise ValueError('Paired start/goal mismatch')
            differences.append(dict(episode_id=t['episode_id'],success=float(t['success'])-float(o['success'])))
            both+=bool(t['success'] and o['success']); official_only+=bool(o['success'] and not t['success'])
            trained_only+=bool(t['success'] and not o['success']); neither+=bool(not t['success'] and not o['success'])
        if differences:
            ci=cluster_ci(differences)
            paired.append(dict(run=name,n=len(differences),trained_minus_official=sum(x['success'] for x in differences)/len(differences),
                               cluster_ci_low=ci[0],cluster_ci_high=ci[1],both_success=both,official_only=official_only,trained_only=trained_only,both_fail=neither))
    with (out/'table_id.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    if paired:
        with (out/'table_paired.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(paired[0])); w.writeheader(); w.writerows(paired)
    (out/'STATISTICS.md').write_text('Trajectory-cluster percentile bootstrap, 5000 resamples, seed=20261202. Window-weighted success rate. Only 7 source trajectories per v1 split; coverage is limited and the CI is descriptive. Repeated planner seeds are retained within source clusters. Do not interpret planning calls as FLOPs or compare mixed timing scopes. Budget curves require separate completed runs per budget, not retrospective truncation.\n')
    print(json.dumps(results,indent=2))

if __name__=='__main__': main()
