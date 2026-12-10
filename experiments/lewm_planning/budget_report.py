"""Pool seeds within source episodes; output curve points and paired budget changes."""
import os
import argparse,csv,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'experiments/dino_wm_planning'))
from report import cluster_ci,quantile

def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('directory');a=p.parse_args();root=Path(a.directory)
    cfg=json.loads((Path(__file__).resolve().parents[2]/'configs/eval/lewm_budget.json').read_text())
    data={}
    for budget in cfg['iterations']:
        rows=[]
        for offset in cfg['planner_seed_offsets']:
            folder=root/f'iterations{budget}_seedoffset{offset}'
            if not (folder/'COMPLETE').exists():raise ValueError('Incomplete: '+str(folder))
            batch=[json.loads(x) for x in (folder/'episodes.jsonl').read_text().splitlines()]
            assert len(batch)==2*cfg['case_count'] and all(x.get('status')=='complete' for x in batch)
            rows.extend(batch)
        data[budget]=rows
    points=[];comparisons=[]
    for budget,rows in data.items():
        for model in ['lewm_official','lewm_trained']:
            rs=[x for x in rows if x['model']==model];ci=cluster_ci(rs);times=[x['plan_time'] for x in rs]
            points.append(dict(model=model,cem_iterations=budget,n=len(rs),source_episodes=len({x['episode_id'] for x in rs}),
                successes=sum(x['success'] for x in rs),success_rate=sum(x['success'] for x in rs)/len(rs),
                cluster_ci_low=ci[0],cluster_ci_high=ci[1],mean_plan_time=sum(times)/len(rs),p95_plan_time=quantile(times,.95),
                mean_rollout_calls=sum(x['model_calls']['rollout_batches'] for x in rs)/len(rs),
                mean_candidate_sequences=sum(x['model_calls']['candidate_sequences'] for x in rs)/len(rs)))
    baseline={(x['model'],x['case_id'],x['planner_sample_seed']):x for x in data[30]}
    for budget in [10,60]:
        for model in ['lewm_official','lewm_trained']:
            rs=[x for x in data[budget] if x['model']==model];delta=[];rescued=lost=0
            for x in rs:
                b=baseline[x['model'],x['case_id'],x['planner_sample_seed']]
                for key in ['initial_state','goal_state']:
                    assert len(x[key])==len(b[key]) and all(abs(u-v)<=1e-6 for u,v in zip(x[key],b[key]))
                rescued+=bool(x['success'] and not b['success']);lost+=bool(b['success'] and not x['success'])
                delta.append(dict(episode_id=x['episode_id'],success=float(x['success'])-float(b['success'])))
            ci=cluster_ci(delta)
            comparisons.append(dict(model=model,compared_budget=budget,baseline_budget=30,n=len(rs),rescued=rescued,lost=lost,
                success_rate_delta=sum(x['success'] for x in delta)/len(delta),cluster_ci_low=ci[0],cluster_ci_high=ci[1]))
    out=root/'report';out.mkdir(exist_ok=True);save(out/'budget_curve_points.csv',points);save(out/'paired_budget_changes.csv',comparisons)
    (out/'summary.json').write_text(json.dumps(dict(curve_points=points,paired_changes=comparisons,
        limitation='20 training-source development episodes with 3 planner seeds each. Cluster bootstrap by source episode; not 60 independent environment cases. CEM timing excludes policy preprocessing/environment and is not pure model FLOPs.'),indent=2)+'\n')
    print(json.dumps(dict(curve_points=points,paired_changes=comparisons),indent=2))

if __name__=='__main__':main()
