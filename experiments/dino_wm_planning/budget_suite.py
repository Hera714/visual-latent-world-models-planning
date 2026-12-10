"""Sequential, resumable at whole-run boundaries; never execute on import."""
import os
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',required=True)
    p.add_argument('--dry-run',action='store_true'); a=p.parse_args()
    root=Path(__file__).resolve().parents[2]; here=root/'experiments/dino_wm_planning'
    cfg=json.loads((root/'configs/eval/dino_w5_v2.json').read_text())
    base=json.loads((here/'manifests/validation.json').read_text())
    buckets=defaultdict(list)
    for c in base['cases']: buckets[c['episode_id']].append(c)
    selected=[]
    while len(selected)<cfg['case_count']:
        for ep in sorted(buckets):
            if buckets[ep] and len(selected)<cfg['case_count']: selected.append(buckets[ep].pop(0))
        if not any(buckets.values()) and len(selected)<cfg['case_count']: raise ValueError('Insufficient cases')
    base.update(cases=selected,selection=cfg['case_selection'])
    out=Path(a.output).resolve(); out.mkdir(parents=True,exist_ok=True)
    manifest=out/'cases.json'
    text=json.dumps(base,indent=2)+'\n'
    if manifest.exists() and manifest.read_text()!=text: raise ValueError('Changed suite manifest')
    if not a.dry_run: manifest.write_text(text)
    total=len(cfg['budgets'])*len(cfg['planner_seed_offsets'])
    for i,(budget,offset) in enumerate(( (b,s) for b in cfg['budgets'] for s in cfg['planner_seed_offsets']),1):
        target=out/f'iterations{budget}_seedoffset{offset}'
        cmd=[sys.executable,'-u',str(here/'run.py'),'--split','validation','--manifest',str(manifest),
             '--worker',cfg['worker'],'--model','both','--samples',str(cfg['cem_samples']),'--topk',str(cfg['cem_topk']),
             '--opt-steps',str(budget),'--max-mpc',str(cfg['max_mpc']),
             '--planner-seed-offset',str(offset),'--output',str(target)]
        print(f'BUDGET RUN [{i}/{total}]', ' '.join(cmd),flush=True)
        if a.dry_run: continue
        done=target/'COMPLETE'
        if done.exists(): continue
        subprocess.run(cmd,check=True)
        subprocess.run([sys.executable,str(here/'summarize.py'),str(target)],check=True)
        done.write_text('completed\n')
    if not a.dry_run:
        runs=[str(out/f'iterations{b}_seedoffset{s}') for b in cfg['budgets'] for s in cfg['planner_seed_offsets']]
        subprocess.run([sys.executable,str(here/'report.py'),*runs,'--out',str(out/'report')],check=True)

if __name__=='__main__': main()
