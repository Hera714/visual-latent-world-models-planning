"""Run frozen LeWM development-case CEM budgets sequentially."""
import os
import argparse,json,subprocess,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    root=Path(__file__).resolve().parents[2];here=root/'experiments/lewm_planning'
    cfg=json.loads((root/'configs/eval/lewm_budget.json').read_text())
    manifest=json.loads((here/'manifests/validation.json').read_text())
    manifest['cases']=manifest['cases'][:cfg['case_count']]
    manifest['selection']='First 20 cases of previously frozen validation manifest, no outcome-based filtering'
    out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    file=out/'cases.json';text=json.dumps(manifest,indent=2)+'\n'
    if file.exists() and file.read_text()!=text:raise ValueError('Existing suite has different cases')
    if not a.dry_run:file.write_text(text)
    total=len(cfg['iterations'])*len(cfg['planner_seed_offsets'])
    for i,(steps,offset) in enumerate(((s,o) for s in cfg['iterations'] for o in cfg['planner_seed_offsets']),1):
        dst=out/f'iterations{steps}_seedoffset{offset}'
        command=[sys.executable,'-u',str(here/'run.py'),'--split','validation','--manifest',str(file),
                 '--model','both','--iterations',str(steps),'--planner-seed-offset',str(offset),'--output',str(dst)]
        print(f'BUDGET [{i}/{total}] '+' '.join(command),flush=True)
        if a.dry_run:continue
        if (dst/'COMPLETE').exists():continue
        subprocess.run(command,check=True)
        subprocess.run([sys.executable,str(here/'summarize.py'),str(dst)],check=True)
        (dst/'COMPLETE').write_text('complete\n')
    if not a.dry_run:subprocess.run([sys.executable,str(here/'budget_report.py'),str(out)],check=True)

if __name__=='__main__':main()
