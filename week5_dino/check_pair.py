"""CPU check of reproducible reset/goal, with explicit cross-simulator limits."""
import os
import argparse
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('first'); p.add_argument('second')
    p.add_argument('--cross-model-reference',action='store_true'); a=p.parse_args()
    def read(path): return [json.loads(x) for x in (Path(path)/'episodes.jsonl').read_text().splitlines()]
    left,right=read(a.first),read(a.second); mismatches=[]; checked=0
    for row in right:
        matches=[x for x in left if x['case_id']==row['case_id'] and (a.cross_model_reference or x['model']==row['model'])]
        if not matches: raise ValueError('No matched case: '+row['case_id'])
        other=matches[0]; checked+=1
        for key in ['initial_state','goal_state']:
            u,v=row.get(key),other.get(key)
            if u is None or v is None or len(u)!=len(v): raise ValueError('Missing state record')
            error=max(abs(x-y) for x,y in zip(u,v))
            if error>1e-5: mismatches.append(dict(case=row['case_id'],model=row['model'],field=key,max_error=error))
    result=dict(checked=checked,state_mismatches=mismatches,
                interpretation='Task reference only; mismatched states prohibit a strict paired model ranking' if a.cross_model_reference else 'Same-model rerun reset/goal reproducibility check')
    print(json.dumps(result,indent=2))
    output_name='cross_model_pair_check.json' if a.cross_model_reference else 'pair_check.json'
    (Path(a.second)/output_name).write_text(json.dumps(result,indent=2)+'\n')
    if mismatches and not a.cross_model_reference: raise SystemExit('Reset/goal mismatch')
if __name__=='__main__': main()
