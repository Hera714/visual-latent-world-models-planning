"""Generate fixed, disjoint evaluation source episodes; not held-out training data."""
import os
import argparse
import json
from pathlib import Path
import random

def select_cases(lengths,offsets,excluded=(),seed=20261202):
    rng=random.Random(seed)
    eligible=[i for i,n in enumerate(lengths) if n>=26 and i not in set(excluded)]
    if len(eligible)<170:raise ValueError('Need 170 distinct source episodes')
    rng.shuffle(eligible); result={}; used=0
    for split,size in [('smoke',20),('validation',50),('formal',100)]:
        cases=[]
        for i,ep in enumerate(eligible[used:used+size]):
            step=rng.randrange(int(lengths[ep])-25)
            cases.append(dict(case_id=f'lewm_{split}_{i:03d}',episode_id=ep,start_step=step,
                              row_index=int(offsets[ep])+step,episode_generation_seed=seed,
                              environment_seed=424200+used+i,planner_sample_seed=42+used+i,
                              source_split='pusht_expert_train',source_role='training_source_eval_not_heldout_generalization'))
        used+=size;result[split]=cases
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default=os.environ.get('PROJECT_ROOT'));a=p.parse_args()
    import h5py
    root=Path(a.root);target=root/'experiments/lewm_planning/manifests';target.mkdir(exist_ok=True)
    old=json.loads((root/'runs/reproduction/lewm/w4_pair_v1/analysis.json').read_text())
    excluded=[x['episode_id'] for x in old['cases']]
    with h5py.File(root/'lewm_storage/datasets/pusht_expert_train.h5') as f:
        splits=select_cases(f['ep_len'][:],f['ep_offset'][:],excluded)
    for name,cases in splits.items():
        content=json.dumps(dict(schema_version=1,split=name,cases=cases,
            selection='one_window_per_distinct_episode; disjoint_across_eval_splits; exclude_W4_sources',
            limitation='Model training used clip-level random_split of this training source. These evaluation names denote workflow stages, not independent held-out generalization.'),indent=2)+'\n'
        file=target/f'{name}.json'
        if file.exists() and file.read_text()!=content:raise ValueError('Refusing to overwrite changed manifest')
        file.write_text(content);print(name,len(cases),'distinct source episodes')

if __name__=='__main__':main()
