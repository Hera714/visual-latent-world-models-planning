"""Create disjoint episode-level fixed Push-T case lists without GPU evaluation."""
import os
import argparse
import hashlib
import json
import pickle
import random
from pathlib import Path


def make_cases(lengths, seed=20261201, goal_steps=25):
    eligible = [i for i, n in enumerate(lengths) if n >= goal_steps + 1]
    if len(eligible) < 21:
        raise ValueError(f'Expected >=21 eligible episodes, found {len(eligible)}')
    rng = random.Random(seed)
    rng.shuffle(eligible)
    groups = {'smoke': eligible[:7], 'validation': eligible[7:14], 'formal': eligible[14:21]}
    sizes = {'smoke': 20, 'validation': 50, 'formal': 100}
    result = {}
    for name, episodes in groups.items():
        candidates = [(ep, offset) for ep in episodes for offset in range(int(lengths[ep]) - goal_steps)]
        if len(candidates) < sizes[name]:
            raise ValueError(f'Not enough distinct start windows in {name}')
        selected = rng.sample(candidates, sizes[name])
        result[name] = [{'case_id': f'{name}_{i:03d}', 'episode_id': ep,
                         'start_offset': offset, 'goal_offset_steps': goal_steps,
                         'environment_seed': seed + i + {'smoke':0,'validation':1000,'formal':2000}[name],
                         'planner_seed': seed + i + {'smoke':10000,'validation':11000,'formal':12000}[name]}
                        for i, (ep, offset) in enumerate(selected)]
    return groups, result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lengths', required=True, help='Trusted local official seq_lengths.pkl')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    source = Path(args.lengths)
    raw = source.read_bytes()
    lengths = pickle.loads(raw)  # Existing trusted local dataset metadata, as used by upstream loader.
    groups, splits = make_cases(lengths)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, cases in splits.items():
        data = {'schema_version': 1, 'split': name, 'selection_seed': 20261201,
                'source_split': 'pusht_noise/val', 'source_lengths_sha256': hashlib.sha256(raw).hexdigest(),
                'episode_ids_reserved': groups[name], 'num_unique_episodes': len(set(x['episode_id'] for x in cases)),
                'cases': cases,
                'limitations': 'Cases from the same episode are dependent; only seven source episodes reserved for this split. Goal is reconstructed by replay of the recorded 25-step action sequence. Simulator/version must be pinned and reconstruction verified.'}
        (out/f'{name}.json').write_text(json.dumps(data, indent=2)+'\n', encoding='utf-8')
        print(name, len(cases), 'cases from', data['num_unique_episodes'], 'episodes')

if __name__ == '__main__': main()
