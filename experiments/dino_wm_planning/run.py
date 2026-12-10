"""Run one process per case and checkpoint, showing progress and retaining raw logs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(os.environ['PROJECT_ROOT'])
HERE = Path(__file__).resolve().parent
REPO = ROOT / 'external/dino_wm'
MODELS = ROOT / 'runs/reproduction/dino_pair_v1/models'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=['smoke','validation','formal'], default='smoke')
    p.add_argument('--model', choices=['official','trained','both'], default='both')
    p.add_argument('--max-mpc', type=int, default=3, help='0 uses upstream unlimited MPC')
    p.add_argument('--samples', type=int, default=300)
    p.add_argument('--opt-steps', type=int, default=30)
    p.add_argument('--topk', type=int, default=30)
    p.add_argument('--output', required=True)
    p.add_argument('--worker', choices=['worker.py','worker_v2.py'], default='worker.py')
    p.add_argument('--limit', type=int, help='First N cases for preflight only')
    p.add_argument('--manifest', help='Explicit frozen case manifest')
    p.add_argument('--planner-seed-offset', type=int, default=0)
    args = p.parse_args()
    if args.max_mpc < 0 or not 0 < args.topk <= args.samples or args.opt_steps < 1:
        p.error('Invalid MPC or CEM budget')
    manifest = json.loads(Path(args.manifest or HERE / 'manifests' / (args.split+'.json')).read_text())
    if args.limit is not None:
        if args.limit < 1: p.error('limit must be positive')
        manifest['cases']=manifest['cases'][:args.limit]
    for case in manifest['cases']: case['planner_seed']+=args.planner_seed_offset
    if not manifest['cases']: p.error('Empty manifest')
    out = Path(args.output).resolve(); out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()): p.error('Output directory must be empty; use a new run directory')
    models = ['official','trained'] if args.model == 'both' else [args.model]
    def sha256(path):
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
        return h.hexdigest()
    provenance = {'manifest': manifest, 'arguments': vars(args), 'models': {}}
    for model in models:
        epoch = 'latest' if model == 'official' else 'best'
        directory = MODELS/'outputs'/model
        checkpoint = directory/'checkpoints'/f'model_{epoch}.pth'
        config = directory/'hydra.yaml'
        provenance['models'][model] = {'checkpoint': str(checkpoint.resolve()),
            'checkpoint_sha256': sha256(checkpoint), 'training_config': str(config.resolve()),
            'training_config_sha256': sha256(config)}
    for key, command in {'git_commit':['git','rev-parse','HEAD'],
                         'gpu':['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader']}.items():
        proc = subprocess.run(command, cwd=REPO, text=True, capture_output=True)
        provenance[key] = proc.stdout.strip() if proc.returncode == 0 else None
    (out/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    tasks = [(m,c) for m in models for c in manifest['cases']]
    env = os.environ.copy()
    env.update(DATASET_DIR=str(ROOT/'data'), WANDB_MODE='disabled', OMP_NUM_THREADS='1',
               PYTHONPATH=str(REPO), SDL_VIDEODRIVER='dummy',
               LD_LIBRARY_PATH=os.environ.get('LD_LIBRARY_PATH',''))
    all_ok = True
    with (out/'episodes.jsonl').open('a', encoding='utf-8') as results:
        for i, (model, case) in enumerate(tasks, 1):
            work = out/model/case['case_id']; work.mkdir(parents=True, exist_ok=False)
            env['W5_CASE_JSON'] = json.dumps(case)
            epoch = 'latest' if model == 'official' else 'best'
            limit = 'null' if args.max_mpc == 0 else str(args.max_mpc)
            cmd = [sys.executable, '-u', str(HERE/args.worker),
                   f'ckpt_base_path={MODELS}', f'model_name={model}', f'model_epoch={epoch}',
                   'n_evals=1', 'goal_source=dset', f'planner.max_iter={limit}',
                   f'planner.sub_planner.num_samples={args.samples}',
                   f'planner.sub_planner.topk={args.topk}',
                   f'planner.sub_planner.opt_steps={args.opt_steps}',
                   'hydra.job.chdir=true', f'hydra.run.dir={work}']
            print(f'[{i}/{len(tasks)}] START {model} {case["case_id"]}', flush=True)
            started = time.monotonic()
            with (work/'console.log').open('w', encoding='utf-8') as log:
                proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, errors='replace', bufsize=1)
                for line in proc.stdout:
                    log.write(line); log.flush()
                    if 'MPC iter' in line or 'self.is_success:' in line:
                        print('  '+line.rstrip(), flush=True)
                rc = proc.wait()
            row = dict(case, model=model, split=args.split, returncode=rc,
                       protocol='official_mpc_unlimited' if args.max_mpc == 0 else 'custom_bounded_mpc',
                       max_mpc_iterations=args.max_mpc or None, cem_samples=args.samples,
                       cem_topk=args.topk, cem_max_iterations=args.opt_steps,
                       wall_seconds=time.monotonic()-started, artifact_dir=str(work))
            for filename in ('result.json','counters.json'):
                file = work/filename
                if file.exists(): row.update(json.loads(file.read_text()))
            if rc != 0 or 'success' not in row:
                all_ok = False
                row.update(success=None, failure_reason='execution_error')
            results.write(json.dumps(row, ensure_ascii=False)+'\n'); results.flush()
            print(f'[{i}/{len(tasks)}] DONE success={row["success"]} elapsed={row["wall_seconds"]:.1f}s rc={rc}', flush=True)
            if not all_ok:
                print(f'Stopping; inspect {work / "console.log"}', flush=True)
                break
    if not all_ok: sys.exit(1)

if __name__ == '__main__': main()
