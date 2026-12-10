"""Progress-reporting JEPA-WM reference, preserving native planner and decoders."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import shutil
import yaml
from runtime import completed_rows

ROOT=Path(os.environ['PROJECT_ROOT'])
REPO=ROOT/'external/jepa-wms'
HERE=Path(__file__).resolve().parent

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--split',choices=['smoke','validation','formal'],default='smoke')
    p.add_argument('--limit',type=int); p.add_argument('--output',required=True); p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--manifest',type=Path,help='Explicit frozen task manifest; defaults to the DINO experiment split')
    p.add_argument('--base-config',type=Path,default=ROOT/'runs/week3/jepa/image_only_eval.yaml',help='Existing native reference config; historical default retained')
    a=p.parse_args()
    if a.limit is not None and a.limit<1: p.error('limit must be positive')
    manifest=json.loads((a.manifest or ROOT/'experiments/dino_wm_planning/manifests'/f'{a.split}.json').read_text())
    cases=manifest['cases'][:a.limit] if a.limit else manifest['cases']
    base=yaml.safe_load(a.base_config.read_text())
    checkpoint=Path(base['model_kwargs']['checkpoint'])
    assert checkpoint.exists()
    heads=base['model_kwargs']['pretrain_kwargs']['heads_cfg']
    decoder=ROOT/'cache/torch/hub/checkpoints/vm2m_lpips_dv2vits_vitldec_224_INet.pth.tar'
    if not decoder.is_file():raise FileNotFoundError('Expected existing image decoder: '+str(decoder))
    # Native init_module adds _image_head to every local .pth.tar path.
    # Alias the exact same checkpoint; no duplicated 3.4 GiB weights or model changes.
    head_path=decoder.with_name(decoder.name.removesuffix('.pth.tar')+'_image_head.pth.tar')
    if head_path.is_symlink() or head_path.exists():
        if head_path.resolve()!=decoder.resolve():raise ValueError('Unexpected image-head alias target: '+str(head_path))
    else:
        head_path.symlink_to(decoder)
    if not head_path.is_file():raise FileNotFoundError(head_path)
    heads['pretrain_dec_path']['image_head']=str(decoder)
    assert 'image_head' in heads['architectures'] and 'state_head' not in heads['architectures']
    assert base['planner']['decode_each_iteration'] and not base['meta']['quick_debug']
    out=Path(a.output).resolve(); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()) and not a.resume: p.error('Output must be empty, or explicitly use --resume')
    if a.resume and (not (out/'provenance.json').exists() or a.prepare_only):p.error('Resume requires existing provenance and cannot be prepare-only')
    provenance=dict(schema_version=2,manifest=manifest,selected_cases=cases,base_config=base,
                    checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
                    protocol='jepa_taskaligned_goal25_budget75_nativeplanner',checkpoint_source='official-pretrained',
                    training_data_comparability='different-training-data',
                    differences_from_week3=['fixed_source_cases_and_seeds','goal_H_6_to_5','execution_budget_30_to_75_basic_control_steps'],
                    comparison_limit='Task-level reference only. Native H6/topk10/replan6/no-success-stop/decoder differ from DINO. Reset/goal equivalence must be verified after execution.')
    proc=subprocess.run(['git','rev-parse','HEAD'],cwd=REPO,text=True,capture_output=True)
    provenance['git_commit']=proc.stdout.strip()
    provenance['runtime_sources']={name:sha(HERE/name) for name in ['run.py','worker.py','adapters.py','runtime.py']}
    done={}
    resume_tag=str(time.time_ns())
    if a.resume:
        old=json.loads((out/'provenance.json').read_text())
        for key in ['selected_cases','checkpoint_sha256','protocol','base_config','git_commit']:
            if old.get(key)!=provenance.get(key):raise ValueError('Resume provenance differs: '+key)
        path=out/'episodes.jsonl'
        previous=[json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
        done=completed_rows(previous,cases)
        for cid in done:
            if not (out/cid/'trajectory.npz').is_file():raise FileNotFoundError('Completed trajectory missing: '+cid)
        if path.exists():shutil.copy2(path,out/f'episodes.before_resume_{resume_tag}.jsonl')
        print(f'RESUME: preserving {len(done)}/{len(cases)} completed cases',flush=True)
        (out/f'resume_{resume_tag}.json').write_text(json.dumps(dict(completed=list(done),change='Use exact cached DINOv2 repository to avoid Github branch lookup',timestamp=time.time(),runtime_sources=provenance['runtime_sources']),indent=2)+'\n')
    else:
        (out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    env=os.environ.copy()
    env.update(JEPAWM_DSET=str(ROOT/'data'),JEPAWM_LOGS=str(out),JEPAWM_HOME=str(REPO),
               PYTHONPATH=str(REPO),SDL_VIDEODRIVER='dummy',OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',
               TORCH_FORCE_WEIGHTS_ONLY_LOAD='1')
    if a.prepare_only:
        print('Prepared provenance only; no model loaded or GPU code executed.'); return
    with (out/'episodes.jsonl').open('w') as f:
        for case in cases:
            if case['case_id'] in done:f.write(json.dumps(done[case['case_id']])+'\n')
        f.flush()
        for i,case in enumerate(cases,1):
            if case['case_id'] in done:
                print(f'[{i}/{len(cases)}] SKIP completed {case["case_id"]}',flush=True);continue
            work=out/case['case_id']
            if work.exists():
                if not a.resume:raise FileExistsError(work)
                if work.is_symlink() or work.resolve().parent!=out:raise ValueError('Unsafe attempt directory')
                archive=out/'_failed_attempts';archive.mkdir(exist_ok=True)
                work.rename(archive/f'{case["case_id"]}_{resume_tag}')
            work.mkdir()
            cfg=json.loads(json.dumps(base)); cfg['folder']=str(work); cfg['tag']='reference'
            cfg['meta']['eval_episodes']=1; cfg['meta']['seed']=case['planner_seed']
            cfg['task_specification']['goal_H']=5
            config=work/'config.yaml'; config.write_text(yaml.safe_dump(cfg,sort_keys=False))
            env.update(W5_CASE_JSON=json.dumps(case),W5_CASE_DIR=str(work))
            cmd=[sys.executable,'-u',str(HERE/'worker.py'),'--config',str(config)]
            print(f'[{i}/{len(cases)}] START JEPA {case["case_id"]}',flush=True)
            begin=time.monotonic()
            with (work/'console.log').open('w') as log:
                proc=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
                for line in proc.stdout:
                    log.write(line); log.flush()
                    if 'W5 JEPA' in line or 'Action optim at step' in line: print(line.rstrip(),flush=True)
                rc=proc.wait()
            row=json.loads((work/'result.json').read_text()) if (work/'result.json').exists() else dict(case,model='jepa_official',success=None,failure_reason='execution_error')
            row.update(returncode=rc,wall_seconds=time.monotonic()-begin,artifact_dir=str(work))
            if rc: row.update(success=None,failure_reason='execution_error_after_partial_output')
            f.write(json.dumps(row)+'\n'); f.flush()
            print(f'[{i}/{len(cases)}] DONE success={row["success"]} rc={rc} seconds={row["wall_seconds"]:.1f}',flush=True)
            if rc: raise SystemExit(f'Stopped; see {work}/console.log')

if __name__=='__main__': main()
