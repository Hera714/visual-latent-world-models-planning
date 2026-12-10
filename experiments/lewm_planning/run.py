"""LeWM W5 single-case instrumentation using official data/preprocessing/planning."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(os.environ['PROJECT_ROOT'])
os.environ.setdefault('STABLEWM_HOME',str(ROOT/'lewm_storage'))
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('OMP_NUM_THREADS','1')
sys.path.insert(0,str(ROOT/'external/le-wm'))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',required=True)
    p.add_argument('--model',choices=['official','trained','both'],default='both');p.add_argument('--limit',type=int)
    p.add_argument('--split',choices=['smoke','validation','formal'])
    p.add_argument('--manifest',help='Frozen explicit case manifest')
    p.add_argument('--iterations',type=int,default=30)
    p.add_argument('--planner-seed-offset',type=int,default=0)
    p.add_argument('--case-dataset',help='Separate HDF5 for tasks; training-source normalizers stay unchanged')
    p.add_argument('--eval-budget',type=int,default=50)
    p.add_argument('--prepare-only',action='store_true'); a=p.parse_args()
    if a.limit is not None and a.limit<1: p.error('limit must be positive')
    if a.iterations<1:p.error('iterations must be positive')
    if a.eval_budget<25:p.error('budget must support the 25-step planning horizon')
    source=ROOT/'runs/reproduction/lewm/w4_pair_v1/analysis.json'
    cases=[]
    for c in json.loads(source.read_text())['cases'][:a.limit]:
        cases.append(dict(case_id=f'lewm_{c["case_index"]:03d}',row_index=c['row_index'],episode_id=c['episode_id'],
                          start_step=c['start_step'],episode_generation_seed=42,environment_seed=424200+c['case_index'],
                          planner_sample_seed=42+c['case_index'],source_split='pusht_expert_train',
                          source_role='train_source_smoke_not_independent_test'))
    if a.split:
        source=Path(__file__).resolve().parent/'manifests'/f'{a.split}.json'
        cases=json.loads(source.read_text())['cases'][:a.limit]
    if a.manifest:
        source=Path(a.manifest)
        cases=json.loads(source.read_text())['cases'][:a.limit]
    if not cases:p.error('Empty manifest')
    for case in cases:case['planner_sample_seed']+=a.planner_seed_offset
    out=Path(a.output).resolve(); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): p.error('Output must be empty; choose a new directory')
    models=['official','trained'] if a.model=='both' else [a.model]
    provenance=dict(schema_version=1,split=a.split or 'w4_smoke',protocol='lewm_native_algorithms_single_case_seeded_v1',cases=cases,
                    source_manifest_sha256=sha(source),models={},differences_from_w4=['one_environment_per_case','explicit_environment_seed','independent_planner_seed_per_case','video_disabled_for_measurement'])
    provenance.update(cem_iterations=a.iterations,planner_seed_offset=a.planner_seed_offset)
    provenance.update(eval_budget=a.eval_budget,case_dataset=a.case_dataset,
                      case_dataset_sha256=sha(a.case_dataset) if a.case_dataset else None,
                      normalization_source='pusht_expert_train unchanged')
    if a.case_dataset:provenance['protocol']='lewm_common_task_goal25_budget'+str(a.eval_budget)+'_native_planner'
    for label in models:
        path=ROOT/'lewm_storage/checkpoints/w4_pair_v1'/label
        provenance['models'][label]={'policy':f'w4_pair_v1/{label}','weights_sha256':sha(path/'weights.pt'),'config_sha256':sha(path/'config.json')}
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    if a.prepare_only:
        print('Cases/checkpoint hashes prepared; no GPU or environment execution.');return

    import torch
    import numpy as np
    import hydra
    from hydra import compose,initialize_config_dir
    from omegaconf import OmegaConf
    from sklearn.preprocessing import StandardScaler
    import stable_worldmodel as swm
    import eval as native_eval
    from src.adapters.lewm import ModelAdapter,PlannerAdapter
    from src.eval.lewm_runner import EpisodeRunner
    with initialize_config_dir(version_base=None,config_dir=str(ROOT/'external/le-wm/config/eval')):
        cfg=compose(config_name='pusht',overrides=['eval.num_eval=1','seed=42',f'solver.n_steps={a.iterations}',f'eval.eval_budget={a.eval_budget}'])
    (out/'native_config.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=False))
    if not torch.cuda.is_available(): raise RuntimeError('GPU required; enable GPU before running')
    provenance['hardware']={'gpu':torch.cuda.get_device_name(0),'gpu_total_memory_bytes':torch.cuda.get_device_properties(0).total_memory,
                            'torch':torch.__version__,'timing_scope':'CUDA-synchronized native CEM.solve; excludes policy preprocessing, environment and model loading'}
    dataset=native_eval.get_dataset(cfg,cfg.eval.dataset_name)
    process={}
    for col in cfg.dataset.keys_to_cache:
        if col=='pixels':continue
        data=dataset.get_col_data(col); data=data[~np.isnan(data).any(axis=1)]
        process[col]=StandardScaler().fit(data)
        if col!='action':process['goal_'+col]=process[col]
    transforms={'pixels':native_eval.img_transform(cfg),'goal':native_eval.img_transform(cfg)}
    if a.case_dataset:dataset=swm.data.HDF5Dataset(path=a.case_dataset,keys_to_cache=list(cfg.dataset.keys_to_cache))
    total=len(models)*len(cases); index=0
    with (out/'episodes.jsonl').open('w') as records:
        for label in models:
            adapter=ModelAdapter.load_checkpoint(swm.wm.utils.load_pretrained,f'w4_pair_v1/{label}','cuda')
            adapter.model.interpolate_pos_encoding=True
            provenance['models'][label].update(parameter_count=sum(p.numel() for p in adapter.model.parameters()),
                parameter_dtype=str(next(adapter.model.parameters()).dtype),input_pixels=[224,224],
                token_contract='ViT-tiny patch14 encoder, CLS state embedding; architecture details in native config and config.json')
            (out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
            adapter.install()
            try:
                for case in cases:
                    index+=1
                    torch.manual_seed(case['planner_sample_seed']); torch.cuda.manual_seed_all(case['planner_sample_seed'])
                    for key in adapter.calls: adapter.calls[key]=0
                    work=out/label/case['case_id']
                    print(f'[{index}/{total}] START {label} {case["case_id"]}',flush=True)
                    world=None; planner=None
                    try:
                        solver=hydra.utils.instantiate(cfg.solver,model=adapter.model,seed=case['planner_sample_seed'])
                        planner=PlannerAdapter(solver,adapter,torch.cuda.synchronize);planner.install()
                        policy=swm.policy.WorldModelPolicy(solver=solver,config=swm.PlanConfig(**cfg.plan_config),process=process,transform=transforms)
                        world=swm.World(env_name=cfg.world.env_name,num_envs=1,max_episode_steps=2*cfg.eval.eval_budget,image_shape=(224,224))
                        world.set_policy(policy)
                        result=EpisodeRunner().run(world,policy,planner,dataset,case,work,
                            OmegaConf.to_container(cfg.eval.callables,resolve=True),budget=cfg.eval.eval_budget,goal_offset=cfg.eval.goal_offset_steps)
                        result.update(model='lewm_'+label,model_train_seed=3072 if label=='trained' else None,
                                      checkpoint=provenance['models'][label],status='complete',cem_iterations=a.iterations,
                                      cem_samples=cfg.solver.num_samples,cem_topk=cfg.solver.topk)
                        result['protocol']=provenance['protocol']
                        result['eval_budget']=a.eval_budget
                    except Exception as error:
                        result=dict(case,model='lewm_'+label,status='execution_error',success=None,score=None,steps=None,
                                    plan_time=None,model_calls=dict(adapter.calls),env_terminated=None,
                                    failure_reason=f'{type(error).__name__}: {error}')
                        records.write(json.dumps(result)+'\n');records.flush()
                        raise
                    finally:
                        if planner is not None: planner.restore()
                        if world is not None: world.close()
                    records.write(json.dumps(result)+'\n');records.flush()
                    print(f'[{index}/{total}] DONE success={result["success"]} steps={result["steps"]} plan_time={result["plan_time"]:.2f}s',flush=True)
            finally:adapter.restore()
    rows=[json.loads(line) for line in (out/'episodes.jsonl').read_text().splitlines()]
    pairs={}
    for row in rows:pairs.setdefault(row['case_id'],{})[row['model']]=row
    mismatches=[];paired=0
    if len(models)==2:
        for case_id,group in pairs.items():
            x,y=group['lewm_official'],group['lewm_trained'];paired+=1
            for key in ['initial_state','goal_state']:
                if not np.allclose(x[key],y[key],rtol=0,atol=1e-6):mismatches.append(dict(case_id=case_id,field=key))
    (out/'pair_check.json').write_text(json.dumps(dict(paired_cases=paired,state_mismatches=mismatches),indent=2)+'\n')
    if mismatches:raise RuntimeError('Actual reset/goal states differ; inspect pair_check.json')
    print('LEWM_W5_COMPLETE',flush=True)

if __name__=='__main__':main()
