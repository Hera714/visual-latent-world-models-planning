"""Offline hub routing and validated successful-row selection, without GPU imports."""
import os
from pathlib import Path

def cached_hub_load(native, cache_root, repo, model, *args, **kwargs):
    if repo=='facebookresearch/dinov2' or repo.startswith('facebookresearch/dinov2:'):
        local=Path(cache_root)/'facebookresearch_dinov2_main'
        weight=Path(cache_root)/'checkpoints/dinov2_vits14_pretrain.pth'
        if model!='dinov2_vits14':raise ValueError('Unverified cached DINO model: '+model)
        if not (local/'hubconf.py').is_file() or not weight.is_file():
            raise FileNotFoundError('Required DINOv2 repository/weights are not cached')
        kwargs['source']='local'
        return native(str(local),model,*args,**kwargs)
    return native(repo,model,*args,**kwargs)

def completed_rows(rows,cases):
    expected={x['case_id']:x for x in cases}; completed={}
    for row in rows:
        cid=row['case_id']
        if cid not in expected:raise ValueError('Unknown existing case: '+cid)
        for k in ['episode_id','start_offset','environment_seed','planner_seed']:
            if row.get(k)!=expected[cid][k]:raise ValueError('Existing case changed: '+cid+' '+k)
        if row.get('returncode')==0 and isinstance(row.get('success'),bool):
            if cid in completed:raise ValueError('Duplicate completed case: '+cid)
            completed[cid]=row
    return completed
