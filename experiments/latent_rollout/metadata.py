import os
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(os.environ['PROJECT_ROOT'])
sys.path.insert(0,str(ROOT/'external/dino_wm'))
from decord import VideoReader

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'reports/week6',help='Report directory; historical default retained')
    a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=True);files={}
    for repo,names in [('dino_wm',['models/visual_world_model.py','datasets/pusht_dset.py','datasets/traj_dset.py','env/pusht/pusht_env.py']),
                       ('le-wm',['jepa.py','train.py','eval.py','utils.py'])]:
        for name in names:files[f'{repo}/{name}']=sha(ROOT/'external'/repo/name)
    fps={}
    for role in ['probe_train','probe_dev','rollout_eval']:
        for c in json.loads((ROOT/'data/manifests/rollout_and_probes'/(role+'.json')).read_text())['cases']:
            key=f'{c["split"]}/{c["episode"]}'
            if key in fps:continue
            reader=VideoReader(str(ROOT/'data/pusht_noise'/c['split']/'obses'/f'episode_{c["episode"]:03d}.mp4'),num_threads=1)
            fps[key]=dict(fps=float(reader.get_avg_fps()),decoded_frames=len(reader))
    repo_commits={}
    for repo in ['dino_wm','le-wm']:
        r=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT/'external'/repo,capture_output=True,text=True)
        repo_commits[repo]=r.stdout.strip()
    report=dict(repo_commits=repo_commits,source_sha256=files,video_metadata=fps,
        time_contract=dict(control_hz=10,control_dt_seconds=.1,physics_hz=100,physics_dt_seconds=.01,
            physics_substeps_per_control=10,model_frameskip=5,model_dt_seconds=.5,
            horizons=[1,5,10,20],control_steps=[5,25,50,100],elapsed_seconds=[.5,2.5,5,10]),
        history_alignment='Main initial frames at 0,5,10; target horizon h at control index 10+5*h; free feedback starts with prediction at index15.',
        window_length='115 frames conservative native slicer rule; minimal exact endpoint requirement is 111. Exclusion counts describe the conservative native rule.',
        velocities='State columns5:7 are agent velocity in native environment coordinate units per second; no object velocity head or metre calibration claimed.',
        data_sources='Main rollout uses DINO original validation videos/state/actions for both backends, with native preprocessing and own action normalizer; LeWM is a task/data reference protocol, not its native training-HDF5 test split.',
        action_response_control='All normalized action values replaced by zero, corresponding to native normalizer mean action, not physical zero action.',
        decoder='Unused DINO image decoder allocation omitted only for latent measurement; no predictor/feedback mechanism changed.')
    (out/'measurement_metadata.json').write_text(json.dumps(report,indent=2))
    print('CPU metadata recorded; FPS values',sorted(set(x['fps'] for x in fps.values())),flush=True)

if __name__=='__main__':main()
