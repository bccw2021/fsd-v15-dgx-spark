"""Recover the visual queue with the correct geometry result file; preserve frozen sources."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.navdp_intern_data import digest,save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args();run=args.run
    run.mkdir(parents=True,exist_ok=True);lock=open(run/'pipeline.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    names=['prepare_reality_data.py','reality_geometry.py','reality_data.py','reality_model.py','reality_history.py',
        'train_reality.py','evaluate_reality.py','verify_reality_metrics.py','export_reality_view.py','reality_replay.html',
        'profile_reality.py','audit_reality_geometry.py','report_reality.py','run_reality_pipeline.py']
    frozen={str(ROOT/'scripts'/n):digest(ROOT/'scripts'/n) for n in names}
    frozen_path=run/'source-sha256.json'
    if frozen_path.exists() and json.loads(frozen_path.read_text())!=frozen:raise RuntimeError('Source snapshot changed')
    if not frozen_path.exists():raise RuntimeError('Recovery requires the existing frozen source manifest')
    snapshot=run/'source-snapshot'
    for name in names:
        if digest(snapshot/name)!=frozen[str(ROOT/'scripts'/name)]:raise RuntimeError(f'Original snapshot changed: {name}')
    recovery_path=run/'recovery-source-sha256.json'
    recovery_frozen={str(Path(__file__).resolve()):digest(__file__)}
    if recovery_path.exists():
        if json.loads(recovery_path.read_text())!=recovery_frozen:raise RuntimeError('Recovery runner source changed')
    else:save_json(recovery_path,recovery_frozen)
    recovery_snapshot=run/'recovery-source-snapshot';recovery_snapshot.mkdir(exist_ok=True)
    runner_snapshot=recovery_snapshot/Path(__file__).name
    if runner_snapshot.exists():
        if digest(runner_snapshot)!=digest(__file__):raise RuntimeError('Recovery snapshot changed')
    else:shutil.copy2(__file__,runner_snapshot)
    old_hashes=json.loads((ROOT/'runs/depthpro2-uve-20261203/source-sha256.json').read_text())
    status={'status':'running','started_at':datetime.now(timezone.utc).isoformat(),'device':'CPU only, four threads; no GPU access',
            'stages':[],'budget':{'epochs_per_stage':1,'batch_size':32,'width':16,'seed':17,'validation_selection_pairs':256,
                'formal_train_scope':'all unique valid pairs in all 39 training scenes','formal_validation_scope':'all pairs in 10 held-out scenes',
                'initialization':'regression and diffusion same seed from scratch; temporal from trained diffusion with fresh optimizer',
                'stop_conditions':['nonfinite loss/gradient','hash mismatch','less than 60 GiB free before a stage','child failure','dependency wait exceeds 48 hours']}}
    def publish(phase):
        status['phase']=phase;status['updated_at']=datetime.now(timezone.utc).isoformat();save_json(run/'pipeline-status.json',status)
    def verify_sources():
        for name,expected in recovery_frozen.items():
            if digest(name)!=expected:raise RuntimeError(f'Recovery runner source changed: {name}')
        for name,expected in frozen.items():
            if digest(name)!=expected:raise RuntimeError(f'Visual source changed: {name}')
        for name,expected in old_hashes.items():
            if digest(ROOT/name)!=expected:raise RuntimeError(f'Existing GPU queue source changed: {name}')
    def wait_for(name,predicate,error_log=None):
        publish(name);begin=time.monotonic()
        while not predicate():
            if time.monotonic()-begin>48*3600:raise TimeoutError(name)
            if error_log and error_log.exists():
                with open(error_log,'rb') as handle:
                    handle.seek(max(0,error_log.stat().st_size-8192));tail=handle.read().decode(errors='replace')
                if 'Traceback (most recent call last)' in tail:raise RuntimeError(f'Dependency failed: {error_log}')
            verify_sources();time.sleep(30)
    def stage(name,script,arguments,marker,resume=False):
        verify_sources()
        if shutil.disk_usage(run).free<60*1024**3:raise RuntimeError('Preserving 60 GiB disk reserve')
        done=run/'stage-records'/f'{name}.json'
        if done.exists():
            previous=json.loads(done.read_text())
            if previous.get('exit_code')==0 and marker.is_file() and digest(marker)==previous['marker_sha256']:
                status['stages'].append(previous);publish(name+'-already-complete');return
        command=[sys.executable,'-u',str(ROOT/'scripts'/script),*map(str,arguments)]
        if resume and (Path(arguments[arguments.index('--output')+1])/'last.pt').exists():command.append('--resume')
        record={'name':name,'command':command,'started_at':datetime.now(timezone.utc).isoformat()}
        status['stages'].append(record);publish(name)
        with open(run/f'{name}.log','a') as log:
            code=subprocess.call(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
        record.update(exit_code=code,finished_at=datetime.now(timezone.utc).isoformat())
        if code!=0 or not marker.is_file():raise RuntimeError(f'{name} failed: exit {code}, result file present {marker.is_file()}')
        record['marker_sha256']=digest(marker);save_json(done,record);publish(name+'-completed')
    data=run/'full-data';common=['--data',data,'--device','cpu']
    try:
        wait_for('waiting-full-paired-data',lambda:(data/'manifest.json').exists() and json.loads((data/'manifest.json').read_text()).get('all_cached_scenes'),run/'full-preparation.log')
        manifest=json.loads((data/'manifest.json').read_text());status['data_coverage']=manifest['coverage']
        geometry_dir=run/'full-geometry-audit.json'  # Preserve the already produced directory.
        geometry_result=geometry_dir/'geometry-audit.json'
        stage('full-geometry','audit_reality_geometry.py',['--data',data,'--output',geometry_dir],geometry_result)
        if not json.loads(geometry_result.read_text())['passed']:raise RuntimeError('Geometry audit failed')
        for kind in ['regression','diffusion','temporal']:
            output=run/f'full-{kind}'
            arguments=common+['--output',output,'--kind','regression' if kind=='regression' else 'diffusion','--epochs','1','--batch-size','32','--width','16','--eval-frames','256','--eval-steps','20']
            if kind=='temporal':arguments+=['--temporal','--initialize',run/'full-diffusion/best.pt']
            # Resume retains the stored initialization provenance and optimizer.
            if (output/'last.pt').exists() and '--initialize' in arguments:
                at=arguments.index('--initialize');del arguments[at:at+2]
            stage('full-train-'+kind,'train_reality.py',arguments,output/'summary.json',resume=True)
            if json.loads((output/'summary.json').read_text())['status']!='completed':raise RuntimeError('Full epoch incomplete')
            evaluation=run/f'eval-full-{kind}'
            stage('full-eval-'+kind,'evaluate_reality.py',common+['--checkpoint',output/'best.pt','--output',evaluation],evaluation/'summary.json')
            stage('full-numpy-'+kind,'verify_reality_metrics.py',['--evaluation',evaluation],evaluation/'numpy-verification.json')
        for change in ['none','zero_uve','shuffle_uve','no_geometry','no_history']:
            output=run/f'ablation-full-{change}'
            stage('full-ablation-'+change,'evaluate_reality.py',common+['--checkpoint',run/'full-temporal/best.pt','--output',output,'--limit','1024','--ablation',change],output/'summary.json')
        stage('full-visual-report','report_reality.py',['--run',run],run/'report-full/results.json')
        parent=ROOT/'runs/depthpro2-uve-20261203';planner=parent/'intern-navdp/best.pt'
        def planner_ready():
            state_path=parent/'pipeline-status.json'
            if state_path.exists() and json.loads(state_path.read_text()).get('status')=='failed':raise RuntimeError('Parent planner queue failed')
            summary=parent/'intern-navdp/summary.json'
            return planner.exists() and summary.exists() and json.loads(summary.read_text()).get('status')=='completed'
        wait_for('waiting-trained-DepthPro2-planner-for-full-replay',planner_ready)
        stage('full-replay','export_reality_view.py',common+['--checkpoint',run/'full-temporal/best.pt','--planner',planner,'--output',run/'replay-full','--episodes','4','--frames','96'],run/'replay-full/summary.json')
        stage('full-profile','profile_reality.py',['--data',data,'--checkpoint',run/'full-temporal/best.pt','--planner',planner,'--output',run/'profile-full'],run/'profile-full/summary.json')
        stage('full-final-report','report_reality.py',['--run',run],run/'report-full/results.json')
        status['status']='completed';publish('completed')
    except BaseException as error:
        status['status']='failed';status['error']=repr(error);publish(status.get('phase','initialization'));raise


if __name__=='__main__':main()
