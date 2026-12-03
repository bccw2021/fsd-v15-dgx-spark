"""Sequential, resumable Depth Pro 2 road and InternData experiment queue."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.navdp_intern_data import digest, save_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--list-stages',action='store_true')
    args=p.parse_args()
    run=args.run
    depth=str(ROOT/'.venvs/depth/bin/python'); nav=str(ROOT/'.venvs/navdp/bin/python')
    road=Path('runs/comma-full-20261202/data')
    original=Path('runs/navdp-intern-full-20261202/data')
    stages=[]
    def add(name,exe,script,arguments,marker):
        stages.append({'name':name,'command':[exe,'-u',f'scripts/{script}',*map(str,arguments)],'marker':str(marker)})
    add('road-navdp',nav,'train_depthpro2_road.py',
        ['--data',road,'--output',run/'road-navdp','--epochs',5,'--min-epochs',5,'--batch-size',32,'--workers',2],run/'road-navdp/summary.json')
    add('road-regression',depth,'train_comma_pilot.py',
        ['--data',road,'--output',run/'road-regression','--epochs',5,'--batch-size',32,'--lr',1e-4],run/'road-regression/summary.json')
    for kind,directory in [('regression','road-regression'),('road','road-navdp')]:
        add(f'{directory}-verify',nav,'evaluate_depthpro2_experiment.py',
            ['--kind',kind,'--data',road,'--checkpoint',run/directory/'last.pt','--output',run/f'{directory}-verified'],
            run/f'{directory}-verified/summary.json')
    add('prepare-intern',depth,'prepare_depthpro2_intern.py',
        ['--snapshot',args.snapshot,'--output',run/'data'],run/'data/manifest.json')
    # Same architecture, same full-cache permutation, same 2,000 updates and validation windows.
    add('intern-matched-reference',nav,'train_depthpro2_navdp.py',
        ['--data',original,'--output',run/'intern-matched-reference','--epochs',5,'--min-epochs',5,
         '--batch-size',32,'--max-steps',2000,'--reference-features'],run/'intern-matched-reference/summary.json')
    add('intern-matched-depthpro2',nav,'train_depthpro2_navdp.py',
        ['--data',run/'data','--output',run/'intern-navdp','--epochs',5,'--min-epochs',5,
         '--batch-size',32,'--max-steps',2000],run/'intern-matched-depthpro2.json')
    for directory,data,ref in [('intern-matched-reference',original,True),('intern-navdp',run/'data',False)]:
        label='intern-reference-verified' if ref else 'intern-matched-verified'
        add(label,nav,'evaluate_depthpro2_experiment.py',
            ['--kind','intern','--data',data,'--checkpoint',run/directory/'last.pt','--output',run/label,'--limit',4096,
             *(['--reference-features'] if ref else [])],run/label/'summary.json')
    add('intern-full-train',nav,'train_depthpro2_navdp.py',
        ['--data',run/'data','--output',run/'intern-navdp','--epochs',5,'--min-epochs',5,
         '--batch-size',32,'--resume'],run/'intern-navdp/summary.json')
    add('intern-full-verify',nav,'evaluate_depthpro2_experiment.py',
        ['--kind','intern','--data',run/'data','--checkpoint',run/'intern-navdp/best.pt','--output',run/'intern-full-verified'],
        run/'intern-full-verified/summary.json')
    add('report',depth,'report_depthpro2_experiments.py',['--run',run],run/'results.json')
    if args.list_stages:
        print(json.dumps(stages,indent=2));return
    run.mkdir(parents=True,exist_ok=True)
    lock=open(run/'pipeline.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status_path=run/'pipeline-status.json'
    if status_path.exists() and not args.resume:raise FileExistsError('Use --resume for this existing queue')
    for requirement in ['uve-verification.json','planner-verification.json','smoke-independent/summary.json','smoke-road-verified/summary.json']:
        if not (run/requirement).exists():raise ValueError(f'Missing preflight evidence: {requirement}')
    for name in ['uve-verification.json','planner-verification.json']:
        if not json.loads((run/name).read_text())['passed']:raise ValueError(f'Failed preflight: {name}')
    sources=json.loads((run/'source-sha256.json').read_text())
    state=json.loads(status_path.read_text()) if status_path.exists() else {'started_at':datetime.now(timezone.utc).isoformat(),'stages':[]}
    state.update(status='running',plan=stages)
    for stage in stages:
        name=stage['name'];marker=Path(stage['marker'])
        done=marker.exists()
        if done and name=='prepare-intern':done=json.loads(marker.read_text()).get('all_cached_scenes',False)
        if done and name=='intern-full-train':done=json.loads(marker.read_text()).get('status')=='completed'
        if done and name=='road-navdp':done=json.loads(marker.read_text()).get('status')=='completed'
        if done:continue
        for filename,expected in sources.items():
            if digest(ROOT/filename)!=expected:raise ValueError(f'Source changed since queue was frozen: {filename}')
        command=stage['command'].copy()
        if '--output' in command and 'train_' in command[2]:
            output=Path(command[command.index('--output')+1])
            if (output/'last.pt').exists() and '--resume' not in command:
                if name=='road-regression':
                    import torch
                    saved=torch.load(output/'last.pt',map_location='cpu',weights_only=True)
                    remaining=5-saved['epoch']
                    if remaining<=0:
                        save_json(marker,{'status':'completed','epochs':saved['epoch'],'global_step':saved['global_step'],
                                          'note':'Training complete before interruption; independent evaluation is queued.'})
                        continue
                    command[command.index('--epochs')+1]=str(remaining)
                command.append('--resume')
        record={'name':name,'command':command,'started_at':datetime.now(timezone.utc).isoformat()}
        state['stages'].append(record);state['phase']=name;save_json(status_path,state)
        with open(run/f'{name}.log','a',buffering=1) as log:
            completed=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
        record.update(exit_code=completed.returncode,finished_at=datetime.now(timezone.utc).isoformat())
        if completed.returncode:
            state.update(status='failed',failed_stage=name);save_json(status_path,state);raise SystemExit(completed.returncode)
        if name=='intern-matched-depthpro2':
            save_json(marker,json.loads((run/'intern-navdp/summary.json').read_text()))
        if not marker.exists():
            state.update(status='failed',reason='Expected output missing');save_json(status_path,state)
            raise RuntimeError(f'Missing completion evidence: {marker}')
        save_json(status_path,state)
    state.update(status='completed',phase='completed',finished_at=datetime.now(timezone.utc).isoformat())
    save_json(status_path,state)


if __name__=='__main__':main()
