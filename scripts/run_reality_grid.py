"""Finite serialized authorized grid study; preserve the completed old experiment."""
from pathlib import Path
from datetime import datetime,timezone
import fcntl,json,os,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.navdp_intern_data import digest,save_json
run=ROOT/'runs/reality-grid-20261204';depth=str(ROOT/'.venvs/depth/bin/python');python=str(ROOT/'.venvs/navdp/bin/python')
lock=open(run/'pipeline.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
checks=json.loads((run/'checks/verification.json').read_text());assert checks['passed']
for p in ['runs/depthpro2-uve-20261203/pipeline-status.json','runs/online-replay-20261204/train/summary.json']:
 assert json.loads((ROOT/p).read_text())['status']=='completed'
assert json.loads((ROOT/'runs/reality-view-20261203/review-full-20261204/audit.json').read_text())['grid_trigger']['satisfied']
frozen=json.loads((run/'source-sha256.json').read_text())
def verify_sources():
 for p,h in frozen.items():assert digest(ROOT/p)==h,p
 for manifest in ['runs/reality-view-20261203/source-sha256.json','runs/reality-view-20261203/recovery-source-sha256.json','runs/depthpro2-uve-20261203/source-sha256.json']:
  for p,h in json.loads((ROOT/manifest).read_text()).items():assert digest(ROOT/p.removeprefix('/work/'))==h,p
statusfile=run/'pipeline-status.json';status=json.loads(statusfile.read_text()) if statusfile.exists() else {'status':'running','started_at':datetime.now(timezone.utc).isoformat(),'stages':[],'budget':'two single-frame diffusion arms, one full epoch each; 770915 train /129905 val; no UVE updates'}
def stage(name,cmd,marker):
 verify_sources()
 if shutil.disk_usage(run).free<60*2**30:raise RuntimeError('Free disk below 60GiB')
 old=next((s for s in status['stages'] if s['name']==name and s.get('exit_code')==0),None)
 if old:
  assert marker.exists() and digest(marker)==old['marker_sha256'];return
 entry={'name':name,'command':cmd,'started_at':datetime.now(timezone.utc).isoformat()};status['status']='running';status['phase']=name;status['stages'].append(entry);save_json(statusfile,status)
 with open(run/f'{name}.log','a') as f:
  result=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
 entry['exit_code']=result.returncode;entry['finished_at']=datetime.now(timezone.utc).isoformat();save_json(statusfile,status)
 if result.returncode:raise RuntimeError(f'{name} failed: {result.returncode}')
 if not marker.is_file():raise FileNotFoundError(marker)
 entry['marker_sha256']=digest(marker);entry['marker']=str(marker.relative_to(ROOT));save_json(statusfile,status)
def train_cmd(grid,smoke=False):
 cache=run/('smoke-cache' if smoke else 'full-cache');output=run/(f'gpu-check-{grid}' if smoke else f'train-grid{grid}')
 cmd=[python,'-u','scripts/train_reality_grid.py','--data',str(cache/f'data{grid}'),'--output',str(output),'--grid',str(grid),'--kind','diffusion','--epochs','1','--batch-size','32','--width','16','--seed','17','--lr','0.0002','--device','cuda','--eval-frames','256','--eval-steps','20']
 if smoke:cmd+=['--allow-partial-data','--max-steps','2','--eval-frames','8','--eval-steps','2']
 if (output/'last.pt').exists() and not (output/'summary.json').exists():cmd+=['--resume']
 return cmd,output/'summary.json'
try:
 for grid in [8,14]:
  cmd,marker=train_cmd(grid,True);stage(f'gpu-small-{grid}',cmd,marker)
 stage('prepare-full',[depth,'-u','scripts/prepare_reality_grid.py','--data','runs/reality-view-20261203/full-data','--output',str(run/'full-cache'),'--snapshot','/cache/datasets--InternRobotics--InternData-N1/snapshots/7b05993b21813c3787f2f7f604bfc22b80c48c8e'],run/'full-cache/summary.json')
 for grid in [8,14]:
  cmd,marker=train_cmd(grid);stage(f'train-{grid}',cmd,marker)
  dest=run/f'eval-grid{grid}'
  stage(f'evaluate-{grid}',[python,'-u','scripts/evaluate_reality_grid.py','--data',str(run/f'full-cache/data{grid}'),'--checkpoint',str(run/f'train-grid{grid}/best.pt'),'--output',str(dest),'--device','cuda','--batch-size','16','--steps','20'],dest/'summary.json')
  stage(f'numpy-{grid}',[python,'scripts/verify_reality_metrics.py','--evaluation',str(dest)],dest/'numpy-verification.json')
 status.update(status='completed',phase='completed',finished_at=datetime.now(timezone.utc).isoformat());save_json(statusfile,status)
except BaseException as error:
 status.update(status='failed',error=repr(error),failed_at=datetime.now(timezone.utc).isoformat());save_json(statusfile,status);raise
