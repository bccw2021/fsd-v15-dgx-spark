"""Real-pair initialization, 8-grid parity and exact CPU resume before full study."""
from pathlib import Path
import hashlib,json,subprocess,sys
import numpy as np
import torch
from torch.utils.data import default_collate
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.reality_data import RealityPairs
from scripts.reality_model import VisualGenerator
from scripts.reality_grid_model import GridVisualGenerator
from scripts.navdp_intern_data import save_json
run=ROOT/'runs/reality-grid-20261204';cache=run/'smoke-cache';out=run/'checks';out.mkdir(exist_ok=True)
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
def state_hash(state):
 h=hashlib.sha256()
 for k,v in state.items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def equal(a,b):
 if torch.is_tensor(a):assert torch.equal(a,b)
 elif isinstance(a,np.ndarray):assert np.array_equal(a,b)
 elif isinstance(a,dict):
  assert a.keys()==b.keys()
  for k in a:equal(a[k],b[k])
 elif isinstance(a,(list,tuple)):
  assert len(a)==len(b)
  for x,y in zip(a,b):equal(x,y)
 else:assert a==b,(a,b)
data={g:RealityPairs(cache/f'data{g}','train') for g in [8,14]}
assert data[8].items==data[14].items
assert all(data[8].token(i)==data[14].token(i) for i in range(len(data[8])))
batches={g:default_collate([data[g][i] for i in [0,1,2,3]]) for g in [8,14]}
for k in ['target','source','geometry','view','visible']:assert torch.equal(batches[8][k],batches[14][k]),k
hashes={};params={}
for g in [8,14]:
 torch.manual_seed(17);m=GridVisualGenerator('diffusion',16,g);hashes[g]=state_hash(m.state_dict());params[g]=sum(x.numel() for x in m.parameters())
 loss=m.loss(batches[g],torch.Generator().manual_seed(18));loss.backward();assert torch.isfinite(loss)
 assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
 if g==8:
  old=VisualGenerator('diffusion',16);old.load_state_dict(m.state_dict());b=batches[8]
  x=m.sample(b['features'],b['geometry'],b['view'],torch.Generator().manual_seed(317),2)
  y=old.sample(b['features'],b['geometry'],b['view'],torch.Generator().manual_seed(317),2)
  assert torch.equal(x,y),'Grid8 changed original forward'
assert hashes[8]==hashes[14];assert params[8]==params[14]==111619
checks={}
for g in [8,14]:
 common=[sys.executable,'scripts/train_reality_grid.py','--data',str(cache/f'data{g}'),'--grid',str(g),'--kind','diffusion','--device','cpu','--batch-size','4','--width','16','--epochs','1','--eval-frames','8','--eval-steps','2','--allow-partial-data']
 for label,steps,resume in [('continuous',4,False),('resumed',2,False),('resumed',4,True)]:
  dest=out/f'grid{g}-{label}';cmd=common+['--output',str(dest),'--max-steps',str(steps)]+(['--resume'] if resume else [])
  with open(out/f'grid{g}-{label}-{steps}.log','w') as log:subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
 a=torch.load(out/f'grid{g}-continuous/last.pt',map_location='cpu',weights_only=False);b=torch.load(out/f'grid{g}-resumed/last.pt',map_location='cpu',weights_only=False)
 for k in ['config','model','optimizer','global_step','epoch','next_batch','noise_rng','torch_rng','numpy_rng','python_rng','epoch_loss_sum','epoch_seen']:equal(a[k],b[k])
 assert a['global_step']==4 and a['optimizer']['state']
 checks[g]={'exact_resume':True,'steps':4,'parameters':params[g],'initial_state_sha256':hashes[g],'final_state_sha256':state_hash(a['model'])}
result={'passed':True,'real_training_pairs':len(data[8]),'grids':checks,'original_grid8_forward_bitwise_equal':True,'paired_targets_geometry_views_tokens_equal':True,'gradient_and_optimizer_finite':True,'scope':'real cached RGB-D pairs; CPU 4-step continuous vs 2+resume2; not accuracy evidence'}
save_json(out/'verification.json',result);print(json.dumps(result))
