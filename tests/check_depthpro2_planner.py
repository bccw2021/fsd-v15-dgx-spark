"""Real-window checks: cached features, all downstream gradients and online UVE."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.depthpro2_uve import DepthPro2UVE
from scripts.navdp_depthpro2_model import DepthProInternWindows, NavDPDepthPro2
from scripts.navdp_intern_data import save_json

torch.set_num_threads(4);torch.manual_seed(17)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
run=ROOT/'runs/depthpro2-uve-20261203'
dataset=DepthProInternWindows(run/'data','train')
sample=dataset[0]
row,start=dataset.items[0];record=dataset.records[row]
frames=np.arange(start-7,start+1);valid=frames>=0
images=torch.tensor(np.stack([np.asarray(Image.open(run/'data'/record['path']/'rgb_contract'/f'{i}.png')) for i in frames[valid]]),device='cuda')
uve=DepthPro2UVE(frozen=False).cuda().eval()
features=uve(images)
cached=sample['rgb'][valid].cuda()
torch.testing.assert_close(features.float(),cached,atol=.05,rtol=.001)
batch={k:v[None].cuda() for k,v in sample.items() if torch.is_tensor(v)}
online=features.new_zeros(8,64,384);online[torch.tensor(valid,device='cuda')]=features
batch['rgb']=online[None]
model=NavDPDepthPro2(decoder_layers=1).cuda()
with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=model.training_loss(batch)
loss.backward()
gradients={}
for name,module in [('uve_last_block',uve.model.encoder.blocks[-1]),('rgb_adapter',model.rgb_adapter),
                    ('camera_identity',model.camera_embedding),('depth_condition',model.depth_encoder),
                    ('fusion',model.fusion),('decoder',model.decoder),('noise_head',model.noise_head),('score_head',model.critic_head)]:
    grads=[p.grad for p in module.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads),name
    gradients[name]=sum(g.abs().sum().item() for g in grads)
    assert gradients[name]>0,name
model.eval()
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    a,s=model.sample(batch,torch.Generator(device='cuda').manual_seed(33))
    changed=dict(batch);changed['target']=batch['target']+100;changed['actions']=batch['actions']+2
    b,t=model.sample(changed,torch.Generator(device='cuda').manual_seed(33))
    torch.testing.assert_close(a,b,atol=0,rtol=0);torch.testing.assert_close(s,t,atol=0,rtol=0)
    changed=dict(batch);changed['rgb']=batch['rgb'].detach().clone()
    changed['rgb'][~batch['history_valid']]=float('nan')
    c,u=model.sample(changed,torch.Generator(device='cuda').manual_seed(33))
    torch.testing.assert_close(a,c,atol=0,rtol=0)
assert a.shape==(1,3,24,2)
# Independently regenerate an existing road cache entry from its saved RGB.
manifest=json.loads((ROOT/'runs/comma-full-20261202/data/manifest.json').read_text())
entry=manifest['segments'][0];base=ROOT/'runs/comma-full-20261202/data'
rgb=np.load(base/f"{entry['key']}-rgb.npy",mmap_mode='r')[:1].copy()
with torch.no_grad():
    _,taps,shape=uve(torch.tensor(rgb,device='cuda'),return_taps=True)
    road=F.adaptive_avg_pool2d(taps[-1].transpose(1,2).reshape(1,384,*shape),(2,4)).flatten(1)
expected=torch.tensor(np.load(base/f"{entry['key']}-features.npy")[:1],device='cuda')
torch.testing.assert_close(road,expected,atol=.002,rtol=1e-4)
result={'passed':True,'real_window':sample['token'],'gradient_l1':gradients,
        'cached_fp16_max_abs':(features.float()-cached).abs().max().item(),
        'road_existing_cache_max_abs':(road-expected).abs().max().item(),
        'future_labels_ignored_by_inference':True,'missing_history_nan_isolated':True,
        'scope':'gradient and cache equivalence checks, not a fine-tuning or driving accuracy result'}
save_json(run/'planner-verification.json',result);print(json.dumps(result))
