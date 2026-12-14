"""Supervised detail retention inside the latent video. One scalar per 8x8 latent site."""
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from V3.common import sha,read,save,digest
from .paths import RUN

ROOT=RUN/'readout'
CKPT=ROOT/'gate.pt'
LIMIT=math.degrees(math.atan(415.5/650.5432366)-math.atan(223.5/650.5432366))

def mean3(x):
    return F.avg_pool2d(x,3,1,1,count_include_pad=False)
def mag(x):
    return x.abs().mean(1,keepdim=True)
def flatten(x):
    return x[:,:,1:].transpose(1,2).reshape(-1,16,32,56).float()
def masks(x):
    return F.avg_pool2d(x.reshape(-1,1,256,448).float(),8).reshape(-1,4,32,56).mean(1,keepdim=True)
def features(src,gen,m,theta):
    a=mag(src-mean3(src))
    b=mag(gen-mean3(gen))
    e=mag(src-gen)
    t=(theta.abs()/30.).clamp_max(1.5).reshape(-1,1,1,1).expand_as(m)
    return torch.cat([a,b,mean3(a),mean3(b),e,mean3(e),m,mean3(m),t,
                      (a-b)/(a+b+.02),(mean3(a)-mean3(b))/(mean3(a)+mean3(b)+.02)],1)

class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(11,16,1),nn.SiLU(),nn.Conv2d(16,1,1))
    def forward(self,x):
        alpha=.97*self.net(x).sigmoid()
        return .75*alpha+.25*mean3(alpha)

def objective(out,target,w):
    # Hard boundaries and the amount of local detail are supervised independently.
    pix=mag(out-target)
    detail=mag((out-mean3(out))-(target-mean3(target)))
    strength=(mean3(mag(out-mean3(out)))-mean3(mag(target-mean3(target)))).abs()
    return ((pix+.5*detail+1.5*strength)*w).sum()/w.sum()

def training_data():
    cfg=read(RUN/'fit/config.json')
    rows=read(RUN/'fit/steps.json')
    assert len(rows)==len(cfg['order'])==50
    batch=[]
    files={}
    for job,(key,flip) in zip(rows,cfg['order'],strict=True):
        assert job['split']=='train' and job['key']==key and flip==job['flip']
        path=RUN/'fit/latents'/(key+('-flip' if flip else '')+'.npz')
        files[path.name]=sha(path)
        with np.load(path) as f:
            q=torch.as_tensor(f['source'])
            p=torch.as_tensor(f['prediction'])
            assert digest(q.bfloat16())==job['source'] and digest(p.bfloat16())==job['output']
            src=flatten(q)
            gen=flatten(p)
            y=flatten(torch.as_tensor(f['target']))
            miss=masks(torch.as_tensor(f['missing']))
            car=masks(torch.as_tensor(f['mask'][1:]))
            pose=f['poses']
            theta=torch.as_tensor(np.rad2deg(np.arctan2(pose[4::4,0,2],pose[4::4,2,2])),dtype=torch.float32)
            x=features(src,gen,miss,theta)
            batch.append((src,gen,y,x,1+2*miss+6*car))
    return [torch.cat(group) for group in zip(*batch)],files

def fit():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    assert not CKPT.exists()
    (src,p,y,x,w),files=training_data()
    model=Gate()
    opt=torch.optim.AdamW(model.parameters(),lr=.014,weight_decay=.01)
    steps=[]
    for i in range(120):
        opt.zero_grad(set_to_none=True)
        a=model(x)
        out=torch.lerp(p,src,a)
        loss=objective(out,y,w)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        steps.append(dict(step=i+1,objective=float(loss.detach()),grad=float(norm)))
    with torch.no_grad():
        a=model(x)
        out=torch.lerp(p,src,a)
        assert torch.isfinite(out).all() and ((a>=0)&(a<=.97)).all()
        cfg=dict(samples=50,unique=32,full_batch=True,seed=17,epochs=120,optimizer='AdamW',lr=.014,weight_decay=.01,
                 source_files=files,model_parameters=sum(v.numel() for v in model.parameters()),
                 weights=[1,.5,1.5],camera_sha=sha(RUN/'fit/adapter.pt'),code=sha(Path(__file__)),
                 estimated_from='per-step cached training outputs, pre-update camera weights')
        ROOT.mkdir(exist_ok=True)
        torch.save(dict(config=cfg,epoch=120,step=120,model=model.state_dict(),optimizer=opt.state_dict(),
                        rng=torch.get_rng_state(),history=steps),CKPT)
        save(ROOT/'summary.json',dict(config=cfg,gate_sha=sha(CKPT),train_only=True,
             objective={k:float(objective(t,y,w)) for k,t in [('source',src),('generated',p),('gate',out)]},
             initial=steps[0],final=steps[-1],mean_alpha=float(a.mean())))
        save(ROOT/'steps.json',steps)
        print('fitted',float(a.mean()),read(ROOT/'summary.json')['objective'])

def restore(device):
    info=read(ROOT/'summary.json')
    assert sha(CKPT)==info['gate_sha'] and sha(Path(__file__))==info['config']['code']
    data=torch.load(CKPT,map_location='cpu',weights_only=True)
    assert data['config']==info['config'] and data['epoch']==120
    model=Gate()
    model.load_state_dict(data['model'])
    return model.to(device).eval().requires_grad_(False)

def apply(net,z,out,missing,pose):
    # No modification of the cutoff latent. Small turns retain the original output bit for bit.
    theta=np.rad2deg(np.arctan2(pose[4::4,0,2],pose[4::4,2,2]))
    if abs(theta[-1])<=LIMIT:return out,None
    src,p=flatten(z),flatten(out)
    x=features(src,p,masks(missing),p.new_tensor(theta))
    a=net(x)
    y=torch.lerp(p,src,a).transpose(0,1)[None]
    return torch.cat((out[:,:,:1],y.to(out)),2),a

if __name__=='__main__':fit()
