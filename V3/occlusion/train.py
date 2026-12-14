"""Fit to frozen cached training pairs only. Loss sees the future, model inputs do not."""
import json, time, platform
import numpy as np
import torch
from torch.nn import functional as F
from V3.common import ROOT,sha,read,save,digest
from V3.memory.gate import flatten,masks,features,restore
from .texture import Fill
from pathlib import Path

DATA=ROOT/'runs/v3-memory-20261213'
OUT=ROOT/'runs/v3-occlusion-20261214/texture'

def get_pairs():
    rows=read(DATA/'data/index.json')
    old=read(ROOT/'runs/v3-late-20261214/smooth/metrics.json')
    exclude={w['route'] for w in old['windows']}
    dates={r.split('|')[-1][:10] for r in exclude}
    valid={r['key']:r for r in rows if r['split']=='train' and r['route'] not in exclude and r['day'] not in dates}
    jobs=read(DATA/'fit/steps.json'); order=read(DATA/'fit/config.json')['order']
    assert len(jobs)==len(order)==50
    batch=[];sources={}
    for (k,f),r in zip(order,jobs,strict=True):
        assert k in valid and k==r['key'] and f==r['flip'] and r['split']=='train'
        p=DATA/'fit/latents'/(k+('-flip' if f else '')+'.npz')
        with np.load(p,allow_pickle=False) as d:
            x=torch.tensor(d['source']);g=torch.tensor(d['prediction'])
            assert digest(x.bfloat16())==r['source'] and digest(g.bfloat16())==r['output']
            y=torch.tensor(d['target'])
            m=masks(torch.tensor(d['missing']))
            car=masks(torch.tensor(d['mask'][1:]))
            theta=torch.tensor(np.degrees(np.arctan2(d['poses'][4::4,0,2],d['poses'][4::4,2,2])),dtype=torch.float32)
            batch.append((flatten(x),flatten(g),m,flatten(y),car,theta))
        sources[p.name]=dict(sha256=sha(p),route=valid[k]['route'],day=valid[k]['day'],key=k,flip=f)
    return tuple(torch.cat(v) for v in zip(*batch)),sources

def loss(out,y,w):
    def l(d,wt):return (d.abs().mean(1,keepdim=True)*wt).sum()/wt.sum()
    a=l(out-y,w)
    edge=.5*(l((out-y).diff(dim=2),w[:,:,1:])+l((out-y).diff(dim=3),w[:,:,:,1:]))
    return a+.65*edge

def main():
    assert not (OUT/'adapter.pt').exists()
    torch.set_num_threads(4)
    torch.manual_seed(17)
    start=time.monotonic()
    (src,g,m,y,c,theta),srcs=get_pairs()
    gate=restore('cpu')
    base=torch.lerp(g,src,gate(features(src,g,m,theta)))
    net=Fill()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.015)
    w=(m+.02)*(1+c*1.5)
    ids=torch.nonzero(m.sum((1,2,3))>1).flatten()
    print('train',len(srcs),len(ids),'active',float(m.sum()),flush=True)
    records=[]
    for i in range(180):
        idx=ids[torch.randint(len(ids),(10,))]
        delta=net(src[idx],g[idx],m[idx])*m[idx]
        objective=loss(base[idx]+delta,y[idx],w[idx])+ .05*delta.abs().mean()
        opt.zero_grad(set_to_none=True);objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        records.append(float(objective.detach()))
    with torch.no_grad():
        pred=base+net(src,g,m)*m
        stats=dict(before=float(loss(base,y,w)),after=float(loss(pred,y,w)))
    cfg=dict(seed=17,batch=10,steps=180,lr=.002,wd=.015,optimizer='AdamW',shape=str(net),
        params=sum(p.numel() for p in net.parameters()),source=sha(Path(__file__).with_name('texture.py')),
        script=sha(__file__),objective='L1 + 0.65 times spatial difference L1 + 0.05 times residual L1',
        active=ids.tolist(),samples=srcs,device='CPU',torch=str(torch.__version__),python=platform.python_version())
    OUT.mkdir(exist_ok=True)
    pt=OUT/'adapter.pt'
    torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),config=cfg,epoch=1,step=180,
                    rng=torch.get_rng_state(),loss=records),pt)
    save(OUT/'summary.json',dict(config=cfg,training_only=stats,sha256=sha(pt),loss=records,seconds=time.monotonic()-start))
    print(stats,sha(pt))
if __name__=='__main__':main()
