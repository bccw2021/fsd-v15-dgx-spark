"""Replay causal reads without importing observed wide images or GPU modules."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from V2.atlas_views import detail
from . import route
from V2.atlas_views.geometry import path
from V2.atlas_views.inputs import ROOT, sha
from V2.atlas_views.test_detail import _head

R = ROOT/'runs'
PRIOR = R/'v2-atlas-factor-20261209'
OUT = R/'v2-atlas-memory-20261209'/'attention'
TEST = ('f0-pan_left','f1-pan_right','p110-pan_right','p244-pan_left')
LAMP = R/'v2-pan-lamp-yaw-20261209'
WEIGHT = LAMP/'training/joint/epoch-1.pt'
CLASSES = [(R/'v2-pan-retrieval-20261209/reader.py','LocalCrossAttention','reader',(6912,)),
           (R/'v2-pan-contrast-20261209/network.py','Detail','detail',()),
           (LAMP/'objectives.py','PhaseReader','phase',())]


def read(p):
    return json.loads(p.read_text())


def modules():
    assert read(WEIGHT.parent/'result.json')['checkpoints'][WEIGHT.name] == sha(WEIGHT)
    state = torch.load(WEIGHT,map_location='cpu',weights_only=True)
    assert state['step']==58
    net=[]
    for file,cls,field,params in CLASSES:
        obj=_head(file,cls)(*params)
        obj.load_state_dict(state[field],strict=True)
        net.append(obj.eval().requires_grad_(False))
    return net


def load_history(case):
    import hashlib
    src,turn=case.split('-')
    folder=(LAMP/'fresh' if src.startswith('f') else R/'v2-pan-shape-20261209')/'history'
    file=folder/f'{src}.npz'
    meta=next(r for r in read(folder/'complete.json')['samples'] if r['key']==src)
    assert sha(file)==meta['file_sha256']
    z=dict(np.load(file,allow_pickle=False))
    prior=read(PRIOR/case/'both/result.json')
    with np.load(PRIOR/'inputs'/f'{src}.npz',allow_pickle=False) as obs:
        for a,b in [('ids','ids'),('K','K'),('t','times'),('v','speeds')]:
            assert np.array_equal(z[a],obs[b]),(src,a)
        assert (z['tc']<=z['t']).all()
        assert hashlib.sha256(obs['rgb'].tobytes()).hexdigest()==prior['input_sha']
    assert hashlib.sha256(z['late'].tobytes()).hexdigest()==prior['feature_sha']
    poses=path(turn,61)
    assert np.array_equal(poses,np.load(PRIOR/case/'both/poses.npy'))
    return z,poses,prior,sha(file)


def new_mask(poses,K):
    # Rebuild the exact coarse direction test used by atlas_views.runtime.
    yy,xx=torch.meshgrid(torch.arange(16),torch.arange(28),indexing='ij')
    uv=torch.tensor(K,dtype=torch.float32)
    nx=(xx*16+7.5-uv[0,2])/uv[0,0];ny=(yy*16+7.5-uv[1,2])/uv[1,1]
    a=torch.tensor(np.arctan2(poses[1:,0,2],poses[1:,2,2]),dtype=torch.float32)[:,None,None]
    z=a.cos()-nx*a.sin()
    u=(a.cos()*nx+a.sin())/z*uv[0,0]+uv[0,2]
    v=ny/z*uv[1,1]+uv[1,2]
    return ~((z>0)&(u>=0)&(u<=447)&(v>=0)&(v<=255))


@torch.no_grad()
def replay(case,net,filtered):
    hist,poses,prior,source_sha=load_history(case)
    y=new_mask(poses,hist['K'])
    group_weight=y.reshape(15,4,448).float().mean(1).repeat_interleave(4,dim=0)
    dep=torch.from_numpy(hist['depth']).clone()
    assert torch.equal(y,route.outside(poses,hist['K'],'cpu'))
    snapshots=[]
    reader,high,phase=net
    wrapped=detail._read
    position=0
    def capture(reader,high,phase,h,progress,yaw):
        nonlocal position
        count=len(progress)
        raw=h['gate'].reshape(count,448).clone()
        outside=y[position:position+count].reshape(count,448)
        actual=raw
        if filtered: assert not (raw[~outside]>0).any() and not ((raw>0)&(raw<.25)).any()
        h=dict(h,gate=actual.reshape(1,-1))
        w=torch.zeros(count*448,100,dtype=torch.float32)
        def recorder(_,args):
            _,_,_,weights,pos=args
            w[pos]=weights.detach()
        handle=high.register_forward_pre_hook(recorder)
        try:
            features=wrapped(reader,high,phase,h,progress,yaw)
        finally:
            handle.remove()
        ids=h['ids'].reshape(count*448,100)
        assert not (w[ids<0]!=0).any()
        assert torch.allclose(w.sum(1),(actual.reshape(-1)>0).float(),atol=2e-6)
        if filtered:assert not (ids>=15*448).any()
        actual=actual if filtered else actual*group_weight[position:position+count]
        snapshots.append(dict(raw=raw,gate=actual,ids=ids.reshape(count,448,100).short(),
                              weights=w.reshape(count,448,100)))
        position+=count
        return features
    args=(reader,high,phase,torch.from_numpy(hist['early']),torch.from_numpy(hist['late']),
          dep,hist['t'],poses,hist['K'])
    if filtered:
        with patch.object(route,'_read',capture):
            a,unknown,maps=route.retrieve(*args,speeds=hist['v'])
    else:
        with patch.object(detail,'_read',capture):
            a,stats=detail.detail_condition(*args,speeds=hist['v'])
    assert position==60
    if not filtered:
        a[:,1:]*=group_weight[::4].view(1,15,1,16,28)
    nonzero=int(a[0].abs().sum(1).gt(0).sum())
    if not filtered:
        support_diff=np.asarray(stats['support'])-np.asarray(prior['detail']['support'])
    data={k:torch.cat([s[k] for s in snapshots]).numpy() for k in snapshots[0]}
    data.update(outside=y.numpy().reshape(60,448),K=hist['K'],poses=poses,history_ids=hist['ids'])
    if filtered:
        assert (data['gate'][~data['outside']]==0).all()
        data['raw']=maps['raw'].reshape(60,448).numpy()
        np.testing.assert_array_equal(data['gate']>0,maps['supported'].reshape(60,448).numpy())
        data['missing']=unknown[0,1:,0].numpy()
    meta=dict(history_sha=source_sha,feature_sha=prior['feature_sha'],source=str((PRIOR/case).relative_to(ROOT)),
              nonzero=nonzero,support=None if filtered else stats['support'],past_only=filtered,
              support_max_abs_to_gpu=None if filtered else int(abs(support_diff).max()),
              nonzero_diff_to_gpu=None if filtered else nonzero-prior['detail']['detail_nonzero'])
    return data,meta


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    assert sha(OUT/'PLAN.md')==(OUT/'PLAN.sha256').read_text().split()[0]
    torch.set_num_threads(2)
    net=modules()
    files=[f for f,*_ in CLASSES]+[WEIGHT,Path(detail.__file__),Path(route.__file__),Path(__file__)]
    manifest=dict(files={str(f.relative_to(ROOT)):sha(f) for f in files},torch=str(torch.__version__),
                  numpy=np.__version__,device='cpu',plan=sha(OUT/'PLAN.md'),cases={})
    for case in TEST:
        parts={}
        for label,filtered in [('old',False),('past',True)]:
            data,m=replay(case,net,filtered)
            name=OUT/f'{case}-{label}.npz'
            if not args.check:np.savez_compressed(name,**data)
            with np.load(name) as stored:
                for k,v in data.items():np.testing.assert_array_equal(stored[k],v,err_msg=k)
            m.update(sha=sha(name))
            parts[label]=m
            print(case,label,'nonzero',m['nonzero'],'vs GPU',m['support_max_abs_to_gpu'],m['nonzero_diff_to_gpu'],flush=True)
        manifest['cases'][case]=parts
    dest=OUT/'trace.json'
    if args.check:assert read(dest)==manifest
    else:dest.write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':main()
