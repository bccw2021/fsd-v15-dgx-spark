"""Hold one entire training trip out at a time. Never select a model using replay labels."""
from __future__ import annotations
from argparse import ArgumentParser
from collections import Counter
from statistics import mean
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .track_head import OUT,TRAIN,ROOT,sha,read,save,CKPT


def split():
    train=read(TRAIN/'data/index.json')
    replay=[r for r in read(ROOT/'runs/v2-camera-wide-20261213/wide/index.json') if r['split']=='replay']
    assert (len(train),len(replay))==(32,47) and all(t['split']=='train' for t in train)
    groups={}
    for key in ('route','day','video_sha256'):
        a,b=[set(w[key] for w in subset) for subset in (train,replay)]
        assert a.isdisjoint(b)
        groups[key]=dict(train=len(a),replay=len(b),overlap=sorted(a&b))
    return groups


def refit(rows,holdout,cfg):
    torch.manual_seed(cfg['seed'])
    tr=[r for r in rows if r['route']!=holdout]
    test=[r for r in rows if r['route']==holdout]
    freq=Counter(r['route'] for r in tr)
    weights=torch.tensor([1/freq[r['route']] for r in tr])
    weights/=weights.sum()
    x=torch.tensor([r['x'] for r in tr],dtype=torch.float32)
    y=torch.tensor([r['target'] for r in tr],dtype=torch.float32)
    net=nn.Linear(len(cfg['inputs']),1)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    for _ in range(cfg['epochs']):
        opt.zero_grad(set_to_none=True)
        base=F.binary_cross_entropy_with_logits(net(x).flatten(),y,reduction='none')
        loss=weights@base+cfg['l2']*net.weight.square().sum()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),cfg['max_norm'],error_if_nonfinite=True)
        opt.step()
    if not test:
        state=torch.load(CKPT,weights_only=True,map_location='cpu')
        assert all(torch.equal(p,state['model'][name]) for name,p in net.state_dict().items())
        return True
    with torch.no_grad():
        preds=net(torch.tensor([r['x'] for r in test])).flatten().sigmoid()
        truth=torch.tensor([r['target'] for r in test])
        baseline=weights@y
        return dict(holdout=holdout,tracks=len(test),constant=float(baseline),
                    mse=float((preds-truth).square().mean()),constant_mse=float((baseline-truth).square().mean()))


def main(check=False):
    torch.set_num_threads(2)
    cfg=read(OUT/'summary.json')
    records=read(OUT/'tracks.json')
    assert sha(CKPT)==cfg['sha256'] and sha(OUT/'tracks.json')==cfg['tracks_sha256']
    folds=[refit(records,r,cfg['config']) for r in sorted(set(r['route'] for r in records))]
    data=dict(sha256=sha(CKPT),split=split(),weights_reproduced=refit(records,None,cfg['config']),
              routes=len(folds),mse=mean(f['mse'] for f in folds),constant_mse=mean(f['constant_mse'] for f in folds),
              improved=sum(f['mse']<f['constant_mse'] for f in folds),folds=folds)
    out=OUT/'calibration.json'
    if check or out.exists():assert data==read(out)
    else:save(out,data)
    print({k:v for k,v in data.items() if k!='folds'})

if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--check',action='store_true')
    main(parser.parse_args().check)
