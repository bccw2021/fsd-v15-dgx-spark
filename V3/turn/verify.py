"""Independent read-only input, coverage and outcome checks on completed replays."""
from collections import defaultdict
import argparse
import numpy as np
import torch
from V3.common import ROOT,read,save,digest,sha
from V3.evaluate import JOINT
from .paths import PRIOR,RUN

ARMS=['aligned','mask','search','tuned','sensor']


def fit_audit(complete=True):
    d=RUN/'fit'
    cfg=read(d/'config.json')
    checkpoint=torch.load(d/'portable.pt',map_location='cpu',weights_only=True)
    assert checkpoint['config']==cfg and checkpoint['epoch']==1 and checkpoint['step']==64
    assert checkpoint['history']==read(d/'steps.json')
    assert sum(x.numel() for x in checkpoint['model'].values())==49248
    assert set(checkpoint['model'])=={'up.weight','down.weight','flags.weight'}
    assert set(cfg['tuned'])=={'control_adapter.rank.'+k for k in checkpoint['model']}
    assert all(v['step'].item()==64 for v in checkpoint['optimizer']['state'].values())
    assert all(sha(ROOT/'V3/turn'/f)==h for f,h in cfg['sources'].items())
    assert cfg['request_sha']==sha(RUN/'requests.json')
    requests=read(RUN/'requests.json')
    all_rows=read(ROOT/'runs/v2-camera-wide-20261213/wide/index.json')
    a,b,c=[{k:set(w[k] for w in all_rows if w['split']==g) for k in ('day','route','video_sha256')} for g in ('train','dev','replay')]
    for k in a:assert not ((a[k]&b[k])|(a[k]&c[k])|(b[k]&c[k]))
    rows=checkpoint['history']
    assert [r['key'] for r in rows]==cfg['train_order'] and len(set(cfg['train_order']))==64
    for i,r in enumerate(rows,1):
        k=r['key']
        assert r['step']==i and np.isfinite(r['loss']) and r['split']=='train'
        assert abs(r['loss']-r['color']-.5*r['gradient']-.15*r['latent'])<2.e-6
        assert requests[k]['split']=='train' and all(np.all(np.asarray(requests[k][f])<=requests[k]['times_s']) for f in ['steer_time_s','speed_time_s'])
        with np.load(ROOT/'runs/v2-camera-landmarks-20261213/shots'/(k+'.npz')) as f:
            assert digest(f['target'])==r['truth_sha']
            assert requests[k]['ids'][-1]==f['target_ids'][0]
    if complete:
        assert sha(d/'adapter.pt')==read(d/'summary.json')['sha256']
        for r in read(d/'after.json'):
            assert r['split']=='dev' and r['key'] not in cfg['train_order']
            with np.load(ROOT/'runs/v2-camera-landmarks-20261213/shots'/(r['key']+'.npz')) as f:
                assert digest(f['target'])==r['truth_sha']
    return dict(updated_steps=sum(r['grad_norm']>0 for r in rows),optim_steps=64,
            parameters=cfg['parameters'],weight=sha(d/'adapter.pt'),train_dev_replay=[{k:len(v) for k,v in g.items()} for g in [a,b,c]])


def bilinear(im,points):
    # Independent pixel-coordinate interpolation. No call to torch sampling.
    x,y=points.T
    x=np.clip(x,0,im.shape[1]-1)
    y=np.clip(y,0,im.shape[0]-1)
    i,j=x.astype(int),y.astype(int)
    u,v=(x-i)[:,None],(y-j)[:,None]
    a=np.minimum(i+1,im.shape[1]-1)
    b=np.minimum(j+1,im.shape[0]-1)
    return (im[j,i]*(1-u)+im[j,a]*u)*(1-v)+(im[b,i]*(1-u)+im[b,a]*u)*v


def pairing(key,meta):
    base=RUN/'sensor'/key
    xy=np.load(base/'coords.npy')
    assert sha(base/'coords.npy')==meta['vertical']['coords_sha256']
    with np.load(base/'masks.npz') as f, np.load(RUN/'tuned'/key/'masks.npz') as original:
        outside=f['outside']
        added=f['current']&~original['current']
        assert len(xy)==outside.sum() and np.all(((xy<0)|(xy>[831,255])).any(1))
        assert not (added&~original['void']).any()
    im=np.load(RUN/'vertical'/(key+'.npy'))
    assert sha(RUN/'vertical'/(key+'.npy'))==meta['vertical']['sha256']
    assert digest(im[176:432])==meta['wide_sha256']
    values=bilinear(im,xy[added[outside]]+[0.,176.])
    drafts=np.load(base/'draft.npy')[1:]
    delta=abs(drafts[added].astype(float)-values)
    if delta.size:assert delta.max()<.55
    return dict(key=key,samples=len(xy),added=int(added.sum()),delta_max=float(delta.max()) if delta.size else None,
         horizontal=int(((xy[:,0]<0)|(xy[:,0]>831)).sum()))


def run():
    audit=fit_audit()
    tables={a:{w['key']:w for w in read((RUN/a/'metrics.json'))['windows']} for a in ARMS[1:]}
    original={w["key"]:w for w in read(ROOT/"runs/v3-flashrender-20261213/replay/scores.json")["windows"]}
    tasks=tables['sensor']
    assert len(tasks)==47
    windows=[]
    ident=0
    for key,w in tasks.items():
        old=read(PRIOR/'aligned'/key/'driver.json')
        real=np.load(JOINT/'truth'/(key+'.npy'))
        assert digest(real)==w['truth_sha256']
        for a in ARMS[1:]:
            base=RUN/a/key
            d=read(base/'driver.json')
            assert all(old[k]==d[k] for k in ('selected','scores','trajectories','camera','heading','joint'))
            assert max(d['history_ids'])==w['cutoff'] and len(set(d['history_ids']))==16
            assert original[key]['raw_frame_indices']==[w['cutoff']+2*i for i in range(9)]
            ident+=1
            assert np.array_equal(np.load(base/'input.npy'),real[0])
            meta=read(base/'result.json')
            if a in ('tuned','sensor'):assert meta['tuning']['sha256']==audit['weight']
            pred=np.load(base/'rgb.npy')
            assert digest(pred)==meta['rgb_sha256']
            with np.load(base/'masks.npz') as f:
                mask=f['outside']
            for i,rec in enumerate(w['outside']['frames']):
                if not rec['pixels']:continue
                error=abs(pred[i+1][mask[i]].astype(float)-real[i+1][mask[i]])
                assert abs(error.mean()-rec['metrics'][a]['mae'])<1.e-6
        support=pairing(key,meta)
        windows.append(support)
    return dict(fit=audit,driver_matches=ident,windows=windows,
               supplied=sum(w['added'] for w in windows),max_difference=max(w['delta_max'] or 0 for w in windows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    result=run()
    path=RUN/'verification.json'
    if args.check:assert read(path)==result
    else:save(path,result)
    print({k:v for k,v in result.items() if k!='windows'})
