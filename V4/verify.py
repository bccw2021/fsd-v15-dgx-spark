"""Verify V4 training state, frozen dependencies and the two replay traces, on CPU."""
import argparse,json
from statistics import mean
import numpy as np
import torch
from V3.common import ROOT,read,sha,digest
from .control import LocalControl,BOUND

RUN=ROOT/'runs/v4-control-20261214'
BASE=RUN.parent/'v3-reentry-20261214/anchor'
RAW=RUN.parent/'v3-official-20261214/diagnostics/bypass'
SOURCE=RUN.parent/'v3-memory-20261213'

def training():
    d=RUN/'fit'
    final=read(d/'summary.json')
    assert sha(d/'control.pt')==final['sha256']
    cfg=read(d/'config.json')
    rows=read(d/'steps.json')
    assert len(rows)==cfg['steps']==32 and len(set(cfg['order']))==32
    for k,v in cfg['files'].items():assert sha(ROOT/k)==v,k
    for k,v in cfg['inputs'].items():assert sha(SOURCE/k)==v,k
    idx={r['key']:r for r in read(SOURCE/'data/index.json')}
    for n,row in enumerate(rows,1):
        ref=idx[row['key']]
        assert row['step']==n and row['key']==cfg['order'][n-1] and row['route']==ref['route']
        assert row['truth']==ref['target_sha256'] and row['split']==ref['split']=='train'
        assert row['cutoff_frame']==ref['anchor'] and row['grad_norm']>0
        assert (row['changed']==0)==(n==1)
        assert abs(sum(row[k]*v for k,v in cfg['weights'].items())-row['loss'])<1e-6
    snap,last=[torch.load(d/n,map_location='cpu',weights_only=True) for n in ('control.pt','resume.pt')]
    for item in (snap,last):
        assert item['history']==rows and item['config']==cfg and item['epoch']==1 and item['step']==32
        assert item['cuda_rng'].numel()>0 and item['rng'].numel()>0
        moments=item['optimizer']['state']
        assert len(moments)==len(cfg['names']) and all(int(v['step'])==32 for v in moments.values())
    assert all(torch.equal(t,last['model'][n]) and torch.isfinite(t).all() for n,t in snap['model'].items())
    torch.manual_seed(17)
    mod=LocalControl()
    assert list(snap['model'])==cfg['names']==list(mod.state_dict())
    assert sum(t.numel() for t in mod.parameters())==63553
    mod.load_state_dict(snap['model'],strict=True)
    optim=torch.optim.AdamW(mod.parameters(),lr=cfg['lr'])
    optim.load_state_dict(snap['optimizer'])
    assert optim.param_groups[0]['lr']==cfg['lr']
    return dict(sha256=final['sha256'],windows=len(rows),routes=len(set(r['route'] for r in rows)),
        rays_used=sum(r['background_support']>0 for r in rows),with_cars=sum(r['vehicle_pixels']>0 for r in rows),
        first_8=mean(r['loss'] for r in rows[:8]),last_8=mean(r['loss'] for r in rows[-8:]),
        mean_loss=mean(r['loss'] for r in rows),weights_and_optimizer_loaded=True)

def identity():
    row=read(RUN/'zero/tr2/driver.json')
    paths={'Depth Pro 2/models/DepthPro2-S/model.safetensors':row['encoder_weights_sha256'],
           row['checkpoint'].removeprefix('/work/'):row['checkpoint_sha256'],
           'V2/training/driver/calibration.pt':row['calibration_sha256'],
           'runs/v2-joint-20261213/driver/best.pt':row['heading']['checkpoint_sha256']}
    for f,h in paths.items():assert sha(ROOT/f)==h,f
    return paths

def paired():
    indices={a:read(RUN/f'{a}-47.json') for a in ('zero','v4')}
    assert indices['v4']['keys']==indices['zero']['keys'] and len(set(indices['v4']['keys']))==47
    changed=[]
    for k in indices['zero']['keys']:
        ref=read(BASE/k/'result.json')
        raw=read(RAW/k/'result.json')
        # Stored before V3's optional readout in the earlier bypass experiment.
        assert sha(RAW/k/'result.json')==read(RAW.parents[1]/'bypass'/k/'result.json')['diagnostic_sha']
        traces={}
        for a,idx in indices.items():
            path=RUN/a/k
            assert sha(path/'result.json')==idx['records'][k]
            m=read(path/'result.json')
            assert m['code']==idx['code'] and m['history']==ref['history'] and m['stage']=='causal V4'
            assert m['draft_sha256']==ref['draft_sha256'] and m['input_sha256']==ref['input_sha256']
            assert sha(path/'driver.json')==m['driver_sha256']
            traces[a]=t=m['trace']
            assert t['direct_decode'] and t['source_sha256']==ref['trace']['shared']['source_initial_sha']
            assert t['shared']['feature_used']==read(path/'driver.json')['shared']['sha256']
            assert t['shared']['call']==read(path/'driver.json')['shared']['call']
            assert t['shared']['depth_sha256']==ref['trace']['shared']['depth_sha256']
            assert all(t[j]==ref['trace'][j] for j in ['noise_sha256','camera_hashes','clip_sha256','target_c2w_m','method'])
            assert 0<=t['control']['maximum']<=BOUND+1e-6 and (t['control']['changed']>0)==(a=='v4')
            gate=np.load(path/'gate.npy')
            assert gate.shape==(2,1,16,28) and (gate>=0).all() and (gate<=1).all()
            assert abs(float(gate.mean())-t['control']['gate_mean'])<1e-6
        z,v=traces['zero'],traces['v4']
        assert z['latent_sha256']==raw['trace']['prior_latent_sha']
        assert all(z['shared'][t]==v['shared'][t] for t in ['feature_used','geometry_sha256','visual_sha256'])
        if v['latent_sha256']!=z['latent_sha256']:changed.append(k)
    return dict(windows=47,source_unchanged=47,previous_raw_latent_matched=47,
                changed_latent_windows=len(changed),changed=changed)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-only',action='store_true')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if not __debug__:raise RuntimeError('Run without -O')
    t=training()
    print(t)
    if not args.fit_only:
        doc=dict(training=t,weights=identity(),audit=paired(),source=sha(__file__))
        print(doc['audit']['changed_latent_windows'],'changed')
        out=RUN/'audit.json'
        body=json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
        if args.check or out.exists():assert out.read_text()==body
        else:out.write_text(body)
