"""CPU audit independent of CUDA kernels and renderer. No writes to prior experiments."""
from pathlib import Path
import argparse,json,hashlib
from statistics import mean
import numpy as np
import torch
from .control import RegionControl,LIMITS

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/v4-region-20261214'
OLD=RUN.parent/'v4-control-20261214'
MEM=RUN.parent/'v3-memory-20261213'
REF=RUN.parent/'v3-reentry-20261214/anchor'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as fh:return hashlib.file_digest(fh,'sha256').hexdigest()
def digest(t):
    if torch.is_tensor(t):t=t.contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(np.ascontiguousarray(t).tobytes()).hexdigest()

def packets():
    data=RUN/'states'
    info=read(data/'index.json')
    records={r['key']:r for r in read(MEM/'data/index.json')}
    labs=read(RUN/'labels/index.json')['windows']
    old={r['key']:r for r in read(OLD/'fit/steps.json')}
    replay=[r for r in read(ROOT/'runs/v2-camera-wide-20261213/wide/index.json') if r['split']=='replay']
    assert len(replay)==47 and len(info['files'])==32
    tr,va=info['train'],info['dev']
    assert len(tr)==26 and len(va)==6 and set(tr+va)==set(records)==set(old)==set(labs)
    for f in ['route','day','video_sha256']:
        a,b=[{records[k][f] for k in keys} for keys in (tr,va)]
        c={r[f] for r in replay}
        assert not a&b and not c&(a|b)
    for k in tr+va:
        prior=old[k]
        p=data/(k+'.json')
        meta=read(p)
        assert sha(p)==info['files'][k] and meta['key']==k and meta['code']==sha(Path(__file__).with_name('cache.py'))
        assert all(meta['evidence'][j]==prior[j] for j in ('source','feature','camera','noise','cutoff_frame','history_sha'))
        assert meta['stage']==('fit' if k in tr else 'dev')
        assert meta['route']==prior['route']==records[k]['route']
        assert sha(p.with_suffix('.pt'))==meta['sha256']
        pack=torch.load(p.with_suffix('.pt'),weights_only=True,map_location='cpu')
        assert set(pack)=={'v','x','zero','camera','masks','clip','geo','visual','steps','z'}
        for f,name in [('visual','visual_sha'),('geo','geometry_sha'),('z','source')]:
            assert digest(pack[f])==prior[name]
        assert digest(pack['zero'])==meta['zero']
        label=RUN/'labels'/(k+'.json')
        assert sha(label)==labs[k]['sha256'] and read(label)['target_sha256']==prior['truth']==records[k]['target_sha256']
    def stats(keys):
        return dict(windows=len(keys),trips=len(set(records[k]['route'] for k in keys)),days=len(set(records[k]['day'] for k in keys)),
            two_steps=sum(read(data/(k+'.json'))['steps']==2 for k in keys),
            identity=sum(labs[k]['identity_pairs'] for k in keys),landmarks=sum(labs[k]['landmark_pairs'] for k in keys))
    return dict(train=stats(tr),dev=stats(va),historical_input_and_condition_matches=len(old))

def trained():
    p=RUN/'fit'
    meta=read(p/'summary.json')
    assert sha(p/'control.pt')==meta['sha256']
    cfg=read(p/'config.json')
    for k,h in cfg['files'].items():assert sha(ROOT/k)==h,k
    rows=read(p/'steps.json')
    assert [r['key'] for r in rows]==cfg['order']==read(RUN/'states/index.json')['train']
    def check(r):
        assert abs(sum(r[k]*v for k,v in cfg['weights'].items())-r['loss'])<2e-6
        lab=read(RUN/'labels'/(r['key']+'.json'))
        assert len(lab['vehicle'])==r['identity_pairs'] and len(lab['landmark'])==r['landmark_pairs']
        assert r['target']==lab['target_sha256']
        assert r['source']==read(RUN/'states'/(r['key']+'.json'))['evidence']['source']
    for n,r in enumerate(rows,1):
        check(r)
        assert 0<r['grad'] and r['step']==n and min(r['head_grads'])>0
    net=RegionControl()
    opt=torch.optim.AdamW(net.parameters())
    for f in ('resume.pt','control.pt'):
        state=torch.load(p/f,weights_only=True,map_location='cpu')
        assert state['epoch']==1 and state['step']==len(rows)==26 and state['config']==cfg and state['history']==rows
        assert state['rng'].numel() and state['cuda_rng'].numel()
        if f=='control.pt':
            assert all(torch.equal(net.state_dict()[k],v) and torch.isfinite(v).all() for k,v in state['model'].items())
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        assert len(opt.state)==len(cfg['names']) and all(int(m['step'])==26 for m in opt.state.values())
    assert sum(p.numel() for p in net.parameters())==cfg['parameters']==10802
    dev=read(RUN/'dev.json')
    assert dev['fit']==meta['sha256']
    for n,a in dev['arms'].items():
        assert [r['key'] for r in a['windows']]==cfg['dev']==dev['validation']
        for r in a['windows']:
            check(r)
            assert len(r['stages'])==dict(zero=0,last=1,dual=2)[n]
        trips={r['route'] for r in a['windows']}
        for m,v in a['means'].items():
            assert abs(mean(mean(r[m] for r in a['windows'] if r['route']==t) for t in trips)-v)<1e-8
    return dict(checkpoint=meta['sha256'],params=cfg['parameters'],steps=len(rows),optimizer_loaded=True,
                minimum_head_gradient=[min(r['head_grads'][i] for r in rows) for i in (0,1)],
                dev={a:g['means'] for a,g in dev['arms'].items()})

def flow():
    index=read(RUN/'region-47.json')
    assert len(set(index['keys']))==len(index['keys'])==47
    for k,h in index['code'].items():assert sha(ROOT/k)==h,k
    sizes=[]
    for key in index['keys']:
        p=RUN/'region'/key
        doc=read(p/'result.json')
        assert sha(p/'result.json')==index['records'][key]
        ctrl=doc['trace']['control']
        dep=read(OLD/'zero'/key/'result.json')
        assert doc['trace']['source_sha256']==dep['trace']['source_sha256']
        delta=np.load(p/'velocity.npy')
        assert delta.shape==(2,2,16,32,56) and np.isfinite(delta).all()
        with np.load(REF/key/'masks.npz') as masks:
            miss=masks['void'].reshape(2,4,32,8,56,8).mean((1,3,5))[:,None]
        for i,(gn,mn) in enumerate([('early_gate','early_allowed'),('gate8','mask8')]):
            g,m=np.load(p/(gn+'.npy')),np.load(p/(mn+'.npy'))
            assert g.shape==m.shape==miss.shape and m.dtype==bool
            assert not m[miss==1].any() and np.all((0<=g)&(g<=LIMITS[i]*(1-miss)**2+1.e-6))
            assert not g[~m].any() and not np.any(delta[i]*(~m))
            assert dict(delta=digest(delta[i]),gate=digest(g),permitted=digest(m))==ctrl['hashes'][i]
            st=ctrl['stages'][i]
            assert int(m.sum())==st['allowed'] and abs(float(g.mean())-st['gate_mean'])<1e-6
            assert np.count_nonzero(delta[i])==st['changed'] and np.max(np.abs(delta[i]))==st['maximum']
            assert abs(np.sqrt(np.mean(delta[i].astype(float)**2))-st['rms'])<1.e-6
        sizes.append(dict(key=key,missing=int((miss==1).sum()),active=[s['changed']>0 for s in ctrl['stages']]))
    return dict(windows=len(sizes),fully_missing=sum(r['missing'] for r in sizes),leaks=0,
                windows_with_actual_change=[sum(r['active'][i] for r in sizes) for i in (0,1)])
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--inputs',action='store_true')
    args=parser.parse_args()
    if not __debug__:raise RuntimeError('cannot disable checks')
    torch.set_num_threads(2)
    result=dict(split=packets(),code=sha(Path(__file__)))
    print(result['split'])
    if not args.inputs:
        result.update(training=trained(),injections=flow())
        print(result['injections'])
        path=RUN/'audit.json'
        text=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
        if path.exists() or args.check:assert path.read_text()==text
        else:path.write_text(text)
