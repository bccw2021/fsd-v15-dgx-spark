"""Independent evidence checks over all 47 predictions, with no renderer or GPU."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.deps/miniworld-cv'))
import cv2
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
T=ROOT/'runs/v4-trace-20261214'
REG=T.parent/'v4-region-20261214/region'
A=T.parent/'v3-reentry-20261214/anchor'

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(np.ascontiguousarray(v)).hexdigest()

def hits(windows,lo):
    return {(w['key'],j,p['real_index']) for w in windows
            for j,r in enumerate(w['vehicle'],1) if j>=lo for p in r['pairs']}

def drift(verdict):
    gen=np.random.default_rng(17)
    slopes={}
    for name,comparison in verdict['comparisons'].items():
        slopes[name]={}
        for group in ['curves','original','large_right']:
            slopes[name][group]={}
            for metric in ['ssim','lpips','tracking_mae_deg','late_outside_mae']:
                r=comparison['groups'][group]['by_metric'][metric]
                if not r or r['delta'] is None:continue
                dx=np.array([v['trial']-v['anchor'] for v in r['by_route'].values()])
                assert len(dx)>1 and abs(r['delta']-dx.mean())<1e-8
                values=gen.choice(dx,size=(20000,len(dx)),replace=True).mean(1)
                slopes[name][group][metric]=dict(mean=float(dx.mean()),improved=int(((dx>0) if metric=='ssim' else (dx<0)).sum()),
                        n=len(dx),range95=np.quantile(values,[.025,.975]).tolist())
    return slopes

def evidence(arm):
    path=T/arm
    verdict=read(path/'verdict.json')
    idx=read(T/(arm+'-47.json'))
    measures=read(path/'score47.json')
    rows={w['key']:w for w in measures['windows']}
    assert len(rows)==len(idx['keys'])==47 and {r['route'] for r in rows.values()} and len(set(r['route'] for r in rows.values()))==24
    for f,h in {**idx['code'],**verdict['sha256'],**measures['sources']}.items():
        assert sha(ROOT/f)==h,f
    cases={}
    for k in idx['keys']:
        src=A/k
        folder=path/k
        rec=read(folder/'result.json')
        old=read(REG/k/'result.json')
        trace=rec['trace']
        ctl=trace['control']
        assert sha(folder/'signals.npz')==rec['signals_sha256']
        assert sha(folder/'result.json')==idx['records'][k]
        assert digest(np.load(folder/'rgb.npy'))==rec['rgb_sha256']==rows[k]['rgb_sha256']
        assert ctl['current_sha']==ctl['current_before']
        assert ctl['base_latent']==old['trace']['latent_sha256']
        assert ctl['output']==trace['latent_sha256']
        assert ctl['native_sha']==trace['source_sha256']==old['trace']['source_sha256']
        assert old['trace']['control']['hashes']==trace['regional_control']['hashes']
        assert old['history']==rec['history'] and max(rec['history'])==rec['cutoff']
        with np.load(src/'masks.npz') as masks:assert digest(masks['void'])==ctl['static_void']
        with np.load(folder/'signals.npz') as signals:
            x=signals['area']
            target=src/'object_weight.npy'
            if target.exists():assert np.array_equal(x,np.load(target))
            else:assert not x.any()
            # Independent 3x3 neighbourhood implementation of the foreground mask.
            shape=np.lib.stride_tricks.sliding_window_view
            extend=((0,0),(0,0),(1,1),(1,1))
            near=shape(np.pad(x,extend),(3,3),axis=(2,3)).max((-1,-2))
            mean=np.nanmean(shape(np.pad(near,extend,constant_values=np.nan),(3,3),axis=(2,3)),axis=(-1,-2))
            fg=np.minimum(1,np.maximum(mean,near)*1.5)
            assert abs(fg-signals['footprint']).max()<2.e-6
            assert np.isfinite(signals['residual']).all() and np.abs(signals['residual']).max()<=.450001
            assert np.all((signals['weight']>=0)&(signals['weight']<=1))
        raw=np.load(src/'input.npy')
        assert digest(raw)==rec['input_sha256']
        anchors=cv2.goodFeaturesToTrack(cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY)[:160],450,.01,8,blockSize=5)
        count=0 if anchors is None else len(anchors)
        assert count==ctl['corners']
        m=np.asarray(trace['target_c2w_m'])[-1]
        expected=min(1,abs(m[0,2]/m[2,2])*float(np.load(src/'K.npy')[0,0])/16)
        assert abs(expected-ctl['gain'])<1e-6
        assert ctl['route']==('detail' if count<70 else 'balance')
        match=None
        if k.startswith('curve-'):
            check=read(T/('dev_'+ctl['route'])/k/'check.json')
            match=check['rgb']==rec['rgb_sha256'] and check['latent']==trace['latent_sha256']
            assert match
        cases[k]=dict(route=ctl['route'],corners=count,rotation_gain=ctl['gain'],foreground=float(x.sum()),
                      intermediate_replay=match,changed=int(ctl['changes']),seconds=rec['seconds']['total'])
    names=['draft','wan','zero','region','object','guided','preserve','anchor',arm]
    stages={n:read(T/n/'stages.json') for n in names}
    keys=measures['groups']['large_right']['keys']
    checks={}
    for n,p in stages.items():
        assert p['groups']['large_right']['keys']==keys
        for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
        for w in p['windows']:
            if n==arm:
                r=rows[w['key']]
                assert all(w[f]==r[f] for f in ('vehicle','predictions','rgb_sha256','truth_sha256'))
    for t in [1,5,8]:
        pairs={n:hits(p['windows'],t) for n,p in stages.items()}
        assert pairs['draft']==pairs['wan']
        checks[str(t)]=dict(hits={n:len(v) for n,v in pairs.items()},
            lost_vs_region=sorted(pairs['region']-pairs[arm]),gained_vs_region=sorted(pairs[arm]-pairs['region']),
            lost_vs_draft=sorted(pairs['draft']-pairs[arm]),gained_vs_draft=sorted(pairs[arm]-pairs['draft']))
    return dict(mode=arm,code=sha(Path(__file__)),opencv=cv2.__version__,files={str(p.relative_to(ROOT)):sha(p)
        for p in [path/'verdict.json',path/'score47.json',*[T/n/'stages.json' for n in names]]},
        routes=len(set(w['route'] for w in rows.values())),n=len(cases),cases=cases,
        gain_routes={i:sum(k['route']==i for k in cases.values()) for i in ['detail','balance']},
        overlaps=checks,bootstrap_routes=drift(verdict),seed=17,replicates=20000)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('arm',default='adaptive',nargs='?')
    ap.add_argument('--check',action='store_true')
    opt=ap.parse_args()
    data=evidence(opt.arm)
    out=T/opt.arm/'audit.json'
    body=json.dumps(data,indent=2,allow_nan=False)+'\n'
    if opt.check or out.exists():assert out.read_text()==body
    else:out.write_text(body)
    print('matched',data['n'],data['routes'],data['gain_routes'])
    print('late',data['overlaps']['5'])
    print(data['bootstrap_routes']['anchor']['curves'])
