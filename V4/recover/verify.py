"""Independent CPU arithmetic and paired evidence. No generation or detector.
python3 -B -m V4.recover.verify NAME [--check] [--partial]
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/v4-recover-20261214'
PREV=RUN.parent/'v4-trace-20261214/adaptive'
V3=RUN.parent/'v3-reentry-20261214/anchor'
HALF=RUN/'half-input'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def digest(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def read(p):return json.loads(p.read_text())


def assign(real,pred):
    """Vectorized IoU matrix. Delete the winning row and column each iteration."""
    if not real or not pred:return []
    a,b=[np.array([v['xyxy'] for v in boxes]) for boxes in (real,pred)]
    far=np.minimum(a[:,None,2:],b[None,:,2:])
    near=np.maximum(a[:,None,:2],b[None,:,:2])
    inter=np.maximum(far-near,0.).prod(-1)
    ar,br=[(z[:,2:]-z[:,:2]).prod(1) for z in (a,b)]
    iou=inter/(ar[:,None]+br[None,:]-inter)
    pairs=[]
    while iou.max()>=.5:
        i,j=np.unravel_index(iou.argmax(),iou.shape)
        pairs.append((int(i),int(j),float(iou[i,j])))
        iou[i,:]=0
        iou[:,j]=0
    return pairs


def driver(p):
    d=read(p)
    d.pop('at',None)
    s=d['shared']
    n=s.pop('call')
    assert s.pop('calls')==list(range(n-15,n+1))
    assert s.pop('endpoint_calls')==list(range(n-12,n+1,4))
    return d


def auxiliary(k,r,ref):
    t=r['trace']['shared']['retrieval']['tracking']
    h=t.get('half')
    if not h or not h['enabled']:
        assert r['seconds']['detector_cpu']==ref['seconds']['detector_cpu']
        return None
    ix=read(HALF/'index.json')
    j=HALF/(k+'.json')
    f=HALF/(k+'.npy')
    row=read(j)
    e=row['evidence']
    assert sha(j)==ix['files'][k]==h['source_sha']
    assert sha(f)==row['crop_sha'] and digest(np.load(f))==e['observed_sha']==h['observed_sha']
    assert row['code_sha']==ix['code_sha']==sha(Path(__file__).with_name('half.py'))
    assert h['ids']==e['ids']==[r['cutoff']-1,r['cutoff']]
    assert e['cutoff_sha']==r['wide_sha256'] and e['key']==k
    target=RUN.parent/'v3-continuity-20261214/ids'/(k+'.json')
    assert sha(target)==e['tracks_sha']
    past=read(target)['times']
    assert h['times']==e['times'] and past[-2]<h['times'][0]<past[-1]==h['times'][1]
    assert .025<h['times'][1]-h['times'][0]<.075
    assert row['seconds']==h['seconds'] and row['decode_seconds']==h['decode_seconds']
    assert abs(r['seconds']['detector_cpu']-ref['seconds']['detector_cpu']-h['seconds'])<1e-8
    for hit in h['matched']:
        assert all(hit['match'][a]==v for a,v in e['matches'][hit['track']].items())
    return dict(ids=h['ids'],times=h['times'],seconds=h['seconds'],
                matches=[a['track'] for a in h['matched']],sha256=h['source_sha'])


def case(path,w,prev,truth,index):
    k=w['key']
    root=path/k
    m=read(root/'result.json')
    trace=m['trace']
    ref=read(PREV/k/'result.json')
    assert m['code']==index['code'] and m['arm']==index['arm'] and not m['noncausal']
    assert sha(root/'result.json')==w['result_sha256']==index['records'][k]
    assert sha(root/'driver.json')==w['driver_sha256']==m['driver_sha256']
    assert driver(root/'driver.json')==driver(PREV/k/'driver.json')==driver(V3/k/'driver.json')
    assert m['steps']==ref['steps']==trace['method']['steps']
    assert trace['method']['times']==ref['trace']['method']['times']
    assert trace['shared']['shared_sha256']==trace['shared']['feature_used']==driver(root/'driver.json')['shared']['sha256']
    assert trace['shared']['same_storage'] and trace['direct_decode']
    assert m['history']==ref['history'] and max(m['history'])==m['cutoff']==ref['cutoff']
    assert all(trace[a]==ref['trace'][a] for a in ('target_c2w_m','camera_hashes','noise_sha256','clip_sha256'))
    assert trace['source_sha256']==trace['shared']['source_initial_sha']
    assert trace['control']['current_before']==trace['control']['current_sha']
    assert trace['control']['output']==trace['latent_sha256']
    assert sha(root/'signals.npz')==m['signals_sha256']
    with np.load(root/'signals.npz') as signals:
        assert all(np.isfinite(signals[a]).all() for a in signals)
        assert np.max(abs(signals['residual']))<=.450001
        assert np.min(signals['weight'])>=0 and np.max(signals['weight'])<=1
        area=signals['area']
        pad=((0,0),(0,0),(1,1),(1,1))
        windows=np.lib.stride_tricks.sliding_window_view
        peak=windows(np.pad(area,pad),(3,3),axis=(2,3)).max((-1,-2))
        mean=np.nanmean(windows(np.pad(peak,pad,constant_values=np.nan),(3,3),axis=(2,3)),axis=(-1,-2))
        fg=np.minimum(1,np.maximum(mean,peak)*1.5)
        assert np.max(abs(fg-signals['footprint']))<2e-6
    rgb=np.load(root/'rgb.npy')
    draft=np.load(root/'draft.npy')
    assert digest(rgb)==w['rgb_sha256']==m['rgb_sha256'] and digest(draft)==m['draft_sha256']
    assert digest(draft[0])==m['input_sha256']==ref['input_sha256']
    changed={}
    for label,folder in [('adaptive',PREV),('anchor',V3)]:
        im=np.load(folder/k/'rgb.npy')
        assert digest(im)==read(folder/k/'result.json')['rgb_sha256']
        changed[label]=int((im[1:]!=rgb[1:]).any(-1).sum())
    mp=V3/k/'masks.npz'
    assert sha(mp)==w['mask_sha256']==prev['mask_sha256']
    target=np.load(RUN.parent/'v2-joint-20261213/truth'/(k+'.npy'))
    assert digest(target)==truth['digest']==w['truth_sha256']
    with np.load(mp) as masks:
        assert digest(masks['void'])==trace['control']['static_void']
        for i,z in enumerate(w['outside']['frames']):
            mask=masks['outside'][i]
            assert mask.sum()==z['pixels']
            delta=np.abs(rgb[i+1].astype(int)-target[i+1])
            assert abs(delta.mean()-w['images']['frames'][i]['mae'])<1e-5
            if mask.any():assert abs(delta[mask].mean()-z['metrics']['trial']['mae'])<1e-6
    for i,(real,pred) in enumerate(zip(truth['frames'],w['predictions'],strict=True)):
        expected=w['vehicle'][i]
        pairs=assign(real,pred)
        assert (len(real),len(pred),len(pairs))==(expected['real'],expected['predicted'],expected['matched'])
        for (a,b,c),item in zip(pairs,expected['pairs'],strict=True):
            assert (a,b)==(item['real_index'],item['pred_index']) and abs(item['overlap']-c)<1e-8
    s=m['seconds']
    assert s==w['seconds'] and abs(s['total']-s['observed_pipeline']-s['detector_cpu'])<1e-8
    return dict(changed_pixels=changed,half=auxiliary(k,m,ref),seconds=s['total'],
                draft_change=m['draft_sha256']!=ref['draft_sha256'])


def metric(w,name):
    if name=='tracking_mae_deg':return w['stats'][name] if w['stats'] else None
    if name=='late_outside_mae':
        x=[v['metrics']['trial']['mae'] for v in w['outside']['frames'][4:] if v['pixels']]
        return float(np.mean(x)) if x else None
    if name in w['seconds']:return w['seconds'][name]
    return w['images']['mean'][name]


def intervals(rows,prev,groups):
    rng=np.random.default_rng(17)
    result={}
    for g in sorted(groups):
        result[g]={}
        for field in ['lpips','ssim','tracking_mae_deg','late_outside_mae','total','flashrender']:
            by=defaultdict(list)
            for k in groups[g]['keys']:
                x,y=metric(rows[k],field),metric(prev[k],field)
                if x is not None and y is not None:by[rows[k]['route']].append(x-y)
            if not by:continue
            dx=np.array([np.mean(by[r]) for r in sorted(by)])
            b=rng.choice(dx,(20000,len(by))).mean(1)
            result[g][field]=dict(mean=float(dx.mean()),range95=np.quantile(b,[.025,.975]).tolist(),
                n=len(by),windows=sum(map(len,by.values())),improved=int(((dx>0) if field=='ssim' else (dx<0)).sum()))
    return result


def audit(name,partial):
    count=7 if partial else 47
    root=RUN/name
    files=[RUN/f'{name}-{count}.json',root/f'score{count}.json',PREV/'score47.json',
           RUN.parent/'v3-memory-20261213/vehicles/truth-boxes.json']
    idx,score,prior,real=map(read,files)
    verdict={}
    if not partial:
        files.append(root/'verdict.json')
        verdict=read(files[-1])
    for mapping in (verdict.get('sha256',{}),idx['code'],score['sources']):
        for f,h in mapping.items():assert sha(ROOT/f)==h,f
    rows,prev=[{w['key']:w for w in a['windows']} for a in (score,prior)]
    assert len(rows)==count and set(rows)==set(idx['keys'])==set(idx['records'])
    cases={k:case(root,w,prev[k],real['windows'][k],idx) for k,w in rows.items()}
    keys=score['groups']['large_right']['keys']
    hits={}
    for start in [1,5,8]:
        def pairs(data):
            return {(k,i,p['real_index']) for k in keys for i,f in enumerate(data[k]['vehicle'],1)
                    if i>=start for p in f['pairs']}
        new,old=pairs(rows),pairs(prev)
        hits[str(start)]=dict(matched=len(new),lost=sorted(old-new),gained=sorted(new-old))
    timing={}
    for n in ['total','flashrender','wan_decode','source','detector_cpu']:
        v=np.array([w['seconds'][n] for w in rows.values()])
        timing[n]=dict(median=float(np.median(v)),p95=float(np.percentile(v,95)),within_horizon=int((v<.8).sum()))
        pack=score if partial else verdict
        ref=pack['groups']['large' if partial else 'all']['vs_adaptive']['latency_s'][n]['trial']
        assert all(abs(ref[f]-x)<1e-8 for f,x in timing[n].items())
    return dict(name=name,n=count,routes=len(set(w['route'] for w in rows.values())),cases=cases,
                half_windows=sum(v['half'] is not None for v in cases.values()),hits=hits,timing_s=timing,
                unchanged={s:sum(v['changed_pixels'][s]==0 for v in cases.values()) for s in ('adaptive','anchor')},
                bootstrap_routes=intervals(rows,prev,score['groups']),seed=17,replicates=20000,
                files={str(p.relative_to(ROOT)):sha(p) for p in files},script_sha256=sha(Path(__file__)),
                note='Trial minus adaptive. Paired route bootstrap, not an independent test. '
                'Masks verified by hash and RGB outside error. Driver full records compared except local call IDs '
                'and timestamp. Associations recomputed from the same detector boxes. LPIPS and angle reuse '
                'stored scores. Times exclude offline raw decode; use half --check for source video re-extraction.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--partial',action='store_true')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    assert re.fullmatch('[a-z][a-z0-9_]*',args.name)
    result=audit(args.name,args.partial)
    path=RUN/args.name/('audit7.json' if args.partial else 'audit.json')
    text=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if not args.partial and (args.check or path.exists()):assert path.read_text()==text
    elif not args.partial:
        with path.open('x') as f:f.write(text)
    print(result['n'],result['routes'],result['half_windows'],result['hits']['5'],result['timing_s']['total'])
