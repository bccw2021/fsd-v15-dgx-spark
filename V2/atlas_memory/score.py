"""Paired optical flow, independent same-exposure labels and same-pose seed dispersion."""
import argparse,json
from statistics import mean
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .shared import D,OLD,VAL,SEEDS,read,arm,sha
from V2.atlas_views.audit import digest
from V2.atlas_views.quality import measure
from V2.atlas_views.report import gate
from V2.atlas_factor.metrics import verify_arm, paired_score, angle_summary
from V2.atlas_factor.wide_eval import checked_source, reference, edges, compare, period, PERIODS

ARMS=('base','memory','fill')
GROUPS=('overlap','new','unknown','supported','missing','other')
def avg(values):
    rows=[x for x in values if x is not None]
    return float(mean(rows)) if rows else None

def expand(cell):
    return cell.repeat(16,axis=0).repeat(16,axis=1)

def regions(mask,maps,i):
    history=expand(maps['supported'][i-1])
    missing=expand(maps['gate'][(i-1)//4]>0)
    if (history&missing).any():raise ValueError('support and missing overlap')
    new=mask['new']
    return dict(**mask,supported=new&history,missing=new&missing,other=new&~(history|missing))

def summarize(rows):
    out={}
    for part,(a,b) in PERIODS.items():
        values=period(rows,a,b)
        for k in GROUPS[3:]:
            seq=[row[k] for row in rows[a-1:b]]
            values[k]=dict(pixels=sum(r['pixels'] for r in seq),valid_frames=sum(r['mae'] is not None for r in seq),
                        mae=avg(r['mae'] for r in seq),edge_mae=avg(r['edge_mae'] for r in seq),
                        coverage=avg(r['coverage'] for r in seq))
        out[part]=values
    return out

def loaded(key):
    src=key.split('-')[0]
    history,K,wide,_=checked_source(D,src)
    with np.load(D/'routes'/f'{key}.npz') as x:maps=dict(x)
    poses=np.load(D/key/'base/poses.npy')
    return history,K,wide,maps,poses

def read_case(key,name,seed,history,K,base):
    folder=D/key/arm(name,seed)
    rec=read(folder/'result.json')
    file=folder/'rgb.npy'
    if name!='base':
        assert rec['seed']==seed and rec['variant']==name
        assert rec['route_file']==sha(D/'routes'/f'{key}.npz')
        assert rec['condition_sha']==read(D/'attention/gpu'/key/'memory/info.json')['condition']
        assert rec['adapter']==(sha(D/'training/step-24.pt') if name=='fill' else None)
        assert sha(folder/'result.json')==read(folder/'ready.json')['record']
    else:assert sha(folder/'result.json')==read(OLD/'validation-complete.json')[key]['both']
    rgb=np.load(file,mmap_mode='r')
    verify_arm(folder,rec,base,rgb,np.load(folder/'poses.npy'),np.load(folder/'K.npy'),history,K,key.split('-')[1])
    return rgb,rec

def acceptance(flow,scores,old,new):
    a,b=scores[old]['all'],scores[new]['all']
    compare_flow=flow[new] if old=='base' else flow[new]['vs_memory']
    checks=dict(gate(compare_flow,flow[old])['tests'])
    angle=flow[new]['angles']
    v=angle['lk_apparent_total_deg']
    checks['angle']=None if v is None else abs(v-angle['requested_total_deg'])<=3
    for group in ('new','overlap','missing'):
        for metric in (('mae',) if group=='missing' else ('mae','edge_mae')):
            x,y=a[group],b[group]
            count='edge_valid_frames' if metric=='edge_mae' else 'valid_frames'
            assert x['pixels']==y['pixels'] and x[count]==y[count]
            ok=x[count]==60 if group!='missing' else x[count]>0
            checks[group+'_'+metric]=bool(y[metric]<=x[metric]) if ok else None
    return dict(tests=checks,passed=all(v is True for v in checks.values()))

def main_case(key):
    history,K,wide,maps,poses=loaded(key)
    base=read(D/key/'base/result.json')
    frames={};flow={};records={};scores={};support={}
    for name in ARMS:
        frames[name],meta=read_case(key,name,17,history,K,base)
        rec,ref=measure(frames[name],poses,K,support.get('base'),store=True)
        rec['angles']=angle_summary(rec['rows'])
        flow[name]=rec;support[name]=ref
        records[name]=dict(seconds=meta['seconds']['total'],rgb=meta['rgb_sha'])
    flow['fill']['vs_memory']=paired_score(flow['fill'],flow['memory'],support['fill'],support['memory'],poses,K)
    del support
    rows={a:[] for a in ARMS}
    for i in range(1,61):
        target,mask=reference(wide,K,poses[i])
        parts=regions(mask,maps,i)
        gradient=edges(target)
        for a in ARMS:
            rows[a].append(dict(frame=i,**compare(frames[a][i],target,gradient,parts)))
    for a in ARMS:
        scores[a]=dict(rows=rows[a],**summarize(rows[a]))
    checks={o+'-'+n:acceptance(flow,scores,o,n) for o,n in [('base','memory'),('memory','fill'),('base','fill')]}
    print(key,[(a,round(rec['all']['missing']['mae'],3)) for a,rec in scores.items()],flush=True)
    return dict(flow=flow,wide=scores,records=records,checks=checks)

def dispersion(a,ref,mask):
    if a.shape[0]!=3 or a.shape[1:]!=ref.shape:raise ValueError('three corresponding arrays required')
    x=a.astype(np.float32)
    std=x.std(axis=0).mean(axis=2)
    err=np.abs(x-ref.astype(np.float32)).mean(axis=(0,3))
    s,e=std[mask],err[mask]
    low=high=None
    if len(s)>=4:
        order=np.argsort(s,kind='stable');n=len(s)//4
        if s[order[n-1]] < s[order[-n]]:
            low=float(e[order[:n]].mean());high=float(e[order[-n:]].mean())
    return dict(count=len(s),spread=float(s.mean()) if len(s) else None,
                mean_error=float(e.mean()) if len(e) else None,low=low,high=high),std,err

def repeated(key):
    history,K,wide,maps,poses=loaded(key)
    all_frames={a:[] for a in ARMS[1:]}
    for seed in SEEDS:
        base=read(D/key/arm('memory',seed)/'result.json')
        for a in all_frames:
            rgb,r=read_case(key,a,seed,history,K,base)
            orig=read(D/key/'base/result.json')
            for k in ['start_sha','feature_sha','pose_sha','input_sha','trace']:assert r[k]==orig[k]
            assert sha(D/key/arm(a,seed)/'result.json')==read(D/f'seed-{seed}.json')[key][a]
            all_frames[a].append(rgb)
    output={}
    for name,frames in all_frames.items():
        rows=[]
        for i in range(1,61):
            target,mask=reference(wide,K,poses[i])
            reg=regions(mask,maps,i)
            cur=np.stack([a[i] for a in frames])
            v,_,_=dispersion(cur,target,reg['missing'])
            diff=np.abs(cur.astype(np.float32)-target).mean(-1)
            for j,s in enumerate(SEEDS):
                for k in ('new','overlap','supported','missing'):
                    m=reg[k]
                    v[f'{s}_{k}']=float(diff[j][m].mean()) if m.any() else None
            rows.append(dict(frame=i,**v))
        means={k:avg(r[k] for r in rows) for k in rows[0] if k not in ('frame','count')}
        output[name]=dict(rows=rows,means=means,quartile_frames=sum(r['low'] is not None for r in rows))
        print(key,name,means['spread'],means['low'],means['high'],flush=True)
    return output

def run():
    p=argparse.ArgumentParser()
    p.add_argument('--repeat',action='store_true')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    func=repeated if args.repeat else main_case
    out=D/('dispersion.json' if args.repeat else 'scores.json')
    with ThreadPoolExecutor(max_workers=2) as pool:
        data=dict(zip(VAL,pool.map(func,VAL)))
    if args.check:assert read(out)==data
    else:
        tmp=out.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n')
        tmp.replace(out)
    print('checked' if args.check else 'saved',out)

if __name__=='__main__':run()
