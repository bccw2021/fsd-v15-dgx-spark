"""Screen the 7 changing windows. Does not report mixed forecasts as a full run."""
import argparse,json
from collections import Counter
from pathlib import Path
from .verify import read,RUN,PREV,metric,sha

def table():
    s=read(PREV/'score47.json')
    curves=s['groups']['curves']['keys']
    large=s['groups']['large']['keys']
    ref={w['key']:w for w in s['windows'] if w['key'] in curves}
    out=[]
    for f in sorted(RUN.glob('*/score7.json')):
        t=read(f)
        assert len(t['windows'])==7 and set(t['keys'])==set(large)
        assert all(w['route']==ref[w['key']]['route'] for w in t['windows'])
        g=t['groups']['large']
        row=dict(name=t['arm'],vehicles=all(t['recovery_checks'].values()),
                 terminal=t['groups']['large_right']['end']['matched'],
                 late=t['groups']['large_right']['late']['matched'],
                 sha256=sha(f))
        assert not g['vs_adaptive']['lost']
        for key in ('lpips','ssim','late_outside_mae','tracking_mae_deg'):
            valid=Counter(r['route'] for r in ref.values() if metric(r,key) is not None)
            delta=sum((metric(w,key)-metric(ref[w['key']],key))/valid[w['route']]
                      for w in t['windows'] if metric(w,key) is not None)
            row[key]=delta/len(valid)
        row['ok']=row['vehicles'] and row['lpips']<=0 and row['ssim']>=0 and row['late_outside_mae']<=0 and row['tracking_mae_deg']<=0
        out.append(row)
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save',action='store_true')
    args=parser.parse_args()
    out=table()
    for r in out:
        print(r['name'],r['ok'],r['late'],r['terminal'],*[round(r[k],7) for k in ('lpips','ssim','late_outside_mae','tracking_mae_deg')])
    if args.save:
        content=dict(data=out,scope='7 windows only. Per-route weights of the 24 curves, assuming no other changes. No timing.',reference=sha(PREV/'score47.json'))
        p=RUN/'screen.json'
        if p.exists():assert read(p)==content
        else:
            with p.open('x') as f:json.dump(content,f,indent=2)
