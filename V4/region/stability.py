"""Post-hoc trip resampling and vehicle checks. This does not change acceptance."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/v4-region-20261214'
OLD=RUN.parent/'v4-control-20261214'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def report():
    verdict=read(RUN/'verdict.json')
    rng=np.random.default_rng(17)
    data={}
    for a in ('anchor','zero','late'):
        data[a]={}
        for group in ('original','curves','large_right'):
            comp=verdict['comparisons'][a]['groups'][group]
            results={}
            for metric in ('lpips','ssim','tracking_mae_deg','late_outside_mae'):
                ref=comp['by_metric'][metric]
                if not ref or ref['delta'] is None:continue
                x=np.array([v['trial']-v['anchor'] for v in ref['by_route'].values()])
                assert abs(x.mean()-ref['delta'])<1.e-8
                n=len(x)
                boots=x[rng.integers(0,n,(20000,n))].mean(1)
                leave=(x.sum()-x)/(n-1)
                results[metric]=dict(routes=n,mean=float(x.mean()),improved=int(((x>0) if metric=='ssim' else (x<0)).sum()),
                      interval=np.quantile(boots,[.025,.975]).tolist(),leave_one_out=[float(leave.min()),float(leave.max())])
            data[a][group]=results
    cars={}
    paths={a:(RUN if a=='region' else OLD)/a/'score47.json' for a in ('anchor','zero','late','region')}
    for a,f in paths.items():
        pack=read(f)
        for w in pack['windows']:
            k=w['key']
            if k not in pack['groups']['large_right']['keys']:continue
            hit=w['vehicle'][-1]
            obj=cars.setdefault(k,dict(real=hit['real'],matched={},late={},full_frame_lpips={}))
            assert obj['real']==hit['real']
            obj['matched'][a]=hit['matched']
            obj['late'][a]=sum(v['matched'] for v in w['vehicle'][4:])
            obj['full_frame_lpips'][a]=w['images']['frames'][-1]['lpips']
    return dict(comparisons=data,large_right=cars,seed=17,replicates=20000,code=sha(Path(__file__)),
                inputs={str(p.relative_to(ROOT)):sha(p) for p in [*paths.values(),RUN/'verdict.json']},
                note='Difference = region minus reference. One sample per whole trip with replacement. Percentile range only, no claim of new-trip generalization. Angles use paired valid windows. full_frame_lpips is per last video frame, not restricted to vehicles.')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    result=report()
    dest=RUN/'stability.json'
    body=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if args.check or dest.exists():assert dest.read_text()==body
    else:dest.write_text(body)
    for a,g in result['comparisons'].items():
        for k,v in g['curves'].items():
            print(a,k,v['improved'],v['routes'],np.round(v['interval'],6),np.round(v['leave_one_out'],6))
    for k,row in sorted(result['large_right'].items()):
        print(k,row['real'],row['matched'],row['late'])
