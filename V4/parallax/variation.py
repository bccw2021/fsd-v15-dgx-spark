"""Whole-trip paired resampling for descriptive variation on the 47 development windows."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import numpy as np

HERE=Path(__file__).resolve().parent


def compute(record):
    rows=defaultdict(list)
    for row in record['windows']:
        rows[row['trip']].append(row)
    assert len(rows)==24
    end=[]
    late=[]
    ssim=[]
    lpips=[]
    angle=[]
    for trip in sorted(rows):
        clips=rows[trip]
        for dest,t in ((end,7),(late,4)):
            num=sum(sum(w['C']['matched'][t:])-sum(w['B']['matched'][t:]) for w in clips)
            den=sum(sum(w['real'][t:]) for w in clips)
            dest.append((num,den))
        for dest,k in ((ssim,'ssim'),(lpips,'lpips')):
            dest.append(np.mean([w['C']['image'][k]-w['B']['image'][k] for w in clips]))
        def yaw(w,n):
            return np.mean(np.abs(np.array(w[n]['angles'])-w['target']))
        angle.append(np.mean([yaw(w,'C')-yaw(w,'B') for w in clips]))
    ids=np.random.default_rng(17).integers(0,len(rows),(10000,len(rows)))
    def summarize(values):
        return np.percentile(values,[2.5,50,97.5]).tolist()
    def ratio(counts):
        a=np.array(counts)[ids].sum(1)
        assert np.all(a[:,1]>0)
        return summarize(100*a[:,0]/a[:,1])
    def means(x):
        return summarize(np.array(x)[ids].mean(1))
    return dict(trips=len(rows),draws=len(ids),seed=17,percentiles=[2.5,50,97.5],
                end_delta_pp=ratio(end),late_delta_pp=ratio(late),ssim_delta=means(ssim),
                lpips_delta=means(lpips),angle_delta_deg=means(angle),
                end_improved=sum(n>0 for n,_ in end),end_lost=sum(n<0 for n,_ in end),
                end_tied=sum(n==0 for n,_ in end))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',action='store_true')
    args=parser.parse_args()
    data=compute(json.loads((HERE/'results.json').read_bytes()))
    target=HERE/'variation.json'
    if args.export:
        with target.open('x') as out:
            json.dump(data,out,indent=2)
            out.write('\n')
    assert data==json.loads(target.read_bytes())
    print(data)
