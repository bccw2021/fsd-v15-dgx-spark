"""Direct 2 vs 4 step effect on the same supplied video and camera. No inference."""
from collections import defaultdict,Counter
from statistics import mean,median
from pathlib import Path
import argparse,json,hashlib
import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[1]/'runs/v3-official-20261214'
def read(p):return json.loads(p.read_text())
def sha(path):return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
def summarize(rows):
    byroute=defaultdict(list)
    for w in rows:byroute[w['route']].append(w)
    metrics={}
    for m in ('lpips','ssim','last_lpips','psnr_db','mae'):
        values={name:[mean(w[stage][m] for w in members) for stage in ('two','four')] for name,members in byroute.items()}
        diff=[v-u for u,v in values.values()]
        direction=1 if m in ('psnr_db','ssim') else -1
        metrics[m]=dict(two=mean(a for a,b in values.values()),four=mean(b for a,b in values.values()),delta=mean(diff),
              improved_trips=sum(direction*x>0 for x in diff),worse_trips=sum(direction*x<0 for x in diff),by_trip=values)
    return dict(frames=8*len(rows),windows=len(rows),trips=len(byroute),metrics=metrics,
                median_s={s:median(w[s]['time_s'] for w in rows) for s in ('two','four')})
def calculate():
    scores=[RUN/arm/'score47.json' for arm in ('matched','draft')]
    x,y=map(read,scores)
    assert x['keys']==y['keys'] and len(x['keys'])==47
    same=[]
    rows=[]
    for i,key in enumerate(x['keys']):
        a,b=[q['windows'][i] for q in (x,y)]
        assert all(a[k]==b[k] for k in ('key','route','cutoff','input_sha256','mask_sha256','truth_sha256'))
        f,g=[p.parent/key/'result.json' for p in scores]
        assert sha(f)==a['result_sha256'] and sha(g)==b['result_sha256']
        m,n=map(read,(f,g))
        assert all(m[k]==n[k] for k in ('source_shape','source_rgb_sha256','seed','checkpoint','source_c2w_m','target_c2w_m'))
        assert all(m['hashes'][k]==v for k,v in n['hashes'].items() if k!='out')
        assert n['steps']==4
        if key in x['groups']['large']['keys']:
            assert m['steps']==4 and m['reused']==sha(g) and a['rgb_sha256']==b['rgb_sha256']
            same.append(key)
            continue
        assert m['steps']==2 and np.allclose(m['times'],[1000,833.333333],rtol=0,atol=.001)
        rows.append(dict(key=key,route=a['route'],two=dict(**a['images']['mean'],time_s=a['seconds']['total']),
                         four=dict(**b['images']['mean'],time_s=b['seconds']['total'])))
    assert len(rows)==40 and len(same)==7
    return dict(code=sha(Path(__file__)),score_sha256=[sha(p) for p in scores],reused=same,
      units='Paired official pipeline, identical 8-bit draft, camera, noise and CLIP. Equal weight per route. Seconds pooled. No hardware isolation.',
      groups={k:summarize([w for w in rows if w['key'] in x['groups'][k]['keys']]) for k in ('original','curves','all')},
      windows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    d=calculate()
    out=RUN/'steps.json'
    text=json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if out.exists() or a.check:assert text==out.read_text()
    else:out.write_text(text)
    for n,r in d['groups'].items():
        print(n,r['windows'],r['trips'],r['median_s'],[round(r['metrics'][m]['delta'],6) for m in ('lpips','ssim','last_lpips')])
