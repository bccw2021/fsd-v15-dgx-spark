"""Localize missed large-right-turn boxes after all forecasts are locked."""
import argparse,json
from pathlib import Path
import numpy as np
from .verify import read,sha,REF,RUN,MEM,OLD

def report():
    labels=MEM/'vehicles/truth-boxes.json'
    truth=read(labels)['windows']
    names=('anchor','zero','late','region')
    scores={k:read((RUN if k=='region' else OLD)/k/'score47.json') for k in names}
    rows={k:{w['key']:w for w in s['windows']} for k,s in scores.items()}
    keys=scores['region']['groups']['large_right']['keys']
    items=[]
    for k in keys:
        p=REF/k/'masks.npz'
        assert sha(p)==rows['region'][k]['mask_sha256']
        with np.load(p) as masks:
            for idx in range(4,8):
                for j,box in enumerate(truth[k]['frames'][idx]):
                    x,y,r,b=box['xyxy']
                    crop=np.s_[int(y):int(np.ceil(b)),int(x):int(np.ceil(r))]
                    hits={}
                    for name in names:
                        m=rows[name][k]['vehicle'][idx]
                        hits[name]=any(a['real_index']==j for a in m['pairs'])
                    void=float(masks['void'][idx][crop].mean())
                    items.append(dict(key=k,t=idx+1,box=j,xyxy=box['xyxy'],matched=hits,
                        outside=float(masks['outside'][idx][crop].mean()),void=void))
    assert len(items)==60
    sections={}
    for t in (5,8):
        sub=[v for v in items if v['t']>=t]
        lost=[v for v in sub if not v['matched']['region']]
        sections[str(t)]=dict(boxes=len(sub),lost=len(lost),fully_supported_misses=sum(v['void']==0 for v in lost),
            fully_inside_misses=sum(v['outside']==0 for v in lost),count_change_vs_zero=sum(v['matched']['zero']!=v['matched']['region'] for v in sub),
            retained_only_by_v3=[(v['key'],v['t'],v['box'],v['outside'],v['void']) for v in lost if v['matched']['anchor']])
    return dict(data=items,summary=sections,labels_sha=sha(labels),code=sha(Path(__file__)),
        note='Post-hoc. Sections 5 and 8 begin at +0.5 and +0.8 s. Full integer reference rectangle, lower edge floor and upper edge ceil. No void is a geometric proxy only, not vehicle visibility or an identity label.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    v=report()
    out=RUN/'cars.json'
    s=json.dumps(v,indent=2,allow_nan=False)+'\n'
    if args.check or out.exists():assert out.read_text()==s
    else:out.write_text(s)
    print(v['summary'])
