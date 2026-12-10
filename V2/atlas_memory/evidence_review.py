"""Independent analytic checks and a contact sheet of all validation anchors."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageFont,ImageDraw
from .evidence import OUT,SOURCE,KEYS,VAL,read,sha,cv2

N=np.array([[910.,0.,582.],[0.,910.,437.],[0.,0.,1.]])
Y,X=np.mgrid[-10:11,-10:11]
RING=(abs(X)>6)|(abs(Y)>6)


def bilinear(a,x,y):
    i=x.astype(int);j=y.astype(int)
    assert i.min()>=0 and j.min()>=0 and (i+1).max()<a.shape[1] and (j+1).max()<a.shape[0]
    dx=x-i;dy=y-j
    return (a[j,i]*(1-dx)+a[j,i+1]*dx)*(1-dy)+(a[j+1,i]*(1-dx)+a[j+1,i+1]*dx)*dy


def correlation(a,b):
    x=a-a.mean();y=b-b.mean()
    return float((x*y).sum()/max(np.linalg.norm(x)*np.linalg.norm(y),1e-9))


def source(src,row):
    file=OUT/(src+'.npz')
    assert sha(file)==row['sha']
    with np.load(file) as x: d=dict(x)
    with np.load(SOURCE/'inputs'/(src+'.npz')) as x: inp=dict(x)
    wide=np.asarray(Image.open(SOURCE/'wide'/(src+'.png')))
    W=wide.astype(np.float32)@np.array([.299,.587,.114],dtype=np.float32)
    H=inp['rgb'][:-1].astype(np.float32)@np.array([.299,.587,.114],dtype=np.float32)
    k=inp['K'];r=910./k[0,0]
    assert np.all(np.diff(inp['times'])>0)
    assert len(set(zip(d['id'],d['h'])))==len(d['h'])
    out=[]
    for uid in np.unique(d['id']):
        mask=d['id']==uid
        assert mask.sum()>=2 and np.ptp(d['u'][mask])==np.ptp(d['v'][mask])==0
        u=float(d['u'][mask][0]);v=float(d['v'][mask][0])
        ray=np.linalg.solve(N,np.array([u,v,1]))
        first=k@ray
        assert first[0]<=-5.5+1e-4 or first[0]>=452.5-1e-4
        side='left' if first[0]<0 else 'right'
        if src in VAL:assert side==VAL[src]
        sign=-1 if side=='left' else 1
        points=[]
        for frame in range(1,61):
            p,_=cv2.projectPoints(ray[None],np.array([0,-sign*frame*np.pi/360,0]),np.zeros(3),k,None)
            x,y=p.ravel()
            if x>=0 and x<=447 and y>=0 and y<=255:points.append(frame)
        assert points
        matches=[]
        for j in np.flatnonzero(mask):
            h=int(d['h'][j]);x=float(d['x'][j]);y=float(d['y'][j]);s=float(d['scale'][j])
            assert 0<=h<15 and 11<=x<437 and 11<=y<245
            A=bilinear(W,u+r*s*X,v+r*s*Y)
            B=bilinear(H[h],x+X,y+Y)
            a=correlation(A[~RING],B[~RING]);b=correlation(A[RING],B[RING])
            age=float(inp['times'][-1]-inp['times'][h]); assert age>0
            matches.append(dict(h=h,x=x,y=y,raw=int(inp['ids'][h]),age=age,ncc=d['ncc'][j],direct=a,ring=b,
                                fb=d['fb'][j],method=int(d['method'][j]),scale=s))
        out.append(dict(id=int(uid),u=u,v=v,side=side,frames=[min(points),max(points)],matches=matches))
    return out


def crops(src,anchors,check):
    if not anchors:return
    with np.load(SOURCE/'inputs'/(src+'.npz')) as inp:rgb=inp['rgb']
    srcdir=OUT/'assets';srcdir.mkdir(exist_ok=True)
    def save(pic,path):
        if check:
            with Image.open(path) as old:assert np.array_equal(old,pic)
        else:Image.fromarray(pic).save(path)
    # Every endpoint shown in the viewer uses exactly the observed central crop.
    for h in sorted({m['h'] for a in anchors for m in a['matches']}):
        save(rgb[h],srcdir/f'{src}-{h}.png')


def data(check):
    m=read(OUT/'manifest.json')
    assert m['script']==sha(Path(__file__).with_name('evidence.py'))
    assert m['protocol']==sha(OUT/'PROTOCOL.md')
    assert m['source_manifest']==sha(SOURCE/'inputs/manifest.json')
    result={}
    for row in m['sources']:
        k=row['key'];a=source(k,row);crops(k,a,check)
        assert len(a)==sum(x['points'] for x in row['sides'].values())
        result[k]=dict(day=row['date'],anchor=row['frame_ids'][-1],views=row['sides'],points=a)
    stats={}
    for split in ['train','validate']:
        srcs=[src for src in KEYS if (split=='validate')==(src in VAL)]
        cases=[x for src in srcs for x in result[src]['views'].values()]
        points=[p for src in srcs for p in result[src]['points']]
        obs=[x for p in points for x in p['matches']]
        a=np.array([o['direct'] for o in obs]);b=np.array([o['ring'] for o in obs])
        stats[split]=dict(cases=len(cases),with_points=sum(x['points']>0 for x in cases),points=len(points),
            matches=len(obs),sift=sum(x['method']==1 for x in obs),negative=sum(x['negative_matches'] for x in cases),
            median_direct=float(np.median(a)),median_ring=float(np.median(b)),direct_under_08=int((a<.80).sum()),
            ring_under_05=int((b<.50).sum()),median_cycle_px=float(np.median([x['fb'] for x in obs])))
    return dict(sources=result,stats=stats)


def publish(check):
    obj=data(check)
    file=OUT/'review.json'
    if check:assert read(file)==obj
    else:file.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(obj['stats'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true')
    publish(p.parse_args().check)
