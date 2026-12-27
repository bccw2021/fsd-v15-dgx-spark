"""Training labels only. Never import the OpenCV builder during inference.
python3 -B -m V4.region.supervision [--check]
"""
from pathlib import Path
import hashlib,json
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
MEM=ROOT/'runs/v3-memory-20261213'
LABELS=ROOT/'runs/v4-region-20261214/labels'

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):
    return json.loads(p.read_text())

def corners(im,boxes):
    """Collect background corners and foreground corners separately."""
    mask=np.zeros_like(im)
    mask[9:213,9:-9]=255
    fg=[]
    for l,t,r,b in boxes:
        mask[max(0,t-7):b+7,max(0,l-7):r+7]=0
        m=np.zeros_like(im)
        m[t+1:b-1,l+1:r-1]=255
        q=cv2.goodFeaturesToTrack(im,32,.015,3,mask=m)
        fg.append(q.reshape(-1,2) if q is not None else np.empty((0,2),np.float32))
    p=cv2.goodFeaturesToTrack(im,240,.015,8,mask=mask)
    pts=[p.reshape(-1,2) if p is not None else np.empty((0,2),np.float32),*fg]
    return np.concatenate(pts),np.repeat(np.arange(-1,len(fg)),[len(x) for x in pts]),mask

def correspond(a,b,p,k,delta):
    """Seed flow from measured yaw, then require a photometric and round-trip check."""
    if not len(p):return p, np.zeros(0,bool), np.zeros(0)
    c,s=np.cos(delta),np.sin(delta)
    rot=np.array([[c,0,-s],[0,1,0],[s,0,c]])
    h=k@rot@np.linalg.inv(k)
    guess=cv2.perspectiveTransform(p[None],h)[0]
    opts=dict(winSize=(17,17), maxLevel=2,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    q,f,_=cv2.calcOpticalFlowPyrLK(a,b,p,guess.copy(),**opts)
    z,g,_=cv2.calcOpticalFlowPyrLK(b,a,q,p.copy(),**opts)
    ok=(f.ravel()==1)&(g.ravel()==1)&(np.linalg.norm(p-z,axis=1)<=1.)
    for v in (p,q):ok&=((v>=5)&(v<[442,250])).all(1)
    for i in np.flatnonzero(ok):
        u=cv2.getRectSubPix(a,(9,9),tuple(p[i])).astype(float)
        v=cv2.getRectSubPix(b,(9,9),tuple(q[i])).astype(float)
        if min(u.std(),v.std())<3 or ((u-u.mean())*(v-v.mean())).mean()<.75*u.std()*v.std():
            ok[i]=False
    return q,ok,np.linalg.norm(q-guess,axis=1)

def area(box):
    l,t,r,b=box
    return max(0.,r-l)*max(0.,b-t)

def overlap(u,v):
    ab=area([max(u[0],v[0]),max(u[1],v[1]),min(u[2],v[2]),min(u[3],v[3])])
    return ab/(area(u)+area(v)-ab)

def matches(aa,bb,p,q,owner,ok):
    links=[]
    for i,box in enumerate(aa):
        valid=ok&(owner==i)
        for j,target in enumerate(bb):
            sel=valid&(q>=target[:2]).all(1)&(q<target[2:]).all(1)
            n=int(sel.sum())
            if n<2 or n<.6*valid.sum():continue
            flow=q[sel]-p[sel]
            shift=np.median(flow,axis=0)
            if np.median(np.linalg.norm(flow-shift,axis=1))>2.5:continue
            score=overlap(box+np.tile(shift,2),target)
            if score>=.35:links.append((i,j,n,round(float(score),5)))
    # Drop all ambiguous splits and merges, rather than assigning an arbitrary ID.
    return [s for s in links if sum(i==s[0] or j==s[1] for i,j,_,_ in links)==1]

def shifted(l,t,r,b):
    dx=max(8,(r-l)//2)
    if r+dx>448:dx=-dx
    if l+dx<0:
        dy=max(8,(b-t)//2)
        if b+dy>256:dy=-dy
        if t+dy<0:return None
        return [l,t+dy,r,b+dy]
    return [l+dx,t,r+dx,b]

def match_clip(rec):
    key=rec['key']
    path=MEM/'data'/(key+'.npz')
    annot=MEM/'vehicles'/(key+'.json')
    meta=read(annot)
    assert rec['split']=='train' and sha(path)==rec['sha256']
    with np.load(path,allow_pickle=False) as f:
        frames=f['target']
        k=f['K']
        assert meta['ids']==f['target_ids'][1:].tolist()==rec['target_ids'][1:]
    assert hashlib.sha256(frames.tobytes()).hexdigest()==rec['target_sha256']==meta['stats']['target_sha256']
    gray=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in frames[1:]]
    boxes=[[np.rint(o['xyxy']).astype(int).tolist() for o in rr] for rr in meta['detections']]
    points=[corners(im,bb) for im,bb in zip(gray,boxes,strict=True)]
    pairs=[];marks=[];proof=[]
    for i,dy in enumerate(np.diff(np.deg2rad(rec['real_yaw_right_deg']))):
        j=i+1
        p,owner,_=points[i]
        q,ok,res=correspond(gray[i],gray[j],p,k,dy)
        for a,b,n,score in matches(boxes[i],boxes[j],p,q,owner,ok):
            u,v=boxes[i][a],boxes[j][b]
            neg=shifted(*v)
            if neg is None:continue
            pairs.append([j,*u,*v,*neg])
            proof.append([j,a,b,n,score])
        static=[]
        for idx in np.flatnonzero(ok&(owner==-1)&(res<=4.)):
            x,y=map(int,np.rint(p[idx]));u,v=map(int,np.rint(q[idx]))
            if points[j][2][v,u]==0:continue
            static.append([j,x-5,y-5,x+6,y+6,u-5,v-5,u+6,v+6,*shifted(u-5,v-5,u+6,v+6)])
            if len(static)==32:break
        marks.extend(static)
    return dict(key=key,route=rec['route'],day=rec['day'],target_sha256=rec['target_sha256'],
                packet_sha256=rec['sha256'],boxes_sha256=sha(annot),vehicle=pairs,landmark=marks,proof=proof)

def make(check):
    global cv2
    from V2.atlas_factor.prepare import cv2
    def save(path,data):
        text=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n'
        if check or path.exists():assert path.read_text()==text,path
        else:
            with path.open('x') as f:f.write(text)
    if not check:LABELS.mkdir(parents=True,exist_ok=True)
    rows={}
    for row in read(MEM/'data/index.json'):
        data=match_clip(row)
        path=LABELS/(row['key']+'.json')
        save(path,data)
        rows[row['key']]=dict(sha256=sha(path),identity_pairs=len(data['vehicle']),landmark_pairs=len(data['landmark']))
    assert len(rows)==32
    totals={k:sum(r[k] for r in rows.values()) for k in ('identity_pairs','landmark_pairs')}
    doc=dict(windows=rows,counts=totals,opencv=cv2.__version__,layout='[source_t, xyxy_source, xyxy_next, xyxy_negative_next]. RGB half-open. proof=[source_t,source_box_id,target_box_id,n_tracked,iou].',
             note='YOLOv5s tracks between consecutive future frames. Rotation-consistent non-vehicle features are candidate static landmarks only. Neither set is human verified.')
    save(LABELS/'index.json',doc)
    print(totals)

def patches(clip,t,box):
    """11 x 11 nearest-pixel sample grid within the given half-open crop."""
    d=(torch.arange(11,device=clip.device)+.5)/11.
    xy=(box[:,:2,None]+(box[:,2:,None]-box[:,:2,None])*d).long()
    return clip.permute(0,2,3,1)[t[:,None,None],xy[:,1,:,None],xy[:,0,None,:]]

def term(video,real,pairs):
    if not pairs:return video[1,0,0,0]*0
    z=torch.as_tensor(pairs,device=video.device,dtype=torch.long)
    t=z[:,0]
    early=patches(video,t,z[:,1:5])-patches(real,t,z[:,1:5])
    pred=patches(video,t+1,z[:,5:9])
    target=patches(real,t+1,z[:,5:9])
    other=patches(real,t+1,z[:,9:13])
    late=pred-target
    dist=lambda x:x.abs().mean((1,2,3))
    margin=(.5*dist(target-other)).clamp_max(.08)
    contrast=(margin+dist(late)-dist(pred-other)).relu()
    return (.25*(dist(early)+dist(late))+.3*dist(late-early)+.2*contrast).mean()

def loss(video,real,key):
    if video.shape!=real.shape or tuple(video.shape)!=(9,3,256,448):raise ValueError('9 RGB frames')
    files=read(LABELS/'index.json')['windows']
    if key not in files:raise KeyError(key)
    p=LABELS/(key+'.json')
    if sha(p)!=files[key]['sha256']:raise ValueError('pair digest mismatch')
    item=read(p)
    assert item['key']==key
    real=real.detach()
    return (term(video,real,item['vehicle']),term(video,real,item['landmark']),
            dict(identity_pairs=len(item['vehicle']),landmark_pairs=len(item['landmark'])))

if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    make(cli.parse_args().check)
