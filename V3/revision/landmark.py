"""Independent endpoint estimator. No request or external motion input."""
import json
import numpy as np

from V2.atlas_factor.prepare import cv2
from .paths import KEYS,RUN,OLD

def points(img):
    sift=cv2.SIFT_create(contrastThreshold=.012)
    corners,descriptors=sift.detectAndCompute(cv2.cvtColor(img,cv2.COLOR_RGB2GRAY),None)
    return np.asarray([k.pt for k in corners]),descriptors


def estimate(first,next_view,K):
    a,desc=points(first)
    b,desc2=points(next_view)
    res=dict(deg=None,matches=0,inliers=0,span_px=0.)
    if min(len(a),len(b))<8:return res
    matcher=cv2.BFMatcher()
    def good(x,y):
        return {(p.queryIdx,p.trainIdx) for p,q in matcher.knnMatch(x,y,k=2) if p.distance<.78*q.distance}
    pairs=sorted(good(desc,desc2)&{(j,i) for i,j in good(desc2,desc)})
    res['matches']=len(pairs)
    if len(pairs)<8:return res
    left,right=map(np.array,zip(*pairs))
    def rays(xy):
        x=(xy[:,0]-K[0,2])/K[0,0]
        y=(xy[:,1]-K[1,2])/K[1,1]
        return np.degrees(np.arctan(x)),y/np.sqrt(1+x*x)
    x1,y1=rays(a[left]);x2,y2=rays(b[right])
    d=x1-x2
    keep=np.abs(y1-y2)*K[1,1]<4.
    valid=(np.abs(d[:,None]-d)<.45)&keep[None]
    best=valid[valid.sum(1).argmax()]
    if not best.any():return res
    # Suppress several SIFT scales reporting the same image point.
    idx=np.unique((a[left[best]]/4).astype(int),axis=0,return_index=True)[1]
    n=len(idx)
    span=float(np.ptp(a[left[best],0]))
    res.update(inliers=n,span_px=span)
    if n>=8 and best.sum()>=.5*len(pairs) and span>=90:
        res['deg']=float(np.median(d[best][idx]))
    return res


def main():
    out=[]
    for key in KEYS:
        base=RUN/'reshoot'/key
        for angle in (-10,10):
            row=dict(key=key,delta=angle)
            for name in ('ref','out'):
                def read(a):
                    return np.asarray(cv2.imread(str(base/str(a)/(name+'.png'))))[:,:,::-1].copy()
                row[name]=estimate(read(0),read(angle),np.load(OLD/key/'K.npy'))
            out.append(row)
            print(key,angle,row['ref']['deg'],row['out']['deg'])
    (RUN/'landmarks.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
