"""Optional extra pre-cutoff frame at native camera cadence. No labels or future images.

CPU: python3 -B -m V4.recover.half [--check]
GPU: with apply(shot, trusted=False) as receipt: result = replay(ctx,shot)
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
RUNS=ROOT/'runs'
OUT=RUNS/'v4-recover-20261214/half-input'
WIDE=RUNS/'v2-camera-wide-20261213/wide'
IDS=RUNS/'v3-continuity-20261214/ids'
LIMIT=math.degrees(math.atan(415.5/650.5432366)-math.atan(223.5/650.5432366))


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def read(p):
    return json.loads(p.read_text())


def save(p,row):
    with p.open('x') as f:json.dump(row,f,indent=2,ensure_ascii=False,allow_nan=False)


def peak(cv,im,patch,x,y,rx,ry):
    h,w=patch.shape
    l,r=max(0,x-rx),min(832,x+rx+w)
    u,b=max(0,y-ry),min(256,y+ry+h)
    if min(r-l-w,b-u-h)<0 or patch.std()<6:return
    scores=cv.matchTemplate(im[u:b,l:r],patch,cv.TM_CCOEFF_NORMED)
    _,best,_,(i,j)=cv.minMaxLoc(scores)
    def sub(x0,x1,x2):
        curvature=2*x1-x0-x2
        return float((x2-x0)/(2*curvature)) if curvature>1e-4 else 0.
    sx=sub(*scores[j,i-1:i+2].astype(float)) if 0<i<scores.shape[1]-1 else 0.
    sy=sub(*scores[j-1:j+2,i].astype(float)) if 0<j<scores.shape[0]-1 else 0.
    scores[max(j-3,0):j+4,max(i-4,0):i+5]=-1
    gap=float(best-scores.max())
    if best<.88 or gap<.04:return
    return i+l,j+u,sx,sy,best,gap


def match(cv,past,current,track):
    l,top,r,b,score=track['box']
    if score<.65 or min(l,832-r,top,256-b)<1 or min(r-l,b-top)<12:return
    if track['trusted']:
        x,y,w,h=track['template']
    else:
        if track['history'] or min(l,832-r)>64:return
        # The frame before the cutoff may truncate the outward part of an arrival.
        w=min(24,round((r-l)*.75))
        x=round(r)-w if l<416 else round(l)
        y=round(top)
        h=round(b)-y
    if min(w,h)<8:return
    p=current[y:y+h,x:x+w]
    f=peak(cv,past,p,x,y,52,10)
    if f is None:return
    i,j,sx,sy,score_a,gap=f
    q=past[j:j+h,i:i+w]
    rev=peak(cv,current,q,i,j,52,10)
    if rev is None:return
    a,c,s2,t2,score_b,gap2=rev
    error=float(np.abs(q.astype(np.float32)-p).mean())
    if error>13 or max(abs(a+s2-x),abs(c+t2-y))>1:return
    return dict(dx=i+sx-x,dy=j+sy-y,x=x+.5*(w-1),score=min(score_a,score_b),gap=min(gap,gap2),
                fb=[a+s2-x,c+t2-y],mae=error,support_px=w*h,patch=[x,y,w,h],trusted=track['trusted'])


def prepare_one(row,geom,av,cv,verify):
    key=row['key']
    frame=int(row['anchor'])
    src=Path.home()/'.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots'/geom['raw_snapshot']/'raw_data'/row['folder']
    video=src/'video.hevc'
    stamps=src/'global_pose/frame_times'
    assert sha(video)==row['video_sha256'] and sha(stamps)==row['timestamps_sha256']
    identity=IDS/(key+'.json')
    records=read(identity)
    assert sha(identity)==read(IDS/'manifest.json')['sha256'][key]
    times=np.load(stamps,allow_pickle=False).ravel()[frame-2:frame+1]
    assert len(times)==3 and np.max(np.abs(np.diff(times)-.05))<.025
    assert times[::2].tolist()==records['times'][-2:]
    raw={}
    tic=perf_counter()
    with av.open(str(video),format='hevc') as stream:
        stream.streams.video[0].thread_count=2
        for i,f in enumerate(stream.decode(video=0)):
            if i>=frame-2:
                raw[i]=f.to_ndarray(format='rgb24')
            if i>=frame:break
    decoded=perf_counter()-tic
    assert sorted(raw)==[frame-2,frame-1,frame]
    def crop(img):
        return cv.warpPerspective(img,np.array(geom['matrix']),(832,256),
                    flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_REPLICATE)
    current=crop(raw[frame])
    assert [digest(crop(raw[frame-2])),digest(current)]==records['images_sha256'][-2:]
    tic=perf_counter()
    old=crop(raw[frame-1])
    prev,now=[cv.cvtColor(v,cv.COLOR_RGB2GRAY) for v in (old,current)]
    matches={}
    for t in records['tracks']:
        m=match(cv,prev,now,t)
        if m:matches[t['id']]=m
    elapsed=perf_counter()-tic
    evidence=dict(key=key,folder=row['folder'],cutoff=frame,cutoff_sha=digest(current),
                  ids=[frame-1,frame],times=times[1:].tolist(),raw_sha=digest(raw[frame-1]),
                  observed_sha=digest(old),tracks_sha=sha(identity),video_sha=sha(video),
                  timestamps_sha=sha(stamps),matches=matches)
    npy=OUT/(key+'.npy')
    path=OUT/(key+'.json')
    if verify:
        assert np.array_equal(np.load(npy,allow_pickle=False),old)
        assert read(path)['evidence']==evidence
    else:
        with npy.open('xb') as f:np.save(f,old)
        save(path,dict(evidence=evidence,seconds=elapsed,decode_seconds=decoded,
                       crop_sha=sha(npy),code_sha=sha(Path(__file__))))
    print(key,frame-1,'matches',list(matches),flush=True)
    return sha(path)


def prepare(verify):
    from V2.atlas_factor.prepare import av,cv2
    geom=read(WIDE/'geometry.json')
    index=OUT/'index.json'
    if verify:
        assert read(index)['code_sha']==sha(Path(__file__))
    else:
        OUT.mkdir(exist_ok=True,parents=True)
        if index.exists():raise FileExistsError(index)
    files={}
    for row in read(WIDE/'index.json'):
        if row['split']!='replay':continue
        k=row['key']
        driver=read(RUNS/'v3-reentry-20261214/anchor'/k/'driver.json')
        assert driver['key']==k and driver['cutoff_frame']==row['anchor']
        if abs(driver['camera']['yaw_right_deg'][-1])>LIMIT:
            files[k]=prepare_one(row,geom,av,cv2,verify)
    assert len(files)==7
    info=dict(code_sha=sha(Path(__file__)),geometry_sha=sha(WIDE/'geometry.json'),files=files,
              av=av.__version__,opencv=cv2.__version__,numpy=np.__version__,
              timing='seconds: one extra 832x256 warp plus grayscale and local matching on cached RGB. '
                     'decode_seconds: offline HEVC from segment start, through cutoff. Hash checks excluded.')
    if verify:assert info==read(index)
    else:save(index,info)


def load(shot):
    key=shot.driver['key']
    path=OUT/(key+'.json')
    ref=read(OUT/'index.json')
    assert key in ref['files'] and sha(path)==ref['files'][key] and ref['code_sha']==sha(Path(__file__))
    row=read(path)
    e=row['evidence']
    cutoff=shot.driver['cutoff_frame']
    assert e['key']==key and e['ids']==[cutoff-1,cutoff] and e['cutoff']==cutoff
    assert e['times'][1]==shot.history_times_s[-1] and .025<e['times'][1]-e['times'][0]<.075
    assert e['cutoff_sha']==digest(shot.history_wide_rgb[-1]) and e['tracks_sha']==sha(IDS/(key+'.json'))
    assert row['code_sha']==ref['code_sha']
    return row,ref['files'][key]


def path(t,match,meta,k,pose,dt,old=None):
    """Use only local image motion and predicted yaw. The camera pose is untouched."""
    ts=meta['observed_times']
    u=match['x']-k[0,2]-192
    fx=k[0,0]
    turn=math.radians(meta['history_yaw_deg'][-1])/(ts[-1]-ts[-2])
    rate=turn+(math.atan(u/fx)-math.atan((u+match['dx'])/fx))/dt
    l,y,r,b,_=t['box']
    theta=math.atan(((l+r)/2-k[0,2]-192)/fx)
    yaw=np.arctan2(pose[1:,0,2],pose[1:,2,2])
    if theta*yaw[-1]<=0 or theta*rate<=0 or abs(rate)>.25:return
    # The foreground slides inwards overall even though the de-rotated bearing
    # increases: preserve that residual instead of assuming a head-on approach.
    if match['dx']*theta<=0:return
    if old is not None:
        prior=math.radians(old['deg_s'])
        if prior*rate<=0 or abs(prior-rate)>math.radians(4.) or len(t['history'])<2:return
        rate=.5*(prior+rate)
    seconds=np.arange(1,9,dtype=float)/10.
    bearing=theta+rate*seconds-yaw
    if np.max(np.abs(bearing))>1.35:return
    x=k[0,2]+fx*np.tan(bearing)
    scale=np.clip(np.cos(theta)/np.cos(bearing),.75,1.3)
    # Stable pitch sign across all three registrations. Vertical speed of
    # the most recent background is bounded by half an observed vehicle height.
    shifts=np.asarray(meta['vertical_shift_px'])
    pitch=0.
    if np.all(shifts*shifts[-1]>0):
        pitch=float(-shifts[-1]/(ts[-1]-ts[-2]))
    dy=np.clip(pitch*seconds,-.5*(b-y),.5*(b-y))
    if old is not None:
        # Keep any extra independently supported size change on mature tracks.
        scale=np.maximum(scale,np.asarray(old['scale']))
        dy=.5*(dy+np.asarray(old.get('vertical_px',[0.]*8)))
    return dict(centre_x=x.tolist(),scale=scale.tolist(),vertical_px=dy.tolist(),
                half_rate_deg_s=math.degrees(rate),half_pitch_px_s=pitch)


@contextmanager
def apply(shot,trusted=False):
    """Use inside prepare(ctx,shot), wrapping only the original observed draft call."""
    from V3.occlusion import entry,relative,stationary
    yaw=abs(math.degrees(math.atan2(shot.poses_m[-1,0,2],shot.poses_m[-1,2,2])))
    info=dict(seconds=0.,decode_seconds=0.,matched=[],trusted=trusted,enabled=yaw>LIMIT)
    if yaw<=LIMIT:
        yield info
        return
    row,fingerprint=load(shot)
    e=row['evidence']
    dt=e['times'][1]-e['times'][0]
    info.update(seconds=row['seconds'],decode_seconds=row['decode_seconds'],source_sha=fingerprint,
                ids=e['ids'],times=e['times'],observed_sha=e['observed_sha'])
    old_sliver=entry.sliver
    old_locate=relative.relative
    old_run=entry.run
    old_policy=stationary.policy
    def sliver(g,t):
        verified=old_sliver(g,t)
        if verified is not None:return verified
        m=e['matches'].get(t['id'])
        if t['trusted'] or not m:return
        return dict(m,native_frames=e['ids'])
    def locate(t,m,shot,meta):
        if 'native_frames' not in m:return old_locate(t,m,shot,meta)
        p=path(t,m,meta,shot.K,shot.poses_m,dt)
        if p:info['matched'].append(dict(track=t['id'],kind='entry',match=m,proposed=p))
        return p
    def update(t,p,z,meta,k,pose):
        old,depth=old_policy(t,p,z,meta,k,pose)
        m=e['matches'].get(t['id'])
        if not trusted or not m:return old,depth
        v=path(t,m,meta,k,pose,dt,old)
        if not v:return old,depth
        info['matched'].append(dict(track=t['id'],kind='trusted',match=m,proposed=v))
        return dict(old,**v),np.asarray(depth)*np.asarray(old['scale'])/v['scale']
    def run(*a,**kw):
        result=old_run(*a,**kw)
        for item in result[1]['retrieval']['arrivals']:
            if 'native_frames' in item['match']:
                item['past_frames']=e['ids']
        return result
    with patch.object(entry,'sliver',sliver),patch.object(relative,'relative',locate),\
         patch.object(entry,'run',run),patch.object(stationary,'policy',update):
        yield info


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check',action='store_true')
    prepare(ap.parse_args().check)
