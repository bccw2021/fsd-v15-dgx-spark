"""Per-request visibility and object motion. Single GPU worker, same frozen inputs as late."""
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
from V3.common import ROOT,sha
from V3.turn import retrieve
from V3.continuity import transport as tr
from V3.late import smooth,support,uncover,horizon
from V3.late.smooth import sample,readout,count
from V3.memory.gate import LIMIT

def depth_stats(track,depth):
    # The same four wide views already encoded by the retrieval step.
    obs=[]
    for lag,box in [(0,track['box']),*((a['lag'],a['box']) for a in track['history'])]:
        x,y,r,b,_=box
        dx,dy=(r-x)*.23,(b-y)*.23
        z=depth[3-lag,round(y+dy):round(b-dy),round(x+dx):round(r-dx)]
        valid=z[(z>1.5)&(z<160)]
        if valid.size<max(.65*z.size,12):continue
        mid=np.median(valid)
        mad=np.median(abs(valid-mid))
        if mad>.18*mid:continue
        obs.append([int(lag),float(mid),float(mad)])
    return obs

def zorder(t,p,meta,k,pose,stats):
    # Median range on the inset foreground. Fall back to a size prior when missing.
    box=t['box']
    ref=float(1.55*k[1,1]/(box[3]-box[1]))
    z=stats[0][1] if stats and stats[0][0]==0 else ref
    z=float(np.clip(z,.45*ref,2.*ref))
    return z/np.asarray(p['scale'])

def order_mix(raw,layers):
    # Per-timestep occlusion. Composite back to front rather than relying on initial box height.
    depth=np.stack([x[3] for x in layers])
    ordering=np.argsort(-depth,axis=0,kind='stable')
    # Work on only the involved eight images, don't allocate N x H x W index maps.
    cov=torch.zeros_like(raw[:,0])
    for row in ordering:
        if np.all(row==row[0]):
            obs,a,conf,_=layers[row[0]]
            raw=torch.lerp(raw,obs,a[:,None])
            cov=torch.maximum(cov*(1-a),a*conf)
        else:
            for j in np.unique(row):
                obs,a,conf,_=layers[j]
                aj=a*a.new_tensor(row==j)[:,None,None]
                raw=torch.lerp(raw,obs,aj[:,None])
                cov=torch.maximum(cov*(1-aj),aj*conf)
    area=F.avg_pool2d(cov[:,None],8).reshape(2,4,32,56).amax(1,keepdim=True)
    return raw,area,ordering.T.tolist()

def render(engine,driver,shot,extra,policy,light=support.taper,background=support.coherent,amount=.7):
    if smooth.count(shot.poses_m)==2:
        return smooth.condition(engine,driver,shot,extra)
    cache={}
    observe=retrieve.observe
    def capture(*args):
        k,p,inv,f,meta=observe(*args)
        cache['depth']=torch.where(inv>0,1/inv,0.).cpu().numpy()
        cache['pitch']=(p[:3,1,2]/p[:3,2,2]*k[1,1]).tolist()
        return k,p,inv,f,meta
    def compose(shot,raw,wide,grid,meta,head):
        rec=tr.load(shot)
        path=tr.path_for(rec['key'])
        hist=rec['tracks']
        pose=shot.poses_m
        log=dict(seconds=rec['seconds'],det_sha=rec['cutoff_sha256'],boxes=len(hist),proposals=[],
               identity=dict(file=str(path.relative_to(ROOT)),sha256=sha(path),seconds=rec['seconds'],tracks=len(hist)))
        if not any(t['trusted'] for t in hist):return raw,log,None
        y,x=torch.meshgrid(torch.arange(256,device=raw.device,dtype=torch.float32),
                          torch.arange(448,device=raw.device,dtype=torch.float32),indexing='ij')
        x0=(grid[...,0]+1)*224-.5+192
        y0=(grid[...,1]+1)*128-.5
        erase=torch.zeros_like(x0,dtype=torch.bool)
        layers=[]
        meta['vertical_shift_px']=cache['pitch']
        for t in sorted((t for t in hist if t['trusted']),key=lambda t:t['box'][3]-t['box'][1]):
            l,top,r,b,_=t['box']
            p=tr.kinematics(t,shot.history_times_s,meta['history_yaw_deg'],shot.K,pose)
            if p is None:continue
            stats=depth_stats(t,cache['depth'])
            depth=zorder(t,p,meta,shot.K,pose,stats)
            p.update(observed_axial_m=stats)
            p,depth=policy(t,p,depth,meta,shot.K,pose)
            assert np.all(np.isfinite(depth)) and min(depth)>0
            uv,a=tr.place(t,p,shot.K,x,y)
            if not (a>.1).any():continue
            im,record=tr.appearance(wide,t)
            obs=F.grid_sample(im[None].expand(8,-1,-1,-1),uv,align_corners=False)
            old=(x0>=l-1)&(x0<=r+1)&(y0>=top-1)&(y0<=b+1)
            erase|=old
            confidence=t['confidence']
            layers.append((obs,a,confidence,depth))
            log['proposals'].append(dict(**p,id=t['id'],box=t['box'],strength=confidence,projected_depth_m=depth.tolist(),
                     memory=record,pixels=(a>0).sum((1,2)).tolist(),removed=old.sum((1,2)).tolist()))
        if not layers:return raw,log,None
        raw,mask=background(raw,erase,wide,shot,meta,rec)
        overlap=torch.stack([l[1]>.3 for l in layers]).sum(0)>1
        log['occlusion']=dict(queried=erase[4:].sum((1,2)).tolist(),supported_before_foreground=mask.sum((1,2)).tolist(),
                              overlap=overlap.sum((1,2)).tolist())
        raw,area,order=order_mix(raw,layers)
        log['far_to_near_indices']=order
        return raw,log,area
    with patch.object(retrieve,'observe',capture),patch.object(horizon,'tone',light):
        return horizon.forecast(engine,driver,shot,extra,smooth.uniform,amount,compose)
