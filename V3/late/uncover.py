"""Look behind an occluder, using only historical non-vehicle pixels with two agreeing views."""
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
from V3.continuity import transport
from .reliable import build,motion,count,sample,readout,dependencies as base
dependencies=['reliable.py',*base]
original=transport.project
diffuse=transport.diffuse

def historical_mask(record):
    # Retreat from detector borders. Ignore patch-only matches as visible background too.
    mask=np.ones((3,256,832),np.float32)
    frames=[[det['box'] for det in boxes] for boxes in record['detections']]
    for tr in record['tracks']:
        for h in tr['history']:
            frames[-h['lag']].append(h['box'])
    for j,boxes in enumerate(frames):
        for l,t,r,b,_ in boxes:
            mask[j,max(0,int(t)-3):int(b)+5,max(0,int(l)-4):int(r)+6]=0
    return mask

def fill_background(raw,erase,wide,shot,meta,record):
    out=diffuse(erase,raw)
    support=torch.zeros_like(erase)
    ix=erase.nonzero()
    if not ix.shape[0]:return out,support
    frame,y,x=ix.T
    k=shot.K
    fx,fy,cx,cy=k[0,0],k[1,1],k[0,2],k[1,2]
    pose=wide.new_tensor(shot.poses_m[1:])
    yaw=torch.atan2(pose[:,0,2],pose[:,2,2])[frame]
    # Trace a far ray through the predicted camera. No footage from target poses.
    rx=(x-cx)/fx
    ry=(y-cy)/fy
    shift=wide.new_tensor(np.deg2rad(meta['history_yaw_deg']))[:,None]+yaw[None]
    den=(shift.cos()-rx*shift.sin()).clamp_min(.2)
    u=fx*(rx*shift.cos()+shift.sin())/den+cx+192
    v=fy*ry/den+cy
    uv=(torch.stack((u,v),-1)+.5)/wide.new_tensor([416.,128.])-1
    masks=wide.new_tensor(historical_mask(record))
    old=F.grid_sample(torch.cat((wide[:-1],masks[:,None]),1),uv[:,None],align_corners=False)[:,:,0]
    colors,valid=old[:,:3],old[:,3]>.999
    cost=(colors-colors.roll(-1,0)).abs().mean(1)
    error,idx=torch.where(valid&valid.roll(-1,0),cost,torch.inf).min(0)
    pair=(colors+colors.roll(-1,0))*.5
    bg=pair[idx,:,torch.arange(len(idx),device=wide.device)]
    conf=(1-error/.12).clamp(0.,1.)*(frame>=4)
    support[frame,y,x]=conf>0
    out[frame,:,y,x]=torch.lerp(out[frame,:,y,x],bg,conf[:,None]*.75)
    return out,support

def layer(shot,raw,wide,grid,meta,head):
    record=transport.load(shot)
    recovery={}
    def fill(erase,values):
        z,mask=fill_background(values,erase,wide,shot,meta,record)
        recovery.update(queried=erase[4:].sum((1,2)).tolist(),
                        supported_before_foreground=mask.sum((1,2)).tolist())
        return z
    with patch.object(transport,'diffuse',fill):
        out,log,area=original(shot,raw,wide,grid,meta,head)
    log['occlusion']=recovery
    return out,log,area

def condition(engine,driver,shot,extra):
    return build(engine,driver,shot,extra,motion,layer)
