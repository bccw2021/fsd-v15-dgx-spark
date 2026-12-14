"""Project tracked rays from a curved ego path. Only use observed, central vehicle depth."""
from unittest.mock import patch
import numpy as np
from . import transport
from .balance import sample,readout,count,dependencies as base,condition as previous
dependencies=['balance.py',*base]
original=transport.kinematics

def surface(track,depth):
    l,t,r,b,_=track['box']
    # The depth map is the central crop, not the wide detection image.
    w,h=r-l,b-t
    x0,x1=round(l+.25*w)-192,round(r-.25*w)-192
    y0,y1=round(t+.25*h),round(b-.25*h)
    if x0<0 or x1>448 or y0<0 or y1>256 or min(x1-x0,y1-y0)<4:
        return None
    z=depth[y0:y1,x0:x1]
    ok=z[np.isfinite(z)&(z>2)&(z<120)]
    if ok.size<.75*z.size:return None
    d=float(np.median(ok))
    if np.median(abs(ok-d))>.18*d:return None
    return d

def project(track,times,angles,k,pose,depth):
    path=original(track,times,angles,k,pose)
    if path is None:return None
    distance=surface(track,depth)
    if distance is None:return path
    # Past apparent velocity already includes the effects of forward travel.
    # Only correct the departure from its tangent. Bound uncertainty by half a box.
    yaw=np.arctan2(pose[1:,0,2],pose[1:,2,2])
    l,_,r,_,_=track['box']
    fx,cx=k[0,0],k[0,2]
    x=np.asarray(path['centre_x'])
    ray=np.arctan((x-cx)/fx)+yaw
    d=np.maximum(distance*.65,distance-pose[1:,2,3])
    target=np.arctan(np.tan(ray)-pose[1:,0,3]/d)-yaw
    shift=np.clip(cx+fx*np.tan(target)-x,-.5*(r-l),.5*(r-l))
    path.update(centre_x=(x+shift).tolist(),lateral_px=shift.tolist(),depth_m=distance)
    return path

def condition(engine,driver,shot,extra):
    depth=shot.depth_m.detach().float().cpu().numpy()
    def curved(*args):
        return project(*args,depth)
    with patch.object(transport,'kinematics',curved):
        return previous(engine,driver,shot,extra)
