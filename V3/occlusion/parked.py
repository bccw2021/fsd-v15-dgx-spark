"""Immobilize the world point, not its projection, if measured motion fits a fixed object."""
import numpy as np
from . import daylight
from .daylight import count,readout,sample,dependencies as base
from .tangent import conservative
dependencies=['daylight.py',*base]

def policy(t,p,z,meta,k,pose):
    stats=p['observed_axial_m']
    if len(t['history'])!=3 or not stats or stats[0][0]!=0 or stats[0][1]<25:
        return conservative(t,p,z,meta,k,pose)
    l,top,r,b,_=t['box']
    d=stats[0][1]
    fx,cx=k[0,0],k[0,2]
    anchor=t['anchor_x']-192-cx
    rx=anchor/fx
    # Check all three visible horizontal bearings against a fixed 3D point.
    errors=[]
    for h in t['history']:
        lag=h['lag']
        a=np.deg2rad(meta['history_yaw_deg'][-lag])
        tr=meta['forward_arc_m'][-lag]
        x=d*(rx*np.cos(a)+np.sin(a))+tr*np.sin(a/2)
        depth=d*(np.cos(a)-rx*np.sin(a))+tr*np.cos(a/2)
        errors.append(float(abs(x/depth*fx-anchor-h['dx'])))
    if max(errors)>3.5 or abs(p['deg_s'])>1.:return conservative(t,p,z,meta,k,pose)
    P=np.array([d*((l+r)*.5-192-cx)/fx,d*((top+b)*.5-k[1,2])/k[1,1],d])
    q=pose[1:,:3,:3].transpose(0,2,1)@(P-pose[1:,:3,3])[...,None]
    x,y,depth=q[:,:,0].T
    if min(depth)<.6*d:return conservative(t,p,z,meta,k,pose)
    sc=d/depth
    p.update(centre_x=(fx*x/depth+cx).tolist(),scale=sc.tolist(),vertical_px=[0.]*8,
             fixed_point=dict(residuals_px=errors,xyz_m=P.tolist()))
    return p,depth
def condition(engine,driver,shot,extra):
    return daylight.use(engine,driver,shot,extra,policy)
