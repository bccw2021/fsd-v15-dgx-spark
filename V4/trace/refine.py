"""Causal texture support from only the cut-off front camera."""
import sys
import numpy as np
import torch
from V3.common import ROOT
from .target import integrate

def texture(rgb):
    if rgb.dtype!=np.uint8 or rgb.shape!=(256,448,3):raise ValueError('expected one native front crop')
    path=str(ROOT/'.deps/miniworld-cv')
    if path not in sys.path:sys.path.insert(0,path)
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    roi=cv2.cvtColor(rgb[:160],cv2.COLOR_RGB2GRAY)
    corners=cv2.goodFeaturesToTrack(roi,450,.01,8,blockSize=5)
    return 0 if corners is None else len(corners)

def refine(net,d,mode):
    if mode!='adaptive':raise ValueError('unknown refinement mode')
    route='detail' if d['corners'] < (448*160//(32*32)) else 'balance'
    result,w,obj=integrate(net,d,route)
    p=d['pose'][-1]
    # Translation is already present in the regional result. Ramp only the
    # extra rotation guidance over one projected patch around the optical axis.
    gain=float((d['fx']*torch.abs(p[0,2]/p[2,2])/16).clamp(0,1))
    if gain<1:
        prev=d['pred']
        future=torch.lerp(prev[:,:,1:].float(),result[:,:,1:].float(),gain).to(prev)
        result=torch.cat((prev[:,:,:1],future),2)
    d.update(route=route,gain=gain)
    return result,w,obj
