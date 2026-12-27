"""Prefer reliable video evidence. Bound the late update by geometric confidence."""
import torch
from .transfer import replay,flatten,masks
dependencies=['transfer.py']
def reliability(regions,area,info):
    observed=(1-masks(regions['void'])).square()
    if area is not None:observed=observed*(1-area.clamp(0,1)).square()
    confidence=float(info['depth_confidence'])
    return observed*max(0.,min(1.,(confidence-.5)*2))
def rule(a,clean,z,orig,regions,pose,area,info):
    trust=reliability(regions,area,info)
    trust[0]=0
    if 'ground' not in info:a=torch.lerp(a,a.clamp_min(.97),trust)
    return torch.lerp(flatten(orig),flatten(z),a),a
def infer(ctx,arm,key):return replay(ctx,arm,key,rule)
