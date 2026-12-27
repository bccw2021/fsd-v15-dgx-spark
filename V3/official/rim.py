"""Use measured wide-frame texture on entering patches, not unsupported rays."""
import torch
from .transfer import replay,flatten,masks
dependencies=['transfer.py']
def rule(a,clean,z,orig,regions,pose,area,info):
    recovered=masks(regions['current']|regions['retrieved'])
    confidence=recovered*(1-masks(regions['void'])).square()
    if area is not None:confidence=confidence*(1-area.clamp(0,1)).square()
    w=torch.lerp(a,a.clamp_min(.97),confidence*.5)
    x=torch.lerp(flatten(z),flatten(clean),confidence)
    return torch.lerp(flatten(orig),x,w),w
def infer(ctx,arm,key):return replay(ctx,arm,key,rule)
