"""Increase confidence in measured video patches. Never boost a missing patch."""
import torch
from .transfer import replay,flatten,masks
dependencies=['transfer.py']
def rule(a,clean,z,orig,regions,pose,area,info):
    reliability=(1-masks(regions['void'])).square()
    if area is not None:reliability=reliability*(1-area.clamp(0,1)).square()
    w=torch.lerp(a,torch.maximum(a,a.new_full(a.shape,.97)),.50*reliability)
    return torch.lerp(flatten(orig),flatten(clean),w),w
def infer(ctx,arm,key):
    return replay(ctx,arm,key,rule)
