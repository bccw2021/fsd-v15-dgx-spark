"""Late appearance from clean history, limited to newly observed patches.
Use the original appearance at the first four frames and at moving boundaries.
"""
import torch
from .transfer import replay,flatten,masks
dependencies=['transfer.py']
def rule(a,clean,z,orig,regions,pose,area,info):
    observed=(1-masks(regions['void'])).square()
    if area is not None:observed=observed*(1-area.clamp(0,1)).square()
    observed[0]=0
    came_back=masks(regions['current']|regions['retrieved'])
    x=torch.lerp(flatten(z),flatten(clean),observed*came_back)
    if 'ground' not in info:a=torch.lerp(a,a.clamp_min(.97),.35*observed)
    return torch.lerp(flatten(orig),x,a),a
def infer(ctx,arm,key):return replay(ctx,arm,key,rule)
