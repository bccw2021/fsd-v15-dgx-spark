"""Use latent agreement rather than raw foreground or background boundaries."""
import torch
from V3.memory.gate import mag,mean3
from .transfer import replay,flatten,masks
dependencies=['transfer.py']
def rule(a,clean,z,orig,regions,pose,area,info):
    supplied=(1-masks(regions['void'])).square()
    if area is not None:supplied=supplied*(1-area.clamp(0,1)).square()
    x=flatten(z)
    y=flatten(orig)
    # Avoid boosting a source contradicted by the rendering, especially in flat areas.
    strength=mag(x-mean3(x))+mag(y-mean3(y))
    consistent=(1-mag(x-y)/(strength+.02)).clamp(0,1)
    trusted=.5*supplied*mean3(consistent)
    trusted[0]=0
    if 'ground' not in info:a=torch.lerp(a,a.clamp_min(.97),trusted)
    return torch.lerp(y,x,a),a
def infer(ctx,arm,key):return replay(ctx,arm,key,rule)
