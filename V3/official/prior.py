"""Restore the corrected source only outside uncertain motion and missing support."""
import torch
from .transfer import replay,flatten,masks
dependencies=['transfer.py']
def rule(a,clean,z,orig,regions,pose,area,info):
    confidence=(1-masks(regions['void'])).square()
    if area is not None:confidence=confidence*(1-area.clamp(0,1)).square()
    # Preserve the existing entry-specific override.
    if 'ground' not in info:a=torch.lerp(a,a.clamp_min(.97),confidence*.35)
    return torch.lerp(flatten(orig),flatten(z),a),a
def infer(ctx,arm,key):return replay(ctx,arm,key,rule)
