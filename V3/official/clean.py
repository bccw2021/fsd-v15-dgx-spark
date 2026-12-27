"""Decouple the appearance reference from the UVE residual. Same learned gate."""
import torch
from .transfer import replay,flatten
dependencies=['transfer.py']
def rule(a,clean,z,orig,regions,pose,area,info):
    return torch.lerp(flatten(orig),flatten(clean),a),a
def infer(ctx,arm,key):
    return replay(ctx,arm,key,rule)
