"""Same-worker timing control. Require bitwise identity to all archived anchor pixels."""
import torch
from .transfer import replay,flatten,read,OLD,digest
dependencies=['transfer.py']
def rule(a,clean,z,orig,regions,pose,area,info):
    return torch.lerp(flatten(orig),flatten(z),a),a
def infer(ctx,arm,key):
    rgb,more,meta=replay(ctx,arm,key,rule)
    assert digest(rgb)==read(OLD/'anchor'/key/'result.json')['rgb_sha256']
    return rgb,more,meta
