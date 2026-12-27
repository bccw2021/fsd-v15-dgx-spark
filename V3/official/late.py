"""Preserve alignment on the first four frames, favour supported source on the last four."""
from .early import weighted
from .transfer import replay
dependencies=['transfer.py','early.py']
def rule(a,clean,z,orig,regions,pose,area,info):
    return weighted(a,z,orig,regions,area,info,1)
def infer(ctx,arm,key):return replay(ctx,arm,key,rule)
