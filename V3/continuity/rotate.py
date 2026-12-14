"""Same 4 steps as object. Substitute only the faster implementation."""
from V3.visibility.source import build
from V3.visibility.objects import retain
from V3.memory.gate import apply
from .rotary import sample

dependencies=[]
def condition(engine,driver,shot,extra):
    return build(engine,driver,shot,'object',extra)
def count(pose):
    return 4
def readout(net,z,original,masks,pose,area,info):
    out,alpha=apply(net,z,original,masks['void'],pose)
    if area is not None:
        out,alpha=retain(original,z,alpha,area)
    return out,alpha
