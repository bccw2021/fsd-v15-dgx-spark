"""Add only the learned missing-region residual to the conservative 3D arm."""
from .tangent import condition,count,sample,dependencies as main
from .texture import blend,restore
dependencies=['tangent.py','texture.py','texture_id.py','train.py',*main]
net=restore()
def readout(*args):
    return blend(*args,adapter=net,strength=1.)
