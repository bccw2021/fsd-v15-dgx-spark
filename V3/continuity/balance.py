"""Use four steps for a camera rotation wider than the margin, two steps otherwise."""
from .exact import condition,sample,dependencies as base
from .steady import readout,angle,LIMIT
dependencies=['steady.py','exact.py',*base]

def count(pose):
    return 4 if angle(pose)>LIMIT else 2
