"""Four-step identity branch."""
from .rotate import sample,readout
from .source import build
dependencies=['associate.py','rotate.py','transport.py','source.py']

def condition(engine,driver,shot,extra):
    return build(engine,driver,shot,'identity',extra)

def count(pose):
    return 4
