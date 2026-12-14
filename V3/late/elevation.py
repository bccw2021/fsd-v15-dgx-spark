"""Ablation: causal vertical motion only."""
from .movement import build,vertical,count,sample,readout
dependencies=['movement.py']
def condition(engine,driver,shot,extra):
    return build(engine,driver,shot,extra,vertical)
