from pathlib import Path
from V2.atlas_views.inputs import ROOT,sha
from V2.atlas_views.audit import read
D=ROOT/'runs/v2-atlas-memory-20261209'
OLD=ROOT/'runs/v2-atlas-factor-20261209'
TRAIN=['n00','n03','n06','n09','n12','n15']
VAL=['f0-pan_left','f1-pan_right','p110-pan_right','p244-pan_left']
SEEDS=(17,43,71)
def arm(name,seed):
    return name if seed==17 else f'{name}-{seed}'
