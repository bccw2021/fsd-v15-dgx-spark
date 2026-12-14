"""Cautious lateral correction when both motion hypotheses remain on camera."""
from unittest.mock import patch
import numpy as np
from . import arc,drift
from .drift import sample,readout,count,dependencies as base
dependencies=['drift.py',*base]

def supported(track,times,angles,k,pose,depth):
    path=drift.damped(track,times,angles,k,pose,depth)
    if not path or 'lateral_px' not in path:return path
    # Do not force a trajectory to leave earlier than the uncorrected motion.
    # A partially observed car has no reliable centre once it exits the image.
    target=np.array(path['centre_x'])
    base=target-np.array(path['lateral_px'])
    if np.any(np.minimum(base,target)<0) or np.any(np.maximum(base,target)>447):
        path.update(centre_x=base.tolist(),lateral_weight=0.,lateral_px=[0.]*8,
                    fallback='centre leaves the visible frame')
    return path

def condition(engine,driver,shot,extra):
    with patch.object(arc,'project',supported):
        return arc.condition(engine,driver,shot,extra)
