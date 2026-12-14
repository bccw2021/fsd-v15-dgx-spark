"""Trust lateral parallax gradually as the camera continues to turn."""
import numpy as np
from unittest.mock import patch
from . import arc
from .arc import sample,readout,count,dependencies as base
dependencies=['arc.py',*base]
projection=arc.project

def damped(track,times,angles,k,pose,depth):
    path=projection(track,times,angles,k,pose,depth)
    if not path or 'lateral_px' not in path:return path
    # One historical match cannot distinguish independent vehicle motion
    # from acceleration of the host. With more measurements, blend hypotheses.
    conf=min(1.,(len(track['history'])-1)/2)
    spread=np.std(path['rates_deg_s'])
    alpha=.5*conf/(1+(spread/2.)**2)
    full=np.array(path['lateral_px'])
    path.update(centre_x=(np.asarray(path['centre_x'])-(1-alpha)*full).tolist(),
                lateral_px=(alpha*full).tolist(),lateral_weight=float(alpha))
    return path

def condition(engine,driver,shot,extra):
    with patch.object(arc,'project',damped):
        return arc.condition(engine,driver,shot,extra)
