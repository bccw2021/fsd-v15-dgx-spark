"""Read the frozen feature projection on the *target* path only."""
import torch
from V3 import bridge
from V3.continuity import source

def priors(engine,shot,z):
    if shot.feature.data_ptr()!=shot.history_feature[-1:].data_ptr():raise ValueError('feature mismatch')
    grid,c,v=bridge.observation_grid(shot.depth_m,shot.K,shot.poses_m)
    design=bridge.design(shot.feature,z,grid,c,v)
    delta=(design@engine.weight).permute(3,0,1,2)[None]
    return {'residual':.45*torch.tanh(delta/.45),'visibility':source.visibility(design)}
