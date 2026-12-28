"""Causal draft interventions. No change to driver, camera matrices or generated RGB."""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import torch
from V3 import bridge
from V3.common import digest, sha
from V4 import draft
from .worker import RUN


def inputs(shot, details):
    """Only a matched current -> past displacement lookup. Throw on stale data."""
    path = RUN/'flow_inputs'/(shot.driver['key']+'.npz')
    with np.load(path, allow_pickle=False) as entry:
        data = entry['flow']
        if not (np.array_equal(entry['times'], shot.history_times_s)
                and int(entry['ids'][-1]) == shot.driver['cutoff_frame']
                and digest(shot.history_wide_rgb) == str(entry['rgb_sha256'])
                and data.shape == (256,448,2) and np.isfinite(data).all()
                and digest(data) == str(entry['flow_sha256'])):
            raise ValueError('unmatched motion input')
        details.update(flow_sha256=str(entry['flow_sha256']), input_sha256=sha(path),
                       cpu_seconds=float(entry['seconds']), ids=entry['ids'].tolist())
    return data


def sampling(grid, K, pose, flow, weight):
    """Combine a rotational flow prior and extrapolated inverse motion, in pixels."""
    k = grid.new_tensor(K)
    p = grid.new_tensor(pose[1:])
    y,x = torch.meshgrid(torch.arange(256,device=grid.device),
                         torch.arange(448,device=grid.device),indexing='ij')
    pix = torch.stack((x,y,torch.ones_like(x)),-1).float()
    ray = torch.einsum('nij,hwj->nhwi',p[:,:3,:3]@torch.linalg.inv(k),pix)
    rot = ray[...,:2]/ray[...,2:].clamp_min(.01)*k.diagonal()[:2]+k[:2,2]
    steps = torch.arange(1,9,device=grid.device).view(8,1,1,1)/3.
    motion = pix[...,:2] + steps*grid.new_tensor(flow)
    uv = torch.lerp(rot, motion, weight)
    # Fall back to the original draft off the actual wide sensor.
    usable = ((uv>=uv.new_tensor([-192,0])) & (uv<=uv.new_tensor([639,255]))).all(-1)
    loc = (uv+.5)/grid.new_tensor([224.,128.])-1
    return torch.where(usable[...,None],loc,grid), usable


@contextmanager
def apply(arm, details):
    weight = {'flow':.5,'velocity':1.}[arm]
    replay, original = draft.replay, bridge.observation_grid
    def prepare(ctx, shot):
        angle = float(np.degrees(np.arctan2(shot.poses_m[-1,0,2],shot.poses_m[-1,2,2])))
        details.update(applied=abs(angle)<=13.61, yaw_deg=angle, cpu_seconds=0., weight=weight)
        if not details['applied']:
            return replay(ctx,shot)
        displacement = inputs(shot,details)
        def revise(depth,K,p):
            g,c,v = original(depth,K,p)
            loc, use = sampling(g,K,p,displacement,weight)
            g.copy_(loc)
            v.copy_((g.abs()<=1).all(-1))
            c.mul_(v)
            details['replaced_fraction'] = float(use.float().mean())
            return g,c,v
        # Stream's cache is already installed here. Apply to a given tensor only once.
        stored = {}
        def once(depth,K,p):
            if not stored:
                stored['values'] = revise(depth,K,p)
                stored['key'] = (depth.data_ptr(),K.tobytes(),p.tobytes())
            if stored['key'] != (depth.data_ptr(),K.tobytes(),p.tobytes()):
                raise RuntimeError('unexpected second camera')
            return stored['values']
        with patch.object(bridge,'observation_grid',once):
            return replay(ctx,shot)
    with patch.object(draft,'replay',prepare):
        yield
