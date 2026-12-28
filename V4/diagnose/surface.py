"""Small-turn, moving camera only. Prioritize recent car motion and short road correspondences."""
from contextlib import contextmanager
from unittest.mock import patch
from importlib import import_module
from pathlib import Path
import numpy as np
import torch
from V3.common import sha, digest
from V3 import bridge
from V4 import draft
from V4.trace import predict
from .worker import RUN

adjust = import_module('V4.diagnose.adjust')
capture = import_module('V4.diagnose.capture')
protect = import_module('V4.diagnose.ablation.experiment').protect


def active(angle, distance):
    # The default policy covers stopped traffic and any steering faster than 5 deg / horizon.
    return abs(angle) <= 5 and distance > .25


def project(grid,K,pose,flow,car,H):
    weight = grid.new_tensor(car)[None,:,:,None]
    # Retain relative vehicle motion in the observed traffic lane. No box past the cutoff.
    loc,use = adjust.sampling(grid,K,pose,flow,.50+.40*weight)
    if H is None:
        return loc,use
    matrices = np.stack([np.linalg.matrix_power(H,i) for i in range(1,9)])
    y,x = torch.meshgrid(torch.arange(256,device=grid.device),
                         torch.arange(448,device=grid.device),indexing='ij')
    wide = torch.stack((x+192,y,torch.ones_like(x)),-1).float()
    q = torch.einsum('nij,hwj->nhwi',grid.new_tensor(matrices),wide)
    uv = q[...,:2]/q[...,2:].clamp_min(.01)-grid.new_tensor([192.,0.])
    good = ((uv>=uv.new_tensor([-192,0])) & (uv<=uv.new_tensor([639,255]))).all(-1)
    good &= (q[...,2]>.1)&(uv-wide[...,:2]+grid.new_tensor([192.,0.])).norm(dim=-1).lt(128)
    inside = ((y-112)/18).clamp(0,1)*((234-y)/18).clamp(0,1)
    inside *= ((152+.75*(y-120)-(x-223.5).abs())/24).clamp(0,1)
    decay = grid.new_tensor([1,1,1,.85,.55,.25,0,0])[:,None,None]
    blend = (inside*decay*good)[...,None]*(1-weight)
    road = (uv+.5)/grid.new_tensor([224.,128.])-1
    return torch.lerp(loc,road,blend), use | (blend[...,0] > 0)


@contextmanager
def apply(arm, details):
    original = bridge.observation_grid
    replay, integrate = draft.replay, predict.integrate
    buffer = {}
    def prepare(ctx, shot):
        p = shot.poses_m[-1]
        angle = float(np.degrees(np.arctan2(p[0,2],p[2,2])))
        details.update(applied=active(angle,float(p[2,3])),yaw_deg=angle,cpu_seconds=0.)
        if details['applied']:
            flow = adjust.inputs(shot,details)
            path = RUN/'road_inputs'/(shot.driver['key']+'.npz')
            with np.load(path,allow_pickle=False) as r:
                assert str(r['rgb_sha256'])==digest(shot.history_wide_rgb)
                assert np.array_equal(r['history_times'], shot.history_times_s)
                assert digest(r['H'])==str(r['H_sha256']) and digest(r['car'])==str(r['car_sha256'])
                enabled = bool(r['enabled'])
                details.update(road_enabled=enabled, road_sha256=sha(path), inliers=int(r['inliers']),
                               points=int(r['n']), flow_seconds=details['cpu_seconds'],
                               road_seconds=float(r['seconds']), detector_seconds=float(r['detector_seconds']))
                details['cpu_seconds'] += details['road_seconds'] + details['detector_seconds']
                buffer.update(flow=flow,car=r['car'],H=r['H'] if enabled else None)
        return replay(ctx,shot)
    def revise(depth,K,p):
        grid,c,v = original(depth,K,p)
        if details['applied']:
            loc,use = project(grid,K,p,**buffer)
            grid.copy_(loc)
            v.copy_((grid.abs()<=1).all(-1))
            c.mul_(v)
            details.update(replaced_fraction=float(use.float().mean()),grid_sha256=digest(grid))
        return grid,c,v
    def target(net,d,mode):
        result,w,obj = integrate(net,d,mode)
        if details['applied']:
            details.update(source_lerp=.75,prior_target_sha256=digest(result))
            result = protect(result,d['z'],.75)
        return result,w,obj
    with patch.object(draft,'replay',prepare),patch.object(bridge,'observation_grid',revise),\
            patch.object(predict,'integrate',target):
        yield


def run(model,arm,scope):
    assert arm=='surface'
    original = capture.files
    def files(name):
        return {**original(name),**{f:sha(Path(__file__).parent/f) for f in
                ('experiment.py','surface.py','ablation/experiment.py','road_fit.py','history_flow.py')}}
    with patch.object(adjust,'apply',apply), patch.object(capture,'files',files):
        capture.run(model,arm,scope)
