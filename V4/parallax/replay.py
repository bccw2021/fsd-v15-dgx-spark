"""Serial V4.1-C forecasts. Keep the unchanged B path available for paired timing."""
from contextlib import contextmanager, nullcontext
from importlib import import_module
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
import torch
from V3 import bridge
from V3.common import sha, read, digest, save, ROOT
from V4 import draft
from V4.diagnose import adjust, capture
from V4.motion import replay as b
from V4.stream.history import slots
from .worker import RUN

HERE = Path(__file__).parent
BASE = b.RUN/'stabilize_wide'


def module(name):
    return import_module('V4.parallax.'+name)


def recipe(arm):
    if not re.fullmatch('[a-z0-9]+(_[a-z0-9]+)*',arm):
        raise ValueError(arm)
    result = {}
    for key in arm.split('_'):
        if key in ('mild','full'):
            part = 'road'
        elif key in ('edge','distant','bothcars'):
            part = 'vehicle'
        elif key in ('flash','wan','both'):
            part = 'speed'
        elif key=='base':
            continue
        else:
            # Additional isolated experiments may supply their own projection or speed policy.
            part = module(key).kind
        if part in result:
            raise ValueError(arm)
        result[part]=key
    return result


def sources(arm):
    files = ['worker.py','PLAN.md','run.sh','replay.py']
    if 'plane' in recipe(arm):
        files.append('road.py')
    if 'actor' in recipe(arm):
        files.append('vehicle.py')
    if 'accelerator' in recipe(arm):
        files.append('speed.py')
    for name,mode in recipe(arm).items():
        files.append((name if name in ('road','vehicle','speed') else mode)+'.py')
    hashes=b.code_for(b.policy_for('stabilize_wide'))
    assert hashes==read(BASE/'index.json')['code41']
    return {**hashes,**{str((HERE/p).relative_to(ROOT)):sha(HERE/p) for p in files}}


def history(shot,details,tracks):
    key=shot.driver['key']
    path=b.RUN/'observations'/(key+'.json')
    row=read(path)
    assert (row['key']==key and row['ids']==shot.driver['history_ids'][-4:]
            and row['ids'][-1]==shot.driver['cutoff_frame']
            and np.array_equal(row['times'],shot.history_times_s)
            and row['rgb_sha256']==digest(shot.history_wide_rgb)
            and row['code_sha256']==sha(b.HERE/'observe.py'))
    if tracks and not details.get('looked'):
        details['cpu_seconds']+=row['seconds']
        details['added_tracking_s']=row['seconds']
    if not details.get('applied'):
        # The B surface path did not request cutoff boxes. Charge the detector too.
        with np.load(b.surface.RUN/'road_inputs'/(key+'.npz')) as f:
            assert str(f['rgb_sha256'])==row['rgb_sha256']
            details['extra_detector_s']=float(f['detector_seconds'])
            details['cpu_seconds']+=details['extra_detector_s']
    details['evidence_sha256']=sha(path)
    if not tracks:
        return {'objects':[{'box':o['box']} for o in row['objects']]}
    return row


@contextmanager
def apply(model,arm,details):
    options=recipe(arm)
    speed=options.get('speed') or options.get('accelerator')
    acceleration=(module('speed' if 'speed' in options else speed).apply(
                    model,speed,details.setdefault('acceleration',{})) if speed else nullcontext())
    with b.intervention('stabilize_wide',details),acceleration:
        project=bridge.observation_grid
        build=draft.replay
        shot_ref={}
        def prepare(ctx,shot):
            shot_ref['shot']=shot
            return build(ctx,shot)

        def revise(depth,K,pose):
            grid,c,v=project(depth,K,pose)
            shot=shot_ref['shot']
            assert depth.data_ptr()==shot.depth_m.data_ptr() and np.array_equal(shot.poses_m,pose)
            turn=abs(np.rad2deg(np.arctan2(pose[-1,0,2],pose[-1,2,2])))
            moving=pose[-1,2,3]>.75 and turn>=1.
            if not moving:
                return grid,c,v
            loc=grid
            mask=v
            ops={}
            for part,mode in options.items():
                if part in ('speed','accelerator'):
                    continue
                op=module(part if part in ('vehicle','road') else mode)
                if hasattr(op,'enabled') and not op.enabled(shot,details):
                    continue
                if 'obs' not in shot_ref:
                    shot_ref['obs']=history(shot,details,any(k not in ('road','plane','speed','accelerator') for k in options))
                obs=shot_ref['obs']
                local=ops.setdefault(part,dict(mode=mode))
                if part=='road':
                    loc,mask=op.correct(loc,mask,K,pose,depth,obs,local,mode)
                else:
                    loc,mask=op.correct(loc,mask,shot,obs,local,mode)
            if ops:
                details['geometry']=ops
            if loc is not grid:
                assert loc.shape==grid.shape and torch.isfinite(loc).all()
                grid.copy_(loc)
                v.copy_((grid.abs()<=1).all(-1))
                c.mul_(v)
                details['c_grid_sha256']=digest(grid)
            return grid,c,v
        with patch.object(draft,'replay',prepare),patch.object(bridge,'observation_grid',revise):
            yield


@torch.no_grad()
def run(model,arm,scope='pair'):
    code=sources(arm)
    folder=RUN/arm
    folder.mkdir(exist_ok=True)
    rows=b.cases(scope)
    assert rows and (scope in ('all','pair','probe') or len(rows)==len(set(scope.split(','))))
    slots(model)
    with patch.object(adjust,'apply',lambda name,d:apply(model,name,d)):
        for row in rows:
            capture.one(model,row,arm,code,folder)
    assert code==sources(arm)
    if scope=='all':
        index=dict(records={r['key']:sha(folder/r['key']/'result.json') for r in rows},code41=code)
        dest=folder/'index.json'
        if dest.exists():
            assert read(dest)==index
        else:
            save(dest,index)
