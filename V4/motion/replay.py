"""Apply a motion policy inside V4.1-A. Never read a reference frame in this path."""
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from unittest.mock import patch
import re
import numpy as np
import torch
from V3.common import digest, read, save, sha, ROOT
from V3.drive import replay_cases
from V4.diagnose import adjust, capture, surface
from V4.diagnose.soft import bounded
from V4.stream.history import slots
from .worker import RUN

HERE=Path(__file__).parent
PRIOR=ROOT/'runs/v41-diagnose-20261228'


def policy_for(arm):
    if not re.fullmatch('[a-z][a-z0-9_]*',arm):
        raise ValueError(arm)
    return import_module('V4.motion.'+arm.split('_')[0])


def code_for(policy):
    files=[HERE/f for f in ('PLAN.md','worker.py','run.sh','observe.py','replay.py')]
    files.extend([Path(policy.__file__),*[HERE/f for f in policy.deps]])
    files.extend(HERE.parent/'diagnose'/f for f in ('surface.py','soft.py','capture.py','adjust.py','ablation/experiment.py'))
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


@contextmanager
def intervention(arm,details):
    policy=policy_for(arm)
    sample=adjust.sampling
    project=surface.project
    load=adjust.inputs
    obs={}

    def soft(grid,K,pose,flow,weight):
        y,x=torch.meshgrid(torch.arange(256,device=grid.device),torch.arange(448,device=grid.device),indexing='ij')
        k=grid.new_tensor(K)
        pix=torch.stack((x,y,torch.ones_like(x)),-1).float()
        ray=torch.einsum('ij,hwj->hwi',grid.new_tensor(pose[-1,:3,:3])@torch.linalg.inv(k),pix)
        rot=ray[...,:2]/ray[...,2:].clamp_min(.01)*k.diagonal()[:2]+k[:2,2]
        motion=pix[...,:2]+grid.new_tensor(flow)*(8./3.)
        ratio=(rot-motion).norm(dim=-1,keepdim=True)
        return sample(grid,K,pose,flow,bounded(weight,ratio,y[...,None]))

    def history(shot,receipt):
        flow=load(shot,receipt)
        details.update(motion=False,looked=False)
        if policy.probe(arm,shot.poses_m):
            path=RUN/'observations'/(shot.driver['key']+'.json')
            obs.update(read(path))
            if not (obs['key']==shot.driver['key'] and obs['ids']==receipt['ids']
                    and obs['rgb_sha256']==digest(shot.history_wide_rgb)
                    and np.array_equal(obs['times'],shot.history_times_s)
                    and obs['code_sha256']==sha(HERE/'observe.py')):
                raise ValueError('unpaired observation or code change')
            details.update(looked=True,observation_sha256=sha(path),lk_seconds=obs['seconds'])
            details['cpu_seconds']+=obs['seconds']
        return flow

    def grid_field(grid,K,pose,flow,car,H):
        a,use=project(grid,K,pose,flow,car,H)
        if not obs:return a,use
        return policy.correct(arm,a,use,grid,K,pose,flow,car,H,obs,details)
    with patch.object(adjust,'inputs',history),patch.object(adjust,'sampling',soft),\
         patch.object(surface,'project',grid_field),surface.apply(arm,details):
        yield


def cases(scope):
    keys=['curve-14','curve-15','curve-16','curve-17','curve-18','curve-19','curve-20','curve-21','curve-22','curve-23']
    rows=replay_cases()
    rows.sort(key=lambda r:keys.index(r['key']) if r['key'] in keys else 100)
    assert len(rows)==47 and rows[0]['key']=='curve-14'
    if scope=='all':return rows
    if scope=='pair':return rows[:2]
    if scope=='probe':return rows[:10]
    return [r for r in rows if r['key'] in scope.split(',')]


@torch.no_grad()
def run(model,arm,scope='pair'):
    module=policy_for(arm)
    source=code_for(module)
    folder=RUN/arm
    folder.mkdir(exist_ok=True)
    slots(model)
    rows=cases(scope)
    if not rows:raise ValueError('empty sample')
    with patch.object(adjust,'apply',intervention):
        for r in rows:
            capture.one(model,r,arm,source,folder)
            result=read(folder/r['key']/'result.json')
            if not result['intervention'].get('motion',False):
                ref=read(PRIOR/'soft'/r['key']/'result.json')
                for field in ('draft_sha256','wan_sha256','rgb_sha256'):
                    assert result[field]==ref[field],(r['key'],field)
    assert code_for(module)==source
    if scope=='all':
        save(folder/'index.json',dict(records={r['key']:sha(folder/r['key']/'result.json') for r in rows},code41=source))
