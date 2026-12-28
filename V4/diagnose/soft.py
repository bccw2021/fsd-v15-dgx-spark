"""Bound local motion jumps near car-box edges. A dedicated worker uses the original pinned image."""
from pathlib import Path
from unittest.mock import patch
import platform
import numpy as np
import torch
from . import surface
from .worker import RUN, gate, Model, stamp, save, sha

# The two paths agree closely for distant, low-relative-speed traffic.
# A close car can move off its cutoff box within the horizon. Do not let
# its rectangular mask cut the vehicle in two.
def bounded(weight, ratio, y):
    a = ((ratio-32.)/36.).clamp(0,1)
    b = ((y-22.)/52.).clamp(0,1)
    return (.5+(weight-.5)*(1-a.square()*(3-2*a)))*(b.square()*(3-2*b))


def main():
    t=stamp()
    model=Model()
    model.gate=gate.restore('cuda')
    sources={file:sha(Path(__file__).parent/file) for file in (
        'worker.py','run.sh','soft.py','soft.sh','ablation/experiment.py','history_flow.py','road_fit.py','surface.py')}
    save(RUN/'soft-init.json',dict(device=torch.cuda.get_device_name(),python=platform.python_version(),
         torch=str(torch.__version__),cuda=torch.version.cuda,renderer=model.ctx.engine.identity,
         init_seconds=stamp()-t,sources=sources))
    print('ready',stamp()-t,flush=True)
    original=surface.adjust.sampling
    def sample(grid,K,pose,flow,weight):
        y,x=torch.meshgrid(torch.arange(256,device=grid.device),torch.arange(448,device=grid.device),indexing='ij')
        k=grid.new_tensor(K)
        pix=torch.stack((x,y,torch.ones_like(x)),-1).float()
        ray=torch.einsum('ij,hwj->hwi',grid.new_tensor(pose[-1,:3,:3])@torch.linalg.inv(k),pix)
        rot=ray[...,:2]/ray[...,2:].clamp_min(.01)*k.diagonal()[:2]+k[:2,2]
        motion=pix[...,:2]+grid.new_tensor(flow)*(8./3.)
        ratio=(rot-motion).norm(dim=-1,keepdim=True)
        return original(grid,K,pose,flow,bounded(weight,ratio,y[...,None]))
    old=surface.capture.files
    def files(name):
        return {**old(name),**sources}
    with patch.object(surface.adjust,'sampling',sample), patch.object(surface.capture,'files',files),\
            patch.object(surface.adjust,'apply',surface.apply):
        surface.capture.run(model,'soft','all')


if __name__=='__main__':
    main()
