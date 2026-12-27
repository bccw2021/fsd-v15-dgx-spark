"""One-variable ablation: put the local trained camera module in the official pipeline."""
from unittest.mock import patch
import torch
import numpy as np
from .experiment import A,RUN,read,official
from V3.turn.adapter import bind
dependencies=[]
def infer(ctx,arm,key):
    side={'adapted':'retake','camera':'draft'}[arm]
    with np.load(A/key/'masks.npz') as data:
        masks={n:torch.as_tensor(data[n],device='cuda') for n in data}
    local=ctx.e.dit.control_adapter
    bind(ctx.e.dit,masks)
    with patch.object(local,'process_camera_coordinates',local.base.process_camera_coordinates,create=True), \
         patch.object(ctx.pipe.dit,'control_adapter',local):
        rgb,files,meta=official(ctx,side,key)
    expected=read(RUN/side/key/'result.json')
    for k,val in meta['hashes'].items():
        if k!='out':assert val==expected['hashes'][k],k
    meta.update(stage='official pipeline + frozen V3 camera module',adapter_sha=read(A/key/'result.json')['tuning']['sha256'])
    return rgb,files,meta
