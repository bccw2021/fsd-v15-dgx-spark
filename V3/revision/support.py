"""Audit the exact source-side padding path, separately from the main timing loop."""
import argparse
import json
import numpy as np
import torch
from torch.nn.functional import grid_sample
from PIL import Image

from V3 import bridge
from V3.drive import Drive,replay_cases
from V3.common import digest,read,save
from .memory import retrieve
from .paths import RUN

@torch.no_grad()
def main():
    # Only observed data, regenerated to check actual sampling coordinates.
    driver=Drive()
    measurements=[]
    for row in replay_cases():
        key=row['key']
        if not key.startswith('curve-'):continue
        shot=driver.predict(row['source'],seed=17)
        feat,depth,wide,history=retrieve(shot)
        trace=read(RUN/'memory'/key/'result.json')['trace']
        info=trace['shared']
        assert digest(feat)==info['feature_used'] and digest(depth)==info['depth_sha256']
        assert shot.poses_m.tolist()==trace['target_c2w_m']
        assert digest(shot.feature)==info['shared_sha256']
        grid,confidence,central=bridge.observation_grid(depth,shot.K,shot.poses_m)
        assert abs(float(central.float().mean())-info['usable_fraction'])<1e-6
        sampling=grid*grid.new_tensor([448/832,1.])
        # grid_sample with align_corners=False and padding_mode=border.
        origin=(sampling+1)*grid.new_tensor([416.,128.])-.5
        horizontal=(origin[...,0]<0)|(origin[...,0]>831)
        vertical=(origin[...,1]<0)|(origin[...,1]>255)
        border=horizontal|vertical
        sensor=torch.as_tensor(wide,device=grid.device).permute(2,0,1).float()/127.5-1
        src=grid_sample(sensor[None].expand(8,-1,-1,-1),sampling,padding_mode='border',align_corners=False)
        src=((src.permute(0,2,3,1)+1)*127.5).round().byte().cpu().numpy()
        mask=border.cpu().numpy()
        folder=RUN/'padding'/key
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'footprint.npz',border=mask,central=central.cpu().numpy())
        Image.fromarray(src[-1]).save(folder/'condition.png')
        Image.fromarray(np.where(mask[-1],255,0).astype(np.uint8)).save(folder/'outside.png')
        report=dict(key=key,route=row['route'],depth_sha256=digest(depth),feature_sha256=digest(feat),
                    request_deg=shot.driver['camera']['yaw_right_deg'][1:],
                    horizontal=horizontal.float().mean((1,2)).tolist(),vertical=vertical.float().mean((1,2)).tolist(),
                    any_border=border.float().mean((1,2)).tolist(),central=central.float().mean((1,2)).tolist())
        print(key,round(report['request_deg'][-1],2),round(report['any_border'][-1]*100,2),'%',flush=True)
        measurements.append(report)
    assert len(measurements)==24
    save(RUN/'padding.json',measurements)
if __name__=='__main__':main()
