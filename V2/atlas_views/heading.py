"""Small temporal CAN readout for the driver. No future frame/pose inputs."""
import hashlib
import json
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from .inputs import HEAD_RUN, sha

OFFSETS = (2,4,6,8,10,12,14,16,20,30,40,50,60,70,80)
KNOTS = (4,8,9,10,11,12,13,14)
DEVICES = ('99c94dc769b5d96e','b0c9d2329ad1606b')
CONTRACT = 'comma2k19/can16/yaw-right-deg/v1'


class HeadingHead(nn.Module):
    """Predict mean yaw rates over 15 horizons. Odd symmetry swaps left and right."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(49,48),nn.SiLU(),nn.Linear(48,32),
                                 nn.SiLU(),nn.Linear(32,len(OFFSETS)))
        self.register_buffer('seconds',torch.tensor(OFFSETS,dtype=torch.float32)/20.)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,speed,steering,device_id):
        # Negative wheel angle is right. 60 just scales the product for
        # optimization. The learned correction depends on the full history.
        turn = -steering*speed/60.
        fixed = torch.cat([speed/20.,device_id[:,None]],1)
        signed = torch.cat([torch.asinh(turn/3.),torch.asinh(steering/30.)],1)
        plus = self.net(torch.cat([fixed,signed],1))
        minus = self.net(torch.cat([fixed,-signed],1))
        base = turn[:,-1:]
        rates = base + (1.+base.abs())*(plus-minus)*.5
        # Keep the original camera hold for the short horizon. Long-horizon
        # outputs can vary if the latest observation was a stop.
        hold = (speed[:,-1:] <= .1) & (self.seconds <= .8)
        return torch.where(hold,0.,rates*self.seconds)


@lru_cache(maxsize=1)
def _load():
    root = HEAD_RUN/'training'
    spec = json.loads((root/'selection.json').read_text())
    path = root/'best.pt'
    digest = sha(path)
    if digest != spec['checkpoint_sha256'] or sha(HEAD_RUN/'observed_can.json')!=spec['observations_sha256']:
        raise ValueError('朝向检查点或历史车载记录校验失败。')
    checkpoint = torch.load(path,map_location='cpu',weights_only=True)
    if (checkpoint['contract']!=CONTRACT or tuple(checkpoint['offsets'])!=OFFSETS or
            tuple(checkpoint['devices'])!=DEVICES or checkpoint['epoch']!=spec['epoch']):
        raise ValueError('朝向头的时间或设备配置不匹配。')
    with torch.random.fork_rng(devices=[]):
        model = HeadingHead()
    model.load_state_dict(checkpoint['model'],strict=True)
    model.eval().requires_grad_(False)
    return model,digest,json.loads((HEAD_RUN/'observed_can.json').read_text())


def inputs_for(pred,obs,record):
    """Verify the exact observations, including sample times, before either readout."""
    if (not record or record['clip_sha256']!=pred['source_sha256'] or record['key']!=pred['key']
            or record['device'] not in DEVICES or pred['history_ids']!=record['ids']
            or pred['cutoff_frame']!=record['ids'][-1]):
        raise ValueError('朝向输入和首选轨迹的历史窗口不一致。')
    ts,st,v,a = [np.asarray(record[k],float) for k in ('t','steer_time','speed_mps','steer_deg')]
    if (any(q.shape!=(16,) or not np.isfinite(q).all() for q in (ts,st,v,a))
            or not np.array_equal(obs['ids'],record['ids']) or not np.array_equal(obs['times'],ts)
            or not np.array_equal(obs['speeds'],v) or not np.array_equal(v[3::4],pred['history_speed_mps'])
            or not np.array_equal(ts[3::4],pred['history_timestamp_s'])
            or (np.diff(ts)<=0).any() or (np.diff(st)<0).any() or (st>ts).any()
            or (ts-st>.1).any() or (abs(a)>=900).any() or v.min()<0 or v.max()>70):
        raise ValueError('朝向头需要时间对齐的 16 组历史车速和方向盘转角。')
    return tuple(torch.tensor([z],dtype=torch.float32) for z in
                 (v.tolist(),a.tolist(),DEVICES.index(record['device'])))


@torch.inference_mode()
def predict_heading(pred,obs):
    model,checksum,inputs = _load()
    r = inputs.get(pred['key'])
    tensors = inputs_for(pred,obs,r)
    yaw = model(*tensors)[0].tolist()
    if not np.isfinite(yaw).all():
        raise ValueError('朝向预测存在无效数值。')
    return dict(source='截止前 16 组车速、方向盘转角和记录设备类别',contract=CONTRACT,
                checkpoint_sha256=checksum,device=r['device'],steering_timestamp_s=r['steer_time'],
                steering_angle_deg=r['steer_deg'],right_positive=True,
                input_sha256=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest(),
                times_s=[k/20. for k in OFFSETS[:8]],yaw_right_deg=yaw[:8],
                trajectory_times_s=[OFFSETS[k]/20. for k in KNOTS],
                trajectory_yaw_right_deg=[yaw[k] for k in KNOTS])


def camera_with_heading(poses,camera,heading):
    if heading['times_s']!=camera['times_s'][1:] or heading['trajectory_times_s']!=camera['raw_times_s']:
        raise ValueError('机位和朝向时刻未对齐。')
    angles = [0.]+heading['yaw_right_deg']
    if len(angles)!=9 or not np.isfinite(angles).all() or (camera['stationary_hold'] and any(angles)):
        raise ValueError('朝向预测不符合机位约束。')
    out = poses.copy()
    yaw = np.deg2rad(angles)
    R = out[:,:3,:3]
    R[:,0,0] = R[:,2,2] = np.cos(yaw)
    R[:,0,2] = np.sin(yaw)
    R[:,2,0] = -np.sin(yaw)
    R[R==0] = 0.
    meta = dict(camera,heading_mode='driver_head',yaw_right_deg=angles,
                heading_method='轻量朝向头逐时刻预测转角。右转为正。停车时保持截止朝向。')
    meta.pop('heading_held_by_interval')
    return out,meta
