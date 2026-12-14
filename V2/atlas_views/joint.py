"""Causal joint distance + yaw head. Pose labels are never opened at inference."""
from functools import lru_cache
import hashlib
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .driver_camera import driver_poses, STOP_MPS
from .heading import HeadingHead, DEVICES, OFFSETS, KNOTS, inputs_for, camera_with_heading
from .inputs import HEAD_RUN, data_dir, sha

JOINT_RUN = HEAD_RUN.parent/'v2-joint-20261213'/'driver'
CONTRACT = 'comma2k19/can16/joint-v1'


def mount_id(device, day):
    """Training-date calibration groups. No target drive pose measurements."""
    if device not in DEVICES or not isinstance(day, str) or len(day) != 10:
        raise ValueError('未知的相机标定组。')
    return int(day >= '2018-06-27') if device == DEVICES[0] else 2


class JointHead(nn.Module):
    """Distances and right-positive yaw produce camera x-forward, y-left."""
    def __init__(self):
        super().__init__()
        self.heading = HeadingHead()
        self.speed_net = nn.Sequential(nn.Linear(49,64),nn.SiLU(),nn.Linear(64,48),
                                       nn.SiLU(),nn.Linear(48,len(OFFSETS)))
        nn.init.zeros_(self.speed_net[-1].weight)
        nn.init.zeros_(self.speed_net[-1].bias)
        self.direction_deg = nn.Parameter(torch.tensor([.5,2.,.9]))
        self.lever_m = nn.Parameter(torch.tensor([1.5,1.5]))
        self.scale_pct = nn.Parameter(torch.tensor([-1.,.8]))
        sec = self.heading.seconds.clone()
        self.register_buffer('interval', torch.diff(F.pad(sec,(1,0))))
        self.register_buffer('mid',sec-self.interval/2)
        self.register_buffer('base_weight',.07+.55*(sec/4.)**1.4)
        self.register_buffer('segment',torch.ceil(sec*2).long()-1)

    def integrate(self, yaw, speed, device_id, mount):
        # Midpoint quadrature for the path of a reference point. Include
        # camera motion from turning about that point rather than the lens.
        theta = torch.deg2rad(yaw)
        prev = F.pad(theta[:,:-1],(1,0))
        bias = torch.deg2rad(self.direction_deg[mount.long()])[:,None]
        angle = (theta+prev)*.5+bias
        dist = speed*self.interval
        arm = self.lever_m[device_id.long()][:,None]
        x = (dist*angle.cos()).cumsum(1) + arm*((theta+bias).cos()-bias.cos())
        y = -(dist*angle.sin()).cumsum(1) - arm*((theta+bias).sin()-bias.sin())
        return torch.stack([x,y],-1)

    def forward(self, v, steering, device_id, mount, base=None):
        """Training passes no visual candidates. Inference passes one path per row."""
        yaw = self.heading(v,steering,device_id)
        last = v[:,-1:]
        features = torch.cat([v/20.,(v-last),torch.asinh(steering.abs()/30.),device_id[:,None]],1)
        residual = self.speed_net(features)
        rate = ((last-v[:,-5:-4])/.5).clamp(-5.,4.)
        scale = 1.+.01*self.scale_pct[device_id.long()][:,None]
        # Bounded speed correction from history. The network can cancel the
        # initial short acceleration prior when a speed observation jitters.
        speed = last*scale + rate*self.mid.clamp(max=1.) + (1.+self.mid*4.)*torch.tanh(residual)
        speed = speed.clamp(0.,68.)
        if base is not None:
            base_speed = 2.*torch.linalg.vector_norm(torch.diff(F.pad(base,(0,0,1,0)),dim=1),dim=-1)
            speed = torch.lerp(speed,base_speed[:,self.segment].clamp_max(68.),self.base_weight)
        hold = (last<=STOP_MPS) & (self.heading.seconds<=1.)
        speed = torch.where(hold,0.,speed)
        # The camera is held to +0.8 s. Preserve the shared long-horizon
        # +0.5 s point. +1 s yaw can already reflect an expected start.
        xy = self.integrate(yaw,speed,device_id,mount)
        return xy, yaw, speed


def read(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=1)
def _load():
    spec = read(JOINT_RUN/'selection.json')
    path = JOINT_RUN/'best.pt'
    identity = sha(path)
    if (identity!=spec['checkpoint_sha256'] or
            sha(HEAD_RUN/'observed_can.json')!=spec['observations_sha256']):
        raise ValueError('联合模型权重或历史车载记录校验失败。')
    state = torch.load(path,map_location='cpu',weights_only=True)
    if (state['contract']!=CONTRACT or state['epoch']!=spec['epoch']
            or tuple(state['offsets'])!=OFFSETS or tuple(state['devices'])!=DEVICES):
        raise ValueError('联合模型时刻、轮次或设备不一致。')
    with torch.random.fork_rng(devices=[]):
        model = JointHead()
    model.load_state_dict(state['model'],strict=True)
    model.eval().requires_grad_(False)
    return model,identity,read(HEAD_RUN/'observed_can.json')


@torch.inference_mode()
def joint_prediction(pred,full):
    """Refine all three paths without changing RoadNavDP's selection."""
    driver_poses(pred)  # Validate the unchanged original candidates and scores.
    if 'joint' in pred:
        raise ValueError('已计算联合轨迹。')
    model,checksum,records = _load()
    key = pred['key']
    record = records.get(key)
    v,s,d = inputs_for(pred,full,record)
    rows = [r for r in read(data_dir(key)/'index.json') if r['key']==key]
    if (len(rows)!=1 or rows[0]['sha256']!=pred['source_sha256'] or
            rows[0]['route'].split('|')[0]!=record['device'] or
            rows[0]['route'].split('|')[1][:10]!=rows[0]['day']):
        raise ValueError('相机标定来源记录不匹配。')
    group = mount_id(record['device'],rows[0]['day'])
    base = torch.tensor(pred['trajectories'],dtype=torch.float32)
    xy,yaw,speed = model(v.expand(3,-1),s.expand(3,-1),d.expand(3),torch.full((3,),group),base)
    if not all(torch.isfinite(x).all() for x in (xy,yaw,speed)):
        raise ValueError('联合模型预测中出现无效值。')
    selected = pred['selected']
    all_yaw = yaw[selected].tolist()
    shared_hash = hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
    heading = dict(source='历史车速、方向盘角和设备类别，位置与朝向联合训练',contract=CONTRACT,
                   checkpoint_sha256=checksum,device=record['device'],input_sha256=shared_hash,
                   steering_timestamp_s=record['steer_time'],steering_angle_deg=record['steer_deg'],
                   right_positive=True,times_s=[k/20. for k in OFFSETS[:8]],yaw_right_deg=all_yaw[:8],
                   trajectory_times_s=[OFFSETS[k]/20. for k in KNOTS],
                   trajectory_yaw_right_deg=[all_yaw[k] for k in KNOTS])
    xy_camera = [[0.,0.]]+xy[selected,:8].tolist()
    joint = dict(base_trajectories=pred['trajectories'],base_scores=pred['scores'],
                 base_selected=selected,checkpoint_sha256=checksum,input_sha256=shared_hash,
                 contract=CONTRACT,mount_id=group,recording_day=rows[0]['day'],
                 mount_right_deg=float(model.direction_deg[group]),lever_m=float(model.lever_m[d.long()][0]),
                 base_distance_weight=model.base_weight.tolist(),interval_speed_mps=speed.tolist(),
                 times_s=[k/20. for k in OFFSETS],raw_xy_m=xy_camera)
    result = dict(pred,trajectories=xy[:,KNOTS,:].tolist(),heading=heading,joint=joint)
    poses,cam = driver_poses(result)
    poses,cam = camera_with_heading(poses,cam,heading)
    if cam['stationary_hold'] and np.any(xy_camera):
        raise ValueError('停车机位发生漂移。')
    cam.update(xy_m=xy_camera,heading_mode='driver_joint',
               position_method='联合头与视觉候选融合每段路程，沿预测朝向积分并补偿相机偏置。',
               heading_method='车速和转向历史联合估算朝向及路程。右转为正。')
    poses[:,0,3] = -np.asarray(xy_camera)[:,1]*cam['units_per_metre']
    poses[:,2,3] = np.asarray(xy_camera)[:,0]*cam['units_per_metre']
    poses[poses==0] = 0.
    result.update(camera=cam)
    return result,poses
