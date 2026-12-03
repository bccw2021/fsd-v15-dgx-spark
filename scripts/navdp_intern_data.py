"""Strict VLN-CE adapter for the cached InternData-N1 camera settings.

Pose conversion follows InternNav's get_trajectory_relative_to_frame (MIT),
not the different VLN-N1 NavDP parquet schema. Units: metres, action steps.
"""
import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

CAMERAS = ('125cm_0deg', '125cm_30deg', '125cm_45deg', '60cm_15deg', '60cm_30deg')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n')
    os.replace(tmp, path)


def scene_split(scenes, seed=17):
    ordered = sorted(scenes, key=lambda s: hashlib.sha256(f'{seed}:{s}'.encode()).hexdigest())
    validation = set(ordered[:max(1, round(len(ordered) * .2))])
    return {s: 'val' if s in validation else 'train' for s in scenes}


def robot_poses(camera_poses, pitch):
    """Camera-centred, level robot axes: x forward, y left, z up.

    Matches InternNav 7a5c624 get_trajectory_relative_to_frame numerically.
    No translation calibration is available: origin remains camera centre.
    """
    robot_to_camera = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.],
                                [0., -1., 0., 0.], [0., 0., 0., 1.]])
    a = np.deg2rad(-pitch)
    rotation = np.eye(4)
    rotation[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return np.asarray(camera_poses, np.float64) @ np.linalg.inv(robot_to_camera @ rotation)


def relative_xyt(poses, start, indices):
    rel = np.linalg.inv(poses[start]) @ poses[indices]
    yaw = np.arctan2(rel[..., 1, 0], rel[..., 0, 0])
    return np.concatenate((rel[..., :2, 3], yaw[..., None]), axis=-1).astype(np.float32)


def action_deltas(target):
    actions = np.diff(np.concatenate((np.zeros_like(target[:1]), target)), axis=0)
    actions[:, 2] = (actions[:, 2] + np.pi) % (2 * np.pi) - np.pi
    actions[:, :2] *= 4.0
    return actions.astype(np.float32)


def letterbox(image, size=224, depth=False):
    w, h = image.size
    ratio = size / max(w, h)
    shape = (round(w * ratio), round(h * ratio))
    image = image.resize(shape, Image.Resampling.NEAREST if depth else Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.uint16 if depth else np.uint8)
    out = np.zeros((size, size) if depth else (size, size, 3), array.dtype)
    left, top = (size-shape[0])//2, (size-shape[1])//2
    out[top:top+shape[1], left:left+shape[0]] = array
    return out


def valid_starts(poses, times, rgb_valid, depth_valid, memory=8, horizon=24):
    n = len(poses)
    good, rejected = [], {}
    for start in range(1, n-horizon):
        lo, hi = max(0, start-memory+1), start+horizon+1
        reason = None
        if not rgb_valid[lo:start+1].all() or not depth_valid[start]:
            reason = 'missing_or_invalid_observation'
        elif not np.allclose(np.diff(times[lo:hi]), 1/30, atol=1e-4, rtol=0):
            reason = 'noncontiguous_recorded_steps'
        elif not np.isfinite(poses[lo:hi]).all():
            reason = 'nonfinite_pose'
        else:
            translations = np.linalg.norm(np.diff(poses[lo:hi, :3, 3], axis=0), axis=1)
            if (translations > .4).any():
                reason = 'pose_jump_over_0.4m'
            else:
                target = relative_xyt(poses, start, np.arange(start+1, hi))
                if np.abs(action_deltas(target)).max() > 1.2:
                    reason = 'action_outside_diffusion_support'
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
        else:
            good.append(start)
    return good, rejected


class InternWindows(Dataset):
    def __init__(self, root, split, memory=8, horizon=24):
        self.root = Path(root)
        self.manifest = json.loads((self.root/'manifest.json').read_text())
        self.records = [r for r in self.manifest['episodes'] if r['split'] == split and r['starts']]
        self.items = [(i, t) for i, r in enumerate(self.records) for t in r['starts']]
        self.memory, self.horizon = memory, horizon
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        row, start = self.items[index]
        record = self.records[row]
        if row not in self.cache:
            folder = self.root / record['path']
            self.cache[row] = (np.load(folder/'rgb_features.npy', mmap_mode='r'),
                               np.load(folder/'poses.npy', mmap_mode='r'))
            if len(self.cache) > 96:
                self.cache.popitem(last=False)
        features, poses = self.cache[row]
        self.cache.move_to_end(row)
        history = np.arange(start-self.memory+1, start+1)
        valid = history >= 0
        rgb = np.zeros((self.memory, *features.shape[1:]), np.float32)
        rgb[valid] = features[history[valid]]
        depth = np.array(Image.open(self.root/record['path']/'depth'/f'{start}.png'), np.float32) / 1000.
        depth[(depth < .1) | (depth > 5)] = 0
        target = relative_xyt(poses, start, np.arange(start+1, start+self.horizon+1))
        previous = relative_xyt(poses, start, np.array([start-1]))[0, :2]
        cv = -previous[None] * np.arange(1, self.horizon+1)[:, None]
        return {'rgb': torch.from_numpy(rgb), 'depth': torch.from_numpy(depth[None]),
                'history_valid': torch.from_numpy(valid), 'target': torch.from_numpy(target),
                'actions': torch.from_numpy(action_deltas(target)),
                'cv': torch.from_numpy(cv.astype(np.float32)),
                'token': f"{record['path']}:{start}", 'scene': record['scene']}
