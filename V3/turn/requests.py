"""Frozen joint head, historical CAN only. No future pose arrays, image labels or replay scoring."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from V2.atlas_views import joint
from V3.common import ROOT, RUN, read, save, sha

BASE = ROOT / "runs/v2-camera-wide-20261213/wide"
HEAD = ROOT / "runs/v2-heading-20261213"
OUT = ROOT / "runs/v3-turn-20261213/requests.json"
HISTORY = np.array([i+j for i in (-30, -20, -10, 0) for j in (-6, -4, -2, 0)])


def verified(path: Path, expected: str) -> str:
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"hash mismatch: {path}")
    return actual


def load_sensor(folder, name, hashes, provenance):
    provenance[name] = verified(folder / name, hashes[name])
    a = np.load(folder / name, allow_pickle=False).astype(np.float64).ravel()
    assert a.size > 0
    return a


def observed(folder, field, exposures, hashes, provenance):
    def load(name):
        return load_sensor(folder, f'processed_log/CAN/{field}/{name}', hashes, provenance)
    t, values = load("t"), load("value")
    assert t.shape == values.shape and np.isfinite(t).all() and (np.diff(t) >= 0).all()
    ix = t.searchsorted(exposures, side="right") - 1
    assert (ix >= 0).all() and np.isfinite(values[ix]).all()
    age = exposures - t[ix]
    assert (age >= 0).all() and (age <= .1).all()
    return values[ix], t[ix]


def camera(xy, degrees):
    """x forward, y left in metres. OpenCV camera x right, y down, z forward."""
    assert xy.shape == (8, 2) and degrees.shape == (8,)
    a = np.deg2rad(degrees.astype(np.float64))
    poses = np.tile(np.eye(4), (9, 1, 1))
    poses[1:, 0, 0] = poses[1:, 2, 2] = np.cos(a)
    poses[1:, 0, 2], poses[1:, 2, 0] = np.sin(a), -np.sin(a)
    poses[1:, 0, 3], poses[1:, 2, 3] = -xy[:, 1], xy[:, 0]
    assert np.isfinite(poses).all()
    np.testing.assert_allclose(np.linalg.det(poses), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.degrees(np.arctan2(poses[1:,0,2], poses[1:,2,2])),
                               degrees, atol=1e-8, rtol=0)
    return poses


@torch.inference_mode()
def extract():
    # Archived heading head checks its own model and CAN manifest in _load.
    model, weights, _ = joint._load()
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert tuple(joint.OFFSETS[:8]) == tuple(range(2, 17, 2))
    config = read(joint.JOINT_RUN / 'config.json')['provenance']
    snapshot = read(BASE / 'geometry.json')['raw_snapshot']
    raw = Path.home() / '.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots' / snapshot / 'raw_data'
    sources = {}
    for path in (HEAD/'segments.json', ROOT/'V2/atlas_views/heading.py', ROOT/'V2/atlas_views/joint.py'):
        k = str(path.relative_to(ROOT))
        sources[k] = verified(path, config[k])
    k = str((BASE / 'index.json').relative_to(ROOT))
    sources[k] = verified(BASE / 'index.json', read(RUN/'causal/config.json')['files'][k])
    sources['V3/turn/requests.py'] = sha(Path(__file__))
    segments = {r["folder"]: r for r in read(HEAD/'segments.json')}
    rows = read(BASE / 'index.json')
    groups = {name: [r for r in rows if r['split'] == name] for name in ('train','dev','replay','heldout')}
    assert [len(g) for g in groups.values()] == [64,16,47,12]
    for a,b in combinations(groups.values(), 2):
        for field in ('route','day','video_sha256'):
            assert {r[field] for r in a}.isdisjoint(r[field] for r in b)
    output = {}
    for row in groups['train'] + groups['dev']:
        key, folder = row['key'], raw / row['folder']
        segment = segments[row['folder']]
        hashes, evidence = segment['hashes'], {}
        assert key not in output and segment['role'] == row['split']
        assert row['route'] == segment['route'] and row['day'] == segment['day']
        assert hashes['global_pose/frame_times'] == row['timestamps_sha256']
        ids = row['anchor'] + HISTORY
        frame_times = load_sensor(folder, 'global_pose/frame_times', hashes, evidence)
        assert ids.min() >= 0 and ids.max() < frame_times.size
        times = frame_times[ids]
        assert np.isfinite(times).all() and (np.abs(np.diff(times) - .05*np.diff(ids)) < .035).all()
        assert np.array_equal(ids[-4:], row['ids']) and np.array_equal(times[-4:], row['times'])
        wide = BASE/(key+'.npz')
        verified(wide, row['sha256'])
        with np.load(wide, allow_pickle=False) as z:
            assert np.array_equal(z['ids'],ids[-4:]) and np.array_equal(z['times'],times[-4:])
        v, vt = observed(folder, 'speed', times, hashes, evidence)
        s, st = observed(folder, 'steering_angle', times, hashes, evidence)
        assert v.min() >= 0 and v.max() <= 70 and np.abs(s).max() < 900
        device = row['route'].split('|')[0]
        mount = joint.mount_id(device, row['day'])
        xy, yaw, _ = model(torch.tensor(v[None], dtype=torch.float32),
                           torch.tensor(s[None], dtype=torch.float32),
                           torch.tensor([joint.DEVICES.index(device)], dtype=torch.float32),
                           torch.tensor([mount], dtype=torch.long), base=None)
        poses = camera(xy[0,:8].numpy(), yaw[0,:8].numpy())
        output[key] = dict(key=key, split=row['split'], route=row['route'], folder=row['folder'],
                           day=row['day'], anchor=row['anchor'], wide_sha256=row['sha256'],
                           video_sha256=row['video_sha256'], ids=ids.tolist(), times_s=times.tolist(),
                           speed_mps=v.tolist(), speed_time_s=vt.tolist(), steer_deg=s.tolist(),
                           steer_time_s=st.tolist(), device=device, mount=mount, snapshot=snapshot,
                           inputs_sha256=evidence, sources_sha256=sources, checkpoint_sha256=weights,
                           base=None, joint_contract=joint.CONTRACT, yaw_right_deg=yaw[0,:8].tolist(),
                           xy_m=xy[0,:8].tolist(), poses_m=poses.tolist())
    return output


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = extract()
    if args.check or OUT.exists():
        assert read(OUT) == result, 'Archive changed'
    else:
        save(OUT, result)
    age = max(max(np.array(r['times_s']) - r[name])
              for r in result.values() for name in ('speed_time_s', 'steer_time_s'))
    print(Counter(r['split'] for r in result.values()), 'max CAN age (ms)', age*1000, 'sha256', sha(OUT))


if __name__ == '__main__':
    main()
