"""Offline selection of the last available CAN measurement. No pose or image labels."""
from pathlib import Path
import numpy as np
from .common import ROOT, RUN, read, save, sha


def last(t, v, cutoff):
    if t.shape != v.shape or t.ndim != 1 or not np.isfinite(t).all() or (np.diff(t)<0).any():
        raise ValueError('invalid speed times')
    i = int(np.searchsorted(t, cutoff, side='right'))-1
    if i<0 or not 0 <= cutoff-t[i] <= .1 or not 0 <= v[i] <= 70:
        raise ValueError('missing or stale speed')
    return dict(index=i, speed_mps=float(v[i]), time=float(t[i]), cutoff=float(cutoff))


def main():
    snapshot = read(ROOT/'runs/v2-pan-contrast-20261209/dataset/check.json')['snapshot']
    cache = Path.home()/'.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots'/snapshot/'raw_data'
    base = ROOT/'runs/v2-camera-landmarks-20261213/shots'
    selected = {}
    for spec in read(base/'index.json'):
        folder = cache/spec['folder']
        fields = ['processed_log/CAN/speed/t','processed_log/CAN/speed/value','global_pose/frame_times']
        hashes = {f:sha(folder/f) for f in fields}
        if not all(hashes[f] == spec['hashes'][f] for f in fields):
            raise ValueError(spec['key'])
        times, values, frames = [np.load(folder/f,allow_pickle=False).ravel() for f in fields]
        speed = last(times, values, frames[spec['anchor']])
        selected[spec['key']] = dict(speed, hashes=hashes, folder=spec['folder'], snapshot=snapshot)
    save(RUN/'can.json', selected)
    print(len(selected),'causal samples, maximum age (s)', max(p['cutoff']-p['time'] for p in selected.values()))


if __name__=='__main__':
    main()
