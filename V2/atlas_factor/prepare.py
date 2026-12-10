"""Re-decode only the observed history. The uncropped cutoff stays on the scoring side."""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'runs'
OUT = RUNS / 'v2-atlas-factor-20261209'
sys.path[:0] = [str(ROOT/'.deps/miniworld-cv'), str(ROOT/'.venvs/depth/lib/python3.12/site-packages')]
import av
import cv2

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
NATIVE = np.array([[910., 0., 582.], [0., 910., 437.], [0., 0., 1.]])
FOCAL = 224 / np.tan(np.deg2rad(19))
K = np.array([[FOCAL, 0., 223.5], [0., FOCAL, 127.5], [0., 0., 1.]])
SOURCES = [
    ('v2-pan-wan-local-20261209', ('n00', 'n03', 'n06', 'n09', 'n12', 'n15')),
    ('v2-pan-lamp-yaw-20261209/fresh', ('f0', 'f1')),
    ('v2-pan-shape-20261209', ('p110', 'p244')),
    ('v2-pan-contrast-20261209', ('tr2', 'ts1')),
]
RENAMED = {'tr2': 'day', 'ts1': 'night'}
SENSORS = ('global_pose/frame_times', 'processed_log/CAN/speed/t', 'processed_log/CAN/speed/value')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify(data, msg):
    if not data:
        raise ValueError(msg)


def same(x, y, label):
    verify(x.dtype == y.dtype and np.array_equal(x, y), label)


def decode(video, ids):
    # Timestamps are from the original exposure record. HEVC supplies image order.
    frames = {}
    wanted = set(ids)
    with av.open(str(video), format='hevc') as stream:
        stream.streams.video[0].thread_count = 2
        for i, frame in enumerate(stream.decode(video=0)):
            if i in wanted:
                verify((frame.width, frame.height) == (1164, 874), 'source resolution')
                frames[i] = frame.to_ndarray(format='rgb24')
            if i == ids[-1]:
                break
    verify(set(frames) == wanted, 'incomplete history')
    return frames


def sources():
    info = read(RUNS / SOURCES[0][0] / 'dataset/check.json')
    raw = Path(info['raw_root'])
    verify(raw.name == 'raw_data' and raw.parent.name == info['snapshot'], 'snapshot path')
    shape = read(RUNS / 'v2-pan-shape-20261209/raw_audit.json')
    old = read(RUNS / 'v2-pan-training-plan-20261209/audit.json')['sources_sha256']
    records = []
    for name, keys in SOURCES:
        source = RUNS / name / 'dataset'
        index = source / 'index.json'
        rows = {r['key']:r for r in read(index)}
        if name.startswith(('v2-pan-wan-', 'v2-pan-lamp-')):
            refs = read(source/'check.json')['files']
        for key in keys:
            r = rows[key]
            folder = r['folder']
            verify(Path(folder).parts[1] == r['route'] and r['route'].split('|')[1][:10] == r['day'], key)
            if key in RENAMED:
                sensors = {s:old[f'raw_data/{folder}/{s}'] for s in SENSORS}
            elif key.startswith('p'):
                table = next(c['hashes'] for c in shape['clips'] if c['folder'] == folder)
                sensors = {s:table[s] for s in SENSORS}
            else:
                sensors = {s:refs[folder][s]['sha256'] for s in SENSORS}
            records.append((raw, source, r, sensors))
    for k in ('route', 'day', 'video_sha256', 'history_sha256'):
        verify(len({row[k] for _, _, row, _ in records}) == len(records) == 12, k)
    return info, records


def one(args, check):
    raw, source, r, sensors = args
    original = r['key']
    key = RENAMED.get(original, original)
    folder = raw/r['folder']
    video = folder/'video.hevc'
    prior = source/(original+'.npz')
    verify(sha(video) == r['video_sha256'] and sha(prior) == r['sha256'], key+' source hash')
    for name, expected in sensors.items():
        verify(sha(folder/name) == expected, key+' sensor hash '+name)
    # Compare history-only entries. Do not deserialize any future labels or poses.
    with np.load(prior, allow_pickle=False) as z:
        obs = dict(rgb=z['history'], times=z['history_time_s'], speeds=z['history_speed_mps'],
                   K=z['K'], ids=z['history_ids'])
        can_times = z['history_speed_time_s']
    anchor = r['anchor']
    ids = np.array([j-i for j in range(anchor-30, anchor+1, 10) for i in (6, 4, 2, 0)])
    same(obs['ids'], ids, key+' history order')
    same(obs['K'], K, key+' K')
    verify(ids[0] >= 0 and obs['rgb'].shape == (16,256,448,3), 'input dimensions')
    verify(hashlib.sha256(obs['rgb'].tobytes()).hexdigest() == r['history_sha256'], 'history hash')
    t, tc, vc = [np.load(folder/f, allow_pickle=False, mmap_mode='r').ravel() for f in SENSORS]
    times = t[ids].astype(np.float64)
    gaps = np.diff(t[ids[0]:anchor+1])
    verify(np.all((gaps >= .025) & (gaps <= .075)), 'video time gap')
    chosen = np.searchsorted(tc, times, side='right') - 1
    verify(chosen.min() >= 0 and np.all(np.diff(tc[:chosen[-1]+1]) >= 0), 'CAN order')
    same(obs['times'], times, key+' exposure times')
    same(can_times, tc[chosen].astype(np.float64), key+' CAN timestamps')
    same(obs['speeds'], vc[chosen].astype(np.float64), key+' CAN speeds')
    delay = times - can_times
    verify(np.all((delay >= 0) & (delay <= .1)) and np.all(obs['speeds'] >= 0), 'causality')
    frames = decode(video, ids)
    matrix = NATIVE @ np.linalg.inv(K)
    images = np.stack([cv2.warpPerspective(frames[i], matrix, (448,256),
                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) for i in ids])
    same(images, obs['rgb'], key+' 16 real history projections')
    if original in RENAMED:
        with np.load(RUNS/'v2-atlas-views-20261209/inputs'/(key+'.npz'), allow_pickle=False) as z:
            for k, v in obs.items():
                same(v, z[k], key+' previous benchmark '+k)
    out = OUT/'inputs'/(key+'.npz')
    wide = OUT/'wide'/(key+'.png')
    if not check and not out.exists():
        tmp = out.with_suffix('.tmp.npz')
        np.savez(tmp, **obs)
        tmp.replace(out)
    if not check and not wide.exists():
        tmp = wide.with_suffix('.tmp.png')
        Image.fromarray(frames[anchor]).save(tmp)
        tmp.replace(wide)
    with np.load(out, allow_pickle=False) as z:
        verify(list(z.files) == list(obs), 'unexpected input fields')
        for k, v in obs.items():
            same(z[k], v, key+' output '+k)
    with Image.open(wide) as pic:
        verify(pic.mode == 'RGB', 'wrong colour mode')
        same(np.asarray(pic), frames[anchor], key+' PNG roundtrip')
    print(key, r['day'], anchor, '16/16 RGB projections equal, MAX lag ms', round(1000*delay.max(), 4), flush=True)
    return dict(key=key, source_key=original, day=r['day'], route=r['route'], folder=r['folder'],
                anchor=anchor, original_split=r['split'], parent_partition=r.get('parent_partition'),
                driver_partition=r.get('driver_partition'), source=str(prior.relative_to(ROOT)),
                source_sha256=r['sha256'], index_sha256=sha(source/'index.json'), sensors=sensors,
                video_sha256=r['video_sha256'], history_sha256=r['history_sha256'],
                input_sha256=sha(out), wide_sha256=sha(wide), ids=ids.tolist(),
                max_lag_ms=1000*delay.max().item(), min_lag_ms=1000*delay.min().item(),
                frames_checked=16, max_rgb_diff=0, wide_rgb_sha256=hashlib.sha256(frames[anchor].tobytes()).hexdigest())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--check', action='store_true')
    check = p.parse_args().check
    info, records = sources()
    if not check:
        for name in ('inputs', 'wide'):
            (OUT/name).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(lambda rec: one(rec, check), records))
    obj = dict(dataset='comma2k19', snapshot=info['snapshot'], raw_root=info['raw_root'],
               source_camera='single front, nominal intrinsics, RGB24',
               projection='OpenCV warpPerspective with INTER_LINEAR and WARP_INVERSE_MAP. K_native @ inv(K).',
               native_K=NATIVE.tolist(), K=K.tolist(), width=1164, height=874,
               input_fields=['rgb', 'times', 'speeds', 'K', 'ids'], wide_usage='cutoff-time supervision and scoring only',
               days=12, routes=12, windows=12, history_frames=192, max_rgb_diff=0,
               code=sha(Path(__file__)), av=av.__version__, cv2=cv2.__version__, numpy=np.__version__, rows=rows)
    target = OUT/'inputs/manifest.json'
    if not check and not target.exists():
        tmp = target.with_suffix('.tmp')
        tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
        tmp.replace(target)
    verify(read(target) == obj, 'manifest changed')


if __name__ == '__main__':
    main()
