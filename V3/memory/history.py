"""Causal, sparse history from the original comma2k19 front camera. CPU only."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from V3.turn.vertical import ROOT, WIDE, INNER, K, cv2, av, read, sha, calibration, digest

RUN = ROOT/'runs/v3-memory-20261213'
OUT = RUN/'history'
SEGMENTS = ROOT/'runs/v2-heading-20261213/segments.json'
OFFSETS = list(range(-60, 0, 10))
CLOCK, CAN_TIME, CAN_VALUE = ('global_pose/frame_times', 'processed_log/CAN/speed/t',
                              'processed_log/CAN/speed/value')


def samples(anchor, clock, stamp, speed):
    """Return sparse history. Never wrap a negative frame or CAN index."""
    assert anchor >= 6 and anchor < len(clock)
    assert speed.shape == stamp.shape and np.isfinite(stamp).all() and (np.diff(stamp) >= 0).all()
    ids, positions, skipped = [], [], {}
    for offset in OFFSETS:
        i = anchor + offset
        if i < 0:
            skipped[str(offset)] = 'before_segment'
            continue
        if not (np.abs(np.diff(clock[i:anchor+1]) - .05) < .025).all():
            skipped[str(offset)] = 'exposure_gap'
            continue
        j = stamp.searchsorted(clock[i], side='right')-1
        if j < 0 or not (0 <= clock[i]-stamp[j] <= .1) or not (0 <= speed[j] <= 70):
            skipped[str(offset)] = 'no_valid_past_speed'
            continue
        ids.append(i)
        positions.append(j)
    ix, jx = np.array(ids, np.int64), np.array(positions, np.int64)
    assert (stamp[jx] <= clock[ix]).all() and (clock[ix] < clock[anchor-6]).all()
    return dict(ids=ix, times=clock[ix], speed=speed[jx], speed_time_s=stamp[jx]), skipped


def packet(row, split, sparse, skipped, frames, hashes, clock, check):
    key, a = row['key'], row['anchor']
    path = OUT/(key+'.npz')
    vertical = frames[a]
    ids = sparse['ids']
    rgb = np.array([frames[i][INNER] for i in ids], dtype=np.uint8).reshape(len(ids), 256, 832, 3)
    near = np.arange(a-6, a+1, 2)
    assert (np.abs(np.diff(clock[a-6:a+1])-.05) < .025).all()
    assert np.array_equal(clock[near], row['times']) and np.array_equal(near, row['ids'])
    original = (WIDE if split == 'replay' else RUN/'data')/(key+'.npz')
    if 'sha256' in row:
        assert sha(original) == row['sha256']
        with np.load(original, allow_pickle=False) as old:
            assert np.array_equal(old['K'], K)
            assert np.array_equal(old['ids'], near) and np.array_equal(old['times'], clock[near])
            wide = old['rgb' if split == 'replay' else 'wide']
            np.testing.assert_array_equal(wide, np.stack([frames[i][INNER] for i in near]))
    else:
        assert split == 'train' and not check
    if split == 'replay':
        old_vertical = ROOT/'runs/v3-turn-20261213/vertical'/(key+'.npy')
        np.testing.assert_array_equal(vertical, np.load(old_vertical, allow_pickle=False))
    archive = dict(**sparse, rgb=rgb, vertical=vertical, anchor=np.int64(a), cutoff_s=clock[a])
    if check or path.exists():
        with np.load(path, allow_pickle=False) as old:
            assert set(old.files) == set(archive)
            for k,v in archive.items():
                value = old[k]
                assert v.dtype == value.dtype and np.array_equal(v, value), (key, k)
    else:
        tmp = path.with_suffix('.tmp')
        with tmp.open('xb') as f:
            np.savez(f, **archive)
        tmp.replace(path)
    return dict(key=key, split=split, folder=row['folder'], route=row['route'], day=row['day'],
                anchor=a, cutoff_s=float(clock[a]), skipped_by_offset=skipped,
                seconds_before_cutoff=(clock[a]-sparse['times']).tolist(),
                **{k:v.tolist() for k,v in sparse.items()}, source_sha256=hashes,
                packet_sha256=row.get('sha256'), verified_recent_ids=near.tolist(), max_recent_rgb_error=0,
                vertical_sha256=digest(vertical), rgb_sha256=digest(rgb), sha256=sha(path))


def extract(rows, split, meta, segments, check):
    name = rows[0]['folder']
    segment = segments[name]
    folder = (Path.home()/'.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots'
              /meta['snapshot']/'raw_data'/name)
    hashes = {k:sha(folder/k) for k in (CLOCK, CAN_TIME, CAN_VALUE, 'video.hevc')}
    assert all(segment['hashes'][k] == hashes[k] for k in (CLOCK, CAN_TIME, CAN_VALUE))
    clock, stamp, speed = (np.load(folder/k, allow_pickle=False).ravel().astype(np.float64)
                           for k in (CLOCK, CAN_TIME, CAN_VALUE))
    queue, wanted = [], set()
    for row in rows:
        assert row['route'] == segment['route'] and row['day'] == segment['day']
        assert row['video_sha256'] == hashes['video.hevc']
        if split == 'train':
            assert segment['role'] == 'train'
        anchor = row['anchor']
        sparse, skipped = samples(anchor, clock, stamp, speed)
        queue.append((row, sparse, skipped))
        wanted.update(sparse['ids'].tolist())
        wanted.update(range(anchor-6, anchor+1, 2))
    matrix = np.array(meta['matrix'])
    frames = {}
    with av.open(str(folder/'video.hevc'), format='hevc') as stream:
        stream.streams.video[0].thread_count = 2
        for i, frame in enumerate(stream.decode(video=0)):
            if i in wanted:
                assert (frame.width, frame.height) == (1164, 874)
                frames[i] = cv2.warpPerspective(frame.to_ndarray(format='rgb24'), matrix, (832,608),
                                     flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
                wanted.remove(i)
            if not wanted:
                break
    assert not wanted, (name, wanted)
    return [packet(row, split, sparse, skipped, frames, hashes, clock, check)
            for row, sparse, skipped in queue]


def build(split, workers, check):
    meta = calibration()
    segments = {r['folder']:r for r in read(SEGMENTS)}
    index = (WIDE if split == 'replay' else RUN/'data')/'index.json'
    preview = split == 'train' and not index.is_file() and not check
    if preview:
        index = RUN/'data/selection.json'
    rows = [r for r in read(index) if r['split'] == split]
    assert rows and len(set(r['key'] for r in rows)) == len(rows)
    if split == 'replay':
        assert len(rows) == 47
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r:(not r['key'].startswith('curve-'), r['anchor'])):
        groups[row['folder']].append(row)
    result = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for records in pool.map(lambda g: extract(g, split, meta, segments, check), groups.values()):
            for r in records:
                result[r['key']] = r
                print(split, len(result), r['key'], r['ids'], r['skipped_by_offset'], flush=True)
    if preview:
        print('Provisional raw extraction only. Re-run train after data/index.json is available.')
        return
    records = [result[r['key']] for r in rows]
    assert all(r['packet_sha256'] for r in records)
    delta = [age for r in records for age in np.subtract(r['times'], r['speed_time_s'])]
    obj = dict(split=split, offsets=OFFSETS, windows=len(records), videos=len(groups),
               valid_frames=len(delta), full_history=sum(len(r['ids']) == 6 for r in records),
               max_can_age_s=float(max(delta)), geometry=meta, Kwide=read(WIDE/'geometry.json')['Kwide'],
               segments_sha256=sha(SEGMENTS), index_sha256=sha(index), rows=records)
    dest = OUT/(split+'.json')
    if check or dest.exists():
        assert read(dest) == obj
    else:
        with dest.open('x') as f:
            f.write(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    print('Verified',split,len(records),len(delta),max(delta),sha(dest))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=['train','replay','both'])
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Assertions required')
    if not args.check:
        OUT.mkdir(parents=True, exist_ok=True)
    for split in (['replay','train'] if args.split == 'both' else [args.split]):
        build(split, args.workers, args.check)


if __name__ == '__main__':
    main()
