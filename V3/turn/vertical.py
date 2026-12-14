"""Extend the observed sensor vertically. Host CPU only. No labels are loaded."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from V2.atlas_factor.prepare import ROOT, NATIVE, K, cv2, av, read, sha

WIDE = ROOT/'runs/v2-camera-wide-20261213/wide'
OUT = ROOT/'runs/v3-turn-20261213/vertical'
INNER = slice(176, 432)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def calibration():
    geo = read(WIDE/'geometry.json')
    wk = np.array(geo['Kwide'])
    assert geo['av'] == av.__version__ and geo['cv2'] == cv2.__version__
    assert np.array_equal(geo['native'], NATIVE) and np.array_equal(geo['K'], K)
    vk = wk.copy()
    vk[1,2] += INNER.start
    assert vk[0,2] == 415.5 and vk[1,2] == 303.5 and np.array_equal(vk.diagonal(), K.diagonal())
    matrix = NATIVE @ np.linalg.inv(vk)
    x1,y1 = (matrix @ np.array([0., 0., 1.]))[:2]
    x2,y2 = (matrix @ np.array([831., 607., 1.]))[:2]
    assert 0 <= x1 < 1 and 1163 < x2 < 1164 and 0 <= y1 < y2 <= 873
    assert np.allclose(matrix @ np.array([[1,0,0],[0,1,176],[0,0,1]]), geo['matrix'], atol=1e-10, rtol=0)
    return dict(K=vk.tolist(), matrix=matrix.tolist(), original_K=NATIVE.tolist(),
                shape=[608,832,3], central_rows=[176,432], raw_size=[1164,874],
                native_min_xy=[x1,y1], native_max_xy=[x2,y2],
                fully_supported_columns_inclusive=[0,830],
                extrapolation_px=float(x2-1163),
                note='Rightmost column uses BORDER_REPLICATE for a subpixel overshoot only. '
                     'No new horizontal field of view. Central rows [176,432) match the wide cutoff exactly.',
                av=av.__version__, cv2=cv2.__version__, snapshot=geo['raw_snapshot'],
                script_sha256=sha(Path(__file__)), index_sha256=sha(WIDE/'index.json'),
                geometry_sha256=sha(WIDE/'geometry.json'))


def store(frame, row, meta, check):
    assert (frame.width, frame.height) == (1164,874)
    rgb = frame.to_ndarray(format='rgb24')
    expanded = cv2.warpPerspective(rgb, np.array(meta['matrix']), (832,608),
                      flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    assert expanded.dtype == np.uint8 and list(expanded.shape) == meta['shape']
    key = row['key']
    old = WIDE/(key+'.npz')
    assert sha(old) == row['sha256']
    with np.load(old, allow_pickle=False) as z:
        assert np.array_equal(z['ids'],row['ids']) and np.array_equal(z['times'],row['times'])
        assert np.array_equal(z['K'],K)
        old_rgb = z['rgb'][-1]
        np.testing.assert_array_equal(old_rgb, expanded[INNER])
    path = OUT/(key+'.npy')
    if check or path.exists():
        prior = np.load(path, allow_pickle=False)
        assert prior.dtype == expanded.dtype
        np.testing.assert_array_equal(prior,expanded)
    else:
        with path.open('xb') as f:
            np.save(f, expanded, allow_pickle=False)
    return dict(key=key, route=row['route'], folder=row['folder'], anchor=row['anchor'],
                time_s=row['times'][-1], video_sha256=row['video_sha256'],
                timestamps_sha256=row['timestamps_sha256'], wide_sha256=row['sha256'],
                source_rgb_sha256=digest(rgb), rgb_sha256=digest(expanded),
                wide_cutoff_rgb_sha256=digest(old_rgb), max_center_difference=0,
                sha256=sha(path))


def extract(rows, meta, raw, check):
    # Repeated cutoffs in a recording are emitted in decode order. Only the
    # individual cutoff image is handed to store(). No future input or interpolation.
    folder = raw/rows[0]['folder']
    video, clock = folder/'video.hevc', folder/'global_pose/frame_times'
    source, stamp = sha(video), sha(clock)
    times = np.load(clock,allow_pickle=False).ravel()
    wanted = {r['anchor']:r for r in rows}
    assert len(wanted)==len(rows)
    for i,r in wanted.items():
        assert r['video_sha256']==source and r['timestamps_sha256']==stamp
        assert r['ids']==list(range(i-6,i+1,2)) and i>=6 and i<len(times)
        assert np.array_equal(times[r['ids']],r['times'])
        assert np.all(np.abs(np.diff(times[i-6:i+1])-.05)<.025)
    with av.open(str(video),format='hevc') as stream:
        stream.streams.video[0].thread_count=2
        for i,frame in enumerate(stream.decode(video=0)):
            if i in wanted:
                yield store(frame, wanted.pop(i), meta, check)
            if not wanted:
                break
    assert not wanted, f"Missing cutoffs {wanted.keys()}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Assertions required')
    if not args.check:
        OUT.mkdir(parents=True,exist_ok=True)
    meta = calibration()
    raw = Path.home()/'.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots'/meta['snapshot']/'raw_data'
    by_folder = defaultdict(list)
    rows = [r for r in read(WIDE/'index.json') if r['split']=='replay']
    assert len(rows)==len(set(r['key'] for r in rows))==47
    for row in sorted(rows,key=lambda r:(not r['key'].startswith('curve-'), r['anchor'])):
        by_folder[row['folder']].append(row)
    assert len(by_folder)==32
    result={}
    for group in by_folder.values():
        for row in extract(group,meta,raw,args.check):
            result[row['key']] = row
            print(len(result),row['key'],row['anchor'],flush=True)
    obj=dict(**meta,windows=len(result),routes=len({r['route'] for r in rows}),
             videos=len(by_folder),rows=[result[r['key']] for r in rows])
    index=OUT/'index.json'
    if args.check or index.exists():
        assert read(index)==obj, 'Manifest mismatch'
    else:
        with index.open('x') as f:
            f.write(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    print('Verified',len(result),'windows.',sha(index))


if __name__=='__main__':
    main()
