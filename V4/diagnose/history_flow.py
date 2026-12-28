"""CPU-only motion input for V4.1-A. Run with python3 -B -m V4.diagnose.history_flow.

The only image file read is the pinned four-frame observation archive.
DIS estimates current → oldest displacements, in pixels at 832×256.
No extrapolation, future observations, detector results or scores enter this pass.
"""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from V2.atlas_factor.prepare import cv2

ROOT = Path(__file__).resolve().parents[2]
WIDE = ROOT / 'runs/v2-camera-wide-20261213/wide'
INDEX_SHA = 'c81dd73ce60426236df2b2e4c9db65efccffe1778e935cbf03ebbfb828ba1bf4'
RUN = ROOT / 'runs/v41-diagnose-20261228'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def estimate(rgb):
    if rgb.shape != (4, 256, 832, 3) or rgb.dtype != np.uint8:
        raise ValueError('expected four observed wide RGB frames')
    start = perf_counter()
    current = cv2.cvtColor(rgb[-1], cv2.COLOR_RGB2GRAY)
    previous = cv2.cvtColor(rgb[0], cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = np.ascontiguousarray(dis.calc(current, previous, None)[:, 192:640])
    seconds = perf_counter() - start
    if flow.shape != (256, 448, 2) or flow.dtype != np.float32 or not np.isfinite(flow).all():
        raise ValueError('invalid displacement field')
    return flow, seconds


def one(row, dest):
    key = row['key']
    src = WIDE / (key + '.npz')
    if sha(src) != row['sha256']:
        raise ValueError('wide archive mismatch: ' + key)
    with np.load(src, allow_pickle=False) as data:
        rgb, ids, times = data['rgb'], data['ids'], data['times']
    # Only the input receipt is consulted, never generated pixels or scores.
    capture = json.loads((RUN / 'baseline' / key / 'result.json').read_text())
    if not (capture['key'] == key and capture['history'][-4:] == row['ids'] == ids.tolist()
            and ids[-1] == row['anchor'] == capture['cutoff'] and (np.diff(ids) > 0).all()
            and row['times'] == times.tolist() and np.allclose(np.diff(times), .1, atol=.01)
            and digest(rgb) == row['rgb_sha256']
            and digest(rgb[:, :, 192:640]) == row['center_sha256']
            and digest(rgb[-1]) == capture['wide_sha256']
            and digest(rgb[-1, :, 192:640]) == capture['input_sha256']):
        raise ValueError('observation identity mismatch: ' + key)
    flow, seconds = estimate(rgb)
    out = dict(flow=flow, seconds=seconds, ids=ids, times=times, source_sha256=row['sha256'],
               rgb_sha256=row['rgb_sha256'], wide_sha256=capture['wide_sha256'],
               center_sha256=row['center_sha256'], flow_sha256=digest(flow),
               video_sha256=row['video_sha256'], index_sha256=INDEX_SHA, cv2_version=cv2.__version__)
    path = dest / (key + '.npz')
    if not path.exists():
        tmp = path.with_suffix('.tmp.npz')
        np.savez(tmp, **out)
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as check:
        for k, value in out.items():
            if k != 'seconds' and not np.array_equal(check[k], value):
                raise ValueError('precomputed input differs: ' + key + '/' + k)
        measured = float(check['seconds'])
        if not np.isfinite(measured) or measured <= 0:
            raise ValueError('invalid timing: ' + key)
    return measured


def main():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    index = WIDE / 'index.json'
    if sha(index) != INDEX_SHA:
        raise ValueError('unrecognized observation index')
    rows = [r for r in json.loads(index.read_text()) if r['split'] == 'replay']
    rows.sort(key=lambda r: r['key'] != 'curve-15')
    if len(rows) != 47 or len({r['key'] for r in rows}) != 47 or rows[0]['key'] != 'curve-15':
        raise ValueError('unexpected replay selection')
    dest = RUN / 'flow_inputs'
    dest.mkdir(exist_ok=True)
    timings = [one(row, dest) for row in rows]
    print('47 verified DIS inputs. CPU wall time, seconds p50/p95:', np.percentile(timings, [50, 95]))


if __name__ == '__main__':
    main()
