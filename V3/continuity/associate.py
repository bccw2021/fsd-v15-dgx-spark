"""Window-local vehicle identities anchored at the observed cutoff.

Run on the CPU host with python3 -B -m V3.continuity.associate. Only load()
is used by the renderer. The older detections and bidirectional matches are
computed entirely from the observed 4 x 832 x 256 packet. No persistent ID
is inferred across windows. A trusted flag denotes evidence, not ground truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WIDE = ROOT / 'runs/v2-camera-wide-20261213/wide'
CUTOFF = ROOT / 'runs/v3-memory-20261213/vehicles'
OUT = ROOT / 'runs/v3-continuity-20261214/ids'
WIDTH, HEIGHT = 832, 256
TILE_Y = (10, 288, 566)
VERSION = 1


def path_for(key):
    if not key or Path(key).name != key or key in ('.', '..'):
        raise ValueError('Invalid window key')
    return OUT / (key + '.json')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(rgb):
    return hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest()


def validate(rgb, ids, times, anchor):
    if (rgb.shape != (4, HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8
            or np.shape(ids) != (4,) or np.shape(times) != (4,)
            or ids[-1] != anchor or not np.all(np.diff(ids) == 2)
            or not np.isfinite(times).all() or np.any(abs(np.diff(times) - .1) > .035)):
        raise ValueError('Missing or discontinuous wide camera history')


def load(shot):
    """Read and bind a sealed record to the exact DriveShot. No CV or ONNX imports."""
    driver = shot.driver
    key = driver['key']
    ids = driver['history_ids'][-4:]
    rgb, times = shot.history_wide_rgb, shot.history_times_s
    validate(rgb, ids, times, driver['cutoff_frame'])
    path = path_for(key)
    data = path.read_bytes()
    index = json.loads((OUT / 'manifest.json').read_text())
    if (index['sha256'].get(key) != hashlib.sha256(data).hexdigest()
            or index['code_sha256'] != sha(Path(__file__))):
        raise ValueError(f'Modified identity record or implementation for {key}')
    row = json.loads(data)
    if (row['version'] != VERSION or row['key'] != key
            or not np.array_equal(row['frame_ids'], ids)
            or not np.array_equal(row['times'], times)
            or row['images_sha256'] != [digest(im) for im in rgb]):
        raise ValueError(f'History mismatch for {key}')
    return row


def detect_history(detector, frames):
    """Three original-size rows fit one square at the detector's normal scale."""
    if frames.shape != (3, HEIGHT, WIDTH, 3):
        raise ValueError('Expected three past frames')
    sheet = np.full((WIDTH, WIDTH, 3), 114, np.uint8)
    for top, image in zip(TILE_Y, frames, strict=True):
        sheet[top:top+HEIGHT] = image
    result = [[], [], []]
    for item in detector(sheet):
        x, y, r, b = item['xyxy']
        for i, top in enumerate(TILE_Y):
            # Discard cross-tile predictions. Allow small detector overshoots into padding.
            if top-5 <= y and b <= top+HEIGHT+5:
                box = [x, max(0., y-top), r, min(float(HEIGHT), b-top), item['score']]
                if min(r-x, box[3]-box[1]) >= 6:
                    result[i].append(dict(label=item['label'], box=box))
                break
    return result


def template(box):
    """Interior texture, biased inwards only where the frame clips the box."""
    l, t, r, b, _ = box
    w, h = min(112, round(.75*(r-l))), min(72, round(.8*(b-t)))
    x, y = round((l+r-w)/2), round((t+b-h)/2)
    if l < 4 or r > WIDTH-4:
        w = min(15, w)
        x = round(l+2 if r > WIDTH-4 else r-2-w)
    return x, y, w, h


def peak(cv, ref, search, x, y, w, h, expected, radius):
    patch = ref[y:y+h, x:x+w]
    if patch.shape != (h, w) or patch.std() < 6:
        return None
    cx, cy = x + round(expected[0]), y + round(expected[1])
    rx, ry = radius
    left, top = max(0, cx-rx), max(0, cy-ry)
    right, bottom = min(WIDTH, cx+rx+w), min(HEIGHT, cy+ry+h)
    if right-left < w or bottom-top < h:
        return None
    score = cv.matchTemplate(search[top:bottom, left:right], patch, cv.TM_CCOEFF_NORMED)
    _, value, _, (i, j) = cv.minMaxLoc(score)
    score[max(0, j-3):j+4, max(0, i-4):i+5] = -1
    margin = value - float(score.max())
    if value < .78 or margin < .03:
        return None
    return left+i-x, top+j-y, value, margin


def match(cv, images, grey, track, lag, times):
    """Match against the cutoff reference every time to bound template drift."""
    x, y, w, h = track['template']
    if min(w, h) < 8:
        return None
    prev = track['history']
    last_lag = prev[-1]['lag'] if prev else 0
    if lag-last_lag > 2:
        return None
    dt = float(times[-1]-times[-1-lag])
    expected = (0, 0)
    radius = (82*lag, 14*lag)
    if prev:
        ratio = dt / (times[-1]-prev[-1]['time_s'])
        expected = (prev[-1]['dx']*ratio, prev[-1]['dy']*ratio)
        radius = (18*(lag-last_lag), 8*(lag-last_lag))
    found = peak(cv, grey[-1], grey[-1-lag], x, y, w, h, expected, radius)
    if not found:
        return None
    dx, dy, corr, margin = found
    u, v = x+dx, y+dy
    reverse = peak(cv, grey[-1-lag], grey[-1], u, v, w, h, (-dx, -dy), (82*lag, 14*lag))
    if not reverse:
        return None
    fb = [dx+reverse[0], dy+reverse[1]]
    if max(map(abs, fb)) > 2:
        return None
    delta = images[-1-lag, v:v+h, u:u+w].astype(np.float32)-images[-1, y:y+h, x:x+w]
    # Bounded scalar offset tolerates small brightness changes, never a colour swap.
    offset = float(np.clip(delta.mean(), -8, 8))
    cost = float(np.minimum(np.abs(delta-offset)/127.5, .27).mean())
    if cost > .095:
        return None
    l, t, r, b, _ = track['box']
    bounds = [max(l+dx, 0.), max(t+dy, 0.), min(r+dx, float(WIDTH)), min(b+dy, float(HEIGHT))]
    return dict(lag=lag, time_s=float(times[-1-lag]), dx=dx, dy=dy, cost=cost,
                fb_error=fb, correlation=min(corr, reverse[2]), offset=offset,
                margin=min(margin, reverse[3]), projected=bounds, gap=lag-last_lag-1)


def iou(a, b):
    w = max(0, min(a[2], b[2])-max(a[0], b[0]))
    h = max(0, min(a[3], b[3])-max(a[1], b[1]))
    area = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])
    return w*h / (area-w*h)


def assign(tracks, matches, detections, frame):
    """Mutual best IoU with a runner-up margin. Ambiguous pairs stay unassigned."""
    events = []
    overlaps = [[iou(m['projected'], d['box']) if m else 0. for d in detections] for m in matches]
    for i, (track, obs) in enumerate(zip(tracks, matches, strict=True)):
        if obs is None:
            continue
        rect = obs['projected']
        best = max(overlaps[i], default=0.)
        rivals = [j for j, other in enumerate(matches) if j != i and other is not None]
        duplicate = any(iou(rect, matches[j]['projected']) > .60 for j in rivals)
        if duplicate:
            events.append(dict(frame=frame, id=track['id'], reason='overlapping projections'))
            continue
        if best >= .4:
            j = overlaps[i].index(best)
            others = [overlaps[q][j] for q in rivals] + overlaps[i][:j] + overlaps[i][j+1:]
            if best - max(others, default=0.) < .08:
                events.append(dict(frame=frame, id=track['id'], reason='competing assignments'))
                continue
            det = detections[j]
            obs.update(source='detector', det_index=j, box=det['box'], label=det['label'])
            reliability = .5*best + .5*det['box'][4]
        else:
            # Accept a single missing detection only with unusually clear visual support.
            hist = track['history']
            if (best > .15 or obs['gap'] or (hist and hist[-1]['source'] == 'patch')
                    or obs['correlation'] < .9 or obs['margin'] < .08 or obs['cost'] > .065):
                events.append(dict(frame=frame, id=track['id'], reason='insufficient evidence'))
                continue
            obs.update(source='patch', det_index=None, box=rect+[None], label=None)
            reliability = .3
        confidence = (.35*obs['correlation'] + .25*(1-obs['cost']/.095)
                      + .2*track['box'][4] + .2*reliability)
        obs.update(frame=int(frame), iou=best, confidence=confidence*(.85 if obs['gap'] else 1.))
        track['history'].append(obs)
    return events


def summarize(track, now):
    history = track['history']
    track.update(trusted=False, confidence=0., dx=None, dy=None, vx=None, vy=None)
    if not history:
        return
    # Fit a cutoff-constrained image velocity. Each valid observation votes on
    # apparent velocity, with less weight for older and unsupported patches.
    weights = [o['confidence']/o['lag'] * (.5 if o['source']=='patch' else 1.) for o in history]
    flow = [[o['dx'], o['dy']] for o in history]
    intervals = np.array([now-o['time_s'] for o in history])
    dx, dy = np.average(np.asarray(flow)/intervals[:, None], axis=0, weights=weights)
    confidence = float(np.average([o['confidence'] for o in history], weights=weights))
    has_det = any(o['source']=='detector' for o in history)
    trusted = has_det and confidence >= .60 and track['box'][4] >= .50
    track.update(trusted=trusted, confidence=confidence, dx=float(dx*.1), dy=float(dy*.1),
                 vx=float(-dx), vy=float(-dy))


def associate(cv, key, images, ids, times, cutoff, older):
    validate(images, ids, times, cutoff['frame'])
    tracks = []
    for i, (box, label) in enumerate(zip(cutoff['boxes'], cutoff['labels'], strict=True)):
        x, y, w, h = template(box)
        tracks.append(dict(id=f'{key}/{i:02d}', box=box, label=label, history=[],
                           template=[x, y, w, h], anchor_x=x+(w-1)/2))
    events = []
    if tracks:
        grey = [cv.cvtColor(image, cv.COLOR_RGB2GRAY) for image in images]
        for lag in (1, 2, 3):
            matches = [match(cv, images, grey, tr, lag, times) for tr in tracks]
            events.extend(assign(tracks, matches, older[-lag], int(ids[-1-lag])))
    for track in tracks:
        summarize(track, times[-1])
    return tracks, events


def process(cv, detector, row):
    key = row['key']
    packet = WIDE / (key + '.npz')
    source = CUTOFF / ('cutoff-' + key + '.json')
    start = perf_counter()
    cutoff = json.loads(source.read_text())
    with np.load(packet, allow_pickle=False) as archive:
        images, ids, times = archive['rgb'], archive['ids'], archive['times']
    validate(images, ids, times, row['anchor'])
    hashes = [digest(im) for im in images]
    if (sha(packet) != row['sha256'] or ids.tolist() != row['ids'] or times.tolist() != row['times']
            or cutoff['key'] != key or not cutoff['cutoff_only'] or cutoff['frame'] != ids[-1]
            or cutoff['time_s'] != times[-1] or cutoff['digest'] != hashes[-1]
            or cutoff['packet'] != str(packet.relative_to(ROOT)) or cutoff['array'] != 'rgb[-1]'
            or cutoff['model']['sha256'] != detector.info['sha256'] or cutoff['model']['threshold'] != .35):
        raise ValueError('Mismatched input for ' + key)
    cutoff_hash = sha(source)
    loaded = perf_counter()
    older = detect_history(detector, images[:-1]) if cutoff['boxes'] else [[], [], []]
    detected = perf_counter()
    tracks, events = associate(cv, key, images, ids, times, cutoff, older)
    end = perf_counter()
    timing = dict(read_check=loaded-start, cutoff_detector_recorded=cutoff['seconds'],
                  history_detector=detected-loaded, association=end-detected)
    return dict(version=VERSION, key=key, route=row['route'], frame_ids=ids.tolist(), times=times.tolist(),
                images_sha256=hashes, packet_sha256=row['sha256'], cutoff_sha256=cutoff_hash,
                history_detector_calls=int(bool(cutoff['boxes'])), detections=older,
                tracks=tracks, rejected=events, timing=timing, seconds=sum(timing.values()))


def host_cv():
    sys.path.append(str(ROOT/'.deps/miniworld-cv'))
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    return cv2


def save(path, data, check):
    if check or path.exists():
        saved = json.loads(path.read_text())
        if 'timing' in saved:
            if not all(value >= 0 for value in saved['timing'].values()) or sum(saved['timing'].values()) != saved['seconds']:
                raise ValueError('Invalid saved timing')
            data.update(timing=saved['timing'], seconds=saved['seconds'])
        if saved != data:
            raise ValueError(f'Changed record {path}')
        return
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    from V3.memory import vehicle_detector
    cv = host_cv()
    detector = vehicle_detector.Detector(threads=2)
    OUT.mkdir(parents=True, exist_ok=True)
    windows = [r for r in json.loads((WIDE/'index.json').read_text()) if r['split'] == 'replay']
    if len(windows) != 47 or len({r['key'] for r in windows}) != 47:
        raise ValueError('Expected 47 unique replay windows')
    records = []
    for row in windows:
        data = process(cv, detector, row)
        save(path_for(row['key']), data, args.check)
        records.append(data)
    tracks = [t for record in records for t in record['tracks']]
    counts = dict(windows=len(windows), routes=len({r['route'] for r in windows}),
                  detector_calls=sum(r['history_detector_calls'] for r in records),
                  cutoff_boxes=len(tracks), trusted=sum(t['trusted'] for t in tracks),
                  all_four_frames=sum(t['trusted'] and len(t['history']) == 3 for t in tracks),
                  patch_matches=sum(o['source']=='patch' for t in tracks for o in t['history']),
                  gap_matches=sum(o['gap'] for t in tracks for o in t['history']))
    manifest = dict(version=VERSION, counts=counts, python=platform.python_version(),
                    machine=platform.machine(), numpy=np.__version__, opencv=cv.__version__,
                    detector=detector.info, detector_code_sha256=sha(Path(vehicle_detector.__file__)),
                    code_sha256=sha(Path(__file__)), index_sha256=sha(WIDE/'index.json'),
                    sha256={r['key']:sha(path_for(r['key'])) for r in windows})
    save(OUT/'manifest.json', manifest, args.check)
    print(counts)
    print('Total preprocessing median/p95 s:', np.percentile([r['seconds'] for r in records], [50, 95]))


if __name__ == '__main__':
    main()
