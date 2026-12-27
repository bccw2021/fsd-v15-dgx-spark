"""CPU replay score for 47 fixed forecasts, using V3's exact protocol.

python3 -B -m V4.score anchor
python3 -B -m V4.score zero --wait 3600
python3 -B -m V4.score v4 --wait 3600

Each window becomes eligible when its prediction directory is complete.
No metrics are published or sent to the GPU until all predictions are sealed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import tempfile
import time

# Prior imports fix CPU thread limits and disable CUDA before importing numpy or torch.
from V3.official import score as prior
from V3.official.score import (REFERENCE, TRUTH, cars, digest, group, measure_images,
                               np, old, turn, vehicle_detector)
from V3.evaluate import JOINT, ROOT, pixels, read, require, sha, tracking

RUN = ROOT / 'runs/v4-control-20261214'
ANCHOR = RUN / 'anchor/score47.json'
ANCHOR_SHA = '2c93c7525191579815cf7b2d367a256f06162f5f0f239e1bfcc43b6b299eacde'
PRIOR_SHA = '2aeeec65d129e3f3a7275cc05974c026e7002c1edce3066d8c8169d7842eff84'
ARMS = ('anchor', 'zero', 'v4')


def write(path, obj, check):
    """Publish atomically only if the destination has never existed."""
    body = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if check or path.exists():
        require(path.read_text(encoding='utf-8') == body, f'changed result {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, encoding='utf-8') as f:
        f.write(body)
        f.flush()
        os.link(f.name, path)


def pause(deadline, reason):
    require(time.monotonic() < deadline, reason)
    time.sleep(1)


def ready(root, keys, deadline):
    missing = dict.fromkeys(keys)
    while missing:
        batch = [k for k in missing if all((root / k / f).is_file()
                                          for f in ('result.json','driver.json','rgb.npy'))]
        if not batch:
            pause(deadline, 'missing windows: ' + ','.join(missing))
            continue
        for key in sorted(batch, key=lambda k: (root / k / 'result.json').stat().st_mtime_ns):
            missing.pop(key)
            yield key


def canonical(path):
    # Replays can be interleaved in any order. Check the 16 calls and the
    # evidence for their four endpoints before removing process-local IDs.
    d = read(path)
    d.pop('at', None)
    s = d['shared']
    end = s.pop('call')
    calls = s.pop('calls')
    require(end >= 16 and calls == list(range(end-15, end+1))
            and s.pop('endpoint_calls') == calls[3::4]
            and s['endpoint_ids'] == d['history_ids'][3::4] and s['same_storage'],
            f'bad shared encoding {path}')
    return d


def inputs(arm, key, reference, files, meta, root):
    previous = REFERENCE / key
    control = read(previous / 'result.json')
    require(sha(previous/'result.json') == files['result.json']
            and sha(previous/'driver.json') == files['driver.json']
            and sha(previous/'masks.npz') == files['masks.npz'], key + ' reference files')
    require(meta['key'] == key and meta['arm'] == arm and meta['seed'] == 17
            and meta['stage'] == 'causal V4' and meta['noncausal'] is False, key + ' provenance')
    require(all(meta[f] == reference[f] for f in ('route','cutoff','input_sha256'))
            and meta['target_c2w_m'] == control['trace']['target_c2w_m']
            and meta['steps'] == reference['method']['steps'], key + ' inputs or camera')
    require(canonical(previous/'driver.json') == canonical(root/'driver.json'), key + ' driver differs')
    require(math.isfinite(meta['seconds']['total']) and meta['seconds']['total'] > 0, key + ' time')


def measure(arm, row, files, real, replay, track, lp, detector):
    key = row['key']
    root = RUN / arm / key
    result = root / 'result.json'
    meta = read(result)
    record = sha(result)
    inputs(arm, key, row, files, meta, root)
    rgb = pixels(root / 'rgb.npy')
    require(digest(rgb) == meta['rgb_sha256'], key + ' output changed')
    # Observations from the future first enter the separate CPU scorer here.
    truth = pixels(JOINT / 'truth' / (key+'.npy'))
    require(real['digest'] == row['truth_sha256'] == digest(truth)
            and digest(truth[0]) == row['input_sha256']
            and real['route'] == row['route'] and len(real['frames']) == 8, key + ' unmatched truth')
    images = measure_images(rgb, truth, replay, lp)
    flow = track.measure(rgb)
    stats = tracking(flow, row['request_deg'], row['flow']['real']['angles_deg'])
    masks = turn.masks(REFERENCE / key, 'anchor')
    outside = turn.regions({'trial':rgb}, truth, **masks)
    boxes = [detector(f) for f in rgb[1:]]
    vehicles = [cars.frame(key, i, truth[i], rgb[i], real['frames'][i-1],
                           boxes[i-1], masks['outside'][i-1]) for i in range(1,9)]
    return dict(key=key, route=row['route'], cutoff=row['cutoff'], request_deg=row['request_deg'],
                input_sha256=row['input_sha256'], truth_sha256=row['truth_sha256'],
                rgb_sha256=meta['rgb_sha256'], result_sha256=record, mask_sha256=files['masks.npz'],
                driver_sha256=sha(root/'driver.json'), images=images, flow=flow, stats=stats,
                anchor_stats=row['stats']['anchor'], outside=outside, predictions=boxes,
                vehicle=vehicles, seconds=meta['seconds'])


def seal(arm, base, sources, evidence, rows):
    index = read(evidence)
    require(index['arm'] == arm and len(index['keys']) == 47 and
            set(index['keys']) == set(index['records']) == set(base['keys']), 'incomplete manifest')
    sources[str(evidence.relative_to(ROOT))] = sha(evidence)
    for path, h in index['code'].items():
        require(not Path(path).is_absolute() and '..' not in Path(path).parts and sha(ROOT/path) == h,
                'invalid source hash ' + path)
        sources[path] = h
    for w in rows:
        key = w['key']
        p = RUN / arm / key
        meta = read(p/'result.json')
        require(index['records'][key] == sha(p/'result.json') == w['result_sha256']
                and sha(p/'driver.json') == w['driver_sha256'] and meta['code'] == index['code']
                and w['rgb_sha256'] == digest(pixels(p/'rgb.npy')), key + ' changed during scoring')
    require(all(sha(ROOT/f) == h for f,h in sources.items()), 'control drift')


def evaluate(arm, wait):
    require(sha(Path(prior.__file__)) == PRIOR_SHA, 'reference scoring code drift')
    if arm == 'anchor':
        return prior.evaluate('anchor', True)
    require(arm in ARMS and sha(ANCHOR) == ANCHOR_SHA, 'run anchor first')
    deadline = time.monotonic() + wait
    base, sources = prior.controls(True)
    sources[str(Path(__file__).resolve().relative_to(ROOT))] = sha(Path(__file__))
    sources[str(ANCHOR.relative_to(ROOT))] = ANCHOR_SHA
    anchor = read(ANCHOR)
    replay, track = old.metrics()
    track.cv2.setNumThreads(1)
    env = dict(device='CPU',python=platform.python_version(),numpy=np.__version__,
               torch=replay.torch.__version__,opencv=track.cv2.__version__)
    lp, version = old.perceptual()
    require(env == base['environment'] and version == base['lpips'] and lp is not None, 'metric versions')
    truth = read(TRUTH)
    detector = vehicle_detector.Detector(threads=2)
    require(dict(truth['model'], threads=2) == detector.info == anchor['detector']
            and truth['side'] == 'truth', 'detector drift')
    pending = {w['key']:w for w in base['windows']}
    values = {}
    for n, key in enumerate(ready(RUN/arm, base['keys'], deadline), 1):
        values[key] = measure(arm, pending[key], base['files_sha256'][key], truth['windows'][key],
                              replay, track, lp, detector)
        print(arm, n, '/47 paired', key, flush=True)
    rows = [values[k] for k in base['keys']]
    evidence = RUN / f'{arm}-47.json'
    while not evidence.is_file():
        pause(deadline, f'missing completion manifest {evidence}')
    groups = {label:group([w for w in rows if w['key'] in g['keys']])
              for label, g in anchor['groups'].items()}
    require(groups['large_right']['late']['real'] == 60 and groups['large_right']['end']['real'] == 14,
            'changed fixed denominator')
    seal(arm, base, sources, evidence, rows)
    return dict(arm=arm, stage='causal V4', noncausal=False,
                timing_scope='End-to-end causal V4 replay, including stored CPU detector and association times',
                keys=base['keys'], groups=groups, windows=rows, environment=env, lpips=version,
                detector=detector.info, sources=sources, protocol=anchor['protocol'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=ARMS)
    parser.add_argument('--wait', type=int, default=0, help='allow this many seconds for all windows')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    out = evaluate(args.arm, args.wait)
    path = RUN / args.arm / 'score47.json'
    write(path, out, args.check)
    if args.arm == 'anchor':
        require(sha(path) == ANCHOR_SHA, 'V3 anchor score drift')
    for name, g in out['groups'].items():
        print(args.arm, name, g['images'], 'late MAE', g['late_outside']['mae'],
              'matched', g['late']['matched'], g['end']['matched'], 'seconds', g['latency_s'])


if __name__ == '__main__':
    main()
