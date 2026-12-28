"""Portable, anonymized results. Verify without the source recordings or a GPU."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]/'runs/v41b-motion-20261228'
BEST = 'stabilize_wide'
OUT = HERE/'results.json'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect():
    path = RUN/BEST
    timing = read(path/'timing.json')
    assert timing['candidate'] == BEST and sha(HERE/'timing.py') == timing['code_sha256']
    pairs = {row['soft']['key']:row for row in timing['rows']}
    assert len(pairs) == len(timing['rows']) == 47
    comparison = read(path/'compare.json')
    decision = read(path/'decision.json')
    assert sha(path/'compare.json') == decision['compare_sha256']
    arms = {}
    inputs = [path/name for name in ['timing.json','decision.json','geometry.json','score.json']]
    for arm in ['split','refine',BEST]:
        src = RUN/arm/'compare.json'
        c = read(src)
        inputs.append(src)
        group = c['groups']['all']
        for name,side in [('soft','soft'),('surface','surface'),(arm,'trial')]:
            record = {k:v for k,v in group[side].items() if k != 'series'}
            assert arms.setdefault(name,record) == record
    trips = sorted(comparison['by_route'])
    windows = []
    for i,w in enumerate(comparison['windows']):
        key = w['key']
        pair = pairs[key]
        human = key if key.startswith('curve-') else f'original-{i+1:02d}'
        mode = decision['changed'].get(key)
        data = dict(window=human,trip=trips.index(w['route'])+1,changed=mode,
                    real=[f['real'] for f in w['soft']['vehicle']],request_deg=w['request_deg'])
        for name,side in [('soft','soft'),(BEST,'trial')]:
            src = RUN/name if side=='trial' else RUN.parent/'v41-diagnose-20261228'/name
            p = src/key/'result.json'
            r = read(p)
            assert not r['noncausal'] and r['seed']==17 and r['steps'] in (2,4)
            measured = pair[name]
            assert measured['key']==key and measured['rgb_sha256']==r['rgb_sha256']
            assert measured['sealed_sha256']==sha(p)==w[side]['result_sha256']
            row = w[side]
            data[name] = dict(matched=[f['matched'] for f in row['vehicle']],
                              indices=[sorted(j['real_index'] for j in f['pairs']) for f in row['vehicle']],
                              estimates_deg=row['angles_deg'],ssim=row['images']['mean']['ssim'],
                              lpips=row['images']['mean']['lpips'],psnr_db=row['images']['mean']['psnr_db'],
                              first4=measured['first4'],total=measured['total'],rgb_sha256=r['rgb_sha256'])
        windows.append(data)
    return dict(development_only=True,protocol=comparison['protocol'],candidate=BEST,
                arms_initial=arms,decision=decision['motion_gate'],project_goals=decision['project_goals'],
                verified=comparison['verified'],timing={k:v for k,v in timing.items() if k not in ('warmup','rows')},
                windows=windows,source_hashes={str(f.relative_to(RUN)):sha(f) for f in inputs})


def percentile(x,p):
    s = sorted(x)
    t = (len(s)-1)*p
    a = math.floor(t)
    return s[a] + (t-a)*(s[math.ceil(t)]-s[a])


def check(result):
    windows = result['windows']
    assert len(windows)==len({w['window'] for w in windows})==47
    assert len({w['trip'] for w in windows})==24
    for name in ('soft',BEST):
        totals = result['arms_initial'][name]
        for k,start in [('all_frames',0),('late',4),('end',7)]:
            matched = sum(sum(w[name]['matched'][start:]) for w in windows)
            real = sum(sum(w['real'][start:]) for w in windows)
            assert (matched,real)==(totals[k]['matched'],totals[k]['real'])
        for k in ['ssim','lpips','psnr_db','tracking_mae_deg']:
            by = defaultdict(list)
            for w in windows:
                a = w[name]
                assert len(a['matched'])==len(w['request_deg'])==len(a['indices'])==8
                assert [len(set(frame)) for frame in a['indices']]==a['matched']
                angle = mean(abs(u-v) for u,v in zip(a['estimates_deg'],w['request_deg'],strict=True))
                by[w['trip']].append(a.get(k,angle))
            value = mean(mean(x) for x in by.values())
            expected = totals['angle' if k=='tracking_mae_deg' else 'images'][k]
            assert math.isclose(value,expected,abs_tol=1e-10),(k,value,expected)
        for k in ['first4','total']:
            for p,expected in zip((.5,.95),result['timing']['median_p95_s'][name][k],strict=True):
                assert math.isclose(percentile([w[name][k] for w in windows],p),expected)
    counts = defaultdict(int)
    for w in windows:
        assert bool(w['changed']) == (w['soft']['rgb_sha256']!=w[BEST]['rgb_sha256'])
        for i,(a,b) in enumerate(zip(w['soft']['indices'],w[BEST]['indices'],strict=True)):
            assert all(0<=j<w['real'][i] for j in a+b)
            counts['lost'] += len(set(a)-set(b))
            counts['gained'] += len(set(b)-set(a))
    print('47 paired windows, 24 trips, 376 frames. Changes in matched references',dict(counts))
    print('Motion criteria',result['decision'],'paired timing limits',result['timing']['budget'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--export',action='store_true')
    g.add_argument('--source',action='store_true')
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError('Do not run evidence checks with Python optimization enabled')
    data = collect() if args.export else read(OUT)
    check(data)
    if args.export:
        with OUT.open('x') as f:
            json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.write('\n')
    if args.source:
        assert data == collect()
        print('Local source and portable results match')
