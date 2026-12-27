"""Reopen raw timing and pose evidence for all three driving records.

python3 -B -m V4.driving_audit [--check]
"""
import argparse
from pathlib import Path

from .score import (ANCHOR, ANCHOR_SHA, JOINT, REFERENCE, ROOT, RUN, canonical,
                    old, prior, read, require, sha, write)
from V3.evaluate import driving, references


def audit():
    base, files = prior.controls(True)
    require(sha(ANCHOR) == ANCHOR_SHA, 'anchor score changed')
    joint = read(JOINT/'score.json')
    refs = {w['key']:w for g in ('original','curves') for w in joint[g]['windows']}
    require(len(refs) == 47 and set(refs) == set(base['keys']), 'unpaired driving windows')
    replay, _ = old.metrics()
    rows = []
    verdict = read(RUN/'verdict.json')
    require(verdict['driver_matches_V3'] == dict(zero=47,v4=47), 'complete V4.compare first')
    for w in base['windows']:
        key = w['key']
        src = refs[key]
        require(src['route'] == w['route'] and src['cutoff'] == w['cutoff']
                and src['truth_sha256'] == w['truth_sha256'], key + ' raw reference mismatch')
        ref_file = REFERENCE/key/'driver.json'
        require(sha(ref_file) == base['files_sha256'][key]['driver.json'], key + ' anchor driver')
        for arm in ('zero','v4'):
            path = RUN/arm/key/'driver.json'
            require(canonical(path) == canonical(ref_file), key + ' changed driver')
            files[str(path.relative_to(ROOT))] = sha(path)
        d = read(RUN/'v4'/key/'driver.json')
        # Select by predicted score only, without access to recorded motion.
        require(d['selected'] == max(range(3),key=d['scores'].__getitem__), key + ' wrong top-1')
        ref, recorded, _ = references(src,d,replay)
        sums = driving(d,ref,recorded,src['speed_mps'])
        require(sums['trajectory'] == w['trajectory'], key + ' position or heading changed')
        rows.append(dict(key=key,route=w['route'],cutoff=w['cutoff'],**sums))
    groups = {}
    for label, scope in read(ANCHOR)['groups'].items():
        subset = [w for w in rows if w['key'] in scope['keys']]
        res = old.paired(subset,lambda w:dict(trajectory=w['trajectory'], camera=w['camera']))
        require(res['route_mean']['trajectory'] ==
                verdict['groups'][label]['heading_and_positions_unchanged']['route_mean'],
                label + ' aggregation mismatch')
        groups[label] = res
    for path in (JOINT/'score.json', ANCHOR, RUN/'verdict.json',
                 Path(__file__).resolve(), ROOT/'V4/score.py'):
        files[str(path.relative_to(ROOT))] = sha(path)
    return dict(groups=groups,windows=rows,sources=files,
                scope='Same frozen predictions in anchor, zero and v4. '
                      'Trajectory sampled every 0.5 s to 4 s, camera every 0.1 s to 0.8 s. '
                      'Equal window weights within route, equal route weights. '
                      'Oracle uses future labels only as a diagnostic. '
                      'Rereads raw CAN and fused poses using V3 evaluation code. '
                      'This checks integrity, not an independent locator or estimator.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    result = audit()
    write(RUN/'driving.json',result,cli.parse_args().check)
    print(len(result['windows']), 'driving windows',result['groups']['all']['route_mean'])
