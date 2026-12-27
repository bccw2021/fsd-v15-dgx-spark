"""Offline vehicle matching, continuity and old V3 regression checks.

The 27 old checks can be inspected independently of the separate V3 rule
requiring 40 unchanged windows. A changed input architecture cannot bypass
that rule. The V4 model is never promoted by this scorer.
"""
from __future__ import annotations

import json
from pathlib import Path

from .score import RUN, ROOT, TRUTH, REFERENCE, read, require, sha, old
from V3.continuity import identity_eval as ids
from V3.occlusion.evidence import probe
from V3.reentry.identity import FROZEN, RULES, measure, summary

VERDICT = REFERENCE / 'verdict.json'
ANCHOR_ID = REFERENCE.parent / 'identity/anchor.json'
REVIEW = RUN.parent / 'v3-occlusion-20261214/evidence/daylight.json'
PINNED = {
    **FROZEN, VERDICT: '4ffe0e6053f648488b5e62f22d2b9a8ff729f1a57bfcea233e228fc6e93944ca',
    ANCHOR_ID: 'a60ddd3f8ff189d75581f46a6530386b2ae5b137848c1d0f500390f6238f08e3',
    REVIEW: '0535cacfd8646600eac2a70b0f47e2c1a9a805838ce549f937ab1fa024ac575f',
    ROOT/'V3/reentry/verdict.py': '0cc8513a48c81042cad4452426bcfef168692fe78e27fa72c74fd2d99b8e03e4',
    ROOT/'V3/reentry/identity.py': '39eb136c500790e068301a7466da695f97fddf767fc1d5ede448357ae3adc309',
    ROOT/'V3/occlusion/evidence.py': '092c358330e821f76e9a9cd4a58f5c8b7bfad459661da4fd41ea38f5cfdf619b',
}


def partial_visibility(rows):
    hits = []
    for key, case in read(REVIEW)['cases'].items():
        for time in case['late']:
            matched = probe(time['boxes'], rows[key]['predictions'][time['t_ds']-1])
            hits.extend(dict(key=key, t_ds=time['t_ds'], track=o['track'], hit=matched.get(o['track']))
                        for o in time['boxes'] if o['state'] == 'P')
    require(len(hits) == 6, 'changed partial-visibility review')
    return dict(matched=sum(h['hit'] is not None for h in hits), observations=hits,
                source_sha256=sha(REVIEW))


def audit(pack):
    for path, expected in PINNED.items():
        require(sha(path) == expected, f'changed association input {path}')
    require(ids.PROTOCOL == read(ids.RUN/'identity/protocol.json'), 'protocol changed')
    truth = read(TRUTH)['windows']
    stable = read(ids.RUN/'vehicles/stable-boxes.json')['windows']
    normal, reviewed = [], []
    rows = {r['key']:r for r in pack['windows']}
    for k, w in rows.items():
        require(w['truth_sha256'] == truth[k]['digest'], 'changed truth for ' + k)
        real = ids.boxes(truth[k])
        control = ids.boxes(stable[k])
        pred = ids.boxes(dict(frames=w['predictions']))
        normal.append(measure(w, real, pred, control, w['vehicle']))
        boxes, paths = ids.review_paths(k)
        if paths:
            reviewed.append(measure(w, boxes, pred, control, paths=paths))
    groups = {}
    for label, group in pack['groups'].items():
        result = summary([r for r in normal if r['key'] in group['keys']])
        for actual, f in ((result['detection'],'all_frames'), (result['late']['detection'],'late'),
                          (result['end'],'end')):
            require(all(actual[q] == group[f][q] for q in ('real','matched','predicted','route_mean','precision')),
                    'vehicle scores drift ' + label + '/' + f)
        groups[label] = result
    right = set(pack['groups']['large_right']['keys'])
    review = dict(summary=summary(reviewed, True), large_right=summary([w for w in reviewed if w['key'] in right], True),
                  windows=reviewed)
    g = groups['large_right']
    require((len(normal),len(right),g['routes'],g['pooled']['real_pairs'],g['late']['pooled']['real_pairs'],
             g['detection']['real'],g['late']['detection']['real'],g['end']['real'],
             review['summary']['pooled']['real_pairs'],review['large_right']['pooled']['real_pairs']) ==
            (47,5,4,81,37,115,60,14,42,28), 'fixed association denominator')
    vis = partial_visibility(rows)
    if pack['arm'] == 'anchor':
        ref = read(ANCHOR_ID)
        require(all(groups[k] == v for k,v in ref['groups'].items())
                and json.loads(json.dumps(review)) == ref['review']
                and vis == read(VERDICT)['partial_review'], 'archived V3 association drift')
    paths = [*PINNED, Path(__file__).resolve(), RUN/pack['arm']/'score47.json']
    return dict(arm=pack['arm'], protocol={k:v for k,v in RULES.items() if k != 'IDs'},
                scope='Fixed output-only matching. Historical track IDs are not identity ground truth. '
                      'Review boxes are pre-existing estimates and can be detector-informed.',
                groups=groups, review=review, partial_review=vis, windows=normal,
                sha256={str(p.relative_to(ROOT)):sha(p) for p in paths})


def legacy(pack, report):
    """Recompute the frozen 27 checks, plus the disjoint V3 pixel invariant."""
    reference = read(VERDICT)
    old_stable = read(ids.RUN/'stable/metrics.json')
    y = reference['values']['stable']
    smooth = reference['values']['smooth']['regions']
    g = report['groups']['large_right']
    right = pack['groups']['large_right']
    turns = pack['groups']['curves']
    curve_keys = set(turns['keys'])
    bykey = {w['key']:w for w in pack['windows']}
    rows = [w for w in old_stable['windows'] if w['key'] in curve_keys and w['stats']['stable']]
    missing = [w['key'] for w in rows if not bykey[w['key']]['stats']]
    common = [w for w in rows if w['key'] not in missing]
    pairing = old.paired(common, lambda w: dict(trial=bykey[w['key']]['stats'], stable=w['stats']['stable']))
    yaw = pairing['route_mean']
    late = g['late']['detection']
    end = g['end']
    continuity = g['late']['pooled']['continuous_pairs']
    hard = bykey['curve-01']['vehicle'][7]['right_vehicle']['generated_best_iou']
    c = y['regions']['curves']
    checks = {f'{n}_{m}':t[m] > y[n][m] for n,t in [('late',late), ('end',end)] for m in ('matched','route_mean')}
    checks.update(
        late_precision=late['precision'] is not None and late['precision'] >= y['late']['precision'],
        recall=g['detection']['route_mean'] >= y['vehicle']['route_mean'], hard=hard >= .5,
        lpips=turns['images']['lpips'] <= c['images']['lpips'],
        ssim=turns['images']['ssim'] >= c['images']['ssim'],
        yaw=bool(yaw) and yaw['trial']['tracking_mae_deg'] <= yaw['stable']['tracking_mae_deg'],
        coverage=not missing,
        full_outside=turns['outside']['mae'] <= c['full']['mae'],
        late_outside=turns['late_outside']['mae'] < c['late']['mae'],
        right_outside=right['late_outside']['mae'] < y['regions']['large_right']['late']['mae'],
        more_end=end['matched'] > 5, strict_end=right['end']['strict'] > 2, more_late=late['matched'] > 20,
        late_accuracy=late['precision'] is not None and late['precision'] >= 20/51,
        continuity=continuity >= 10,
        right_color=right['late_outside']['mae'] < smooth['large_right']['late']['mae'],
        right_edges=right['late_outside']['gradients'] < smooth['large_right']['late']['gradients'],
        turn_color=turns['late_outside']['mae'] <= smooth['curves']['late']['mae'],
        arrival_end=end['matched'] > 6, arrival_late=late['matched'] > 26,
        strict_retention=right['end']['strict'] >= 4, pair_retention=continuity >= 16,
        partial_visibility=report['partial_review']['matched'] > 1)
    require(len(checks) == 27 and checks.keys() == reference['checks'].keys(), 'legacy protocol')
    changed = [w['key'] for w in old_stable['windows'] if w['key'] not in old_stable['active']
               and w['rgb_sha256'] != bykey[w['key']]['rgb_sha256']]
    require(len(old_stable['keys'])-len(old_stable['active']) == 40, 'legacy pixel denominator')
    if pack['arm'] == 'anchor':
        require(checks == reference['checks'] and not changed, 'failed to reconstruct V3 legacy checks')
    return dict(checks=checks, count_passed=sum(checks.values()), failed=[k for k,v in checks.items() if not v],
                unchanged_of_40=40-len(changed), changed=changed, retained_pixels=not changed,
                equivalent_pass=all(checks.values()) and not changed, hard_iou=hard,
                common_angles=pairing, missing_angles=missing, original_verdict_sha=sha(VERDICT))
