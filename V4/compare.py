"""Recompute paired V4 comparisons and the locked development metrics.
python3 -B -m V4.compare [--check] [--zero-only]
Use after V4.score for all included arms. Never imports training or generation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .score import (RUN, ROOT, JOINT, TRUTH, REFERENCE, ARMS, ANCHOR,
                    ANCHOR_SHA, digest, np, old, pixels, prior, read, require, sha, write,
                    canonical)
from . import vehicle
from V3.official import compare as previous

PLAN = ROOT/'V4/PLAN.md'
PINNED = {**prior.FROZEN, ANCHOR:ANCHOR_SHA,
          PLAN:'fa063bde08e0eacaa9ada42c549e9a508e17a42eb35b1ef596fad5a6f2ee7380',
          ROOT/'V3/official/compare.py':'81aa49e4010c95ec5bfdbafd388b2862abb0911cad146d3739223fa7c84dabca',
          ROOT/'V3/official/score_audit.py':'3b613809cec7f8d1d3d3a5cd1142ada3ee78eadf96c03869ea165903bdd0fad5'}


def inputs(arm, base):
    path = RUN/arm/'score47.json'
    pack = read(path)
    require(pack['arm'] == arm and len(pack['windows']) == len(set(pack['keys'])) == 47
            and pack['keys'] == base['keys'] == [w['key'] for w in pack['windows']]
            and pack['noncausal'] is False, 'changed scope ' + arm)
    require(all(sha(ROOT/k) == v for k,v in pack['sources'].items()), 'scoring dependencies ' + arm)
    index = None if arm == 'anchor' else read(RUN/(arm+'-47.json'))
    if index is not None:
        require(index['arm'] == arm and len(index['keys']) == 47
                and set(index['keys']) == set(index['records']) == set(base['keys']), 'generation keys')
    return pack, index


def controls(arm, folder, meta, prev):
    """Read-only consistency checks on recorded generation evidence, not a second GPU pass."""
    key = meta['key']
    trace, ref = meta['trace'], prev['trace']
    a, b = trace['shared'], ref['shared']
    driver = read(folder/'driver.json')['shared']
    require(all(meta[k] == prev[k] for k in ('input_sha256','wide_sha256','history','draft_sha256','seed'))
            and meta['driver_sha256'] == sha(folder/'driver.json'), key + ' changed history/draft')
    require(all(trace[k] == ref[k] for k in ('camera_hashes','target_c2w_m','clip_sha256','noise_sha256','method'))
            and trace['direct_decode'], key + ' changed camera, sampler, noise or decoder contract')
    require(all(a[k] == b[k] for k in ('source_initial_sha','feature_used','depth_sha256','shared_sha256','mask_counts'))
            and a['same_storage'] and a['shared_sha256'] == a['feature_used'] == driver['sha256']
            and a['call'] == driver['call'] and a['source_initial_sha'] == trace['source_sha256'],
            key + ' non-matching feature or native video code')
    controller = trace['control']
    require(controller['visual_shape']==[2,384,16,28] and controller['geometry_shape']==[2,52,16,28]
            and controller['target_shape']==[2,1536,16,28], key + ' control shapes')
    gate_path = folder/'gate.npy'
    weights = np.load(gate_path,allow_pickle=False)
    require(weights.shape == (2,1,16,28) and np.isfinite(weights).all()
            and weights.min() >= 0 and weights.max() <= 1
            and abs(float(weights.mean())-controller['gate_mean']) < 1.e-5,
            key + ' gate/metadata mismatch')
    if arm == 'zero':
        require(controller['changed'] == controller['rms'] == controller['maximum'] == 0,
                key + ' nonzero control in zero baseline')
    else:
        require(0 < controller['changed'] <= np.prod(controller['target_shape'])
                and 0 < controller['rms'] <= controller['maximum'] <= .200001,
                key + ' no effective update or excessive update')
    timing = meta['seconds']
    require(abs(timing['total']-timing['observed_pipeline']-timing['detector_cpu']) < 1.e-7,
            key + ' wall clock scope')
    return dict(visual_sha256=a['visual_sha256'],geometry_sha256=a['geometry_sha256'],
                native_sha256=trace['source_sha256'],latent_sha256=trace['latent_sha256'],
                changed=controller['changed'],rms=controller['rms'],maximum=controller['maximum'],
                gate_mean=controller['gate_mean'],gate_file_sha=sha(gate_path))


def recompute(base, packs, manifests):
    """Independent RGB, target, IoU assignment, angle, driver and mask checks."""
    truth = read(TRUTH)['windows']
    rows = []
    for i,w in enumerate(base['windows']):
        key = w['key']
        frozen = REFERENCE/key
        prev = read(frozen/'result.json')
        target = pixels(JOINT/'truth'/(key+'.npy'))
        require(digest(target) == w['truth_sha256'] == truth[key]['digest']
                and digest(target[0]) == w['input_sha256'] and truth[key]['route'] == w['route'], key)
        mask_sha = sha(frozen/'masks.npz')
        require(mask_sha == base['files_sha256'][key]['masks.npz'] and
                sha(frozen/'driver.json') == base['files_sha256'][key]['driver.json'], 'reference files ' + key)
        with np.load(frozen/'masks.npz', allow_pickle=False) as f:
            mask = {k:f[k] for k in ('outside','void')}
        packet = dict(key=key, route=w['route'], cutoff=w['cutoff'], steps=w['method']['steps'],
                      trajectory=w['trajectory'], images={}, rgb={}, controls={})
        for arm, report in packs.items():
            path = frozen if arm == 'anchor' else RUN/arm/key
            row = report['windows'][i]
            meta = read(path/'result.json')
            rgb = pixels(path/'rgb.npy')
            require(digest(rgb) == meta['rgb_sha256'] == row['rgb_sha256']
                    and sha(path/'result.json') == row['result_sha256']
                    and row['mask_sha256'] == mask_sha and row['seconds'] == meta['seconds'],
                    'changed prediction ' + arm + '/' + key)
            if arm == 'anchor':
                require(row['rgb_sha256'] == w['rgb_sha256'], 'changed V3 prediction ' + key)
            else:
                idx = manifests[arm]
                packet['controls'][arm] = controls(arm,path,meta,prev)
                require(meta['arm'] == arm and meta['seed'] == 17 and meta['noncausal'] is False
                        and meta['code'] == idx['code'] and row['result_sha256'] == idx['records'][key]
                        and meta['steps'] == packet['steps']
                        and meta['target_c2w_m'] == prev['trace']['target_c2w_m']
                        and sha(path/'driver.json') == row['driver_sha256']
                        and canonical(path/'driver.json') == canonical(frozen/'driver.json'), 'driver, target, steps ' + key)
            packet['images'][arm] = previous.extract(row, w, rgb, target, mask, truth[key])
            packet['rgb'][arm] = row['rgb_sha256']
        if 'v4' in packet['controls']:
            x,y = packet['controls']['zero'],packet['controls']['v4']
            require(all(x[k] == y[k] for k in ('visual_sha256','geometry_sha256','native_sha256')),
                    key + ' changed controller input')
        rows.append(packet)
    return rows


def angles(rows, arms):
    fields = previous.ANGLES
    valid = [w for w in rows if all(w['images'][a][fields[0]] is not None for a in arms)]
    return old.paired(valid, lambda w:{a:{f:w['images'][a][f] for f in fields} for a in arms})


def compare(controls, rowset, first, second):
    cases = dict(anchor=controls[first],trial=controls[second])
    require(all(cases['anchor'][k] == cases['trial'][k] for k in ('protocol','environment','lpips','detector')),
            'different scoring methods')
    windows = [dict(key=w['key'],route=w['route'],cutoff=w['cutoff'],
                    anchor_steps=w['steps'], trial_steps=w['steps'],
                    same_rgb=w['rgb'][first]==w['rgb'][second],
                    anchor=w['images'][first],trial=w['images'][second]) for w in rowset]
    groups = {}
    for group in previous.SCOPE:
        pair = {side:pack['groups'][group] for side,pack in cases.items()}
        a,b = pair['anchor'], pair['trial']
        if first != 'anchor':
            # V3 reports only the intersection with anchor. Compute this pair
            # from its own valid tracks, never substituting a third arm.
            rows = [w for w in windows if w['key'] in a['keys'] and all(
                    w[k]['tracking_mae_deg'] is not None for k in pair)]
            common = old.paired(rows, lambda w:{key:{q:w[key][q] for q in previous.ANGLES} for key in pair})
            pair['trial'] = dict(b, angle=dict(b['angle'], common=common))
        groups[group] = previous.group(group,pair,windows,cases)
    files = (Path(__file__).resolve(),RUN/first/'score47.json',RUN/second/'score47.json',*PINNED)
    return dict(anchor=first, trial=second, groups=groups, windows=windows,
                sources={str(p.relative_to(ROOT)):sha(p) for p in files},
                rules='Anchor column labels the named first arm, trial labels the second. '
                      'Delta = second minus first. Equal weights per frame, window, trip. '
                      'Angles use jointly measurable windows per pair. Mask support is frozen to V3. '
                      'Recomputed MAE, PSNR, color error, IoU matching and angle summaries. '
                      'Reused detector outputs, LPIPS, SSIM, gradients and optical tracks.')


def checks(comp):
    curves = comp['groups']['curves']
    m = curves['by_metric']
    angle = m['tracking_mae_deg']
    return dict(lpips=m['lpips']['delta'] < 0, ssim=m['ssim']['delta'] >= 0,
                late_outside=m['late_outside_mae']['delta'] <= 0,
                yaw=angle['delta'] is not None and angle['delta'] <= 0,
                coverage=not curves['angle_coverage']['lost'])


def verdict(packs, rows, associations, comparisons):
    ids = associations['v4']['groups']['large_right']
    g = packs['v4']['groups']['large_right']
    a = comparisons['compare-v4']
    tests = dict(vs_anchor=checks(a), vs_zero=checks(comparisons['compare-v4-vs-zero']),
                 absolute=dict(original_lpips=a['groups']['original']['by_metric']['lpips']['delta'] < 0,
                               end=g['end']['matched'] >= 7, strict_end=g['end']['strict'] >= 5,
                               late=g['late']['matched'] >= 30, continuity=ids['late']['pooled']['continuous_pairs'] >= 19))
    failed = [k+'/'+name for k,t in tests.items() for name,passed in t.items() if not passed]
    cohorts = {}
    for label, data in packs['anchor']['groups'].items():
        subset = [w for w in rows if w['key'] in data['keys']]
        groups = {k:pack['groups'][label] for k,pack in packs.items()}
        cohorts[label] = dict(windows=len(subset),routes=data['routes'],joint_angles=angles(subset,ARMS),
            heading_and_positions_unchanged=old.paired(subset, lambda w:w['trajectory']),
            by_arm={k:dict(images=g['images'],latency_s=g['latency_s'],angle_windows=g['angle']['valid_windows'],
                           late_outside_mae=g['late_outside']['mae'],
                           vehicles_late=associations[k]['groups'][label]['late']['pooled'],
                           vehicles_end=g['end']['matched'], strict_end=g['end']['strict']) for k,g in groups.items()})
    files = [Path(__file__).resolve(),*PINNED,*(RUN/(a+'.json') for a in comparisons),
             *(RUN/'identity'/(a+'.json') for a in ARMS)]
    return dict(plan_sha256=sha(PLAN),checks=tests,failed=failed,performance_pass=not failed,
                controls={row['key']:row['controls'] for row in rows},
                latent_changes=sum(w['controls']['v4']['latent_sha256'] != w['controls']['zero']['latent_sha256'] for w in rows),
                legacy={a:vehicle.legacy(packs[a],associations[a]) for a in ARMS},
                driver_matches_V3={a:len(rows) for a in ('zero','v4')},
                notes='V4 development comparison only. No claim of release eligibility. '
                      'Old V3 pixel guard is additional to 27 legacy metrics. '
                      'All 47 driver records matched after checking and removing process-local counters and wall clock. '
                      'Trajectory metrics reused from the same frozen V3 predictions. '
                      'The joint angle table uses the 3-way intersection. Gates use pairwise support.',
                groups=cohorts, sha256={str(p.relative_to(ROOT)):sha(p) for p in files})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check', action='store_true')
    cli.add_argument('--zero-only', action='store_true')
    args = cli.parse_args()
    for p,h in PINNED.items():
        require(sha(p) == h, 'evidence changed ' + str(p))
    base = read(REFERENCE/'metrics.json')
    packs, indices, associations = {}, {}, {}
    for arm in ARMS[:2] if args.zero_only else ARMS:
        packs[arm], indices[arm] = inputs(arm,base)
    rows = recompute(base,packs,indices)
    for arm, pack in packs.items():
        associations[arm] = vehicle.audit(pack)
        write(RUN/'identity'/(arm+'.json'),associations[arm],args.check)
        r = associations[arm]['groups']['large_right']
        print(arm, 'late pairs',r['late']['pooled']['continuous_pairs'],'/37, late hits',
              r['late']['pooled']['matched_boxes'],'/60, end',r['end']['matched'],'/14')
    comparisons = {}
    pairs = [('anchor','zero')] if args.zero_only else [('anchor','zero'),('anchor','v4'),('zero','v4')]
    for first,second in pairs:
        name = 'compare-'+second+('' if first == 'anchor' else '-vs-'+first)
        comparisons[name] = compare(packs,rows,first,second)
        write(RUN/(name+'.json'), comparisons[name], args.check)
        print(name, checks(comparisons[name]))
    if not args.zero_only:
        v = verdict(packs,rows,associations,comparisons)
        write(RUN/'verdict.json', v, args.check)
        print('development performance', v['performance_pass'], v['failed'])
        for a,x in v['legacy'].items():
            print(a, x['count_passed'], '/27, unchanged',x['unchanged_of_40'],'/40')


if __name__ == '__main__':
    main()
