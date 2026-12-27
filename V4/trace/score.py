"""Post-forecast CPU scoring for one or more 47-window V4 trace arms.

python3 -B -m V4.trace.score NAME [NAME ...] [--wait 1800]
python3 -B -m V4.trace.score NAME [NAME ...] --check [--rescore]

Reads RUN/NAME/KEY/{result.json,driver.json,rgb.npy} and RUN/NAME-47.json.
The --check mode recomputes the paired audit. --rescore additionally repeats
LPIPS, SSIM, detection and optical tracking from uncompressed forecasts.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
from statistics import median
from unittest.mock import patch

from V4 import compare, score, vehicle
from V4.region import score as region
from V4.score import REFERENCE, ROOT, RUN as OLD, read, require, sha, write

RUN = ROOT/'runs/v4-trace-20261214'
SCRIPT = Path(__file__).resolve()
PLAN = SCRIPT.with_name('PLAN.md')
BASES = ('anchor','zero','region')
PIN = {
    **region.PIN,
    PLAN:'b4c0159e5aeec112163988b1a3a63af330f2f26b573df32ef6fabe10bb913268',
    ROOT/'V4/region/score.py':'d041a3d749fc4cad6edcdcdb2143fdbd82895624f3de6eefe2edb11ce0beddc7',
    region.RUN/'region/score47.json':'3705f47c8fea3eca67da7024966a6bb72ca6423a9c9b148eab829723476ebe4d',
    region.RUN/'verdict.json':'64d5bee05db91a695a151bff68367c61d0eb5f3308937939a4e62ebf61cde4f3',
}


class Roots:
    """Read old reference outputs in place. Scope resolution to the current arm."""
    def __init__(self,name):
        self.roots = {'anchor':OLD,'zero':OLD,'region':region.RUN,name:RUN}

    def __truediv__(self,key):
        return self.roots[key.removesuffix('-47.json')]/key


def controls(arm,folder,meta,prev):
    if arm in BASES:
        return region.controls(arm,folder,meta,prev)
    key = meta['key']
    trace,ref = meta['trace'],prev['trace']
    shared = trace['shared']
    driver = read(folder/'driver.json')['shared']
    require(meta['stage']=='causal V4' and meta['driver_sha256']==sha(folder/'driver.json')
            and all(meta[f]==prev[f] for f in ('input_sha256','wide_sha256','history','seed')),
            key+' different replay')
    require(all(trace[f]==ref[f] for f in ('camera_hashes','target_c2w_m','noise_sha256',
                                             'method','clip_sha256')),key+' changed sampling conditions')
    require(all(shared[f]==ref['shared'][f] for f in ('feature_used','depth_sha256','shared_sha256'))
            and shared['same_storage'] and shared['shared_sha256']==shared['feature_used']==driver['sha256']
            and shared['call']==driver['call'],key+' broken shared encoding')
    require(trace['direct_decode'] is True and meta['steps']==trace['method']['steps'],key+' decoder or steps')
    s = meta['seconds']
    require(abs(s['total']-s['observed_pipeline']-s['detector_cpu'])<1e-7
            and s['observed_pipeline']>0 and s['detector_cpu']==prev['seconds']['detector_cpu'],
            key+' timing scope')
    return dict(native_sha256=shared['source_initial_sha'],source_sha256=trace['source_sha256'],
                latent_sha256=trace['latent_sha256'],direct_decode=trace['direct_decode'],
                source_unmodified=trace['source_sha256']==shared['source_initial_sha'],
                same_native=shared['source_initial_sha']==ref['shared']['source_initial_sha'],
                same_draft=meta['draft_sha256']==prev['draft_sha256'])


def evaluate(name,wait,check):
    with patch.object(score,'RUN',RUN), patch.object(score,'ARMS',(*BASES,name)):
        pack = score.evaluate(name,wait)
    pack['sources'].update({str(f.relative_to(ROOT)):sha(f) for f in (SCRIPT,PLAN)})
    write(RUN/name/'score47.json',pack,check)


def pair(name):
    base = read(REFERENCE/'metrics.json')
    packs,indices = {},{}
    with patch.object(compare,'RUN',Roots(name)), patch.object(compare,'controls',controls):
        for arm in (*BASES,name):
            packs[arm],indices[arm] = compare.inputs(arm,base)
        # compare.recompute checks paired raw frames, masks, target, seed, sampled
        # step counts, detector assignments and canonicalized driver records.
        rows = compare.recompute(base,packs,indices)
        pairs = {k:compare.compare(packs,rows,k,name) for k in BASES}
    require(len(rows)==47 and sum(w['steps']==4 for w in rows)==7,'wrong sampler scope')
    require(all(w['controls'][name]['same_native'] and w['controls'][name]['same_draft']
                for w in rows),'native WAN source or draft drift')
    return packs,rows,pairs


def compatibility(packs):
    """Prove that the old 40-window pixel rule precludes strict LPIPS improvement."""
    stable = read(vehicle.ids.RUN/'stable/metrics.json')
    protected = set(stable['keys'])-set(stable['active'])
    original = set(packs['anchor']['groups']['original']['keys'])
    anchor = {w['key']:w['rgb_sha256'] for w in packs['anchor']['windows']}
    check = [w['key'] for w in stable['windows']
             if w['key'] in protected and w['rgb_sha256']==anchor[w['key']]]
    lost = sorted(protected.intersection(packs['anchor']['groups']['curves']['angle']['failed'])
                  .difference(packs['zero']['groups']['curves']['angle']['failed']))
    require(len(check)==len(protected)==40 and len(original)==23 and original<=protected,
            'changed old protection set')
    return dict(protected_keys=check,original_protected=sorted(original),
                protected_lost_coverage_vs_zero=lost,simultaneous_pass_possible=False,
                reason='All 23 original V3 anchor predictions match protected stable RGB. '
                       'Identical outputs force equal LPIPS on this cohort, while V4 requires strict reduction. '
                       'Protected V3 windows with failed angle tracking but valid zero angles also '
                       'cannot regain coverage without a pixel change under the same tracker.')


def cohorts(name,packs,rows,ids,prior):
    result = {}
    for label,baseline in packs['anchor']['groups'].items():
        g = packs[name]['groups'][label]
        require(g['keys']==baseline['keys'],'cohort drift '+label)
        selected = [w for w in rows if w['key'] in g['keys']]
        arms = {k:prior['groups'][label]['by_arm'][k] for k in BASES}
        arms[name] = dict(images=g['images'],latency_s=g['latency_s'],angle_windows=g['angle']['valid_windows'],
                          late_outside_mae=g['late_outside']['mae'],vehicles_late=ids['groups'][label]['late']['pooled'],
                          vehicles_end=g['end']['matched'],strict_end=g['end']['strict'])
        result[label] = dict(windows=len(selected),routes=g['routes'],by_arm=arms,
                             joint_angles=compare.angles(selected,(*BASES,name)),
                             heading_and_positions_unchanged=prior['groups'][label]['heading_and_positions_unchanged'])
    return result


def report(name,check):
    packs,rows,pairs = pair(name)
    prior = read(region.RUN/'verdict.json')
    with patch.object(vehicle,'RUN',RUN):
        ids = vehicle.audit(packs[name])
    ident = RUN/name/'identity.json'
    write(ident,ids,check)
    groups = cohorts(name,packs,rows,ids,prior)
    # Reuse the exact five checks vs anchor and zero plus the five absolute
    # requirements. The region comparison stays diagnostic.
    with patch.object(region,'BASES',BASES), patch.object(region,'TRIAL',name):
        tests,failed = region.locked_checks(pairs,groups)
    legacy = vehicle.legacy(packs[name],ids)
    conflict = compatibility(packs)
    require(not (legacy['retained_pixels'] and tests['absolute']['original_lpips']),'contradictory score')
    times = [w['seconds'] for w in packs[name]['windows']]
    common = set.intersection(*(set(t) for t in times))
    stages = {k:median(t[k] for t in times) for k in sorted(common)
              if all(type(t[k]) in (int,float) for t in times)}
    trace = {w['key']:w['controls'][name] for w in rows}
    paths = [SCRIPT,*PIN,ident,RUN/f'{name}-47.json',RUN/name/'score47.json']
    result = dict(arm=name,plan_sha256=sha(PLAN),checks=tests,failed=failed,performance_pass=not failed,
                  controls=trace,unchanged_source=sum(c['source_unmodified'] for c in trace.values()),
                  legacy={**{k:prior['legacy'][k] for k in BASES}, name:legacy},
                  compatibility=conflict,driver_matches_V3={k:len(rows) for k in (*BASES,name)},
                  groups=groups,comparisons=pairs,stage_medians_s=stages,
                  sha256={str(f.relative_to(ROOT)):sha(f) for f in paths},
                  notes='Frozen 47 development windows. Performance tests vs V3 anchor and V4 zero plus '
                        'absolute targets. Region comparison is diagnostic. Joint angles use all four arms. '
                        'Gates use paired angular support. The V3 legacy checks and protected RGB are separate. '
                        'Controller mechanics and end-to-end timing need separate audits. No independent test trips.')
    write(RUN/name/'verdict.json',result,check)
    g = groups['large_right']['by_arm'][name]
    hit = g['vehicles_late']
    print(name,'late',hit['matched_boxes'],'/60 continuous',hit['continuous_pairs'],'/37 end',
          g['vehicles_end'],'/14 strict',g['strict_end'],'/14')
    print('failed',failed)
    print('legacy',legacy['count_passed'],'/27 unchanged',legacy['unchanged_of_40'],'/40')
    print('latency',groups['all']['by_arm'][name]['latency_s'])
    print('curves',groups['curves']['by_arm'][name]['images'])
    print('curves late outside',groups['curves']['by_arm'][name]['late_outside_mae'])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('names',nargs='+')
    cli.add_argument('--wait',type=int,default=0)
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--rescore',action='store_true')
    args = cli.parse_args()
    for p,h in PIN.items():
        require(sha(p)==h,'pinned dependency drift '+str(p))
    for name in args.names:
        require(re.fullmatch('[A-Za-z][A-Za-z0-9_-]*',name) and name not in (*BASES,'draft'),
                'invalid trial name '+name)
        if not args.check or args.rescore:
            evaluate(name,args.wait,args.check)
        report(name,args.check)


if __name__=='__main__':
    main()
