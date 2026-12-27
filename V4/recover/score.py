"""CPU-only V4 recovery comparisons against adaptive, region, zero and V3.

python3 -B -m V4.recover.score NAME [NAME ...] [--wait 1800] [--partial]
python3 -B -m V4.recover.score NAME [NAME ...] --check [--rescore]

Seven-window diagnostics need only rgb.npy. With result.json and driver.json,
check provenance and report the recorded timings. Only the 47-window replay
with a sealed NAME-47.json manifest is eligible for the original gates.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import platform
import re
from statistics import median
import time
from unittest.mock import patch

from V4 import score, compare, vehicle
from V4.score import (ROOT, REFERENCE, ANCHOR, JOINT,
                      digest, np, old, pixels, prior, read, require, sha, write)
from V4.region import score as region
from V4.trace import score as previous
from . import stages
from .stages import RUN, PLAN, ADAPT

SCRIPT = Path(__file__).resolve()
BASES = (*previous.BASES,'adaptive')
PIN = {**previous.PIN,**stages.PIN,
       ROOT/'V4/trace/score.py':'b9d83eb06281fc49e3420f990027fd6007e1f243063ea92604777b477ac003a4'}


class Roots(previous.Roots):
    def __init__(self,name):
        super().__init__(name)
        self.roots.update(adaptive=ADAPT.parent)
        self.roots[name] = RUN


def controls(arm,folder,meta,prev):
    if arm in BASES:
        return previous.controls(arm,folder,meta,prev)
    key = meta['key']
    trace,ref = meta['trace'],prev['trace']
    shared = trace['shared']
    driver = read(folder/'driver.json')['shared']
    require(meta['stage']=='causal V4' and meta['driver_sha256']==sha(folder/'driver.json')
            and all(meta[f]==prev[f] for f in ('input_sha256','wide_sha256','history','seed'))
            and max(meta['history'])==meta['cutoff'],key+' changed history')
    require(all(trace[f]==ref[f] for f in ('camera_hashes','target_c2w_m','noise_sha256','clip_sha256'))
            and all(trace['method'][f]==ref['method'][f] for f in ('steps','times')),
            key+' changed sampling conditions')
    require(all(shared[f]==ref['shared'][f] for f in ('feature_used','depth_sha256','shared_sha256'))
            and shared['same_storage'] and shared['shared_sha256']==shared['feature_used']==driver['sha256']
            and shared['call']==driver['call'],key+' broken shared encoding')
    require(trace['direct_decode'] is True and meta['steps']==trace['method']['steps']
            and trace['source_sha256']==shared['source_initial_sha']
            and all(re.fullmatch('[0-9a-f]{64}',h) for h in
                    (trace['source_sha256'],trace['latent_sha256'],meta['draft_sha256'])),
            key+' decoder, sampler, or raw source changed')
    draft = folder/'draft.npy'
    if draft.exists():
        require(digest(pixels(draft))==meta['draft_sha256'],key+' draft evidence drift')
    s = meta['seconds']
    require(abs(s['total']-s['observed_pipeline']-s['detector_cpu'])<1e-7
            and s['observed_pipeline']>0 and s['detector_cpu']>=prev['seconds']['detector_cpu'],
            key+' timing scope')
    return dict(native_sha256=shared['source_initial_sha'],source_sha256=trace['source_sha256'],
                latent_sha256=trace['latent_sha256'],direct_decode=True,source_unmodified=True,
                same_native=shared['source_initial_sha']==ref['shared']['source_initial_sha'],
                same_draft=meta['draft_sha256']==prev['draft_sha256'])


def evidence():
    return {str(p.relative_to(ROOT)):sha(p) for p in (SCRIPT,stages.SCRIPT,*PIN)}


def paired_timing(rows, adaptive):
    def summary(values):
        require(all(math.isfinite(x) and x>=0 for x in values),'invalid time')
        return dict(old.timing(values),windows=len(values),within_horizon=sum(x<.8 for x in values))
    out = {}
    for field in ('total','flashrender','wan_decode','source','observation_uve_drive','detector_cpu'):
        if not all(w.get('seconds') and field in w['seconds'] for w in rows):
            continue
        a = [adaptive[w['key']]['seconds'][field] for w in rows]
        b = [w['seconds'][field] for w in rows]
        out[field] = dict(adaptive=summary(a),trial=summary(b),delta_median=median(b)-median(a),
                          median_paired_delta=median(y-x for x,y in zip(a,b,strict=True)),
                          faster=sum(y<x for x,y in zip(a,b,strict=True)))
    return out


def compare_adaptive(rows):
    base = {w['key']:w for w in read(ADAPT/'score47.json')['windows']}
    valid = [w for w in rows if w['stats'] and base[w['key']]['stats']]
    common = old.paired(valid,lambda w:dict(trial=w['stats'],adaptive=base[w['key']]['stats']))
    lost = [w['key'] for w in rows if base[w['key']]['stats'] and not w['stats']]
    regained = [w['key'] for w in rows if w['stats'] and not base[w['key']]['stats']]
    angles = common['route_mean']
    checks = dict(coverage=not lost,yaw=bool(angles) and
                  angles['trial']['tracking_mae_deg']<=angles['adaptive']['tracking_mae_deg'])
    images = old.paired(rows,lambda w:dict(trial=w['images']['mean'],adaptive=base[w['key']]['images']['mean']))
    means = images['route_mean']
    checks.update(lpips=means['trial']['lpips']<=means['adaptive']['lpips'],
                  ssim=means['trial']['ssim']>=means['adaptive']['ssim'])
    a = prior.zones([base[w['key']] for w in rows],'trial')
    b = prior.zones(rows,'trial')
    checks['late_outside'] = None if a['mae'] is None else b['mae']<=a['mae']
    return dict(common_angles=common,lost=lost,recovered=regained,images=images,
                late_outside=dict(adaptive=a,trial=b),non_regression=checks,
                latency_s=paired_timing(rows,base))


def partial_group(rows):
    return dict(keys=[w['key'] for w in rows],windows=len(rows),routes=len(set(w['route'] for w in rows)),
                images=old.paired(rows,lambda w:w['images']['mean'])['route_mean'],
                angle=old.paired([w for w in rows if w['stats']],lambda w:w['stats']),
                late_outside=prior.zones(rows,'trial'),all_frames=prior.vehicle_summary(rows),
                late=prior.vehicle_summary(rows,4),end=prior.vehicle_summary(rows,7),
                vs_adaptive=compare_adaptive(rows))


def partial(name,wait):
    """Diagnostics only. Compute metrics from actual RGB without inserting dummy times."""
    deadline = time.monotonic()+wait
    base,sources = prior.controls(True)
    sources.update(evidence())
    reference = read(ANCHOR)
    frames = {w['key']:w for w in reference['windows']}
    base_rows = {w['key']:w for w in base['windows']}
    wanted = reference['groups']['large']['keys']
    right = set(reference['groups']['large_right']['keys'])
    require(len(wanted)==7 and len(right)==5,'changed diagnostic groups')
    replay,track = old.metrics()
    track.cv2.setNumThreads(1)
    lp,version = old.perceptual()
    detector = score.vehicle_detector.Detector(threads=2)
    env = dict(device='CPU',python=platform.python_version(),numpy=np.__version__,
               torch=replay.torch.__version__,opencv=track.cv2.__version__)
    require(detector.info==reference['detector'] and env==reference['environment']
            and version==reference['lpips'] and lp is not None, 'CPU scoring environment drift')
    measurements,identities = {},{}
    for k in wanted:
        folder = RUN/name/k
        path = folder/'rgb.npy'
        while not path.is_file() or ((folder/'driver.json').exists() and not (folder/'result.json').exists()):
            score.pause(deadline,'missing RGB '+k)
        raw = pixels(path)
        row,identity = stages.measure_rgb(frames[k],raw,detector)
        row['seconds'] = None
        files = [path]
        if (folder/'result.json').is_file():
            meta = read(folder/'result.json')
            score.inputs(name,k,base_rows[k],base['files_sha256'][k],meta,folder)
            row['controls'] = controls(name,folder,meta,read(REFERENCE/k/'result.json'))
            require(meta['rgb_sha256']==row['rgb_sha256'],k+' stale output')
            row.update(seconds=meta['seconds'],result_sha256=sha(folder/'result.json'),
                       driver_sha256=sha(folder/'driver.json'))
            files.extend((folder/'result.json',folder/'driver.json'))
            for src,h in meta['code'].items():
                require(sources.get(src,h)==h,k+' mixed generation dependencies')
                sources[src] = h
        sources.update({str(f.relative_to(ROOT)):sha(f) for f in files})
        truth = pixels(JOINT/'truth'/(k+'.npy'))
        flow = track.measure(raw)
        row.update(images=score.measure_images(raw,truth,replay,lp),flow=flow,
                   stats=score.tracking(flow,row['request_deg'],base_rows[k]['flow']['real']['angles_deg']),
                   anchor_stats=frames[k]['stats'],
                   outside=score.turn.regions({'trial':raw},truth,**score.turn.masks(REFERENCE/k,'anchor')))
        measurements[k],identities[k] = row,identity
        print(name,len(measurements),'/7',k,flush=True)
    rows = list(measurements.values())
    ids = list(identities.values())
    groups = dict(large=partial_group(rows),large_right=partial_group([w for w in rows if w['key'] in right]))
    delta = stages.vehicle_delta(rows,ids)
    continuity = delta['large_right']['late_continuity']['trial']
    checks = stages.checks(groups['large_right'],continuity)
    proof = sum(w['seconds'] is not None for w in rows)
    require(proof in (0,7),'mixed diagnostic and full timing records')
    require(all(sha(ROOT/p)==h for p,h in sources.items()), 'partial dependency drift')
    return dict(arm=name,keys=wanted,windows=rows,groups=groups,vehicle_delta=delta,
                recovery_checks=checks,identity=ids,detector=detector.info,environment=env,
                lpips=version,protocol=reference['protocol'],sources=sources,paired_inputs=proof,
                notes='Seven-window diagnostic only. No release decision. Bare RGB cannot verify '
                      'provenance. Total timing is reported only when all seven driver and result '
                      'records are present. Fixed V3 evaluation masks. Vehicle protocol uses YOLO boxes.')


def pair(name):
    base = read(REFERENCE/'metrics.json')
    packs,indices = {},{}
    with patch.object(compare,'RUN',Roots(name)),patch.object(compare,'controls',controls):
        for arm in (*BASES,name):
            packs[arm],indices[arm] = compare.inputs(arm,base)
        rows = compare.recompute(base,packs,indices)
        pairs = {k:compare.compare(packs,rows,k,name) for k in BASES}
    require(len(rows)==47 and sum(w['steps']==4 for w in rows)==7,'wrong sampling support')
    return packs,rows,pairs


def report(name,check):
    packs,rows,pairs = pair(name)
    ref = read(ADAPT/'verdict.json')
    pack = packs[name]
    with patch.object(vehicle,'RUN',RUN):
        ids = vehicle.audit(pack)
    ident = RUN/name/'identity.json'
    write(ident,ids,check)
    with patch.object(previous,'BASES',BASES):
        groups = previous.cohorts(name,packs,rows,ids,ref)
    for key,g in groups.items():
        selected = [w for w in pack['windows'] if w['key'] in pack['groups'][key]['keys']]
        g['vs_adaptive'] = compare_adaptive(selected)
        # The locked pair report covers five groups only. Directional
        # subgroups still receive their own adaptive comparison above.
        if key in pairs['adaptive']['groups']:
            paired = pairs['adaptive']['groups'][key]['by_metric']['tracking_mae_deg']
            common = g['vs_adaptive']['common_angles']
            require(paired['valid_windows']==common['valid_windows'],key+' paired angles')
    with patch.object(region,'BASES',BASES),patch.object(region,'TRIAL',name):
        tests,failed = region.locked_checks(pairs,groups)
    legacy = vehicle.legacy(pack,ids)
    conflict = previous.compatibility(packs)
    require(not (legacy['retained_pixels'] and tests['absolute']['original_lpips']),'conflicting gates')
    delta = stages.vehicle_delta(pack['windows'],ids['windows'])
    right = delta['large_right']
    continuous = ids['groups']['large_right']['late']['pooled']['continuous_pairs']
    require(continuous==right['late_continuity']['trial'],'association mismatch')
    recovery = stages.checks(pack['groups']['large_right'],continuous)
    times = [w['seconds'] for w in pack['windows']]
    medians = {k:median(t[k] for t in times) for k in sorted(set.intersection(*(set(t) for t in times)))
               if all(type(t[k]) in (int,float) for t in times)}
    trace = {w['key']:w['controls'][name] for w in rows}
    paths = [SCRIPT,stages.SCRIPT,*PIN,ident,RUN/f'{name}-47.json',RUN/name/'score47.json']
    result = dict(arm=name,plan_sha256=sha(PLAN),checks=tests,failed=failed,
                  performance_pass=not failed,recovery_checks=recovery,recovery_pass=all(recovery.values()),
                  controls=trace,unchanged_source=sum(c['source_unmodified'] for c in trace.values()),
                  changed_draft=sum(not c['same_draft'] for c in trace.values()),
                  changed_native=sum(not c['same_native'] for c in trace.values()),
                  legacy={**{k:ref['legacy'][k] for k in BASES},name:legacy},compatibility=conflict,
                  driver_matches_V3={k:len(rows) for k in (*BASES,name)},vehicle_delta=delta,
                  groups=groups,comparisons=pairs,stage_medians_s=medians,
                  sha256={str(f.relative_to(ROOT)):sha(f) for f in paths},
                  notes='Performance pass retains the 15 V4 checks. Recovery pass concerns five '
                        'additional vehicle requirements only. Adaptive, region, legacy and real-time '
                        'comparisons are separate. Fixed original masks. Per-trip equal means. '
                        'Times in seconds across windows, detector included. Network and display excluded. '
                        '0.8 s is a full-horizon diagnostic. No independent test trips.')
    write(RUN/name/'verdict.json',result,check)
    stages.show(name,right)
    print('V4 failed',failed,'legacy',legacy['count_passed'],'/27 protected',legacy['unchanged_of_40'],'/40')
    print('recovery',recovery,'curves non-regression',groups['curves']['vs_adaptive']['non_regression'])
    print('timing',groups['all']['vs_adaptive']['latency_s']['total'])


def run(name,args):
    stages.trial_name(name)
    if args.partial:
        data = partial(name,args.wait)
        write(RUN/name/'score7.json',data,args.check)
        stages.show(name,data['vehicle_delta']['large_right'])
        g = data['groups']['large']
        print('large',g['images'],'late outside',g['late_outside']['mae'],'valid',
              g['angle']['valid_windows'],'angles',g['vs_adaptive']['common_angles']['route_mean'])
        print(data['recovery_checks'])
        return
    if not args.check or args.rescore:
        start = evidence()
        with patch.object(score,'RUN',RUN),patch.object(score,'ARMS',(*BASES,name)):
            pack = score.evaluate(name,args.wait)
        require(start==evidence(),'scoring implementation changed')
        pack['sources'].update(start)
        write(RUN/name/'score47.json',pack,args.check)
    report(name,args.check)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--wait',type=int,default=0)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--rescore',action='store_true')
    args = parser.parse_args()
    for f,h in PIN.items():
        require(sha(f)==h,'pinned dependency drift '+str(f))
    for name in args.names:
        run(name,args)
