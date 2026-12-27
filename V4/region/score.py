"""CPU-only pairing of the regional controller with four frozen references.

python3 -B -m V4.region.score --wait 3600
python3 -B -m V4.region.score --check
python3 -B -m V4.region.score --check --rescore

Reads only completed, immutable forecasts. No image, metric, or detector output
is returned to the generator. The scorer never writes to a previous run.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from V4 import compare, late_score, score, vehicle
from V4.score import JOINT, REFERENCE, ROOT, RUN as OLD, digest, np, pixels, read, require, sha, write

RUN = ROOT / 'runs/v4-region-20261214'
SCRIPT = Path(__file__).resolve()
PLAN = SCRIPT.with_name('PLAN.md')
TRIAL = 'region'
BASES = late_score.ALL
ALL = (*BASES, TRIAL)
PIN = {
    **late_score.PIN,
    PLAN:'8480b7a4f732dc357b21e08f1d8a6a8dacf5c9d764e8b375dda50f522da890cf',
    ROOT/'V4/late_score.py':'d3eefee0bb2e18a01d1cf23e65b1592f31fd18056fe5f661658aad96e632cc6e',
    OLD/'late-compare.json':'d9c998b48f74ffa935a9545100a5fc5ce44d74ed0814ccca922aca17362c103d',
    OLD/'zero/score47.json':'e21ee8aae6a5f89cd3ba8af399cbe01b951b4ce03f4f31059360844fa97e2d2b',
    OLD/'v4/score47.json':'78af76c97fb2a2776194843154dbc1e81b5e75df222e2a1ec3e0a6c5a1c6b688',
    OLD/'late/score47.json':'544d5b7a17c23bdfe6c5fae2b3575d503dd32577c530bd431a362003971a7dd8',
}


class ReadRoots:
    """Resolve V4.compare's single-run paths without copying the references."""
    def __truediv__(self, item):
        if item in BASES or item in {a+'-47.json' for a in BASES}:
            return OLD / item
        if item in (TRIAL, TRIAL+'-47.json'):
            return RUN / item
        raise ValueError(f'unexpected comparison path {item!r}')


def evaluate(wait, check):
    fingerprints = {str(p.relative_to(ROOT)):sha(p) for p in (SCRIPT, PLAN)}
    with patch.object(score, 'RUN', RUN), patch.object(score, 'ARMS', ALL):
        result = score.evaluate(TRIAL, wait)
    require(all(sha(ROOT/k)==h for k,h in fingerprints.items()),'changed plan or scorer while scoring')
    result['sources'].update(fingerprints)
    write(RUN/TRIAL/'score47.json', result, check)


original_controls = compare.controls


def controls(arm, folder, meta, prev):
    if arm in BASES:
        return original_controls(arm, folder, meta, prev)
    key = meta['key']
    trace, ref = meta['trace'], prev['trace']
    d = read(folder/'driver.json')['shared']
    current, baseline = trace['shared'], ref['shared']
    require(arm == TRIAL and meta['arm']==TRIAL and meta['stage']=='causal V4'
            and meta['noncausal'] is False and trace['direct_decode']
            and all(meta[k] == prev[k] for k in ('input_sha256','wide_sha256','history','draft_sha256','seed'))
            and meta['driver_sha256'] == sha(folder/'driver.json'), key+' changed history or draft')
    require(all(trace[k] == ref[k] for k in ('camera_hashes','target_c2w_m','clip_sha256','noise_sha256','method')),
            key+' changed sampling conditions')
    require(all(current[k] == baseline[k] for k in ('source_initial_sha','feature_used','depth_sha256',
                                                   'shared_sha256','mask_counts'))
            and current['same_storage'] and current['shared_sha256']==current['feature_used']==d['sha256']
            and current['call']==d['call'] and current['source_initial_sha']==trace['source_sha256'],
            key+' broken shared encoding')
    ctrl = trace['control']
    n = meta['steps']
    require(n in (2,4) and ctrl['active_by_step']==[False]*(n-2)+[True,True]
            and all(type(v) is bool for v in ctrl['active_by_step']), key+' wrong schedule')
    require(ctrl['visual_shape']==[2,384,16,28] and ctrl['geometry_shape']==[2,52,16,28]
            and ctrl['target_shape']==[2,16,32,56], key+' wrong regional control shapes')
    path = folder/'gate.npy'
    gate = np.load(path,allow_pickle=False)
    require(gate.shape==(2,1,16,28) and np.isfinite(gate).all() and gate.min()>=0 and gate.max()<=.950001
            and abs(float(gate.mean())-ctrl['gate_mean'])<1e-5, key+' invalid final-step gate')
    require(type(ctrl['changed']) is int and 0<=ctrl['changed']<=np.prod(ctrl['target_shape'])
            and 0<=ctrl['rms']<=ctrl['maximum']<=2.000001
            and (ctrl['changed']==0)==(ctrl['rms']==0)==(ctrl['maximum']==0), key+' invalid velocity increment')
    dense_path, valid_path = folder/'gate8.npy', folder/'mask8.npy'
    dense = np.load(dense_path,allow_pickle=False)
    valid = np.load(valid_path,allow_pickle=False)
    require(dense.shape==valid.shape==(2,1,32,56) and valid.dtype==bool and np.isfinite(dense).all()
            and dense.min()>=0 and dense.max()<=.950001 and not dense[~valid].any(),
            key+' unmasked or invalid fine gate')
    pooled = dense.reshape(2,1,16,2,28,2).mean(axis=(3,5),dtype=np.float64)
    require(np.allclose(gate,pooled,rtol=1e-6,atol=1e-7),key+' changed pooled gate')
    with np.load(REFERENCE/key/'masks.npz') as masks:
        missing = masks['void'].reshape(2,4,32,8,56,8).mean(axis=(1,3,5))[:,None]
    unsupported = missing==1
    require(not valid[unsupported].any() and not dense[unsupported].any()
            and np.all(dense<=.95*np.square(1.-missing)+1e-6), key+' invalid partial support bound')
    require(len(ctrl['stages'])==2,key+' expected exactly two updated stages')
    for phase,limit in zip(ctrl['stages'],(.18,.95),strict=True):
        require(0<=phase['gate_mean']<=limit+1e-6
                and 0<=phase['allowed']<=dense.size-int(unsupported.sum())
                and 0<=phase['changed']<=16*phase['allowed']
                and 0<=phase['rms']<=phase['maximum']<=2.000001,
                key+' invalid phase-specific bounds')
    require(ctrl['stages'][-1]['allowed']==int(valid.sum())
            and all(ctrl['stages'][-1][f]==ctrl[f] for f in ('changed','rms','maximum')),
            key+' recorded final stage does not match mask or trace')
    timing = meta['seconds']
    require(abs(timing['total']-timing['observed_pipeline']-timing['detector_cpu'])<1e-7, key+' timing scope')
    return dict(visual_sha256=current['visual_sha256'], geometry_sha256=current['geometry_sha256'],
                native_sha256=trace['source_sha256'], latent_sha256=trace['latent_sha256'],
                changed=ctrl['changed'], rms=ctrl['rms'], maximum=ctrl['maximum'],
                gate_mean=ctrl['gate_mean'], gate_file_sha=sha(path), active_by_step=ctrl['active_by_step'],
                delta_sha=ctrl['delta_sha'], stages=ctrl['stages'],
                gate8_file_sha=sha(dense_path), mask8_file_sha=sha(valid_path),
                positions=valid.size, allowed=int(valid.sum()), nonzero=int(np.count_nonzero(dense)),
                fully_unsupported=int(unsupported.sum()))


def paired_inputs():
    base = read(REFERENCE/'metrics.json')
    packs, indices = {}, {}
    with patch.object(compare, 'RUN', ReadRoots()), patch.object(compare, 'controls', controls):
        for arm in ALL:
            packs[arm],indices[arm] = compare.inputs(arm, base)
        prior, fresh = indices['zero']['code'],indices[TRIAL]['code']
        require(all(fresh.get(k)==v for k,v in prior.items()), 'frozen generation sources changed')
        require(fresh.get(str(PLAN.relative_to(ROOT)))==sha(PLAN), 'generation plan changed')
        rows = compare.recompute(base,packs,indices)
        late_score.injection(rows,indices)
        for row in rows:
            a,b = (row['controls'][k] for k in ('zero',TRIAL))
            require(all(a[f]==b[f] for f in ('visual_sha256','geometry_sha256','native_sha256')),
                    row['key']+' changed controller inputs')
        pairs = {arm:compare.compare(packs,rows,arm,TRIAL) for arm in BASES}
    return packs,rows,pairs


def cohort(rows,packs,ids):
    result = {}
    for name,prev in read(OLD/'late-compare.json')['groups'].items():
        g = packs[TRIAL]['groups'][name]
        require(g['keys']==packs['anchor']['groups'][name]['keys'],'changed cohort '+name)
        subset = [row for row in rows if row['key'] in g['keys']]
        audit = [row['controls'][TRIAL] for row in subset]
        prev['velocity'] = dict(
            positions=sum(c['positions'] for c in audit),
            unsupported=sum(c['fully_unsupported'] for c in audit),
            final_active=sum(c['nonzero'] for c in audit),
            stages=[dict(gate_mean=mean(c['stages'][i]['gate_mean'] for c in audit),
                         allowed=sum(c['stages'][i]['allowed'] for c in audit),
                         changed=sum(c['stages'][i]['changed'] for c in audit),
                         maximum=max(c['stages'][i]['maximum'] for c in audit)) for i in (0,1)])
        prev['joint_angles'] = compare.angles(subset,ALL)
        prev['joint_without_v4'] = compare.angles(subset,('anchor','zero','late',TRIAL))
        prev['by_arm'][TRIAL] = dict(
            images=g['images'],latency_s=g['latency_s'],angle_windows=g['angle']['valid_windows'],
            late_outside_mae=g['late_outside']['mae'],vehicles_late=ids['groups'][name]['late']['pooled'],
            vehicles_end=g['end']['matched'],strict_end=g['end']['strict'])
        result[name] = prev
    return result


def locked_checks(pairs,groups):
    tests = {'vs_'+a:compare.checks(pairs[a]) for a in BASES}
    g = groups['large_right']['by_arm'][TRIAL]
    hits = g['vehicles_late']
    tests['absolute'] = dict(
        original_lpips=pairs['anchor']['groups']['original']['by_metric']['lpips']['delta']<0,
        end=g['vehicles_end']>=7, strict_end=g['strict_end']>=5,
        late=hits['matched_boxes']>=30, continuity=hits['continuous_pairs']>=19)
    failed = [name+'/'+field for name in ('vs_anchor','vs_zero','absolute')
              for field,ok in tests[name].items() if not ok]
    return tests,failed


def pixels_in_regions(packs,rows):
    """Pooled RGB levels at +0.5..+0.8 seconds; supplementary to route-weighted scores.

    Measure actual RGB movement away from the unchanged Wan-only baseline
    rather than treating the final-step gate as impact in image space.
    """
    arms = ('anchor','zero','v4','late',TRIAL)
    maps = {k:dict() for k in packs['anchor']['keys']}
    for row in rows:
        key = row['key']
        with np.load(REFERENCE/key/'masks.npz') as data:
            outside = data['outside'][4:]
            void = data['void'][4:]
        require(not (void & ~outside).any(),key+' invalid region convention')
        zones = dict(inside=~outside,outside=outside,recovered=outside&~void,void=void)
        imgs = {'truth':pixels(JOINT/'truth'/(key+'.npy'))[5:].astype(np.int16)}
        for arm in arms:
            folder = REFERENCE if arm=='anchor' else (RUN if arm==TRIAL else OLD)/arm
            rgb = pixels(folder/key/'rgb.npy')
            require(digest(rgb)==row['rgb'][arm],key+' changed pixels')
            imgs[arm] = rgb[5:].astype(np.int16)
        delta = np.abs(imgs[TRIAL]-imgs['zero'])
        errors = {a:np.abs(imgs[a]-imgs['truth']) for a in arms}
        for name,mask in zones.items():
            pixels_n = int(mask.sum())
            if not pixels_n: continue
            # Use integer sums for repeatable pixel-weighted reconstruction.
            maps[key][name] = dict(pixels=pixels_n,
                delta_l1=int(delta[mask].sum()),
                changed=int((delta[mask]>0).any(axis=1).sum()),
                error_l1={a:int(err[mask].sum()) for a,err in errors.items()})
    summaries = {}
    for label,g in packs['anchor']['groups'].items():
        groups = {}
        for name in zones:
            samples=[maps[key][name] for key in g['keys'] if name in maps[key]]
            n=sum(x['pixels'] for x in samples)
            groups[name]=dict(windows=len(samples),pixels=n,
                rgb_delta_from_zero=sum(x['delta_l1'] for x in samples)/(3*n) if n else None,
                changed_fraction=sum(x['changed'] for x in samples)/n if n else None,
                mae={a:sum(x['error_l1'][a] for x in samples)/(3*n) if n else None for a in arms})
        summaries[label]=groups
    return dict(groups=summaries,windows=maps,
                notes='Supplement only. Last four frames, pixels pooled, RGB absolute error on [0,255]. '
                      'Outside uses V3 wide 832x256 crop projected beyond any edge. Recovered '
                      'means outside minus V3 void. Void is a geometry proxy, not a ground-truth visibility map. '
                      'Inside includes positions in the observed margins. Changed = any RGB channel differs '
                      'from zero. Small or absent local gates do not imply unchanged pixels after decoding.')


def report(check):
    packs,rows,pairs = paired_inputs()
    with patch.object(vehicle,'RUN',RUN):
        ids = vehicle.audit(packs[TRIAL])
    ident = RUN/'identity'/f'{TRIAL}.json'
    write(ident,ids,check)
    groups = cohort(rows,packs,ids)
    checks,failed = locked_checks(pairs,groups)
    prior = read(OLD/'late-compare.json')
    legacy = vehicle.legacy(packs[TRIAL],ids)
    stage_medians = {k:float(np.median([w['seconds'][k] for w in packs[TRIAL]['windows']]))
                     for k in packs[TRIAL]['windows'][0]['seconds']}
    paths = [SCRIPT,*PIN,ident,RUN/f'{TRIAL}-47.json',RUN/TRIAL/'score47.json']
    result = dict(arm=TRIAL,plan_sha256=sha(PLAN),v4_plan_sha256=prior['plan_sha256'],
        checks=checks, failed=failed, performance_pass=not failed,
        controls={r['key']:r['controls'] for r in rows},
        latent_changes={a:sum(r['controls'][TRIAL]['latent_sha256']!=r['controls'][a]['latent_sha256']
                              for r in rows) for a in BASES if a!='anchor'},
        legacy={**prior['legacy'],TRIAL:legacy},
        driver_matches_V3={**prior['driver_matches_V3'],TRIAL:len(rows)},
        groups=groups, comparisons=pairs, stage_medians_s=stage_medians,
        pixel_regions=pixels_in_regions(packs,rows),
        sha256={str(f.relative_to(ROOT)):sha(f) for f in paths},
        notes='Frozen 47 development windows. V4 gates vs V3 anchor and zero plus absolute requirements. '
              'V4 all-steps and last-step comparisons are diagnostic. Legacy 27 checks and the 40-window '
              'pixel guard are separate. Never promote a model from this score. Joint angles are a five-way '
              'intersection, joint_without_v4 omits the original all-step controller. Gates use pair-specific '
              'common support. Timing includes historical CPU detections, excludes browser. '
              'Elapsed time varies across runs. No independent test trips.')
    write(RUN/'verdict.json',result,check)
    g=groups['large_right']['by_arm'][TRIAL]
    hit=g['vehicles_late']
    print('matched late', hit['matched_boxes'],'/60 paired',hit['continuous_pairs'],
          '/37 end',g['vehicles_end'],'/14 strict',g['strict_end'],'/14')
    print('failed',failed)
    print('legacy',legacy['count_passed'],'/27 unchanged',legacy['unchanged_of_40'],'/40')
    print('latency',groups['all']['by_arm'][TRIAL]['latency_s'])
    print('curves',groups['curves']['by_arm'][TRIAL]['images'])
    print('curves final four outside',groups['curves']['by_arm'][TRIAL]['late_outside_mae'])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--wait',type=int,default=0)
    cli.add_argument('--check',action='store_true',help='Recompute comparisons without writing')
    cli.add_argument('--rescore',action='store_true',help='Also recompute LPIPS, SSIM, flow and detections')
    args = cli.parse_args()
    for f,h in PIN.items():
        require(sha(f)==h,'reference drift '+str(f))
    if not args.check or args.rescore:
        evaluate(args.wait,args.check)
    report(args.check)


if __name__=='__main__':
    main()
