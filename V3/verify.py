"""Read-only paired-control verification plus summary, after host evaluation."""
import argparse
from pathlib import Path
import json

import numpy as np
from .evaluate import (JOINT, REPLAY, archived_module, checked_rgb, read, sha, require, snapshot)


def check(replay):
    controls = replay.with_name(replay.name+'-controls')
    run = replay.parent
    s = read(replay/'scores.json')
    model = read(replay/'model.json')
    require(s['n_windows']==47 and s['n_routes']==24 and s['future_frames']==376,'incomplete replay')
    require(s['files_sha256']==snapshot(replay),'replay changed since scoring')
    require(not any(s['mismatch_keys'].values()),'driving differs from I')
    require(s['groups']['original']['n_windows']==23 and s['groups']['curves']['n_windows']==24,'wrong mix')
    require(model['engine']['projection_sha256']==sha(run/'causal/adapter.pt'),'wrong projection')
    rows = {}
    for w in s['windows']:
        key = w['key']
        folder = replay/key
        r = read(folder/'result.json')
        d = read(folder/'driver.json')
        a = d['shared']
        trace = r['trace']
        v = trace['shared']
        target = np.array(trace['target_c2w_m'])
        yaw = np.degrees(np.arctan2(target[:,0,2], target[:,2,2]))
        np.testing.assert_allclose(yaw,d['camera']['yaw_right_deg'],atol=1e-6)
        np.testing.assert_allclose(target[:,[2,0],3]*[1,-1],d['camera']['xy_m'],atol=1e-6)
        require(sha(folder/'driver.json')==r['driver_sha256'] and r['code']==model['code'] and
                r['projection']==model['engine']['projection_sha256'] and not r['miniworld_loaded'],key)
        require(a['same_storage'] and v['same_storage'] and a['call']==v['call']==a['endpoint_calls'][-1]
                and v['shared_sha256']==a['sha256'] and trace['variant']=='main'
                and trace['source_sha256']==v['source_uve_sha']!=v['source_masked_sha']
                and v['delta_uve_rms']>0,key+' shared feature')
        rows[key]=r
    require(len({r['trace']['noise_sha256'] for r in rows.values()})==1,'changed seed')
    prior = archived_module(REPLAY)
    flow = archived_module(JOINT/'track.py')
    lp, identity = prior.metric_loader()
    require(identity==s['lpips'],'perceptual metric changed')
    checks = {}
    for key in ('curve-04','curve-01'):
        base = rows[key]
        orig = base['trace']
        truth = np.load(JOINT/'truth'/(key+'.npy'))
        _,rgb = checked_rgb(replay/key,base)
        checks[key] = {}
        for arm in ('main','without_feature','geometry_only','reverse_yaw'):
            p = (replay if arm=='main' else controls/arm)/key
            m = read(p/'result.json')
            t = m['trace']
            _,clip = checked_rgb(p,m)
            require(all(m[k]==base[k] for k in ('code','seed','key','source','input_sha256','wide_sha256','projection')),arm)
            require(t['variant']==arm and all(t[k]==orig[k] for k in ('clip_sha256','noise_sha256','source_c2w_m')),arm)
            require(t['shared']['shared_sha256']==orig['shared']['shared_sha256'],arm)
            if arm=='reverse_yaw':
                q = np.array(orig['target_c2w_m'])
                q[:,:3,:3] = q[:,:3,:3].transpose(0,2,1).copy()
                np.testing.assert_array_equal(q,t['target_c2w_m'])
                require(t['source_sha256']==orig['source_sha256'] and t['camera_hashes']!=orig['camera_hashes'],arm)
            else:
                require(t['camera_hashes']==orig['camera_hashes'],arm)
                source_name = {'main':'source_uve_sha','without_feature':'source_masked_sha','geometry_only':'source_initial_sha'}[arm]
                require(t['source_sha256']==orig['shared'][source_name],arm)
            delta = abs(rgb[1:].astype(np.int16)-clip[1:])
            angle = flow.measure(clip)['angles_deg']
            # Reversing the angle has no real observed counterpart. Do not score it against forward truth.
            score = prior.image_scores(clip,truth,lp)['mean'] if arm!='reverse_yaw' else None
            last = t['target_c2w_m'][-1]
            checks[key][arm] = dict(rgb_change=float(delta.mean()),frac_changed=float((delta>0).any(-1).mean()),
                matches_original_rgb=m['rgb_sha256']==base['rgb_sha256'],angles_deg=angle,
                request_deg=float(np.degrees(np.arctan2(last[0][2],last[2][2]))),vs_real=score)
    warm = read(controls/'warmup/result.json')
    ref = rows[warm['key']]
    latencies = {k:[r['seconds'][k] for r in rows.values()] for k in ref['seconds']}
    c = s['groups']['curves']
    m = c['motion']['route_mean']
    i = c['route_mean']['images']
    conditions = dict(lpips=i['V3']['lpips']<i['I']['lpips'], ssim=i['V3']['ssim']>=i['I']['ssim'],
                      yaw=m is not None and m['V3']['tracking_mae_deg']<=m['I']['tracking_mae_deg'])
    return dict(windows=len(rows),shared_feature_matches=len(rows),same_driving_as_I=True,
                first_key=warm['key'], first_rgb_identical=warm['rgb_sha256']==ref['rgb_sha256'],
                first_run_s=warm['seconds'], timing={k:dict(median=float(np.median(a)),p95=float(np.percentile(a,95))) for k,a in latencies.items()},
                within_horizon=sum(t<=.8 for t in latencies['total']),
                mean_feature_rms=float(np.mean([r['trace']['shared']['delta_uve_rms'] for r in rows.values()])),
                paired_controls=checks, curve_gates=conditions, passed_vs_I=all(conditions.values()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('replay',type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=check(args.replay)
    dest=args.replay/'verification.json'
    if args.check:
        require(read(dest)==result,'verification changed')
    else:
        dest.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(result['curve_gates'],result['timing']['total'])
