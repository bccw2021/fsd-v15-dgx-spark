"""Fixed test64 cohort and quality/sampler-decode gate; no data loading."""
from collections import Counter
import numpy as np
from summarize_miniworld_expanded import route_bootstrap

BASELINES=('repeat_current','frozen_base','incumbent')
CANDIDATE='residual2304_perceptual4_compiled_bf16'
MODES=(*BASELINES,CANDIDATE)
METRICS=('lpips','ssim','psnr_db')


def validate_cohort(samples):
    ids={r['sample_id']:r for r in samples}
    routes=Counter(r['route'] for r in samples);days=Counter(r['recording_day'] for r in samples)
    if (len(samples)!=64 or len(ids)!=64 or len(routes)!=8 or len(days)!=8
            or set(routes.values())!={8} or set(days.values())!={8}):
        raise ValueError('Require original64 windows, eight per route/day')
    for r in samples:
        if r['partition']!='test' or r['split']!='val' or r.get('eval_partition','test')!='test':
            raise ValueError('Only explicitly sealed test/val identities')
    route_days={r:sorted({s['recording_day'] for s in samples if s['route']==r}) for r in routes}
    if any(len(d)!=1 for d in route_days.values()) or len({d[0] for d in route_days.values()})!=8:
        raise ValueError('Each test route must map to a unique recording day')
    return ids,sorted(routes),route_days


def summarize(rows,samples):
    ids,routes,route_days=validate_cohort(samples)
    lookup={(r['sample_id'],r['mode']):r for r in rows}
    if len(rows)!=256 or len(lookup)!=256 or set(lookup)!={(s,m) for s in ids for m in MODES}:
        raise ValueError('Require all64 x four fixed modes with no duplicates')
    for row in rows:
        expected=ids[row['sample_id']]
        if any(row[k]!=expected[k] for k in ('route','recording_day','partition','split')):
            raise ValueError('Row identity or partition changed')
        if row['evaluated_frame_indices']!=list(range(1,9)) or any(not np.isfinite(row[k]) for k in METRICS):
            raise ValueError('Only finite metrics from the eight future frames')
        if row['mode']==CANDIDATE:
            if (row['time'],row['model_forward_calls'],row['gaussian_noise_used'],row['teacher_prefix'],row['vae_dtype'])!=(.5,2,False,False,'bfloat16'):
                raise ValueError('Fixed residual candidate recipe changed')
            if not row['generation_timing_is_current_run'] or row['nonfinite_raw_elements_per_chunk']!=[0,0]:
                raise ValueError('Candidate timing/finite decode evidence absent')
            if not np.isfinite(row['generation_seconds']) or row['generation_seconds']<=0:
                raise ValueError('Invalid synchronized candidate latency')
        if row['mode'] in ('repeat_current',CANDIDATE):
            if any(k in row for k in ('noise_seed','noise_sha256')):
                raise ValueError('Deterministic modes have no Gaussian pairing claim')
    for sid in ids:
        a,b=(lookup[sid,m] for m in ('frozen_base','incumbent'))
        if (a['noise_seed']!=b['noise_seed'] or a['noise_sha256']!=b['noise_sha256']
                or not isinstance(a['noise_sha256'],str) or len(a['noise_sha256'])!=64):
            raise ValueError('Original stochastic baselines must use identical canonical Gaussian')
    grouped={m:{route:{metric:float(np.mean([lookup[sid,m][metric] for sid in ids if ids[sid]['route']==route]))
        for metric in METRICS} for route in routes} for m in MODES}
    diffs={baseline:{metric:{**route_bootstrap([grouped[CANDIDATE][r][metric]-grouped[baseline][r][metric]
        for r in routes],samples=10000,seed=17),'per_route':{r:grouped[CANDIDATE][r][metric]-grouped[baseline][r][metric]
        for r in routes}} for metric in METRICS} for baseline in BASELINES}
    gates={b:diffs[b]['lpips']['route_bootstrap_95pct'][1]<0 and diffs[b]['ssim']['route_bootstrap_95pct'][0]>0 for b in BASELINES}
    fresh=[lookup[s,CANDIDATE] for s in ids]
    times={k:{'p50':float(np.median(v:=[r[k] for r in fresh])),'p95':float(np.percentile(v,95)),'max':float(max(v))}
        for k in ('generation_seconds','model_seconds','decode_seconds','first_four_future_ready_seconds',
                  'second_four_future_interval_seconds','full_eight_future_ready_seconds')}
    speed={'threshold_s':.8,'fresh_windows':64,'windows_below_threshold':sum(r['generation_seconds']<.8 for r in fresh),
        'all64_below_threshold':all(r['generation_seconds']<.8 for r in fresh),
        'scope':'Synchronized sampler plus checked streaming decode; observed encoders, prior and conditions excluded'}
    return {'summary':{m:{k:float(np.mean([grouped[m][r][k] for r in routes])) for k in METRICS} for m in MODES},
        'per_route':grouped,'per_recording_day':{m:{route_days[r][0]:grouped[m][r] for r in routes} for m in MODES},
        'route_day_groups_identical_not_independent_replications':True,
        'candidate_minus_baselines':diffs,'quality_gate':{'baseline_passed':gates,'all_three_baselines_passed':all(gates.values())},
        'timing_seconds':times,'speed_gate':speed,'test_evaluated':True,
        'provisional_all_gates_passed':all(gates.values()) and speed['all64_below_threshold'],
        'independent_audit_passed':False,'overall_passed':False,'whole_pipeline_speed_verified':False}
