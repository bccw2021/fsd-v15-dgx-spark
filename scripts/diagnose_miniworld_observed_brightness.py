"""Descriptive train/dev brightness coverage from last observed history RGB only.

No torch/model/cache tensors, test payloads or future RGB array are opened.
The entire NPZ byte stream is hashed for provenance, but only history_rgb.npy
is decompressed. Brightness uses the last observed image; this is not a night
classifier or evidence that training coverage causes any model failure.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shlex
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
THRESHOLDS=(32,48,64)
PARTITIONS=('train','dev')
MODE='deterministic_residual2048_t0.5'
CONTROL='repeat_current'
QUANTILES=(0,.05,.25,.5,.75,.95,1.)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(2<<20),b''):h.update(b)
    return h.hexdigest()


def atomic_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def summary(values):
    values=np.asarray(values,dtype=np.float64)
    if not values.size:return {'count':0,'mean':None,'std':None,'quantiles':None}
    return {'count':int(values.size),'mean':float(values.mean()),'std':float(values.std()),
        'quantiles':dict(zip(('min','p05','p25','median','p75','p95','max'),np.quantile(values,QUANTILES).tolist()))}


def group_rows(rows,key):
    return {unit:[r for r in rows if r[key]==unit] for unit in sorted({r[key] for r in rows})}


def summarize_partition(rows):
    groups={key:group_rows(rows,key) for key in ('route','recording_day')}
    coverage={}
    for threshold in THRESHOLDS:
        coverage[str(threshold)]={'windows_lt':sum(r['mean_rgb']<threshold for r in rows),
            'windows_total':len(rows),'window_fraction_lt':sum(r['mean_rgb']<threshold for r in rows)/len(rows)}
        for key,units in groups.items():
            coverage[str(threshold)][key]={'units_total':len(units),
                'unit_mean_lt':int(sum(np.mean([r['mean_rgb'] for r in window])<threshold for window in units.values())),
                'any_observed_window_lt':sum(any(r['mean_rgb']<threshold for r in window) for window in units.values()),
                'all_observed_windows_lt':sum(all(r['mean_rgb']<threshold for r in window) for window in units.values())}
    return {'windows':len(rows),'routes':len(groups['route']),'recording_days':len(groups['recording_day']),
        'threshold_coverage':coverage,'window_brightness':summary([r['mean_rgb'] for r in rows]),
        'equal_route_mean_brightness':summary([np.mean([r['mean_rgb'] for r in v]) for v in groups['route'].values()]),
        'equal_day_mean_brightness':summary([np.mean([r['mean_rgb'] for r in v]) for v in groups['recording_day'].values()]),
        'units':{key:[{key:unit,'windows':len(window),'brightness':summary([r['mean_rgb'] for r in window]),
            'windows_lt':{str(t):sum(r['mean_rgb']<t for r in window) for t in THRESHOLDS}}
            for unit,window in units.items()] for key,units in groups.items()}}


def ranks(values):
    values=np.asarray(values);order=np.argsort(values,kind='stable');rank=np.empty(len(values),np.float64)
    i=0
    while i<len(order):
        j=i+1
        while j<len(order) and values[order[j]]==values[order[i]]:j+=1
        rank[order[i:j]]=(i+j-1)/2+1;i=j
    return rank


def correlations(x,y):
    x,y=np.asarray(x,np.float64),np.asarray(y,np.float64)
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:return {'n':len(x),'pearson':None,'spearman':None}
    return {'n':len(x),'pearson':float(np.corrcoef(x,y)[0,1]),'spearman':float(np.corrcoef(ranks(x),ranks(y))[0,1])}


def current_brightness(path):
    # Do not enumerate/load z['rgb'] or any other member. NPY stores all four
    # past frames together, so history-only decompression reads four past frames.
    with np.load(path,allow_pickle=False) as z:history=z['history_rgb']
    if history.dtype!=np.uint8 or history.shape!=(4,256,448,3):raise ValueError('Unexpected observed history RGB contract')
    current=history[-1]
    return {'mean_rgb':float(current.mean(dtype=np.float64)),
        'observed_rgb_sha256':hashlib.sha256(np.ascontiguousarray(current).tobytes()).hexdigest()}


def select_metadata(manifest):
    if manifest['schema']!='miniworld-optimize-single-camera-v1' or manifest['status']!='complete':raise ValueError('Completed fixed optimize manifest required')
    chosen=sorted((r for r in manifest['samples'] if r['eval_partition'] in PARTITIONS),key=lambda r:(PARTITIONS.index(r['eval_partition']),r['sample_id']))
    if [sum(r['eval_partition']==p for r in chosen) for p in PARTITIONS]!=[1024,32]:raise ValueError('Require1024train32dev')
    for row in chosen:
        times=np.asarray(row['history_timestamp_s'],np.float64);can=np.asarray(row['history_speed_timestamp_s'],np.float64)
        if (times.shape!=(4,) or can.shape!=(4,) or not np.all(np.diff(times)>0) or not np.all(can<=times+1e-6)
            or abs(times[-1]-row['cutoff_timestamp_s'])>1e-6):raise ValueError('Future/nonmonotonic observed history')
    return chosen


def metric_reference(path):
    audit=json.loads((path/'audit.json').read_text());results=json.loads((path/'results.json').read_text())
    if (audit['schema'],audit['status'],audit['rows'],audit['windows'])!=('miniworld-deterministic-residual-development-audit-v1','passed',352,32):raise ValueError('Require completed independent residual development audit')
    if audit['source_sha256']['results']!=digest(path/'results.json'):raise ValueError('Audited metrics changed')
    rows=[r for r in results['rows'] if r['mode'] in (MODE,CONTROL)]
    lookup={(r['sample_id'],r['mode']):r for r in rows}
    if len(rows)!=64 or len(lookup)!=64 or any(r['partition']!='dev' or r['evaluated_frame_indices']!=list(range(1,9)) for r in rows):raise ValueError('Only32dev future-frame metrics allowed')
    return results,lookup


def association(dev,lookup):
    paired=[]
    for r in dev:
        sid=r['sample_id'];a,b=lookup[sid,MODE],lookup[sid,CONTROL]
        if any(a[k]!=b[k] or a[k]!=r[k] for k in ('route','recording_day')):raise ValueError('Metric route/day mismatch')
        paired.append({**r,'residual_minus_repeat_lpips':a['lpips']-b['lpips'],
            'residual_minus_repeat_ssim':a['ssim']-b['ssim'],
            'residual_lpips':a['lpips'],'repeat_lpips':b['lpips']})
    route_rows=[]
    for route,rs in group_rows(paired,'route').items():
        route_rows.append({'route':route,'recording_day':rs[0]['recording_day'],'windows':len(rs),
            **{key:float(np.mean([r[key] for r in rs])) for key in
                ('mean_rgb','residual_minus_repeat_lpips','residual_minus_repeat_ssim','residual_lpips','repeat_lpips')}})
    correlation={level:{key:correlations([r['mean_rgb'] for r in rs],[r[key] for r in rs])
        for key in ('residual_minus_repeat_lpips','residual_minus_repeat_ssim')}
        for level,rs in (('windows_descriptive_clustered',paired),('routes_descriptive_n4',route_rows))}
    buckets={str(t):{name:{'windows':len(rs),'routes':len({r['route'] for r in rs}),
        'mean_residual_minus_repeat_lpips':float(np.mean([r['residual_minus_repeat_lpips'] for r in rs])) if rs else None,
        'mean_residual_minus_repeat_ssim':float(np.mean([r['residual_minus_repeat_ssim'] for r in rs])) if rs else None}
        for name,rs in (('below',[r for r in paired if r['mean_rgb']<t]),('at_or_above',[r for r in paired if r['mean_rgb']>=t]))}
        for t in THRESHOLDS}
    return {'metric_candidate':MODE,'metric_control':CONTROL,'routes':route_rows,'correlations':correlation,
        'threshold_buckets':buckets,'windows':paired,
        'interpretation':'LPIPS delta positive means worse than copy; SSIM delta positive means better. Window correlations are clustered descriptive summaries, not32 independent trials. Four routes cannot establish mechanism/causality; no p-value or success gate is computed.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-run',type=Path,required=True);parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--plan-only',action='store_true');args=parser.parse_args()
    data_run=args.data_run.resolve();reference=args.reference.resolve();out=args.out.resolve()
    manifest_path=data_run/'data/manifest.json';chosen=select_metadata(json.loads(manifest_path.read_text()))
    sources=[{k:r[k] for k in ('sample_id','file','sha256','eval_partition','route','recording_day','cutoff_timestamp_s')}
        for r in chosen]
    identity={'source_code_sha256':digest(Path(__file__)),'manifest_sha256':digest(manifest_path),
        'reference_audit_sha256':digest(reference/'audit.json'),'reference_results_sha256':digest(reference/'results.json')}
    settings={'thresholds_mean_rgb_strict_lt':list(THRESHOLDS),'brightness':'Mean of all uint8 RGB channel values in history_rgb[-1], float64 accumulation, range0..255; not photometric luminance',
        'partitions':list(PARTITIONS),'expected_windows':{'train':1024,'dev':32},
        'groups':'Use all selected windows from each route/day; report unit mean<threshold, any window<threshold, all windows<threshold. Not full native route/day footage coverage.',
        'distribution_quantiles':list(QUANTILES),'metrics':'Existing independently audited residual2048 minus repeat_current; future frames1..8 scores only, no new future RGB read',
        'association':'Pearson and average-tie Spearman at window and complete selected-route aggregate level; descriptive, no pvalues, no causal or acceptance claim',
        'npz_policy':'Hash full archive raw bytes for source integrity, but decompress only history_rgb.npy; use its last frame, never open future rgb.npy member or test payloads; no .pt cache',
        'hypothesis_origin':'Development diagnostic requested after observing blur on fixed night dev preview3a5215e011885ae8-000; data-dependent, not preregistered research',
        'limits':['Mean RGB is not a reliable night classifier: exposure, headlights, tunnels, shadows and weather affect it','Counted route/day groups reflect only selected windows, not every frame in full recordings','No training sampling, checkpoint, weights or acceptance gate is changed','Four development routes cannot identify why the model blurs']}
    if args.plan_only:
        if out.exists() and any(out.iterdir()):raise FileExistsError('Use a new diagnostic directory')
        plan={'schema':'miniworld-observed-brightness-plan-v1','created_utc':datetime.now(timezone.utc).isoformat(),
            'command':shlex.join([sys.executable,*sys.argv]),'data_run':str(data_run),'reference':str(reference),
            'identity':identity,'settings':settings,'sources':sources,'scan_started':False}
        atomic_json(out/'plan.json',plan);print(json.dumps({'status':'planned','windows':len(sources),'plan_sha256':digest(out/'plan.json')}));return
    plan=json.loads((out/'plan.json').read_text())
    if plan['identity']!=identity or plan['settings']!=settings or plan['sources']!=sources:raise ValueError('Predeclared plan/source identities changed')
    if (out/'results.json').exists():raise FileExistsError('Preserve completed diagnostic')
    results,lookup=metric_reference(reference)
    if results['plan']['manifest_sha256']!=identity['manifest_sha256']:raise ValueError('Metric cohort differs')
    began=time.monotonic();rows=[]
    for i,r in enumerate(chosen):
        path=(manifest_path.parent/r['file']).resolve()
        if not path.is_relative_to(manifest_path.parent) or digest(path)!=r['sha256']:raise ValueError('Source changed: '+r['sample_id'])
        measured=current_brightness(path)
        rows.append({**{k:r[k] for k in ('sample_id','route','recording_day','source_folder','segment_key')},
            'partition':r['eval_partition'],'source_file':r['file'],'source_sha256':r['sha256'],**measured})
        if (i+1)%128==0:print(json.dumps({'scanned_observed_windows':i+1,'total':len(chosen)}),flush=True)
    if {k:digest(p) for k,p in (('source_code_sha256',Path(__file__)),('manifest_sha256',manifest_path),
        ('reference_audit_sha256',reference/'audit.json'),('reference_results_sha256',reference/'results.json'))}!=identity:
        raise ValueError('Source changed during scan')
    report={'schema':'miniworld-observed-brightness-v1','status':'complete','completed_utc':datetime.now(timezone.utc).isoformat(),
        'command':shlex.join([sys.executable,*sys.argv]),'plan_sha256':digest(out/'plan.json'),'identity':identity,
        'settings':settings,'partition_summary':{p:summarize_partition([r for r in rows if r['partition']==p]) for p in PARTITIONS},
        'development_association':association([r for r in rows if r['partition']=='dev'],lookup),
        'observations':rows,'windows':len(rows),'elapsed_seconds':time.monotonic()-began,
        'gpu_used':False,'test_payloads_opened':0,'future_rgb_arrays_opened':0,'cache_tensors_loaded':0,
        'actual_pixel_member_read':'history_rgb.npy only; contains4past frames, brightness uses only final observation',
        'source_archive_hash_scope':'Entire NPZ bytes hashed for integrity, including opaque compressed bytes of unused members; no future RGB decoded or analyzed',
        'overall_passed':False,'training_data_or_gate_changed':False}
    atomic_json(out/'results.json',report)
    print(json.dumps({'status':'complete','windows':len(rows),'elapsed_seconds':report['elapsed_seconds'],
        'thresholds':{p:v['threshold_coverage'] for p,v in report['partition_summary'].items()},
        'dev_routes':report['development_association']['routes'],'results_sha256':digest(out/'results.json')},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
