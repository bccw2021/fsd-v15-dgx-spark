"""Read only allowlisted sealed-test metadata and propose an isolated cache layout.

Does not open NPZ/PT/image/video payloads, create aliases/caches, load models,
select a recipe, or release test inference. Manifest JSON includes labels; they
are parsed by JSON but never selected, printed, compared or returned here.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ALLOWLIST=('sample_id','file','sha256','split','eval_partition','route','recording_day')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def inside(base,relative):
    p=(base/relative).resolve()
    if Path(relative).is_absolute() or not p.is_relative_to(base.resolve()):raise ValueError('Data path escapes declared root')
    return p


def inspect(data_run,test_run):
    data_run=Path(data_run).resolve();test_run=Path(test_run).resolve()
    if test_run==data_run or data_run.is_relative_to(test_run):raise ValueError('Test run must not replace or contain original run')
    if any(test_run.is_relative_to(data_run/n) for n in ('data','cache','static-prior-train')):
        raise ValueError('Test run must not write inside original immutable data/cache/prior')
    mp=data_run/'data/manifest.json';ip=data_run/'cache/index.json';rp=data_run/'data-reservation.json'
    manifest=json.loads(mp.read_text());index=json.loads(ip.read_text());reservation=json.loads(rp.read_text())
    if manifest['status']!='complete' or index['manifest_sha256']!=sha(mp):raise ValueError('Manifest/cache identity mismatch')
    if canonical(index['identity'])!=index['identity_sha256']:raise ValueError('Encoding identity digest differs')
    rows=[{k:row[k] for k in ALLOWLIST} for row in manifest['samples']]
    if len({row['sample_id'] for row in rows})!=len(rows):raise ValueError('Duplicate sample identity')
    tests=sorted((row for row in rows if row['eval_partition']=='test'),key=lambda row:row['sample_id'])
    non_test=[row for row in rows if row['eval_partition']!='test']
    if len(tests)!=64 or any(r['split']!='val' for r in tests):raise ValueError('Expected exactly64 original val-source test windows')
    groups=defaultdict(list)
    for row in tests:
        path=inside(data_run/'data',row['file'])
        if not path.is_file():raise FileNotFoundError('Exported test NPZ path absent')
        groups[row['route']].append(row)
    days=Counter(row['recording_day'] for row in tests)
    if len(groups)!=8 or len(days)!=8 or set(days.values())!={8} or any(len(g)!=8 for g in groups.values()):
        raise ValueError('Require8 routes/days each with8 windows')
    if any(len({r['recording_day'] for r in g})!=1 for g in groups.values()):raise ValueError('Route crosses days')
    if {r['recording_day'] for r in non_test}&set(days) or {r['route'] for r in non_test}&set(groups):
        raise ValueError('Test route/day overlaps train/dev')
    if set(reservation['partition_days']['test'])!=set(days):raise ValueError('Test days differ from frozen reservation')
    if set(days)&set(reservation['previously_seen_or_screened_days']):raise ValueError('Reserved test date was previously screened')
    counts=Counter(row['partition'] for row in index['samples'])
    if counts!={'train':1024,'dev':32} or index['complete_partitions']!=['dev','train']:
        raise ValueError('Original1056 cache changed or contains test')
    if {r['sample_id'] for r in tests}&{r['sample_id'] for r in index['samples']}:
        raise ValueError('Test already present in source cache')
    cache=test_run/'cache';source_cache=(data_run/'cache').resolve()
    if cache.resolve()==source_cache or cache.resolve().is_relative_to(source_cache):raise ValueError('Proposed output cache aliases original cache')
    data=test_run/'data'
    if data.exists() and data.resolve()!=(data_run/'data').resolve():
        candidate=data/'manifest.json'
        if not candidate.is_file() or sha(candidate)!=sha(mp):raise ValueError('Existing isolated data manifest differs')
    source_files=index['identity']['code_sha256'];source_ok={}
    for name,digest in source_files.items():
        source_ok[name]=sha(ROOT/name)==digest
    if not all(source_ok.values()):raise ValueError('Frozen encoder implementation changed')
    baselines=json.loads((data_run/'lora-original/dev-evaluation/plan.json').read_text())
    incumbent=baselines['incumbent']
    if set(incumbent['training_recording_days'])&set(days):raise ValueError('Incumbent ancestor overlaps test day')
    return {'schema':'miniworld-sealed-test-metadata-readiness-v1','status':'metadata_layout_validated_only',
        'created_utc':datetime.now(timezone.utc).isoformat(),'data_run':str(data_run),'proposed_test_run':str(test_run),
        'manifest_sha256':sha(mp),'original_cache_index_sha256':sha(ip),'reservation_sha256':sha(rp),
        'original_cache_samples':dict(counts),'test_windows':64,'test_routes':8,'test_recording_days':8,
        'complete_route_day_one_to_one':True,'windows_per_group':8,
        'groups':[{'route':route,'recording_day':g[0]['recording_day'],'sample_ids':[r['sample_id'] for r in g]} for route,g in sorted(groups.items())],
        'sample_allowlist':list(ALLOWLIST),'samples':tests,'payload_exists_checked_by_stat_only':True,
        'payload_content_hashes_not_recomputed':True,'original_cache_unchanged_sha256':sha(ip),
        'encoder_identity_sha256':index['identity_sha256'],'frozen_encoder_source_checks':source_ok,
        'shared_identity_condition':'Preserve full original manifest bytes and frozen encoder weights/code/runtime. Before actual cache build compare encoder_identity(test_inventory) exactly to source index identity.',
        'proposed_layout':{'data_alias':str(data),'data_alias_target':str(data_run/'data'),'cache':str(cache),
            'cache_identity':'same frozen encoding identity, independent64-row test index','data_alias_created':False,'cache_created':False},
        'candidate_validation':'Read selected checkpoint with ORIGINAL training inventory/audit; separately load TEST inventory. Do not replace training cache hash or relabel test as dev.',
        'baseline_recipes':{'repeat_current':'Repeat observed single RGB frame nine times, no Gaussian.',
            'frozen_base':'Frozen MotionEngine.generate(static_base,steps=8), cfg1, static pose0, feature_mode none, original FP32 Wan decode/BF16 DiT; before LoRA injection.',
            'incumbent':{'algorithm':'Frozen diagnose_miniworld_quality.generate(engine,sample,8,1,.01), original sample_sequential and FP32 VAE; before LoRA injection.',
                'checkpoint':incumbent['checkpoint']},
            'noise':'Same full CUDA FP32 Gaussian shape[1,48,3,16,28] with sample_seed(id,17) for stochastic baselines; deterministic repeat/candidate use N/A.'},
        'group_statistics':'Average8 future frames/window, average8 windows/route, equal8 routes; paired10000-bootstrap seed17. Recording-day groups are identical here; report both without treating them as independent replications.',
        'required_new_entrypoints':['isolated cache wrapper with fixed-recipe release and original-index immutability guard',
            'test64 evaluator with separate training/test inventories, strict test allowlist, four fixed modes and original baselines',
            'independent CPU test-output audit with actual observations/noise/weights/source and route/day CI bindings'],
        'metadata_access_disclosure':{'file':'test-metadata-access-disclosure.json','sha256':sha(data_run/'test-metadata-access-disclosure.json')},
        'script_sha256':sha(Path(__file__)),'test_NPZ_or_images_opened':False,'test_future_label_values_used_or_printed':False,
        'test_inference_run':False,'test_metrics_computed':False,'recipe_selected':False,'test_release_authorized':False,'overall_passed':False,
        'limitation':'This is metadata/path planning, not an actual cache, weight/runtime parity check, baseline replay, final recipe freeze or test access authorization.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-run',type=Path,default=ROOT/'runs/miniworld-optimize-20261207')
    p.add_argument('--test-run',type=Path,required=True);p.add_argument('--out',type=Path)
    args=p.parse_args();result=inspect(args.data_run,args.test_run)
    if args.out:
        if args.out.exists():raise FileExistsError('Preserve prior metadata evidence')
        args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('status','test_windows','test_routes','test_recording_days','encoder_identity_sha256','test_release_authorized')}))
