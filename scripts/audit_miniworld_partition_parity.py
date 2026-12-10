"""Bounded CPU comparison of DEV-only partition/compiler diagnostic arrays.

Never opens sealed-test rows, payloads, predictions or metrics. The failed
evaluation's JSON parity index and parity/ directory contain only whitelisted
development IDs; both are validated before reading their arrays.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'runs/miniworld-optimize-20261207'
MODE='residual2304_perceptual4_compiled_fused_bf16'
FP32='residual2304_perceptual4'
CANDIDATE='residual2304_perceptual4_compiled_bf16'
BASELINES=('repeat_current','frozen_base','incumbent')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())


def difference(a,b):
    if set(a)!=set(b):raise AssertionError('Compared raw fields differ')
    out={}
    for key in a:
        if a[key].shape!=b[key].shape or a[key].dtype!=b[key].dtype:raise AssertionError('Compared raw shape/dtype differs')
        d=np.abs(a[key].astype(np.float64)-b[key].astype(np.float64))
        out[key]={'exact':bool(np.array_equal(a[key],b[key])),'max_abs':float(d.max()),
            'mean_abs':float(d.mean()),'fraction_changed':float((d>0).mean())}
    return out


def audit(out):
    began=time.monotonic();out=Path(out).resolve()
    if out!=BASE/'partition-parity-diagnostic':raise ValueError('Fixed DEV diagnostic only')
    target=out/'independent-dev-audit.json'
    if target.exists():raise FileExistsError('Preserve existing diagnostic audit')
    plan=read(out/'plan.json');rows=read(out/'rows.json');result=read(out/'results.json');runtime=read(out/'runtime.json')
    source_bindings={};raw_bindings={};checks=0
    def check(value, message):
        nonlocal checks
        if not value:raise AssertionError(message)
        checks+=1
    manifest_path=BASE/'data/manifest.json';manifest=read(manifest_path)
    dev={r['sample_id']:r for r in manifest['samples'] if r['eval_partition']=='dev'}
    ids=plan['preview_ids'];routes=sorted({r['route'] for r in dev.values()})
    check(len(dev)==32 and len(routes)==4 and ids==[min(s for s in dev if dev[s]['route']==r) for r in routes],
        'Not original fixed four DEV previews')
    check(result['status']=='complete' and result['rows']==rows and result['test_payload_opened'] is False
        and plan['test_payload_opened'] is False,'Diagnostic incomplete or wrong scope')
    source=ROOT/'scripts/diagnose_miniworld_partition_parity.py'
    check(sha(source)==plan['code_sha256'],'Diagnostic executable changed')
    expected=[(s,'eager',0) for s in ids]+[(s,a,i) for s in ids for i in range(2) for a in ('original','partitioned')]
    check([(r['sample_id'],r['arm'],r['index']) for r in rows]==expected,'Wrong20 diagnostic schedule')
    history=BASE/'perceptual4-compiled-dev32';pilot=BASE/'residual-perceptual-pilot-evaluation-2304'
    hp=read(history/'plan.json');ha=read(history/'audit.json');hr=read(history/'results.json')
    pa=read(pilot/'audit.json');pr=read(pilot/'results.json')
    check(ha['status']==pa['status']=='passed' and hp['candidate']==plan['candidate'], 'Audited original candidate differs')
    for directory,prior_audit in ((history,ha),(pilot,pa)):
        for name in ('plan.json','results.json','rows.jsonl'):
            check(sha(directory/name)==prior_audit['source_sha256'][name], 'Prior independently audited source changed')
            source_bindings[str((directory/name).relative_to(ROOT))]=sha(directory/name)
        source_bindings[str((directory/'audit.json').relative_to(ROOT))]=sha(directory/'audit.json')
    hlookup={(r['sample_id'],r['mode']):r for r in hr['rows']}
    plookup={(r['sample_id'],r['mode']):r for r in pr['rows']}
    def raw(directory,name,sid,checksum=None,*,baseline=False):
        check(sid in ids and Path(name).name.startswith(sid+'__'),'Raw path not in explicit DEV allowlist')
        path=(directory/name).resolve();check(path.is_relative_to(directory.resolve()),'Raw path escapes directory')
        if directory==BASE/'sealed-test-final/evaluation':
            check(Path(name).parts[0]=='parity','No test output or input file may be opened')
        value=sha(path)
        if checksum is not None:check(value==checksum,'Saved DEV raw bytes changed')
        with np.load(path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        wanted={'prediction'} if baseline and set(arrays)=={'prediction'} else {'prediction','latents'}
        check(set(arrays)==wanted and arrays['prediction'].dtype==np.uint8
            and arrays['prediction'].shape==(9,256,448,3),'Invalid DEV RGB fields/shape')
        if 'latents' in arrays:
            check(arrays['latents'].dtype==np.float32 and arrays['latents'].shape==(1,48,3,16,28)
                and np.isfinite(arrays['latents']).all(),'Invalid DEV latent tensor')
        raw_bindings[str(path.relative_to(ROOT))]=value
        return arrays
    eager={};historic={};actual={};comparisons=[]
    for sid in ids:
        old=plookup[sid,FP32];check(pa['raw_artifact_sha256'][old['raw_file']]==old['raw_sha256'],'FP32 reference raw binding differs')
        eager[sid]=raw(pilot,old['raw_file'],sid,old['raw_sha256'])
        old=hlookup[sid,MODE];check(ha['raw_artifact_sha256'][old['raw_file']]==old['raw_sha256'],'Compiled reference raw binding differs')
        historic[sid]=raw(history,old['raw_file'],sid,old['raw_sha256'])
    for row in rows:
        sid,arm,index=row['sample_id'],row['arm'],row['index']
        check(row['file']==f'{sid}__{arm}_{index}.npz','Unexpected diagnostic raw path')
        a=raw(out,row['file'],sid,row['sha256']);actual[sid,arm,index]=a
        reference=eager[sid] if arm=='eager' else historic[sid]
        d=difference(a,reference)
        check(d['prediction']['exact']==row['rgb_exact'] and d['latents']['exact']==row['latent_exact']
            and d['prediction']['max_abs']==row['rgb_max_abs_0_255']
            and abs(d['prediction']['mean_abs']-row['rgb_mean_abs_0_255'])<1e-12
            and abs(d['latents']['max_abs']-row['latent_max_abs'])<1e-12
            and abs(d['latents']['mean_abs']-row['latent_mean_abs'])<1e-12,'Reported DEV difference differs')
        check(np.array_equal(a['latents'][:,:,:1],eager[sid]['latents'][:,:,:1]),'Independent observed seed changed')
        if arm=='eager':check(all(x['exact'] for x in d.values()),'Eager no longer reproduces audited FP32 reference')
        comparisons.append({'sample_id':sid,'arm':arm,'index':index,'vs_reference':d})
    pairs=[];repeats=[]
    for sid in ids:
        for index in range(2):
            d=difference(actual[sid,'original',index],actual[sid,'partitioned',index])
            check(all(x['exact'] for x in d.values()),'Old/new helper differ in same fresh process')
            pairs.append({'sample_id':sid,'index':index,'difference':d})
        for arm in ('original','partitioned'):
            d=difference(actual[sid,arm,0],actual[sid,arm,1]);check(all(x['exact'] for x in d.values()),'Repeated same-process output differs')
            repeats.append({'sample_id':sid,'arm':arm,'difference':d})
    check(runtime['compiled']['restored'] is True and runtime['compiled']['model_tensors_unchanged'] is True,
        'Diagnostic compiled restoration evidence absent')
    calls=runtime['compiled']['calls'];check(len(calls)==32 and all(c['status']=='complete' for c in calls),'Need32 actual compiled prefix calls')
    # JSON parity index only contains development samples, established by the
    # frozen evaluator source's parity loops; no sealed-test row log is read.
    failed=BASE/'sealed-test-final/evaluation';failure=read(failed/'failure.json');parities=read(failed/'parity.json')
    check(failure=={'stage':'candidate_dev_parity','error_type':'ValueError',
        'error':'Partitioned candidate dev parity failed','rows':192},'Failure stage differs')
    check([(r['sample_id'],r['mode']) for r in parities]==[(s,m) for s in ids for m in BASELINES]+[(ids[0],CANDIDATE)],
        'Failure parity index includes unexpected or non-dev rows')
    baseline_checks=[]
    for row in parities[:-1]:
        sid,mode=row['sample_id'],row['mode'];old=plookup[sid,mode]
        a=raw(failed,row['raw_file'],sid,row['raw_sha256'],baseline=True)
        b=raw(pilot,old['raw_file'],sid,old['raw_sha256'],baseline=True)
        d=difference(a,b);check(all(v['exact'] for v in d.values()),'Original baseline DEV parity differs')
        baseline_checks.append({'sample_id':sid,'mode':mode,'exact':True})
    row=parities[-1];first=ids[0];a=raw(failed,row['raw_file'],first,row['raw_sha256'])
    failed_comparison=difference(a,actual[first,'original',0])
    check(all(v['exact'] for v in failed_comparison.values()),'Failed candidate DEV parity differs from new diagnostic')
    candidate_test_files=list((failed/'raw').glob('*__'+CANDIDATE+'.npz'))
    check(not candidate_test_files,'Candidate test raw already exists; stop this dev-only diagnostic')
    replay=BASE/'perceptual4-compiled-dev32-replay';replay_plan=read(replay/'plan.json')
    check(replay_plan['candidate']==hp['candidate'] and replay_plan['code_sha256']==hp['code_sha256'],
        'Unchanged original compiled evaluator replay differs in model/source')
    replay_name=f'raw/{first}__{MODE}.npz'
    if not (replay/replay_name).is_file():raise FileNotFoundError('Wait only for saved first DEV replay output')
    replay_records=[json.loads(line) for line in (replay/'rows.jsonl').read_text().splitlines() if line.strip()]
    replay_row=next(r for r in replay_records if r['sample_id']==first and r['mode']==MODE)
    replay_raw=raw(replay,replay_name,first,replay_row['raw_sha256'])
    replay_comparison={'vs_diagnostic':difference(replay_raw,actual[first,'original',0]),
        'vs_failed_dev_parity':difference(replay_raw,a),'vs_historical_compiled':difference(replay_raw,historic[first])}
    recipe=read(BASE/'sealed-final-recipe.json');release=read(BASE/'sealed-test-release.json');contract=read(BASE/'optimization-contract.json')
    check(release['frozen_recipe']['sha256']==sha(BASE/'sealed-final-recipe.json')
        and recipe['development_evidence']['results_sha256']==sha(history/'results.json')
        and recipe['development_evidence']['audit_sha256']==sha(history/'audit.json'),'Original release/recipe binding differs')
    for name,checksum in recipe['source_sha256'].items():check(sha(ROOT/name)==checksum,'Frozen recipe source changed')
    for p in (source,Path(__file__),manifest_path,out/'plan.json',out/'rows.json',out/'results.json',out/'runtime.json',
            failed/'failure.json',failed/'parity.json',replay/'plan.json',BASE/'sealed-final-recipe.json',
            BASE/'sealed-test-release.json',BASE/'optimization-contract.json'):
        source_bindings[str(p.relative_to(ROOT))]=sha(p)
    result={'schema':'miniworld-partition-parity-dev-audit-v1','status':'passed_diagnostic_only',
        'completed_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-began,'checks':checks,
        'dev_ids':ids,'diagnostic_saved_outputs':20,'eager_fp32_exact_windows':4,
        'old_new_same_process_exact_pairs':pairs,'within_helper_two_repeat_exact_groups':repeats,
        'diagnostic_vs_prior_outputs':comparisons,'original_baseline_dev_parities':baseline_checks,
        'failed_candidate_dev_vs_diagnostic':failed_comparison,'first_dev_replay_comparisons':replay_comparison,
        'candidate_test_raw_files_observed_by_names_only':len(candidate_test_files),
        'failure_record_baseline_rows':192,'failure_record_binding':source_bindings[str((failed/'failure.json').relative_to(ROOT))],
        'source_sha256':source_bindings,'raw_dev_artifact_sha256':raw_bindings,
        'retry_policy':{'frozen_test_policy':contract['frozen_test_policy'],
            'classification':'Technical DEV reproducibility failure before saved candidate test predictions; not an observed candidate test quality failure.',
            'required_provenance':['Preserve original recipe, release, failed attempt and all artifacts; do not overwrite or relabel the test as wholly unopened.',
                'Record candidate_test_predictions=0 separately from already encoded test labels and192 saved/scored baseline outputs. No-test-quality-inspected assertion is operator provenance, not proven by these files.',
                'Identify and correct compiler/runtime behavior using DEV only. Require repeated fresh-process DEV exact parity, complete32 DEV quality and speed gates and independent audit before any retry.',
                'If executable/runtime recipe changes, create a versioned repair recipe/release referencing the old release, failure and exact changes. Same checkpoint, all64 IDs, three original baselines and original metrics/CI/speed gates; no per-case adaptation.',
                'Retain the exact DEV parity gate; do not merely replace the old reference with a drifting replay or loosen tolerance to pass.',
                'A new test attempt must link prior baseline/cache reuse by bytes and frozen algorithm; preserve attempt lineage and ultimately audit all64 candidate comparisons.'],
            'retry_authorized_by_this_record':False},
        'limits':['No sealed-test NPZ/PT, raw output, row log or metrics opened by this auditor. Only DEV arrays under explicit IDs, plus failure/parity/release metadata.',
            'Diagnostic plan binds its own executable and checkpoint; transitive current source hashes are retrospectively checked against the pre-existing frozen recipe, not claimed to be a complete process-start trace.',
            'Same-process helper equivalence and repeated outputs do not identify the compiler root cause or prove cross-process determinism.',
            'First replay output alone is a partial DEV reproducibility check, not a complete replay quality audit.'],
        'gpu_used':False,'test_payload_opened':False,'test_metrics_read':False,'quality_or_latency_gate_recomputed':False,
        'overall_passed':False}
    target.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:result[k] for k in ('status','checks','elapsed_seconds','failed_candidate_dev_vs_diagnostic','first_dev_replay_comparisons')},indent=2),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=BASE/'partition-parity-diagnostic')
    audit(parser.parse_args().out)
