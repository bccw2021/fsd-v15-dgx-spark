"""Version a dev-verified compiler correction before any candidate test output.

This preserves the original release, failed attempt, weights and acceptance
contract. It reads prior test row identities only to reject candidate exposure;
no test metric is used in the decision. It does not run cache/inference/training.
"""
from datetime import datetime, timezone
import copy
import json
from pathlib import Path
import numpy as np
from prepare_miniworld_sealed_test_cache import ROOT,sha,validate_release,validate_recipe,source_bindings


def read(path):return json.loads(path.read_text())
def binding(path):return {'file':str(path.relative_to(ROOT)),'sha256':sha(path)}
def write_new(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2);f.write('\n')


def main():
    run=ROOT/'runs/miniworld-optimize-20261207';test=run/'sealed-test-final'
    recipe_path=run/'sealed-final-recipe-deterministic.json';release_path=run/'sealed-test-release-deterministic.json'
    if recipe_path.exists() or release_path.exists():raise FileExistsError('Preserve every frozen release')
    old=validate_release(run,test,run/'sealed-test-release.json')
    failed=test/'evaluation';failure=read(failed/'failure.json')
    if failure!={'stage':'candidate_dev_parity','error_type':'ValueError',
            'error':'Partitioned candidate dev parity failed','rows':192}:
        raise ValueError('Retry applies only to the documented pre-candidate dev parity failure')
    if (failed/'results.json').exists():raise ValueError('An actual completed test cannot be reclassified as unseen')
    identities=[(r['sample_id'],r['mode']) for r in map(json.loads,(failed/'rows.jsonl').read_text().splitlines())]
    expected=[(s,m) for s in old['release_info']['sample_ids'] for m in old['recipe']['baselines']]
    if identities!=expected:raise ValueError('Prior attempt must contain baseline rows only')
    repro_path=run/'deterministic-compiler-reproducibility/audit.json';repro=read(repro_path)
    if (repro['schema']!='miniworld-deterministic-compiler-reproducibility-audit-v1'
            or repro['status']!='passed' or repro['dev_windows']!=4 or repro['outputs_per_run']!=20
            or repro['cross_process_all20_bitexact'] is not True):
        raise ValueError('Independent cross-process deterministic compiler audit required')
    if any(repro['candidate_binding'][k]!=old['recipe']['candidate'][k] for k in ('sha256','step')):
        raise ValueError('Compiler repair cannot select another checkpoint')
    for group in ('source_sha256','raw_artifact_sha256'):
        for name,digest in repro[group].items():
            path=Path(name)
            if str(path).startswith('/work/'):path=ROOT/path.relative_to('/work')
            elif not path.is_absolute():path=ROOT/path
            if sha(path)!=digest:raise ValueError('Reproducibility audit evidence changed: '+name)
    dev=run/'perceptual4-compiled-deterministic-dev32'
    result=read(dev/'results.json');audit=read(dev/'audit.json');launch=read(dev.with_name(dev.name+'.launch.json'))
    if launch['status']!='complete' or not launch['inductor_deterministic'] or not launch['inductor_deterministic_after_entry']:
        raise ValueError('Complete deterministic full32 launch required')
    wrapper='scripts/run_miniworld_deterministic_compile.py'
    if launch['wrapper_sha256']!=sha(ROOT/wrapper):raise ValueError('Wrapper changed')
    if launch['entry']!='scripts/evaluate_miniworld_perceptual4_compiled.py':raise ValueError('Wrong development entry')
    first_launch=repro['launch_bindings']['partition-parity-deterministic-a']
    for key in ('environment','wrapper_sha256','compiler_source_sha256','torch_version'):
        if launch[key]!=first_launch[key]:raise ValueError('Full32 compiler runtime differs from reproduced runtime: '+key)
    if (launch['entry_sha256']!=sha(ROOT/launch['entry']) or
            launch['entry_sha256']!=result['plan']['code_sha256'][launch['entry']]):
        raise ValueError('Full32 entry differs from frozen evaluator')
    if audit['status']!='passed' or audit['windows']!=32 or result['status']!='complete':
        raise ValueError('Complete independently audited full32 dev required')
    # Bind the complete development run to the separately reproduced runtime,
    # rather than treating another passing quality score as numerical parity.
    diagnostic=run/'partition-parity-deterministic-a'
    originals=[r for r in read(diagnostic/'rows.json') if r['arm']=='original' and r['index']==0]
    if len(originals)!=4:raise ValueError('Four fixed diagnostic references required')
    lookup={r['sample_id']:r for r in result['rows'] if r['mode']==result['plan']['mode']}
    for r in originals:
        actual=lookup[r['sample_id']]
        if sha(dev/actual['raw_file'])!=actual['raw_sha256'] or sha(diagnostic/r['file'])!=r['sha256']:
            raise ValueError('Development raw changed')
        with np.load(dev/actual['raw_file'],allow_pickle=False) as a,np.load(diagnostic/r['file'],allow_pickle=False) as b:
            if set(a.files)!=set(b.files) or any(not np.array_equal(a[k],b[k]) for k in a.files):
                raise ValueError('Complete32 run differs from reproduced compiler recipe')
    recipe=copy.deepcopy(old['recipe']);recipe['created_utc']=datetime.now(timezone.utc).isoformat()
    recipe['development_evidence']={**recipe['development_evidence'],'directory':str(dev.relative_to(ROOT)),
        'results_sha256':sha(dev/'results.json'),'audit_sha256':sha(dev/'audit.json')}
    recipe['compiler_runtime']={'wrapper':wrapper,'wrapper_sha256':sha(ROOT/wrapper),
        'environment':launch['environment'],'inductor_deterministic':True}
    additional=(wrapper,'scripts/diagnose_miniworld_partition_parity.py',
        'scripts/freeze_miniworld_compiler_retry.py')
    recipe['source_sha256'].update({n:sha(ROOT/n) for n in additional})
    recipe['selection']='Original checkpoint and prediction algorithm retained. Compiler reduction determinism corrected and revalidated solely on development data before any candidate test prediction. No further training or per-route adaptation.'
    recipe['technical_retry']={
        'reason':'Dynamic compiler reduction autotuning changed numerical outputs across processes; fixed reduction selection is independently verified on dev.',
        'predecessor_recipe':binding(run/'sealed-final-recipe.json'),
        'predecessor_release':binding(run/'sealed-test-release.json'),
        'failed_attempt':str(failed.relative_to(ROOT)),
        'failed_artifact_sha256':{n:sha(failed/n) for n in ('plan.json','failure.json','rows.jsonl','parity.json','runtime.json','input-files.json')},
        'prior_test_baseline_rows':192,'prior_test_candidate_rows':0,
        'test_payload_status':'Original release already opened/encoded test observed and future RGB and computed baseline-only metrics; it is not wholly unread. No candidate test prediction or comparison was used for this correction.',
        'test_metrics_used_for_tuning':False,'candidate_weights_changed':False,'quality_or_speed_gates_changed':False,
        'diagnosis':binding(run/'compiled-cache-cross-process-diagnosis.json'),
        'reproducibility_audit':binding(repro_path),
        'development_launch':binding(dev.with_name(dev.name+'.launch.json')),
        'full32_matches_reproduced_fixed4_bitexact':True,
        'cache_original_release_preserved':True}
    for key in ('candidate','algorithm','precision','baselines','metrics'):
        if recipe[key]!=old['recipe'][key]:raise ValueError('Scientific contract changed: '+key)
    validate_recipe(recipe,run,source_bindings(run))
    write_new(recipe_path,recipe)
    release=read(run/'sealed-test-release.json');release['created_utc']=datetime.now(timezone.utc).isoformat()
    release['frozen_recipe']=binding(recipe_path)
    release['technical_retry_of']=binding(run/'sealed-test-release.json')
    release['authorization_basis']='Existing instruction to continue until verified success; versioned compiler reproducibility correction on development only. Preserve original cache release and failed baseline-only attempt.'
    write_new(release_path,release)
    checked=validate_release(run,test,release_path)
    print(json.dumps({'status':'frozen','recipe':binding(recipe_path),'release':binding(release_path),
        'test_windows':len(checked['release_info']['sample_ids']),'prior_test_candidate_rows':0}))


if __name__=='__main__':main()
