"""CPU verification of saved canonical Gaussian bytes, not CUDA RNG replay.

Only the audited strong main320 and its 32 observed-input sidecars are read.
The interpretation and original acceptance contract are never modified.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'runs/miniworld-optimize-20261207'
STOCHASTIC=('incumbent','frozen_base','lora500_scale0.01','t0_0.25','t0_0.5','t0_0.75',
            'bridge2048_rho0.5','image_strong2048_rho0.5')
DETERMINISTIC=('repeat_current','static_prior_decode')
MISSING_SEED=('incumbent','lora500_scale0.01')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def expected_seed(sid):
    # Independent implementation of the frozen sample_seed(sid,17) formula.
    return int.from_bytes(hashlib.sha256(f'miniworld-expanded:17:{sid}'.encode()).digest()[:8],'big')%(2**63-1)


def require(ok,message):
    if not ok:raise ValueError(message)


def validate_window(sid,noise,rows):
    require(noise.dtype==np.float32 and noise.shape==(1,48,3,16,28)
            and bool(np.isfinite(noise).all()),'Gaussian must be finite FP32[1,48,3,16,28]')
    checksum=hashlib.sha256(np.ascontiguousarray(noise).tobytes()).hexdigest()
    require(set(rows)==set(STOCHASTIC+DETERMINISTIC),'Main ten-mode matrix differs')
    explicit=[];missing=[]
    for mode,row in rows.items():
        require(row['sample_id']==sid and row['partition']=='dev','Only the fixed dev window is allowed')
        if 'noise_seed' in row:
            require(isinstance(row['noise_seed'],int) and not isinstance(row['noise_seed'],bool)
                    and row['noise_seed']==expected_seed(sid),'Explicit canonical seed changed')
            explicit.append(mode)
        elif mode in STOCHASTIC:missing.append(mode)
        if mode in STOCHASTIC:require(row.get('noise_sha256')==checksum,'Stochastic Gaussian hash differs from actual bytes')
        else:require('noise_sha256' not in row,'Deterministic mode must not claim Gaussian consumption')
    require(set(missing)==set(MISSING_SEED),'Historical explicit-seed missingness differs')
    return {'sample_id':sid,'expected_sample_seed':expected_seed(sid),'actual_gaussian_sha256':checksum,
        'stochastic_modes_with_matching_actual_hash':list(STOCHASTIC),'modes_with_explicit_seed_verified':sorted(explicit),
        'historical_modes_missing_explicit_seed':sorted(missing),'deterministic_gaussian_status':{m:'not_applicable' for m in DETERMINISTIC},
        'static_prior_decode_seed_field':'Inherited preparation metadata is checked but does not mean this deterministic decode consumed Gaussian'}


def run(reference,interpretation,out):
    reference=Path(reference).resolve();interpretation=Path(interpretation).resolve();out=Path(out).resolve()
    require(reference==BASE/'image-strong-evaluation-2048' and interpretation==BASE/'paired-noise-interpretation.json','Use the fixed source and interpretation')
    require(not out.exists(),'Preserve existing verification; use a new output path to rerun')
    require(not torch.cuda.is_initialized(),'CPU only')
    read=lambda p:json.loads(Path(p).read_text())
    plan=read(reference/'plan.json');result=read(reference/'results.json');audit=read(reference/'audit.json')
    interp=read(interpretation);contract=read(BASE/'optimization-contract.json')
    require(interp['schema']=='miniworld-paired-noise-interpretation-v1' and interp['root_adopted'] is True
            and interp['original_contract_modified'] is False and interp['test_authorized'] is False
            and interp['test_evaluated'] is False and interp['overall_passed'] is False
            and interp['deterministic_gaussian_status']=='not_applicable' and interp['fake_noise_hash_permitted'] is False,
            'Interpretation identity/scope differs')
    interpretation_files={'optimization_contract':BASE/'optimization-contract.json',
        'deterministic_residual_decision':BASE/'deterministic-residual-decision.json',
        'deterministic_residual_evaluator':ROOT/'scripts/evaluate_miniworld_deterministic_residual.py'}
    require(all(interp['source_sha256'][k]==digest(p) for k,p in interpretation_files.items()),'Interpretation source changed')
    require(contract['quality_gate']['paired_noise'] is True
            and 'repeat current observed frame' in contract['quality_gate']['comparison_baselines']
            and contract['quality_gate']['bootstrap_replicates']==10000 and contract['quality_gate']['bootstrap_seed']==17,
            'Original contract evidence differs')
    require((audit['schema'],audit['status'],audit['windows'],audit['rows'],audit['new_metric_rows_recomputed'])
            ==('miniworld-image-strong-development-audit-v1','passed',32,320,64),'Completed independent strong audit required')
    require(audit['test_images_or_predictions_read'] is False and result['test_evaluated'] is False
            and result['overall_passed'] is False and result['selection_is_final_test_authorization'] is False,'Scope changed')
    names={'plan':'plan.json','results':'results.json','rows':'rows.jsonl','inputs':'input-files.json','prior_encodings':'prior-encodings.json'}
    require(all(audit['source_sha256'][k]==digest(reference/v) for k,v in names.items()),'Five evaluated source bindings changed')
    require(audit['source_sha256']['audit_code']==digest(ROOT/'scripts/audit_miniworld_image_strong_evaluation.py'), 'Audit code changed')
    require(result['plan']==plan and plan['seed']==17 and plan['metric_frames']==list(range(1,9)),'Global seed or plan differs')
    require(all(digest(ROOT/name)==value for name,value in plan['code_sha256'].items()),'Frozen execution source changed')
    mp=BASE/'data/manifest.json';ip=BASE/'cache/index.json';manifest=read(mp)
    require(digest(mp)==plan['manifest_sha256']==audit['source_sha256']['manifest']
            and digest(ip)==plan['cache_index_sha256']==audit['source_sha256']['cache_index'],'Data manifest/cache binding changed')
    dev={r['sample_id']:r for r in manifest['samples'] if r['eval_partition']=='dev'}
    samples={r['sample_id']:r for r in plan['samples']}
    require(len(dev)==len(samples)==32 and set(samples)==set(dev)
            and all(r['partition']=='dev' and r['split']=='val' for r in samples.values()),'Only the fixed newdev32 is allowed')
    rows=[json.loads(line) for line in (reference/'rows.jsonl').read_text().splitlines()]
    require(rows==result['rows'] and len(rows)==320,'Main320 differs; supplemental weak rows must stay excluded')
    lookup={(r['sample_id'],r['mode']):r for r in rows}
    require(len(lookup)==320 and set(lookup)=={(sid,m) for sid in dev for m in STOCHASTIC+DETERMINISTIC},'Missing or duplicate main rows')
    inputs=read(reference/'input-files.json');require(inputs==result['input_files'],'Inputs index differs')
    indexed={r['sample_id']:r for r in inputs};require(len(inputs)==len(indexed)==32 and set(indexed)==set(dev),'Input coverage differs')
    records=[];first=None
    for sid in sorted(dev):
        record=indexed[sid];relative=Path(record['file'])
        require(relative.parts==('inputs',sid+'.npz'),'Only observed input sidecars may be opened')
        path=reference/relative
        require(digest(path)==record['sha256']==audit['input_artifact_sha256'][record['file']],'Actual input file binding changed')
        with np.load(path,allow_pickle=False) as saved:
            require(set(saved.files)=={'condition','initial_latent','gaussian_noise','observed_rgb'},'Unexpected observed-input schema')
            noise=saved['gaussian_noise']
        selected={m:lookup[sid,m] for m in STOCHASTIC+DETERMINISTIC}
        require(all(r['route']==dev[sid]['route'] and r['recording_day']==dev[sid]['recording_day'] for r in selected.values()),'Route/date changed')
        value=validate_window(sid,noise,selected);value.update(route=dev[sid]['route'],recording_day=dev[sid]['recording_day'],input_file=record['file'],input_file_sha256=record['sha256'])
        records.append(value)
        if first is None:first=(sid,noise.copy(),copy.deepcopy(selected))
    sid,noise,selected=first
    bad_noise=noise.copy();bad_noise.reshape(-1)[0]=np.nextafter(bad_noise.reshape(-1)[0],np.float32(np.inf))
    bad_seed=copy.deepcopy(selected);bad_seed['frozen_base']['noise_seed']+=1
    negatives=[]
    for name,n,r in [('actual Gaussian byte tamper',bad_noise,selected),('explicit seed tamper',noise,bad_seed)]:
        try:validate_window(sid,n,r)
        except ValueError as error:negatives.append({'case':name,'rejected':True,'reason':str(error)})
        else:raise AssertionError('Tampering was not rejected: '+name)
    require(not torch.cuda.is_initialized(),'CPU verification initialized CUDA')
    report={'schema':'miniworld-canonical-noise-verification-v1','status':'verified_saved_noise_and_seed_evidence',
        'created_utc':datetime.now(timezone.utc).isoformat(),'canonical_noise_verification_completed':True,
        'windows':32,'main_rows':320,'stochastic_rows_with_actual_hash_verified':256,
        'stochastic_rows_with_explicit_sample_seed_verified':192,'historical_stochastic_rows_missing_explicit_seed':64,
        'deterministic_rows':64,'all_explicit_noise_seed_fields_verified':224,'global_seed':17,
        'interpretation_binding':{'file':str(interpretation),'sha256':digest(interpretation),
            'review':'The original contract explicitly includes deterministic repeat-current. The separate interpretation preserves stochastic canonical-noise pairing and labels deterministic Gaussian N/A. It is a documented interpretation of heterogeneous comparisons, not flow equivalence or test authorization.',
            'pending_field_in_original_left_unchanged':interp['canonical_noise_verification']},
        'source_sha256':{'verification_code':digest(Path(__file__)),'reference_audit':digest(reference/'audit.json'),
            **{k:digest(reference/v) for k,v in names.items()},'manifest':digest(mp),'cache_index':digest(ip),
            'sample_seed_source':digest(ROOT/'scripts/evaluate_miniworld_expanded.py'),
            'noise_for_source':digest(ROOT/'scripts/evaluate_miniworld_lora_ablations.py'),
            **{k:digest(p) for k,p in interpretation_files.items()}},
        'windows_verified':records,'tamper_negative_checks':negatives,
        'gaussian_hash_algorithm':'SHA256 of contiguous FP32 Gaussian .tobytes(), all three slots before observed-seed replacement; distinct from independent observed seed latent',
        'historical_seed_limit':'incumbent and lora500_scale0.01 omit an explicit per-row noise_seed. Their actual noise hash matches each saved canonical Gaussian; seed attribution also depends on the fixed seed17 plan and hash-bound source. No missing row field is invented.',
        'deterministic_metadata_limit':'static_prior_decode inherits a noise_seed metadata field from input preparation; its seed is verified but Gaussian consumption is N/A, as for repeat_current. No noise hash is fabricated for any deterministic candidate.',
        'cuda_rng_replayed':False,'deterministic_candidate_evaluated':False,'gpu_used':False,'cuda_initialized':False,
        'test_payloads_read':False,'test_evaluated':False,'test_authorized':False,'overall_passed':False,
        'limitations':'CPU hashes already saved Gaussian arrays; does not regenerate CUDA RNG, rerun models, rescore pixels, integrate over multiple Gaussian realizations, amend the contract, or authorize independent test access.'}
    with out.open('x') as f:json.dump(report,f,indent=2,ensure_ascii=False);f.write('\n')
    print(json.dumps({k:report[k] for k in ('status','windows','stochastic_rows_with_actual_hash_verified','stochastic_rows_with_explicit_sample_seed_verified','historical_stochastic_rows_missing_explicit_seed','all_explicit_noise_seed_fields_verified','tamper_negative_checks')}),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=BASE/'image-strong-evaluation-2048')
    p.add_argument('--interpretation',type=Path,default=BASE/'paired-noise-interpretation.json')
    p.add_argument('--out',type=Path,default=BASE/'canonical-noise-verification.json')
    a=p.parse_args();run(a.reference,a.interpretation,a.out)
