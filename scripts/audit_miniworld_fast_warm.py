"""Independent CPU artifact audit of the complete four-window fast-warm v2 run.

Scores all12 saved outputs again. Repetition identity, pre-clamp finite checks,
precision and model restoration are source-bound runtime records: only one
output per arm/window is saved. No GPU rerun or complete pipeline gate.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import numpy as np
import torch
from audit_miniworld_lora_common import ROOT,Checks,digest,resolve,code_hashes
from audit_miniworld_prior_bridge_evaluation import arrsha,read_npz
from audit_miniworld_image_strong_steps import compare_tree,condition_hashes,validate_timing,validate_parity,validate_actual_inputs
from audit_miniworld_image_strong_evaluation import bind_training_audits
from measure_miniworld_perceptual import load_metric,save_json
from evaluate_miniworld_expanded import score_prediction

ARMS=('original_fp32','fused_bf16','merged_fused_bf16')
CORRECT='image_strong2048_rho0.5'
METRICS=('lpips','ssim','psnr_db')
COMPILE_SETTINGS={'recompile_limit':64,'accumulated_recompile_limit':256,'suppress_errors':False}


def comparison(actual,reference):
    rgb=np.abs(actual['prediction'].astype(np.int16)-reference['prediction'].astype(np.int16))
    latent=np.abs(actual['latents'].astype(np.float64)-reference['latents'].astype(np.float64))
    return {'rgb_exact':bool(np.array_equal(actual['prediction'],reference['prediction'])),
        'rgb_max_abs_0_255':int(rgb.max()),'rgb_mean_abs_0_255':float(rgb.mean()),
        'rgb_fraction_changed':float(np.mean(rgb!=0)),'rgb_max_abs_per_frame':rgb.max(axis=(1,2,3)).tolist(),
        'latent_exact':bool(np.array_equal(actual['latents'],reference['latents'])),
        'latent_max_abs':float(latent.max()),'latent_mean_abs':float(latent.mean()),
        'latent_max_abs_per_frame':latent.max(axis=(0,1,3,4)).tolist(),
        'scope':'All nine RGB frames and all three latents, including observed seed; quality metrics separately exclude frame zero'}


def validate_run_timing(row,arm,steps,hashes,scale,check):
    check(arm in ARMS and (row['sampling_steps'],row['cfg'],row['start_noise_time'],row['vae_dtype'])
        ==(steps,1.,.5,'float32' if arm=='original_fp32' else 'bfloat16'),'Sampler or VAE precision differs')
    check(all(row[k]==v for k,v in hashes.items()) and row['condition_shape']==[1,3,1105,16,28]
        and row['condition_dtype']=='torch.float32','Actual paired input hash/precision differs')
    # This benchmark intentionally excludes these encoders; zeros here only adapt
    # the independent streaming-accounting validator, never imply zero real cost.
    validate_timing({**row,'condition_seconds':0.,'prior_encode_seconds':0.,
        'standalone_inference_seconds_including_prior_encode':row['generation_seconds']},steps,check)
    if arm!='original_fp32':
        p=row['decoder_precision']
        check(p['weights']=='all_bf16' and p['autocast_dtype']=='torch.bfloat16' and p['channels_last_3d'] is True
            and p['conv3d_modules']>0 and p['scale']==scale,'Fast decoder precision/scale differs')
        true=('finite_check_reduction_included','finite_check_gpu_reduction_included','decode_end_included')
        false=('finite_check_cpu_read_included','rgb_conversion_and_cpu_transfer_included','decode_begin_reset_included',
            'prior_encoder_cost_included','seed_uve_encoder_cost_included','input_hash_and_precision_validation_included',
            'compiled_by_helper','attention_merged_by_helper','generation_quality_and_latency_validated')
        check(all(row[k] is True for k in true) and all(row[k] is False for k in false), 'Fast timing/claim scope differs')
        check(row['nonfinite_raw_elements_per_chunk']==[0,0] and row['device'].startswith('cuda'), 'Raw finite GPU check missing')


def validate_runtime(runtime,targets,check):
    check(set(runtime)==set(ARMS),'Runtime arm inventory differs')
    previous=None
    for arm in ARMS:
        value=runtime[arm];before,warm,steady=(value[k] for k in ('graphs_before','graphs_after_warmup','graphs_after_steady'))
        check(all(isinstance(v,int) and v>=0 for v in (before,warm,steady)) and warm>=before and steady==warm,
            'Compiler counters invalid or changed during steady generation')
        if previous is not None:check(before==previous,'Compiler chronology differs between arms')
        previous=steady
        if arm=='fused_bf16':check(warm>before,'No actual compiled graph in fused arm')
        check(np.isfinite(value['setup_seconds']) and value['setup_seconds']>=0
            and value['warmup_order']==['first_call_after_configuration','second_warmup_call']
            and len(value['warmup_timings'])==2,'Cold/warmup record incomplete')
        check(abs(value['first_configuration_call_including_setup_seconds']-value['setup_seconds']
            -value['warmup_timings'][0]['generation_seconds'])<1e-9,'Configuration-first-call cost missing')
        fusion=value['fusion'];merge=value['merge']
        if arm=='original_fp32':check(fusion==merge=={'count':0},'Original arm transformed')
        else:
            check(fusion['count']==29 and len(fusion['pairs'])==29
                and len({p[k] for p in fusion['pairs'] for k in ('norm','silu')})==58
                and fusion['fullgraph'] is True and fusion['dynamic'] is False
                and fusion['options']=={'triton.cudagraphs':False},'Fused RMS/SiLU contract differs')
            if arm=='fused_bf16':check(merge=={'count':0},'Decoder-only arm merged attention')
            else:check(merge['targets']==targets and merge['count']==len(targets) and merge['construction_precision']=='IEEE FP32'
                and merge['additional_weight_bytes']>0 and merge['original_parameters_mutated'] is False
                and merge['rounding_equivalent_under_bf16_autocast'] is False,'Merged attention metadata differs')
    check(runtime['fused_bf16']['fusion']==runtime['merged_fused_bf16']['fusion'],'Fused pair set differs')


def audit(out):
    began=time.monotonic();out=resolve(out);check=Checks()
    if (out/'audit.json').exists():raise FileExistsError('Preserve completed audit')
    check(not torch.cuda.is_initialized(),'CPU audit must not initialize CUDA')
    plan=json.loads((out/'plan.json').read_text());result=json.loads((out/'results.json').read_text())
    check(result['plan']==plan and result['status']=='complete' and result['test_evaluated'] is False
        and result['overall_passed'] is False and result['original_model_restored'] is True,'Incomplete or overstated benchmark')
    check(plan['schema']=='miniworld-fast-warm-benchmark-v2' and plan['arms']==list(ARMS)
        and (plan['repetitions'],plan['rho'],plan['cfg'],plan['metric_frames'])==(3,.5,1.,list(range(1,9)))
        and plan['steps'] in (1,2,4) and plan['compile_settings']==COMPILE_SETTINGS,'Benchmark contract differs')
    check(json.loads((out/'progress.json').read_text())=={'stage':'complete','completed':12,'total':12,'parity_windows':4},'Incomplete progress')
    code_hashes(plan['code_sha256'],check)
    check('scripts/benchmark_miniworld_fast_warm_v2.py' in plan['code_sha256']
        and 'scripts/miniworld_fast_warm_decoder.py' in plan['code_sha256'],'Runner/helper source omitted')
    failure=resolve(plan['previous_failed_attempt']['directory'])/'failure.json'
    check(digest(failure)==plan['previous_failed_attempt']['failure_sha256'],'Failed v1 evidence changed')
    reference=resolve(plan['reference']['directory'])
    for filename in ('plan.json','results.json','rows.jsonl','progress.json','input-files.json','prior-encodings.json','audit.json'):
        check(digest(reference/filename)==plan['reference'][filename.replace('.','_')+'_sha256'],'Reference changed')
    ref=json.loads((reference/'results.json').read_text());ref_audit=json.loads((reference/'audit.json').read_text())
    check(ref_audit['status']=='passed' and ref_audit['schema']=='miniworld-image-strong-development-audit-v1','Reference not independently audited')
    for key,filename in (('plan','plan.json'),('results','results.json'),('rows','rows.jsonl'),('inputs','input-files.json'),('prior_encodings','prior-encodings.json')):
        check(digest(reference/filename)==ref_audit['source_sha256'][key],'Reference audit file binding differs')
    check(digest(Path(__file__).with_name('audit_miniworld_image_strong_evaluation.py'))==ref_audit['source_sha256']['audit_code'],'Reference audit source changed')
    training=bind_training_audits(ref['plan'],check);check(training==ref_audit['training_audit_bindings'],'Training evidence differs')
    check(plan['candidate']==ref['plan']['candidates']['image_strong']
        and digest(resolve(plan['candidate']['path']))==plan['candidate']['sha256'],'Wrong checkpoint')
    data_run=out.parent;mp=data_run/'data/manifest.json';ip=data_run/'cache/index.json'
    manifest=json.loads(mp.read_text());index=json.loads(ip.read_text())
    check(digest(mp)==plan['manifest_sha256']==ref['plan']['manifest_sha256']==ref_audit['source_sha256']['manifest']
        and digest(ip)==plan['cache_index_sha256']==ref['plan']['cache_index_sha256']==ref_audit['source_sha256']['cache_index'],'Data identity differs')
    check(digest(ROOT/'weights/miniworld/Wan2.2_VAE.pth')==plan['vae_sha256']==index['identity']['vae_sha256'],'VAE identity differs')
    ids=plan['preview_ids'];data={r['sample_id']:r for r in manifest['samples']};cached={r['sample_id']:r for r in index['samples']}
    dev=[sid for sid,r in data.items() if r['eval_partition']=='dev'];routes=sorted({data[sid]['route'] for sid in dev})
    expected=[min(sid for sid in dev if data[sid]['route']==route) for route in routes]
    check(len(ids)==4 and ids==expected==ref['plan']['preview_ids'],'Not fixed first window of four dev routes')
    rows=result['rows'];lookup={(r['sample_id'],r['arm']):r for r in rows}
    check(len(rows)==len(lookup)==12 and [(r['sample_id'],r['arm']) for r in rows]==[(sid,arm) for arm in ARMS for sid in ids],'Wrong benchmark matrix/order')
    origins={(r['sample_id'],r['mode']):r for r in ref['rows']};inp={r['sample_id']:r for r in ref['input_files']};pri={r['sample_id']:r for r in ref['prior_encodings']}
    parity=json.loads((out/'parity.json').read_text());check(parity=={'status':'passed','rows':result['parity']}
        and [r['sample_id'] for r in parity['rows']]==ids,'Four parity records incomplete')
    # The freshly loaded BF16 state/scale must equal the prior independently
    # audited decoder configuration; this compares logged runtime signatures.
    decoder_run=data_run/'decoder-rms-compile';decoder_audit=json.loads((decoder_run/'audit.json').read_text())
    decoder_result=json.loads((decoder_run/'results.json').read_text())
    check(decoder_audit['status']=='passed' and decoder_audit['source_sha256']['results.json']==digest(decoder_run/'results.json'),'Decoder evidence changed')
    precision=decoder_result['runtime']['eager']['precision'];check(result['fresh_decoder']==precision,'Fresh decoder state/scale signature differs')
    validate_runtime(result['runtime'],plan['candidate']['lora_configuration']['targets'],check)
    torch.set_num_threads(4);metric,identity=load_metric(ROOT/'.deps/miniworld')
    check(identity==result['metric']==ref['metric'],'Metric identity differs')
    errors={m:0. for m in METRICS};rescored=[];raw_hashes={};reference_hashes={};paired={}
    for sid,p in zip(ids,parity['rows']):
        d,c=data[sid],cached[sid]
        check(d['eval_partition']==c['partition']=='dev' and d['split']=='val','Nondev source')
        check(digest(ip.parent/c['file'])==c['sha256'] and digest(mp.parent/d['file'])==d['sha256'],'Dev sample/cache changed')
        sample=torch.load(ip.parent/c['file'],map_location='cpu',weights_only=True)
        for record,key in ((inp[sid],'input_artifact_sha256'),(pri[sid],'prior_artifact_sha256')):
            f=record.get('file',record.get('prior_file'));h=record.get('sha256',record.get('prior_file_sha256'))
            check(digest(reference/f)==h==ref_audit[key][f],'Actual reference input/prior changed');reference_hashes[f]=h
        actual=read_npz(reference/inp[sid]['file']);prior=read_npz(reference/pri[sid]['prior_file'])['static_prior']
        validate_actual_inputs(actual,actual,sample,check)
        condition,noise,seed=(actual[k] for k in ('condition','gaussian_noise','initial_latent'))
        check(prior.dtype==np.float32 and prior.shape==noise.shape and np.isfinite(prior).all()
            and float(np.max(np.abs(prior[:,:,:1]-seed)))<=.02,'Prior shape/seed differs')
        mixed=.5*prior+.5*noise;hashes={**condition_hashes(condition),'noise_sha256':arrsha(noise),
            'observed_seed_sha256':arrsha(seed),'prior_sha256':arrsha(prior),'mixed_initialization_sha256_before_seed_clamp':arrsha(mixed)}
        mixed[:,:,:1]=seed;hashes['mixed_initialization_sha256_after_seed_clamp']=arrsha(mixed)
        old=origins[sid,CORRECT];check(all(old[k]==v for k,v in hashes.items()),'Inputs differ from original8')
        truth_file=f'raw/{sid}__truth.npz';check(digest(reference/truth_file)==ref_audit['raw_artifact_sha256'][truth_file],'Truth bytes changed')
        truth=read_npz(reference/truth_file)['truth'];check(np.array_equal(truth,sample['rgb'].numpy()),'Truth differs from fixed cache')
        reference_hashes[truth_file]=digest(reference/truth_file)
        check(p['reference_raw_sha256']==old['raw_sha256']==digest(reference/old['raw_file'])
            and p['reference_input']==inp[sid] and p['reference_prior']==pri[sid]
            and digest(out/p['raw_file'])==p['raw_sha256'],'Parity evidence changed')
        validate_parity(p,read_npz(out/p['raw_file']),read_npz(reference/old['raw_file']),check)
        validate_run_timing(p['timing'],'original_fp32',8,hashes,precision['scale'],check);raw_hashes[p['raw_file']]=p['raw_sha256']
        original=None
        for arm in ARMS:
            row=lookup[sid,arm];check(row['route']==d['route'] and row['steps']==plan['steps']
                and row['same_arm_repeats_exact'] is True and len(row['timings'])==3,'Repetition/row metadata incomplete')
            for t in row['timings']:validate_run_timing(t,arm,plan['steps'],hashes,precision['scale'],check)
            check(digest(out/row['raw_file'])==row['raw_sha256'],'Output bytes changed')
            raw=read_npz(out/row['raw_file'])
            check(set(raw)=={'prediction','latents'} and raw['prediction'].dtype==np.uint8 and raw['prediction'].shape==(9,256,448,3)
                and raw['latents'].dtype==np.float32 and raw['latents'].shape==(1,48,3,16,28) and np.isfinite(raw['latents']).all()
                and np.array_equal(raw['latents'][:,:,:1],seed),'Output shape/finite/seed differs')
            if arm=='original_fp32':original=raw
            comp=comparison(raw,original);compare_tree(comp,row['vs_original'],check)
            if arm=='fused_bf16':check(comp['latent_exact'] is True,'Decoder-only change altered latents')
            scores=score_prediction(metric,raw['prediction'],truth)
            check(scores['evaluated_frame_indices']==row['quality']['evaluated_frame_indices']==list(range(1,9)),'Observed frame entered metric')
            for name in METRICS:
                error=max(abs(scores[name]-row['quality'][name]),float(np.max(np.abs(np.asarray(scores[name+'_per_frame'])-row['quality'][name+'_per_frame']))))
                errors[name]=max(errors[name],error);check(error<=(2e-6 if name=='lpips' else 1e-10),'CPU metric differs')
            rescored.append({'sample_id':sid,'arm':arm,'route':d['route'],**scores});paired[sid,arm]=comp;raw_hashes[row['raw_file']]=row['raw_sha256']
        if sid==ids[0]:
            for arm in ARMS:
                for t in result['runtime'][arm]['warmup_timings']:validate_run_timing(t,arm,plan['steps'],hashes,precision['scale'],check)
    summary={}
    for arm in ARMS:
        times=[t['generation_seconds'] for r in rows if r['arm']==arm for t in r['timings']]
        summary[arm]={'p50_generation_s':float(np.median(times)),'p95_generation_s':float(np.percentile(times,95)),
            'max_generation_s':max(times),'quality':{k:float(np.mean([r[k] for r in rescored if r['arm']==arm])) for k in METRICS},
            'max_rgb_abs_vs_original':max(paired[sid,arm]['rgb_max_abs_0_255'] for sid in ids)}
    compare_tree(summary,result['summary'],check)
    check(not torch.cuda.is_initialized(),'CPU audit initialized CUDA')
    report={'schema':'miniworld-fast-warm-benchmark-audit-v1','status':'passed','checks':check.count,
        'completed_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-began,
        'windows':4,'rows':12,'future_frames_recomputed':96,'timing_records_checked':46,'parity_windows_bitexact':4,
        'metric_max_absolute_error':errors,'summary_recomputed':summary,'new_recomputed_rows':rescored,
        'sampler_latents_decoder_only_exact':True,'compiler_graph_counts':{a:{k:result['runtime'][a][k] for k in ('graphs_before','graphs_after_warmup','graphs_after_steady')} for a in ARMS},
        'repeat_evidence':'Source runtime assert_repeat_exact plus three timing/input records; only first RGB/latent output of each triple persisted',
        'precision_evidence':'Bound runtime parameter/scale checks and fresh decoder state signature matches audited decoder-rms-compile; no GPU state reloaded by audit',
        'finite_evidence':'Saved latents are finite; fast decode pre-clamp GPU counters are zero in all timing records. Unclamped decoder float RGB was not saved.',
        'training_audit_bindings':training,'reference_audit_sha256':digest(reference/'audit.json'),'decoder_audit_sha256':digest(decoder_run/'audit.json'),
        'source_sha256':{**{n:digest(out/n) for n in ('plan.json','results.json','progress.json','parity.json')},
            'manifest':digest(mp),'cache_index':digest(ip),'audit_code':digest(Path(__file__)),
            'stream_audit_helper':digest(Path(__file__).with_name('audit_miniworld_image_strong_steps.py'))},
        'raw_artifact_sha256':raw_hashes,'reference_artifact_sha256':reference_hashes,
        'gpu_used':False,'test_images_or_predictions_read':False,'overall_passed':False,
        'limitations':'Only four predeclared dev windows. No route quality gate or whole-pipeline latency claim. Timing excludes UVE/seed/prior/condition, begin/reset, CPU conversion/transfer; fast arms include finite reductions unlike original. First configuration calls follow original8 parity, not process-cold. Compile/merge setup reported separately, arm order fixed. Runtime model-restoration/repeat checks are source-bound records, not replayed snapshots.'}
    save_json(out/'audit.json',report);print(json.dumps({k:report[k] for k in ('status','checks','elapsed_seconds','metric_max_absolute_error')}),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);audit(p.parse_args().out)
