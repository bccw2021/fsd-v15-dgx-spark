"""Rebuild a Chinese static experiment report from existing local evidence files.

Reads JSON and hashes source/log evidence and audited development artifacts.
No model or image is decoded. Test artifacts are hashed only after a complete
explicit final record and independently passed audit have been bound.
Old-dev16, codec diagnostic4 and new-dev32 are deliberately separate cohorts.
Overall success can change only from an explicit final-results.json record:
status='complete', partition='test', independent_test=true, overall_passed=true,
quality_gate.passed=true, speed_gate.passed=true, and the full source/artifact
chain below verifies those fields against independently recomputed gates.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
from statistics import median
from urllib.parse import quote


ROOT=Path(__file__).resolve().parents[1]
DEFAULT_RUN=ROOT/"runs/miniworld-optimize-20261207"


def esc(value): return html.escape(str(value),quote=True)


def number(value,digits=5):
    if not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value): return "—"
    return f"{value:,.{digits}f}"


def interval(value):
    if not isinstance(value,(list,tuple)) or len(value)!=2: return "—"
    return "["+", ".join(number(x,6) for x in value)+"]"


def strict_final_pass(record):
    return bool(isinstance(record,dict) and record.get("status")=="complete" and record.get("partition")=="test"
                and record.get("independent_test") is True and record.get("overall_passed") is True
                and isinstance(record.get("quality_gate"),dict) and record["quality_gate"].get("passed") is True
                and isinstance(record.get("speed_gate"),dict) and record["speed_gate"].get("passed") is True)


FINAL_SCHEMA='miniworld-optimize-final-results-v1'
FINAL_DIRECTORY='sealed-test-final/evaluation-deterministic'
FINAL_BASELINES=('repeat_current','frozen_base','incumbent')
FINAL_CANDIDATE='residual2304_perceptual4_compiled_bf16'


def final_gate_values(audit):
    """Derive gate booleans from audited CIs/timing, never from final claims."""
    values=audit['recomputed'];comparisons=values['candidate_minus_baselines']
    gates={}
    for baseline in FINAL_BASELINES:
        low= list(comparisons[baseline]['lpips']['route_bootstrap_95pct'])
        high=list(comparisons[baseline]['ssim']['route_bootstrap_95pct'])
        if (len(low)!=2 or len(high)!=2 or
                any(type(v) not in (int,float) or not math.isfinite(v) for v in low+high)
                or low[0]>low[1] or high[0]>high[1]):raise ValueError('Invalid audited confidence interval')
        gates[baseline]=low[1]<0 and high[0]>0
    quality=all(gates.values());speed=values['speed_gate'];timing=values['timing_seconds']['generation_seconds']
    if (speed['threshold_s']!=.8 or speed['fresh_windows']!=64
            or type(speed['windows_below_threshold']) is not int or not 0<=speed['windows_below_threshold']<=64
            or any(type(timing[k]) not in (int,float) or not math.isfinite(timing[k]) for k in ('p50','p95','max'))
            or not 0<timing['p50']<=timing['p95']<=timing['max']):raise ValueError('Invalid audited timing')
    speed_pass=speed['windows_below_threshold']==64 and timing['max']<.8
    if (values['quality_gate']!={'baseline_passed':gates,'all_three_baselines_passed':quality}
            or speed['all64_below_threshold'] is not speed_pass
            or audit['quality_gate_passed'] is not quality
            or audit['sampler_decode_speed_passed'] is not speed_pass
            or audit['overall_passed'] is not (quality and speed_pass)
            or values['provisional_all_gates_passed'] is not (quality and speed_pass)):
        raise ValueError('Audited gate labels contradict confidence intervals or actual latency')
    return quality,speed_pass


class Report:
    def __init__(self,run):
        self.run=run; self.inputs={}; self.warnings=[]; self.links=set(); self.images=[]

    def read(self,name):
        path=self.run/name
        if not path.is_file(): return None
        try:
            raw=path.read_bytes(); value=json.loads(raw)
        except (OSError,ValueError) as error:
            self.warnings.append(f"{name} 暂时无法读取：{error}"); return None
        self.inputs[name]={"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)}
        return value

    def artifact_digest(self,name):
        """Hash evidence bytes without loading a model or decoding image arrays."""
        path=self.run/name
        if not path.is_file(): return None
        try:
            digest=hashlib.sha256();size=0
            with path.open('rb') as source:
                for block in iter(lambda:source.read(1024*1024),b''):
                    digest.update(block);size+=len(block)
        except OSError as error:
            self.warnings.append(f"{name} 暂时无法读取：{error}"); return None
        checksum=digest.hexdigest()
        self.inputs[name]={"sha256":checksum,"bytes":size}
        return checksum

    def bound_artifacts(self,directory,bindings,count,prefixes):
        """Only inspect the explicit audited dev-artifact list, never a dataset scan."""
        if not isinstance(bindings,dict) or len(bindings)!=count:return False
        for name,checksum in bindings.items():
            path=Path(name)
            if (path.is_absolute() or '..' in path.parts or not path.parts or path.parts[0] not in prefixes
                    or not isinstance(checksum,str) or len(checksum)!=64
                    or self.artifact_digest(directory+'/'+name)!=checksum):return False
        return True

    def bound_sources(self,bindings):
        return bool(bindings and all(name.startswith(('scripts/','source/MiniWorld/')) and '..' not in Path(name).parts
            and self.artifact_digest('../../'+name)==checksum for name,checksum in bindings.items()))

    def project_artifact(self,value):
        """Normalize only known project roots; never allow external artifact reads."""
        path=Path(value)
        if path.is_absolute():
            for prefix in (ROOT,Path('/work'),Path('/home/canpan_spark_1/fsd-v15-dgx-spark')):
                if path.is_relative_to(prefix):path=ROOT/path.relative_to(prefix);break
            else:raise ValueError('Final evidence outside repository')
        else:path=ROOT/path
        path=path.resolve()
        if not path.is_relative_to(ROOT.resolve()):raise ValueError('Final evidence escapes repository')
        return os.path.relpath(path,self.run)

    def final_result(self,record,pilot_verified,pilot_result):
        """Fail closed before reading any test result if final declaration absent.

        Artifact bytes are streamed for hashes after the completed audit is
        bound; no NPZ/PT/image is deserialized. PNGs need separate final-record
        hashes because the numerical auditor does not hash contact sheets.
        """
        empty={'directory':FINAL_DIRECTORY,'verified':False,'result':{},'audit':{},
            'quality_passed':False,'speed_passed':False,'previews':[],
            'reason':'等待完整最终记录与独立审计；不读取测试指标或载荷'}
        if not record:return empty
        try:
            def require(value,message):
                if not value:raise ValueError(message)
            require(record.get('schema')==FINAL_SCHEMA and record.get('status')=='complete'
                and record.get('partition')=='test' and record.get('independent_test') is True,
                '最终记录未声明完整独立测试')
            directory=record['evaluation_directory']
            require(directory==FINAL_DIRECTORY,'最终评估目录不是约定的独立确定性运行')
            require(not (self.run/directory/'failure.json').exists(),'失败尝试不能成为最终完成记录')
            require(pilot_verified,'候选训练与开发父链尚未绑定')
            for key,name in [('evaluation_audit_sha256','audit.json'),('evaluation_results_sha256','results.json')]:
                require(isinstance(record.get(key),str) and len(record[key])==64
                    and self.artifact_digest(directory+'/'+name)==record[key],'最终记录的结果或审计哈希不符')
            checked=self.read(directory+'/audit.json') or {}
            require(checked.get('schema')=='miniworld-sealed-test-audit-v1' and checked.get('status')=='passed'
                and all(checked.get(k)==v for k,v in {'windows':64,'routes':8,'recording_days':8,
                    'metric_rows_recomputed':256,'future_frames_recomputed':2048,
                    'dev_parities_bitexact':16,'warmup_outputs_verified':2}.items())
                and checked.get('independent_audit_passed') is True and checked.get('test_evaluated') is True
                and checked.get('test_used_for_selection') is False and checked.get('whole_pipeline_speed_verified') is False,
                '最终审计不完整或范围不符')
            result=self.read(directory+'/results.json') or {};plan=self.read(directory+'/plan.json') or {}
            require(result.get('status')=='complete' and result.get('plan')==plan
                and plan.get('schema')=='miniworld-sealed-test-evaluation-v1'
                and plan.get('test_used_for_selection') is False and result.get('test_evaluated') is True,
                '实际评估尚未完整或计划不符')
            expected_candidate=pilot_result.get('plan',{}).get('candidate',{}).get('perceptual4')
            require(record.get('candidate')==checked.get('candidate_binding')==plan.get('candidate')==expected_candidate
                and bool(expected_candidate),'最终候选不是已验证的同一权重')
            require(self.artifact_digest(self.project_artifact(expected_candidate['path']))==expected_candidate['sha256'],
                '最终候选检查点字节变化')
            release_binding=checked['release_binding']
            require(plan.get('release')==release_binding,'发布记录与审计不符')
            documents={}
            for label,file_key,sha_key in [('release','file','sha256'),('recipe','recipe_file','recipe_sha256')]:
                binding=record[label];name=self.project_artifact(binding['file'])
                require(name==self.project_artifact(release_binding[file_key]) and binding['sha256']==release_binding[sha_key]
                    and self.artifact_digest(name)==binding['sha256'],'发布或配方身份变化')
                documents[label]=self.read(name) or {}
            release,recipe=documents['release'],documents['recipe']
            require(release.get('schema')=='miniworld-sealed-test-cache-release-v1' and release.get('status')=='authorized'
                and release.get('frozen_recipe',{}).get('sha256')==record['recipe']['sha256']
                and self.project_artifact(release['frozen_recipe']['file'])==self.project_artifact(record['recipe']['file'])
                and recipe.get('schema')=='miniworld-sealed-final-recipe-v1' and recipe.get('status')=='frozen'
                and recipe==plan.get('recipe')
                and self.project_artifact(recipe['candidate']['path'])==self.project_artifact(expected_candidate['path'])
                and all(recipe.get('candidate',{}).get(k)==expected_candidate[k] for k in ('sha256','step')),
                '冻结发布与实际配方不一致')
            require(self.bound_sources(plan.get('code_sha256',{})) and self.bound_sources(recipe.get('source_sha256',{})),
                '最终执行源文件变化')
            source_files={n:directory+'/'+n for n in ('plan.json','results.json','rows.jsonl','progress.json','parity.json','runtime.json','input-files.json')}
            source_files.update(audit_code='../../scripts/audit_miniworld_sealed_test.py',
                original_cache_index='cache/index.json',test_cache_index='sealed-test-final/cache/index.json',
                manifest='data/manifest.json',prior_dev_pose_precision_diagnostic='pose-precision-cpu-diagnostic.json')
            for name in ('audit_miniworld_fast_residual.py','audit_miniworld_deterministic_residual_evaluation.py',
                    'audit_miniworld_lora_common.py','measure_miniworld_perceptual.py','evaluate_miniworld_expanded.py'):
                source_files[name]='../../scripts/'+name
            compiler=checked['deterministic_compiler_launch_binding'];configuration=recipe['compiler_runtime']
            require(compiler.get('required') is True and compiler.get('configuration')==configuration
                and configuration.get('inductor_deterministic') is True
                and self.artifact_digest(self.project_artifact(configuration['wrapper']))==configuration['wrapper_sha256'],
                '确定性编译启动合同未绑定')
            require(set(compiler['launches'])=={'final','development'},'缺少最终或开发运行信封')
            for label,binding in compiler['launches'].items():
                name=self.project_artifact(binding['file']);source_files[label+'_compiler_launch']=name
                require(self.artifact_digest(name)==binding['sha256'],'编译启动记录已变化')
                envelope=self.read(name) or {};entry='scripts/evaluate_miniworld_'+('sealed_test.py' if label=='final' else 'perceptual4_compiled.py')
                target=directory if label=='final' else self.project_artifact(recipe['development_evidence']['directory'])
                require(envelope.get('schema')=='miniworld-deterministic-compiler-launch-v1'
                    and envelope.get('status')=='complete' and envelope.get('entry')==entry
                    and envelope.get('entry_sha256')==self.artifact_digest('../../'+entry)
                    and envelope.get('wrapper_sha256')==configuration['wrapper_sha256']
                    and envelope.get('environment')==configuration['environment']
                    and envelope.get('inductor_deterministic') is True and envelope.get('inductor_deterministic_after_entry') is True
                    and envelope.get('cuda_initialized_before_entry') is False
                    and self.project_artifact(envelope['output'])==target,'运行信封不满足确定性发布要求')
            sources=checked['source_sha256']
            require(set(sources)==set(source_files) and all(sources[k]==self.artifact_digest(v) for k,v in source_files.items()),
                '最终审计来源哈希集合不符')
            for key,name in [('readiness','sealed-test-metadata-readiness.json'),('metadata_disclosure','test-metadata-access-disclosure.json'),
                    ('optimization_contract','optimization-contract.json'),('manifest','data/manifest.json'),
                    ('original_cache_index','cache/index.json'),('reservation','data-reservation.json'),
                    ('cache_wrapper','../../scripts/prepare_miniworld_sealed_test_cache.py'),
                    ('cache_prepare','../../scripts/prepare_miniworld_optimize_cache.py'),
                    ('metadata_inspector','../../scripts/inspect_miniworld_sealed_test_metadata.py')]:
                require(release['source_sha256'][key]==self.artifact_digest(name),'发布依赖已变化')
            evidence=recipe['development_evidence'];devdir=self.project_artifact(evidence['directory'])
            require(self.artifact_digest(devdir+'/results.json')==evidence['results_sha256']
                and self.artifact_digest(devdir+'/audit.json')==evidence['audit_sha256'],'冻结开发证据已变化')
            samples=plan['samples'];ids=[s['sample_id'] for s in samples]
            require(len(ids)==len(set(ids))==64 and all(s['partition']=='test' and s['split']=='val' for s in samples)
                and len({s['route'] for s in samples})==8 and len({s['recording_day'] for s in samples})==8
                and set(Counter(s['route'] for s in samples).values())=={8}
                and set(Counter(s['recording_day'] for s in samples).values())=={8}
                and release['sample_ids']==release_binding['sample_ids']==ids,'测试集合身份或划分变化')
            manifest=self.read('data/manifest.json') or {}
            require(set(ids)=={s['sample_id'] for s in manifest['samples'] if s['eval_partition']=='test'},'原始保留测试集合不符')
            rows=result['rows'];modes=(*FINAL_BASELINES,FINAL_CANDIDATE)
            require(len(rows)==256 and {(r['sample_id'],r['mode']) for r in rows}=={(sid,m) for sid in ids for m in modes},
                '64乘4模式结果不完整')
            raw_map=checked['raw_artifact_sha256'];input_map=checked['input_artifact_sha256']
            parity=result['parities'];warmups=result['runtime']['warmups'];inputs=result['input_files']
            files=[r['raw_file'] for r in rows]+[f'raw/{sid}__truth.npz' for sid in ids]+[r['raw_file'] for r in parity+warmups]
            require(len(parity)==16 and len(warmups)==2 and len(files)==len(set(files))==338
                and set(raw_map)==set(files) and len(inputs)==64 and set(input_map)=={r['file'] for r in inputs},
                '输出、真值、一致性、预热或输入映射不完整')
            for row in rows+parity+warmups:require(raw_map[row['raw_file']]==row['raw_sha256'],'原始输出行哈希不符')
            for row in inputs:require(input_map[row['file']]==row['sha256'],'实际输入行哈希不符')
            require(self.bound_artifacts(directory,raw_map,338,{'raw','parity','warmup'})
                and self.bound_artifacts(directory,input_map,64,{'inputs'}),'最终原始证据字节已变化')
            quality,speed=final_gate_values(checked)
            stats=checked['recomputed']
            for key in ('quality_gate','speed_gate','provisional_all_gates_passed'):
                require(stats[key]==result[key],'最终结果与独立复算门槛不一致')
            require(record.get('quality_gate')=={'passed':quality} and record.get('speed_gate')=={'passed':speed}
                and record.get('overall_passed') is (quality and speed)
                and record.get('whole_pipeline_speed_verified') is False and record.get('test_used_for_selection') is False,
                '最终声明与审计推导的门槛不一致')
            previews=plan['preview_ids'];expected=[next(s['sample_id'] for s in samples if s['route']==route) for route in sorted({s['route'] for s in samples})]
            require(previews==expected and len(previews)==8,'最终预览不是八条路线固定首窗')
            contacts=record['contact_sheet_sha256']
            require(set(contacts)=={sid+'-contact.png' for sid in previews}
                and self.bound_artifacts(directory,contacts,8,set(contacts)),'最终固定预览未绑定字节哈希')
            return {'directory':directory,'verified':True,'result':result,'audit':checked,
                'quality_passed':quality,'speed_passed':speed,'previews':previews,'reason':'完整测试证据、来源与独立审计绑定通过'}
        except (KeyError,TypeError,ValueError,OSError) as error:
            empty['reason']='最终证据尚未通过完整绑定：'+str(error)
            self.warnings.append(empty['reason']);return empty

    def bound_training_record(self,directory,binding):
        """Bind audit/checkpoint bytes and the audit's small execution records."""
        checked=self.read(directory+'/training-audit-1024-2048.json') or {}
        if (checked.get('status')!='passed' or not binding
                or binding.get('sha256')!=self.inputs.get(directory+'/training-audit-1024-2048.json',{}).get('sha256')
                or binding.get('checkpoint_sha256')!=checked.get('checkpoint_sha256')):return False
        sources=checked.get('source_sha256',{})
        for key,name in [('plan','experiment-plan.json'),('log','training/steps-1024-2048.jsonl'),
                         ('report','training/report-1024-2048.json'),('checkpoint','training/checkpoint-2048.pt'),
                         ('initialization','training/initialization.pt'),('init_identity','training/initialization-identity.json')]:
            if self.artifact_digest(directory+'/'+name)!=sources.get(key):return False
        plan=self.read(directory+'/experiment-plan.json') or {}
        return bool(self.bound_sources(plan.get('config',{}).get('code_sha256',{}))
            and sources.get('audit_code')==self.artifact_digest('../../scripts/audit_miniworld_deterministic_residual_training.py')
            and sources.get('audit_common')==self.artifact_digest('../../scripts/audit_miniworld_lora_common.py')
            and all(sources.get(key)==self.inputs.get(name,{}).get('sha256') for key,name in [
                ('manifest','data/manifest.json'),('cache_index','cache/index.json'),('selection_decision','deterministic-residual-decision.json')])
            and sources.get('parent_checkpoint')==binding.get('parent_checkpoint_sha256')
                ==self.artifact_digest('prior-bridge-bridge/training/checkpoint-1024.pt'))

    def bound_development_result(self,directory,result,audit,result_schema,audit_schema,rows,new_rows,audit_script):
        """A passed label alone cannot certify changed or incomplete result files."""
        if not result: return False,'等待完整结果与独立审计'
        if not audit: return False,'完整结果已写入，等待独立审计'
        expected={"plan":"plan.json","results":"results.json","rows":"rows.jsonl",
                  "inputs":"input-files.json","prior_encodings":"prior-encodings.json"}
        sources=audit.get('source_sha256',{})
        valid=(audit.get('schema')==audit_schema and audit.get('status')=='passed'
               and audit.get('windows')==32 and audit.get('rows')==rows
               and audit.get('new_metric_rows_recomputed')==new_rows
               and audit.get('test_images_or_predictions_read') is False
               and result.get('plan',{}).get('schema')==result_schema
               and result.get('test_evaluated') is False and result.get('overall_passed') is False
               and result.get('selection_is_final_test_authorization') is False)
        for key,name in expected.items():
            checksum=self.artifact_digest(directory+'/'+name)
            valid=bool(valid and checksum is not None and sources.get(key)==checksum)
        plan=self.read(directory+'/plan.json')
        bound_hashes={'manifest':self.inputs.get('data/manifest.json',{}).get('sha256'),
                      'cache_index':self.inputs.get('cache/index.json',{}).get('sha256'),
                      'audit_code':self.artifact_digest('../../scripts/'+audit_script)}
        valid=bool(valid and plan==result.get('plan') and all(isinstance(checksum,str) and len(checksum)==64
                   and sources.get(key)==checksum for key,checksum in bound_hashes.items()))
        return valid,('已由绑定当前文件的独立 CPU 审计核验' if valid else '独立审计缺失必要字段或文件绑定不符，暂不展示指标')

    def link(self,name,label=None):
        if not (self.run/name).is_file(): return ""
        self.links.add(name)
        return f'<a href="{quote(name,safe="/")}">{esc(label or name)}</a>'

    def residual_diagnostic(self,directory,kind,parent_verified):
        """Bind small follow-up diagnostics to the already verified residual run."""
        result=self.read(directory+'/results.json') or {}; audit=self.read(directory+'/audit.json') or {}
        plan=self.read(directory+'/plan.json') or {}; sources=audit.get('source_sha256',{})
        blend=kind=='blend';stem='residual_blend' if blend else 'deterministic_residual_ablations'
        schema='miniworld-residual-blend-development-audit-v1' if blend else 'miniworld-deterministic-residual-ablations-audit-v1'
        expected={'plan':'plan.json','results':'results.json','rows':'rows.jsonl','progress':'progress.json'}
        if not blend:expected.update(inputs='input-files.json',prior_encodings='prior-encodings.json',parity='parity.json')
        valid=bool(parent_verified and result.get('status')=='complete' and audit.get('status')=='passed'
            and audit.get('schema')==schema and result.get('plan')==plan and audit.get('windows')==32
            and audit.get('rows')==(224 if blend else 128) and audit.get('copied_rows_exact')==(128 if blend else 32)
            and audit.get('new_metric_rows_recomputed')==96 and audit.get('future_frames_recomputed')==768
            and all(audit.get(k) is False for k in ('gpu_used','cuda_initialized','test_images_or_predictions_read','overall_passed','test_authorized'))
            and all(result.get(k) is False for k in ('test_evaluated','overall_passed','selection_is_final_test_authorization'))
            and audit.get('reference_audit',{}).get('sha256')==self.inputs.get('deterministic-residual-evaluation-2048/audit.json',{}).get('sha256')
            and self.bound_training_record('deterministic-residual',audit.get('training_audit_binding',{})))
        for key,name in expected.items():valid=bool(valid and sources.get(key)==self.artifact_digest(directory+'/'+name))
        for key,name in [('manifest','data/manifest.json'),('cache_index','cache/index.json'),
                         ('audit_code','../../scripts/audit_miniworld_'+stem+'.py'),('audit_common','../../scripts/audit_miniworld_lora_common.py')]:
            valid=bool(valid and sources.get(key)==self.artifact_digest(name))
        for name,digest in sources.items():
            if name.endswith('.py'):valid=bool(valid and digest==self.artifact_digest('../../scripts/'+name))
        valid=bool(valid and self.bound_sources(plan.get('source_sha256' if blend else 'code_sha256',{})))
        mappings=[(directory,'raw_artifact_sha256',96 if blend else 164,{'raw'} if blend else {'raw','parity'})]
        if blend:
            mappings += [('deterministic-residual-evaluation-2048','source_raw_artifact_sha256',160,{'raw'}),
                ('deterministic-residual-evaluation-2048','source_input_artifact_sha256',32,{'inputs'}),
                ('data','source_recorded_npz_sha256',32,{'samples'})]
            valid=bool(valid and audit.get('blend_pixels_bitexact')==96 and audit.get('endpoint_controls_bitexact')==64
                and audit.get('current_observed_history_frames_verified')==32)
        else:
            mappings += [(directory,'input_artifact_sha256',32,{'inputs'}),(directory,'prior_artifact_sha256',32,{'priors'}),
                ('deterministic-residual-evaluation-2048','reference_observation_artifact_sha256',64,{'inputs','priors'})]
            valid=bool(valid and audit.get('parity_windows_bitexact')==4 and audit.get('actual_input_files_verified')==32
                and audit.get('recipient_seed_current_prior_unchanged') is True
                and audit.get('gaussian_and_future_fields_absent_from_actual_inputs') is True)
        for root,key,count,prefixes in mappings:valid=bool(valid and self.bound_artifacts(root,audit.get(key),count,prefixes))
        return result,audit,valid

    def links_row(self,*pairs):
        values=[self.link(path,label) for path,label in pairs]
        return '<p class="evidence">'+" · ".join(value for value in values if value)+'</p>'

    def perceptual_pilot_result(self,parent_verified):
        directory='residual-perceptual-pilot-evaluation-2304'
        result=self.read(directory+'/results.json') or {};audit=self.read(directory+'/audit.json') or {}
        plan=self.read(directory+'/plan.json') or {};sources=audit.get('source_sha256',{})
        valid=bool(parent_verified and result.get('status')=='complete' and result.get('plan')==plan
            and audit.get('schema')=='miniworld-residual-perceptual-pilot-development-audit-v1'
            and audit.get('status')=='passed' and audit.get('rows')==192 and audit.get('windows')==32
            and audit.get('copied_rows_exact')==128 and audit.get('new_metric_rows_recomputed')==64
            and audit.get('future_frames_recomputed')==512 and audit.get('saved_parent_parities_bitexact')==4
            and audit.get('actual_input_files_verified')==audit.get('actual_prior_files_verified')==32
            and all(audit.get(k) is False for k in ('gpu_used','cuda_initialized','test_images_or_predictions_read','overall_passed'))
            and all(result.get(k) is False for k in ('overall_passed','test_evaluated','selection_is_final_test_authorization'))
            and audit.get('reference_binding',{}).get('audit_json_sha256')
                ==self.inputs.get('deterministic-residual-evaluation-2048/audit.json',{}).get('sha256')
            and self.bound_sources(plan.get('code_sha256',{})))
        expected={n:directory+'/'+n for n in ('plan.json','results.json','rows.jsonl','progress.json','parity.json',
            'historical-files.json','input-files.json','prior-encodings.json')}
        expected.update(manifest='data/manifest.json',cache_index='cache/index.json',
            audit_code='../../scripts/audit_miniworld_residual_perceptual_pilot_evaluation.py',
            audit_common='../../scripts/audit_miniworld_lora_common.py',
            old_timing_and_hash_helper='../../scripts/audit_miniworld_deterministic_residual_evaluation.py')
        valid=bool(valid and set(sources)==set(expected))
        for name,path in expected.items():valid=bool(valid and sources.get(name)==self.artifact_digest(path))
        for arm in ('control','perceptual4'):
            root='residual-perceptual-pilot-'+arm;pre=root+'-preflight'
            trained=self.read(root+'/training-audit-2048-2304.json') or {}
            cfg=(self.read(root+'/experiment-plan.json') or {}).get('config',{})
            binding=audit.get('training_audit_binding',{}).get(arm,{})
            mapping={k:root+'/'+v for k,v in {'plan':'experiment-plan.json','log':'training/steps-2048-2304.jsonl',
                'report':'training/report-2048-2304.json','initialization':'training/initialization.pt',
                'init_identity':'training/initialization-identity.json','checkpoint':'training/checkpoint-2304.pt','progress':'progress.json'}.items()}
            mapping.update(parent_checkpoint='deterministic-residual/training/checkpoint-2048.pt',
                parent_audit='deterministic-residual/training-audit-1024-2048.json',manifest='data/manifest.json',cache_index='cache/index.json',
                prior_audit='static-prior-train/audit.json',preflight_plan=pre+'/plan.json',preflight_results=pre+'/results.json',
                preflight_initialization=pre+'/initialization.json',audit_code='../../scripts/audit_miniworld_residual_perceptual_pilot_training.py',
                audit_common='../../scripts/audit_miniworld_lora_common.py',state_audit_helper='../../scripts/audit_miniworld_image_strong_training.py',
                parent_reader='../../scripts/evaluate_miniworld_deterministic_residual.py',selection_decision='residual-perceptual-pilot-decision.json')
            bound=trained.get('source_sha256',{})
            valid=bool(valid and trained.get('status')=='passed' and trained.get('arm')==arm and trained.get('new_updates')==256
                and binding.get('sha256')==self.inputs.get(root+'/training-audit-2048-2304.json',{}).get('sha256')
                and plan.get('candidate',{}).get(arm,{}).get('sha256')==trained.get('checkpoint_sha256')
                and set(bound)==set(mapping) and self.bound_sources(cfg.get('code_sha256',{})))
            for name,path in mapping.items():valid=bool(valid and bound.get(name)==self.artifact_digest(path))
            traces=trained.get('preflight_artifact_sha256',{})
            valid=bool(valid and self.bound_artifacts(pre,traces,4,set(traces)))
        for key,count,prefix in [('raw_artifact_sha256',224,'raw'),('parity_artifact_sha256',4,'parity'),
                ('input_artifact_sha256',32,'inputs'),('prior_artifact_sha256',32,'priors')]:
            valid=bool(valid and self.bound_artifacts(directory,audit.get(key),count,{prefix}))
        return directory,result,audit,valid

    def perceptual_fast_result(self,pilot_verified,pilot_result):
        """Display full32 fast numbers only after binding the whole pilot ancestry."""
        directory='perceptual4-fast-dev32';parent='residual-perceptual-pilot-evaluation-2304'
        result=self.read(directory+'/results.json') or {};audit=self.read(directory+'/audit.json') or {}
        plan=self.read(directory+'/plan.json') or {};sources=audit.get('source_sha256',{})
        runtime=self.read(directory+'/runtime.json') or {};restoration=self.read(directory+'/restoration.json') or {}
        parity=self.read(directory+'/parity.json') or [];progress=self.read(directory+'/progress.json') or {}
        valid=bool(pilot_verified and result.get('status')=='complete' and result.get('plan')==plan
            and plan.get('schema')=='miniworld-perceptual4-fast-development-v1'
            and audit.get('schema')=='miniworld-perceptual4-fast-development-audit-v1' and audit.get('status')=='passed'
            and audit.get('rows')==160 and audit.get('windows')==32 and audit.get('copied_rows_exact')==128
            and audit.get('copied_raw_files_exact')==160 and audit.get('new_metric_rows_recomputed')==32
            and audit.get('future_frames_recomputed')==256 and audit.get('original_FP32_parities_bitexact')==4
            and audit.get('saved_warmup_outputs_checked')==2 and audit.get('all32_fast_latents_bitexact') is True
            and audit.get('timing_records_checked')==38
            and all(audit.get(k) is False for k in ('gpu_used','cuda_initialized','test_images_or_predictions_read','overall_passed'))
            and all(result.get(k) is False for k in ('overall_passed','test_evaluated','selection_is_final_test_authorization','paired_noise_comparable','full_pipeline_timing_measured'))
            and plan.get('candidate')==pilot_result.get('plan',{}).get('candidate',{}).get('perceptual4')
            and plan.get('training_audit')==audit.get('training_audit_binding')==pilot_result.get('plan',{}).get('training_audit',{}).get('perceptual4')
            and plan.get('samples')==pilot_result.get('plan',{}).get('samples')
            and plan.get('reference')==audit.get('reference_binding')==result.get('source_reference')
            and plan.get('rope_cache_v2') is False and plan.get('rope_evidence') is None and plan.get('LoRA_merged') is False
            and plan.get('mode')=='residual2304_perceptual4_fused_bf16' and plan.get('reused_rows')==128 and plan.get('new_rows')==32
            and plan.get('metric_frames')==list(range(1,9)) and plan.get('bootstrap_draws')==10000 and plan.get('bootstrap_seed')==17
            and progress=={'stage':'complete','rows':160,'new_completed':32,'total':160}
            and runtime==result.get('runtime') and restoration==result.get('restoration') and restoration
            and all(v is True for v in restoration.values()) and parity==result.get('parity') and len(parity)==4
            and [r.get('sample_id') for r in parity]==plan.get('preview_ids')==pilot_result.get('plan',{}).get('preview_ids')
            and all(r.get('rgb_exact') is True and r.get('latent_exact') is True for r in parity)
            and len(runtime.get('warmups',[]))==2 and runtime.get('rope') is None
            and self.bound_sources(plan.get('code_sha256',{})))
        expected={n:directory+'/'+n for n in ('plan.json','results.json','rows.jsonl','progress.json','parity.json','runtime.json',
            'restoration.json','historical-files.json','input-files.json','prior-encodings.json')}
        expected.update(manifest='data/manifest.json',cache_index='cache/index.json',optimization_contract='optimization-contract.json',
            audit_code='../../scripts/audit_miniworld_perceptual4_fast.py',audit_common='../../scripts/audit_miniworld_lora_common.py')
        for name in ('audit_miniworld_fast_residual.py','audit_miniworld_deterministic_residual_evaluation.py',
                'audit_miniworld_prior_bridge_evaluation.py','evaluate_miniworld_lora_speed.py',
                'measure_miniworld_perceptual.py','evaluate_miniworld_expanded.py'):expected[name]='../../scripts/'+name
        valid=bool(valid and set(sources)==set(expected))
        for name,path in expected.items():valid=bool(valid and sources.get(name)==self.artifact_digest(path))
        for name in ('plan.json','results.json','rows.jsonl','progress.json','parity.json','historical-files.json',
                'input-files.json','prior-encodings.json','audit.json'):
            valid=bool(valid and plan.get('reference',{}).get(name.replace('.','_')+'_sha256')==self.artifact_digest(parent+'/'+name))
        for index,row in enumerate(runtime.get('warmups',[])):
            valid=bool(valid and row.get('index')==index and row.get('first_call_after_configuration') is (index==0)
                and row.get('vs_original_fp32',{}).get('latent_exact') is True
                and audit.get('raw_artifact_sha256',{}).get(row.get('raw_file'))==row.get('raw_sha256'))
        for row in parity:
            valid=bool(valid and audit.get('raw_artifact_sha256',{}).get(row.get('raw_file'))==row.get('raw_sha256'))
        for key,count,prefixes in [('raw_artifact_sha256',198,{'raw','parity','warmup'}),
                ('input_artifact_sha256',32,{'inputs'}),('prior_artifact_sha256',32,{'priors'})]:
            valid=bool(valid and self.bound_artifacts(directory,audit.get(key),count,prefixes))
        decoder_audit=self.read('decoder-rms-compile/audit.json') or {};decoder_result=self.read('decoder-rms-compile/results.json') or {}
        valid=bool(valid and audit.get('decoder_precision_audit_sha256')==self.inputs.get('decoder-rms-compile/audit.json',{}).get('sha256')
            and decoder_audit.get('status')=='passed'
            and decoder_audit.get('source_sha256',{}).get('results.json')==self.inputs.get('decoder-rms-compile/results.json',{}).get('sha256')
            and result.get('fresh_decoder')==decoder_result.get('runtime',{}).get('eager',{}).get('precision'))
        return directory,result,audit,valid

    def table(self,headers,rows):
        return '<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(cell)+'</td>' for cell in row)+'</tr>' for row in rows)+'</tbody></table></div>'

    def compiled_development_result(self,pilot_verified,pilot_result):
        directory='perceptual4-compiled-dev32'
        result=self.read(directory+'/results.json') or {};audit=self.read(directory+'/audit.json') or {}
        plan=self.read(directory+'/plan.json') or {}
        valid=bool(pilot_verified and result.get('status')=='complete' and result.get('plan')==plan
            and audit.get('status')=='passed' and audit.get('schema')=='miniworld-perceptual4-compiled-development-audit-v1'
            and audit.get('windows')==32 and audit.get('new_metric_rows_recomputed')==32
            and audit.get('all32_compiled_latents_finite_and_seed_exact') is True
            and plan.get('candidate')==pilot_result.get('plan',{}).get('candidate',{}).get('perceptual4')
            and plan.get('samples')==pilot_result.get('plan',{}).get('samples')
            and plan.get('compiled_forward') is True and plan.get('rope_cache_v2') is False
            and plan.get('LoRA_merged') is False and plan.get('clone_elision') is False
            and all(result.get(k) is False for k in ('overall_passed','test_evaluated','full_pipeline_timing_measured'))
            and self.bound_sources(plan.get('code_sha256',{})))
        files=('plan.json','results.json','rows.jsonl','progress.json','parity.json','runtime.json','restoration.json',
            'historical-files.json','input-files.json','prior-encodings.json')
        mappings={n:directory+'/'+n for n in files}
        mappings.update(manifest='data/manifest.json',cache_index='cache/index.json',optimization_contract='optimization-contract.json',
            audit_code='../../scripts/audit_miniworld_perceptual4_compiled.py',audit_common='../../scripts/audit_miniworld_lora_common.py')
        for name in ('audit_miniworld_fast_residual.py','audit_miniworld_deterministic_residual_evaluation.py',
            'audit_miniworld_prior_bridge_evaluation.py','evaluate_miniworld_lora_speed.py','measure_miniworld_perceptual.py',
            'evaluate_miniworld_expanded.py','audit_miniworld_perceptual4_fast.py','audit_miniworld_compiled_residual_forward.py'):
            mappings[name]='../../scripts/'+name
        sources=audit.get('source_sha256',{})
        valid=bool(valid and set(sources)==set(mappings))
        for key,path in mappings.items():valid=bool(valid and sources.get(key)==self.artifact_digest(path))
        for key,value in audit.get('recomputed',{}).items():valid=bool(valid and value==result.get(key))
        for key,count,prefixes in [('raw_artifact_sha256',198,{'raw','parity','warmup'}),
                ('input_artifact_sha256',32,{'inputs'}),('prior_artifact_sha256',32,{'priors'})]:
            valid=bool(valid and self.bound_artifacts(directory,audit.get(key),count,prefixes))
        evidence=plan.get('compile_evidence',{})
        valid=bool(valid and audit.get('compile_evidence_binding')==evidence
            and evidence.get('audit_sha256')==self.artifact_digest('compiled-residual-forward-benchmark/audit.json')
            and result.get('restoration') and all(v is True for v in result['restoration'].values()))
        return directory,result,audit,valid

    def metric_table(self,summary,names=None,labels=None):
        if not summary: return '<p class="muted">尚无完整评估结果。</p>'
        rows=[]
        for name in names or summary:
            if name not in summary: continue
            score=summary[name].get("equal_route_mean",summary[name])
            rows.append([esc((labels or {}).get(name,name)),number(score.get("lpips")),number(score.get("ssim")),number(score.get("psnr_db"),3)])
        return self.table(["方案 / 参数","LPIPS ↓","SSIM ↑","PSNR dB ↑"],rows)

    def preview(self,directory,sample_ids,title):
        figures=[]
        for sid in sample_ids:
            name=f"{directory}/{sid}-contact.png"
            if not (self.run/name).is_file(): continue
            self.links.add(name); self.images.append(name)
            figures.append(f'<figure><a href="{quote(name,safe="/")}"><img loading="lazy" src="{quote(name,safe="/")}" alt="{esc(title)}：固定窗口 {esc(sid)} 的对照帧"></a><figcaption>{esc(sid)} · 固定窗口，点击查看原图</figcaption></figure>')
        return '<details><summary>'+esc(title)+f'（{len(figures)} 条路线的固定首窗）</summary>'+''.join(figures)+'</details>' if figures else ''

    @staticmethod
    def first_per_route(result):
        samples=(result or {}).get("plan",{}).get("samples",[])
        first={}
        for row in sorted(samples,key=lambda r:r["sample_id"]): first.setdefault(row["route"],row["sample_id"])
        return sorted(first.values())

    def render(self):
        contract=self.read("optimization-contract.json") or {}
        audit=self.read("data-audit.json") or {}; validation=self.read("data-preparation-validation.json") or {}
        manifest=self.read("data/manifest.json") or {}
        old_manifest=self.read("../miniworld-motion-20261207/data/manifest.json") or {}
        new_dev_ids={row["sample_id"] for row in manifest.get("samples",[]) if row.get("eval_partition")=="dev"}
        old_dev_ids={row["sample_id"] for row in old_manifest.get("samples",[]) if row.get("eval_partition")=="dev"}
        counts=audit.get("counts",{})
        cache=self.read("cache/index.json") or {}; cache_progress=self.read("cache/progress.json") or {}; uve=self.read("cache/uve-stage/index.json") or {}
        pilot=self.read("matched-pilot/progress.json") or {}; pilot_plan=self.read("matched-pilot/experiment-plan.json") or {}
        pilot_training=self.read("matched-pilot/training/report-0-1000.json") or {}; pilot_audit=self.read("matched-pilot/training-audit.json") or {}
        matched=self.read("matched-pilot/dev-evaluation/results.json") or {}; matched_audit=self.read("matched-pilot/dev-evaluation/audit.json") or {}
        codec=self.read("diagnostics-v2/results.json") or {}; geometry=self.read("geometry-diagnostic/metrics.json") or {}; flow=self.read("flow-diagnostic/metrics.json") or {}; post=self.read("postprocess-diagnostic/results.json") or {}
        geometry_audit=self.read("geometry-diagnostic/audit.json") or {}; flow_audit=self.read("flow-diagnostic/audit.json") or {}; post_audit=self.read("postprocess-diagnostic/audit.json") or {}
        main=self.read("lora-original/progress.json") or {}; main_plan=self.read("lora-original/experiment-plan.json") or {}; main_eval=self.read("lora-original/dev-evaluation/results.json") or {}; main_eval_progress=self.read("lora-original/dev-evaluation/progress.json") or {}
        def matching_cohort(value,expected,label):
            if not value: return value
            samples=value.get("plan",{}).get("samples",[])
            observed={row.get("sample_id") for row in samples}
            if not expected or observed!=expected or any(row.get("partition")!="dev" for row in samples):
                self.warnings.append(label+"的样本身份不等于对应开发集；隐藏这组指标，防止集合混用。")
                return {}
            return value
        matched=matching_cohort(matched,old_dev_ids,"匹配前缀旧开发评估")
        main_eval=matching_cohort(main_eval,new_dev_ids,"主训练新开发评估")
        later_evals=[]
        for step in (2000,4000):
            directory=f"lora-original/dev-evaluation-{step}"
            result=matching_cohort(self.read(directory+"/results.json") or {},new_dev_ids,f"{step} 步开发评估")
            progress=self.read(directory+"/progress.json") or {}
            checked=self.read(directory+"/audit.json") or {}
            if result or progress: later_evals.append((directory,step,result,progress,checked))
        if old_dev_ids & new_dev_ids:
            self.warnings.append("旧、新开发集样本身份发生重叠；新开发指标已隐藏。")
            main_eval={}
            later_evals=[]
        final=self.read("final-results.json")
        overall_pass=False
        final_complete=False
        generated=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        title="Depth Pro 2 + MiniWorld：持续优化实验"
        old_count=len({row["sample_id"] for row in matched.get("plan",{}).get("samples",[])})
        old_routes=len({row["route"] for row in matched.get("plan",{}).get("samples",[])})
        train_count=counts.get("train",{}).get("windows",contract.get("train_windows"))
        dev_count=counts.get("dev",{}).get("windows",contract.get("dev_windows"))
        test_count=counts.get("test",{}).get("windows",contract.get("sealed_test_windows"))
        cache_count=len(cache.get("samples",[])); cache_by_part=Counter(row.get("partition") for row in cache.get("samples",[]))
        required_cache=(train_count+dev_count) if isinstance(train_count,int) and isinstance(dev_count,int) else None
        cache_complete={"train","dev"}.issubset(set(cache.get("complete_partitions",[])))
        if main_eval: stage="主训练已有新开发集评估，等待继续选择与验证"
        elif main_eval_progress: stage="正在评估主训练的新开发集"
        elif main:
            stage={"training":"主训练正在进行","checkpoint_ready":"主训练已到记录的检查点","training_complete":"本轮主训练步数已完成，等待评估"}.get(main.get("stage"),"主训练已有进度记录")
        elif main_plan: stage="主训练方案已声明，尚无梯度更新记录"
        elif cache_complete: stage="新训练/开发缓存完成，主训练尚无启动记录"
        else: stage="正在准备新训练/开发缓存，主训练尚无启动记录"
        latest_prior=self.read('static-prior-train/progress.json') or {}
        active_arms=[name for name in ('low_t','bridge') if (self.read('prior-bridge-'+name+'/progress.json') or {}).get('stage')=='training']
        if active_arms: stage='正在进行配套训练：'+', '.join(active_arms)
        elif latest_prior.get('stage')=='encoding': stage='正在准备只使用当前观测帧的训练先验缓存'
        bridge_evaluations=[]
        for step in (1024,2048,4096):
            directory=f'prior-bridge-evaluation-{step}'
            result=matching_cohort(self.read(directory+'/results.json') or {},new_dev_ids,f'桥接 {step} 步开发评估')
            progress=self.read(directory+'/progress.json') or {}
            if result or progress: bridge_evaluations.append((directory,step,result,progress))
        if bridge_evaluations and not active_arms:
            latest=bridge_evaluations[-1]
            stage=f'已完成 {latest[1]} 步桥接对照开发评估，正在核验与选择后续实验' if latest[2] else f'正在评估 {latest[1]} 步桥接对照'
        auxiliary_progress=self.read('image-auxiliary/progress.json') or {}
        if auxiliary_progress.get('stage')=='training': stage='正在训练加入图像细节监督的桥接分支'
        elif auxiliary_progress.get('stage')=='checkpoint_ready': stage='图像细节监督训练已到检查点，等待配对开发评估'
        auxiliary_directory='image-auxiliary-evaluation-2048'
        auxiliary_result=matching_cohort(self.read(auxiliary_directory+'/results.json') or {},new_dev_ids,'图像监督 2048 步开发评估')
        auxiliary_eval_progress=self.read(auxiliary_directory+'/progress.json') or {}
        if auxiliary_result: stage='已完成图像监督与原 flow 的 2048 步开发对照，正在判断下一步'
        elif auxiliary_eval_progress: stage='正在比较图像监督与原 flow 的 2048 步模型'
        strong_progress=self.read('image-strong/progress.json') or {}
        decision=self.read('image-supervision-decision-2048.json') or {}
        strong_plan=self.read('image-strong/experiment-plan.json') or {}
        declared_interval=decision.get('next_experiment',{}).get('global_update_interval')
        selection=strong_plan.get('config',{}).get('experiment_selection',{})
        completed=strong_progress.get('completed')
        strong_interval_text='本轮进度尚无完整的计划绑定'
        if (declared_interval==[1024,2048] and selection.get('global_update_interval')==declared_interval
                and selection.get('sha256')==self.inputs.get('image-supervision-decision-2048.json',{}).get('sha256')
                and isinstance(completed,int) and not isinstance(completed,bool) and 1024<=completed<=2048):
            start,end=declared_interval
            strong_interval_text=f'本轮新增 {completed-start} / {end-start}；全局 {completed} / {end}'
        if strong_progress.get('stage')=='training': stage='正在以相同起点测试更强的图像监督'
        elif strong_progress.get('stage')=='checkpoint_ready': stage='更强图像监督训练已到检查点，等待配对开发验证'
        strong_directory='image-strong-evaluation-2048'
        strong_result=matching_cohort(self.read(strong_directory+'/results.json') or {},new_dev_ids,'更强图像监督 2048 步开发评估')
        strong_eval_progress=self.read(strong_directory+'/progress.json') or {}
        strong_audit=self.read(strong_directory+'/audit.json') or {}
        strong_verified,strong_evidence_status=self.bound_development_result(strong_directory,strong_result,strong_audit,
            'miniworld-image-strong-development-v1','miniworld-image-strong-development-audit-v1',320,64,
            'audit_miniworld_image_strong_evaluation.py')
        strong_ablation_directory='image-strong-ablations-2048'
        strong_ablation=matching_cohort(self.read(strong_ablation_directory+'/results.json') or {},new_dev_ids,'更强图像监督 2048 步消融')
        strong_ablation_progress=self.read(strong_ablation_directory+'/progress.json') or {}
        strong_ablation_audit=self.read(strong_ablation_directory+'/audit.json') or {}
        strong_ablation_verified,strong_ablation_status=self.bound_development_result(strong_ablation_directory,strong_ablation,strong_ablation_audit,
            'miniworld-image-strong-ablations-v1','miniworld-image-strong-ablations-audit-v1',384,96,
            'audit_miniworld_image_strong_ablations.py')
        if strong_result:
            stage=('更强图像监督配对开发评估已独立核验，整体验收仍待完成' if strong_verified else '更强图像监督已有完整开发结果，等待独立核验')
        elif strong_eval_progress: stage='正在评估更强图像监督的 2048 步检查点'
        if strong_ablation:
            stage=('更强图像监督条件消融已独立核验，整体验收仍待完成' if strong_ablation_verified else '更强图像监督已有消融结果，等待独立核验')
        elif strong_ablation_progress: stage='正在评估更强图像监督的条件消融'
        steps_directory='image-strong-steps-2048'
        steps_result=matching_cohort(self.read(steps_directory+'/results.json') or {},new_dev_ids,'强监督少步开发诊断')
        steps_audit=self.read(steps_directory+'/audit.json') or {}
        steps_verified,steps_status=self.bound_development_result(steps_directory,steps_result,steps_audit,
            'miniworld-image-strong-steps-v1','miniworld-image-strong-steps-audit-v1',384,96,
            'audit_miniworld_image_strong_steps.py')
        if steps_verified:
            parity=self.read(steps_directory+'/parity.json') or {}
            steps_progress=self.read(steps_directory+'/progress.json') or {}
            steps_verified=bool(steps_audit.get('original8_bitexact_parity_windows')==4
                and steps_audit.get('step_timing_checked_rows')==100
                and parity=={'status':'passed','rows':steps_result.get('parity')}
                and len(parity.get('rows',[]))==4
                and all(r.get('rgb_exact') is True and r.get('latent_exact') is True for r in parity.get('rows',[]))
                and steps_progress=={'stage':'complete','rows':384,'reused_rows':288,'new_rows':96,'parity_windows':4}
                and all(steps_audit.get('source_sha256',{}).get(key)==self.inputs.get(steps_directory+'/'+name,{}).get('sha256')
                    for key,name in [('parity','parity.json'),('progress','progress.json')]))
            if not steps_verified: steps_status='少步一致性或完成记录与审计绑定不符，暂不展示指标'
        if steps_result: stage='强监督少步开发诊断已完成，继续优化质量与速度'
        residual_progress=self.read('deterministic-residual/progress.json') or {}
        residual_plan=self.read('deterministic-residual/experiment-plan.json') or {}
        residual_decision=self.read('deterministic-residual-decision.json') or {}
        residual_bound=bool(residual_decision.get('schema')=='miniworld-deterministic-residual-decision-v1'
            and residual_decision.get('status')=='selected_for_training' and residual_decision.get('run')=='deterministic-residual'
            and residual_decision.get('global_update_interval')==[1024,2048] and residual_decision.get('time')==.5
            and residual_decision.get('rgb_weight')==.5 and residual_decision.get('perceptual_weight')==1.
            and residual_decision.get('overall_passed') is False and residual_decision.get('test_evaluated') is False
            and residual_decision.get('evidence'))
        if residual_bound:
            residual_bound=all(self.artifact_digest(name)==checksum for name,checksum in residual_decision['evidence'].items())
        residual_cfg=residual_plan.get('config',{})
        if residual_plan:
            residual_bound=bool(residual_bound and residual_cfg.get('experiment_selection',{}).get('sha256')
                ==self.inputs.get('deterministic-residual-decision.json',{}).get('sha256')
                and residual_cfg.get('continuation_global_step')==1024 and residual_cfg.get('new_updates')==1024
                and residual_cfg.get('updates')==2048 and residual_cfg.get('residual',{}).get('time')==.5
                and residual_cfg.get('residual',{}).get('rgb_weight')==.5 and residual_cfg.get('residual',{}).get('perceptual_weight')==1.)
        residual_progress_valid=bool(residual_bound and residual_plan and residual_progress.get('total')==2048
            and residual_progress.get('new_total')==1024 and isinstance(residual_progress.get('completed'),int)
            and 1024<=residual_progress['completed']<=2048
            and residual_progress.get('new_completed')==residual_progress['completed']-1024)
        if residual_progress_valid and residual_progress.get('stage')=='training': stage='正在训练使用自身生成前缀的确定性残差对照'
        elif residual_progress_valid and residual_progress.get('stage')=='training_complete': stage='确定性残差对照训练已完成，等待独立核验及开发评估'
        residual_training_audit=self.read('deterministic-residual/training-audit-1024-2048.json') or {}
        residual_training_binding={'sha256':self.inputs.get('deterministic-residual/training-audit-1024-2048.json',{}).get('sha256'),
            'checkpoint_sha256':residual_training_audit.get('checkpoint_sha256'),
            'parent_checkpoint_sha256':residual_training_audit.get('parent_checkpoint_sha256')}
        residual_training_verified=bool(residual_progress_valid and residual_progress.get('stage')=='training_complete'
            and residual_progress.get('completed')==2048 and residual_progress.get('new_completed')==1024
            and residual_training_audit.get('schema')=='miniworld-deterministic-residual-training-audit-v1'
            and residual_training_audit.get('global_start_step')==1024 and residual_training_audit.get('global_end_step')==2048
            and residual_training_audit.get('new_updates')==1024 and residual_training_audit.get('training_windows')==1024
            and residual_training_audit.get('optimizer_states')==118
            and all(residual_training_audit.get(k) is True for k in ('parent_and_initial_UVE_LoRA_Adam_RNG_exact',
                'final_global_RNG_unchanged_from_initial','sample_and_task_identical_to_control',
                'generated_prefix_records_and_preflight_verified','active_future_labels_verified'))
            and all(residual_training_audit.get(k) is False for k in ('gaussian_and_time_draws_used','gpu_used',
                'cuda_initialized','test_images_or_predictions_read'))
            and self.bound_training_record('deterministic-residual',residual_training_binding))
        if residual_training_verified:stage='确定性残差训练完成且独立审计通过，等待开发质量评估'
        residual_directory='deterministic-residual-evaluation-2048'
        residual_result=matching_cohort(self.read(residual_directory+'/results.json') or {},new_dev_ids,'确定性残差开发评估')
        residual_audit=self.read(residual_directory+'/audit.json') or {}
        residual_eval_progress=self.read(residual_directory+'/progress.json') or {}
        residual_verified,residual_status=self.bound_development_result(residual_directory,residual_result,residual_audit,
            'miniworld-deterministic-residual-development-v1','miniworld-deterministic-residual-development-audit-v1',352,32,
            'audit_miniworld_deterministic_residual_evaluation.py')
        if residual_verified:
            rp=residual_result['plan'];rs=residual_audit.get('source_sha256',{})
            residual_verified=bool(residual_bound and residual_training_verified and strong_verified
                and residual_audit.get('copied_rows_exact')==320 and residual_audit.get('historical_weak_rows_copied')==0
                and residual_audit.get('actual_input_files_verified')==32 and residual_audit.get('deterministic_timing_checked_rows')==32
                and residual_audit.get('gaussian_and_future_fields_absent_from_actual_inputs') is True
                and residual_audit.get('recipient_seed_prior_condition_unchanged') is True
                and rp.get('preview_ids')==strong_result['plan'].get('preview_ids')
                and len(rp.get('preview_ids',[]))==4 and set(rp['preview_ids'])==set(self.first_per_route(residual_result))
                and residual_eval_progress=={'stage':'complete','rows':352,'reused_rows':320,'new_rows':32}
                and rs.get('progress')==self.inputs.get(residual_directory+'/progress.json',{}).get('sha256')
                and residual_audit.get('reference_audit',{}).get('sha256')==self.inputs.get(strong_directory+'/audit.json',{}).get('sha256')
                and residual_audit.get('reference_training_audit_bindings')==strong_audit.get('training_audit_bindings')
                and self.bound_training_record('deterministic-residual',residual_audit.get('training_audit_binding',{}))
                and rp.get('training_audit',{}).get('sha256')==residual_audit['training_audit_binding']['sha256']
                and rp.get('candidate',{}).get('sha256')==residual_audit['training_audit_binding']['checkpoint_sha256']
                and self.bound_sources(rp.get('code_sha256',{}))
                and all(rs.get(key)==self.artifact_digest('../../scripts/'+name) for key,name in [
                    ('audit_common','audit_miniworld_lora_common.py'),('raw_reader','audit_miniworld_prior_bridge_evaluation.py'),
                    ('reference_training_helper','audit_miniworld_image_strong_evaluation.py')])
                and all(self.artifact_digest(strong_directory+'/'+name)==rp.get('reference',{}).get(name.replace('.','_')+'_sha256')
                    for name in ('plan.json','results.json','rows.jsonl','progress.json','input-files.json','prior-encodings.json','audit.json'))
                and self.bound_artifacts(residual_directory,residual_audit.get('raw_artifact_sha256'),384,{'raw'})
                and self.bound_artifacts(residual_directory,residual_audit.get('input_artifact_sha256'),32,{'inputs'})
                and self.bound_artifacts(residual_directory,residual_audit.get('prior_artifact_sha256'),32,{'priors'}))
            if not residual_verified:residual_status='残差结果、训练或原始产物绑定不完整，暂不展示指标与预览'
        if residual_result:stage=('确定性残差开发结果已独立核验，继续按原质量与速度门槛判断' if residual_verified else '确定性残差已有完整开发结果，等待独立核验')
        elif residual_eval_progress:stage='正在评估确定性残差的 2048 步检查点'

        fast_failure=self.read('fast-warm-steps1/failure.json') or {}
        fast_failure_bound=bool(fast_failure.get('status')=='failed' and fast_failure.get('exit_code')==1
            and fast_failure.get('reported_exception')=='torch._dynamo.exc.FailOnRecompileLimitHit'
            and fast_failure.get('progress')=={'completed':4,'total':12}
            and fast_failure.get('plan_sha256')==self.artifact_digest('fast-warm-steps1/plan.json')
            and fast_failure.get('progress_sha256')==self.artifact_digest('fast-warm-steps1/progress.json')
            and fast_failure.get('runner_sha256')==self.artifact_digest('../../scripts/benchmark_miniworld_fast_warm.py'))
        fast_directory='fast-warm-steps1-v2'
        fast_result=self.read(fast_directory+'/results.json') or {}
        fast_audit=self.read(fast_directory+'/audit.json') or {}
        fast_progress=self.read(fast_directory+'/progress.json') or {}
        fast_verified=False;fast_status='v2 已准备，等待 GPU 实测及独立 CPU 审计'
        if fast_result and not fast_audit:fast_status='v2 已有完整结果，等待独立 CPU 审计；暂不显示测速与质量数字'
        if fast_result and fast_audit:
            fp=self.read(fast_directory+'/plan.json') or {};fs=fast_audit.get('source_sha256',{})
            parity=self.read(fast_directory+'/parity.json') or {}
            decoder_audit=self.read('decoder-rms-compile/audit.json') or {}
            fast_verified=bool(strong_verified and fast_failure_bound
                and fast_audit.get('schema')=='miniworld-fast-warm-benchmark-audit-v1' and fast_audit.get('status')=='passed'
                and fast_audit.get('windows')==4 and fast_audit.get('rows')==12 and fast_audit.get('future_frames_recomputed')==96
                and fast_audit.get('timing_records_checked')==46 and fast_audit.get('parity_windows_bitexact')==4
                and fast_audit.get('sampler_latents_decoder_only_exact') is True
                and fast_audit.get('test_images_or_predictions_read') is False and fast_audit.get('overall_passed') is False
                and fast_result.get('status')=='complete' and fast_result.get('test_evaluated') is False
                and fast_result.get('overall_passed') is False and fast_result.get('original_model_restored') is True
                and fast_result.get('plan')==fp and fp.get('schema')=='miniworld-fast-warm-benchmark-v2'
                and fp.get('steps')==1 and fp.get('preview_ids')==strong_result['plan'].get('preview_ids')
                and len(fp.get('preview_ids',[]))==4
                and fp.get('compile_settings')=={'recompile_limit':64,'accumulated_recompile_limit':256,'suppress_errors':False}
                and fp.get('previous_failed_attempt',{}).get('failure_sha256')==self.inputs.get('fast-warm-steps1/failure.json',{}).get('sha256')
                and fast_progress=={'stage':'complete','completed':12,'total':12,'parity_windows':4}
                and parity=={'status':'passed','rows':fast_result.get('parity')}
                and len(parity.get('rows',[]))==4
                and all(fs.get(name)==self.artifact_digest(fast_directory+'/'+name) for name in ('plan.json','results.json','progress.json','parity.json'))
                and all(fs.get(key)==self.inputs.get(name,{}).get('sha256') for key,name in [('manifest','data/manifest.json'),('cache_index','cache/index.json')])
                and all(fs.get(key)==self.artifact_digest('../../scripts/'+name) for key,name in [
                    ('audit_code','audit_miniworld_fast_warm.py'),('stream_audit_helper','audit_miniworld_image_strong_steps.py')])
                and self.bound_sources(fp.get('code_sha256',{}))
                and fast_audit.get('reference_audit_sha256')==self.inputs.get(strong_directory+'/audit.json',{}).get('sha256')
                and fast_audit.get('training_audit_bindings')==strong_audit.get('training_audit_bindings')
                and fp.get('candidate')==strong_result['plan'].get('candidates',{}).get('image_strong')
                and self.artifact_digest('image-strong/training/checkpoint-2048.pt')==fp['candidate'].get('sha256')
                and all(self.artifact_digest(strong_directory+'/'+name)==fp.get('reference',{}).get(name.replace('.','_')+'_sha256')
                    for name in ('plan.json','results.json','rows.jsonl','progress.json','input-files.json','prior-encodings.json','audit.json'))
                and decoder_audit.get('status')=='passed'
                and fast_audit.get('decoder_audit_sha256')==self.inputs.get('decoder-rms-compile/audit.json',{}).get('sha256')
                and decoder_audit.get('source_sha256',{}).get('results.json')==self.artifact_digest('decoder-rms-compile/results.json')
                and self.bound_artifacts(fast_directory,fast_audit.get('raw_artifact_sha256'),16,{'raw','parity'})
                and self.bound_artifacts(strong_directory,fast_audit.get('reference_artifact_sha256'),12,{'raw','inputs','priors'}))
            fast_status=('四个固定开发窗口的独立诊断已核验；不构成完整质量或速度验收' if fast_verified else 'v2 独立审计或来源绑定不完整，暂不展示数字')

        fast_residual_directory='fast-residual'
        fr_result=self.read(fast_residual_directory+'/results.json') or {}
        fr_audit=self.read(fast_residual_directory+'/audit.json') or {}
        fr_progress=self.read(fast_residual_directory+'/progress.json') or {}
        fr_verified=False;fr_status='等待残差四窗口 GPU 基准及独立 CPU 审计'
        if fr_result and not fr_audit:fr_status='已有四窗口基准结果，等待独立审计；暂不展示数字'
        if fr_result and fr_audit:
            fp=self.read(fast_residual_directory+'/plan.json') or {};fs=fr_audit.get('source_sha256',{})
            parity=self.read(fast_residual_directory+'/parity.json') or {}
            decoder_audit=self.read('decoder-rms-compile/audit.json') or {}
            fr_verified=bool(residual_verified and residual_training_verified
                and fr_audit.get('schema')=='miniworld-fast-residual-benchmark-audit-v1' and fr_audit.get('status')=='passed'
                and fr_audit.get('windows')==4 and fr_audit.get('rows')==12 and fr_audit.get('future_frames_recomputed')==96
                and fr_audit.get('timing_records_checked')==46 and fr_audit.get('parity_windows_bitexact')==4
                and fr_audit.get('actual_input_windows_verified')==4 and fr_audit.get('deterministic_latents_decoder_only_exact') is True
                and all(fr_audit.get(k) is False for k in ('gpu_used','cuda_initialized','test_images_or_predictions_read',
                    'overall_passed','test_authorized','paired_noise_comparable'))
                and fr_result.get('status')=='complete' and fr_result.get('original_model_restored') is True
                and fr_result.get('separate_decoder_restored') is True and fr_result.get('plan')==fp
                and fp.get('schema')=='miniworld-fast-residual-benchmark-v1'
                and all(record.get(k) is False for record in (fp,fr_result) for k in ('test_evaluated','overall_passed',
                    'selection_is_final_test_authorization','paired_noise_comparable'))
                and fp.get('preview_ids')==residual_result['plan'].get('preview_ids') and len(fp.get('preview_ids',[]))==4
                and fp.get('time')==.5 and fp.get('model_forward_calls')==2 and fp.get('gaussian_noise_used') is False
                and fp.get('compile_settings')=={'recompile_limit':64,'accumulated_recompile_limit':256,'suppress_errors':False}
                and fr_progress=={'stage':'complete','completed':12,'total':12,'parity_windows':4}
                and parity=={'status':'passed','rows':fr_result.get('parity')} and len(parity.get('rows',[]))==4
                and all(fs.get(name)==self.artifact_digest(fast_residual_directory+'/'+name)
                    for name in ('plan.json','results.json','progress.json','parity.json'))
                and all(fs.get(key)==self.inputs.get(name,{}).get('sha256')
                    for key,name in [('manifest','data/manifest.json'),('cache_index','cache/index.json')])
                and all(fs.get(key)==self.artifact_digest('../../scripts/'+name) for key,name in [
                    ('audit_code','audit_miniworld_fast_residual.py'),('audit_common','audit_miniworld_lora_common.py'),
                    *[(n,n) for n in ('audit_miniworld_fast_warm.py','audit_miniworld_deterministic_residual_evaluation.py',
                        'audit_miniworld_prior_bridge_evaluation.py','audit_miniworld_image_strong_steps.py','audit_miniworld_image_strong_evaluation.py')]])
                and self.bound_sources(fp.get('code_sha256',{}))
                and fr_audit.get('reference_audit_sha256')==self.inputs.get(residual_directory+'/audit.json',{}).get('sha256')
                and fr_audit.get('training_audit_binding')==residual_audit.get('training_audit_binding')
                and fp.get('candidate')==residual_result['plan'].get('candidate')
                and fp.get('training_audit')==residual_result['plan'].get('training_audit')
                and all(self.artifact_digest(residual_directory+'/'+name)==fp.get('reference',{}).get(name.replace('.','_')+'_sha256')
                    for name in ('plan.json','results.json','rows.jsonl','progress.json','input-files.json','prior-encodings.json','audit.json'))
                and decoder_audit.get('status')=='passed'
                and fr_audit.get('decoder_audit_sha256')==self.inputs.get('decoder-rms-compile/audit.json',{}).get('sha256')
                and decoder_audit.get('source_sha256',{}).get('results.json')==self.artifact_digest('decoder-rms-compile/results.json')
                and self.bound_artifacts(fast_residual_directory,fr_audit.get('raw_artifact_sha256'),16,{'raw','parity'})
                and self.bound_artifacts(residual_directory,fr_audit.get('reference_artifact_sha256'),16,{'raw','inputs','priors'}))
            fr_status=('四窗口残差精度与时延诊断已独立核验；不构成整体达标' if fr_verified else '基准审计或当前来源绑定不完整，暂不展示数字')

        noise_interpretation=self.read('paired-noise-interpretation.json') or {}
        noise_verification=self.read('canonical-noise-verification.json') or {}
        nv=noise_verification.get('source_sha256',{})
        noise_verified=bool(noise_interpretation.get('schema')=='miniworld-paired-noise-interpretation-v1'
            and noise_interpretation.get('root_adopted') is True and noise_interpretation.get('original_contract_modified') is False
            and noise_interpretation.get('deterministic_gaussian_status')=='not_applicable'
            and noise_verification.get('schema')=='miniworld-canonical-noise-verification-v1'
            and noise_verification.get('status')=='verified_saved_noise_and_seed_evidence'
            and noise_verification.get('canonical_noise_verification_completed') is True
            and (noise_verification.get('windows'),noise_verification.get('main_rows'),noise_verification.get('global_seed'))==(32,320,17)
            and noise_verification.get('stochastic_rows_with_actual_hash_verified')==256
            and noise_verification.get('stochastic_rows_with_explicit_sample_seed_verified')==192
            and noise_verification.get('historical_stochastic_rows_missing_explicit_seed')==64
            and all(noise_verification.get(k) is False for k in ('cuda_rng_replayed','gpu_used','cuda_initialized',
                'test_payloads_read','test_evaluated','test_authorized','overall_passed'))
            and noise_interpretation.get('test_authorized') is False and noise_interpretation.get('test_evaluated') is False
            and noise_verification.get('interpretation_binding',{}).get('sha256')
                ==self.inputs.get('paired-noise-interpretation.json',{}).get('sha256')
            and nv.get('verification_code')==self.artifact_digest('../../scripts/verify_miniworld_canonical_noise.py')
            and nv.get('reference_audit')==self.inputs.get(strong_directory+'/audit.json',{}).get('sha256') and strong_verified
            and all(nv.get(k)==self.artifact_digest(strong_directory+'/'+name) for k,name in [
                ('plan','plan.json'),('results','results.json'),('rows','rows.jsonl'),('inputs','input-files.json'),('prior_encodings','prior-encodings.json')])
            and all(nv.get(k)==self.inputs.get(name,{}).get('sha256') for k,name in [('manifest','data/manifest.json'),('cache_index','cache/index.json')])
            and all(nv.get(k)==self.artifact_digest('../../scripts/'+name) for k,name in [
                ('sample_seed_source','evaluate_miniworld_expanded.py'),('noise_for_source','evaluate_miniworld_lora_ablations.py')])
            and all(noise_interpretation.get('source_sha256',{}).get(k)==nv.get(k)==self.artifact_digest(name)
                for k,name in [('optimization_contract','optimization-contract.json'),('deterministic_residual_decision','deterministic-residual-decision.json'),
                    ('deterministic_residual_evaluator','../../scripts/evaluate_miniworld_deterministic_residual.py')])
            and {r.get('sample_id') for r in noise_verification.get('windows_verified',[])}==new_dev_ids
            and self.bound_artifacts(strong_directory,{r['input_file']:r['input_file_sha256'] for r in noise_verification.get('windows_verified',[])},32,{'inputs'}))
        perceptual_pilots={}
        for arm,weight in [('control',1.),('perceptual4',4.)]:
            directory='residual-perceptual-pilot-'+arm
            pp=self.read(directory+'/experiment-plan.json') or {};pc=pp.get('config',{})
            pr=self.read(directory+'/progress.json') or {};log=self.run/directory/'training/steps-2048-2304.jsonl'
            records=[]
            if log.is_file():
                # A live final partial JSONL line is ignored, never fabricated.
                for line in log.read_text().splitlines():
                    try:records.append(json.loads(line))
                    except ValueError:break
            valid=bool(residual_training_verified and pc.get('schema')=='miniworld-residual-perceptual-pilot-training-v1'
                and pc.get('arm')==arm and pc.get('continuation_global_step')==2048 and pc.get('updates')==2304
                and pc.get('new_updates')==256 and pc.get('residual',{}).get('perceptual_weight')==weight
                and pc.get('warm_start',{}).get('sha256')==residual_training_audit.get('checkpoint_sha256')
                and self.bound_sources(pc.get('code_sha256',{}))
                and [r.get('step') for r in records]==list(range(2049,2049+len(records))) and len(records)<=256
                and all(r.get('arm')==arm for r in records))
            perceptual_pilots[arm]={'directory':directory,'valid':valid,'updates':len(records),'progress':pr}
        if any(v['valid'] for v in perceptual_pilots.values()):
            stage='正在进行同起点、同256步预算的感知损失权重对照；训练进度不代表质量通过'
        pp_directory,pp_result,pp_audit,pp_verified=self.perceptual_pilot_result(residual_verified)
        if pp_verified:
            stage='感知损失权重对照已完成并独立复算；继续依据开发结果优化，独立测试尚未验收'
        pf_directory,pf_result,pf_audit,pf_verified=self.perceptual_fast_result(pp_verified,pp_result)
        if pf_verified and pf_audit.get('recomputed',{}).get('development_quality_gate',{}).get('all_three_baselines_passed_on_dev') is True:
            stage='开发集画质已通过三组对照；完整32窗口加速验证仍未达速度要求，继续优化时延'
        pc_directory,pc_result,pc_audit,pc_verified=self.compiled_development_result(pp_verified,pp_result)
        final_evidence=self.final_result(final,pp_verified,pp_result)
        final_complete=final_evidence['verified']
        overall_pass=bool(final_complete and strict_final_pass(final)
            and final_evidence['quality_passed'] and final_evidence['speed_passed'])
        test_release=self.read('sealed-test-release-deterministic.json') or self.read('sealed-test-release.json') or {}
        test_cache_result=self.read('sealed-test-final/cache-release-result.json') or {}
        deterministic_test_progress=self.read(FINAL_DIRECTORY+'/progress.json') or {}
        test_progress=deterministic_test_progress or self.read('sealed-test-final/evaluation/progress.json') or {}
        test_failure=self.read('sealed-test-final/evaluation/failure.json') or {}
        if pc_verified:
            stage='编译后的完整32窗口已通过开发集画质与速度门槛；正在进行固定配置的独立测试验收'
        if test_failure:
            stage='首轮候选开发一致性检查未通过；保持原权重，正在开发集修正并验证跨进程编译一致性'
        if deterministic_test_progress:
            stage='开发集跨进程一致性修正已验证；同一候选按冻结的确定性编译配置进行独立测试，尚待完整审计'
        if final_complete:
            stage='固定64窗口独立测试与像素复算已完成；画质及采样解码速度均通过' if overall_pass else '固定64窗口独立测试与像素复算已完成，但未同时通过全部门槛'
        status_text="已通过明确的独立最终验收" if overall_pass else "整体尚未达标"
        seal_text=("64个独立测试窗口已完成；最终结论已绑定实际输出、当前源码、同一检查点和独立审计。" if final_complete else
                   "发现最终结果文件，但缺少完整独立验收标记；不得据此宣布通过。" if final else
                   f"独立测试 {test_count if test_count is not None else '—'} 段仍封存：仅已做机械导出与数据完整性核验，没有模型评估或预览。")
        if not final_complete and test_cache_result.get('status')=='complete':
            seal_text='权重与推理配置已经冻结，64个预留测试窗口已按固定发布记录生成独立缓存；正式验证尚未通过，测试结果未用于选模型或调参。'
        body=[f'<header><p class="eyebrow">单前视相机 · 256 × 448 · 预测未来 8 帧 / 0.8 秒</p><h1>{esc(title)}</h1><p class="lede">{esc(stage)}。</p><div class="status {"pass" if overall_pass else "pending"}">{esc(status_text)}</div><p>{esc(seal_text)}</p><p class="muted">报告快照：{esc(generated)}。此页面不自动刷新；每次运行生成器重新读取实际结果。</p></header>']
        body.append('<section><h2>当前阶段与实际进度</h2>')
        progress_rows=[['新训练 / 开发数据',f'{train_count if train_count is not None else "—"} / {dev_count if dev_count is not None else "—"} 个窗口',esc(audit.get("status","尚无完整数据审核"))],
                       ['完整 UVE + VAE 缓存',f'{cache_count:,} / {required_cache if required_cache is not None else "—"}',f'训练 {cache_by_part.get("train",0):,}；新开发 {cache_by_part.get("dev",0):,}；'+('完成分区标记已写入' if cache_complete else '尚未写入全部分区完成标记')],
                       ['缓存当前工序',esc(cache_progress.get("stage","尚无记录")),esc(f'{cache_progress.get("completed","—")} / {cache_progress.get("total","—")}（该工序进度）')],
                       ['匹配前缀试验',f'{pilot.get("completed",pilot_training.get("completed_step","—"))} / {pilot.get("total","—")} 步',esc(pilot.get("stage","尚无记录"))],
                       ['主训练 lora-original',f'{main.get("completed","尚无更新记录")}'+(f' / {main["total"]} 步' if "total" in main else ''),esc(main.get("stage","尚未开始") if main or not main_plan else "计划已声明")]]
        if main_eval_progress: progress_rows.append(['主训练开发评估',f'{main_eval_progress.get("completed_rows","—")} 条实际指标记录','完整结果已写入' if main_eval else '尚未完成'])
        if strong_progress: progress_rows.append(['更强图像监督 image-strong',esc(strong_interval_text),esc(strong_progress.get('stage','尚无记录'))])
        if steps_result: progress_rows.append(['强监督 1 / 2 / 4 步诊断','384 条指标记录',esc(steps_status)])
        if residual_progress_valid:
            progress_rows.append(['确定性残差训练',f'本轮新增 {residual_progress.get("new_completed","—")} / 1024；全局 {residual_progress.get("completed","—")} / 2048','已完成且独立训练审计绑定通过' if residual_training_verified else esc(residual_progress.get('stage','尚无记录'))])
        if residual_result or residual_eval_progress:
            progress_rows.append(['确定性残差开发评估',f'{residual_eval_progress.get("rows","—")} / 352 条主指标记录',esc(residual_status)])
        progress_rows.append(['少步与编译解码组合 v2',f'{fast_progress.get("completed",0)} / 12 条四窗口诊断记录',esc(fast_status)])
        progress_rows.append(['确定性残差解码优化',f'{fr_progress.get("completed",0)} / 12 条四窗口诊断记录',esc(fr_status)])
        for arm,item in perceptual_pilots.items():
            if item['valid']:
                progress_rows.append(['感知权重对照 '+arm,f'已记录 {item["updates"]} / 256 次新增更新',
                    ('训练及开发评估独立核验已完成' if pp_verified else '新增训练已记录完成；质量以完整评估及审计为准') if item['updates']==256 else '依据当前已完整写入的训练日志；非质量验收'])
        if pf_result or pf_audit:
            speed=pf_audit.get('recomputed',{}).get('development_speed_diagnostic',{})
            progress_rows.append(['感知权重4：BF16完整开发验证','32 / 32 新输出' if pf_verified else '等待完整来源绑定',
                f'画质三组通过；速度 {speed.get("windows_below_threshold","—")} / 32 窗口低于0.8秒' if pf_verified else '暂不展示未绑定数字'])
        if strong_plan or strong_result or strong_eval_progress:
            progress_rows.append(['更强图像监督配对评估',f'{strong_eval_progress.get("rows","—")} / 320 条主指标记录',esc(strong_evidence_status)])
            progress_rows.append(['更强图像监督条件消融',f'{strong_ablation_progress.get("rows","—")} / 384 条主指标记录',esc(strong_ablation_status)])
        for directory,step,result,progress,checked in later_evals:
            progress_rows.append([f'{step} 步开发评估',f'{progress.get("new_candidate_rows","—")} / {progress.get("expected_new_rows","—")} 条新生成记录','完整结果已写入' if result else '正在评估；基线复用已审核的原始结果'])
        body.append(self.table(['阶段','实际数量 / 步数','状态'],progress_rows))
        if main_plan:
            cfg=main_plan.get("config",{}); details=[f'损失：{cfg.get("loss_kind","未记录")}',f'LoRA rank：{cfg.get("lora_rank","未记录")}',f'训练窗口：{cfg.get("windows","未记录")}',f'计划更新：{cfg.get("updates","未记录")}']
            body.append('<p>'+esc('；'.join(details))+'。计划步数不等于已完成步数。</p>')
        body.append(self.links_row(('cache/progress.json','缓存进度'),('cache/index.json','完整缓存索引'),('matched-pilot/progress.json','试验进度'),('lora-original/progress.json','主训练进度'),('lora-original/experiment-plan.json','主训练方案'))+'</section>')

        if pc_result or test_release:
            body.append('<section><h2>当前固定方案：编译前向与独立测试</h2>')
            if pc_verified:
                stats=pc_audit['recomputed'];mode=pc_result['plan']['mode'];speed=stats['timing_seconds']['generation_seconds']
                body.append(self.metric_table(stats['summary'],['repeat_current','frozen_base','incumbent',mode],
                    {'repeat_current':'复制当前帧','frozen_base':'原始冻结生成器','incumbent':'既定已训练生成器',mode:'固定残差模型＋编译前向＋BF16解码'}))
                body.append('<p>开发集32窗的三组LPIPS/SSIM路线配对区间均通过；所有32窗生成0.8秒视频耗时低于0.8秒。总耗时P50 '+number(speed['p50'],3)+'秒、P95 '+number(speed['p95'],3)+'秒、最大 '+number(speed['max'],3)+'秒。编译有数值变化，以上画质已经从全部新输出独立复算。</p>')
                body.append('<p>耗时包含两次网络前向和流式视频解码，UVE、观测帧编码、静态先验编码及条件构造另计；这还不是完整传感器到画面的端到端实时性能。首次编译另行记录。开发集通过也不替代独立测试结论。</p>')
                body.append(self.preview(pc_directory,pc_result['plan']['preview_ids'],'编译方案固定开发预览'))
            else:body.append('<p>等待完整编译开发结果与独立审计绑定。</p>')
            if test_failure:
                body.append('<p>本次尝试停止于 '+esc(test_failure.get('stage'))+'：'+esc(test_failure.get('error'))+'。原记录完整保留，不放宽验收门槛。</p>')
                body.append('<p>这次失败发生在候选的开发集一致性门禁：测试集仅完成三条基线，候选尚未产生测试输出。随后只在开发集排查编译器归约配置的跨进程变化，保留相同候选权重、数据范围、质量与速度门槛；未依据测试表现调参。所有失败尝试单独保留。</p>')
            if test_progress:
                body.append('<p>独立测试当前工序：'+esc(test_progress.get('stage'))+'；已保存 '+esc(test_progress.get('rows','—'))+' / 256 条指标记录。三组基线全部完成后才安装候选LoRA；测试集共8条路线、8个录制日期，各8个窗口。</p>')
            body.append(self.links_row((pc_directory+'/results.json','完整32窗编译结果'),(pc_directory+'/audit.json','像素与速度审计'),
                ('sealed-final-recipe-deterministic.json','当前冻结权重与确定性编译配置'),('sealed-test-release-deterministic.json','当前固定测试范围'),
                (FINAL_DIRECTORY+'/progress.json','当前正式测试进度'),
                ('sealed-final-recipe.json','首轮冻结配方'),('sealed-test-release.json','首轮固定测试范围'),
                ('sealed-test-final/evaluation/progress.json','首轮尝试进度'),('sealed-test-final/evaluation/results.json','首轮尝试结果'),
                ('sealed-test-final/evaluation/audit.json','首轮测试复算'),('sealed-test-final/evaluation/failure.json','首轮尝试错误记录'),
                ('compiled-cache-cross-process-diagnosis.json','编译缓存数值差异证据'),
                ('deterministic-compiler-wrapper-code-validation.json','固定编译启动合同检查'),
                ('partition-parity-deterministic-a.launch.json','第一次固定编译启动记录'),
                ('partition-parity-deterministic-b.launch.json','第二次独立进程启动记录'))+'</section>')

        body.append('<section><h2>独立测试：最终证据验收</h2>')
        if final_complete:
            values=final_evidence['audit']['recomputed'];directory=final_evidence['directory']
            body.append('<p>64个窗口、8条完整路线、8个录制日期；每条路线8窗。只评未来第1–8帧，路线配对自助抽样10000次、种子17。日期与路线一一对应，不能当作两组独立重复实验。</p>')
            body.append(self.metric_table(values['summary'],[*FINAL_BASELINES,FINAL_CANDIDATE],
                {'repeat_current':'复制当前帧','frozen_base':'原始冻结生成器','incumbent':'既定已训练生成器',FINAL_CANDIDATE:'同一2304步候选＋固定编译运行时'}))
            comparisons=[]
            for baseline in FINAL_BASELINES:
                item=values['candidate_minus_baselines'][baseline]
                comparisons.append([esc(baseline),interval(item['lpips']['route_bootstrap_95pct']),
                    interval(item['ssim']['route_bootstrap_95pct']),
                    '通过' if values['quality_gate']['baseline_passed'][baseline] else '未通过'])
            body.append(self.table(['候选减基线','LPIPS差值95%区间（须全负）','SSIM差值95%区间（须全正）','双指标门槛'],comparisons))
            route_deltas=values['candidate_minus_baselines']['repeat_current']['lpips'].get('per_route',{})
            regressions=sum(value>0 for value in route_deltas.values())
            body.append('<p>路线配对置信区间通过，不表示每条路线或每一帧都改善。'+
                (f'相对复制当前帧，仍有 {regressions}/8 条路线的 LPIPS 变差；总体结论不能掩盖这些局部退步。'
                 if len(route_deltas)==8 else '逐路线差异保留在完整审计结果中。')+'</p>')
            times=values['timing_seconds']
            body.append(self.table(['当前64窗同步耗时','P50秒','P95秒','最大秒'],[
                [label,*[number(times[key][stat],4) for stat in ('p50','p95','max')]]
                for key,label in [('generation_seconds','两次网络前向＋完整流式解码'),
                    ('model_seconds','网络前向'),('decode_seconds','流式解码'),
                    ('first_four_future_ready_seconds','前4个未来帧就绪'),
                    ('second_four_future_interval_seconds','后4帧输出间隔')]]))
            body.append('<p>实际 '+str(values['speed_gate']['windows_below_threshold'])+'/64 窗口低于0.8秒。'+
                ('本次质量与采样解码速度均通过。' if overall_pass else '本次没有同时通过全部质量与速度门槛。')+
                '计时包含两次DiT前向、流式VAE缓存维护及有限性检查；不含UVE、观测种子及静态先验编码、条件构造、CPU转换、指标与I/O。首次编译和预热另列，不能据此声称完整传感器到画面的端到端实时或双分支量产性能。</p>')
            body.append('<p>本页已逐字节绑定256个预测、64个真值、16个开发一致性输出、2个预热输出及64份实际输入；像素指标来自独立CPU复算。候选与开发选型为同一检查点，测试未用于再次调参。此结论仅适用于视频分支的路线/日期保留集；部分日期曾用于更早的独立轨迹研究，不能泛化为整个双分支系统的独立验收。</p>')
            body.append(self.preview(directory,final_evidence['previews'],'独立测试八条路线的固定首窗；完整验收后展示'))
            body.append(self.links_row((directory+'/results.json','全部64窗结果'),(directory+'/audit.json','独立像素与门槛复算'),
                (directory+'/plan.json','实际冻结计划'),(directory+'/runtime.json','预热、编译及计时证据'),
                (directory+'.launch.json','最终编译启动信封')))
        else:
            body.append('<p>'+esc(final_evidence['reason'])+'。未展示测试指标或测试预览，整体状态继续为未达标。</p>')
        body.append(self.links_row(('final-results.json','最终结论与来源哈希'))+'</section>')

        body.append('<section><h2>配对噪声的适用范围</h2>')
        if noise_verified:
            body.append('<p>原合同明确包含确定性的“复制当前帧”基线。单独保存的解释规定：随机算法使用同一预先固定的逐窗口 Gaussian；确定性算法的 Gaussian 为不适用（N/A），不伪造噪声哈希。这不新增“每个候选必须随机”的门槛，也不表示确定性残差等价于 flow。</p>')
            body.append('<p>CPU 核验了 32 个开发窗口已保存的实际 Gaussian：8 个随机模式的 256 条记录均匹配同窗口噪声哈希。192 条随机记录的显式种子符合 sample_seed(id,17)；incumbent 与 lora500 的 64 条历史记录缺少显式种子字段，其种子归属依赖冻结计划、源码及匹配的实际噪声哈希。静态解码继承的种子元数据不表示它消费了 Gaussian。</p>')
            body.append('<p>没有在 CPU 重现 CUDA 随机流，也没有重新运行模型。解释文件中的 pending 原字段保留，单独核验文件记录完成事实。解释在残差开发结果之前固定；原三基线质量区间、速度要求和封存测试门禁均不变，既不授权测试，也不宣布达标。</p>')
        else:body.append('<p>噪声解释与实际核验尚未完成当前来源绑定；暂不展示核验数字。确定性与随机算法的比较仍以原合同及独立证据为准。</p>')
        body.append(self.links_row(('paired-noise-interpretation.json','单独冻结的合同解释'),('canonical-noise-verification.json','实际 Gaussian 与种子核验'),('optimization-contract.json','未修改的原验收合同'))+'</section>')

        integration=self.read('shared-encoder-integration-status.json')
        if integration and integration.get('current_miniworld_shared_driver_runtime_implemented') is False:
            body.append('<section><h2>双分支接口的实际状态</h2><p>当前正在优化 MiniWorld 未来视频分支，尚未实现同一次流式 UVE 编码同时驱动视频与驾驶头的实际入口。当前运动条件来自截止前 CAN 车速的匀速外推，还不是轨迹头输出。</p><p>已有道路轨迹头的图像分辨率、特征池化网格和历史采样间隔不同；仅改变张量形状不能证明其检查点兼容。后续需统一共享特征合同，训练与验证驾驶头入口，再测量双分支联动。</p>'+self.links_row(('shared-encoder-integration-status.json','源码核对与未完成接口'))+'</section>')

        body.append('<section><h2>数据集合与验收口径</h2><p>旧开发集与新开发集是不同集合；下方分开报告，数值不能直接合并或当作同一组前后变化。</p>')
        data_rows=[['旧开发集',str(old_count or '尚无记录'),str(old_routes or '尚无记录'),'历史试验诊断与参数筛选；已经反复查看'],
                   ['新训练集',str(train_count if train_count is not None else '—'),str(counts.get('train',{}).get('routes','—')),'用于本轮梯度更新'],
                   ['新开发集',str(dev_count if dev_count is not None else '—'),str(counts.get('dev',{}).get('routes','—')),'用于本轮选择检查点与配方；不是独立测试'],
                   ['独立测试集',str(test_count if test_count is not None else '—'),str(counts.get('test',{}).get('routes','—')),'已有明确最终记录' if final_complete else '按冻结配置验收中；不得用来调参' if test_cache_result.get('status')=='complete' else '封存；不得用来调参或展示失败案例']]
        body.append(self.table(['集合','窗口数','路线数','用途'],data_rows))
        body.append('<p>质量要求：对复制当前帧、冻结 MiniWorld、上一轮 UVE 模型三条基线，LPIPS 差值的配对 95% 置信区间全部低于 0，SSIM 差值区间全部高于 0。按完整路线配对，不能只看均值。</p>')
        threshold=contract.get('speed_gate',{}).get('synchronized_sampler_plus_streaming_decode_s_less_than')
        speed_statement='独立审计及当前证据已核验采样与解码速度门槛通过。' if final_complete and final_evidence['speed_passed'] else '当前没有完整最终速度验收通过的记录。'
        body.append(f'<p>速度要求：生成 {number(contract.get("speed_gate",{}).get("video_duration_s"),1)} 秒视频的同步采样与流式解码耗时低于 {number(threshold,1)} 秒；UVE、首帧编码和完整流水线耗时另外报告。{speed_statement}</p>')
        body.append(self.links_row(('optimization-contract.json','质量与速度门槛'),('data-audit.json','数据审核'),('data-reservation.json','封存日期计划'),('test-export-access-amendment.json','机械导出范围'))+'</section>')

        body.append(f'<section><h2>旧开发集：{old_count or "—"} 段 / {old_routes or "—"} 条路线</h2><p>所有指标均排除已观测的第 0 帧，只评未来第 1–8 帧。LPIPS 越低越好，SSIM 越高越好；它们不是准确率。</p><h3>匹配前缀训练与原方案对照</h3>')
        chosen=matched.get('selected_by_dev_lpips'); names=['repeat_current','frozen_base','incumbent']+([chosen] if chosen else [])
        body.append(self.metric_table(matched.get('summary'),names,{'repeat_current':'复制当前帧','frozen_base':'冻结 MiniWorld','incumbent':'上一轮运动 UVE 模型',chosen:'本轮匹配前缀候选：'+str(chosen)}))
        if matched:
            candidate=matched.get('selected',{}); incumbent=matched.get('summary',{}).get('incumbent',{}); repeat=matched.get('summary',{}).get('repeat_current',{})
            body.append(f'<p>试验实际完成 {pilot.get("completed",pilot_training.get("completed_step","—"))} 次更新。候选按旧开发 LPIPS 选择；相对上一轮，LPIPS 差 {number(candidate.get("lpips",0)-incumbent.get("lpips",0),6)}、SSIM 差 {number(candidate.get("ssim",0)-incumbent.get("ssim",0),6)}。这项试验未提供独立测试达标证据。</p>')
        body.append(self.links_row(('matched-pilot/training/report-0-1000.json','训练记录'),('matched-pilot/training-audit.json','训练审核'),('matched-pilot/dev-evaluation/results.json','完整候选指标'),('matched-pilot/dev-evaluation/audit.json','评估审核')))

        body.append('<h3>明确未通过的辅助诊断</h3>')
        diagnostic_rows=[]
        for label,result,gainkey in [('米制深度前向重投影',geometry,'translation_gain'),('过去 Farneback 光流',flow,'time_gain')]:
            summaries=result.get('summaries',[])
            if summaries:
                selected_gain=result.get('selected_'+gainkey); best=next((row for row in summaries if row.get(gainkey)==selected_gain),None)
                if best:
                    score=best['equal_route_mean']; diagnostic_rows.append([esc(label),esc(f'最佳增益 {selected_gain:g}'),number(score['lpips']),number(score['ssim']),'按 LPIPS 选中复制当前帧；未证明预测收益' if selected_gain==0 else '仅旧开发诊断，未提供整体验收'])
        if post:
            score=post.get('selected',{}).get('equal_route_mean',{}); diagnostic_rows.append(['当前帧凸混合 / 停驶门控',esc(post.get('selected_by_old_dev_lpips','—')),number(score.get('lpips')),number(score.get('ssim')),'没有组合通过旧开发集双指标置信区间门槛' if post.get('any_old_dev_gate_pass') is False else '存在开发集有利区间；仍须独立验收'])
        body.append(self.table(['诊断','预声明网格中的选择','LPIPS ↓','SSIM ↑','结论'],diagnostic_rows))
        body.append('<p>几何投影保留显式孔洞掩码；光流只用过去图像估计。它们是诊断基线，不能替代 Depth Pro 2 + MiniWorld 系统。停驶门控只依据截止前 CAN 车速 ≤ 0.1 m/s；停车时其他车辆仍可能运动。</p>')
        for label,result,path in [('几何全部增益',geometry,'geometry-diagnostic/metrics.json'),('光流全部增益',flow,'flow-diagnostic/metrics.json')]:
            summary={row['mode']:row['equal_route_mean'] for row in result.get('summaries',[])}
            if summary: body.append('<details><summary>'+esc(label)+'</summary>'+self.metric_table(summary)+self.links_row((path,'完整逐窗口指标'))+'</details>')
        if post:
            comparison=post.get('selected',{}).get('comparisons',{}).get('vs_repeat_current',{})
            body.append('<h3>最佳后处理相对复制当前帧：配对区间</h3>')
            body.append(self.table(['指标','候选减基线的均值','完整路线 bootstrap 95% CI','要求'],[[name,number(comparison.get(key,{}).get('route_equal_mean'),6),interval(comparison.get(key,{}).get('route_bootstrap_95pct')),requirement] for name,key,requirement in [('LPIPS','lpips','整个区间 < 0'),('SSIM','ssim','整个区间 > 0')]]))
            per_route=post.get('selected',{}).get('per_route',{})
            body.append('<details><summary>最佳后处理：逐路线指标</summary>'+self.table(['路线','LPIPS ↓','SSIM ↑'],[[esc(route),number(row.get('lpips')),number(row.get('ssim'))] for route,row in per_route.items()])+'</details>')
        body.append(self.links_row(('geometry-diagnostic/metrics.json','几何诊断'),('flow-diagnostic/metrics.json','光流诊断'),('postprocess-diagnostic/results.json','后处理与配对区间')))
        fixed_ids=self.first_per_route(matched)
        body.append(self.preview('matched-pilot/dev-evaluation',fixed_ids,'匹配前缀与基线预览'))
        body.append(self.preview('postprocess-diagnostic',fixed_ids,'凸混合固定窗口预览'))
        body.append(self.preview('geometry-diagnostic',fixed_ids,'几何孔洞与填充预览'))
        body.append(self.preview('flow-diagnostic',fixed_ids,'历史光流外推预览')+'</section>')

        codec_count=len(codec.get('plan',{}).get('samples',[]))
        body.append(f'<section><h2>编解码与采样诊断：{codec_count or "—"} 个固定旧开发窗口</h2><p>这四个窗口是每路线预先固定的首窗，与完整旧开发集 16 段的均值不同，不能横向拼接。真实未来经过 VAE 重建只检查编解码瓶颈，使用了标签，绝不是模型的未来预测结果。</p>')
        codec_names=['repeat_current','oracle_vae_reconstruction','repeat_through_vae','generated_s8_cfg1_scale0.01','generated_s32_cfg1_scale0.01','generated_s8_cfg2_scale0.01','same_latents_bf16_decode']
        codec_labels={'repeat_current':'复制当前帧（固定4窗）','oracle_vae_reconstruction':'真值 VAE 重建（标签诊断）','repeat_through_vae':'复制当前帧后经过 VAE','generated_s8_cfg1_scale0.01':'8 步采样 / CFG 1','generated_s32_cfg1_scale0.01':'32 步采样 / CFG 1','generated_s8_cfg2_scale0.01':'8 步采样 / CFG 2','same_latents_bf16_decode':'相同潜变量改用 BF16 解码'}
        body.append(self.metric_table(codec.get('summary'),codec_names,codec_labels))
        equivalence=codec.get('decode_equivalence',[])
        if equivalence:
            fp32=sum(row['fp32_decode_seconds'] for row in equivalence)/len(equivalence); bf16=sum(row['bf16_decode_seconds'] for row in equivalence)/len(equivalence)
            body.append(f'<p>这 {len(equivalence)} 个固定窗口的解码耗时均值：FP32 {number(fp32,3)} 秒，BF16 {number(bf16,3)} 秒；它只含解码，不能当作完整生成时延。完整与流式 FP32 解码的最大像素差为 {max(row["full_stream_rgb_max_abs"] for row in equivalence)}。</p>')
        body.append(self.links_row(('diagnostics-v2/results.json','编解码与采样完整记录'),('diagnostics/failure.json','前次调用错误与保留记录'))+self.preview('diagnostics-v2',self.first_per_route(codec),'编解码固定窗口预览')+'</section>')

        for directory,label in [('decoder-benchmark','解码器内存布局与 autocast'),('decoder-precision','解码器权重精度')]:
            result=self.read(directory+'/results.json') or {}
            if not result: continue
            body.append('<section><h2>'+esc(label)+'</h2><p>使用四个固定旧开发窗口的相同潜变量。这里只测解码，不能作为完整生成速度；精度变化须连同画质变化报告。</p>')
            rows=[]
            for name,score in result.get('summary',{}).items():
                score=score or {}; truth=score.get('vs_truth') or {}; reference=score.get('vs_fp32_reference') or {}
                rows.append([esc(name),number(score.get('decode_p50_s'),4),number(score.get('decode_p95_s'),4),number(truth.get('lpips')),number(truth.get('ssim')),number(reference.get('lpips'),7)])
            body.append(self.table(['配置','解码 P50 秒','解码 P95 秒','对真值 LPIPS ↓','对真值 SSIM ↑','相对 FP32 输出 LPIPS'],rows))
            body.append(self.links_row((directory+'/results.json','完整结果'),(directory+'/plan.json','参数与计时范围'))+'</section>')

        compiled=self.read('decoder-rms-compile/results.json') or {}
        compiled_audit=self.read('decoder-rms-compile/audit.json') or {}
        if compiled:
            verified=(compiled_audit.get('status')=='passed' and compiled_audit.get('source_sha256',{}).get('results.json')
                      ==self.inputs['decoder-rms-compile/results.json']['sha256'])
            body.append('<section><h2>解码候选优化：编译 RMS 归一化与 SiLU</h2>')
            if verified:
                summary=compiled_audit.get('summary_recomputed',{})
                rows=[]
                for arm,label in [('eager','原始 BF16 / channels-last'),('rms_silu_compile','仅编译 RMS → SiLU')]:
                    score=summary.get(arm,{})
                    rows.append([esc(label),number(score.get('decode_p50_s'),4),number(score.get('decode_p95_s'),4),number(score.get('vs_fp32_reference',{}).get('lpips'),7),esc(score.get('max_repeat_rgb_delta','—'))])
                body.append(self.table(['配置','解码 P50 秒','解码 P95 秒','相对 FP32 输出 LPIPS','三次重复最大像素差'],rows))
                runtime=compiled.get('runtime',{}).get('rms_silu_compile',{})
                body.append(f'<p>四个固定旧开发窗口，每配置每窗重复三次；实际捕获 {esc(compiled_audit.get("compiled_graphs_first_call","—"))} 个编译图，融合 {esc(compiled_audit.get("fused_pairs","—"))} 对模块。解码 P50 耗时降低 {number(100*compiled_audit.get("decoder_p50_reduction_fraction",0),2)}%，首次调用含编译为 {number(runtime.get("first_call_including_lazy_compile",{}).get("decode_seconds"),3)} 秒，单独记录。</p>')
                body.append(f'<p>两组新加载的 BF16 权重及原 FP32 潜变量归一化尺度一致，缓存调用顺序与形状一致；逐次检查未触发新编译。编译与未编译输出最大像素差为 {esc(compiled_audit.get("compiled_vs_eager_max_pixel_delta_uint8","—"))}/255。预裁剪有限值来自保存的 GPU 检查计数；CPU 审计复算了保存的图像指标。</p>')
                body.append('<p>可以保留为解码器优化候选。这里只测同步解码与有限值检查，未计入去噪、UVE、先验与种子编码、图像转换和传输；固定执行顺序也限制了小幅差异的解释。它尚未接入新开发集完整生成验证，不表示整条流水线达标。</p>')
            else:
                body.append('<p>已有编译基准结果，独立审计尚缺失或与当前结果哈希不符；暂不展示提速结论。</p>')
            body.append(self.links_row(('decoder-rms-compile/results.json','计时与画质原始记录'),('decoder-rms-compile/audit.json','独立 CPU 审计'),('decoder-rms-compile/plan.json','编译与计时范围'))+'</section>')

        condition_precision=self.read('condition-precision-olddev/results.json') or {}
        if condition_precision:
            body.append('<section><h2>相机条件精度诊断：四个固定旧开发窗口</h2><p>仅在构造射线条件时关闭 TF32，网络和解码精度保持一致。高频编码的数值差异并未带来预测画质改善；本诊断没有改变训练配置，也不代替完整开发或独立测试。</p>')
            rows=[]
            for name,arms in condition_precision.get('summary',{}).items():
                for precision,score in arms.items():
                    rows.append([esc(name),esc(precision),number(score.get('lpips'),7),number(score.get('ssim'),7)])
            body.append(self.table(['权重','条件计算精度','LPIPS ↓','SSIM ↑'],rows))
            body.append(self.links_row(('condition-precision-olddev/results.json','配对结果与条件哈希'),('condition-precision-olddev/conditions.json','实际条件与数值差异'))+'</section>')

        body.append(f'<section><h2>新开发集：{dev_count if dev_count is not None else "—"} 段，单独报告</h2><p>这一集合用于 lora-original 的本轮开发评估，与上方旧开发 16 段不同。即使改善，也不能替代封存测试。</p>')
        if main_eval:
            main_selected=main_eval.get('selected_by_dev_lpips'); ordered=['repeat_current','frozen_base','incumbent']+([main_selected] if main_selected else [])
            body.append(self.metric_table(main_eval.get('summary'),ordered,{'repeat_current':'复制当前帧（新开发）','frozen_base':'冻结 MiniWorld（新开发）','incumbent':'上一轮模型（新开发）'}))
            body.append('<p>开发集选择：'+esc(main_selected)+'。尚不能据此宣布整体质量或实时性达标。</p>')
            body.append(self.preview('lora-original/dev-evaluation',self.first_per_route(main_eval),'新开发集固定首窗预览'))
        else:
            body.append('<p class="empty">尚无完整新开发集评估结果。此处不复制旧开发集数字，也不把未完成记录当作最终均值。</p>')
        body.append(self.links_row(('lora-original/experiment-plan.json','主训练方案'),('lora-original/dev-evaluation/plan.json','新开发评估方案'),('lora-original/dev-evaluation/progress.json','新开发评估进度'),('lora-original/dev-evaluation/results.json','新开发完整结果'))+'</section>')
        for directory,step,result,progress,checked in later_evals:
            body.append(f'<section><h2>新开发集：{step} 步检查点</h2><p>同一组 32 段开发窗口；三项基线复用已核验的原始像素与指标。基线历史计时不可与本轮计时直接比较。</p>')
            body.append(self.metric_table(result.get('summary')))
            if result:
                body.append('<p>本轮按开发 LPIPS 选择：'+esc(result.get('selected_by_dev_lpips','未记录'))+'。独立测试验收仍另行进行。</p>')
                body.append(self.preview(directory,self.first_per_route(result),f'{step} 步固定首窗预览'))
            body.append(self.links_row((directory+'/results.json','完整指标'),(directory+'/progress.json','实际进度'),(directory+'/audit.json','独立复算'))+'</section>')
        warm=matching_cohort(self.read('lora-original/warm-start-500/results.json') or {},new_dev_ids,'静止先验开发对照')
        if warm:
            directory='lora-original/warm-start-500'
            body.append('<section><h2>新开发集：当前画面先验与低噪声起点</h2><p>只将当前观测帧重复九次编码为先验；未来帧仅用于评分。噪声时间改变不缩短实际预测的 0.8 秒。静止先验直接解码是诊断对照，不能算未来预测。</p>')
            body.append(self.metric_table(warm.get('summary')))
            encodings=warm.get('prior_encodings',[])
            if encodings:
                average=sum(row['prior_encode_seconds'] for row in encodings)/len(encodings)
                body.append(f'<p>新增先验编码平均每窗口 {number(average,4)} 秒；每种推理配方均须完整计入此成本，不能因评估时复用而摊薄。原始采样起点 t=1 的首窗输出已单独记录一致性检验。</p>')
            body.append(self.preview(directory,self.first_per_route(warm),'静止先验固定首窗预览'))
            body.append(self.links_row((directory+'/results.json','逐窗口指标与路线置信区间'),(directory+'/parity.json','t=1 原始采样一致性'),(directory+'/audit.json','独立审核'))+'</section>')
        bridge_plan=self.read('prior-bridge-study-plan.json')
        if bridge_plan:
            body.append('<section><h2>配套训练：普通低噪声与静止先验桥流</h2><p>固定相同父检查点、样本、随机种子和更新步数，对照普通低噪声训练与真正以当前画面先验为端点的训练。方案文件表示已准备的实验；完成量只读取下方实际进度。</p>')
            prior_progress=self.read('static-prior-train/progress.json') or {}
            if prior_progress:
                body.append('<p>训练先验缓存：'+esc(str(prior_progress.get('completed','—'))+' / '+str(prior_progress.get('total','—')))+' 个窗口，状态 '+esc(prior_progress.get('stage','未记录'))+'。每份先验只由当前观测帧生成。</p>')
            rows=[]
            for mode in ('low_t','bridge'):
                directory='prior-bridge-'+mode
                progress=self.read(directory+'/progress.json') or {}
                rows.append([esc(mode),str(progress.get('completed','尚无梯度更新记录')),esc(progress.get('stage','准备中')),self.link(directory+'/experiment-plan.json','训练配置')])
            body.append(self.table(['训练目标','已完成步数','状态','证据'],rows))
            body.append(self.links_row(('prior-bridge-study-plan.json','固定对照设计'))+'</section>')

        for directory,step,result,progress in bridge_evaluations:
            body.append(f'<section><h2>新开发集：桥接训练 {step} 步对照</h2><p>两组从同一个原始 500 步检查点同时继承 UVE 与 LoRA，分别重新建立优化器。相同 32 段、噪声、当前帧先验、8 步采样与 FP32 解码；历史对照原始输出复用已核验文件。</p>')
            body.append(self.metric_table(result.get('summary')))
            if result:
                paired=[]
                for mode,comparisons in result.get('paired_differences',{}).items():
                    for baseline in ('repeat_current','frozen_base','incumbent'):
                        comparison=comparisons.get(baseline,{})
                        lpips=comparison.get('lpips',{}); ssim=comparison.get('ssim',{})
                        paired.append([esc(mode),esc(baseline),number(lpips.get('route_equal_mean'),6),interval(lpips.get('route_bootstrap_95pct')),number(ssim.get('route_equal_mean'),6),interval(ssim.get('route_bootstrap_95pct'))])
                body.append(self.table(['分支','对照','LPIPS 差值 ↓','LPIPS 95% 区间','SSIM 差值 ↑','SSIM 95% 区间'],paired))
                body.append('<p>差值为分支减对照。LPIPS 区间须全部小于零，SSIM 区间须全部大于零；四条路线等权、配对重采样 10,000 次。此表仍只是开发结果。</p>')
                rows=[]
                for mode,timing in result.get('timing_seconds',{}).items():
                    generation=timing.get('generation_seconds',{}); full=timing.get('standalone_inference_seconds_including_prior_encode',{})
                    rows.append([esc(mode),number(generation.get('p50'),4),number(generation.get('p95'),4),number(full.get('p50'),4)])
                body.append(self.table(['分支','采样＋解码 P50 秒','采样＋解码 P95 秒','另计先验与条件后 P50 秒'],rows))
                body.append('<p>每个分支都完整计入新增先验编码成本；此处仍不含已有 UVE 和观测种子编码、RGB 转换与传输。开发集均值不能代替配对置信区间或独立测试验收。</p>')
                body.append(self.preview(directory,self.first_per_route(result),f'桥接 {step} 步固定首窗预览'))
                temporal=self.read(directory+'/temporal-diagnostics.json') or {}
                chart=directory+'/temporal-diagnostics.png'
                if temporal.get('schema')=='miniworld-prior-bridge-temporal-diagnostics-v1' and temporal.get('status')=='complete' and (self.run/chart).is_file():
                    self.read(directory+'/temporal-diagnostics.plot.json')
                    self.images.append(chart); self.links.add(chart)
                    body.append('<details><summary>逐帧误差、细节与画面变化诊断</summary><p>32 个窗口、4 条路线等权。RGB 变化衡量画面数值变化，不是物理位移；细节能量也不能单独判断预测正确。这些描述性均值没有更改验收门槛。</p><figure><img loading="lazy" src="'+quote(chart,safe='/')+'" alt="开发集逐帧 LPIPS、SSIM、高频能量与 RGB 变化曲线"></figure>'+self.links_row((directory+'/temporal-diagnostics.json','固定算法与完整路线表'))+'</details>')
            else:
                body.append('<p>目前实际记录 '+esc(progress.get('rows','—'))+' 条（包含历史对照）；完整结果尚未生成。</p>')
            body.append(self.links_row((directory+'/results.json','指标与路线置信区间'),(directory+'/progress.json','实际进度'),(directory+'/audit.json','独立复算'))+'</section>')

        auxiliary_declaration=self.read('image-auxiliary-control-declaration.json')
        if auxiliary_declaration:
            body.append('<section><h2>正在执行：图像细节监督</h2><p>从桥接 1024 步检查点继承同一权重、Adam 状态和随机状态，继续相同的样本与噪声序列。原桥接损失继续训练作为对照；新分支在潜变量损失之外增加当前四个未来帧的多尺度颜色和 LPIPS 感知损失。未来图像只作训练标签，推理结构不增加模型。</p>')
            body.append('<p>新分支实际状态：'+esc(auxiliary_progress.get('stage','尚无梯度更新记录'))+'；已完成全局步数 '+esc(auxiliary_progress.get('completed','—'))+'，起点为 1024。这里使用的感知训练骨干与 LPIPS 评价骨干相同；独立测试仍必须另行验收。</p>')
            preflight=self.read('image-auxiliary-gpu-preflight/results.json') or {}
            if preflight:
                rows=[]
                for row in preflight.get('rows',[]):
                    rows.append([esc(row.get('current_slot','—')),number(row.get('flow_parity_absolute_error'),8),number(row.get('forward_seconds'),3),number(row.get('backward_seconds'),3),number(row.get('peak_cuda_allocated_bytes',0)/2**30,2),esc(row.get('frozen_parameters_unchanged','未记录'))])
                body.append(self.table(['未来 latent 槽','原 flow 数值误差','前向秒','反向秒','峰值分配 GiB','冻结权重不变'],rows))
                body.append('<p>GPU 预检状态：'+esc(preflight.get('status','未记录'))+'。预检仅做两个可丢弃的更新；正式训练重新载入原 1024 步状态。梯度能正常传播不代表画质达标。</p>')
            body.append(self.links_row(('image-auxiliary-control-declaration.json','对照声明'),('image-auxiliary/experiment-plan.json','冻结训练配方'),('image-auxiliary/progress.json','实际训练进度'),('image-auxiliary-gpu-preflight/results.json','GPU 梯度与数值预检'),('image-auxiliary-code-validation/validation.json','CPU 验证'))+'</section>')
        if auxiliary_result or auxiliary_eval_progress:
            body.append('<section><h2>新开发集：图像监督 2048 步配对评估</h2><p>两组从同一个桥接 1024 步状态继续 1024 次更新；相同 32 段开发视频、8 步采样、CFG 1、当前帧先验与 FP32 解码。历史对照复用已审计原始输出。</p>')
            names=['repeat_current','frozen_base','incumbent','lora500_scale0.01','bridge2048_rho0.5','image_auxiliary2048_rho0.5']
            body.append(self.metric_table(auxiliary_result.get('summary'),names))
            comparisons=[]
            for mode,others in auxiliary_result.get('paired_differences',{}).items():
                baselines=['repeat_current','frozen_base','incumbent']
                if mode.startswith('image_auxiliary'): baselines.append('bridge2048_rho0.5')
                for baseline in baselines:
                    values=others.get(baseline,{})
                    lpips=values.get('lpips',{}); ssim=values.get('ssim',{})
                    comparisons.append([esc(mode),esc(baseline),number(lpips.get('route_equal_mean'),6),interval(lpips.get('route_bootstrap_95pct')),number(ssim.get('route_equal_mean'),6),interval(ssim.get('route_bootstrap_95pct'))])
            if comparisons:
                body.append(self.table(['分支','对照','LPIPS 差值 ↓','LPIPS 95% 区间','SSIM 差值 ↑','SSIM 95% 区间'],comparisons))
                body.append('<p>LPIPS 区间必须全部低于 0，SSIM 区间必须全部高于 0。训练使用了同一 LPIPS 骨干，须结合其他指标与固定预览判断；开发结果不能替代封存测试。</p>')
                body.append(self.preview(auxiliary_directory,self.first_per_route(auxiliary_result),'图像监督配对评估：固定首窗'))
            else:
                body.append('<p>评估已启动，等待完整结果。实际指标行数：'+esc(auxiliary_eval_progress.get('rows','—'))+'。</p>')
            body.append(self.links_row((auxiliary_directory+'/results.json','完整结果'),(auxiliary_directory+'/progress.json','评估进度'),(auxiliary_directory+'/audit.json','独立复算'),('image-auxiliary-evaluation-code-validation/validation.json','入口验证'))+'</section>')

        ablation_directory='image-auxiliary-ablations-2048'
        ablation=matching_cohort(self.read(ablation_directory+'/results.json') or {},new_dev_ids,'图像监督 2048 步条件消融')
        ablation_audit=self.read(ablation_directory+'/audit.json') or {}
        if ablation:
            verified=(ablation_audit.get('status')=='passed' and ablation_audit.get('source_sha256',{}).get('results')
                      ==self.inputs[ablation_directory+'/results.json']['sha256'])
            body.append('<section><h2>条件消融：模型是否使用正确的视觉与运动输入</h2><p>使用图像监督 2048 步检查点，在相同 32 段开发视频上新增三组干预；当前帧、独立种子、静态先验和噪声保持一致。正确输入的结果及历史基线沿用已审核原始文件。</p>')
            if verified:
                correct=ablation.get('plan',{}).get('candidate_mode')
                labels={'zero_uve':'去除 UVE（特征与有效位同时归零）','wrong_uve':'换成其他路线的 UVE','zero_motion':'相机运动尺度归零'}
                comparisons=ablation_audit.get('ablation_minus_correct_recomputed',{})
                rows=[]
                for arm,label in labels.items():
                    item=comparisons.get(str(correct)+'__'+arm,{})
                    lpips=item.get('lpips',{}); ssim=item.get('ssim',{}); psnr=item.get('psnr_db',{})
                    rows.append([esc(label),number(lpips.get('route_equal_mean'),6),interval(lpips.get('route_bootstrap_95pct')),number(ssim.get('route_equal_mean'),6),interval(ssim.get('route_bootstrap_95pct')),number(psnr.get('route_equal_mean'),4),interval(psnr.get('route_bootstrap_95pct'))])
                body.append(self.table(['干预','LPIPS 差值','LPIPS 95% 区间','SSIM 差值','SSIM 95% 区间','PSNR 差值 dB','PSNR 95% 区间'],rows))
                body.append('<p>差值均为「干预 − 正确输入」，按四条完整路线等权，10,000 次重采样、种子 17。错误路线 UVE 的 LPIPS 更高、SSIM 更低，两个区间均排除 0，支持正确视觉条件在这组开发样本上优于错误条件。去除 UVE 后 SSIM 下降的区间排除 0，但 LPIPS 区间跨 0，不能称正确 UVE 在所有指标上都更好。</p>')
                body.append('<p>取消运动条件后，PSNR 下降的区间排除 0；LPIPS 与 SSIM 的区间仍跨 0，其中 SSIM 上界接近 0。因此目前只能确认这组样本的 PSNR 差异，不能把均值趋势写成已确认的感知质量收益。</p>')
                body.append(f'<p>独立 CPU 审计复算了 {esc(ablation_audit.get("new_metric_rows_recomputed","—"))} 个新输出的未来帧指标，核对 {esc(ablation_audit.get("actual_input_files_verified","—"))} 份实际输入、跨路线 donor 的截止时间和最后一路特征，并验证其余输入未变。新测试集未使用；这些敏感性结果不证明模型学会了特定几何机制，也不表示当前 MiniWorld 已接入共享编码器的驾驶分支。</p>')
                gates=ablation_audit.get('development_quality_gate_recomputed',{})
                body.append(self.table(['方案','同时通过三条开发基线'],[[esc(name),'通过' if value.get('all_three_baselines_passed_on_dev') else '未通过'] for name,value in gates.items()]))
                body.append(self.preview(ablation_directory,self.first_per_route(ablation),'三组条件干预：固定首窗'))
            else:
                body.append('<p>已有消融结果，等待与当前结果哈希一致的独立审计；暂不据此给出条件收益结论。</p>')
            body.append(self.links_row((ablation_directory+'/results.json','完整指标与区间'),(ablation_directory+'/audit.json','独立指标与输入审计'),(ablation_directory+'/plan.json','固定 donor 和干预合同'))+'</section>')

        body.append('<section><h2>更强图像监督：2048 步配对开发结果</h2><p>从相同桥接 1024 步权重、Adam 和随机状态继续 1024 次更新；颜色权重 0.5、感知权重 1.0。强度由已看过的开发结果与梯度诊断选择，属于依赖已有数据的开发实验，不是预注册的独立确认。</p>')
        body.append('<p>'+esc(strong_evidence_status)+'。</p>')
        if strong_verified:
            names=['repeat_current','frozen_base','incumbent','bridge2048_rho0.5','image_strong2048_rho0.5']
            body.append(self.metric_table(strong_result.get('summary'),names))
            comparisons=[]
            for mode,others in strong_audit.get('paired_differences_recomputed',{}).items():
                references=['repeat_current','frozen_base','incumbent']+(['bridge2048_rho0.5'] if mode=='image_strong2048_rho0.5' else [])
                for baseline in references:
                    value=others.get(baseline,{})
                    lpips=value.get('lpips',{});ssim=value.get('ssim',{})
                    comparisons.append([esc(mode),esc(baseline),number(lpips.get('route_equal_mean'),6),interval(lpips.get('route_bootstrap_95pct')),number(ssim.get('route_equal_mean'),6),interval(ssim.get('route_bootstrap_95pct'))])
            body.append(self.table(['分支','对照','LPIPS 差值 ↓','LPIPS 95% 区间','SSIM 差值 ↑','SSIM 95% 区间'],comparisons))
            gates=strong_audit.get('quality_gate_passed',{})
            body.append(self.table(['分支','同时通过三条开发基线'],[[esc(name),'通过' if value is True else '未通过'] for name,value in gates.items()]))
            history=strong_audit.get('historical_weak_comparison_verified',{}).get('paired_differences',{})
            if history:
                body.append('<h3>更强监督减去先前弱监督：补充历史比较</h3>')
                body.append(self.table(['指标','路线等权差值','95% 区间'],[[esc(key),number(value.get('route_equal_mean'),6),interval(value.get('route_bootstrap_95pct'))] for key,value in history.items()]))
                body.append('<p>弱监督 32 条历史指标与输出经原审计绑定后复用，未在本轮重新评分。这些补充行不进入主 320 行矩阵，也不参与当前速度比较。</p>')
            body.append(f'<p>本轮独立复算 {esc(strong_audit.get("new_metric_rows_recomputed","—"))} 个新输出、未来第 1–8 帧，并核对 32 份实际输入。差值按四条完整路线等权，重采样 10,000 次、种子 17。训练与评估使用相同 LPIPS 骨干；开发门槛通过也不能替代独立测试或完整速度验收。</p>')
            body.append(self.preview(strong_directory,self.first_per_route(strong_result),'更强图像监督：固定首窗'))
        else:
            body.append('<p>等待完整配对评估及与其文件哈希一致的独立审计。尚无可在此展示的已核验 strong 指标；不使用训练损失代替预测质量。</p>')
        body.append(self.links_row((strong_directory+'/results.json','完整开发结果'),(strong_directory+'/audit.json','独立复算'),(strong_directory+'/progress.json','实际评估进度'),('image-strong/training-audit-1024-2048.json','训练与恢复审计'))+'</section>')

        if steps_result:
            body.append('<section><h2>固定强监督权重：1、2、4 步采样</h2><p>'+esc(steps_status)+'。</p>')
            if steps_verified:
                body.append('<p>只改变采样步数，保持当前帧、UVE、噪声和先验相同；原 8 步在四个固定首窗上重新生成，RGB 与 latent 均逐位一致。</p>')
                modes=['image_strong2048_rho0.5']+['image_strong2048_rho0.5__steps'+str(s) for s in (1,2,4)]
                body.append(self.metric_table(steps_audit.get('summary_recomputed'),modes))
                rows=[]
                for mode in modes:
                    gate=steps_audit.get('development_quality_gate_recomputed',{}).get(mode,{})
                    comparisons=gate.get('comparisons',{})
                    for baseline in ['repeat_current','frozen_base','incumbent']:
                        values=comparisons.get(baseline,{})
                        rows.append([esc(mode),esc(baseline),interval(values.get('lpips',{}).get('route_bootstrap_95pct')),
                            interval(values.get('ssim',{}).get('route_bootstrap_95pct')),
                            '通过' if gate.get('baseline_passed',{}).get(baseline) is True else '未通过'])
                body.append(self.table(['方案','对照','LPIPS 差值 95% 区间 ↓','SSIM 差值 95% 区间 ↑','两项同时满足'],rows))
                timing_rows=[]
                for mode,value in steps_result.get('timing_seconds',{}).items():
                    timing_rows.append([esc(mode),number(value.get('generation_seconds',{}).get('p50'),4),
                        number(value.get('generation_seconds',{}).get('p95'),4),
                        number(value.get('standalone_inference_seconds_including_prior_encode',{}).get('p50'),4)])
                body.append(self.table(['方案','采样加解码 P50 秒','采样加解码 P95 秒','再含先验与条件 P50 秒'],timing_rows))
                body.append('<p>原 FP32 解码器；每臂完整计入先验与条件构造成本，仍未计 UVE 和独立种子编码。8 步原主矩阵计时是历史数据；顺序固定，不能把细小计时差异归因于某个优化。此处是开发诊断，不能代替独立测试验收。</p>')
                body.append(self.preview(steps_directory,self.first_per_route(steps_result),'少步采样：固定首窗'))
            body.append(self.links_row((steps_directory+'/results.json','少步完整结果'),(steps_directory+'/audit.json','独立复算'),(steps_directory+'/parity.json','原 8 步一致性'))+'</section>')

        if residual_plan or residual_progress or residual_decision:
            body.append('<section><h2>确定性残差：训练与开发对照</h2>')
            if residual_bound:
                body.append('<p>已绑定选择依据的计划：使用 MiniWorld 网络、UVE 条件和当前帧先验，直接预测未来 latent 的残差，不添加高斯噪声。第二段在训练和推理中均使用自己生成的第一段。该目标是确定性预测，不能称为均值流或原 rectified flow 的等价实现。</p>')
                body.append('<p>计划从桥接 1024 步检查点及完整 Adam / RNG 状态开始，新增 1024 次更新；完整继承与训练完成情况以独立训练审计为准。目标为 latent 速度误差加 0.5 倍颜色损失和 1.0 倍 LPIPS，评估保持原有基线、独立划分和置信区间门槛。</p>')
            else:
                body.append('<p>残差实验的选择依据或训练计划尚未完成当前文件绑定，暂不将计划参数作为已核验事实。</p>')
            if residual_progress_valid:
                body.append(f'<p>实际进度：新增 {residual_progress["new_completed"]} / 1024；全局 {residual_progress["completed"]} / 2048；{esc(residual_progress.get("stage","尚无进度"))}。训练损失不代表开发集或独立测试已经达标。</p>')
            else: body.append('<p>等待与固定更新区间一致的正式训练进度；没有据此宣布训练或质量通过。</p>')
            if residual_training_verified:
                body.append(f'<p>完整训练已由独立 CPU 审计核验 {esc(residual_training_audit["checks"])} 项：父 B1024 的 UVE、LoRA、Adam 与四类 RNG 初始化完全一致，1024 次样本/任务顺序匹配对照；最终 118 份 Adam 状态、参数有限值和全局 RNG 一致性通过。检查点 SHA256：<code>{esc(residual_training_audit["checkpoint_sha256"])}</code>。这证明训练记录与状态完整，不是预测质量通过。</p>')
            elif residual_training_audit:body.append('<p>存在训练审计文件，但当前源文件或训练产物绑定未全通过；暂不称训练已经独立核验。</p>')
            body.append('<p>'+esc(residual_status)+'。主矩阵为 320 条历史记录加 32 条新预测，共 352 条；弱监督的补充 32 条不进入这组矩阵。</p>')
            if residual_verified:
                mode=residual_result['plan']['mode']
                body.append(self.metric_table(residual_audit.get('summary_recomputed'),
                    ['repeat_current','frozen_base','incumbent','bridge2048_rho0.5','image_strong2048_rho0.5',mode]))
                rows=[]
                for baseline,values in residual_audit.get('comparisons_recomputed',{}).items():
                    lpips=values.get('lpips',{});ssim=values.get('ssim',{})
                    rows.append([esc(baseline),number(lpips.get('route_equal_mean'),6),interval(lpips.get('route_bootstrap_95pct')),
                        number(ssim.get('route_equal_mean'),6),interval(ssim.get('route_bootstrap_95pct'))])
                body.append(self.table(['残差减去对照','LPIPS 差值 ↓','LPIPS 95% 区间','SSIM 差值 ↑','SSIM 95% 区间'],rows))
                gate=residual_audit.get('development_quality_gate_recomputed',{})
                body.append(self.table(['开发基线','LPIPS 与 SSIM 同时通过'],
                    [[esc(name),'通过' if value is True else '未通过'] for name,value in gate.get('baseline_passed',{}).items()]))
                body.append('<p>三条基线同时满足：'+('是' if gate.get('all_three_baselines_passed_on_dev') is True else '否')+'。差值按四条完整路线等权，10,000 次重采样、种子 17；沿用原门槛，训练与评估使用同一 LPIPS 骨干。</p>')
                labels={'generation_seconds':'两次网络前向加解码','model_seconds':'两次网络前向',
                    'decode_seconds':'两块解码 step 之和','condition_seconds':'条件构造','prior_encode_seconds':'当前帧先验编码',
                    'standalone_inference_seconds_including_prior_encode':'生成再含先验与条件',
                    'first_four_future_ready_seconds':'首四帧就绪','second_four_future_interval_seconds':'后四帧额外等待'}
                body.append(self.table(['本轮计时','P50 秒','P95 秒','最大秒'],
                    [[esc(labels.get(name,name)),number(value.get('p50'),4),number(value.get('p95'),4),number(value.get('max'),4)]
                     for name,value in residual_result.get('timing_seconds',{}).items()]))
                body.append('<p>独立审计复算 32×8 帧指标并验证实际输入、先验和训练证据。推理先完成两次网络前向，再用原 FP32 VAE 解码 2+1 个 latent；首四帧时间包含两次前向，生成总时包含 decoder.begin/end。每个输出完整计入当前先验与条件费用，仍不含 UVE 和独立首帧编码。历史 320 行的时间不是本轮同步速度对照。</p>')
                body.append('<p>这是新训练目标与自身生成前缀的开发对照，不含高斯噪声，不能宣称与 flow 配对噪声一致或等价。四路线结果不能替代封存测试或完整流水线验收。</p>')
                for sid in residual_result['plan']['preview_ids']:
                    self.artifact_digest(residual_directory+'/'+sid+'-contact.png')
                body.append(self.preview(residual_directory,residual_result['plan']['preview_ids'],'确定性残差：四条路线固定首窗'))
            else:body.append('<p>等待完整结果及当前文件绑定的独立审计；暂不展示残差指标、路线区间、时延或预览。</p>')
            body.append(self.links_row(('deterministic-residual-decision.json','选择依据与证据绑定'),('deterministic-residual/experiment-plan.json','冻结训练计划'),('deterministic-residual/progress.json','训练进度'),('deterministic-residual-preflight/results.json','两步 GPU 预检'),('deterministic-residual/training-audit-1024-2048.json','独立训练审计'),(residual_directory+'/results.json','开发结果'),(residual_directory+'/audit.json','独立结果审计'))+'</section>')

        body.append('<section><h2>少步与编译解码组合：四窗口诊断</h2>')
        if fast_failure_bound:
            body.append('<p>原尝试在默认编译重编译上限 8 处失败（FailOnRecompileLimitHit，退出码 1）；只完成原 FP32 臂的 4 / 12 条记录。第一轮融合预热未完成，因此这些记录不构成加速、稳定性或质量结论。完整 traceback 没有持久化，失败文件记录了实际执行观察与已有产物。</p>')
        elif fast_failure:body.append('<p>发现原尝试的失败记录，但来源绑定不完整；暂不展示其具体数量或原因。</p>')
        body.append('<p>'+esc(fast_status)+'。</p>')
        if fast_verified:
            summary=fast_audit.get('summary_recomputed',{});labels={'original_fp32':'原 FP32 解码','fused_bf16':'BF16 融合解码','merged_fused_bf16':'再合并 LoRA 注意力'}
            rows=[]
            for arm,value in summary.items():
                q=value.get('quality',{});runtime=fast_result.get('runtime',{}).get(arm,{})
                rows.append([esc(labels.get(arm,arm)),number(q.get('lpips')),number(q.get('ssim')),number(q.get('psnr_db'),3),
                    number(value.get('p50_generation_s'),4),number(value.get('p95_generation_s'),4),
                    number(runtime.get('first_configuration_call_including_setup_seconds'),4)])
            body.append(self.table(['1 步方案','LPIPS ↓','SSIM ↑','PSNR dB ↑','生成 P50 秒','生成 P95 秒','该配置首次含设置 秒'],rows))
            rows=[]
            for sid in fast_result['plan']['preview_ids']:
                for item in fast_audit.get('new_recomputed_rows',[]):
                    if item.get('sample_id')==sid:
                        rows.append([esc(sid),esc(labels.get(item.get('arm'),item.get('arm'))),number(item.get('lpips')),number(item.get('ssim')),number(item.get('psnr_db'),3)])
            body.append('<details><summary>四个预先固定的开发窗口：逐窗口质量诊断</summary>'+self.table(['窗口','方案','LPIPS ↓','SSIM ↑','PSNR dB ↑'],rows)+'</details>')
            body.append('<p>四窗原 8 步 RGB 与 latent 一致性通过，单独换解码器时 latent 完全不变。独立审计复算保存的 12 份输出、核对 46 条时账和编译图计数。每组实际执行三次；只保存第一次像素，重复一致和恢复检查依据冻结源码与运行记录，并非三套像素独立重放。</p>')
            body.append('<p>同步生成计时包含采样与流式解码 end；融合臂包含 clamp 前有限值 GPU 归约。排除 begin/reset、UVE、首帧及先验编码、条件构造、CPU 转换/传输。首次配置调用发生在原 8 步一致性检查之后，不是进程冷启动；编译/合并设置另计。固定臂顺序，不能把小差异视为确定优化收益。</p>')
            body.append('<p>仅四个开发预览窗口，没有全开发集路线质量门槛，也没有封存测试或完整流水线实时验收。这里的更快或更慢不改变“整体尚未达标”。</p>')
        else:body.append('<p>v2 使用与已完成解码编译实验相同的重编译上限 64 / 256，并禁止静默吞错。等待完整实测和独立审计，不展示未核验的质量或速度数字。</p>')
        body.append(self.links_row(('fast-warm-steps1/failure.json','保留的原失败证据'),('fast-warm-benchmark-v2-code-validation/validation.json','v2 CPU 合同与元数据预检'),(fast_directory+'/plan.json','v2 固定计划'),(fast_directory+'/results.json','v2 诊断结果'),(fast_directory+'/audit.json','独立 CPU 审计'))+'</section>')

        body.append('<section><h2>确定性残差：四窗口解码优化诊断</h2><p>'+esc(fr_status)+'。</p>')
        if fr_verified:
            labels={'original_fp32':'原 FP32 解码','fused_bf16':'BF16 融合解码','merged_fused_bf16':'再合并 LoRA 注意力'}
            rows=[]
            for arm,value in fr_audit.get('summary_recomputed',{}).items():
                q=value.get('quality',{});runtime=fr_result.get('runtime',{}).get(arm,{})
                rows.append([esc(labels.get(arm,arm)),number(q.get('lpips')),number(q.get('ssim')),number(q.get('psnr_db'),3),
                    number(value.get('p50_generation_s'),4),number(value.get('p95_generation_s'),4),
                    number(runtime.get('first_configuration_call_including_setup_seconds'),4)])
            body.append(self.table(['方案','LPIPS ↓','SSIM ↑','PSNR dB ↑','生成 P50 秒','生成 P95 秒','配置首次含设置 秒'],rows))
            body.append('<p>固定四条开发路线首窗，每方案运行三次。四窗原 FP32 先通过 RGB 与 latent 完全一致性；仅更换解码器时 latent 保持完全一致。独立审计复算 12×8 个未来帧指标并核对 46 条时账、实际输入和先验。单独合并注意力不保证 BF16 舍入等价，差异包含在已核验输出中。</p>')
            body.append('<p>两次网络前向完成后，执行 2+1 块流式解码。生成时间包含 begin/reset/end，融合臂另包含 clamp 前有限值 GPU 归约；排除 UVE、首帧与先验编码、条件构造、CPU 转换/传输、编译/合并设置。配置首次调用发生在四窗 FP32 检查之后，不是进程冷启动；顺序固定。</p>')
            body.append('<p>每个三次重复组仅保存第一份像素；重复一致与模型恢复依据冻结源码和运行记录，独立审计没有重播全部 GPU 状态。此处只有四个开发窗口，不是完整路线质量门槛或流水线实时验收；Gaussian 为 N/A，不虚构配对噪声。</p>')
        else:body.append('<p>等待完整 GPU 基准及绑定当前源、训练审计、16 份基准原始文件和 16 份参考产物的独立审计。当前不展示残差加速数字，也不从训练完成推断质量或速度达标。</p>')
        body.append(self.links_row((fast_residual_directory+'/plan.json','固定四窗计划'),(fast_residual_directory+'/results.json','基准结果'),(fast_residual_directory+'/audit.json','独立 CPU 核验'))+'</section>')

        overlap_dir='overlapped-residual-benchmark';ov=self.read(overlap_dir+'/results.json') or {}
        oa=self.read(overlap_dir+'/audit.json') or {};op=self.read(overlap_dir+'/plan.json') or {};osources=oa.get('source_sha256',{})
        overlap_verified=bool(residual_verified and ov.get('status')=='complete' and oa.get('status')=='passed'
            and oa.get('schema')=='miniworld-overlapped-residual-benchmark-audit-v1' and ov.get('plan')==op
            and oa.get('windows')==4 and oa.get('measured_outputs')==24 and oa.get('parity_passed') is True
            and oa.get('reference_audit_sha256')==self.inputs.get(residual_directory+'/audit.json',{}).get('sha256')
            and all(oa.get(k) is False for k in ('gpu_used','test_images_or_predictions_read','overall_passed','quality_gate_passed','whole_pipeline_speed_verified'))
            and self.bound_training_record('deterministic-residual',oa.get('training_audit_binding',{}))
            and self.bound_sources(op.get('code_sha256',{})))
        for name,digest in osources.items():
            target=(overlap_dir+'/'+name if name.endswith('.json') or name.endswith('.jsonl') else
                '../../scripts/'+name if name.endswith('.py') else
                {'manifest':'data/manifest.json','cache_index':'cache/index.json','audit_code':'../../scripts/audit_miniworld_overlapped_residual.py','audit_common':'../../scripts/audit_miniworld_lora_common.py'}.get(name))
            overlap_verified=bool(overlap_verified and target and self.artifact_digest(target)==digest)
        overlap_verified=bool(overlap_verified and len(osources)==18
            and self.bound_artifacts(overlap_dir,oa.get('raw_artifact_sha256'),36,{'raw','parity','warmup'})
            and self.bound_artifacts(residual_directory,oa.get('reference_artifact_sha256'),12,{'raw','inputs','priors'}))
        body.append('<section><h2>串行与并行解码：未采用的加速尝试</h2>')
        if overlap_verified:
            summary=oa['summary_recomputed']
            body.append(self.table(['执行方式','同步生成 P50 秒','P95 秒','最大秒'],[
                [esc(label),number(summary[arm]['p50_generation_s'],4),number(summary[arm]['p95_generation_s'],4),number(summary[arm]['max_generation_s'],4)]
                for arm,label in [('serial_bf16','串行 BF16'),('overlap_bf16','两个 CUDA stream 并行')]]))
            body.append('<p>四个固定开发窗口，每个三次交错配对。全部 24 份测量输出、8 份前置一致性输出和 4 份预热输出都已保存并独立重开检查。两种执行顺序的 RGB 与 latent 完全一致；并行版本在全部 12 对中更慢，因此不采用。BF16 与 FP32 画面仍有舍入差异。</p><p>采用同步墙钟时间，不能把互相重叠的 GPU 事件时长相加。计时包括网络与流式解码、begin/reset/end 和 GPU 有限值检查；排除条件编码、stream 创建、数据传输、编译及设置。四窗诊断不代表完整实时验收。</p>')
        else:body.append('<p>等待完整结果及当前原始输出的独立核验，暂不展示并行速度结论。</p>')
        body.append(self.links_row((overlap_dir+'/results.json','全部交错测量'),(overlap_dir+'/audit.json','独立数值核验'))+'</section>')

        body.append('<section><h2>相同训练预算：感知损失权重 1 与 4</h2>')
        if pp_verified:
            values=pp_audit['recomputed'];body.append(self.metric_table(values['summary']))
            rows=[]
            for mode,baselines in values['candidate_minus_comparisons'].items():
                for base,item in baselines.items():
                    rows.append([esc(mode),esc(base),interval(item['lpips']['route_bootstrap_95pct']),interval(item['ssim']['route_bootstrap_95pct'])])
            body.append(self.table(['候选','对照','LPIPS 差值 95% 区间','SSIM 差值 95% 区间'],rows))
            direct=values['perceptual4_minus_control']
            body.append('<p>权重 4 − 权重 1：LPIPS 区间 '+interval(direct['lpips']['route_bootstrap_95pct'])+'；SSIM 区间 '+interval(direct['ssim']['route_bootstrap_95pct'])+'。两组从同一个 2048 步检查点继承完整优化器及随机状态，按相同顺序各增加 256 次更新。</p>')
            body.append(self.table(['候选','同时通过三条开发基线'],[[esc(m),'通过' if v['all_three_baselines_passed_on_dev'] else '未通过'] for m,v in values['development_quality_gate'].items()]))
            body.append('<p>独立核验重新计算 64×8 个未来帧指标，并检查四个父模型输出逐位一致、实际因果输入和先验，以及两组训练记录。相对 2048 步父模型的差异包含额外训练；只有两组之间的比较隔离了感知损失权重。这里使用原 FP32 解码，测试集未参与，开发集通过也不等于最终达标。</p>')
            body.append(self.preview(pp_directory,self.first_per_route(pp_result),'感知权重对照'))
        else:body.append('<p>相同起点、样本顺序和 256 次更新，比较 LPIPS 权重 1 与 4。等待完整输出及独立核验，暂不展示部分窗口的质量均值。</p>')
        body.append(self.links_row((pp_directory+'/results.json','完整开发结果'),(pp_directory+'/audit.json','独立复算'),
            ('residual-perceptual-pilot-control/training-audit-2048-2304.json','权重 1 训练核验'),
            ('residual-perceptual-pilot-perceptual4/training-audit-2048-2304.json','权重 4 训练核验'),
            ('residual-perceptual-pilot-perceptual4/paired-training-audit.json','两组训练配对核验'))+'</section>')

        body.append('<section><h2>当前加速候选：完整32窗口画质通过，速度仍未达标</h2>')
        if pf_verified:
            values=pf_audit['recomputed'];mode=pf_result['plan']['mode'];quality=values['summary'][mode]
            original=values['summary']['residual2304_perceptual4'];timing=values['timing_seconds']['generation_seconds']
            speed=values['development_speed_diagnostic'];gate=values['development_quality_gate']
            body.append(self.table(['候选','LPIPS ↓','SSIM ↑','生成P50 / P95 / 最大（秒）','低于0.8秒'],[[
                'perceptual4 · 2304步 · BF16融合解码',number(quality['lpips'],6),number(quality['ssim'],6),
                ' / '.join(number(timing[k],5) for k in ('p50','p95','max')),f'{speed["windows_below_threshold"]} / {speed["fresh_windows"]}']]))
            labels={'repeat_current':'复制当前帧','frozen_base':'冻结MiniWorld','incumbent':'上一轮运动UVE模型','residual2304_perceptual4':'相同权重的原FP32输出'}
            comparisons=[]
            for baseline in ('repeat_current','frozen_base','incumbent','residual2304_perceptual4'):
                value=values['candidate_minus_comparisons'][baseline]
                comparisons.append([labels[baseline],interval(value['lpips']['route_bootstrap_95pct']),interval(value['ssim']['route_bootstrap_95pct']),
                    ('通过' if gate['baseline_passed'][baseline] else '未通过') if baseline in gate['baseline_passed'] else '精度差异对照'])
            body.append(self.table(['BF16候选 − 对照','LPIPS差值95%区间 ↓','SSIM差值95%区间 ↑','原开发画质门槛'],comparisons))
            diff=values['candidate_minus_comparisons']['residual2304_perceptual4']
            body.append('<p>原FP32输出的LPIPS为 '+number(original['lpips'],6)+'、SSIM为 '+number(original['ssim'],6)
                +'。BF16的LPIPS平均增加 '+number(diff['lpips']['route_equal_mean'],8)+'，存在轻微数值精度退化，并非画面无损；相对原三组基线的优势仍保留。32个新输出全部重新评分，latent与原FP32逐位相同。</p>')
            body.append('<p>只使用独立BF16、channels-last解码器和29组RMS/SiLU融合；没有合并LoRA，也没有启用RoPE缓存。四个固定首窗先通过原FP32像素与latent逐位检查，再保存两次预热，随后测量32个新输出。预热与首次编译单列；稳态未新增编译图。</p>')
            body.append('<p>这里的时间为同步的DiT生成＋流式解码，包含解码开始、结束和有限值检查。UVE、独立种子和静态先验编码、条件构造及CPU评分/I/O未计入，不能当完整端到端时延。原FP32对照的时间属于历史运行，不用于同期速度排名。速度仍有 '+str(speed['fresh_windows']-speed['windows_below_threshold'])+' / 32 个窗口未低于0.8秒，整体继续未达标。</p>')
            body.append('<p>独立CPU审计复算32×8帧，绑定三基线与原FP32候选的完整来源、198份原始输出/真值/预热/一致性文件及64份输入和先验。开发集经过反复选型，不构成独立测试通过；封存测试仍未使用。</p>')
        else:
            body.append('<p>等待完整开发结果、独立复算及父训练/原始文件绑定；暂不展示未核验的画质或速度数字。</p>')
        body.append(self.links_row((pf_directory+'/plan.json','固定配方与源码'),(pf_directory+'/results.json','完整32窗口结果'),
            (pf_directory+'/audit.json','独立复算及全部原始文件哈希'),(pf_directory+'/parity.json','四窗口FP32一致性'),
            (pf_directory+'/runtime.json','两次预热与编译记录'),(pp_directory+'/audit.json','原FP32候选完整审计链'))+'</section>')

        residual_diagnostics={}
        for kind,directory,section_title in [('ablations','deterministic-residual-ablations-2048','确定性残差：视觉与运动条件消融'),
                ('blend','deterministic-residual-blend-2048','确定性残差：保留当前帧细节的混合诊断')]:
            result,checked,verified=self.residual_diagnostic(directory,kind,residual_verified)
            residual_diagnostics[kind]=verified
            body.append('<section><h2>'+esc(section_title)+'</h2>')
            if verified:
                body.append(self.metric_table(checked['summary_recomputed']))
                if kind=='ablations':
                    rows=[]
                    for name,values in checked['ablation_minus_correct_recomputed'].items():
                        rows.append([esc(name.rsplit('__',1)[-1]),interval(values['lpips']['route_bootstrap_95pct']),
                            interval(values['ssim']['route_bootstrap_95pct'])])
                    body.append(self.table(['干预 − 正确输入','LPIPS 差值 95% 区间','SSIM 差值 95% 区间'],rows))
                    body.append('<p>去除视觉特征、换成其他路线视觉特征、去除运动条件，三种干预均使 LPIPS 和 SSIM 退化。独立审计复算 96×8 个未来帧，并核验 4 个正确输出逐位一致、32 个实际输入和先验。结果说明模型对条件敏感，不代表驾驶能力或双分支联动已实现；正确输入计时为历史记录。</p>')
                else:
                    body.append(self.table(['生成画面比例 α','同时胜过原三条开发基线'],[[esc(name),'通过' if value else '未通过']
                        for name,value in checked['development_gate_recomputed'].items()]))
                    body.append('<p>输出为 α×生成画面＋(1−α)×已观测当前帧，再按固定规则量化。三个比例 0.25 / 0.5 / 0.75 全部未过原三基线双指标门槛，不选择为达标方案。独立审计验证 96 份混合像素、64 个端点控制与实际当前帧，并重算全部未来帧指标。</p><p>这是看过开发结果后的后处理尝试，不是独立验证或新增训练；只测混合成本，不把它当完整生成速度。最终测试未使用。</p>')
            else:body.append('<p>等待完整结果及绑定当前源、父训练与原始产物的独立审计。</p>')
            body.append(self.links_row((directory+'/plan.json','计划与来源'),(directory+'/results.json','完整结果'),(directory+'/audit.json','独立核验'))+'</section>')

        body.append('<section><h2>更强图像监督：视觉与运动条件消融</h2><p>保持当前帧、种子、静止先验和噪声，分别去除 UVE、换入其他路线的 UVE、将运动尺度归零。历史 288 行为原有 256 行对照及正确 strong 的 32 行；新增 96 行，总计 384 行。弱监督补充 32 行不进入本消融矩阵。</p>')
        body.append('<p>'+esc(strong_ablation_status)+'。</p>')
        if strong_ablation_verified:
            correct=strong_ablation.get('plan',{}).get('candidate_mode');rows=[]
            for arm,label in [('zero_uve','UVE 特征及有效位归零'),('wrong_uve','其他路线 UVE'),('zero_motion','运动尺度归零')]:
                values=strong_ablation_audit.get('ablation_minus_correct_recomputed',{}).get(str(correct)+'__'+arm,{})
                lpips=values.get('lpips',{});ssim=values.get('ssim',{});psnr=values.get('psnr_db',{})
                rows.append([esc(label),number(lpips.get('route_equal_mean'),6),interval(lpips.get('route_bootstrap_95pct')),number(ssim.get('route_equal_mean'),6),interval(ssim.get('route_bootstrap_95pct')),number(psnr.get('route_equal_mean'),4),interval(psnr.get('route_bootstrap_95pct'))])
            body.append(self.table(['干预','LPIPS 差值','LPIPS 95% 区间','SSIM 差值','SSIM 95% 区间','PSNR 差值 dB','PSNR 95% 区间'],rows))
            body.append('<p>差值为「干预 − 正确输入」；区间跨 0 的指标不能确认改善或退化。独立审计核对三臂实际输入和跨路线 donor 的因果时间边界，并复算 96×8 个未来帧指标。结果只能说明对条件变化的敏感性，不能确定学到的机制或证明双分支已联动。</p>')
            gates=strong_ablation_audit.get('development_quality_gate_recomputed',{})
            body.append(self.table(['方案','同时通过三条开发基线'],[[esc(name),'通过' if value.get('all_three_baselines_passed_on_dev') is True else '未通过'] for name,value in gates.items()]))
            body.append('<p>正确输入及基线的计时是历史记录；新增每臂完整计入当前先验和条件构造成本，不能据此进行同步速度排名。独立测试仍未参与本消融。</p>')
            body.append(self.preview(strong_ablation_directory,self.first_per_route(strong_ablation),'更强图像监督条件消融：固定首窗'))
        else:
            body.append('<p>消融入口已准备；完整参考及其审计是运行前置，消融结果还需自身独立审计。当前文件尚未满足展示条件，暂不显示任何条件收益结论。</p>')
        body.append(self.links_row((strong_ablation_directory+'/results.json','完整消融结果'),(strong_ablation_directory+'/audit.json','独立指标与输入核验'),(strong_ablation_directory+'/progress.json','实际消融进度'),('image-strong-ablations-code-validation/validation.json','CPU 合同与等待状态'))+'</section>')

        alignment=self.read('image-training-inference-alignment.json') or {}
        if alignment:
            evidence=alignment.get('historical_weak_evidence',{})
            weak_result=self.read('image-auxiliary-evaluation-2048/results.json') or {}
            weak_audit=self.read('image-auxiliary-evaluation-2048/audit.json') or {}
            alignment_valid=(alignment.get('schema')=='miniworld-image-training-inference-alignment-analysis-v1'
                and alignment.get('status')=='read_only_analysis' and alignment.get('test_payloads_opened') is False
                and alignment.get('pixels_rescored') is False and evidence.get('audit_status')=='passed'
                and evidence.get('results_sha256')==self.inputs.get('image-auxiliary-evaluation-2048/results.json',{}).get('sha256')
                and evidence.get('audit_sha256')==self.inputs.get('image-auxiliary-evaluation-2048/audit.json',{}).get('sha256')
                and weak_audit.get('status')=='passed' and weak_audit.get('source_sha256',{}).get('results')==evidence.get('results_sha256'))
            body.append('<section><h2>首后四帧诊断：训练与推理是否对应</h2>')
            if alignment_valid:
                rows=[]
                labels={'repeat_current':'复制当前帧','bridge2048_rho0.5':'原桥接 2048 步','image_auxiliary2048_rho0.5':'弱图像监督 2048 步'}
                for mode,label in labels.items():
                    value=evidence.get('metrics',{}).get(mode,{})
                    rows.append([esc(label),number(value.get('first_four_mean'),6),number(value.get('last_four_mean'),6)])
                body.append(self.table(['历史方案','未来第 1–4 帧 LPIPS ↓','未来第 5–8 帧 LPIPS ↓'],rows))
                body.append('<p>读取已独立审计的弱监督开发结果，按保存的逐帧数值作算术汇总；没有重新评分像素，也没有运行模型。弱监督在首四帧和后四帧的 LPIPS 均值都高于复制当前帧。本表是描述性诊断，没有新增质量门槛或置信区间，也没有使用尚未完成的 strong 结果。</p>')
                body.append('<p>源码显示：训练监督真实桥流路径上的一次干净估计，第二块使用真实前缀；推理沿八步模型更新的轨迹生成，第二块使用生成前缀。这些分布存在差异，但表中误差不能证明由前缀造成。仅改变生成前缀直接影响第二块，不能单凭这项调整解释或解决第一块误差。</p>')
                body.append('<p>本诊断没有改变 strong 训练计划。文件中的候选改法与成本估算尚不是正式选择、性能测量或新的实验决定。</p>')
            else:
                body.append('<p>已发现诊断文件，但其历史结果与审计绑定不完整；暂不展示首后四帧数字。</p>')
            body.append(self.links_row(('image-training-inference-alignment.json','固定诊断与源码依据'),('image-auxiliary-evaluation-2048/audit.json','历史弱监督独立审计'))+'</section>')

        gradient=self.read('image-gradient-diagnostic/results.json') or {}
        gradient_plan=self.read('image-gradient-diagnostic/plan.json') or {}
        if gradient:
            valid=(gradient.get('status')=='passed' and gradient.get('training_only') is True and gradient.get('weight_updates')==0
                   and gradient.get('test_evaluated') is False and len(gradient.get('rows',[]))==8
                   and gradient.get('plan_sha256')==self.inputs.get('image-gradient-diagnostic/plan.json',{}).get('sha256'))
            body.append('<section><h2>固定训练窗口的梯度诊断</h2>')
            if valid:
                rows=[]
                for group,label in [('uve','UVE 适配器'),('lora','LoRA'),('all','全部可训练参数')]:
                    stats=[row['gradient_statistics'][group] for row in gradient['rows']]
                    ratios=[s['image_to_flow_ratio'] for s in stats]
                    cosines=[s['cosine']['flow__combined_image'] for s in stats]
                    residuals=[s['linearity_residuals']['total_minus_flow_and_image']['relative_l2'] for s in stats]
                    rows.append([label,number(median(ratios),5),interval([min(ratios),max(ratios)]),number(median(cosines),5),number(max(residuals),5)])
                body.append(self.table(['参数组','图像项 / flow 梯度 L2 中位数','比值范围','方向余弦中位数','最大相对线性残差'],rows))
                body.append('<p>只在桥接 1024 步固定权重和八个预先固定的训练窗口上诊断，没有优化器更新。当前图像权重为颜色 0.05、LPIPS 0.1；比值来自未裁剪梯度，<strong>不是 Adam 参数更新比</strong>，不能推出提高权重后的实际收益。BF16 运算与归约次序的线性残差如实保留。感知监督使用与评价相同的 LPIPS 骨干。</p>')
            else:
                body.append('<p>梯度记录缺少完整的固定训练窗口或来源绑定，暂不展示比值。</p>')
            body.append(self.links_row(('image-gradient-diagnostic/results.json','逐窗口梯度与数值记录'),('image-gradient-diagnostic/plan.json','固定样本与计算范围'))+'</section>')

        if decision:
            evidence_ok=True
            for name,checksum in decision.get('evidence',{}).items():
                if self.read(name) is None or self.inputs.get(name,{}).get('sha256')!=checksum: evidence_ok=False
            body.append('<section><h2>图像监督试验后的决策</h2>')
            if evidence_ok and decision.get('evidence') and decision.get('overall_passed') is False:
                delta=decision.get('auxiliary_vs_matched_control',{}).get('lpips',{})
                body.append(f'<p>相对同起点、同训练次数的原 flow 对照，图像监督的 LPIPS 差值为 {number(delta.get("route_equal_mean"),6)}，四路线 95% 区间为 {interval(delta.get("route_bootstrap_95pct"))}。这项改善仍未同时通过三个基线的开发门槛，封存测试未评估。</p>')
                next_run=decision.get('next_experiment',{})
                body.append(f'<p>下一项实验从同一桥接 1024 步权重及 Adam/RNG 状态开始，测试颜色权重 {number(next_run.get("rgb_weight"),2)}、感知权重 {number(next_run.get("perceptual_weight"),2)}，其余输入与推理配置保持既定对照。该选择来自已看过的开发结果和训练梯度诊断，不是预注册的独立确认。实际状态：{esc(strong_progress.get("stage","尚无启动记录"))}；{esc(strong_interval_text)}。本轮范围由冻结决策的更新区间确定；父配置保留的 4096 不是本次运行终点。</p>')
            else:
                body.append('<p>决策记录的来源绑定未全部通过，暂不展示后续试验结论。</p>')
            body.append(self.links_row(('image-supervision-decision-2048.json','决策与证据哈希'),('image-strong/experiment-plan.json','更强图像监督配方'),('image-strong/progress.json','实际进度'))+'</section>')

        blend_directory='bridge-blend-1024'
        blend=matching_cohort(self.read(blend_directory+'/results.json') or {},new_dev_ids,'桥接输出混合开发诊断')
        if blend:
            body.append('<section><h2>开发诊断：保留当前帧细节</h2><p>将桥接 1024 步输出与当前已观测帧按固定比例混合。α 为预测画面的占比；其余来自当前帧。这是看过桥接结果后的开发调参，是明确的输出后处理，没有改动训练权重。</p>')
            body.append(self.metric_table(blend.get('summary')))
            comparisons=[]
            for mode,others in blend.get('paired_differences',{}).items():
                for baseline in ('repeat_current','frozen_base','incumbent'):
                    values=others.get(baseline,{})
                    comparisons.append([esc(mode),esc(baseline),interval(values.get('lpips',{}).get('route_bootstrap_95pct')),interval(values.get('ssim',{}).get('route_bootstrap_95pct'))])
            body.append(self.table(['混合方案','对照','LPIPS 差值 95% 区间 ↓','SSIM 差值 95% 区间 ↑'],comparisons))
            body.append('<p>'+('存在通过三组开发对照的组合；仍需独立验收。' if blend.get('any_development_gate_pass') is True else '没有组合同时通过全部三组开发对照，整体仍未达标。')+' 多次开发选择后的区间不能当作独立确认。</p>')
            body.append(self.links_row((blend_directory+'/plan.json','网格声明'),(blend_directory+'/results.json','完整开发结果'))+'</section>')

        frequency_directory='bridge-frequency-blend-1024'
        frequency=matching_cohort(self.read(frequency_directory+'/results.json') or {},new_dev_ids,'桥接双频混合开发诊断')
        if frequency:
            visual=self.read(frequency_directory+'/visual-review.json') or {}
            modes=['bridge1024_low0.5_high0.25','bridge1024_low0.75_high0.25','bridge1024_low1_high0.25']
            labels={'repeat_current':'复制当前帧','frozen_base':'冻结 MiniWorld','incumbent':'上一轮运动 UVE',
                    'bridge1024_rho0.5':'桥接 1024 步原输出','bridge1024_alpha0.25':'单系数 α=0.25',
                    **{mode:f'低频预测占比 {alpha}，高频 0.25' for mode,alpha in zip(modes,('0.5','0.75','1.0'))}}
            body.append('<section><h2>开发诊断：双频混合仍未通过</h2><p>在看过单系数混合结果后，固定三组低频预测占比 0.5、0.75、1.0；高频始终保留 25% 预测细节和 75% 当前帧细节。低频使用空间高斯滤波 σ=2 像素、reflect 边界、truncate=4，不混合时间或颜色通道。输入与计算采用 FP32，最后取整并截断为 uint8。</p>')
            body.append(self.metric_table(frequency.get('summary'),['repeat_current','frozen_base','incumbent','bridge1024_rho0.5','bridge1024_alpha0.25',*modes],labels))
            gates=frequency.get('development_gate',{})
            if all(gates.get(mode) is False for mode in modes):
                body.append('<p><strong>三组全部未通过原开发门槛。</strong>相对单系数 α=0.25，三组 LPIPS 都变差；增加低频预测内容带来的 SSIM 改善没有同时满足 LPIPS 要求。低频 0.5 相对复制当前帧的 LPIPS 区间仍跨零，不能说已有稳定优势。</p>')
            comparisons=[]
            for mode in modes:
                others=frequency.get('paired_differences',{}).get(mode,{})
                for baseline in ('repeat_current','incumbent','bridge1024_alpha0.25'):
                    values=others.get(baseline,{})
                    lpips=values.get('lpips',{}); ssim=values.get('ssim',{})
                    comparisons.append([esc(labels[mode]),esc(labels[baseline]),number(lpips.get('route_equal_mean'),6),interval(lpips.get('route_bootstrap_95pct')),number(ssim.get('route_equal_mean'),6),interval(ssim.get('route_bootstrap_95pct'))])
            body.append('<details><summary>双频混合相对关键对照的路线配对区间</summary>'+self.table(['方案','对照','LPIPS 差值 ↓','LPIPS 95% 区间','SSIM 差值 ↑','SSIM 95% 区间'],comparisons)+'</details>')
            costs=[]
            for mode in modes:
                timings=[row['postprocess_seconds'] for row in frequency.get('rows',[]) if row.get('mode')==mode and isinstance(row.get('postprocess_seconds'),(int,float))]
                if timings: costs.append([esc(labels[mode]),number(median(timings)*1000,2)])
            if costs: body.append(self.table(['方案','CPU 后处理 P50 毫秒 / 9 帧'],costs))
            body.append('<p>每个方案都完整计入高斯分解和本身的混合成本；原模型采样与 VAE 解码仍需另外支付，没有因此获得整体速度通过记录。这是继续使用同一开发集的输出调参，不是训练权重改善，10,000 次、seed 17 的四路线区间也不是多次选择后的独立确认。</p>')
            if visual.get('results_sha256')==self.inputs[frequency_directory+'/results.json']['sha256']:
                body.append('<p>固定预览中，高架桥和树冠出现旧的锐利边缘叠在新的模糊结构上的双影，低频 0.75、1.0 时更明显。近静止交通与夜景在缩略图中较难判断，不能据此认定没有重影。该方法没有运动补偿，保留当前细节也会保留已经过时的边缘位置。</p>')
            figures=[]
            for sid in self.first_per_route(frequency):
                name=f'{frequency_directory}/contacts/{sid}.png'
                if not (self.run/name).is_file(): continue
                self.links.add(name); self.images.append(name)
                figures.append('<figure><a href="'+quote(name,safe='/')+'"><img loading="lazy" src="'+quote(name,safe='/')+'" alt="双频混合固定首窗 '+esc(sid)+'，未来第 4 和第 8 帧对照"></a><figcaption>'+esc(sid)+' · 固定首窗、全部三组系数；点击查看原图</figcaption></figure>')
            if figures: body.append('<details><summary>双频混合固定预览（'+str(len(figures))+' 条路线首窗）</summary>'+''.join(figures)+'</details>')
            body.append(self.links_row((frequency_directory+'/plan.json','固定三组声明'),(frequency_directory+'/results.json','原始结果与完整置信区间'),(frequency_directory+'/visual-review.json','固定预览重影观察'),(frequency_directory+'/cpu-validation.json','CPU 合同验证'))+'</section>')

        codec_residual_directory='static-codec-residual-2048'
        residual=matching_cohort(self.read(codec_residual_directory+'/results.json') or {},new_dev_ids,'静态编码残差后处理')
        residual_review=self.read(codec_residual_directory+'/source-and-contract-review.json') or {}
        if residual:
            residual_plan=self.read(codec_residual_directory+'/plan.json') or {}
            valid=(residual.get('status')=='complete' and residual.get('test_evaluated') is False
                and residual.get('overall_passed') is False and residual.get('additional_static_decode_latency_measured') is False
                and residual.get('plan')==residual_plan and residual_review.get('status')=='source_and_contract_checked'
                and residual_review.get('results_sha256')==self.inputs.get(codec_residual_directory+'/results.json',{}).get('sha256')
                and residual_review.get('plan_sha256')==self.inputs.get(codec_residual_directory+'/plan.json',{}).get('sha256')
                and residual_plan.get('results_sha256')==self.inputs.get('image-auxiliary-evaluation-2048/results.json',{}).get('sha256')
                and residual_plan.get('audit_sha256')==self.inputs.get('image-auxiliary-evaluation-2048/audit.json',{}).get('sha256'))
            body.append('<section><h2>未采用的后处理：补回当前画面的编码残差</h2>')
            if valid:
                rows=[]
                for mode,label in [('image_auxiliary2048_rho0.5','弱监督原始输出'),('aux2048_static_residual_beta0.5','残差系数 β=0.5'),('aux2048_static_residual_beta1','残差系数 β=1.0')]:
                    values=residual.get('summary',{}).get(mode,{})
                    rows.append([esc(label),number(values.get('lpips'),6),number(values.get('ssim'),6),number(values.get('psnr_db'),3)])
                body.append(self.table(['方案','LPIPS ↓','SSIM ↑','PSNR dB ↑'],rows))
                body.append('<p>计算「预测画面 + β ×（当前观测帧 − 当前帧静态 VAE 重建）」，随后裁剪和取整；未来标签仅作评分。两项系数在已看过弱监督结果后固定，属于继续使用同一开发集的输出后处理，不是网络训练收益。</p>')
                if residual.get('any_development_gate_pass') is False:
                    body.append('<p>两组均未通过原三基线开发门槛，保留为失败记录，不采用。</p>')
                body.append('<p>已核对源码公式、固定 32 个开发窗口和参考审计哈希，复核原始基线指标与路线均值算术；没有独立重算这两组新输出的像素指标。额外静态先验解码的耗时未测，保存的 CPU 数组运算耗时不包含这笔成本，必须另计入推理时间。</p>')
            else:
                body.append('<p>存在后处理结果，但固定来源及检查记录尚未完整绑定；暂不展示数字。</p>')
            body.append(self.links_row((codec_residual_directory+'/results.json','两系数完整结果'),(codec_residual_directory+'/source-and-contract-review.json','有界源码与来源核对；非像素审计'),(codec_residual_directory+'/plan.json','公式、固定来源及调参范围'))+'</section>')

        body.append('<section><h2>已核验的证据</h2>')
        audit_rows=[]
        for label,data,path in [('数据导出',audit,'data-audit.json'),('匹配前缀训练',pilot_audit,'matched-pilot/training-audit.json'),('匹配前缀评估',matched_audit,'matched-pilot/dev-evaluation/audit.json'),('几何诊断',geometry_audit,'geometry-diagnostic/audit.json'),('光流诊断',flow_audit,'flow-diagnostic/audit.json'),('后处理诊断',post_audit,'postprocess-diagnostic/audit.json')]:
            if data: audit_rows.append([esc(label),esc(data.get('status','未记录')),number(data.get('checks'),0),self.link(path,'审核记录')])
        for label,path in [('主训练 1000 步','lora-original/training-audit-0-1000.json'),('主训练 2000 步','lora-original/training-audit-0-2000.json'),('主训练 4000 步','lora-original/training-audit-0-4000.json'),('主开发评估','lora-original/dev-evaluation/audit.json')]+[(f'{step} 步开发评估',directory+'/audit.json') for directory,step,*_ in later_evals]:
            data=self.read(path)
            if data: audit_rows.append([esc(label),esc(data.get('status','未记录')),number(data.get('checks'),0),self.link(path,'审核记录')])
        for label,path in [('当前帧先验开发对照','lora-original/warm-start-500/audit.json'),('训练先验缓存','static-prior-train/audit.json')]+[(f'桥接对照 {step} 步',directory+'/audit.json') for directory,step,*_ in bridge_evaluations]:
            data=self.read(path)
            if data: audit_rows.append([esc(label),esc(data.get('status','未记录')),number(data.get('checks'),0),self.link(path,'审核记录')])
        for label,path in [('低噪声训练 1024 步','prior-bridge-low_t/training-audit-0-1024.json'),('桥接训练 1024 步','prior-bridge-bridge/training-audit-0-1024.json'),('桥接训练恢复至 2048 步','prior-bridge-bridge/training-audit-0-2048.json'),('两种目标配对训练','prior-bridge-paired-training-audit-1024.json')]:
            data=self.read(path)
            if data: audit_rows.append([esc(label),esc(data.get('status','未记录')),number(data.get('checks'),0),self.link(path,'审核记录')])
        if residual_training_audit:audit_rows.append(['确定性残差 1024→2048 训练','通过且绑定当前产物' if residual_training_verified else '尚未通过当前文件绑定',number(residual_training_audit.get('checks'),0),self.link('deterministic-residual/training-audit-1024-2048.json','审核记录')])
        for label,directory,data,verified in [('更强图像监督配对评估',strong_directory,strong_audit,strong_verified),('更强图像监督条件消融',strong_ablation_directory,strong_ablation_audit,strong_ablation_verified),('确定性残差开发评估',residual_directory,residual_audit,residual_verified),('四窗口组合加速诊断 v2',fast_directory,fast_audit,fast_verified),('残差四窗口解码优化',fast_residual_directory,fr_audit,fr_verified),('感知权重4：完整32窗口BF16',pf_directory,pf_audit,pf_verified)]:
            if data: audit_rows.append([esc(label),'通过且绑定当前结果' if verified else '尚未通过当前文件绑定',number(data.get('checks'),0),self.link(directory+'/audit.json','审核记录')])
        body.append(self.table(['检查对象','状态','核对项数','证据'],audit_rows))
        body.append('<p>检查通过表示数据、执行记录或数值复算一致，不表示预测质量通过。Depth Pro 2 权重保持冻结；这些结果属于单相机研究原型，不是特斯拉量产效果复现。</p>')
        body.append(self.links_row(('final-results.json','明确最终验收记录'),('report-inputs.json','本报告来源哈希'))+'</section>')
        if self.warnings: body.append('<section class="warning"><h2>读取提醒</h2><ul>'+''.join('<li>'+esc(warning)+'</li>' for warning in self.warnings)+'</ul></section>')
        body.append('<footer>生成命令：<code>python3 scripts/report_miniworld_optimize.py</code>。读取实际 JSON 后重建本文件；没有服务、定时器或后台刷新。已完成的旧实验报告保持原样。</footer>')
        css='''*{box-sizing:border-box}body{margin:0;background:#f3f5f8;color:#1b2534;font:16px/1.65 system-ui,-apple-system,"Noto Sans CJK SC",sans-serif}main{max-width:1180px;margin:auto;padding:30px 22px 60px}header,section{background:white;border:1px solid #dde3ec;border-radius:12px;padding:26px 30px;margin-bottom:20px}h1{font-size:32px;line-height:1.3;margin:10px 0 15px}h2{font-size:23px;margin:0 0 14px}h3{font-size:18px;margin:25px 0 10px}.eyebrow{color:#456586;font-weight:650;letter-spacing:.04em;font-size:14px}.lede{font-size:20px}.muted,figcaption,footer{color:#637183;font-size:14px}.status{display:inline-block;border-radius:7px;padding:5px 13px;font-weight:700}.pending{background:#fff0cf;color:#835b09}.pass{background:#dff4e8;color:#155e3d}.table-wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;margin:14px 0}th,td{padding:11px 12px;border-bottom:1px solid #e3e8f0;text-align:left;vertical-align:top}th{background:#f3f6fa;color:#43546a;font-weight:650;white-space:nowrap}td:first-child{font-weight:550;overflow-wrap:anywhere}a{color:#1463ad;text-decoration:none}a:hover{text-decoration:underline}.evidence{font-size:14px;color:#637183}.empty{padding:18px;background:#f5f7fa;border-left:4px solid #8194ad}details{border-top:1px solid #e3e8f0;padding:14px 0}summary{cursor:pointer;color:#325775;font-weight:600}figure{margin:20px 0}img{display:block;width:100%;height:auto;border:1px solid #e1e6ed;background:#fff}figcaption{margin-top:6px}code{background:#eef2f7;padding:2px 5px;overflow-wrap:anywhere}.warning{border-color:#e5c16a}@media(max-width:650px){main{padding:14px 10px}header,section{padding:19px 16px}h1{font-size:26px}.lede{font-size:18px}th,td{padding:9px 8px}h2{font-size:21px}}'''
        document='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+esc(title)+'</title><style>'+css+'</style></head><body><main>'+''.join(body)+'</main></body></html>'
        snapshot={"schema":"miniworld-optimize-report-snapshot-v1","generated_at":generated,"report_generator_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "inputs":self.inputs,"linked_files":sorted(self.links),"embedded_images":self.images,"read_warnings":self.warnings,
                  "overall_gate_passed":overall_pass,"independent_final_record_complete":final_complete,
                  "bound_result_display":{"deterministic_residual":residual_verified,"fast_warm_v2":fast_verified,
                      "deterministic_residual_training":residual_training_verified,"fast_residual":fr_verified,"canonical_noise":noise_verified,
                      "residual_diagnostics":residual_diagnostics,"overlapped_residual":overlap_verified,"perceptual_pilot":pp_verified,"perceptual4_fast":pf_verified,
                      "perceptual4_compiled":pc_verified,"sealed_test_final":final_complete},
                  "final_evidence_status":final_evidence['reason'],
                  "scope":"Static report; no model/image/tensor deserialization. Test result JSON and audited artifact hashes are read only after an explicit complete final record and independently passed audit bind them; fixed8 test previews are embedded only after complete verification."}
        return document,snapshot


def main():
    parser=argparse.ArgumentParser(__doc__); parser.add_argument('--run',type=Path,default=DEFAULT_RUN); args=parser.parse_args()
    report=Report(args.run.resolve()); document,snapshot=report.render()
    args.run.mkdir(parents=True,exist_ok=True)
    # Stable names are this report's own outputs only; historical reports and
    # experiment evidence are never rewritten.
    snapshot_path=args.run/'report-inputs.json'; temporary=snapshot_path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n'); os.replace(temporary,snapshot_path)
    output=args.run/'report.html'; temporary=output.with_suffix('.html.tmp'); temporary.write_text(document,encoding='utf-8'); os.replace(temporary,output)
    missing=[name for name in snapshot['linked_files'] if not (args.run/name).is_file()]
    if missing: raise RuntimeError('Generated broken links: '+str(missing))
    print(json.dumps({'report':str(output.resolve()),'inputs':len(snapshot['inputs']),'links':len(snapshot['linked_files']),'images':len(snapshot['embedded_images']),
                      'overall_gate_passed':snapshot['overall_gate_passed'],'warnings':snapshot['read_warnings']},ensure_ascii=False))


if __name__=='__main__': main()
