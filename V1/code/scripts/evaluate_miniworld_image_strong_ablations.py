"""Fixed newdev32 causal UVE/motion controls for the independently audited strong-image2048 model.

Correct outputs come from the completed paired2048 evaluation. Three new arms
keep recipient seed, static prior and Gaussian noise unchanged: zero UVE with
validity zero, a deterministic different-route donor's observed UVE, and zero
motion scale with correct UVE. Development differences do not prove a learned
mechanism and cannot authorize or pass the sealed independent-test gate.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

from miniworld_runtime import ROOT,VAE,setup,environment,sha256
from miniworld_lora import inject_attention_lora
from miniworld_experiment_condition import deterministic_donors,validate_donor,_causal_features
from miniworld_motion_condition import causal_current_speed
from miniworld_causal_warm_start import encode_observed_static_prior
from evaluate_miniworld_lora import atomic_npz
from evaluate_miniworld_lora_extension import copy_verified
from evaluate_miniworld_lora_ablations import (newdev_ids,require_dev,observed_input,build_condition,
    condition_hashes,noise_for,sample_provenance)
from evaluate_miniworld_lora_warm_start import current_rgb,prior_contract,initialization_hashes,generate_warm
from evaluate_miniworld_prior_bridge import (WARM_MODES,METRICS,PAIRED_HASHES,read_warm_reference,inside,
    verify_prior_exact,validate_paired_inputs)
from evaluate_miniworld_image_strong import (SOURCES as REFERENCE_SOURCES,
    validate_pair,summarize as summarize_reference)
from audit_miniworld_lora_common import Checks
from audit_miniworld_image_strong_evaluation import bind_training_audits
from evaluate_miniworld_motion import MotionEngine,contact
from evaluate_miniworld_expanded import score_prediction,tensor_digest
from prepare_miniworld_optimize_cache import inventory,load_sample
from summarize_miniworld_expanded import route_bootstrap
from train_miniworld_matched import atomic_json

CANDIDATES=("image_strong2048_rho0.5",)
REFERENCE_MAIN_MODES=(*WARM_MODES,"bridge2048_rho0.5",*CANDIDATES)
ARMS=("zero_uve","wrong_uve","zero_motion")
BASELINES=("repeat_current","incumbent","frozen_base")
IMMUTABLE_INPUTS=tuple(k for k in PAIRED_HASHES if k not in ("condition_sha256","pose_sha256","uve_sha256","validity_sha256"))
SOURCES=tuple(dict.fromkeys((*REFERENCE_SOURCES,
    "scripts/audit_miniworld_image_strong_evaluation.py","scripts/audit_miniworld_image_strong_training.py",
    "scripts/audit_miniworld_lora_common.py","scripts/audit_miniworld_prior_bridge_evaluation.py",
    "scripts/evaluate_miniworld_image_strong_ablations.py")))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--candidate-mode",choices=CANDIDATES,required=True)
    p.add_argument("--data-run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--metadata-only",action="store_true")
    return p


def verify_row_boundary(rows, supplemental, ids):
    """Main320 and historical weak32 remain separate; only main rows may be copied."""
    pairs={(r["sample_id"],r["mode"]) for r in rows}
    expected={(sid,mode) for sid in ids for mode in REFERENCE_MAIN_MODES}
    if len(ids)!=32 or len(rows)!=320 or len(pairs)!=320 or pairs!=expected:
        raise ValueError("Strong reference main matrix must contain exactly320 declared rows")
    if (len(supplemental)!=32 or sorted(r["sample_id"] for r in supplemental)!=ids
            or any(r["mode"]!="image_auxiliary2048_rho0.5" for r in supplemental)):
        raise ValueError("Strong reference supplemental weak32 is missing or mixed with main rows")
    return [r for r in rows if r["mode"] in (*WARM_MODES,*CANDIDATES)]


def verify_reference_audit(directory, plan, results, inv):
    """Require the completed independent strong audit, including its training bindings."""
    audit=json.loads((directory/"audit.json").read_text())
    if (audit["schema"],audit["status"],audit["rows"],audit["windows"],audit["historical_weak_rows"])!=(
            "miniworld-image-strong-development-audit-v1","passed",320,32,32):
        raise ValueError("Strong reference requires the completed independent evaluation audit")
    for key,name in (("plan","plan.json"),("results","results.json"),("rows","rows.jsonl"),
                     ("inputs","input-files.json"),("prior_encodings","prior-encodings.json")):
        if audit["source_sha256"][key]!=sha256(directory/name):raise ValueError("Audited strong artifact changed: "+name)
    for key,name in (("audit_code","audit_miniworld_image_strong_evaluation.py"),
                     ("audit_common","audit_miniworld_lora_common.py")):
        if audit["source_sha256"][key]!=sha256(Path(__file__).with_name(name)):
            raise ValueError("Strong reference audit source changed")
    if (audit["source_sha256"]["manifest"]!=inv["manifest_sha256"]
            or audit["source_sha256"]["cache_index"]!=inv["cache_index_sha256"]):
        raise ValueError("Strong reference audit data changed")
    if bind_training_audits(plan,Checks())!=audit["training_audit_bindings"]:
        raise ValueError("Strong reference training audit binding changed")
    weak=audit["historical_weak_comparison_verified"]
    if (weak["reference_binding"]!=plan["historical_weak_reference"] or weak["copied_weak_rows_exact"]!=32
            or weak["outside_frozen_baseline_matrix"] is not True
            or results["historical_weak_comparison"]["not_part_of_frozen_baseline_matrix"] is not True
            or results["historical_weak_comparison"]["historical_timing_not_compared"] is not True):
        raise ValueError("Supplemental history is not separately audit-bound")
    return audit


def reference_header(plan,results,rows,progress,inv,ids):
    if (plan["schema"],plan["cohort"],plan["reused_rows"],plan["new_rows"],plan["sampling_steps"],
            plan["cfg"],plan["vae_dtype"],plan["rho"],plan["scale"],plan["seed"])!=(
            "miniworld-image-strong-development-v1","newdev32",256,64,8,1.,"float32",.5,.01,17):
        raise ValueError("Reference cohort or warm sampling contract differs")
    if (results["plan"]!=plan or results["rows"]!=rows or progress!={"stage":"complete","rows":320,"reused_rows":256,"new_rows":64}
            or plan["manifest_sha256"]!=inv["manifest_sha256"] or plan["cache_index_sha256"]!=inv["cache_index_sha256"]
            or plan["metric_frames"]!=list(range(1,9)) or sorted(s["sample_id"] for s in plan["samples"])!=ids):
        raise ValueError("Reference incomplete or plan/results/rows/data disagree")
    verify_row_boundary(rows,results["historical_weak_rows"],ids)
    if set(plan["code_sha256"])!=set(REFERENCE_SOURCES):raise ValueError("Reference source inventory differs")
    for name,digest in plan["code_sha256"].items():
        if sha256(ROOT/name)!=digest:raise ValueError("Reference source changed: "+name)


def verify_reference_inputs(directory,sid,record,prior_record,correct):
    """Hash and numerically bind saved correct inputs without reconstructing on CPU."""
    if record["sample_id"]!=sid or prior_record["sample_id"]!=sid or correct["sample_id"]!=sid:
        raise ValueError("Reference input/prior sample identity differs")
    path=inside(directory,record["file"]);prior_path=inside(directory,prior_record["prior_file"])
    if sha256(path)!=record["sha256"] or sha256(prior_path)!=prior_record["prior_file_sha256"]:
        raise ValueError("Reference input/prior file changed")
    with np.load(path,allow_pickle=False) as data:
        values={k:torch.from_numpy(data[k].copy()) for k in ("condition","gaussian_noise","initial_latent","observed_rgb")}
    with np.load(prior_path,allow_pickle=False) as data:prior=torch.from_numpy(data["static_prior"].copy())
    hashes={**condition_hashes(values["condition"]),**initialization_hashes(values["initial_latent"],values["gaussian_noise"],prior,.5)}
    validate_paired_inputs(hashes,correct)
    if tensor_digest(values["observed_rgb"])!=prior_record["observed_rgb_sha256"]:raise ValueError("Saved observed RGB differs")
    return values,prior


def read_reference(directory,inv,ids,mode,allow_pending=False):
    if mode not in CANDIDATES:raise ValueError("Only the fixed image_strong2048 candidate is supported")
    directory=Path(directory).resolve();required=("plan.json","results.json","rows.jsonl","progress.json","input-files.json","prior-encodings.json","audit.json")
    if "manifest_path" in inv:
        data_run=Path(inv["manifest_path"]).resolve().parent.parent
        if directory!=data_run/"image-strong-evaluation-2048":raise ValueError("Require the fixed strong2048 reference directory")
    missing=[name for name in required if not (directory/name).is_file()]
    if missing:
        if allow_pending:return {"status":"pending_reference","ready_for_gpu":False,"missing":missing}
        raise FileNotFoundError("Completed paired reference is required before ablation generation")
    plan=json.loads((directory/"plan.json").read_text());results=json.loads((directory/"results.json").read_text())
    rows=[json.loads(x) for x in (directory/"rows.jsonl").read_text().splitlines() if x.strip()]
    progress=json.loads((directory/"progress.json").read_text());reference_header(plan,results,rows,progress,inv,ids)
    audit=verify_reference_audit(directory,plan,results,inv)
    expected_checkpoint=Path(inv["manifest_path"]).resolve().parent.parent/"image-strong/training/checkpoint-2048.pt"
    if Path(plan["candidates"]["image_strong"]["path"]).resolve()!=expected_checkpoint:
        raise ValueError("Wrong fixed strong2048 checkpoint path")
    warm=read_warm_reference(plan["warm_reference"]["directory"],inv,ids)
    if any(plan["warm_reference"][k]!=warm[k] for k in plan["warm_reference"]):raise ValueError("Audited warm source identity differs")
    if results["metric"]!=warm["metric"]:raise ValueError("Reference metric differs from audited warm source")
    runs={arm:Path(c["path"]).parent.parent for arm,c in plan["candidates"].items()}
    candidates,states,proof=validate_pair(runs["bridge"],runs["image_strong"],inv,warm)
    if candidates!=plan["candidates"] or proof!=plan["training_provenance"]:raise ValueError("Reference training/checkpoint provenance changed")
    recomputed=summarize_reference(rows,plan["samples"])
    if any(results[k]!=v for k,v in recomputed.items()):raise ValueError("Reference summary disagrees with rows")
    lookup={(r["sample_id"],r["mode"]):r for r in rows}
    for row in rows:
        path=inside(directory,row["raw_file"])
        if sha256(path)!=row["raw_sha256"] or audit["raw_artifact_sha256"][row["raw_file"]]!=row["raw_sha256"]:raise ValueError("Reference raw prediction changed")
        if row["mode"] in WARM_MODES:
            original=warm["lookup"][row["sample_id"],row["mode"]]
            if any(row[k]!=original[k] for k in (*METRICS,"raw_sha256")):raise ValueError("Historical baseline metrics/raw differ from audited warm source")
    inputs=results["input_files"];priors=results["prior_encodings"]
    if inputs!=json.loads((directory/"input-files.json").read_text()) or priors!=json.loads((directory/"prior-encodings.json").read_text()):
        raise ValueError("Reference input/prior indices disagree")
    input_map={r["sample_id"]:r for r in inputs};prior_map={r["sample_id"]:r for r in priors}
    if len(inputs)!=32 or len(priors)!=32 or set(input_map)!=set(ids) or set(prior_map)!=set(ids):raise ValueError("Reference input/prior coverage differs")
    selected=copy.deepcopy(verify_row_boundary(rows,results["historical_weak_rows"],ids))
    raw_files=[]
    for sid in ids:
        if (audit["input_artifact_sha256"][input_map[sid]["file"]]!=input_map[sid]["sha256"]
                or audit["prior_artifact_sha256"][prior_map[sid]["prior_file"]]!=prior_map[sid]["prior_file_sha256"]):
            raise ValueError("Reference actual input/prior is not audit-bound")
        verify_reference_inputs(directory,sid,input_map[sid],prior_map[sid],lookup[sid,mode])
        truth=next(r for r in warm["raw_files"] if r["file"]==f"raw/{sid}__truth.npz")
        if sha256(directory/truth["file"])!=truth["sha256"]:raise ValueError("Reference truth changed")
        raw_files.append(truth)
    raw_files.extend({"file":r["raw_file"],"sha256":r["raw_sha256"]} for r in selected)
    arm="image_strong"
    identity={"directory":str(directory),**{name.replace(".","_")+"_sha256":sha256(directory/name) for name in required}}
    for row in selected:row.update(measurement_origin="copied_from_completed_paired_reference",generation_timing_is_current_run=False,reference_provenance=identity)
    return {"status":"passed","ready_for_gpu":True,"directory":str(directory),"identity":identity,"plan":plan,"rows":selected,
        "lookup":lookup,"inputs":input_map,"priors":prior_map,"warm":warm,"candidate":candidates[arm],"state":states[arm],
        "raw_files":raw_files,"metric":results["metric"]}


def build_ablation_conditions(sample,donor,device="cuda"):
    source=observed_input(sample);other=observed_input(donor);validate_donor(source,other)
    _causal_features(source);_causal_features(other)
    conditions={};metadata={};seconds={}
    sync=torch.cuda.synchronize if torch.device(device).type=="cuda" else lambda:None
    for mode,old_mode,scale,selected in (("correct","correct",.01,None),("zero_uve","zero_uve",.01,None),
            ("wrong_uve","wrong_uve",.01,other),("zero_motion","correct",0.,None)):
        sync();began=time.perf_counter();conditions[mode],metadata[mode]=build_condition(source,old_mode,scale,selected,device=device)
        sync();seconds[mode]=time.perf_counter()-began
    check_condition_controls(conditions)
    speed=causal_current_speed(source)
    if any(metadata[m][k]!=speed[k] for m in metadata for k in speed):raise ValueError("Ablation changed recipient observed speed")
    return conditions,metadata,seconds


def check_condition_controls(conditions):
    if set(conditions)!={"correct",*ARMS}:raise ValueError("Incomplete bridge ablation conditions")
    c,z,w,m=(conditions[k] for k in ("correct","zero_uve","wrong_uve","zero_motion"))
    if c.ndim!=5 or tuple(c.shape[:3])!=(1,3,1105) or any(v.shape!=c.shape or not torch.isfinite(v).all() for v in conditions.values()):
        raise ValueError("Invalid ablation condition shapes/values")
    if not torch.equal(c[:,:,:720],z[:,:,:720]) or not torch.equal(c[:,:,:720],w[:,:,:720]):raise ValueError("UVE ablation changed recipient pose")
    if torch.count_nonzero(z[:,:,720:]) or not torch.all(c[:,:,1104:]==1) or not torch.equal(c[:,:,1104:],w[:,:,1104:]):
        raise ValueError("Zero UVE must set feature+validity zero; wrong UVE retains validity")
    if not torch.equal(c[:,:,720:],m[:,:,720:]):raise ValueError("Zero-motion arm changed UVE or validity")
    return {"wrong_uve_feature_max_abs_difference":float((c[:,:,720:1104]-w[:,:,720:1104]).abs().max()),
        "zero_motion_pose_max_abs_difference":float((c[:,:,:720]-m[:,:,:720]).abs().max()),
        "other_controlled_channels_exact":True}


def validate_ablation_hashes(row,correct,arm):
    if arm not in ARMS:raise ValueError("Unknown bridge ablation")
    if any(row.get(k) is None or row[k]!=correct[k] for k in (*IMMUTABLE_INPUTS,"noise_seed")):
        raise ValueError("Ablation changed recipient seed, prior or paired noise")
    keys=("pose_sha256",) if arm in ("zero_uve","wrong_uve") else ("uve_sha256","validity_sha256")
    if any(row[k]!=correct[k] for k in keys):raise ValueError("Ablation changed uncontrolled condition channels")


def summarize(rows,samples,correct_mode):
    if correct_mode not in CANDIDATES:raise ValueError("Unknown correct bridge candidate")
    routes=sorted({s["route"] for s in samples})
    if len(samples)!=32 or len(routes)!=4 or any(sum(s["route"]==r for s in samples)!=8 for r in routes):
        raise ValueError("Require fixed 32 development windows on four routes")
    new_modes=tuple(correct_mode+"__"+a for a in ARMS);modes=(*WARM_MODES,correct_mode,*new_modes)
    lookup={(r["sample_id"],r["mode"]):r for r in rows}
    if len(rows)!=len(lookup) or set(lookup)!={(s["sample_id"],m) for s in samples for m in modes}:raise ValueError("Incomplete/duplicate ablation rows")
    identity={s["sample_id"]:s for s in samples}
    for row in rows:
        require_dev(row)
        if any(row[k]!=identity[row["sample_id"]][k] for k in ("route","recording_day")) or row["evaluated_frame_indices"]!=list(range(1,9)) or any(not np.isfinite(row[k]) for k in METRICS):raise ValueError("Ablation metric/cohort contract differs")
        if row["mode"] in new_modes:
            if row["mode"]!=correct_mode+"__"+row["ablation"]:raise ValueError("Ablation arm label differs")
            validate_ablation_hashes(row,lookup[row["sample_id"],correct_mode],row["ablation"])
            if (row["sampling_steps"],row["cfg"],row["vae_dtype"],row["start_noise_time"])!=(8,1.,"float32",.5):raise ValueError("Warm sampler contract differs")
            costs=[row[k] for k in ("generation_seconds","prior_encode_seconds","condition_seconds")]
            if any(not np.isfinite(v) or v<0 for v in costs) or abs(sum(costs)-row["standalone_inference_seconds_including_prior_encode"])>1e-9:raise ValueError("Each arm must include full measured prior/condition cost")
    per_route={m:{r:{k:float(np.mean([x[k] for x in rows if x["mode"]==m and x["route"]==r])) for k in METRICS} for r in routes} for m in modes}
    def compare(a,b):
        return {k:{**route_bootstrap([per_route[a][r][k]-per_route[b][r][k] for r in routes],samples=10000,seed=17),
            "per_route":{r:per_route[a][r][k]-per_route[b][r][k] for r in routes}} for k in METRICS}
    paired={m:compare(m,correct_mode) for m in new_modes}
    gate={}
    for mode in (correct_mode,*new_modes):
        comparisons={b:compare(mode,b) for b in BASELINES}
        passes={b:comparisons[b]["lpips"]["route_bootstrap_95pct"][1]<0 and comparisons[b]["ssim"]["route_bootstrap_95pct"][0]>0 for b in BASELINES}
        gate[mode]={"comparisons":comparisons,"baseline_passed":passes,"all_three_baselines_passed_on_dev":all(passes.values())}
    timing={m:{k:{"p50":float(np.median([r[k] for r in rows if r["mode"]==m])),"p95":float(np.percentile([r[k] for r in rows if r["mode"]==m],95)),"max":float(max(r[k] for r in rows if r["mode"]==m))}
        for k in ("generation_seconds","prior_encode_seconds","condition_seconds","standalone_inference_seconds_including_prior_encode")} for m in new_modes}
    return {"summary":{m:{k:float(np.mean([per_route[m][r][k] for r in routes])) for k in METRICS} for m in modes},
        "per_route":per_route,"ablation_minus_correct":paired,"development_quality_gate":gate,"timing_seconds":timing,
        "bootstrap_draws":10000,"bootstrap_seed":17,"overall_passed":False,"test_evaluated":False,
        "limitations":"Only four development routes; ablation changes can reveal sensitivity but do not establish a learned mechanism or causality. Correct and baseline timing is historical; arm order is fixed. Full measured prior+condition cost is charged per new arm, excluding existing UVE/seed encode, conversion/transfer, metrics and I/O."}


@torch.inference_mode()
def main():
    args=parser().parse_args();inv=inventory(args.data_run,partitions={"dev"})
    ids=newdev_ids(inv,json.loads(Path(inv["manifest_path"]).read_text()))
    reference=read_reference(args.reference,inv,ids,args.candidate_mode,allow_pending=args.metadata_only)
    metadata_samples=[{**inv["data_rows"][sid],"partition":"dev"} for sid in ids]
    donors=deterministic_donors(metadata_samples,seed=17)
    if args.metadata_only:
        print(json.dumps({"status":reference["status"],"ready_for_gpu":reference["ready_for_gpu"],"missing":reference.get("missing",[]),
            "windows":len(ids),"candidate_mode":args.candidate_mode,"donors":donors,"cuda_initialized":torch.cuda.is_initialized()}),flush=True);return
    if args.out.exists() and any(args.out.iterdir()):raise FileExistsError("Use a fresh ablation output directory")
    samples=[load_sample(args.data_run,inv,sid) for sid in ids];by_id={s["sample_id"]:s for s in samples}
    provenance=[sample_provenance(s,inv) for s in samples]
    if provenance!=reference["plan"]["samples"]:raise ValueError("Recipient/source provenance differs from correct reference")
    previews=reference["plan"]["preview_ids"]
    plan={"schema":"miniworld-image-strong-ablations-v1","created_utc":datetime.now(timezone.utc).isoformat(),
        "command":shlex.join([sys.executable,*sys.argv]),"cohort":"newdev32","samples":provenance,"donors":donors,
        "reference":reference["identity"],"candidate_mode":args.candidate_mode,"candidate":reference["candidate"],
        "manifest_sha256":inv["manifest_sha256"],"cache_index_sha256":inv["cache_index_sha256"],"reused_rows":288,"new_rows":96,
        "arms":ARMS,"sampling_steps":8,"cfg":1.,"rho":.5,"vae_dtype":"float32","metric_frames":list(range(1,9)),
        "preview_ids":previews,"seed":17,"bootstrap_draws":10000,"bootstrap_seed":17,
        "donor_policy":"Deterministic seed17 identity-only different-route same-dev mapping; only donor history up to its own cutoff, never future labels. This is deliberate cross-route input corruption, not an observation of the recipient.",
        "controls":"Recipient speed/seed/current RGB/static prior/Gaussian noise unchanged; zero_motion changes query scale only",
        "timing":"New FP32 current prior encoded once per recipient and verified bitwise; full prior+own condition costs charged per arm. Correct288 rows have historical timing.",
        "reference_main_rows":320,"reference_supplemental_weak_rows":32,"historical_weak_rows_copied":0,
        "reference_supplemental_policy":"Weak32 is separately audited historical comparison, excluded from all copied rows and this ablation matrix",
        "reference_artifact_hashes":reference["raw_files"],"code_sha256":{n:sha256(ROOT/n) for n in SOURCES}}
    args.out.mkdir(parents=True,exist_ok=True);atomic_json(args.out/"plan.json",plan)
    for item in reference["raw_files"]:copy_verified(inside(reference["directory"],item["file"]),args.out/item["file"],item["sha256"])
    for sample in samples:
        with np.load(args.out/"raw"/f"{sample['sample_id']}__truth.npz",allow_pickle=False) as v:
            if not np.array_equal(v["truth"],sample["rgb"].numpy()):raise ValueError("Copied truth differs")
    setup();engine=MotionEngine(inv);engine.vae.dtype=torch.float32
    if engine.metric_identity!=reference["metric"] or sha256(VAE)!=inv["cache_index"]["identity"]["vae_sha256"]:raise ValueError("Frozen VAE or metric identity differs")
    cfg=reference["candidate"]["lora_configuration"];lora=inject_attention_lora(engine.model,rank=cfg["rank"],alpha=cfg["alpha"])
    if lora.configuration()!=cfg:raise ValueError("LoRA configuration differs from selected reference")
    lora.load_state_dict(reference["state"]["lora"],strict=True);engine.states["motion"]=reference["state"]["adapter"]
    engine.active=None;engine.activate("motion");engine.model.eval()
    rows=reference["rows"];input_files=[];prior_records=[]
    with (args.out/"rows.jsonl").open("x") as log:
        for row in rows:log.write(json.dumps(row)+"\n")
        log.flush()
        for sample in samples:
            sid=sample["sample_id"];source=observed_input(sample);donor=by_id[donors[sid]]
            correct=reference["lookup"][sid,args.candidate_mode]
            saved,saved_prior=verify_reference_inputs(reference["directory"],sid,reference["inputs"][sid],reference["priors"][sid],correct)
            conditions,condition_meta,condition_times=build_ablation_conditions(sample,donor)
            if not torch.equal(conditions["correct"].cpu(),saved["condition"]):raise ValueError("Reconstructed correct CUDA condition differs from actual reference input")
            noise,noise_seed=noise_for(source);seed=source["initial_latent"].to("cuda");frame=current_rgb(sample)
            if any(not torch.equal(a.cpu(),b) for a,b in ((noise,saved["gaussian_noise"]),(seed,saved["initial_latent"]),(frame,saved["observed_rgb"]))):raise ValueError("Recipient seed/noise/current observation differs")
            torch.cuda.synchronize();began=time.perf_counter()
            with torch.autocast("cuda",enabled=False):prior,prior_meta=encode_observed_static_prior(engine.vae,frame)
            torch.cuda.synchronize();prior_seconds=time.perf_counter()-began
            if not torch.equal(prior.cpu(),saved_prior):raise ValueError("New current prior differs from selected correct reference")
            prior_meta.update(prior_contract(prior,seed),**verify_prior_exact(prior,reference["warm"],sid))
            immutable={**initialization_hashes(seed,noise,prior,.5),"noise_seed":noise_seed}
            validate_paired_inputs({**immutable,**condition_hashes(conditions["correct"])},correct)
            donor_meta=sample_provenance(donor,inv);check=check_condition_controls(conditions)
            path=args.out/"inputs"/f"{sid}.npz"
            atomic_npz(path,**{m+"_condition":v.float().cpu().numpy() for m,v in conditions.items()},
                gaussian_noise=noise.cpu().numpy(),initial_latent=seed.cpu().numpy(),observed_rgb=frame.numpy())
            input_record={"sample_id":sid,"file":str(path.relative_to(args.out)),"sha256":sha256(path),
                "reference_input_sha256":reference["inputs"][sid]["sha256"],"donor":donor_meta,"condition_checks":check}
            input_files.append(input_record);atomic_json(args.out/"input-files.json",input_files)
            path=args.out/"priors"/f"{sid}.npz";atomic_npz(path,static_prior=prior.cpu().numpy())
            prior_record={"sample_id":sid,**prior_meta,"prior_encode_seconds":prior_seconds,"file":str(path.relative_to(args.out)),"sha256":sha256(path)}
            prior_records.append(prior_record);atomic_json(args.out/"prior-encodings.json",prior_records)
            for arm in ARMS:
                if sha256(reference["candidate"]["path"])!=reference["candidate"]["sha256"]:raise ValueError("Candidate changed")
                pred,latent,timing=generate_warm(engine,source,conditions[arm],noise,prior,.5)
                metadata={**immutable,**condition_hashes(conditions[arm]),"condition_metadata":condition_meta[arm],
                    "condition_seconds":condition_times[arm],"prior_encode_seconds":prior_seconds,
                    "donor":donor_meta if arm=="wrong_uve" else None,"input_file_sha256":input_record["sha256"],"prior_file_sha256":prior_record["sha256"]}
                validate_ablation_hashes(metadata,correct,arm)
                mode=args.candidate_mode+"__"+arm;path=args.out/"raw"/f"{sid}__{mode}.npz";atomic_npz(path,prediction=pred,latents=latent)
                row={**{k:sample[k] for k in ("sample_id","route","recording_day","partition","split")},"mode":mode,"ablation":arm,
                    **score_prediction(engine.metric,pred,sample["rgb"].numpy()),**metadata,**timing,
                    "standalone_inference_seconds_including_prior_encode":prior_seconds+condition_times[arm]+timing["generation_seconds"],
                    "candidate_sha256":reference["candidate"]["sha256"],"raw_file":str(path.relative_to(args.out)),"raw_sha256":sha256(path),
                    "measurement_origin":"new_warm_bridge_ablation","generation_timing_is_current_run":True}
                rows.append(row);log.write(json.dumps(row)+"\n");log.flush()
                progress={"rows":len(rows),"expected_rows":384,"reused_rows":288,"last":{k:row[k] for k in ("sample_id","mode","lpips","ssim")}}
                atomic_json(args.out/"progress.json",progress);print(json.dumps(progress),flush=True)
    summary=summarize(rows,samples,args.candidate_mode)
    for sid in previews:
        with np.load(args.out/"raw"/f"{sid}__truth.npz",allow_pickle=False) as v:arrays={"truth":v["truth"].copy()}
        for mode in ("repeat_current",args.candidate_mode,*(args.candidate_mode+"__"+a for a in ARMS)):
            with np.load(args.out/"raw"/f"{sid}__{mode}.npz",allow_pickle=False) as v:arrays[mode]=v["prediction"].copy()
        contact(args.out/f"{sid}-contact.png",arrays)
    for name,digest in plan["code_sha256"].items():
        if sha256(ROOT/name)!=digest:raise ValueError("Ablation source changed: "+name)
    atomic_json(args.out/"results.json",{"plan":plan,"rows":rows,**summary,"input_files":input_files,"prior_encodings":prior_records,
        "metric":engine.metric_identity,"environment":environment(),"selection_is_final_test_authorization":False})
    atomic_json(args.out/"progress.json",{"stage":"complete","rows":384,"reused_rows":288,"new_rows":96})
    print(json.dumps(summary["summary"],indent=2),flush=True)


if __name__=="__main__":main()
