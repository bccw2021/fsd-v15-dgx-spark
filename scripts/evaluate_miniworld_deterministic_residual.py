"""Contingent deterministic residual2048 evaluation on the fixed newdev32.

This does not choose or train the branch. A completed independent training audit
and decision-bound final checkpoint are prerequisites. Inference is exactly two
full-prefix calls G=P+.5*v, with generated slot1 as slot2 prefix, no Gaussian,
and the original FP32 VAE. Historical strong main320 plus new32 form the matrix;
the reference's supplemental weak32 remain outside it. No test release/pass.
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
from types import SimpleNamespace

import numpy as np
import torch

from miniworld_runtime import ROOT,BASE,VAE,setup,environment,sha256
from miniworld_lora import inject_attention_lora
from miniworld_deterministic_residual import deterministic_residual_rollout,LOSS_KIND
from miniworld_causal_warm_start import encode_observed_static_prior
from evaluate_miniworld_lora import validate_candidate,atomic_npz
from evaluate_miniworld_lora_extension import copy_verified
from evaluate_miniworld_lora_ablations import (newdev_ids,require_dev,observed_input,
    build_condition,condition_hashes,sample_provenance)
from evaluate_miniworld_lora_warm_start import current_rgb,prior_contract,convert_output
from evaluate_miniworld_prior_bridge import WARM_MODES,METRICS,inside,verify_prior_exact
from evaluate_miniworld_image_strong_ablations import (SOURCES as REFERENCE_SOURCES,
    REFERENCE_MAIN_MODES,read_reference,verify_reference_inputs)
from evaluate_miniworld_image_strong_steps import fixed_previews
from evaluate_miniworld_image_auxiliary import check_initialization
from evaluate_miniworld_motion import MotionEngine,contact
from evaluate_miniworld_expanded import score_prediction,tensor_digest
from prepare_miniworld_optimize_cache import inventory,load_sample
from train_miniworld_deterministic_residual import SOURCES as TRAIN_SOURCES,config_for
from preflight_miniworld_deterministic_residual import state_digest
from summarize_miniworld_expanded import route_bootstrap
from train_miniworld_matched import atomic_json

MODE="deterministic_residual2048_t0.5"
STRONG="image_strong2048_rho0.5"
BRIDGE="bridge2048_rho0.5"
BASELINES=("repeat_current","incumbent","frozen_base")
INPUT_HASHES=("condition_sha256","pose_sha256","uve_sha256","validity_sha256",
              "prior_sha256","observed_seed_sha256")
SOURCES=tuple(dict.fromkeys((*REFERENCE_SOURCES,*TRAIN_SOURCES,
    "scripts/evaluate_miniworld_image_strong_steps.py",
    "scripts/evaluate_miniworld_deterministic_residual.py",
    "scripts/audit_miniworld_deterministic_residual_training.py")))


def input_hashes(seed,condition,prior):
    return {**condition_hashes(condition),"observed_seed_sha256":tensor_digest(seed),
            "prior_sha256":tensor_digest(prior)}


def verify_observations(actual,reference):
    if any(actual.get(k) is None or actual[k]!=reference.get(k) for k in INPUT_HASHES):
        raise ValueError("Residual must use the same actual condition, independent seed and current-only prior")


def rollout_observed(net,source,condition,prior,*,device="cuda"):
    """Explicit observation allowlist; future labels/random fields cannot enter."""
    source=observed_input(source)
    return deterministic_residual_rollout(net,source["initial_latent"],condition,prior,device=device,time=.5)


def audit_bindings(run,data_run,config):
    run=Path(run);data_run=Path(data_run);parent=Path(config["warm_start"]["path"])
    return {"plan":run/"experiment-plan.json","log":run/"training/steps-1024-2048.jsonl",
        "report":run/"training/report-1024-2048.json","initialization":run/"training/initialization.pt",
        "checkpoint":run/"training/checkpoint-2048.pt","parent_checkpoint":parent,
        "control_checkpoint":parent.parent/"checkpoint-2048.pt",
        "control_log":parent.parent/"steps-1024-2048.jsonl",
        "prior_audit":Path(config["static_prior_cache"]["directory"])/"audit.json",
        "init_identity":run/"training/initialization-identity.json",
        "selection_decision":data_run/"deterministic-residual-decision.json",
        "preflight_plan":data_run/"deterministic-residual-preflight/plan.json",
        "preflight_results":data_run/"deterministic-residual-preflight/results.json",
        "preflight_initialization":data_run/"deterministic-residual-preflight/initialization.json",
        "audit_code":ROOT/"scripts/audit_miniworld_deterministic_residual_training.py",
        "audit_common":ROOT/"scripts/audit_miniworld_lora_common.py",
        "state_audit_helper":ROOT/"scripts/audit_miniworld_image_strong_training.py"}


def verify_training_audit(audit,run,data_run,config,candidate,parent,inv):
    if (audit["schema"],audit["status"],audit["global_start_step"],audit["global_end_step"],
            audit["new_updates"])!=("miniworld-deterministic-residual-training-audit-v1","passed",1024,2048,1024):
        raise ValueError("Completed independent residual training audit required")
    if (Path(audit["run"]).resolve()!=Path(run).resolve() or audit["checkpoint_sha256"]!=candidate["sha256"]
            or audit["parent_checkpoint_sha256"]!=parent["sha256"]):
        raise ValueError("Training audit candidate/parent/run differs")
    if (any(audit[k] is not True for k in ("parent_and_initial_UVE_LoRA_Adam_RNG_exact",
            "final_global_RNG_unchanged_from_initial","sample_and_task_identical_to_control",
            "generated_prefix_records_and_preflight_verified","active_future_labels_verified"))
            or any(audit[k] is not False for k in ("gaussian_and_time_draws_used","gpu_used",
                                                  "cuda_initialized","test_images_or_predictions_read"))):
        raise ValueError("Independent audit did not verify the deterministic training contract")
    for key,path in audit_bindings(run,data_run,config).items():
        if audit["source_sha256"][key]!=sha256(path):raise ValueError("Training audit source changed: "+key)
    if any(audit["source_sha256"][key]!=inv[invkey] for key,invkey in
           (("manifest","manifest_sha256"),("cache_index","cache_index_sha256"))):
        raise ValueError("Audited training data identity changed")


def read_candidate(run,data_run,inv,*,allow_pending=False):
    run=Path(run).resolve();data_run=Path(data_run).resolve()
    if run!=data_run/"deterministic-residual":raise ValueError("Only the fixed contingent residual run is supported")
    names=("experiment-plan.json","training/checkpoint-2048.pt","training/initialization.pt",
        "training/initialization-identity.json","training/steps-1024-2048.jsonl",
        "training/report-1024-2048.json","training-audit-1024-2048.json")
    missing=[name for name in names if not (run/name).is_file()]
    if missing:
        if allow_pending:return {"status":"pending_training_and_audit","ready_for_gpu":False,"missing":missing}
        raise FileNotFoundError("Formal residual2048 checkpoint and independent training audit are required")
    plan=json.loads((run/names[0]).read_text());config=plan["config"]
    metric=config["residual"]["perceptual"]
    args=SimpleNamespace(run=run,data_run=data_run,parent=Path(config["warm_start"]["path"]),
        prior_cache=Path(config["static_prior_cache"]["directory"]),metadata_only=False)
    expected,ids,parent_state,_=config_for(args,inv,metric)
    if config!=expected or set(config["code_sha256"])!=set(TRAIN_SOURCES):raise ValueError("Residual training configuration/source differs from fixed contract")
    days={r["recording_day"] for r in inv["data_rows"].values() if r["eval_partition"] in ("dev","test")}
    parent=validate_candidate(args.parent,1024,args.parent.parent.parent,inv,days,sha256(BASE))
    candidate=validate_candidate(run/"training/checkpoint-2048.pt",2048,run,inv,days,sha256(BASE))
    state=torch.load(candidate["path"],map_location="cpu",weights_only=True)
    initial=torch.load(run/"training/initialization.pt",map_location="cpu",weights_only=True)
    check_initialization(initial,parent_state,config,sha256(run/"experiment-plan.json"))
    identity=json.loads((run/"training/initialization-identity.json").read_text())
    initial_hashes={k:state_digest(parent_state[k]) for k in ("adapter","lora","optimizer","torch_rng_state","cuda_rng_state","python_rng_state","numpy_rng_state")}
    if identity!={"actual_equals_parent":True,"state_sha256":initial_hashes}:raise ValueError("Complete inherited B1024 state identity differs")
    if (state["parent_step"],state["resume_start_step"])!=(1024,1024) or not state["optimizer"]["state"] or any(
            int(v["step"])!=2048 for v in state["optimizer"]["state"].values()):raise ValueError("Residual checkpoint did not complete1024 updates with inherited Adam")
    audit_path=run/"training-audit-1024-2048.json";audit=json.loads(audit_path.read_text())
    verify_training_audit(audit,run,data_run,config,candidate,parent,inv)
    return {"status":"passed","ready_for_gpu":True,"candidate":candidate,"state":state,"config":config,
        "parent":parent,"training_audit":{"path":str(audit_path),"sha256":sha256(audit_path),"schema":audit["schema"]},
        "initial_component_sha256":initial_hashes,"training_windows":len(ids)}


def historical_matrix(reference,ids):
    """The original audited main320, excluding the separate weak32 supplement."""
    rows=[];files=[x for x in reference["raw_files"] if x["file"].endswith("__truth.npz")]
    for sid in ids:
        for mode in REFERENCE_MAIN_MODES:
            row=copy.deepcopy(reference["lookup"][sid,mode])
            row.update(measurement_origin="copied_audited_strong_main_reference",generation_timing_is_current_run=False,
                reference_provenance=reference["identity"])
            rows.append(row);files.append({"file":row["raw_file"],"sha256":row["raw_sha256"]})
    if len(rows)!=320 or len(files)!=352:raise ValueError("Incomplete reference main320 and32 truths")
    return rows,files


@torch.inference_mode()
def generate_residual(engine,source,condition,prior):
    source=observed_input(source);seed=source["initial_latent"].to("cuda")
    before=input_hashes(seed,condition,prior)
    if engine.vae.dtype!=torch.float32:raise ValueError("Original FP32 VAE required")
    from miniworld.vae.codec import StreamingVAEDecoder
    decoder=StreamingVAEDecoder(engine.vae);pieces=[];chunks=[];ready=[]
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=time.perf_counter()
    latents,diagnostics=rollout_observed(engine.model.net,source,condition,prior)
    torch.cuda.synchronize();model_seconds=time.perf_counter()-started
    decoder.begin()
    try:
        for chunk in (latents[:,:,:2],latents[:,:,2:]):
            torch.cuda.synchronize();began=time.perf_counter()
            with torch.autocast("cuda",enabled=False):pieces.append(decoder.step(chunk.float()))
            torch.cuda.synchronize();now=time.perf_counter();chunks.append(now-began);ready.append(now-started)
    finally:decoder.end()
    torch.cuda.synchronize();elapsed=time.perf_counter()-started;peak=torch.cuda.max_memory_allocated()
    prediction,raw=convert_output(pieces,latents)
    if before!=input_hashes(seed,condition,prior) or not torch.equal(latents[:,:,:1],seed):raise ValueError("Residual rollout mutated observations")
    return prediction,raw,{**before,**diagnostics,"generation_seconds":elapsed,"model_seconds":model_seconds,
        "decode_seconds":sum(chunks),"decode_chunk_seconds":chunks,"first_four_future_ready_seconds":ready[0],
        "second_four_future_interval_seconds":ready[1]-ready[0],"full_eight_future_ready_seconds":ready[1],
        "peak_cuda_allocated_bytes":peak,"vae_dtype":"float32","sampling_steps":None,"cfg":1.,
        "timing_schedule":"Both full-prefix DiT forwards finish before streaming VAE2+1 decode; first-ready includes both forwards"}


def summarize(rows,samples):
    fixed_previews(samples);modes=(*REFERENCE_MAIN_MODES,MODE);by_id={s["sample_id"]:s for s in samples}
    lookup={(r["sample_id"],r["mode"]):r for r in rows}
    if len(lookup)!=len(rows) or set(lookup)!={(sid,m) for sid in by_id for m in modes}:raise ValueError("Require main352, no supplemental weak32 or duplicate/missing rows")
    for row in rows:
        require_dev(row)
        if any(row[k]!=by_id[row["sample_id"]][k] for k in ("route","recording_day")) or row["evaluated_frame_indices"]!=list(range(1,9)) or any(not np.isfinite(row[k]) for k in METRICS):raise ValueError("Development/metric contract differs")
        if row["mode"]==MODE:
            verify_observations(row,lookup[row["sample_id"],STRONG])
            if (row["time"],row["model_forward_calls"],row["gaussian_noise_used"],row["teacher_prefix"],row["vae_dtype"],row["sampling_steps"],row["cfg"])!=(.5,2,False,False,"float32",None,1.):raise ValueError("Deterministic residual inference contract differs")
            if any(k in row for k in ("noise_seed","noise_sha256","mixed_initialization_sha256_after_seed_clamp")):raise ValueError("Residual row must not claim Gaussian pairing")
            costs=[row[k] for k in ("generation_seconds","prior_encode_seconds","condition_seconds")]
            if any(not np.isfinite(x) or x<0 for x in costs) or abs(sum(costs)-row["standalone_inference_seconds_including_prior_encode"])>1e-9:raise ValueError("Missing full causal prior/condition cost")
    routes=sorted({s["route"] for s in samples})
    per_route={m:{r:{k:float(np.mean([x[k] for x in rows if x["mode"]==m and x["route"]==r])) for k in METRICS} for r in routes} for m in modes}
    def compare(base):
        return {k:{**route_bootstrap([per_route[MODE][r][k]-per_route[base][r][k] for r in routes],samples=10000,seed=17),"per_route":{r:per_route[MODE][r][k]-per_route[base][r][k] for r in routes}} for k in METRICS}
    comparisons={b:compare(b) for b in (*BASELINES,STRONG,BRIDGE)}
    passed={b:comparisons[b]["lpips"]["route_bootstrap_95pct"][1]<0 and comparisons[b]["ssim"]["route_bootstrap_95pct"][0]>0 for b in BASELINES}
    timing={k:{"p50":float(np.median([r[k] for r in rows if r["mode"]==MODE])),"p95":float(np.percentile([r[k] for r in rows if r["mode"]==MODE],95)),"max":float(max(r[k] for r in rows if r["mode"]==MODE))} for k in ("generation_seconds","model_seconds","decode_seconds","condition_seconds","prior_encode_seconds","standalone_inference_seconds_including_prior_encode","first_four_future_ready_seconds","second_four_future_interval_seconds")}
    return {"summary":{m:{k:float(np.mean([per_route[m][r][k] for r in routes])) for k in METRICS} for m in modes},
        "per_route":per_route,"candidate_minus_comparisons":comparisons,"development_quality_gate":{
            "baseline_passed":passed,"all_three_baselines_passed_on_dev":all(passed.values())},
        "timing_seconds":timing,"overall_passed":False,"test_evaluated":False,
        "comparison_limit":"New deterministic supervised objective and two-forward inference, not rectified flow; same observed inputs but no paired Gaussian. Historical320 timing is not a concurrent speed control. Weak32 excluded.",
        "timing_limit":"Full fresh current-prior encode and condition cost included; excludes UVE and independent seed encoding, loading, CPU metrics and file I/O. FP32 VAE only, no final real-time claim."}


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("run","data-run","reference","out"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--metadata-only",action="store_true")
    return p


@torch.inference_mode()
def main():
    args=parser().parse_args();inv=inventory(args.data_run,partitions={"dev"})
    ids=newdev_ids(inv,json.loads(Path(inv["manifest_path"]).read_text()))
    candidate=read_candidate(args.run,args.data_run,inv,allow_pending=args.metadata_only)
    reference=read_reference(args.reference,inv,ids,STRONG,allow_pending=args.metadata_only)
    if args.metadata_only:
        print(json.dumps({"status":"ready" if candidate["ready_for_gpu"] and reference["ready_for_gpu"] else "pending_training_or_reference",
            "ready_for_gpu":candidate["ready_for_gpu"] and reference["ready_for_gpu"],"candidate_status":candidate["status"],
            "reference_status":reference["status"],"missing":candidate.get("missing",[]),"windows":len(ids),
            "cuda_initialized":torch.cuda.is_initialized(),"test_evaluated":False}),flush=True);return
    if args.out.exists() and any(args.out.iterdir()):raise FileExistsError("Use an empty new evaluation directory")
    if candidate["parent"]!=reference["plan"]["training_provenance"]["parent"]:raise ValueError("Residual and strong do not share B1024 ancestry")
    expected_metric={**reference["metric"],"device":"cuda","training_compute":"FP32 forward with gradients to input only"}
    if candidate["config"]["residual"]["perceptual"]!=expected_metric:raise ValueError("Training/evaluation perceptual identity differs")
    samples=[load_sample(args.data_run,inv,sid) for sid in ids];provenance=[sample_provenance(s,inv) for s in samples]
    previews=fixed_previews(samples)
    if provenance!=reference["plan"]["samples"] or previews!=reference["plan"]["preview_ids"]:raise ValueError("Fixed development cohort or preview differs")
    rows,files=historical_matrix(reference,ids)
    plan={"schema":"miniworld-deterministic-residual-development-v1","created_utc":datetime.now(timezone.utc).isoformat(),
        "command":shlex.join([sys.executable,*sys.argv]),"cohort":"newdev32","samples":provenance,"preview_ids":previews,
        "candidate":candidate["candidate"],"parent":candidate["parent"],"training_audit":candidate["training_audit"],
        "initial_component_sha256":candidate["initial_component_sha256"],"reference":reference["identity"],
        "manifest_sha256":inv["manifest_sha256"],"cache_index_sha256":inv["cache_index_sha256"],
        "mode":MODE,"loss_kind":LOSS_KIND,"time":.5,"model_forward_calls":2,"gaussian_noise_used":False,
        "teacher_prefix":False,"cfg":1.,"vae_dtype":"float32","scale":.01,"metric_frames":list(range(1,9)),
        "bootstrap_draws":10000,"bootstrap_seed":17,"reused_rows":320,"new_rows":32,"historical_weak_rows_copied":0,
        "reference_artifact_hashes":files,"code_sha256":{name:sha256(ROOT/name) for name in SOURCES},
        "timing_schedule":"Frozen helper computes both DiT predictions before VAE2+1 streaming decode; first-ready is not an interleaved first-block measurement",
        "scope":"Contingent development experiment only; no branch selection, training or test authorization"}
    args.out.mkdir(parents=True,exist_ok=True);atomic_json(args.out/"plan.json",plan)
    for item in files:copy_verified(inside(reference["directory"],item["file"]),args.out/item["file"],item["sha256"])
    setup();engine=MotionEngine(inv);engine.vae.dtype=torch.float32
    if engine.metric_identity!=reference["metric"] or sha256(VAE)!=inv["cache_index"]["identity"]["vae_sha256"]:raise ValueError("Metric/VAE identity changed")
    if any(p.dtype!=torch.float32 for p in engine.vae.model.parameters()) or any(s.dtype!=torch.float32 for s in engine.vae.scale):raise ValueError("Original FP32 VAE weights and scale required")
    cfg=candidate["candidate"]["lora_configuration"];lora=inject_attention_lora(engine.model,rank=cfg["rank"],alpha=cfg["alpha"])
    if lora.configuration()!=cfg:raise ValueError("LoRA configuration differs")
    lora.load_state_dict(candidate["state"]["lora"],strict=True);engine.states["motion"]=candidate["state"]["adapter"]
    engine.active=None;engine.activate("motion");engine.model.eval();inputs=[];priors=[]
    with (args.out/"rows.jsonl").open("x") as log:
        for row in rows:log.write(json.dumps(row)+"\n")
        log.flush()
        for sample in samples:
            sid=sample["sample_id"];source=observed_input(sample);old=reference["lookup"][sid,STRONG]
            saved,saved_prior=verify_reference_inputs(reference["directory"],sid,reference["inputs"][sid],reference["priors"][sid],old)
            with np.load(args.out/"raw"/f"{sid}__truth.npz",allow_pickle=False) as data:
                if not np.array_equal(data["truth"],sample["rgb"].numpy()):raise ValueError("Copied truth differs")
            torch.cuda.synchronize();began=time.perf_counter();condition,condition_meta=build_condition(source,"correct",.01)
            torch.cuda.synchronize();condition_seconds=time.perf_counter()-began
            seed=source["initial_latent"].to("cuda");frame=current_rgb(sample)
            for actual,previous in ((condition,saved["condition"]),(seed,saved["initial_latent"]),(frame,saved["observed_rgb"])):
                if not torch.equal(actual.cpu(),previous):raise ValueError("Actual residual observation differs from strong reference")
            torch.cuda.synchronize();began=time.perf_counter()
            with torch.autocast("cuda",enabled=False):prior,prior_meta=encode_observed_static_prior(engine.vae,frame)
            torch.cuda.synchronize();prior_seconds=time.perf_counter()-began
            if not torch.equal(prior.cpu(),saved_prior):raise ValueError("Fresh current-only prior differs")
            prior_meta.update(prior_contract(prior,seed),**verify_prior_exact(prior,reference["warm"],sid))
            verify_observations(input_hashes(seed,condition,prior),old)
            path=args.out/"inputs"/f"{sid}.npz";atomic_npz(path,condition=condition.cpu().numpy(),initial_latent=seed.cpu().numpy(),observed_rgb=frame.numpy())
            inputs.append({"sample_id":sid,"file":str(path.relative_to(args.out)),"sha256":sha256(path),"reference_input_sha256":reference["inputs"][sid]["sha256"],"gaussian_noise_used":False})
            atomic_json(args.out/"input-files.json",inputs)
            path=args.out/"priors"/f"{sid}.npz";atomic_npz(path,static_prior=prior.cpu().numpy())
            priors.append({"sample_id":sid,**prior_meta,"prior_encode_seconds":prior_seconds,"file":str(path.relative_to(args.out)),"sha256":sha256(path)})
            atomic_json(args.out/"prior-encodings.json",priors)
            if sha256(candidate["candidate"]["path"])!=candidate["candidate"]["sha256"]:raise ValueError("Residual checkpoint changed")
            pred,latent,timing=generate_residual(engine,source,condition,prior);verify_observations(timing,old)
            path=args.out/"raw"/f"{sid}__{MODE}.npz";atomic_npz(path,prediction=pred,latents=latent)
            row={**{k:sample[k] for k in ("sample_id","route","recording_day","partition","split")},"mode":MODE,
                **score_prediction(engine.metric,pred,sample["rgb"].numpy()),**timing,"condition_seconds":condition_seconds,
                "prior_encode_seconds":prior_seconds,"standalone_inference_seconds_including_prior_encode":timing["generation_seconds"]+condition_seconds+prior_seconds,
                "condition_metadata":condition_meta,"input_file_sha256":inputs[-1]["sha256"],"prior_file_sha256":priors[-1]["sha256"],
                "candidate_sha256":candidate["candidate"]["sha256"],"raw_file":str(path.relative_to(args.out)),"raw_sha256":sha256(path),
                "measurement_origin":"new_deterministic_residual","generation_timing_is_current_run":True}
            rows.append(row);log.write(json.dumps(row)+"\n");log.flush()
            progress={"rows":len(rows),"expected_rows":352,"reused_rows":320,"last":{k:row[k] for k in ("sample_id","lpips","ssim")}}
            atomic_json(args.out/"progress.json",progress);print(json.dumps(progress),flush=True)
    summary=summarize(rows,samples)
    for sid in previews:
        with np.load(args.out/"raw"/f"{sid}__truth.npz",allow_pickle=False) as data:arrays={"truth":data["truth"].copy()}
        for mode in ("repeat_current",BRIDGE,STRONG,MODE):
            with np.load(args.out/"raw"/f"{sid}__{mode}.npz",allow_pickle=False) as data:arrays[mode]=data["prediction"].copy()
        contact(args.out/f"{sid}-contact.png",arrays)
    for name,digest in plan["code_sha256"].items():
        if sha256(ROOT/name)!=digest:raise ValueError("Evaluation source changed: "+name)
    if sha256(candidate["training_audit"]["path"])!=candidate["training_audit"]["sha256"]:raise ValueError("Training audit changed during evaluation")
    atomic_json(args.out/"results.json",{"plan":plan,"rows":rows,**summary,"input_files":inputs,"prior_encodings":priors,
        "metric":engine.metric_identity,"environment":environment(),"selection_is_final_test_authorization":False})
    atomic_json(args.out/"progress.json",{"stage":"complete","rows":352,"reused_rows":320,"new_rows":32})
    print(json.dumps(summary["summary"],indent=2),flush=True)


if __name__=="__main__":main()
