"""Fixed strong2048 warm-start steps1/2/4 development diagnostic, FP32 VAE.

An independently audited strong reference supplies historical warm256+strong32.
All four fixed first-window previews must reproduce its steps8 RGB and latent
bitwise before any new low-step output is generated. Only step count changes:
rho=.5, CFG1, observed condition/seed/static prior and paired Gaussian stay fixed.
No test release or final success decision is made. Inference timing includes a
full fresh current-prior encode and condition preparation cost per new arm.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from numbers import Integral
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

from miniworld_runtime import ROOT,VAE,setup,environment,sha256
from miniworld_lora import inject_attention_lora
from miniworld_causal_warm_start import encode_observed_static_prior,sample_causal_warm_start
from evaluate_miniworld_lora import atomic_npz
from evaluate_miniworld_lora_extension import copy_verified
from evaluate_miniworld_lora_ablations import (newdev_ids,require_dev,observed_input,build_condition,
    condition_hashes,noise_for,sample_provenance)
from evaluate_miniworld_lora_warm_start import current_rgb,prior_contract,initialization_hashes,convert_output
from evaluate_miniworld_lora_speed import stream_timing,numerical_comparison
from evaluate_miniworld_prior_bridge import WARM_MODES,METRICS,inside,verify_prior_exact,validate_paired_inputs
from evaluate_miniworld_image_strong_ablations import (SOURCES as READER_SOURCES,
    read_reference,verify_reference_inputs)
from evaluate_miniworld_motion import MotionEngine,contact
from evaluate_miniworld_expanded import score_prediction
from prepare_miniworld_optimize_cache import inventory,load_sample
from summarize_miniworld_expanded import route_bootstrap
from train_miniworld_matched import atomic_json

CORRECT = "image_strong2048_rho0.5"
STEPS = (1,2,4)
BASELINES = ("repeat_current","incumbent","frozen_base")
SOURCES = tuple(dict.fromkeys((*READER_SOURCES,"scripts/evaluate_miniworld_image_strong_steps.py")))


def sample_steps(net,seed,condition,noise,prior,*,steps,timestep_shift,on_chunk=None):
    """The original warm sampler, with only its explicit step argument changed."""
    if isinstance(steps,bool) or not isinstance(steps,Integral) or steps not in (*STEPS,8):
        raise ValueError("Only declared steps1/2/4 or the steps8 parity control are supported")
    return sample_causal_warm_start(net,seed,condition,gaussian_noise=noise,static_prior=prior,
        start_noise_time=.5,steps=int(steps),cfg_scale=1.,chunk_size=2,
        timestep_shift=timestep_shift,on_chunk=on_chunk)


@torch.inference_mode()
def generate_warm_steps(engine,source,condition,noise,prior,steps):
    """Same operations/precision as frozen generate_warm; explicit step count."""
    source=observed_input(source)
    if engine.vae.dtype!=torch.float32:raise ValueError("Only original FP32 VAE decoding is allowed")
    from miniworld.vae.codec import StreamingVAEDecoder
    seed=source["initial_latent"].to("cuda")
    hashes=initialization_hashes(seed,noise,prior,.5);before=condition_hashes(condition)
    decoder=StreamingVAEDecoder(engine.vae);pieces=[];chunks=[];ready=[];sampler_chunks=[]
    def on_chunk(latent,record):
        torch.cuda.synchronize();began=time.perf_counter()
        with torch.autocast("cuda",enabled=False):pieces.append(decoder.step(latent.float()))
        torch.cuda.synchronize();now=time.perf_counter()
        chunks.append(now-began);ready.append(now-started);sampler_chunks.append(record["chunk_seconds"])
    decoder.begin();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=time.perf_counter()
    try:
        with torch.autocast("cuda",dtype=torch.bfloat16):
            result=sample_steps(engine.model.net,seed,condition,noise,prior,steps=steps,
                timestep_shift=engine.model.timestep_shift,on_chunk=on_chunk)
    finally:decoder.end()
    torch.cuda.synchronize();elapsed=time.perf_counter()-started;peak=torch.cuda.max_memory_allocated()
    prediction,latents=convert_output(pieces,result.latents)
    if hashes!=initialization_hashes(seed,noise,prior,.5) or before!=condition_hashes(condition):
        raise ValueError("Sampler changed fixed inference inputs")
    if not torch.equal(result.latents[:,:,:1],seed):raise ValueError("Sampler replaced independent observed seed")
    return prediction,latents,{**stream_timing(elapsed,chunks,ready,sampler_chunks),**hashes,**before,
        "peak_cuda_allocated_bytes":peak,"start_noise_time":.5,"sampling_steps":steps,"cfg":1.,
        "vae_dtype":"float32","sampler":result.metadata}


def fixed_previews(samples):
    if len(samples)!=32 or len({s["sample_id"] for s in samples})!=32:raise ValueError("Require exactly32 distinct newdev windows")
    for sample in samples:require_dev(sample)
    routes=sorted({s["route"] for s in samples})
    if len(routes)!=4 or any(sum(s["route"]==r for s in samples)!=8 for r in routes):raise ValueError("Require four routes with eight windows each")
    return [min(s["sample_id"] for s in samples if s["route"]==r) for r in routes]


def run_after_four_parities(samples,previews,*,verify,predict,record):
    """No low-step inference until all four exact original8 controls succeed."""
    if list(previews)!=fixed_previews(samples):raise ValueError("Previews must be the fixed first window of each route")
    by_id={s["sample_id"]:s for s in samples};parities=[]
    for sid in previews:
        parity=verify(by_id[sid])
        if parity.get("rgb_exact") is not True or parity.get("latent_exact") is not True:
            raise ValueError("All four steps8 RGB/latent parity controls must be bitexact")
        parities.append(parity)
    for sample in samples:
        for steps in STEPS:record(sample,steps,*predict(sample,steps))
    return parities


def summarize(rows,samples):
    fixed_previews(samples);new_modes=tuple(CORRECT+f"__steps{s}" for s in STEPS)
    modes=(*WARM_MODES,CORRECT,*new_modes);identity={s["sample_id"]:s for s in samples}
    lookup={(r["sample_id"],r["mode"]):r for r in rows}
    if len(lookup)!=len(rows) or set(lookup)!={(sid,m) for sid in identity for m in modes}:raise ValueError("Incomplete/duplicate fixed step matrix")
    for row in rows:
        require_dev(row)
        if (any(row[k]!=identity[row["sample_id"]][k] for k in ("route","recording_day"))
                or row["evaluated_frame_indices"]!=list(range(1,9)) or any(not np.isfinite(row[k]) for k in METRICS)):
            raise ValueError("Metric/cohort contract differs")
        if row["mode"] in new_modes:
            expected_steps=STEPS[new_modes.index(row["mode"])]
            if (row["sampling_steps"],row["cfg"],row["start_noise_time"],row["vae_dtype"])!=(expected_steps,1.,.5,"float32"):
                raise ValueError("Warm step/precision contract changed")
            correct=lookup[row["sample_id"],CORRECT];validate_paired_inputs(row,correct)
            if row["noise_seed"]!=correct["noise_seed"]:raise ValueError("Paired Gaussian seed changed")
            costs=[row[k] for k in ("generation_seconds","condition_seconds","prior_encode_seconds")]
            if any(not np.isfinite(x) or x<0 for x in costs) or abs(sum(costs)-row["standalone_inference_seconds_including_prior_encode"])>1e-9:
                raise ValueError("Each step arm must include full prior and condition cost")
    routes=sorted({s["route"] for s in samples})
    per_route={m:{r:{k:float(np.mean([x[k] for x in rows if x["mode"]==m and x["route"]==r])) for k in METRICS} for r in routes} for m in modes}
    def compare(a,b):
        return {k:{**route_bootstrap([per_route[a][r][k]-per_route[b][r][k] for r in routes],samples=10000,seed=17),
            "per_route":{r:per_route[a][r][k]-per_route[b][r][k] for r in routes}} for k in METRICS}
    paired={m:compare(m,CORRECT) for m in new_modes};gate={}
    for mode in (CORRECT,*new_modes):
        comparisons={b:compare(mode,b) for b in BASELINES}
        passes={b:comparisons[b]["lpips"]["route_bootstrap_95pct"][1]<0 and comparisons[b]["ssim"]["route_bootstrap_95pct"][0]>0 for b in BASELINES}
        gate[mode]={"comparisons":comparisons,"baseline_passed":passes,"all_three_baselines_passed_on_dev":all(passes.values())}
    timing={m:{k:{"p50":float(np.median([r[k] for r in rows if r["mode"]==m])),"p95":float(np.percentile([r[k] for r in rows if r["mode"]==m],95)),"max":float(max(r[k] for r in rows if r["mode"]==m))}
        for k in ("generation_seconds","decode_seconds","sampler_and_overhead_seconds","first_four_future_ready_seconds",
                  "second_four_future_interval_seconds","condition_seconds","prior_encode_seconds","standalone_inference_seconds_including_prior_encode")} for m in new_modes}
    return {"summary":{m:{k:float(np.mean([per_route[m][r][k] for r in routes])) for k in METRICS} for m in modes},
        "per_route":per_route,"low_steps_minus_eight_steps":paired,"development_quality_gate":gate,"timing_seconds":timing,
        "overall_passed":False,"test_evaluated":False,
        "timing_limit":"FP32 VAE, full prior cost per arm; excludes UVE and independent seed encoding. Fixed1/2/4 order, no counterbalancing. Original8 rows are historical; current four8 parity controls are separate diagnostic timings. No final real-time claim.",
        "interpretation_limit":"Step-count sensitivity on four development routes only. No claim of mechanism, causal benefit, or independent-test success."}


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","data-run","out"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--metadata-only",action="store_true")
    return p


@torch.inference_mode()
def main():
    args=parser().parse_args();inv=inventory(args.data_run,partitions={"dev"})
    ids=newdev_ids(inv,json.loads(Path(inv["manifest_path"]).read_text()))
    reference=read_reference(args.reference,inv,ids,CORRECT,allow_pending=args.metadata_only)
    if args.metadata_only:
        print(json.dumps({"status":reference["status"],"ready_for_gpu":reference["ready_for_gpu"],
            "missing":reference.get("missing",[]),"windows":len(ids),"new_steps":STEPS,
            "parity_windows":4,"cuda_initialized":torch.cuda.is_initialized(),"test_evaluated":False}),flush=True);return
    if args.out.exists() and any(args.out.iterdir()):raise FileExistsError("Use a new empty diagnostic directory")
    samples=[load_sample(args.data_run,inv,sid) for sid in ids];by_id={s["sample_id"]:s for s in samples}
    provenance=[sample_provenance(s,inv) for s in samples];previews=fixed_previews(samples)
    if provenance!=reference["plan"]["samples"] or previews!=reference["plan"]["preview_ids"]:raise ValueError("Fixed sample provenance/preview changed")
    plan={"schema":"miniworld-image-strong-steps-v1","created_utc":datetime.now(timezone.utc).isoformat(),
        "command":shlex.join([sys.executable,*sys.argv]),"cohort":"newdev32","samples":provenance,
        "reference":reference["identity"],"candidate_mode":CORRECT,"candidate":reference["candidate"],
        "manifest_sha256":inv["manifest_sha256"],"cache_index_sha256":inv["cache_index_sha256"],
        "reused_rows":288,"new_rows":96,"steps":STEPS,"rho":.5,"cfg":1.,"vae_dtype":"float32","scale":.01,
        "metric_frames":list(range(1,9)),"seed":17,"bootstrap_draws":10000,"bootstrap_seed":17,
        "preview_ids":previews,"parity_policy":"All four fixed previews: new steps8 must match audited original8 raw RGB and latents bitwise before any steps1/2/4 generation",
        "controls":"Identical recipient observed condition/seed/current RGB/static prior/Gaussian noise; only Euler step count changes",
        "timing":"Prior freshly encoded once per recipient, bitwise checked and full measured prior+condition costs charged to every arm; historical8 timings separate",
        "reference_supplemental_weak_rows":32,"historical_weak_rows_copied":0,
        "reference_artifact_hashes":reference["raw_files"],"code_sha256":{name:sha256(ROOT/name) for name in SOURCES}}
    args.out.mkdir(parents=True,exist_ok=True);atomic_json(args.out/"plan.json",plan)
    for item in reference["raw_files"]:copy_verified(inside(reference["directory"],item["file"]),args.out/item["file"],item["sha256"])
    setup();engine=MotionEngine(inv);engine.vae.dtype=torch.float32
    if engine.metric_identity!=reference["metric"] or sha256(VAE)!=inv["cache_index"]["identity"]["vae_sha256"]:raise ValueError("Original metric/VAE identity changed")
    if any(p.dtype!=torch.float32 for p in engine.vae.model.parameters()) or any(s.dtype!=torch.float32 for s in engine.vae.scale):raise ValueError("Original FP32 VAE weights/scale required")
    cfg=reference["candidate"]["lora_configuration"];lora=inject_attention_lora(engine.model,rank=cfg["rank"],alpha=cfg["alpha"])
    if lora.configuration()!=cfg:raise ValueError("LoRA configuration changed")
    lora.load_state_dict(reference["state"]["lora"],strict=True);engine.states["motion"]=reference["state"]["adapter"]
    engine.active=None;engine.activate("motion");engine.model.eval()
    rows=reference["rows"];prepared={};input_records={};prior_records={};parities=[]
    def prepare(sample):
        sid=sample["sample_id"]
        if sid in prepared:return prepared[sid]
        source=observed_input(sample);correct=reference["lookup"][sid,CORRECT]
        saved,saved_prior=verify_reference_inputs(reference["directory"],sid,reference["inputs"][sid],reference["priors"][sid],correct)
        with np.load(args.out/"raw"/f"{sid}__truth.npz",allow_pickle=False) as data:
            if not np.array_equal(data["truth"],sample["rgb"].numpy()):raise ValueError("Copied truth changed")
        torch.cuda.synchronize();began=time.perf_counter();condition,condition_meta=build_condition(source,"correct",.01)
        torch.cuda.synchronize();condition_seconds=time.perf_counter()-began
        noise,noise_seed=noise_for(source);seed=source["initial_latent"].to("cuda");frame=current_rgb(sample)
        for actual,old in ((condition,saved["condition"]),(noise,saved["gaussian_noise"]),(seed,saved["initial_latent"]),(frame,saved["observed_rgb"])):
            if not torch.equal(actual.cpu(),old):raise ValueError("Actual recipient input differs from audited reference")
        torch.cuda.synchronize();began=time.perf_counter()
        with torch.autocast("cuda",enabled=False):prior,prior_meta=encode_observed_static_prior(engine.vae,frame)
        torch.cuda.synchronize();prior_seconds=time.perf_counter()-began
        if not torch.equal(prior.cpu(),saved_prior):raise ValueError("Fresh current-only prior differs from reference")
        prior_meta.update(prior_contract(prior,seed),**verify_prior_exact(prior,reference["warm"],sid))
        validate_paired_inputs({**initialization_hashes(seed,noise,prior,.5),**condition_hashes(condition)},correct)
        path=args.out/"inputs"/f"{sid}.npz";atomic_npz(path,condition=condition.cpu().numpy(),gaussian_noise=noise.cpu().numpy(),initial_latent=seed.cpu().numpy(),observed_rgb=frame.numpy())
        input_records[sid]={"sample_id":sid,"file":str(path.relative_to(args.out)),"sha256":sha256(path),"reference_input_sha256":reference["inputs"][sid]["sha256"]}
        atomic_json(args.out/"input-files.json",[input_records[k] for k in sorted(input_records)])
        path=args.out/"priors"/f"{sid}.npz";atomic_npz(path,static_prior=prior.cpu().numpy())
        prior_records[sid]={"sample_id":sid,**prior_meta,"prior_encode_seconds":prior_seconds,"file":str(path.relative_to(args.out)),"sha256":sha256(path)}
        atomic_json(args.out/"prior-encodings.json",[prior_records[k] for k in sorted(prior_records)])
        prepared[sid]=(source,condition,noise,prior,{"noise_seed":noise_seed,"condition_metadata":condition_meta,
            "condition_seconds":condition_seconds,"prior_encode_seconds":prior_seconds,"input_file_sha256":input_records[sid]["sha256"],"prior_file_sha256":prior_records[sid]["sha256"]})
        return prepared[sid]
    def predict(sample,steps):
        if sha256(reference["candidate"]["path"])!=reference["candidate"]["sha256"]:raise ValueError("Candidate changed")
        source,condition,noise,prior,meta=prepare(sample)
        pred,latent,timing=generate_warm_steps(engine,source,condition,noise,prior,steps)
        validate_paired_inputs(timing,reference["lookup"][sample["sample_id"],CORRECT])
        return pred,latent,{**meta,**timing,"standalone_inference_seconds_including_prior_encode":meta["condition_seconds"]+meta["prior_encode_seconds"]+timing["generation_seconds"]}
    def verify(sample):
        sid=sample["sample_id"];pred,latent,timing=predict(sample,8);correct=reference["lookup"][sid,CORRECT]
        original_path=inside(reference["directory"],correct["raw_file"])
        if sha256(original_path)!=correct["raw_sha256"]:raise ValueError("Original steps8 raw file changed before parity")
        with np.load(original_path,allow_pickle=False) as data:
            comparison=numerical_comparison(pred,latent,data["prediction"],data["latents"])
        path=args.out/"parity"/f"{sid}__steps8.npz";atomic_npz(path,prediction=pred,latents=latent)
        row={"sample_id":sid,**comparison,"timing":timing,"raw_file":str(path.relative_to(args.out)),"raw_sha256":sha256(path),"reference_raw_sha256":correct["raw_sha256"]}
        parities.append(row);atomic_json(args.out/"parity.json",{"status":"passed" if len(parities)==4 and all(r["rgb_exact"] and r["latent_exact"] for r in parities) else "in_progress_or_failed","rows":parities})
        return row
    with (args.out/"rows.jsonl").open("x") as log:
        for row in rows:log.write(json.dumps(row)+"\n")
        log.flush()
        def record(sample,steps,pred,latent,timing):
            sid=sample["sample_id"];mode=CORRECT+f"__steps{steps}";path=args.out/"raw"/f"{sid}__{mode}.npz"
            atomic_npz(path,prediction=pred,latents=latent)
            row={**{k:sample[k] for k in ("sample_id","route","recording_day","partition","split")},"mode":mode,
                **score_prediction(engine.metric,pred,sample["rgb"].numpy()),**timing,"candidate_sha256":reference["candidate"]["sha256"],
                "raw_file":str(path.relative_to(args.out)),"raw_sha256":sha256(path),"measurement_origin":"new_warm_step_count_diagnostic","generation_timing_is_current_run":True}
            rows.append(row);log.write(json.dumps(row)+"\n");log.flush()
            if steps==STEPS[-1]:prepared.pop(sid)
            progress={"rows":len(rows),"expected_rows":384,"reused_rows":288,"last":{k:row[k] for k in ("sample_id","mode","lpips","ssim")}}
            atomic_json(args.out/"progress.json",progress);print(json.dumps(progress),flush=True)
        run_after_four_parities(samples,previews,verify=verify,predict=predict,record=record)
    summary=summarize(rows,samples)
    for sid in previews:
        with np.load(args.out/"raw"/f"{sid}__truth.npz",allow_pickle=False) as data:arrays={"truth":data["truth"].copy()}
        for mode in ("repeat_current",CORRECT,*(CORRECT+f"__steps{s}" for s in STEPS)):
            with np.load(args.out/"raw"/f"{sid}__{mode}.npz",allow_pickle=False) as data:arrays[mode]=data["prediction"].copy()
        contact(args.out/f"{sid}-contact.png",arrays)
    for name,digest in plan["code_sha256"].items():
        if sha256(ROOT/name)!=digest:raise ValueError("Diagnostic source changed: "+name)
    atomic_json(args.out/"results.json",{"plan":plan,"rows":rows,**summary,"parity":parities,
        "input_files":[input_records[sid] for sid in ids],"prior_encodings":[prior_records[sid] for sid in ids],
        "metric":engine.metric_identity,"environment":environment(),"selection_is_final_test_authorization":False})
    atomic_json(args.out/"progress.json",{"stage":"complete","rows":384,"reused_rows":288,"new_rows":96,"parity_windows":4})
    print(json.dumps(summary["summary"],indent=2),flush=True)


if __name__=="__main__":main()
