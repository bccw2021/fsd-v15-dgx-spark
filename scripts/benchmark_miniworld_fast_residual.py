"""Fixed four-dev residual precision/latency diagnostic; never a full quality gate.

Same two deterministic full-prefix DiT calls, no Gaussian. Original FP32 must
first reproduce all four independently audited RGB/latents bitwise. Three arms
then compare original FP32, separate fused BF16 VAE, and optional-in-principle
but predeclared additional separate attention merge; each has three repetitions.
Only the first output per repetition group is saved. No training/test selection.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
from datetime import datetime,timezone
import json
from pathlib import Path
import shlex
import sys
import time
import numpy as np
import torch

from miniworld_runtime import ROOT,VAE,setup,sha256,environment
from miniworld_lora import inject_attention_lora
from miniworld_lora_inference import merged_attention_inference
from miniworld_fast_residual_decoder import generate_fast_residual
from benchmark_miniworld_lora_merge import parameter_versions
from benchmark_miniworld_decoder_precision import CASES,fresh_vae
from benchmark_miniworld_decoder_rms_compile import SOURCES as DECODER_SOURCES,fused_rms_silu,unique_graphs
from evaluate_miniworld_deterministic_residual import (SOURCES as EVALUATION_SOURCES,MODE,
    read_candidate,generate_residual,input_hashes,verify_observations)
from evaluate_miniworld_image_strong_steps import fixed_previews
from audit_miniworld_deterministic_residual_evaluation import bind_residual_training
from audit_miniworld_lora_common import Checks
from evaluate_miniworld_lora_ablations import newdev_ids,observed_input
from evaluate_miniworld_prior_bridge import inside
from evaluate_miniworld_lora_speed import numerical_comparison
from evaluate_miniworld_lora import atomic_npz
from evaluate_miniworld_expanded import score_prediction
from evaluate_miniworld_motion import MotionEngine
from prepare_miniworld_optimize_cache import inventory,load_sample
from train_miniworld_matched import atomic_json

ARMS=("original_fp32","fused_bf16","merged_fused_bf16")
COMPILE_SETTINGS={"recompile_limit":64,"accumulated_recompile_limit":256,"suppress_errors":False}
SOURCES=tuple(dict.fromkeys((*EVALUATION_SOURCES,*DECODER_SOURCES,
    "scripts/miniworld_fast_residual_decoder.py","scripts/miniworld_fast_warm_decoder.py",
    "scripts/miniworld_lora_inference.py","scripts/benchmark_miniworld_lora_merge.py",
    "scripts/audit_miniworld_deterministic_residual_evaluation.py","scripts/benchmark_miniworld_fast_residual.py")))


def verify_reference_audit(directory,plan,results,inv):
    directory=Path(directory);audit=json.loads((directory/"audit.json").read_text())
    if (audit["schema"],audit["status"],audit["windows"],audit["rows"],audit["new_metric_rows_recomputed"],
            audit["copied_rows_exact"],audit["historical_weak_rows_copied"])!=(
            "miniworld-deterministic-residual-development-audit-v1","passed",32,352,32,320,0):
        raise ValueError("Completed independent deterministic residual audit required")
    for key,name in (("plan","plan.json"),("results","results.json"),("rows","rows.jsonl"),
                     ("inputs","input-files.json"),("prior_encodings","prior-encodings.json"),("progress","progress.json")):
        if audit["source_sha256"][key]!=sha256(directory/name):raise ValueError("Reference audit file binding changed: "+name)
    for key,name in (("audit_code","audit_miniworld_deterministic_residual_evaluation.py"),("audit_common","audit_miniworld_lora_common.py")):
        if audit["source_sha256"][key]!=sha256(ROOT/"scripts"/name):raise ValueError("Reference audit code changed")
    if any(audit["source_sha256"][key]!=inv[invkey] for key,invkey in (("manifest","manifest_sha256"),("cache_index","cache_index_sha256"))):raise ValueError("Reference audit data changed")
    if (audit["overall_passed"] is not False or audit["gpu_used"] is not False or audit["test_images_or_predictions_read"] is not False
            or audit["gaussian_and_future_fields_absent_from_actual_inputs"] is not True or audit["recipient_seed_prior_condition_unchanged"] is not True):
        raise ValueError("Reference audit scope/inference evidence differs")
    for a,b in (("summary_recomputed","summary"),("comparisons_recomputed","candidate_minus_comparisons"),
                ("development_quality_gate_recomputed","development_quality_gate")):
        # Independent CPU scores can differ within their admitted LPIPS tolerance.
        from audit_miniworld_deterministic_residual_evaluation import compare_tree
        compare_tree(audit[a],results[b],Checks())
    data_run=Path(inv["manifest_path"]).resolve().parent.parent
    strong=Path(plan["reference"]["directory"])
    for name in ("plan.json","results.json","rows.jsonl","progress.json","input-files.json","prior-encodings.json","audit.json"):
        if sha256(strong/name)!=plan["reference"][name.replace(".","_")+"_sha256"]:raise ValueError("Residual's audited strong ancestry changed")
    strong_plan=json.loads((strong/"plan.json").read_text())
    if bind_residual_training(plan,strong_plan,data_run,Checks())!=audit["training_audit_binding"]:raise ValueError("Current training audit binding differs")
    return audit


def read_reference(directory,inv,ids,*,allow_pending=False):
    directory=Path(directory).resolve();data_run=Path(inv["manifest_path"]).resolve().parent.parent
    if directory!=data_run/"deterministic-residual-evaluation-2048":raise ValueError("Use fixed independently audited residual2048 reference")
    required=("plan.json","results.json","rows.jsonl","progress.json","input-files.json","prior-encodings.json","audit.json")
    missing=[name for name in required if not (directory/name).is_file()]
    if missing:
        if allow_pending:return {"status":"pending_reference","ready_for_gpu":False,"missing":missing}
        raise FileNotFoundError("Completed independent residual evaluation audit required")
    plan=json.loads((directory/"plan.json").read_text());results=json.loads((directory/"results.json").read_text())
    rows=[json.loads(line) for line in (directory/"rows.jsonl").read_text().splitlines() if line.strip()]
    if (plan["schema"],plan["cohort"],plan["mode"],plan["reused_rows"],plan["new_rows"],plan["time"],plan["model_forward_calls"],
            plan["gaussian_noise_used"],plan["teacher_prefix"],plan["cfg"],plan["vae_dtype"],plan["scale"])!=(
            "miniworld-deterministic-residual-development-v1","newdev32",MODE,320,32,.5,2,False,False,1.,"float32",.01):
        raise ValueError("Reference residual algorithm or cohort differs")
    if (results["plan"]!=plan or results["rows"]!=rows or results["test_evaluated"] is not False or results["overall_passed"] is not False
            or results["selection_is_final_test_authorization"] is not False
            or json.loads((directory/"progress.json").read_text())!={"stage":"complete","rows":352,"reused_rows":320,"new_rows":32}
            or plan["manifest_sha256"]!=inv["manifest_sha256"] or plan["cache_index_sha256"]!=inv["cache_index_sha256"]
            or plan["metric_frames"]!=list(range(1,9)) or [s["sample_id"] for s in plan["samples"]]!=ids):
        raise ValueError("Reference incomplete or results/data/plan disagree")
    if set(plan["code_sha256"])!=set(EVALUATION_SOURCES):raise ValueError("Reference source inventory changed")
    for name,value in plan["code_sha256"].items():
        if sha256(ROOT/name)!=value:raise ValueError("Reference source changed: "+name)
    audit=verify_reference_audit(directory,plan,results,inv)
    candidate=read_candidate(data_run/"deterministic-residual",data_run,inv)
    if candidate["candidate"]!=plan["candidate"] or candidate["training_audit"]!=plan["training_audit"]:raise ValueError("Current residual weights/training audit differ")
    selected=[r for r in rows if r["mode"]==MODE];lookup={r["sample_id"]:r for r in selected}
    if len(rows)!=352 or len(selected)!=32 or set(lookup)!=set(ids):raise ValueError("Residual reference coverage differs")
    if plan["preview_ids"]!=fixed_previews(plan["samples"]):raise ValueError("Reference previews are not fixed first windows")
    inputs=results["input_files"];priors=results["prior_encodings"]
    if inputs!=json.loads((directory/"input-files.json").read_text()) or priors!=json.loads((directory/"prior-encodings.json").read_text()):raise ValueError("Input/prior index differs")
    inp={r["sample_id"]:r for r in inputs};pri={r["sample_id"]:r for r in priors}
    if len(inputs)!=32 or len(priors)!=32 or set(inp)!=set(ids) or set(pri)!=set(ids):raise ValueError("Input/prior coverage differs")
    for sid,row in lookup.items():
        if (sha256(inside(directory,row["raw_file"]))!=row["raw_sha256"] or audit["raw_artifact_sha256"][row["raw_file"]]!=row["raw_sha256"]
                or audit["input_artifact_sha256"][inp[sid]["file"]]!=inp[sid]["sha256"]
                or audit["prior_artifact_sha256"][pri[sid]["file"]]!=pri[sid]["sha256"]):raise ValueError("Audited residual raw/input/prior binding differs")
    return {"status":"passed","ready_for_gpu":True,"directory":directory,"plan":plan,"audit":audit,
        "identity":{"directory":str(directory),**{n.replace(".","_")+"_sha256":sha256(directory/n) for n in required}},
        "candidate":candidate["candidate"],"state":candidate["state"],"training_audit":candidate["training_audit"],
        "inputs":inp,"priors":pri,"lookup":lookup,"metric":results["metric"]}


def load_reference_inputs(reference,sample):
    sid=sample["sample_id"];record=reference["inputs"][sid];p_record=reference["priors"][sid];row=reference["lookup"][sid]
    path=inside(reference["directory"],record["file"]);p_path=inside(reference["directory"],p_record["file"])
    if sha256(path)!=record["sha256"] or sha256(p_path)!=p_record["sha256"]:raise ValueError("Saved actual observation/P changed")
    with np.load(path,allow_pickle=False) as data:
        if set(data.files)!={"condition","initial_latent","observed_rgb"}:raise ValueError("No noise or labels are allowed in residual observations")
        saved={k:torch.from_numpy(data[k].copy()) for k in data.files}
    with np.load(p_path,allow_pickle=False) as data:
        if set(data.files)!={"static_prior"}:raise ValueError("Unexpected static-prior fields")
        prior=torch.from_numpy(data["static_prior"].copy())
    source=observed_input(sample)
    if not torch.equal(source["initial_latent"],saved["initial_latent"]) or not torch.equal(sample["rgb"][0],saved["observed_rgb"]):raise ValueError("Independent seed/current RGB changed")
    verify_observations(input_hashes(saved["initial_latent"],saved["condition"],prior),row)
    if any(not torch.isfinite(v).all() or v.dtype!=torch.float32 for v in (saved["condition"],saved["initial_latent"],prior)):raise ValueError("Nonfinite/non-FP32 observation")
    return source,saved["condition"],prior


def assert_repeat_exact(runs):
    if len(runs)!=3 or any(not np.array_equal(r[0],runs[0][0]) or not np.array_equal(r[1],runs[0][1]) for r in runs[1:]):raise ValueError("Require three identical outputs within each arm")


def assert_steady_graphs(arm,before,warm,steady):
    if arm not in ARMS or min(before,warm,steady)<0 or warm<before:raise ValueError("Invalid compile counters/arm")
    if arm=="fused_bf16" and warm<=before:raise RuntimeError("Fused arm must capture actual compiled graphs")
    if steady!=warm:raise RuntimeError("Compilation contaminated steady measurements")


def module_identity(net):
    return [(name,id(module),"forward" in module.__dict__,module.__dict__.get("forward")) for name,module in net.named_modules()]


def run_parities(selected,verify):
    rows=[]
    for sid in selected:
        row=verify(sid)
        if row["rgb_exact"] is not True or row["latent_exact"] is not True:raise ValueError("All four original FP32 RGB/latent parities must pass")
        rows.append(row)
    if len(rows)!=4 or len(set(selected))!=4:raise ValueError("Require four distinct fixed parity windows")
    return rows


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("reference","data-run","out"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--metadata-only",action="store_true");return p


@torch.no_grad()
def main():
    args=parser().parse_args();inv=inventory(args.data_run,partitions={"dev"})
    ids=newdev_ids(inv,json.loads(Path(inv["manifest_path"]).read_text()))
    reference=read_reference(args.reference,inv,ids,allow_pending=args.metadata_only)
    if args.metadata_only:
        print(json.dumps({"status":reference["status"],"ready_for_gpu":reference["ready_for_gpu"],"missing":reference.get("missing",[]),
            "windows":4,"arms":ARMS,"repetitions":3,"cuda_initialized":torch.cuda.is_initialized(),"test_evaluated":False}),flush=True);return
    selected=reference["plan"]["preview_ids"]
    if args.out.exists() and any(args.out.iterdir()):raise FileExistsError("Use an empty output directory")
    plan={"schema":"miniworld-fast-residual-benchmark-v1","created_utc":datetime.now(timezone.utc).isoformat(),
        "command":shlex.join([sys.executable,*sys.argv]),"reference":reference["identity"],"candidate":reference["candidate"],
        "training_audit":reference["training_audit"],"preview_ids":selected,"arms":ARMS,"repetitions":3,
        "time":.5,"model_forward_calls":2,"gaussian_noise_used":False,"teacher_prefix":False,"cfg":1.,"metric_frames":list(range(1,9)),
        "manifest_sha256":inv["manifest_sha256"],"cache_index_sha256":inv["cache_index_sha256"],"vae_sha256":sha256(VAE),
        "compile_settings":COMPILE_SETTINGS.copy(),"code_sha256":{name:sha256(ROOT/name) for name in SOURCES},
        "timing_scope":"Both full-prefix DiT calls plus VAE2+1 decode, including begin/reset/end. Fast arms additionally include pre-clamp finite GPU reductions. Saved causal condition/P encoders, input validation, CPU finite reads, RGB conversion/transfer, and compile/merge setup excluded.",
        "cold_scope":"First call after each configuration, following four original-FP32 parity calls; not process-cold. Second warmup separate. Compile/merge setup plus first-call generation separately reported; model/decoder loading excluded.",
        "order_limitation":"Fixed original, fused, merged order; not counterbalanced. Four development previews only, not a complete quality or whole-pipeline speed gate.",
        "repeat_evidence":"Three outputs checked exactly in memory; only first RGB/latent of each triple saved",
        "paired_noise_comparable":False,"selection_is_final_test_authorization":False,
        "contract_limit":"Deterministic observations-only diagnostic, not a paired-Gaussian flow experiment. It cannot satisfy or override the immutable paired-noise acceptance contract.",
        "test_evaluated":False,"overall_passed":False}
    args.out.mkdir(parents=True,exist_ok=True);atomic_json(args.out/"plan.json",plan)
    if plan["vae_sha256"]!=inv["cache_index"]["identity"]["vae_sha256"]:raise ValueError("VAE checkpoint differs")
    setup();engine=MotionEngine(inv);engine.vae.dtype=torch.float32
    if engine.metric_identity!=reference["metric"]:raise ValueError("Metric identity changed")
    if any(p.dtype!=torch.float32 for p in engine.vae.model.parameters()) or any(s.dtype!=torch.float32 for s in engine.vae.scale):raise ValueError("Original FP32 VAE weights/scale required")
    cfg=reference["candidate"]["lora_configuration"];lora=inject_attention_lora(engine.model,rank=cfg["rank"],alpha=cfg["alpha"])
    if lora.configuration()!=cfg:raise ValueError("LoRA configuration differs")
    lora.load_state_dict(reference["state"]["lora"],strict=True);engine.states["motion"]=reference["state"]["adapter"]
    engine.active=None;engine.activate("motion");engine.model.eval()
    before=parameter_versions(engine.model.net);modules_before=module_identity(engine.model.net)
    samples={sid:load_sample(args.data_run,inv,sid) for sid in selected};inputs={};parities=[]
    for sid in selected:
        source,condition,prior=load_reference_inputs(reference,samples[sid]);inputs[sid]=(source,condition.to("cuda"),prior.to("cuda"))
    def verify(sid):
        original=reference["lookup"][sid];pred,latent,timing=generate_residual(engine,*inputs[sid])
        verify_observations(timing,original);path=inside(reference["directory"],original["raw_file"])
        if sha256(path)!=original["raw_sha256"]:raise ValueError("Audited original prediction changed")
        with np.load(path,allow_pickle=False) as data:comparison=numerical_comparison(pred,latent,data["prediction"],data["latents"])
        path=args.out/"parity"/f"{sid}__original_fp32.npz";atomic_npz(path,prediction=pred,latents=latent)
        row={"sample_id":sid,**comparison,"timing":timing,"raw_file":str(path.relative_to(args.out)),"raw_sha256":sha256(path),
            "reference_raw_sha256":original["raw_sha256"],"reference_input":reference["inputs"][sid],"reference_prior":reference["priors"][sid]}
        parities.append(row);atomic_json(args.out/"parity.json",{"status":"passed" if len(parities)==4 and all(r["rgb_exact"] and r["latent_exact"] for r in parities) else "in_progress_or_failed","rows":parities});return row
    run_parities(selected,verify)
    from miniworld.vae.wan22_vae import Wan2_2_VAE
    decoder,decoder_info=fresh_vae(Wan2_2_VAE,CASES[2],"cuda")
    decoder_before=parameter_versions(decoder.model);decoder_modules_before=module_identity(decoder.model)
    rows=[];runtime={};controls={}
    with torch._dynamo.config.patch(**COMPILE_SETTINGS):
        for arm in ARMS:
            fast=arm!="original_fp32"
            fusion=fused_rms_silu(decoder.model) if fast else nullcontext({"count":0})
            merge=merged_attention_inference(engine.model.net) if arm=="merged_fused_bf16" else nullcontext({"count":0})
            torch.cuda.synchronize();began=time.perf_counter()
            with fusion as fusion_info,merge as merge_info:
                torch.cuda.synchronize();setup_seconds=time.perf_counter()-began
                def predict(sid):
                    if sha256(reference["candidate"]["path"])!=reference["candidate"]["sha256"]:raise ValueError("Candidate checkpoint changed")
                    result=generate_fast_residual(engine,*inputs[sid],decoder_vae=decoder) if fast else generate_residual(engine,*inputs[sid])
                    verify_observations(result[2],reference["lookup"][sid]);return result
                graphs_before=unique_graphs();warmups=[predict(selected[0]) for _ in range(2)];graphs_warm=unique_graphs()
                runtime[arm]={"setup_seconds":setup_seconds,"fusion":fusion_info,"merge":merge_info,
                    "warmup_timings":[r[2] for r in warmups],"graphs_before":graphs_before,"graphs_after_warmup":graphs_warm,
                    "first_configuration_call_including_setup_seconds":setup_seconds+warmups[0][2]["generation_seconds"],
                    "warmup_order":["first_call_after_configuration","second_warmup_call"]};del warmups
                for sid in selected:
                    runs=[predict(sid) for _ in range(3)];assert_repeat_exact(runs);pred,latent,_=runs[0]
                    if arm=="original_fp32":controls[sid]=(pred,latent)
                    comparison=numerical_comparison(pred,latent,*controls[sid])
                    if arm=="fused_bf16" and not comparison["latent_exact"]:raise ValueError("Decoder-only precision changed deterministic latents")
                    path=args.out/"raw"/f"{sid}__{arm}.npz";atomic_npz(path,prediction=pred,latents=latent)
                    row={"sample_id":sid,"route":samples[sid]["route"],"arm":arm,"time":.5,"gaussian_noise_used":False,
                        "timings":[r[2] for r in runs],"same_arm_repeats_exact":True,"vs_original":comparison,
                        "quality":score_prediction(engine.metric,pred,samples[sid]["rgb"].numpy()),"raw_file":str(path.relative_to(args.out)),"raw_sha256":sha256(path)}
                    rows.append(row);atomic_json(args.out/"progress.json",{"completed":len(rows),"total":12})
                    print(json.dumps({"arm":arm,"sample_id":sid,"p50_generation_s":float(np.median([r[2]["generation_seconds"] for r in runs]))}),flush=True)
                graphs_steady=unique_graphs();assert_steady_graphs(arm,graphs_before,graphs_warm,graphs_steady);runtime[arm]["graphs_after_steady"]=graphs_steady
            if parameter_versions(engine.model.net)!=before or module_identity(engine.model.net)!=modules_before:raise ValueError("Original DiT parameters/modules not restored")
            if parameter_versions(decoder.model)!=decoder_before or module_identity(decoder.model)!=decoder_modules_before:raise ValueError("Separate BF16 decoder parameters/forward overrides not restored")
    summary={}
    for arm in ARMS:
        group=[r for r in rows if r["arm"]==arm];times=[t["generation_seconds"] for r in group for t in r["timings"]]
        summary[arm]={"p50_generation_s":float(np.median(times)),"p95_generation_s":float(np.percentile(times,95)),"max_generation_s":max(times),
            "quality":{k:float(np.mean([r["quality"][k] for r in group])) for k in ("lpips","ssim","psnr_db")},
            "max_rgb_abs_vs_original":max(r["vs_original"]["rgb_max_abs_0_255"] for r in group)}
    for name,value in plan["code_sha256"].items():
        if sha256(ROOT/name)!=value:raise ValueError("Frozen benchmark source changed: "+name)
    if sha256(VAE)!=plan["vae_sha256"] or sha256(reference["candidate"]["path"])!=reference["candidate"]["sha256"]:raise ValueError("Model checkpoint changed")
    atomic_json(args.out/"results.json",{"status":"complete","plan":plan,"rows":rows,"summary":summary,"runtime":runtime,
        "parity":parities,"fresh_decoder":decoder_info,"environment":environment(),"metric":engine.metric_identity,
        "original_model_restored":True,"separate_decoder_restored":True,"paired_noise_comparable":False,
        "selection_is_final_test_authorization":False,"test_evaluated":False,"overall_passed":False})
    atomic_json(args.out/"progress.json",{"stage":"complete","completed":12,"total":12,"parity_windows":4})
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":main()
